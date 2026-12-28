//! Vòng decode của driver cho khối infer có `sequence`.
//!
//! Kế hoạch, binding và vùng nhớ dựng một lần ở prepare và execute. Chỉ thân
//! `repeat` chạy lại mỗi bước: plan chia theo `op_index`
//! thành ba đoạn (trước, thân, sau), đoạn trước và đoạn sau chạy đúng một lần.
//! Cả ba dùng tensor, offset và arena của plan gốc.
//!
//! Mỗi bước t (0..count): ghi seed của mọi `sample` trong đoạn thân thành
//! `SEED + t * 0x9E3779B97F4A7C15 (mod 2^64)` với SEED là seed của nguồn (đoạn
//! khác giữ seed nguồn), chạy đoạn thân, đọc `next` (i64 một phần tử) và
//! append vào bộ đệm token. Còn bước sau thì ghi `next` vào `s.last` và chép
//! giá trị cuối thân của mỗi biến mang sang vào ô đầu thân (`carry`). Trước
//! bước 0, `s.last` là token cuối của prompt; `s.pos` luôn là vị trí của `s.last`
//! trong prompt nối với các token đã sinh. Vòng dừng sau token bằng eos của
//! `stop when` (token đó vẫn được append) hoặc sau `count` bước.
//!
//! Có `KvCache` (`kv_cache.rs`) hay thân mang trạng thái: trước bước 0, thân chạy một lượt cho từng token
//! của prompt trước token cuối để cache hay trạng thái thấy chúng. Các lượt này không append,
//! không xét `stop when`, không dựng snapshot; thân không mang trạng thái thì chỉ
//! chạy tới `kv.append` cuối vì phần sau không để lại gì cho lượt kế, và chạy theo
//! khối nhiều token khi prepare dựng được bản khối (`prefill.rs`).
//!
//! Snapshot của thân là của bước cuối. Thân không mang trạng thái thì bước
//! dừng sớm được chạy lại một lần để dựng; thân mang trạng thái chạy lại sẽ
//! cộng dồn, nên khi có eos thì dựng ở mọi bước (chỉ chép byte thô; định dạng
//! một lần cho bước được giữ, `execute.rs`).
//!
//! Bộ đệm token và ba đoạn plan dựng trước bước đầu; trong vòng không cấp phát
//! gì ngoài chuỗi snapshot. Cổng output giữ slot arena trong ngân sách, token
//! nằm ở bộ đệm riêng.
//!
//! Con trỏ: `step_base` do caller lấy sau lần truy cập trực tiếp cuối vào
//! arena step; trong vòng mọi đọc ghi arena (forward, đọc `next`, ghi
//! `s.last`, `s.pos` và ô của cache, chép `carry`) đều qua nó.

use std::collections::HashSet;
use std::ffi::c_void;
use std::ops::Range;

use mll_backend_cpu::dispatch::{PreparedStep, TensorBinding};
use mll_core::paged::{PagedPool, SeqHandle};
use mll_core::plan::{CopyInsertion, CopyOperand, CopyTiming, EffectiveMatmul, StepPlan};

use crate::kv_cache::CacheFeed;
use crate::prefill::block_name;
use crate::{DriverFailure, InferDecode, unsupported};

/// Bước cộng vào seed của `sample` sau mỗi bước decode.
const SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

/// Vai của một lần `forward` trong vòng decode, quyết định cách dựng snapshot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Part {
    /// Đoạn chạy một lần: snapshot nối vào sau phần đã có.
    Once,
    /// Một bước của thân: snapshot thay cho snapshot của lần chạy thân trước.
    Step,
}

/// Copy của planner đi theo matmul sở hữu nó (`call_id`). Planner dùng chung
/// một copy `BeforeMatmul` giữa nhiều matmul và đặt nó ở matmul đầu tiên, nên
/// matmul của đoạn đọc đích copy do đoạn khác sở hữu thì đoạn này chép lại
/// ngay trước matmul đầu tiên đọc nó: nguồn có thể đổi giữa hai bước, và runner
/// dò autocast theo các copy của plan đang chạy.
fn segment_copies(plan: &StepPlan, matmuls: &[EffectiveMatmul]) -> Vec<CopyInsertion> {
    let owned: HashSet<&str> = matmuls.iter().map(|m| m.call_id.as_str()).collect();
    let mut copies: Vec<CopyInsertion> = plan
        .copies
        .iter()
        .filter(|c| owned.contains(c.call_id.as_str()))
        .cloned()
        .collect();
    let mut provided: HashSet<&str> = plan
        .copies
        .iter()
        .filter(|c| c.timing == CopyTiming::BeforeMatmul && owned.contains(c.call_id.as_str()))
        .map(|c| c.dest.as_str())
        .collect();
    // Đúng thứ tự chạy của runner: `op_index` tăng, sắp ổn định.
    let mut readers: Vec<&EffectiveMatmul> = matmuls.iter().collect();
    readers.sort_by_key(|m| m.op_index);
    for m in readers {
        for (operand, name) in [(CopyOperand::A, &m.a), (CopyOperand::B, &m.b)] {
            let shared = plan
                .copies
                .iter()
                .find(|c| c.timing == CopyTiming::BeforeMatmul && c.dest == *name);
            if let Some(copy) = shared
                && provided.insert(copy.dest.as_str())
            {
                copies.push(CopyInsertion {
                    call_id: m.call_id.clone(),
                    operand,
                    ..copy.clone()
                });
            }
        }
    }
    copies
}

/// Phần của `plan` gồm các op có `op_index` trong `range`. Liệt kê đủ mọi
/// trường để trường mới của `StepPlan` thành lỗi biên dịch ở đây. Vòng
/// decode và đồ thị backward dùng nó.
pub(crate) fn segment(plan: &StepPlan, range: Range<u32>) -> StepPlan {
    macro_rules! pick {
        ($ops:ident) => {
            plan.$ops
                .iter()
                .filter(|op| range.contains(&op.op_index))
                .cloned()
                .collect()
        };
    }
    let matmuls: Vec<EffectiveMatmul> = pick!(matmuls);
    let copies = segment_copies(plan, &matmuls);
    StepPlan {
        alignment_bytes: plan.alignment_bytes,
        tensors: plan.tensors.clone(),
        s_step_bytes: plan.s_step_bytes,
        lower_bound_bytes: plan.lower_bound_bytes,
        separate_bytes: plan.separate_bytes,
        copies,
        matmuls,
        binary_ops: pick!(binary_ops),
        unary_ops: pick!(unary_ops),
        compare_ops: pick!(compare_ops),
        cast_ops: pick!(cast_ops),
        scale_ops: pick!(scale_ops),
        softmax_ops: pick!(softmax_ops),
        norm_ops: pick!(norm_ops),
        reduce_ops: pick!(reduce_ops),
        embedding_ops: pick!(embedding_ops),
        cross_entropy_ops: pick!(cross_entropy_ops),
        masked_fill_ops: pick!(masked_fill_ops),
        rope_ops: pick!(rope_ops),
        argmax_ops: pick!(argmax_ops),
        dense_attn_ops: pick!(dense_attn_ops),
        sample_ops: pick!(sample_ops),
        copy_ops: pick!(copy_ops),
        topk_ops: pick!(topk_ops),
        paged_attn_ops: pick!(paged_attn_ops),
        paged_kv_write_ops: pick!(paged_kv_write_ops),
        kernel_path: plan.kernel_path,
        autocast_dtype: plan.autocast_dtype,
    }
}

/// Khoảng `(offset, số byte)` của tensor `name` trong arena, đã kiểm nằm gọn
/// trong `arena_len`.
fn slot(plan: &StepPlan, name: &str, arena_len: usize) -> Result<(usize, usize), DriverFailure> {
    let tensor = plan
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| unsupported(format!("infer decode tensor {name} has no arena slot")))?;
    usize::try_from(tensor.offset_bytes)
        .ok()
        .zip(usize::try_from(tensor.raw_size_bytes).ok())
        .filter(|&(start, len)| start.checked_add(len).is_some_and(|end| end <= arena_len))
        .ok_or_else(|| {
            unsupported(format!(
                "infer decode tensor {name} arena range is outside the arena"
            ))
        })
}

/// Offset của một tensor i64 một phần tử (`next`, `s.last`, `s.pos`).
fn token_slot(plan: &StepPlan, name: &str, arena_len: usize) -> Result<usize, DriverFailure> {
    let (start, len) = slot(plan, name, arena_len)?;
    if len != 8 {
        return Err(unsupported(format!(
            "infer decode tensor {name} is {len} bytes, not one i64 token"
        )));
    }
    Ok(start)
}

/// Chạy vòng decode và trả các token đã append theo thứ tự.
///
/// `cache_seq` là pool và sequence đã giữ chỗ cho `decode.cache`; caller trả chỗ
/// sau khi hàm này về, kể cả khi lỗi.
///
/// `call_count` là số lời gọi của plan (`op_index` chạy `0..call_count`).
/// Một lần forward của một đoạn plan: `(part, segment, ready, with_snapshot)`.
pub(crate) type Forward<'a> =
    dyn FnMut(Part, &StepPlan, Option<&PreparedStep<'_>>, bool) -> Result<(), DriverFailure> + 'a;

/// `forward(part, segment, ready, with_snapshot)` chạy một lần forward của `segment`
/// trên arena step; snapshot do caller giữ, chỉ dựng khi `with_snapshot`. Lỗi
/// trả nguyên chẩn đoán, caller thêm dump pool khi lỗi dừng session.
///
/// # Safety
/// `bindings` là binding của `plan` trên arena này; đoạn chạy lặp được chuẩn bị
/// một lần ([`PreparedStep`]) rồi đưa lại cho `forward`.
/// `step_base` trỏ arena step đã giữ chỗ, ít nhất `arena_len` byte và ít nhất
/// `plan.s_step_bytes` byte, sống suốt lời gọi; trong lời gọi arena step chỉ
/// được truy cập qua `step_base` (kể cả trong `forward`).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn run(
    decode: &InferDecode,
    plan: &StepPlan,
    bindings: &[TensorBinding],
    call_count: usize,
    step_base: *mut c_void,
    arena_len: usize,
    cache_seq: Option<(&mut PagedPool, SeqHandle)>,
    forward: &mut Forward<'_>,
) -> Result<Vec<i64>, DriverFailure> {
    let next_offset = token_slot(plan, &decode.next_name, arena_len)?;
    let member_slot = |name: &Option<String>| {
        name.as_deref()
            .map(|name| token_slot(plan, name, arena_len))
            .transpose()
    };
    let last_offset = member_slot(&decode.last_name)?;
    let pos_offset = member_slot(&decode.pos_name)?;
    let mut feed = match (&decode.cache, cache_seq) {
        (Some(cache), Some(seq)) => Some(CacheFeed::new(
            cache,
            decode.block.as_ref(),
            seq,
            |name, bytes| {
                let (start, len) = slot(plan, name, arena_len)?;
                if len != bytes {
                    return Err(unsupported(format!(
                        "infer decode tensor {name} is {len} bytes, expected {bytes}"
                    )));
                }
                Ok(start)
            },
        )?),
        (None, _) => None,
        (Some(_), None) => {
            return Err(unsupported(
                "infer decode cache has no sequence in the pool",
            ));
        }
    };
    // Bản khối của `s.last` và `s.pos`: K token i64 liền nhau, khi bản khối đọc chúng.
    let block_slot = |name: &Option<String>| -> Result<Option<usize>, DriverFailure> {
        let (Some(name), Some(block)) = (name, &decode.block) else {
            return Ok(None);
        };
        if !block.inputs.contains(name) {
            return Ok(None);
        }
        let (name, rows) = (block_name(name), block.rows);
        let (start, len) = slot(plan, &name, arena_len)?;
        if len != rows * 8 {
            return Err(unsupported(format!(
                "infer decode tensor {name} is {len} bytes, not {rows} i64 tokens"
            )));
        }
        Ok(Some(start))
    };
    let block_last = block_slot(&decode.last_name)?;
    let block_pos = block_slot(&decode.pos_name)?;
    let block_bytes = decode.block.as_ref().map_or(0, |b| b.rows * 8);
    // Mỗi biến mang sang: (ô đầu thân, ô cuối thân, số byte).
    let mut moves: Vec<(usize, usize, usize)> = Vec::with_capacity(decode.carry.len());
    for (head, tail) in &decode.carry {
        let (to, len) = slot(plan, head, arena_len)?;
        let (from, from_len) = slot(plan, tail, arena_len)?;
        if len != from_len {
            return Err(unsupported(format!(
                "infer decode cannot carry {head}: the value at the end of the `repeat` body is {from_len} bytes, the slot it starts from is {len} bytes"
            )));
        }
        moves.push((to, from, len));
    }
    // Mọi ô được ghi giữa hai bước (ô đầu thân, `s.last`, `s.pos`, ô của cache)
    // phải rời nhau và rời mọi ô nguồn. Prepare giữ mọi tensor sống tới op cuối khi có vòng decode
    // nên planner không cho chúng chung byte; kiểm lại trước khi chép.
    let disjoint = |(a, n): (usize, usize), (b, m): (usize, usize)| a + n <= b || b + m <= a;
    let mut targets: Vec<(usize, usize)> = moves.iter().map(|&(to, _, len)| (to, len)).collect();
    targets.extend(
        [last_offset, pos_offset]
            .into_iter()
            .flatten()
            .map(|at| (at, 8)),
    );
    targets.extend(
        [block_last, block_pos]
            .into_iter()
            .flatten()
            .map(|at| (at, block_bytes)),
    );
    targets.extend(feed.iter().flat_map(CacheFeed::ranges));
    for (i, &target) in targets.iter().enumerate() {
        if targets[i + 1..].iter().any(|&t| !disjoint(target, t))
            || moves
                .iter()
                .any(|&(_, from, len)| !disjoint(target, (from, len)))
        {
            return Err(unsupported(
                "infer decode carried tensors share arena bytes in this plan; the loop cannot copy them",
            ));
        }
    }

    let index = |i: usize| u32::try_from(i).unwrap_or(u32::MAX);
    let (start, end) = (index(decode.body.start), index(decode.body.end));
    let calls = index(call_count);
    let before = (start > 0).then(|| segment(plan, 0..start));
    let body = segment(plan, start..end);
    let after = (end < calls).then(|| segment(plan, end..calls));

    let token_at = |offset: usize| -> *mut i64 {
        // SAFETY: offset từ `token_slot` nên 8 byte nằm trong arena.
        unsafe { (step_base as *mut u8).add(offset) as *mut i64 }
    };
    if let Some(before) = &before {
        forward(Part::Once, before, None, true)?;
    }
    // Các ô dưới đây ghi sau đoạn trước vòng (đoạn đó không đọc được `s.last`).
    // Prepare cho chúng sống từ op 0, nên không bản copy autocast nào, kể cả
    // trong thân, chung byte với chúng.
    if let Some(feed) = &feed {
        // SAFETY: offset đã kiểm bằng `slot` trên đúng arena này; không op nào
        // chạy đồng thời.
        unsafe { feed.reset(step_base as *mut u8) };
    }
    let prompt = decode.prompt.as_deref().unwrap_or_default();
    // Không token nào phải nạp thì không có bản khối (`prefill::block_calls`).
    if let (Some(block), Some(feed)) = (&decode.block, &mut feed) {
        let prefill = segment(plan, block.ops.clone());
        // SAFETY: theo `# Safety` của hàm; binding và arena không đổi suốt lời gọi.
        let ready = unsafe { PreparedStep::new(&prefill, bindings, step_base) };
        for at in block.starts(prompt.len() - 1) {
            for (row, &token) in prompt[at..at + block.rows].iter().enumerate() {
                let position = i64::try_from(at + row).unwrap_or(i64::MAX);
                for (offset, value) in [(block_last, token), (block_pos, position)] {
                    if let Some(offset) = offset {
                        // SAFETY: ô khối có `rows` phần tử i64 trong arena
                        // (`block_slot`); không ghi đồng thời.
                        unsafe { std::ptr::write_unaligned(token_at(offset + row * 8), value) };
                    }
                }
            }
            // SAFETY: như `reset`.
            unsafe { feed.advance_block(step_base as *mut u8, at)? };
            forward(Part::Step, &prefill, Some(&ready), false)?;
        }
    }
    // Đưa token `token` ở vị trí `pos` vào thân: `s.last`, `s.pos` và ô của cache.
    let mut set_token = |token: i64, pos: usize| -> Result<(), DriverFailure> {
        let position = i64::try_from(pos).unwrap_or(i64::MAX);
        for (offset, value) in [(last_offset, token), (pos_offset, position)] {
            if let Some(offset) = offset {
                // SAFETY: 8 byte trong arena (xem `token_at`); không ghi đồng thời.
                unsafe { std::ptr::write_unaligned(token_at(offset), value) };
            }
        }
        match &mut feed {
            // SAFETY: như `reset`.
            Some(feed) => unsafe { feed.advance(step_base as *mut u8) },
            None => Ok(()),
        }
    };
    let carry_over = || {
        for &(to, from, len) in &moves {
            // SAFETY: hai khoảng nằm trong arena (`slot`) và rời nhau (kiểm ở
            // trên, không ô đích nào chạm ô nguồn nào nên thứ tự chép không
            // đổi kết quả); không op nào chạy đồng thời.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (step_base as *const u8).add(from),
                    (step_base as *mut u8).add(to),
                    len,
                );
            }
        }
    };
    // Vị trí của `s.last` ở bước 0. Không prompt thì không op nào đọc hai ô.
    let mut pos = prompt.len().saturating_sub(1);
    match prompt.last() {
        Some(&prompt_last) => {
            // Trạng thái của thân (cache hay giá trị mang sang) phải thấy cả prompt.
            if (decode.cache.is_some() || decode.stateful) && decode.block.is_none() && pos > 0 {
                let writes = body.paged_kv_write_ops.iter().map(|op| op.op_index + 1);
                let prefill = match writes.max() {
                    Some(stop) if !decode.stateful => segment(plan, start..stop),
                    _ => segment(plan, start..end),
                };
                // SAFETY: theo `# Safety` của hàm; binding và arena không đổi.
                let ready = unsafe { PreparedStep::new(&prefill, bindings, step_base) };
                for (at, &token) in prompt[..pos].iter().enumerate() {
                    set_token(token, at)?;
                    forward(Part::Step, &prefill, Some(&ready), false)?;
                    carry_over();
                }
            }
            set_token(prompt_last, pos)?;
        }
        None if last_offset.is_some() || pos_offset.is_some() => {
            return Err(unsupported(
                "infer decode reads the prompt but has no prompt token",
            ));
        }
        None => {}
    }
    let mut tokens: Vec<i64> = Vec::with_capacity(decode.count as usize);
    // SAFETY: theo `# Safety` của hàm; binding và arena không đổi suốt vòng.
    let ready = unsafe { PreparedStep::new(&body, bindings, step_base) };
    for t in 0..decode.count {
        ready.set_sample_seed_shift(t.wrapping_mul(SEED_STEP));
        let last_step = t + 1 == decode.count;
        let with_snapshot = last_step || (decode.stateful && decode.eos.is_some());
        forward(Part::Step, &body, Some(&ready), with_snapshot)?;
        // SAFETY: 8 byte trong arena (xem `token_at`); forward đã xong.
        let next = unsafe { std::ptr::read_unaligned(token_at(next_offset)) };
        tokens.push(next);
        let stop = decode
            .eos
            .is_some_and(|eos| next >= 0 && next as u64 == eos);
        if stop && !with_snapshot {
            // Thân không mang trạng thái (`with_snapshot` tắt khi có eos): chạy
            // lại đúng bước này với snapshot bật cho kết quả trùng. K, V được ghi
            // lại vào đúng chỗ cũ của cache.
            forward(Part::Step, &body, Some(&ready), true)?;
        }
        if stop || last_step {
            break;
        }
        pos += 1;
        set_token(next, pos)?;
        carry_over();
    }
    if let Some(after) = &after {
        forward(Part::Once, after, None, true)?;
    }
    Ok(tokens)
}

//! Thực thi plan đã chuẩn bị trên arena step đã giữ chỗ và dựng báo cáo.
//!
//! [`execute_lowered`] giữ thứ tự các bước, mỗi bước một hàm: điền arena
//! và nạp checkpoint ([`fill_and_load`]), kiểm bảng trang,
//! chạy forward ([`StepRunner`]: một lần, vòng huấn luyện hay vòng decode),
//! backward, lưu checkpoint ([`save_checkpoint`]). Báo cáo dựng dần theo đúng
//! thứ tự in; lỗi ở bước nào trả ngay ở bước đó và bỏ cả báo cáo.
//!
//! [`RunnerResources`] (scratch của vòng, pool KV, thread pool) sống tới hết
//! `execute_lowered`, sau cả backward và lưu checkpoint. Thứ tự các phép kiểm và
//! thứ tự giải phóng là một phần của hành vi.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;

use mll_backend_cpu::dispatch::{
    DispatchError, PreparedStep, StepRunOptions, TensorBinding, run_step_scratch_bytes,
};
use mll_backend_cpu::paged_pool::PoolMemory;
use mll_backend_cpu::thread_pool::ThreadPool;
use mll_core::checkpoint::{
    CheckpointError, CheckpointView, check_checkpoint_path, parse_checkpoint,
    read_checkpoint_bytes, select_views, write_checkpoint_views,
};
use mll_core::codes;
use mll_core::dtype::DType;
use mll_core::paged::{PagedPool, SeqHandle};
use mll_core::plan::{StepPlan, check_budget};

use crate::arena::AlignedArena;
use crate::{
    CheckpointIo, DriverFailure, InferDecode, LoweredCall, PreparedPlan, append_dump, arena_i32,
    backward_grad_lines, budget_failure, check_paged_tables, checkpoint_expected,
    checkpoint_failure, checkpoint_tensors_from_arena, decode, driver_failure_from_dispatch,
    dump_rows_into, fill_weight_init, first_offsets, forward_bindings, in_checkpoint, index_error,
    note, paged_failure, paged_page_failure, pool_memory_failure, tokens_line, train, unsupported,
    versions,
};
#[cfg(feature = "fault-injection")]
use crate::{InjectFault, alias_ws_failure};

/// Thực thi plan đã chuẩn bị trên arena đã giữ chỗ; lỗi tiêm được xử lý
/// qua đúng đường thật của dispatcher/pool.
pub(crate) fn execute_lowered(
    prepared: &PreparedPlan,
    arena: &mut [u8],
    paged_pool: &mut PagedPool,
    #[cfg(feature = "fault-injection")] inject: Option<InjectFault>,
) -> Result<String, DriverFailure> {
    // Tiêm lỗi release hai lần: qua API thật của PagedPool.
    #[cfg(feature = "fault-injection")]
    if inject == Some(InjectFault::ReleaseTwice) {
        let handle = paged_pool.admit(16, 16).map_err(paged_failure)?;
        let _ = paged_pool.release(handle).map_err(paged_failure)?;
        let second = paged_pool.release(handle);
        let failure = paged_failure(second.expect_err("release twice must fail"));
        return Err(append_dump(failure, paged_pool));
    }

    // Tiêm lỗi alias ws/kv_cache: qua PoolMemory thật + check_call.
    #[cfg(feature = "fault-injection")]
    if inject == Some(InjectFault::AliasWs) {
        return Err(alias_ws_failure());
    }

    let loaded = fill_and_load(prepared, arena)?;

    // Bảng trang: giá trị đã điền và đã nạp, trước mọi kernel.
    check_paged_tables(prepared, arena)?;

    // Cùng danh sách binding mà prepare dùng để tính ngân sách backward.
    let bindings = forward_bindings(
        &prepared.order,
        &prepared.shapes,
        &prepared.synthetic_bindings,
    );
    let step = StepArena::of(arena);

    #[cfg(feature = "fault-injection")]
    if inject == Some(InjectFault::KernelError) {
        return Err(injected_kernel_failure(&[step.range()]));
    }

    // Đường dẫn lưu hỏng phải báo trước khi chạy, không phải sau khi huấn luyện.
    if let Some(save) = &prepared.checkpoint_save {
        check_checkpoint_path(&save.resolved)
            .map_err(|e| in_checkpoint(&save.resolved, checkpoint_failure(e)))?;
    }

    let mut report = report_head(prepared, loaded.tensor_count);
    let mut resources = RunnerResources::open(prepared, &bindings, step)?;
    let cache = prepared.infer_decode.as_ref().and_then(|decode| {
        let prompt = decode.prompt.as_deref().map_or(0, <[i64]>::len);
        decode.cache.as_ref().map(|c| (c, prompt, decode.count))
    });
    // Chỗ của `KvCache` cho cả vòng decode, trước op đầu.
    let cache_seq: Option<SeqHandle> = cache
        .map(|(c, prompt, count)| c.admit(paged_pool, prompt, count))
        .transpose()?;
    #[cfg(feature = "fault-injection")]
    let inject_update_error = inject == Some(InjectFault::UpdateError);
    let result = StepRunner::new(prepared, &bindings, step, &mut resources)
        .run(
            &mut report,
            loaded.optim,
            cache_seq.map(|seq| (&mut *paged_pool, seq)),
            #[cfg(feature = "fault-injection")]
            inject_update_error,
        )
        // Dump chụp pool lúc lỗi, trước khi trả chỗ của cache.
        .map_err(|failure| with_dump(failure, paged_pool));
    let mut cache_line: Option<String> = None;
    if let (Some((cache, prompt, _)), Some(seq)) = (cache, cache_seq) {
        let held = paged_pool.seq_len(seq).unwrap_or(0);
        let released = paged_pool.release(seq).map_err(paged_failure);
        // Vòng đã lỗi thì giữ lỗi của nó.
        if result.is_ok() {
            released.map_err(|failure| with_dump(failure, paged_pool))?;
        }
        cache_line = Some(cache.report_line(prompt, held));
    }
    let output = result?;

    // Backward sau forward thành công: các dòng grad nối tiếp
    // sau toàn bộ dòng snapshot forward. Lỗi dừng session (nếu có)
    // đi qua cùng đường append_dump như lỗi forward. Có optimizer thì
    // vòng huấn luyện đã chạy backward mỗi bước và dựng sẵn dòng grad,
    // param của bước cuối.
    if let Some(out) = &output.train {
        report.push_str(&out.tail);
    } else if let Some(site) = &prepared.backward {
        // Lấy lại con trỏ arena trước backward như mọi lần dùng sau
        // một khoảng truy cập khác, để không dùng `step.base` có thể đã bị
        // vô hiệu theo Stacked/Tree Borrows. Cùng địa chỉ nên khoảng cấm và
        // hành vi không đổi.
        let step_base = arena.as_mut_ptr() as *mut c_void;
        let grad_lines = backward_grad_lines(
            &prepared.plan,
            &bindings,
            step_base,
            &resources.forbidden_base,
            &prepared.shapes,
            site,
            prepared.loss_scale,
        )
        .map_err(|failure| with_dump(failure, paged_pool))?;
        for line in grad_lines {
            report.push_str(&line);
        }
    }
    // Dòng saved đứng sau mọi dòng snapshot/grad.
    // Huấn luyện đã lưu ngay sau kernel cuối, khi vùng session còn sống.
    match (output.train, &prepared.checkpoint_save) {
        (Some(out), _) => report.push_str(&out.saved?),
        (None, Some(save)) => {
            report.push_str(&save_checkpoint(prepared, save, arena, Vec::new())?);
        }
        (None, None) => {}
    }
    // Dòng tokens của vòng decode (`<output>: [...]`) là dòng cuối báo cáo, sau
    // snapshot của bước cuối (và dòng checkpoint saved nếu có); dòng của `KvCache`
    // đứng ngay trước nó.
    report.push_str(cache_line.as_deref().unwrap_or_default());
    if let (Some(decode), Some(ids)) = (&prepared.infer_decode, &output.decode_tokens) {
        report.push_str(&tokens_line(&decode.output_name, ids));
    }
    Ok(report)
}

/// Thêm dump pool vào lỗi dừng phiên; lỗi khác trả nguyên.
fn with_dump(failure: DriverFailure, pool: &PagedPool) -> DriverFailure {
    if failure.stops_session {
        append_dump(failure, pool)
    } else {
        failure
    }
}

/// Vai trò của một tensor chỉ số trong các paged op.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PagedIndexRole {
    BlockTable,
    TokSeq,
    TokPos,
    CtxLen,
}

/// Giá trị [`fill_inputs`] đặt vào tensor không có nguồn (không tok, không
/// initializer, không thuộc `prewritten`). Cảnh báo của driver dùng cùng phép
/// phân loại ([`describe_stand_ins`]) nên nói đúng byte thật.
#[derive(Clone, Copy)]
enum StandIn {
    /// Mask bool của masked_fill: 1, 0, 1, 0, ...
    MaskAlternate,
    /// Chỉ số embedding hay nhãn: `flat % V`.
    VocabIndex(u64),
    /// Toán hạng chỉ số paged, giá trị theo vai trò (xem [`paged_index_roles`]).
    Paged(PagedIndexRole),
    /// Không ghi, giữ 0 của arena: đích-của-riêng-mình hoặc phi-f32.
    Zero,
    /// f32 1, 2, 3, ... theo vị trí phẳng.
    Counting,
}

impl StandIn {
    /// Mô tả trong cảnh báo của driver.
    fn label(self) -> String {
        match self {
            StandIn::Counting => "f32: 1, 2, 3, ...".to_string(),
            StandIn::MaskAlternate => "bool: 1, 0, 1, 0, ...".to_string(),
            StandIn::VocabIndex(vocab) => format!("indices: i mod {}", vocab.max(1)),
            StandIn::Paged(PagedIndexRole::BlockTable) => "block table: 0 then -1".to_string(),
            StandIn::Paged(PagedIndexRole::TokPos) => "positions: 0, 1, 2, ...".to_string(),
            StandIn::Paged(PagedIndexRole::CtxLen) => "lengths: 1, 2, 3, ...".to_string(),
            StandIn::Paged(PagedIndexRole::TokSeq) | StandIn::Zero => "zeros".to_string(),
        }
    }
}

/// Bảng tra của vòng điền arena ([`fill_inputs`]): tensor nào lấy giá trị theo
/// vai trò nào.
struct FillTables<'a> {
    embedding_vocab: HashMap<&'a str, u64>,
    /// Tensor dùng làm masked_fill mask điền pattern bool luân phiên
    /// (flat index chẵn -> 1, lẻ -> 0) trước mọi kernel: không có mẫu này
    /// mask bool giữ 0 và masked_fill sẽ là no-op im lặng.
    /// Pattern chỉ áp cho tensor có dtype bool bị masked_fill dùng làm mask;
    /// một tensor bool vừa là mask vừa là đích của compare (eq/lt) sẽ bị
    /// kernel compare ghi đè sau đó — fill chạy trước runner nên vô hại.
    masked_fill_masks: HashSet<&'a str>,
    paged_index_roles: HashMap<&'a str, PagedIndexRole>,
    tok_fills: HashMap<&'a str, &'a [i64]>,
    /// Tập tên đích (theo `dest()`) và tập tên toán hạng dựng một lần trước
    /// vòng fill: `is_dest_only` tra hai tập thay vì quét mọi lời gọi (và cấp
    /// `operand_names()` mới) cho từng tensor. Cùng ngữ nghĩa với phép quét cũ.
    dest_names: HashSet<&'a str>,
    operand_names: HashSet<&'a str>,
}

impl<'a> FillTables<'a> {
    fn of_prepared(prepared: &'a PreparedPlan) -> Self {
        let calls = &prepared.calls_snapshot;
        FillTables {
            embedding_vocab: embedding_vocab(calls),
            masked_fill_masks: calls
                .iter()
                .filter_map(|c| match c {
                    LoweredCall::MaskedFill { mask, .. } => Some(mask.as_str()),
                    _ => None,
                })
                .collect(),
            paged_index_roles: paged_index_roles(calls),
            tok_fills: tok_fills(prepared),
            dest_names: calls.iter().map(|c| c.dest()).collect(),
            operand_names: calls.iter().flat_map(|c| c.operand_names()).collect(),
        }
    }

    /// Tensor chỉ bị op ghi, không op nào đọc.
    fn is_dest_only(&self, name: &str) -> bool {
        self.dest_names.contains(name) && !self.operand_names.contains(name)
    }

    /// Mẫu vòng fill ghi cho tensor `name` dtype `dtype` khi nó không có nguồn.
    /// Thứ tự nhánh là thứ tự của vòng fill: mask, chỉ số embedding/nhãn, chỉ số
    /// paged, rồi cổng đích-của-riêng-mình/phi-f32.
    fn stand_in(&self, name: &str, dtype: DType) -> StandIn {
        if self.masked_fill_masks.contains(name) && dtype == DType::Bool {
            return StandIn::MaskAlternate;
        }
        if let Some(&vocab) = self.embedding_vocab.get(name) {
            return StandIn::VocabIndex(vocab);
        }
        if let Some(&role) = self.paged_index_roles.get(name) {
            return StandIn::Paged(role);
        }
        if self.is_dest_only(name) || dtype != DType::F32 {
            StandIn::Zero
        } else {
            StandIn::Counting
        }
    }
}

/// Mô tả byte [`fill_inputs`] đặt cho các input không có nguồn trong `names`
/// (cùng [`FillTables::stand_in`] nên không lệch với vòng fill). Một nhóm duy
/// nhất thì chỉ nêu mẫu; nhiều nhóm thì `<mẫu> for <tên, ...>` theo thứ tự
/// xuất hiện.
pub(crate) fn describe_stand_ins(prepared: &PreparedPlan, names: &[&str]) -> String {
    let tables = FillTables::of_prepared(prepared);
    // (mô tả, tên) theo thứ tự nhóm xuất hiện; `slots` tra nhóm theo mô tả.
    let mut groups: Vec<(String, Vec<&str>)> = Vec::new();
    let mut slots: HashMap<String, usize> = HashMap::new();
    for &name in names {
        let Some(&(rows, cols, dtype, _ndim)) = prepared.shapes.get(name) else {
            continue;
        };
        // Tensor rỗng không được ghi byte nào (xem `fill_inputs`).
        let label = if rows == 0 || cols == 0 {
            "no elements".to_string()
        } else {
            tables.stand_in(name, dtype).label()
        };
        let slot = *slots.entry(label.clone()).or_insert_with(|| {
            groups.push((label, Vec::new()));
            groups.len() - 1
        });
        groups[slot].1.push(name);
    }
    match groups.as_slice() {
        [(label, _)] => label.clone(),
        _ => groups
            .iter()
            .map(|(label, members)| format!("{label} for {}", members.join(", ")))
            .collect::<Vec<_>>()
            .join("; "),
    }
}

/// Số V của mẫu `flat % V` cho từng tensor chỉ số: V lấy từ lời gọi embedding
/// ĐẦU TIÊN dùng tensor đó (nhiều lời gọi dùng chung một idx với V khác nhau là
/// v1 chưa hạ — mẫu theo lời gọi đầu). `target` của cross_entropy dùng
/// chung cơ chế với số lớp C = logits.cols làm V; lowering đã chốt một tensor
/// chỉ đi với một V (embedding V hay cross_entropy C).
fn embedding_vocab(calls: &[LoweredCall]) -> HashMap<&str, u64> {
    let mut m: HashMap<&str, u64> = HashMap::new();
    for c in calls {
        match c {
            LoweredCall::Embedding {
                idx, weight_rows, ..
            } => {
                m.entry(idx.as_str()).or_insert(*weight_rows);
            }
            LoweredCall::CrossEntropy { target, cols, .. } => {
                m.entry(target.as_str()).or_insert(*cols);
            }
            _ => {}
        }
    }
    m
}

/// Mẫu chỉ số paged (mẫu của driver — không phải data loader):
/// chỉ tensor nằm ở VAI TRÒ tương ứng trong một LoweredCall paged
/// mới được điền đặc biệt (map vai trò xây tại execute, KHÔNG điền
/// mọi tensor i32): block_table := [0, -1, -1, ...] (chỉ khối 0 có
/// trang, là trang 0; -1 là "chưa ánh xạ", kernel trả
/// MLL_E_PAGE khi đọc tới), tok_seq := 0 (seq 0), tok_pos := chỉ số
/// phẳng trong tensor, ctx_len := chỉ số phẳng + 1.
/// Một tensor đóng nhiều vai trò paged khác nhau lấy vai trò xuất
/// hiện đầu tiên theo thứ tự chương trình (entry API). Ghi tường
/// minh MỌI phần tử kể cả các trường hợp 0 để đúng ở mọi offset tái
/// dùng — arena có khởi tạo 0 ở lane giữ chỗ hiện tại
/// (`AlignedArena::zeroed`) nhưng fill không dựa vào điều đó.
fn paged_index_roles(calls: &[LoweredCall]) -> HashMap<&str, PagedIndexRole> {
    let mut m: HashMap<&str, PagedIndexRole> = HashMap::new();
    for c in calls {
        match c {
            LoweredCall::PagedAttn {
                block_table,
                tok_seq,
                ctx_len,
                ..
            } => {
                m.entry(block_table.as_str())
                    .or_insert(PagedIndexRole::BlockTable);
                m.entry(tok_seq.as_str()).or_insert(PagedIndexRole::TokSeq);
                m.entry(ctx_len.as_str()).or_insert(PagedIndexRole::CtxLen);
            }
            LoweredCall::PagedKvWrite {
                block_table,
                tok_seq,
                tok_pos,
                ..
            } => {
                m.entry(block_table.as_str())
                    .or_insert(PagedIndexRole::BlockTable);
                m.entry(tok_seq.as_str()).or_insert(PagedIndexRole::TokSeq);
                m.entry(tok_pos.as_str()).or_insert(PagedIndexRole::TokPos);
            }
            _ => {}
        }
    }
    m
}

/// Ánh xạ tensor nạp từ tok -> lát token của nó (input là tok[..n-1],
/// target là tok[1..n]); độ dài lát đã khớp numel khai báo ở lowering.
fn tok_fills(prepared: &PreparedPlan) -> HashMap<&str, &[i64]> {
    let mut m: HashMap<&str, &[i64]> = HashMap::new();
    // Khối 0 (W = 1: input = tok[..n-1], target = tok[1..n] như cũ); vòng
    // huấn luyện ghi khối của từng bước trước mỗi forward (`train.rs`).
    for load in &prepared.tok_loads {
        m.insert(load.input_name.as_str(), load.block(0, false));
        m.insert(load.target_name.as_str(), load.block(0, true));
    }
    m
}

/// Điền arena đã giữ chỗ trước mọi kernel: mẫu đầu vào tất định của driver,
/// token đã nạp và khởi tạo trọng số.
///
/// Tensor dùng làm embedding idx được điền mẫu hợp lệ (flat % V, xem
/// [`embedding_vocab`]). Mọi tensor còn lại giữ mẫu f32 cũ; tensor
/// idx f32 không bao giờ vào đây vì lowering đòi idx i32/i64.
/// Ngoại lệ tok: tensor input/target của dataset được
/// nạp từ file tok ở lowering được điền ở nhánh đầu tiên trong vòng
/// fill bên dưới và `continue` ngay — không đường fill mẫu nào khác
/// chạm vào chúng (cổng f32 vốn đã bỏ qua i64, nhưng nhánh mẫu idx
/// embedding / mẫu chỉ số paged ghi 4 byte/phần tử nên phải bị loại
/// trừ tường minh theo vai trò này).
fn fill_inputs(prepared: &PreparedPlan, arena: &mut [u8], loaded: &[String]) {
    let tables = FillTables::of_prepared(prepared);
    // Ô mà `copy_into_arena` sẽ ghi đè trọn: điền mẫu hay khởi tạo vào đó là việc thừa.
    let offsets = first_offsets(&prepared.plan);
    let overwritten: HashSet<(&str, usize)> = loaded
        .iter()
        .filter_map(|name| offsets.get(name.as_str()).map(|&at| (name.as_str(), at)))
        .collect();
    for t in &prepared.plan.tensors {
        let Some(&(rows, cols, fill_dtype, _ndim)) = prepared.shapes.get(&t.name) else {
            continue;
        };
        // Tensor rỗng không có byte nào để điền; vòng `0..rows` khi `cols = 0`
        // lặp theo số hàng khai báo (tới i64::MAX) và treo.
        if rows == 0 || cols == 0 {
            continue;
        }
        let base = t.offset_bytes as usize;
        let name = t.name.as_str();
        if overwritten.contains(&(name, base)) {
            continue;
        }
        // Tensor nạp từ tok: ghi i64 hàng-chính và bỏ qua MỌI đường fill
        // mẫu còn lại (nhánh tok đứng đầu vòng fill; xem ghi chú hàm).
        if let Some(&slice) = tables.tok_fills.get(name) {
            debug_assert_eq!(
                slice.len() as u64,
                rows * cols,
                "tok fill slice must match declared numel (validated at lowering)"
            );
            for (flat, &v) in slice.iter().enumerate() {
                let at = base + flat * 8;
                arena[at..at + 8].copy_from_slice(&v.to_ne_bytes());
            }
            continue;
        }
        // Khởi tạo trọng số: thay mẫu 1, 2, 3...; tensor có trong
        // checkpoint đã bỏ qua ở trên nên giá trị nạp vẫn thắng.
        if let Some(init) = prepared.weight_inits.get(name) {
            fill_weight_init(arena, base, rows.saturating_mul(cols), fill_dtype, init);
            continue;
        }
        // Quy tắc khoảng sống hẹp (xem `prepare::extend_liveness`): tensor bị op ghi
        // trước mọi lần đọc không được điền mẫu (op sinh ra nó ghi đủ vùng
        // trước khi ai đọc), vì vùng của nó có thể dùng chung với input đã
        // hết sống. Tập rỗng khi chương trình giữ quy tắc cũ.
        if prepared.prewritten.contains(name) {
            continue;
        }
        // Phần còn lại theo mẫu của [`FillTables::stand_in`]: idx/weight nằm
        // trong operand_names nên không bao giờ dest-only; nhánh mẫu idx đứng
        // trước cổng f32 để mẫu idx hợp lệ được ghi.
        match tables.stand_in(name, fill_dtype) {
            // Mask của masked_fill: byte pattern 1,0,1,0... (1 byte/phần tử)
            // ghi TRƯỚC cổng bỏ qua tensor phi-f32, bất kể vai trò dest-only
            // (một mask thuần khai báo không có call nào ghi vào nó).
            StandIn::MaskAlternate => {
                for flat in 0..rows * cols {
                    let at = base + flat as usize;
                    arena[at] = if flat % 2 == 0 { 1 } else { 0 };
                }
            }
            StandIn::VocabIndex(vocab) => {
                fill_vocab_index(arena, base, rows * cols, fill_dtype, vocab)
            }
            // Toán hạng chỉ số paged: điền theo vai trò đã map, ghi tường
            // minh mọi phần tử (xem `paged_index_roles`). Nhánh này đứng trước
            // cổng dest-only/phi-f32 vì các tensor này là i32 thuần đầu vào mẫu;
            // tensor f32 paged (q/k_new/v_new) vẫn đi pattern f32 cũ qua
            // operand_names.
            StandIn::Paged(role) => fill_paged_index(arena, base, rows * cols, role),
            StandIn::Counting => {
                for r in 0..rows {
                    for c in 0..cols {
                        let v = (r * cols + c + 1) as f32;
                        let at = base + ((r * cols + c) * 4) as usize;
                        arena[at..at + 4].copy_from_slice(&v.to_ne_bytes());
                    }
                }
            }
            StandIn::Zero => {}
        }
    }
}

/// Điền `flat % vocab` vào tensor chỉ số i64 hoặc i32.
fn fill_vocab_index(arena: &mut [u8], base: usize, numel: u64, dtype: DType, vocab: u64) {
    let vocab = vocab.max(1);
    if dtype == DType::I64 {
        for flat in 0..numel {
            let v = (flat % vocab) as i64;
            let at = base + (flat * 8) as usize;
            arena[at..at + 8].copy_from_slice(&v.to_ne_bytes());
        }
    } else {
        for flat in 0..numel {
            let v = (flat % vocab) as i32;
            let at = base + (flat * 4) as usize;
            arena[at..at + 4].copy_from_slice(&v.to_ne_bytes());
        }
    }
}

/// Điền tensor chỉ số paged theo vai trò (giá trị ở [`paged_index_roles`]).
fn fill_paged_index(arena: &mut [u8], base: usize, numel: u64, role: PagedIndexRole) {
    for flat in 0..numel {
        let v: i32 = match role {
            // `block_table` một sequence (rows == 1): khối 0 là `flat` 0.
            PagedIndexRole::BlockTable if flat == 0 => 0,
            PagedIndexRole::BlockTable => -1,
            PagedIndexRole::TokSeq => 0,
            PagedIndexRole::TokPos => flat as i32,
            PagedIndexRole::CtxLen => (flat + 1) as i32,
        };
        let at = base + (flat * 4) as usize;
        arena[at..at + 4].copy_from_slice(&v.to_ne_bytes());
    }
}

/// Kết quả của [`fill_and_load`]; rỗng khi chương trình không nạp checkpoint.
#[derive(Default)]
struct LoadedCheckpoint {
    /// Số tensor đã nạp, gồm cả state optimizer (dòng `checkpoint loaded`).
    tensor_count: Option<usize>,
    /// State optimizer của các tham số được nạp, cho [`train::run`].
    optim: Option<train::OptimLoad>,
}

/// Một tensor phải có trong file: (tên trong file, dtype, shape).
type ExpectedTensor = (String, DType, Vec<i64>);

/// Điền arena rồi nạp checkpoint: tensor được nạp không qua vòng fill
/// mẫu/tok/embedding/paged, giá trị của file là giá trị duy nhất được ghi vào ô của nó.
/// Chạy TRƯỚC mọi runner,
/// tại điểm arena đã cấp phát và offset từng tensor đã chốt trong
/// plan. Expected là mọi tensor của khối chứa lệnh trong bảng shapes tại
/// prepare (gồm cả đích do lowering tự chèn) theo thứ tự `order`;
/// `select_views` đảm bảo data khớp đúng shape x elem nên chép thẳng vào
/// slot.
/// Tensor có trong file nhưng không có trong expected bị bỏ qua như
/// `select_views` đã định nghĩa. Lỗi mang nguyên diagnostic của
/// `CheckpointError` (D-0406, stops=true) và dừng trước runner.
/// Có danh sách tên: expected chỉ gồm các tên đó theo thứ tự
/// danh sách (prepare đã kiểm mỗi tên có slot). Có optimizer thì state
/// của các tham số được nạp đọc từ cùng file (`train::read_optimizer_state`)
/// và chép vào vùng session ở đầu vòng huấn luyện; không có optimizer thì
/// tensor `optim.*` trong file bị bỏ qua như mọi tensor không được hỏi.
fn fill_and_load(
    prepared: &PreparedPlan,
    arena: &mut [u8],
) -> Result<LoadedCheckpoint, DriverFailure> {
    let Some(load) = &prepared.checkpoint_load else {
        fill_inputs(prepared, arena, &[]);
        return Ok(LoadedCheckpoint::default());
    };
    // Không danh sách: mọi biến của khối chứa lệnh; phiên bản gán lại
    // không nạp từ file.
    let selected: Vec<String> = match &load.names {
        Some(names) => names.clone(),
        None => prepared
            .order
            .iter()
            .filter(|name| !versions::is_versioned(name) && load.covers(name))
            .cloned()
            .collect(),
    };
    let load_failure = |e: CheckpointError| in_checkpoint(&load.resolved, checkpoint_failure(e));
    // `file` và `loaded` mượn `bytes`: dữ liệu chỉ được chép một lần, vào arena.
    let bytes = read_checkpoint_bytes(&load.resolved).map_err(load_failure)?;
    let file = parse_checkpoint(&bytes).map_err(load_failure)?;
    // `targets` là tên nội bộ (slot arena), `expected` mang tên trong file;
    // `select_views` trả đúng thứ tự `expected` nên hai dãy khớp nhau.
    let (targets, expected) = expected_tensors(prepared, load, &selected, &file);
    let loaded = select_views(&file, &expected).map_err(load_failure)?;
    let mut optim: Option<train::OptimLoad> = None;
    if let Some(train_plan) = &prepared.train {
        optim = train::read_optimizer_state(train_plan, &file)
            .map_err(|f| in_checkpoint(&load.resolved, f))?;
    }
    fill_inputs(prepared, arena, &targets);
    copy_into_arena(&prepared.plan, arena, &targets, &loaded)?;
    let optim_count = optim.as_ref().map_or(0, train::OptimLoad::tensor_count);
    Ok(LoadedCheckpoint {
        tensor_count: Some(loaded.len() + optim_count),
        optim,
    })
}

/// Tensor phải nạp theo thứ tự `selected`: tên nội bộ và mục tra trong `file`,
/// hai dãy cùng độ dài.
///
/// Dạng không tên: chỉ bắt buộc tensor được đọc trước (hoặc
/// cùng op với) lần ghi đầu hay không bao giờ bị ghi; tensor do chương
/// trình tính (ghi trước mọi lần đọc) nạp khi có trong file, cùng kiểm
/// dtype/shape, thiếu thì bỏ qua. Dạng có tên giữ nguyên: mọi tên bắt buộc.
fn expected_tensors(
    prepared: &PreparedPlan,
    load: &CheckpointIo,
    selected: &[String],
    file: &[CheckpointView<'_>],
) -> (Vec<String>, Vec<ExpectedTensor>) {
    let mut first_read: HashMap<&str, usize> = HashMap::new();
    let mut first_write: HashMap<&str, usize> = HashMap::new();
    if load.names.is_none() {
        for (i, c) in prepared.calls_snapshot.iter().enumerate() {
            for n in c.operand_names() {
                first_read.entry(n).or_insert(i);
            }
            for n in c.written_names().into_iter().flatten() {
                first_write.entry(n).or_insert(i);
            }
        }
    }
    let computed = |name: &str| {
        let r = first_read.get(name).copied().unwrap_or(usize::MAX);
        first_write.get(name).is_some_and(|&w| w < r)
    };
    checkpoint_expected(selected, &prepared.shapes, &prepared.row_vectors)
        .into_iter()
        .filter_map(|(name, dtype, shape)| {
            let shown = versions::display(&name).into_owned();
            let wanted =
                load.names.is_some() || !computed(&name) || file.iter().any(|t| t.name == shown);
            wanted.then_some((name, (shown, dtype, shape)))
        })
        .unzip()
}

/// Chép từng tensor đã nạp vào ô arena của tên nội bộ cùng vị trí trong
/// `targets`.
fn copy_into_arena(
    plan: &StepPlan,
    arena: &mut [u8],
    targets: &[String],
    loaded: &[&CheckpointView<'_>],
) -> Result<(), DriverFailure> {
    let offsets = first_offsets(plan);
    for (target, tensor) in targets.iter().zip(loaded) {
        let offset = offsets.get(target.as_str()).copied().ok_or_else(|| {
            unsupported(format!(
                "checkpoint tensor {} has no arena slot",
                tensor.name
            ))
        })?;
        let end = offset.checked_add(tensor.data.len()).ok_or_else(|| {
            unsupported(format!(
                "checkpoint tensor {} arena range overflows",
                tensor.name
            ))
        })?;
        let dst = arena.get_mut(offset..end).ok_or_else(|| {
            unsupported(format!(
                "checkpoint tensor {} arena range [{offset}, {end}) is outside the arena",
                tensor.name
            ))
        })?;
        dst.copy_from_slice(&tensor.data);
    }
    Ok(())
}

/// Lỗi kernel thật qua dispatcher: out và a dùng chung buffer nên
/// kernel trả MLL_E_ALIAS (X-0231, không dừng session). Đây là
/// đường lỗi giữa bước: vẫn trả vùng đúng thứ tự.
#[cfg(feature = "fault-injection")]
fn injected_kernel_failure(forbidden: &[(usize, usize)]) -> DriverFailure {
    use mll_backend_cpu::dispatch::dispatch_matmul_checked;
    use mll_backend_cpu::ffi::MllTensor;
    let mut shared = [0f32; 6];
    let shape = [2, 3, 0, 0, 0, 0, 0, 0];
    let stride = [3, 1, 0, 0, 0, 0, 0, 0];
    let make = |ptr: *mut f32| MllTensor {
        data: ptr as *mut c_void,
        dtype: 2,
        ndim: 2,
        shape,
        stride,
    };
    let a_desc = make(shared.as_mut_ptr());
    let out_desc = MllTensor {
        data: shared.as_mut_ptr() as *mut c_void,
        dtype: 2,
        ndim: 2,
        shape: [2, 2, 0, 0, 0, 0, 0, 0],
        stride: [2, 1, 0, 0, 0, 0, 0, 0],
    };
    let mut b_buf = [1.0f32; 6];
    let b_desc = MllTensor {
        data: b_buf.as_mut_ptr() as *mut c_void,
        dtype: 2,
        ndim: 2,
        shape: [3, 2, 0, 0, 0, 0, 0, 0],
        stride: [2, 1, 0, 0, 0, 0, 0, 0],
    };
    // Descriptor của ca tiêm nằm trên stack của driver, ngoài arena
    // một cách cấu trúc; vẫn truyền khoảng cấm thật của arena để
    // cổng khoảng cấm kiểm đúng danh sách như đường chạy thường.
    let result = unsafe {
        dispatch_matmul_checked(
            &out_desc,
            &a_desc,
            &b_desc,
            forbidden,
            std::ptr::null_mut(),
            0,
        )
    };
    driver_failure_from_dispatch(result.expect_err("aliased out/a must be rejected by kernel"))
}

/// Báo cáo của vòng huấn luyện, đưa ra stdout sau mỗi bước. stdout hỏng (pipe đã
/// đóng) không dừng huấn luyện: phần chưa in ở lại `pending`, checkpoint vẫn được
/// lưu, và `real_main` báo lỗi khi in phần còn lại.
struct LiveReport<'a> {
    pending: &'a mut String,
    broken: bool,
}

impl LiveReport<'_> {
    fn print(&mut self, lines: &str) {
        use std::io::Write as _;
        self.pending.push_str(lines);
        if self.broken {
            return;
        }
        let mut stdout = std::io::stdout().lock();
        let printed = stdout
            .write_all(versions::display(self.pending).as_bytes())
            .and_then(|()| stdout.flush());
        match printed {
            Ok(()) => self.pending.clear(),
            Err(_) => self.broken = true,
        }
    }
}

/// Phần đầu báo cáo, đứng trước mọi dòng snapshot (input sample, checkpoint
/// loaded, prompt): chỉ phụ thuộc dữ liệu đã có trước vòng chạy.
fn report_head(prepared: &PreparedPlan, loaded_tensors: Option<usize>) -> String {
    let mut report = String::new();
    // `try_reserve` hỏng thì bỏ qua và để String tự nới như cũ, không đổi
    // hành vi.
    let _ = report.try_reserve(report_size_hint(&prepared.calls_snapshot));
    if prepared.tok_loads.is_empty() {
        report.push_str(if prepared.driver_filled_inputs().is_empty() {
            "input sample: none (every input has an initial or loaded value)\n"
        } else {
            "input sample: driver-filled deterministic pattern\n"
        });
    } else {
        for load in &prepared.tok_loads {
            if load.batches > 1 {
                report.push_str(&format!(
                    "input sample: tok loader ({}, {} tokens, {} batches)\n",
                    load.source,
                    load.tokens.len(),
                    load.batches
                ));
            } else {
                report.push_str(&format!(
                    "input sample: tok loader ({}, {} tokens)\n",
                    load.source,
                    load.tokens.len()
                ));
            }
        }
    }
    // Dòng checkpoint loaded ngay sau dòng input sample, trước mọi
    // dòng snapshot; cả hai lệnh load+save cùng có mặt thì thứ
    // tự này cố định với dòng save ở cuối báo cáo.
    if let (Some(load), Some(count)) = (&prepared.checkpoint_load, loaded_tensors) {
        report.push_str(&format!(
            "checkpoint loaded ({}, {} tensors)\n",
            load.source, count
        ));
    }
    // Dòng prompt của vòng decode khi prompt của cổng input được đọc,
    // trước mọi dòng snapshot.
    if let Some(decode) = &prepared.infer_decode
        && let Some(prompt) = &decode.prompt
    {
        report.push_str(&tokens_line(&decode.input_name, prompt));
    }
    report
}

/// Ước lượng cỡ báo cáo: khoảng 8 byte mỗi phần tử in ra cộng phần đầu dòng.
/// Chỉ là gợi ý, kẹp ở `REPORT_RESERVE_CAP` để không giữ trước vùng ảo
/// lớn cho chương trình in rất nhiều.
fn report_size_hint(calls: &[LoweredCall]) -> usize {
    const REPORT_RESERVE_CAP: u64 = 256 << 20;
    // Ba số trần của ước lượng: đệm gốc, byte mỗi phần tử, byte mỗi dòng.
    const REPORT_BASE_BYTES: u64 = 4096;
    const REPORT_BYTES_PER_ELEM: u64 = 8;
    const REPORT_BYTES_PER_LINE: u64 = 128;
    let report_estimate = calls.iter().fold(REPORT_BASE_BYTES, |acc, c| {
        let numel = c.out_rows().saturating_mul(c.out_cols());
        let dests = if matches!(c, LoweredCall::Topk { .. }) {
            2
        } else {
            1
        };
        acc.saturating_add(
            numel
                .saturating_mul(REPORT_BYTES_PER_ELEM)
                .saturating_add(REPORT_BYTES_PER_LINE)
                .saturating_mul(dests),
        )
    });
    report_estimate.min(REPORT_RESERVE_CAP) as usize
}

/// Arena step trong khoảng runner forward (aliasing): `base` lấy sau
/// lần truy cập trực tiếp cuối vào arena (vòng fill, nạp checkpoint) và chỉ hợp
/// lệ tới lần truy cập trực tiếp kế tiếp. Trong khoảng đó mọi đọc/ghi arena
/// đều đi qua `base` (kể cả callback snapshot, vòng huấn luyện và vòng decode);
/// backward lấy lại con trỏ trước khi dùng.
#[derive(Clone, Copy)]
struct StepArena {
    base: *mut c_void,
    len: usize,
}

impl StepArena {
    fn of(arena: &mut [u8]) -> Self {
        let len = arena.len();
        StepArena {
            base: arena.as_mut_ptr() as *mut c_void,
            len,
        }
    }

    /// Khoảng (địa chỉ, số byte) của arena, cho danh sách khoảng cấm.
    fn range(self) -> (usize, usize) {
        (self.base as usize, self.len)
    }
}

/// Tài nguyên của runner, tạo một lần trước lần forward đầu. Trường giải phóng
/// theo thứ tự khai báo: scratch của vòng, pool KV, rồi thread pool.
struct RunnerResources {
    /// Scratch dùng chung cho mọi bước của vòng huấn luyện hoặc vòng decode;
    /// `None` thì runner tự cấp ở mỗi lần chạy.
    loop_scratch: Option<AlignedArena>,
    /// PoolMemory thật chỉ tạo khi chương trình có ít nhất một paged op
    /// (paged_pool_len > 0 đã tính ở prepare từ đúng các op đó) để các
    /// chương trình cũ không trả giá.
    pool_memory: Option<PoolMemory>,
    /// Xem [`wants_thread_pool`]. `run_step` nhận thread pool độc lập với
    /// PoolMemory paged.
    thread_pool: Option<ThreadPool>,
    /// Khoảng cấm cho mọi lời gọi kernel của lần chạy này: chính vùng
    /// arena step đã giữ chỗ, thêm khoảng view của pool khi có paged op
    /// (như doc của runner paged): phép kiểm cấm chỉ so địa chỉ
    /// struct descriptor (nằm trên stack của runner) nên việc truyền
    /// khoảng pool vẫn qua đúng như wrapper đã chứng minh, còn
    /// alias vật lý data của kv_cache với toán hạng arena do
    /// PoolMemory::check_call trong wrapper checked lo (X-0230).
    forbidden_base: Vec<(usize, usize)>,
    /// `forbidden_base` cộng khoảng của `loop_scratch`: khoảng cấm của forward.
    forbidden_forward: Vec<(usize, usize)>,
}

impl RunnerResources {
    /// Lỗi tạo pool map thành DriverFailure typed, không panic.
    fn open(
        prepared: &PreparedPlan,
        bindings: &[TensorBinding],
        step: StepArena,
    ) -> Result<Self, DriverFailure> {
        let thread_pool =
            // Không tạo được luồng nào (giới hạn của hệ thống) thì chạy tuần tự.
            wants_thread_pool(prepared)
                .then(|| ThreadPool::try_new(prepared.threads.unwrap_or(0)))
                .flatten();
        let pool_memory: Option<PoolMemory> = if prepared.paged_pool_len > 0 {
            Some(PoolMemory::create(prepared.paged_pool_len).map_err(pool_memory_failure)?)
        } else {
            None
        };
        let mut forbidden_base = vec![step.range()];
        if let Some(pool) = &pool_memory {
            let view0 = pool.views().first().ok_or_else(|| {
                DriverFailure::unregistered("paged pool memory has no views", false)
            })?;
            forbidden_base.push((view0.vaddr, view0.len));
        }
        // Vòng huấn luyện hoặc vòng decode: cấp scratch của runner một lần trước
        // vòng, đúng cỡ `run_step` tự cấp (`run_step_scratch_bytes`), căn 64, và
        // truyền cho mọi bước thay vì để runner cấp và xóa mỗi bước. Khoảng của
        // nó vào khoảng cấm của forward như arena và view pool. Chạy một lần giữ
        // đường cũ (ws null, runner tự cấp đúng cỡ này). Không cấp được thì cũng
        // giữ đường cũ, để runner báo đúng lỗi như trước.
        // SAFETY: step.base trỏ arena sống, ít nhất s_step_bytes; bindings mô tả
        // đúng arena; hàm chỉ dựng descriptor và hỏi workspace.
        let scratch_len = unsafe {
            run_step_scratch_bytes(&prepared.plan, bindings, step.base, pool_memory.as_ref())
        };
        recheck_scratch_budget(prepared, scratch_len)?;
        let mut loop_scratch: Option<AlignedArena> = None;
        let mut forbidden_forward = forbidden_base.clone();
        if has_step_loop(prepared)
            && let Some(mut region) = AlignedArena::zeroed(scratch_len, 64)
        {
            forbidden_forward.push((region.as_mut_ptr() as usize, scratch_len));
            loop_scratch = Some(region);
        }
        Ok(RunnerResources {
            loop_scratch,
            pool_memory,
            thread_pool,
            forbidden_base,
            forbidden_forward,
        })
    }
}

/// Chương trình chạy plan nhiều lần: vòng huấn luyện hoặc vòng decode.
fn has_step_loop(prepared: &PreparedPlan) -> bool {
    prepared.train.is_some() || prepared.infer_decode.is_some()
}

/// Thread pool: chỉ tạo khi chương
/// trình có binary op đủ lớn để đường song song trong runner có
/// thể kích hoạt (ngưỡng phần tử của dispatch_binary_parallel tự
/// lo khi gọi); chương trình không binary lớn giữ nguyên đường cũ
/// không trả giá tạo luồng.
fn wants_thread_pool(prepared: &PreparedPlan) -> bool {
    prepared.threads != Some(1)
        && prepared.calls_snapshot.iter().any(|c| {
            matches!(c, LoweredCall::Binary { .. })
                && c.out_rows().saturating_mul(c.out_cols()) >= 65536
        })
}

/// Cỡ scratch của runner nằm trong ngân sách: prepare đã cộng
/// `prepared.runner_scratch_bytes` (dò trên plan chính; 0 khi prepare không
/// dò được, xem `runner_scratch_probe`). Cỡ thật (pool thật, executor AVX2
/// đã tạo) lớn hơn phần đã tính thì kiểm lại ngân sách với cỡ thật trước
/// bước đầu (R-0110 khi vượt): phần được tính không nhỏ hơn phần cấp, ở cả
/// vòng lặp lẫn chạy một lần. Đoạn plan của vòng decode là tập con op của
/// `plan` (cùng copy quanh matmul) nên không cần scratch lớn hơn.
fn recheck_scratch_budget(
    prepared: &PreparedPlan,
    scratch_len: usize,
) -> Result<(), DriverFailure> {
    let scratch_need = u64::try_from(scratch_len).unwrap_or(u64::MAX);
    if scratch_need > prepared.runner_scratch_bytes {
        let mut blocks = prepared.blocks;
        blocks.scratch_bytes = blocks
            .scratch_bytes
            .saturating_sub(prepared.runner_scratch_bytes)
            .saturating_add(scratch_need);
        check_budget(&prepared.budget_config, &blocks).map_err(|e| budget_failure(&e))?;
    }
    Ok(())
}

/// Các dòng snapshot của forward: giá trị từng đích in ngay khi op của nó xong,
/// vì arena có thể bị op sau ghi đè (tái định nghĩa đích hoặc tái
/// dùng offset đã hết sống), nên đọc ở cuối chương trình sẽ cho giá trị sai cho
/// các dòng trước.
struct Snapshot<'a> {
    prepared: &'a PreparedPlan,
    /// Tên -> offset của tensor đầu tiên cùng tên trong plan, dựng một lần
    /// thay cho `plan.tensors.iter().find` ở mỗi callback.
    tensor_offsets: HashMap<&'a str, usize>,
    /// Callback ghi thẳng từng dòng vào đây, không qua `String` trung gian theo
    /// hàng/dòng.
    text: String,
    /// Số dòng snapshot callback đã ghi trong lần forward gần nhất (cho phép
    /// kiểm đếm dòng ở debug).
    lines: usize,
    /// Bước chưa chắc được in (thân decode mang trạng thái có `eos`: chỉ biết
    /// bước dừng sau khi nó chạy xong): callback chỉ chép byte thô,
    /// [`Snapshot::flush`] định dạng khi giữ bước đó. Định dạng ở mỗi token đắt
    /// hơn chép rất nhiều.
    defer: bool,
    pending: Vec<Pending>,
    /// Byte thô của các dòng đang hoãn, giữ dung lượng qua các bước.
    raw: Vec<u8>,
}

/// Một dòng snapshot đang hoãn định dạng.
enum Pending {
    /// `kv_cache = paged_kv_write(...)`: không có phần số để đọc.
    Cache { op_index: u32 },
    Value {
        op_index: u32,
        /// Dòng `indices` của topk (dòng còn lại là dòng thường của call).
        indices: bool,
        /// Vị trí đầu trong [`Snapshot::raw`].
        at: usize,
        rows: u64,
        cols: u64,
        dtype: DType,
    },
}

/// Một dòng giá trị: đầu dòng theo call, phần số giải từ `buf` tại `base`, đuôi.
/// Callback values của topk in qua write_report_head như mọi op; callback
/// indices in dòng thứ hai cùng khuôn với k thô. Phần số decode theo
/// shape/dtype của indices (out shape [R, k], dtype i64 qua nhánh DType::I64
/// sẵn có). Dòng dựng thẳng vào `report`.
#[allow(clippy::too_many_arguments)]
fn write_value_line(
    report: &mut String,
    call: &LoweredCall,
    indices_line: bool,
    buf: &[u8],
    base: usize,
    rows: u64,
    cols: u64,
    dtype: DType,
) {
    let tail = match call {
        LoweredCall::Topk { indices, x, k, .. } if indices_line => {
            use std::fmt::Write as _;
            let _ = write!(report, "{indices} = topk({x}, {k}): [");
            "]\n"
        }
        _ => call.write_report_head(report),
    };
    dump_rows_into(report, buf, base, rows, cols, dtype);
    report.push_str(tail);
}

impl Snapshot<'_> {
    /// Vòng huấn luyện xoá snapshot trước mỗi forward, chỉ giữ của bước cuối.
    fn clear(&mut self) {
        self.text.clear();
        self.lines = 0;
        self.discard();
    }

    /// Bỏ các dòng đang hoãn.
    fn discard(&mut self) {
        self.pending.clear();
        self.raw.clear();
    }

    /// Định dạng các dòng đang hoãn, theo đúng thứ tự callback.
    fn flush(&mut self) {
        let calls = &self.prepared.calls_snapshot;
        for line in self.pending.drain(..) {
            match line {
                Pending::Cache { op_index } => {
                    let tail = calls[op_index as usize].write_report_head(&mut self.text);
                    self.text.push_str(tail);
                }
                Pending::Value {
                    op_index,
                    indices,
                    at,
                    rows,
                    cols,
                    dtype,
                } => write_value_line(
                    &mut self.text,
                    &calls[op_index as usize],
                    indices,
                    &self.raw,
                    at,
                    rows,
                    cols,
                    dtype,
                ),
            }
            self.lines += 1;
        }
        self.raw.clear();
    }

    /// Độ dài và số dòng hiện tại, để [`Snapshot::rewind`] cắt về đúng chỗ này.
    fn mark(&self) -> (usize, usize) {
        (self.text.len(), self.lines)
    }

    fn rewind(&mut self, (len, lines): (usize, usize)) {
        self.text.truncate(len);
        self.lines = lines;
        self.discard();
    }

    /// Callback `on_op_done` của runner, chạy giữa hai op; `step` là arena mà
    /// runner đang chạy trên đó.
    fn op_done(&mut self, step: StepArena, op_index: u32, dest_name: &str) {
        let prepared = self.prepared;
        let calls = &prepared.calls_snapshot;
        // KvWrite ngoại lệ: runner gọi callback MỘT lần
        // cho op_index của paged_kv_write với tên tổng hợp
        // "kv_cache" (không có arena output nên không có tensor
        // nào để decode). Tìm đúng PagedKvWrite call tại
        // op_index đó và in dòng `kv_cache = paged_kv_write(...)`
        // qua đầu + đuôi của write_report_head với phần số rỗng
        // (`: []`) — đúng một dòng cho một call, như
        // mọi op khác. Tên "kv_cache" là tên dành riêng của
        // callback này; một tensor thật cùng tên
        // ở op khác vẫn đi đường thường vì op_index của nó
        // không trỏ tới PagedKvWrite.
        // Chỉ chặn khi call tại op_index này ĐÍCH THỰC là
        // PagedKvWrite. Tensor thật tên "kv_cache" là dest của op khác
        // (khác op_index) phải đi đường thường bên dưới — trước đây
        // return vô điều kiện làm mất dòng snapshot của nó (debug
        // panic ở assert đếm dòng, release thiếu dòng báo cáo).
        if dest_name == "kv_cache"
            && matches!(
                calls.get(op_index as usize),
                Some(LoweredCall::PagedKvWrite { .. })
            )
        {
            if self.defer {
                self.pending.push(Pending::Cache { op_index });
                return;
            }
            let tail = calls[op_index as usize].write_report_head(&mut self.text);
            self.text.push_str(tail);
            self.lines += 1;
            return;
        }
        // Topk ngoại lệ: runner gọi callback HAI lần cho cùng
        // op_index — trước `values` (== dest()) rồi `indices`
        // (chốt ở dispatch.rs) — nên chấp nhận cả
        // tên indices của một Topk call tại op này, không chỉ
        // dest(); mọi op khác chỉ khớp đúng dest() như cũ.
        let Some(call) = calls.get(op_index as usize).filter(|c| {
            c.dest() == dest_name
                || matches!(c, LoweredCall::Topk { indices, .. } if indices == dest_name)
        }) else {
            return;
        };
        let Some(&base) = self.tensor_offsets.get(dest_name) else {
            return;
        };
        let (rows, cols) = (call.out_rows(), call.out_cols());
        let dest_dtype = prepared
            .shapes
            .get(dest_name)
            .map(|&(_, _, d, _)| d)
            .unwrap_or(DType::F32);
        // Định dạng theo dtype đích qua helper chung với
        // đường grad: f32/bf16/f16 một chữ số thập phân
        // sau khi giải mã về f32; i32/i64 nguyên; bool/i8 0/1.
        // Đọc qua view dựng lại từ `step.base` ở mỗi lần
        // gọi, không giữ tham chiếu `arena` từ trước vòng chạy:
        // runner ghi arena qua `step.base` giữa các lần gọi nên một
        // `&[u8]` giữ từ trước sẽ bị vô hiệu theo Stacked/Tree Borrows.
        // SAFETY: step.base = arena.as_mut_ptr() trỏ step.len byte
        // còn sống suốt lời gọi runner; callback chạy giữa hai op
        // nên không có ghi đồng thời; view chỉ sống trong lời gọi này.
        let arena_view: &[u8] =
            unsafe { std::slice::from_raw_parts(step.base as *const u8, step.len) };
        let indices_line =
            matches!(call, LoweredCall::Topk { indices, .. } if indices == dest_name);
        if self.defer {
            // `--no-tensors` in `...` thay giá trị: không cần chép.
            let len = if crate::HIDE_TENSORS.load(std::sync::atomic::Ordering::Relaxed) {
                0
            } else {
                (rows * cols) as usize * dest_dtype.size_bytes()
            };
            let at = self.raw.len();
            self.raw.extend_from_slice(&arena_view[base..base + len]);
            self.pending.push(Pending::Value {
                op_index,
                indices: indices_line,
                at,
                rows,
                cols,
                dtype: dest_dtype,
            });
            return;
        }
        write_value_line(
            &mut self.text,
            call,
            indices_line,
            arena_view,
            base,
            rows,
            cols,
            dest_dtype,
        );
        self.lines += 1;
    }
}

/// Chủ của từng trang pool KV theo các `paged_kv_write` đã chạy.
/// Mọi bảng trang chung một pool, còn kernel chỉ thấy bảng của
/// lời gọi đang chạy: hai `block_table` khác nhau cùng trỏ một trang thì lời gọi sau đè KV
/// của bảng trước, mà mỗi bảng riêng vẫn đơn ánh nên kernel không chối được.
///
/// - Một bảng là một biến: bỏ số phiên bản (gán lại cùng tên vẫn là một bảng), giữ dấu
///   khối (cùng tên ở hai khối `train`/`infer` là hai bảng).
/// - Trang gồm mọi mục trong `[0, P)` của bảng lúc nó được ghi, kể cả mục không token nào
///   dùng, và cộng dồn qua mọi lượt chạy plan. Mục âm hay ngoài pool không phải trang
///   (kernel chối nếu có token dùng tới).
/// - Bảng chỉ `paged_attention` đọc không vào đây: đọc chung trang là hợp lệ.
/// - Bảng của `KvCache` không vào đây: vòng decode cấp cho mỗi cache một dãy trang
///   riêng (`kv_cache.rs`).
struct PageOwners<'a> {
    prepared: &'a PreparedPlan,
    offsets: HashMap<&'a str, usize>,
    /// Trang -> tên bảng (nội bộ) của lời gọi ghi đầu tiên trỏ tới nó.
    owners: HashMap<u64, &'a str>,
    /// Lần đụng đầu tiên. Callback không dừng được runner nên
    /// [`StepRunner::run_plan`] lấy ra sau khi `run_step` trả về.
    conflict: Option<DriverFailure>,
}

impl<'a> PageOwners<'a> {
    /// `None` khi chương trình ghi qua nhiều nhất một bảng: không thể đụng nhau, không
    /// đặt callback và không tốn gì thêm.
    fn of_prepared(prepared: &'a PreparedPlan) -> Option<Self> {
        let written: HashSet<Cow<'a, str>> = prepared
            .calls_snapshot
            .iter()
            .filter_map(|c| match c {
                LoweredCall::PagedKvWrite {
                    block_table,
                    cache: None,
                    ..
                } => Some(versions::base(block_table)),
                _ => None,
            })
            .collect();
        (written.len() > 1).then(|| PageOwners {
            prepared,
            offsets: first_offsets(&prepared.plan),
            owners: HashMap::new(),
            conflict: None,
        })
    }

    /// Gọi trong callback sau mỗi op đã xong; `step` là arena mà runner đang chạy trên đó.
    /// Chỉ `paged_kv_write` được xét: kernel không đổi bảng của nó (chỉ đọc) và chưa op nào
    /// sau nó chạy, nên arena còn đúng nội dung bảng mà kernel đã đọc.
    fn op_done(&mut self, step: StepArena, op_index: u32) {
        if self.conflict.is_some() {
            return;
        }
        let prepared = self.prepared;
        let Some(LoweredCall::PagedKvWrite { block_table, .. }) =
            prepared.calls_snapshot.get(op_index as usize)
        else {
            return;
        };
        // SAFETY: như `Snapshot::op_done`: step.base trỏ step.len byte còn sống suốt lời
        // gọi runner, callback chạy giữa hai op nên không có ghi đồng thời, view chỉ sống
        // trong lời gọi này.
        let arena: &[u8] = unsafe { std::slice::from_raw_parts(step.base as *const u8, step.len) };
        self.conflict = self.claim(arena, block_table).err();
    }

    /// Nhận cho bảng `block_table` mọi trang nó đang trỏ; trang đã thuộc bảng khác là
    /// D-0401.
    fn claim(&mut self, arena: &[u8], block_table: &'a str) -> Result<(), DriverFailure> {
        let entries = arena_i32(arena, &self.offsets, &self.prepared.shapes, block_table)?;
        let variable = versions::base(block_table);
        for entry in entries {
            let Some(page) = u64::try_from(entry)
                .ok()
                .filter(|&p| p < self.prepared.paged_pool_pages)
            else {
                continue;
            };
            let first = *self.owners.entry(page).or_insert(block_table);
            if first != block_table && versions::base(first) != variable {
                return Err(shared_page_failure(first, block_table, page));
            }
        }
        Ok(())
    }

    fn take_conflict(&mut self) -> Option<DriverFailure> {
        self.conflict.take()
    }
}

/// D-0401 cho trang mà hai bảng trang được ghi cùng trỏ; không dừng phiên, không dump
/// (như `paged_page_failure`: bảng trang là dữ liệu của chương trình).
fn shared_page_failure(first: &str, second: &str, page: u64) -> DriverFailure {
    let (first, second) = (versions::display(first), versions::display(second));
    let tables = if first == second {
        format!("two block tables named {first} (of different train/infer blocks)")
    } else {
        format!("block tables {first} and {second}")
    };
    DriverFailure::new(
        codes::consts::D_0401,
        format!(
            "paged_kv_write: {tables} both map page {page} of the KV pool: the pool is shared, so writes through one can overwrite the KV written through the other; block tables that paged_kv_write writes through must not share pages (unassigned entries must be -1; only a table that is never written through may point at another table's pages)"
        ),
        false,
    )
}

/// Kết quả của [`StepRunner::run`] ngoài các dòng đã nối vào báo cáo.
#[derive(Default)]
struct ForwardOutput {
    train: Option<train::TrainOutput>,
    /// Các token vòng decode đã append.
    decode_tokens: Option<Vec<i64>>,
}

/// Chạy forward trên arena step với cùng binding, tài nguyên và snapshot cho mọi
/// lần chạy. Lỗi trả nguyên chẩn đoán; dump pool do [`execute_lowered`] thêm.
struct StepRunner<'a> {
    prepared: &'a PreparedPlan,
    bindings: &'a [TensorBinding],
    step: StepArena,
    resources: &'a RunnerResources,
    /// Vùng của `resources.loop_scratch`; null và 0 khi runner tự cấp scratch.
    loop_ws: *mut c_void,
    loop_ws_bytes: usize,
    snapshot: Snapshot<'a>,
    /// Sống qua mọi lượt chạy plan nên trang của bảng cộng dồn; `None` khi không cần.
    page_owners: Option<PageOwners<'a>>,
}

impl<'a> StepRunner<'a> {
    fn new(
        prepared: &'a PreparedPlan,
        bindings: &'a [TensorBinding],
        step: StepArena,
        resources: &'a mut RunnerResources,
    ) -> Self {
        let (loop_ws, loop_ws_bytes): (*mut c_void, usize) = match resources.loop_scratch.as_mut() {
            Some(region) => (region.as_mut_ptr() as *mut c_void, region.len()),
            None => (std::ptr::null_mut(), 0),
        };
        StepRunner {
            prepared,
            bindings,
            step,
            resources,
            loop_ws,
            loop_ws_bytes,
            snapshot: Snapshot {
                prepared,
                tensor_offsets: first_offsets(&prepared.plan),
                text: String::new(),
                lines: 0,
                defer: false,
                pending: Vec::new(),
                raw: Vec::new(),
            },
            page_owners: PageOwners::of_prepared(prepared),
        }
    }

    /// Chạy forward theo dạng của chương trình và nối các dòng của nó vào
    /// `report`, đang chứa phần đầu báo cáo ([`report_head`]).
    ///
    /// Có optimizer: vòng huấn luyện (`train.rs`) forward cả plan mỗi bước và
    /// dựng dòng grad, param; phần đầu báo cáo và dòng `step k: ...` ra stdout ngay
    /// khi bước xong ([`LiveReport`]). Có
    /// `sequence`: vòng decode (`decode.rs`) chạy đoạn trước, thân mỗi bước rồi
    /// đoạn sau, và trả các token đã append. Còn lại: một lần forward như trước.
    fn run(
        mut self,
        report: &mut String,
        optim_load: Option<train::OptimLoad>,
        cache_seq: Option<(&mut PagedPool, SeqHandle)>,
        #[cfg(feature = "fault-injection")] inject_update_error: bool,
    ) -> Result<ForwardOutput, DriverFailure> {
        let prepared = self.prepared;
        // Chạy plan một lần thì `snapshot` mang luôn phần đầu của `report`
        // (chuyển buffer, không cấp phát thêm) và trả lại sau forward, nên báo
        // cáo trùng byte với trước. Vòng lặp giữ snapshot riêng vì phải xoá hay
        // cắt nó giữa các bước.
        let looped = has_step_loop(prepared);
        if !looped {
            self.snapshot.text = std::mem::take(report);
        }
        let mut output = ForwardOutput::default();
        match (&prepared.train, &prepared.infer_decode) {
            (Some(train_plan), _) => {
                let trained = self.run_training(
                    train_plan,
                    optim_load,
                    &mut LiveReport {
                        pending: report,
                        broken: false,
                    },
                    #[cfg(feature = "fault-injection")]
                    inject_update_error,
                )?;
                output.train = Some(trained);
            }
            (None, Some(decode)) => {
                output.decode_tokens = Some(self.run_decode(decode, cache_seq)?);
            }
            (None, None) => self.run_plan(&prepared.plan, None, true)?,
        }
        let Snapshot { text, lines, .. } = self.snapshot;
        if looped {
            report.push_str(&text);
        } else {
            *report = text;
        }

        // Dòng input sample/checkpoint loaded đã ghi vào `report` trước vòng
        // chạy, và callback đã nối mọi dòng snapshot ngay sau chúng.
        // Snapshot đã theo đúng thứ tự thực thi (op_index tăng dần); mọi call
        // đều có snapshot vì hook chạy cho từng op đã hoàn tất thành công.
        // Đếm dòng: tổng = số LoweredCall + số Topk call — mỗi topk phát hai
        // callback liên tiếp cùng op_index (values rồi indices, xem
        // `Snapshot::op_done`) nên thêm đúng một dòng so với một call thông
        // thường. PagedKvWrite cũng phát đúng một callback (tên "kv_cache") cho
        // một LoweredCall nên KHÔNG cộng thêm — công thức giữ nguyên;
        // test chung topk+paged ghim điều này ở chế độ debug.
        let calls = &prepared.calls_snapshot;
        let topk_count = calls
            .iter()
            .filter(|c| matches!(c, LoweredCall::Topk { .. }))
            .count();
        debug_assert_eq!(lines, calls.len() + topk_count);
        Ok(output)
    }

    /// Một lần forward của `step_plan` (cả plan, hay một đoạn của vòng decode).
    /// `with_snapshot` tắt thì không dựng dòng snapshot nào (vòng lặp chỉ bật ở
    /// bước cuối). Callback luôn được truyền: nó còn ghi op cuối đã xong, để lỗi chỉ số
    /// nêu đúng op hỏng. Caller xoá hay cắt `snapshot` trước khi gọi.
    /// `ready` là `step_plan` đã chuẩn bị sẵn trên `self.bindings` và arena này;
    /// `None` thì chuẩn bị cho đúng lượt này.
    fn run_plan(
        &mut self,
        step_plan: &StepPlan,
        ready: Option<&PreparedStep<'_>>,
        with_snapshot: bool,
    ) -> Result<(), DriverFailure> {
        let step = self.step;
        // Sinh mã chỉ được bỏ ghi tensor trung gian khi không ai đọc đích của
        // từng op (dòng snapshot, trừ `--no-tensors`) và không ai đọc arena sau
        // lượt chạy ngoài các op (backward, vòng sinh token).
        let discard_unobserved = (!with_snapshot
            || crate::HIDE_TENSORS.load(std::sync::atomic::Ordering::Relaxed))
            && self.prepared.backward.is_none()
            && self.prepared.infer_decode.is_none();
        let snapshot = &mut self.snapshot;
        let page_owners = &mut self.page_owners;
        let mut last_done: Option<u32> = None;
        let mut on_op_done = |op_index: u32, dest_name: &str| {
            last_done = Some(op_index);
            if let Some(owners) = page_owners.as_mut() {
                owners.op_done(step, op_index);
            }
            if with_snapshot {
                snapshot.op_done(step, op_index, dest_name);
            }
        };
        let opts = StepRunOptions {
            pool: self.resources.pool_memory.as_ref(),
            thread_pool: self.resources.thread_pool.as_ref(),
            on_op_done: Some(&mut on_op_done),
        };
        // SAFETY: step.base trỏ arena sống suốt lời gọi; pool, thread pool và
        // callback sống tới hết lời gọi; forbidden_forward gồm arena, view của
        // pool khi có pool và scratch của vòng khi có. loop_ws (khi khác null)
        // trỏ `loop_scratch` căn 64, đủ loop_ws_bytes byte, sống lâu hơn runner
        // này và không giao vùng descriptor nào.
        let result = unsafe {
            let forbidden = &self.resources.forbidden_forward;
            match ready {
                Some(ready) => {
                    ready.set_discard_unobserved(discard_unobserved);
                    ready.run(forbidden, self.loop_ws, self.loop_ws_bytes, opts)
                }
                None => {
                    let once = PreparedStep::new(step_plan, self.bindings, step.base);
                    once.set_discard_unobserved(discard_unobserved);
                    once.run(forbidden, self.loop_ws, self.loop_ws_bytes, opts)
                }
            }
        };
        // Đụng trang xảy ra ở một op đã xong, trước mọi lỗi của op sau nó: báo trước.
        // Lỗi ở đây bỏ cả báo cáo, trước dòng in và file nào.
        if let Some(failure) = self
            .page_owners
            .as_mut()
            .and_then(PageOwners::take_conflict)
        {
            return Err(failure);
        }
        result.map_err(|e| match e {
            // Trang là dữ liệu hay bảng mặc định của driver.
            DispatchError::KernelStatus {
                status: mll_backend_cpu::ffi::MLL_E_PAGE,
                ..
            } => paged_page_failure(self.prepared),
            DispatchError::KernelStatus {
                status: mll_backend_cpu::ffi::MLL_E_INDEX,
                ..
            } => {
                // SAFETY: step.base trỏ step.len byte còn sống; runner đã trả về nên
                // không ai ghi, view chỉ sống trong nhánh này.
                let arena = unsafe { std::slice::from_raw_parts(step.base as *const u8, step.len) };
                index_error::describe(self.prepared, step_plan, self.bindings, arena, last_done)
                    .unwrap_or_else(|| driver_failure_from_dispatch(e))
            }
            other => driver_failure_from_dispatch(other),
        })
    }

    /// Vòng huấn luyện (`train.rs`): mỗi bước một forward cả plan, snapshot chỉ
    /// giữ của bước cuối.
    fn run_training(
        &mut self,
        train_plan: &train::TrainPlan,
        optim_load: Option<train::OptimLoad>,
        live: &mut LiveReport<'_>,
        #[cfg(feature = "fault-injection")] inject_update_error: bool,
    ) -> Result<train::TrainOutput, DriverFailure> {
        let (prepared, step) = (self.prepared, self.step);
        // Optimizer sửa mọi field thực nhận gradient, kể cả dữ liệu quên khai
        // `input`: nêu tên để người dùng thấy.
        let names: Vec<&str> = train_plan.param_names().collect();
        note(&versions::display(&format!(
            "trained parameters: {}",
            names.join(", ")
        )));
        if let Some(warning) = prepared.trained_load_warning() {
            note(&versions::display(&warning));
        }
        let mut save =
            |arena: &[u8], state: Vec<CheckpointView<'_>>| match &prepared.checkpoint_save {
                Some(save) => save_checkpoint(prepared, save, arena, state),
                None => Ok(String::new()),
            };
        let (bindings, resources) = (self.bindings, self.resources);
        // SAFETY: step.base trỏ arena sống hết vòng huấn luyện, không đổi địa chỉ.
        let ready = unsafe { PreparedStep::new(&prepared.plan, bindings, step.base) };
        let mut forward = |with_snapshot: bool| {
            self.snapshot.clear();
            self.run_plan(&prepared.plan, Some(&ready), with_snapshot)
        };
        // SAFETY: step.base lấy sau lần truy cập trực tiếp cuối vào arena
        // (vòng fill, nạp checkpoint); trong lời gọi arena chỉ được truy
        // cập qua nó; bindings là binding prepare dùng để dựng train_plan.
        unsafe {
            train::run(
                train_plan,
                &prepared.plan,
                bindings,
                &prepared.shapes,
                step.base,
                step.len,
                &resources.forbidden_base,
                &mut forward,
                &mut |lines| live.print(lines),
                &mut save,
                optim_load,
                #[cfg(feature = "fault-injection")]
                inject_update_error,
            )
        }
    }

    /// Vòng decode (`decode.rs`), trả các token đã append. Snapshot của đoạn
    /// trước vòng được giữ, rồi mỗi bước của thân cắt về đúng sau đoạn đó.
    fn run_decode(
        &mut self,
        decode: &InferDecode,
        cache_seq: Option<(&mut PagedPool, SeqHandle)>,
    ) -> Result<Vec<i64>, DriverFailure> {
        let (prepared, step) = (self.prepared, self.step);
        // Độ dài và số dòng của snapshot ngay trước bước đầu.
        let mut body_mark: Option<(usize, usize)> = None;
        let bindings = self.bindings;
        // Thân mang trạng thái có eos dựng snapshot ở mọi bước (chạy lại sẽ
        // cộng dồn) nhưng chỉ giữ bước dừng: hoãn định dạng tới lúc đó.
        let deferred = decode.stateful && decode.eos.is_some();
        let mut forward = |part: decode::Part,
                           step_plan: &StepPlan,
                           ready: Option<&PreparedStep<'_>>,
                           with_snapshot: bool| {
            if part == decode::Part::Step {
                let mark = *body_mark.get_or_insert_with(|| self.snapshot.mark());
                self.snapshot.rewind(mark);
            } else {
                // Đoạn chạy một lần nối sau thân: định dạng nốt bước được giữ.
                self.snapshot.flush();
            }
            self.snapshot.defer = deferred && part == decode::Part::Step;
            self.run_plan(step_plan, ready, with_snapshot)
        };
        // SAFETY: step.base lấy sau lần truy cập trực tiếp cuối vào
        // arena (vòng fill, nạp checkpoint); trong lời gọi arena chỉ
        // được truy cập qua nó.
        let tokens = unsafe {
            decode::run(
                decode,
                &prepared.plan,
                bindings,
                prepared.calls_snapshot.len(),
                step.base,
                step.len,
                cache_seq,
                &mut forward,
            )
        }?;
        self.snapshot.flush();
        Ok(tokens)
    }
}

/// Ghi checkpoint và trả dòng `checkpoint saved`: SAU khi forward
/// runner (và backward nếu có) hoàn tất thành công. Mọi tensor của khối chứa
/// lệnh trong bảng shapes tại prepare được dựng từ arena hiện tại và ghi nguyên
/// tử qua core; lỗi ghi mang nguyên diagnostic của `CheckpointError` (D-0406,
/// stops=true) và chương trình kết thúc bằng lỗi đúng mẫu các lỗi
/// execute khác (không in báo cáo).
/// Có danh sách tên: chỉ các tên đó, theo thứ tự danh sách; có
/// optimizer thì state của các tham số được lưu (`optimizer_state`) nối sau
/// (thứ tự cố định, xem `train.rs`). Mọi data ghi thẳng từ `arena` (lấy lại sau
/// mọi truy cập qua `StepArena`) và vùng session: phần kiểm R-0111 lúc mở phiên không
/// tính bộ nhớ nào cho lúc lưu.
fn save_checkpoint(
    prepared: &PreparedPlan,
    save: &CheckpointIo,
    arena: &[u8],
    optimizer_state: Vec<CheckpointView<'_>>,
) -> Result<String, DriverFailure> {
    // Không có danh sách: mỗi tên một lần, ở phiên bản mới nhất.
    let all;
    let selected: &[String] = match save.names.as_deref() {
        Some(names) => names,
        None => {
            all = versions::latest_of(&prepared.order)
                .into_iter()
                .filter(|name| save.covers(name))
                .collect::<Vec<String>>();
            &all
        }
    };
    let mut tensors = checkpoint_tensors_from_arena(
        selected,
        &prepared.shapes,
        &prepared.row_vectors,
        &prepared.plan,
        arena,
    )?;
    tensors.extend(optimizer_state);
    let count = tensors.len();
    write_checkpoint_views(&save.resolved, &tensors)
        .map_err(|e| in_checkpoint(&save.resolved, checkpoint_failure(e)))?;
    Ok(format!(
        "checkpoint saved ({}, {} tensors)\n",
        save.source, count
    ))
}

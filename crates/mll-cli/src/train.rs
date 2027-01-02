//! Vòng huấn luyện của driver khi khối train có `optimizer:`.
//!
//! Tham số là ô `Weights` (field có kiểu, không initializer, không phải field
//! của dataset được tham chiếu) có dtype số thực, là lá của graph backward và
//! nhận đóng góp grad; thứ tự theo khai báo. Không có tham số nào là N-0043.
//!
//! Vùng session là một `AlignedArena` căn 64 cấp một lần sau `open_session`,
//! trước bước đầu: arena grad của chuỗi backward (bố trí của
//! `backward_layout`), rồi m và v của từng tham số (mỗi ô cùng cỡ ô grad của
//! tham số đó), rồi workspace của chuỗi backward. Ba phần lần lượt vào
//! `RegionBlocks.grads_bytes`, `optimizer_state_bytes` và `scratch_bytes`
//! trước `check_budget` ở prepare. Vòng bước không cấp phát vùng nào.
//!
//! Mỗi bước k (1..=epochs): forward (ghi lại mọi tensor không phải tham số;
//! input và dữ liệu tok đã nạp một lần, không bị vòng lặp ghi); dòng
//! `step k: loss = ...`; backward (runner xoá 0 slot grad cần thiết, seed bằng
//! `loss_scale`); khi `loss_scale` khác 1.0, đặt cờ `found_inf` về 0 một lần
//! rồi unscale grad của mọi tham số với `1.0 / loss_scale` và cùng cờ; cờ bật
//! thì bỏ bước (tham số, m, v, t giữ nguyên) và in
//! `step k: update skipped: non-finite gradients`; không thì AdamW cho từng
//! tham số với `step = t` (số bước đã cập nhật, `csrc/ref/adamw.h` dùng
//! t + 1), rồi `t += 1`. `loss_scale` bằng 1.0 hay vắng thì không unscale,
//! không kiểm hữu hạn. Adam đi cùng kernel với `weight_decay = 0` (schema
//! chặn giá trị khác).
//!
//! `save_checkpoint(..., every: N)`: sau bước k chia hết cho N, trừ bước cuối, lưu
//! đúng những gì lượt chạy dừng ở bước k sẽ lưu, rồi in `step k: checkpoint saved`.
//! Không ghi được thì cảnh báo và chạy tiếp; chỉ lần lưu cuối hỏng mới là lỗi.
//!
//! Sau bước cuối, execute in snapshot forward của bước cuối, rồi các dòng
//! `grad` (đã unscale) và `param <tên>: [...]` sau cập nhật mà hàm này dựng.
//!
//! Bổ sung:
//! - `t` riêng từng tham số: tham số không có
//!   state nạp từ checkpoint bắt đầu từ 0, kể cả khi tham số khác được nạp.
//! - Dữ liệu tok nhiều khối (W = (tokens-1) / numel(input) > 1): tổng số bước
//!   là `epochs` × W; bước tuyệt đối s = d0 + (k - 1) ghi khối s mod W vào
//!   input/target trước forward. d0 là `optim.data_step` nạp được, không có thì
//!   `optim.step`, không có nữa là 0.
//! - Dòng `step k: loss = ...` in loss bằng `{:?}` (ngắn nhất khứ hồi).
//! - Khi `loss_scale` khác 1.0, grad số thực của tensor không phải tham số
//!   cũng được unscale (sau bước cuối, chỉ cho dòng grad).
//! - Lưu: `optim.step` là số bước lớn nhất của các tham số được lưu; tham số
//!   có số bước khác ghi thêm `optim.step.<tên>` (i64 0-D) sau `optim.step`.
//!   Nạp: `optim.step.<tên>` thắng `optim.step` cho tham số đó.
//! - Dữ liệu nhiều khối: vị trí dữ liệu đếm mọi bước đã chạy, kể cả bước bị
//!   bỏ. Khi nó khác `optim.step` thì file ghi thêm `optim.data_step` (i64
//!   0-D) và lần nạp sau bắt đầu từ đó.
//!
//! Vùng nhớ: arena step và vùng session là hai lát mượn độc quyền của [`Session`];
//! vùng session tách ở `ws_offset` thành phần grad, m, v và phần workspace. Mỗi pha
//! dựng view hay lát trên chúng rồi trả lại trước pha sau.
//!
//! Checkpoint: tham số được nạp hay lưu là tham số có trong danh
//! sách tên của lệnh (mọi tham số khi lệnh không có danh sách). State của
//! chúng trong file là `optim.m.<tên>`, `optim.v.<tên>` (dtype, shape của
//! tham số) và `optim.step` (i64 0-D, bằng `t`). Tên người dùng không chứa
//! dấu chấm (lexer), nên không đụng các tên này. Nạp: file không có tên nào
//! trong số đó thì m, v bằng 0 và `t = 0`; có đủ thì nạp, kiểm dtype và
//! shape như tensor thường; có một phần là D-0406. Lưu: thứ tự cố định theo
//! thứ tự khai báo tham số (m rồi v), `optim.step` cuối; chỉ dựng khi
//! `dirty` tắt, tức mọi bước đã xong.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fmt::Write as _;

use mll_backend_cpu::dispatch::TensorBinding;
use mll_backend_cpu::dispatch::safe::{BackwardChain, backward_chain_workspace};
use mll_backend_cpu::optim::{AdamwParams, AdamwTensors, adamw_step, unscale_check};
use mll_backend_cpu::region::{AlignedArena, ArenaMut, CallEnv, ProbeRegion, TensorView, ViewSlot};
use mll_core::checkpoint::{CheckpointView, select_views};
use mll_core::codes::{self, consts::D_0406};
use mll_core::dtype::DType;
use mll_core::plan::{PlanConfig, RegionBlocks, StepPlan, check_budget};
use mll_core::schema::OptimizerCfg;

use crate::{
    At, BackwardLayout, CheckpointIo, DriverFailure, LoweredProgram, backward_layout,
    backward_report_lines, checkpoint_failure, checkpoint_shape, decode_rows_text,
    driver_failure_from_dispatch, dump_rows_text, elem_size, first_offsets, note, report_rows_cols,
    unsupported, versions,
};

/// Tên `t` trong checkpoint.
const STEP_NAME: &str = "optim.step";
/// Vị trí dữ liệu (số bước đã chạy, kể cả bước bị bỏ) khi khác `optim.step`.
const DATA_STEP_NAME: &str = "optim.data_step";

/// Tên trong file dùng tên hiển thị của tham số (tên nội bộ có thể mang dấu
/// khối, xem `block_names`).
fn m_name(param: &str) -> String {
    format!("optim.m.{}", versions::display(param))
}

fn v_name(param: &str) -> String {
    format!("optim.v.{}", versions::display(param))
}

/// Số bước riêng của một tham số khi khác `optim.step`.
fn step_name_of(param: &str) -> String {
    format!("{STEP_NAME}.{}", versions::display(param))
}

/// Dữ liệu tok nhiều khối của vòng huấn luyện: offset arena step
/// của `input`/`target` (None khi không op nào dùng tensor đó) và lần nạp.
struct TokBlocks {
    input_offset: Option<usize>,
    target_offset: Option<usize>,
    load: crate::TokLoad,
}

type Shapes = HashMap<String, (u64, u64, DType, u8)>;

/// Một tham số được optimizer cập nhật. Offset grad, m, v tính trong vùng
/// session; offset param tính trong arena step.
struct ParamSlot {
    name: String,
    rows: u64,
    cols: u64,
    dtype: DType,
    ndim: u8,
    /// Binding grad của tham số (shape, stride, dtype); param, m, v dùng chung.
    binding: TensorBinding,
    step_offset: usize,
    grad_offset: usize,
    m_offset: usize,
    v_offset: usize,
    /// Số byte dữ liệu của tensor (numel nhân cỡ phần tử), không quá ô grad.
    data_bytes: usize,
}

/// Kế hoạch vòng huấn luyện đã kiểm hết ở prepare.
pub(crate) struct TrainPlan {
    optimizer: OptimizerCfg,
    /// Tổng số bước: `epochs` × số khối W của dữ liệu tok (W = 1 khi không có
    /// tok hay tok một khối).
    steps: u64,
    /// Khối tok ghi vào arena trước mỗi forward; rỗng khi W = 1 (khối 0 đã
    /// điền một lần ở vòng fill như cũ).
    tok_blocks: Vec<TokBlocks>,
    /// Seed của backward: `loss_scale`, vắng là 1.0.
    seed: f64,
    /// `1.0 / loss_scale` khi `loss_scale` khác 1.0; `None` thì không unscale.
    inv_scale: Option<f64>,
    layout: BackwardLayout,
    params: Vec<ParamSlot>,
    region_len: usize,
    /// Đầu phần workspace trong vùng session, sau grad, m và v; bội của 64.
    ws_offset: usize,
    /// Chỉ số trong `params` của tham số có state nạp từ checkpoint (rỗng khi
    /// không có `load_checkpoint`), theo thứ tự `params`.
    load_params: Vec<usize>,
    /// Như `load_params`, cho `save_checkpoint`.
    save_params: Vec<usize>,
    /// Lưu thêm sau mỗi chừng này bước; `None` thì chỉ lưu sau bước cuối.
    save_every: Option<u64>,
}

/// State optimizer đọc từ checkpoint, đã kiểm, chép vào vùng session trước
/// bước đầu.
pub(crate) struct OptimLoad {
    /// `optim.step` của file.
    t: i64,
    /// `optim.data_step` của file; không có thì vị trí dữ liệu là `t`.
    data_step: Option<i64>,
    /// (chỉ số trong `params`, byte m, byte v, số bước của tham số).
    moments: Vec<(usize, Vec<u8>, Vec<u8>, i64)>,
    /// Số tensor `optim.step.<tên>` đã đọc.
    per_param_steps: usize,
}

impl TrainPlan {
    /// Tên các tham số được optimizer cập nhật.
    pub(crate) fn param_names(&self) -> impl Iterator<Item = &str> {
        self.params.iter().map(|p| p.name.as_str())
    }

    /// Số byte arena grad ở đầu vùng session.
    fn grad_len(&self) -> Result<usize, DriverFailure> {
        usize::try_from(self.layout.grad_bytes).map_err(|_| too_large("grad arena"))
    }
}

impl OptimLoad {
    /// Số tensor của file đã nạp cho state này.
    pub(crate) fn tensor_count(&self) -> usize {
        2 * self.moments.len() + 1 + self.per_param_steps + usize::from(self.data_step.is_some())
    }
}

/// Trạng thái optimizer qua các bước: `t[i]` là số bước đã cập nhật của tham
/// số i (riêng từng tham số); `dirty` bật khi
/// vào pha update và chỉ tắt khi mọi tham số đã cập nhật xong.
struct OptimizerState {
    t: Vec<i64>,
    dirty: bool,
}

/// Kết quả vòng huấn luyện: các dòng grad rồi param (in sau snapshot). Dòng
/// `step k: ...` đã đi qua `emit` của [`run`] ngay trong vòng lặp.
pub(crate) struct TrainOutput {
    pub(crate) tail: String,
    /// Kết quả của [`Save`]: dòng `checkpoint saved`, rỗng khi không lưu.
    pub(crate) saved: Result<String, DriverFailure>,
}

/// Lưu checkpoint khi không kernel nào đang chạy, nhận arena step và tensor state optimizer để ghi
/// sau tensor người dùng (rỗng khi không lưu state).
pub(crate) type Save<'a> =
    dyn FnMut(&[u8], Vec<CheckpointView<'_>>) -> Result<String, DriverFailure> + 'a;

/// Một lần forward của plan: `(arena step, with_snapshot)`.
type Forward<'a> = dyn FnMut(&mut [u8], bool) -> Result<(), DriverFailure> + 'a;

fn probe_failed() -> DriverFailure {
    unsupported("backward workspace probe region cannot be allocated")
}

fn too_large(what: &str) -> DriverFailure {
    unsupported(format!("training session region size overflows for {what}"))
}

/// Số khối W của dữ liệu tok (1 khi không có tok) và tổng số bước
/// `epochs` × W, đã kiểm vừa i64.
fn session_steps(lowered: &LoweredProgram) -> Result<(u64, u64), DriverFailure> {
    let epochs = lowered.epochs;
    if i64::try_from(epochs).is_err() {
        return Err(unsupported(format!(
            "`epochs: {epochs}` exceeds the optimizer step counter range"
        )));
    }
    // Dữ liệu tok nhiều khối: mỗi epoch đi qua đủ W khối, một khối mỗi bước.
    let batches = lowered
        .tok_loads
        .iter()
        .map(|l| l.batches)
        .max()
        .unwrap_or(1)
        .max(1);
    let steps = epochs
        .checked_mul(batches)
        .filter(|&s| i64::try_from(s).is_ok())
        .ok_or_else(|| {
            unsupported(format!(
                "`epochs: {epochs}` x {batches} tok batches exceeds the optimizer step counter range"
            ))
        })?;
    Ok((batches, steps))
}

/// Seed của backward và nghịch đảo `loss_scale` cho bước unscale (`None` khi
/// `loss_scale` bằng 1.0 hay vắng).
fn loss_scaling(lowered: &LoweredProgram) -> Result<(f64, Option<f64>), DriverFailure> {
    let seed = lowered.loss_scale.unwrap_or(1.0);
    let inv_scale = match lowered.loss_scale {
        Some(scale) if scale != 1.0 => {
            let inv = 1.0 / scale;
            if !inv.is_finite() || inv.abs() > f64::from(f32::MAX) {
                return Err(unsupported(format!(
                    "loss_scale {scale} is too small for the unscale step: 1/loss_scale must be at most f32::MAX"
                )));
            }
            Some(inv)
        }
        _ => None,
    };
    Ok((seed, inv_scale))
}

/// Chọn tham số theo thứ tự khai báo và đặt ô m, v của chúng nối tiếp sau arena
/// grad. Trả các tham số (không có tham số nào là lỗi), offset cuối phần m, v
/// trong vùng session và tổng số byte m, v.
fn param_slots(
    shapes: &Shapes,
    lowered: &LoweredProgram,
    layout: &BackwardLayout,
    step_offsets: &HashMap<&str, usize>,
) -> Result<(Vec<ParamSlot>, usize, usize), DriverFailure> {
    let grad_total = usize::try_from(layout.grad_bytes).map_err(|_| too_large("grad arena"))?;
    let mut cursor = grad_total;
    let mut state_bytes: usize = 0;
    let mut params: Vec<ParamSlot> = Vec::new();
    for name in &lowered.weight_fields {
        let Some(id) = layout.forward_names.iter().position(|n| n == name) else {
            continue;
        };
        let Some(&(rows, cols, dtype, ndim)) = shapes.get(name) else {
            continue;
        };
        if !matches!(dtype, DType::F64 | DType::F32 | DType::BF16 | DType::F16) {
            continue;
        }
        let Ok(tensor_id) = u32::try_from(id) else {
            continue;
        };
        // Lá của graph và nhận đóng góp grad: `leaves_in_order` chỉ gồm lá đã
        // được một đóng góp chạm tới.
        if layout.graph.producer(tensor_id).is_some()
            || !layout.backward.leaves_in_order.contains(&tensor_id)
        {
            continue;
        }
        let step_offset = step_offsets
            .get(name.as_str())
            .copied()
            .ok_or_else(|| unsupported(format!("parameter {name} has no arena slot")))?;
        let grad_offset = layout.offsets[id];
        let grad_end = layout.offsets.get(id + 1).copied().unwrap_or(grad_total);
        let slot = grad_end - grad_offset;
        let data_bytes = usize::try_from(rows)
            .ok()
            .zip(usize::try_from(cols).ok())
            .and_then(|(r, c)| r.checked_mul(c))
            .zip(usize::try_from(elem_size(dtype)).ok())
            .and_then(|(n, e)| n.checked_mul(e))
            .filter(|&b| b <= slot)
            .ok_or_else(|| too_large(name))?;
        let m_offset = cursor;
        let v_offset = m_offset.checked_add(slot).ok_or_else(|| too_large(name))?;
        cursor = v_offset.checked_add(slot).ok_or_else(|| too_large(name))?;
        state_bytes = state_bytes
            .checked_add(slot)
            .and_then(|b| b.checked_add(slot))
            .ok_or_else(|| too_large(name))?;
        params.push(ParamSlot {
            name: name.clone(),
            rows,
            cols,
            dtype,
            ndim,
            binding: layout.grad_bindings[id].clone(),
            step_offset,
            grad_offset,
            m_offset,
            v_offset,
            data_bytes,
        });
    }
    if params.is_empty() {
        return Err(unsupported(
            "`optimizer:` has no parameter to update: no declared floating-point tensor of the train block is a leaf that receives a gradient from `backward(loss)`",
        ));
    }
    Ok((params, cursor, state_bytes))
}

/// Ghi cỡ arena grad, state và workspace của phiên vào `blocks`. Trả số byte
/// workspace; 0 khi phần còn lại đã vượt ngân sách (không hỏi workspace).
fn fill_session_blocks(
    plan: &StepPlan,
    forward: &[TensorBinding],
    config: &PlanConfig,
    layout: &BackwardLayout,
    state_bytes: usize,
    blocks: &mut RegionBlocks,
) -> Result<usize, DriverFailure> {
    blocks.grads_bytes = layout.grad_bytes;
    blocks.optimizer_state_bytes =
        u64::try_from(state_bytes).map_err(|_| too_large("optimizer state"))?;
    let mut ws_bytes: usize = 0;
    if check_budget(config, blocks).is_ok() {
        let step = ProbeRegion::new(plan.s_step_bytes).ok_or_else(probe_failed)?;
        let grad = ProbeRegion::new(layout.grad_bytes).ok_or_else(probe_failed)?;
        ws_bytes = backward_chain_workspace(
            plan,
            &layout.graph,
            &layout.backward,
            &layout.forward_names,
            forward,
            &layout.grad_bindings,
            &step,
            &grad,
            layout.seed_id,
        )
        .map_err(driver_failure_from_dispatch)?;
        blocks.scratch_bytes = u64::try_from(ws_bytes).map_err(|_| too_large("workspace"))?;
    }
    Ok(ws_bytes)
}

/// Dựng kế hoạch vòng huấn luyện và ghi cỡ vùng session vào `blocks`.
///
/// Dùng đúng `backward_layout` (arena grad) và `backward_chain_workspace`
/// (workspace) như đường backward không optimizer. m, v của một tham số
/// mỗi ô bằng ô grad của nó trong bố trí. Workspace chỉ hỏi khi phần còn lại
/// đã vừa ngân sách; vượt thì `check_budget` của caller báo R-0110.
pub(crate) fn plan_session(
    plan: &StepPlan,
    forward: &[TensorBinding],
    shapes: &Shapes,
    lowered: &LoweredProgram,
    optimizer: &OptimizerCfg,
    config: &PlanConfig,
    blocks: &mut RegionBlocks,
) -> Result<TrainPlan, DriverFailure> {
    let Some(site) = &lowered.backward else {
        return Err(unsupported(
            "`optimizer:` needs `backward(loss)` in the train block",
        ));
    };
    let (batches, steps) = session_steps(lowered)?;
    let (seed, inv_scale) = loss_scaling(lowered).at(lowered.memory_span)?;
    let layout = backward_layout(plan, forward, shapes, site)?;
    let step_offsets = first_offsets(plan);
    let (params, cursor, state_bytes) = param_slots(shapes, lowered, &layout, &step_offsets)?;
    let ws_bytes = fill_session_blocks(plan, forward, config, &layout, state_bytes, blocks)?;
    let ws_offset = cursor;
    let region_len = ws_offset
        .checked_add(ws_bytes)
        .ok_or_else(|| too_large("workspace"))?;
    // Tham số mà một lệnh checkpoint chạm tới: mọi tham số khi lệnh không có
    // danh sách, tham số có trong danh sách khi có; không có lệnh thì rỗng.
    let selected = |io: &Option<CheckpointIo>| -> Vec<usize> {
        let Some(io) = io else {
            return Vec::new();
        };
        params
            .iter()
            .enumerate()
            .filter(|(_, p)| io.covers(&p.name))
            .map(|(i, _)| i)
            .collect()
    };
    let load_params = selected(&lowered.checkpoint_load);
    let save_params = selected(&lowered.checkpoint_save);
    let tok_blocks: Vec<TokBlocks> = if batches > 1 {
        lowered
            .tok_loads
            .iter()
            .map(|load| TokBlocks {
                input_offset: step_offsets.get(load.input_name.as_str()).copied(),
                target_offset: step_offsets.get(load.target_name.as_str()).copied(),
                load: load.clone(),
            })
            .collect()
    } else {
        Vec::new()
    };
    Ok(TrainPlan {
        optimizer: optimizer.clone(),
        steps,
        tok_blocks,
        seed,
        inv_scale,
        layout,
        params,
        region_len,
        ws_offset,
        load_params,
        save_params,
        save_every: lowered.checkpoint_save.as_ref().and_then(|io| io.every),
    })
}

/// Đọc state optimizer của các tham số được nạp từ các tensor `file` của
/// checkpoint. `None` khi không có tham số nào được nạp hoặc file không có
/// tensor state nào của chúng (m, v bằng 0, `t = 0`). Thiếu một phần, dtype
/// hay shape khác là D-0406 (`select_views`); `optim.step` âm hoặc cộng
/// `epochs` vượt i64 cũng là D-0406.
pub(crate) fn read_optimizer_state(
    train: &TrainPlan,
    file: &[CheckpointView<'_>],
) -> Result<Option<OptimLoad>, DriverFailure> {
    if train.load_params.is_empty() {
        return Ok(None);
    }
    let mut expected: Vec<(String, DType, Vec<i64>)> =
        Vec::with_capacity(2 * train.load_params.len() + 1);
    for &i in &train.load_params {
        let p = &train.params[i];
        let shape = checkpoint_shape(p.rows, p.cols, p.ndim);
        expected.push((m_name(&p.name), p.dtype, shape.clone()));
        expected.push((v_name(&p.name), p.dtype, shape));
    }
    expected.push((STEP_NAME.to_string(), DType::I64, Vec::new()));
    let present = expected
        .iter()
        .filter(|(name, _, _)| file.iter().any(|t| &t.name == name))
        .count();
    if present == 0 {
        return Ok(None);
    }
    let found = select_views(file, &expected).map_err(checkpoint_failure)?;
    let step_bytes: [u8; 8] = found
        .last()
        .and_then(|t| t.data.as_ref().try_into().ok())
        .ok_or_else(|| {
            DriverFailure::new(
                D_0406,
                format!("checkpoint tensor {STEP_NAME} is not 8 bytes"),
                true,
            )
        })?;
    let t = i64::from_le_bytes(step_bytes);
    let steps = i64::try_from(train.steps).unwrap_or(i64::MAX);
    let check_step = |name: &str, t: i64| -> Result<(), DriverFailure> {
        if t < 0 || t.checked_add(steps).is_none() {
            return Err(DriverFailure::new(
                D_0406,
                format!(
                    "checkpoint tensor {name} = {t} must be >= 0 and leave room for {steps} more steps"
                ),
                true,
            ));
        }
        Ok(())
    };
    check_step(STEP_NAME, t)?;
    // Số bước riêng của tham số (`optim.step.<tên>`) thắng
    // `optim.step` khi có trong file; dtype, shape kiểm như mọi tensor.
    let mut per_param_steps = 0usize;
    let mut moments = Vec::with_capacity(train.load_params.len());
    for ([m, v], &i) in found.as_chunks::<2>().0.iter().zip(&train.load_params) {
        let name = step_name_of(&train.params[i].name);
        let ti = if file.iter().any(|f| f.name == name) {
            let own = select_views(file, &[(name.clone(), DType::I64, Vec::new())])
                .map_err(checkpoint_failure)?;
            let bytes: [u8; 8] = own[0].data.as_ref().try_into().map_err(|_| {
                DriverFailure::new(
                    D_0406,
                    format!("checkpoint tensor {name} is not 8 bytes"),
                    true,
                )
            })?;
            let ti = i64::from_le_bytes(bytes);
            check_step(&name, ti)?;
            per_param_steps += 1;
            ti
        } else {
            t
        };
        moments.push((i, m.data.to_vec(), v.data.to_vec(), ti));
    }
    let data_step = if file.iter().any(|f| f.name == DATA_STEP_NAME) {
        let found = select_views(
            file,
            &[(DATA_STEP_NAME.to_string(), DType::I64, Vec::new())],
        )
        .map_err(checkpoint_failure)?;
        let bytes: [u8; 8] = found[0].data.as_ref().try_into().map_err(|_| {
            DriverFailure::new(
                D_0406,
                format!("checkpoint tensor {DATA_STEP_NAME} is not 8 bytes"),
                true,
            )
        })?;
        let value = i64::from_le_bytes(bytes);
        check_step(DATA_STEP_NAME, value)?;
        Some(value)
    } else {
        None
    };
    Ok(Some(OptimLoad {
        t,
        data_step,
        moments,
        per_param_steps,
    }))
}

/// Văn bản giá trị loss của dòng `step k: loss = ...`: loss một
/// phần tử số thực in bằng biểu diễn ngắn nhất khứ hồi (`{:?}` của f32, f64;
/// bf16/f16 nới về f32 trước), nên 10.0 vẫn là "10.0" còn 0.0002 không thành
/// "0.0". Dạng khác giữ định dạng snapshot.
fn loss_text(view: &[u8], offset: usize, rows: u64, cols: u64, dtype: DType) -> String {
    if rows.saturating_mul(cols) == 1 {
        let bytes = |n: usize| &view[offset..offset + n];
        match dtype {
            DType::F32 => {
                let v = f32::from_ne_bytes(bytes(4).try_into().unwrap_or([0; 4]));
                return format!("{v:?}");
            }
            DType::F64 => {
                let v = f64::from_ne_bytes(bytes(8).try_into().unwrap_or([0; 8]));
                return format!("{v:?}");
            }
            DType::BF16 => {
                let bits = u16::from_ne_bytes(bytes(2).try_into().unwrap_or([0; 2]));
                return format!("{:?}", crate::widen_bf16(bits));
            }
            DType::F16 => {
                let bits = u16::from_ne_bytes(bytes(2).try_into().unwrap_or([0; 2]));
                return format!("{:?}", crate::widen_f16(bits));
            }
            _ => {}
        }
    }
    decode_rows_text(view, offset, rows, cols, dtype)
}

/// Ô loss trong arena step; `rows`, `cols` là số hàng và cột khi in.
struct LossSlot {
    offset: usize,
    rows: u64,
    cols: u64,
    dtype: DType,
}

/// Tìm ô loss (tensor nhận seed của chuỗi backward) cho dòng `step k: loss`.
fn loss_slot(
    train: &TrainPlan,
    plan: &StepPlan,
    shapes: &Shapes,
) -> Result<LossSlot, DriverFailure> {
    let layout = &train.layout;
    let loss_name = layout
        .forward_names
        .get(layout.seed_id as usize)
        .ok_or_else(|| unsupported("backward loss tensor is not in the plan tensors"))?;
    let loss_offset = first_offsets(plan)
        .get(loss_name.as_str())
        .copied()
        .ok_or_else(|| unsupported(format!("loss {loss_name} has no arena slot")))?;
    let &(loss_rows, loss_cols, loss_dtype, loss_ndim) = shapes
        .get(loss_name)
        .ok_or_else(|| unsupported(format!("loss {loss_name} has no shape in the driver")))?;
    let (loss_rows, loss_cols) = report_rows_cols(loss_rows, loss_cols, loss_ndim);
    Ok(LossSlot {
        offset: loss_offset,
        rows: loss_rows,
        cols: loss_cols,
        dtype: loss_dtype,
    })
}

/// Cấp vùng session và chép state đã nạp vào đó. Trả vùng, số bước riêng của
/// từng tham số và vị trí dữ liệu trước bước đầu (`data_t0`).
fn session_region(
    train: &TrainPlan,
    loaded: Option<&OptimLoad>,
) -> Result<(AlignedArena, Vec<i64>, i64), DriverFailure> {
    let region_len = train.region_len;
    let mut region = AlignedArena::zeroed(region_len, 64).ok_or_else(|| {
        DriverFailure::new(
            codes::consts::R_0111,
            format!("training session region of {region_len} bytes cannot be allocated"),
            false,
        )
    })?;
    // m, v khởi tạo 0 (vùng zeroed) và t = 0, trừ khi checkpoint có state:
    // chép m, v vào ô của tham số.
    // Số bước riêng từng tham số: tham số không có state nạp bắt đầu từ 0.
    let mut data_t0: i64 = 0;
    let mut param_t: Vec<i64> = vec![0; train.params.len()];
    if let Some(load) = loaded {
        for (i, m, v, ti) in &load.moments {
            let p = &train.params[*i];
            region[p.m_offset..p.m_offset + m.len()].copy_from_slice(m);
            region[p.v_offset..p.v_offset + v.len()].copy_from_slice(v);
            param_t[*i] = *ti;
        }
        data_t0 = load.data_step.unwrap_or(load.t);
    }
    Ok((region, param_t, data_t0))
}

/// Các vùng nhớ và phần không đổi của một lượt [`run`], truyền cho hàm của từng pha.
struct Session<'a> {
    train: &'a TrainPlan,
    plan: &'a StepPlan,
    bindings: &'a [TensorBinding],
    /// Theo thứ tự `train.params`.
    views: &'a [ParamViews],
    /// Arena step.
    arena: &'a mut [u8],
    /// Vùng session trừ workspace: arena grad ở đầu, rồi m, v của từng tham số.
    region: &'a mut [u8],
    /// Workspace ở cuối vùng session, căn 64; rỗng khi không kernel nào cần.
    ws: &'a mut [u8],
    /// Arena step, pool KV và vùng session.
    forbidden: &'a [(usize, usize)],
}

/// Vị trí đã kiểm của bốn tensor mà pha update cần cho một tham số: `param` trong arena step, ba
/// ô kia trong vùng session. Kiểm một lần cho cả lượt [`run`]; mỗi bước chỉ gắn vào arena.
struct ParamViews {
    param: ViewSlot,
    grad: ViewSlot,
    m: ViewSlot,
    v: ViewSlot,
}

fn param_views(
    train: &TrainPlan,
    arena_len: usize,
    region_len: usize,
) -> Result<Vec<ParamViews>, DriverFailure> {
    let views = train.params.iter().map(|p| {
        let slot = |len: usize, offset: usize| {
            let b = &p.binding;
            let (len, offset, size) = (len as u64, offset as u64, p.data_bytes as u64);
            ViewSlot::new(
                &b.name,
                len,
                offset,
                size,
                b.dtype_code,
                &b.shape,
                &b.stride,
            )
        };
        Ok(ParamViews {
            param: slot(arena_len, p.step_offset)?,
            grad: slot(region_len, p.grad_offset)?,
            m: slot(region_len, p.m_offset)?,
            v: slot(region_len, p.v_offset)?,
        })
    });
    views
        .collect::<Result<_, _>>()
        .map_err(driver_failure_from_dispatch)
}

/// View của `binding` trên `bytes` byte từ `offset`.
fn tensor_view<'v>(
    arena: &'v ArenaMut<'_>,
    binding: &TensorBinding,
    offset: usize,
    bytes: usize,
) -> Result<TensorView<'v>, DriverFailure> {
    arena
        .view(
            &binding.name,
            offset as u64,
            bytes as u64,
            binding.dtype_code,
            &binding.shape,
            &binding.stride,
        )
        .map_err(driver_failure_from_dispatch)
}

/// Ghi khối tok của bước `k` vào arena step, trước forward.
fn write_tok_blocks(
    session: &mut Session<'_>,
    data_step0: u64,
    k: u64,
) -> Result<(), DriverFailure> {
    // Dữ liệu nhiều khối: bước tuyệt đối s = d0 + (k - 1) dùng khối
    // s mod W, ghi vào slot input/target trước forward (chương trình có
    // backward giữ mọi tensor sống tới op cuối nên slot không bị op khác
    // dùng lại).
    for tb in &session.train.tok_blocks {
        let b = data_step0.wrapping_add(k - 1) % tb.load.batches;
        for (offset, is_target) in [(tb.input_offset, false), (tb.target_offset, true)] {
            let Some(offset) = offset else {
                continue;
            };
            let block = tb.load.block(b, is_target);
            let slot = session
                .arena
                .get_mut(offset..)
                .and_then(|rest| rest.get_mut(..std::mem::size_of_val(block)))
                .ok_or_else(|| {
                    unsupported("training step arena does not match the training plan")
                })?;
            for (cell, token) in slot.as_chunks_mut().0.iter_mut().zip(block) {
                *cell = token.to_ne_bytes();
            }
        }
    }
    Ok(())
}

/// Unscale grad của mọi tham số với `inv`, kể cả sau khi đã gặp grad không hữu hạn.
/// Trả true khi có grad không hữu hạn.
fn unscale_param_grads(session: &mut Session<'_>, inv: f64) -> Result<bool, DriverFailure> {
    let region = ArenaMut::new(session.region);
    let mut env = CallEnv::new(session.plan.kernel_path, session.forbidden, session.ws)
        .map_err(driver_failure_from_dispatch)?;
    let mut non_finite = false;
    for (p, views) in session.train.params.iter().zip(session.views) {
        let grad = region
            .bind(&p.binding.name, &views.grad)
            .map_err(driver_failure_from_dispatch)?;
        non_finite |= unscale_check(&mut env, &grad, inv).map_err(driver_failure_from_dispatch)?;
    }
    Ok(non_finite)
}

/// Pha update của một bước: AdamW cho từng tham số theo thứ tự, rồi tăng `t`.
/// Lỗi giữa chừng thì `dirty` còn bật.
fn update_params(
    session: &mut Session<'_>,
    state: &mut OptimizerState,
    #[cfg(feature = "fault-injection")] inject_update_error: bool,
) -> Result<(), DriverFailure> {
    let train = session.train;
    let opt = &train.optimizer;
    let codegen = mll_backend_cpu::codegen::mode();
    state.dirty = true;
    let arena = ArenaMut::new(session.arena);
    let region = ArenaMut::new(session.region);
    let mut env = CallEnv::new(session.plan.kernel_path, session.forbidden, session.ws)
        .map_err(driver_failure_from_dispatch)?;
    #[cfg(feature = "fault-injection")]
    let last = train.params.len() - 1;
    for (idx, (p, views)) in train.params.iter().zip(session.views).enumerate() {
        #[cfg(feature = "fault-injection")]
        let m = if inject_update_error && idx == last {
            &views.grad
        } else {
            &views.m
        };
        #[cfg(not(feature = "fault-injection"))]
        let m = &views.m;
        let name = &p.binding.name;
        let tensors = AdamwTensors {
            param: arena
                .bind(name, &views.param)
                .map_err(driver_failure_from_dispatch)?,
            grad: region
                .bind(name, &views.grad)
                .map_err(driver_failure_from_dispatch)?,
            exp_avg: region.bind(name, m).map_err(driver_failure_from_dispatch)?,
            exp_avg_sq: region
                .bind(name, &views.v)
                .map_err(driver_failure_from_dispatch)?,
        };
        let params = AdamwParams {
            step: state.t[idx],
            lr: opt.lr,
            beta1: opt.beta1,
            beta2: opt.beta2,
            weight_decay: opt.weight_decay,
            eps: opt.eps,
        };
        adamw_step(&mut env, codegen, &tensors, &params).map_err(driver_failure_from_dispatch)?;
    }
    for t in &mut state.t {
        *t += 1;
    }
    state.dirty = false;
    Ok(())
}

/// Vòng bước 1..=`steps`: khối tok, forward, dòng loss, backward, unscale (cờ bật
/// thì bỏ bước), update. Dòng `step k: ...` gửi qua `emit` khi bước đã xong, nên
/// bước lỗi giữa chừng không để lại dòng nào. `save` chạy sau các bước `every: N`.
#[allow(clippy::too_many_arguments)]
fn run_steps(
    session: &mut Session<'_>,
    loss: &LossSlot,
    data_t0: i64,
    forward: &mut Forward<'_>,
    emit: &mut dyn FnMut(&str),
    save: &mut Save<'_>,
    state: &mut OptimizerState,
    #[cfg(feature = "fault-injection")] inject_update_error: bool,
) -> Result<(), DriverFailure> {
    let (train, plan) = (session.train, session.plan);
    let layout = &train.layout;
    let grad_len = train.grad_len()?;
    let mut lines = String::new();
    let mut warned_non_finite = false;
    // data_t0 >= 0 và data_t0 + steps không tràn i64 (`read_optimizer_state`).
    let data_step0 = u64::try_from(data_t0).unwrap_or(0);
    let mut chain: Option<BackwardChain<'_>> = None;
    for k in 1..=train.steps {
        write_tok_blocks(session, data_step0, k)?;
        // Snapshot chỉ dựng ở bước cuối; báo cáo chỉ in snapshot bước đó.
        forward(session.arena, k == train.steps)?;
        lines.clear();
        let text = loss_text(session.arena, loss.offset, loss.rows, loss.cols, loss.dtype);
        let _ = writeln!(lines, "step {k}: loss = {text}");
        let loss_non_finite = matches!(text.as_str(), "NaN" | "inf" | "-inf").then_some(text);
        // Tiền kiểm một lần, sau forward đầu tiên (giữ thứ tự báo lỗi), rồi dùng
        // cho mọi bước: plan, binding và cỡ hai arena không đổi trong cả lượt chạy.
        let chain = match &chain {
            Some(chain) => chain,
            None => chain.insert(
                BackwardChain::new(
                    plan,
                    &layout.graph,
                    &layout.backward,
                    &layout.forward_names,
                    session.bindings,
                    &layout.grad_bindings,
                    &*session.arena,
                    &session.region[..grad_len],
                    layout.seed_id,
                    train.seed,
                )
                .map_err(driver_failure_from_dispatch)?,
            ),
        };
        chain
            .run(session.arena, &mut session.region[..grad_len], session.ws)
            .map_err(driver_failure_from_dispatch)?;
        let skipped = match train.inv_scale {
            Some(inv) => unscale_param_grads(session, inv)?,
            None => false,
        };
        if skipped {
            let _ = writeln!(lines, "step {k}: update skipped: non-finite gradients");
        } else {
            // Bước sẽ cập nhật: loss không hữu hạn phải được báo, một lần, để không
            // lặng lẽ vào trọng số.
            if let Some(text) = &loss_non_finite
                && !warned_non_finite
            {
                warned_non_finite = true;
                note(&format!(
                    "warning: step {k}: loss is {text}; the optimizer still updates, so parameters and any saved checkpoint may hold NaN"
                ));
            }
            update_params(
                session,
                state,
                #[cfg(feature = "fault-injection")]
                inject_update_error,
            )?;
        }
        emit(&lines);
        // Bước cuối do `run` lưu.
        if k < train.steps && train.save_every.is_some_and(|n| k.is_multiple_of(n)) {
            match save_after(session, state, data_t0, k, save) {
                Ok(line) => emit(&format!("step {k}: {line}")),
                Err(failure) => note(&format!(
                    "warning: step {k}: checkpoint not saved; training goes on and the previous file is unchanged:\n  {}",
                    failure.diagnostic.render().trim_end().replace('\n', "\n  ")
                )),
            }
        }
    }
    Ok(())
}

/// Lưu checkpoint của lượt chạy dừng sau bước `k`; trả dòng `checkpoint saved`.
fn save_after(
    session: &Session<'_>,
    state: &OptimizerState,
    data_t0: i64,
    k: u64,
    save: &mut Save<'_>,
) -> Result<String, DriverFailure> {
    let tensors = checkpoint_state(session.train, state, session.region, data_t0, k);
    save(session.arena, tensors)
}

/// Unscale grad của tensor không phải tham số sau bước cuối, cho dòng grad.
fn unscale_other_grads(session: &mut Session<'_>, shapes: &Shapes) -> Result<(), DriverFailure> {
    let train = session.train;
    let layout = &train.layout;
    // Dòng grad in grad đã unscale: grad tham số đã unscale tại
    // chỗ mỗi bước; grad số thực của tensor khác còn mang thang loss nên
    // unscale bằng cùng kernel, chỉ cho báo cáo (vùng grad không dùng lại).
    let Some(inv) = train.inv_scale else {
        return Ok(());
    };
    let grad_len = train.grad_len()?;
    let region = ArenaMut::new(session.region);
    let mut env = CallEnv::new(session.plan.kernel_path, session.forbidden, session.ws)
        .map_err(driver_failure_from_dispatch)?;
    for (id, name) in layout.forward_names.iter().enumerate() {
        if id as u32 == layout.seed_id || train.params.iter().any(|p| &p.name == name) {
            continue;
        }
        let Some(&(rows, cols, dtype, _)) = shapes.get(name) else {
            continue;
        };
        if !matches!(dtype, DType::F64 | DType::F32 | DType::BF16 | DType::F16)
            || rows.saturating_mul(cols) == 0
        {
            continue;
        }
        let offset = layout.offsets[id];
        let end = layout.offsets.get(id + 1).copied().unwrap_or(grad_len);
        let grad = tensor_view(&region, &layout.grad_bindings[id], offset, end - offset)?;
        // Grad không hữu hạn vẫn in ra như nó là.
        unscale_check(&mut env, &grad, inv).map_err(driver_failure_from_dispatch)?;
    }
    Ok(())
}

/// Tensor state optimizer để lưu checkpoint, m và v mượn từ `region`; rỗng khi không
/// lưu tham số nào.
/// `region` là vùng session (không cần phần workspace), `data_t0` là vị trí dữ liệu trước bước đầu, `steps` là số
/// bước đã chạy.
fn checkpoint_state<'a>(
    train: &TrainPlan,
    state: &OptimizerState,
    region: &'a [u8],
    data_t0: i64,
    steps: u64,
) -> Vec<CheckpointView<'a>> {
    // State lưu checkpoint: đọc vùng session trực tiếp sau kernel cuối, chỉ
    // khi `dirty` tắt (lỗi giữa pha update đã trả Err ở vòng bước).
    let mut saved_state: Vec<CheckpointView<'a>> = Vec::new();
    if !state.dirty && !train.save_params.is_empty() {
        saved_state.reserve(2 * train.save_params.len() + 1);
        for &i in &train.save_params {
            let p = &train.params[i];
            let shape: Cow<'a, [i64]> = Cow::Owned(checkpoint_shape(p.rows, p.cols, p.ndim));
            saved_state.push(CheckpointView {
                name: Cow::Owned(m_name(&p.name)),
                dtype: p.dtype,
                shape: shape.clone(),
                data: Cow::Borrowed(&region[p.m_offset..p.m_offset + p.data_bytes]),
            });
            saved_state.push(CheckpointView {
                name: Cow::Owned(v_name(&p.name)),
                dtype: p.dtype,
                shape,
                data: Cow::Borrowed(&region[p.v_offset..p.v_offset + p.data_bytes]),
            });
        }
        // `optim.step` là số bước lớn nhất của các tham số được lưu; tham số
        // có số bước khác thì thêm `optim.step.<tên>` theo thứ tự tham số.
        // Mọi tham số cùng số bước (trường hợp thường) thì file như cũ.
        let global = train
            .save_params
            .iter()
            .map(|&i| state.t[i])
            .max()
            .unwrap_or(0);
        saved_state.push(CheckpointView {
            name: Cow::Borrowed(STEP_NAME),
            dtype: DType::I64,
            shape: Cow::Borrowed(&[]),
            data: Cow::Owned(global.to_le_bytes().to_vec()),
        });
        for &i in &train.save_params {
            if state.t[i] != global {
                saved_state.push(CheckpointView {
                    name: Cow::Owned(step_name_of(&train.params[i].name)),
                    dtype: DType::I64,
                    shape: Cow::Borrowed(&[]),
                    data: Cow::Owned(state.t[i].to_le_bytes().to_vec()),
                });
            }
        }
        // Bước bị bỏ không tăng `t` nhưng vẫn đã dùng khối dữ liệu của nó.
        let data_end = data_t0.saturating_add(i64::try_from(steps).unwrap_or(i64::MAX));
        if data_end != global && train.tok_blocks.iter().any(|tb| tb.load.batches > 1) {
            saved_state.push(CheckpointView {
                name: Cow::Borrowed(DATA_STEP_NAME),
                dtype: DType::I64,
                shape: Cow::Borrowed(&[]),
                data: Cow::Owned(data_end.to_le_bytes().to_vec()),
            });
        }
    }
    saved_state
}

/// Các dòng grad rồi param của báo cáo, sau kernel cuối.
fn report_tail(session: &Session<'_>, shapes: &Shapes) -> Result<String, DriverFailure> {
    let train = session.train;
    let layout = &train.layout;
    let mut tail = String::new();
    for line in backward_report_lines(
        &layout.graph,
        &layout.backward,
        &layout.forward_names,
        layout.seed_id,
        &layout.offsets,
        &session.region[..train.grad_len()?],
        shapes,
    ) {
        tail.push_str(&line);
    }
    for p in &train.params {
        let (rows, cols) = report_rows_cols(p.rows, p.cols, p.ndim);
        let text = dump_rows_text(session.arena, p.step_offset, rows, cols, p.dtype);
        let _ = writeln!(tail, "param {}: [{text}]", p.name);
    }
    Ok(tail)
}

/// Chạy `epochs` bước forward, backward, update trên arena step `arena`.
///
/// `forward(arena, with_snapshot)` chạy một lần forward của plan
/// (snapshot của nó do caller giữ, chỉ dựng khi `with_snapshot`); lỗi của mọi pha trả nguyên chẩn đoán, caller thêm dump
/// pool khi lỗi dừng session. `emit` nhận các dòng của từng bước ngay khi bước
/// đó xong. `save` chạy một lần sau kernel cuối, và giữa chừng khi có `every: N`.
///
/// `bindings` là binding forward mà prepare dùng để dựng `train`. `forbidden_base`
/// gồm arena step và pool KV của phiên.
///
/// `loaded` là state đọc bằng `read_optimizer_state` (None: m, v bằng 0,
/// `t = 0`). `inject_update_error` (`--inject-fault update-error`, chỉ có khi
/// bật feature `fault-injection`): ở lần cập nhật đầu, tham số cuối gửi kernel
/// với m trỏ đúng byte grad, nên kernel thật trả lỗi alias sau khi các tham số
/// trước đã cập nhật (`dirty` còn bật); hàm trả nguyên lỗi đó và không dựng
/// state lưu.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run(
    train: &TrainPlan,
    plan: &StepPlan,
    bindings: &[TensorBinding],
    shapes: &Shapes,
    arena: &mut [u8],
    forbidden_base: &[(usize, usize)],
    forward: &mut Forward<'_>,
    emit: &mut dyn FnMut(&str),
    save: &mut Save<'_>,
    loaded: Option<OptimLoad>,
    #[cfg(feature = "fault-injection")] inject_update_error: bool,
) -> Result<TrainOutput, DriverFailure> {
    let loss = loss_slot(train, plan, shapes)?;
    let (mut region, param_t, data_t0) = session_region(train, loaded.as_ref())?;
    // Đã chép vào vùng session: không giữ thêm một bản m, v suốt lượt huấn luyện.
    drop(loaded);
    let mut forbidden: Vec<(usize, usize)> = forbidden_base.to_vec();
    forbidden.push((region.as_ptr().addr(), region.len()));
    let (region, ws) = region.split_at_mut(train.ws_offset);
    let views = param_views(train, arena.len(), region.len())?;
    let mut session = Session {
        train,
        plan,
        bindings,
        views: &views,
        arena,
        region,
        ws,
        forbidden: &forbidden,
    };
    let mut state = OptimizerState {
        t: param_t,
        dirty: false,
    };
    run_steps(
        &mut session,
        &loss,
        data_t0,
        forward,
        emit,
        save,
        &mut state,
        #[cfg(feature = "fault-injection")]
        inject_update_error,
    )?;
    debug_assert!(!state.dirty);
    unscale_other_grads(&mut session, shapes)?;
    // Lưu trước khi dựng báo cáo: chữ của tham số lớn dài hơn chính nó, và vùng session
    // còn sống nên checkpoint ghi thẳng từ đó.
    let saved = save_after(&session, &state, data_t0, train.steps, save);
    let tail = report_tail(&session, shapes)?;
    Ok(TrainOutput { tail, saved })
}

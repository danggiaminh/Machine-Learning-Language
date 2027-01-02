//! Dispatcher runtime.
//!
//! Đọc kế hoạch đã qua verifier/budget ở tầng tích hợp và gọi kernel
//! theo offset. Dispatcher không tính lại offset và không cấp phát trong khi
//! chạy: descriptor do runtime dựng nằm ngoài mọi arena của planner và
//! ngoài pool KV; workspace lấy từ lát `scratch` theo luồng do planner cấp.
//!
//! Thứ tự bắt buộc ở đây:
//! 1. Mở session: cổng BLAS (`blas_init::check_ready`) trước, rồi
//!    `query_memory` + `check_resources` đúng một lần, sau init backend và
//!    trước callback giữ chỗ đầu tiên.
//! 2. Trước mọi lời gọi matmul tới cblas: kiểm lại cổng BLAS; init hỏng thì
//!    trả mã gốc của lần hỏng đầu, hoặc X-0214 khi NotRun/Running qua
//!    `check_ready` sẵn có.
//! 3. Trước kernel paged: `PoolMemory::check_call` cho alias vật lý (X-0230);
//!    lỗi thì không gọi kernel.
//! 4. Tham số vô hướng số thực được kiểm miền trước khi gọi kernel:
//!    dispatcher báo lỗi dữ liệu/chưa khai báo cận thay vì để kernel trả
//!    MLL_E_ARG trên lời gọi do compiler sinh.

use crate::blas_init;
use crate::codegen::CodegenMode;
use crate::codegen::fuse::{FusionPlan, FusionRun, fuse_run};
use crate::ffi::MllTensor;
pub use crate::kernel_call::{
    BINARY_PARALLEL_MIN_NUMEL, BLAS_PAIR_PROGRAM_MIN_WORK, BackwardChain, PreparedStep,
    StepRunOptions, affinity_physical_cores, backward_chain_workspace, blas_pair_backward_shape_ok,
    blas_pair_shape_ok, check_scalar_for_tensor, dispatch_adamw_step_checked,
    dispatch_add_backward_checked, dispatch_add_backward_lane_checked, dispatch_add_checked,
    dispatch_amp_unscale_check_checked, dispatch_argmax_checked, dispatch_axpy_checked,
    dispatch_binary_parallel, dispatch_cast_checked, dispatch_copy_checked,
    dispatch_cross_entropy_backward_checked, dispatch_cross_entropy_backward_lane_checked,
    dispatch_cross_entropy_checked, dispatch_dense_attention_backward_checked,
    dispatch_dense_attention_backward_lane_checked, dispatch_dense_attention_checked,
    dispatch_div_backward_checked, dispatch_div_checked, dispatch_embedding_backward_checked,
    dispatch_embedding_checked, dispatch_eq_checked, dispatch_gelu_backward_checked,
    dispatch_gelu_backward_lane_checked, dispatch_gelu_checked,
    dispatch_layernorm_backward_checked, dispatch_layernorm_backward_lane_checked,
    dispatch_layernorm_checked, dispatch_lt_checked, dispatch_masked_fill_backward_checked,
    dispatch_masked_fill_checked, dispatch_matmul_backward_checked, dispatch_matmul_checked,
    dispatch_matmul_fast_checked, dispatch_matmul_gpu_checked, dispatch_matmul_gpu_only,
    dispatch_max_backward_checked, dispatch_max_checked, dispatch_maximum_backward_checked,
    dispatch_maximum_checked, dispatch_mean_backward_checked, dispatch_mean_checked,
    dispatch_minimum_backward_checked, dispatch_minimum_checked, dispatch_mul_backward_checked,
    dispatch_mul_backward_lane_checked, dispatch_mul_checked, dispatch_paged_attention_checked,
    dispatch_paged_kv_write_checked, dispatch_relu_backward_checked,
    dispatch_relu_backward_lane_checked, dispatch_relu_checked, dispatch_rmsnorm_backward_checked,
    dispatch_rmsnorm_checked, dispatch_rope_backward_checked, dispatch_rope_checked,
    dispatch_sample_checked, dispatch_scale_checked, dispatch_silu_backward_checked,
    dispatch_silu_checked, dispatch_softmax_backward_checked, dispatch_softmax_checked,
    dispatch_sub_backward_checked, dispatch_sub_backward_lane_checked, dispatch_sub_checked,
    dispatch_sum_backward_checked, dispatch_sum_checked, dispatch_topk_checked,
    dispatch_view_backward_checked, matmul_executor_threads, run_backward_chain, run_step,
    run_step_scratch_bytes, set_matmul_thread_limit,
};
use crate::kernel_call::{
    UnaryGrad, axpy_workspace, binary_backward_workspace, cast_workspace, copy_workspace,
    cross_entropy_backward_workspace, dense_attention_backward_workspace,
    dense_attention_workspace, embedding_backward_workspace, layernorm_backward_workspace,
    masked_fill_backward_workspace, matmul_backward_workspace, matmul_route_path, matmul_workspace,
    paged_attention_workspace, paged_kv_write_workspace, rmsnorm_backward_workspace,
    rope_backward_workspace, scale_workspace, unary_backward_workspace,
};
pub(crate) use crate::kernel_call::{
    autocast_dest_for_call, binary_flat_contiguous, lock_openblas_gate,
};
use crate::paged_pool::{Operand, PoolError, PoolMemory};
use crate::region::{
    AlignedArena, ArenaPtr, CallEnv, KvCacheView, KvPool, TensorView, ViewSlot, Workspace,
    contiguous_stride,
};
use crate::status_map::map_kernel_status;
use mll_core::autodiff::{
    BackwardGraph, BackwardStep, BinaryKind, ForwardOp, GradRole, Graph, TensorId,
    verify_backward_order,
};
use mll_core::dtype::DType;
use mll_core::layout::validate_output_layout;
use mll_core::lexer::Span;
use mll_core::plan::{
    CompareOpKind, EffectiveArgmax, EffectiveCast, EffectiveCompare, EffectiveCopyCall,
    EffectiveDenseAttn, EffectiveEmbedding, EffectiveMaskedFill, EffectiveNorm, EffectivePagedAttn,
    EffectivePagedKvWrite, EffectiveReduce, EffectiveRope, EffectiveSample, EffectiveScaleAxpy,
    EffectiveSoftmax, EffectiveTopk, KernelPath, MemoryQuery, NormKind, ReduceKind, RegionBlocks,
    ResourceError, ScaleAxpyKind, UnaryOpKind, check_resources,
};
use std::collections::HashMap;
use std::ffi::c_void;

#[derive(Debug, Clone, PartialEq)]
pub enum DispatchError {
    /// Init backend chưa sẵn sàng (mã gốc qua InitCode.to_code()).
    InitNotReady {
        code: mll_core::diag::Code,
        headline: String,
    },
    /// Tài nguyên thật không đủ / không kiểm được.
    Resource(ResourceError),
    /// Kernel trả mã khác OK đã ánh xạ sang chẩn đoán (giữ nguyên Diagnostic).
    KernelStatus {
        status: i32,
        diagnostic: mll_core::diag::Diagnostic,
        stops_session: bool,
    },
    /// Kernel trả mã chưa có ánh xạ (gồm MLL_E_UNSUPPORTED).
    UnmappedStatus { status: i32 },
    /// Pool alias/descriptor hỏng trước khi gọi kernel (X-0230/X-0215/R-0111).
    Pool(PoolError),
    /// Tham số vô hướng ngoài miền cho kiểu tính float.
    ScalarOutOfRange { value: f64, dtype_code: i32 },
    /// Descriptor nằm trong arena/pool mà runtime(quyền ghi) không được chạm.
    DescriptorInsideArena { detail: String },
    /// Workspace căn lề/thiếu so với mức `_workspace` trả.
    WorkspaceTooSmall { needed: usize, provided: usize },
    /// Plan có paged_attention hoặc paged_kv_write nhưng [`run_step`] được
    /// gọi với `StepRunOptions::pool` là `None`. Trả trước cổng BLAS, không
    /// op nào chạy, không callback nào được gọi.
    PagedPoolMissing {
        paged_attn: usize,
        paged_kv_write: usize,
    },
    /// Một bước trong `BackwardGraph` không chạy được: op là
    /// `ForwardOp::Opaque` (chưa có kernel backward), hoặc seed có dtype
    /// runner không ghi được. Runner backward không được lặng lẽ bỏ qua
    /// bước đó: trả lỗi typed này trước khi chạm arena grad.
    BackwardUnsupported { op: String },
    /// Lane gpu: một lời gọi Vulkan hỏng (N-0044, hay R-0111 khi hết bộ nhớ thiết bị).
    Gpu(crate::gpu::GpuError),
}

impl std::fmt::Display for DispatchError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DispatchError::InitNotReady { code, headline } => {
                write!(f, "backend init not ready ({code}): {headline}")
            }
            DispatchError::Resource(e) => write!(f, "{e}"),
            DispatchError::KernelStatus {
                status, diagnostic, ..
            } => {
                write!(f, "kernel status {status}: {}", diagnostic.render())
            }
            DispatchError::UnmappedStatus { status } => {
                write!(f, "kernel status {status} has no mapped diagnostic yet")
            }
            DispatchError::Pool(e) => write!(f, "{e}"),
            DispatchError::ScalarOutOfRange { value, dtype_code } => {
                write!(f, "scalar {value} out of range for dtype code {dtype_code}")
            }
            DispatchError::DescriptorInsideArena { detail } => {
                write!(f, "descriptor inside arena/pool: {detail}")
            }
            DispatchError::WorkspaceTooSmall { needed, provided } => {
                write!(f, "workspace needs {needed} bytes, provided {provided}")
            }
            DispatchError::PagedPoolMissing {
                paged_attn,
                paged_kv_write,
            } => write!(
                f,
                "plan has {paged_attn} paged_attention and {paged_kv_write} paged_kv_write op(s) but run_step got no PoolMemory"
            ),
            DispatchError::Gpu(e) => write!(f, "gpu matmul failed: {e}"),
            DispatchError::BackwardUnsupported { op } => {
                write!(f, "backward op unsupported in run_backward_chain: {op}")
            }
        }
    }
}

impl std::error::Error for DispatchError {}

impl From<PoolError> for DispatchError {
    fn from(error: PoolError) -> Self {
        DispatchError::Pool(error)
    }
}

impl From<ResourceError> for DispatchError {
    fn from(error: ResourceError) -> Self {
        DispatchError::Resource(error)
    }
}

pub(crate) fn map_status(status: i32) -> Result<(), DispatchError> {
    if status == crate::ffi::MLL_OK {
        return Ok(());
    }
    match map_kernel_status(status) {
        Some(mapped) => Err(DispatchError::KernelStatus {
            status,
            diagnostic: mapped.diagnostic,
            stops_session: mapped.stops_session,
        }),
        None => Err(DispatchError::UnmappedStatus { status }),
    }
}

/// Cổng BLAS dùng chung: Ok chỉ khi init đã xong thành công. Không tạo
/// executor đường fast ở đây: executor được tạo lười ở chỗ dùng (xem
/// `ensure_matmul_avx2_executor_once` trong `kernel_call`).
pub fn require_blas_ready() -> Result<(), DispatchError> {
    match blas_init::check_ready() {
        Ok(()) => Ok(()),
        Err(e) => Err(DispatchError::InitNotReady {
            code: e
                .code
                .to_code()
                .expect("init code always maps to a diagnostic code"),
            headline: format!("{e:?}"),
        }),
    }
}

/// Mở session ở mức tài nguyên: cổng BLAS, query đúng một lần, rồi mới gọi
/// callback giữ chỗ của caller. Callback không chạy khi tài nguyên thiếu.
pub fn open_session<F>(
    backend: &dyn MemoryQuery,
    blocks: &RegionBlocks,
    fixed_overhead_bytes: u64,
    mut reserve: F,
) -> Result<(), DispatchError>
where
    F: FnMut() -> Result<(), DispatchError>,
{
    require_blas_ready()?;
    check_resources(backend, blocks, fixed_overhead_bytes).map_err(DispatchError::from)?;
    reserve()
}

fn is_float_compute_dtype(dtype_code: i32) -> bool {
    // F64=1, F32=2, BF16=3, F16=4 theo mll_common.h.
    matches!(dtype_code, 2..=4)
}

pub(crate) fn check_float_scalar(value: f64, dtype_code: i32) -> Result<(), DispatchError> {
    if is_float_compute_dtype(dtype_code) && value.is_finite() && value.abs() > f64::from(f32::MAX)
    {
        return Err(DispatchError::ScalarOutOfRange { value, dtype_code });
    }
    Ok(())
}

/// Cổng NaN/±inf cho tham số vô hướng có miền ngữ nghĩa cấm không-hữu-hạn:
/// `eps` của norm (csrc/ref/norm.h: "NaN, âm, +inf -> MLL_E_ARG") và
/// `lr`, `beta1`, `beta2`, `weight_decay`, `eps` của adamw_step
/// (csrc/ref/adamw.h: cùng miền "NaN, âm, +inf -> MLL_E_ARG", beta < 1).
///
/// KHÔNG áp cho `alpha` của scale/axpy, `scale` của dense/paged attention,
/// hay `value` của masked_fill: header từng op cho phép ±inf/NaN
/// lan truyền theo IEEE cho các tham số đó (scale_axpy.h:9, dense_attention.h:38-40,
/// paged_attention.h:64-66, masked_fill.h f32/bf16/f16 "NaN, ±inf hợp lệ").
/// Cổng này chỉ là lớp kiểm trước phía dispatcher của đúng kiểm `MLL_E_ARG`
/// mà kernel đã làm; mã lỗi dùng chung [`DispatchError::ScalarOutOfRange`]
/// để caller không phải phân biệt "kernel từ chối" với "dispatcher chặn trước".
pub(crate) fn check_finite_scalar(value: f64, dtype_code: i32) -> Result<(), DispatchError> {
    if !value.is_finite() {
        return Err(DispatchError::ScalarOutOfRange { value, dtype_code });
    }
    Ok(())
}

/// Chọn cặp symbol (kernel fn) theo [`KernelPath`] cho một op: bản thuần của
/// phép rẽ nhánh `Ref => ..., Fast => ...` mà các `dispatch_*_checked` dùng,
/// tách ra để test selection mà không gọi FFI thật. Hàm dispatcher thật
/// vẫn giữ nguyên mẫu match-inline như softmax/dense/scale/axpy đã có; hàm
/// này chỉ dùng cho test + làm tài liệu sống của ánh xạ path→symbol.
#[cfg(test)]
pub(crate) fn kernel_for_path<T>(path: KernelPath, ref_fn: T, fast_fn: T) -> T {
    match path {
        KernelPath::Ref => ref_fn,
        KernelPath::Fast => fast_fn,
    }
}

fn check_descriptor_struct(desc: &MllTensor) -> Result<(), DispatchError> {
    // Descriptor hỏng cấu trúc không được qua cổng khoảng cấm lặng lẽ.
    crate::paged_pool::tensor_byte_range(desc).map_err(|status| {
        DispatchError::DescriptorInsideArena {
            detail: format!("malformed descriptor (kernel status {status})"),
        }
    })?;
    Ok(())
}

pub(crate) fn check_descriptors_outside(
    descs: &[&MllTensor],
    forbidden: &[(usize, usize)],
) -> Result<(), DispatchError> {
    for desc in descs {
        check_descriptor_struct(desc)?;
        let desc_addr = *desc as *const MllTensor as usize;
        let desc_hi = desc_addr + core::mem::size_of::<MllTensor>();
        for &(base, len) in forbidden {
            if len == 0 {
                continue;
            }
            let hi = base.saturating_add(len);
            if desc_addr < hi && base < desc_hi {
                return Err(DispatchError::DescriptorInsideArena {
                    detail: "descriptor struct inside arena/pool".to_string(),
                });
            }
        }
    }
    Ok(())
}

/// Kiểm descriptor (bản chụp do dispatcher dựng) không nằm trong mọi khoảng cấm.
///
/// `forbidden` phải gồm CẢ vùng arena `step` lẫn pool KV của phiên:
/// một cặp đơn lẻ chỉ arena sẽ bỏ sót pool. Descriptor hỏng cấu
/// trúc (`tensor_byte_range` báo lỗi) là `Err`, không qua lặng.
pub fn descriptor_outside_arena(
    desc: &MllTensor,
    forbidden: &[(usize, usize)],
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[desc], forbidden)
}

/// Kiểm chỉ ở build debug (release: thân bị `cfg!` khử): khoảng byte `[lo, hi)` mà `desc`
/// chạm được phải nằm trọn trong vùng `[base + offset, base + offset + len)`, số học checked.
/// Tensor rỗng không chạm byte nào; descriptor hỏng cấu trúc để cổng typed của dispatcher báo.
#[inline]
pub(crate) fn debug_check_in_region(
    desc: &MllTensor,
    base: *const c_void,
    offset: usize,
    len: usize,
    what: std::fmt::Arguments<'_>,
) {
    if !cfg!(debug_assertions) {
        return;
    }
    let Ok((lo, hi)) = crate::paged_pool::tensor_byte_range(desc) else {
        return;
    };
    let start = base.addr().checked_add(offset);
    let end = start.and_then(|s| s.checked_add(len));
    debug_assert!(
        lo == hi || matches!((start, end), (Some(s), Some(e)) if s <= lo && hi <= e),
        "{what}: byte [{lo:#x}, {hi:#x}) nằm ngoài vùng {base:p} + {offset} dài {len}"
    );
}

/// Số byte view của `desc` chạm tới, khi nó vượt `slice_bytes`; chạy ở mọi build.
/// Descriptor hỏng cấu trúc (stride âm, dtype lạ, tràn số) trả `None`: cổng
/// `check_descriptors_outside` của dispatcher chối nó trước khi đụng byte nào.
/// `desc_for` cần chối sớm hơn (chuỗi backward ghi grad trước khi gọi kernel) nên tự
/// kiểm `tensor_byte_range` trước khi gọi hàm này.
pub(crate) fn view_overrun(desc: &MllTensor, slice_bytes: u64) -> Option<u64> {
    crate::paged_pool::tensor_byte_range(desc)
        .ok()
        .map(|(lo, hi)| (hi - lo) as u64)
        .filter(|&span| span > slice_bytes)
}

pub(crate) fn workspace_ptr_and_needed(
    needed: usize,
    provided: *mut c_void,
    provided_bytes: usize,
) -> Result<(*mut c_void, usize), DispatchError> {
    if needed == 0 {
        return Ok((core::ptr::null_mut(), 0));
    }
    if provided.is_null() || provided_bytes < needed {
        return Err(DispatchError::WorkspaceTooSmall {
            needed,
            provided: provided_bytes,
        });
    }
    if !(provided as usize).is_multiple_of(crate::ffi::MLL_WS_ALIGN) {
        return Err(DispatchError::WorkspaceTooSmall {
            needed,
            provided: provided_bytes,
        });
    }
    debug_assert!(
        (provided as usize).checked_add(provided_bytes).is_some(),
        "workspace {provided:p} dài {provided_bytes} byte tràn không gian địa chỉ"
    );
    Ok((provided, provided_bytes))
}

/// Gọi một kernel paged sau khi đã kiểm alias vật lý qua pool. Lỗi pool thì
/// không gọi kernel.
pub fn dispatch_paged_with_pool<F>(
    pool: &PoolMemory,
    operands: &[Operand<'_>],
    ws: *const c_void,
    ws_bytes: usize,
    call: F,
) -> Result<(), DispatchError>
where
    F: FnOnce() -> i32,
{
    pool.check_call(operands, ws, ws_bytes)?;
    let status = call();
    map_status(status)
}

/// Một tensor đã cấp phát cho runner: descriptor gốc của caller cộng offset từ StepPlan.
// Mô tả tensor đầu vào của runner: tên khớp PlannedTensor.name, shape/stride/dtype
// theo phần tử như MatmulOperandSpec của planner.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorBinding {
    pub name: String,
    pub dtype_code: i32,
    pub shape: Vec<i64>,
    pub stride: Vec<i64>,
}

/// Băm tên tensor cho các bảng tra của runner. Bảng dựng từ tên trong chương
/// trình của chính người chạy nên không cần chống va chạm cố ý; SipHash mặc định
/// tốn hơn chính phép toán trên tensor nhỏ.
#[derive(Default)]
pub(crate) struct NameHasher(u64);

impl NameHasher {
    #[inline]
    fn mix(&mut self, word: u64) {
        self.0 = (self.0.rotate_left(5) ^ word).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl std::hash::Hasher for NameHasher {
    /// Tên được gom từng từ 8 byte; phần lẻ ghép từng byte nên không lời gọi nào phải
    /// chép một độ dài biến thiên (mỗi tra tên là một lần băm, trên đường nóng).
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut rest = bytes;
        while let Some((word, tail)) = rest.split_first_chunk::<8>() {
            self.mix(u64::from_le_bytes(*word));
            rest = tail;
        }
        if !rest.is_empty() {
            let word = rest
                .iter()
                .rev()
                .fold(0u64, |word, &byte| (word << 8) | u64::from(byte));
            self.mix(word);
        }
    }

    #[inline]
    fn write_u8(&mut self, byte: u8) {
        self.mix(u64::from(byte));
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

pub(crate) type NameMap<'a, V> = HashMap<&'a str, V, std::hash::BuildHasherDefault<NameHasher>>;

/// Map tra tensor của plan theo tên, bản ghi đầu tiên thắng. `run_step`, sàn scratch
/// tự cấp và chuỗi backward cùng dùng hàm này (và hàm cho binding bên dưới) để tên
/// trùng được giải như nhau: sàn đo theo descriptor khác descriptor runner chạy thì
/// scratch cấp thiếu.
fn planned_by_name_first_wins(
    plan: &mll_core::plan::StepPlan,
) -> NameMap<'_, &mll_core::plan::PlannedTensor> {
    let mut map = NameMap::with_capacity_and_hasher(plan.tensors.len(), Default::default());
    for tensor in &plan.tensors {
        map.entry(tensor.name.as_str()).or_insert(tensor);
    }
    map
}

/// Như [`planned_by_name_first_wins`], cho binding của caller.
fn binding_by_name_first_wins(bindings: &[TensorBinding]) -> NameMap<'_, &TensorBinding> {
    let mut map = NameMap::with_capacity_and_hasher(bindings.len(), Default::default());
    for binding in bindings {
        map.entry(binding.name.as_str()).or_insert(binding);
    }
    map
}

/// Dựng view của một tensor đã đặt offset trong plan từ binding của caller:
/// lát `[offset, offset + size)` của `arena` lấy từ plan, dtype/shape/stride lấy
/// từ binding. Hai map lookup do runner dựng một lần cho cả lượt chạy (bản ghi
/// đầu thắng). Tensor lạ, thiếu binding, rank hỏng, lát plan ra ngoài arena,
/// descriptor hỏng cấu trúc (stride âm, dtype lạ, tràn số), view vượt lát plan
/// hay địa chỉ lệch căn đều là [`DispatchError::DescriptorInsideArena`], trước
/// khi kernel nào chạm tensor này: chuỗi backward ghi grad trước khi gọi kernel.
fn desc_for<'v>(
    planned_by_name: &NameMap<'_, &mll_core::plan::PlannedTensor>,
    binding_by_name: &NameMap<'_, &TensorBinding>,
    arena: ArenaPtr<'v>,
    name: &str,
) -> Result<TensorView<'v>, DispatchError> {
    let arena_len = arena.len() as u64;
    let slot = slot_for(planned_by_name, binding_by_name, arena_len, name)?;
    arena.bind(name, &slot)
}

/// Phần của [`desc_for`] không cần arena: mọi kiểm trừ căn lề, với arena dài `arena_len` byte.
fn slot_for(
    planned_by_name: &NameMap<'_, &mll_core::plan::PlannedTensor>,
    binding_by_name: &NameMap<'_, &TensorBinding>,
    arena_len: u64,
    name: &str,
) -> Result<ViewSlot, DispatchError> {
    let planned =
        planned_by_name
            .get(name)
            .copied()
            .ok_or_else(|| DispatchError::DescriptorInsideArena {
                detail: format!("unknown planned tensor {name}"),
            })?;
    let binding =
        binding_by_name
            .get(name)
            .copied()
            .ok_or_else(|| DispatchError::DescriptorInsideArena {
                detail: format!("missing binding for tensor {name}"),
            })?;
    ViewSlot::new(
        name,
        arena_len,
        planned.offset_bytes,
        planned.size_bytes,
        binding.dtype_code,
        &binding.shape,
        &binding.stride,
    )
}

/// Căn lề 64 byte dùng cho bump offset của arena grad trong
/// [`run_backward_chain`] (mỗi tensor bắt đầu ở bội số 64 theo `tensor_id`
/// tăng dần; phần tử đầu của mỗi tensor do đó luôn đủ căn cho mọi dtype).
const BACKWARD_GRAD_ALIGN: usize = 64;

fn backward_align_up(size: usize, align: usize) -> Option<usize> {
    size.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// Bố cục arena grad do [`backward_grad_layout`] tính; mỗi vector đánh chỉ số
/// theo `tensor_id`.
struct GradLayout {
    offsets: Vec<usize>,
    raw_sizes: Vec<usize>,
    numels: Vec<usize>,
    /// Số byte cả arena (bội [`BACKWARD_GRAD_ALIGN`]).
    total: usize,
}

/// Bố cục bump tuần tự của arena grad theo `tensor_id` tăng dần, mỗi tensor chiếm `numel * elem` byte làm tròn lên
/// bội [`BACKWARD_GRAD_ALIGN`]. Mọi phép nhân/cộng đều checked; tràn,
/// chiều âm, rank vượt `MLL_MAX_DIMS`, stride lệch rank, hoặc mã dtype
/// ngoài bảng `DType` là lỗi typed [`DispatchError::DescriptorInsideArena`]
/// (cùng nhóm lỗi cấu trúc mà `desc_for` dùng cho binding hỏng).
fn backward_grad_layout(grad_bindings: &[TensorBinding]) -> Result<GradLayout, DispatchError> {
    let mut offsets = Vec::with_capacity(grad_bindings.len());
    let mut raw_sizes = Vec::with_capacity(grad_bindings.len());
    let mut numels = Vec::with_capacity(grad_bindings.len());
    let mut bump: usize = 0;
    for (id, binding) in grad_bindings.iter().enumerate() {
        let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
        if binding.shape.len() > crate::ffi::MLL_MAX_DIMS
            || binding.stride.len() != binding.shape.len()
        {
            return Err(bad(format!(
                "grad binding {id} ({}) has invalid shape/stride rank",
                binding.name
            )));
        }
        let dtype = DType::from_code(binding.dtype_code).ok_or_else(|| {
            bad(format!(
                "grad binding {id} ({}) has unknown dtype code {}",
                binding.name, binding.dtype_code
            ))
        })?;
        let mut numel: usize = 1;
        for &dim in &binding.shape {
            if dim < 0 {
                return Err(bad(format!(
                    "grad binding {id} ({}) has negative dim {dim}",
                    binding.name
                )));
            }
            numel = numel
                .checked_mul(dim as usize)
                .ok_or_else(|| bad(format!("grad binding {id} numel overflow")))?;
        }
        let raw = numel
            .checked_mul(dtype.size_bytes())
            .ok_or_else(|| bad(format!("grad binding {id} size overflow")))?;
        let aligned = backward_align_up(raw, BACKWARD_GRAD_ALIGN)
            .ok_or_else(|| bad(format!("grad binding {id} size overflow")))?;
        offsets.push(bump);
        raw_sizes.push(raw);
        numels.push(numel);
        bump = bump
            .checked_add(aligned)
            .ok_or_else(|| bad("grad arena size overflow".to_string()))?;
    }
    Ok(GradLayout {
        offsets,
        raw_sizes,
        numels,
        total: bump,
    })
}

/// Tổng bump của `grad_bindings`, tức độ dài arena grad mà bản thô của [`run_backward_chain`] đòi
/// (chữ ký của nó nhận con trỏ không kèm độ dài). Bố cục hỏng cho 0;
/// [`backward_chain_prepare`] báo lỗi đó đúng thứ tự kiểm của nó.
pub(crate) fn backward_grad_bytes(grad_bindings: &[TensorBinding]) -> usize {
    backward_grad_layout(grad_bindings).map_or(0, |layout| layout.total)
}

/// Số slot đóng góp của một bước backward (`BackwardStep::contributions`).
const BACKWARD_SLOTS: usize = 3;

/// Vai trò của slot 0, 1, 2 (khớp `ForwardOp::inputs` của core).
const BACKWARD_SLOT_ROLES: [GradRole; BACKWARD_SLOTS] =
    [GradRole::Primary, GradRole::Secondary, GradRole::Tertiary];

/// View grad của tensor `id`, đã kiểm đủ luật của một đích ghi trước byte ghi đầu tiên của
/// chuỗi: stride không âm, chiều kích thước > 1 không stride 0 hay tự chồng, không tràn, view
/// nằm trong lát bump của nó, data căn theo phần tử. Lọt cổng này thì kernel chối giữa chuỗi
/// (ICE-0512) sau khi arena grad đã bị ghi. Luật hàng-chính riêng của matmul ở
/// [`backward_check_matmul_dest`].
///
/// Grad rỗng (một chiều bằng 0) không chạm byte nào nên stride lưu không mang thông tin địa
/// chỉ, nhưng binding của driver có thể cho stride 0 ở chiều đứng trước chiều rỗng
/// (`[3, 0]` -> `[0, 1]`), trái luật layout (`MLL_E_LAYOUT`): grad rỗng dùng stride liền
/// theo `max(kích thước, 1)`.
fn backward_grad_view<'v>(
    grad: ArenaPtr<'v>,
    offset: usize,
    raw: usize,
    binding: &TensorBinding,
    name: &str,
) -> Result<TensorView<'v>, DispatchError> {
    let shape = binding.shape.as_slice();
    let dense = contiguous_stride(shape);
    let stride = if shape.contains(&0) {
        // `backward_grad_layout` đã chối rank vượt `MLL_MAX_DIMS`.
        &dense[..shape.len()]
    } else {
        binding.stride.as_slice()
    };
    // Hàm core đòi span để gắn vị trí nguồn; descriptor của runner không có vị trí nào.
    let no_span = Span {
        start: 0,
        end: 0,
        line: 0,
        col: 0,
    };
    validate_output_layout(no_span, shape, stride).map_err(|e| {
        let why = e.headline();
        DispatchError::DescriptorInsideArena {
            detail: format!("grad {name}: shape {shape:?} stride {stride:?}: {why}"),
        }
    })?;
    let what = format!("grad {name}");
    grad.view(
        &what,
        offset as u64,
        raw as u64,
        binding.dtype_code,
        shape,
        stride,
    )
}

/// `grad_out` của embedding backward: kernel đòi `idx.shape + [D]`, binding
/// toàn cục giữ đầu ra phẳng 2-D `[r, c·D]` liền (như forward ở
/// [`run_step`]). Chuyển về 3-D `[r, c, D]`, hay `[D]` khi idx vô hướng; view
/// đã đúng hạng giữ nguyên. Layout khác là lỗi cấu trúc.
fn backward_embedding_grad_out<'v>(
    grad_out: TensorView<'v>,
    idx: &TensorView<'_>,
    weight: &TensorView<'_>,
) -> Result<TensorView<'v>, DispatchError> {
    let g = if idx.shape().is_empty() {
        grad_out.squeeze_unit_row()?
    } else {
        grad_out
    };
    if g.shape().len() == idx.shape().len() + 1 {
        return Ok(g);
    }
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    let (&[rows, cols], &[_, d], &[g_rows, g_cols]) = (idx.shape(), weight.shape(), g.shape())
    else {
        return Err(bad(format!(
            "embedding backward: idx/weight/grad_out must be 2-D for flat-to-3-D conversion (idx ndim {}, weight {}, grad_out {})",
            idx.shape().len(),
            weight.shape().len(),
            g.shape().len()
        )));
    };
    let flat = cols
        .checked_mul(d)
        .ok_or_else(|| bad("embedding backward: grad_out width overflow".to_string()))?;
    // Grad rỗng mang stride theo `max(kích thước, 1)` ([`backward_grad_view`]),
    // không phải [flat, 1], và không chạm byte nào: không so stride.
    let empty = rows == 0 || flat == 0;
    if g_rows != rows || g_cols != flat || (!empty && g.stride() != [flat, 1]) {
        return Err(bad(format!(
            "embedding backward: grad_out binding must be contiguous [{rows}, {flat}] stride [{flat}, 1]"
        )));
    }
    // Khác rỗng là [c·D, D, 1]; rỗng thì không chiều nào có stride 0.
    let shape = [rows, cols, d];
    g.reshaped(
        &shape,
        &contiguous_stride(&shape)[..3],
        "embedding backward grad_out",
    )
}

/// Nơi chạy của một bước backward. Vắng (`None`) thì chỉ hỏi workspace.
struct BackwardExec<'v> {
    /// Vùng tạm của chuỗi, dài `temp_bytes` của [`BackwardChainPrep`].
    temp: ArenaPtr<'v>,
    /// Tham số chung của lời gọi kernel; workspace là phần sau vùng tạm.
    env: CallEnv<'v>,
}

/// Bố cục đã tiền kiểm và hai arena của một lượt chuỗi backward. View dựng lúc cần: bố cục đã
/// kiểm một lần, nên gắn vào arena chỉ còn phép so độ dài và căn lề.
struct BackwardChainPrep<'l, 'v> {
    layout: &'l ChainLayout,
    step: ArenaPtr<'v>,
    grad: ArenaPtr<'v>,
}

impl<'v> BackwardChainPrep<'_, 'v> {
    /// View forward theo tensor id, trong arena step.
    fn fwd(&self, id: usize) -> Result<TensorView<'v>, DispatchError> {
        let slot = &self.layout.fwd_slots[id];
        self.step.bind("backward forward operand", slot)
    }

    /// View grad theo tensor id, trong arena grad.
    fn grad(&self, id: usize) -> Result<TensorView<'v>, DispatchError> {
        self.grad.bind("backward grad", &self.layout.grad_slots[id])
    }
}

/// Kết quả tiền kiểm dùng chung cho [`run_backward_chain`] và
/// [`backward_chain_workspace`]: chỉ offset và hình, không con trỏ nào.
pub(crate) struct ChainLayout {
    /// Vị trí của tensor forward trong arena step, và của grad trong arena grad, theo tensor id.
    fwd_slots: Vec<ViewSlot>,
    grad_slots: Vec<ViewSlot>,
    /// Arena grad ngắn nhất chứa mọi lát grad.
    grad_bytes: usize,
    grad_offsets: Vec<usize>,
    grad_raw: Vec<usize>,
    grad_numel: Vec<usize>,
    seed_idx: usize,
    seed_dtype: DType,
    /// `dests[step][slot]`: nơi kernel của bước ghi đóng góp; `None` slot trống.
    dests: Vec<[Option<SlotDest>; BACKWARD_SLOTS]>,
    /// Như `grad_zero` của [`BackwardRouting`].
    grad_zero: Vec<bool>,
    /// Offset ô cast grad_out của matmul autocast, ngay sau các ô đóng góp
    /// (bội 64, không trùng ô đóng góp nào).
    cast_off: usize,
    /// Vùng tạm: (số slot phải cộng dồn lớn nhất trong một bước) ô đóng
    /// góp, rồi ô cast grad_out (grad_out đã cast lớn nhất, căn 64; 0 byte
    /// khi không matmul nào cần cast). 0 byte khi không có cả hai.
    temp_bytes: usize,
    /// Số byte `ws` chính xác: vùng tạm cộng scratch kernel lớn nhất.
    total_needed: usize,
    has_matmul: bool,
}

/// Đích đã route của một slot; `target` là tensor id nhận grad.
enum SlotDest {
    /// Ghi thẳng vào grad của `target`.
    Grad { target: usize },
    /// Ghi vào ô `cell` của vùng tạm rồi cộng vào grad của `target`; ô liền, cùng dtype và shape
    /// với grad đó.
    Temp { target: usize, cell: ViewSlot },
}

impl ChainLayout {
    /// Số byte `ws` chính xác mà [`ChainCore::run`] cần.
    pub(crate) fn total_needed(&self) -> usize {
        self.total_needed
    }
}

/// dtype mà `grad_out` của một bước `Matmul2D` phải cast về trước khi gọi
/// kernel: `grad_out` f32 (theo `out`) với `a`, `b` hiệu dụng cùng bf16 hoặc
/// cùng f16 (bản copy autocast), tức forward đã nhân ở dtype nửa rồi đổi kết
/// quả sang f32. Tổ hợp khác trả `None`, kernel nhận nguyên descriptor và tự
/// chối dtype lệch như cũ.
fn matmul_grad_out_cast_dtype(grad_out: i32, a: i32, b: i32) -> Option<DType> {
    match (DType::from_code(grad_out), DType::from_code(a)) {
        (Some(DType::F32), Some(dt @ (DType::BF16 | DType::F16))) if a == b => Some(dt),
        _ => None,
    }
}

/// Cấu trúc đầu vào của [`backward_chain_prepare`]: số grad binding, thứ tự đồ
/// thị backward, id của seed. `n` là `forward_names.len()`.
fn backward_prepare_check_inputs(
    graph: &Graph,
    backward: &BackwardGraph,
    grad_bindings: &[TensorBinding],
    n: usize,
    seed_id: TensorId,
) -> Result<(), DispatchError> {
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    if grad_bindings.len() != n {
        return Err(bad(format!(
            "grad_bindings len {} != forward_names len {n}",
            grad_bindings.len()
        )));
    }
    // Thứ tự bước, đủ 3 slot và toán hạng phụ là bất biến của core; lỗi ở
    // đây là đồ thị backward do caller cấp hỏng cấu trúc.
    verify_backward_order(graph, backward)
        .map_err(|e| bad(format!("backward graph order invalid: {e}")))?;
    if (seed_id as usize) >= n {
        return Err(bad(format!(
            "seed tensor id {seed_id} outside forward_names len {n}"
        )));
    }
    Ok(())
}

/// View forward theo tensor id, để tiền kiểm và ghi vị trí vào [`ChainLayout`].
fn backward_prepare_fwd_views<'v>(
    forward_names: &[String],
    planned_by_name: &NameMap<'_, &mll_core::plan::PlannedTensor>,
    binding_by_name: &NameMap<'_, &TensorBinding>,
    step: ArenaPtr<'v>,
) -> Result<Vec<TensorView<'v>>, DispatchError> {
    // View forward của mọi tensor (kể cả toán hạng phụ): tensor
    // thiếu trong plan/bindings lỗi trước khi arena grad bị chạm.
    let mut fwd_views = Vec::with_capacity(forward_names.len());
    for (id, name) in forward_names.iter().enumerate() {
        let view = desc_for(planned_by_name, binding_by_name, step, name).map_err(|e| match e {
            DispatchError::DescriptorInsideArena { detail } => {
                DispatchError::DescriptorInsideArena {
                    detail: format!("tensor {id} ({name}): {detail}"),
                }
            }
            other => other,
        })?;
        fwd_views.push(view);
    }
    Ok(fwd_views)
}

/// Đối chiếu grad binding với forward binding cùng tên cho
/// [`backward_chain_prepare`].
fn backward_prepare_check_grad_bindings(
    forward_names: &[String],
    binding_by_name: &NameMap<'_, &TensorBinding>,
    grad_bindings: &[TensorBinding],
) -> Result<(), DispatchError> {
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    let n = forward_names.len();
    // Grad phải cùng shape/dtype với forward của chính tensor đó.
    for id in 0..n {
        let fb = binding_by_name
            .get(forward_names[id].as_str())
            .copied()
            .ok_or_else(|| {
                bad(format!(
                    "missing forward binding for tensor {id} ({})",
                    forward_names[id]
                ))
            })?;
        let gb = &grad_bindings[id];
        if gb.dtype_code != fb.dtype_code || gb.shape != fb.shape {
            return Err(bad(format!(
                "grad binding {id} ({}) dtype/shape mismatch with forward binding",
                forward_names[id]
            )));
        }
    }
    Ok(())
}

/// `(seed_idx, seed_dtype)` của [`BackwardChainPrep`]. `seed_value` vắng thì chỉ
/// kiểm dtype.
fn backward_prepare_seed(
    grad_bindings: &[TensorBinding],
    seed_id: TensorId,
    seed_value: Option<f64>,
) -> Result<(usize, DType), DispatchError> {
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    // Tiền kiểm seed theo dtype của grad binding đích.
    let seed_idx = seed_id as usize;
    let seed_dtype = DType::from_code(grad_bindings[seed_idx].dtype_code).ok_or_else(|| {
        bad(format!(
            "seed tensor {seed_id} has unknown dtype code {}",
            grad_bindings[seed_idx].dtype_code
        ))
    })?;
    match (seed_dtype, seed_value) {
        (DType::F64, _) | (DType::F32 | DType::I64, None) => {}
        (DType::F32, Some(v)) => check_float_scalar(v, seed_dtype.code())?,
        (DType::I64, Some(v)) => {
            if !v.is_finite() || v < -9223372036854775808.0 || v >= 9223372036854775808.0 {
                return Err(DispatchError::ScalarOutOfRange {
                    value: v,
                    dtype_code: seed_dtype.code(),
                });
            }
        }
        (other, _) => {
            return Err(DispatchError::BackwardUnsupported {
                op: format!(
                    "seed write for dtype {} (code {})",
                    other.name(),
                    other.code()
                ),
            });
        }
    }
    Ok((seed_idx, seed_dtype))
}

/// Đích của `mll_matmul_backward` (grad_a, grad_b) chỉ nhận hàng-chính (`matmul_backward.h`):
/// `cols > 1` thì stride cuối 1, `rows > 1` thì stride đầu >= `cols`. Đích rỗng không bị kiểm,
/// như kernel. Lời gọi ở vòng hỏi workspace nên grad cột-chính bị chối typed trước khi arena
/// grad bị ghi.
fn backward_check_matmul_dest(dest: &TensorView<'_>, what: &str) -> Result<(), DispatchError> {
    let (&[rows, cols], &[s0, s1]) = (dest.shape(), dest.stride()) else {
        return Ok(());
    };
    if rows == 0 || cols == 0 || (cols <= 1 || s1 == 1) && (rows == 1 || s0 >= cols) {
        return Ok(());
    }
    Err(DispatchError::DescriptorInsideArena {
        detail: format!(
            "matmul backward {what}: shape [{rows}, {cols}] stride [{s0}, {s1}] is not row-major"
        ),
    })
}

/// View grad theo tensor id: arena grad khác null khi có byte grad, rồi view
/// của mọi tensor (kể cả toán hạng phụ) qua [`backward_grad_view`].
fn backward_prepare_grad_views<'v>(
    forward_names: &[String],
    grad_bindings: &[TensorBinding],
    grad: ArenaPtr<'v>,
    layout: &GradLayout,
) -> Result<Vec<TensorView<'v>>, DispatchError> {
    if grad.is_null() && layout.raw_sizes.iter().any(|&r| r > 0) {
        return Err(DispatchError::DescriptorInsideArena {
            detail: "null grad arena".to_string(),
        });
    }
    // Grad lấy stride từ binding còn lát bump chỉ rộng numel*elem: descriptor hỏng hay
    // view vượt lát bị chối ở đây, trước khi arena grad bị ghi.
    forward_names
        .iter()
        .zip(grad_bindings)
        .enumerate()
        .map(|(id, (name, binding))| {
            let (offset, raw) = (layout.offsets[id], layout.raw_sizes[id]);
            backward_grad_view(grad, offset, raw, binding, name)
        })
        .collect()
}

/// Kết quả của [`backward_prepare_routing`].
struct BackwardRouting {
    /// `routing[step][slot]`: `Some(true)` đóng góp vào vùng tạm rồi cộng,
    /// `Some(false)` ghi thẳng vào grad của đích, `None` slot trống.
    routing: Vec<[Option<bool>; BACKWARD_SLOTS]>,
    /// Theo tensor id: phải xoá 0 grad trước chuỗi. `false` khi lần chạm đầu
    /// tiên là một kernel ghi thẳng: mọi kernel backward ghi đủ từng phần tử
    /// đích và không đọc nội dung cũ.
    grad_zero: Vec<bool>,
    /// Raw size của tensor cộng dồn lớn nhất.
    max_accum_raw: usize,
    /// Số slot phải cộng dồn lớn nhất trong một bước.
    max_accum_cells: usize,
    has_matmul: bool,
}

/// Tiền kiểm từng bước và routing cộng dồn của [`backward_chain_prepare`]. `n` là
/// `forward_names.len()`.
fn backward_prepare_routing(
    backward: &BackwardGraph,
    n: usize,
    grad_bindings: &[TensorBinding],
    grad_raw: &[usize],
    seed_idx: usize,
) -> Result<BackwardRouting, DispatchError> {
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    // Tiền kiểm từng bước + mô phỏng touched để chốt routing cộng dồn.
    // Seed được coi là đã chạm đích của nó.
    let mut touched = vec![false; n];
    touched[seed_idx] = true;
    let mut grad_zero = vec![true; n];
    // grad bị một bước đọc làm grad_out trước mọi đóng góp: giữ xoá 0.
    let mut read_untouched = vec![false; n];
    let mut max_accum_raw: usize = 0;
    let mut max_accum_cells: usize = 0;
    let mut has_matmul = false;
    let mut routing: Vec<[Option<bool>; BACKWARD_SLOTS]> = Vec::with_capacity(backward.steps.len());
    for step in &backward.steps {
        if let ForwardOp::Opaque { kind, .. } = step.op {
            return Err(DispatchError::BackwardUnsupported {
                op: format!("{kind} (no backward kernel)"),
            });
        }
        has_matmul |= matches!(step.op, ForwardOp::Matmul2D { .. });
        let inputs = step.op.inputs();
        let out_of_range = std::iter::once(step.out)
            .chain(inputs.iter().copied())
            .chain(step.op.aux_inputs())
            .find(|&id| id as usize >= n);
        if let Some(id) = out_of_range {
            return Err(bad(format!(
                "backward step {} tensor {id} outside forward_names len {n}",
                step.index
            )));
        }
        // Phòng thủ: verify_backward_order đã kiểm cả 3 slot; giữ để
        // routing không bao giờ đọc slot lệch.
        let mut flags: [Option<bool>; BACKWARD_SLOTS] = [None; BACKWARD_SLOTS];
        if !touched[step.out as usize] {
            read_untouched[step.out as usize] = true;
        }
        for (slot, flag) in flags.iter_mut().enumerate() {
            match (step.contributions[slot], inputs.get(slot)) {
                (None, None) => {}
                (Some(c), Some(&input))
                    if c.target == input
                        && c.role == BACKWARD_SLOT_ROLES[slot]
                        && c.step_index == step.index =>
                {
                    let target = input as usize;
                    if touched[target] {
                        // Cộng dồn chỉ qua axpy (dtype số thực); không kernel
                        // backward nào ghép được hai nhánh grad số nguyên.
                        let code = grad_bindings[target].dtype_code;
                        match DType::from_code(code) {
                            Some(DType::F64 | DType::F32 | DType::BF16 | DType::F16) => {}
                            Some(other) => {
                                return Err(DispatchError::BackwardUnsupported {
                                    op: format!("grad accumulation for dtype {}", other.name()),
                                });
                            }
                            None => {
                                return Err(DispatchError::BackwardUnsupported {
                                    op: format!("grad accumulation for dtype code {code}"),
                                });
                            }
                        }
                        *flag = Some(true);
                        max_accum_raw = max_accum_raw.max(grad_raw[target]);
                    } else {
                        *flag = Some(false);
                        grad_zero[target] = read_untouched[target];
                    }
                    touched[target] = true;
                }
                _ => {
                    return Err(bad(format!(
                        "backward step {} slot {slot} contribution mismatch",
                        step.index
                    )));
                }
            }
        }
        let cells = flags.iter().filter(|f| **f == Some(true)).count();
        max_accum_cells = max_accum_cells.max(cells);
        routing.push(flags);
    }
    Ok(BackwardRouting {
        routing,
        grad_zero,
        max_accum_raw,
        max_accum_cells,
        has_matmul,
    })
}

/// Bố cục vùng tạm: `(accum_unit, cast_off, temp_bytes)` của
/// [`BackwardChainPrep`].
fn backward_prepare_temp_layout(
    backward: &BackwardGraph,
    grad_bindings: &[TensorBinding],
    grad_numel: &[usize],
    max_accum_raw: usize,
    max_accum_cells: usize,
) -> Result<(usize, usize, usize), DispatchError> {
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    let accum_unit = backward_align_up(max_accum_raw, BACKWARD_GRAD_ALIGN)
        .ok_or_else(|| bad("backward temp size overflow".to_string()))?;
    let cast_off = accum_unit
        .checked_mul(max_accum_cells)
        .ok_or_else(|| bad("backward temp size overflow".to_string()))?;
    // Ô cast grad_out của matmul autocast: grad_out lớn nhất theo dtype đích.
    let mut max_cast_raw: usize = 0;
    for step in &backward.steps {
        if let ForwardOp::Matmul2D { a, b } = step.op {
            let out = step.out as usize;
            let cast = matmul_grad_out_cast_dtype(
                grad_bindings[out].dtype_code,
                grad_bindings[a as usize].dtype_code,
                grad_bindings[b as usize].dtype_code,
            );
            if let Some(dt) = cast {
                let raw = grad_numel[out]
                    .checked_mul(dt.size_bytes())
                    .ok_or_else(|| bad("backward temp size overflow".to_string()))?;
                max_cast_raw = max_cast_raw.max(raw);
            }
        }
    }
    let cast_unit = backward_align_up(max_cast_raw, BACKWARD_GRAD_ALIGN)
        .ok_or_else(|| bad("backward temp size overflow".to_string()))?;
    let temp_bytes = cast_off
        .checked_add(cast_unit)
        .ok_or_else(|| bad("backward temp size overflow".to_string()))?;
    Ok((accum_unit, cast_off, temp_bytes))
}

/// Đích của mọi slot theo `routing`. Trong một bước, slot phải cộng dồn thứ r (đếm theo slot
/// tăng dần) dùng ô r của vùng tạm, mỗi ô `accum_unit` byte.
fn backward_prepare_dests(
    backward: &BackwardGraph,
    routing: &[[Option<bool>; BACKWARD_SLOTS]],
    grad_slots: &[ViewSlot],
    grad_raw: &[usize],
    accum_unit: usize,
    temp_bytes: usize,
) -> Result<Vec<[Option<SlotDest>; BACKWARD_SLOTS]>, DispatchError> {
    let mut dests = Vec::with_capacity(routing.len());
    for (step, flags) in backward.steps.iter().zip(routing) {
        let mut row = [const { None }; BACKWARD_SLOTS];
        let mut cells = 0;
        for ((dest, flag), id) in row.iter_mut().zip(flags).zip(step.op.inputs()) {
            let target = id as usize;
            *dest = match flag {
                None => None,
                Some(false) => Some(SlotDest::Grad { target }),
                Some(true) => {
                    let offset = cells * accum_unit;
                    cells += 1;
                    let shape = grad_slots[target].shape();
                    let cell = ViewSlot::new(
                        "backward temp cell",
                        temp_bytes as u64,
                        offset as u64,
                        grad_raw[target] as u64,
                        grad_slots[target].dtype_code(),
                        shape,
                        &contiguous_stride(shape)[..shape.len()],
                    )?;
                    Some(SlotDest::Temp { target, cell })
                }
            };
        }
        dests.push(row);
    }
    Ok(dests)
}

/// Số byte scratch kernel lớn nhất mà một bước của chuỗi cần. Bố cục của `prep` chỉ còn
/// `total_needed` chưa có giá trị.
fn backward_prepare_kernel_scratch(
    prep: &BackwardChainPrep<'_, '_>,
    path: KernelPath,
    backward: &BackwardGraph,
) -> Result<usize, DispatchError> {
    // Hỏi workspace kernel bằng đúng hàm *_workspace của từng wrapper, gồm
    // axpy của đường cộng dồn.
    let mut kernel_needed_max: usize = 0;
    for (si, step) in backward.steps.iter().enumerate() {
        let needed = backward_step_call(prep, si, step, path, None)?;
        kernel_needed_max = kernel_needed_max.max(needed);
    }
    Ok(kernel_needed_max)
}

/// Tiền kiểm toàn bộ chuỗi backward, không ghi byte nào: cấu trúc đồ thị,
/// binding, seed, routing cộng dồn, tham số vô hướng của kernel và số byte
/// workspace. `seed_value` vắng thì chỉ kiểm dtype của seed.
/// Mỗi pha nằm ở một hàm `backward_prepare_*`; thứ tự gọi là thứ tự báo lỗi.
/// Chỉ dựng view và gọi các hàm `*_workspace`, nên `step` và `grad` có thể chưa
/// khởi tạo.
#[allow(clippy::too_many_arguments)]
pub(crate) fn backward_chain_prepare<'v>(
    plan: &mll_core::plan::StepPlan,
    graph: &Graph,
    backward: &BackwardGraph,
    forward_names: &[String],
    bindings: &[TensorBinding],
    grad_bindings: &[TensorBinding],
    step: ArenaPtr<'v>,
    grad: ArenaPtr<'v>,
    seed_id: TensorId,
    seed_value: Option<f64>,
) -> Result<ChainLayout, DispatchError> {
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    let n = forward_names.len();
    backward_prepare_check_inputs(graph, backward, grad_bindings, n, seed_id)?;
    let planned_by_name = planned_by_name_first_wins(plan);
    let binding_by_name = binding_by_name_first_wins(bindings);
    let fwd_views =
        backward_prepare_fwd_views(forward_names, &planned_by_name, &binding_by_name, step)?;
    let layout = backward_grad_layout(grad_bindings)?;
    backward_prepare_check_grad_bindings(forward_names, &binding_by_name, grad_bindings)?;
    let (seed_idx, seed_dtype) = backward_prepare_seed(grad_bindings, seed_id, seed_value)?;
    let grad_views = backward_prepare_grad_views(forward_names, grad_bindings, grad, &layout)?;
    let BackwardRouting {
        routing,
        max_accum_raw,
        max_accum_cells,
        has_matmul,
        grad_zero,
    } = backward_prepare_routing(backward, n, grad_bindings, &layout.raw_sizes, seed_idx)?;
    let (accum_unit, cast_off, temp_bytes) = backward_prepare_temp_layout(
        backward,
        grad_bindings,
        &layout.numels,
        max_accum_raw,
        max_accum_cells,
    )?;
    let slots = |arena: ArenaPtr<'v>, views: &[TensorView<'v>]| {
        let named = forward_names.iter().zip(views);
        let slots = named.map(|(name, view)| arena.slot_of(name, view));
        slots.collect::<Result<Vec<_>, _>>()
    };
    let fwd_slots = slots(step, &fwd_views)?;
    let grad_slots = slots(grad, &grad_views)?;
    let dests = backward_prepare_dests(
        backward,
        &routing,
        &grad_slots,
        &layout.raw_sizes,
        accum_unit,
        temp_bytes,
    )?;
    let mut chain = ChainLayout {
        fwd_slots,
        grad_slots,
        // Lát cuối của bố cục bump kết thúc xa nhất; lát sau bắt đầu sau lát trước.
        grad_bytes: match (layout.offsets.last(), layout.raw_sizes.last()) {
            (Some(offset), Some(raw)) => offset + raw,
            _ => 0,
        },
        grad_offsets: layout.offsets,
        grad_raw: layout.raw_sizes,
        grad_numel: layout.numels,
        seed_idx,
        seed_dtype,
        dests,
        grad_zero,
        cast_off,
        temp_bytes,
        total_needed: 0,
        has_matmul,
    };
    let prep = BackwardChainPrep {
        layout: &chain,
        step,
        grad,
    };
    let kernel_needed_max = backward_prepare_kernel_scratch(&prep, plan.kernel_path, backward)?;
    chain.total_needed = temp_bytes
        .checked_add(kernel_needed_max)
        .ok_or_else(|| bad("backward workspace size overflow".to_string()))?;
    Ok(chain)
}

/// Phần chung của một lời gọi [`backward_step_call`], truyền cho hàm của từng
/// nhóm op. Các hàm đó nhận riêng `env`: vắng thì trả số byte workspace, có thì
/// chạy kernel và trả 0.
struct BackwardStepCtx<'c, 'v> {
    prep: &'c BackwardChainPrep<'c, 'v>,
    si: usize,
    step: &'c BackwardStep,
    path: KernelPath,
    /// Vùng tạm; vắng ở chế độ hỏi.
    temp: Option<ArenaPtr<'v>>,
    /// View grad của `step.out`.
    grad_out: TensorView<'v>,
}

impl<'v> BackwardStepCtx<'_, 'v> {
    /// View forward theo tensor id.
    fn fwd(&self, id: TensorId) -> Result<TensorView<'v>, DispatchError> {
        self.prep.fwd(id as usize)
    }

    /// View liền ở `offset` của vùng tạm, cùng shape với tensor `id`, kiểu `dtype_code` rộng
    /// không quá dtype của tensor đó. Chế độ hỏi chưa có vùng tạm nên neo trên chính lát grad
    /// của `id`: các hàm `*_workspace` không đọc data và không phụ thuộc địa chỉ.
    fn temp_view(
        &self,
        offset: usize,
        id: usize,
        dtype_code: i32,
    ) -> Result<TensorView<'v>, DispatchError> {
        let prep = self.prep;
        let (arena, offset) = match self.temp {
            Some(temp) => (temp, offset),
            None => (prep.grad, prep.layout.grad_offsets[id]),
        };
        let elem = DType::from_code(dtype_code).map_or(1, DType::size_bytes);
        // `numel * elem` đã tính checked khi dựng `prep`.
        let size = prep.layout.grad_numel[id] as u64 * elem as u64;
        let shape = prep.layout.grad_slots[id].shape();
        let stride = contiguous_stride(shape);
        arena.view(
            "backward temp cell",
            offset as u64,
            size,
            dtype_code,
            shape,
            &stride[..shape.len()],
        )
    }

    /// View của ô đóng góp `cell` cho grad của tensor `target`.
    fn contrib(&self, target: usize, cell: &ViewSlot) -> Result<TensorView<'v>, DispatchError> {
        match self.temp {
            Some(temp) => temp.bind("backward temp cell", cell),
            // Chế độ hỏi: offset không dùng tới.
            None => self.temp_view(0, target, cell.dtype_code()),
        }
    }

    /// Đích đã route của slot: grad của tensor đích hoặc ô đóng góp. Nhờ vậy các đích của
    /// một kernel không chồng nhau kể cả khi một tensor ở nhiều slot.
    fn dest(&self, slot: usize) -> Result<TensorView<'v>, DispatchError> {
        match &self.prep.layout.dests[self.si][slot] {
            Some(SlotDest::Temp { target, cell }) => self.contrib(*target, cell),
            Some(SlotDest::Grad { target }) => self.prep.grad(*target),
            None => Err(DispatchError::DescriptorInsideArena {
                detail: format!(
                    "backward step {} slot {slot} has no routed destination",
                    self.step.index
                ),
            }),
        }
    }
}

/// Kernel backward của matmul 2-D cho [`backward_step_call`], kèm cast
/// `grad_out` khi autocast.
fn backward_matmul_call(
    ctx: &BackwardStepCtx<'_, '_>,
    env: Option<&mut CallEnv<'_>>,
    a: TensorId,
    b: TensorId,
) -> Result<usize, DispatchError> {
    let grad_out = ctx.grad_out;
    let (ga, gb, a, b) = (ctx.dest(0)?, ctx.dest(1)?, ctx.fwd(a)?, ctx.fwd(b)?);
    backward_check_matmul_dest(&ga, "grad_a")?;
    backward_check_matmul_dest(&gb, "grad_b")?;
    // Autocast: grad_out cast về dtype của a vào ô cast riêng (sau
    // các ô đóng góp), kernel đọc ô đó làm grad_out.
    let cast = matmul_grad_out_cast_dtype(grad_out.desc().dtype, a.desc().dtype, b.desc().dtype);
    let go = match cast {
        Some(dt) => ctx.temp_view(ctx.prep.layout.cast_off, ctx.step.out as usize, dt.code())?,
        None => grad_out,
    };
    let Some(env) = env else {
        let mm = matmul_backward_workspace(&ga, &gb, &go, &a, &b);
        let cv = match cast {
            Some(_) => cast_workspace(ctx.path, &go, &grad_out),
            None => 0,
        };
        return Ok(mm.max(cv));
    };
    if cast.is_some() {
        env.cast(&go, &grad_out)?;
    }
    env.matmul_backward(&ga, &gb, &go, &a, &b)?;
    Ok(0)
}

/// Kernel backward của nhóm norm cho [`backward_step_call`]: rmsnorm, layernorm.
/// Weight, bias và grad của chúng thành 1-D `[D]`: kernel đòi ndim 1
/// (`rmsnorm_bwd.h`, `layernorm_bwd.h`), binding toàn cục giữ shape khai báo `[1, D]`.
fn backward_norm_call(
    ctx: &BackwardStepCtx<'_, '_>,
    env: Option<&mut CallEnv<'_>>,
) -> Result<usize, DispatchError> {
    let what = "backward norm weight";
    let go = &ctx.grad_out;
    match ctx.step.op {
        ForwardOp::RmsNorm {
            x,
            weight,
            eps_bits,
        } => {
            let gx = ctx.dest(0)?;
            let gw = ctx.dest(1)?.last_dim_vector(what)?;
            let (x, w) = (ctx.fwd(x)?, ctx.fwd(weight)?.last_dim_vector(what)?);
            let eps = f64::from_bits(eps_bits);
            let Some(env) = env else {
                check_finite_scalar(eps, gx.desc().dtype)?;
                check_float_scalar(eps, gx.desc().dtype)?;
                return Ok(rmsnorm_backward_workspace(&gx, &gw, go, &x, &w, eps));
            };
            env.rmsnorm_backward(&gx, &gw, go, &x, &w, eps)?;
        }
        ForwardOp::LayerNorm {
            x,
            weight,
            bias,
            eps_bits,
        } => {
            let gx = ctx.dest(0)?;
            let gw = ctx.dest(1)?.last_dim_vector(what)?;
            let gb = ctx.dest(2)?.last_dim_vector(what)?;
            let x = ctx.fwd(x)?;
            let w = ctx.fwd(weight)?.last_dim_vector(what)?;
            let b = ctx.fwd(bias)?.last_dim_vector(what)?;
            let eps = f64::from_bits(eps_bits);
            let Some(env) = env else {
                check_finite_scalar(eps, gx.desc().dtype)?;
                check_float_scalar(eps, gx.desc().dtype)?;
                return Ok(layernorm_backward_workspace(
                    &gx, &gw, &gb, go, &x, &w, &b, eps,
                ));
            };
            env.layernorm_backward(&gx, &gw, &gb, go, &x, &w, &b, eps)?;
        }
        _ => unreachable!("op outside this group: {:?}", ctx.step.op),
    }
    Ok(0)
}

/// Kernel backward của nhóm op một đầu vào cho [`backward_step_call`]: softmax,
/// silu, gelu, relu, reduce.
fn backward_unary_call(
    ctx: &BackwardStepCtx<'_, '_>,
    env: Option<&mut CallEnv<'_>>,
    kind: UnaryGrad,
    x: TensorId,
) -> Result<usize, DispatchError> {
    let (gx, x) = (ctx.dest(0)?, ctx.fwd(x)?);
    let Some(env) = env else {
        return Ok(unary_backward_workspace(kind, &gx, &ctx.grad_out, &x));
    };
    env.unary_backward(kind, &gx, &ctx.grad_out, &x)?;
    Ok(0)
}

/// Kernel backward của phép nhị phân cho [`backward_step_call`].
fn backward_binary_call(
    ctx: &BackwardStepCtx<'_, '_>,
    env: Option<&mut CallEnv<'_>>,
    kind: BinaryKind,
    a: TensorId,
    b: TensorId,
) -> Result<usize, DispatchError> {
    let (ga, gb, a, b) = (ctx.dest(0)?, ctx.dest(1)?, ctx.fwd(a)?, ctx.fwd(b)?);
    let go = &ctx.grad_out;
    let Some(env) = env else {
        return Ok(binary_backward_workspace(kind, &ga, &gb, go, &a, &b));
    };
    env.binary_backward(kind, &ga, &gb, go, &a, &b)?;
    Ok(0)
}

/// Kernel backward của nhóm op có toán hạng phụ (không nhận gradient) cho
/// [`backward_step_call`]: cross entropy, embedding, masked_fill, rope.
fn backward_aux_operand_call(
    ctx: &BackwardStepCtx<'_, '_>,
    env: Option<&mut CallEnv<'_>>,
) -> Result<usize, DispatchError> {
    let go = &ctx.grad_out;
    match ctx.step.op {
        ForwardOp::CrossEntropyMean { logits, target } => {
            let (gl, l) = (ctx.dest(0)?, ctx.fwd(logits)?);
            let t = ctx
                .fwd(target)?
                .flatten_contiguous("cross entropy target")?;
            let Some(env) = env else {
                return Ok(cross_entropy_backward_workspace(&gl, go, &l, &t));
            };
            env.cross_entropy_backward(&gl, go, &l, &t)?;
        }
        ForwardOp::Embedding { idx, weight } => {
            let (gw, w) = (ctx.dest(0)?, ctx.fwd(weight)?);
            let idx = vector_idx(ctx.fwd(idx)?, go)?;
            let go = backward_embedding_grad_out(*go, &idx, &w)?;
            let Some(env) = env else {
                return Ok(embedding_backward_workspace(&gw, &go, &idx, &w));
            };
            env.embedding_backward(&gw, &go, &idx, &w)?;
        }
        ForwardOp::MaskedFill { x, mask } => {
            let (gx, x, m) = (ctx.dest(0)?, ctx.fwd(x)?, ctx.fwd(mask)?);
            let Some(env) = env else {
                return Ok(masked_fill_backward_workspace(&gx, go, &x, &m));
            };
            env.masked_fill_backward(&gx, go, &x, &m)?;
        }
        ForwardOp::Rope { x, cos, sin, heads } => {
            let gx = ctx.dest(0)?.rope_head_view(heads, heads)?;
            let go = go.rope_head_view(heads, heads)?;
            let x = ctx.fwd(x)?.rope_head_view(heads, heads)?;
            let c = ctx.fwd(cos)?.rope_head_view(heads, 1)?;
            let s = ctx.fwd(sin)?.rope_head_view(heads, 1)?;
            let Some(env) = env else {
                return Ok(rope_backward_workspace(&gx, &go, &x, &c, &s));
            };
            env.rope_backward(&gx, &go, &x, &c, &s)?;
        }
        _ => unreachable!("op outside this group: {:?}", ctx.step.op),
    }
    Ok(0)
}

/// Kernel backward của dense attention cho [`backward_step_call`]; lane theo
/// `plan.kernel_path` như forward.
fn backward_dense_attn_call(
    ctx: &BackwardStepCtx<'_, '_>,
    env: Option<&mut CallEnv<'_>>,
    [q, k, v]: [TensorId; 3],
    scale_bits: u64,
    is_causal: bool,
) -> Result<usize, DispatchError> {
    let (gq, gk, gv) = (ctx.dest(0)?, ctx.dest(1)?, ctx.dest(2)?);
    let (q, k, v) = (ctx.fwd(q)?, ctx.fwd(k)?, ctx.fwd(v)?);
    let go = &ctx.grad_out;
    let scale = f64::from_bits(scale_bits);
    let Some(env) = env else {
        check_float_scalar(scale, gq.desc().dtype)?;
        return Ok(dense_attention_backward_workspace(
            ctx.path, &gq, &gk, &gv, go, &q, &k, &v,
        ));
    };
    env.dense_attention_backward(&gq, &gk, &gv, go, &q, &k, &v, scale, is_causal)?;
    Ok(0)
}

/// Kernel backward của nhóm op chỉ cần `grad_out` cho [`backward_step_call`]:
/// copy, cast, scale.
fn backward_copy_cast_scale_call(
    ctx: &BackwardStepCtx<'_, '_>,
    env: Option<&mut CallEnv<'_>>,
) -> Result<usize, DispatchError> {
    let gx = ctx.dest(0)?;
    let go = &ctx.grad_out;
    match (&ctx.step.op, env) {
        (ForwardOp::Identity { .. }, None) => return Ok(copy_workspace(&gx, go)),
        (ForwardOp::Identity { .. }, Some(env)) => env.copy(&gx, go)?,
        // grad_out (dtype của out) cast về dtype của x.
        (ForwardOp::Cast { .. }, None) => return Ok(cast_workspace(ctx.path, &gx, go)),
        (ForwardOp::Cast { .. }, Some(env)) => env.cast(&gx, go)?,
        (ForwardOp::Scale { alpha_bits, .. }, env) => {
            let alpha = f64::from_bits(*alpha_bits);
            let Some(env) = env else {
                check_float_scalar(alpha, gx.desc().dtype)?;
                return Ok(scale_workspace(ctx.path, &gx, go, alpha));
            };
            env.scale(&gx, go, alpha)?;
        }
        (op, _) => unreachable!("op outside this group: {op:?}"),
    }
    Ok(0)
}

/// Một bước backward: kernel của op rồi cộng dồn các slot đi qua vùng tạm
/// (`grad += 1.0 · contrib` tại chỗ qua [`CallEnv::axpy`]), slot
/// theo thứ tự 0, 1, 2.
/// Lời gọi kernel của op nằm ở hàm `backward_*_call` của nhóm op đó.
/// `exec` vắng: không gọi kernel, trả số byte scratch lớn nhất mà các lời
/// gọi của bước cần, sau khi kiểm tham số vô hướng như wrapper. `exec` có:
/// chạy và trả 0.
///
/// `step` là `backward.steps[si]` của chuỗi đã dựng `prep`. Kernel của op ghi đủ mỗi ô tạm
/// trước khi axpy hay matmul đọc nó.
fn backward_step_call<'v>(
    prep: &BackwardChainPrep<'_, 'v>,
    si: usize,
    step: &BackwardStep,
    path: KernelPath,
    exec: Option<&mut BackwardExec<'v>>,
) -> Result<usize, DispatchError> {
    let (temp, mut env) = match exec {
        Some(exec) => (Some(exec.temp), Some(&mut exec.env)),
        None => (None, None),
    };
    let ctx = BackwardStepCtx {
        prep,
        si,
        step,
        path,
        temp,
        grad_out: prep.grad(step.out as usize)?,
    };
    let op_env = env.as_deref_mut();
    let mut needed = match step.op {
        ForwardOp::Matmul2D { a, b } => backward_matmul_call(&ctx, op_env, a, b)?,
        ForwardOp::RmsNorm { .. } | ForwardOp::LayerNorm { .. } => {
            backward_norm_call(&ctx, op_env)?
        }
        ForwardOp::SoftmaxLast { x } => backward_unary_call(&ctx, op_env, UnaryGrad::Softmax, x)?,
        ForwardOp::Silu { x } => backward_unary_call(&ctx, op_env, UnaryGrad::Silu, x)?,
        ForwardOp::Gelu { x } => backward_unary_call(&ctx, op_env, UnaryGrad::Gelu, x)?,
        ForwardOp::Relu { x } => backward_unary_call(&ctx, op_env, UnaryGrad::Relu, x)?,
        ForwardOp::Reduce { kind, x } => {
            backward_unary_call(&ctx, op_env, UnaryGrad::Reduce(kind), x)?
        }
        ForwardOp::Binary { kind, a, b } => backward_binary_call(&ctx, op_env, kind, a, b)?,
        ForwardOp::CrossEntropyMean { .. }
        | ForwardOp::Embedding { .. }
        | ForwardOp::MaskedFill { .. }
        | ForwardOp::Rope { .. } => backward_aux_operand_call(&ctx, op_env)?,
        ForwardOp::DenseAttn {
            q,
            k,
            v,
            scale_bits,
            is_causal,
        } => backward_dense_attn_call(&ctx, op_env, [q, k, v], scale_bits, is_causal)?,
        ForwardOp::Identity { .. } | ForwardOp::Cast { .. } | ForwardOp::Scale { .. } => {
            backward_copy_cast_scale_call(&ctx, op_env)?
        }
        ForwardOp::Opaque { kind, .. } => {
            return Err(DispatchError::BackwardUnsupported {
                op: format!("{kind} (no backward kernel)"),
            });
        }
    };
    for dest in &prep.layout.dests[si] {
        let Some(SlotDest::Temp { target, cell }) = dest else {
            continue;
        };
        let contrib = ctx.contrib(*target, cell)?;
        let grad = &prep.grad(*target)?;
        // Đích số thực đã tiền kiểm ở backward_chain_prepare; 1.0 · x là
        // phép đúng nên kết quả trùng bit với add.
        match env.as_deref_mut() {
            None => {
                check_float_scalar(1.0, grad.desc().dtype)?;
                needed = needed.max(axpy_workspace(path, grad, &contrib, 1.0));
            }
            Some(env) => env.axpy(grad, &contrib, 1.0)?,
        }
    }
    Ok(needed)
}

/// Chuỗi backward đã tiền kiểm cho một plan và một bộ binding, không giữ arena nào.
/// [`ChainCore::run`] chạy lại nhiều lần (mỗi bước huấn luyện một lần) mà không dựng lại bảng
/// tra, descriptor, routing hay hỏi workspace.
pub(crate) struct ChainCore<'a> {
    pub(crate) layout: ChainLayout,
    pub(crate) plan: &'a mll_core::plan::StepPlan,
    pub(crate) backward: &'a BackwardGraph,
    pub(crate) seed_value: f64,
}

impl ChainCore<'_> {
    /// Xoá 0 các lát grad theo `grad_zero`, ghi seed rồi chạy các bước của chuỗi.
    pub(crate) fn run(
        &self,
        step: ArenaPtr<'_>,
        grad: ArenaPtr<'_>,
        forbidden_ranges: &[(usize, usize)],
        ws: Workspace<'_>,
    ) -> Result<(), DispatchError> {
        let layout = &self.layout;
        if !ws.fits(layout.total_needed) {
            return Err(DispatchError::WorkspaceTooSmall {
                needed: layout.total_needed,
                provided: ws.len(),
            });
        }
        let prep = BackwardChainPrep { layout, step, grad };
        // Cổng BLAS chỉ khi kernel backward thực dùng cblas (xem [`run_backward_chain`]);
        // chạy trước mọi byte ghi vào arena grad.
        if layout.has_matmul {
            require_blas_ready()?;
        }
        let env = CallEnv::with_workspace(self.plan.kernel_path, forbidden_ranges, ws)?;
        // Scratch kernel nằm ngay sau vùng tạm; `temp_bytes` là bội 64 nên vẫn căn 64.
        let (temp, env) = env.split_arena(layout.temp_bytes)?;
        let mut exec = BackwardExec { temp, env };
        // Zero lát raw của slot không kernel nào ghi đè trước (xem `grad_zero`),
        // rồi ghi seed vào phần tử đầu của tensor đích.
        for (id, &raw) in layout.grad_raw.iter().enumerate() {
            if raw > 0 && layout.grad_zero[id] {
                grad.zero(layout.grad_offsets[id], raw)?;
            }
        }
        if layout.grad_numel[layout.seed_idx] > 0 {
            let offset = layout.grad_offsets[layout.seed_idx];
            let seed = self.seed_value;
            match layout.seed_dtype {
                DType::F64 => grad.write_bytes(offset, &seed.to_ne_bytes())?,
                DType::F32 => grad.write_bytes(offset, &(seed as f32).to_ne_bytes())?,
                DType::I64 => grad.write_bytes(offset, &(seed as i64).to_ne_bytes())?,
                _ => unreachable!("seed dtype checked above"),
            }
        }
        for (si, step) in self.backward.steps.iter().enumerate() {
            backward_step_call(&prep, si, step, self.plan.kernel_path, Some(&mut exec))?;
        }
        Ok(())
    }
}

/// Scratch tự cấp cho [`run_step`] khi caller truyền workspace rỗng (null/0): đúng `floor` byte
/// ([`scratch_floor_for_plan`]), căn `MLL_WS_ALIGN`. Cỡ cố định không đủ: temp-out autocast của
/// matmul lớn, workspace matmul fast theo số luồng, dense_attention và paged theo số token đều có
/// thể vượt 1 MiB.
///
/// `None` khi sàn là 0: không op nào của plan cần workspace, kernel nhận ws null. Cấp phát thất
/// bại trả `WorkspaceTooSmall { needed: size, provided: 0 }`.
fn own_scratch(floor: usize) -> Result<Option<AlignedArena>, DispatchError> {
    let size = auto_scratch_size(floor);
    if size == 0 {
        return Ok(None);
    }
    match AlignedArena::zeroed(size, crate::ffi::MLL_WS_ALIGN as u64) {
        Some(scratch) => Ok(Some(scratch)),
        None => Err(DispatchError::WorkspaceTooSmall {
            needed: size,
            provided: 0,
        }),
    }
}

/// Cỡ scratch tự cấp của [`own_scratch`] khi sàn của plan là `floor`:
/// đúng `floor`. Sàn đủ cho
/// mọi op mà runner chạy: `scratch_floor_for_plan` hỏi mọi op có workspace
/// khác 0 (matmul kể cả temp-out autocast, dense_attention theo lane,
/// paged_attention/paged_kv_write), các op còn lại có `*_workspace` bằng 0
/// ở cả hai lane, và đường cặp BLAS chỉ chạy khi workspace bằng 0. Nhờ vậy
/// cỡ cấp bằng đúng cỡ mà driver tính vào ngân sách. Chỉ một chỗ giữ công
/// thức này.
pub(crate) fn auto_scratch_size(floor: usize) -> usize {
    floor
}

/// Nhu cầu workspace của một matmul: `ws_q` của kernel cộng temp-out autocast
/// (numel của `out` ở dtype đích, làm tròn lên bội `MLL_WS_ALIGN`). Numel hay
/// cỡ temp tràn `usize` thì bỏ phần temp; làm tròn và phép cộng là bão hòa.
fn matmul_need_with_autocast_temp(
    ws_q: usize,
    out: &MllTensor,
    autocast_dest: Option<DType>,
) -> usize {
    let mut need = ws_q;
    if let Some(dest) = autocast_dest {
        let mut numel: usize = 1;
        let mut overflow = false;
        for &dim in &out.shape[..out.ndim.max(0) as usize] {
            match numel.checked_mul(dim.max(0) as usize) {
                Some(v) => numel = v,
                None => {
                    overflow = true;
                    break;
                }
            }
        }
        if !overflow && let Some(temp_raw) = numel.checked_mul(dest.size_bytes()) {
            let temp = temp_raw.saturating_add(crate::ffi::MLL_WS_ALIGN - 1)
                & !(crate::ffi::MLL_WS_ALIGN - 1);
            need = need.saturating_add(temp);
        }
    }
    need
}

/// View theo tên như lúc chạy; lỗi dựng thì hàm tính sàn bỏ qua op đó.
type ViewOf<'f, 'v> = &'f dyn Fn(&str) -> Result<TensorView<'v>, DispatchError>;

/// Sàn của các matmul cho [`scratch_floor_for_plan`]: lớn nhất trên nhu cầu
/// từng call (workspace kernel theo route, cộng temp-out autocast).
fn scratch_floor_matmul(
    plan: &mll_core::plan::StepPlan,
    planned_by_name: &NameMap<'_, &mll_core::plan::PlannedTensor>,
    view_of: ViewOf<'_, '_>,
) -> usize {
    let mut floor: usize = 0;
    for call in &plan.matmuls {
        let (Ok(a), Ok(b), Ok(out)) = (view_of(&call.a), view_of(&call.b), view_of(&call.out))
        else {
            continue;
        };
        // Khi autocast đang hoạt động, kernel chạy với out tạm ở dtype đích; hỏi bằng dtype gốc
        // với toán hạng đã cast thì workspace trả 0 và sàn bị thiếu.
        let autocast_dest = autocast_dest_for_call(plan, call, planned_by_name);
        let ws_q = matmul_workspace(&out, &a, &b, call.route, autocast_dest);
        floor = floor.max(matmul_need_with_autocast_temp(
            ws_q,
            out.desc(),
            autocast_dest,
        ));
    }
    floor
}

/// Sàn của các dense_attention cho [`scratch_floor_for_plan`] (workspace truy
/// vấn theo lane của plan).
fn scratch_floor_dense_attn(plan: &mll_core::plan::StepPlan, view_of: ViewOf<'_, '_>) -> usize {
    let mut floor: usize = 0;
    for call in &plan.dense_attn_ops {
        let (Ok(out), Ok(q), Ok(k), Ok(v)) = (
            view_of(&call.out),
            view_of(&call.q),
            view_of(&call.k),
            view_of(&call.v),
        ) else {
            continue;
        };
        floor = floor.max(dense_attention_workspace(
            plan.kernel_path,
            &out,
            &q,
            &k,
            &v,
        ));
    }
    floor
}

/// Sàn workspace tự cấp cho một plan: lớn nhất trên các matmul của
/// nhu cầu (temp-out autocast khi call có cast đang hoạt động +
/// workspace kernel phía sau temp, đúng cách
/// `dispatch_matmul_autocast_out_checked` đặt), các dense_attention
/// (workspace truy vấn theo lane của plan), và các
/// paged_attention/paged_kv_write mà runner sẽ chạy (`plan.paged_attn_ops`,
/// `plan.paged_kv_write_ops`, chỉ khi có `pool`). Các op còn lại mà runner gọi
/// (unary, binary, compare, cast, scale/axpy, softmax, norm, reduce,
/// embedding, cross_entropy, masked_fill, rope, argmax, sample, copy, topk) có
/// `*_workspace` bằng 0 ở cả hai lane nên không góp vào sàn. Descriptor
/// dựng qua `desc_for` như inner (paged: thêm đúng các bước chuyển hình
/// của nhánh thực thi); lỗi dựng (thiếu binding...) bỏ qua ở đây —
/// inner sẽ báo typed khi thực thi. Hàm chỉ đọc descriptor (workspace
/// query không đọc data theo hợp đồng `_workspace`).
pub(crate) fn scratch_floor_for_plan(
    plan: &mll_core::plan::StepPlan,
    bindings: &[TensorBinding],
    arena: ArenaPtr<'_>,
    pool: Option<KvPool<'_>>,
) -> usize {
    let planned_by_name = planned_by_name_first_wins(plan);
    let binding_by_name = binding_by_name_first_wins(bindings);
    let view_of = |name: &str| desc_for(&planned_by_name, &binding_by_name, arena, name);
    let mut floor = scratch_floor_matmul(plan, &planned_by_name, &view_of)
        .max(scratch_floor_dense_attn(plan, &view_of));
    // Không có pool thì inner trả lỗi typed trước kernel nên không cần sàn cho op paged.
    let Some(pool) = pool else {
        return floor;
    };
    for attn in &plan.paged_attn_ops {
        if let Ok(args) = PagedAttnArgs::new(attn, pool, &view_of) {
            floor = floor.max(args.workspace());
        }
    }
    for kv_write in &plan.paged_kv_write_ops {
        if let Ok(args) = PagedKvWriteArgs::new(kv_write, pool, &view_of) {
            floor = floor.max(args.workspace());
        }
    }
    floor
}

/// Bảng tra và vị trí tensor của một plan trên một bộ binding, không giữ arena nào.
/// Dựng một lần rồi [`StepCore::run`] nhiều lượt (mỗi bước huấn luyện một
/// lượt) mà không băm lại tên hay kiểm lại hình.
pub(crate) struct StepCore<'a> {
    plan: &'a mll_core::plan::StepPlan,
    bindings: &'a [TensorBinding],
    planned_by_name: NameMap<'a, &'a mll_core::plan::PlannedTensor>,
    binding_by_name: NameMap<'a, &'a TensorBinding>,
    /// Vị trí dựng được; tên thiếu ở đây thì [`desc_for`] dựng lại để báo lỗi.
    slots: NameMap<'a, ViewSlot>,
    copies_by_call: CopiesByCall<'a>,
    seed_shift: std::cell::Cell<u64>,
    /// Hàng đợi op đã sắp xếp, chưa lấy op nào; mỗi lượt chạy chép ra dùng.
    queues: StepOpQueues<'a>,
    /// Chế độ sinh mã của các lượt chạy.
    codegen: std::cell::Cell<CodegenMode>,
    discard_unobserved: std::cell::Cell<bool>,
    /// Nhóm gộp theo `discard_unobserved` (`false`, `true`), dựng ở lượt chạy
    /// sinh mã đầu tiên cần tới.
    fusion: [std::cell::OnceCell<FusionPlan>; 2],
}

impl<'a> StepCore<'a> {
    /// Không chạy kernel nào và không báo lỗi: descriptor hỏng được báo ở lượt
    /// chạy, đúng tại op dùng nó.
    pub(crate) fn new(plan: &'a mll_core::plan::StepPlan, bindings: &'a [TensorBinding]) -> Self {
        // Lookups built once: first occurrence wins.
        let planned_by_name = planned_by_name_first_wins(plan);
        let binding_by_name = binding_by_name_first_wins(bindings);
        let mut slots =
            NameMap::with_capacity_and_hasher(planned_by_name.len(), Default::default());
        for &name in planned_by_name.keys() {
            if let Ok(slot) = slot_for(&planned_by_name, &binding_by_name, plan.s_step_bytes, name)
            {
                slots.insert(name, slot);
            }
        }
        Self {
            plan,
            bindings,
            planned_by_name,
            binding_by_name,
            slots,
            copies_by_call: group_copies_by_call(plan),
            seed_shift: std::cell::Cell::new(0),
            queues: StepOpQueues::new(plan),
            codegen: std::cell::Cell::new(crate::codegen::mode()),
            discard_unobserved: std::cell::Cell::new(false),
            fusion: Default::default(),
        }
    }

    /// Đổi chế độ sinh mã của các lượt chạy sau (mặc định là chế độ của tiến
    /// trình, [`crate::codegen::mode`]). Chỉ có tác dụng trên plan làn fast.
    pub(crate) fn set_codegen(&self, mode: CodegenMode) {
        self.codegen.set(mode);
    }

    /// Bên gọi cam kết không đọc tensor trung gian nào: cả `on_op_done` lẫn sau
    /// lượt chạy không đọc đích mà chỉ op khác trong cùng chuỗi dùng. Khi đó mã
    /// gộp được bỏ ghi đích đã chết và chạy cả nhóm ghi đè lên nhau.
    pub(crate) fn set_discard_unobserved(&self, discard: bool) {
        self.discard_unobserved.set(discard);
    }

    /// Cộng `shift` (wrapping) vào seed của mọi op `sample` ở các lần chạy sau, để vòng
    /// sinh token đổi seed mỗi bước mà không sửa plan và không chuẩn bị lại.
    pub(crate) fn set_sample_seed_shift(&self, shift: u64) {
        self.seed_shift.set(shift);
    }

    /// Một lượt chạy của [`run_step`] trên `arena`, dài `plan.s_step_bytes` byte.
    pub(crate) fn run(
        &self,
        arena: ArenaPtr<'_>,
        pool: Option<KvPool<'_>>,
        forbidden_ranges: &[(usize, usize)],
        ws: Workspace<'_>,
        thread_pool: Option<&crate::thread_pool::ThreadPool>,
        on_op_done: OnOpDone<'_>,
    ) -> Result<(), DispatchError> {
        let has_paged =
            !self.plan.paged_attn_ops.is_empty() || !self.plan.paged_kv_write_ops.is_empty();
        if has_paged && pool.is_none() {
            return Err(DispatchError::PagedPoolMissing {
                paged_attn: self.plan.paged_attn_ops.len(),
                paged_kv_write: self.plan.paged_kv_write_ops.len(),
            });
        }
        require_blas_ready()?;
        // Caller đã cấp scratch thì không cần sàn.
        let mut owned = if ws.is_absent() {
            own_scratch(scratch_floor_for_plan(
                self.plan,
                self.bindings,
                arena,
                pool,
            ))?
        } else {
            None
        };
        let ws = match &mut owned {
            Some(scratch) => Workspace::new(scratch),
            None => ws,
        };
        let env = CallEnv::with_workspace(self.plan.kernel_path, forbidden_ranges, ws)?;
        run_step_inner(self, arena, env, pool, thread_pool, on_op_done)
    }
}

/// Toán hạng của một paged_attention, đổi từ hình phẳng của binding sang hình của kernel. Lúc
/// tính sàn scratch và lúc chạy dùng chung, nên workspace hỏi trước đúng bằng lúc gọi.
struct PagedAttnArgs<'v> {
    out: TensorView<'v>,
    q: TensorView<'v>,
    kv_cache: KvCacheView<'v>,
    block_table: TensorView<'v>,
    tok_seq: TensorView<'v>,
    ctx_len: TensorView<'v>,
}

impl<'v> PagedAttnArgs<'v> {
    /// `q`, `out` là `[N*Hq, D]` (hoặc `[N, Hq*D]`), `tok_seq`, `ctx_len` là `[N, 1]`. Sai hình
    /// trả [`DispatchError::DescriptorInsideArena`].
    fn new(
        attn: &EffectivePagedAttn,
        pool: KvPool<'v>,
        view_of: ViewOf<'_, 'v>,
    ) -> Result<Self, DispatchError> {
        let id = attn.call_id.as_str();
        let invalid = |detail: String| DispatchError::DescriptorInsideArena {
            detail: format!("paged_attention {id}: {detail}"),
        };
        let h_q = i64::try_from(attn.h_q)
            .map_err(|_| invalid(format!("h_q {} does not fit i64", attn.h_q)))?;
        let q = view_of(&attn.q)?;
        let out = view_of(&attn.out)?;
        let tok_seq = view_of(&attn.tok_seq)?;
        let tokens = tok_seq.desc().shape[0];
        let (q, n_tokens, d) = q.paged_heads(h_q, tokens, None, id, "q")?;
        let (out, out_tokens, _) = out.paged_heads(h_q, tokens, Some(d), id, "out")?;
        if out_tokens != n_tokens {
            return Err(invalid(format!(
                "q/out token counts differ ({n_tokens} vs {out_tokens})"
            )));
        }
        let block_table = view_of(&attn.block_table)?;
        let tok_seq = tok_seq.paged_column(n_tokens, id, "tok_seq")?;
        let ctx_len = view_of(&attn.ctx_len)?.paged_column(n_tokens, id, "ctx_len")?;
        let dtype = q.desc().dtype;
        let op = "paged_attention";
        let kv_cache = pool.cache_view(dtype, attn.h_kv, attn.page_tokens, d, id, op)?;
        Ok(Self {
            out,
            q,
            kv_cache,
            block_table,
            tok_seq,
            ctx_len,
        })
    }

    fn workspace(&self) -> usize {
        paged_attention_workspace(
            &self.out,
            &self.q,
            &self.kv_cache,
            &self.block_table,
            &self.tok_seq,
            &self.ctx_len,
        )
    }
}

/// Toán hạng của một paged_kv_write; xem [`PagedAttnArgs`].
struct PagedKvWriteArgs<'v> {
    kv_cache: KvCacheView<'v>,
    k_new: TensorView<'v>,
    v_new: TensorView<'v>,
    block_table: TensorView<'v>,
    tok_seq: TensorView<'v>,
    tok_pos: TensorView<'v>,
}

impl<'v> PagedKvWriteArgs<'v> {
    fn new(
        kv_write: &EffectivePagedKvWrite,
        pool: KvPool<'v>,
        view_of: ViewOf<'_, 'v>,
    ) -> Result<Self, DispatchError> {
        let id = kv_write.call_id.as_str();
        let invalid = |detail: String| DispatchError::DescriptorInsideArena {
            detail: format!("paged_kv_write {id}: {detail}"),
        };
        let h_kv = i64::try_from(kv_write.h_kv)
            .map_err(|_| invalid(format!("h_kv {} does not fit i64", kv_write.h_kv)))?;
        let k_new = view_of(&kv_write.k_new)?;
        let v_new = view_of(&kv_write.v_new)?;
        let tok_seq = view_of(&kv_write.tok_seq)?;
        let tokens = tok_seq.desc().shape[0];
        let (k_new, n_tokens, d) = k_new.paged_heads(h_kv, tokens, None, id, "k_new")?;
        let (v_new, v_tokens, _) = v_new.paged_heads(h_kv, tokens, Some(d), id, "v_new")?;
        if v_tokens != n_tokens {
            return Err(invalid(format!(
                "k_new/v_new token counts differ ({n_tokens} vs {v_tokens})"
            )));
        }
        let block_table = view_of(&kv_write.block_table)?;
        let tok_seq = tok_seq.paged_column(n_tokens, id, "tok_seq")?;
        let tok_pos = view_of(&kv_write.tok_pos)?.paged_column(n_tokens, id, "tok_pos")?;
        let dtype = k_new.desc().dtype;
        let op = "paged_kv_write";
        let kv_cache = pool.cache_view(dtype, kv_write.h_kv, kv_write.page_tokens, d, id, op)?;
        Ok(Self {
            kv_cache,
            k_new,
            v_new,
            block_table,
            tok_seq,
            tok_pos,
        })
    }

    fn workspace(&self) -> usize {
        paged_kv_write_workspace(
            &self.kv_cache,
            &self.k_new,
            &self.v_new,
            &self.block_table,
            &self.tok_seq,
            &self.tok_pos,
        )
    }
}

/// Callback `on_op_done` của [`StepRunOptions`], các segment mượn lần lượt.
pub(crate) type OnOpDone<'a> = Option<&'a mut dyn FnMut(u32, &str)>;

/// Gọi callback `on_op_done` (nếu có) cho op vừa chạy xong, với tên đích.
pub(crate) fn notify_op_done(on_op_done: &mut OnOpDone<'_>, op_index: u32, name: &str) {
    if let Some(cb) = on_op_done.as_deref_mut() {
        cb(op_index, name);
    }
}

/// Mọi op cùng loại của plan, đã sắp ổn định theo `op_index` và lấy ra dần
/// theo thứ tự đó.
pub(crate) struct OpQueue<'a, T> {
    /// `(op_index, op)`.
    ops: std::rc::Rc<[(u32, &'a T)]>,
    /// Vị trí của op kế tiếp chưa lấy.
    next: usize,
}

impl<T> Clone for OpQueue<'_, T> {
    fn clone(&self) -> Self {
        Self {
            ops: std::rc::Rc::clone(&self.ops),
            next: self.next,
        }
    }
}

impl<'a, T> OpQueue<'a, T> {
    fn new(ops: &'a [T], op_index: impl Fn(&T) -> u32) -> Self {
        // Bản sao tham chiếu đã sắp xếp ổn định theo op_index. sort_by_key là
        // sort ổn định trong std nên các phần tử cùng op_index giữ thứ tự
        // trong plan, đúng ngữ nghĩa đã tài liệu ở run_step_inner.
        let mut ops: Vec<(u32, &'a T)> = ops.iter().map(|op| (op_index(op), op)).collect();
        ops.sort_by_key(|&(index, _)| index);
        Self {
            ops: ops.into(),
            next: 0,
        }
    }

    /// `op_index` của op kế tiếp chưa lấy; `None` khi đã hết.
    fn next_index(&self) -> Option<u32> {
        self.ops.get(self.next).map(|&(index, _)| index)
    }

    /// Lấy op kế tiếp nếu nó ở đúng `op_index`; khác chỉ số hoặc đã hết thì
    /// `None` và hàng đợi giữ nguyên.
    pub(crate) fn take_at(&mut self, op_index: u32) -> Option<&'a T> {
        let &(index, op) = self.ops.get(self.next)?;
        if index != op_index {
            return None;
        }
        self.next += 1;
        Some(op)
    }
}

/// Hàng đợi của mọi danh sách op trong plan; thứ tự trường là thứ tự segment
/// của [`run_step_inner`].
#[derive(Clone)]
pub(crate) struct StepOpQueues<'a> {
    pub(crate) unary: OpQueue<'a, mll_core::plan::EffectiveUnary>,
    pub(crate) binary: OpQueue<'a, mll_core::plan::EffectiveBinary>,
    compare: OpQueue<'a, EffectiveCompare>,
    pub(crate) cast: OpQueue<'a, EffectiveCast>,
    pub(crate) scale_axpy: OpQueue<'a, EffectiveScaleAxpy>,
    softmax: OpQueue<'a, EffectiveSoftmax>,
    norm: OpQueue<'a, EffectiveNorm>,
    reduce: OpQueue<'a, EffectiveReduce>,
    embedding: OpQueue<'a, EffectiveEmbedding>,
    cross_entropy: OpQueue<'a, mll_core::plan::EffectiveCrossEntropy>,
    masked_fill: OpQueue<'a, EffectiveMaskedFill>,
    rope: OpQueue<'a, EffectiveRope>,
    argmax: OpQueue<'a, EffectiveArgmax>,
    dense_attn: OpQueue<'a, EffectiveDenseAttn>,
    sample: OpQueue<'a, EffectiveSample>,
    copy: OpQueue<'a, EffectiveCopyCall>,
    topk: OpQueue<'a, EffectiveTopk>,
    paged_attn: OpQueue<'a, EffectivePagedAttn>,
    paged_kv_write: OpQueue<'a, EffectivePagedKvWrite>,
    matmul: OpQueue<'a, mll_core::plan::EffectiveMatmul>,
}

impl<'a> StepOpQueues<'a> {
    fn new(plan: &'a mll_core::plan::StepPlan) -> Self {
        Self {
            unary: OpQueue::new(&plan.unary_ops, |op| op.op_index),
            binary: OpQueue::new(&plan.binary_ops, |op| op.op_index),
            compare: OpQueue::new(&plan.compare_ops, |op| op.op_index),
            cast: OpQueue::new(&plan.cast_ops, |op| op.op_index),
            scale_axpy: OpQueue::new(&plan.scale_ops, |op| op.op_index),
            softmax: OpQueue::new(&plan.softmax_ops, |op| op.op_index),
            norm: OpQueue::new(&plan.norm_ops, |op| op.op_index),
            reduce: OpQueue::new(&plan.reduce_ops, |op| op.op_index),
            embedding: OpQueue::new(&plan.embedding_ops, |op| op.op_index),
            cross_entropy: OpQueue::new(&plan.cross_entropy_ops, |op| op.op_index),
            masked_fill: OpQueue::new(&plan.masked_fill_ops, |op| op.op_index),
            rope: OpQueue::new(&plan.rope_ops, |op| op.op_index),
            argmax: OpQueue::new(&plan.argmax_ops, |op| op.op_index),
            dense_attn: OpQueue::new(&plan.dense_attn_ops, |op| op.op_index),
            sample: OpQueue::new(&plan.sample_ops, |op| op.op_index),
            copy: OpQueue::new(&plan.copy_ops, |op| op.op_index),
            topk: OpQueue::new(&plan.topk_ops, |op| op.op_index),
            paged_attn: OpQueue::new(&plan.paged_attn_ops, |op| op.op_index),
            paged_kv_write: OpQueue::new(&plan.paged_kv_write_ops, |op| op.op_index),
            matmul: OpQueue::new(&plan.matmuls, |op| op.op_index),
        }
    }

    /// `op_index` nhỏ nhất còn op chưa chạy; `None` khi mọi danh sách đã hết.
    fn next_op_index(&self) -> Option<u32> {
        [
            self.unary.next_index(),
            self.binary.next_index(),
            self.compare.next_index(),
            self.cast.next_index(),
            self.scale_axpy.next_index(),
            self.softmax.next_index(),
            self.norm.next_index(),
            self.reduce.next_index(),
            self.embedding.next_index(),
            self.cross_entropy.next_index(),
            self.masked_fill.next_index(),
            self.rope.next_index(),
            self.argmax.next_index(),
            self.dense_attn.next_index(),
            self.sample.next_index(),
            self.copy.next_index(),
            self.topk.next_index(),
            self.paged_attn.next_index(),
            self.paged_kv_write.next_index(),
            self.matmul.next_index(),
        ]
        .into_iter()
        .flatten()
        .min()
    }
}

/// Copy chèn quanh matmul theo `call_id`: (BeforeMatmul, AfterMatmul), mỗi
/// nhóm giữ thứ tự trong plan.
type CopiesByCall<'a> = HashMap<
    &'a str,
    (
        Vec<&'a mll_core::plan::CopyInsertion>,
        Vec<&'a mll_core::plan::CopyInsertion>,
    ),
>;

fn group_copies_by_call(plan: &mll_core::plan::StepPlan) -> CopiesByCall<'_> {
    // Copies grouped by call once, split by timing in plan order.
    let mut copies_by_call: CopiesByCall<'_> = HashMap::new();
    for copy in &plan.copies {
        let (before, after) = copies_by_call.entry(copy.call_id.as_str()).or_default();
        match copy.timing {
            mll_core::plan::CopyTiming::BeforeMatmul => before.push(copy),
            mll_core::plan::CopyTiming::AfterMatmul => after.push(copy),
        }
    }
    copies_by_call
}

/// Phần không đổi của một lượt [`run_step_inner`], truyền cho hàm của từng
/// segment; mọi tham chiếu và con trỏ sống suốt lượt chạy.
pub(crate) struct StepRunCtx<'a> {
    /// Xem [`StepCore::set_sample_seed_shift`].
    seed_shift: u64,
    plan: &'a mll_core::plan::StepPlan,
    /// View của tensor theo tên ([`desc_for`] trên arena step).
    pub(crate) tensor_view: &'a dyn Fn(&str) -> Result<TensorView<'a>, DispatchError>,
    planned_by_name: &'a NameMap<'a, &'a mll_core::plan::PlannedTensor>,
    copies_by_call: &'a CopiesByCall<'a>,
    pub(crate) forbidden_ranges: &'a [(usize, usize)],
    pool: Option<KvPool<'a>>,
    pub(crate) thread_pool: Option<&'a crate::thread_pool::ThreadPool>,
    /// Nhóm gộp khi lượt chạy dùng sinh mã.
    pub(crate) fusion: Option<FusionRun<'a>>,
}

/// Segment 1 của [`run_step_inner`]: unary (silu, gelu, relu).
fn run_unary_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, mll_core::plan::EffectiveUnary>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 1) Mọi unary tại op_index này, theo thứ tự plan, để binary/matmul
    // cùng chỉ số đọc được kết quả unary (silu/gelu qua wrapper checked
    // sẵn có, đường theo plan.kernel_path).
    while let Some(u) = queue.take_at(op_index) {
        let x = (ctx.tensor_view)(&u.x)?;
        let out = (ctx.tensor_view)(&u.out)?;
        match u.op {
            UnaryOpKind::Silu => env.silu(&out, &x)?,
            UnaryOpKind::Relu => env.relu(&out, &x)?,
            UnaryOpKind::Gelu => env.gelu(&out, &x)?,
        }
        notify_op_done(on_op_done, u.op_index, &u.out);
    }
    Ok(())
}

/// Segment 2 của [`run_step_inner`]: binary (add, sub, mul, div).
fn run_binary_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, mll_core::plan::EffectiveBinary>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 2) Mọi binary tại op_index này, theo thứ tự plan. Có thread pool thì tensor lớn chia cho
    // các worker; pool chỉ chạy kernel không chạm OpenBLAS (ràng buộc của crate::thread_pool).
    while let Some(bin) = queue.take_at(op_index) {
        let a = (ctx.tensor_view)(&bin.a)?;
        let b = (ctx.tensor_view)(&bin.b)?;
        let out = (ctx.tensor_view)(&bin.out)?;
        env.binary(bin.op, ctx.thread_pool, &out, &a, &b)?;
        notify_op_done(on_op_done, bin.op_index, &bin.out);
    }
    Ok(())
}

/// Segment 3 của [`run_step_inner`]: compare (minimum, maximum, eq, lt).
fn run_compare_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveCompare>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 3) Mọi compare tại op_index này, theo thứ tự plan (minimum/
    // maximum/eq/lt qua wrapper checked sẵn có, đường theo
    // plan.kernel_path). Descriptor lấy dtype/shape/stride từ
    // binding của từng tensor nên đích bool của eq/lt và đầu vào f32
    // dùng cùng đường dựng descriptor như binary ở trên.
    while let Some(cmp) = queue.take_at(op_index) {
        let a = (ctx.tensor_view)(&cmp.a)?;
        let b = (ctx.tensor_view)(&cmp.b)?;
        let out = (ctx.tensor_view)(&cmp.out)?;
        match cmp.op {
            CompareOpKind::Minimum => env.minimum(&out, &a, &b)?,
            CompareOpKind::Maximum => env.maximum(&out, &a, &b)?,
            CompareOpKind::Eq => env.eq(&out, &a, &b)?,
            CompareOpKind::Lt => env.lt(&out, &a, &b)?,
        }
        notify_op_done(on_op_done, cmp.op_index, &cmp.out);
    }
    Ok(())
}

/// Segment 4 của [`run_step_inner`]: cast.
fn run_cast_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveCast>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 4) Mọi cast tại op_index này, theo thứ tự plan (qua wrapper
    // checked sẵn có, đường theo plan.kernel_path). Descriptor lấy
    // dtype/shape/stride từ binding của từng tensor nên x và out khác
    // dtype dùng cùng đường dựng descriptor như các op trên. Cast
    // không có copy chèn: hook snapshot chạy đúng một lần sau mỗi cast.
    while let Some(cast) = queue.take_at(op_index) {
        let x = (ctx.tensor_view)(&cast.x)?;
        let out = (ctx.tensor_view)(&cast.out)?;
        env.cast(&out, &x)?;
        notify_op_done(on_op_done, cast.op_index, &cast.out);
    }
    Ok(())
}

/// Segment 5 của [`run_step_inner`]: scale và axpy.
fn run_scale_axpy_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveScaleAxpy>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 5) Mọi scale/axpy tại op_index này, theo thứ tự plan (qua wrapper
    // checked sẵn có, đường theo plan.kernel_path). Scale ghi `out`
    // (`out = alpha * x`); axpy đọc-ghi `y` (`y += alpha * x`, với
    // `EffectiveScaleAxpy.out` == y). Scalar đứng sau cast để axpy tích
    // lũy vào kết quả cast tự nhiên. Không có copy chèn: hook snapshot
    // chạy đúng một lần sau mỗi scalar op (đích là `out` cho scale và
    // `y` cho axpy — cùng là trường `out` của effective op).
    while let Some(scalar) = queue.take_at(op_index) {
        let x = (ctx.tensor_view)(&scalar.x)?;
        let out = (ctx.tensor_view)(&scalar.out)?;
        match scalar.kind {
            ScaleAxpyKind::Scale => env.scale(&out, &x, scalar.alpha)?,
            ScaleAxpyKind::Axpy => env.axpy(&out, &x, scalar.alpha)?,
        }
        notify_op_done(on_op_done, scalar.op_index, &scalar.out);
    }
    Ok(())
}

/// Segment 6 của [`run_step_inner`]: softmax.
fn run_softmax_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveSoftmax>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 6) Mọi softmax tại op_index này, theo thứ tự plan (qua wrapper
    // checked sẵn có, đường theo plan.kernel_path). Softmax đứng sau
    // scalar và trước matmul để một matmul cùng bước ở op_index lớn
    // hơn (hoặc bằng) đọc được kết quả softmax đã hoàn thành. Không có
    // copy chèn: hook snapshot chạy đúng một lần sau mỗi softmax.
    while let Some(softmax) = queue.take_at(op_index) {
        let x = (ctx.tensor_view)(&softmax.x)?;
        let out = (ctx.tensor_view)(&softmax.out)?;
        env.softmax(&out, &x)?;
        notify_op_done(on_op_done, softmax.op_index, &softmax.out);
    }
    Ok(())
}

/// Segment 7 của [`run_step_inner`]: norm (rmsnorm, layernorm).
fn run_norm_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveNorm>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 7) Mọi norm tại op_index này, theo thứ tự plan (qua wrapper
    // checked sẵn có, đường theo plan.kernel_path). Norm đứng sau
    // softmax và trước matmul để một matmul cùng bước ở op_index lớn
    // hơn (hoặc bằng) đọc được kết quả norm đã hoàn thành. Không có
    // copy chèn: hook snapshot chạy đúng một lần sau mỗi norm.
    // Layernorm tại runtime mà không có bias là phá vỡ bất biến nội
    // bộ: planner (validate_norm_calls) đảm bảo bias luôn Some cho
    // LayerNorm, nên nhánh None ở đây trả lỗi typed
    // DescriptorInsideArena làm bề mặt bất biến nội bộ thay vì gọi
    // kernel thiếu toán hạng.
    while let Some(norm) = queue.take_at(op_index) {
        let x = (ctx.tensor_view)(&norm.x)?;
        // Kernel norm đòi weight/bias ndim==1 ([D]) trong khi binding
        // toàn cục giữ shape khai báo [1,D] của tensor (cùng một
        // tensor có thể đồng thời là toán hạng 2-D của op khác). Chuyển
        // descriptor weight/bias thành 1-D NGAY tại điểm gọi norm, giữ
        // nguyên data/dtype; các vai trò khác không bị ảnh hưởng.
        let weight = (ctx.tensor_view)(&norm.weight)?.last_dim_vector("norm weight")?;
        let out = (ctx.tensor_view)(&norm.out)?;
        match norm.kind {
            NormKind::RmsNorm => env.rmsnorm(&out, &x, &weight, norm.eps)?,
            NormKind::LayerNorm => {
                let Some(bias_name) = norm.bias.as_deref() else {
                    return Err(DispatchError::DescriptorInsideArena {
                        detail: "layernorm without bias".to_string(),
                    });
                };
                let bias = (ctx.tensor_view)(bias_name)?.last_dim_vector("norm bias")?;
                env.layernorm(&out, &x, &weight, &bias, norm.eps)?
            }
        }
        notify_op_done(on_op_done, norm.op_index, &norm.out);
    }
    Ok(())
}

/// Segment 8 của [`run_step_inner`]: reduce (sum, mean, max).
fn run_reduce_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveReduce>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 8) Mọi reduce tại op_index này, theo thứ tự plan (qua wrapper
    // checked sẵn có, đường theo plan.kernel_path). Reduce đứng sau
    // norm và trước matmul để một matmul cùng bước ở op_index lớn
    // hơn (hoặc bằng) đọc được kết quả reduce đã hoàn thành. Không có
    // copy chèn: hook snapshot chạy đúng một lần sau mỗi reduce.
    // Mọi wrapper checked đều dùng cặp (&out, &x) theo đúng chữ ký
    // (out trước, x sau) như các wrapper khác.
    while let Some(reduce) = queue.take_at(op_index) {
        let x = (ctx.tensor_view)(&reduce.x)?;
        let out = (ctx.tensor_view)(&reduce.out)?;
        match reduce.kind {
            ReduceKind::Sum => env.sum(&out, &x)?,
            ReduceKind::Mean => env.mean(&out, &x)?,
            ReduceKind::Max => env.max(&out, &x)?,
        }
        notify_op_done(on_op_done, reduce.op_index, &reduce.out);
    }
    Ok(())
}

/// Idx là vector `[n]` lưu `[1, n]` (chỉ số `topk` trên vector) trong khi đầu ra
/// embedding giữ `[n, D]`: bỏ chiều hàng của idx. Ma trận idx `[1, n]` cho đầu
/// ra `[1, n·D]` nên chỉ khớp điều kiện khi `n = 1`, lúc đó hai cách đọc như
/// nhau.
fn vector_idx<'v>(
    idx: TensorView<'v>,
    out: &TensorView<'_>,
) -> Result<TensorView<'v>, DispatchError> {
    match (idx.shape(), out.shape()) {
        (&[_, cols], &[rows, _]) if rows == cols => idx.squeeze_unit_row(),
        _ => Ok(idx),
    }
}

/// View `out` phẳng của embedding thành 3-D `[idx_rows, idx_cols, D]`. Chỉ hợp lệ cho binding
/// 2-D liền `[idx_rows, idx_cols*D]` stride `[idx_cols*D, 1]`: layout hay hạng khác là lỗi
/// typed thay vì bị viết lại âm thầm thành layout sai.
fn embedding_out_3d<'v>(
    out: &TensorView<'v>,
    idx: &TensorView<'_>,
    weight: &TensorView<'_>,
    call_id: &str,
) -> Result<TensorView<'v>, DispatchError> {
    let bad = |detail: String| DispatchError::DescriptorInsideArena {
        detail: format!("embedding {call_id}: {detail}"),
    };
    let (&[idx_rows, idx_cols], &[_, d], &[out_rows, out_cols]) =
        (idx.shape(), weight.shape(), out.shape())
    else {
        return Err(bad(format!(
            "idx/weight/out bindings must be 2-D for flat-to-3-D conversion (idx ndim {}, weight {}, out {})",
            idx.shape().len(),
            weight.shape().len(),
            out.shape().len()
        )));
    };
    let flat = idx_cols
        .checked_mul(d)
        .ok_or_else(|| bad("out width overflow".to_string()))?;
    if out_rows != idx_rows || out_cols != flat || out.stride() != [flat, 1] {
        return Err(bad(format!(
            "out binding must be contiguous [{idx_rows}, {flat}] stride [{flat}, 1]"
        )));
    }
    out.reshaped(&[idx_rows, idx_cols, d], &[flat, d, 1], "embedding out")
}

/// Segment 9 của [`run_step_inner`]: embedding.
fn run_embedding_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveEmbedding>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 9) Mọi embedding tại op_index này, theo thứ tự plan (qua
    // wrapper checked sẵn có, đường theo plan.kernel_path).
    // Embedding đứng sau reduce và trước matmul để một matmul cùng
    // bước ở op_index lớn hơn (hoặc bằng) đọc được kết quả embedding
    // đã hoàn thành. Không có copy chèn: hook snapshot chạy đúng
    // một lần sau mỗi embedding. Descriptor lấy từ binding của từng
    // tensor (idx i32/i64, weight/out cùng dtype) đúng thứ tự
    // (&out, &idx, &weight) của wrapper checked.
    while let Some(emb) = queue.take_at(op_index) {
        let idx = (ctx.tensor_view)(&emb.idx)?;
        let weight = (ctx.tensor_view)(&emb.weight)?;
        // Kernel đòi out.shape == idx.shape + [D] theo từng chiều,
        // trong khi binding toàn cục giữ out phẳng 2-D
        // [idx_rows, idx_cols*D] (cùng byte layout liên tục):
        // chuyển descriptor out thành 3-D NGAY tại điểm gọi
        // embedding. Các vai trò 2-D sau đó không bị ảnh hưởng.
        let mut out = (ctx.tensor_view)(&emb.out)?;
        // idx 1-D [n] (hay lưu [1, n]): out 2-D [n, D] đã đúng idx.shape + [D],
        // gửi nguyên view, không chuyển hạng. idx vô hướng: out [1, D] bỏ chiều
        // hàng thành [D].
        let idx = vector_idx(idx, &out)?;
        let (idx_ndim, out_ndim) = (idx.shape().len(), out.shape().len());
        if idx_ndim == 0 {
            out = out.squeeze_unit_row()?;
        } else if out_ndim != 3 && !(idx_ndim == 1 && out_ndim == 2) {
            out = embedding_out_3d(&out, &idx, &weight, &emb.call_id)?;
        }
        env.embedding(&out, &idx, &weight)?;
        notify_op_done(on_op_done, emb.op_index, &emb.out);
    }
    Ok(())
}

/// Segment 9a của [`run_step_inner`]: cross_entropy.
fn run_cross_entropy_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, mll_core::plan::EffectiveCrossEntropy>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 9a) Mọi cross_entropy tại op_index này, theo thứ tự plan (qua
    // wrapper checked sẵn có dispatch_cross_entropy_checked,
    // đường theo plan.kernel_path). Cross_entropy đứng ngay sau
    // embedding, khớp thứ tự `BackwardOpRef::CrossEntropy` của
    // verifier. Descriptor lấy thẳng từ binding: logits 2-D [n, C],
    // target i64 1-D [n], out 0-D. Target qua cùng bước làm phẳng như
    // backward ([`TensorView::flatten_contiguous`]): binding 1-D giữ nguyên,
    // binding liền khác hạng thành [numel], binding không liền là lỗi
    // cấu trúc; shape lệch logits để kernel trả MLL_E_SHAPE. Nhãn ngoài
    // [0, C) là MLL_E_INDEX của kernel (D-0401), kernel không ghi out.
    while let Some(ce) = queue.take_at(op_index) {
        let logits = (ctx.tensor_view)(&ce.logits)?;
        let target = (ctx.tensor_view)(&ce.target)?.flatten_contiguous("cross entropy target")?;
        let out = (ctx.tensor_view)(&ce.out)?;
        env.cross_entropy(&out, &logits, &target)?;
        notify_op_done(on_op_done, ce.op_index, &ce.out);
    }
    Ok(())
}

/// Segment 9b của [`run_step_inner`]: masked_fill.
fn run_masked_fill_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveMaskedFill>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 9b) Mọi masked_fill tại op_index này, theo thứ tự plan (qua
    // wrapper checked sẵn có dispatch_masked_fill_checked, đường
    // theo plan.kernel_path). Masked_fill đứng sau embedding và trước
    // matmul để một matmul cùng bước ở op_index lớn hơn (hoặc bằng)
    // đọc được kết quả masked_fill đã hoàn thành. Không có copy
    // chèn: hook snapshot chạy đúng một lần sau mỗi masked_fill.
    // Descriptor lấy từ binding của từng tensor (x/out cùng dtype,
    // mask bool elem 1) đúng thứ tự (&out, &x, &mask, value) của
    // wrapper checked.
    while let Some(mf) = queue.take_at(op_index) {
        let x = (ctx.tensor_view)(&mf.x)?;
        let mask = (ctx.tensor_view)(&mf.mask)?;
        let out = (ctx.tensor_view)(&mf.out)?;
        env.masked_fill(&out, &x, &mask, mf.value)?;
        notify_op_done(on_op_done, mf.op_index, &mf.out);
    }
    Ok(())
}

/// Segment 9c của [`run_step_inner`]: rope.
fn run_rope_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveRope>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 9c) Mọi rope tại op_index này, theo thứ tự plan (qua
    // wrapper checked sẵn có dispatch_rope_checked, đường theo
    // plan.kernel_path). Rope đứng sau masked_fill và trước matmul
    // để một matmul cùng bước ở op_index lớn hơn (hoặc bằng) đọc
    // được kết quả rope đã hoàn thành. Không có copy chèn: hook
    // snapshot chạy đúng một lần sau mỗi rope. Descriptor lấy từ
    // binding của từng tensor đúng thứ tự (&out, &x, &cos, &sin)
    // của wrapper checked, rồi tách chiều head bằng rope_head_view.
    while let Some(rope) = queue.take_at(op_index) {
        let heads = rope.heads;
        let x = (ctx.tensor_view)(&rope.x)?.rope_head_view(heads, heads)?;
        let cos = (ctx.tensor_view)(&rope.cos)?.rope_head_view(heads, 1)?;
        let sin = (ctx.tensor_view)(&rope.sin)?.rope_head_view(heads, 1)?;
        let out = (ctx.tensor_view)(&rope.out)?.rope_head_view(heads, heads)?;
        env.rope(&out, &x, &cos, &sin)?;
        notify_op_done(on_op_done, rope.op_index, &rope.out);
    }
    Ok(())
}

/// Segment 9d của [`run_step_inner`]: argmax.
fn run_argmax_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveArgmax>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 9d) Mọi argmax tại op_index này, theo thứ tự plan (qua
    // wrapper checked sẵn có dispatch_argmax_checked, đường theo
    // plan.kernel_path). Argmax đứng sau rope và trước matmul để
    // một matmul cùng bước ở op_index lớn hơn (hoặc bằng) đọc được
    // kết quả argmax đã hoàn thành. Không có copy chèn: hook
    // snapshot chạy đúng một lần sau mỗi argmax. Descriptor lấy từ
    // binding của từng tensor đúng thứ tự (&out, &x) của wrapper
    // checked; binding của đích argmax là scalar i64 0-D
    // (shape/stride rỗng) đi thẳng qua tensor_desc như đích reduce.
    // Đích `sample` với top_k = 1, hay đích argmax trên tên đã có, bind [1] hay
    // [1, 1]: kernel đòi scalar nên descriptor được đưa về 0-D (cùng một phần tử).
    while let Some(argmax) = queue.take_at(op_index) {
        let x = (ctx.tensor_view)(&argmax.x)?;
        let mut out = (ctx.tensor_view)(&argmax.out)?;
        if out.shape().iter().all(|&d| d == 1) {
            out = out.reshaped(&[], &[], "argmax out")?;
        }
        env.argmax(&out, &x)?;
        notify_op_done(on_op_done, argmax.op_index, &argmax.out);
    }
    Ok(())
}

/// Segment 9e của [`run_step_inner`]: dense_attention.
fn run_dense_attn_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveDenseAttn>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 9e) Mọi dense_attention tại op_index này, theo thứ tự plan
    // (qua wrapper checked sẵn có
    // dispatch_dense_attention_checked, đường theo plan.kernel_path).
    // Dense_attention đứng sau argmax và trước matmul để một matmul
    // cùng bước ở op_index lớn hơn (hoặc bằng) đọc được kết quả
    // dense_attention đã hoàn thành. Không có copy chèn: hook
    // snapshot chạy đúng một lần sau mỗi dense_attention.
    // Descriptor lấy từ binding của từng tensor đúng thứ tự
    // (&out, &q, &k, &v, scale, is_causal) của wrapper checked.
    while let Some(dense) = queue.take_at(op_index) {
        let q = (ctx.tensor_view)(&dense.q)?;
        let k = (ctx.tensor_view)(&dense.k)?;
        let v = (ctx.tensor_view)(&dense.v)?;
        let out = (ctx.tensor_view)(&dense.out)?;
        env.dense_attention(&out, &q, &k, &v, dense.scale, dense.is_causal)?;
        notify_op_done(on_op_done, dense.op_index, &dense.out);
    }
    Ok(())
}

/// Segment 9f của [`run_step_inner`]: sample.
fn run_sample_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveSample>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 9f) Mọi sample tại op_index này, theo thứ tự plan (qua
    // wrapper checked mới dispatch_sample_checked — kernel ref duy
    // nhất, không có lane fast nên plan.kernel_path không áp cho op
    // này). Sample đứng sau dense_attention và trước matmul để một
    // matmul cùng bước ở op_index lớn hơn (hoặc bằng) đọc được kết
    // quả sample đã hoàn thành. Không có copy chèn: hook snapshot
    // chạy đúng một lần sau mỗi sample. Descriptor logits lấy thẳng
    // từ binding; descriptor out được CHUYỂN cục bộ tại điểm gọi
    // này từ binding toàn cục 2-D [R, 1] stride [1, 1], 1-D [R] stride
    // [1] hay scalar 0-D (R = 1) thành 1-D [R] stride [1] cho kernel
    // (tiền lệ chuyển descriptor cục bộ của embedding ở trên) —
    // binding toàn cục không bị ghi đè.
    while let Some(sample) = queue.take_at(op_index) {
        let logits_desc = (ctx.tensor_view)(&sample.logits)?;
        let out = (ctx.tensor_view)(&sample.out)?;
        let rows = match (out.shape(), out.stride()) {
            (&[], _) => 1,
            (&[rows], &[1]) | (&[rows, 1], &[1, 1]) => rows,
            _ => {
                let out = out.desc();
                return Err(DispatchError::DescriptorInsideArena {
                    detail: format!(
                        "sample {}: out binding must be a scalar or contiguous [R] stride [1] or [R, 1] stride [1, 1] for conversion to 1-D (out ndim {}, shape[1] {}, stride {:?})",
                        sample.call_id, out.ndim, out.shape[1], out.stride
                    ),
                });
            }
        };
        let out = out.reshaped(&[rows], &[1], "sample out")?;
        env.sample(
            &out,
            &logits_desc,
            sample.temperature,
            sample.top_k,
            sample.seed.wrapping_add(ctx.seed_shift),
        )?;
        notify_op_done(on_op_done, sample.op_index, &sample.out);
    }
    Ok(())
}

/// Segment 9g của [`run_step_inner`]: copy tường minh của user op.
fn run_copy_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveCopyCall>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 9g) Mọi copy tường minh của user op tại op_index này, theo thứ
    // tự plan (qua wrapper checked mới dispatch_copy_checked —
    // kernel ref duy nhất, không có lane fast nên plan.kernel_path
    // không áp cho op này). Copy đứng sau sample (9f) và trước matmul
    // (10) để một matmul cùng bước đọc được đích copy. Đây là chính
    // user op `out = copy(src)`, khác hẳn CopyInsertion do planner
    // chèn quanh matmul ở segment 10 (dispatch_cast_checked theo
    // route của matmul, không snapshot riêng) — copy này không chèn
    // bản sao phụ nào cả: hook snapshot chạy đúng một lần sau mỗi
    // copy user. Descriptor src/out lấy thẳng từ binding; kernel cấm
    // alias tuyệt đối và chuẩn hoá bool khác 0 thành 1 theo dtype
    // thật (planner chỉ biết elem-size, không phân biệt bool/i8).
    while let Some(copy) = queue.take_at(op_index) {
        let src = (ctx.tensor_view)(&copy.src)?;
        let out = (ctx.tensor_view)(&copy.out)?;
        env.copy(&out, &src)?;
        notify_op_done(on_op_done, copy.op_index, &copy.out);
    }
    Ok(())
}

/// Segment 9h của [`run_step_inner`]: topk.
fn run_topk_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectiveTopk>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 9h) Mọi topk tại op_index này, theo thứ tự plan (qua
    // wrapper checked sẵn có dispatch_topk_checked, đường theo
    // plan.kernel_path). Topk đứng sau copy (9g) và trước matmul
    // (10) để một matmul cùng bước đọc được đích topk. Descriptor
    // x/values/indices lấy THẲNG từ binding, không chuyển đổi cục
    // bộ (khác sample 9f): ở đây là 2-D nên ndim của kernel
    // bằng đúng ndim của x. Snapshot gọi HAI lần cho mỗi op —
    // lần lượt với tên values rồi tên indices — khác mọi op khác
    // chỉ gọi một lần/op.
    while let Some(topk) = queue.take_at(op_index) {
        let x = (ctx.tensor_view)(&topk.x)?;
        let values = (ctx.tensor_view)(&topk.values)?;
        let indices = (ctx.tensor_view)(&topk.indices)?;
        env.topk(&values, &indices, &x, topk.k)?;
        notify_op_done(on_op_done, topk.op_index, &topk.values);
        notify_op_done(on_op_done, topk.op_index, &topk.indices);
    }
    Ok(())
}

/// Segment 9i của [`run_step_inner`]: paged_attention.
fn run_paged_attn_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectivePagedAttn>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 9i) Mọi paged_attention tại op_index này, theo thứ tự plan
    // (qua wrapper checked sẵn có
    // dispatch_paged_attention_checked với pool lấy từ
    // StepRunOptions::pool, kernel theo plan.kernel_path). Paged_attention đứng ở segment 9i —
    // sau topk (9h) và trước paged_kv_write (9j) tại cùng
    // op_index, và trước matmul (10) — để một matmul cùng bước đọc
    // được đích paged. Thứ tự tại cùng op_index là attn trước
    // kv_write; chương trình write-trước-attend dùng op_index tăng
    // dần theo thứ tự lệnh như các lát khác (kv_write ở op_index
    // nhỏ hơn attn). Descriptor kv_cache KHÔNG lấy từ arena: nó do
    // runner dựng từ view 0 của pool thật qua
    // KvPool::cache_view. Hook snapshot chạy đúng một lần sau mỗi
    // attn với tên `out`.
    //
    // Forbidden: truyền `forbidden_ranges` của inner nguyên vẹn
    // như mọi op khác, kể cả khi nó gồm khoảng pool. Lý do đọc từ
    // wrapper: dispatch_paged_attention_checked gọi
    // check_descriptors_outside trên chính các struct descriptor
    // (địa chỉ struct, xem check_descriptors_outside) — struct
    // kv_cache do runner dựng nằm trên stack nên nằm ngoài mọi
    // khoảng cấm; data của kv_cache nằm trong pool thì do
    // PoolMemory::check_call bên trong dispatch_paged_with_pool
    // kiểm alias vật lý (X-0230) trước kernel, không phải
    // check_descriptors_outside. Loại khoảng pool khỏi forbidden
    // sẽ chỉ làm mất cổng khoảng cấm cho các descriptor arena khác.
    while let Some(attn) = queue.take_at(op_index) {
        let Some(pool) = ctx.pool else {
            return Err(DispatchError::DescriptorInsideArena {
                detail: format!(
                    "paged_attention {}: paged ops present but no PoolMemory supplied",
                    attn.call_id
                ),
            });
        };
        let args = PagedAttnArgs::new(attn, pool, ctx.tensor_view)?;
        env.paged_attention(
            &args.out,
            &args.q,
            &args.kv_cache,
            &args.block_table,
            &args.tok_seq,
            &args.ctx_len,
            attn.scale,
        )?;
        notify_op_done(on_op_done, attn.op_index, &attn.out);
    }
    Ok(())
}

/// Segment 9j của [`run_step_inner`]: paged_kv_write.
fn run_paged_kv_write_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, EffectivePagedKvWrite>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 9j) Mọi paged_kv_write tại op_index này, theo thứ tự plan
    // (qua wrapper checked sẵn có
    // dispatch_paged_kv_write_checked với pool lấy từ
    // StepRunOptions::pool). Sau attn (9i) tại cùng op_index và trước matmul
    // (10); xem ghi chú thứ tự ở 9i. Kv_write không có arena out:
    // đầu ghi duy nhất là kv_cache trong pool do runner dựng, nên
    // hook snapshot gọi đúng một lần với tên tổng hợp "kv_cache"
    // (String tạm tạo trong segment này) — CLI xử lý tên đặc biệt
    // này. Forbidden truyền nguyên vẹn như ở 9i.
    while let Some(kv_write) = queue.take_at(op_index) {
        let Some(pool) = ctx.pool else {
            return Err(DispatchError::DescriptorInsideArena {
                detail: format!(
                    "paged_kv_write {}: paged ops present but no PoolMemory supplied",
                    kv_write.call_id
                ),
            });
        };
        let args = PagedKvWriteArgs::new(kv_write, pool, ctx.tensor_view)?;
        env.paged_kv_write(
            &args.kv_cache,
            &args.k_new,
            &args.v_new,
            &args.block_table,
            &args.tok_seq,
            &args.tok_pos,
        )?;
        if let Some(cb) = on_op_done.as_deref_mut() {
            let kv_cache_name = String::from("kv_cache");
            cb(kv_write.op_index, &kv_cache_name);
        }
    }
    Ok(())
}

/// Segment 10 của [`run_step_inner`]: matmul kèm copy chèn.
fn run_matmul_segment(
    ctx: &StepRunCtx<'_>,
    env: &mut CallEnv<'_>,
    queue: &mut OpQueue<'_, mll_core::plan::EffectiveMatmul>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 10) Mọi matmul tại op_index này, theo thứ tự plan, gồm copy chèn
    // quanh matmul (copy_path theo route; thứ tự
    // BeforeMatmul -> matmul -> AfterMatmul).
    while let Some(call) = queue.take_at(op_index) {
        let (before_copies, after_copies): (
            &[&mll_core::plan::CopyInsertion],
            &[&mll_core::plan::CopyInsertion],
        ) = match ctx.copies_by_call.get(call.call_id.as_str()) {
            Some((before, after)) => (before.as_slice(), after.as_slice()),
            None => (&[], &[]),
        };
        let copy_path = matmul_route_path(call.route);
        for copy in before_copies.iter().copied() {
            let src = (ctx.tensor_view)(&copy.source)?;
            let dst = (ctx.tensor_view)(&copy.dest)?;
            env.cast_on(copy_path, &dst, &src)?;
        }
        let a = (ctx.tensor_view)(&call.a)?;
        let b = (ctx.tensor_view)(&call.b)?;
        let out = (ctx.tensor_view)(&call.out)?;
        // Autocast: out tạm ở dtype đích trong
        // workspace + cast ngược khi call có cast đang hoạt động,
        // đường thẳng cũ trong mọi trường hợp còn lại. Snapshot ở
        // dưới vẫn gọi đúng một lần với `call.out` sau khi cast
        // ngược và copy sau hoàn tất.
        let autocast_dest = autocast_dest_for_call(ctx.plan, call, ctx.planned_by_name);
        env.matmul(&out, &a, &b, call.route, autocast_dest)?;
        for copy in after_copies.iter().copied() {
            let src = (ctx.tensor_view)(&copy.source)?;
            let dst = (ctx.tensor_view)(&copy.dest)?;
            env.cast_on(copy_path, &dst, &src)?;
        }
        notify_op_done(on_op_done, call.op_index, &call.out);
    }
    Ok(())
}

/// Thân lịch hợp nhất của [`run_step`]: đọc mọi danh sách op thẳng từ
/// `plan`, sắp ổn định từng danh sách theo `op_index` (op cùng chỉ số giữ
/// thứ tự trong plan), rồi đi qua các `op_index` phân biệt theo thứ tự
/// tăng dần. Tại mỗi chỉ số, các op chạy theo thứ tự segment, mỗi segment
/// là một hàm `run_*_segment` (unary, binary, compare, cast, scale/axpy,
/// softmax, norm, ..., paged_attention, paged_kv_write, rồi matmul kèm copy
/// chèn BeforeMatmul/AfterMatmul), nên op ghi operand cho matmul cùng bước
/// đã xong trước khi matmul đọc. Copy chèn chỉ gắn với matmul call; kernel
/// các op không phải matmul chọn theo `plan.kernel_path`. Workspace của `env`
/// phải đủ cho op cần nó; `run_step` lo phần tự cấp.
fn run_step_inner(
    step: &StepCore<'_>,
    arena: ArenaPtr<'_>,
    mut env: CallEnv<'_>,
    pool: Option<KvPool<'_>>,
    thread_pool: Option<&crate::thread_pool::ThreadPool>,
    mut on_op_done: OnOpDone<'_>,
) -> Result<(), DispatchError> {
    require_blas_ready()?;
    // Op paged mà không có pool là phá vỡ bất biến nội bộ (run_step
    // đã trả PagedPoolMissing trước khi tới đây). Trả lỗi typed thay vì
    // panic/unwrap khi dựng descriptor kv_cache ở segment 9i/9j; kiểm
    // ngay đầu inner nên không op nào chạy trước khi phát hiện.
    if (!step.plan.paged_attn_ops.is_empty() || !step.plan.paged_kv_write_ops.is_empty())
        && pool.is_none()
    {
        return Err(DispatchError::DescriptorInsideArena {
            detail: "paged ops present but no PoolMemory supplied to the step runner".to_string(),
        });
    }
    let plan = step.plan;
    let mut queues = step.queues.clone();
    let codegen = step.codegen.get();
    let fusion = (codegen != CodegenMode::Off && plan.kernel_path == KernelPath::Fast).then(|| {
        let discard = step.discard_unobserved.get();
        FusionRun {
            plan: step.fusion[usize::from(discard)].get_or_init(|| {
                let binding_of = |name: &str| step.binding_by_name.get(name).copied();
                FusionPlan::new(plan, binding_of, discard)
            }),
            mode: codegen,
            discard_unobserved: discard,
        }
    });
    let tensor_view = |name: &str| match step.slots.get(name) {
        Some(slot) => arena.bind(name, slot),
        None => desc_for(&step.planned_by_name, &step.binding_by_name, arena, name),
    };
    let ctx = StepRunCtx {
        seed_shift: step.seed_shift.get(),
        plan,
        tensor_view: &tensor_view,
        planned_by_name: &step.planned_by_name,
        copies_by_call: &step.copies_by_call,
        forbidden_ranges: env.forbidden(),
        pool,
        thread_pool,
        fusion,
    };

    // Đi song song các danh sách đã sắp: luôn xử lý op_index nhỏ hơn tiếp
    // theo; khi bằng nhau, vòng trong chạy hết từng loại theo thứ tự unary,
    // binary, compare, cast, scale/axpy, softmax, norm, reduce, embedding,
    // cross_entropy, masked_fill, rope, argmax, dense_attn, sample, copy,
    // topk, paged_attn, paged_kv_write, matmul. Đây cũng là thứ tự segment
    // của `BackwardOpRef` ở planner.
    while let Some(op_index) = queues.next_op_index() {
        let done = &mut on_op_done;
        if ctx.fusion.is_some() && fuse_run(&ctx, &mut queues, op_index, done) {
            continue;
        }
        run_unary_segment(&ctx, &mut env, &mut queues.unary, op_index, done)?;
        run_binary_segment(&ctx, &mut env, &mut queues.binary, op_index, done)?;
        run_compare_segment(&ctx, &mut env, &mut queues.compare, op_index, done)?;
        run_cast_segment(&ctx, &mut env, &mut queues.cast, op_index, done)?;
        run_scale_axpy_segment(&ctx, &mut env, &mut queues.scale_axpy, op_index, done)?;
        run_softmax_segment(&ctx, &mut env, &mut queues.softmax, op_index, done)?;
        run_norm_segment(&ctx, &mut env, &mut queues.norm, op_index, done)?;
        run_reduce_segment(&ctx, &mut env, &mut queues.reduce, op_index, done)?;
        run_embedding_segment(&ctx, &mut env, &mut queues.embedding, op_index, done)?;
        run_cross_entropy_segment(&ctx, &mut env, &mut queues.cross_entropy, op_index, done)?;
        run_masked_fill_segment(&ctx, &mut env, &mut queues.masked_fill, op_index, done)?;
        run_rope_segment(&ctx, &mut env, &mut queues.rope, op_index, done)?;
        run_argmax_segment(&ctx, &mut env, &mut queues.argmax, op_index, done)?;
        run_dense_attn_segment(&ctx, &mut env, &mut queues.dense_attn, op_index, done)?;
        run_sample_segment(&ctx, &mut env, &mut queues.sample, op_index, done)?;
        run_copy_segment(&ctx, &mut env, &mut queues.copy, op_index, done)?;
        run_topk_segment(&ctx, &mut env, &mut queues.topk, op_index, done)?;
        run_paged_attn_segment(&ctx, &mut env, &mut queues.paged_attn, op_index, done)?;
        run_paged_kv_write_segment(&ctx, &mut env, &mut queues.paged_kv_write, op_index, done)?;
        run_matmul_segment(&ctx, &mut env, &mut queues.matmul, op_index, done)?;
    }
    Ok(())
}

/// Runner và chuỗi backward an toàn: nhận lát byte thay cho con trỏ, tự kiểm độ dài và căn lề.
///
/// Plan, binding và đồ thị được tiền kiểm một lần và giữ dưới dạng offset, nên [`PreparedStep`] và
/// [`BackwardChain`] không mượn arena giữa hai lượt chạy: bên gọi đọc, ghi arena tự do, kể cả
/// chuyển nó sang địa chỉ khác. Mỗi lượt mượn độc quyền arena, grad, workspace và pool KV, nên
/// hai lượt không bao giờ chạm chung byte nào.
///
/// Arena, grad và workspace khác rỗng phải bắt đầu ở bội của 64 byte
/// ([`crate::region::AlignedArena`]); sai, hoặc ngắn hơn plan đòi, là
/// [`DispatchError::DescriptorInsideArena`] trước khi op nào chạy. Các khoảng cấm đặt descriptor
/// do module này tự lập.
///
/// Gọi được từ mọi luồng sau khi [`crate::blas_init::init`] xong. Trạng thái dùng chung giữa các
/// lời gọi đều có khoá: OpenBLAS, executor của matmul làn fast, thiết bị GPU. Riêng số luồng của
/// executor được đọc không khoá, nhưng nó không đổi sau lần đặt đầu. Gọi từ worker của chính
/// `thread_pool` thì panic. FTZ/DAZ ([`crate::cpu_features::set_ftz_daz`]) là thiết lập
/// theo luồng, nên luồng chưa bật nó có thể cho số dưới chuẩn khác.
pub mod safe {
    use super::{ChainCore, DispatchError, OnOpDone, StepCore, TensorBinding};
    use crate::codegen::CodegenMode;
    use crate::kernel_call::{query_backward_chain, query_step_scratch};
    use crate::paged_pool::PoolMemory;
    use crate::region::{ArenaMut, CallEnv, KvPool, QueryArena, TensorView, Workspace};
    use crate::thread_pool::ThreadPool;
    use mll_core::autodiff::{BackwardGraph, Graph, TensorId};
    use mll_core::plan::StepPlan;
    use mll_core::plan::types::MatmulRoute;

    /// Một matmul bằng kernel OpenBLAS (hay GPU khi lane gpu bật và nhận ca này), như op matmul
    /// của làn ref. Dtype, shape và chồng lấn do kernel kiểm trước lần ghi đầu tiên: `out` chung
    /// byte với `a` hay `b` là `MLL_E_ALIAS`.
    pub fn matmul(
        env: &mut CallEnv<'_>,
        out: &TensorView<'_>,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        env.matmul(out, a, b, MatmulRoute::Blas, None)
    }

    /// Gọi sau mỗi op: (op_index, tên đích, cả arena step).
    pub type OpCallback<'a> = &'a mut dyn FnMut(u32, &str, &[u8]);

    /// Tùy chọn của một lượt [`PreparedStep::run`].
    #[derive(Default)]
    pub struct StepRunOptions<'a> {
        /// Pool KV của op paged. Bắt buộc khi plan có paged_attn hoặc paged_kv_write.
        pub pool: Option<&'a mut PoolMemory>,
        /// Thread pool cho binary lớn. Không cần `pool`.
        pub thread_pool: Option<&'a ThreadPool>,
        /// Topk gọi hai lần; paged_kv_write gọi với tên `"kv_cache"`.
        pub on_op_done: Option<OpCallback<'a>>,
    }

    /// Plan đã chuẩn bị cho một bộ binding, chạy được trên mọi arena đủ dài.
    pub struct PreparedStep<'a>(StepCore<'a>);

    impl<'a> PreparedStep<'a> {
        /// Binding hỏng không báo ở đây mà ở lượt chạy, đúng tại op dùng nó.
        pub fn new(plan: &'a StepPlan, bindings: &'a [TensorBinding]) -> Self {
            Self(StepCore::new(plan, bindings))
        }

        /// Như [`super::PreparedStep::set_codegen`].
        pub fn set_codegen(&self, mode: CodegenMode) {
            self.0.set_codegen(mode);
        }

        /// Như [`super::PreparedStep::set_discard_unobserved`]. Đọc tensor trung gian khi đã bật
        /// cho giá trị cũ của ô đó, không phải kết quả của op.
        pub fn set_discard_unobserved(&self, discard: bool) {
            self.0.set_discard_unobserved(discard);
        }

        /// Như [`super::PreparedStep::set_sample_seed_shift`].
        pub fn set_sample_seed_shift(&self, shift: u64) {
            self.0.set_sample_seed_shift(shift);
        }

        /// Một lượt chạy. `arena` dài ít nhất `plan.s_step_bytes`. `ws` rỗng thì runner tự cấp
        /// scratch; khác rỗng thì cần [`run_step_scratch_bytes`] byte, thiếu là
        /// [`DispatchError::WorkspaceTooSmall`] tại op cần nó.
        pub fn run(
            &self,
            arena: &mut [u8],
            ws: &mut [u8],
            opts: StepRunOptions<'_>,
        ) -> Result<(), DispatchError> {
            let StepRunOptions {
                pool,
                thread_pool,
                on_op_done,
            } = opts;
            let arena = ArenaMut::new(arena);
            let step = arena.prefix("step arena", self.0.plan.s_step_bytes)?;
            let ws = Workspace::aligned(ws)?;
            let mut forbidden = vec![arena.addr_range(), ws.addr_range()];
            let pool = pool.map(|pool| {
                forbidden.extend(pool.views().iter().map(|view| (view.vaddr, view.len)));
                KvPool::from_exclusive(pool)
            });
            let mut callback = on_op_done.map(|cb| arena.op_callback(cb));
            let on_op_done: OnOpDone<'_> = match &mut callback {
                Some(callback) => Some(callback),
                None => None,
            };
            self.0
                .run(step, pool, &forbidden, ws, thread_pool, on_op_done)
        }
    }

    /// [`PreparedStep::new`] rồi một lượt [`PreparedStep::run`].
    pub fn run_step(
        plan: &StepPlan,
        bindings: &[TensorBinding],
        arena: &mut [u8],
        ws: &mut [u8],
        opts: StepRunOptions<'_>,
    ) -> Result<(), DispatchError> {
        PreparedStep::new(plan, bindings).run(arena, ws, opts)
    }

    /// Số byte scratch mà [`run_step`] tự cấp khi nhận `ws` rỗng; cấp một lần rồi truyền vào mọi
    /// lượt thì runner không cấp nữa. `arena` chỉ để dựng descriptor, không bị đọc: dùng
    /// [`crate::region::ProbeRegion`] khi arena thật chưa có. Thiếu `pool` thì không tính op
    /// paged.
    pub fn run_step_scratch_bytes<'q>(
        plan: &StepPlan,
        bindings: &[TensorBinding],
        arena: impl Into<QueryArena<'q>>,
        pool: Option<&PoolMemory>,
    ) -> Result<usize, DispatchError> {
        query_step_scratch(plan, bindings, arena.into(), pool)
    }

    /// Chuỗi backward đã tiền kiểm, chạy được trên mọi arena step và arena grad đủ dài. Thứ tự
    /// bước, cộng dồn, seed và lỗi như [`super::run_backward_chain`].
    pub struct BackwardChain<'a>(ChainCore<'a>);

    impl<'a> BackwardChain<'a> {
        /// Tiền kiểm cả chuỗi. `arena` và `grad` chỉ để dựng descriptor: không bị đọc hay ghi,
        /// không bị giữ lại.
        #[allow(clippy::too_many_arguments)]
        pub fn new<'q>(
            plan: &'a StepPlan,
            graph: &Graph,
            backward: &'a BackwardGraph,
            forward_names: &[String],
            bindings: &[TensorBinding],
            grad_bindings: &[TensorBinding],
            arena: impl Into<QueryArena<'q>>,
            grad: impl Into<QueryArena<'q>>,
            seed_id: TensorId,
            seed_value: f64,
        ) -> Result<Self, DispatchError> {
            let layout = query_backward_chain(
                plan,
                graph,
                backward,
                forward_names,
                bindings,
                grad_bindings,
                arena.into(),
                grad.into(),
                seed_id,
                Some(seed_value),
            )?;
            Ok(Self(ChainCore {
                layout,
                plan,
                backward,
                seed_value,
            }))
        }

        /// Số byte `ws` chính xác mà [`BackwardChain::run`] cần.
        pub fn workspace_bytes(&self) -> usize {
            self.0.layout.total_needed()
        }

        /// Một lượt chạy. `ws` ngắn hơn [`BackwardChain::workspace_bytes`] là
        /// [`DispatchError::WorkspaceTooSmall`], trước khi arena grad bị ghi.
        pub fn run(
            &self,
            arena: &mut [u8],
            grad: &mut [u8],
            ws: &mut [u8],
        ) -> Result<(), DispatchError> {
            let (arena, grad) = (ArenaMut::new(arena), ArenaMut::new(grad));
            let step_ptr = arena.prefix("step arena", self.0.plan.s_step_bytes)?;
            let grad_ptr = grad.prefix("grad arena", self.0.layout.grad_bytes as u64)?;
            let ws = Workspace::aligned(ws)?;
            let forbidden = [arena.addr_range(), grad.addr_range(), ws.addr_range()];
            self.0.run(step_ptr, grad_ptr, &forbidden, ws)
        }
    }

    /// Số byte `ws` chính xác của [`run_backward_chain`]; seed chỉ được kiểm dtype. Hai vùng chỉ
    /// để dựng descriptor như ở [`BackwardChain::new`].
    #[allow(clippy::too_many_arguments)]
    pub fn backward_chain_workspace<'q>(
        plan: &StepPlan,
        graph: &Graph,
        backward: &BackwardGraph,
        forward_names: &[String],
        bindings: &[TensorBinding],
        grad_bindings: &[TensorBinding],
        arena: impl Into<QueryArena<'q>>,
        grad: impl Into<QueryArena<'q>>,
        seed_id: TensorId,
    ) -> Result<usize, DispatchError> {
        let layout = query_backward_chain(
            plan,
            graph,
            backward,
            forward_names,
            bindings,
            grad_bindings,
            arena.into(),
            grad.into(),
            seed_id,
            None,
        )?;
        Ok(layout.total_needed())
    }

    /// [`BackwardChain::new`] rồi một lượt [`BackwardChain::run`].
    #[allow(clippy::too_many_arguments)]
    pub fn run_backward_chain(
        plan: &StepPlan,
        graph: &Graph,
        backward: &BackwardGraph,
        forward_names: &[String],
        bindings: &[TensorBinding],
        grad_bindings: &[TensorBinding],
        arena: &mut [u8],
        grad: &mut [u8],
        ws: &mut [u8],
        seed_id: TensorId,
        seed_value: f64,
    ) -> Result<(), DispatchError> {
        BackwardChain::new(
            plan,
            graph,
            backward,
            forward_names,
            bindings,
            grad_bindings,
            &*arena,
            &*grad,
            seed_id,
            seed_value,
        )?
        .run(arena, grad, ws)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels;

    // Selection được test qua hàm thuần `kernel_for_path` (mock-free): dispatcher
    // thật gọi thẳng FFI C nên không mock được nếu không thêm tầng gián tiếp;
    // hàm thuần này là đúng phép rẽ nhánh mà mọi dispatch_*_checked dùng
    // (Ref -> ref symbol, Fast -> avx2 symbol). Test này ghim: Fast chọn
    // đúng con trỏ hàm avx2 đã khai báo trong kernels.rs.
    #[test]
    fn fast_path_selects_avx2_symbol() {
        extern "C" fn slot(
            _a: *const MllTensor,
            _b: *const MllTensor,
            _ws: *mut c_void,
            _n: usize,
        ) -> crate::ffi::MllStatus {
            0
        }
        extern "C" fn slot_fast(
            _a: *const MllTensor,
            _b: *const MllTensor,
            _ws: *mut c_void,
            _n: usize,
        ) -> crate::ffi::MllStatus {
            7
        }
        type K = unsafe extern "C" fn(
            *const MllTensor,
            *const MllTensor,
            *mut c_void,
            usize,
        ) -> crate::ffi::MllStatus;
        let r: K = slot;
        let f: K = slot_fast;
        assert_eq!(kernel_for_path(KernelPath::Ref, r, f) as usize, r as usize);
        assert_eq!(kernel_for_path(KernelPath::Fast, r, f) as usize, f as usize);
        // Ánh xạ thật với symbol avx2: Fast phải trỏ tới đúng hàm đã khai báo.
        // Cast fn-item sang fn-pointer tường minh: hai symbol khác fn-item
        // nên không cùng một T nếu không cast (E0308).
        let chosen = kernel_for_path(
            KernelPath::Fast,
            kernels::mll_softmax as K,
            kernels::mll_softmax_avx2 as K,
        );
        assert_eq!(chosen as usize, kernels::mll_softmax_avx2 as K as usize);
        let chosen_ref = kernel_for_path(
            KernelPath::Ref,
            kernels::mll_softmax as K,
            kernels::mll_softmax_avx2 as K,
        );
        assert_eq!(chosen_ref as usize, kernels::mll_softmax as K as usize);
    }

    #[test]
    fn finite_gate_rejects_nonfinite_for_norm_and_adamw_scalars() {
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                matches!(
                    check_finite_scalar(bad, 2),
                    Err(DispatchError::ScalarOutOfRange { .. })
                ),
                "eps={bad} f32"
            );
            assert!(
                matches!(
                    check_finite_scalar(bad, 1),
                    Err(DispatchError::ScalarOutOfRange { .. })
                ),
                "eps={bad} f64"
            );
        }
        // Finite hợp lệ qua cổng finite (dấu/miền nhỏ hơn do kernel kiểm tiếp).
        assert!(check_finite_scalar(0.0, 2).is_ok());
        assert!(check_finite_scalar(1e-5, 2).is_ok());
        assert!(
            check_finite_scalar(-1.0, 2).is_ok(),
            "âm finite không thuộc cổng finite; kernel norm/adamw tự trả MLL_E_ARG"
        );
    }

    #[test]
    fn magnitude_gate_still_passes_nonfinite_for_ieee_ops() {
        // Alpha của scale/axpy, scale của attention, value của
        // masked_fill (float) — NaN/±inf hợp lệ, cổng độ lớn cũ phải giữ
        // nguyên hành vi này (chỉ finite > f32::MAX mới bị chặn).
        for ok in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(check_float_scalar(ok, 2).is_ok(), "dtype f32 scalar={ok}");
            assert!(check_float_scalar(ok, 1).is_ok(), "dtype f64 scalar={ok}");
        }
        assert!(matches!(
            check_float_scalar(f64::from(f32::MAX) * 2.0, 2),
            Err(DispatchError::ScalarOutOfRange { .. })
        ));
        assert!(check_scalar_public_passthrough());
    }

    // Mượn chung pool để vừa giữ view vừa hỏi lại pool.
    #[test]
    #[allow(unsafe_code)]
    fn paged_kv_cache_desc_and_flat_conversion() {
        // Helper dựng kv_cache + chuyển descriptor paged chạy được
        // vô điều kiện (không qua cổng BLAS): pool 4096 byte, T=2,
        // Hkv=1, D=2, f32 elem 4 -> một trang 2*T*Hkv*D*elem = 32 byte,
        // P = 4096/32 = 128.
        let pool = match PoolMemory::create(4096) {
            Ok(pool) => pool,
            Err(_) => return,
        };
        // SAFETY: không kernel nào chạy trong test này.
        let kv = unsafe { KvPool::from_shared(&pool) };
        let cache = kv
            .cache_view(2, 1, 2, 2, "pa0", "paged_attention")
            .expect("kv_cache descriptor từ pool thật phải dựng được");
        let desc = cache.desc();
        assert_eq!(desc.ndim, 5);
        assert_eq!(desc.shape, [128, 2, 2, 1, 2, 0, 0, 0]);
        assert_eq!(desc.stride, [8, 4, 2, 2, 1, 0, 0, 0]);
        assert_eq!(desc.dtype, 2);
        let view_ptr = pool.view_ptr(&pool.views()[0]).expect("view 0 còn sống") as *mut c_void;
        assert_eq!(desc.data, view_ptr);
        assert!(std::ptr::eq(cache.pool(), &pool));
        let refuse = |dtype, h_kv, page_tokens, d, want: &str| {
            let got = kv.cache_view(dtype, h_kv, page_tokens, d, "pa0", "paged_attention");
            match got {
                Err(DispatchError::DescriptorInsideArena { detail }) => {
                    assert!(detail.starts_with("paged_attention pa0: "), "{detail}");
                    assert!(detail.contains(want), "{detail:?} không chứa {want:?}");
                }
                other => panic!("{want}: {other:?}"),
            }
        };
        // P=0: T phóng lên 1_000_000 -> trang cần 16_000_000 byte > view.
        refuse(2, 1, 1_000_000, 2, "P=0");
        refuse(
            2,
            u64::MAX,
            2,
            2,
            "h_kv 18446744073709551615 does not fit i64",
        );
        refuse(
            2,
            1,
            u64::MAX,
            2,
            "page_tokens 18446744073709551615 does not fit",
        );
        refuse(2, 1, 0, 2, "must be >= 1, got h_kv 1, T 0, D 2");
        refuse(99, 1, 2, 2, "unknown dtype code 99 for kv_cache");
        refuse(
            2,
            1 << 40,
            1 << 40,
            2,
            "stride for K/V (dim 1) overflows i64",
        );
        refuse(1, 1 << 30, 1 << 30, 2, "page byte size overflows u64");
        // Chuyển phẳng 2-D -> 3-D và guard sai hình.
        let mut buf = AlignedArena::zeroed(64, 64).expect("cấp được");
        let arena = crate::region::ArenaMut::new(&mut buf);
        let view = |dtype: DType, rows: i64, cols: i64| {
            let size = (rows * cols) as u64 * dtype.size_bytes() as u64;
            arena
                .view("t", 0, size, dtype.code(), &[rows, cols], &[cols, 1])
                .expect("hợp lệ")
        };
        let f32 = DType::F32;
        let (flat, n_tokens, d) = view(f32, 2, 2)
            .paged_heads(2, 1, None, "pa0", "q")
            .expect("chuyển 2-D->3-D phải Ok");
        assert_eq!((n_tokens, d), (1, 2));
        assert_eq!(flat.desc().ndim, 3);
        assert_eq!(flat.desc().shape, [1, 2, 2, 0, 0, 0, 0, 0]);
        assert_eq!(flat.desc().stride, [4, 2, 1, 0, 0, 0, 0, 0]);
        assert!(matches!(
            view(f32, 3, 2).paged_heads(2, 1, None, "pa0", "q"),
            Err(DispatchError::DescriptorInsideArena { .. })
        ));
        // Mỗi hàng một token: [1, 4] với 2 đầu thành [1, 2, 2]; số cột không
        // chia hết cho số đầu thì vẫn là lỗi.
        let (token, n_tokens, d) = view(f32, 1, 4)
            .paged_heads(2, 1, Some(2), "pa0", "q")
            .expect("[N, H*D] phải Ok");
        assert_eq!((n_tokens, d), (1, 2));
        assert_eq!(token.desc().shape, [1, 2, 2, 0, 0, 0, 0, 0]);
        assert_eq!(token.desc().stride, [4, 2, 1, 0, 0, 0, 0, 0]);
        assert!(view(f32, 1, 3).paged_heads(2, 1, None, "pa0", "q").is_err());
        // Chuyển 2-D [N,1] -> 1-D [N] và guard N lệch, cột không liền.
        let tok = view(DType::I64, 1, 1)
            .paged_column(1, "pa0", "tok_seq")
            .expect("chuyển 2-D->1-D phải Ok");
        assert_eq!(tok.desc().ndim, 1);
        assert_eq!(tok.desc().shape, [1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(tok.desc().stride, [1, 0, 0, 0, 0, 0, 0, 0]);
        for (bad, want) in [
            (view(DType::I64, 2, 1), "rows 2 differ from token count 1"),
            (view(DType::I64, 1, 2), "must be contiguous [N, 1]"),
        ] {
            match bad.paged_column(1, "pa0", "tok_seq") {
                Err(DispatchError::DescriptorInsideArena { detail }) => {
                    assert!(detail.contains(want), "{detail}");
                }
                other => panic!("{other:?}"),
            }
        }
    }

    fn check_scalar_public_passthrough() -> bool {
        // check_scalar_for_tensor (pub, dùng bởi scale/axpy đường cũ) đi qua
        // cùng check_float_scalar nên cũng phải giữ ±inf/NaN hợp lệ.
        let mut buf = [0f32; 1];
        let t = MllTensor {
            data: buf.as_mut_ptr() as *mut c_void,
            dtype: 2,
            ndim: 1,
            shape: [1, 0, 0, 0, 0, 0, 0, 0],
            stride: [1, 0, 0, 0, 0, 0, 0, 0],
        };
        check_scalar_for_tensor(f64::INFINITY, &t).is_ok()
            && check_scalar_for_tensor(f64::NAN, &t).is_ok()
    }

    // Cổng vượt lát: view_overrun là hàm thuần, chạy ở mọi build; desc_for dùng nó để
    // từ chối binding đệm vượt lát plan trước khi kernel chạm byte nào.
    #[test]
    fn view_overrun_reports_span_only_when_view_exceeds_slice() {
        let mut buf = [0f32; 8];
        // f32 [2,2] stride (4,1): chạm 6 phần tử = 24 byte, vượt lát 16 byte.
        let padded = MllTensor {
            data: buf.as_mut_ptr() as *mut c_void,
            dtype: DType::F32.code(),
            ndim: 2,
            shape: [2, 2, 0, 0, 0, 0, 0, 0],
            stride: [4, 1, 0, 0, 0, 0, 0, 0],
        };
        let span = view_overrun(&padded, 16).expect("view đệm vượt lát 16 byte phải báo");
        assert!(span > 16, "span {span} phải vượt lát 16 byte");
        // f32 [2,2] stride (2,1): liền, chạm đúng 16 byte = lát nên không báo.
        let dense = MllTensor {
            data: buf.as_mut_ptr() as *mut c_void,
            dtype: DType::F32.code(),
            ndim: 2,
            shape: [2, 2, 0, 0, 0, 0, 0, 0],
            stride: [2, 1, 0, 0, 0, 0, 0, 0],
        };
        assert_eq!(view_overrun(&dense, 16), None);
    }

    /// Dựng `desc_for` cho tensor "x": lát plan 16 byte (2x2 f32) ở `offset` trong arena 64 byte.
    // Dựng `ArenaPtr` từ mảng của test.
    #[allow(unsafe_code)]
    fn desc_for_x(
        arena: &mut [f32; 16],
        offset: u64,
        binding: &TensorBinding,
    ) -> Result<MllTensor, DispatchError> {
        let planned = mll_core::plan::PlannedTensor {
            name: "x".to_string(),
            offset_bytes: offset,
            size_bytes: 16,
            raw_size_bytes: 16,
            def: 0,
            last: 1,
            placement_index: 0,
        };
        let planned_by_name = NameMap::from_iter([("x", &planned)]);
        let binding_by_name = NameMap::from_iter([("x", binding)]);
        // SAFETY: mảng 64 byte mượn độc quyền suốt lời gọi; view không ra khỏi hàm.
        let arena = unsafe { ArenaPtr::from_raw(arena.as_mut_ptr().cast(), 64) };
        desc_for(&planned_by_name, &binding_by_name, arena, "x").map(|view| *view.desc())
    }

    #[test]
    fn desc_for_padded_binding_overrunning_slice_is_descriptor_inside_arena() {
        // Binding đệm hàng: shape [2,2] stride (4,1) chạm 24 byte, vượt lát 16 byte của plan.
        let mut arena = [0f32; 16];
        let binding = TensorBinding {
            name: "x".to_string(),
            dtype_code: DType::F32.code(),
            shape: vec![2, 2],
            stride: vec![4, 1],
        };
        match desc_for_x(&mut arena, 0, &binding) {
            Err(DispatchError::DescriptorInsideArena { .. }) => {}
            other => panic!(
                "binding đệm vượt lát phải DescriptorInsideArena, được {:?}",
                other.map(|_| ())
            ),
        }
    }

    #[test]
    fn desc_for_dense_binding_inside_slice_is_ok() {
        // Binding liền shape [2,2] stride (2,1) chạm đúng 16 byte = lát plan: phải Ok.
        let mut arena = [0f32; 16];
        let binding = TensorBinding {
            name: "x".to_string(),
            dtype_code: DType::F32.code(),
            shape: vec![2, 2],
            stride: vec![2, 1],
        };
        let desc = desc_for_x(&mut arena, 0, &binding).expect("binding liền trong lát phải Ok");
        assert_eq!(desc.ndim, 2);
        assert_eq!(desc.stride, [2, 1, 0, 0, 0, 0, 0, 0]);
    }

    /// Plan dựng tay đặt tensor ở offset lệch căn hoặc quá cuối arena: lỗi dữ liệu, trước kernel.
    #[test]
    fn desc_for_misaligned_or_outside_offset_is_descriptor_inside_arena() {
        let mut arena = [0f32; 16];
        let binding = TensorBinding {
            name: "x".to_string(),
            dtype_code: DType::F32.code(),
            shape: vec![2, 2],
            stride: vec![2, 1],
        };
        desc_for_x(&mut arena, 48, &binding).expect("vừa khít cuối arena");
        for (offset, want) in [(2, "not aligned"), (52, "exceeds the 64 byte step arena")] {
            match desc_for_x(&mut arena, offset, &binding) {
                Err(DispatchError::DescriptorInsideArena { detail }) => {
                    assert!(detail.contains(want), "{detail}");
                }
                other => panic!("offset {offset}: {:?}", other.map(|_| ())),
            }
        }
    }

    /// Arena grad ngắn hơn bố cục bump hay null bị chối khi dựng view, trước mọi byte ghi;
    /// grad rỗng bỏ stride 0 của binding.
    // Dựng `ArenaPtr` từ con trỏ null và độ dài ngắn, điều API an toàn không cho.
    #[test]
    #[allow(unsafe_code)]
    fn short_or_null_grad_arena_is_refused_before_any_write() {
        let binding = |name: &str, shape: &[i64], stride: &[i64]| TensorBinding {
            name: name.to_string(),
            dtype_code: DType::F32.code(),
            shape: shape.to_vec(),
            stride: stride.to_vec(),
        };
        let bindings = [
            binding("a", &[2, 2], &[2, 1]),
            binding("e", &[3, 0], &[0, 1]),
            binding("b", &[20], &[1]),
        ];
        let names = bindings.each_ref().map(|b| b.name.clone());
        let layout = backward_grad_layout(&bindings).expect("bố cục hợp lệ");
        assert_eq!((layout.offsets[2], layout.total), (64, 192));
        let mut buf = AlignedArena::zeroed(192, 64).expect("cấp được");
        let base: *mut c_void = buf.as_mut_ptr().cast();
        let views = |base, len| {
            // SAFETY: `len` không quá 192 byte của `buf` (0 với null); test không chạy kernel.
            let grad = unsafe { ArenaPtr::from_raw(base, len) };
            backward_prepare_grad_views(&names, &bindings, grad, &layout)
        };
        let full = views(base, 192).expect("đủ arena");
        assert_eq!(full[1].stride(), [1, 1]);
        assert_eq!(full[2].desc().data.addr(), base.addr() + 64);
        for (base, len, want) in [
            (base, 128, "exceeds the 128 byte"),
            (core::ptr::null_mut(), 0, "null grad arena"),
        ] {
            match views(base, len) {
                Err(DispatchError::DescriptorInsideArena { detail }) => {
                    assert!(detail.contains(want), "{detail}");
                }
                other => panic!("{want}: {other:?}"),
            }
        }
    }
}

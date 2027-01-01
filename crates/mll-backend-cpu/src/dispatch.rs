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
use crate::kernels;
use crate::paged_pool::{Operand, PoolError, PoolMemory, Role};
use crate::status_map::map_kernel_status;
use mll_core::autodiff::{
    BackwardGraph, BackwardStep, BinaryKind, ForwardOp, GradRole, Graph, ReduceGradKind, TensorId,
    verify_backward_order,
};
use mll_core::dtype::DType;
use mll_core::layout::validate_output_layout;
use mll_core::lexer::Span;
use mll_core::plan::{
    BinaryOpKind, CompareOpKind, EffectiveArgmax, EffectiveCast, EffectiveCompare,
    EffectiveCopyCall, EffectiveDenseAttn, EffectiveEmbedding, EffectiveMaskedFill, EffectiveNorm,
    EffectivePagedAttn, EffectivePagedKvWrite, EffectiveReduce, EffectiveRope, EffectiveSample,
    EffectiveScaleAxpy, EffectiveSoftmax, EffectiveTopk, KernelPath, MemoryQuery, NormKind,
    ReduceKind, RegionBlocks, ResourceError, ScaleAxpyKind, UnaryOpKind, check_resources,
};
use std::alloc::{Layout, alloc_zeroed};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, Once, OnceLock, PoisonError};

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

fn map_status(status: i32) -> Result<(), DispatchError> {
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

/// Địa chỉ buffer executor đường fast (fa_executor của C, do Rust cấp); 0 khi
/// cấp phát thất bại. Storage này sống trong tiến trình Rust suốt vòng đời
/// tiến trình — ràng buộc không cấp phát chỉ áp cho TU C của kernel, nên
/// storage phía Rust được phép.
static AVX2_EXECUTOR_ADDR: OnceLock<usize> = OnceLock::new();

/// Trần số luồng của executor, đặt bởi [`set_matmul_thread_limit`]; 0 là không
/// giới hạn.
static MATMUL_THREAD_LIMIT: AtomicUsize = AtomicUsize::new(0);

/// Số luồng đã truyền vào `mll_matmul_avx2_executor_init`; 0 khi chưa init hoặc
/// cấp buffer hỏng. Ghi trong `call_once` của executor.
static AVX2_EXECUTOR_THREADS: AtomicI32 = AtomicI32::new(0);

/// Trần số luồng của executor matmul lane fast. Driver đặt từ `MLL_THREADS`
/// trước lần dùng executor đầu tiên; executor chỉ khởi tạo một lần nên đặt
/// sau đó không có tác dụng. 0 là không giới hạn.
pub fn set_matmul_thread_limit(limit: usize) {
    MATMUL_THREAD_LIMIT.store(limit, Ordering::Relaxed);
}

/// Khởi tạo executor lane fast nếu chưa, rồi trả số luồng đã truyền vào
/// `mll_matmul_avx2_executor_init` (file C còn chặn trên 256); 0 nếu cấp buffer
/// hỏng. Để test kiểm trần luồng mà không đếm luồng của hệ điều hành.
pub fn matmul_executor_threads() -> i32 {
    ensure_matmul_avx2_executor_once();
    // `call_once` đồng bộ với lần ghi trong closure nên Relaxed là đủ.
    AVX2_EXECUTOR_THREADS.load(Ordering::Relaxed)
}

/// Số luồng cấp cho executor: `min(affinity, limit)` khi `limit > 0`, tối thiểu
/// 1 (kể cả khi `affinity <= 0` do C báo lỗi). `limit` vượt `i32::MAX` không thu
/// hẹp được gì nên giữ `affinity`.
fn matmul_thread_budget(affinity: i32, limit: usize) -> i32 {
    let available = affinity.max(1);
    match i32::try_from(limit) {
        Ok(0) | Err(_) => available,
        Ok(limit) => available.min(limit),
    }
}

/// Cấp executor đường fast đúng một lần: hỏi C kích thước/căn lề, cấp buffer
/// theo đúng thước đó, init với ngân sách luồng của lượt này: số lõi vật lý
/// trong affinity, chặn trên bởi [`set_matmul_thread_limit`] (đọc một lần ở
/// đây). Tạo lười: chỉ gọi ngay trước mỗi lần đọc [`matmul_avx2_executor`], tức
/// trong [`dispatch_matmul_fast_checked`] và ở truy vấn workspace matmul Own/
/// OwnBatched của runner theo plan, và từ [`matmul_executor_threads`]. Cổng
/// [`require_blas_ready`] không gọi hàm này, nên chương trình
/// lane ref không đọc topology CPU hay cấp executor. `Once::call_once`
/// idempotent nên các điểm gọi dùng chung một Once là an toàn. Executor không
/// phụ thuộc trạng thái init OpenBLAS (đường fast không gọi BLAS), như đường
/// gọi thẳng `dispatch_matmul_fast_checked` vốn đã ensure không qua cổng.
///
/// Buffer KHÔNG BAO GIỜ được giải phóng: pool nền của executor giữ con trỏ
/// tới nó tới hết tiến trình (ref/matmul.h, hợp đồng ctx: "ctx đó không bao
/// giờ được giải phóng sau khi đã chạy đa luồng"), nên storage bị rò cố ý
/// đúng một lần cho cả tiến trình.
fn ensure_matmul_avx2_executor_once() {
    static AVX2_EXECUTOR_INIT: Once = Once::new();
    AVX2_EXECUTOR_INIT.call_once(|| {
        // SAFETY: các hàm C thuần không tham số, chỉ trả sizeof/_Alignof của
        // fa_executor; không chạm bộ nhớ của Rust.
        let size = unsafe { kernels::mll_matmul_avx2_executor_size() };
        let align = unsafe { kernels::mll_matmul_avx2_executor_align() };
        let addr = match Layout::from_size_align(size, align) {
            Ok(layout) => {
                // SAFETY: layout hợp lệ theo kiểm trên (size/align từ C);
                // `alloc_zeroed` với layout đó trả con trỏ hoặc null khi hết bộ nhớ.
                // Buffer phải zero: `executor_init` (C) đọc `exec->state`
                // ngay để quyết định có init mutex hay không, với giả định
                // buffer toàn 0 nên state = NONE xác định. Zero hoá ở đây
                // bảo đảm giả định đó, thay vì để rác heap vô tình bằng hằng
                // READY khiến init mutex bị bỏ qua.
                let ptr = unsafe { alloc_zeroed(layout) };
                if ptr.is_null() { 0usize } else { ptr as usize }
            }
            Err(_) => 0usize,
        };
        let _ = AVX2_EXECUTOR_ADDR.set(addr);
        if addr != 0 {
            // Ngân sách luồng tổng của lượt này = số lõi vật lý phân biệt
            // trong affinity hiện tại (chặn trên bởi `MLL_THREADS` qua
            // `set_matmul_thread_limit`): OpenBLAS vẫn SINGLE_THREADED
            // (`blas_init::ALLOW_OPENBLAS_MULTITHREADED=false`) nên toàn bộ
            // ngân sách thuộc đường fast tự viết. Worker BLAS `mll-blas-1`
            // (pha 2 của init) chỉ chạy bên trong op matmul ref
            // (đường cặp của `dispatch_matmul_checked`, dưới chốt OpenBLAS);
            // op chạy từng cái một, nên worker đó không chạy chồng với pool
            // của executor này và ngân sách ở đây không trừ nó. Khi bật
            // OpenBLAS đa luồng (đổi hằng đó thành `true` kèm build OpenBLAS
            // đa luồng thật), phải sửa chỗ này: trừ số luồng OpenBLAS khỏi
            // ngân sách trước khi init executor, kẻo tổng vượt ngân sách.
            // Số lõi trong affinity: xem `affinity_physical_cores` (physical
            // <= 0 cũng về 1 trong `matmul_thread_budget`).
            let threads = matmul_thread_budget(
                affinity_physical_cores(),
                MATMUL_THREAD_LIMIT.load(Ordering::Relaxed),
            );
            // SAFETY: addr trỏ buffer vừa cấp đúng size/align của fa_executor
            // (đã zero hoá nên state = NONE xác định cho executor_init đọc),
            // sống suốt tiến trình; executor_init chỉ ghi vào buffer đó và
            // không tạo luồng tại đây (pool tạo lười ở lần chạy song song đầu).
            unsafe { kernels::mll_matmul_avx2_executor_init(addr as *mut c_void, threads) };
            AVX2_EXECUTOR_THREADS.store(threads, Ordering::Relaxed);
        }
    });
}

/// Số lõi vật lý phân biệt trong affinity hiện tại, hỏi C bằng buffer mask
/// cục bộ (chữ ký nhận buffer do caller cấp). Dùng chung cho executor
/// fast ([`ensure_matmul_avx2_executor_once`]) và pha 2 của init
/// (`blas_init::init_parallel`, cùng hàm C). Gọi lần đầu với
/// kích thước khuyến nghị của C; gặp -1 (buffer không dùng được: kernel từ
/// chối vì ngắn) thì gấp đôi số từ và thử lại, tối đa 8 lần gấp — trần tường
/// minh để vòng không kéo dài vô hạn khi mọi lần gọi đều hỏng vì lý do không
/// liên quan kích thước; hết lượt vẫn -1 thì rơi về physical_cores (toàn
/// máy). Giá trị trả có thể <= 0 khi C báo lỗi: bên gọi tự chốt. Buffer mask
/// chỉ sống trong hàm này: hàm affinity chỉ đọc histogram bit trong lúc gọi,
/// không lưu con trỏ mask.
pub(crate) fn affinity_physical_cores() -> i32 {
    const WORD_BYTES: usize = core::mem::size_of::<u64>();
    // SAFETY: hàm C không tham số, chỉ trả kích thước byte khuyến nghị của
    // buffer mask; không chạm bộ nhớ Rust.
    let asked = unsafe { kernels::mll_matmul_avx2_affinity_mask_bytes() };
    // Dự phòng khi C trả 0: 1024 CPU = 128 byte.
    let asked = if asked == 0 { 128 } else { asked };
    let mut words = asked.div_ceil(WORD_BYTES).max(1);
    let mut cores = -1;
    for _ in 0..=8 {
        let mut mask = vec![0u64; words];
        // SAFETY: Vec<u64> zero-init cho mỗi lần thử; con trỏ + độ dài byte
        // (bội của 8) truyền đúng vùng vừa cấp; affinity_cores() không chạm
        // bộ nhớ Rust ngoài buffer mask và không giữ con trỏ sau khi trả về.
        cores = unsafe {
            kernels::mll_matmul_avx2_affinity_cores(
                mask.as_mut_ptr() as *mut c_void,
                mask.len() * WORD_BYTES,
            )
        };
        if cores != -1 {
            break;
        }
        words = words.saturating_mul(2);
    }
    if cores == -1 {
        // SAFETY: hàm C không tham số, chỉ đọc topology sysfs (dự phòng
        // sysconf); không chạm bộ nhớ Rust.
        unsafe { kernels::mll_matmul_avx2_physical_cores() }
    } else {
        cores
    }
}

/// Chốt OpenBLAS của tiến trình. Mọi lời gọi tới
/// OpenBLAS trong dispatch giữ chốt suốt lời gọi: `mll_matmul` tuần tự và
/// đường cặp (giữ một lần cho cả hai lát) của [`dispatch_matmul_checked`],
/// `mll_matmul_backward` (kernel backward gọi cblas qua đường internal của ref) và
/// `mll_dense_attention_avx2` (gọi `mll_matmul`); pha 2 của init cũng giữ chốt
/// suốt phần ấm. Chỉ `ref/matmul.o` import cblas, nên đó là mọi đường tới
/// OpenBLAS từ dispatch. Nhờ vậy tiến trình không bao giờ có quá hai lời gọi
/// OpenBLAS đồng thời (luồng giữ chốt và `mll-blas-1`), kể cả khi nhiều luồng
/// gọi dispatch như trong test, nên OpenBLAS không ánh xạ vùng đệm 128 MiB thứ
/// ba ngoài ngân sách.
/// - Hỏng: thiếu chốt ở một đường thì có thể có ba lời gọi đồng thời và một vùng
///   ngoài ngân sách; lấy chốt hai lần trên cùng luồng thì deadlock (Mutex không
///   reentrant).
/// - Phòng: chỉ lấy chốt ở hàm lá, ngay quanh lời gọi kernel, không gọi hàm
///   dispatch nào khác khi đang giữ; thứ tự khoá OPENBLAS_GATE → chốt cặp →
///   khe việc của worker (blas_init). Poison bỏ qua (`()` không có bất biến).
/// - Không phục hồi được: không có.
/// - Chi phí: một lần khoá không tranh chấp mỗi lời gọi khi chỉ luồng chính chạy.
static OPENBLAS_GATE: Mutex<()> = Mutex::new(());

/// Lấy `OPENBLAS_GATE` (poison bỏ qua). Giữ guard suốt lời gọi OpenBLAS.
pub(crate) fn lock_openblas_gate() -> MutexGuard<'static, ()> {
    OPENBLAS_GATE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Ngưỡng việc m·n·k để chia một lời gọi matmul ref cho hai luồng. Đo
/// được (i7-6500U, tests/blas_parallel.rs, xen kẽ tuần
/// tự/song song): mỗi lần chạy cặp tốn chừng 0,1 ms cố định (đánh thức
/// `mll-blas-1`), nên 128³ và 300×64×128 (2,1 và 2,5 triệu) chậm đi ×0,95;
/// từ 4,2 triệu trở lên mọi shape đo được nhanh hơn ≥ ×1,26 (512³ ×1,49).
/// 2^22 giữ tính chất "chia không bao giờ chậm hơn" với biên an toàn.
const BLAS_PAR_MIN_WORK: i64 = 1 << 22;
/// Bội bắt buộc của điểm chia hàng: chia ở bội 12 trùng bit với lời gọi
/// nguyên khối (`ref/matmul.h`, mục mll_matmul_rows).
const BLAS_PAR_ROW_ALIGN: i64 = 12;
/// m tối thiểu để chia: hai lát, mỗi lát ít nhất 12 hàng.
const BLAS_PAR_MIN_M: i64 = 2 * BLAS_PAR_ROW_ALIGN;

/// Tổng việc Σ m·n·k tối thiểu của các matmul chạy cặp được trong một lần chạy
/// kế hoạch để driver chạy pha 2 của init. Đo được
/// (i7-6500U): pha 2 tốn chừng 12,8 ms ở bản release (65 ms bản debug;
/// tests/blas_parallel.rs in `init_parallel_ms`), mỗi lời gọi chạy cặp f32 tiết
/// kiệm chừng 1e-11 s trên mỗi đơn vị m·n·k (512³ tiết kiệm 1,7 ms), nên
/// hòa vốn quanh 1,3·10^9; 2^31 (tiết kiệm ước 21 ms) để chắc lời.
pub const BLAS_PAIR_PROGRAM_MIN_WORK: u64 = 1 << 31;

/// Shape (m, k, n) đủ lớn để chạy cặp: `m >= 24`, `n >= 2`, `k >= 1` và
/// `m·n·k >= BLAS_PAR_MIN_WORK`. Một nguồn duy nhất cho điều kiện shape của
/// [`blas_pair_split`] và cho driver (`mll-cli`), nơi quyết có chạy pha 2 của
/// init hay không: chương trình không có matmul nào thỏa thì không cần worker.
pub fn blas_pair_shape_ok(m: i64, k: i64, n: i64) -> bool {
    m >= BLAS_PAR_MIN_M
        && n >= 2
        && k >= 1
        && m.saturating_mul(n).saturating_mul(k) >= BLAS_PAR_MIN_WORK
}

/// Điểm chia hàng: `clamp(((m/2 + 6)/12)·12, 12, m − 12)` rồi hạ xuống bội 12
/// gần nhất `<= m − 12`; kết quả là bội 12 trong `[12, m − 12]`. `None` khi
/// `m < 24` (clamp chỉ gọi khi `m − 12 >= 12`, nên không panic).
fn blas_pair_cut(m: i64) -> Option<i64> {
    if m < BLAS_PAR_MIN_M {
        return None;
    }
    let hi = m - BLAS_PAR_ROW_ALIGN;
    let cut =
        (((m / 2 + 6) / BLAS_PAR_ROW_ALIGN) * BLAS_PAR_ROW_ALIGN).clamp(BLAS_PAR_ROW_ALIGN, hi);
    Some(cut - cut % BLAS_PAR_ROW_ALIGN)
}

/// Ca chạy cặp được: `Some((cut, m))` khi pha 2 đã
/// `Enabled`, ws cần = 0, out, a, b đều 2 chiều cùng dtype f32 hoặc f64, shape
/// khớp, out liền theo hàng (`stride[1] == 1`, `stride[0] >= n`), `m >= 24`,
/// `n >= 2`, `k >= 1` và `m·n·k >= BLAS_PAR_MIN_WORK`. Chỉ đọc descriptor; kernel
/// vẫn tự kiểm đủ, ca lọt qua đây mà kernel từ chối thì dispatch chạy lại
/// nguyên khối.
fn blas_pair_split(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    ws_needed: usize,
) -> Option<(i64, i64)> {
    if ws_needed != 0 || !blas_init::parallel_ready() {
        return None;
    }
    let dtype = out.dtype;
    if out.ndim != 2
        || a.ndim != 2
        || b.ndim != 2
        || a.dtype != dtype
        || b.dtype != dtype
        || (dtype != DType::F32.code() && dtype != DType::F64.code())
    {
        return None;
    }
    let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
    if b.shape[0] != k
        || out.shape[0] != m
        || out.shape[1] != n
        || out.stride[1] != 1
        || out.stride[0] < n
        || !blas_pair_shape_ok(m, k, n)
    {
        return None;
    }
    blas_pair_cut(m).map(|cut| (cut, m))
}

/// Shape (m, k, n) của một matmul backward 2D đủ lớn để chạy hai tích con trên
/// hai luồng: `m, k, n >= 1` và `m·n·k >= BLAS_PAR_MIN_WORK` (mỗi tích con
/// có đúng m·n·k việc, nên một lời gọi có 2·m·n·k). Không có điều kiện m >= 24
/// vì không chia hàng. Một nguồn cho [`matmul_backward_pair_split`] và driver.
pub fn blas_pair_backward_shape_ok(m: i64, k: i64, n: i64) -> bool {
    m >= 1 && k >= 1 && n >= 1 && m.saturating_mul(n).saturating_mul(k) >= BLAS_PAR_MIN_WORK
}

/// Ca backward matmul chạy cặp được: `Some((a_t, b_t))` (bản chuyển vị
/// của a, b dựng đúng như bước 9 của `backward/matmul_backward.c`: chép descriptor,
/// đổi shape/stride của hai chiều) khi pha 2 đã `Enabled`, ws cần = 0, năm
/// tensor đều 2 chiều cùng dtype f32 hoặc f64, shape khớp `a [m,k]`, `b [k,n]`,
/// `grad_out [m,n]`, `grad_a [m,k]`, `grad_b [k,n]` và
/// [`blas_pair_backward_shape_ok`]. Chỉ đọc descriptor; tính hợp lệ đầy đủ
/// (alias, layout, căn lề, tràn) do `mll_matmul_backward_check` quyết trước
/// khi chạy cặp.
fn matmul_backward_pair_split(
    grad_a: &MllTensor,
    grad_b: &MllTensor,
    grad_out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    ws_needed: usize,
) -> Option<(MllTensor, MllTensor)> {
    if ws_needed != 0 || !blas_init::parallel_ready() {
        return None;
    }
    let dtype = a.dtype;
    if (dtype != DType::F32.code() && dtype != DType::F64.code())
        || [grad_a, grad_b, grad_out, a, b]
            .iter()
            .any(|t| t.ndim != 2 || t.dtype != dtype)
    {
        return None;
    }
    let (m, k, n) = (a.shape[0], a.shape[1], b.shape[1]);
    if b.shape[0] != k
        || grad_out.shape[..2] != [m, n]
        || grad_a.shape[..2] != [m, k]
        || grad_b.shape[..2] != [k, n]
        || !blas_pair_backward_shape_ok(m, k, n)
    {
        return None;
    }
    let mut a_t = *a;
    a_t.shape.swap(0, 1);
    a_t.stride.swap(0, 1);
    let mut b_t = *b;
    b_t.shape.swap(0, 1);
    b_t.stride.swap(0, 1);
    Some((a_t, b_t))
}

/// Con trỏ executor đường fast đã cấp (None khi cấp phát thất bại). Chỉ gọi
/// sau [`ensure_matmul_avx2_executor_once`].
fn matmul_avx2_executor() -> Option<*mut c_void> {
    match AVX2_EXECUTOR_ADDR.get().copied() {
        Some(0) | None => None,
        Some(addr) => Some(addr as *mut c_void),
    }
}

/// Cổng BLAS dùng chung: Ok chỉ khi init đã xong thành công. Không tạo
/// executor đường fast ở đây: executor được tạo lười ở chỗ dùng (xem
/// [`ensure_matmul_avx2_executor_once`]).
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
fn check_finite_scalar(value: f64, dtype_code: i32) -> Result<(), DispatchError> {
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

fn check_descriptors_outside(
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
fn debug_check_in_region(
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

/// Kiểm chỉ ở build debug: descriptor đổi hình tại điểm gọi không được chạm ngoài khoảng
/// byte của descriptor gốc (gốc đã được kiểm trong vùng của nó).
#[inline]
fn debug_check_reshaped(original: &MllTensor, reshaped: &MllTensor, what: &str) {
    if !cfg!(debug_assertions) {
        return;
    }
    if let Ok((lo, hi)) = crate::paged_pool::tensor_byte_range(original) {
        debug_check_in_region(reshaped, original.data, 0, hi - lo, format_args!("{what}"));
    }
}

/// Số byte view của `desc` chạm tới, khi nó vượt `slice_bytes`; chạy ở mọi build.
/// Descriptor hỏng cấu trúc (stride âm, dtype lạ, tràn số) trả `None`: cổng
/// `check_descriptors_outside` của dispatcher chối nó trước khi đụng byte nào.
/// `desc_for` cần chối sớm hơn (chuỗi backward ghi grad trước khi gọi kernel) nên tự
/// kiểm `tensor_byte_range` trước khi gọi hàm này.
fn view_overrun(desc: &MllTensor, slice_bytes: u64) -> Option<u64> {
    crate::paged_pool::tensor_byte_range(desc)
        .ok()
        .map(|(lo, hi)| (hi - lo) as u64)
        .filter(|&span| span > slice_bytes)
}

fn workspace_ptr_and_needed(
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

/// Đường gọi matmul qua cổng BLAS + kiểm
/// scalar/workspace. Dispatcher thật gọi theo offset của StepPlan ở tầng
/// trên; hàm này ghim thứ tự cổng ở đây bằng test.
///
/// Đường cặp: sau các kiểm và ws như cũ, nếu pha 2 của init đã
/// `Enabled` và ca thỏa `blas_pair_split`, lời gọi chia thành hai lát hàng
/// `[0, cut)` (luồng gọi) và `[cut, m)` (`mll-blas-1`) qua `mll_matmul_rows`;
/// ngược lại gọi `mll_matmul` như cũ. Một lát trả khác MLL_OK, hoặc không chạy
/// cặp được, thì gọi lại `mll_matmul` nguyên khối tuần tự và trả mã của lời gọi
/// đó, nên kết quả cuối luôn đúng ngữ nghĩa lời gọi nguyên khối. Cả hai đường
/// giữ chốt OpenBLAS suốt lời gọi. Kết quả đường cặp trùng bit với `mll_matmul`
/// nguyên khối (điểm chia bội 12, `ref/matmul.h`).
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
/// - Gọi từ luồng chính (luồng đã chạy init OpenBLAS), không bao giờ từ worker của
///   thread pool. Worker BLAS `mll-blas-1` chỉ chạy bên trong hàm này (đường
///   cặp), dưới chốt OpenBLAS; mọi lời gọi OpenBLAS của dispatch giữ chốt đó, nên tiến
///   trình có tối đa hai lời gọi OpenBLAS đồng thời, khớp hai vùng đệm mà pha 2 đã ánh
///   xạ và ngân sách session đã tính (`blas_init::openblas_regions`).
pub unsafe fn dispatch_matmul_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, a, b], forbidden)?;
    require_blas_ready()?;
    // SAFETY: descriptor đã kiểm cấu trúc ở trên; hàm `*_workspace` chỉ đọc descriptor,
    // không đọc data.
    let needed = unsafe { kernels::mll_matmul_workspace(out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let split = blas_pair_split(out, a, b, needed);
    let status = {
        use crate::ffi::MLL_OK;
        let _gate = lock_openblas_gate();
        // SAFETY: tiền điều kiện của hàm này (# Safety) là tiền điều kiện của
        // matmul_rows_pair cho ca chia được (f32/f64, ws cần 0, cut bội 12 trong
        // (0, m)); chốt OpenBLAS đang giữ suốt lời gọi.
        let pair =
            split.and_then(|(cut, m)| unsafe { blas_init::matmul_rows_pair(out, a, b, cut, m) });
        match pair {
            Some((caller, worker)) if caller == MLL_OK && worker == MLL_OK => MLL_OK,
            // Không chạy cặp, hoặc một lát lỗi: nguyên khối tuần tự, vẫn dưới chốt.
            // SAFETY: như đường cũ: tiền điều kiện của hàm này; ws đã kiểm ở trên.
            _ => unsafe { kernels::mll_matmul(out, a, b, ws_ptr, ws_len) },
        }
    };
    map_status(status)
}

/// Matmul trên GPU, không ngưỡng kích thước và không lùi về CPU. `Ok(false)`: lane gpu chưa bật
/// hoặc ca GPU không nhận (không phải f32 2 chiều, chiều 0, vượt giới hạn thiết bị), chưa ghi
/// gì. Kiểm tham số và mã lỗi như [`dispatch_matmul_checked`]. `max_work` là trần phép nhân-cộng
/// mỗi lần submit (thường [`crate::gpu::DEFAULT_MAX_WORK`]).
/// # Safety
/// Như [`dispatch_matmul_checked`], không cần `ws`.
pub unsafe fn dispatch_matmul_gpu_only(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    forbidden: &[(usize, usize)],
    max_work: u64,
) -> Result<bool, DispatchError> {
    use crate::ffi::{MLL_E_UNSUPPORTED, MLL_OK};
    check_descriptors_outside(&[out, a, b], forbidden)?;
    // SAFETY: tiền điều kiện của hàm này.
    match unsafe { crate::gpu::matmul(out, a, b, max_work) } {
        None | Some((MLL_E_UNSUPPORTED, None)) => Ok(false),
        Some((MLL_OK, _)) => Ok(true),
        Some((_, Some(e))) => Err(DispatchError::Gpu(e)),
        Some((status, None)) => map_status(status).map(|()| true),
    }
}

/// Matmul của lane gpu: f32 2 chiều đủ lớn ([`crate::gpu::offloads`]) chạy trên GPU, còn lại đi
/// [`dispatch_matmul_checked`]. Lane gpu chưa bật thì y hệt [`dispatch_matmul_checked`].
/// # Safety
/// Như [`dispatch_matmul_checked`].
pub unsafe fn dispatch_matmul_gpu_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    let f32_2d = |t: &MllTensor| t.ndim == 2 && t.dtype == DType::F32.code();
    if crate::gpu::device().is_some()
        && f32_2d(out)
        && f32_2d(a)
        && f32_2d(b)
        && crate::gpu::offloads(a.shape[0], b.shape[1], a.shape[1])
        // SAFETY: tiền điều kiện của hàm này.
        && unsafe {
            dispatch_matmul_gpu_only(out, a, b, forbidden, crate::gpu::DEFAULT_MAX_WORK)
        }?
    {
        return Ok(());
    }
    // SAFETY: tiền điều kiện của hàm này.
    unsafe { dispatch_matmul_checked(out, a, b, forbidden, ws, ws_bytes) }
}

/// Matmul đường fast tự viết (AVX2), đối tác của [`dispatch_matmul_checked`]:
/// cùng kiểm descriptor/workspace như mẫu, chỉ thay cặp symbol
/// `*_workspace`/kernel sang đường fast. Không cổng BLAS ở đầu hàm vì đường tự viết
/// không dùng cblas; việc chọn đường theo cpuid ở runtime khởi động không nằm ở đây.
///
/// Kết quả có NaN thì tính lại cả lời gọi bằng [`dispatch_matmul_checked`] (có cổng BLAS), để NaN
/// trùng bit với lane ref: nhiều NaN gặp nhau thì NaN nào còn lại tùy thứ tự cộng, mà thứ tự đó của
/// OpenBLAS đổi theo vị trí ô trong khối nên không chép lại được ở đây. Kernel đã nhận lời gọi nên
/// `out` không giao `a`, `b`, và đầu vào còn nguyên.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
/// - Số luồng đường fast gắn với `executor_init` một lần lúc khởi tạo của ctx
///   dùng ở đây; đổi số luồng giữa chừng qua `executor_set_threads` vi phạm
///   hợp đồng `ws` vì `*_ctx_workspace` tính theo số luồng hiệu dụng của ctx
///   tại thời điểm gọi. Hàm này tự ensure-init ctx ngay trước khi tính need
///   nên caller gọi thẳng (không qua cổng mở session) vẫn đúng hợp đồng;
///   trường hợp cấp phát executor thất bại thì rơi về đường không ctx đơn
///   luồng (`mll_matmul_avx2_workspace`/`mll_matmul_avx2`), không truyền null
///   vào `*_ctx`.
pub unsafe fn dispatch_matmul_fast_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, a, b], forbidden)?;
    ensure_matmul_avx2_executor_once();
    let exec = matmul_avx2_executor();
    // SAFETY (mọi khối unsafe của hàm): descriptor đã qua `check_descriptors_outside`;
    // `exec` (nếu có) là ctx đã init của `matmul_avx2_executor`; `*_workspace` chỉ đọc
    // descriptor; kernel nhận ws đã qua `workspace_ptr_and_needed`; data theo `# Safety`.
    let needed = unsafe { fast_matmul_workspace(exec, out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = match exec {
        Some(exec) => unsafe { kernels::mll_matmul_avx2_ctx(exec, out, a, b, ws_ptr, ws_len) },
        None => unsafe { kernels::mll_matmul_avx2(out, a, b, ws_ptr, ws_len) },
    };
    if status == crate::ffi::MLL_OK
        && unsafe { kernels::mll_matmul_avx2_needs_recheck(out, a, b) } != 0
    {
        return unsafe { dispatch_matmul_checked(out, a, b, forbidden, ws, ws_bytes) };
    }
    map_status(status)
}

/// Workspace của [`dispatch_matmul_fast_checked`]: đủ cho kernel fast, và cho kernel ref khi phải
/// tính lại vì NaN (ref cần 0 byte với f32/f64; với bf16/f16 cần chỗ cho a, b, out ở f32).
/// # Safety
/// `exec` (nếu có) là ctx đã init của [`matmul_avx2_executor`]. Chỉ đọc descriptor, không đọc data.
unsafe fn fast_matmul_workspace(
    exec: Option<*mut c_void>,
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
) -> usize {
    // SAFETY: điều kiện của hàm này.
    unsafe {
        let fast = match exec {
            Some(exec) => kernels::mll_matmul_avx2_ctx_workspace(exec, out, a, b),
            None => kernels::mll_matmul_avx2_workspace(out, a, b),
        };
        fast.max(kernels::mll_matmul_workspace(out, a, b))
    }
}

/// Đích autocast đang hoạt động cho một lời gọi matmul, hay `None` khi
/// đường cũ phải giữ nguyên từng byte.
///
/// `plan.autocast_dtype` là dtype đích thật (bf16/f16 cùng elem 2 nên
/// không suy được từ `CopyInsertion`/kích thước tensor tổng hợp). Một
/// call chỉ coi là có autocast cast khi tồn tại bản copy `BeforeMatmul`
/// trỏ vào đúng toán hạng hiệu dụng của call (`call.a`/`call.b`, kể cả
/// bản dedup dùng chung có `call_id` của call đầu tiên) mà kích thước
/// thô của tensor đích copy nhỏ hơn nguồn — dấu hiệu copy đổi cỡ phần
/// tử do autocast, phân biệt với copy layout thuần (kích thước bằng
/// nhau). Đích không phải nửa cũng trả `None` như cổng validation ở
/// planner.
fn autocast_dest_for_call(
    plan: &mll_core::plan::StepPlan,
    call: &mll_core::plan::EffectiveMatmul,
    planned_by_name: &NameMap<'_, &mll_core::plan::PlannedTensor>,
) -> Option<DType> {
    let dest = plan
        .autocast_dtype
        .filter(|d| matches!(d, DType::BF16 | DType::F16))?;
    let cast_active = plan.copies.iter().any(|copy| {
        copy.timing == mll_core::plan::CopyTiming::BeforeMatmul
            && (copy.dest == call.a || copy.dest == call.b)
            && match (
                planned_by_name.get(copy.source.as_str()),
                planned_by_name.get(copy.dest.as_str()),
            ) {
                (Some(src), Some(dst)) => dst.raw_size_bytes < src.raw_size_bytes,
                _ => false,
            }
    });
    cast_active.then_some(dest)
}

/// Chạy một matmul, xử lý out tạm khi autocast đã cast toán hạng vào về
/// nửa mà binding out vẫn là dtype gốc (khác đích).
///
/// Kernel matmul đòi out/a/b cùng dtype (`matmul.h`), nên khi
/// `autocast_dest` có giá trị và khác dtype của `out`: cấp vùng tạm cho
/// out ở dtype đích ngay đầu workspace đã cấp (kích thước
/// `numel * elem đích` làm tròn lên bội `MLL_WS_ALIGN`; thiếu/không có
/// workspace là [`DispatchError::WorkspaceTooSmall`] như các temp khác),
/// chạy matmul vào vùng tạm với workspace kernel đặt SAU vùng tạm (hai
/// khoảng rời nhau để kiểm alias ws của kernel vẫn sạch), rồi cast
/// ngược vùng tạm về `out` bằng [`dispatch_cast_checked`]. Mọi đường
/// còn lại (không đích, out đã là đích, out rỗng) đi thẳng như cũ với
/// đúng workspace của caller.
///
/// # Safety
/// - Cùng điều kiện như [`dispatch_matmul_checked`]/
///   [`dispatch_matmul_fast_checked`]; thêm: khoảng
///   `[ws, ws + temp_bytes)` phải nằm trong vùng workspace hợp lệ suốt
///   lời gọi (hiển nhiên khi `ws_bytes` đủ theo kiểm ở hàm này) và
///   không giao khoảng byte của `a`/`b`/`out` (cùng hợp đồng ws).
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_matmul_autocast_out_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    route: mll_core::plan::types::MatmulRoute,
    copy_path: KernelPath,
    autocast_dest: Option<DType>,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    // Đường thẳng: đi qua đúng hai wrapper cũ với đúng workspace của
    // caller.
    // SAFETY (hai khối trong `direct`): tiền điều kiện của wrapper matmul là tiền điều kiện
    // của hàm này; `direct` chỉ được gọi trong hàm.
    let direct = |ws: *mut c_void, ws_bytes: usize, out: &MllTensor| match route {
        // Route Blas là route của lane ref và lane gpu; lane gpu tự quyết từng lời gọi.
        mll_core::plan::types::MatmulRoute::Blas => unsafe {
            dispatch_matmul_gpu_checked(out, a, b, forbidden, ws, ws_bytes)
        },
        mll_core::plan::types::MatmulRoute::Own
        | mll_core::plan::types::MatmulRoute::OwnBatched => unsafe {
            dispatch_matmul_fast_checked(out, a, b, forbidden, ws, ws_bytes)
        },
    };
    let Some(dest) = autocast_dest.filter(|d| matches!(d, DType::BF16 | DType::F16)) else {
        return direct(ws, ws_bytes, out);
    };
    if out.dtype == dest.code() {
        return direct(ws, ws_bytes, out);
    }
    let invalid = |detail: String| DispatchError::DescriptorInsideArena { detail };
    if out.ndim < 0 || out.ndim as usize > crate::ffi::MLL_MAX_DIMS {
        return Err(invalid(format!(
            "autocast matmul out has invalid ndim {}",
            out.ndim
        )));
    }
    let mut numel: usize = 1;
    for &dim in &out.shape[..out.ndim as usize] {
        if dim < 0 {
            return Err(invalid(format!(
                "autocast matmul out has negative dim {dim}"
            )));
        }
        numel = numel
            .checked_mul(dim as usize)
            .ok_or_else(|| invalid("autocast matmul out numel overflow".to_string()))?;
    }
    if numel == 0 {
        return direct(ws, ws_bytes, out);
    }
    let temp_raw = numel
        .checked_mul(dest.size_bytes())
        .ok_or_else(|| invalid("autocast matmul temp size overflow".to_string()))?;
    let temp_bytes = temp_raw
        .checked_add(crate::ffi::MLL_WS_ALIGN - 1)
        .map(|v| v & !(crate::ffi::MLL_WS_ALIGN - 1))
        .ok_or_else(|| invalid("autocast matmul temp size overflow".to_string()))?;
    if ws.is_null() || temp_bytes > ws_bytes {
        return Err(DispatchError::WorkspaceTooSmall {
            needed: temp_bytes,
            provided: ws_bytes,
        });
    }
    // SAFETY: đã kiểm `temp_bytes <= ws_bytes` và `ws` không null; vùng
    // tạm nằm trọn trong workspace caller cấp suốt lời gọi này.
    let temp_ptr = ws.cast::<u8>() as *mut c_void;
    // SAFETY: `ws + temp_bytes` vẫn trong cùng vùng workspace đã kiểm.
    let kernel_ws = unsafe { (ws.cast::<u8>()).add(temp_bytes) } as *mut c_void;
    let mut temp = *out;
    temp.data = temp_ptr;
    temp.dtype = dest.code();
    // `temp_bytes` tính theo numel còn temp giữ stride của `out`: view vượt vùng này sẽ
    // ghi đè workspace kernel hoặc quá `ws`, nên chối trước khi gọi kernel.
    if let Some(span) = view_overrun(&temp, temp_bytes as u64) {
        return Err(invalid(format!(
            "autocast matmul temp: view spans {span} bytes, temp region holds {temp_bytes}"
        )));
    }
    // Chỉ debug: temp nằm trọn trong `[ws, ws + temp_bytes)`.
    let what = format_args!("autocast matmul temp");
    debug_check_in_region(&temp, ws, 0, temp_bytes, what);
    // SAFETY: điều kiện ở tài liệu hàm; descriptor tạm do hàm này dựng
    // trên stack nên nằm ngoài arena/pool, workspace kernel nằm sau
    // vùng tạm nên không giao khoảng byte của temp/a/b.
    direct(kernel_ws, ws_bytes - temp_bytes, &temp)?;
    // SAFETY: cùng điều kiện như trên; cast ngược dùng đúng khoảng
    // workspace kernel ở sau vùng tạm (rời với nguồn temp).
    unsafe {
        dispatch_cast_checked(
            out,
            &temp,
            copy_path,
            forbidden,
            kernel_ws,
            ws_bytes - temp_bytes,
        )
    }
}

/// Kiểm scalar theo dtype của chính tensor đích (scale: out; axpy: y; attention: out).
pub fn check_scalar_for_tensor(alpha: f64, target: &MllTensor) -> Result<(), DispatchError> {
    check_float_scalar(alpha, target.dtype)
}

/// Softmax theo chiều cuối, chọn đường ref/fast qua `path`.
///
/// Đây là TÁI SỬ DỤNG lớp unsafe biên 2-dòng đã có: việc chọn
/// đường bằng safe code, `unsafe` chỉ quanh đúng lời gọi `*_workspace`/kernel
/// như mẫu `dispatch_matmul_checked`, không thêm unsafe mới về bản chất.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
pub unsafe fn dispatch_softmax_checked(
    out: &MllTensor,
    x: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_softmax,
        KernelPath::Fast => kernels::mll_softmax_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_softmax_workspace(out, x) },
        KernelPath::Fast => unsafe { kernels::mll_softmax_avx2_workspace(out, x) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Dense attention có causal mask, chọn đường ref/fast qua `path`.
///
/// Đây là TÁI SỬ DỤNG lớp unsafe biên 2-dòng đã có: việc chọn
/// đường bằng safe code, `unsafe` chỉ quanh đúng lời gọi `*_workspace`/kernel
/// như mẫu `dispatch_matmul_checked`, không thêm unsafe mới về bản chất.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
/// - Phải chạy trên đúng luồng đã chạy init OpenBLAS (luồng chính), không bao giờ trên
///   worker của thread pool: số đo bộ nhớ của OpenBLAS chỉ đúng cho lời gọi tuần tự này.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_dense_attention_checked(
    out: &MllTensor,
    q: &MllTensor,
    k: &MllTensor,
    v: &MllTensor,
    scale: f64,
    is_causal: i32,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, q, k, v], forbidden)?;
    check_float_scalar(scale, out.dtype)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        f64,
        i32,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_dense_attention,
        KernelPath::Fast => kernels::mll_dense_attention_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_dense_attention_workspace(out, q, k, v) },
        KernelPath::Fast => unsafe { kernels::mll_dense_attention_avx2_workspace(out, q, k, v) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = {
        // `mll_dense_attention_avx2` gọi `mll_matmul` (OpenBLAS): giữ chốt OpenBLAS suốt
        // lời gọi. Đường ref không gọi OpenBLAS nên không lấy chốt.
        let _gate = matches!(path, KernelPath::Fast).then(lock_openblas_gate);
        unsafe { kernel(out, q, k, v, scale, is_causal, ws_ptr, ws_len) }
    };
    map_status(status)
}

/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
pub unsafe fn dispatch_scale_checked(
    out: &MllTensor,
    x: &MllTensor,
    alpha: f64,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x], forbidden)?;
    check_float_scalar(alpha, out.dtype)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        f64,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_scale,
        KernelPath::Fast => kernels::mll_scale_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_scale_workspace(out, x, alpha) },
        KernelPath::Fast => unsafe { kernels::mll_scale_avx2_workspace(out, x, alpha) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, alpha, ws_ptr, ws_len) };
    map_status(status)
}

/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
pub unsafe fn dispatch_axpy_checked(
    y: &MllTensor,
    x: &MllTensor,
    alpha: f64,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[y, x], forbidden)?;
    check_float_scalar(alpha, y.dtype)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        f64,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_axpy,
        KernelPath::Fast => kernels::mll_axpy_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_axpy_workspace(y, x, alpha) },
        KernelPath::Fast => unsafe { kernels::mll_axpy_avx2_workspace(y, x, alpha) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(y, x, alpha, ws_ptr, ws_len) };
    map_status(status)
}

/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_paged_attention_checked(
    pool: &PoolMemory,
    out: &MllTensor,
    q: &MllTensor,
    kv_cache: &MllTensor,
    block_table: &MllTensor,
    tok_seq: &MllTensor,
    ctx_len: &MllTensor,
    scale: f64,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(
        &[out, q, kv_cache, block_table, tok_seq, ctx_len],
        forbidden,
    )?;
    check_float_scalar(scale, out.dtype)?;
    // SAFETY (mọi khối unsafe của hàm): descriptor đã qua `check_descriptors_outside`;
    // `*_workspace` chỉ đọc descriptor; kernel chỉ chạy sau `PoolMemory::check_call` (trong
    // `dispatch_paged_with_pool`) với `ws_ptr`/`ws_len` đã kiểm; bộ nhớ theo `# Safety`.
    let needed_ws = unsafe {
        kernels::mll_paged_attention_workspace(out, q, kv_cache, block_table, tok_seq, ctx_len)
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed_ws, ws, ws_bytes)?;
    let operands = [
        Operand {
            role: Role::Out,
            desc: out,
        },
        Operand {
            role: Role::In,
            desc: q,
        },
        Operand {
            role: Role::In,
            desc: kv_cache,
        },
        Operand {
            role: Role::In,
            desc: block_table,
        },
        Operand {
            role: Role::In,
            desc: tok_seq,
        },
        Operand {
            role: Role::In,
            desc: ctx_len,
        },
    ];
    let kernel = match path {
        KernelPath::Ref => kernels::mll_paged_attention,
        KernelPath::Fast => kernels::mll_paged_attention_avx2,
    };
    dispatch_paged_with_pool(pool, &operands, ws_ptr, ws_len, || unsafe {
        kernel(
            out,
            q,
            kv_cache,
            block_table,
            tok_seq,
            ctx_len,
            scale,
            ws_ptr,
            ws_len,
        )
    })
}

/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_paged_kv_write_checked(
    pool: &PoolMemory,
    kv_cache: &MllTensor,
    k_new: &MllTensor,
    v_new: &MllTensor,
    block_table: &MllTensor,
    tok_seq: &MllTensor,
    tok_pos: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(
        &[kv_cache, k_new, v_new, block_table, tok_seq, tok_pos],
        forbidden,
    )?;
    // SAFETY (mọi khối unsafe của hàm): descriptor đã qua `check_descriptors_outside`;
    // `*_workspace` chỉ đọc descriptor; kernel chỉ chạy sau `PoolMemory::check_call` (trong
    // `dispatch_paged_with_pool`) với `ws_ptr`/`ws_len` đã kiểm; bộ nhớ theo `# Safety`.
    let needed_ws = unsafe {
        kernels::mll_paged_kv_write_workspace(kv_cache, k_new, v_new, block_table, tok_seq, tok_pos)
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed_ws, ws, ws_bytes)?;
    let operands = [
        Operand {
            role: Role::InOut,
            desc: kv_cache,
        },
        Operand {
            role: Role::In,
            desc: k_new,
        },
        Operand {
            role: Role::In,
            desc: v_new,
        },
        Operand {
            role: Role::In,
            desc: block_table,
        },
        Operand {
            role: Role::In,
            desc: tok_seq,
        },
        Operand {
            role: Role::In,
            desc: tok_pos,
        },
    ];
    dispatch_paged_with_pool(pool, &operands, ws_ptr, ws_len, || unsafe {
        kernels::mll_paged_kv_write(
            kv_cache,
            k_new,
            v_new,
            block_table,
            tok_seq,
            tok_pos,
            ws_ptr,
            ws_len,
        )
    })
}

/// Silu theo từng phần tử, chọn đường ref/fast qua `path`.
///
/// Mẫu y hệt `dispatch_softmax_checked`/`dispatch_scale_checked`:
/// kiểm descriptor ngoài arena trước, rồi chọn cặp symbol kernel/workspace
/// theo `path`, kiểm workspace, gọi kernel, ánh xạ trạng thái. Không có
/// tham số vô hướng nên không qua cổng scalar.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_silu_checked(
    out: &MllTensor,
    x: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_silu,
        KernelPath::Fast => kernels::mll_silu_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_silu_workspace(out, x) },
        KernelPath::Fast => unsafe { kernels::mll_silu_avx2_workspace(out, x) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Relu theo từng phần tử: một kernel `mll_relu` cho cả hai lane.
/// # Safety
/// Điều kiện như [`dispatch_silu_checked`].
pub unsafe fn dispatch_relu_checked(
    out: &MllTensor,
    x: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): như [`dispatch_silu_checked`].
    let needed = unsafe { kernels::mll_relu_workspace(out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernels::mll_relu(out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Gelu theo từng phần tử, chọn đường ref/fast qua `path`.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_gelu_checked(
    out: &MllTensor,
    x: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_gelu,
        KernelPath::Fast => kernels::mll_gelu_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_gelu_workspace(out, x) },
        KernelPath::Fast => unsafe { kernels::mll_gelu_avx2_workspace(out, x) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// `add` hai đầu vào, chọn đường ref/fast qua `path` (lane binary).
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_add_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, a, b], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_add,
        KernelPath::Fast => kernels::mll_add_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_add_workspace(out, a, b) },
        KernelPath::Fast => unsafe { kernels::mll_add_avx2_workspace(out, a, b) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// `sub` hai đầu vào, chọn đường ref/fast qua `path` (lane binary).
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_sub_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, a, b], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_sub,
        KernelPath::Fast => kernels::mll_sub_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_sub_workspace(out, a, b) },
        KernelPath::Fast => unsafe { kernels::mll_sub_avx2_workspace(out, a, b) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// `mul` hai đầu vào, chọn đường ref/fast qua `path` (lane binary).
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_mul_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, a, b], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_mul,
        KernelPath::Fast => kernels::mll_mul_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_mul_workspace(out, a, b) },
        KernelPath::Fast => unsafe { kernels::mll_mul_avx2_workspace(out, a, b) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// `div` hai đầu vào, chọn đường ref/fast qua `path` (lane binary).
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_div_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, a, b], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_div,
        KernelPath::Fast => kernels::mll_div_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_div_workspace(out, a, b) },
        KernelPath::Fast => unsafe { kernels::mll_div_avx2_workspace(out, a, b) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// Ngưỡng số phần tử áp dụng song song cho [`dispatch_binary_parallel`]:
/// dưới ngưỡng này chi phí gửi việc qua pool
/// (kênh `mpsc`, đồng bộ chờ, dựng descriptor con trên worker) lớn hơn
/// lợi ích của kernel elementwise vốn chỉ tốn vài chu kỳ/phần tử, nên
/// đường song song tự rơi về tuần tự qua wrapper thường.
/// `1 << 16` phần tử f32 là 256 KiB dữ liệu cho mỗi toán hạng — đủ lớn
/// để một khoảng trên mỗi worker đáng với chi phí thread wake-up, đủ
/// nhỏ để các tensor cỡ vừa vẫn được chia việc.
pub const BINARY_PARALLEL_MIN_NUMEL: usize = 1 << 16;

/// Gọi đúng wrapper tuần tự hiện hành theo `op` (dùng lại cả cho đường
/// fallback và cho từng khoảng trên worker; không gọi kernel trần).
/// # Safety: cùng điều kiện an toàn của bốn `dispatch_*_checked` binary.
#[allow(clippy::too_many_arguments)]
unsafe fn dispatch_binary_sequential(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    op: BinaryOpKind,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    // SAFETY: truyền tiếp nguyên vẹn điều kiện an toàn của caller cho từng
    // wrapper tương ứng; hàm này chỉ rẽ nhánh theo `op`.
    unsafe {
        match op {
            BinaryOpKind::Add => dispatch_add_checked(out, a, b, path, forbidden, ws, ws_bytes),
            BinaryOpKind::Sub => dispatch_sub_checked(out, a, b, path, forbidden, ws, ws_bytes),
            BinaryOpKind::Mul => dispatch_mul_checked(out, a, b, path, forbidden, ws, ws_bytes),
            BinaryOpKind::Div => dispatch_div_checked(out, a, b, path, forbidden, ws, ws_bytes),
        }
    }
}

/// Workspace cần cho một op binary theo `path`, hỏi đúng một lần ở đầu
/// [`dispatch_binary_parallel`] trên luồng chính (theo `binary.h` luôn
/// là 0 cho cả ref lẫn fast, nhưng không tự giả định: giá trị thật của
/// hàm `*_workspace` được kiểm bằng [`workspace_ptr_and_needed`]).
/// # Safety: cùng điều kiện an toàn của các `dispatch_*_checked` binary.
#[allow(clippy::too_many_arguments)]
unsafe fn binary_workspace_needed(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    op: BinaryOpKind,
    path: KernelPath,
) -> usize {
    // SAFETY: truyền tiếp điều kiện an toàn của caller; các hàm
    // `*_workspace` binary không đọc trường nào của descriptor theo
    // hợp đồng (`binary.h`: "luôn trả 0, không đọc trường nào").
    unsafe {
        match (op, path) {
            (BinaryOpKind::Add, KernelPath::Ref) => kernels::mll_add_workspace(out, a, b),
            (BinaryOpKind::Add, KernelPath::Fast) => kernels::mll_add_avx2_workspace(out, a, b),
            (BinaryOpKind::Sub, KernelPath::Ref) => kernels::mll_sub_workspace(out, a, b),
            (BinaryOpKind::Sub, KernelPath::Fast) => kernels::mll_sub_avx2_workspace(out, a, b),
            (BinaryOpKind::Mul, KernelPath::Ref) => kernels::mll_mul_workspace(out, a, b),
            (BinaryOpKind::Mul, KernelPath::Fast) => kernels::mll_mul_avx2_workspace(out, a, b),
            (BinaryOpKind::Div, KernelPath::Ref) => kernels::mll_div_workspace(out, a, b),
            (BinaryOpKind::Div, KernelPath::Fast) => kernels::mll_div_avx2_workspace(out, a, b),
        }
    }
}

/// Tổ hợp (`op`, dtype) thuộc phạm vi kernel binary hỗ trợ (binary.h):
/// f64/f32/bf16/f16 cho cả bốn op; i64/i32/i8 cho add/sub/mul (div
/// nguyên trả MLL_E_UNSUPPORTED); bool chỉ add (OR) và mul (AND).
fn binary_op_dtype_supported(op: BinaryOpKind, dtype: DType) -> bool {
    match dtype {
        DType::F64 | DType::F32 | DType::BF16 | DType::F16 => true,
        DType::I64 | DType::I32 | DType::I8 => op != BinaryOpKind::Div,
        DType::Bool => matches!(op, BinaryOpKind::Add | BinaryOpKind::Mul),
    }
}

/// `true` khi tensor là layout liền hàng-chính (row-major) có stride
/// cuối bằng 1: `stride[d] == prod(shape[d+1..])` với mọi `d`, kể cả
/// chiều kích thước 1 (định nghĩa chặt hơn hợp đồng kernel — tensor
/// lọt điều kiện này chắc chắn lát phẳng được; tensor không lọt cứ rơi
/// về tuần tự, không phải lỗi). `ndim` phải đã kiểm `1..=8` và shape
/// dương bởi caller.
pub(crate) fn binary_flat_contiguous(t: &MllTensor, ndim: usize) -> bool {
    let mut expected: i64 = 1;
    for d in (0..ndim).rev() {
        if t.stride[d] != expected {
            return false;
        }
        let Some(next) = expected.checked_mul(t.shape[d]) else {
            return false;
        };
        expected = next;
    }
    true
}

fn binary_ranges_overlap(x: (usize, usize), y: (usize, usize)) -> bool {
    x.0 < y.1 && y.0 < x.1
}

/// Điều kiện áp dụng song song (xem doc [`dispatch_binary_parallel`]);
/// đạt đủ thì trả `Some(numel)`, thiếu bất kỳ điều kiện nào thì `None`
/// và caller rơi về tuần tự. Hàm thuần trên luồng chính: chỉ đọc các
/// trường số của descriptor và khoảng byte đã kiểm cấu trúc.
fn binary_parallel_numel(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    op: BinaryOpKind,
    thread_count: usize,
) -> Option<usize> {
    if thread_count <= 1 {
        return None;
    }
    if out.ndim != a.ndim || out.ndim != b.ndim {
        return None;
    }
    let ndim = usize::try_from(out.ndim).ok()?;
    if ndim == 0 || ndim > crate::ffi::MLL_MAX_DIMS {
        return None;
    }
    if out.dtype != a.dtype || out.dtype != b.dtype {
        return None;
    }
    let dtype = DType::from_code(out.dtype)?;
    if !binary_op_dtype_supported(op, dtype) {
        return None;
    }
    // Con trỏ null mà lát theo offset sẽ thành UB trong Rust trước khi
    // kernel kịp kiểm NULL — để kernel tuần tự báo lỗi thay thế.
    if out.data.is_null() || a.data.is_null() || b.data.is_null() {
        return None;
    }
    let elem = dtype.size_bytes();
    if elem == 0
        || !out.data.addr().is_multiple_of(elem)
        || !a.data.addr().is_multiple_of(elem)
        || !b.data.addr().is_multiple_of(elem)
    {
        return None;
    }
    let mut numel: usize = 1;
    for d in 0..ndim {
        if a.shape[d] != out.shape[d] || b.shape[d] != out.shape[d] || out.shape[d] <= 0 {
            return None;
        }
        numel = numel.checked_mul(usize::try_from(out.shape[d]).ok()?)?;
    }
    // Độ dài khoảng phải biểu diễn được trong `shape[0]: i64` của
    // descriptor con 1-D.
    if numel > i64::MAX as usize || numel < BINARY_PARALLEL_MIN_NUMEL {
        return None;
    }
    if !binary_flat_contiguous(out, ndim)
        || !binary_flat_contiguous(a, ndim)
        || !binary_flat_contiguous(b, ndim)
    {
        return None;
    }
    // Alias out↔a/b ở mức toàn tensor: lát theo khoảng sẽ tạo các cặp
    // khoảng chồng nhau giữa các worker khác nhau (kernel từng khoảng
    // không thấy được chồng chéo xuyên khoảng) — rơi về tuần tự để
    // kernel báo MLL_E_ALIAS một lần, không ghi byte nào. a↔b chồng
    // nhau là đọc-đọc, hợp lệ và giữ nguyên song song.
    let out_range = crate::paged_pool::tensor_byte_range(out).ok()?;
    let a_range = crate::paged_pool::tensor_byte_range(a).ok()?;
    let b_range = crate::paged_pool::tensor_byte_range(b).ok()?;
    if binary_ranges_overlap(out_range, a_range) || binary_ranges_overlap(out_range, b_range) {
        return None;
    }
    Some(numel)
}

/// Binary elementwise song song qua `pool`, đối tác song song của bốn
/// wrapper `dispatch_add/sub/mul/div_checked`.
/// Tham số theo đúng conventions của các wrapper đó, cộng `pool` đứng
/// đầu; `op` dùng enum có sẵn [`BinaryOpKind`] của `mll_core::plan`.
///
/// Hành vi: kiểm descriptor ngoài arena/pool và workspace đúng một lần
/// ở đầu hàm này trên luồng chính, như wrapper thường. Sau đó, CHỈ khi
/// đủ mọi điều kiện — cả ba tensor cùng `ndim`/shape/dtype, dtype thuộc
/// tập `(op, dtype)` kernel binary hỗ trợ (`binary.h`), cả ba liền
/// phẳng unit-stride, `out` không giao khoảng byte với `a`/`b`, số
/// phần tử `>=` [`BINARY_PARALLEL_MIN_NUMEL`], workspace cần bằng 0
/// (đúng hợp đồng binary hiện hành — workspace dùng chung không bao
/// giờ được chia cho nhiều worker), và `pool.thread_count() > 1` —
/// việc được lát phẳng theo chỉ số phần tử thành
/// `pool.thread_count()` khoảng liên tiếp, gửi cả lô bằng MỘT lời gọi
/// `pool.execute_batch` (không tạo luồng hệ điều hành
/// nào, thay cho `thread::scope` + một luồng gửi mỗi khoảng). Mỗi khoảng
/// chạy trên một worker, gọi đúng wrapper tuần tự
/// (`dispatch_add_checked`...) trên descriptor con 1-D
/// (`ndim=1, shape=[len], stride=[1]`, cùng dtype, data dịch theo
/// `start * size_bytes(dtype)`) dựng trên stack của closure chạy trên
/// worker từ bản chụp số của descriptor gốc; lát phẳng 1-D như vậy là
/// hợp lệ theo hợp đồng kernel (broadcast/out-shape khớp khi cả ba
/// cùng `[len]`).
///
/// Thiếu bất kỳ điều kiện nào thì hàm chạy tuần tự qua wrapper thường
/// (không phải lỗi) với đúng descriptor/`ws` của caller, nên mọi lỗi
/// hình dạng/dtype/alias/layout đều là lỗi kernel của wrapper thường,
/// cùng thứ tự kiểm và mã.
///
/// Lỗi: descriptor hỏng/forbidden/workspace được phát hiện một lần ở
/// đầu hàm (không khoảng nào chạy). Nếu một khoảng trả lỗi, mọi khoảng
/// vẫn chạy hết rồi hàm trả lỗi của khoảng nhỏ nhất trong số các
/// khoảng lỗi (thứ tự khoảng tăng dần ưu tiên — xác định, không phụ
/// thuộc lịch chạy); nếu có khoảng panic, `execute_batch` trao lại
/// (`resume_unwind`) panic của khoảng có chỉ số nhỏ nhất sau khi mọi
/// khoảng hoàn tất, và panic thắng mọi lỗi. Lưu ý ngoại lệ so với tuần
/// tự: ở đường lỗi theo khoảng này, các khoảng thành công khác vẫn có
/// thể đã ghi phần của chúng (kernel tuần tự không ghi byte nào khi
/// lỗi); các ca lỗi
/// chính (cấu trúc/forbidden/workspace/alias toàn tensor) đều bị chặn
/// trước khi chia việc như trên.
///
/// Kernel binary không dùng OpenBLAS (chỉ matmul qua cblas; xem
/// `csrc/ref/binary.h` — không include cblas, workspace luôn 0), nên
/// việc chạy trên worker của pool không vi phạm ràng buộc của
/// `crate::thread_pool` (worker không bao giờ chạm OpenBLAS hay
/// `crate::blas_init`); hàm này cũng không gọi cổng BLAS.
///
/// # Safety
/// - Như bốn wrapper `dispatch_*_checked` binary, cộng thêm: các khoảng
///   byte `[lo, hi)` của ba tensor phải ổn định suốt lời gọi khi nhiều
///   worker đọc/ghi đồng thời các phần disjoint của chúng (tiền điều kiện
///   ổn định mở rộng cho song song nội bộ của lời gọi này); `pool` phải sống suốt
///   lời gọi và không được gọi hàm này từ chính worker của `pool`
///   (`ThreadPool::execute_batch` tự chặn nested submission bằng panic,
///   trước khi gửi khoảng nào).
/// - Hàm dựa vào bất biến an toàn của `ThreadPool::execute_batch`: nó
///   không trả về hay unwind trước khi mọi khoảng đã chạy xong, nên không
///   worker nào còn dùng con trỏ vào buffer của caller sau khi hàm này
///   trả về hay unwind.
/// - `ws`/`ws_bytes` chỉ được dùng ở kiểm đầu hàm và ở đường fallback
///   tuần tự; ở đường song song workspace cần phải bằng 0 nên các
///   khoảng gọi wrapper với `(null, 0)` và tự kiểm lại theo khoảng.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_binary_parallel(
    pool: &crate::thread_pool::ThreadPool,
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    op: BinaryOpKind,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, a, b], forbidden)?;
    // SAFETY: descriptor đã kiểm ở trên; `*_workspace` binary không đọc trường nào.
    let needed = unsafe { binary_workspace_needed(out, a, b, op, path) };
    let _ = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let numel = match binary_parallel_numel(out, a, b, op, pool.thread_count()) {
        Some(n) if needed == 0 => n,
        _ => {
            // SAFETY: truyền tiếp điều kiện an toàn của caller cho
            // wrapper tuần tự (fallback không phải lỗi).
            return unsafe {
                dispatch_binary_sequential(out, a, b, op, path, forbidden, ws, ws_bytes)
            };
        }
    };
    let elem = DType::from_code(out.dtype)
        .expect("eligible dtype đã qua from_code ở binary_parallel_numel")
        .size_bytes();
    let threads = pool.thread_count();
    let chunk_size = numel.div_ceil(threads).max(1);
    let n_chunks = numel.div_ceil(chunk_size);
    // Bản chụp của descriptor gốc + forbidden: các closure gửi vào pool
    // phải `'static` + `Send`. `*mut u8` không phải `Send`, nên bọc con
    // trỏ thô trong `SendPtr` (giữ nguyên provenance) thay vì
    // chụp địa chỉ dạng `usize` rồi dựng lại con trỏ; không giữ tham
    // chiếu gốc nào; descriptor con được dựng lại trên stack của worker.
    #[derive(Clone, Copy)]
    struct SendPtr(*mut u8);
    // SAFETY: SendPtr chỉ chuyển con trỏ data của tensor gốc sang worker.
    // Buffer sống suốt lời gọi (điều kiện Safety của hàm này), và
    // `ThreadPool::execute_batch` không trả về hay unwind trước khi mọi
    // khoảng đã chạy xong (bất biến an toàn ghi ở doc của nó), nên không
    // worker nào còn dùng con trỏ khi hàm này trả về. Mỗi worker chỉ ghi
    // lát out rời nhau của riêng nó, còn a/b chỉ đọc (out không giao a/b
    // đã kiểm ở binary_parallel_numel), nên chia sẻ/gửi con trỏ giữa luồng
    // không tạo data race.
    unsafe impl Send for SendPtr {}
    // SAFETY: như trên — chỉ đọc con trỏ (Copy), mọi truy cập bộ nhớ qua
    // nó tuân theo phân lát rời nhau đã mô tả.
    unsafe impl Sync for SendPtr {}
    #[derive(Clone, Copy)]
    struct TensorSnapshot {
        data: SendPtr,
        dtype: i32,
    }
    let snap = |t: &MllTensor| TensorSnapshot {
        data: SendPtr(t.data.cast::<u8>()),
        dtype: t.dtype,
    };
    let (out0, a0, b0) = (snap(out), snap(a), snap(b));
    // `forbidden` chép đúng một lần vào `Arc` chia sẻ cho mọi khoảng (một
    // cấp phát mỗi lời gọi, thay cho clone `Vec` theo từng khoảng).
    let forbidden_shared: std::sync::Arc<[(usize, usize)]> = std::sync::Arc::from(forbidden);
    // Phân khúc theo `chunk_size`, `n_chunks` ở trên để kết quả trùng bit;
    // job thứ `index` là khoảng `index`.
    let jobs: Vec<_> = (0..n_chunks)
        .map(|index| {
            let start = index * chunk_size;
            let len = chunk_size.min(numel - start);
            let (o, x, y) = (out0, a0, b0);
            let forb = std::sync::Arc::clone(&forbidden_shared);
            move || {
                // Chỉ debug: `[start, start+len)` nằm trong numel của ba tensor gốc liền
                // phẳng, nên descriptor con không ra ngoài khoảng byte của tensor gốc.
                debug_assert!(start.checked_add(len).is_some_and(|end| end <= numel));
                // Descriptor con 1-D trên stack của worker: copy các trường
                // số từ bản chụp gốc, dịch data theo `start * elem`, shape
                // [len], stride [1].
                let make_chunk = |src: &TensorSnapshot| -> MllTensor {
                    let byte_off = start
                        .checked_mul(elem)
                        .expect("offset khoảng nằm trong khoảng byte đã kiểm");
                    // SAFETY: `start < numel` và tensor gốc liền phẳng đã
                    // được kiểm khoảng byte không tràn (`tensor_byte_range`)
                    // trước khi chia việc, nên `byte_off` trỏ trong buffer
                    // thật của caller suốt lời gọi (điều kiện Safety; buffer
                    // còn sống vì `execute_batch` chỉ trả về khi mọi khoảng
                    // đã chạy xong).
                    let data = unsafe { src.data.0.add(byte_off) } as *mut c_void;
                    let mut shape = [0i64; crate::ffi::MLL_MAX_DIMS];
                    let mut stride = [0i64; crate::ffi::MLL_MAX_DIMS];
                    shape[0] = len as i64;
                    stride[0] = 1;
                    MllTensor {
                        data,
                        dtype: src.dtype,
                        ndim: 1,
                        shape,
                        stride,
                    }
                };
                let chunk_out = make_chunk(&o);
                let chunk_a = make_chunk(&x);
                let chunk_b = make_chunk(&y);
                // SAFETY: các khoảng của ba tensor gốc disjoint theo lát
                // phẳng (out không giao a/b toàn cục đã kiểm ở
                // binary_parallel_numel); buffer sống suốt lời gọi theo
                // Safety và bất biến của `execute_batch`; wrapper tự kiểm
                // descriptor con/workspace từng khoảng như tuần tự.
                unsafe {
                    dispatch_binary_sequential(
                        &chunk_out,
                        &chunk_a,
                        &chunk_b,
                        op,
                        path,
                        &forb,
                        core::ptr::null_mut(),
                        0,
                    )
                }
            }
        })
        .collect();
    // Một lời gọi cho cả lô, không tạo luồng. `execute_batch` chặn tới khi
    // mọi khoảng xong, kể cả khi có khoảng panic; khi đó nó trao lại panic
    // của khoảng có chỉ số nhỏ nhất (panic thắng lỗi) và hàm
    // này không tới dòng dưới.
    let results = pool.execute_batch(jobs);
    // Lỗi xác định theo thứ tự khoảng tăng dần: trả lỗi của khoảng nhỏ nhất
    // trong số các khoảng lỗi.
    for outcome in results {
        outcome?;
    }
    Ok(())
}

/// `minimum` hai đầu vào (lane compare), chọn đường ref/fast qua `path`.
///
/// Op này không có tham số vô hướng; NaN trong dữ liệu a/b giữ nguyên
/// ngữ nghĩa IEEE của kernel, cổng scalar không áp dụng.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_minimum_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, a, b], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_minimum,
        KernelPath::Fast => kernels::mll_minimum_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_minimum_workspace(out, a, b) },
        KernelPath::Fast => unsafe { kernels::mll_minimum_avx2_workspace(out, a, b) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// `maximum` hai đầu vào (lane compare), chọn đường ref/fast qua `path`.
///
/// Op này không có tham số vô hướng; NaN trong dữ liệu a/b giữ nguyên
/// ngữ nghĩa IEEE của kernel, cổng scalar không áp dụng.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_maximum_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, a, b], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_maximum,
        KernelPath::Fast => kernels::mll_maximum_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_maximum_workspace(out, a, b) },
        KernelPath::Fast => unsafe { kernels::mll_maximum_avx2_workspace(out, a, b) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// `eq` hai đầu vào (lane compare), chọn đường ref/fast qua `path`.
///
/// Op này không có tham số vô hướng; NaN trong dữ liệu a/b giữ nguyên
/// ngữ nghĩa IEEE của kernel, cổng scalar không áp dụng.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_eq_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, a, b], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_eq,
        KernelPath::Fast => kernels::mll_eq_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_eq_workspace(out, a, b) },
        KernelPath::Fast => unsafe { kernels::mll_eq_avx2_workspace(out, a, b) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// `lt` hai đầu vào (lane compare), chọn đường ref/fast qua `path`.
///
/// Op này không có tham số vô hướng; NaN trong dữ liệu a/b giữ nguyên
/// ngữ nghĩa IEEE của kernel, cổng scalar không áp dụng.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_lt_checked(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, a, b], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_lt,
        KernelPath::Fast => kernels::mll_lt_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_lt_workspace(out, a, b) },
        KernelPath::Fast => unsafe { kernels::mll_lt_avx2_workspace(out, a, b) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// Cast(dtype) giữa hai tensor, chọn đường ref/fast qua `path`.
///
/// Copy chèn quanh matmul trong [`run_step`] gọi hàm này với path suy
/// từ route của call (Blas→Ref, Own→Fast); wrapper này làm Fast
/// selectable đúng như softmax.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_cast_checked(
    out: &MllTensor,
    x: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_cast,
        KernelPath::Fast => kernels::mll_cast_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_cast_workspace(out, x) },
        KernelPath::Fast => unsafe { kernels::mll_cast_avx2_workspace(out, x) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Cross-entropy (lane cross_entropy), chọn đường ref/fast qua `path`.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_cross_entropy_checked(
    out: &MllTensor,
    logits: &MllTensor,
    target: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, logits, target], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_cross_entropy,
        KernelPath::Fast => kernels::mll_cross_entropy_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_cross_entropy_workspace(out, logits, target) },
        KernelPath::Fast => unsafe {
            kernels::mll_cross_entropy_avx2_workspace(out, logits, target)
        },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, logits, target, ws_ptr, ws_len) };
    map_status(status)
}

/// Embedding tra bảng (lane embedding), chọn đường ref/fast qua `path`.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_embedding_checked(
    out: &MllTensor,
    idx: &MllTensor,
    weight: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, idx, weight], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_embedding,
        KernelPath::Fast => kernels::mll_embedding_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_embedding_workspace(out, idx, weight) },
        KernelPath::Fast => unsafe { kernels::mll_embedding_avx2_workspace(out, idx, weight) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, idx, weight, ws_ptr, ws_len) };
    map_status(status)
}

/// Masked-fill với `value` vô hướng (lane masked_fill), chọn đường ref/fast qua `path`.
///
/// Cổng scalar: chỉ chặn độ lớn hữu hạn > f32::MAX cho dtype tính float
/// (`check_float_scalar`, như scale/axpy). `value` NaN/±inf HỢP LỆ với
/// dtype float theo ref/masked_fill.h ("NaN, ±inf hợp lệ"); với dtype
/// nguyên/bool, miền `value` chặt hơn do kernel tự kiểm `MLL_E_ARG`
/// (header bước 4) — dispatcher không suy diễn thêm ở đây để tránh cấm
/// nhầm giá trị mà header cho phép cho từng dtype. KHÔNG áp cổng finite.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_masked_fill_checked(
    out: &MllTensor,
    x: &MllTensor,
    mask: &MllTensor,
    value: f64,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x, mask], forbidden)?;
    check_float_scalar(value, out.dtype)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        f64,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_masked_fill,
        KernelPath::Fast => kernels::mll_masked_fill_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_masked_fill_workspace(out, x, mask, value) },
        KernelPath::Fast => unsafe { kernels::mll_masked_fill_avx2_workspace(out, x, mask, value) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, mask, value, ws_ptr, ws_len) };
    map_status(status)
}

/// RMSNorm với `eps` vô hướng (lane norm), chọn đường ref/fast qua `path`.
///
/// Cổng scalar: `check_finite_scalar` chặn NaN/+inf/-inf TRƯỚC kernel
/// (header ref/norm.h: eps NaN, âm, +inf -> MLL_E_ARG; kernel vẫn tự kiểm
/// dấu khi finite). Đồng thời `check_float_scalar` chặn |eps| hữu hạn >
/// f32::MAX cho dtype tính float, khớp kiểm trong kernel.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_rmsnorm_checked(
    out: &MllTensor,
    x: &MllTensor,
    weight: &MllTensor,
    eps: f64,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x, weight], forbidden)?;
    check_finite_scalar(eps, out.dtype)?;
    check_float_scalar(eps, out.dtype)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        f64,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_rmsnorm,
        KernelPath::Fast => kernels::mll_rmsnorm_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_rmsnorm_workspace(out, x, weight, eps) },
        KernelPath::Fast => unsafe { kernels::mll_rmsnorm_avx2_workspace(out, x, weight, eps) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, weight, eps, ws_ptr, ws_len) };
    map_status(status)
}

/// LayerNorm với `eps` vô hướng (lane norm), chọn đường ref/fast qua `path`.
///
/// Cổng `eps` y hệt `dispatch_rmsnorm_checked` (finite + độ lớn).
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_layernorm_checked(
    out: &MllTensor,
    x: &MllTensor,
    weight: &MllTensor,
    bias: &MllTensor,
    eps: f64,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x, weight, bias], forbidden)?;
    check_finite_scalar(eps, out.dtype)?;
    check_float_scalar(eps, out.dtype)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        f64,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_layernorm,
        KernelPath::Fast => kernels::mll_layernorm_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_layernorm_workspace(out, x, weight, bias, eps) },
        KernelPath::Fast => unsafe {
            kernels::mll_layernorm_avx2_workspace(out, x, weight, bias, eps)
        },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, weight, bias, eps, ws_ptr, ws_len) };
    map_status(status)
}

/// Reduce `sum` về chiều cuối (lane reduce), chọn đường ref/fast qua `path`.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_sum_checked(
    out: &MllTensor,
    x: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_sum,
        KernelPath::Fast => kernels::mll_sum_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_sum_workspace(out, x) },
        KernelPath::Fast => unsafe { kernels::mll_sum_avx2_workspace(out, x) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Reduce `mean` về chiều cuối (lane reduce), chọn đường ref/fast qua `path`.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_mean_checked(
    out: &MllTensor,
    x: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_mean,
        KernelPath::Fast => kernels::mll_mean_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_mean_workspace(out, x) },
        KernelPath::Fast => unsafe { kernels::mll_mean_avx2_workspace(out, x) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Reduce `max` về chiều cuối (lane reduce), chọn đường ref/fast qua `path`.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_max_checked(
    out: &MllTensor,
    x: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_max,
        KernelPath::Fast => kernels::mll_max_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_max_workspace(out, x) },
        KernelPath::Fast => unsafe { kernels::mll_max_avx2_workspace(out, x) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// RoPE (lane rope), chọn đường ref/fast qua `path`.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_rope_checked(
    out: &MllTensor,
    x: &MllTensor,
    cos: &MllTensor,
    sin: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x, cos, sin], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_rope,
        KernelPath::Fast => kernels::mll_rope_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_rope_workspace(out, x, cos, sin) },
        KernelPath::Fast => unsafe { kernels::mll_rope_avx2_workspace(out, x, cos, sin) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, cos, sin, ws_ptr, ws_len) };
    map_status(status)
}

/// Argmax chiều cuối (lane select), chọn đường ref/fast qua `path`.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_argmax_checked(
    out: &MllTensor,
    x: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, x], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_argmax,
        KernelPath::Fast => kernels::mll_argmax_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_argmax_workspace(out, x) },
        KernelPath::Fast => unsafe { kernels::mll_argmax_avx2_workspace(out, x) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Sample một chỉ số theo logits (lane ref/sample), chỉ qua kernel ref
/// duy nhất `mll_sample`.
///
/// Sample chưa có lane fast AVX2 nên wrapper này không nhận `KernelPath`:
/// `plan.kernel_path` không áp cho op này và mọi plan (kể cả đường fast của
/// CLI) đều chạy ref, parity hiển nhiên. Không thêm cổng hữu hạn riêng cho
/// `temperature` ở wrapper: kernel bước 4 trả `MLL_E_ARG` typed qua
/// `map_status` (planner đã chặn miền trước ở đường planner).
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_sample_checked(
    out: &MllTensor,
    logits: &MllTensor,
    temperature: f64,
    top_k: i64,
    seed: u64,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, logits], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_sample_workspace(out, logits, temperature, top_k, seed) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status =
        unsafe { kernels::mll_sample(out, logits, temperature, top_k, seed, ws_ptr, ws_len) };
    map_status(status)
}

/// Copy tường minh của user op (`out = copy(src)`, lane ref/copy), chỉ
/// qua kernel ref duy nhất `mll_copy`.
///
/// Copy chưa có lane fast AVX2 (ref đã memcpy hàng liên tục)
/// nên wrapper này không nhận `KernelPath`: `plan.kernel_path` không áp cho
/// op này và mọi plan (kể cả đường fast của CLI) đều chạy ref. Kernel xử lý
/// theo dtype thật (planner chỉ biết elem-size, không phân biệt bool/i8 cùng
/// elem 1): shape/dtype phải khớp nhau, bool nguồn khác 0 chuẩn hoá thành 1
/// khi ghi, khoảng byte out∩src bị cấm tuyệt đối kể cả cùng descriptor
/// (`ref/copy.h`); workspace luôn 0 theo hợp đồng kernel.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
pub unsafe fn dispatch_copy_checked(
    out: &MllTensor,
    src: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[out, src], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_copy_workspace(out, src) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernels::mll_copy(out, src, ws_ptr, ws_len) };
    map_status(status)
}

/// TopK chiều cuối (lane select), chọn đường ref/fast qua `path`.
///
/// `values`/`indices` là hai output của cùng kernel (DPS), `k` là tham số
/// nguyên — miền k do kernel kiểm `MLL_E_INDEX` (header ref/select.h bước 5).
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_topk_checked(
    values: &MllTensor,
    indices: &MllTensor,
    x: &MllTensor,
    k: i64,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[values, indices, x], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        i64,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_topk,
        KernelPath::Fast => kernels::mll_topk_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe { kernels::mll_topk_workspace(values, indices, x, k) },
        KernelPath::Fast => unsafe { kernels::mll_topk_avx2_workspace(values, indices, x, k) },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(values, indices, x, k, ws_ptr, ws_len) };
    map_status(status)
}

/// Một bước AdamW tại chỗ (lane adamw), chọn đường ref/fast qua `path`.
///
/// Cổng vô hướng (header ref/adamw.h): `lr`, `beta1`, `beta2`,
/// `weight_decay`, `eps` — NaN/±inf bị kernel từ chối `MLL_E_ARG`, nên
/// dispatcher chặn trước bằng `check_finite_scalar`. Thêm `check_float_scalar`
/// cho eps/weight_decay (header chặn > FLT_MAX với kiểu tính float như norm)
/// và cho `lr` theo luật chung (header ghi lr > FLT_MAX đổi thành +inf khi
/// sang float — kiểm độ lớn ở dispatcher khớp đúng hành vi đó; với dtype f64
/// cổng độ lớn tự tắt nên không đổi hành vi). Dấu (âm) và beta < 1, step >= 0
/// là miền nguyên/ngữ nghĩa do kernel kiểm `MLL_E_ARG`, dispatcher không lặp lại.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_adamw_step_checked(
    param: &MllTensor,
    grad: &MllTensor,
    exp_avg: &MllTensor,
    exp_avg_sq: &MllTensor,
    step: i64,
    lr: f64,
    beta1: f64,
    beta2: f64,
    weight_decay: f64,
    eps: f64,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[param, grad, exp_avg, exp_avg_sq], forbidden)?;
    for scalar in [lr, beta1, beta2, weight_decay, eps] {
        check_finite_scalar(scalar, param.dtype)?;
    }
    check_float_scalar(eps, param.dtype)?;
    check_float_scalar(weight_decay, param.dtype)?;
    // lr KHÔNG qua magnitude gate: adamw.h quy định
    // lr hữu hạn vượt FLT_MAX với kiểu tính float đổi sang +inf
    // và "không chặn riêng cho lr"; kernel aw_scalar_bad chỉ chặn
    // NaN/âm/+inf. Cổng finite ở trên vẫn áp cho lr.
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        i64,
        f64,
        f64,
        f64,
        f64,
        f64,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_adamw_step,
        KernelPath::Fast => kernels::mll_adamw_step_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe {
            kernels::mll_adamw_step_workspace(
                param,
                grad,
                exp_avg,
                exp_avg_sq,
                step,
                lr,
                beta1,
                beta2,
                weight_decay,
                eps,
            )
        },
        KernelPath::Fast => unsafe {
            kernels::mll_adamw_step_avx2_workspace(
                param,
                grad,
                exp_avg,
                exp_avg_sq,
                step,
                lr,
                beta1,
                beta2,
                weight_decay,
                eps,
            )
        },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe {
        kernel(
            param,
            grad,
            exp_avg,
            exp_avg_sq,
            step,
            lr,
            beta1,
            beta2,
            weight_decay,
            eps,
            ws_ptr,
            ws_len,
        )
    };
    map_status(status)
}

/// Unscale grad tại chỗ và bật cờ `found_inf` (lane amp_unscale), chọn đường
/// ref/fast qua `path`. Ngữ nghĩa ở `csrc/ref/amp_unscale.h`: kernel chỉ ghi 1.0 vào
/// `found_inf` khi gặp inf/NaN trong `grad`, không bao giờ ghi 0; caller đặt cờ về 0
/// trước loạt unscale của một bước rồi gọi lần lượt cho từng grad với cùng cờ.
///
/// Cổng vô hướng: `inv_scale` NaN/±inf bị chặn bằng `check_finite_scalar`; với grad
/// f32/bf16/f16, `|inv_scale| > FLT_MAX` bị chặn bằng `check_float_scalar`. Cả hai trả
/// [`DispatchError::ScalarOutOfRange`] trước khi gọi kernel. Các ca còn lại kernel tự
/// kiểm (gồm `|inv_scale| > FLT_MAX` với grad f64, trả `MLL_E_ARG`).
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
pub unsafe fn dispatch_amp_unscale_check_checked(
    grad: &MllTensor,
    found_inf: &MllTensor,
    inv_scale: f64,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad, found_inf], forbidden)?;
    check_finite_scalar(inv_scale, grad.dtype)?;
    check_float_scalar(inv_scale, grad.dtype)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        f64,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_amp_unscale_check,
        KernelPath::Fast => kernels::mll_amp_unscale_check_avx2,
    };
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = match path {
        KernelPath::Ref => unsafe {
            kernels::mll_amp_unscale_check_workspace(grad, found_inf, inv_scale)
        },
        KernelPath::Fast => unsafe {
            kernels::mll_amp_unscale_check_avx2_workspace(grad, found_inf, inv_scale)
        },
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernel(grad, found_inf, inv_scale, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của `add` (lane backward/binary_bwd), chỉ qua kernel ref duy nhất
/// `mll_add_backward`. Không có bản AVX2 (trong các kernel backward chỉ
/// `mll_dense_attention_backward_avx2` ở `csrc/fast` có) nên wrapper
/// này không nhận `KernelPath`, như `dispatch_sample_checked` /
/// `dispatch_copy_checked`; mọi plan đều chạy ref.
/// # Safety
/// - Mọi descriptor và `ws` phải trỏ bộ nhớ hợp lệ suốt lời gọi; khoảng byte `[lo, hi)`
///   của mỗi tensor phải nằm trong buffer thật, hợp lệ theo shape/stride/dtype và căn
///   theo kích thước phần tử của dtype;`ws` đủ `needed` byte, căn `MLL_WS_ALIGN`,
///   không giao khoảng `[lo, hi)` của bất kỳ descriptor nào của lời gọi.
/// - Không tác nhân khác (luồng khác, tiến trình khác qua bộ nhớ chia sẻ/file map chung,
///   signal handler, I/O hay DMA bất đồng bộ chưa xong) ghi vào các descriptor, khoảng
///   `[lo, hi)` của chúng hay vùng `ws` trong lúc gọi.
/// - `forbidden` phải gồm cả arena `step` và pool KV của phiên; descriptor nằm
///   trong một khoảng đó bị từ chối trước kernel.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_add_backward_checked(
    grad_a: &MllTensor,
    grad_b: &MllTensor,
    grad_out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_a, grad_b, grad_out, a, b], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_add_backward_workspace(grad_a, grad_b, grad_out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status =
        unsafe { kernels::mll_add_backward(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của `sub` (lane backward/binary_bwd), chỉ qua kernel ref duy nhất
/// `mll_sub_backward`; không lane AVX2 nên không nhận `KernelPath` (xem
/// [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_sub_backward_checked(
    grad_a: &MllTensor,
    grad_b: &MllTensor,
    grad_out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_a, grad_b, grad_out, a, b], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_sub_backward_workspace(grad_a, grad_b, grad_out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status =
        unsafe { kernels::mll_sub_backward(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của `mul` (lane backward/binary_bwd), chỉ qua kernel ref duy nhất
/// `mll_mul_backward`; không lane AVX2 nên không nhận `KernelPath` (xem
/// [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_mul_backward_checked(
    grad_a: &MllTensor,
    grad_b: &MllTensor,
    grad_out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_a, grad_b, grad_out, a, b], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_mul_backward_workspace(grad_a, grad_b, grad_out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status =
        unsafe { kernels::mll_mul_backward(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của `div` (lane backward/binary_bwd), chỉ qua kernel ref duy nhất
/// `mll_div_backward`; không lane AVX2 nên không nhận `KernelPath` (xem
/// [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_div_backward_checked(
    grad_a: &MllTensor,
    grad_b: &MllTensor,
    grad_out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_a, grad_b, grad_out, a, b], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_div_backward_workspace(grad_a, grad_b, grad_out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status =
        unsafe { kernels::mll_div_backward(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của `maximum` (lane backward/binary_bwd), chỉ qua kernel ref duy nhất
/// `mll_maximum_backward`; không lane AVX2 nên không nhận `KernelPath` (xem
/// [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_maximum_backward_checked(
    grad_a: &MllTensor,
    grad_b: &MllTensor,
    grad_out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_a, grad_b, grad_out, a, b], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_maximum_backward_workspace(grad_a, grad_b, grad_out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status =
        unsafe { kernels::mll_maximum_backward(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của `minimum` (lane backward/binary_bwd), chỉ qua kernel ref duy nhất
/// `mll_minimum_backward`; không lane AVX2 nên không nhận `KernelPath` (xem
/// [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_minimum_backward_checked(
    grad_a: &MllTensor,
    grad_b: &MllTensor,
    grad_out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_a, grad_b, grad_out, a, b], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_minimum_backward_workspace(grad_a, grad_b, grad_out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status =
        unsafe { kernels::mll_minimum_backward(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của cross-entropy mean (lane backward/cross_entropy_backward), chỉ
/// qua kernel ref duy nhất `mll_cross_entropy_backward`; không lane AVX2
/// nên không nhận `KernelPath` (xem [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_cross_entropy_backward_checked(
    grad_logits: &MllTensor,
    grad_out: &MllTensor,
    logits: &MllTensor,
    target: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_logits, grad_out, logits, target], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe {
        kernels::mll_cross_entropy_backward_workspace(grad_logits, grad_out, logits, target)
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe {
        kernels::mll_cross_entropy_backward(grad_logits, grad_out, logits, target, ws_ptr, ws_len)
    };
    map_status(status)
}

/// Backward của dense attention (lane backward/dense_attention_bwd) qua kernel
/// ref `mll_dense_attention_backward`; giữ chữ ký cũ (không nhận
/// `KernelPath`) cho caller sẵn có, chọn lane xem
/// [`dispatch_dense_attention_backward_lane_checked`].
/// Cổng `scale` y hệt forward `dispatch_dense_attention_checked`:
/// `check_float_scalar` theo dtype của `grad_q` (header backward: với f32-kind,
/// scale hữu hạn có |scale| > FLT_MAX -> `MLL_E_ARG`; NaN/±inf hợp lệ nên
/// KHÔNG cổng finite). Hàm `_workspace` của kernel này không nhận
/// `scale`/`is_causal` (header) — chỉ các descriptor tensor.
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_dense_attention_backward_checked(
    grad_q: &MllTensor,
    grad_k: &MllTensor,
    grad_v: &MllTensor,
    grad_out: &MllTensor,
    q: &MllTensor,
    k: &MllTensor,
    v: &MllTensor,
    scale: f64,
    is_causal: i32,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    // SAFETY: điều kiện của caller chuyển nguyên sang hàm theo lane.
    unsafe {
        dispatch_dense_attention_backward_lane_checked(
            grad_q,
            grad_k,
            grad_v,
            grad_out,
            q,
            k,
            v,
            scale,
            is_causal,
            KernelPath::Ref,
            forbidden,
            ws,
            ws_bytes,
        )
    }
}

/// Workspace của backward dense attention theo lane. Lane fast xin thêm vài
/// hàng đệm so với ref (f32) để gom hàng. Dispatcher đòi đủ số byte này: ít hơn
/// là `WorkspaceTooSmall`.
/// # Safety
/// Mọi descriptor trỏ struct hợp lệ suốt lời gọi; hàm chỉ đọc descriptor.
#[allow(clippy::too_many_arguments)]
unsafe fn dense_attention_backward_workspace_for(
    path: KernelPath,
    grad_q: &MllTensor,
    grad_k: &MllTensor,
    grad_v: &MllTensor,
    grad_out: &MllTensor,
    q: &MllTensor,
    k: &MllTensor,
    v: &MllTensor,
) -> usize {
    // SAFETY (mọi khối unsafe của hàm): struct descriptor hợp lệ theo `# Safety`; cả hai
    // hàm `*_workspace` chỉ đọc descriptor, không đọc data.
    match path {
        KernelPath::Ref => unsafe {
            kernels::mll_dense_attention_backward_workspace(
                grad_q, grad_k, grad_v, grad_out, q, k, v,
            )
        },
        KernelPath::Fast => unsafe {
            kernels::mll_dense_attention_backward_avx2_workspace(
                grad_q, grad_k, grad_v, grad_out, q, k, v,
            )
        },
    }
}

/// Backward của dense attention theo lane: `KernelPath::Ref` gọi
/// `mll_dense_attention_backward`, `KernelPath::Fast` gọi
/// `mll_dense_attention_backward_avx2` (thân AVX2+FMA cho f32 có chiều cuối
/// liên tiếp; mọi trường hợp khác chính kernel ref chạy bên trong, nên
/// bf16/f16 cho kết quả và mã trạng thái như ref). Không lane nào gọi BLAS
/// nên không lấy chốt OpenBLAS. Cổng `scale`, khoảng cấm và workspace như
/// [`dispatch_dense_attention_backward_checked`].
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_dense_attention_backward_lane_checked(
    grad_q: &MllTensor,
    grad_k: &MllTensor,
    grad_v: &MllTensor,
    grad_out: &MllTensor,
    q: &MllTensor,
    k: &MllTensor,
    v: &MllTensor,
    scale: f64,
    is_causal: i32,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_q, grad_k, grad_v, grad_out, q, k, v], forbidden)?;
    check_float_scalar(scale, grad_q.dtype)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe {
        dense_attention_backward_workspace_for(path, grad_q, grad_k, grad_v, grad_out, q, k, v)
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        f64,
        i32,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_dense_attention_backward,
        KernelPath::Fast => kernels::mll_dense_attention_backward_avx2,
    };
    let status = unsafe {
        kernel(
            grad_q, grad_k, grad_v, grad_out, q, k, v, scale, is_causal, ws_ptr, ws_len,
        )
    };
    map_status(status)
}

/// Backward của embedding (lane backward/embedding_bwd), chỉ qua kernel ref
/// duy nhất `mll_embedding_backward`; không lane AVX2 nên không nhận
/// `KernelPath` (xem [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_embedding_backward_checked(
    grad_weight: &MllTensor,
    grad_out: &MllTensor,
    idx: &MllTensor,
    weight: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_weight, grad_out, idx, weight], forbidden)?;
    let needed =
        // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
        // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
        // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
        // song song theo `# Safety` của hàm.
        unsafe { kernels::mll_embedding_backward_workspace(grad_weight, grad_out, idx, weight) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe {
        kernels::mll_embedding_backward(grad_weight, grad_out, idx, weight, ws_ptr, ws_len)
    };
    map_status(status)
}

/// Backward của gelu exact (lane backward/gelu_bwd), chỉ qua kernel ref duy
/// nhất `mll_gelu_backward`; không lane AVX2 nên không nhận
/// `KernelPath` (xem [`dispatch_add_backward_checked`]). Header: không
/// có tham số vô hướng.
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
pub unsafe fn dispatch_gelu_backward_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, x], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_gelu_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernels::mll_gelu_backward(grad_x, grad_out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của layernorm (lane backward/layernorm_bwd), chỉ qua kernel ref
/// duy nhất `mll_layernorm_backward`; không lane AVX2 nên không nhận
/// `KernelPath` (xem [`dispatch_add_backward_checked`]).
/// Cổng `eps` y hệt forward `dispatch_layernorm_checked`: finite +
/// độ lớn theo dtype của `grad_x` (header backward: NaN/âm/+inf và, với
/// f32-kind, eps > FLT_MAX -> `MLL_E_ARG`; dấu âm kernel tự kiểm ở
/// bước sau cổng finite như forward, dispatcher không lặp lại).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_layernorm_backward_checked(
    grad_x: &MllTensor,
    grad_weight: &MllTensor,
    grad_bias: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    weight: &MllTensor,
    bias: &MllTensor,
    eps: f64,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(
        &[grad_x, grad_weight, grad_bias, grad_out, x, weight, bias],
        forbidden,
    )?;
    check_finite_scalar(eps, grad_x.dtype)?;
    check_float_scalar(eps, grad_x.dtype)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe {
        kernels::mll_layernorm_backward_workspace(
            grad_x,
            grad_weight,
            grad_bias,
            grad_out,
            x,
            weight,
            bias,
            eps,
        )
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe {
        kernels::mll_layernorm_backward(
            grad_x,
            grad_weight,
            grad_bias,
            grad_out,
            x,
            weight,
            bias,
            eps,
            ws_ptr,
            ws_len,
        )
    };
    map_status(status)
}

/// Backward của masked_fill theo x (lane backward/masked_fill_bwd), chỉ qua
/// kernel ref duy nhất `mll_masked_fill_backward`; không lane AVX2 nên
/// không nhận `KernelPath` (xem [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_masked_fill_backward_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    mask: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, x, mask], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_masked_fill_backward_workspace(grad_x, grad_out, x, mask) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status =
        unsafe { kernels::mll_masked_fill_backward(grad_x, grad_out, x, mask, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của matmul 2D (lane backward/matmul_backward), chỉ qua kernel ref
/// duy nhất `mll_matmul_backward`; không lane AVX2 nên không nhận
/// `KernelPath` (xem [`dispatch_add_backward_checked`]). Kernel tự nó
/// ghép hai lời gọi `mll_matmul` con; cổng BLAS của session thuộc
/// `open_session`/`require_blas_ready` ở tầng runner như các wrapper
/// checked khác, không lặp ở đây.
///
/// Đường cặp: khi [`matmul_backward_pair_split`] nhận ca (pha 2
/// `Enabled`, f32/f64, ws cần 0, việc đủ lớn) và `mll_matmul_backward_check`
/// trả MLL_OK (mọi bước kiểm của kernel đã qua, chưa byte nào bị ghi), hai
/// tích con chạy đồng thời: `grad_a = grad_out·bᵀ` trên luồng gọi, `grad_b =
/// aᵀ·grad_out` trên `mll-blas-1`, mỗi tích là đúng lời gọi `mll_matmul` mà
/// kernel dựng ở bước 9, nên trùng bit với lời gọi tuần tự. Kiểm trả lỗi,
/// không chạy cặp được, hoặc một tích trả khác MLL_OK (không tới được khi kiểm
/// đã qua) thì gọi lại `mll_matmul_backward` nguyên khối tuần tự và trả mã của
/// lời gọi đó. Mọi đường giữ chốt OpenBLAS suốt lời gọi, nên tiến trình không
/// quá hai lời gọi OpenBLAS đồng thời và ngân sách vùng đệm không đổi
/// (`blas_init::openblas_regions`).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`]; gọi từ luồng chính như
/// [`dispatch_matmul_checked`] (worker BLAS chỉ chạy bên trong hàm này).
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_matmul_backward_checked(
    grad_a: &MllTensor,
    grad_b: &MllTensor,
    grad_out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_a, grad_b, grad_out, a, b], forbidden)?;
    // SAFETY: descriptor đã kiểm cấu trúc ở trên; hàm `*_workspace` chỉ đọc descriptor,
    // không đọc data.
    let needed = unsafe { kernels::mll_matmul_backward_workspace(grad_a, grad_b, grad_out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let split = matmul_backward_pair_split(grad_a, grad_b, grad_out, a, b, needed);
    let status = {
        use crate::ffi::MLL_OK;
        // kernel backward gọi cblas qua đường internal của ref: giữ chốt OpenBLAS suốt lời gọi,
        // kể cả suốt đường cặp.
        let _gate = lock_openblas_gate();
        let pair = split.and_then(|(a_t, b_t)| {
            // SAFETY: hàm thuần trên descriptor và ws của caller (đã kiểm ở trên);
            // không ghi byte nào.
            let check = unsafe {
                kernels::mll_matmul_backward_check(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len)
            };
            if check != MLL_OK {
                return None;
            }
            // SAFETY: kiểm của kernel đã qua: hai tích con hợp lệ với ws NULL, 0
            // (f32/f64), grad_a và grad_b rời nhau và không giao input (bước 6
            // của kernel); chốt OpenBLAS đang giữ.
            unsafe { blas_init::matmul_pair_two(grad_a, grad_out, &b_t, grad_b, &a_t, grad_out) }
        });
        match pair {
            Some((caller, worker)) if caller == MLL_OK && worker == MLL_OK => MLL_OK,
            // Không chạy cặp, kiểm lỗi hoặc một tích lỗi: nguyên khối tuần tự,
            // vẫn dưới chốt; kernel tự kiểm lại và trả đúng mã của nó.
            // SAFETY: tiền điều kiện của hàm này; descriptor và ws đã kiểm ở trên, chốt đang giữ.
            _ => unsafe {
                kernels::mll_matmul_backward(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len)
            },
        }
    };
    map_status(status)
}

/// Backward của reduce `sum` toàn bộ về scalar (lane backward/reduce_bwd),
/// chỉ qua kernel ref duy nhất `mll_sum_backward`; không lane AVX2
/// nên không nhận `KernelPath` (xem [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
pub unsafe fn dispatch_sum_backward_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, x], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_sum_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernels::mll_sum_backward(grad_x, grad_out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của reduce `mean` toàn bộ về scalar (lane backward/reduce_bwd),
/// chỉ qua kernel ref duy nhất `mll_mean_backward`; không lane AVX2
/// nên không nhận `KernelPath` (xem [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
pub unsafe fn dispatch_mean_backward_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, x], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_mean_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernels::mll_mean_backward(grad_x, grad_out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của reduce `max` (amax) toàn bộ về scalar (lane
/// backward/reduce_bwd), chỉ qua kernel ref duy nhất `mll_max_backward`;
/// không lane AVX2 nên không nhận `KernelPath` (xem
/// [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
pub unsafe fn dispatch_max_backward_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, x], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_max_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernels::mll_max_backward(grad_x, grad_out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của rmsnorm (lane backward/rmsnorm_bwd), chỉ qua kernel ref duy
/// nhất `mll_rmsnorm_backward`; không lane AVX2 nên không nhận
/// `KernelPath` (xem [`dispatch_add_backward_checked`]).
/// Cổng `eps` y hệt forward `dispatch_rmsnorm_checked`: finite + độ
/// lớn theo dtype của `grad_x` (header backward: NaN/âm/+inf và, với
/// f32-kind, eps > FLT_MAX -> `MLL_E_ARG`; dấu âm kernel tự kiểm sau
/// cổng finite như forward).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_rmsnorm_backward_checked(
    grad_x: &MllTensor,
    grad_weight: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    weight: &MllTensor,
    eps: f64,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_weight, grad_out, x, weight], forbidden)?;
    check_finite_scalar(eps, grad_x.dtype)?;
    check_float_scalar(eps, grad_x.dtype)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe {
        kernels::mll_rmsnorm_backward_workspace(grad_x, grad_weight, grad_out, x, weight, eps)
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe {
        kernels::mll_rmsnorm_backward(
            grad_x,
            grad_weight,
            grad_out,
            x,
            weight,
            eps,
            ws_ptr,
            ws_len,
        )
    };
    map_status(status)
}

/// Backward của rope half-split theo x (lane backward/rope_bwd), chỉ qua
/// kernel ref duy nhất `mll_rope_backward`; không lane AVX2 nên không
/// nhận `KernelPath` (xem [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_rope_backward_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    cos: &MllTensor,
    sin: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, x, cos, sin], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_rope_backward_workspace(grad_x, grad_out, x, cos, sin) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status =
        unsafe { kernels::mll_rope_backward(grad_x, grad_out, x, cos, sin, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của silu (lane backward/silu_bwd), chỉ qua kernel ref duy nhất
/// `mll_silu_backward`; không lane AVX2 nên không nhận `KernelPath`
/// (xem [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
pub unsafe fn dispatch_silu_backward_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, x], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_silu_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernels::mll_silu_backward(grad_x, grad_out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của relu (lane backward/silu_bwd), chỉ qua kernel ref duy nhất
/// `mll_relu_backward`; không lane AVX2 nên không nhận `KernelPath`
/// (xem [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
pub unsafe fn dispatch_relu_backward_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, x], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_relu_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernels::mll_relu_backward(grad_x, grad_out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của softmax chiều cuối (lane backward/softmax_bwd), chỉ qua
/// kernel ref duy nhất `mll_softmax_backward`; không lane AVX2 nên
/// không nhận `KernelPath` (xem [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
pub unsafe fn dispatch_softmax_backward_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, x], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_softmax_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernels::mll_softmax_backward(grad_x, grad_out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của view/transpose/expand (lane backward/view_bwd), chỉ qua
/// kernel ref duy nhất `mll_view_backward`; không lane AVX2 nên không
/// nhận `KernelPath` (xem [`dispatch_add_backward_checked`]).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_view_backward_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    view_y: &MllTensor,
    x: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, view_y, x], forbidden)?;
    // SAFETY (mọi khối unsafe của hàm): `check_descriptors_outside` đã kiểm cấu trúc
    // descriptor và struct ngoài `forbidden`; `*_workspace` chỉ đọc descriptor; kernel
    // nhận `ws_ptr`/`ws_len` đã qua `workspace_ptr_and_needed`; data hợp lệ, không bị ghi
    // song song theo `# Safety` của hàm.
    let needed = unsafe { kernels::mll_view_backward_workspace(grad_x, grad_out, view_y, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = unsafe { kernels::mll_view_backward(grad_x, grad_out, view_y, x, ws_ptr, ws_len) };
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
struct NameHasher(u64);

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

type NameMap<'a, V> = HashMap<&'a str, V, std::hash::BuildHasherDefault<NameHasher>>;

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

/// Dựng descriptor cho một tensor đã đặt offset trong plan từ binding của
/// caller: data = `step_base + planned.offset_bytes`, dtype/shape/stride lấy
/// từ binding, pack vào mảng cố định `MLL_MAX_DIMS`. Hai map lookup do runner
/// dựng một lần cho cả lượt chạy (first occurrence thắng) — cùng hành vi
/// closure `tensor_desc` cũ của runner matmul. Lỗi unknown tensor /
/// missing binding / rank hỏng là [`DispatchError::DescriptorInsideArena`]
/// (giữ nguyên mã để caller cũ không đổi hành vi). Dùng bởi cả runner matmul
/// và runner binary+matmul hợp nhất. Ở mọi build, lát plan ra ngoài arena hoặc
/// view (theo stride binding) vượt lát plan cũng trả lỗi đó, trước khi kernel
/// nào chạm tensor này. Descriptor hỏng cấu trúc (stride âm, dtype lạ, tràn
/// số) cũng vậy: lỗi typed ở đây, không đợi tới kernel.
/// # Safety
/// - `step_base` phải trỏ vào vùng hợp lệ chứa toàn bộ `plan.s_step_bytes`
///   trong suốt lời gọi (cùng điều kiện như các runner gọi hàm này);
///   `arena_bytes` là `plan.s_step_bytes`.
#[allow(clippy::too_many_arguments)]
fn desc_for(
    planned_by_name: &NameMap<'_, &mll_core::plan::PlannedTensor>,
    binding_by_name: &NameMap<'_, &TensorBinding>,
    step_base: *mut c_void,
    arena_bytes: u64,
    name: &str,
) -> Result<MllTensor, DispatchError> {
    // Lookup qua map do runner dựng một lần (first occurrence thắng, khớp
    // `.iter().find` cũ); miss là lỗi typed như trước.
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
    if binding.shape.len() > crate::ffi::MLL_MAX_DIMS || binding.stride.len() != binding.shape.len()
    {
        return Err(DispatchError::DescriptorInsideArena {
            detail: format!("binding {name} has invalid shape/stride rank"),
        });
    }
    let mut shape = [0i64; crate::ffi::MLL_MAX_DIMS];
    let mut stride = [0i64; crate::ffi::MLL_MAX_DIMS];
    for (i, value) in binding.shape.iter().enumerate() {
        shape[i] = *value;
    }
    for (i, value) in binding.stride.iter().enumerate() {
        stride[i] = *value;
    }
    // Kiểm ở mọi build, trước khi cộng con trỏ: `StepPlan` là dữ liệu công khai.
    let slice_end = planned.offset_bytes.checked_add(planned.size_bytes);
    if slice_end.is_none_or(|end| end > arena_bytes) {
        return Err(DispatchError::DescriptorInsideArena {
            detail: format!(
                "tensor {name}: planned slice {} + {} exceeds the {arena_bytes} byte step arena",
                planned.offset_bytes, planned.size_bytes
            ),
        });
    }
    debug_assert!(
        planned
            .offset_bytes
            .checked_add(planned.size_bytes)
            .is_some_and(|end| end <= arena_bytes),
        "tensor {name}: lát plan {} + {} nằm ngoài arena step {arena_bytes} byte",
        planned.offset_bytes,
        planned.size_bytes
    );
    // SAFETY: điều kiện của caller trên `step_base` ở tài liệu hàm này:
    // vùng chứa ít nhất `plan.s_step_bytes`, và lát của tensor nằm trong
    // `arena_bytes` vừa kiểm.
    let data = unsafe { (step_base as *mut u8).add(planned.offset_bytes as usize) } as *mut c_void;
    let desc = MllTensor {
        data,
        dtype: binding.dtype_code,
        ndim: binding.shape.len() as i32,
        shape,
        stride,
    };
    // `view_overrun` không tính được khoảng byte thì trả `None`, nên descriptor hỏng cấu
    // trúc phải bị chối trước: chuỗi backward đã ghi grad rồi mới gọi kernel.
    if let Err(status) = crate::paged_pool::tensor_byte_range(&desc) {
        return Err(DispatchError::DescriptorInsideArena {
            detail: format!("tensor {name}: malformed descriptor (kernel status {status})"),
        });
    }
    // View vượt lát (binding đệm hoặc lệch spec) làm kernel đọc/ghi sang tensor khác
    // hay quá cuối arena.
    if let Some(span) = view_overrun(&desc, planned.size_bytes) {
        return Err(DispatchError::DescriptorInsideArena {
            detail: format!(
                "tensor {name}: view spans {span} bytes, planned slice holds {}",
                planned.size_bytes
            ),
        });
    }
    debug_check_in_region(
        &desc,
        step_base,
        planned.offset_bytes as usize,
        planned.size_bytes as usize,
        format_args!("tensor {name}"),
    );
    Ok(desc)
}

/// Căn lề 64 byte dùng cho bump offset của arena grad trong
/// [`run_backward_chain`] (mỗi tensor bắt đầu ở bội số 64 theo `tensor_id`
/// tăng dần; phần tử đầu của mỗi tensor do đó luôn đủ căn cho mọi dtype).
const BACKWARD_GRAD_ALIGN: usize = 64;

fn backward_align_up(size: usize, align: usize) -> Option<usize> {
    size.checked_add(align - 1).map(|v| v & !(align - 1))
}

/// `(offsets, raw_sizes, numels)` của [`backward_grad_layout`], mỗi vector
/// đánh chỉ số theo `tensor_id`.
type GradLayout = (Vec<usize>, Vec<usize>, Vec<usize>);

/// Bố cục bump tuần tự của arena grad: `(offsets, raw_sizes, numels)` theo
/// `tensor_id` tăng dần, mỗi tensor chiếm `numel * elem` byte làm tròn lên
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
    Ok((offsets, raw_sizes, numels))
}

/// Stride hàng-chính liền: chiều đứng trước nhân `max(kích thước, 1)` của
/// chiều sau. Shape không rỗng cho đúng tích
/// thường; shape có chiều 0 (ví dụ `[3, 0]`) cho `[1, 1]` thay vì `[0, 1]`,
/// nên output rỗng không có stride 0 ở chiều kích thước > 1 (kernel
/// kiểm layout ghi trước bước numel = 0 sẽ trả `MLL_E_LAYOUT`, thành
/// ICE-0512). Tích bão hoà thay vì tràn: chỉ đạt với shape mà numel của các
/// chiều khác 0 đã vượt i64, kernel khi đó trả lỗi byte-range/layout.
fn backward_contiguous_stride(shape: &[i64]) -> Vec<i64> {
    let mut stride = vec![0i64; shape.len()];
    let mut acc: i64 = 1;
    for i in (0..shape.len()).rev() {
        stride[i] = acc;
        acc = acc.saturating_mul(shape[i].max(1));
    }
    stride
}

fn backward_pack_desc(
    data: *mut c_void,
    dtype_code: i32,
    shape: &[i64],
    stride: &[i64],
) -> Result<MllTensor, DispatchError> {
    if shape.len() > crate::ffi::MLL_MAX_DIMS || stride.len() != shape.len() {
        return Err(DispatchError::DescriptorInsideArena {
            detail: "backward descriptor has invalid shape/stride rank".to_string(),
        });
    }
    let mut shape_arr = [0i64; crate::ffi::MLL_MAX_DIMS];
    let mut stride_arr = [0i64; crate::ffi::MLL_MAX_DIMS];
    for (i, v) in shape.iter().enumerate() {
        shape_arr[i] = *v;
    }
    for (i, v) in stride.iter().enumerate() {
        stride_arr[i] = *v;
    }
    Ok(MllTensor {
        data,
        dtype: dtype_code,
        ndim: shape.len() as i32,
        shape: shape_arr,
        stride: stride_arr,
    })
}

/// Descriptor grad của tensor `id`: `data = grad_base + offsets[id]`,
/// dtype/shape/stride lấy từ `grad_bindings[id]` (bump do
/// [`backward_grad_layout`] tính, không lấy offset từ planner).
/// # Safety
/// - `grad_base` phải trỏ vùng hợp lệ chứa toàn bộ arena grad (xem
///   [`run_backward_chain`]).
fn backward_grad_desc(
    grad_base: *mut c_void,
    offsets: &[usize],
    grad_bindings: &[TensorBinding],
    id: usize,
) -> Result<MllTensor, DispatchError> {
    // wrapping_add: vòng hỏi workspace dựng descriptor mà không đọc data,
    // kể cả khi `grad_base` null (arena grad rỗng).
    let data = (grad_base as *mut u8).wrapping_add(offsets[id]) as *mut c_void;
    let b = &grad_bindings[id];
    // Grad rỗng (một chiều bằng 0) không chạm byte nào nên stride lưu không
    // mang thông tin địa chỉ, nhưng binding của driver có thể cho stride 0
    // ở chiều đứng trước chiều rỗng (`[3, 0]` -> `[0, 1]`): output như vậy
    // trái luật layout và kernel backward trả `MLL_E_LAYOUT`. Dựng stride liền
    // theo `max(kích thước, 1)` cho riêng grad rỗng; grad có phần tử giữ stride
    // binding.
    if b.shape.contains(&0) {
        let stride = backward_contiguous_stride(&b.shape);
        return backward_pack_desc(data, b.dtype_code, &b.shape, &stride);
    }
    backward_pack_desc(data, b.dtype_code, &b.shape, &b.stride)
}

/// Descriptor vùng tạm trong `ws` cho một đóng góp cộng dồn: cùng
/// dtype/shape với grad của tensor đích, stride hàng-chính liền (vùng tạm
/// do runner cấp liền nên không có layout nào khác hợp lệ). Chỉ dựng mô
/// tả (wrapping_add); descriptor dùng để chạy kernel chỉ được dựng sau khi
/// runner đã kiểm `ws` đủ `region_offset` cộng raw size của tensor đích.
fn backward_temp_desc(
    ws: *mut c_void,
    region_offset: usize,
    binding: &TensorBinding,
) -> Result<MllTensor, DispatchError> {
    let data = (ws as *mut u8).wrapping_add(region_offset) as *mut c_void;
    let stride = backward_contiguous_stride(&binding.shape);
    backward_pack_desc(data, binding.dtype_code, &binding.shape, &stride)
}

/// Chuyển descriptor weight/grad_weight của rmsnorm backward về 1-D
/// `[D]` ngay tại điểm gọi: kernel `mll_rmsnorm_backward`
/// đòi weight và grad_weight ndim==1 (`rmsnorm_bwd.h`), trong khi
/// binding toàn cục giữ shape khai báo `[1,D]` (cùng tensor có thể là
/// toán hạng 2-D của op khác). Chỉ đổi
/// hình dạng descriptor; data/dtype và thứ tự byte không đổi.
fn backward_flatten_weight(mut d: MllTensor) -> MllTensor {
    if d.ndim != 1 && d.ndim > 0 {
        let original = d;
        let last = d.shape[d.ndim as usize - 1];
        d.ndim = 1;
        d.shape = [last, 0, 0, 0, 0, 0, 0, 0];
        d.stride = [1, 0, 0, 0, 0, 0, 0, 0];
        debug_check_reshaped(&original, &d, "backward norm weight");
    }
    d
}

/// Số slot đóng góp của một bước backward (`BackwardStep::contributions`).
const BACKWARD_SLOTS: usize = 3;

/// Vai trò của slot 0, 1, 2 (khớp `ForwardOp::inputs` của core).
const BACKWARD_SLOT_ROLES: [GradRole; BACKWARD_SLOTS] =
    [GradRole::Primary, GradRole::Secondary, GradRole::Tertiary];

/// Chuyển descriptor về 1-D `[numel]` khi nó liền hàng-chính (dùng cho
/// `target` của cross entropy, kernel đòi ndim == 1). Descriptor không
/// liền là lỗi cấu trúc, không viết lại layout.
fn backward_flatten_contiguous(mut d: MllTensor, what: &str) -> Result<MllTensor, DispatchError> {
    let nd = d.ndim as usize;
    if nd == 1 {
        return Ok(d);
    }
    let shape = &d.shape[..nd];
    let numel = shape
        .iter()
        .try_fold(1i64, |acc, &dim| acc.checked_mul(dim))
        .ok_or_else(|| DispatchError::DescriptorInsideArena {
            detail: format!("{what} numel overflow"),
        })?;
    // Tensor rỗng không có địa chỉ nào để giữ thứ tự: phẳng hoá luôn hợp lệ,
    // bất kể stride lưu (driver có thể cho `[0, 1]` ở `[r, 0]`, khác stride
    // liền của `backward_contiguous_stride`).
    if numel != 0 && backward_contiguous_stride(shape) != d.stride[..nd] {
        return Err(DispatchError::DescriptorInsideArena {
            detail: format!("{what} binding must be contiguous to flatten to 1-D"),
        });
    }
    d.ndim = 1;
    d.shape = [numel, 0, 0, 0, 0, 0, 0, 0];
    d.stride = [1, 0, 0, 0, 0, 0, 0, 0];
    Ok(d)
}

/// `t` dạng `[1, n]` thành `[n]` (cùng data, cùng stride cột); dạng khác giữ
/// nguyên để kernel chối. Dùng cho embedding với idx vô hướng: binding toàn
/// cục giữ đầu ra `[1, D]` còn kernel đòi `idx.shape + [D]` = `[D]`.
fn squeeze_unit_row(mut t: MllTensor) -> MllTensor {
    if t.ndim == 2 && t.shape[0] == 1 {
        t.ndim = 1;
        t.shape = [t.shape[1], 0, 0, 0, 0, 0, 0, 0];
        t.stride = [t.stride[1], 0, 0, 0, 0, 0, 0, 0];
    }
    t
}

/// Idx là vector `[n]` lưu `[1, n]` (chỉ số `topk` trên vector) trong khi đầu ra
/// embedding giữ `[n, D]`: bỏ chiều hàng của idx. Ma trận idx `[1, n]` cho đầu
/// ra `[1, n·D]` nên chỉ khớp điều kiện khi `n = 1`, lúc đó hai cách đọc như
/// nhau.
fn vector_idx(idx: MllTensor, out: &MllTensor) -> MllTensor {
    if idx.ndim == 2 && out.ndim == 2 && out.shape[0] == idx.shape[1] {
        squeeze_unit_row(idx)
    } else {
        idx
    }
}

/// `grad_out` của embedding backward: kernel đòi `idx.shape + [D]`, binding
/// toàn cục giữ đầu ra phẳng 2-D `[r, c·D]` liền (như forward ở
/// [`run_step`]). Chuyển về 3-D `[r, c, D]`, hay `[D]` khi idx vô hướng
/// ([`squeeze_unit_row`]); descriptor đã đúng hạng giữ nguyên. Layout khác là
/// lỗi cấu trúc.
fn backward_embedding_grad_out(
    mut g: MllTensor,
    idx: &MllTensor,
    weight: &MllTensor,
) -> Result<MllTensor, DispatchError> {
    if idx.ndim == 0 {
        g = squeeze_unit_row(g);
    }
    if g.ndim == idx.ndim + 1 {
        return Ok(g);
    }
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    if idx.ndim != 2 || weight.ndim != 2 || g.ndim != 2 {
        return Err(bad(format!(
            "embedding backward: idx/weight/grad_out must be 2-D for flat-to-3-D conversion (idx ndim {}, weight {}, grad_out {})",
            idx.ndim, weight.ndim, g.ndim
        )));
    }
    let (rows, cols, d) = (idx.shape[0], idx.shape[1], weight.shape[1]);
    let flat = cols
        .checked_mul(d)
        .ok_or_else(|| bad("embedding backward: grad_out width overflow".to_string()))?;
    // Grad rỗng mang stride theo `max(kích thước, 1)` ([`backward_grad_desc`]),
    // không phải [flat, 1], và không chạm byte nào: không so stride.
    let empty = rows == 0 || flat == 0;
    if g.shape[0] != rows
        || g.shape[1] != flat
        || (!empty && g.stride != [flat, 1, 0, 0, 0, 0, 0, 0])
    {
        return Err(bad(format!(
            "embedding backward: grad_out binding must be contiguous [{rows}, {flat}] stride [{flat}, 1]"
        )));
    }
    g.ndim = 3;
    g.shape = [rows, cols, d, 0, 0, 0, 0, 0];
    // Khác rỗng là [c·D, D, 1]; rỗng thì không chiều nào có stride 0.
    let stride = backward_contiguous_stride(&[rows, cols, d]);
    g.stride = [stride[0], stride[1], stride[2], 0, 0, 0, 0, 0];
    Ok(g)
}

/// Chiều cuối `C` của `t` tách thành `[parts, C / parts]`, cho kernel rope
/// quay trong từng head: x, out và gradient có `parts = heads`; bảng cos, sin
/// có `parts = 1` nên kernel phát (broadcast) nó cho mọi head. `heads == 1`
/// giữ nguyên descriptor. Planner đã kiểm phép chia, sai ở đây là lỗi cấu trúc.
fn rope_head_view(t: &MllTensor, heads: u64, parts: u64) -> Result<MllTensor, DispatchError> {
    let mut v = *t;
    if heads == 1 {
        return Ok(v);
    }
    let parts = i64::try_from(parts).unwrap_or(0);
    if t.ndim != 2 || parts < 1 || t.shape[1] % parts != 0 {
        return Err(DispatchError::DescriptorInsideArena {
            detail: format!(
                "rope: cannot split a {}-D tensor with last dimension {} into {parts} heads",
                t.ndim, t.shape[1]
            ),
        });
    }
    let width = t.shape[1] / parts;
    v.ndim = 3;
    v.shape[1] = parts;
    v.shape[2] = width;
    v.stride[1] = width * t.stride[1];
    v.stride[2] = t.stride[1];
    Ok(v)
}

/// Nơi chạy của một lời gọi backward. Vắng (`None`) thì chỉ hỏi workspace.
#[derive(Clone, Copy)]
struct BackwardExec<'a> {
    forbidden: &'a [(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
}

/// Kết quả tiền kiểm dùng chung cho [`run_backward_chain`] và
/// [`backward_chain_workspace`].
struct BackwardChainPrep {
    /// Descriptor forward theo tensor id (data trong arena step).
    fwd_descs: Vec<MllTensor>,
    grad_offsets: Vec<usize>,
    grad_raw: Vec<usize>,
    grad_numel: Vec<usize>,
    seed_idx: usize,
    seed_dtype: DType,
    /// `routing[step][slot]`: `Some(true)` đóng góp vào vùng tạm rồi cộng,
    /// `Some(false)` ghi thẳng vào grad của đích, `None` slot trống.
    routing: Vec<[Option<bool>; BACKWARD_SLOTS]>,
    /// Như `grad_zero` của [`BackwardRouting`].
    grad_zero: Vec<bool>,
    /// Kích thước một ô vùng tạm (tensor cộng dồn lớn nhất, căn 64).
    accum_unit: usize,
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

impl BackwardChainPrep {
    /// Offset ô đóng góp của `slot` ở bước `si`: slot phải cộng dồn thứ r
    /// (đếm theo slot tăng dần trong bước) dùng ô r.
    fn contrib_off(&self, si: usize, slot: usize) -> usize {
        let rank = self.routing[si][..slot]
            .iter()
            .filter(|r| **r == Some(true))
            .count();
        rank * self.accum_unit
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

/// `fwd_descs` của [`BackwardChainPrep`]: descriptor forward theo tensor id.
/// # Safety
/// - Như [`backward_chain_prepare`] với `step_base`; hàm chỉ dựng descriptor
///   (không đọc data).
unsafe fn backward_prepare_fwd_descs(
    plan: &mll_core::plan::StepPlan,
    forward_names: &[String],
    planned_by_name: &NameMap<'_, &mll_core::plan::PlannedTensor>,
    binding_by_name: &NameMap<'_, &TensorBinding>,
    step_base: *mut c_void,
) -> Result<Vec<MllTensor>, DispatchError> {
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    let n = forward_names.len();
    // Descriptor forward của mọi tensor (kể cả toán hạng phụ): tensor
    // thiếu trong plan/bindings lỗi trước khi arena grad bị chạm.
    let mut fwd_descs: Vec<MllTensor> = Vec::with_capacity(n);
    for (id, name) in forward_names.iter().enumerate() {
        let desc = desc_for(
            planned_by_name,
            binding_by_name,
            step_base,
            plan.s_step_bytes,
            name,
        )
        .map_err(|e| match e {
            DispatchError::DescriptorInsideArena { detail } => {
                bad(format!("tensor {id} ({name}): {detail}"))
            }
            other => other,
        })?;
        fwd_descs.push(desc);
    }
    Ok(fwd_descs)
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

/// Grad do caller cấp stride sẽ thành đích ghi, nên kiểm đủ luật layout ghi trước byte ghi đầu tiên
/// của chuỗi: stride không âm, chiều kích thước > 1 không stride 0 hay tự chồng, không tràn,
/// view nằm trong lát bump, data căn theo phần tử. Lọt cổng này thì kernel chối giữa chuỗi
/// (ICE-0512) sau khi arena grad đã bị ghi. Luật hàng-chính riêng của matmul ở
/// [`backward_check_matmul_dest`].
fn backward_check_grad_view(
    grad: &MllTensor,
    slice_bytes: usize,
    name: &str,
) -> Result<(), DispatchError> {
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    // `backward_pack_desc` đã chối rank vượt `MLL_MAX_DIMS`.
    let nd = grad.ndim as usize;
    let (shape, stride) = (&grad.shape[..nd], &grad.stride[..nd]);
    // Hàm core đòi span để gắn vị trí nguồn; descriptor của runner không có vị trí nào.
    let no_span = Span {
        start: 0,
        end: 0,
        line: 0,
        col: 0,
    };
    validate_output_layout(no_span, shape, stride).map_err(|e| {
        let why = e.headline();
        bad(format!(
            "grad {name}: shape {shape:?} stride {stride:?}: {why}"
        ))
    })?;
    let (lo, hi) = crate::paged_pool::tensor_byte_range(grad).map_err(|status| {
        bad(format!(
            "grad {name}: malformed descriptor (kernel status {status})"
        ))
    })?;
    if hi - lo > slice_bytes {
        return Err(bad(format!(
            "grad {name}: view spans {} bytes, grad slice holds {slice_bytes}",
            hi - lo
        )));
    }
    let elem = DType::from_code(grad.dtype).map_or(1, DType::size_bytes);
    if hi > lo && !grad.data.addr().is_multiple_of(elem) {
        return Err(bad(format!(
            "grad {name}: data is not aligned to {elem} bytes"
        )));
    }
    Ok(())
}

/// Đích của `mll_matmul_backward` (grad_a, grad_b) chỉ nhận hàng-chính (`matmul_backward.h`):
/// `cols > 1` thì stride cuối 1, `rows > 1` thì stride đầu >= `cols`. Đích rỗng không bị kiểm,
/// như kernel. Lời gọi ở vòng hỏi workspace nên grad cột-chính bị chối typed trước khi arena
/// grad bị ghi.
fn backward_check_matmul_dest(dest: &MllTensor, what: &str) -> Result<(), DispatchError> {
    if dest.ndim != 2 || dest.shape[..2].contains(&0) {
        return Ok(());
    }
    let (rows, cols) = (dest.shape[0], dest.shape[1]);
    let (s0, s1) = (dest.stride[0], dest.stride[1]);
    if (cols <= 1 || s1 == 1) && (rows == 1 || s0 >= cols) {
        return Ok(());
    }
    Err(DispatchError::DescriptorInsideArena {
        detail: format!(
            "matmul backward {what}: shape [{rows}, {cols}] stride [{s0}, {s1}] is not row-major"
        ),
    })
}

/// Vùng grad của [`backward_chain_prepare`]: `grad_base` khác null khi có byte
/// grad, rồi grad của mọi tensor (kể cả toán hạng phụ) qua [`backward_check_grad_view`].
/// # Safety
/// - Như [`backward_chain_prepare`] với `grad_base`; hàm chỉ dựng descriptor
///   (không đọc hay ghi data).
unsafe fn backward_prepare_check_grad_views(
    forward_names: &[String],
    grad_bindings: &[TensorBinding],
    grad_base: *mut c_void,
    grad_offsets: &[usize],
    grad_raw: &[usize],
) -> Result<(), DispatchError> {
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    if grad_raw.iter().any(|&r| r > 0) && grad_base.is_null() {
        return Err(bad("null grad arena".to_string()));
    }
    // Grad lấy stride từ binding còn lát bump chỉ rộng numel*elem: descriptor hỏng hay
    // view vượt lát bị chối ở đây, trước khi arena grad bị ghi.
    for (id, name) in forward_names.iter().enumerate() {
        let grad = backward_grad_desc(grad_base, grad_offsets, grad_bindings, id)?;
        backward_check_grad_view(&grad, grad_raw[id], name)?;
        // Chỉ debug: grad nằm trọn trong lát bump `[offset, offset+raw)` của nó.
        let what = format_args!("grad {name}");
        debug_check_in_region(&grad, grad_base, grad_offsets[id], grad_raw[id], what);
    }
    Ok(())
}

/// Kết quả của [`backward_prepare_routing`].
struct BackwardRouting {
    /// Như `routing` của [`BackwardChainPrep`].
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

/// Số byte scratch kernel lớn nhất mà một bước của chuỗi cần.
/// # Safety
/// - Như [`backward_chain_prepare`] với `grad_base`; `prep` dựng từ chính các
///   tham số này, chỉ `total_needed` chưa có giá trị.
unsafe fn backward_prepare_kernel_scratch(
    prep: &BackwardChainPrep,
    plan: &mll_core::plan::StepPlan,
    backward: &BackwardGraph,
    grad_bindings: &[TensorBinding],
    grad_base: *mut c_void,
) -> Result<usize, DispatchError> {
    // Hỏi workspace kernel bằng đúng hàm *_workspace của từng wrapper, gồm
    // axpy của đường cộng dồn. Descriptor vùng tạm neo trên grad_base
    // (không phải ws): hàm *_workspace không đọc data.
    let mut kernel_needed_max: usize = 0;
    for (si, step) in backward.steps.iter().enumerate() {
        // SAFETY: chế độ hỏi (exec None) chỉ dựng descriptor và gọi hàm
        // *_workspace thuần; descriptor nằm trên stack.
        let needed = unsafe {
            backward_step_call(
                prep,
                si,
                step,
                plan.kernel_path,
                grad_bindings,
                grad_base,
                grad_base,
                None,
            )?
        };
        kernel_needed_max = kernel_needed_max.max(needed);
    }
    Ok(kernel_needed_max)
}

/// Tiền kiểm toàn bộ chuỗi backward, không ghi byte nào: cấu trúc đồ thị,
/// binding, seed, routing cộng dồn, tham số vô hướng của kernel và số byte
/// workspace. `seed_value` vắng thì chỉ kiểm dtype của seed.
/// Mỗi pha nằm ở một hàm `backward_prepare_*`; thứ tự gọi là thứ tự báo lỗi.
/// # Safety
/// - Như [`run_backward_chain`] với `step_base`, `grad_base`; hàm chỉ dựng
///   descriptor và gọi các hàm `*_workspace` (không đọc data).
#[allow(clippy::too_many_arguments)]
unsafe fn backward_chain_prepare(
    plan: &mll_core::plan::StepPlan,
    graph: &Graph,
    backward: &BackwardGraph,
    forward_names: &[String],
    bindings: &[TensorBinding],
    grad_bindings: &[TensorBinding],
    step_base: *mut c_void,
    grad_base: *mut c_void,
    seed_id: TensorId,
    seed_value: Option<f64>,
) -> Result<BackwardChainPrep, DispatchError> {
    let bad = |detail: String| DispatchError::DescriptorInsideArena { detail };
    let n = forward_names.len();
    backward_prepare_check_inputs(graph, backward, grad_bindings, n, seed_id)?;
    let planned_by_name = planned_by_name_first_wins(plan);
    let binding_by_name = binding_by_name_first_wins(bindings);
    // SAFETY: điều kiện của caller trên `step_base` ở tài liệu hàm.
    let fwd_descs = unsafe {
        backward_prepare_fwd_descs(
            plan,
            forward_names,
            &planned_by_name,
            &binding_by_name,
            step_base,
        )?
    };
    let (grad_offsets, grad_raw, grad_numel) = backward_grad_layout(grad_bindings)?;
    backward_prepare_check_grad_bindings(forward_names, &binding_by_name, grad_bindings)?;
    let (seed_idx, seed_dtype) = backward_prepare_seed(grad_bindings, seed_id, seed_value)?;
    // SAFETY: điều kiện của caller trên `grad_base` ở tài liệu hàm.
    unsafe {
        backward_prepare_check_grad_views(
            forward_names,
            grad_bindings,
            grad_base,
            &grad_offsets,
            &grad_raw,
        )?;
    }
    let BackwardRouting {
        routing,
        max_accum_raw,
        max_accum_cells,
        has_matmul,
        grad_zero,
    } = backward_prepare_routing(backward, n, grad_bindings, &grad_raw, seed_idx)?;
    let (accum_unit, cast_off, temp_bytes) = backward_prepare_temp_layout(
        backward,
        grad_bindings,
        &grad_numel,
        max_accum_raw,
        max_accum_cells,
    )?;
    let mut prep = BackwardChainPrep {
        fwd_descs,
        grad_offsets,
        grad_raw,
        grad_numel,
        seed_idx,
        seed_dtype,
        routing,
        grad_zero,
        accum_unit,
        cast_off,
        temp_bytes,
        total_needed: 0,
        has_matmul,
    };
    // SAFETY: như trên với `grad_base`; `prep` vừa dựng từ chính các tham số này.
    let kernel_needed_max = unsafe {
        backward_prepare_kernel_scratch(&prep, plan, backward, grad_bindings, grad_base)?
    };
    prep.total_needed = temp_bytes
        .checked_add(kernel_needed_max)
        .ok_or_else(|| bad("backward workspace size overflow".to_string()))?;
    Ok(prep)
}

/// Phần chung của một lời gọi [`backward_step_call`], truyền cho hàm của từng
/// nhóm op; mọi tham chiếu và con trỏ sống suốt lời gọi.
struct BackwardStepCtx<'a> {
    prep: &'a BackwardChainPrep,
    step: &'a BackwardStep,
    path: KernelPath,
    grad_bindings: &'a [TensorBinding],
    temp_base: *mut c_void,
    exec: Option<BackwardExec<'a>>,
    /// Descriptor grad của `step.out`.
    grad_out: MllTensor,
    /// Đích đã route của slot: grad của tensor đích hoặc ô đóng góp.
    dest: &'a dyn Fn(usize) -> Result<MllTensor, DispatchError>,
    /// Descriptor forward theo tensor id.
    fwd: &'a dyn Fn(TensorId) -> MllTensor,
}

/// Kernel backward của matmul 2-D cho [`backward_step_call`], kèm cast
/// `grad_out` khi autocast.
/// # Safety
/// - Như [`backward_step_call`], với `ctx` dựng từ đúng tham số của lời gọi đó.
unsafe fn backward_matmul_call(
    ctx: &BackwardStepCtx<'_>,
    a: TensorId,
    b: TensorId,
) -> Result<usize, DispatchError> {
    let BackwardStepCtx {
        prep,
        step,
        path,
        grad_bindings,
        temp_base,
        exec,
        grad_out,
        dest,
        fwd,
    } = *ctx;
    let (ga, gb, a, b) = (dest(0)?, dest(1)?, fwd(a), fwd(b));
    backward_check_matmul_dest(&ga, "grad_a")?;
    backward_check_matmul_dest(&gb, "grad_b")?;
    // Autocast: grad_out cast về dtype của a vào ô cast riêng (sau
    // các ô đóng góp), kernel đọc ô đó làm grad_out.
    let cast = matmul_grad_out_cast_dtype(grad_out.dtype, a.dtype, b.dtype);
    let go = match cast {
        Some(dt) => {
            let shape = &grad_bindings[step.out as usize].shape;
            let stride = backward_contiguous_stride(shape);
            let data = (temp_base as *mut u8).wrapping_add(prep.cast_off) as *mut c_void;
            let go = backward_pack_desc(data, dt.code(), shape, &stride)?;
            if exec.is_some() {
                let len = prep.temp_bytes.saturating_sub(prep.cast_off);
                let what = format_args!("backward cast slot");
                debug_check_in_region(&go, temp_base, prep.cast_off, len, what);
            }
            go
        }
        None => grad_out,
    };
    // SAFETY (mọi khối unsafe của hàm): điều kiện ở tài liệu hàm; descriptor nằm
    // trên stack, chế độ hỏi chỉ gọi hàm *_workspace thuần, các đích của một
    // kernel không alias nhau (xem [`backward_step_call`]).
    let needed = match exec {
        None => {
            let mm = unsafe { kernels::mll_matmul_backward_workspace(&ga, &gb, &go, &a, &b) };
            let cv = match (cast, path) {
                (None, _) => 0,
                (Some(_), KernelPath::Ref) => unsafe {
                    kernels::mll_cast_workspace(&go, &grad_out)
                },
                (Some(_), KernelPath::Fast) => unsafe {
                    kernels::mll_cast_avx2_workspace(&go, &grad_out)
                },
            };
            mm.max(cv)
        }
        Some(e) => {
            if cast.is_some() {
                unsafe {
                    dispatch_cast_checked(&go, &grad_out, path, e.forbidden, e.ws, e.ws_bytes)?
                };
            }
            unsafe {
                dispatch_matmul_backward_checked(
                    &ga,
                    &gb,
                    &go,
                    &a,
                    &b,
                    e.forbidden,
                    e.ws,
                    e.ws_bytes,
                )?
            };
            0
        }
    };
    Ok(needed)
}

/// Kernel backward của nhóm norm cho [`backward_step_call`]: rmsnorm, layernorm.
/// # Safety
/// - Như [`backward_step_call`], với `ctx` dựng từ đúng tham số của lời gọi đó.
unsafe fn backward_norm_call(ctx: &BackwardStepCtx<'_>) -> Result<usize, DispatchError> {
    let BackwardStepCtx {
        step,
        exec,
        grad_out,
        dest,
        fwd,
        ..
    } = *ctx;
    // SAFETY (mọi khối unsafe của hàm): điều kiện ở tài liệu hàm; descriptor nằm
    // trên stack, chế độ hỏi chỉ gọi hàm *_workspace thuần, các đích của một
    // kernel không alias nhau (xem [`backward_step_call`]).
    let needed = match step.op {
        ForwardOp::RmsNorm {
            x,
            weight,
            eps_bits,
        } => {
            let gx = dest(0)?;
            let gw = backward_flatten_weight(dest(1)?);
            let (x, w) = (fwd(x), backward_flatten_weight(fwd(weight)));
            let eps = f64::from_bits(eps_bits);
            match exec {
                None => {
                    check_finite_scalar(eps, gx.dtype)?;
                    check_float_scalar(eps, gx.dtype)?;
                    unsafe {
                        kernels::mll_rmsnorm_backward_workspace(&gx, &gw, &grad_out, &x, &w, eps)
                    }
                }
                Some(e) => {
                    unsafe {
                        dispatch_rmsnorm_backward_checked(
                            &gx,
                            &gw,
                            &grad_out,
                            &x,
                            &w,
                            eps,
                            e.forbidden,
                            e.ws,
                            e.ws_bytes,
                        )?
                    };
                    0
                }
            }
        }
        ForwardOp::LayerNorm {
            x,
            weight,
            bias,
            eps_bits,
        } => {
            let gx = dest(0)?;
            let gw = backward_flatten_weight(dest(1)?);
            let gb = backward_flatten_weight(dest(2)?);
            let x = fwd(x);
            let w = backward_flatten_weight(fwd(weight));
            let b = backward_flatten_weight(fwd(bias));
            let eps = f64::from_bits(eps_bits);
            match exec {
                None => {
                    check_finite_scalar(eps, gx.dtype)?;
                    check_float_scalar(eps, gx.dtype)?;
                    unsafe {
                        kernels::mll_layernorm_backward_workspace(
                            &gx, &gw, &gb, &grad_out, &x, &w, &b, eps,
                        )
                    }
                }
                Some(e) => {
                    unsafe {
                        dispatch_layernorm_backward_checked(
                            &gx,
                            &gw,
                            &gb,
                            &grad_out,
                            &x,
                            &w,
                            &b,
                            eps,
                            e.forbidden,
                            e.ws,
                            e.ws_bytes,
                        )?
                    };
                    0
                }
            }
        }
        _ => unreachable!("op outside this group: {:?}", step.op),
    };
    Ok(needed)
}

/// Kernel backward của nhóm op một đầu vào cho [`backward_step_call`]: softmax,
/// silu, gelu, relu, reduce.
/// # Safety
/// - Như [`backward_step_call`], với `ctx` dựng từ đúng tham số của lời gọi đó.
unsafe fn backward_unary_call(ctx: &BackwardStepCtx<'_>) -> Result<usize, DispatchError> {
    let BackwardStepCtx {
        step,
        exec,
        grad_out,
        dest,
        fwd,
        ..
    } = *ctx;
    // SAFETY (mọi khối unsafe của hàm): điều kiện ở tài liệu hàm; descriptor nằm
    // trên stack, chế độ hỏi chỉ gọi hàm *_workspace thuần, các đích của một
    // kernel không alias nhau (xem [`backward_step_call`]).
    let needed = match step.op {
        ForwardOp::SoftmaxLast { x } => {
            let (gx, x) = (dest(0)?, fwd(x));
            match exec {
                None => unsafe { kernels::mll_softmax_backward_workspace(&gx, &grad_out, &x) },
                Some(e) => {
                    unsafe {
                        dispatch_softmax_backward_checked(
                            &gx,
                            &grad_out,
                            &x,
                            e.forbidden,
                            e.ws,
                            e.ws_bytes,
                        )?
                    };
                    0
                }
            }
        }
        ForwardOp::Silu { x } => {
            let (gx, x) = (dest(0)?, fwd(x));
            match exec {
                None => unsafe { kernels::mll_silu_backward_workspace(&gx, &grad_out, &x) },
                Some(e) => {
                    unsafe {
                        dispatch_silu_backward_checked(
                            &gx,
                            &grad_out,
                            &x,
                            e.forbidden,
                            e.ws,
                            e.ws_bytes,
                        )?
                    };
                    0
                }
            }
        }
        ForwardOp::Relu { x } => {
            let (gx, x) = (dest(0)?, fwd(x));
            match exec {
                None => unsafe { kernels::mll_relu_backward_workspace(&gx, &grad_out, &x) },
                Some(e) => {
                    unsafe {
                        dispatch_relu_backward_checked(
                            &gx,
                            &grad_out,
                            &x,
                            e.forbidden,
                            e.ws,
                            e.ws_bytes,
                        )?
                    };
                    0
                }
            }
        }
        ForwardOp::Gelu { x } => {
            let (gx, x) = (dest(0)?, fwd(x));
            match exec {
                None => unsafe { kernels::mll_gelu_backward_workspace(&gx, &grad_out, &x) },
                Some(e) => {
                    unsafe {
                        dispatch_gelu_backward_checked(
                            &gx,
                            &grad_out,
                            &x,
                            e.forbidden,
                            e.ws,
                            e.ws_bytes,
                        )?
                    };
                    0
                }
            }
        }
        ForwardOp::Reduce { kind, x } => {
            let (gx, x) = (dest(0)?, fwd(x));
            match (exec, kind) {
                (None, ReduceGradKind::Sum) => unsafe {
                    kernels::mll_sum_backward_workspace(&gx, &grad_out, &x)
                },
                (None, ReduceGradKind::Mean) => unsafe {
                    kernels::mll_mean_backward_workspace(&gx, &grad_out, &x)
                },
                (None, ReduceGradKind::Max) => unsafe {
                    kernels::mll_max_backward_workspace(&gx, &grad_out, &x)
                },
                (Some(e), kind) => {
                    let run = match kind {
                        ReduceGradKind::Sum => dispatch_sum_backward_checked,
                        ReduceGradKind::Mean => dispatch_mean_backward_checked,
                        ReduceGradKind::Max => dispatch_max_backward_checked,
                    };
                    unsafe { run(&gx, &grad_out, &x, e.forbidden, e.ws, e.ws_bytes)? };
                    0
                }
            }
        }
        _ => unreachable!("op outside this group: {:?}", step.op),
    };
    Ok(needed)
}

/// Kernel backward của binary (add, sub, mul, div) cho [`backward_step_call`].
/// # Safety
/// - Như [`backward_step_call`], với `ctx` dựng từ đúng tham số của lời gọi đó.
unsafe fn backward_binary_call(
    ctx: &BackwardStepCtx<'_>,
    kind: BinaryKind,
    a: TensorId,
    b: TensorId,
) -> Result<usize, DispatchError> {
    let BackwardStepCtx {
        exec,
        grad_out,
        dest,
        fwd,
        ..
    } = *ctx;
    let (ga, gb, a, b) = (dest(0)?, dest(1)?, fwd(a), fwd(b));
    // SAFETY (mọi khối unsafe của hàm): điều kiện ở tài liệu hàm; descriptor nằm
    // trên stack, chế độ hỏi chỉ gọi hàm *_workspace thuần, các đích của một
    // kernel không alias nhau (xem [`backward_step_call`]).
    let needed = match exec {
        None => {
            let query = match kind {
                BinaryKind::Add => kernels::mll_add_backward_workspace,
                BinaryKind::Sub => kernels::mll_sub_backward_workspace,
                BinaryKind::Mul => kernels::mll_mul_backward_workspace,
                BinaryKind::Div => kernels::mll_div_backward_workspace,
                BinaryKind::Max => kernels::mll_maximum_backward_workspace,
                BinaryKind::Min => kernels::mll_minimum_backward_workspace,
            };
            unsafe { query(&ga, &gb, &grad_out, &a, &b) }
        }
        Some(e) => {
            let run = match kind {
                BinaryKind::Add => dispatch_add_backward_checked,
                BinaryKind::Sub => dispatch_sub_backward_checked,
                BinaryKind::Mul => dispatch_mul_backward_checked,
                BinaryKind::Div => dispatch_div_backward_checked,
                BinaryKind::Max => dispatch_maximum_backward_checked,
                BinaryKind::Min => dispatch_minimum_backward_checked,
            };
            unsafe { run(&ga, &gb, &grad_out, &a, &b, e.forbidden, e.ws, e.ws_bytes)? };
            0
        }
    };
    Ok(needed)
}

/// Kernel backward của nhóm op có toán hạng phụ (không nhận gradient) cho
/// [`backward_step_call`]: cross entropy, embedding, masked_fill, rope.
/// # Safety
/// - Như [`backward_step_call`], với `ctx` dựng từ đúng tham số của lời gọi đó.
unsafe fn backward_aux_operand_call(ctx: &BackwardStepCtx<'_>) -> Result<usize, DispatchError> {
    let BackwardStepCtx {
        step,
        exec,
        grad_out,
        dest,
        fwd,
        ..
    } = *ctx;
    // SAFETY (mọi khối unsafe của hàm): điều kiện ở tài liệu hàm; descriptor nằm
    // trên stack, chế độ hỏi chỉ gọi hàm *_workspace thuần, các đích của một
    // kernel không alias nhau (xem [`backward_step_call`]).
    let needed = match step.op {
        ForwardOp::CrossEntropyMean { logits, target } => {
            let (gl, l) = (dest(0)?, fwd(logits));
            let t = backward_flatten_contiguous(fwd(target), "cross entropy target")?;
            match exec {
                None => unsafe {
                    kernels::mll_cross_entropy_backward_workspace(&gl, &grad_out, &l, &t)
                },
                Some(e) => {
                    unsafe {
                        dispatch_cross_entropy_backward_checked(
                            &gl,
                            &grad_out,
                            &l,
                            &t,
                            e.forbidden,
                            e.ws,
                            e.ws_bytes,
                        )?
                    };
                    0
                }
            }
        }
        ForwardOp::Embedding { idx, weight } => {
            let (gw, idx, w) = (dest(0)?, fwd(idx), fwd(weight));
            let idx = vector_idx(idx, &grad_out);
            let go = backward_embedding_grad_out(grad_out, &idx, &w)?;
            match exec {
                None => unsafe { kernels::mll_embedding_backward_workspace(&gw, &go, &idx, &w) },
                Some(e) => {
                    unsafe {
                        dispatch_embedding_backward_checked(
                            &gw,
                            &go,
                            &idx,
                            &w,
                            e.forbidden,
                            e.ws,
                            e.ws_bytes,
                        )?
                    };
                    0
                }
            }
        }
        ForwardOp::MaskedFill { x, mask } => {
            let (gx, x, m) = (dest(0)?, fwd(x), fwd(mask));
            match exec {
                None => unsafe {
                    kernels::mll_masked_fill_backward_workspace(&gx, &grad_out, &x, &m)
                },
                Some(e) => {
                    unsafe {
                        dispatch_masked_fill_backward_checked(
                            &gx,
                            &grad_out,
                            &x,
                            &m,
                            e.forbidden,
                            e.ws,
                            e.ws_bytes,
                        )?
                    };
                    0
                }
            }
        }
        ForwardOp::Rope { x, cos, sin, heads } => {
            let gx = rope_head_view(&dest(0)?, heads, heads)?;
            let grad_out = rope_head_view(&grad_out, heads, heads)?;
            let x = rope_head_view(&fwd(x), heads, heads)?;
            let c = rope_head_view(&fwd(cos), heads, 1)?;
            let s = rope_head_view(&fwd(sin), heads, 1)?;
            match exec {
                None => unsafe { kernels::mll_rope_backward_workspace(&gx, &grad_out, &x, &c, &s) },
                Some(e) => {
                    unsafe {
                        dispatch_rope_backward_checked(
                            &gx,
                            &grad_out,
                            &x,
                            &c,
                            &s,
                            e.forbidden,
                            e.ws,
                            e.ws_bytes,
                        )?
                    };
                    0
                }
            }
        }
        _ => unreachable!("op outside this group: {:?}", step.op),
    };
    Ok(needed)
}

/// Kernel backward của dense attention cho [`backward_step_call`].
/// # Safety
/// - Như [`backward_step_call`], với `ctx` dựng từ đúng tham số của lời gọi đó.
unsafe fn backward_dense_attn_call(
    ctx: &BackwardStepCtx<'_>,
    q: TensorId,
    k: TensorId,
    v: TensorId,
    scale_bits: u64,
    is_causal: bool,
) -> Result<usize, DispatchError> {
    let BackwardStepCtx {
        path,
        exec,
        grad_out,
        dest,
        fwd,
        ..
    } = *ctx;
    let (gq, gk, gv) = (dest(0)?, dest(1)?, dest(2)?);
    let (q, k, v) = (fwd(q), fwd(k), fwd(v));
    let scale = f64::from_bits(scale_bits);
    // SAFETY (mọi khối unsafe của hàm): điều kiện ở tài liệu hàm; descriptor nằm
    // trên stack, chế độ hỏi chỉ gọi hàm *_workspace thuần, các đích của một
    // kernel không alias nhau (xem [`backward_step_call`]).
    let needed = match exec {
        None => {
            check_float_scalar(scale, gq.dtype)?;
            unsafe {
                dense_attention_backward_workspace_for(path, &gq, &gk, &gv, &grad_out, &q, &k, &v)
            }
        }
        Some(e) => {
            // Lane theo `plan.kernel_path` như forward.
            unsafe {
                dispatch_dense_attention_backward_lane_checked(
                    &gq,
                    &gk,
                    &gv,
                    &grad_out,
                    &q,
                    &k,
                    &v,
                    scale,
                    i32::from(is_causal),
                    path,
                    e.forbidden,
                    e.ws,
                    e.ws_bytes,
                )?
            };
            0
        }
    };
    Ok(needed)
}

/// Kernel backward của nhóm op chỉ cần `grad_out` cho [`backward_step_call`]:
/// copy, cast, scale.
/// # Safety
/// - Như [`backward_step_call`], với `ctx` dựng từ đúng tham số của lời gọi đó.
unsafe fn backward_copy_cast_scale_call(ctx: &BackwardStepCtx<'_>) -> Result<usize, DispatchError> {
    let BackwardStepCtx {
        step,
        path,
        exec,
        grad_out,
        dest,
        ..
    } = *ctx;
    // SAFETY (mọi khối unsafe của hàm): điều kiện ở tài liệu hàm; descriptor nằm
    // trên stack, chế độ hỏi chỉ gọi hàm *_workspace thuần, các đích của một
    // kernel không alias nhau (xem [`backward_step_call`]).
    let needed = match step.op {
        ForwardOp::Identity { .. } => {
            let gx = dest(0)?;
            match exec {
                None => unsafe { kernels::mll_copy_workspace(&gx, &grad_out) },
                Some(e) => {
                    unsafe {
                        dispatch_copy_checked(&gx, &grad_out, e.forbidden, e.ws, e.ws_bytes)?
                    };
                    0
                }
            }
        }
        ForwardOp::Cast { .. } => {
            // grad_out (dtype của out) cast về dtype của x.
            let gx = dest(0)?;
            match (exec, path) {
                (None, KernelPath::Ref) => unsafe { kernels::mll_cast_workspace(&gx, &grad_out) },
                (None, KernelPath::Fast) => unsafe {
                    kernels::mll_cast_avx2_workspace(&gx, &grad_out)
                },
                (Some(e), path) => {
                    unsafe {
                        dispatch_cast_checked(&gx, &grad_out, path, e.forbidden, e.ws, e.ws_bytes)?
                    };
                    0
                }
            }
        }
        ForwardOp::Scale { alpha_bits, .. } => {
            let gx = dest(0)?;
            let alpha = f64::from_bits(alpha_bits);
            match (exec, path) {
                (None, path) => {
                    check_float_scalar(alpha, gx.dtype)?;
                    match path {
                        KernelPath::Ref => unsafe {
                            kernels::mll_scale_workspace(&gx, &grad_out, alpha)
                        },
                        KernelPath::Fast => unsafe {
                            kernels::mll_scale_avx2_workspace(&gx, &grad_out, alpha)
                        },
                    }
                }
                (Some(e), path) => {
                    unsafe {
                        dispatch_scale_checked(
                            &gx,
                            &grad_out,
                            alpha,
                            path,
                            e.forbidden,
                            e.ws,
                            e.ws_bytes,
                        )?
                    };
                    0
                }
            }
        }
        _ => unreachable!("op outside this group: {:?}", step.op),
    };
    Ok(needed)
}

/// Một bước backward: kernel của op rồi cộng dồn các slot đi qua vùng tạm
/// (`grad += 1.0 · contrib` tại chỗ qua [`dispatch_axpy_checked`]), slot
/// theo thứ tự 0, 1, 2.
/// Lời gọi kernel của op nằm ở hàm `backward_*_call` của nhóm op đó.
/// `exec` vắng: không gọi kernel, trả số byte scratch lớn nhất mà các lời
/// gọi của bước cần, sau khi kiểm tham số vô hướng như wrapper. `exec` có:
/// chạy và trả 0.
/// # Safety
/// - `prep` là kết quả của [`backward_chain_prepare`] cho đúng chuỗi này;
///   `step` là `backward.steps[si]`.
/// - Khi `exec` có: điều kiện của [`run_backward_chain`]; `temp_base` trỏ
///   vùng tạm đã kiểm đủ `prep.temp_bytes`, `exec.ws` là phần scratch phía
///   sau vùng tạm.
#[allow(clippy::too_many_arguments)]
unsafe fn backward_step_call(
    prep: &BackwardChainPrep,
    si: usize,
    step: &BackwardStep,
    path: KernelPath,
    grad_bindings: &[TensorBinding],
    grad_base: *mut c_void,
    temp_base: *mut c_void,
    exec: Option<BackwardExec<'_>>,
) -> Result<usize, DispatchError> {
    let grad_out = backward_grad_desc(
        grad_base,
        &prep.grad_offsets,
        grad_bindings,
        step.out as usize,
    )?;
    let inputs = step.op.inputs();
    let routing = prep.routing[si];
    // Ô đóng góp trong vùng tạm. Chỉ debug và chỉ ở chế độ chạy: ô nằm trọn trong
    // `[temp_base, temp_base + temp_bytes)` (chế độ hỏi neo ô trên grad_base).
    let temp = |slot: usize, binding: &TensorBinding| -> Result<MllTensor, DispatchError> {
        let off = prep.contrib_off(si, slot);
        let desc = backward_temp_desc(temp_base, off, binding)?;
        if exec.is_some() {
            let len = prep.accum_unit.min(prep.temp_bytes.saturating_sub(off));
            let what = format_args!("backward temp slot {slot}");
            debug_check_in_region(&desc, temp_base, off, len, what);
        }
        Ok(desc)
    };
    let dest = |slot: usize| -> Result<MllTensor, DispatchError> {
        match (routing[slot], inputs.get(slot)) {
            (Some(true), Some(&t)) => temp(slot, &grad_bindings[t as usize]),
            (Some(false), Some(&t)) => {
                backward_grad_desc(grad_base, &prep.grad_offsets, grad_bindings, t as usize)
            }
            _ => Err(DispatchError::DescriptorInsideArena {
                detail: format!(
                    "backward step {} slot {slot} has no routed destination",
                    step.index
                ),
            }),
        }
    };
    let fwd = |id: TensorId| prep.fwd_descs[id as usize];
    let ctx = BackwardStepCtx {
        prep,
        step,
        path,
        grad_bindings,
        temp_base,
        exec,
        grad_out,
        dest: &dest,
        fwd: &fwd,
    };
    // SAFETY (mọi khối unsafe của hàm): descriptor do runner dựng trên
    // stack theo binding của caller; chế độ hỏi chỉ gọi hàm *_workspace
    // thuần, chế độ chạy theo điều kiện ở tài liệu hàm. Đích đã route qua
    // grad/vùng tạm nên các đích của một kernel không alias nhau kể cả khi
    // một tensor ở nhiều slot. `ctx` dựng từ chính tham số của hàm này.
    let mut needed = match step.op {
        ForwardOp::Matmul2D { a, b } => unsafe { backward_matmul_call(&ctx, a, b)? },
        ForwardOp::RmsNorm { .. } | ForwardOp::LayerNorm { .. } => unsafe {
            backward_norm_call(&ctx)?
        },
        ForwardOp::SoftmaxLast { .. }
        | ForwardOp::Silu { .. }
        | ForwardOp::Gelu { .. }
        | ForwardOp::Relu { .. }
        | ForwardOp::Reduce { .. } => unsafe { backward_unary_call(&ctx)? },
        ForwardOp::Binary { kind, a, b } => unsafe { backward_binary_call(&ctx, kind, a, b)? },
        ForwardOp::CrossEntropyMean { .. }
        | ForwardOp::Embedding { .. }
        | ForwardOp::MaskedFill { .. }
        | ForwardOp::Rope { .. } => unsafe { backward_aux_operand_call(&ctx)? },
        ForwardOp::DenseAttn {
            q,
            k,
            v,
            scale_bits,
            is_causal,
        } => unsafe { backward_dense_attn_call(&ctx, q, k, v, scale_bits, is_causal)? },
        ForwardOp::Identity { .. } | ForwardOp::Cast { .. } | ForwardOp::Scale { .. } => unsafe {
            backward_copy_cast_scale_call(&ctx)?
        },
        ForwardOp::Opaque { kind, .. } => {
            return Err(DispatchError::BackwardUnsupported {
                op: format!("{kind} (no backward kernel)"),
            });
        }
    };
    for (slot, route) in routing.iter().enumerate() {
        if *route != Some(true) {
            continue;
        }
        let target = &grad_bindings[inputs[slot] as usize];
        let contrib = temp(slot, target)?;
        let grad = backward_grad_desc(
            grad_base,
            &prep.grad_offsets,
            grad_bindings,
            inputs[slot] as usize,
        )?;
        // Đích số thực đã tiền kiểm ở backward_chain_prepare; 1.0 · x là
        // phép đúng nên kết quả trùng bit với add.
        match exec {
            None => {
                check_float_scalar(1.0, grad.dtype)?;
                let axpy = match path {
                    KernelPath::Ref => unsafe { kernels::mll_axpy_workspace(&grad, &contrib, 1.0) },
                    KernelPath::Fast => unsafe {
                        kernels::mll_axpy_avx2_workspace(&grad, &contrib, 1.0)
                    },
                };
                needed = needed.max(axpy);
            }
            Some(e) => unsafe {
                dispatch_axpy_checked(&grad, &contrib, 1.0, path, e.forbidden, e.ws, e.ws_bytes)?;
            },
        }
    }
    Ok(needed)
}

/// Số byte `ws` chính xác mà [`run_backward_chain`] cần cho cùng đối số:
/// vùng tạm cộng dồn (số slot phải cộng dồn lớn nhất trong một bước nhân
/// tensor cộng dồn lớn nhất căn 64; 0 khi không có cộng dồn), ô cast
/// grad_out của matmul autocast (căn 64; 0 khi không cần), cộng scratch
/// kernel lớn nhất (gồm axpy cộng dồn). Chạy đúng tiền kiểm của runner
/// (cùng lỗi typed, kể cả `BackwardUnsupported` khi đích số nguyên phải
/// cộng dồn), không chạm dữ liệu, không cần BLAS. Thiếu dù 1
/// byte thì runner trả [`DispatchError::WorkspaceTooSmall`] với `needed`
/// bằng giá trị này. Seed chỉ được kiểm dtype (giá trị seed thuộc runner).
/// # Safety
/// - Như [`run_backward_chain`] với `plan`, `graph`, `backward`,
///   `forward_names`, `bindings`, `grad_bindings`, `step_base`, `grad_base`;
///   không vùng nào bị đọc hay ghi.
#[allow(clippy::too_many_arguments)]
pub unsafe fn backward_chain_workspace(
    plan: &mll_core::plan::StepPlan,
    graph: &Graph,
    backward: &BackwardGraph,
    forward_names: &[String],
    bindings: &[TensorBinding],
    grad_bindings: &[TensorBinding],
    step_base: *mut c_void,
    grad_base: *mut c_void,
    seed_id: TensorId,
) -> Result<usize, DispatchError> {
    // SAFETY: điều kiện của caller ở tài liệu hàm.
    let prep = unsafe {
        backward_chain_prepare(
            plan,
            graph,
            backward,
            forward_names,
            bindings,
            grad_bindings,
            step_base,
            grad_base,
            seed_id,
            None,
        )?
    };
    Ok(prep.total_needed)
}

/// Chạy chuỗi backward của một đồ thị bước: xoá 0 phần arena grad cần thiết,
/// ghi seed, rồi chạy các bước của `backward` theo thứ tự đã sinh.
///
/// Ánh xạ `ForwardOp` → wrapper backward (descriptor toán hạng phụ lấy từ
/// binding forward; toán hạng phụ không có vùng tạm, không nhận grad, vùng
/// grad của chúng vẫn được zero):
/// - `Matmul2D`, `Binary` → [`dispatch_matmul_backward_checked`],
///   [`dispatch_add_backward_checked`] / `sub` / `mul` / `div` /
///   `maximum` / `minimum`. `Matmul2D`
///   có `grad_out` f32 và `a`, `b` cùng bf16 hoặc cùng f16 (bản copy
///   autocast): `grad_out` cast về dtype của `a` vào ô cast của vùng tạm
///   qua [`dispatch_cast_checked`] theo `plan.kernel_path`, kernel đọc ô đó.
/// - `RmsNorm`, `LayerNorm` → [`dispatch_rmsnorm_backward_checked`],
///   [`dispatch_layernorm_backward_checked`] với `eps =
///   f64::from_bits(eps_bits)`; weight, bias và grad của chúng chuyển về
///   1-D `[D]` tại điểm gọi.
/// - `SoftmaxLast`, `Silu`, `Gelu`, `Relu`, `Reduce` → wrapper backward một đầu ra
///   (`sum`/`mean`/`max` theo `kind`).
/// - `Embedding` → [`dispatch_embedding_backward_checked`]; `grad_out`
///   phẳng `[r, c·D]` chuyển về `idx.shape + [D]`.
/// - `MaskedFill`, `Rope` → wrapper backward với `mask`, `cos`/`sin` là toán
///   hạng phụ.
/// - `DenseAttn` → [`dispatch_dense_attention_backward_lane_checked`] theo
///   `plan.kernel_path` (lane nhanh AVX2 cho f32; không lane nào gọi
///   BLAS).
/// - `CrossEntropyMean` → [`dispatch_cross_entropy_backward_checked`],
///   `target` chuyển về 1-D.
/// - `Identity` → [`dispatch_copy_checked`] (grad_x nhận grad_out);
///   `Cast` → [`dispatch_cast_checked`] (grad_out cast về dtype của x);
///   `Scale` → [`dispatch_scale_checked`] (alpha · grad_out). Cast và Scale
///   theo `plan.kernel_path` như runner forward.
/// - `Opaque` → [`DispatchError::BackwardUnsupported`] ở tiền kiểm.
///
/// Thứ tự thực thi và cộng dồn: [`verify_backward_order`] chạy trước tiên
/// (lỗi của core ánh xạ sang [`DispatchError::DescriptorInsideArena`]).
/// Các bước chạy theo đúng thứ tự `backward.steps`, KHÔNG theo nhóm
/// `contributions_by_target`: grad của tensor trung gian phải cộng đủ từ
/// mọi bước phía sau nó trước khi bước sinh ra nó đọc làm `grad_out`.
/// Trong từng đích, thứ tự cộng là theo bước rồi theo slot: đóng góp đầu
/// tiên chạm một đích (chưa có seed) ghi thẳng vào grad của đích; đóng góp
/// sau tính vào ô đóng góp trong vùng tạm rồi cộng tại chỗ
/// `grad += 1.0 · contrib` qua [`dispatch_axpy_checked`] theo
/// `plan.kernel_path` (không có ô tổng). `1.0 · x` là phép đúng, không FMA,
/// nên kết quả trùng bit với `add`. Chỉ đích số thực (f64, f32, bf16, f16)
/// được cộng dồn; đích số nguyên cần cộng dồn là
/// [`DispatchError::BackwardUnsupported`] (`"grad accumulation for dtype
/// <tên>"`) ở tiền kiểm, vì không kernel backward nào ghép được hai nhánh
/// grad số nguyên.
///
/// Seed: mỗi tensor có một lát raw trong arena grad (bump offset theo
/// `tensor_id` tăng dần từ `grad_bindings`, căn 64). Lát được xoá 0 trừ khi
/// lần chạm đầu tiên của nó là một kernel ghi thẳng (kernel backward ghi đủ
/// mọi phần tử và không đọc nội dung cũ), nên khi chuỗi chạy xong nội dung
/// arena trùng bit với khi xoá toàn bộ. Sau đó `seed_value` ghi vào **phần tử đầu tiên** của grad của `seed_id`
/// theo dtype của `grad_bindings[seed_id]`: chỉ `f64`, `f32` (qua cổng độ
/// lớn) và `i64`; dtype khác là [`DispatchError::BackwardUnsupported`].
///
/// Workspace: `ws` gồm vùng tạm cộng dồn rồi scratch kernel. Vùng tạm có
/// số ô bằng số slot phải cộng dồn lớn nhất trong một bước, mỗi ô bằng
/// tensor cộng dồn lớn nhất căn 64; slot phải cộng dồn thứ r của bước dùng
/// ô r. Sau các ô đóng góp là ô cast grad_out của matmul autocast (grad_out
/// đã cast lớn nhất, căn 64), chỉ có khi chuỗi có matmul cần cast, nên không
/// trùng ô đóng góp nào của cùng bước. Không có cả hai thì vùng tạm là 0
/// byte. Tổng chính
/// xác là [`backward_chain_workspace`]; thiếu hoặc lệch căn là
/// [`DispatchError::WorkspaceTooSmall`].
///
/// Mọi lỗi cấu trúc, seed, tham số vô hướng và workspace được trả ở tiền
/// kiểm, trước khi chạm arena grad. Gồm cả descriptor hỏng:
/// binding forward stride âm, dtype lạ hoặc tràn; grad
/// binding stride âm, stride 0 ở chiều > 1, tự chồng, tràn, vượt lát hay
/// lệch căn; grad_a/grad_b của matmul không hàng-chính. Tất cả là
/// [`DispatchError::DescriptorInsideArena`], không ICE.
///
/// Cổng BLAS ([`require_blas_ready`]) chỉ chạy khi chuỗi có bước `Matmul2D`
/// (chỉ `mll_matmul_backward` gọi cblas; header backward của các kernel còn lại,
/// kể cả `dense_attention_bwd`, chỉ dùng libm), sau tiền kiểm và trước khi
/// ghi arena grad.
///
/// Lỗi giữa chuỗi (kernel trả mã) dừng ngay tại bước đó; grad của các
/// bước đã chạy trước giữ nguyên (không rollback), còn lát chưa được xoá và
/// chưa được ghi giữ nội dung cũ: caller không đọc arena grad sau lỗi.
/// # Safety
/// - `step_base` trỏ vùng hợp lệ chứa ít nhất `plan.s_step_bytes` suốt
///   lời gọi; `grad_base` trỏ vùng hợp lệ chứa toàn bộ arena grad theo
///   bump căn 64 ở trên; `ws` (khi cần) đủ `ws_bytes`, căn `MLL_WS_ALIGN`,
///   không giao cả hai arena; ba vùng không bị tác nhân khác ghi trong
///   lúc gọi. Mọi binding (forward và grad) mô tả đúng
///   shape/stride/dtype của tensor tương ứng trong `plan`, gồm khoảng
///   `[lo, hi)` hợp lệ và căn theo kích thước phần tử; grad
///   binding của mỗi tensor phải cùng shape/dtype với forward binding
///   cùng tên.
/// - `forward_names[tensor_id]` là tên tensor trong `plan`/`bindings`;
///   `grad_bindings[tensor_id]` theo cùng chỉ số. Mọi tensor được nêu
///   tên đều phải có trong `plan.tensors` và `bindings`.
/// - `forbidden_ranges` phải gồm cả arena `step`, arena grad và pool KV
///   của phiên.
/// - Các cấu trúc `plan`/`graph`/`backward`/bindings sống suốt lời gọi;
///   descriptor do runner dựng nằm trên stack của runner.
#[allow(clippy::too_many_arguments)]
pub unsafe fn run_backward_chain(
    plan: &mll_core::plan::StepPlan,
    graph: &Graph,
    backward: &BackwardGraph,
    forward_names: &[String],
    bindings: &[TensorBinding],
    grad_bindings: &[TensorBinding],
    step_base: *mut c_void,
    grad_base: *mut c_void,
    seed_id: TensorId,
    seed_value: f64,
    forbidden_ranges: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    // SAFETY: điều kiện của caller ở tài liệu hàm; tiền kiểm không ghi byte nào.
    let chain = unsafe {
        BackwardChain::new(
            plan,
            graph,
            backward,
            forward_names,
            bindings,
            grad_bindings,
            step_base,
            grad_base,
            seed_id,
            seed_value,
        )?
    };
    // SAFETY: cùng điều kiện; chuỗi vừa tiền kiểm cho đúng các đối số này.
    unsafe { chain.run(forbidden_ranges, ws, ws_bytes) }
}

/// Chuỗi backward đã tiền kiểm cho đúng một plan, một bộ binding và hai arena.
/// [`BackwardChain::run`] chạy lại nhiều lần (mỗi bước huấn luyện một lần) mà
/// không dựng lại bảng tra, descriptor, routing hay hỏi workspace.
pub struct BackwardChain<'a> {
    prep: BackwardChainPrep,
    plan: &'a mll_core::plan::StepPlan,
    backward: &'a BackwardGraph,
    grad_bindings: &'a [TensorBinding],
    grad_base: *mut c_void,
    seed_value: f64,
}

impl<'a> BackwardChain<'a> {
    /// Tiền kiểm của [`run_backward_chain`]; không ghi byte nào.
    /// # Safety
    /// Như [`run_backward_chain`] với `step_base` và `grad_base`; hai arena giữ
    /// nguyên địa chỉ suốt đời giá trị trả về.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        plan: &'a mll_core::plan::StepPlan,
        graph: &Graph,
        backward: &'a BackwardGraph,
        forward_names: &[String],
        bindings: &[TensorBinding],
        grad_bindings: &'a [TensorBinding],
        step_base: *mut c_void,
        grad_base: *mut c_void,
        seed_id: TensorId,
        seed_value: f64,
    ) -> Result<Self, DispatchError> {
        // SAFETY: điều kiện của caller ở tài liệu hàm.
        let prep = unsafe {
            backward_chain_prepare(
                plan,
                graph,
                backward,
                forward_names,
                bindings,
                grad_bindings,
                step_base,
                grad_base,
                seed_id,
                Some(seed_value),
            )?
        };
        Ok(Self {
            prep,
            plan,
            backward,
            grad_bindings,
            grad_base,
            seed_value,
        })
    }

    /// Xoá 0 các lát grad theo `grad_zero`, ghi seed rồi chạy các bước của chuỗi.
    /// # Safety
    /// Như [`run_backward_chain`] với `forbidden_ranges`, `ws` và `ws_bytes`; hai
    /// arena của [`BackwardChain::new`] còn sống và không bị tác nhân khác ghi.
    pub unsafe fn run(
        &self,
        forbidden_ranges: &[(usize, usize)],
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> Result<(), DispatchError> {
        let total_needed = self.prep.total_needed;
        if total_needed > 0
            && (ws.is_null()
                || ws_bytes < total_needed
                || !(ws as usize).is_multiple_of(crate::ffi::MLL_WS_ALIGN))
        {
            return Err(DispatchError::WorkspaceTooSmall {
                needed: total_needed,
                provided: ws_bytes,
            });
        }
        // Cổng BLAS chỉ khi kernel backward thực dùng cblas (xem tài liệu hàm);
        // chạy trước mọi byte ghi vào arena grad.
        if self.prep.has_matmul {
            require_blas_ready()?;
        }
        // Zero lát raw của slot không kernel nào ghi đè trước (xem `grad_zero`),
        // rồi ghi seed vào phần tử đầu của tensor đích.
        for (id, &raw) in self.prep.grad_raw.iter().enumerate() {
            if raw > 0 && self.prep.grad_zero[id] {
                // SAFETY: điều kiện trên `grad_base` ở tài liệu hàm; lát
                // [offset, offset+raw) nằm trong bump đã tính checked.
                unsafe {
                    (self.grad_base as *mut u8)
                        .add(self.prep.grad_offsets[id])
                        .write_bytes(0, raw);
                }
            }
        }
        let seed_idx = self.prep.seed_idx;
        if self.prep.grad_numel[seed_idx] > 0 {
            // SAFETY: lát seed vừa zero ở trên, đủ một phần tử theo dtype
            // đã tiền kiểm; căn 64 của offset bảo đảm căn phần tử.
            unsafe {
                let ptr = (self.grad_base as *mut u8).add(self.prep.grad_offsets[seed_idx]);
                match self.prep.seed_dtype {
                    DType::F64 => *(ptr as *mut f64) = self.seed_value,
                    DType::F32 => *(ptr as *mut f32) = self.seed_value as f32,
                    DType::I64 => *(ptr as *mut i64) = self.seed_value as i64,
                    _ => unreachable!("seed dtype checked above"),
                }
            }
        }
        // Phần scratch kernel nằm ngay sau vùng tạm cộng dồn.
        let temp_bytes = self.prep.temp_bytes;
        let kernel_ws = if temp_bytes > 0 {
            // SAFETY: temp_bytes là bội 64 và ws đã tiền kiểm đủ + căn 64
            // khi total_needed > 0 ở trên.
            unsafe { (ws as *mut u8).add(temp_bytes) as *mut c_void }
        } else {
            ws
        };
        let exec = BackwardExec {
            forbidden: forbidden_ranges,
            ws: kernel_ws,
            ws_bytes: ws_bytes.saturating_sub(temp_bytes),
        };
        for (si, step) in self.backward.steps.iter().enumerate() {
            // SAFETY: điều kiện của hàm này ở tài liệu trên; vùng tạm [ws,
            // ws+temp_bytes) đã kiểm đủ, scratch kernel nằm sau nó.
            unsafe {
                backward_step_call(
                    &self.prep,
                    si,
                    step,
                    self.plan.kernel_path,
                    self.grad_bindings,
                    self.grad_base,
                    ws,
                    Some(exec),
                )?;
            }
        }
        Ok(())
    }
}

/// `(ptr, len, owned)` mà [`ensure_scratch`] trả về.
type ScratchRegion = (*mut c_void, usize, Option<(*mut u8, Layout)>);

/// Scratch tự cấp cho [`run_step`] khi caller truyền workspace rỗng
/// (null/0); fast matmul cần workspace thật. Khi caller cấp ws
/// thì dùng nguyên ws đó. Buffer sống tới cuối lời gọi runner; căn
/// `MLL_WS_ALIGN`; cấp phát thất bại trả
/// `WorkspaceTooSmall { needed: size, provided: 0 }` thay vì deref null.
///
/// Kích thước tự cấp là đúng `floor` (sàn 0 thì ws null, không cấp).
/// Cỡ cố định 1 MiB không đủ: các đường
/// cần workspace lớn hơn 1 MiB tồn tại thật (temp-out autocast của matmul
/// lớn cộng với workspace kernel phía sau nó; workspace matmul fast theo
/// số luồng của executor; workspace của dense_attention; workspace
/// paged_attention/paged_kv_write tăng theo số token).
/// Caller tính `floor` bằng [`scratch_floor_for_plan`].
/// Trả `(ptr, len, owned)` trong đó `owned` là `Some((ptr, layout))` khi
/// hàm này đã cấp phát (caller phải dealloc đúng cặp đó khi xong),
/// `None` khi dùng ws của caller.
/// # Safety
/// - Không có. Hàm chỉ cấp phát; con trỏ trả về chỉ được dùng theo hợp
///   đồng của runner gọi nó (workspace cho kernel trong suốt lời gọi).
fn ensure_scratch(
    ws: *mut c_void,
    ws_bytes: usize,
    floor: usize,
) -> Result<ScratchRegion, DispatchError> {
    if !ws.is_null() && ws_bytes != 0 {
        return Ok((ws, ws_bytes, None));
    }
    let size = auto_scratch_size(floor);
    // Sàn 0: không op nào của plan cần workspace (mọi `*_workspace` khác
    // matmul, dense_attention, paged bằng 0 ở cả hai lane), nên chạy với ws
    // null như kernel cho phép khi need = 0. Không cấp vùng cỡ 0
    // (`alloc_zeroed` với cỡ 0 là hành vi không xác định).
    if size == 0 {
        return Ok((std::ptr::null_mut(), 0, None));
    }
    let layout = Layout::from_size_align(size, crate::ffi::MLL_WS_ALIGN).map_err(|_| {
        DispatchError::WorkspaceTooSmall {
            needed: size,
            provided: 0,
        }
    })?;
    // SAFETY: layout hợp lệ (size>0, align lũy thừa 2 <= isize::MAX).
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        return Err(DispatchError::WorkspaceTooSmall {
            needed: size,
            provided: 0,
        });
    }
    Ok((ptr as *mut c_void, size, Some((ptr, layout))))
}

/// Cỡ scratch tự cấp của [`ensure_scratch`] khi sàn của plan là `floor`:
/// đúng `floor`. Sàn đủ cho
/// mọi op mà runner chạy: `scratch_floor_for_plan` hỏi mọi op có workspace
/// khác 0 (matmul kể cả temp-out autocast, dense_attention theo lane,
/// paged_attention/paged_kv_write), các op còn lại có `*_workspace` bằng 0
/// ở cả hai lane, và đường cặp BLAS chỉ chạy khi workspace bằng 0. Nhờ vậy
/// cỡ cấp bằng đúng cỡ mà driver tính vào ngân sách. Chỉ một chỗ giữ công
/// thức này.
fn auto_scratch_size(floor: usize) -> usize {
    floor
}

/// Số byte scratch mà [`run_step`] tự cấp cho `plan` khi nhận `ws` null
/// (hoặc `ws_bytes` 0) với cùng `bindings`, `step_base`, `pool`. Driver
/// của vòng lặp cấp một vùng căn `MLL_WS_ALIGN` đúng cỡ này một lần trước
/// vòng và truyền vào mọi bước thay cho việc runner cấp, xóa và trả mỗi
/// bước.
///
/// # Safety
/// - Như [`run_step`] với cùng tham số: `step_base` trỏ vùng hợp lệ chứa
///   ít nhất `plan.s_step_bytes`; mọi binding mô tả đúng buffer. Hàm chỉ
///   dựng descriptor và hỏi workspace, không đọc data.
pub unsafe fn run_step_scratch_bytes(
    plan: &mll_core::plan::StepPlan,
    bindings: &[TensorBinding],
    step_base: *mut c_void,
    pool: Option<&PoolMemory>,
) -> usize {
    // SAFETY: điều kiện của hàm này.
    auto_scratch_size(unsafe { scratch_floor_for_plan(plan, bindings, step_base, pool) })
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

/// Sàn của các matmul cho [`scratch_floor_for_plan`]: lớn nhất trên nhu cầu
/// từng call (workspace kernel theo route, cộng temp-out autocast).
/// # Safety
/// - Như [`run_step_scratch_bytes`]; `planned_by_name` và `desc` dựng từ đúng
///   tham số của lời gọi đó.
unsafe fn scratch_floor_matmul(
    plan: &mll_core::plan::StepPlan,
    planned_by_name: &NameMap<'_, &mll_core::plan::PlannedTensor>,
    desc: &dyn Fn(&str) -> Result<MllTensor, DispatchError>,
) -> usize {
    let mut floor: usize = 0;
    for call in &plan.matmuls {
        let Ok(a) = desc(&call.a) else { continue };
        let Ok(b) = desc(&call.b) else { continue };
        let Ok(out) = desc(&call.out) else { continue };
        let autocast_dest = autocast_dest_for_call(plan, call, planned_by_name);
        // Khi autocast đang hoạt động, kernel sẽ chạy với
        // out tạm ở dtype đích — truy vấn workspace bằng descriptor
        // out GỐC (f32) với toán hạng đã cast (nửa) trả 0 vì dtype
        // lệch nhau, khiến sàn bị đánh giá thiếu. Truy vấn bằng
        // descriptor tạm đúng hình dạng kernel sẽ nhận.
        let mut out_for_query = out;
        if let Some(dest) = autocast_dest {
            out_for_query.dtype = dest.code();
        }
        // SAFETY: descriptor vừa dựng qua desc_for từ chính plan/bindings
        // của lời gọi này; workspace query không đọc data.
        let ws_q = unsafe {
            match call.route {
                mll_core::plan::types::MatmulRoute::Blas => {
                    kernels::mll_matmul_workspace(&out_for_query, &a, &b)
                }
                mll_core::plan::types::MatmulRoute::Own
                | mll_core::plan::types::MatmulRoute::OwnBatched => {
                    // Truy vấn đúng như dispatch_matmul_fast_checked:
                    // có executor thì workspace theo số luồng của ctx
                    // (lớn hơn bản đơn luồng), không thì bản không ctx.
                    ensure_matmul_avx2_executor_once();
                    fast_matmul_workspace(matmul_avx2_executor(), &out_for_query, &a, &b)
                }
            }
        };
        let need = matmul_need_with_autocast_temp(ws_q, &out, autocast_dest);
        floor = floor.max(need);
    }
    floor
}

/// Sàn của các dense_attention cho [`scratch_floor_for_plan`] (workspace truy
/// vấn theo lane của plan).
/// # Safety
/// - Như [`run_step_scratch_bytes`]; `desc` dựng từ đúng tham số của lời gọi đó.
unsafe fn scratch_floor_dense_attn(
    plan: &mll_core::plan::StepPlan,
    desc: &dyn Fn(&str) -> Result<MllTensor, DispatchError>,
) -> usize {
    let mut floor: usize = 0;
    for call in &plan.dense_attn_ops {
        let Ok(out) = desc(&call.out) else { continue };
        let Ok(q) = desc(&call.q) else { continue };
        let Ok(k) = desc(&call.k) else { continue };
        let Ok(v) = desc(&call.v) else { continue };
        // SAFETY: như ở `scratch_floor_matmul`.
        let ws_q = unsafe {
            match plan.kernel_path {
                KernelPath::Ref => kernels::mll_dense_attention_workspace(&out, &q, &k, &v),
                KernelPath::Fast => kernels::mll_dense_attention_avx2_workspace(&out, &q, &k, &v),
            }
        };
        floor = floor.max(ws_q);
    }
    floor
}

/// Sàn của các paged_attention cho [`scratch_floor_for_plan`]; descriptor dựng
/// như nhánh 9i của inner, op dựng lỗi thì bỏ qua.
/// # Safety
/// - Như [`run_step_scratch_bytes`]; `desc` dựng từ đúng tham số của lời gọi đó.
unsafe fn scratch_floor_paged_attn(
    plan: &mll_core::plan::StepPlan,
    pool_ref: &PoolMemory,
    desc: &dyn Fn(&str) -> Result<MllTensor, DispatchError>,
) -> usize {
    let mut floor: usize = 0;
    for attn in &plan.paged_attn_ops {
        let Ok(h_q) = i64::try_from(attn.h_q) else {
            continue;
        };
        let Ok(mut q) = desc(&attn.q) else { continue };
        let Ok(mut out) = desc(&attn.out) else {
            continue;
        };
        let Ok(mut tok_seq) = desc(&attn.tok_seq) else {
            continue;
        };
        let tokens = tok_seq.shape[0];
        let Ok((n_tokens, d)) = paged_flat_to_3d(&mut q, h_q, tokens, None, &attn.call_id, "q")
        else {
            continue;
        };
        if paged_flat_to_3d(&mut out, h_q, tokens, Some(d), &attn.call_id, "out").is_err() {
            continue;
        }
        let Ok(block_table) = desc(&attn.block_table) else {
            continue;
        };
        if paged_2d_to_1d(&mut tok_seq, n_tokens, &attn.call_id, "tok_seq").is_err() {
            continue;
        }
        let Ok(mut ctx_len) = desc(&attn.ctx_len) else {
            continue;
        };
        if paged_2d_to_1d(&mut ctx_len, n_tokens, &attn.call_id, "ctx_len").is_err() {
            continue;
        }
        let Ok(kv_cache) = paged_kv_cache_desc(
            pool_ref,
            q.dtype,
            attn.h_kv,
            attn.page_tokens,
            d,
            &attn.call_id,
            "paged_attention",
        ) else {
            continue;
        };
        // SAFETY: như ở `scratch_floor_matmul`; kv_cache trỏ view 0 của pool
        // sống suốt lời gọi runner, query không đọc data.
        let ws_q = unsafe {
            kernels::mll_paged_attention_workspace(
                &out,
                &q,
                &kv_cache,
                &block_table,
                &tok_seq,
                &ctx_len,
            )
        };
        floor = floor.max(ws_q);
    }
    floor
}

/// Sàn của các paged_kv_write cho [`scratch_floor_for_plan`]; descriptor dựng
/// như nhánh 9j của inner, op dựng lỗi thì bỏ qua.
/// # Safety
/// - Như [`run_step_scratch_bytes`]; `desc` dựng từ đúng tham số của lời gọi đó.
unsafe fn scratch_floor_paged_kv_write(
    plan: &mll_core::plan::StepPlan,
    pool_ref: &PoolMemory,
    desc: &dyn Fn(&str) -> Result<MllTensor, DispatchError>,
) -> usize {
    let mut floor: usize = 0;
    for kv_write in &plan.paged_kv_write_ops {
        let Ok(h_kv) = i64::try_from(kv_write.h_kv) else {
            continue;
        };
        let Ok(mut k_new) = desc(&kv_write.k_new) else {
            continue;
        };
        let Ok(mut v_new) = desc(&kv_write.v_new) else {
            continue;
        };
        let Ok(mut tok_seq) = desc(&kv_write.tok_seq) else {
            continue;
        };
        let tokens = tok_seq.shape[0];
        let Ok((n_tokens, d)) =
            paged_flat_to_3d(&mut k_new, h_kv, tokens, None, &kv_write.call_id, "k_new")
        else {
            continue;
        };
        if paged_flat_to_3d(
            &mut v_new,
            h_kv,
            tokens,
            Some(d),
            &kv_write.call_id,
            "v_new",
        )
        .is_err()
        {
            continue;
        }
        let Ok(block_table) = desc(&kv_write.block_table) else {
            continue;
        };
        if paged_2d_to_1d(&mut tok_seq, n_tokens, &kv_write.call_id, "tok_seq").is_err() {
            continue;
        }
        let Ok(mut tok_pos) = desc(&kv_write.tok_pos) else {
            continue;
        };
        if paged_2d_to_1d(&mut tok_pos, n_tokens, &kv_write.call_id, "tok_pos").is_err() {
            continue;
        }
        let Ok(kv_cache) = paged_kv_cache_desc(
            pool_ref,
            k_new.dtype,
            kv_write.h_kv,
            kv_write.page_tokens,
            d,
            &kv_write.call_id,
            "paged_kv_write",
        ) else {
            continue;
        };
        // SAFETY: như ở `scratch_floor_paged_attn`.
        let ws_q = unsafe {
            kernels::mll_paged_kv_write_workspace(
                &kv_cache,
                &k_new,
                &v_new,
                &block_table,
                &tok_seq,
                &tok_pos,
            )
        };
        floor = floor.max(ws_q);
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
unsafe fn scratch_floor_for_plan(
    plan: &mll_core::plan::StepPlan,
    bindings: &[TensorBinding],
    step_base: *mut c_void,
    pool: Option<&PoolMemory>,
) -> usize {
    let planned_by_name = planned_by_name_first_wins(plan);
    let binding_by_name = binding_by_name_first_wins(bindings);
    let arena_bytes = plan.s_step_bytes;
    let desc = |name: &str| {
        desc_for(
            &planned_by_name,
            &binding_by_name,
            step_base,
            arena_bytes,
            name,
        )
    };
    let mut floor: usize = 0;
    // SAFETY: điều kiện của hàm này; `planned_by_name` và `desc` dựng từ chính
    // tham số ở trên.
    floor = floor.max(unsafe { scratch_floor_matmul(plan, &planned_by_name, &desc) });
    // SAFETY: như trên.
    floor = floor.max(unsafe { scratch_floor_dense_attn(plan, &desc) });
    // paged_attention (pa_need gồm 8*n_tok + ...) và paged_kv_write
    // có workspace tăng theo số token, vượt 1 MiB khi n_tok lớn. Dựng
    // descriptor đúng như nhánh thực thi 9i/9j của inner (flat -> 3-D,
    // 2-D -> 1-D, kv_cache từ pool thật). Không có pool thì inner trả lỗi
    // typed trước kernel nên không cần sàn.
    let Some(pool_ref) = pool else {
        return floor;
    };
    // SAFETY: như trên; `pool_ref` mượn từ `pool`, sống suốt lời gọi.
    floor = floor.max(unsafe { scratch_floor_paged_attn(plan, pool_ref, &desc) });
    // SAFETY: như trên.
    floor = floor.max(unsafe { scratch_floor_paged_kv_write(plan, pool_ref, &desc) });
    floor
}

/// Tùy chọn của một lần chạy [`run_step`]; ba trường độc lập với nhau.
#[derive(Default)]
pub struct StepRunOptions<'a> {
    /// Pool KV của op paged. Bắt buộc khi plan có paged_attn hoặc paged_kv_write.
    pub pool: Option<&'a PoolMemory>,
    /// Thread pool cho binary lớn. Không cần `pool`.
    pub thread_pool: Option<&'a crate::thread_pool::ThreadPool>,
    /// Gọi sau mỗi op: (op_index, tên đích).
    pub on_op_done: OnOpDone<'a>,
}

/// Runner duy nhất chạy mọi danh sách op của plan theo lịch hợp nhất
/// sắp theo `op_index` (thứ tự op trong một chỉ số: xem
/// `run_step_inner`). `opts.on_op_done` được gọi sau mỗi op với tên đích;
/// topk gọi hai lần (values rồi indices), paged_kv_write gọi với tên
/// tổng hợp `"kv_cache"`.
///
/// Plan có op paged mà `opts.pool` là `None` trả
/// [`DispatchError::PagedPoolMissing`] trước cổng BLAS: không op nào chạy,
/// không callback nào được gọi. `opts.thread_pool` truyền nguyên vẹn xuống
/// inner, chỉ dùng cho binary song song.
/// `forbidden_ranges` do người gọi đưa; khi có pool, người gọi tự thêm
/// khoảng view của pool. `ws` null (hoặc `ws_bytes` 0) thì runner tự cấp
/// scratch cỡ đúng `scratch_floor_for_plan` (sàn 0 thì không cấp, ws null)
/// và giải phóng trước khi trả về.
///
/// # Safety
/// - `step_base` trỏ vùng hợp lệ chứa ít nhất `plan.s_step_bytes`; mọi
///   binding mô tả đúng buffer của tensor tương ứng.
/// - `ws` khác null thì trỏ vùng hợp lệ ít nhất `ws_bytes` byte, căn
///   `MLL_WS_ALIGN`, không giao vùng của bất kỳ descriptor nào.
/// - Không tác nhân khác ghi vào vùng step/`ws`/pool/descriptor trong lúc
///   gọi; pool và thread pool (nếu có) sống suốt lời gọi; không gọi
///   từ worker của `thread_pool`.
/// - Chạy trên đúng luồng đã init OpenBLAS; `forbidden_ranges` gồm cả arena
///   step và pool KV.
pub unsafe fn run_step(
    plan: &mll_core::plan::StepPlan,
    bindings: &[TensorBinding],
    step_base: *mut c_void,
    forbidden_ranges: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
    opts: StepRunOptions<'_>,
) -> Result<(), DispatchError> {
    // SAFETY: điều kiện của hàm này là điều kiện của `new` và `run`.
    unsafe {
        PreparedStep::new(plan, bindings, step_base).run(forbidden_ranges, ws, ws_bytes, opts)
    }
}

/// Bảng tra và descriptor của một plan trên một bộ binding và một arena step.
/// Dựng một lần rồi [`PreparedStep::run`] nhiều lượt (mỗi bước huấn luyện một
/// lượt) mà không băm lại tên hay dựng lại descriptor.
pub struct PreparedStep<'a> {
    plan: &'a mll_core::plan::StepPlan,
    bindings: &'a [TensorBinding],
    step_base: *mut c_void,
    planned_by_name: NameMap<'a, &'a mll_core::plan::PlannedTensor>,
    binding_by_name: NameMap<'a, &'a TensorBinding>,
    /// Descriptor dựng được; tên thiếu ở đây thì [`desc_for`] dựng lại để báo lỗi.
    descs: NameMap<'a, MllTensor>,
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

impl<'a> PreparedStep<'a> {
    /// Không chạy kernel nào và không báo lỗi: descriptor hỏng được báo ở lượt
    /// chạy, đúng tại op dùng nó.
    /// # Safety
    /// `step_base` như ở [`run_step`], giữ nguyên địa chỉ suốt đời giá trị trả về.
    pub unsafe fn new(
        plan: &'a mll_core::plan::StepPlan,
        bindings: &'a [TensorBinding],
        step_base: *mut c_void,
    ) -> Self {
        // Lookups built once: first occurrence wins.
        let planned_by_name = planned_by_name_first_wins(plan);
        let binding_by_name = binding_by_name_first_wins(bindings);
        let mut descs =
            NameMap::with_capacity_and_hasher(planned_by_name.len(), Default::default());
        for &name in planned_by_name.keys() {
            if let Ok(desc) = desc_for(
                &planned_by_name,
                &binding_by_name,
                step_base,
                plan.s_step_bytes,
                name,
            ) {
                descs.insert(name, desc);
            }
        }
        Self {
            plan,
            bindings,
            step_base,
            planned_by_name,
            binding_by_name,
            descs,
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
    pub fn set_codegen(&self, mode: CodegenMode) {
        self.codegen.set(mode);
    }

    /// Bên gọi cam kết không đọc tensor trung gian nào: cả `on_op_done` lẫn sau
    /// lượt chạy không đọc đích mà chỉ op khác trong cùng chuỗi dùng. Khi đó mã
    /// gộp được bỏ ghi đích đã chết và chạy cả nhóm ghi đè lên nhau.
    pub fn set_discard_unobserved(&self, discard: bool) {
        self.discard_unobserved.set(discard);
    }

    /// Cộng `shift` (wrapping) vào seed của mọi op `sample` ở các lần chạy sau, để vòng
    /// sinh token đổi seed mỗi bước mà không sửa plan và không chuẩn bị lại.
    pub fn set_sample_seed_shift(&self, shift: u64) {
        self.seed_shift.set(shift);
    }

    /// Một lượt chạy của [`run_step`].
    /// # Safety
    /// Như [`run_step`]; arena của [`PreparedStep::new`] còn sống.
    pub unsafe fn run(
        &self,
        forbidden_ranges: &[(usize, usize)],
        ws: *mut c_void,
        ws_bytes: usize,
        opts: StepRunOptions<'_>,
    ) -> Result<(), DispatchError> {
        let StepRunOptions {
            pool,
            thread_pool,
            on_op_done,
        } = opts;
        let has_paged =
            !self.plan.paged_attn_ops.is_empty() || !self.plan.paged_kv_write_ops.is_empty();
        if has_paged && pool.is_none() {
            return Err(DispatchError::PagedPoolMissing {
                paged_attn: self.plan.paged_attn_ops.len(),
                paged_kv_write: self.plan.paged_kv_write_ops.len(),
            });
        }
        require_blas_ready()?;
        // Sàn tự cấp tính theo plan (temp-out autocast + workspace
        // kernel) thay vì cố định 1 MiB — matmul lớn có autocast cần hơn
        // 1 MiB (vd out 1024×1024 bf16: temp 2 MiB + workspace kernel).
        // Sàn gồm cả paged_attention/paged_kv_write mà runner sẽ chạy.
        // SAFETY: `step_base`/bindings theo `# Safety` của hàm này; hàm tính sàn chỉ dựng
        // descriptor và gọi `*_workspace` (không đọc data).
        // Caller đã cấp scratch thì không cần sàn.
        let scratch_floor = if ws.is_null() || ws_bytes == 0 {
            unsafe { scratch_floor_for_plan(self.plan, self.bindings, self.step_base, pool) }
        } else {
            0
        };
        let (ws, ws_bytes, owned) = ensure_scratch(ws, ws_bytes, scratch_floor)?;
        // SAFETY: cùng điều kiện của hàm này; ws (caller cấp hoặc scratch tự
        // cấp ở trên), pool, thread pool và callback mượn từ opts sống tới hết
        // lời gọi inner.
        let runner_result = unsafe {
            run_step_inner(
                self,
                forbidden_ranges,
                pool,
                thread_pool,
                ws,
                ws_bytes,
                on_op_done,
            )
        };
        if let Some((ptr, layout)) = owned {
            // SAFETY: ptr/layout đúng cặp đã alloc_zeroed ở trên, chưa free.
            unsafe { std::alloc::dealloc(ptr, layout) };
        }
        runner_result
    }
}

/// Chuyển descriptor arena phẳng 2-D `[rows, D]` thành 3-D
/// `[rows/heads, heads, D]` stride `[heads*D, D, 1]` NGAY tại điểm gọi
/// paged attention/kv_write (tiền lệ chuyển descriptor cục bộ của
/// embedding/sample trong inner): binding toàn cục giữ hình phẳng
/// (`q`/`out` là `[N*Hq, D]`, `k_new`/`v_new` là `[N*Hkv, D]`, hoặc mỗi hàng một
/// token `[N, H*D]` khi `rows == tokens`; `tokens` là N của `tok_seq`)
/// nên runner chỉ đổi hình dạng descriptor
/// cục bộ, không ghi đè binding. Guard kiểu
/// embedding: sai hình trả typed
/// [`DispatchError::DescriptorInsideArena`] (variant sẵn dùng cho
/// descriptor hỏng do runner dựng), không panic. Trả `(N, D)`;
/// `N` tính lại ở đây từ rows của tensor đầu tiên và được đối chiếu
/// với các toán hạng còn lại ở segment gọi.
fn paged_flat_to_3d(
    desc: &mut MllTensor,
    heads: i64,
    tokens: i64,
    expected_d: Option<i64>,
    call_id: &str,
    role: &str,
) -> Result<(i64, i64), DispatchError> {
    let invalid = |detail: String| DispatchError::DescriptorInsideArena { detail };
    if heads < 1 {
        return Err(invalid(format!(
            "paged call {call_id}: {role} heads must be >= 1, got {heads}"
        )));
    }
    if desc.ndim != 2 {
        return Err(invalid(format!(
            "paged call {call_id}: {role} binding must be 2-D for flat-to-3-D conversion (ndim {})",
            desc.ndim
        )));
    }
    let (rows, cols) = (desc.shape[0], desc.shape[1]);
    // `[N, heads*D]`: mỗi hàng một token. `rows` của dạng `[N*heads, D]` khác N
    // khi heads > 1 nên hai dạng không lẫn; heads = 1 thì chúng là một.
    let row_per_token = heads > 1 && tokens > 0 && rows == tokens && cols % heads == 0;
    let d = if row_per_token { cols / heads } else { cols };
    if d < 1 {
        return Err(invalid(format!(
            "paged call {call_id}: {role} binding D must be >= 1, got {d}"
        )));
    }
    if let Some(expected) = expected_d
        && d != expected
    {
        return Err(invalid(format!(
            "paged call {call_id}: {role} binding D {d} differs from D {expected} of the first operand"
        )));
    }
    if desc.stride != [cols, 1, 0, 0, 0, 0, 0, 0] {
        return Err(invalid(format!(
            "paged call {call_id}: {role} binding must be contiguous [rows, {cols}] stride [{cols}, 1], got stride {:?}",
            desc.stride
        )));
    }
    if rows < 0 || (!row_per_token && rows % heads != 0) {
        return Err(invalid(format!(
            "paged call {call_id}: {role} rows {rows} is not a multiple of heads {heads}"
        )));
    }
    let Some(stride0) = heads.checked_mul(d) else {
        return Err(invalid(format!(
            "paged call {call_id}: {role} stride heads*D overflows i64 (heads {heads}, D {d})"
        )));
    };
    let n_tokens = if row_per_token { rows } else { rows / heads };
    desc.ndim = 3;
    desc.shape = [n_tokens, heads, d, 0, 0, 0, 0, 0];
    desc.stride = [stride0, d, 1, 0, 0, 0, 0, 0];
    Ok((n_tokens, d))
}

/// Chuyển descriptor arena 2-D `[N, 1]` stride `[1, 1]` thành 1-D `[N]`
/// stride `[1]` tại điểm gọi paged: `tok_seq`/`ctx_len`/`tok_pos`
/// của kernel là `[N]`, còn binding toàn cục giữ hình planner `[N, 1]`.
/// Guard sai hình trả typed
/// [`DispatchError::DescriptorInsideArena`], không panic; `N` ở đây
/// phải khớp N tính lại từ operand đầu (q/k_new) ở segment gọi.
fn paged_2d_to_1d(
    desc: &mut MllTensor,
    expected_n: i64,
    call_id: &str,
    role: &str,
) -> Result<(), DispatchError> {
    let invalid = |detail: String| DispatchError::DescriptorInsideArena { detail };
    if desc.ndim != 2 || desc.shape[1] != 1 || desc.stride != [1, 1, 0, 0, 0, 0, 0, 0] {
        return Err(invalid(format!(
            "paged call {call_id}: {role} binding must be contiguous [N, 1] stride [1, 1] for 2-D-to-1-D conversion (ndim {}, shape {:?}, stride {:?})",
            desc.ndim, desc.shape, desc.stride
        )));
    }
    if desc.shape[0] != expected_n {
        return Err(invalid(format!(
            "paged call {call_id}: {role} rows {} differ from token count {expected_n} computed from the first operand",
            desc.shape[0]
        )));
    }
    let n_tokens = desc.shape[0];
    desc.ndim = 1;
    desc.shape = [n_tokens, 0, 0, 0, 0, 0, 0, 0];
    desc.stride = [1, 0, 0, 0, 0, 0, 0, 0];
    Ok(())
}

/// Dựng descriptor `kv_cache [P, 2, T, Hkv, D]` từ pool thật —
/// TUYỆT ĐỐI không phải arena tensor: data là con trỏ view 0 của
/// `pool` truyền vào
/// ([`PoolMemory::view_ptr`] trên `pool.views()[0]`, view mặc định phủ
/// cả file khi pool được tạo bằng [`PoolMemory::create`]), dtype lấy
/// từ binding của `q` (attn) / `k_new` (kv_write) qua descriptor đã
/// dựng ở segment gọi.
///
/// Cách tính P: một trang vật lý chứa `2*T*Hkv*D` phần tử, tức
/// `2*T*Hkv*D*elem_bytes` byte (`T` = `page_tokens` của plan,
/// `elem_bytes` từ `dtype_code` qua bảng sẵn có
/// `mll_abi_dtype_size` ở ffi). `P = views[0].len / trang_byte` làm
/// tròn xuống (phần dư ở cuối view không thuộc trang nào). `P == 0`
/// (view nhỏ hơn một trang với cấu hình T/Hkv/D đã cho) là typed
/// [`DispatchError::DescriptorInsideArena`] — variant sẵn dùng cho
/// descriptor do runner dựng hỏng — không panic và kernel không chạy.
/// Strides contiguous 5-D tính bằng `i64` checked; tràn cũng trả typed
/// error cùng variant. View rỗng cũng trả cùng variant; lỗi pool từ
/// `view_ptr` (generation hỏng) lan qua
/// [`DispatchError::Pool`] như mọi đường pool khác.
fn paged_kv_cache_desc(
    pool: &PoolMemory,
    dtype_code: i32,
    h_kv: u64,
    page_tokens: u64,
    d: i64,
    call_id: &str,
    op_name: &str,
) -> Result<MllTensor, DispatchError> {
    let invalid = |detail: String| DispatchError::DescriptorInsideArena { detail };
    let h_kv_i = i64::try_from(h_kv)
        .map_err(|_| invalid(format!("{op_name} {call_id}: h_kv {h_kv} does not fit i64")))?;
    let t_i = i64::try_from(page_tokens).map_err(|_| {
        invalid(format!(
            "{op_name} {call_id}: page_tokens {page_tokens} does not fit i64"
        ))
    })?;
    if h_kv_i < 1 || t_i < 1 || d < 1 {
        return Err(invalid(format!(
            "{op_name} {call_id}: h_kv/page_tokens/D must be >= 1, got h_kv {h_kv_i}, T {t_i}, D {d}"
        )));
    }
    // SAFETY: hàm C thuần trên một i32, không chạm bộ nhớ; -1 khi dtype lạ.
    let elem_i = unsafe { crate::ffi::raw::mll_abi_dtype_size(dtype_code) };
    let elem_bytes = u64::try_from(elem_i).map_err(|_| {
        invalid(format!(
            "{op_name} {call_id}: unknown dtype code {dtype_code} for kv_cache"
        ))
    })?;
    if elem_bytes == 0 {
        return Err(invalid(format!(
            "{op_name} {call_id}: unknown dtype code {dtype_code} for kv_cache"
        )));
    }
    // Strides contiguous: [..., D]=1, Hkv=D, T=Hkv*D, 2=T*Hkv*D,
    // P=2*T*Hkv*D — mỗi bước checked_mul i64.
    let checked_stride = |value: i64, expect: i64, what: &str| -> Result<i64, DispatchError> {
        value.checked_mul(expect).ok_or_else(|| {
            invalid(format!(
                "{op_name} {call_id}: kv_cache stride for {what} overflows i64 (h_kv {h_kv_i}, T {t_i}, D {d})"
            ))
        })
    };
    let stride_t = checked_stride(h_kv_i, d, "T")?;
    let stride_kv = checked_stride(t_i, stride_t, "K/V (dim 1)")?;
    let stride_p = checked_stride(2, stride_kv, "P")?;
    let elements_per_page = u64::try_from(stride_p).map_err(|_| {
        invalid(format!(
            "{op_name} {call_id}: kv_cache elements per page does not fit u64"
        ))
    })?;
    let page_bytes = elements_per_page.checked_mul(elem_bytes).ok_or_else(|| {
        invalid(format!(
            "{op_name} {call_id}: kv_cache page byte size overflows u64 (elements {elements_per_page}, elem {elem_bytes})"
        ))
    })?;
    let views = pool.views();
    let Some(view0) = views.first() else {
        return Err(invalid(format!(
            "{op_name} {call_id}: pool has no views to build kv_cache from"
        )));
    };
    let view_len = view0.len as u64;
    let pages = view_len / page_bytes;
    if pages == 0 {
        return Err(invalid(format!(
            "{op_name} {call_id}: kv_cache P=0 (pool view {view_len} bytes holds no page of {page_bytes} bytes for T {t_i}, h_kv {h_kv_i}, D {d}, elem {elem_bytes})"
        )));
    }
    let p_i = i64::try_from(pages).map_err(|_| {
        invalid(format!(
            "{op_name} {call_id}: kv_cache page count {pages} does not fit i64"
        ))
    })?;
    let data = pool.view_ptr(view0)? as *mut c_void;
    let desc = MllTensor {
        data,
        dtype: dtype_code,
        ndim: 5,
        shape: [p_i, 2, t_i, h_kv_i, d, 0, 0, 0],
        stride: [stride_p, stride_kv, stride_t, d, 1, 0, 0, 0],
    };
    let view_base = view0.vaddr as *const c_void;
    debug_check_in_region(&desc, view_base, 0, view0.len, format_args!("kv_cache"));
    Ok(desc)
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
    /// Xem [`PreparedStep::set_sample_seed_shift`].
    seed_shift: u64,
    plan: &'a mll_core::plan::StepPlan,
    /// Dựng descriptor của tensor theo tên ([`desc_for`] trên `step_base`).
    pub(crate) tensor_desc: &'a dyn Fn(&str) -> Result<MllTensor, DispatchError>,
    planned_by_name: &'a NameMap<'a, &'a mll_core::plan::PlannedTensor>,
    copies_by_call: &'a CopiesByCall<'a>,
    pub(crate) forbidden_ranges: &'a [(usize, usize)],
    pool: Option<&'a PoolMemory>,
    pub(crate) thread_pool: Option<&'a crate::thread_pool::ThreadPool>,
    /// Workspace đã chốt của lượt chạy, dài `ws_bytes` byte.
    ws: *mut c_void,
    ws_bytes: usize,
    /// Nhóm gộp khi lượt chạy dùng sinh mã.
    pub(crate) fusion: Option<FusionRun<'a>>,
}

/// Segment 1 của [`run_step_inner`]: unary (silu, gelu, relu).
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_unary_segment(
    ctx: &StepRunCtx<'_>,
    queue: &mut OpQueue<'_, mll_core::plan::EffectiveUnary>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 1) Mọi unary tại op_index này, theo thứ tự plan, để binary/matmul
    // cùng chỉ số đọc được kết quả unary (silu/gelu qua wrapper checked
    // sẵn có, đường theo plan.kernel_path).
    while let Some(u) = queue.take_at(op_index) {
        let x = (ctx.tensor_desc)(&u.x)?;
        let out = (ctx.tensor_desc)(&u.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            match u.op {
                UnaryOpKind::Silu => dispatch_silu_checked(
                    &out,
                    &x,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
                UnaryOpKind::Relu => {
                    dispatch_relu_checked(&out, &x, ctx.forbidden_ranges, ctx.ws, ctx.ws_bytes)?
                }
                UnaryOpKind::Gelu => dispatch_gelu_checked(
                    &out,
                    &x,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
            }
        }
        notify_op_done(on_op_done, u.op_index, &u.out);
    }
    Ok(())
}

/// Segment 2 của [`run_step_inner`]: binary (add, sub, mul, div).
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_binary_segment(
    ctx: &StepRunCtx<'_>,
    queue: &mut OpQueue<'_, mll_core::plan::EffectiveBinary>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> Result<(), DispatchError> {
    // 2) Mọi binary tại op_index này, theo thứ tự plan.
    while let Some(bin) = queue.take_at(op_index) {
        let a = (ctx.tensor_desc)(&bin.a)?;
        let b = (ctx.tensor_desc)(&bin.b)?;
        let out = (ctx.tensor_desc)(&bin.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptors do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        // Khi caller cấp thread pool, binary
        // đi qua dispatch_binary_parallel (nó tự fallback tuần tự khi
        // không đủ điều kiện song song của nó — không kiểm thêm ở đây);
        // pool chỉ chạy kernel binary không chạm OpenBLAS (ràng buộc
        // của crate::thread_pool). Không có pool thì giữ nguyên đường
        // gọi tuần tự hiện hành từng hành vi.
        unsafe {
            if let Some(thread_pool) = ctx.thread_pool {
                dispatch_binary_parallel(
                    thread_pool,
                    &out,
                    &a,
                    &b,
                    bin.op,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?
            } else {
                match bin.op {
                    BinaryOpKind::Add => dispatch_add_checked(
                        &out,
                        &a,
                        &b,
                        ctx.plan.kernel_path,
                        ctx.forbidden_ranges,
                        ctx.ws,
                        ctx.ws_bytes,
                    )?,
                    BinaryOpKind::Sub => dispatch_sub_checked(
                        &out,
                        &a,
                        &b,
                        ctx.plan.kernel_path,
                        ctx.forbidden_ranges,
                        ctx.ws,
                        ctx.ws_bytes,
                    )?,
                    BinaryOpKind::Mul => dispatch_mul_checked(
                        &out,
                        &a,
                        &b,
                        ctx.plan.kernel_path,
                        ctx.forbidden_ranges,
                        ctx.ws,
                        ctx.ws_bytes,
                    )?,
                    BinaryOpKind::Div => dispatch_div_checked(
                        &out,
                        &a,
                        &b,
                        ctx.plan.kernel_path,
                        ctx.forbidden_ranges,
                        ctx.ws,
                        ctx.ws_bytes,
                    )?,
                }
            }
        }
        notify_op_done(on_op_done, bin.op_index, &bin.out);
    }
    Ok(())
}

/// Segment 3 của [`run_step_inner`]: compare (minimum, maximum, eq, lt).
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_compare_segment(
    ctx: &StepRunCtx<'_>,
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
        let a = (ctx.tensor_desc)(&cmp.a)?;
        let b = (ctx.tensor_desc)(&cmp.b)?;
        let out = (ctx.tensor_desc)(&cmp.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            match cmp.op {
                CompareOpKind::Minimum => dispatch_minimum_checked(
                    &out,
                    &a,
                    &b,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
                CompareOpKind::Maximum => dispatch_maximum_checked(
                    &out,
                    &a,
                    &b,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
                CompareOpKind::Eq => dispatch_eq_checked(
                    &out,
                    &a,
                    &b,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
                CompareOpKind::Lt => dispatch_lt_checked(
                    &out,
                    &a,
                    &b,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
            }
        }
        notify_op_done(on_op_done, cmp.op_index, &cmp.out);
    }
    Ok(())
}

/// Segment 4 của [`run_step_inner`]: cast.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_cast_segment(
    ctx: &StepRunCtx<'_>,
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
        let x = (ctx.tensor_desc)(&cast.x)?;
        let out = (ctx.tensor_desc)(&cast.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            dispatch_cast_checked(
                &out,
                &x,
                ctx.plan.kernel_path,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        notify_op_done(on_op_done, cast.op_index, &cast.out);
    }
    Ok(())
}

/// Segment 5 của [`run_step_inner`]: scale và axpy.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_scale_axpy_segment(
    ctx: &StepRunCtx<'_>,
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
        let x = (ctx.tensor_desc)(&scalar.x)?;
        let out = (ctx.tensor_desc)(&scalar.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            match scalar.kind {
                ScaleAxpyKind::Scale => dispatch_scale_checked(
                    &out,
                    &x,
                    scalar.alpha,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
                ScaleAxpyKind::Axpy => dispatch_axpy_checked(
                    &out,
                    &x,
                    scalar.alpha,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
            }
        }
        notify_op_done(on_op_done, scalar.op_index, &scalar.out);
    }
    Ok(())
}

/// Segment 6 của [`run_step_inner`]: softmax.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_softmax_segment(
    ctx: &StepRunCtx<'_>,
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
        let x = (ctx.tensor_desc)(&softmax.x)?;
        let out = (ctx.tensor_desc)(&softmax.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            dispatch_softmax_checked(
                &out,
                &x,
                ctx.plan.kernel_path,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        notify_op_done(on_op_done, softmax.op_index, &softmax.out);
    }
    Ok(())
}

/// Segment 7 của [`run_step_inner`]: norm (rmsnorm, layernorm).
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_norm_segment(
    ctx: &StepRunCtx<'_>,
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
        let x = (ctx.tensor_desc)(&norm.x)?;
        // Kernel norm đòi weight/bias ndim==1 ([D]) trong khi binding
        // toàn cục giữ shape khai báo [1,D] của tensor (cùng một
        // tensor có thể đồng thời là toán hạng 2-D của op khác). Chuyển
        // descriptor weight/bias thành 1-D NGAY tại điểm gọi norm, giữ
        // nguyên data/dtype; các vai trò khác không bị ảnh hưởng.
        let mut weight = (ctx.tensor_desc)(&norm.weight)?;
        if weight.ndim != 1 {
            let original = weight;
            let d = weight.shape[weight.ndim as usize - 1];
            weight.ndim = 1;
            weight.shape = [d, 0, 0, 0, 0, 0, 0, 0];
            weight.stride = [1, 0, 0, 0, 0, 0, 0, 0];
            debug_check_reshaped(&original, &weight, "norm weight");
        }
        let out = (ctx.tensor_desc)(&norm.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            match norm.kind {
                NormKind::RmsNorm => dispatch_rmsnorm_checked(
                    &out,
                    &x,
                    &weight,
                    norm.eps,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
                NormKind::LayerNorm => {
                    let Some(bias_name) = norm.bias.as_deref() else {
                        return Err(DispatchError::DescriptorInsideArena {
                            detail: "layernorm without bias".to_string(),
                        });
                    };
                    let mut bias = (ctx.tensor_desc)(bias_name)?;
                    if bias.ndim != 1 {
                        let original = bias;
                        let d = bias.shape[bias.ndim as usize - 1];
                        bias.ndim = 1;
                        bias.shape = [d, 0, 0, 0, 0, 0, 0, 0];
                        bias.stride = [1, 0, 0, 0, 0, 0, 0, 0];
                        debug_check_reshaped(&original, &bias, "norm bias");
                    }
                    dispatch_layernorm_checked(
                        &out,
                        &x,
                        &weight,
                        &bias,
                        norm.eps,
                        ctx.plan.kernel_path,
                        ctx.forbidden_ranges,
                        ctx.ws,
                        ctx.ws_bytes,
                    )?
                }
            }
        }
        notify_op_done(on_op_done, norm.op_index, &norm.out);
    }
    Ok(())
}

/// Segment 8 của [`run_step_inner`]: reduce (sum, mean, max).
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_reduce_segment(
    ctx: &StepRunCtx<'_>,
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
        let x = (ctx.tensor_desc)(&reduce.x)?;
        let out = (ctx.tensor_desc)(&reduce.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            match reduce.kind {
                ReduceKind::Sum => dispatch_sum_checked(
                    &out,
                    &x,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
                ReduceKind::Mean => dispatch_mean_checked(
                    &out,
                    &x,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
                ReduceKind::Max => dispatch_max_checked(
                    &out,
                    &x,
                    ctx.plan.kernel_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )?,
            }
        }
        notify_op_done(on_op_done, reduce.op_index, &reduce.out);
    }
    Ok(())
}

/// Segment 9 của [`run_step_inner`]: embedding.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_embedding_segment(
    ctx: &StepRunCtx<'_>,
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
        let idx = (ctx.tensor_desc)(&emb.idx)?;
        let weight = (ctx.tensor_desc)(&emb.weight)?;
        // Kernel đòi out.shape == idx.shape + [D] theo từng chiều,
        // trong khi binding toàn cục giữ out phẳng 2-D
        // [idx_rows, idx_cols*D] (cùng byte layout liên tục):
        // chuyển descriptor out thành 3-D NGAY tại điểm gọi
        // embedding. Các vai trò 2-D sau đó không bị ảnh hưởng.
        let mut out = (ctx.tensor_desc)(&emb.out)?;
        // idx 1-D [n] (hay lưu [1, n], [`vector_idx`]): out 2-D [n, D] đã đúng
        // idx.shape + [D], gửi nguyên descriptor, không chuyển hạng. idx vô
        // hướng: out [1, D] bỏ chiều hàng thành [D].
        let idx = vector_idx(idx, &out);
        let idx_1d = idx.ndim == 1 && out.ndim == 2;
        if idx.ndim == 0 {
            out = squeeze_unit_row(out);
        } else if out.ndim != 3 && !idx_1d {
            // Chuyển đổi chỉ hợp lệ cho binding phẳng 2-D liên tục
            // [idx_rows, idx_cols*D] stride [idx_cols*D, 1]:
            // binding tay khác layout/ndim phải lỗi typed thay vì bị
            // viết lại âm thầm thành layout sai.
            if idx.ndim != 2 || weight.ndim != 2 || out.ndim != 2 {
                return Err(DispatchError::DescriptorInsideArena {
                    detail: format!(
                        "embedding {}: idx/weight/out bindings must be 2-D for flat-to-3-D conversion (idx ndim {}, weight {}, out {})",
                        emb.call_id, idx.ndim, weight.ndim, out.ndim
                    ),
                });
            }
            let idx_rows = idx.shape[0];
            let idx_cols = idx.shape[1];
            let d = weight.shape[1];
            if out.shape[0] != idx_rows
                || out.shape[1] != idx_cols * d
                || out.stride != [idx_cols * d, 1, 0, 0, 0, 0, 0, 0]
            {
                return Err(DispatchError::DescriptorInsideArena {
                    detail: format!(
                        "embedding {}: out binding must be contiguous [{idx_rows}, {}] stride [{}, 1]",
                        emb.call_id,
                        idx_cols * d,
                        idx_cols * d
                    ),
                });
            }
            out.ndim = 3;
            out.shape = [idx_rows, idx_cols, d, 0, 0, 0, 0, 0];
            out.stride = [idx_cols * d, d, 1, 0, 0, 0, 0, 0];
        }
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            dispatch_embedding_checked(
                &out,
                &idx,
                &weight,
                ctx.plan.kernel_path,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        notify_op_done(on_op_done, emb.op_index, &emb.out);
    }
    Ok(())
}

/// Segment 9a của [`run_step_inner`]: cross_entropy.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_cross_entropy_segment(
    ctx: &StepRunCtx<'_>,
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
    // backward (`backward_flatten_contiguous`): binding 1-D giữ nguyên,
    // binding liền khác hạng thành [numel], binding không liền là lỗi
    // cấu trúc; shape lệch logits để kernel trả MLL_E_SHAPE. Nhãn ngoài
    // [0, C) là MLL_E_INDEX của kernel (D-0401), kernel không ghi out.
    while let Some(ce) = queue.take_at(op_index) {
        let logits = (ctx.tensor_desc)(&ce.logits)?;
        let target =
            backward_flatten_contiguous((ctx.tensor_desc)(&ce.target)?, "cross entropy target")?;
        let out = (ctx.tensor_desc)(&ce.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            dispatch_cross_entropy_checked(
                &out,
                &logits,
                &target,
                ctx.plan.kernel_path,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        notify_op_done(on_op_done, ce.op_index, &ce.out);
    }
    Ok(())
}

/// Segment 9b của [`run_step_inner`]: masked_fill.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_masked_fill_segment(
    ctx: &StepRunCtx<'_>,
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
        let x = (ctx.tensor_desc)(&mf.x)?;
        let mask = (ctx.tensor_desc)(&mf.mask)?;
        let out = (ctx.tensor_desc)(&mf.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            dispatch_masked_fill_checked(
                &out,
                &x,
                &mask,
                mf.value,
                ctx.plan.kernel_path,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        notify_op_done(on_op_done, mf.op_index, &mf.out);
    }
    Ok(())
}

/// Segment 9c của [`run_step_inner`]: rope.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_rope_segment(
    ctx: &StepRunCtx<'_>,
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
        let x = rope_head_view(&(ctx.tensor_desc)(&rope.x)?, heads, heads)?;
        let cos = rope_head_view(&(ctx.tensor_desc)(&rope.cos)?, heads, 1)?;
        let sin = rope_head_view(&(ctx.tensor_desc)(&rope.sin)?, heads, 1)?;
        let out = rope_head_view(&(ctx.tensor_desc)(&rope.out)?, heads, heads)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            dispatch_rope_checked(
                &out,
                &x,
                &cos,
                &sin,
                ctx.plan.kernel_path,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        notify_op_done(on_op_done, rope.op_index, &rope.out);
    }
    Ok(())
}

/// Segment 9d của [`run_step_inner`]: argmax.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_argmax_segment(
    ctx: &StepRunCtx<'_>,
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
        let x = (ctx.tensor_desc)(&argmax.x)?;
        let mut out = (ctx.tensor_desc)(&argmax.out)?;
        if out.shape.iter().take(out.ndim as usize).all(|&d| d == 1) {
            out.shape = Default::default();
            out.stride = Default::default();
            out.ndim = 0;
        }
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            dispatch_argmax_checked(
                &out,
                &x,
                ctx.plan.kernel_path,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        notify_op_done(on_op_done, argmax.op_index, &argmax.out);
    }
    Ok(())
}

/// Segment 9e của [`run_step_inner`]: dense_attention.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_dense_attn_segment(
    ctx: &StepRunCtx<'_>,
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
        let q = (ctx.tensor_desc)(&dense.q)?;
        let k = (ctx.tensor_desc)(&dense.k)?;
        let v = (ctx.tensor_desc)(&dense.v)?;
        let out = (ctx.tensor_desc)(&dense.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            dispatch_dense_attention_checked(
                &out,
                &q,
                &k,
                &v,
                dense.scale,
                if dense.is_causal { 1 } else { 0 },
                ctx.plan.kernel_path,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        notify_op_done(on_op_done, dense.op_index, &dense.out);
    }
    Ok(())
}

/// Segment 9f của [`run_step_inner`]: sample.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_sample_segment(
    ctx: &StepRunCtx<'_>,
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
        let logits_desc = (ctx.tensor_desc)(&sample.logits)?;
        let mut out = (ctx.tensor_desc)(&sample.out)?;
        let rows = match (out.ndim, out.shape[1], out.stride) {
            (0, ..) => 1,
            (1, _, [1, ..]) | (2, 1, [1, 1, ..]) => out.shape[0],
            _ => {
                return Err(DispatchError::DescriptorInsideArena {
                    detail: format!(
                        "sample {}: out binding must be a scalar or contiguous [R] stride [1] or [R, 1] stride [1, 1] for conversion to 1-D (out ndim {}, shape[1] {}, stride {:?})",
                        sample.call_id, out.ndim, out.shape[1], out.stride
                    ),
                });
            }
        };
        out.ndim = 1;
        out.shape = [rows, 0, 0, 0, 0, 0, 0, 0];
        out.stride = [1, 0, 0, 0, 0, 0, 0, 0];
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            dispatch_sample_checked(
                &out,
                &logits_desc,
                sample.temperature,
                sample.top_k,
                sample.seed.wrapping_add(ctx.seed_shift),
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        notify_op_done(on_op_done, sample.op_index, &sample.out);
    }
    Ok(())
}

/// Segment 9g của [`run_step_inner`]: copy tường minh của user op.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_copy_segment(
    ctx: &StepRunCtx<'_>,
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
        let src = (ctx.tensor_desc)(&copy.src)?;
        let out = (ctx.tensor_desc)(&copy.out)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe { dispatch_copy_checked(&out, &src, ctx.forbidden_ranges, ctx.ws, ctx.ws_bytes)? };
        notify_op_done(on_op_done, copy.op_index, &copy.out);
    }
    Ok(())
}

/// Segment 9h của [`run_step_inner`]: topk.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_topk_segment(
    ctx: &StepRunCtx<'_>,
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
        let x = (ctx.tensor_desc)(&topk.x)?;
        let values = (ctx.tensor_desc)(&topk.values)?;
        let indices = (ctx.tensor_desc)(&topk.indices)?;
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            dispatch_topk_checked(
                &values,
                &indices,
                &x,
                topk.k,
                ctx.plan.kernel_path,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        notify_op_done(on_op_done, topk.op_index, &topk.values);
        notify_op_done(on_op_done, topk.op_index, &topk.indices);
    }
    Ok(())
}

/// Segment 9i của [`run_step_inner`]: paged_attention.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_paged_attn_segment(
    ctx: &StepRunCtx<'_>,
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
    // paged_kv_cache_desc. Hook snapshot chạy đúng một lần sau mỗi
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
        let Some(pool_ref) = ctx.pool else {
            return Err(DispatchError::DescriptorInsideArena {
                detail: format!(
                    "paged_attention {}: paged ops present but no PoolMemory supplied",
                    attn.call_id
                ),
            });
        };
        let h_q = i64::try_from(attn.h_q).map_err(|_| DispatchError::DescriptorInsideArena {
            detail: format!(
                "paged_attention {}: h_q {} does not fit i64",
                attn.call_id, attn.h_q
            ),
        })?;
        let mut q = (ctx.tensor_desc)(&attn.q)?;
        let mut out = (ctx.tensor_desc)(&attn.out)?;
        let mut tok_seq = (ctx.tensor_desc)(&attn.tok_seq)?;
        let tokens = tok_seq.shape[0];
        let (n_tokens, d) = paged_flat_to_3d(&mut q, h_q, tokens, None, &attn.call_id, "q")?;
        let (out_tokens, _) =
            paged_flat_to_3d(&mut out, h_q, tokens, Some(d), &attn.call_id, "out")?;
        if out_tokens != n_tokens {
            return Err(DispatchError::DescriptorInsideArena {
                detail: format!(
                    "paged_attention {}: q/out token counts differ ({n_tokens} vs {out_tokens})",
                    attn.call_id
                ),
            });
        }
        let block_table = (ctx.tensor_desc)(&attn.block_table)?;
        paged_2d_to_1d(&mut tok_seq, n_tokens, &attn.call_id, "tok_seq")?;
        let mut ctx_len = (ctx.tensor_desc)(&attn.ctx_len)?;
        paged_2d_to_1d(&mut ctx_len, n_tokens, &attn.call_id, "ctx_len")?;
        let kv_cache = paged_kv_cache_desc(
            pool_ref,
            q.dtype,
            attn.h_kv,
            attn.page_tokens,
            d,
            &attn.call_id,
            "paged_attention",
        )?;
        // SAFETY: điều kiện ở tài liệu hàm paged pool; descriptor do
        // runner dựng trên stack nên nằm ngoài arena/pool, workspace
        // do caller cấp, pool sống suốt lời gọi (pool_ref mượn từ
        // StepRunOptions::pool của run_step).
        unsafe {
            dispatch_paged_attention_checked(
                pool_ref,
                &out,
                &q,
                &kv_cache,
                &block_table,
                &tok_seq,
                &ctx_len,
                attn.scale,
                ctx.plan.kernel_path,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        notify_op_done(on_op_done, attn.op_index, &attn.out);
    }
    Ok(())
}

/// Segment 9j của [`run_step_inner`]: paged_kv_write.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_paged_kv_write_segment(
    ctx: &StepRunCtx<'_>,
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
        let Some(pool_ref) = ctx.pool else {
            return Err(DispatchError::DescriptorInsideArena {
                detail: format!(
                    "paged_kv_write {}: paged ops present but no PoolMemory supplied",
                    kv_write.call_id
                ),
            });
        };
        let h_kv =
            i64::try_from(kv_write.h_kv).map_err(|_| DispatchError::DescriptorInsideArena {
                detail: format!(
                    "paged_kv_write {}: h_kv {} does not fit i64",
                    kv_write.call_id, kv_write.h_kv
                ),
            })?;
        let mut k_new = (ctx.tensor_desc)(&kv_write.k_new)?;
        let mut v_new = (ctx.tensor_desc)(&kv_write.v_new)?;
        let mut tok_seq = (ctx.tensor_desc)(&kv_write.tok_seq)?;
        let tokens = tok_seq.shape[0];
        let (n_tokens, d) =
            paged_flat_to_3d(&mut k_new, h_kv, tokens, None, &kv_write.call_id, "k_new")?;
        let (v_tokens, _) = paged_flat_to_3d(
            &mut v_new,
            h_kv,
            tokens,
            Some(d),
            &kv_write.call_id,
            "v_new",
        )?;
        if v_tokens != n_tokens {
            return Err(DispatchError::DescriptorInsideArena {
                detail: format!(
                    "paged_kv_write {}: k_new/v_new token counts differ ({n_tokens} vs {v_tokens})",
                    kv_write.call_id
                ),
            });
        }
        let block_table = (ctx.tensor_desc)(&kv_write.block_table)?;
        paged_2d_to_1d(&mut tok_seq, n_tokens, &kv_write.call_id, "tok_seq")?;
        let mut tok_pos = (ctx.tensor_desc)(&kv_write.tok_pos)?;
        paged_2d_to_1d(&mut tok_pos, n_tokens, &kv_write.call_id, "tok_pos")?;
        let kv_cache = paged_kv_cache_desc(
            pool_ref,
            k_new.dtype,
            kv_write.h_kv,
            kv_write.page_tokens,
            d,
            &kv_write.call_id,
            "paged_kv_write",
        )?;
        // SAFETY: như ở 9i (run_paged_attn_segment).
        unsafe {
            dispatch_paged_kv_write_checked(
                pool_ref,
                &kv_cache,
                &k_new,
                &v_new,
                &block_table,
                &tok_seq,
                &tok_pos,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )?
        };
        if let Some(cb) = on_op_done.as_deref_mut() {
            let kv_cache_name = String::from("kv_cache");
            cb(kv_write.op_index, &kv_cache_name);
        }
    }
    Ok(())
}

/// Segment 10 của [`run_step_inner`]: matmul kèm copy chèn.
/// # Safety
/// - Như [`run_step_inner`], với `ctx` dựng từ đúng tham số của lượt chạy đó.
unsafe fn run_matmul_segment(
    ctx: &StepRunCtx<'_>,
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
        let copy_path = match call.route {
            mll_core::plan::types::MatmulRoute::Blas => KernelPath::Ref,
            mll_core::plan::types::MatmulRoute::Own
            | mll_core::plan::types::MatmulRoute::OwnBatched => KernelPath::Fast,
        };
        for copy in before_copies.iter().copied() {
            let src = (ctx.tensor_desc)(&copy.source)?;
            let dst = (ctx.tensor_desc)(&copy.dest)?;
            // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
            // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
            unsafe {
                dispatch_cast_checked(
                    &dst,
                    &src,
                    copy_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )
            }?;
        }
        let a = (ctx.tensor_desc)(&call.a)?;
        let b = (ctx.tensor_desc)(&call.b)?;
        let out = (ctx.tensor_desc)(&call.out)?;
        // Autocast: out tạm ở dtype đích trong
        // workspace + cast ngược khi call có cast đang hoạt động,
        // đường thẳng cũ trong mọi trường hợp còn lại. Snapshot ở
        // dưới vẫn gọi đúng một lần với `call.out` sau khi cast
        // ngược và copy sau hoàn tất.
        let autocast_dest = autocast_dest_for_call(ctx.plan, call, ctx.planned_by_name);
        // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
        // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
        unsafe {
            dispatch_matmul_autocast_out_checked(
                &out,
                &a,
                &b,
                call.route,
                copy_path,
                autocast_dest,
                ctx.forbidden_ranges,
                ctx.ws,
                ctx.ws_bytes,
            )
        }?;
        for copy in after_copies.iter().copied() {
            let src = (ctx.tensor_desc)(&copy.source)?;
            let dst = (ctx.tensor_desc)(&copy.dest)?;
            // SAFETY: điều kiện ở tài liệu hàm; descriptor do runner dựng
            // trên stack nên nằm ngoài arena/pool, workspace do caller cấp.
            unsafe {
                dispatch_cast_checked(
                    &dst,
                    &src,
                    copy_path,
                    ctx.forbidden_ranges,
                    ctx.ws,
                    ctx.ws_bytes,
                )
            }?;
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
/// các op không phải matmul chọn theo `plan.kernel_path`. `ws` phải khác
/// null với đường cần workspace; `run_step` lo phần tự cấp.
/// # Safety
/// - Như [`run_step`], với `ws`/`ws_bytes` là workspace đã chốt.
#[allow(clippy::too_many_arguments)]
unsafe fn run_step_inner(
    step: &PreparedStep<'_>,
    forbidden_ranges: &[(usize, usize)],
    pool: Option<&PoolMemory>,
    thread_pool: Option<&crate::thread_pool::ThreadPool>,
    ws: *mut c_void,
    ws_bytes: usize,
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
    let tensor_desc = |name: &str| match step.descs.get(name) {
        Some(desc) => Ok(*desc),
        None => desc_for(
            &step.planned_by_name,
            &step.binding_by_name,
            step.step_base,
            plan.s_step_bytes,
            name,
        ),
    };
    let ctx = StepRunCtx {
        seed_shift: step.seed_shift.get(),
        plan,
        tensor_desc: &tensor_desc,
        planned_by_name: &step.planned_by_name,
        copies_by_call: &step.copies_by_call,
        forbidden_ranges,
        pool,
        thread_pool,
        ws,
        ws_bytes,
        fusion,
    };

    // Đi song song các danh sách đã sắp: luôn xử lý op_index nhỏ hơn tiếp
    // theo; khi bằng nhau, vòng trong chạy hết từng loại theo thứ tự unary,
    // binary, compare, cast, scale/axpy, softmax, norm, reduce, embedding,
    // cross_entropy, masked_fill, rope, argmax, dense_attn, sample, copy,
    // topk, paged_attn, paged_kv_write, matmul. Đây cũng là thứ tự segment
    // của `BackwardOpRef` ở planner.
    while let Some(op_index) = queues.next_op_index() {
        // SAFETY: điều kiện của hàm này truyền nguyên vẹn cho từng segment;
        // ctx dựng từ chính tham số của hàm này và sống hết vòng lặp.
        unsafe {
            if ctx.fusion.is_some() && fuse_run(&ctx, &mut queues, op_index, &mut on_op_done) {
                continue;
            }
            run_unary_segment(&ctx, &mut queues.unary, op_index, &mut on_op_done)?;
            run_binary_segment(&ctx, &mut queues.binary, op_index, &mut on_op_done)?;
            run_compare_segment(&ctx, &mut queues.compare, op_index, &mut on_op_done)?;
            run_cast_segment(&ctx, &mut queues.cast, op_index, &mut on_op_done)?;
            run_scale_axpy_segment(&ctx, &mut queues.scale_axpy, op_index, &mut on_op_done)?;
            run_softmax_segment(&ctx, &mut queues.softmax, op_index, &mut on_op_done)?;
            run_norm_segment(&ctx, &mut queues.norm, op_index, &mut on_op_done)?;
            run_reduce_segment(&ctx, &mut queues.reduce, op_index, &mut on_op_done)?;
            run_embedding_segment(&ctx, &mut queues.embedding, op_index, &mut on_op_done)?;
            run_cross_entropy_segment(&ctx, &mut queues.cross_entropy, op_index, &mut on_op_done)?;
            run_masked_fill_segment(&ctx, &mut queues.masked_fill, op_index, &mut on_op_done)?;
            run_rope_segment(&ctx, &mut queues.rope, op_index, &mut on_op_done)?;
            run_argmax_segment(&ctx, &mut queues.argmax, op_index, &mut on_op_done)?;
            run_dense_attn_segment(&ctx, &mut queues.dense_attn, op_index, &mut on_op_done)?;
            run_sample_segment(&ctx, &mut queues.sample, op_index, &mut on_op_done)?;
            run_copy_segment(&ctx, &mut queues.copy, op_index, &mut on_op_done)?;
            run_topk_segment(&ctx, &mut queues.topk, op_index, &mut on_op_done)?;
            run_paged_attn_segment(&ctx, &mut queues.paged_attn, op_index, &mut on_op_done)?;
            run_paged_kv_write_segment(
                &ctx,
                &mut queues.paged_kv_write,
                op_index,
                &mut on_op_done,
            )?;
            run_matmul_segment(&ctx, &mut queues.matmul, op_index, &mut on_op_done)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Selection được test qua hàm thuần `kernel_for_path` (mock-free): dispatcher
    // thật gọi thẳng FFI C nên không mock được nếu không thêm tầng gián tiếp;
    // hàm thuần này là đúng phép rẽ nhánh mà mọi dispatch_*_checked dùng
    // (Ref -> ref symbol, Fast -> avx2 symbol). Test này ghim: Fast chọn
    // đúng con trỏ hàm avx2 đã khai báo trong kernels.rs.
    #[test]
    fn fast_path_selects_avx2_symbol() {
        unsafe extern "C" fn slot(
            _a: *const MllTensor,
            _b: *const MllTensor,
            _ws: *mut c_void,
            _n: usize,
        ) -> crate::ffi::MllStatus {
            0
        }
        unsafe extern "C" fn slot_fast(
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

    #[test]
    fn paged_kv_cache_desc_and_flat_conversion() {
        // Helper dựng kv_cache + chuyển descriptor paged chạy được
        // vô điều kiện (không qua cổng BLAS): pool 4096 byte, T=2,
        // Hkv=1, D=2, f32 elem 4 -> một trang 2*T*Hkv*D*elem = 32 byte,
        // P = 4096/32 = 128.
        let pool = match PoolMemory::create(4096) {
            Ok(pool) => pool,
            Err(_) => return,
        };
        let desc = paged_kv_cache_desc(&pool, 2, 1, 2, 2, "pa0", "paged_attention")
            .expect("kv_cache descriptor từ pool thật phải dựng được");
        assert_eq!(desc.ndim, 5);
        assert_eq!(desc.shape, [128, 2, 2, 1, 2, 0, 0, 0]);
        assert_eq!(desc.stride, [8, 4, 2, 2, 1, 0, 0, 0]);
        assert_eq!(desc.dtype, 2);
        let view_ptr = pool.view_ptr(&pool.views()[0]).expect("view 0 còn sống") as *mut c_void;
        assert_eq!(desc.data, view_ptr);
        // P=0: T phóng lên 1_000_000 -> trang cần 16_000_000 byte > view.
        let err = paged_kv_cache_desc(&pool, 2, 1, 1_000_000, 2, "pa0", "paged_attention")
            .expect_err("P=0 phải là typed error");
        assert!(
            matches!(&err, DispatchError::DescriptorInsideArena { detail } if detail.contains("P=0")),
            "{err:?}"
        );
        // Chuyển phẳng 2-D -> 3-D và guard sai hình.
        let mut buf = [0f32; 4];
        let mut flat = MllTensor {
            data: buf.as_mut_ptr() as *mut c_void,
            dtype: 2,
            ndim: 2,
            shape: [2, 2, 0, 0, 0, 0, 0, 0],
            stride: [2, 1, 0, 0, 0, 0, 0, 0],
        };
        let (n_tokens, d) =
            paged_flat_to_3d(&mut flat, 2, 1, None, "pa0", "q").expect("chuyển 2-D->3-D phải Ok");
        assert_eq!((n_tokens, d), (1, 2));
        assert_eq!(flat.ndim, 3);
        assert_eq!(flat.shape, [1, 2, 2, 0, 0, 0, 0, 0]);
        assert_eq!(flat.stride, [4, 2, 1, 0, 0, 0, 0, 0]);
        let mut bad_rows = MllTensor {
            data: buf.as_mut_ptr() as *mut c_void,
            dtype: 2,
            ndim: 2,
            shape: [3, 2, 0, 0, 0, 0, 0, 0],
            stride: [2, 1, 0, 0, 0, 0, 0, 0],
        };
        assert!(matches!(
            paged_flat_to_3d(&mut bad_rows, 2, 1, None, "pa0", "q"),
            Err(DispatchError::DescriptorInsideArena { .. })
        ));
        // Mỗi hàng một token: [1, 4] với 2 đầu thành [1, 2, 2]; số cột không
        // chia hết cho số đầu thì vẫn là lỗi.
        let row = |cols: i64| MllTensor {
            data: buf.as_ptr() as *mut c_void,
            dtype: 2,
            ndim: 2,
            shape: [1, cols, 0, 0, 0, 0, 0, 0],
            stride: [cols, 1, 0, 0, 0, 0, 0, 0],
        };
        let mut token = row(4);
        assert_eq!(
            paged_flat_to_3d(&mut token, 2, 1, Some(2), "pa0", "q").expect("[N, H*D] phải Ok"),
            (1, 2)
        );
        assert_eq!(token.shape, [1, 2, 2, 0, 0, 0, 0, 0]);
        assert_eq!(token.stride, [4, 2, 1, 0, 0, 0, 0, 0]);
        assert!(paged_flat_to_3d(&mut row(3), 2, 1, None, "pa0", "q").is_err());
        // Chuyển 2-D [N,1] -> 1-D [N] và guard N lệch.
        let mut tok = MllTensor {
            data: buf.as_mut_ptr() as *mut c_void,
            dtype: 6,
            ndim: 2,
            shape: [1, 1, 0, 0, 0, 0, 0, 0],
            stride: [1, 1, 0, 0, 0, 0, 0, 0],
        };
        paged_2d_to_1d(&mut tok, 1, "pa0", "tok_seq").expect("chuyển 2-D->1-D phải Ok");
        assert_eq!(tok.ndim, 1);
        assert_eq!(tok.shape, [1, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(tok.stride, [1, 0, 0, 0, 0, 0, 0, 0]);
        let mut tok_bad = MllTensor {
            data: buf.as_mut_ptr() as *mut c_void,
            dtype: 6,
            ndim: 2,
            shape: [2, 1, 0, 0, 0, 0, 0, 0],
            stride: [1, 1, 0, 0, 0, 0, 0, 0],
        };
        assert!(matches!(
            paged_2d_to_1d(&mut tok_bad, 1, "pa0", "tok_seq"),
            Err(DispatchError::DescriptorInsideArena { .. })
        ));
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

    /// Dựng `desc_for` cho tensor "x": lát plan 16 byte (2x2 f32) ở offset 0 trong arena 64 byte.
    fn desc_for_x(
        arena: &mut [f32; 16],
        binding: &TensorBinding,
    ) -> Result<MllTensor, DispatchError> {
        let planned = mll_core::plan::PlannedTensor {
            name: "x".to_string(),
            offset_bytes: 0,
            size_bytes: 16,
            raw_size_bytes: 16,
            def: 0,
            last: 1,
            placement_index: 0,
        };
        let planned_by_name = NameMap::from_iter([("x", &planned)]);
        let binding_by_name = NameMap::from_iter([("x", binding)]);
        desc_for(
            &planned_by_name,
            &binding_by_name,
            arena.as_mut_ptr() as *mut c_void,
            64,
            "x",
        )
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
        match desc_for_x(&mut arena, &binding) {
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
        let desc = desc_for_x(&mut arena, &binding).expect("binding liền trong lát phải Ok");
        assert_eq!(desc.ndim, 2);
        assert_eq!(desc.stride, [2, 1, 0, 0, 0, 0, 0, 0]);
    }
}

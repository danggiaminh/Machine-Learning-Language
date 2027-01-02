//! Ranh giới FFI với kernel C: mọi wrapper `dispatch_*_checked` (xuôi, backward, AdamW), đường
//! cặp OpenBLAS, executor matmul AVX2 và phép nhị phân chia luồng.
//!
//! Module riêng của crate: bên ngoài gọi qua tên re-export ở [`crate::dispatch`]. Lỗi, cổng
//! BLAS và các hàm kiểm descriptor, scalar, workspace vẫn ở đó.

use crate::blas_init;
use crate::codegen::CodegenMode;
use crate::dispatch::{
    ChainCore, ChainLayout, DispatchError, NameMap, OnOpDone, StepCore, TensorBinding,
    auto_scratch_size, backward_chain_prepare, backward_grad_bytes, check_descriptors_outside,
    check_finite_scalar, check_float_scalar, debug_check_in_region, dispatch_paged_with_pool,
    map_status, require_blas_ready, scratch_floor_for_plan, view_overrun, workspace_ptr_and_needed,
};
use crate::ffi::MllTensor;
use crate::kernels;
use crate::optim::{AdamwParams, AdamwTensors};
use crate::paged_pool::{Operand, PoolMemory, Role};
use crate::region::{
    ArenaPtr, CallEnv, KvCacheView, KvPool, QueryArena, TensorView, Workspace, check_path,
};
use mll_core::autodiff::{BackwardGraph, BinaryKind, Graph, ReduceGradKind, TensorId};
use mll_core::dtype::DType;
use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{BinaryOpKind, KernelPath, StepPlan};
use std::alloc::{Layout, alloc_zeroed};
use std::ffi::c_void;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, Once, OnceLock, PoisonError};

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
pub(crate) fn ensure_matmul_avx2_executor_once() {
    static AVX2_EXECUTOR_INIT: Once = Once::new();
    AVX2_EXECUTOR_INIT.call_once(|| {
        // SAFETY: hai hàm C không tham số, chỉ trả sizeof/_Alignof của fa_executor; không chạm
        // bộ nhớ của Rust.
        let (size, align) = unsafe {
            (
                kernels::mll_matmul_avx2_executor_size(),
                kernels::mll_matmul_avx2_executor_align(),
            )
        };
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
/// fast (`ensure_matmul_avx2_executor_once`) và pha 2 của init
/// (`blas_init::init_parallel`, cùng hàm C). Gọi lần đầu với
/// kích thước khuyến nghị của C; gặp -1 (buffer không dùng được: kernel từ
/// chối vì ngắn) thì gấp đôi số từ và thử lại, tối đa 8 lần gấp — trần tường
/// minh để vòng không kéo dài vô hạn khi mọi lần gọi đều hỏng vì lý do không
/// liên quan kích thước; hết lượt vẫn -1 thì rơi về physical_cores (toàn
/// máy). Giá trị trả có thể <= 0 khi C báo lỗi: bên gọi tự chốt. Buffer mask
/// chỉ sống trong hàm này: hàm affinity chỉ đọc histogram bit trong lúc gọi,
/// không lưu con trỏ mask.
pub fn affinity_physical_cores() -> i32 {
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
/// `blas_pair_split` và cho driver (`mll-cli`), nơi quyết có chạy pha 2 của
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
/// vì không chia hàng. Một nguồn cho `matmul_backward_pair_split` và driver.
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
pub(crate) fn matmul_avx2_executor() -> Option<*mut c_void> {
    match AVX2_EXECUTOR_ADDR.get().copied() {
        Some(0) | None => None,
        Some(addr) => Some(addr as *mut c_void),
    }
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: `exec` (nếu có) vừa lấy từ `matmul_avx2_executor` sau khi init; descriptor đã qua
    // `check_descriptors_outside`; CPU có lệnh của làn fast theo `# Safety` của hàm.
    let needed = unsafe { fast_matmul_workspace(exec, out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: như trên; `ws_ptr`, `ws_len` vừa qua `workspace_ptr_and_needed` (đủ byte, căn lề)
    // với đúng `exec` này. Bộ nhớ của tensor và `ws` hợp lệ, không ai khác ghi: theo `# Safety`.
    let status = unsafe {
        match exec {
            Some(exec) => kernels::mll_matmul_avx2_ctx(exec, out, a, b, ws_ptr, ws_len),
            None => kernels::mll_matmul_avx2(out, a, b, ws_ptr, ws_len),
        }
    };
    if status == crate::ffi::MLL_OK
        // SAFETY: kernel vừa nhận đúng ba descriptor này nên khoảng byte và căn lề hợp lệ; hàm
        // này chỉ đọc data.
        && unsafe { kernels::mll_matmul_avx2_needs_recheck(out, a, b) } != 0
    {
        // SAFETY: tiền điều kiện của hàm này gồm mọi tiền điều kiện của hàm được gọi.
        return unsafe { dispatch_matmul_checked(out, a, b, forbidden, ws, ws_bytes) };
    }
    map_status(status)
}

/// Workspace của [`dispatch_matmul_fast_checked`]: đủ cho kernel fast, và cho kernel ref khi phải
/// tính lại vì NaN (ref cần 0 byte với f32/f64; với bf16/f16 cần chỗ cho a, b, out ở f32).
/// # Safety
/// `exec` (nếu có) là ctx đã init của [`matmul_avx2_executor`]; CPU có AVX2, FMA, F16C. Chỉ đọc
/// descriptor, không đọc data.
pub(crate) unsafe fn fast_matmul_workspace(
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
pub(crate) fn autocast_dest_for_call(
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
pub(crate) unsafe fn dispatch_matmul_autocast_out_checked(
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
    let direct = |ws: *mut c_void, ws_bytes: usize, out: &MllTensor| match route {
        // Route Blas là route của lane ref và lane gpu; lane gpu tự quyết từng lời gọi.
        // SAFETY: `direct` chỉ được gọi trong hàm này, với `out`, `ws` của hàm hoặc với temp và
        // phần `ws` còn lại sau temp (đã kiểm dưới đây); điều kiện còn lại theo `# Safety`.
        mll_core::plan::types::MatmulRoute::Blas => unsafe {
            dispatch_matmul_gpu_checked(out, a, b, forbidden, ws, ws_bytes)
        },
        mll_core::plan::types::MatmulRoute::Own
        | mll_core::plan::types::MatmulRoute::OwnBatched => {
            // SAFETY: như nhánh trên; route Own là của làn fast nên CPU có lệnh theo `# Safety`.
            unsafe { dispatch_matmul_fast_checked(out, a, b, forbidden, ws, ws_bytes) }
        }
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_softmax_workspace(out, x),
            KernelPath::Fast => kernels::mll_softmax_avx2_workspace(out, x),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_dense_attention_workspace(out, q, k, v),
            KernelPath::Fast => kernels::mll_dense_attention_avx2_workspace(out, q, k, v),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    let status = {
        // `mll_dense_attention_avx2` gọi `mll_matmul` (OpenBLAS): giữ chốt OpenBLAS suốt
        // lời gọi. Đường ref không gọi OpenBLAS nên không lấy chốt.
        let _gate = matches!(path, KernelPath::Fast).then(lock_openblas_gate);
        // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
        // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
        // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_scale_workspace(out, x, alpha),
            KernelPath::Fast => kernels::mll_scale_avx2_workspace(out, x, alpha),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_axpy_workspace(y, x, alpha),
            KernelPath::Fast => kernels::mll_axpy_avx2_workspace(y, x, alpha),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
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
    // SAFETY: closure chỉ chạy sau khi `PoolMemory::check_call` đạt. `ws_ptr`, `ws_len` đã qua
    // `workspace_ptr_and_needed`. Bộ nhớ của tensor và `ws` hợp lệ, không ai khác ghi, CPU có
    // lệnh của làn đã chọn: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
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
    // SAFETY: closure chỉ chạy sau khi `PoolMemory::check_call` đạt. `ws_ptr`, `ws_len` đã qua
    // `workspace_ptr_and_needed`. Bộ nhớ của tensor và `ws` hợp lệ, không ai khác ghi: theo
    // `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_silu_workspace(out, x),
            KernelPath::Fast => kernels::mll_silu_avx2_workspace(out, x),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_relu_workspace(out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_gelu_workspace(out, x),
            KernelPath::Fast => kernels::mll_gelu_avx2_workspace(out, x),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_add_workspace(out, a, b),
            KernelPath::Fast => kernels::mll_add_avx2_workspace(out, a, b),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_sub_workspace(out, a, b),
            KernelPath::Fast => kernels::mll_sub_avx2_workspace(out, a, b),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_mul_workspace(out, a, b),
            KernelPath::Fast => kernels::mll_mul_avx2_workspace(out, a, b),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_div_workspace(out, a, b),
            KernelPath::Fast => kernels::mll_div_avx2_workspace(out, a, b),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_minimum_workspace(out, a, b),
            KernelPath::Fast => kernels::mll_minimum_avx2_workspace(out, a, b),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_maximum_workspace(out, a, b),
            KernelPath::Fast => kernels::mll_maximum_avx2_workspace(out, a, b),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_eq_workspace(out, a, b),
            KernelPath::Fast => kernels::mll_eq_avx2_workspace(out, a, b),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_lt_workspace(out, a, b),
            KernelPath::Fast => kernels::mll_lt_avx2_workspace(out, a, b),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_cast_workspace(out, x),
            KernelPath::Fast => kernels::mll_cast_avx2_workspace(out, x),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_cross_entropy_workspace(out, logits, target),
            KernelPath::Fast => kernels::mll_cross_entropy_avx2_workspace(out, logits, target),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_embedding_workspace(out, idx, weight),
            KernelPath::Fast => kernels::mll_embedding_avx2_workspace(out, idx, weight),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_masked_fill_workspace(out, x, mask, value),
            KernelPath::Fast => kernels::mll_masked_fill_avx2_workspace(out, x, mask, value),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_rmsnorm_workspace(out, x, weight, eps),
            KernelPath::Fast => kernels::mll_rmsnorm_avx2_workspace(out, x, weight, eps),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_layernorm_workspace(out, x, weight, bias, eps),
            KernelPath::Fast => kernels::mll_layernorm_avx2_workspace(out, x, weight, bias, eps),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_sum_workspace(out, x),
            KernelPath::Fast => kernels::mll_sum_avx2_workspace(out, x),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_mean_workspace(out, x),
            KernelPath::Fast => kernels::mll_mean_avx2_workspace(out, x),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_max_workspace(out, x),
            KernelPath::Fast => kernels::mll_max_avx2_workspace(out, x),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_rope_workspace(out, x, cos, sin),
            KernelPath::Fast => kernels::mll_rope_avx2_workspace(out, x, cos, sin),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_argmax_workspace(out, x),
            KernelPath::Fast => kernels::mll_argmax_avx2_workspace(out, x),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_sample_workspace(out, logits, temperature, top_k, seed) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_copy_workspace(out, src) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_topk_workspace(values, indices, x, k),
            KernelPath::Fast => kernels::mll_topk_avx2_workspace(values, indices, x, k),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_adamw_step_workspace(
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
            ),
            KernelPath::Fast => kernels::mll_adamw_step_avx2_workspace(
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
            ),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_amp_unscale_check_workspace(grad, found_inf, inv_scale),
            KernelPath::Fast => {
                kernels::mll_amp_unscale_check_avx2_workspace(grad, found_inf, inv_scale)
            }
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
    let status = unsafe { kernel(grad, found_inf, inv_scale, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của `add` (lane backward/binary_bwd) qua kernel ref
/// `mll_add_backward`; giữ chữ ký không nhận `KernelPath`, chọn lane xem
/// [`dispatch_add_backward_lane_checked`]. Kernel backward không có bản AVX2 thì
/// wrapper của nó không nhận `KernelPath`: mọi plan đều chạy ref.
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
    // SAFETY: điều kiện của caller chuyển nguyên sang hàm theo lane; làn ref không cần AVX2.
    unsafe {
        dispatch_add_backward_lane_checked(
            grad_a,
            grad_b,
            grad_out,
            a,
            b,
            KernelPath::Ref,
            forbidden,
            ws,
            ws_bytes,
        )
    }
}

/// Backward của `add` theo lane: `KernelPath::Ref` gọi `mll_add_backward`,
/// `KernelPath::Fast` gọi `mll_add_backward_avx2` (f32 liền khối, cùng
/// shape hoặc một bên chỉ broadcast ở các chiều đầu; mọi trường hợp khác chính kernel ref chạy bên trong). Hai lane trùng bit, cùng mã
/// trạng thái và cùng workspace.
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_add_backward_lane_checked(
    grad_a: &MllTensor,
    grad_b: &MllTensor,
    grad_out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_a, grad_b, grad_out, a, b], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_add_backward,
        KernelPath::Fast => kernels::mll_add_backward_avx2,
    };
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_add_backward_workspace(grad_a, grad_b, grad_out, a, b),
            KernelPath::Fast => {
                kernels::mll_add_backward_avx2_workspace(grad_a, grad_b, grad_out, a, b)
            }
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
    let status = unsafe { kernel(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của `sub` (lane backward/binary_bwd) qua kernel ref
/// `mll_sub_backward`; giữ chữ ký không nhận `KernelPath`, chọn lane xem
/// [`dispatch_sub_backward_lane_checked`].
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
    // SAFETY: điều kiện của caller chuyển nguyên sang hàm theo lane; làn ref không cần AVX2.
    unsafe {
        dispatch_sub_backward_lane_checked(
            grad_a,
            grad_b,
            grad_out,
            a,
            b,
            KernelPath::Ref,
            forbidden,
            ws,
            ws_bytes,
        )
    }
}

/// Backward của `sub` theo lane: `KernelPath::Ref` gọi `mll_sub_backward`,
/// `KernelPath::Fast` gọi `mll_sub_backward_avx2` (phạm vi như add;
/// mọi trường hợp khác chính kernel ref chạy bên trong). Hai lane trùng bit, cùng mã
/// trạng thái và cùng workspace.
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_sub_backward_lane_checked(
    grad_a: &MllTensor,
    grad_b: &MllTensor,
    grad_out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_a, grad_b, grad_out, a, b], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_sub_backward,
        KernelPath::Fast => kernels::mll_sub_backward_avx2,
    };
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_sub_backward_workspace(grad_a, grad_b, grad_out, a, b),
            KernelPath::Fast => {
                kernels::mll_sub_backward_avx2_workspace(grad_a, grad_b, grad_out, a, b)
            }
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
    let status = unsafe { kernel(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của `mul` (lane backward/binary_bwd) qua kernel ref
/// `mll_mul_backward`; giữ chữ ký không nhận `KernelPath`, chọn lane xem
/// [`dispatch_mul_backward_lane_checked`].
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
    // SAFETY: điều kiện của caller chuyển nguyên sang hàm theo lane; làn ref không cần AVX2.
    unsafe {
        dispatch_mul_backward_lane_checked(
            grad_a,
            grad_b,
            grad_out,
            a,
            b,
            KernelPath::Ref,
            forbidden,
            ws,
            ws_bytes,
        )
    }
}

/// Backward của `mul` theo lane: `KernelPath::Ref` gọi `mll_mul_backward`,
/// `KernelPath::Fast` gọi `mll_mul_backward_avx2` (phạm vi như add;
/// mọi trường hợp khác chính kernel ref chạy bên trong). Hai lane trùng bit, cùng mã
/// trạng thái và cùng workspace.
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_mul_backward_lane_checked(
    grad_a: &MllTensor,
    grad_b: &MllTensor,
    grad_out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_a, grad_b, grad_out, a, b], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_mul_backward,
        KernelPath::Fast => kernels::mll_mul_backward_avx2,
    };
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_mul_backward_workspace(grad_a, grad_b, grad_out, a, b),
            KernelPath::Fast => {
                kernels::mll_mul_backward_avx2_workspace(grad_a, grad_b, grad_out, a, b)
            }
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
    let status = unsafe { kernel(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len) };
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_div_backward_workspace(grad_a, grad_b, grad_out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_maximum_backward_workspace(grad_a, grad_b, grad_out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_minimum_backward_workspace(grad_a, grad_b, grad_out, a, b) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
    let status =
        unsafe { kernels::mll_minimum_backward(grad_a, grad_b, grad_out, a, b, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của cross-entropy mean (lane backward/cross_entropy_backward) qua kernel ref
/// `mll_cross_entropy_backward`; giữ chữ ký không nhận `KernelPath`, chọn lane xem
/// [`dispatch_cross_entropy_backward_lane_checked`].
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
pub unsafe fn dispatch_cross_entropy_backward_checked(
    grad_logits: &MllTensor,
    grad_out: &MllTensor,
    logits: &MllTensor,
    target: &MllTensor,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    // SAFETY: điều kiện của caller chuyển nguyên sang hàm theo lane; làn ref không cần AVX2.
    unsafe {
        dispatch_cross_entropy_backward_lane_checked(
            grad_logits,
            grad_out,
            logits,
            target,
            KernelPath::Ref,
            forbidden,
            ws,
            ws_bytes,
        )
    }
}

/// Backward của cross-entropy mean theo lane: `KernelPath::Ref` gọi `mll_cross_entropy_backward`,
/// `KernelPath::Fast` gọi `mll_cross_entropy_backward_avx2` (expf theo lô,
/// bốn hàng một lượt cho f32 liền khối; mọi trường hợp khác chính kernel ref chạy bên trong). Hai lane trùng bit, cùng mã
/// trạng thái và cùng workspace.
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_cross_entropy_backward_lane_checked(
    grad_logits: &MllTensor,
    grad_out: &MllTensor,
    logits: &MllTensor,
    target: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_logits, grad_out, logits, target], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_cross_entropy_backward,
        KernelPath::Fast => kernels::mll_cross_entropy_backward_avx2,
    };
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => {
                kernels::mll_cross_entropy_backward_workspace(grad_logits, grad_out, logits, target)
            }
            KernelPath::Fast => kernels::mll_cross_entropy_backward_avx2_workspace(
                grad_logits,
                grad_out,
                logits,
                target,
            ),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
    let status = unsafe { kernel(grad_logits, grad_out, logits, target, ws_ptr, ws_len) };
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dense_attention_backward_workspace_for(
    path: KernelPath,
    grad_q: &MllTensor,
    grad_k: &MllTensor,
    grad_v: &MllTensor,
    grad_out: &MllTensor,
    q: &MllTensor,
    k: &MllTensor,
    v: &MllTensor,
) -> usize {
    // SAFETY: struct descriptor hợp lệ và CPU có lệnh của làn theo `# Safety`; cả hai hàm
    // `*_workspace` chỉ đọc descriptor, không đọc data.
    unsafe {
        match path {
            KernelPath::Ref => kernels::mll_dense_attention_backward_workspace(
                grad_q, grad_k, grad_v, grad_out, q, k, v,
            ),
            KernelPath::Fast => kernels::mll_dense_attention_backward_avx2_workspace(
                grad_q, grad_k, grad_v, grad_out, q, k, v,
            ),
        }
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
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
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
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed =
        unsafe { kernels::mll_embedding_backward_workspace(grad_weight, grad_out, idx, weight) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
    let status = unsafe {
        kernels::mll_embedding_backward(grad_weight, grad_out, idx, weight, ws_ptr, ws_len)
    };
    map_status(status)
}

/// Backward của gelu exact (lane backward/gelu_bwd) qua kernel ref
/// `mll_gelu_backward`; giữ chữ ký không nhận `KernelPath`, chọn lane xem
/// [`dispatch_gelu_backward_lane_checked`]. Header: không có tham số vô hướng.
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
    // SAFETY: điều kiện của caller chuyển nguyên sang hàm theo lane; làn ref không cần AVX2.
    unsafe {
        dispatch_gelu_backward_lane_checked(
            grad_x,
            grad_out,
            x,
            KernelPath::Ref,
            forbidden,
            ws,
            ws_bytes,
        )
    }
}

/// Backward của gelu theo lane: `KernelPath::Ref` gọi `mll_gelu_backward`,
/// `KernelPath::Fast` gọi `mll_gelu_backward_avx2` (erff/expf theo lô cho f32
/// liền khối; mọi trường hợp khác chính kernel ref chạy bên trong). Hai lane
/// trùng bit và cùng mã trạng thái; workspace của cả hai là 0.
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
pub unsafe fn dispatch_gelu_backward_lane_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, x], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_gelu_backward,
        KernelPath::Fast => kernels::mll_gelu_backward_avx2,
    };
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_gelu_backward_workspace(grad_x, grad_out, x),
            KernelPath::Fast => kernels::mll_gelu_backward_avx2_workspace(grad_x, grad_out, x),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
    let status = unsafe { kernel(grad_x, grad_out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của layernorm (lane backward/layernorm_bwd) qua kernel ref
/// `mll_layernorm_backward`; giữ chữ ký không nhận `KernelPath`, chọn lane xem
/// [`dispatch_layernorm_backward_lane_checked`].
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
    // SAFETY: điều kiện của caller chuyển nguyên sang hàm theo lane; làn ref không cần AVX2.
    unsafe {
        dispatch_layernorm_backward_lane_checked(
            grad_x,
            grad_weight,
            grad_bias,
            grad_out,
            x,
            weight,
            bias,
            eps,
            KernelPath::Ref,
            forbidden,
            ws,
            ws_bytes,
        )
    }
}

/// Backward của layernorm theo lane: `KernelPath::Ref` gọi `mll_layernorm_backward`,
/// `KernelPath::Fast` gọi `mll_layernorm_backward_avx2` (f32 liền khối;
/// mọi trường hợp khác chính kernel ref chạy bên trong). Hai lane trùng bit, cùng mã
/// trạng thái và cùng workspace.
///
/// Cổng `eps` y hệt forward `dispatch_layernorm_checked`: finite +
/// độ lớn theo dtype của `grad_x` (header backward: NaN/âm/+inf và, với
/// f32-kind, eps > FLT_MAX -> `MLL_E_ARG`; dấu âm kernel tự kiểm ở
/// bước sau cổng finite như forward, dispatcher không lặp lại).
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
#[allow(clippy::too_many_arguments)]
pub unsafe fn dispatch_layernorm_backward_lane_checked(
    grad_x: &MllTensor,
    grad_weight: &MllTensor,
    grad_bias: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    weight: &MllTensor,
    bias: &MllTensor,
    eps: f64,
    path: KernelPath,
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
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        f64,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_layernorm_backward,
        KernelPath::Fast => kernels::mll_layernorm_backward_avx2,
    };
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_layernorm_backward_workspace(
                grad_x,
                grad_weight,
                grad_bias,
                grad_out,
                x,
                weight,
                bias,
                eps,
            ),
            KernelPath::Fast => kernels::mll_layernorm_backward_avx2_workspace(
                grad_x,
                grad_weight,
                grad_bias,
                grad_out,
                x,
                weight,
                bias,
                eps,
            ),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
    let status = unsafe {
        kernel(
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_masked_fill_backward_workspace(grad_x, grad_out, x, mask) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
/// Đường cặp: khi `matmul_backward_pair_split` nhận ca (pha 2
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_sum_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_mean_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_max_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe {
        kernels::mll_rmsnorm_backward_workspace(grad_x, grad_weight, grad_out, x, weight, eps)
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_rope_backward_workspace(grad_x, grad_out, x, cos, sin) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_silu_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
    let status = unsafe { kernels::mll_silu_backward(grad_x, grad_out, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Backward của relu (lane backward/silu_bwd) qua kernel ref
/// `mll_relu_backward`; giữ chữ ký không nhận `KernelPath`, chọn lane xem
/// [`dispatch_relu_backward_lane_checked`].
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
    // SAFETY: điều kiện của caller chuyển nguyên sang hàm theo lane; làn ref không cần AVX2.
    unsafe {
        dispatch_relu_backward_lane_checked(
            grad_x,
            grad_out,
            x,
            KernelPath::Ref,
            forbidden,
            ws,
            ws_bytes,
        )
    }
}

/// Backward của relu theo lane: `KernelPath::Ref` gọi `mll_relu_backward`,
/// `KernelPath::Fast` gọi `mll_relu_backward_avx2` (chọn theo phần tử cho f32 liền khối;
/// mọi trường hợp khác chính kernel ref chạy bên trong). Hai lane trùng bit, cùng mã
/// trạng thái và cùng workspace.
/// # Safety
/// Điều kiện như [`dispatch_add_backward_checked`].
/// - Làn fast chỉ chạy trên CPU có AVX2, FMA, F16C ([`crate::cpu_features::check_fast_cpu`]).
pub unsafe fn dispatch_relu_backward_lane_checked(
    grad_x: &MllTensor,
    grad_out: &MllTensor,
    x: &MllTensor,
    path: KernelPath,
    forbidden: &[(usize, usize)],
    ws: *mut c_void,
    ws_bytes: usize,
) -> Result<(), DispatchError> {
    check_descriptors_outside(&[grad_x, grad_out, x], forbidden)?;
    let kernel: unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> crate::ffi::MllStatus = match path {
        KernelPath::Ref => kernels::mll_relu_backward,
        KernelPath::Fast => kernels::mll_relu_backward_avx2,
    };
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor; CPU có lệnh của làn theo `# Safety` của hàm.
    let needed = unsafe {
        match path {
            KernelPath::Ref => kernels::mll_relu_backward_workspace(grad_x, grad_out, x),
            KernelPath::Fast => kernels::mll_relu_backward_avx2_workspace(grad_x, grad_out, x),
        }
    };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi, CPU có lệnh của làn đã chọn: theo `# Safety` của hàm.
    let status = unsafe { kernel(grad_x, grad_out, x, ws_ptr, ws_len) };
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_softmax_backward_workspace(grad_x, grad_out, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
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
    // SAFETY: hàm `*_workspace` chỉ đọc descriptor; `check_descriptors_outside` ở trên đã kiểm
    // cấu trúc của từng descriptor.
    let needed = unsafe { kernels::mll_view_backward_workspace(grad_x, grad_out, view_y, x) };
    let (ws_ptr, ws_len) = workspace_ptr_and_needed(needed, ws, ws_bytes)?;
    // SAFETY: cấu trúc descriptor đã kiểm ở trên; `ws_ptr`, `ws_len` vừa qua
    // `workspace_ptr_and_needed` (đủ byte, căn lề). Bộ nhớ của tensor và `ws` hợp lệ, không ai
    // khác ghi: theo `# Safety` của hàm.
    let status = unsafe { kernels::mll_view_backward(grad_x, grad_out, view_y, x, ws_ptr, ws_len) };
    map_status(status)
}

/// Làn của kernel matmul theo `route`, cũng là làn của các copy chèn quanh nó.
pub(crate) fn matmul_route_path(route: MatmulRoute) -> KernelPath {
    match route {
        MatmulRoute::Blas => KernelPath::Ref,
        MatmulRoute::Own | MatmulRoute::OwnBatched => KernelPath::Fast,
    }
}

/// Số byte workspace của một matmul theo `route`; `out_dtype` thay dtype của `out` khi kernel sẽ
/// ghi vào vùng tạm autocast. Route fast trên CPU thiếu lệnh trả 0: lượt chạy báo N-0039.
///
/// Các hàm hỏi workspace ở đây chỉ đọc descriptor, không đọc dữ liệu của tensor.
pub(crate) fn matmul_workspace(
    out: &TensorView<'_>,
    a: &TensorView<'_>,
    b: &TensorView<'_>,
    route: MatmulRoute,
    out_dtype: Option<DType>,
) -> usize {
    let mut out = *out.desc();
    if let Some(dtype) = out_dtype {
        out.dtype = dtype.code();
    }
    let (a, b) = (a.desc(), b.desc());
    match matmul_route_path(route) {
        // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
        KernelPath::Ref => unsafe { kernels::mll_matmul_workspace(&out, a, b) },
        KernelPath::Fast if check_path(KernelPath::Fast).is_err() => 0,
        KernelPath::Fast => {
            // Như `dispatch_matmul_fast_checked`: có executor thì workspace theo số luồng của nó.
            ensure_matmul_avx2_executor_once();
            // SAFETY: như trên; executor đã init ngay trước, CPU đủ lệnh.
            unsafe { fast_matmul_workspace(matmul_avx2_executor(), &out, a, b) }
        }
    }
}

/// Số byte workspace của dense_attention trên `path`; 0 khi CPU không chạy được làn đó.
pub(crate) fn dense_attention_workspace(
    path: KernelPath,
    out: &TensorView<'_>,
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    v: &TensorView<'_>,
) -> usize {
    if check_path(path).is_err() {
        return 0;
    }
    let (out, q, k, v) = (out.desc(), q.desc(), k.desc(), v.desc());
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor; CPU chạy được `path`.
    unsafe {
        match path {
            KernelPath::Ref => kernels::mll_dense_attention_workspace(out, q, k, v),
            KernelPath::Fast => kernels::mll_dense_attention_avx2_workspace(out, q, k, v),
        }
    }
}

/// Số byte workspace của paged_attention, chung cho hai làn.
pub(crate) fn paged_attention_workspace(
    out: &TensorView<'_>,
    q: &TensorView<'_>,
    kv_cache: &KvCacheView<'_>,
    block_table: &TensorView<'_>,
    tok_seq: &TensorView<'_>,
    ctx_len: &TensorView<'_>,
) -> usize {
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe {
        kernels::mll_paged_attention_workspace(
            out.desc(),
            q.desc(),
            kv_cache.desc(),
            block_table.desc(),
            tok_seq.desc(),
            ctx_len.desc(),
        )
    }
}

/// Số byte workspace của paged_kv_write.
pub(crate) fn paged_kv_write_workspace(
    kv_cache: &KvCacheView<'_>,
    k_new: &TensorView<'_>,
    v_new: &TensorView<'_>,
    block_table: &TensorView<'_>,
    tok_seq: &TensorView<'_>,
    tok_pos: &TensorView<'_>,
) -> usize {
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe {
        kernels::mll_paged_kv_write_workspace(
            kv_cache.desc(),
            k_new.desc(),
            v_new.desc(),
            block_table.desc(),
            tok_seq.desc(),
            tok_pos.desc(),
        )
    }
}

/// Kernel backward một toán hạng, một gradient.
#[derive(Debug, Clone, Copy)]
pub(crate) enum UnaryGrad {
    Softmax,
    Silu,
    Relu,
    Gelu,
    Reduce(ReduceGradKind),
}

/// Số byte workspace của copy, chung cho hai làn.
pub(crate) fn copy_workspace(out: &TensorView<'_>, src: &TensorView<'_>) -> usize {
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe { kernels::mll_copy_workspace(out.desc(), src.desc()) }
}

/// Số byte workspace của cast trên `path`; 0 khi CPU không chạy được làn đó.
pub(crate) fn cast_workspace(path: KernelPath, out: &TensorView<'_>, x: &TensorView<'_>) -> usize {
    if check_path(path).is_err() {
        return 0;
    }
    let (out, x) = (out.desc(), x.desc());
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor; CPU chạy được `path`.
    unsafe {
        match path {
            KernelPath::Ref => kernels::mll_cast_workspace(out, x),
            KernelPath::Fast => kernels::mll_cast_avx2_workspace(out, x),
        }
    }
}

/// Số byte workspace của scale trên `path`; 0 khi CPU không chạy được làn đó.
pub(crate) fn scale_workspace(
    path: KernelPath,
    out: &TensorView<'_>,
    x: &TensorView<'_>,
    alpha: f64,
) -> usize {
    if check_path(path).is_err() {
        return 0;
    }
    let (out, x) = (out.desc(), x.desc());
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor; CPU chạy được `path`.
    unsafe {
        match path {
            KernelPath::Ref => kernels::mll_scale_workspace(out, x, alpha),
            KernelPath::Fast => kernels::mll_scale_avx2_workspace(out, x, alpha),
        }
    }
}

/// Số byte workspace của axpy trên `path`; 0 khi CPU không chạy được làn đó.
pub(crate) fn axpy_workspace(
    path: KernelPath,
    y: &TensorView<'_>,
    x: &TensorView<'_>,
    alpha: f64,
) -> usize {
    if check_path(path).is_err() {
        return 0;
    }
    let (y, x) = (y.desc(), x.desc());
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor; CPU chạy được `path`.
    unsafe {
        match path {
            KernelPath::Ref => kernels::mll_axpy_workspace(y, x, alpha),
            KernelPath::Fast => kernels::mll_axpy_avx2_workspace(y, x, alpha),
        }
    }
}

/// Số byte workspace của [`CallEnv::unary_backward`]; gelu, relu: hai làn cùng là 0.
pub(crate) fn unary_backward_workspace(
    kind: UnaryGrad,
    grad_x: &TensorView<'_>,
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
) -> usize {
    let query = match kind {
        UnaryGrad::Softmax => kernels::mll_softmax_backward_workspace,
        UnaryGrad::Silu => kernels::mll_silu_backward_workspace,
        UnaryGrad::Relu => kernels::mll_relu_backward_workspace,
        UnaryGrad::Gelu => kernels::mll_gelu_backward_workspace,
        UnaryGrad::Reduce(ReduceGradKind::Sum) => kernels::mll_sum_backward_workspace,
        UnaryGrad::Reduce(ReduceGradKind::Mean) => kernels::mll_mean_backward_workspace,
        UnaryGrad::Reduce(ReduceGradKind::Max) => kernels::mll_max_backward_workspace,
    };
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe { query(grad_x.desc(), grad_out.desc(), x.desc()) }
}

/// Số byte workspace của [`CallEnv::binary_backward`].
pub(crate) fn binary_backward_workspace(
    kind: BinaryKind,
    grad_a: &TensorView<'_>,
    grad_b: &TensorView<'_>,
    grad_out: &TensorView<'_>,
    a: &TensorView<'_>,
    b: &TensorView<'_>,
) -> usize {
    let query = match kind {
        BinaryKind::Add => kernels::mll_add_backward_workspace,
        BinaryKind::Sub => kernels::mll_sub_backward_workspace,
        BinaryKind::Mul => kernels::mll_mul_backward_workspace,
        BinaryKind::Div => kernels::mll_div_backward_workspace,
        BinaryKind::Max => kernels::mll_maximum_backward_workspace,
        BinaryKind::Min => kernels::mll_minimum_backward_workspace,
    };
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe {
        query(
            grad_a.desc(),
            grad_b.desc(),
            grad_out.desc(),
            a.desc(),
            b.desc(),
        )
    }
}

/// Số byte workspace của [`CallEnv::matmul_backward`].
pub(crate) fn matmul_backward_workspace(
    grad_a: &TensorView<'_>,
    grad_b: &TensorView<'_>,
    grad_out: &TensorView<'_>,
    a: &TensorView<'_>,
    b: &TensorView<'_>,
) -> usize {
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe {
        kernels::mll_matmul_backward_workspace(
            grad_a.desc(),
            grad_b.desc(),
            grad_out.desc(),
            a.desc(),
            b.desc(),
        )
    }
}

/// Số byte workspace của [`CallEnv::rmsnorm_backward`].
pub(crate) fn rmsnorm_backward_workspace(
    grad_x: &TensorView<'_>,
    grad_weight: &TensorView<'_>,
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    weight: &TensorView<'_>,
    eps: f64,
) -> usize {
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe {
        kernels::mll_rmsnorm_backward_workspace(
            grad_x.desc(),
            grad_weight.desc(),
            grad_out.desc(),
            x.desc(),
            weight.desc(),
            eps,
        )
    }
}

/// Số byte workspace của [`CallEnv::layernorm_backward`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn layernorm_backward_workspace(
    grad_x: &TensorView<'_>,
    grad_weight: &TensorView<'_>,
    grad_bias: &TensorView<'_>,
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    weight: &TensorView<'_>,
    bias: &TensorView<'_>,
    eps: f64,
) -> usize {
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe {
        kernels::mll_layernorm_backward_workspace(
            grad_x.desc(),
            grad_weight.desc(),
            grad_bias.desc(),
            grad_out.desc(),
            x.desc(),
            weight.desc(),
            bias.desc(),
            eps,
        )
    }
}

/// Số byte workspace của [`CallEnv::cross_entropy_backward`].
pub(crate) fn cross_entropy_backward_workspace(
    grad_logits: &TensorView<'_>,
    grad_out: &TensorView<'_>,
    logits: &TensorView<'_>,
    target: &TensorView<'_>,
) -> usize {
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe {
        kernels::mll_cross_entropy_backward_workspace(
            grad_logits.desc(),
            grad_out.desc(),
            logits.desc(),
            target.desc(),
        )
    }
}

/// Số byte workspace của [`CallEnv::embedding_backward`].
pub(crate) fn embedding_backward_workspace(
    grad_weight: &TensorView<'_>,
    grad_out: &TensorView<'_>,
    idx: &TensorView<'_>,
    weight: &TensorView<'_>,
) -> usize {
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe {
        kernels::mll_embedding_backward_workspace(
            grad_weight.desc(),
            grad_out.desc(),
            idx.desc(),
            weight.desc(),
        )
    }
}

/// Số byte workspace của [`CallEnv::masked_fill_backward`].
pub(crate) fn masked_fill_backward_workspace(
    grad_x: &TensorView<'_>,
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    mask: &TensorView<'_>,
) -> usize {
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe {
        kernels::mll_masked_fill_backward_workspace(
            grad_x.desc(),
            grad_out.desc(),
            x.desc(),
            mask.desc(),
        )
    }
}

/// Số byte workspace của [`CallEnv::rope_backward`].
pub(crate) fn rope_backward_workspace(
    grad_x: &TensorView<'_>,
    grad_out: &TensorView<'_>,
    x: &TensorView<'_>,
    cos: &TensorView<'_>,
    sin: &TensorView<'_>,
) -> usize {
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor.
    unsafe {
        kernels::mll_rope_backward_workspace(
            grad_x.desc(),
            grad_out.desc(),
            x.desc(),
            cos.desc(),
            sin.desc(),
        )
    }
}

/// Số byte workspace của [`CallEnv::dense_attention_backward`] trên `path`; 0 khi CPU không chạy
/// được làn đó.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dense_attention_backward_workspace(
    path: KernelPath,
    grad_q: &TensorView<'_>,
    grad_k: &TensorView<'_>,
    grad_v: &TensorView<'_>,
    grad_out: &TensorView<'_>,
    q: &TensorView<'_>,
    k: &TensorView<'_>,
    v: &TensorView<'_>,
) -> usize {
    if check_path(path).is_err() {
        return 0;
    }
    // SAFETY: descriptor của view đúng hạng; hàm chỉ đọc descriptor; CPU chạy được `path`.
    unsafe {
        dense_attention_backward_workspace_for(
            path,
            grad_q.desc(),
            grad_k.desc(),
            grad_v.desc(),
            grad_out.desc(),
            q.desc(),
            k.desc(),
            v.desc(),
        )
    }
}

/// Lời gọi kernel xuôi và backward an toàn trên view đã kiểm, mỗi kernel một phương thức.
///
/// Điều kiện `# Safety` của các `dispatch_*_checked` bên dưới được bảo đảm như sau:
/// - khoảng byte của mỗi tensor nằm trong arena còn sống và địa chỉ đầu căn theo phần tử:
///   [`TensorView`] chỉ dựng được sau khi kiểm hai điều đó;
/// - workspace hợp lệ và rời arena: [`CallEnv`] giữ nó độc quyền; độ dài và căn lề do
///   `workspace_ptr_and_needed` kiểm trong từng hàm;
/// - không ai khác ghi trong lúc gọi: view và `CallEnv` đều `!Send`, arena được mượn độc quyền
///   (hoặc theo cam kết của `ArenaPtr::from_raw`);
/// - struct descriptor nằm trong `TensorView` của bên gọi, không thể nằm trong arena đang mượn;
/// - CPU có đủ lệnh của làn fast: [`CallEnv`] kiểm lúc dựng; phương thức nhận làn hay route
///   riêng thì kiểm lại cho làn đó;
/// - vùng pool KV của `KvCacheView` hợp lệ và không ai khác ghi theo cam kết của
///   `KvPool::from_shared`; alias vật lý với toán hạng khác và workspace do
///   `PoolMemory::check_call` kiểm trước kernel.
///
/// Dtype, shape giữa các tensor, chỉ số trong dữ liệu và chồng lấn do kernel C kiểm trước lần
/// ghi đầu tiên, cùng thứ tự và mã lỗi như khi gọi thẳng `dispatch_*_checked`.
impl CallEnv<'_> {
    pub(crate) fn adamw_step(
        &mut self,
        tensors: &AdamwTensors<'_>,
        params: &AdamwParams,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_adamw_step_checked(
                tensors.param.desc(),
                tensors.grad.desc(),
                tensors.exp_avg.desc(),
                tensors.exp_avg_sq.desc(),
                params.step,
                params.lr,
                params.beta1,
                params.beta2,
                params.weight_decay,
                params.eps,
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    /// Chỉ ghi 1.0 vào `found_inf`, không bao giờ ghi 0.
    pub(crate) fn amp_unscale_check(
        &mut self,
        grad: &TensorView<'_>,
        found_inf: &TensorView<'_>,
        inv_scale: f64,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        let (grad, found_inf) = (grad.desc(), found_inf.desc());
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_amp_unscale_check_checked(
                grad, found_inf, inv_scale, path, forbidden, ws, ws_bytes,
            )
        }
    }

    pub(crate) fn silu(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe { dispatch_silu_checked(out.desc(), x.desc(), path, forbidden, ws, ws_bytes) }
    }

    pub(crate) fn relu(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (_, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe { dispatch_relu_checked(out.desc(), x.desc(), forbidden, ws, ws_bytes) }
    }

    pub(crate) fn gelu(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe { dispatch_gelu_checked(out.desc(), x.desc(), path, forbidden, ws, ws_bytes) }
    }

    pub(crate) fn minimum(
        &mut self,
        out: &TensorView<'_>,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_minimum_checked(
                out.desc(),
                a.desc(),
                b.desc(),
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn maximum(
        &mut self,
        out: &TensorView<'_>,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_maximum_checked(
                out.desc(),
                a.desc(),
                b.desc(),
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn eq(
        &mut self,
        out: &TensorView<'_>,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_eq_checked(
                out.desc(),
                a.desc(),
                b.desc(),
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn lt(
        &mut self,
        out: &TensorView<'_>,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_lt_checked(
                out.desc(),
                a.desc(),
                b.desc(),
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn cast(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        self.cast_on(self.path(), out, x)
    }

    /// [`CallEnv::cast`] trên làn cho trước: copy chèn quanh matmul đi theo route của matmul.
    pub(crate) fn cast_on(
        &mut self,
        path: KernelPath,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        check_path(path)?;
        let (_, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm, CPU chạy được `path`; xem tài liệu của khối
        // `impl` này.
        unsafe { dispatch_cast_checked(out.desc(), x.desc(), path, forbidden, ws, ws_bytes) }
    }

    /// Phép nhị phân `op`; có `pool` thì tensor lớn chia cho các worker
    /// ([`dispatch_binary_parallel`]), không có thì tuần tự.
    pub(crate) fn binary(
        &mut self,
        op: BinaryOpKind,
        pool: Option<&crate::thread_pool::ThreadPool>,
        out: &TensorView<'_>,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        let (out, a, b) = (out.desc(), a.desc(), b.desc());
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này. Chia luồng chỉ
        // khi `out` liền, không giao `a`, `b` (`binary_parallel_numel`), nên các khoảng ghi của
        // worker rời nhau; `execute_batch` chờ mọi khoảng xong mới trả về hay unwind.
        unsafe {
            match pool {
                Some(pool) => {
                    dispatch_binary_parallel(pool, out, a, b, op, path, forbidden, ws, ws_bytes)
                }
                None => dispatch_binary_sequential(out, a, b, op, path, forbidden, ws, ws_bytes),
            }
        }
    }

    /// Matmul theo `route`, qua vùng tạm khi `autocast_dest` khác dtype của `out`
    /// ([`dispatch_matmul_autocast_out_checked`]).
    ///
    /// Kernel chia luồng (executor AVX2, cặp OpenBLAS, GPU) đều chối `out` tự chồng trước khi
    /// ghi: `MLL_E_LAYOUT` của `mm_plan_layout`, `fa_plan_layout`. Hai lời gọi từ hai luồng đợi
    /// nhau ở chốt OpenBLAS hoặc `serial_lock` của executor.
    pub(crate) fn matmul(
        &mut self,
        out: &TensorView<'_>,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
        route: MatmulRoute,
        autocast_dest: Option<DType>,
    ) -> Result<(), DispatchError> {
        let route_path = matmul_route_path(route);
        check_path(route_path)?;
        let (_, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm, CPU chạy được route; xem tài liệu của khối `impl`
        // này. Vùng tạm autocast nằm trong workspace nên rời mọi view.
        unsafe {
            dispatch_matmul_autocast_out_checked(
                out.desc(),
                a.desc(),
                b.desc(),
                route,
                route_path,
                autocast_dest,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn paged_attention(
        &mut self,
        out: &TensorView<'_>,
        q: &TensorView<'_>,
        kv_cache: &KvCacheView<'_>,
        block_table: &TensorView<'_>,
        tok_seq: &TensorView<'_>,
        ctx_len: &TensorView<'_>,
        scale: f64,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view, pool và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_paged_attention_checked(
                kv_cache.pool(),
                out.desc(),
                q.desc(),
                kv_cache.desc(),
                block_table.desc(),
                tok_seq.desc(),
                ctx_len.desc(),
                scale,
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn paged_kv_write(
        &mut self,
        kv_cache: &KvCacheView<'_>,
        k_new: &TensorView<'_>,
        v_new: &TensorView<'_>,
        block_table: &TensorView<'_>,
        tok_seq: &TensorView<'_>,
        tok_pos: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (_, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view, pool và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_paged_kv_write_checked(
                kv_cache.pool(),
                kv_cache.desc(),
                k_new.desc(),
                v_new.desc(),
                block_table.desc(),
                tok_seq.desc(),
                tok_pos.desc(),
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn scale(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
        alpha: f64,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_scale_checked(out.desc(), x.desc(), alpha, path, forbidden, ws, ws_bytes)
        }
    }

    pub(crate) fn axpy(
        &mut self,
        y: &TensorView<'_>,
        x: &TensorView<'_>,
        alpha: f64,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe { dispatch_axpy_checked(y.desc(), x.desc(), alpha, path, forbidden, ws, ws_bytes) }
    }

    pub(crate) fn softmax(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe { dispatch_softmax_checked(out.desc(), x.desc(), path, forbidden, ws, ws_bytes) }
    }

    pub(crate) fn rmsnorm(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
        weight: &TensorView<'_>,
        eps: f64,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_rmsnorm_checked(
                out.desc(),
                x.desc(),
                weight.desc(),
                eps,
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn layernorm(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
        weight: &TensorView<'_>,
        bias: &TensorView<'_>,
        eps: f64,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_layernorm_checked(
                out.desc(),
                x.desc(),
                weight.desc(),
                bias.desc(),
                eps,
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn sum(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe { dispatch_sum_checked(out.desc(), x.desc(), path, forbidden, ws, ws_bytes) }
    }

    pub(crate) fn mean(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe { dispatch_mean_checked(out.desc(), x.desc(), path, forbidden, ws, ws_bytes) }
    }

    pub(crate) fn max(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe { dispatch_max_checked(out.desc(), x.desc(), path, forbidden, ws, ws_bytes) }
    }

    pub(crate) fn embedding(
        &mut self,
        out: &TensorView<'_>,
        idx: &TensorView<'_>,
        weight: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_embedding_checked(
                out.desc(),
                idx.desc(),
                weight.desc(),
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn cross_entropy(
        &mut self,
        out: &TensorView<'_>,
        logits: &TensorView<'_>,
        target: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_cross_entropy_checked(
                out.desc(),
                logits.desc(),
                target.desc(),
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn masked_fill(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
        mask: &TensorView<'_>,
        value: f64,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_masked_fill_checked(
                out.desc(),
                x.desc(),
                mask.desc(),
                value,
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn rope(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
        cos: &TensorView<'_>,
        sin: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_rope_checked(
                out.desc(),
                x.desc(),
                cos.desc(),
                sin.desc(),
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn argmax(
        &mut self,
        out: &TensorView<'_>,
        x: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe { dispatch_argmax_checked(out.desc(), x.desc(), path, forbidden, ws, ws_bytes) }
    }

    pub(crate) fn dense_attention(
        &mut self,
        out: &TensorView<'_>,
        q: &TensorView<'_>,
        k: &TensorView<'_>,
        v: &TensorView<'_>,
        scale: f64,
        is_causal: bool,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_dense_attention_checked(
                out.desc(),
                q.desc(),
                k.desc(),
                v.desc(),
                scale,
                i32::from(is_causal),
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn sample(
        &mut self,
        out: &TensorView<'_>,
        logits: &TensorView<'_>,
        temperature: f64,
        top_k: i64,
        seed: u64,
    ) -> Result<(), DispatchError> {
        let (_, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_sample_checked(
                out.desc(),
                logits.desc(),
                temperature,
                top_k,
                seed,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn copy(
        &mut self,
        out: &TensorView<'_>,
        src: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (_, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe { dispatch_copy_checked(out.desc(), src.desc(), forbidden, ws, ws_bytes) }
    }

    pub(crate) fn topk(
        &mut self,
        values: &TensorView<'_>,
        indices: &TensorView<'_>,
        x: &TensorView<'_>,
        k: i64,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_topk_checked(
                values.desc(),
                indices.desc(),
                x.desc(),
                k,
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    /// Cổng BLAS chạy trước: kernel gọi cblas. Hai tích con chạy song song chỉ sau khi
    /// `mll_matmul_backward_check` đã chối mọi đích chồng nhau, chồng đầu vào hay tự chồng.
    pub(crate) fn matmul_backward(
        &mut self,
        grad_a: &TensorView<'_>,
        grad_b: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        require_blas_ready()?;
        let (_, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm, OpenBLAS đã init; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_matmul_backward_checked(
                grad_a.desc(),
                grad_b.desc(),
                grad_out.desc(),
                a.desc(),
                b.desc(),
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn rmsnorm_backward(
        &mut self,
        grad_x: &TensorView<'_>,
        grad_weight: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        x: &TensorView<'_>,
        weight: &TensorView<'_>,
        eps: f64,
    ) -> Result<(), DispatchError> {
        let (_, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_rmsnorm_backward_checked(
                grad_x.desc(),
                grad_weight.desc(),
                grad_out.desc(),
                x.desc(),
                weight.desc(),
                eps,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn layernorm_backward(
        &mut self,
        grad_x: &TensorView<'_>,
        grad_weight: &TensorView<'_>,
        grad_bias: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        x: &TensorView<'_>,
        weight: &TensorView<'_>,
        bias: &TensorView<'_>,
        eps: f64,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_layernorm_backward_lane_checked(
                grad_x.desc(),
                grad_weight.desc(),
                grad_bias.desc(),
                grad_out.desc(),
                x.desc(),
                weight.desc(),
                bias.desc(),
                eps,
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn cross_entropy_backward(
        &mut self,
        grad_logits: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        logits: &TensorView<'_>,
        target: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_cross_entropy_backward_lane_checked(
                grad_logits.desc(),
                grad_out.desc(),
                logits.desc(),
                target.desc(),
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn embedding_backward(
        &mut self,
        grad_weight: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        idx: &TensorView<'_>,
        weight: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (_, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_embedding_backward_checked(
                grad_weight.desc(),
                grad_out.desc(),
                idx.desc(),
                weight.desc(),
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn masked_fill_backward(
        &mut self,
        grad_x: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        x: &TensorView<'_>,
        mask: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (_, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_masked_fill_backward_checked(
                grad_x.desc(),
                grad_out.desc(),
                x.desc(),
                mask.desc(),
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn rope_backward(
        &mut self,
        grad_x: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        x: &TensorView<'_>,
        cos: &TensorView<'_>,
        sin: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (_, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_rope_backward_checked(
                grad_x.desc(),
                grad_out.desc(),
                x.desc(),
                cos.desc(),
                sin.desc(),
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn dense_attention_backward(
        &mut self,
        grad_q: &TensorView<'_>,
        grad_k: &TensorView<'_>,
        grad_v: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        q: &TensorView<'_>,
        k: &TensorView<'_>,
        v: &TensorView<'_>,
        scale: f64,
        is_causal: bool,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            dispatch_dense_attention_backward_lane_checked(
                grad_q.desc(),
                grad_k.desc(),
                grad_v.desc(),
                grad_out.desc(),
                q.desc(),
                k.desc(),
                v.desc(),
                scale,
                i32::from(is_causal),
                path,
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn unary_backward(
        &mut self,
        kind: UnaryGrad,
        grad_x: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        x: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        let run = match kind {
            UnaryGrad::Gelu | UnaryGrad::Relu => {
                let run = match kind {
                    UnaryGrad::Gelu => dispatch_gelu_backward_lane_checked,
                    _ => dispatch_relu_backward_lane_checked,
                };
                // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
                return unsafe {
                    run(
                        grad_x.desc(),
                        grad_out.desc(),
                        x.desc(),
                        path,
                        forbidden,
                        ws,
                        ws_bytes,
                    )
                };
            }
            UnaryGrad::Softmax => dispatch_softmax_backward_checked,
            UnaryGrad::Silu => dispatch_silu_backward_checked,
            UnaryGrad::Reduce(ReduceGradKind::Sum) => dispatch_sum_backward_checked,
            UnaryGrad::Reduce(ReduceGradKind::Mean) => dispatch_mean_backward_checked,
            UnaryGrad::Reduce(ReduceGradKind::Max) => dispatch_max_backward_checked,
        };
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            run(
                grad_x.desc(),
                grad_out.desc(),
                x.desc(),
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }

    pub(crate) fn binary_backward(
        &mut self,
        kind: BinaryKind,
        grad_a: &TensorView<'_>,
        grad_b: &TensorView<'_>,
        grad_out: &TensorView<'_>,
        a: &TensorView<'_>,
        b: &TensorView<'_>,
    ) -> Result<(), DispatchError> {
        let (path, forbidden, ws, ws_bytes) = self.parts();
        let run = match kind {
            BinaryKind::Add | BinaryKind::Sub | BinaryKind::Mul => {
                let run = match kind {
                    BinaryKind::Add => dispatch_add_backward_lane_checked,
                    BinaryKind::Sub => dispatch_sub_backward_lane_checked,
                    _ => dispatch_mul_backward_lane_checked,
                };
                // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
                return unsafe {
                    run(
                        grad_a.desc(),
                        grad_b.desc(),
                        grad_out.desc(),
                        a.desc(),
                        b.desc(),
                        path,
                        forbidden,
                        ws,
                        ws_bytes,
                    )
                };
            }
            BinaryKind::Div => dispatch_div_backward_checked,
            BinaryKind::Max => dispatch_maximum_backward_checked,
            BinaryKind::Min => dispatch_minimum_backward_checked,
        };
        // SAFETY: view và workspace đã kiểm; xem tài liệu của khối `impl` này.
        unsafe {
            run(
                grad_a.desc(),
                grad_b.desc(),
                grad_out.desc(),
                a.desc(),
                b.desc(),
                forbidden,
                ws,
                ws_bytes,
            )
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Runner và chuỗi backward nhận con trỏ thô. Bản an toàn ở `crate::dispatch::safe`; hai bản dùng
// chung lõi `StepCore`, `ChainCore`.
// ---------------------------------------------------------------------------------------------

/// Arena grad của bản thô, dài đúng tổng bump của `grad_bindings`.
/// # Safety
/// `grad_base` null, hoặc thoả điều kiện của [`ArenaPtr::from_raw`] suốt `'v` với độ dài
/// là tổng bump căn 64 của `grad_bindings`.
unsafe fn raw_grad_arena<'v>(
    grad_base: *mut c_void,
    grad_bindings: &[TensorBinding],
) -> ArenaPtr<'v> {
    let len = if grad_base.is_null() {
        0
    } else {
        backward_grad_bytes(grad_bindings)
    };
    // SAFETY: điều kiện của caller ở tài liệu hàm; 0 byte thì mọi con trỏ đều hợp lệ.
    unsafe { ArenaPtr::from_raw(grad_base, len as u64) }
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
    // SAFETY: điều kiện của caller ở tài liệu hàm; tiền kiểm không đọc hay ghi byte nào.
    let (step, grad) = unsafe {
        (
            ArenaPtr::from_raw(step_base, plan.s_step_bytes),
            raw_grad_arena(grad_base, grad_bindings),
        )
    };
    let layout = backward_chain_prepare(
        plan,
        graph,
        backward,
        forward_names,
        bindings,
        grad_bindings,
        step,
        grad,
        seed_id,
        None,
    )?;
    Ok(layout.total_needed())
}

/// Chạy chuỗi backward của một đồ thị bước: xoá 0 phần arena grad cần thiết,
/// ghi seed, rồi chạy các bước của `backward` theo thứ tự đã sinh.
///
/// Ánh xạ `ForwardOp` → wrapper backward (descriptor toán hạng phụ lấy từ
/// binding forward; toán hạng phụ không có vùng tạm, không nhận grad, vùng
/// grad của chúng vẫn được zero):
/// - `Matmul2D`, `Binary` → [`dispatch_matmul_backward_checked`],
///   [`dispatch_add_backward_lane_checked`] / `sub` / `mul` theo
///   `plan.kernel_path`, [`dispatch_div_backward_checked`] / `maximum` /
///   `minimum`. `Matmul2D`
///   có `grad_out` f32 và `a`, `b` cùng bf16 hoặc cùng f16 (bản copy
///   autocast): `grad_out` cast về dtype của `a` vào ô cast của vùng tạm
///   qua [`dispatch_cast_checked`] theo `plan.kernel_path`, kernel đọc ô đó.
/// - `RmsNorm`, `LayerNorm` → [`dispatch_rmsnorm_backward_checked`],
///   [`dispatch_layernorm_backward_lane_checked`] (theo
///   `plan.kernel_path`) với `eps = f64::from_bits(eps_bits)`; weight, bias và grad của chúng chuyển về
///   1-D `[D]` tại điểm gọi.
/// - `SoftmaxLast`, `Silu`, `Reduce` → wrapper backward một đầu ra
///   (`sum`/`mean`/`max` theo `kind`).
/// - `Gelu`, `Relu` → [`dispatch_gelu_backward_lane_checked`],
///   [`dispatch_relu_backward_lane_checked`] theo `plan.kernel_path`.
/// - `Embedding` → [`dispatch_embedding_backward_checked`]; `grad_out`
///   phẳng `[r, c·D]` chuyển về `idx.shape + [D]`.
/// - `MaskedFill`, `Rope` → wrapper backward với `mask`, `cos`/`sin` là toán
///   hạng phụ.
/// - `DenseAttn` → [`dispatch_dense_attention_backward_lane_checked`] theo
///   `plan.kernel_path` (lane nhanh AVX2 cho f32; không lane nào gọi
///   BLAS).
/// - `CrossEntropyMean` → [`dispatch_cross_entropy_backward_lane_checked`]
///   theo `plan.kernel_path`, `target` chuyển về 1-D.
/// - `Identity` → [`dispatch_copy_checked`] (grad_x nhận grad_out);
///   `Cast` → [`dispatch_cast_checked`] (grad_out cast về dtype của x);
///   `Scale` → [`dispatch_scale_checked`] (alpha · grad_out). Cast và Scale
///   theo `plan.kernel_path` như runner forward.
/// - `Opaque` → [`DispatchError::BackwardUnsupported`] ở tiền kiểm.
///
/// Thứ tự thực thi và cộng dồn: [`mll_core::autodiff::verify_backward_order`] chạy trước tiên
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
    core: ChainCore<'a>,
    step: ArenaPtr<'a>,
    grad: ArenaPtr<'a>,
}

impl<'a> BackwardChain<'a> {
    /// Tiền kiểm của [`run_backward_chain`]; không ghi byte nào.
    /// # Safety
    /// Như [`run_backward_chain`] với `step_base` và `grad_base`; hai arena giữ
    /// nguyên địa chỉ suốt đời giá trị trả về.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn new(
        plan: &'a StepPlan,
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
        // SAFETY: điều kiện của caller ở tài liệu hàm; view chỉ được dùng qua giá trị trả về.
        let (step, grad) = unsafe {
            (
                ArenaPtr::from_raw(step_base, plan.s_step_bytes),
                raw_grad_arena(grad_base, grad_bindings),
            )
        };
        let layout = backward_chain_prepare(
            plan,
            graph,
            backward,
            forward_names,
            bindings,
            grad_bindings,
            step,
            grad,
            seed_id,
            Some(seed_value),
        )?;
        let core = ChainCore {
            layout,
            plan,
            backward,
            seed_value,
        };
        Ok(Self { core, step, grad })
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
        // SAFETY: theo `# Safety` của hàm này, `ws` rời hai arena, đủ `ws_bytes` byte và không
        // ai khác dùng.
        let ws = unsafe { Workspace::from_raw(ws, ws_bytes) };
        self.core.run(self.step, self.grad, forbidden_ranges, ws)
    }
}

/// Tiền kiểm của chuỗi backward trên hai vùng chỉ để hỏi; kết quả không giữ con trỏ nào.
/// Arena grad phải chứa đủ lát của mọi grad; ngắn hơn là lỗi tại tensor đầu tiên vượt ra.
#[allow(clippy::too_many_arguments)]
pub(crate) fn query_backward_chain(
    plan: &StepPlan,
    graph: &Graph,
    backward: &BackwardGraph,
    forward_names: &[String],
    bindings: &[TensorBinding],
    grad_bindings: &[TensorBinding],
    arena: QueryArena<'_>,
    grad: QueryArena<'_>,
    seed_id: TensorId,
    seed_value: Option<f64>,
) -> Result<ChainLayout, DispatchError> {
    // SAFETY: `backward_chain_prepare` chỉ dựng view và gọi hàm `*_workspace`; `ChainLayout`
    // không giữ con trỏ nên không kernel nào chạy qua hai giá trị này.
    let (step, grad) = unsafe {
        (
            arena.prefix("step arena", plan.s_step_bytes)?,
            grad.prefix("grad arena", grad.len() as u64)?,
        )
    };
    backward_chain_prepare(
        plan,
        graph,
        backward,
        forward_names,
        bindings,
        grad_bindings,
        step,
        grad,
        seed_id,
        seed_value,
    )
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
    // SAFETY: điều kiện của hàm này; không kernel nào chạy qua hai giá trị này.
    let (arena, pool) = unsafe {
        (
            ArenaPtr::from_raw(step_base, plan.s_step_bytes),
            pool.map(|pool| KvPool::from_shared(pool)),
        )
    };
    auto_scratch_size(scratch_floor_for_plan(plan, bindings, arena, pool))
}

/// Như [`run_step_scratch_bytes`], trên vùng chỉ để hỏi.
pub(crate) fn query_step_scratch(
    plan: &StepPlan,
    bindings: &[TensorBinding],
    arena: QueryArena<'_>,
    pool: Option<&PoolMemory>,
) -> Result<usize, DispatchError> {
    // SAFETY: `scratch_floor_for_plan` chỉ dựng view và gọi hàm `*_workspace`: không kernel nào
    // chạy, không byte nào của arena hay pool bị đọc hay ghi.
    let (arena, pool) = unsafe {
        (
            arena.prefix("step arena", plan.s_step_bytes)?,
            pool.map(|pool| KvPool::from_shared(pool)),
        )
    };
    let floor = scratch_floor_for_plan(plan, bindings, arena, pool);
    Ok(auto_scratch_size(floor))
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

/// Bảng tra và vị trí tensor của một plan trên một bộ binding và một arena step.
/// Dựng một lần rồi [`PreparedStep::run`] nhiều lượt (mỗi bước huấn luyện một
/// lượt) mà không băm lại tên hay kiểm lại hình.
pub struct PreparedStep<'a> {
    core: StepCore<'a>,
    arena: ArenaPtr<'a>,
}

impl<'a> PreparedStep<'a> {
    /// Không chạy kernel nào và không báo lỗi: descriptor hỏng được báo ở lượt
    /// chạy, đúng tại op dùng nó.
    /// # Safety
    /// `step_base` như ở [`run_step`], giữ nguyên địa chỉ suốt đời giá trị trả về.
    pub unsafe fn new(
        plan: &'a StepPlan,
        bindings: &'a [TensorBinding],
        step_base: *mut c_void,
    ) -> Self {
        Self {
            core: StepCore::new(plan, bindings),
            // SAFETY: điều kiện của caller trên `step_base` ở tài liệu hàm.
            arena: unsafe { ArenaPtr::from_raw(step_base, plan.s_step_bytes) },
        }
    }

    /// Đổi chế độ sinh mã của các lượt chạy sau (mặc định là chế độ của tiến
    /// trình, [`crate::codegen::mode`]). Chỉ có tác dụng trên plan làn fast.
    pub fn set_codegen(&self, mode: CodegenMode) {
        self.core.set_codegen(mode);
    }

    /// Bên gọi cam kết không đọc tensor trung gian nào: cả `on_op_done` lẫn sau
    /// lượt chạy không đọc đích mà chỉ op khác trong cùng chuỗi dùng. Khi đó mã
    /// gộp được bỏ ghi đích đã chết và chạy cả nhóm ghi đè lên nhau.
    pub fn set_discard_unobserved(&self, discard: bool) {
        self.core.set_discard_unobserved(discard);
    }

    /// Cộng `shift` (wrapping) vào seed của mọi op `sample` ở các lần chạy sau, để vòng
    /// sinh token đổi seed mỗi bước mà không sửa plan và không chuẩn bị lại.
    pub fn set_sample_seed_shift(&self, shift: u64) {
        self.core.set_sample_seed_shift(shift);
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
        // SAFETY: theo `# Safety` của hàm này, trong lượt chạy không ai khác ghi vào pool; `ws`
        // đủ `ws_bytes` byte, rời arena step và không ai khác dùng.
        let (pool, ws) = unsafe {
            (
                pool.map(|pool| KvPool::from_shared(pool)),
                Workspace::from_raw(ws, ws_bytes),
            )
        };
        self.core.run(
            self.arena,
            pool,
            forbidden_ranges,
            ws,
            thread_pool,
            on_op_done,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::{MLL_E_ALIAS, MLL_E_LAYOUT};
    use crate::region::{AlignedArena, ArenaMut};

    /// Hai view chồng nhau dựng được từ mã an toàn, nên mọi kernel xuôi gọi qua `CallEnv` phải
    /// tự trả ALIAS trước byte ghi đầu tiên, ở cả hai làn.
    #[test]
    fn every_forward_kernel_reports_overlap_before_writing() {
        let mut paths = vec![KernelPath::Ref];
        if crate::cpu_features::check_fast_cpu().is_ok() {
            paths.push(KernelPath::Fast);
        }
        let pool = crate::thread_pool::ThreadPool::new(2);
        for path in paths {
            let mut buf = AlignedArena::zeroed(1024, 64).expect("cấp được");
            for chunk in buf[..512].as_chunks_mut::<4>().0 {
                *chunk = 1.5f32.to_ne_bytes();
            }
            let before = buf.to_vec();
            let mut ws = AlignedArena::zeroed(1 << 20, 64).expect("cấp được");
            let mut arena = ArenaMut::new(&mut buf);
            let forbidden = [arena.addr_range()];
            let mut env = CallEnv::new(path, &forbidden, &mut ws).expect("đủ cờ CPU");
            {
                let view = |offset, dtype: DType, shape: &[i64]| {
                    let mut stride = vec![1i64; shape.len()];
                    for i in (1..shape.len()).rev() {
                        stride[i - 1] = stride[i] * shape[i];
                    }
                    let size = shape.iter().product::<i64>() as u64 * dtype.size_bytes() as u64;
                    arena
                        .view("t", offset, size, dtype.code(), shape, &stride)
                        .expect("hợp lệ")
                };
                let (f32, i64, bool) = (DType::F32, DType::I64, DType::Bool);
                // Đầu vào chính ở byte 64..96; mọi đích đè lên một phần của nó.
                let x = view(64, f32, &[2, 4]);
                let y = view(192, f32, &[2, 4]);
                let out = view(68, f32, &[2, 4]);
                let out_bool = view(65, bool, &[2, 4]);
                let out_f64 = view(72, DType::F64, &[2, 4]);
                let f32_scalar = view(68, f32, &[]);
                let i64_scalar = view(72, i64, &[]);
                let i64_rows = view(72, i64, &[2]);
                let vector = view(256, f32, &[4]);
                let half = view(256, f32, &[1, 2]);
                let mask = view(512, bool, &[2, 4]);
                let index = view(576, i64, &[2]);
                let values = view(68, f32, &[2, 2]);
                let indices = view(640, i64, &[2, 2]);
                let (o, e) = (&out, &mut env);
                let results = [
                    ("silu", e.silu(o, &x)),
                    ("relu", e.relu(o, &x)),
                    ("gelu", e.gelu(o, &x)),
                    ("minimum", e.minimum(o, &x, &y)),
                    ("maximum", e.maximum(o, &y, &x)),
                    ("eq", e.eq(&out_bool, &x, &y)),
                    ("lt", e.lt(&out_bool, &y, &x)),
                    ("cast", e.cast(&out_f64, &x)),
                    ("scale", e.scale(o, &x, 2.0)),
                    ("axpy", e.axpy(o, &x, 2.0)),
                    ("softmax", e.softmax(o, &x)),
                    ("rmsnorm", e.rmsnorm(o, &x, &vector, 1e-5)),
                    ("layernorm", e.layernorm(o, &x, &vector, &vector, 1e-5)),
                    ("sum", e.sum(&f32_scalar, &x)),
                    ("mean", e.mean(&f32_scalar, &x)),
                    ("max", e.max(&f32_scalar, &x)),
                    ("embedding", e.embedding(o, &index, &x)),
                    ("cross_entropy", e.cross_entropy(&f32_scalar, &x, &index)),
                    ("masked_fill", e.masked_fill(o, &x, &mask, 0.0)),
                    ("rope", e.rope(o, &x, &half, &half)),
                    ("argmax", e.argmax(&i64_scalar, &x)),
                    ("dense q", e.dense_attention(o, &x, &y, &y, 1.0, true)),
                    ("dense v", e.dense_attention(o, &y, &y, &x, 1.0, false)),
                    ("sample", e.sample(&i64_rows, &x, 1.0, 0, 42)),
                    ("copy", e.copy(o, &x)),
                    ("topk", e.topk(&values, &indices, &x, 2)),
                    ("add", e.binary(BinaryOpKind::Add, None, o, &x, &y)),
                    ("div", e.binary(BinaryOpKind::Div, Some(&pool), o, &y, &x)),
                ];
                for (name, result) in results {
                    match result {
                        Err(DispatchError::KernelStatus { status, .. }) => {
                            assert_eq!(status, MLL_E_ALIAS, "{name} {path:?}");
                        }
                        other => panic!("{name} {path:?}: {other:?}"),
                    }
                }
            }
            assert_eq!(
                arena.bytes(),
                before,
                "{path:?}: đã ghi trước khi báo ALIAS"
            );
        }
    }

    /// Như bản xuôi, cho kernel backward: gradient đè `grad_out`, đè đầu vào, đè gradient kia
    /// hay tự chồng (stride 0) đều bị chối trước byte ghi đầu tiên. Matmul backward dừng ở cổng
    /// init, vì test đơn vị không init OpenBLAS.
    #[test]
    fn every_backward_kernel_reports_overlap_before_writing() {
        let mut paths = vec![KernelPath::Ref];
        if crate::cpu_features::check_fast_cpu().is_ok() {
            paths.push(KernelPath::Fast);
        }
        for path in paths {
            let mut buf = AlignedArena::zeroed(1024, 64).expect("cấp được");
            for chunk in buf[..512].as_chunks_mut::<4>().0 {
                *chunk = 1.5f32.to_ne_bytes();
            }
            let before = buf.to_vec();
            let mut ws = AlignedArena::zeroed(1 << 20, 64).expect("cấp được");
            let mut arena = ArenaMut::new(&mut buf);
            let forbidden = [arena.addr_range()];
            let mut env = CallEnv::new(path, &forbidden, &mut ws).expect("đủ cờ CPU");
            {
                let view = |offset, dtype: DType, shape: &[i64]| {
                    let stride = crate::region::contiguous_stride(shape);
                    let size = shape.iter().product::<i64>() as u64 * dtype.size_bytes() as u64;
                    arena
                        .view(
                            "t",
                            offset,
                            size,
                            dtype.code(),
                            shape,
                            &stride[..shape.len()],
                        )
                        .expect("hợp lệ")
                };
                let (f32, i64, bool) = (DType::F32, DType::I64, DType::Bool);
                // `x` ở byte 64..96, `go` ở 128..160; `over_x`, `over_go` đè lên từng cái.
                let x = &view(64, f32, &[2, 4]);
                let go = &view(128, f32, &[2, 4]);
                let y = &view(192, f32, &[2, 4]);
                let over_x = &view(68, f32, &[2, 4]);
                let over_go = &view(124, f32, &[2, 4]);
                let free = &view(320, f32, &[2, 4]);
                let over_free = &view(324, f32, &[2, 4]);
                let folded = &arena
                    .view("t", 320, 64, f32.code(), &[2, 4], &[0, 1])
                    .expect("hợp lệ");
                let far = &view(448, f32, &[2, 4]);
                let scalar = &view(128, f32, &[]);
                let vector = &view(256, f32, &[4]);
                let free_vector = &view(384, f32, &[4]);
                let over_vector = &view(388, f32, &[4]);
                let half = &view(256, f32, &[1, 2]);
                let mask = &view(512, bool, &[2, 4]);
                let index = &view(576, i64, &[2]);
                let e = &mut env;
                let mut results = Vec::new();
                for kind in [
                    UnaryGrad::Softmax,
                    UnaryGrad::Silu,
                    UnaryGrad::Relu,
                    UnaryGrad::Gelu,
                    UnaryGrad::Reduce(ReduceGradKind::Sum),
                    UnaryGrad::Reduce(ReduceGradKind::Mean),
                    UnaryGrad::Reduce(ReduceGradKind::Max),
                ] {
                    let go = match kind {
                        UnaryGrad::Reduce(_) => scalar,
                        _ => go,
                    };
                    let what = format!("{kind:?}");
                    let cases = [
                        (over_go, MLL_E_ALIAS),
                        (over_x, MLL_E_ALIAS),
                        (folded, MLL_E_LAYOUT),
                    ];
                    for (gx, want) in cases {
                        results.push((what.clone(), want, e.unary_backward(kind, gx, go, x)));
                    }
                }
                for kind in [
                    BinaryKind::Add,
                    BinaryKind::Sub,
                    BinaryKind::Mul,
                    BinaryKind::Div,
                    BinaryKind::Max,
                    BinaryKind::Min,
                ] {
                    for (ga, gb, want) in [
                        (over_go, free, MLL_E_ALIAS),
                        (free, over_x, MLL_E_ALIAS),
                        (free, over_free, MLL_E_ALIAS),
                        (folded, far, MLL_E_LAYOUT),
                    ] {
                        let got = e.binary_backward(kind, ga, gb, go, x, y);
                        results.push((format!("{kind:?}"), want, got));
                    }
                }
                let mut alias =
                    |name: &str, got| results.push((name.to_string(), MLL_E_ALIAS, got));
                let (w, gw) = (vector, free_vector);
                alias("rmsnorm x", e.rmsnorm_backward(over_x, gw, go, x, w, 1e-5));
                alias("rmsnorm w", e.rmsnorm_backward(free, w, go, x, w, 1e-5));
                let (over_w, far_w) = (over_vector, &view(448, f32, &[4]));
                alias(
                    "layernorm x",
                    e.layernorm_backward(over_go, gw, far_w, go, x, w, w, 1e-5),
                );
                alias(
                    "layernorm w, b",
                    e.layernorm_backward(free, gw, over_w, go, x, w, w, 1e-5),
                );
                alias("ce", e.cross_entropy_backward(over_x, scalar, x, index));
                alias("embedding", e.embedding_backward(over_go, go, index, x));
                alias("masked_fill", e.masked_fill_backward(over_go, go, x, mask));
                alias("rope", e.rope_backward(over_x, go, x, half, half));
                alias(
                    "dense q",
                    e.dense_attention_backward(over_go, free, far, go, x, y, y, 1.0, true),
                );
                alias(
                    "dense k, v",
                    e.dense_attention_backward(far, free, over_free, go, x, y, y, 1.0, false),
                );
                for (name, want, result) in results {
                    match result {
                        Err(DispatchError::KernelStatus { status, .. }) => {
                            assert_eq!(status, want, "{name} {path:?}");
                        }
                        other => panic!("{name} {path:?}: {other:?}"),
                    }
                }
                let square = |offset| view(offset, f32, &[2, 2]);
                assert!(matches!(
                    env.matmul_backward(
                        &square(320),
                        &square(384),
                        &square(128),
                        &square(64),
                        &square(192)
                    ),
                    Err(DispatchError::InitNotReady { .. })
                ));
            }
            assert_eq!(arena.bytes(), before, "{path:?}: đã ghi trước khi báo lỗi");
        }
    }

    /// Matmul route fast và paged_attention chối đích đè toán hạng hay tự chồng (stride 0)
    /// trước byte ghi đầu tiên: các kernel này chia luồng theo hàng của đích. Route OpenBLAS
    /// dừng ở cổng init, vì test đơn vị không init OpenBLAS (chỉ làm được ở luồng chính).
    #[test]
    fn threaded_kernels_refuse_overlapping_output_before_writing() {
        let kv_memory = PoolMemory::create(4096).expect("memfd");
        // SAFETY: chỉ test này dùng pool.
        let kv_pool = unsafe { crate::region::KvPool::from_shared(&kv_memory) };
        let cache = kv_pool
            .cache_view(DType::F32.code(), 1, 2, 4, "t", "paged_attention")
            .expect("đủ trang");
        let mut buf = AlignedArena::zeroed(1024, 64).expect("cấp được");
        for chunk in buf[..512].as_chunks_mut::<4>().0 {
            *chunk = 1.5f32.to_ne_bytes();
        }
        let before = buf.to_vec();
        let mut arena = ArenaMut::new(&mut buf);
        let fast_ok = crate::cpu_features::check_fast_cpu().is_ok();
        {
            let view = |offset, dtype: DType, shape: &[i64], stride: &[i64]| {
                arena
                    .view("t", offset, 128, dtype.code(), shape, stride)
                    .expect("hợp lệ")
            };
            let (f32, i32) = (DType::F32, DType::I32);
            let a = view(64, f32, &[2, 4], &[4, 1]);
            let b = view(192, f32, &[4, 2], &[2, 1]);
            let over_a = view(68, f32, &[2, 2], &[2, 1]);
            let over_b = view(196, f32, &[2, 2], &[2, 1]);
            let folded = view(384, f32, &[2, 2], &[0, 1]);
            let mut ws = AlignedArena::zeroed(1 << 20, 64).expect("cấp được");
            let mut env = CallEnv::new(KernelPath::Ref, &[], &mut ws).expect("làn ref");
            let status = |what: &str, result: Result<(), DispatchError>| match result {
                Err(DispatchError::KernelStatus { status, .. }) => status,
                other => panic!("{what}: {other:?}"),
            };
            assert!(matches!(
                env.matmul(&folded, &a, &b, MatmulRoute::Blas, None),
                Err(DispatchError::InitNotReady { .. })
            ));
            for route in [MatmulRoute::Own, MatmulRoute::OwnBatched] {
                if !fast_ok {
                    continue;
                }
                let what = format!("{route:?}");
                for (out, want) in [
                    (&over_a, MLL_E_ALIAS),
                    (&over_b, MLL_E_ALIAS),
                    (&folded, crate::ffi::MLL_E_LAYOUT),
                ] {
                    let got = status(&what, env.matmul(out, &a, &b, route, None));
                    assert_eq!(got, want, "{what}");
                }
            }
            let q = view(64, f32, &[1, 1, 4], &[4, 4, 1]);
            let over_q = view(68, f32, &[1, 1, 4], &[4, 4, 1]);
            let folded = view(384, f32, &[2, 1, 4], &[0, 4, 1]);
            let q2 = view(64, f32, &[2, 1, 4], &[4, 4, 1]);
            let table = view(576, i32, &[1, 1], &[1, 1]);
            let one = view(640, i32, &[1], &[1]);
            let two = view(640, i32, &[2], &[1]);
            let what = "paged_attention";
            let got = env.paged_attention(&over_q, &q, &cache, &table, &one, &one, 1.0);
            assert_eq!(status(what, got), MLL_E_ALIAS);
            let got = env.paged_attention(&folded, &q2, &cache, &table, &two, &two, 1.0);
            assert_eq!(status(what, got), crate::ffi::MLL_E_LAYOUT);
        }
        assert_eq!(arena.bytes(), before, "đã ghi trước khi báo lỗi");
    }
}

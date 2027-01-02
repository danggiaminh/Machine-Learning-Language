//! Init OpenBLAS của backend CPU: ngoại lệ hẹp, điều 1–5.
//!
//! Vị trí: runtime Rust của backend CPU. Runtime gọi
//! [`init`] đúng một lần, trên luồng chính, trước khi tạo luồng nào và trước mọi cấp phát của
//! session (trước R-0111). Không file C kernel nào tham gia.
//! Init hỏng thì runtime không chạy session: gọi [`check_ready`] trước bước 1 của session và
//! trước mọi lời gọi matmul.
//!
//! Trình tự của [`init`]:
//! 0. CAS trạng thái NotRun hoặc FailedRetryable sang Running. Guard (Drop) đưa Running sang
//!    FailedTerminal(X-0214) khi thân init panic hoặc thoát mà chưa ghi trạng thái cuối.
//! 1. Điều 1: chuỗi `openblas_get_config()`. Không tính là "gọi libopenblas" theo 2(b)
//!    (contract, Suy luận, chưa đo).
//! 2. Điều 2: overcommit; `/proc/self/status` (Threads, VmLck, VmSize, VmData); ITIMER_REAL và
//!    mask SIGALRM (báo sớm; điều 4 kiểm lại ngay trước `alarm`).
//! 3. Điều 3: headroom RLIMIT_AS, RLIMIT_DATA; ánh xạ thử rồi `munmap` ngay. Một lần mỗi init.
//! 4. Điều 4: guard hẹn giờ SIG_DFL; V0; 17 bước qua `mll_matmul`, mỗi bước tự kiểm 5(a); gỡ guard.
//! 5. Điều 5(b): V1 (VmSize, VmData, VmLck), ΔVmSize và ΔVmData. VmLck chỉ kiểm ở lần
//!    đọc đầu (điều 2(b)) sẽ sót `mlockall` xảy ra giữa chuỗi; V1 mang VmLck và được kiểm TRƯỚC
//!    Δ (xem `classify_post_warmup`).
//!
//! Mã lỗi: [`InitCode`] là enum mã init của backend (giá trị số của biến thể nằm trong từ
//! trạng thái). Mọi mã của nó đã đăng ký trong `mll_core::diag`; [`InitCode::to_code`] đổi sang
//! `mll_core::diag::Code` qua `Code::new`.
//! Ánh xạ errno: mở hoặc đọc `/proc` lỗi EMFILE, ENFILE, ENOMEM → R-0116
//! ([`proc_errno_code`]); R-0114 chỉ còn nghĩa ENOMEM của ánh xạ thử 3(c) ([`probe_errno_code`]).
//!
//! Không cấp phát heap từ điều 2 tới hết điều 4: lỗi là kiểu `Copy`, bộ đệm đọc `/proc` nằm trên
//! stack, `File::open` với đường dẫn ngắn dùng bộ đệm stack của std (Suy luận từ mã std). Không
//! phép tính nào có thể panic: truy cập qua `get`, số học checked.
//!
//! Chưa kiểm chứng (chỉ đo được khi chạy):
//! - bộ hẹn giờ SIG_DFL qua runtime Rust, T = TIMER_SECS; các kiểm getitimer, mask, sigaction;
//! - H_REQ_KB và ánh xạ thử MAP_PRIVATE dưới RLIMIT_AS, RLIMIT_DATA (ca đạt, ca biên);
//! - chuỗi 17 bước qua `mll_matmul` chỉ ánh xạ một vùng; thời gian chạy so với TIMER_SECS;
//! - 5(a) đủ mọi phần tử; cận DELTA_MAX_KB;
//! - đường cấp và RSS của [`WarmupBuffer`]; không cấp phát trong cửa sổ điều 2–4;
//! - bố cục struct libc tự khai báo (assert chỉ kiểm cỡ và offset);
//! - liên kết libopenblas.so.0 cho binary Rust gọi `mll_matmul` và `openblas_get_config`;
//! - overcommit 1 (cần root để đổi).
//!
//! Pha 2: [`init_parallel`] chạy ngay sau [`init`] Ok, trên cùng luồng,
//! trước session. Nó tạo worker BLAS `mll-blas-1` và ấm đồng thời để OpenBLAS ánh xạ đúng một vùng
//! đệm 128 MiB thứ hai ngay trong init, không phải giữa session. Sau `Enabled`, dispatch chia một lời
//! gọi matmul ref đủ lớn cho luồng gọi và worker (`matmul_rows_pair`), và ngân sách session tính
//! [`openblas_regions`] vùng. Chưa kiểm chứng: Δ của vòng ấm đồng thời, thời
//! gian pha 2, trùng bit và tốc độ của đường cặp.

use core::num::NonZeroU32;
use core::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::OnceLock;

use mll_core::diag::{Code, Prefix};
use mll_core::dtype::DType;

use crate::ffi::{MllStatus, MllTensor};

// ---------------------------------------------------------------------------------------------
// Hằng
// ---------------------------------------------------------------------------------------------

/// Điều 3: headroom yêu cầu, kB; k = 2, tức 2 × 131072 + 8192. Hằng duy nhất cho mọi lần chạy
/// điều 3, kể cả lần chạy lại. Điều 3 không dùng DELTA_MAX_KB.
pub const H_REQ_KB: u64 = 270_336;

/// Điều 3(c): cỡ ánh xạ thử, byte (H_REQ_KB × 1024).
pub const PROBE_BYTES: usize = (H_REQ_KB * 1024) as usize;
const _: () = assert!(PROBE_BYTES as u64 == H_REQ_KB * 1024);

/// Điều 5(b): cận dưới của ΔVmSize và ΔVmData qua cả chuỗi, kB (một vùng 128 MiB; đo được).
pub const DELTA_MIN_KB: i64 = 131_072;

/// Điều 5(b): cận trên, kB. Chỉ dùng ở điều 5(b).
pub const DELTA_MAX_KB: i64 = 139_264;

/// Điều 4: thời hạn bộ hẹn giờ, giây. Chưa kiểm chứng.
pub const TIMER_SECS: u32 = 10;

const TIMER: NonZeroU32 = match NonZeroU32::new(TIMER_SECS) {
    Some(t) => t,
    None => panic!("TIMER_SECS phải khác 0"),
};

/// Số bước của chuỗi ấm (điều 4).
pub const STEP_COUNT: usize = 17;

/// Số hiệu SIGALRM trên Linux.
pub const SIGALRM: i32 = 14;

/// `RLIM_INFINITY` của glibc (`rlim_t` 64 bit không dấu).
pub const RLIM_INFINITY: u64 = u64::MAX;

// ---------------------------------------------------------------------------------------------
// Bộ đệm và chuỗi ấm (điều 4)
// ---------------------------------------------------------------------------------------------

/// Byte của một ô (A, B hoặc out): 2 MiB, vừa đúng ma trận 512 × 512 f64 (bước lớn nhất của chuỗi
/// trước đây). Giữ nguyên khi chuỗi đổi sang 128³: điều 4 cho phép bộ đệm
/// 6–9 MiB và test U9 khoá [`WarmupBuffer::BYTES`]. Chuỗi hiện chỉ chạm phần đầu mỗi ô (A, B:
/// [`read_words`]; out: M·N phần tử của bước), phần còn lại không bị chạm.
const CELL_BYTES: usize = 2 * 1024 * 1024;
const CELL_WORDS: usize = CELL_BYTES / 8;

/// Bộ đệm tensor của chuỗi ấm: ba ô rời nhau, mỗi ô 2 MiB (A ở byte 0, B ở byte 2 MiB, out ở
/// byte 4 MiB); f32 và f64 dùng chung. Phần tử `u64` nên căn 8 byte.
///
/// Bên gọi cấp nó TRƯỚC [`init`], tức trước guard và trước điều 2 ("Tensor
/// của chuỗi ấm được cấp trước điều 2"), để vùng này đã nằm trong VmSize và VmData lúc kiểm
/// điều 3; drop SAU khi [`init`] trả về.
///
/// Cỡ ≈ 6291456 B: Suy luận từ bố cục, không đo. Đường cấp (`calloc` qua ánh xạ riêng hay heap
/// brk), ΔVmSize, ΔVmData và RSS thật: Chưa kiểm chứng.
pub struct WarmupBuffer {
    words: Box<[u64]>,
}

impl WarmupBuffer {
    /// Cỡ bộ đệm, byte (3 ô × 2 MiB).
    pub const BYTES: usize = 3 * CELL_BYTES;
    const WORDS: usize = Self::BYTES / 8;

    /// Cấp bộ đệm, điền 0. Gọi trước [`init`], ngoài cửa sổ không cấp phát.
    pub fn new() -> WarmupBuffer {
        WarmupBuffer {
            words: vec![0u64; Self::WORDS].into_boxed_slice(),
        }
    }
}

impl Default for WarmupBuffer {
    fn default() -> Self {
        Self::new()
    }
}

/// Dạng của một bước ấm. transA, transB do `mm_input_layout` của matmul.c suy từ stride.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// a, b hàng-chính: cblas N, N; lda K, ldb N, ldc N.
    Nn,
    /// a hàng-chính, b cột-chính: N, T; lda K, ldb K, ldc N.
    Nt,
    /// a cột-chính, b hàng-chính: T, N; lda M, ldb N, ldc N.
    Tn,
    /// a, b cột-chính: T, T; lda M, ldb K, ldc N.
    Tt,
    /// (1, 1, 512): M = N = 1, K = 512, stride như Nn: N, N; lda 512, ldb 1, ldc 1. File
    /// matmul.c gọi `cblas_?gemv` cho dạng này (N == 1): NoTrans, ma trận 1 × 512, lda 512, incx 1,
    /// incy 1.
    Dot,
}

/// Một bước ấm: a [M, K], b [K, N], out [M, N] hàng-chính, A = B = 1, kỳ vọng mọi phần tử = K.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmupStep {
    pub dtype: DType,
    pub form: Form,
    pub m: i64,
    pub n: i64,
    pub k: i64,
}

impl WarmupStep {
    /// Stride theo phần tử của a, b, out.
    pub const fn strides(&self) -> ([i64; 2], [i64; 2], [i64; 2]) {
        let a = match self.form {
            Form::Nn | Form::Nt | Form::Dot => [self.k, 1],
            Form::Tn | Form::Tt => [1, self.m],
        };
        let b = match self.form {
            Form::Nn | Form::Tn | Form::Dot => [self.n, 1],
            Form::Nt | Form::Tt => [1, self.k],
        };
        (a, b, [self.n, 1])
    }
}

const fn step(dtype: DType, form: Form, m: i64, n: i64, k: i64) -> WarmupStep {
    WarmupStep {
        dtype,
        form,
        m,
        n,
        k,
    }
}

/// Chuỗi ấm, đúng thứ tự điều 4 (cỡ lớn đã đổi
/// 512 → 128). Số thứ tự bước trong [`Detail`] là chỉ số ở đây cộng 1.
///
/// Hai bước dạng `Dot` (1, 1, 512), tức bước 8 (f32) và bước 17 (f64), đi
/// đường `cblas_?gemv` của `ref/matmul.c` (N == 1) thay `cblas_?gemm`.
///
/// Bảy bước M = N = K = 512 (f32 NT, TN, TT; f64 NN, NT,
/// TN, TT) thành 128. Vẫn đúng 17 bước, cùng thứ tự, dtype và dạng; các bước cỡ 4 và hai bước `Dot`
/// giữ nguyên. Bản thử (mọi bước 512³ thành 128³) đạt mọi kiểm
/// điều 5, Δ vẫn đúng một vùng 128 MiB, `init` từ 55,1 ms xuống 5,0 ms.
/// Pha 2 ([`PARALLEL_ROUND_STEP`]) vẫn 512³.
pub const WARMUP_STEPS: [WarmupStep; STEP_COUNT] = [
    step(DType::F32, Form::Nn, 4, 4, 4),
    step(DType::F32, Form::Nt, 4, 4, 4),
    step(DType::F32, Form::Nt, 128, 128, 128),
    step(DType::F32, Form::Tn, 4, 4, 4),
    step(DType::F32, Form::Tn, 128, 128, 128),
    step(DType::F32, Form::Tt, 4, 4, 4),
    step(DType::F32, Form::Tt, 128, 128, 128),
    step(DType::F32, Form::Dot, 1, 1, 512),
    step(DType::F64, Form::Nn, 4, 4, 4),
    step(DType::F64, Form::Nn, 128, 128, 128),
    step(DType::F64, Form::Nt, 4, 4, 4),
    step(DType::F64, Form::Nt, 128, 128, 128),
    step(DType::F64, Form::Tn, 4, 4, 4),
    step(DType::F64, Form::Tn, 128, 128, 128),
    step(DType::F64, Form::Tt, 4, 4, 4),
    step(DType::F64, Form::Tt, 128, 128, 128),
    step(DType::F64, Form::Dot, 1, 1, 512),
];

/// Số phần tử của khoảng mà ma trận rows × cols với stride s chạm (như `mll_tensor_byte_range`).
const fn span_elems(rows: i64, cols: i64, s: [i64; 2]) -> i64 {
    1 + (rows - 1) * s[0] + (cols - 1) * s[1]
}

/// Mọi bước: dtype f32 hoặc f64, M, N, K ≥ 1, khoảng byte của a, b, out vừa trong một ô. Kiểm lúc
/// biên dịch, phòng ghi tràn ô và chồng ô (kernel cũng tự kiểm alias và khoảng byte).
const fn layout_fits() -> bool {
    let mut i = 0;
    while i < STEP_COUNT {
        let st = WARMUP_STEPS[i];
        if !matches!(st.dtype, DType::F32 | DType::F64) || st.m < 1 || st.n < 1 || st.k < 1 {
            return false;
        }
        let (sa, sb, so) = st.strides();
        let elem = st.dtype.size_bytes() as i64;
        let cell = CELL_BYTES as i64;
        if span_elems(st.m, st.k, sa) * elem > cell
            || span_elems(st.k, st.n, sb) * elem > cell
            || span_elems(st.m, st.n, so) * elem > cell
        {
            return false;
        }
        i += 1;
    }
    true
}
const _: () = assert!(layout_fits());
const _: () = assert!(WarmupBuffer::WORDS == 3 * CELL_WORDS);

/// Số từ u64 đầu ô A và đầu ô B mà các bước dtype `dtype` của chuỗi đọc: khoảng phần tử lớn nhất
/// theo [`span_elems`] và `strides()` của các bước đó, đổi ra byte rồi làm tròn lên từ (f32: hai
/// phần tử một từ). (0, 0) khi không bước nào thuộc `dtype`. Chỉ gọi lúc biên dịch: mọi bước đã
/// qua `layout_fits` (M, N, K ≥ 1, khoảng vừa ô 2 MiB) nên phép tính không tràn và không âm.
///
/// `run_chain` chỉ điền 1 vào phần này khi vào pha `dtype`, thay cho cả ô 2 MiB (C):
/// ở chuỗi 128³, mỗi pha chạm khoảng 64 KiB (f32) hay 128 KiB (f64) mỗi ô thay cho 2 MiB.
const fn read_words(dtype: DType) -> (usize, usize) {
    let mut a_max: i64 = 0;
    let mut b_max: i64 = 0;
    let mut i = 0;
    while i < STEP_COUNT {
        let st = WARMUP_STEPS[i];
        if st.dtype.code() == dtype.code() {
            let (sa, sb, _) = st.strides();
            let a_span = span_elems(st.m, st.k, sa);
            let b_span = span_elems(st.k, st.n, sb);
            if a_span > a_max {
                a_max = a_span;
            }
            if b_span > b_max {
                b_max = b_span;
            }
        }
        i += 1;
    }
    let elem = dtype.size_bytes();
    let a_words = (a_max as usize * elem).div_ceil(8);
    let b_words = (b_max as usize * elem).div_ceil(8);
    (a_words, b_words)
}

/// (A, B) của pha f32: số từ đầu ô mà `run_chain` điền khi vào pha f32.
const F32_READ_WORDS: (usize, usize) = read_words(DType::F32);
/// (A, B) của pha f64: số từ đầu ô mà `run_chain` điền khi vào pha f64.
const F64_READ_WORDS: (usize, usize) = read_words(DType::F64);

/// Mọi bước: khoảng byte của a và b nằm trong phần đầu ô mà pha của nó điền (phòng điền thiếu: phần
/// tử đọc mà chưa được điền 1 làm out khác K), và phần điền không vượt ô (phòng ghi tràn ô). Kiểm
/// lúc biên dịch; giá trị điền của bước lấy đúng bảng mà `run_chain` dùng.
const fn fill_covers_reads() -> bool {
    let mut i = 0;
    while i < STEP_COUNT {
        let st = WARMUP_STEPS[i];
        let (a_words, b_words) = match st.dtype {
            DType::F32 => F32_READ_WORDS,
            DType::F64 => F64_READ_WORDS,
            _ => return false,
        };
        if a_words > CELL_WORDS || b_words > CELL_WORDS {
            return false;
        }
        let (sa, sb, _) = st.strides();
        let elem = st.dtype.size_bytes() as i64;
        if span_elems(st.m, st.k, sa) * elem > (a_words * 8) as i64
            || span_elems(st.k, st.n, sb) * elem > (b_words * 8) as i64
        {
            return false;
        }
        i += 1;
    }
    true
}
const _: () = assert!(fill_covers_reads());

// ---------------------------------------------------------------------------------------------
// Mã chẩn đoán
// ---------------------------------------------------------------------------------------------

/// Mã chẩn đoán của init, mỗi biến thể ứng với một mã đã đăng ký trong `mll_core::diag`
/// ([`InitCode::to_code`]). Giá trị số của biến thể là mã trong từ trạng thái (bit 8–15);
/// R0116 lấy 12 để không đổi số của mã cũ.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InitCode {
    /// E1: đích khác linux x86_64 gnu.
    N0034 = 1,
    /// E2: `openblas_get_config()` khác bản đã đo.
    N0035 = 2,
    /// E3: `vm.overcommit_memory` khác 0, 1; rỗng, rác, thiếu file.
    N0036 = 3,
    /// E4, E9: `/proc` không đọc được (errno ngoài EMFILE, ENFILE, ENOMEM), cụt, parse lỗi; ánh xạ
    /// thử bị EPERM, EACCES.
    N0037 = 4,
    /// E5, E6, E11, E12, E16: Threads ≠ 1 (khi điều 2(b) đang ép một luồng; xem
    /// `ALLOW_OPENBLAS_MULTITHREADED`), VmLck ≠ 0, ITIMER_REAL đang chạy, SIGALRM bị chặn,
    /// `alarm` ≠ 0, Δ = 0. E9: ánh xạ thử EAGAIN (khoá trang vượt RLIMIT_MEMLOCK, tức đã có
    /// `mlockall(MCL_FUTURE)`, trái 2(b) "chưa gọi mlockall").
    N0038 = 5,
    /// E7, E8: headroom RLIMIT_AS hoặc RLIMIT_DATA không đủ.
    R0113 = 6,
    /// E9: ánh xạ thử 3(c) lỗi ENOMEM, và chỉ ENOMEM (thu hẹp).
    R0114 = 7,
    /// E17: supervisor thấy con chết vì SIGALRM; chưa xác nhận nguyên nhân. Init không trả mã này.
    R0115 = 8,
    /// E15: Δ > DELTA_MAX_KB, backend cấp phát ngoài vùng.
    X0212 = 9,
    /// E13, E14, E16: tự kiểm chuỗi ấm không đạt.
    X0213 = 10,
    /// E9 (EINVAL), E10, E12 (syscall lỗi), E18 (Running), E19 (NotRun, Running). Thân init panic
    /// hoặc thoát mà chưa ghi trạng thái (guard). Phạm vi hẹp.
    X0214 = 11,
    /// E4: mở hoặc đọc `/proc` lỗi EMFILE, ENFILE, ENOMEM: hết tài nguyên tiến trình.
    R0116 = 12,
}

impl InitCode {
    pub const ALL: [InitCode; 12] = [
        InitCode::N0034,
        InitCode::N0035,
        InitCode::N0036,
        InitCode::N0037,
        InitCode::N0038,
        InitCode::R0113,
        InitCode::R0114,
        InitCode::R0115,
        InitCode::R0116,
        InitCode::X0212,
        InitCode::X0213,
        InitCode::X0214,
    ];

    pub const fn prefix(self) -> Prefix {
        match self {
            InitCode::N0034
            | InitCode::N0035
            | InitCode::N0036
            | InitCode::N0037
            | InitCode::N0038 => Prefix::N,
            InitCode::R0113 | InitCode::R0114 | InitCode::R0115 | InitCode::R0116 => Prefix::R,
            InitCode::X0212 | InitCode::X0213 | InitCode::X0214 => Prefix::X,
        }
    }

    pub const fn number(self) -> u16 {
        match self {
            InitCode::N0034 => 34,
            InitCode::N0035 => 35,
            InitCode::N0036 => 36,
            InitCode::N0037 => 37,
            InitCode::N0038 => 38,
            InitCode::R0113 => 113,
            InitCode::R0114 => 114,
            InitCode::R0115 => 115,
            InitCode::R0116 => 116,
            InitCode::X0212 => 212,
            InitCode::X0213 => 213,
            InitCode::X0214 => 214,
        }
    }

    /// Dạng hiển thị, ví dụ "N-0034".
    pub const fn as_str(self) -> &'static str {
        match self {
            InitCode::N0034 => "N-0034",
            InitCode::N0035 => "N-0035",
            InitCode::N0036 => "N-0036",
            InitCode::N0037 => "N-0037",
            InitCode::N0038 => "N-0038",
            InitCode::R0113 => "R-0113",
            InitCode::R0114 => "R-0114",
            InitCode::R0115 => "R-0115",
            InitCode::R0116 => "R-0116",
            InitCode::X0212 => "X-0212",
            InitCode::X0213 => "X-0213",
            InitCode::X0214 => "X-0214",
        }
    }

    /// Mã của `mll_core::diag` (qua `Code::new`; số luôn ≤ 9999 nên luôn `Some`).
    pub fn to_code(self) -> Option<Code> {
        Code::new(self.prefix(), self.number())
    }

    const fn from_u8(v: u8) -> Option<InitCode> {
        match v {
            1 => Some(InitCode::N0034),
            2 => Some(InitCode::N0035),
            3 => Some(InitCode::N0036),
            4 => Some(InitCode::N0037),
            5 => Some(InitCode::N0038),
            6 => Some(InitCode::R0113),
            7 => Some(InitCode::R0114),
            8 => Some(InitCode::R0115),
            9 => Some(InitCode::X0212),
            10 => Some(InitCode::X0213),
            11 => Some(InitCode::X0214),
            12 => Some(InitCode::R0116),
            _ => None,
        }
    }
}

// errno của glibc x86_64 dùng để phân loại (không có crate libc; build chạy --offline --locked).
const EPERM: i32 = 1;
const EAGAIN: i32 = 11;
const ENOMEM: i32 = 12;
const EACCES: i32 = 13;
const ENFILE: i32 = 23;
const EMFILE: i32 = 24;

/// Mã khi mở hoặc đọc `file` lỗi với `errno`: EMFILE, ENFILE, ENOMEM → R-0116 (hết tài
/// nguyên tiến trình); errno khác → N-0036 (overcommit, kể cả thiếu file) hoặc N-0037 (status).
pub const fn proc_errno_code(file: ProcFile, errno: i32) -> InitCode {
    match errno {
        EMFILE | ENFILE | ENOMEM => InitCode::R0116,
        _ => match file {
            ProcFile::Overcommit => InitCode::N0036,
            ProcFile::Status => InitCode::N0037,
        },
    }
}

/// Mã khi ánh xạ thử 3(c) lỗi với `errno`: ENOMEM → R-0114 (thu hẹp); EPERM, EACCES →
/// N-0037; EAGAIN → N-0038 (lý do Chưa kiểm
/// chứng: với MAP_PRIVATE | MAP_ANONYMOUS không MAP_LOCKED, EAGAIN chỉ đến từ khoá trang của
/// `mlockall(MCL_FUTURE)` vượt RLIMIT_MEMLOCK, tức trạng thái tiến trình từ ngoài, trái 2(b));
/// EINVAL và errno khác (không có với tham số hằng) → X-0214.
pub const fn probe_errno_code(errno: i32) -> InitCode {
    match errno {
        ENOMEM => InitCode::R0114,
        EPERM | EACCES => InitCode::N0037,
        EAGAIN => InitCode::N0038,
        _ => InitCode::X0214,
    }
}

/// Supervisor: con chết vì signal `signo`. SIGALRM → R-0115,
/// nguyên nhân chưa xác nhận. Không phân biệt được SIGALRM của guard init với SIGALRM gửi từ ngoài
/// (`kill -ALRM`): `waitpid` không cho biết bên gửi. Bộ hẹn giờ không có handler (SIG_DFL), nên
/// hết giờ thì tiến trình chết, không có mã trạng thái.
pub const fn supervisor_code_for_signal(signo: i32) -> Option<InitCode> {
    if signo == SIGALRM {
        Some(InitCode::R0115)
    } else {
        None
    }
}

/// Câu bắt buộc kèm R-0115 trong thông báo của supervisor.
pub const R0115_NOTE: &str = "hết giờ init backend (SIGALRM): chưa xác nhận nguyên nhân; \
     không phân biệt được với SIGALRM gửi từ ngoài (kill -ALRM)";

// ---------------------------------------------------------------------------------------------
// Kiểu kết quả
// ---------------------------------------------------------------------------------------------

/// File `/proc` được đọc.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcFile {
    /// `/proc/sys/vm/overcommit_memory`.
    Overcommit,
    /// `/proc/self/status`.
    Status,
}

/// Giới hạn mềm được kiểm ở điều 3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RlimitKind {
    /// RLIMIT_AS, so với VmSize.
    As,
    /// RLIMIT_DATA, so với VmData.
    Data,
}

/// Syscall có thể trả lỗi (X-0214).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SysFn {
    Getrlimit,
    Getitimer,
    Sigprocmask,
    Sigaction,
}

/// Trường của `/proc/self/status` mà init đọc.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusField {
    Threads,
    VmLck,
    VmSize,
    VmData,
}

impl StatusField {
    pub const ALL: [StatusField; 4] = [
        StatusField::Threads,
        StatusField::VmLck,
        StatusField::VmSize,
        StatusField::VmData,
    ];

    /// Khóa ở đầu dòng, gồm dấu hai chấm.
    pub const fn key(self) -> &'static [u8] {
        match self {
            StatusField::Threads => b"Threads:",
            StatusField::VmLck => b"VmLck:",
            StatusField::VmSize => b"VmSize:",
            StatusField::VmData => b"VmData:",
        }
    }

    const fn has_kb(self) -> bool {
        !matches!(self, StatusField::Threads)
    }
}

/// Lỗi parse `/proc/self/status` (N-0037).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusParseError {
    /// Không kết thúc bằng '\n' (có thể cụt).
    Unterminated,
    /// Thiếu trường.
    Missing(StatusField),
    /// Trường xuất hiện hơn một lần.
    Duplicate(StatusField),
    /// Sai dạng hoặc tràn u64.
    Malformed(StatusField),
}

/// Các trường đọc từ `/proc/self/status`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProcStatus {
    pub threads: u64,
    pub vmlck_kb: u64,
    pub vmsize_kb: u64,
    pub vmdata_kb: u64,
}

impl ProcStatus {
    pub const fn vm(&self) -> VmPair {
        VmPair {
            vmlck_kb: self.vmlck_kb,
            vmsize_kb: self.vmsize_kb,
            vmdata_kb: self.vmdata_kb,
        }
    }
}

/// VmLck, VmSize và VmData, kB (ảnh chụp một lần đọc `/proc/self/status`).
///
/// Trước đây snapshot chỉ mang VmSize/VmData, nên VmLck đọc qua `.vm()` bị bỏ trước
/// khi tới bước kiểm sau chuỗi ấm — `mlockall` xảy ra giữa chuỗi (sau lần đọc điều 2(b)) không
/// bị phát hiện. Từ nay mọi snapshot mang cả VmLck; bước kiểm sau chuỗi ấm dùng
/// [`classify_post_warmup`] để xét VmLck của V1 trước Δ.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmPair {
    /// VmLck, kB.
    pub vmlck_kb: u64,
    /// VmSize, kB.
    pub vmsize_kb: u64,
    /// VmData, kB.
    pub vmdata_kb: u64,
}

/// Headroom theo một rlimit (điều 3(a), 3(b)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Headroom {
    /// rlim_cur = RLIM_INFINITY: đạt, không tính.
    Unlimited,
    /// ⌊rlim_cur / 4096⌋ × 4 − vm_kb, kB.
    Kb(u64),
    /// Phép trừ âm (limit dưới mức đang dùng) hoặc tràn: không đạt, không quấn.
    Negative,
}

impl Headroom {
    /// Đạt điều 3: RLIM_INFINITY hoặc headroom ≥ H_REQ_KB.
    pub const fn meets_req(self) -> bool {
        match self {
            Headroom::Unlimited => true,
            Headroom::Kb(kb) => kb >= H_REQ_KB,
            Headroom::Negative => false,
        }
    }
}

/// Kết quả kiểm chuỗi `openblas_get_config()` (điều 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConfigCheck {
    /// `openblas_get_config()` trả NULL.
    pub null: bool,
    /// Bit 0/1 bật: thiếu `CONFIG_REQUIRED[0]`/`[1]` (version, corename — bắt buộc trong cả
    /// hai trạng thái). Bit 2 bật: thiếu `SINGLE_THREADED` trong khi lần kiểm đó chưa bật đa
    /// luồng (xem [`check_config_with`]).
    pub missing: u8,
    /// Có `CONFIG_FORBIDDEN`.
    pub forbidden: bool,
}

impl ConfigCheck {
    pub const fn ok(&self) -> bool {
        !self.null && self.missing == 0 && !self.forbidden
    }
}

/// Điều 1: các chuỗi con bắt buộc trong mọi trạng thái được chấp nhận (contract nguyên văn:
/// "phải chứa"). `SINGLE_THREADED` không còn nằm ở đây — xem [`CONFIG_SINGLE_THREADED`] và
/// [`ALLOW_OPENBLAS_MULTITHREADED`].
pub const CONFIG_REQUIRED: [&[u8]; 2] = [b"OpenBLAS 0.3.29", b"Haswell"];
/// Điều 1: nhãn bản một luồng. Có mặt = trạng thái (a) hiện tại, luôn được chấp nhận (kèm hai
/// token [`CONFIG_REQUIRED`], không có [`CONFIG_FORBIDDEN`]).
pub const CONFIG_SINGLE_THREADED: &[u8] = b"SINGLE_THREADED";
/// Điều 1, trạng thái (b): có cho phép bản đa luồng cùng họ `OpenBLAS 0.3.29` + `Haswell` mà
/// KHÔNG có `SINGLE_THREADED` hay không.
///
/// Mặc định `false` — AN TOÀN cho build OpenBLAS ghim ở máy này: build hiện tại là 0.3.29
/// `SINGLE_THREADED` (đo được: `openblas_get_num_threads()` kẹt ở 1 ngay cả sau
/// `set_num_threads(4)`) nên cổng vẫn đòi nhãn này y như trước. Đa luồng THẬT của OpenBLAS ở
/// máy này hiện chỉ đi đường tự viết; muốn bật cổng này phải đổi build OpenBLAS trước
/// (ngoài phạm vi lượt này: không tải/build OpenBLAS mới, không sửa `build.rs`) rồi mới đặt
/// hằng này thành `true` và đo lại. Cờ này không nới điều hẹn giờ, điều delta (điều 5(b)) hay
/// chuỗi ấm 17 bước.
pub const ALLOW_OPENBLAS_MULTITHREADED: bool = false;
/// Điều 1: chuỗi con bị cấm trong cả hai trạng thái.
pub const CONFIG_FORBIDDEN: &[u8] = b"USE64BITINT";

/// Số liệu kèm mã. Mọi biến thể là `Copy`, không cấp phát.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Detail {
    /// N-0034.
    Target,
    /// N-0035.
    Config(ConfigCheck),
    /// N-0036: nội dung đọc được (`len` byte đầu của `bytes`).
    Overcommit { bytes: [u8; 16], len: u8 },
    /// Mở hoặc đọc `/proc` lỗi: R-0116 khi errno là EMFILE, ENFILE, ENOMEM; còn lại N-0036
    /// (overcommit, kể cả thiếu file) hoặc N-0037 (status). Xem [`proc_errno_code`].
    ProcRead { file: ProcFile, errno: i32 },
    /// N-0036 hoặc N-0037: bộ đệm đầy, có thể cụt; không parse.
    ProcTruncated { file: ProcFile },
    /// N-0037.
    StatusParse(StatusParseError),
    /// N-0038.
    Threads { threads: u64 },
    /// N-0038. Dùng cho VmLck ≠ 0 ở lần đọc điều 2(b) (trước khi gọi OpenBLAS) VÀ ở V1 sau
    /// chuỗi ấm: khác nhau chỉ ở hạng Fail (retryable/trước gọi, terminal/sau gọi),
    /// mã và số liệu giống hệt.
    VmLck { kb: u64 },
    /// N-0035: `openblas_get_num_threads()` trả `threads` ≠ 1
    /// trong khi cổng một luồng đang hiệu lực ([`ALLOW_OPENBLAS_MULTITHREADED`] = false). Mã như
    /// điều 1: build khai báo một luồng (`SINGLE_THREADED`) nhưng runtime báo đa luồng là lệch
    /// khỏi bản đã đo ở điều 1.
    OpenblasThreads { threads: i32 },
    /// N-0038: ITIMER_REAL khác 0.
    Itimer {
        interval_sec: i64,
        interval_usec: i64,
        value_sec: i64,
        value_usec: i64,
    },
    /// N-0038: SIGALRM bị chặn trong mask của tiến trình.
    SigalrmBlocked,
    /// N-0038: `alarm(TIMER_SECS)` trả khác 0; đã hoàn tác và đặt lại alarm cũ.
    AlarmPending { remaining_secs: u32 },
    /// R-0113. H_req là H_REQ_KB.
    Rlimit {
        which: RlimitKind,
        rlim_cur: u64,
        vm_kb: u64,
        headroom: Headroom,
    },
    /// Ánh xạ thử thất bại: R-0114 (chỉ ENOMEM), N-0037 (EPERM, EACCES), N-0038 (EAGAIN,
    /// trạng thái tiến trình từ ngoài), X-0214 (EINVAL;
    /// errno khác theo [`probe_errno_code`]).
    ProbeMmap {
        errno: i32,
        as_cur: u64,
        data_cur: u64,
        vmsize_kb: u64,
        vmdata_kb: u64,
    },
    /// X-0214, FailedTerminal: `munmap` của ánh xạ thử lỗi.
    ProbeMunmap { errno: i32 },
    /// X-0214: syscall trả lỗi.
    Syscall { func: SysFn, errno: i32 },
    /// X-0214, FailedTerminal: không khôi phục được sigaction cũ của SIGALRM.
    TimerRestore { errno: i32 },
    /// X-0214, FailedTerminal: bố cục WarmupBuffer sai (không tới được; kiểm lúc biên dịch).
    Buffer,
    /// X-0213: bước `step` (1..=17) trả `status` ≠ MLL_OK. Pha 2 dùng `step`
    /// 18..=20 (`PARALLEL_STEP_*`); `status` = MLL_E_INTERNAL khi worker thoát trước khi trả mã.
    StepStatus {
        step: u8,
        spec: WarmupStep,
        status: MllStatus,
    },
    /// X-0213: phần tử `index` (hàng-chính) của out khác K; `bits` là mẫu bit (f32 mở rộng).
    /// Pha 2 dùng `step` 18..=20 như trên.
    StepValue {
        step: u8,
        spec: WarmupStep,
        index: u32,
        bits: u64,
    },
    /// Điều 5(b): N-0038 (Δ = 0 ở cả hai số), X-0212 (Δ > DELTA_MAX_KB), X-0213 (còn lại;
    /// `None` là tràn khi tính Δ). Pha 2 dùng cho một vòng ấm đồng thời có Δ khác 0 mà ngoài
    /// [DELTA_MIN_KB, DELTA_MAX_KB] (X-0212 hoặc X-0213; Δ = 0 ở cả hai thì sang vòng sau).
    Delta {
        before: VmPair,
        after: VmPair,
        dsize: Option<i64>,
        ddata: Option<i64>,
    },
    /// X-0214: init gọi khi đang Running (lồng hoặc đồng thời, trái tiền điều kiện).
    InitRunning,
    /// X-0214: matmul hoặc session khi init chưa chạy (`running` = false) hoặc đang chạy.
    NotReady { running: bool },
    /// Init đã hỏng trước đó; mã là mã của lần hỏng ấy. Số liệu đầy đủ chỉ có trong Err lúc đó.
    PriorFailure,
}

/// Lỗi của init: mã và số liệu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InitError {
    pub code: InitCode,
    pub detail: Detail,
}

/// Số liệu của một lần init đạt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct InitReport {
    pub overcommit: u8,
    pub as_cur: u64,
    pub data_cur: u64,
    /// VmSize, VmData lúc kiểm điều 3 (đã gồm WarmupBuffer).
    pub checked: VmPair,
    pub headroom_as: Headroom,
    pub headroom_data: Headroom,
    /// Ngay trước chuỗi ấm.
    pub v0: VmPair,
    /// Ngay sau chuỗi ấm (gồm VmLck; phải bằng 0 ở bước 5(b)).
    pub v1: VmPair,
    pub delta_vmsize_kb: i64,
    pub delta_vmdata_kb: i64,
}

/// Kết quả của [`init`] khi đạt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitOutcome {
    /// Lần này chạy đủ điều 1–5.
    Ran(InitReport),
    /// Đã Ok từ trước; không gọi OpenBLAS, không ánh xạ gì.
    AlreadyOk,
}

/// Trạng thái init của tiến trình.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitState {
    NotRun,
    Running,
    Ok,
    /// Hỏng trước khi gọi OpenBLAS, đã hoàn tác: được chạy lại.
    FailedRetryable(InitCode),
    /// OpenBLAS có thể đã được gọi, hoặc không hoàn tác được: không chạy lại.
    FailedTerminal(InitCode),
}

/// Lỗi kèm hạng sau lỗi.
#[derive(Debug, Clone, Copy)]
struct Fail {
    err: InitError,
    /// true: FailedTerminal; false: FailedRetryable.
    terminal: bool,
}

impl Fail {
    const fn retry(code: InitCode, detail: Detail) -> Fail {
        Fail {
            err: InitError { code, detail },
            terminal: false,
        }
    }

    const fn term(code: InitCode, detail: Detail) -> Fail {
        Fail {
            err: InitError { code, detail },
            terminal: true,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Trạng thái một lần: một từ atomic (bit 0–7 tag, bit 8–15 mã), không Mutex, không cấp phát.
// ---------------------------------------------------------------------------------------------

const TAG_NOT_RUN: u32 = 0;
const TAG_RUNNING: u32 = 1;
const TAG_OK: u32 = 2;
const TAG_FAILED_RETRYABLE: u32 = 3;
const TAG_FAILED_TERMINAL: u32 = 4;

static STATE: AtomicU32 = AtomicU32::new(TAG_NOT_RUN);

const fn encode_failed(terminal: bool, code: InitCode) -> u32 {
    let tag = if terminal {
        TAG_FAILED_TERMINAL
    } else {
        TAG_FAILED_RETRYABLE
    };
    tag | ((code as u32) << 8)
}

const fn decode(word: u32) -> InitState {
    match (word & 0xFF, InitCode::from_u8((word >> 8) as u8)) {
        (TAG_NOT_RUN, _) => InitState::NotRun,
        (TAG_RUNNING, _) => InitState::Running,
        (TAG_OK, _) => InitState::Ok,
        (TAG_FAILED_RETRYABLE, Some(c)) => InitState::FailedRetryable(c),
        (TAG_FAILED_TERMINAL, Some(c)) => InitState::FailedTerminal(c),
        // Không tới được (chỉ encode_failed ghi tag Failed). Đóng an toàn.
        _ => InitState::FailedTerminal(InitCode::X0214),
    }
}

/// Trạng thái init hiện tại.
pub fn state() -> InitState {
    decode(STATE.load(Ordering::Acquire))
}

/// Init OpenBLAS (điều 1–5). Gọi một lần, trên luồng chính, trước khi tạo luồng nào
/// và trước mọi cấp phát của session; `buf` cấp trước lời gọi này.
///
/// - Ok: trả `AlreadyOk`, không gọi OpenBLAS.
/// - Running: X-0214.
/// - FailedTerminal(mã): trả mã ấy, `Detail::PriorFailure`.
/// - NotRun, FailedRetryable: chạy điều 1–5. Đạt thì Ok; hỏng thì FailedRetryable hoặc
///   FailedTerminal theo loại lỗi, trả mã gốc kèm số liệu.
/// - Thân init panic (không có đường panic nào đã biết): panic lan ra ngoài, trạng thái thành
///   FailedTerminal(X-0214) nhờ guard `RunningGuard` (Drop), không kẹt ở Running.
pub fn init(buf: &mut WarmupBuffer) -> Result<InitOutcome, InitError> {
    init_with(&STATE, || run(buf))
}

/// Thân của [`init`] trên từ trạng thái `state` (runtime chỉ truyền `STATE`; test đơn vị truyền
/// một `AtomicU32` cục bộ để tiêm panic, lỗi vào `body` mà không chạm `STATE`).
fn init_with(
    state: &AtomicU32,
    body: impl FnOnce() -> Result<InitReport, Fail>,
) -> Result<InitOutcome, InitError> {
    let cur = state.load(Ordering::Acquire);
    match decode(cur) {
        InitState::Ok => return Ok(InitOutcome::AlreadyOk),
        InitState::Running => {
            return Err(InitError {
                code: InitCode::X0214,
                detail: Detail::InitRunning,
            });
        }
        InitState::FailedTerminal(code) => {
            return Err(InitError {
                code,
                detail: Detail::PriorFailure,
            });
        }
        InitState::NotRun | InitState::FailedRetryable(_) => {}
    }
    if state
        .compare_exchange(cur, TAG_RUNNING, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        // Trạng thái đổi giữa load và CAS: có lời gọi đồng thời, trái tiền điều kiện. Như nhánh Running.
        return Err(InitError {
            code: InitCode::X0214,
            detail: Detail::InitRunning,
        });
    }
    let guard = RunningGuard { state, done: false };
    match body() {
        Ok(report) => {
            guard.finish(TAG_OK);
            Ok(InitOutcome::Ran(report))
        }
        Err(f) => {
            guard.finish(encode_failed(f.terminal, f.err.code));
            Err(f.err)
        }
    }
}

/// Guard của trạng thái Running. [`RunningGuard::finish`] ghi trạng thái cuối.
///
/// - Hỏng: thân init panic và unwind qua [`init_with`], hoặc một nhánh trả sớm thêm sau này quên
///   ghi trạng thái: `STATE` kẹt ở Running, mọi lần [`init`] sau trả X-0214 (InitRunning) và
///   [`check_ready`] trả X-0214 (NotReady) mãi, không chẩn đoán được.
/// - Phòng: Drop khi chưa `finish` CAS Running → FailedTerminal(X-0214). CAS, không store: chỉ
///   đổi khi từ vẫn là Running.
/// - Không phục hồi được: Terminal, không chạy lại, vì OpenBLAS có thể đã được gọi và
///   không biết bước nào đã hoàn tác (AlarmGuard tự gỡ trong Drop khi unwind; ánh xạ thử thì không
///   có điểm panic giữa mmap và munmap). Panic vẫn lan ra bên gọi; `panic = "abort"` thì tiến trình
///   chết, trạng thái không còn nghĩa.
/// - Chi phí: một bool và một nhánh; Drop không cấp phát, không panic.
/// - Test: `init_with` trên `AtomicU32` cục bộ với `body` panic trong `catch_unwind`.
struct RunningGuard<'a> {
    state: &'a AtomicU32,
    done: bool,
}

impl RunningGuard<'_> {
    /// Ghi trạng thái cuối `word` (TAG_OK hoặc encode_failed); Drop sau đó không làm gì.
    fn finish(mut self, word: u32) {
        self.done = true;
        self.state.store(word, Ordering::Release);
    }
}

impl Drop for RunningGuard<'_> {
    fn drop(&mut self) {
        if !self.done {
            let _ = self.state.compare_exchange(
                TAG_RUNNING,
                encode_failed(true, InitCode::X0214),
                Ordering::AcqRel,
                Ordering::Acquire,
            );
        }
    }
}

/// Cổng của dispatcher và của session. Ok chỉ khi state = Ok. FailedRetryable,
/// FailedTerminal: mã gốc (`Detail::PriorFailure`). NotRun, Running: X-0214. Err thì không gọi
/// matmul, không chạy session.
pub fn check_ready() -> Result<(), InitError> {
    match state() {
        InitState::Ok => Ok(()),
        InitState::FailedRetryable(code) | InitState::FailedTerminal(code) => Err(InitError {
            code,
            detail: Detail::PriorFailure,
        }),
        InitState::NotRun => Err(InitError {
            code: InitCode::X0214,
            detail: Detail::NotReady { running: false },
        }),
        InitState::Running => Err(InitError {
            code: InitCode::X0214,
            detail: Detail::NotReady { running: true },
        }),
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
fn run(buf: &mut WarmupBuffer) -> Result<InitReport, Fail> {
    imp::run(buf)
}

#[cfg(not(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")))]
fn run(_buf: &mut WarmupBuffer) -> Result<InitReport, Fail> {
    Err(Fail::retry(InitCode::N0034, Detail::Target))
}

/// Bộ hẹn giờ của điều 4 (kiểm getitimer và mask, SIG_DFL, `alarm`) quanh `f`, tách riêng để
/// test (ca H11, H12). Không đổi trạng thái init; runtime chỉ dùng qua [`init`]. Chỉ gọi khi tiến
/// trình một luồng. Hết giờ: tiến trình chết vì SIGALRM, không trả về. Chưa kiểm chứng.
#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
pub fn timed<R>(secs: NonZeroU32, f: impl FnOnce() -> R) -> Result<R, InitError> {
    imp::timed(secs, f)
}

/// Đích khác linux x86_64 gnu: N-0034, không chạy `f`.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")))]
pub fn timed<R>(_secs: NonZeroU32, _f: impl FnOnce() -> R) -> Result<R, InitError> {
    Err(InitError {
        code: InitCode::N0034,
        detail: Detail::Target,
    })
}

// ---------------------------------------------------------------------------------------------
// Pha 2 của init: worker BLAS `mll-blas-1` và ấm đồng thời
// ---------------------------------------------------------------------------------------------

/// Số luồng tối đa gọi OpenBLAS cùng lúc khi pha 2 bật: luồng gọi dispatch và `mll-blas-1`.
pub const PARALLEL_THREADS: usize = 2;

/// Số vòng ấm đồng thời tối đa của pha 2.
pub const PARALLEL_MAX_ROUNDS: u32 = 8;

/// Tên luồng worker của pha 2.
pub const PARALLEL_WORKER_NAME: &str = "mll-blas-1";

/// Stack của worker, byte (đặt tường minh, không dùng mặc định của std).
pub const PARALLEL_WORKER_STACK_BYTES: usize = 4 * 1024 * 1024;

/// Headroom tối thiểu, kB, dưới RLIMIT_AS (so với VmSize) và RLIMIT_DATA (so với VmData) trước khi
/// tạo worker: một vùng đệm OpenBLAS mới (cận trên DELTA_MAX_KB), stack worker
/// 4 MiB, arena malloc của luồng mới (glibc x86_64 giữ chỗ 64 MiB) và ô ấm 4 MiB. H_REQ_KB (k = 2) đã
/// tính vùng thứ hai nhưng không tính stack và arena của worker; thiếu headroom thì `mmap` vùng thứ
/// hai bên trong OpenBLAS hỏng giữa vòng ấm (hành vi của OpenBLAS khi đó: Chưa kiểm chứng), nên pha 2
/// ở lại tuần tự thay vì thử.
pub const PARALLEL_HEADROOM_KB: u64 = DELTA_MAX_KB.unsigned_abs() + 4096 + 65_536 + 4096;

/// Số thứ tự bước của pha 2 trong [`Detail::StepStatus`] và [`Detail::StepValue`], sau 17 bước của
/// chuỗi ấm điều 4: ấm nhỏ của worker.
pub const PARALLEL_STEP_WORKER_WARM: u8 = 18;
/// Vòng ấm đồng thời, phần của luồng chính.
pub const PARALLEL_STEP_ROUND_MAIN: u8 = 19;
/// Vòng ấm đồng thời, phần của worker.
pub const PARALLEL_STEP_ROUND_WORKER: u8 = 20;
/// Ấm nhỏ của worker (bước 5 của pha 2): f32 NN 4 × 4 × 4, kỳ vọng mọi phần tử = 4.
pub const PARALLEL_WARM_STEP: WarmupStep = step(DType::F32, Form::Nn, 4, 4, 4);
/// Một lời gọi của vòng ấm đồng thời: f32 NN M = N = K = 512, kỳ vọng mọi phần tử = 512.
pub const PARALLEL_ROUND_STEP: WarmupStep = step(DType::F32, Form::Nn, 512, 512, 512);

/// Token của chuỗi `openblas_get_config()` cho phép gọi bản SINGLE_THREADED từ nhiều luồng (bước 2).
pub const CONFIG_USE_LOCKING: &[u8] = b"USE_LOCKING";

/// Chuỗi config đọc ở điều 1 của lần init gần nhất có [`CONFIG_USE_LOCKING`]. Ghi trong init, đọc ở
/// bước 2 của pha 2; pha 2 chỉ chạy khi init Ok, nên lần ghi cuối thuộc chính lần chạy đạt.
static CONFIG_HAS_LOCKING: AtomicBool = AtomicBool::new(false);

/// Lý do pha 2 ở lại tuần tự (một luồng gọi OpenBLAS).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequentialReason {
    /// `state()` khác Ok lúc gọi. Không chốt: gọi lại sau khi init Ok thì pha 2 chạy.
    NotInitialized,
    /// T = min(PARALLEL_THREADS, số nhân vật lý trong affinity) < 2.
    SingleCore,
    /// Chuỗi config đọc lúc init không có `USE_LOCKING`.
    NoLocking,
    /// Hết PARALLEL_MAX_ROUNDS vòng mà Δ vẫn bằng 0 ở cả VmSize và VmData.
    NoOverlap,
    /// Kiểm hoặc gắn bộ hẹn giờ (getitimer, mask SIGALRM, sigaction, alarm) không đạt.
    TimerUnavailable,
    /// Headroom dưới RLIMIT_AS hoặc RLIMIT_DATA nhỏ hơn PARALLEL_HEADROOM_KB, hoặc không đọc được.
    NoHeadroom,
    /// Không tạo được worker, hoặc worker thoát trước khi nhận việc.
    WorkerUnavailable,
}

/// Kết quả của [`init_parallel`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParallelOutcome {
    /// Worker sẵn sàng; OpenBLAS đã ánh xạ đúng một vùng đệm thứ hai; [`parallel_ready`] = true.
    Enabled,
    /// Ở lại tuần tự. Không vùng đệm OpenBLAS mới nào; worker (nếu đã tạo) không nhận việc nào nữa.
    Sequential(SequentialReason),
}

/// Kết quả đã chốt của pha 2: mọi kết quả trừ `Sequential(NotInitialized)`.
static PARALLEL: OnceLock<Result<ParallelOutcome, InitError>> = OnceLock::new();

/// Pha 2 của init: worker BLAS `mll-blas-1` và ấm đồng thời, để OpenBLAS ánh xạ đúng
/// một vùng đệm thứ hai trong init. Gọi trên luồng đã chạy [`init`], ngay sau `init` Ok, trước
/// `open_session`.
///
/// Thứ tự:
/// 1. `state()` khác Ok: `Sequential(NotInitialized)`, không làm gì, không chốt.
/// 2. Chuỗi config đọc lúc init thiếu `USE_LOCKING`: `Sequential(NoLocking)`.
/// 3. T = min(PARALLEL_THREADS, số nhân vật lý trong affinity, cùng hàm C với executor fast) < 2:
///    `Sequential(SingleCore)`.
/// 4. Lấy chốt OpenBLAS của dispatch (giữ tới hết pha 2). Headroom thiếu: `Sequential(NoHeadroom)`.
///    Gắn bộ hẹn giờ SIG_DFL T = TIMER_SECS như init (cùng kiểm getitimer, mask, sigaction); không
///    đạt: `Sequential(TimerUnavailable)`. Bộ hẹn giờ bọc mọi bước còn lại (tạo worker, ấm nhỏ, các
///    vòng), nên mọi lần luồng này chờ worker đều có hạn: hết giờ thì tiến trình chết vì SIGALRM như
///    init (supervisor: R-0115).
/// 5. Cấp trước ô ấm của cả hai luồng (4 MiB); tạo worker (không tạo được:
///    `Sequential(WorkerUnavailable)`); worker ấm nhỏ f32 NN 4 × 4 × 4 trong khi luồng này chờ.
/// 6. Tối đa PARALLEL_MAX_ROUNDS vòng: đọc VmSize/VmData; hai bên cùng bắt đầu, mỗi bên hai lời gọi
///    `mll_matmul` f32 NN 512³ trên out điền NaN; kiểm mọi phần tử = 512; đọc lại. Δ = 0 ở cả hai:
///    vòng sau; cả hai Δ trong [DELTA_MIN_KB, DELTA_MAX_KB]: `Enabled`; hết vòng: `Sequential(NoOverlap)`.
///
/// Err: X-0213 (điều 5(a): mã trạng thái hay giá trị sai ở bước 18..=20); N-0038, X-0212, X-0213
/// (điều 5(b): VmLck khác 0 hay Δ ngoài khoảng); N-0037 hoặc R-0116 (đọc `/proc` hỏng, như init);
/// X-0214 (gỡ bộ hẹn giờ hỏng, như init). Bên gọi xử lý Err như init hỏng. Gọi lần hai trở đi trả
/// đúng kết quả đã chốt của lần đầu, không làm lại.
///
/// - Hỏng: vùng đệm OpenBLAS thứ hai ánh xạ giữa session (ngoài ngân sách đã kiểm); luồng gọi chờ
///   worker mãi; pha 2 đổi trạng thái tiến trình rồi trả `Sequential`.
/// - Phòng: vùng thứ hai chỉ được ánh xạ trong vòng ấm, có đo Δ; mọi nhánh `Sequential` trả trước lời
///   gọi OpenBLAS đồng thời đầu tiên hoặc sau các vòng có Δ = 0, nên không để lại vùng đệm OpenBLAS
///   mới (luồng worker, nếu đã tạo, vẫn còn và không nhận việc); mọi lần chờ worker nằm trong bộ hẹn
///   giờ; Err đặt [`openblas_regions`] = 2 (cận trên) và bên gọi dừng.
/// - Không phục hồi được: Err là chốt, không chạy lại trong tiến trình; worker đã tạo sống tới hết
///   tiến trình.
/// - Chi phí: một lần lúc khởi động, khoảng 8 · 2 · 2 · 512³ phép nhân-cộng f32 trong trường hợp xấu
///   nhất (vài trăm ms); thường một vòng.
pub fn init_parallel() -> Result<ParallelOutcome, InitError> {
    if let Some(done) = PARALLEL.get() {
        return *done;
    }
    if state() != InitState::Ok {
        return Ok(ParallelOutcome::Sequential(
            SequentialReason::NotInitialized,
        ));
    }
    *PARALLEL.get_or_init(parallel_body)
}

/// Bước 2–6 của [`init_parallel`]; chạy đúng một lần (trong `OnceLock::get_or_init`).
fn parallel_body() -> Result<ParallelOutcome, InitError> {
    if !CONFIG_HAS_LOCKING.load(Ordering::Acquire) {
        return Ok(ParallelOutcome::Sequential(SequentialReason::NoLocking));
    }
    let cores = usize::try_from(crate::dispatch::affinity_physical_cores()).unwrap_or(0);
    if PARALLEL_THREADS.min(cores) < 2 {
        return Ok(ParallelOutcome::Sequential(SequentialReason::SingleCore));
    }
    parallel_phase()
}

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
fn parallel_phase() -> Result<ParallelOutcome, InitError> {
    imp::parallel_phase()
}

/// Đích khác linux x86_64 gnu: không tới được (init trả N-0034 nên `state()` không bao giờ Ok).
#[cfg(not(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")))]
fn parallel_phase() -> Result<ParallelOutcome, InitError> {
    Ok(ParallelOutcome::Sequential(
        SequentialReason::NotInitialized,
    ))
}

/// true chỉ khi [`init_parallel`] đã trả `Ok(Enabled)`. Một lần đọc atomic (đường nóng của dispatch).
pub fn parallel_ready() -> bool {
    matches!(PARALLEL.get(), Some(Ok(ParallelOutcome::Enabled)))
}

/// Số vùng đệm 128 MiB của OpenBLAS mà ngân sách session phải tính: 0 khi init chưa Ok; 1 sau init Ok
/// khi pha 2 chưa chạy hoặc ở lại tuần tự; 2 sau `Enabled`. Pha 2 trả Err: 2, cận trên bảo thủ vì vùng
/// thứ hai có thể đã ánh xạ trước lỗi (chỉ hai luồng gọi OpenBLAS nên không quá 2; bên gọi vốn dừng).
pub fn openblas_regions() -> u64 {
    if state() != InitState::Ok {
        return 0;
    }
    match PARALLEL.get() {
        Some(Ok(ParallelOutcome::Enabled)) | Some(Err(_)) => 2,
        _ => 1,
    }
}

/// Headroom `h` có đủ [`PARALLEL_HEADROOM_KB`] cho pha 2 không (RLIM_INFINITY luôn đủ).
pub const fn parallel_headroom_meets(h: Headroom) -> bool {
    match h {
        Headroom::Unlimited => true,
        Headroom::Kb(kb) => kb >= PARALLEL_HEADROOM_KB,
        Headroom::Negative => false,
    }
}

/// Chạy cặp (việc 3): `mll-blas-1` tính các hàng `[cut, m)` của out, luồng gọi tính
/// `[0, cut)`, cả hai qua `kernels::mll_matmul_rows` với ws NULL, 0; luồng gọi luôn chờ worker xong
/// rồi mới trả, kể cả khi lát của mình lỗi. Trả `(mã của luồng gọi, mã của worker)`.
///
/// `None` khi `!parallel_ready()`, khi worker không nhận được việc (đã thoát, hoặc khe việc còn bận),
/// hoặc khi worker thoát trước khi trả mã. Với `None` (và khi một mã khác MLL_OK), out có thể đã bị
/// ghi một phần: bên gọi chạy lại `mll_matmul` nguyên khối.
///
/// # Safety
/// - `out`, `a`, `b` thỏa tiền điều kiện của `kernels::mll_matmul` với ws NULL, 0 suốt lời gọi (vùng
///   nhớ hợp lệ theo shape, stride, dtype, căn lề; out không giao a, b); không tác nhân nào khác ghi
///   vào descriptor hay vùng nhớ của chúng trong lúc gọi.
/// - Trong lúc gọi, hai luồng cùng đọc `a`, `b` và ghi hai khoảng hàng rời nhau `[0, cut)`,
///   `[cut, m)` của `out`; `m` là số hàng của out, `cut` là bội 12 trong `(0, m)` (kernel tự kiểm,
///   sai thì trả mã, không ghi).
/// - Bên gọi giữ chốt OpenBLAS của dispatch suốt lời gọi, để tiến trình có tối đa hai lời gọi
///   OpenBLAS đồng thời.
pub(crate) unsafe fn matmul_rows_pair(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    cut: i64,
    m: i64,
) -> Option<(MllStatus, MllStatus)> {
    if !parallel_ready() {
        return None;
    }
    let _pair = worker::lock_pair();
    let job = worker::Job {
        out: *out,
        a: *a,
        b: *b,
        rows: Some((cut, m)),
        reps: 1,
    };
    if !worker::post(job) {
        return None;
    }
    // SAFETY: tiền điều kiện của hàm (# Safety) giữ descriptor và vùng nhớ hợp lệ suốt lời gọi; luồng
    // này ghi hàng [0, cut), worker ghi [cut, m): hai khoảng rời nhau; a, b chỉ đọc; ws NULL, 0 hợp lệ
    // vì ca chia được là f32/f64 (ws cần 0); kernel không giữ con trỏ sau khi trả về.
    let caller_status =
        unsafe { crate::kernels::mll_matmul_rows(out, a, b, core::ptr::null_mut(), 0, 0, cut) };
    let worker_status = worker::wait_result()?;
    Some((caller_status, worker_status))
}

/// Chạy cặp hai tích độc lập (backward matmul): `mll-blas-1` tính `out2 = a2 @ b2`, luồng gọi
/// tính `out1 = a1 @ b1`, cả hai qua `kernels::mll_matmul` nguyên khối với ws NULL, 0 (việc của worker
/// là `rows` = None, `reps` = 1). Luồng gọi luôn chờ worker xong rồi mới trả, kể cả khi tích của mình
/// lỗi. Trả `(mã của luồng gọi, mã của worker)`; `None` như [`matmul_rows_pair`] (khi đó out1 có thể đã
/// được ghi, out2 thì chưa hoặc đã xong: bên gọi chạy lại kernel backward nguyên khối).
///
/// Mỗi tích là đúng một lời gọi `mll_matmul` như lời gọi tuần tự, nên kết quả trùng bit với lời gọi
/// đó bất kể chạy trên luồng nào (không chia hàng, không cần điều kiện bội 12).
///
/// # Safety
/// - Mỗi bộ (`out1`, `a1`, `b1`) và (`out2`, `a2`, `b2`) thỏa tiền điều kiện của
///   `kernels::mll_matmul` với ws NULL, 0 suốt lời gọi.
/// - `out1` và `out2` rời nhau và không giao `a1`, `b1`, `a2`, `b2`: hai luồng chạy đồng thời, mỗi
///   luồng chỉ ghi out của mình, cả hai chỉ đọc bốn input. Không tác nhân nào khác ghi vào descriptor
///   hay vùng nhớ của chúng trong lúc gọi.
/// - Bên gọi giữ chốt OpenBLAS của dispatch suốt lời gọi, để tiến trình có tối đa hai lời gọi
///   OpenBLAS đồng thời.
pub(crate) unsafe fn matmul_pair_two(
    out1: &MllTensor,
    a1: &MllTensor,
    b1: &MllTensor,
    out2: &MllTensor,
    a2: &MllTensor,
    b2: &MllTensor,
) -> Option<(MllStatus, MllStatus)> {
    if !parallel_ready() {
        return None;
    }
    let _pair = worker::lock_pair();
    let job = worker::Job {
        out: *out2,
        a: *a2,
        b: *b2,
        rows: None,
        reps: 1,
    };
    if !worker::post(job) {
        return None;
    }
    // SAFETY: tiền điều kiện của hàm (# Safety): descriptor và vùng nhớ hợp lệ suốt lời gọi; luồng này
    // chỉ ghi out1, worker chỉ ghi out2, hai vùng rời nhau và không giao input nào; ws NULL, 0 hợp lệ
    // vì cả hai tích là f32/f64 (ws cần 0); kernel không giữ con trỏ sau khi trả về.
    let caller_status =
        unsafe { crate::kernels::mll_matmul(out1, a1, b1, core::ptr::null_mut(), 0) };
    let worker_status = worker::wait_result()?;
    Some((caller_status, worker_status))
}

/// Worker `mll-blas-1` của pha 2: một khe việc dưới Mutex + Condvar, tĩnh, không cấp phát khi giao việc.
///
/// - Hỏng: bên gọi chờ mãi (worker chết, hoặc chưa bao giờ nhận việc); hai bên đưa việc đồng thời làm
///   mất việc; worker dùng con trỏ sau khi bên đưa việc đã trả.
/// - Phòng: chỉ chờ sau một `post` thành công; mọi vòng chờ kiểm `alive` (guard Drop của worker đặt
///   false và đánh thức khi luồng worker thoát vì panic); `busy` chặn `post` thứ hai khi việc trước
///   chưa trả mã; `lock_pair` tuần tự hoá post → chờ của các bên gọi `matmul_rows_pair`; job chép
///   descriptor theo giá trị, worker lấy job ra khỏi khe trước khi chạy và chỉ nhận việc mới sau khi
///   trả mã; bên đưa việc luôn chờ mã trước khi trả.
/// - Thứ tự khoá: OPENBLAS_GATE (kernel_call) → PAIR → SLOT. Worker chỉ khoá SLOT và không gọi C khi giữ
///   khoá nào, nên không có chu trình.
/// - Không phục hồi được: worker chết thì mọi `post` sau trả false, dispatch chạy tuần tự.
/// - Chi phí: mỗi cặp hai lần khoá và hai lần đánh thức futex.
// Ngoài linux x86_64 gnu, pha 2 không tới được (`imp` không biên dịch): `spawn`, `wait_started`
// không có bên gọi.
#[cfg_attr(
    not(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")),
    allow(dead_code)
)]
mod worker {
    use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

    use crate::ffi::{MLL_OK, MllStatus, MllTensor};

    /// Một việc: `reps` lần `mll_matmul` (`rows` = None) hoặc `mll_matmul_rows` trên khoảng `rows`,
    /// với ws NULL, 0. Descriptor chép theo giá trị.
    #[derive(Clone, Copy)]
    pub(super) struct Job {
        pub(super) out: MllTensor,
        pub(super) a: MllTensor,
        pub(super) b: MllTensor,
        pub(super) rows: Option<(i64, i64)>,
        pub(super) reps: u8,
    }

    struct Slot {
        /// Luồng worker đang chạy vòng lặp (đặt true trước khi tạo luồng, false khi luồng thoát).
        alive: bool,
        /// Có việc đã đưa mà bên đưa chưa nhận mã.
        busy: bool,
        job: Option<Job>,
        /// Worker đã lấy việc hiện tại ra khỏi khe.
        started: bool,
        result: Option<MllStatus>,
    }

    // SAFETY: Slot chỉ không tự Send vì Job chứa con trỏ thô `data` của descriptor. Con trỏ đó chỉ được
    // dereference bởi kernel C trên worker, trong khoảng từ lúc bên đưa việc đặt Job vào khe (`post`)
    // tới lúc worker ghi `result`; suốt khoảng đó bên đưa việc bị chặn ở `wait_result` và giữ vùng nhớ
    // sống (tiền điều kiện của `matmul_rows_pair` và của pha 2). Sau khi ghi `result`, worker không
    // dùng lại con trỏ nào của Job; Job bị gỡ khỏi khe khi worker lấy ra hoặc khi worker thoát.
    unsafe impl Send for Slot {}

    struct Shared {
        slot: Mutex<Slot>,
        work: Condvar,
        done: Condvar,
        pair: Mutex<()>,
    }

    static SHARED: Shared = Shared {
        slot: Mutex::new(Slot {
            alive: false,
            busy: false,
            job: None,
            started: false,
            result: None,
        }),
        work: Condvar::new(),
        done: Condvar::new(),
        pair: Mutex::new(()),
    };

    fn lock_slot() -> MutexGuard<'static, Slot> {
        SHARED.slot.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Chốt tuần tự hoá post → chờ của các bên gọi `matmul_rows_pair`.
    pub(super) fn lock_pair() -> MutexGuard<'static, ()> {
        SHARED.pair.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Tạo worker (tách rời, sống tới hết tiến trình). false khi `std::thread::Builder::spawn` lỗi.
    pub(super) fn spawn() -> bool {
        {
            let mut slot = lock_slot();
            if slot.alive {
                return true;
            }
            slot.alive = true;
        }
        let spawned = std::thread::Builder::new()
            .name(super::PARALLEL_WORKER_NAME.to_owned())
            .stack_size(super::PARALLEL_WORKER_STACK_BYTES)
            .spawn(worker_main);
        if spawned.is_err() {
            lock_slot().alive = false;
            return false;
        }
        // JoinHandle bị bỏ khi `spawned` hết phạm vi: worker tách rời.
        true
    }

    /// Đưa `job` cho worker. false, không đưa gì, khi worker không sống hoặc việc trước chưa trả mã.
    pub(super) fn post(job: Job) -> bool {
        let mut slot = lock_slot();
        if !slot.alive || slot.busy {
            return false;
        }
        slot.busy = true;
        slot.job = Some(job);
        slot.started = false;
        slot.result = None;
        drop(slot);
        SHARED.work.notify_one();
        true
    }

    /// Sau `post`: chờ worker lấy việc ra khỏi khe. false khi worker thoát trước đó; khi ấy việc bị
    /// gỡ khỏi khe và chưa có lời gọi nào của việc này chạy.
    pub(super) fn wait_started() -> bool {
        let mut slot = lock_slot();
        loop {
            if slot.started || slot.result.is_some() {
                return true;
            }
            if !slot.alive {
                slot.job = None;
                slot.busy = false;
                return false;
            }
            slot = SHARED
                .done
                .wait(slot)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Sau `post`: chờ mã của việc. None khi worker thoát trước khi trả mã.
    pub(super) fn wait_result() -> Option<MllStatus> {
        let mut slot = lock_slot();
        loop {
            if let Some(status) = slot.result.take() {
                slot.busy = false;
                return Some(status);
            }
            if !slot.alive {
                slot.job = None;
                slot.busy = false;
                return None;
            }
            slot = SHARED
                .done
                .wait(slot)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    /// Đánh dấu worker đã thoát (chỉ khi panic unwind qua vòng lặp) và đánh thức mọi bên chờ.
    struct ExitGuard;

    impl Drop for ExitGuard {
        fn drop(&mut self) {
            let mut slot = lock_slot();
            slot.alive = false;
            slot.job = None;
            drop(slot);
            SHARED.done.notify_all();
        }
    }

    fn worker_main() {
        let _exit = ExitGuard;
        // Một lần lúc khởi động: cấp rồi trả một ô heap nhỏ để glibc gắn arena malloc của luồng này ngay
        // bây giờ (arena mới giữ chỗ 64 MiB VmSize), trước mọi lần đọc Δ của pha 2, không rơi vào giữa
        // một vòng ấm. Từ đây worker không cấp phát nữa.
        drop(core::hint::black_box(Box::new(0u64)));
        loop {
            let job = take_job();
            let status = run_job(&job);
            finish(status);
        }
    }

    fn take_job() -> Job {
        let mut slot = lock_slot();
        loop {
            if let Some(job) = slot.job.take() {
                slot.started = true;
                drop(slot);
                SHARED.done.notify_all();
                return job;
            }
            slot = SHARED
                .work
                .wait(slot)
                .unwrap_or_else(PoisonError::into_inner);
        }
    }

    fn finish(status: MllStatus) {
        lock_slot().result = Some(status);
        SHARED.done.notify_all();
    }

    fn run_job(job: &Job) -> MllStatus {
        let mut status = MLL_OK;
        for _ in 0..job.reps {
            status = match job.rows {
                // SAFETY: bất biến của Slot (xem `unsafe impl Send`): descriptor và vùng nhớ hợp lệ,
                // bên đưa việc đang chặn chờ mã; ws NULL, 0 hợp lệ với f32/f64 (ws cần 0); kernel
                // một luồng, không giữ con trỏ sau khi trả về.
                None => unsafe {
                    crate::kernels::mll_matmul(&job.out, &job.a, &job.b, core::ptr::null_mut(), 0)
                },
                // SAFETY: như trên; [begin, end) là khoảng hàng giao cho worker, rời khoảng của bên
                // gọi `matmul_rows_pair`.
                Some((begin, end)) => unsafe {
                    crate::kernels::mll_matmul_rows(
                        &job.out,
                        &job.a,
                        &job.b,
                        core::ptr::null_mut(),
                        0,
                        begin,
                        end,
                    )
                },
            };
            if status != MLL_OK {
                break;
            }
        }
        status
    }
}

// ---------------------------------------------------------------------------------------------
// Hàm thuần (test được trong #[test] thường)
// ---------------------------------------------------------------------------------------------

/// Điều 1: kiểm các chuỗi con bắt buộc và bị cấm, với cờ đa luồng mặc định của crate
/// ([`ALLOW_OPENBLAS_MULTITHREADED`]).
pub fn check_config(cfg: &[u8]) -> ConfigCheck {
    check_config_with(cfg, ALLOW_OPENBLAS_MULTITHREADED)
}

/// Điều 1: kiểm với cờ đa luồng tường minh. Hai trạng thái được chấp nhận: (a) config có
/// `SINGLE_THREADED` — qua ở cả hai giá trị cờ; (b) config không có `SINGLE_THREADED` — chỉ
/// qua khi `allow_multithreaded` là `true`. Version, corename ([`CONFIG_REQUIRED`]) bắt buộc
/// trong cả hai trạng thái; [`CONFIG_FORBIDDEN`] cấm trong cả hai. Thiếu `SINGLE_THREADED`
/// khi cờ tắt đặt bit 2 của `missing`. Runtime dùng [`check_config`]; tham số này cho test
/// tiêm cả hai nhánh mà không phải đổi hằng biên dịch.
pub fn check_config_with(cfg: &[u8], allow_multithreaded: bool) -> ConfigCheck {
    let mut missing = 0u8;
    for (i, tok) in CONFIG_REQUIRED.iter().enumerate() {
        if !contains(cfg, tok) {
            missing |= 1u8 << i;
        }
    }
    if !allow_multithreaded && !contains(cfg, CONFIG_SINGLE_THREADED) {
        missing |= 0b100;
    }
    ConfigCheck {
        null: false,
        missing,
        forbidden: contains(cfg, CONFIG_FORBIDDEN),
    }
}

fn contains(hay: &[u8], needle: &[u8]) -> bool {
    !needle.is_empty() && hay.windows(needle.len()).any(|w| w == needle)
}

/// Điều 2(a): chỉ nhận đúng `b"0\n"` hoặc `b"1\n"`.
pub fn parse_overcommit(b: &[u8]) -> Option<u8> {
    match b {
        b"0\n" => Some(0),
        b"1\n" => Some(1),
        _ => None,
    }
}

/// Các dòng của `/proc/self/status` mà init cần, lọc dần theo từng khúc đọc được. File có
/// dòng dài tùy máy (`Groups:` liệt kê mọi nhóm phụ) nên không giữ cả file. Không cấp phát.
pub struct StatusLines {
    buf: [u8; StatusLines::CAPACITY],
    len: usize,
    /// Vị trí trong `buf` của dòng đang đọc.
    line: usize,
    /// Dòng đang đọc không phải dòng cần: bỏ tới hết dòng.
    skipping: bool,
    /// Byte cuối cùng đã nhận là '\n'.
    ended: bool,
}

impl StatusLines {
    /// Đủ cho bốn dòng của [`StatusField::ALL`], mỗi dòng dưới 40 byte.
    pub const CAPACITY: usize = 1024;

    #[allow(clippy::new_without_default)]
    pub const fn new() -> StatusLines {
        StatusLines {
            buf: [0; StatusLines::CAPACITY],
            len: 0,
            line: 0,
            skipping: false,
            ended: false,
        }
    }

    /// Nhận khúc kế tiếp; `false` khi các dòng cần giữ không vừa bộ đệm.
    pub fn push(&mut self, chunk: &[u8]) -> bool {
        for &c in chunk {
            self.ended = c == b'\n';
            if !self.skipping {
                let Some(slot) = self.buf.get_mut(self.len) else {
                    return false;
                };
                *slot = c;
                self.len += 1;
                let line = self.buf.get(self.line..self.len).unwrap_or(&[]);
                if !StatusField::ALL.iter().any(|f| {
                    let n = f.key().len().min(line.len());
                    f.key().get(..n) == line.get(..n)
                }) {
                    self.len = self.line;
                    self.skipping = true;
                }
            }
            if self.ended {
                self.line = self.len;
                self.skipping = false;
            }
        }
        true
    }

    /// [`parse_status`] trên các dòng đã giữ.
    pub fn parse(&self) -> Result<ProcStatus, StatusParseError> {
        if !self.ended {
            return Err(StatusParseError::Unterminated);
        }
        match self.buf.get(..self.len) {
            // Không giữ dòng nào: thiếu trường, không phải cụt.
            None | Some([]) => parse_status(b"\n"),
            Some(kept) => parse_status(kept),
        }
    }
}

/// Parse chặt `/proc/self/status`: phải kết thúc bằng '\n'; mỗi trường đúng một dòng; sau khóa
/// có ≥ 1 ký tự trắng, 1..=20 chữ số (cộng dồn checked), rồi đúng " kB" (trường Vm) hoặc hết dòng
/// (Threads).
pub fn parse_status(text: &[u8]) -> Result<ProcStatus, StatusParseError> {
    if text.last() != Some(&b'\n') {
        return Err(StatusParseError::Unterminated);
    }
    let mut vals: [Option<u64>; 4] = [None; 4];
    for line in text.split(|&c| c == b'\n') {
        for (slot, field) in vals.iter_mut().zip(StatusField::ALL) {
            let Some(rest) = line.strip_prefix(field.key()) else {
                continue;
            };
            if slot.is_some() {
                return Err(StatusParseError::Duplicate(field));
            }
            *slot =
                Some(parse_value(rest, field.has_kb()).ok_or(StatusParseError::Malformed(field))?);
        }
    }
    let [threads, vmlck, vmsize, vmdata] = vals;
    Ok(ProcStatus {
        threads: threads.ok_or(StatusParseError::Missing(StatusField::Threads))?,
        vmlck_kb: vmlck.ok_or(StatusParseError::Missing(StatusField::VmLck))?,
        vmsize_kb: vmsize.ok_or(StatusParseError::Missing(StatusField::VmSize))?,
        vmdata_kb: vmdata.ok_or(StatusParseError::Missing(StatusField::VmData))?,
    })
}

fn parse_value(rest: &[u8], kb: bool) -> Option<u64> {
    let ws = rest
        .iter()
        .take_while(|&&c| c == b' ' || c == b'\t')
        .count();
    if ws == 0 {
        return None;
    }
    let rest = rest.get(ws..)?;
    let nd = rest.iter().take_while(|c| c.is_ascii_digit()).count();
    if nd == 0 || nd > 20 {
        return None;
    }
    let (digits, tail) = rest.split_at_checked(nd)?;
    let mut v: u64 = 0;
    for &c in digits {
        v = v
            .checked_mul(10)?
            .checked_add(u64::from(c.wrapping_sub(b'0')))?;
    }
    let want: &[u8] = if kb { b" kB" } else { b"" };
    if tail != want {
        return None;
    }
    Some(v)
}

/// Điều 3(a), 3(b): so RLIM_INFINITY trước; ⌊rlim_cur / 4096⌋ × 4 − vm_kb bằng u64 checked.
pub const fn headroom_kb(rlim_cur: u64, vm_kb: u64) -> Headroom {
    if rlim_cur == RLIM_INFINITY {
        return Headroom::Unlimited;
    }
    match (rlim_cur / 4096).checked_mul(4) {
        Some(limit_kb) => match limit_kb.checked_sub(vm_kb) {
            Some(kb) => Headroom::Kb(kb),
            None => Headroom::Negative,
        },
        None => Headroom::Negative,
    }
}

/// Điều 5(b): after − before, có dấu 64 bit. `None` khi số vượt i64 hoặc phép trừ tràn.
pub fn delta_kb(before_kb: u64, after_kb: u64) -> Option<i64> {
    let before = i64::try_from(before_kb).ok()?;
    let after = i64::try_from(after_kb).ok()?;
    after.checked_sub(before)
}

/// Điều 5(b), thứ tự ưu tiên: Δ = 0 ở cả hai số → N-0038; một số > DELTA_MAX_KB →
/// X-0212; một số < DELTA_MIN_KB (kể cả âm, hoặc chỉ một số bằng 0) hoặc tràn → X-0213; còn lại
/// đạt (`None`).
/// Điều 5(b): lỗi của bước kiểm SAU chuỗi ấm theo thứ tự ưu tiên, thuần và kiểm
/// được bằng unit test không cần mlock thật:
/// 1. VmLck của V1 ≠ 0 → `N0038` (`Detail::VmLck`): `mlockall` xảy ra giữa chuỗi phải bị từ chối
///    kể cả khi Δ sạch — trước đây VmLck của V1 bị `.vm()` bỏ rơi nên sót.
/// 2. Ngược lại ủy quyền [`classify_delta`] cho (ΔVmSize, ΔVmData) đúng như trước.
///
/// Thuần túy trên (VmLck của V1, hai Δ); không đọc /proc, không gọi hệ thống. Hạng Fail
/// (terminal, vì OpenBLAS đã được gọi) do `check_delta` quyết, không nằm ở đây.
pub const fn classify_post_warmup(
    v1_vmlck_kb: u64,
    dsize: Option<i64>,
    ddata: Option<i64>,
) -> Option<InitCode> {
    if v1_vmlck_kb != 0 {
        Some(InitCode::N0038)
    } else {
        classify_delta(dsize, ddata)
    }
}

/// Điều 1: giá trị `openblas_get_num_threads()` trả về có đạt cổng một luồng không.
/// Đúng 1 mới đạt; 0, âm (lỗi thư viện) và >1 đều không đạt — không có đường “qua mặc định”.
pub const fn blas_thread_count_ok(threads: i32) -> bool {
    threads == 1
}

pub const fn classify_delta(dsize: Option<i64>, ddata: Option<i64>) -> Option<InitCode> {
    match (dsize, ddata) {
        (Some(0), Some(0)) => Some(InitCode::N0038),
        (Some(s), Some(d)) => {
            if s > DELTA_MAX_KB || d > DELTA_MAX_KB {
                Some(InitCode::X0212)
            } else if s < DELTA_MIN_KB || d < DELTA_MIN_KB {
                Some(InitCode::X0213)
            } else {
                None
            }
        }
        _ => Some(InitCode::X0213),
    }
}

// ---------------------------------------------------------------------------------------------
// Phần phụ thuộc hệ (linux x86_64 glibc)
// ---------------------------------------------------------------------------------------------

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
mod imp {
    use super::*;

    use core::ffi::{CStr, c_char, c_int, c_uint, c_void};
    use std::fs::File;
    use std::io::{ErrorKind, Read};

    use crate::ffi::{MLL_E_INTERNAL, MLL_MAX_DIMS, MLL_OK, MllTensor};

    const _: () = assert!(usize::BITS == 64);

    // libc của glibc x86_64, khai báo tay: không có crate libc (build chạy --offline --locked).
    // Assert chỉ kiểm cỡ và offset; ngữ nghĩa trường: Chưa kiểm chứng (ca H8–H10).

    #[repr(C)]
    struct RLimit {
        cur: u64,
        _max: u64,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct TimeVal {
        sec: i64,
        usec: i64,
    }

    /// `struct itimerval`: it_interval trước, it_value sau.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct ITimerVal {
        interval: TimeVal,
        value: TimeVal,
    }

    /// `__sigset_t`: 1024 bit.
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SigSet {
        val: [u64; 16],
    }

    /// `struct sigaction` (152 B). Các trường chỉ đi qua FFI.
    #[repr(C)]
    #[derive(Clone, Copy)]
    #[allow(dead_code)]
    struct SigAction {
        handler: usize,
        mask: SigSet,
        flags: c_int,
        restorer: usize,
    }

    const _: () = assert!(core::mem::size_of::<RLimit>() == 16);
    const _: () = assert!(core::mem::size_of::<TimeVal>() == 16);
    const _: () = assert!(core::mem::size_of::<ITimerVal>() == 32);
    const _: () = assert!(core::mem::offset_of!(ITimerVal, value) == 16);
    const _: () = assert!(core::mem::size_of::<SigSet>() == 128);
    const _: () = assert!(core::mem::size_of::<SigAction>() == 152);
    const _: () = assert!(core::mem::offset_of!(SigAction, mask) == 8);
    const _: () = assert!(core::mem::offset_of!(SigAction, flags) == 136);
    const _: () = assert!(core::mem::offset_of!(SigAction, restorer) == 144);

    const RLIMIT_DATA: c_int = 2;
    const RLIMIT_AS: c_int = 9;
    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const MAP_PRIVATE: c_int = 0x02;
    const MAP_ANONYMOUS: c_int = 0x20;
    const ITIMER_REAL: c_int = 0;
    const SIG_BLOCK: c_int = 0;
    const SIG_DFL: usize = 0;
    // errno (EPERM, EAGAIN, ENOMEM, EACCES, ENFILE, EMFILE) khai báo ở cấp module, dùng qua
    // proc_errno_code và probe_errno_code.
    /// Số lần thử lại tối đa khi `read` gặp EINTR: vòng đọc có cận.
    const MAX_EINTR: u32 = 16;

    // SAFETY: nguyên mẫu chép theo glibc x86_64 và OpenBLAS; điều kiện từng lời gọi ghi tại nơi gọi.
    unsafe extern "C" {
        fn getrlimit(resource: c_int, rlim: *mut RLimit) -> c_int;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn getitimer(which: c_int, value: *mut ITimerVal) -> c_int;
        fn sigprocmask(how: c_int, set: *const SigSet, old: *mut SigSet) -> c_int;
        fn sigaction(signum: c_int, act: *const SigAction, old: *mut SigAction) -> c_int;
        fn alarm(seconds: c_uint) -> c_uint;
        /// libopenblas.so.0: `char *openblas_get_config(void)`, trả bộ đệm tĩnh.
        fn openblas_get_config() -> *const c_char;
        /// libopenblas.so.0: `int openblas_get_num_threads(void)` (OpenBLAS 0.3.29 LP64).
        /// Đã xác minh bằng `nm -D` trên `/lib64/libopenblas.so.0` của máy này (symbol `T`, cùng
        /// thư viện đã liên kết ở trên qua `-l:libopenblas.so.0` trong build.rs): ký tự thực sự
        /// liên kết được từ crate này, không phải khai báo tượng trưng.
        fn openblas_get_num_threads() -> c_int;
    }

    const BUFFER_FAIL: Fail = Fail::term(InitCode::X0214, Detail::Buffer);

    /// errno của lời gọi libc vừa lỗi; gọi ngay sau lời gọi đó.
    fn last_errno() -> i32 {
        std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
    }

    // ---- Đọc /proc (điều 2) ----

    enum ReadErr {
        Io(i32),
        Truncated,
    }

    /// Đọc trọn file nhỏ vào `buf` trên stack. Bộ đệm đầy thì coi là cụt, không parse phần đã đọc.
    fn read_small(path: &str, buf: &mut [u8]) -> Result<usize, ReadErr> {
        let mut file = File::open(path).map_err(|e| ReadErr::Io(e.raw_os_error().unwrap_or(0)))?;
        let mut len = 0usize;
        let mut eintr = 0u32;
        loop {
            let rest = match buf.get_mut(len..) {
                Some(r) if !r.is_empty() => r,
                _ => return Err(ReadErr::Truncated),
            };
            match file.read(rest) {
                Ok(0) => return Ok(len),
                Ok(n) => len = len.saturating_add(n),
                Err(e) if e.kind() == ErrorKind::Interrupted && eintr < MAX_EINTR => eintr += 1,
                Err(e) => return Err(ReadErr::Io(e.raw_os_error().unwrap_or(0))),
            }
        }
    }

    fn read_status_lines() -> Result<StatusLines, ReadErr> {
        let io = |e: std::io::Error| ReadErr::Io(e.raw_os_error().unwrap_or(0));
        let mut file = File::open("/proc/self/status").map_err(io)?;
        let mut lines = StatusLines::new();
        let mut chunk = [0u8; 4096];
        let mut eintr = 0u32;
        loop {
            match file.read(&mut chunk) {
                Ok(0) => return Ok(lines),
                Ok(n) => {
                    if !lines.push(chunk.get(..n).unwrap_or(&[])) {
                        return Err(ReadErr::Truncated);
                    }
                }
                Err(e) if e.kind() == ErrorKind::Interrupted && eintr < MAX_EINTR => eintr += 1,
                Err(e) => return Err(io(e)),
            }
        }
    }

    fn proc_fail(file: ProcFile, e: ReadErr, terminal: bool) -> Fail {
        let (code, detail) = match e {
            // Hết fd hoặc bộ nhớ nhân khi mở, đọc /proc → R-0116; errno khác
            // → N-0036 hoặc N-0037.
            ReadErr::Io(errno) => (
                proc_errno_code(file, errno),
                Detail::ProcRead { file, errno },
            ),
            ReadErr::Truncated => (
                match file {
                    ProcFile::Overcommit => InitCode::N0036,
                    ProcFile::Status => InitCode::N0037,
                },
                Detail::ProcTruncated { file },
            ),
        };
        Fail {
            err: InitError { code, detail },
            terminal,
        }
    }

    fn read_overcommit() -> Result<u8, Fail> {
        let mut buf = [0u8; 16];
        let len = read_small("/proc/sys/vm/overcommit_memory", &mut buf)
            .map_err(|e| proc_fail(ProcFile::Overcommit, e, false))?;
        match parse_overcommit(buf.get(..len).unwrap_or(&[])) {
            Some(v) => Ok(v),
            None => Err(Fail::retry(
                InitCode::N0036,
                Detail::Overcommit {
                    bytes: buf,
                    len: u8::try_from(len).unwrap_or(u8::MAX),
                },
            )),
        }
    }

    fn read_status(terminal: bool) -> Result<ProcStatus, Fail> {
        let lines = read_status_lines().map_err(|e| proc_fail(ProcFile::Status, e, terminal))?;
        lines.parse().map_err(|e| Fail {
            err: InitError {
                code: InitCode::N0037,
                detail: Detail::StatusParse(e),
            },
            terminal,
        })
    }

    // ---- Điều 1 ----

    /// Điều 1: `Ok(single_threaded)` — `true` ở trạng thái (a) có `SINGLE_THREADED`, `false`
    /// ở trạng thái (b) đa luồng. `run()` dùng giá trị này để quyết có ép Threads = 1 ở điều
    /// 2(b) hay không.
    fn check_openblas_config() -> Result<bool, Fail> {
        // Pha 2 (bước 2) đọc cờ USE_LOCKING của chính lần chạy này: xoá trước, chỉ đặt
        // lại khi đọc được chuỗi config. Một lần store atomic, không cấp phát.
        CONFIG_HAS_LOCKING.store(false, Ordering::Release);
        // SAFETY: hàm C không tham số của libopenblas.so.0 (build.rs link). Chỉ trả con trỏ tới
        // bộ đệm tĩnh của thư viện, hoặc NULL (kiểm ngay dưới); không chạm bộ nhớ của Rust.
        let p = unsafe { openblas_get_config() };
        if p.is_null() {
            // NULL: thiếu cả hai token bắt buộc; bit 2 chỉ đặt khi đa luồng chưa bật.
            let missing = if ALLOW_OPENBLAS_MULTITHREADED {
                0b011
            } else {
                0b111
            };
            return Err(Fail::retry(
                InitCode::N0035,
                Detail::Config(ConfigCheck {
                    null: true,
                    missing,
                    forbidden: false,
                }),
            ));
        }
        // SAFETY: p khác NULL, trỏ tới chuỗi C kết thúc NUL trong bộ đệm tĩnh của libopenblas,
        // sống suốt tiến trình. Chỉ đọc tại đây, không giữ con trỏ. Init chạy trước khi có
        // luồng khác (tiền điều kiện của bên gọi; Threads kiểm ở điều 2(b)), nên không ai ghi
        // bộ đệm này trong lúc đọc. Ở trạng thái đa luồng, tiền điều kiện đó do bên gọi bảo
        // đảm (xem điều 2(b) trong run()).
        let bytes = unsafe { CStr::from_ptr(p) }.to_bytes();
        CONFIG_HAS_LOCKING.store(contains(bytes, CONFIG_USE_LOCKING), Ordering::Release);
        let single_threaded = contains(bytes, CONFIG_SINGLE_THREADED);
        let check = check_config_with(bytes, ALLOW_OPENBLAS_MULTITHREADED);
        if check.ok() {
            Ok(single_threaded)
        } else {
            Err(Fail::retry(InitCode::N0035, Detail::Config(check)))
        }
    }

    // ---- Điều 1, kiểm runtime số luồng OpenBLAS ----

    /// Kiểm runtime: OpenBLAS thật sự báo 1 luồng khi cổng một luồng đang hiệu lực.
    ///
    /// Trước nay tính một luồng chỉ suy ra từ chuỗi config (`SINGLE_THREADED` qua
    /// [`check_openblas_config`]) cộng với cờ biên dịch [`ALLOW_OPENBLAS_MULTITHREADED`] — tức
    /// một giả định build-time: một build thiếu nhãn nhưng vẫn chạy đa luồng thật (hoặc ngược
    /// lại, bị ép qua biến môi trường/pthread) sẽ không bị phát hiện. Đây là bản kiểm mạnh nhất
    /// khả thi trong crate này: gọi `openblas_get_num_threads()` của đúng thư viện đã liên kết
    /// (đã xác minh symbol tồn tại bằng `nm -D`; xem khai báo FFI) ngay sau điều 1, trước khi
    /// đọc /proc — tức trước bất kỳ lần gọi matmul nào.
    ///
    /// Phạm vi còn lại vẫn phải giả định ở thời điểm biên dịch (ghi rõ để không ai tưởng đã
    /// kiểm đủ): (i) thư viện được liên kết đúng là OpenBLAS 0.3.29 Haswell đã đo — điều 1 kiểm
    /// chuỗi config của chính lần gọi này; (ii) số luồng không đổi giữa lần kiểm này và các lần
    /// gọi matmul sau — init chỉ gọi một lần và [`init`] từ chối chạy lại khi đã Ok, nên không có
    /// đường đổi cấu hình hợp lệ nào trong crate này sau cổng này.
    ///
    /// Chỉ thi hành khi `ALLOW_OPENBLAS_MULTITHREADED == false` (đúng vai trò là cờ cổng một luồng): ở
    /// trạng thái (b) đa luồng được phép thì số luồng runtime không còn là điều kiện đạt. Mã lỗi
    /// là N-0035 như điều 1 — build tự khai một luồng mà runtime báo đa luồng là lệch khỏi bản
    /// đã đo; hạng retryable như điều 1 (chưa gọi matmul nào). Giá trị trả về không phải u64
    /// nên mang qua [`Detail::OpenblasThreads`] thay vì tái dùng `Detail::Threads` (Threads
    /// của tiến trình, kB/u64 từ /proc).
    fn check_openblas_threads() -> Result<(), Fail> {
        if ALLOW_OPENBLAS_MULTITHREADED {
            return Ok(());
        }
        // SAFETY: hàm C không tham số của libopenblas.so.0 (build.rs link; symbol đã xác minh
        // bằng `nm -D`). Chỉ đọc biến cấu hình nội bộ của thư viện, trả int; không chạm bộ nhớ
        // của Rust, không cấp phát.
        let threads = unsafe { openblas_get_num_threads() };
        match blas_thread_count_ok(threads) {
            true => Ok(()),
            false => Err(Fail::retry(
                InitCode::N0035,
                Detail::OpenblasThreads { threads },
            )),
        }
    }

    // ---- Bộ hẹn giờ (điều 4; Chưa kiểm chứng) ----

    /// ITIMER_REAL phải bằng 0 ở cả bốn trường (cả it_interval); SIGALRM không bị chặn.
    /// Chỉ ĐỌC mask của tiến trình, không sửa (contract điều 4: không đạt thì từ chối).
    fn check_timer_state() -> Result<(), Fail> {
        let mut it = ITimerVal {
            interval: TimeVal { sec: 0, usec: 0 },
            value: TimeVal { sec: 0, usec: 0 },
        };
        // SAFETY: `it` là biến cục bộ đúng bố cục `struct itimerval` (assert ở trên); getitimer
        // chỉ ghi vào nó.
        if unsafe { getitimer(ITIMER_REAL, &mut it) } != 0 {
            return Err(Fail::retry(
                InitCode::X0214,
                Detail::Syscall {
                    func: SysFn::Getitimer,
                    errno: last_errno(),
                },
            ));
        }
        if it.interval.sec != 0 || it.interval.usec != 0 || it.value.sec != 0 || it.value.usec != 0
        {
            return Err(Fail::retry(
                InitCode::N0038,
                Detail::Itimer {
                    interval_sec: it.interval.sec,
                    interval_usec: it.interval.usec,
                    value_sec: it.value.sec,
                    value_usec: it.value.usec,
                },
            ));
        }
        let mut old = SigSet { val: [0; 16] };
        // SAFETY: set = NULL nên chỉ đọc mask hiện tại vào `old` (cục bộ, đúng bố cục 128 B);
        // không đổi mask.
        if unsafe { sigprocmask(SIG_BLOCK, core::ptr::null(), &mut old) } != 0 {
            return Err(Fail::retry(
                InitCode::X0214,
                Detail::Syscall {
                    func: SysFn::Sigprocmask,
                    errno: last_errno(),
                },
            ));
        }
        // Tín hiệu n là bit n − 1 của từ 0 (SIGALRM = 14 → bit 13).
        if (old.val[0] >> (SIGALRM - 1)) & 1 == 1 {
            return Err(Fail::retry(InitCode::N0038, Detail::SigalrmBlocked));
        }
        Ok(())
    }

    /// Guard của điều 4. Drop (đường unwind hoặc trả sớm) chạy `alarm(0)` rồi khôi phục sigaction.
    struct AlarmGuard {
        saved: SigAction,
        active: bool,
    }

    impl AlarmGuard {
        /// Trước chuỗi: kiểm getitimer và mask; lưu sigaction cũ; đặt SIG_DFL (sa_mask rỗng đặt
        /// tường minh, sa_flags 0; không handler, không mã thoát riêng); `alarm(secs)` phải trả 0.
        fn arm(secs: NonZeroU32) -> Result<AlarmGuard, Fail> {
            check_timer_state()?;
            let empty = SigSet { val: [0; 16] };
            let mut saved = SigAction {
                handler: 0,
                mask: empty,
                flags: 0,
                restorer: 0,
            };
            // SAFETY: act = NULL nên chỉ đọc action hiện tại vào `saved` (cục bộ, đúng bố cục
            // 152 B); không đổi gì.
            if unsafe { sigaction(SIGALRM, core::ptr::null(), &mut saved) } != 0 {
                return Err(Fail::retry(
                    InitCode::X0214,
                    Detail::Syscall {
                        func: SysFn::Sigaction,
                        errno: last_errno(),
                    },
                ));
            }
            let dfl = SigAction {
                handler: SIG_DFL,
                mask: empty,
                flags: 0,
                restorer: 0,
            };
            // SAFETY: `dfl` cục bộ, đúng bố cục; old = NULL. Đặt SIG_DFL cho SIGALRM: không có mã
            // Rust nào chạy trong ngữ cảnh signal.
            if unsafe { sigaction(SIGALRM, &dfl, core::ptr::null_mut()) } != 0 {
                // sigaction lỗi thì action không đổi: không cần hoàn tác.
                return Err(Fail::retry(
                    InitCode::X0214,
                    Detail::Syscall {
                        func: SysFn::Sigaction,
                        errno: last_errno(),
                    },
                ));
            }
            let guard = AlarmGuard {
                saved,
                active: true,
            };
            // SAFETY: alarm không có tiền điều kiện bộ nhớ.
            let prev = unsafe { alarm(secs.get()) };
            if prev != 0 {
                // Có alarm đang chờ dù getitimer vừa trả 0. Hoàn tác: huỷ alarm của guard, khôi
                // phục action, rồi đặt lại alarm cũ (độ phân giải giây).
                return Err(match guard.disarm() {
                    Ok(()) => {
                        // SAFETY: alarm không có tiền điều kiện bộ nhớ.
                        unsafe { alarm(prev) };
                        Fail::retry(
                            InitCode::N0038,
                            Detail::AlarmPending {
                                remaining_secs: prev,
                            },
                        )
                    }
                    Err(errno) => Fail::term(InitCode::X0214, Detail::TimerRestore { errno }),
                });
            }
            Ok(guard)
        }

        /// Sau chuỗi: `alarm(0)` rồi khôi phục sigaction cũ. Err: errno của sigaction.
        fn disarm(mut self) -> Result<(), i32> {
            self.active = false;
            restore(&self.saved)
        }
    }

    fn restore(saved: &SigAction) -> Result<(), i32> {
        // SAFETY: alarm không có tiền điều kiện bộ nhớ; alarm(0) huỷ hẹn giờ của guard.
        unsafe { alarm(0) };
        // SAFETY: `saved` do chính sigaction ghi ở `arm` (bố cục đúng); old = NULL.
        if unsafe { sigaction(SIGALRM, saved, core::ptr::null_mut()) } != 0 {
            return Err(last_errno());
        }
        Ok(())
    }

    impl Drop for AlarmGuard {
        fn drop(&mut self) {
            if self.active {
                self.active = false;
                // Không báo lỗi được trong Drop: hoàn tác hết mức có thể.
                let _ = restore(&self.saved);
            }
        }
    }

    /// Lỗi sau khi đã đặt guard, trước chuỗi: gỡ guard; gỡ hỏng thì X-0214, FailedTerminal.
    fn undo(guard: AlarmGuard, f: Fail) -> Fail {
        match guard.disarm() {
            Ok(()) => f,
            Err(errno) => Fail::term(InitCode::X0214, Detail::TimerRestore { errno }),
        }
    }

    pub(super) fn timed<R>(secs: NonZeroU32, f: impl FnOnce() -> R) -> Result<R, InitError> {
        let guard = AlarmGuard::arm(secs).map_err(|fl| fl.err)?;
        let r = f();
        guard.disarm().map_err(|errno| InitError {
            code: InitCode::X0214,
            detail: Detail::TimerRestore { errno },
        })?;
        Ok(r)
    }

    // ---- Điều 3 ----

    fn soft_limit(resource: c_int) -> Result<u64, Fail> {
        let mut r = RLimit { cur: 0, _max: 0 };
        // SAFETY: `r` cục bộ, đúng bố cục `struct rlimit` (2 × u64); getrlimit chỉ ghi vào nó.
        if unsafe { getrlimit(resource, &mut r) } != 0 {
            // Với tham số hằng chỉ có EFAULT, EINVAL, tức init tự sai → X-0214.
            return Err(Fail::retry(
                InitCode::X0214,
                Detail::Syscall {
                    func: SysFn::Getrlimit,
                    errno: last_errno(),
                },
            ));
        }
        Ok(r.cur)
    }

    fn check_headroom(which: RlimitKind, rlim_cur: u64, vm_kb: u64) -> Result<Headroom, Fail> {
        let headroom = headroom_kb(rlim_cur, vm_kb);
        if headroom.meets_req() {
            Ok(headroom)
        } else {
            Err(Fail::retry(
                InitCode::R0113,
                Detail::Rlimit {
                    which,
                    rlim_cur,
                    vm_kb,
                    headroom,
                },
            ))
        }
    }

    /// Ánh xạ thử 3(c): MAP_PRIVATE | MAP_ANONYMOUS (không MAP_SHARED, không MAP_NORESERVE), không
    /// chạm trang, munmap ngay, không giữ địa chỉ. Commit tạm H_REQ_KB trong khoảng mmap–munmap.
    fn probe_mapping(as_cur: u64, data_cur: u64, st: &ProcStatus) -> Result<(), Fail> {
        // SAFETY: ánh xạ ẩn danh mới (addr NULL, không MAP_FIXED, fd -1, offset 0) nên không đụng
        // vùng nhớ nào đang có. Kết quả chỉ được so với MAP_FAILED và chuyển cho munmap, không bao
        // giờ bị đọc hay ghi.
        let p = unsafe {
            mmap(
                core::ptr::null_mut(),
                PROBE_BYTES,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if p.addr() == usize::MAX {
            let errno = last_errno();
            // R-0114 chỉ cho ENOMEM; EAGAIN → N-0038, EINVAL và errno khác → X-0214.
            let code = probe_errno_code(errno);
            return Err(Fail::retry(
                code,
                Detail::ProbeMmap {
                    errno,
                    as_cur,
                    data_cur,
                    vmsize_kb: st.vmsize_kb,
                    vmdata_kb: st.vmdata_kb,
                },
            ));
        }
        // SAFETY: (p, PROBE_BYTES) đúng là vùng mmap vừa trả; không ai khác biết địa chỉ này; sau
        // lời gọi, p không được dùng lại.
        if unsafe { munmap(p, PROBE_BYTES) } != 0 {
            // Vùng còn đó; chạy lại sẽ chồng thêm một vùng: FailedTerminal.
            return Err(Fail::term(
                InitCode::X0214,
                Detail::ProbeMunmap {
                    errno: last_errno(),
                },
            ));
        }
        Ok(())
    }

    // ---- Điều 4, 5(a): chuỗi ấm ----

    const fn pair_f32(bits: u32) -> u64 {
        (bits as u64) | ((bits as u64) << 32)
    }

    /// Từ u64 chứa 1 theo dtype (f32: hai phần tử, đối xứng nên không phụ thuộc thứ tự byte).
    fn one_word(dtype: DType) -> u64 {
        if dtype == DType::F64 {
            1.0f64.to_bits()
        } else {
            pair_f32(1.0f32.to_bits())
        }
    }

    fn nan_word(dtype: DType) -> u64 {
        if dtype == DType::F64 {
            f64::NAN.to_bits()
        } else {
            pair_f32(f32::NAN.to_bits())
        }
    }

    fn tensor(data: *mut u64, dtype: DType, rows: i64, cols: i64, s: [i64; 2]) -> MllTensor {
        MllTensor {
            data: data.cast::<c_void>(),
            dtype: dtype.code(),
            ndim: 2,
            shape: [rows, cols, 0, 0, 0, 0, 0, 0],
            stride: [s[0], s[1], 0, 0, 0, 0, 0, 0],
        }
    }
    const _: () = assert!(MLL_MAX_DIMS == 8);

    fn run_chain(buf: &mut WarmupBuffer) -> Result<(), Fail> {
        let (a_cell, rest) = buf
            .words
            .split_at_mut_checked(CELL_WORDS)
            .ok_or(BUFFER_FAIL)?;
        let (b_cell, c_cell) = rest.split_at_mut_checked(CELL_WORDS).ok_or(BUFFER_FAIL)?;
        if c_cell.len() != CELL_WORDS {
            return Err(BUFFER_FAIL);
        }
        let mut filled: Option<DType> = None;
        for (i, spec) in WARMUP_STEPS.iter().enumerate() {
            // A = B = 1 theo dtype, điền khi vào pha (f32 bước 1–8, f64 bước 9–17), CHỈ trong phần
            // đầu ô mà các bước cùng dtype đọc (`read_words`, tính lúc biên dịch; assert
            // `fill_covers_reads`). Mọi phần tử bước nào đó đọc đều bằng 1 theo dtype; phần ô không
            // bước nào đọc giữ 0 của `WarmupBuffer::new` và không bị chạm. Phần của pha trước nằm
            // ngoài phần đọc của pha sau (nếu có) không được pha sau đọc.
            if filled != Some(spec.dtype) {
                let (a_words, b_words) = match spec.dtype {
                    DType::F32 => F32_READ_WORDS,
                    DType::F64 => F64_READ_WORDS,
                    // Không tới được: `layout_fits` chỉ nhận f32, f64.
                    _ => return Err(BUFFER_FAIL),
                };
                let one = one_word(spec.dtype);
                a_cell.get_mut(..a_words).ok_or(BUFFER_FAIL)?.fill(one);
                b_cell.get_mut(..b_words).ok_or(BUFFER_FAIL)?.fill(one);
                filled = Some(spec.dtype);
            }
            let step = u8::try_from(i + 1).map_err(|_| BUFFER_FAIL)?;
            run_step(step, spec, a_cell, b_cell, c_cell)?;
        }
        Ok(())
    }

    fn run_step(
        step: u8,
        spec: &WarmupStep,
        a_cell: &mut [u64],
        b_cell: &mut [u64],
        c_cell: &mut [u64],
    ) -> Result<(), Fail> {
        let n_out = spec
            .m
            .checked_mul(spec.n)
            .and_then(|v| usize::try_from(v).ok())
            .ok_or(BUFFER_FAIL)?;
        let words = if spec.dtype == DType::F64 {
            n_out
        } else {
            n_out.div_ceil(2)
        };
        // Out điền NaN trước mỗi bước (f32, M·N lẻ: thêm nửa từ, vẫn trong ô out).
        c_cell
            .get_mut(..words)
            .ok_or(BUFFER_FAIL)?
            .fill(nan_word(spec.dtype));
        let (sa, sb, so) = spec.strides();
        let a = tensor(a_cell.as_mut_ptr(), spec.dtype, spec.m, spec.k, sa);
        let b = tensor(b_cell.as_mut_ptr(), spec.dtype, spec.k, spec.n, sb);
        let out = tensor(c_cell.as_mut_ptr(), spec.dtype, spec.m, spec.n, so);
        // SAFETY: (1) out, a, b là biến cục bộ, hợp lệ suốt lời gọi. (2) data trỏ vào ba ô rời nhau
        // của WarmupBuffer, đang mượn &mut độc quyền: không tham chiếu Rust nào tới các ô trong
        // lúc gọi. Khoảng byte mà shape và stride mô tả nằm trong ô 2 MiB của nó (assert
        // layout_fits lúc biên dịch), căn 8 byte. (3) ws = NULL, ws_bytes = 0 hợp lệ với f32, f64
        // (matmul.h: workspace 0). (4) Kernel một luồng, chỉ đọc a, b, không giữ con trỏ sau khi
        // trả về.
        let status = unsafe { crate::kernels::mll_matmul(&out, &a, &b, core::ptr::null_mut(), 0) };
        if status != MLL_OK {
            return Err(Fail::term(
                InitCode::X0213,
                Detail::StepStatus {
                    step,
                    spec: *spec,
                    status,
                },
            ));
        }
        check_out(step, spec, c_cell, n_out)
    }

    /// Điều 5(a): mọi phần tử out bằng K, so chính xác (K = 4, 128 hoặc 512, biểu diễn đúng ở f32,
    /// f64).
    fn check_out(step: u8, spec: &WarmupStep, c_cell: &[u64], n_out: usize) -> Result<(), Fail> {
        let k = spec.k as f64;
        let bad = |index: usize, bits: u64| {
            Fail::term(
                InitCode::X0213,
                Detail::StepValue {
                    step,
                    spec: *spec,
                    index: u32::try_from(index).unwrap_or(u32::MAX),
                    bits,
                },
            )
        };
        if spec.dtype == DType::F64 {
            let words = c_cell.get(..n_out).ok_or(BUFFER_FAIL)?;
            for (j, &w) in words.iter().enumerate() {
                if f64::from_bits(w) != k {
                    return Err(bad(j, w));
                }
            }
        } else {
            let kf = k as f32;
            let words = c_cell.get(..n_out.div_ceil(2)).ok_or(BUFFER_FAIL)?;
            for (wi, &w) in words.iter().enumerate() {
                // Phần tử 2·wi ở 4 byte đầu theo thứ tự bộ nhớ, 2·wi + 1 ở 4 byte sau.
                let b = w.to_ne_bytes();
                let halves = [[b[0], b[1], b[2], b[3]], [b[4], b[5], b[6], b[7]]];
                for (h, half) in halves.into_iter().enumerate() {
                    let j = wi.saturating_mul(2).saturating_add(h);
                    if j >= n_out {
                        break;
                    }
                    let x = f32::from_ne_bytes(half);
                    if x != kf {
                        return Err(bad(j, u64::from(x.to_bits())));
                    }
                }
            }
        }
        Ok(())
    }

    // ---- Điều 5(b) ----

    fn check_delta(v0: VmPair, v1: VmPair) -> Result<(i64, i64), Fail> {
        let dsize = delta_kb(v0.vmsize_kb, v1.vmsize_kb);
        let ddata = delta_kb(v0.vmdata_kb, v1.vmdata_kb);
        // VmLck của V1 xét trước Δ (mlockall giữa chuỗi bị từ chối kể cả khi Δ sạch);
        // VmLck của V0 không cần xét lại — lần đọc điều 2(b) đã đòi nó bằng 0 và V0 chỉ đọc sau
        // đó trên cùng một chuỗi không cấp phát nào khác xen vào ngoài chuỗi ấm.
        match classify_post_warmup(v1.vmlck_kb, dsize, ddata) {
            None => Ok((dsize.unwrap_or(0), ddata.unwrap_or(0))),
            Some(code) => Err(Fail::term(
                code,
                if code == InitCode::N0038 && v1.vmlck_kb != 0 {
                    Detail::VmLck { kb: v1.vmlck_kb }
                } else {
                    Detail::Delta {
                        before: v0,
                        after: v1,
                        dsize,
                        ddata,
                    }
                },
            )),
        }
    }

    // ---- Trình tự ----

    pub(super) fn run(buf: &mut WarmupBuffer) -> Result<InitReport, Fail> {
        // Điều 1. single_threaded: config có SINGLE_THREADED (trạng thái (a)) hay không.
        let single_threaded = check_openblas_config()?;
        // Điều 1: kiểm runtime số luồng OpenBLAS thật — cổng
        // một luồng không còn chỉ là giả định build-time từ chuỗi config và cờ biên dịch.
        // Chỉ thi hành ở trạng thái (a) một luồng; trạng thái (b) đa luồng được phép thì qua.
        if single_threaded {
            check_openblas_threads()?;
        }
        // Điều 2(a).
        let overcommit = read_overcommit()?;
        // Điều 2(b): VmLck = 0 chỉ kiểm được một phần mlockall (MCL_FUTURE không lộ qua /proc;
        // Suy luận). "Chưa thành phần nào gọi libopenblas" không kiểm trực tiếp được; Δ = 0 ở
        // điều 5(b) bắt ca này sau chuỗi.
        // Threads: chỉ ép Threads = 1 khi đang ở bản một luồng — trạng thái (a), hoặc mọi
        // trường hợp khi ALLOW_OPENBLAS_MULTITHREADED = false (mặc định hiện tại; giữ nguyên
        // hành vi cũ, Threads = 1 làm proxy cho "bên gọi là luồng duy nhất, tức luồng chính").
        // Khi đang ở trạng thái (b) đa luồng được phép thì không ép số luồng của TIẾN TRÌNH
        // nữa. Điều kiện thật còn lại — init chạy trên đúng luồng chính, trước mọi luồng khác —
        // khi ấy là tiền điều kiện của bên gọi, cổng này không tự kiểm chứng được
        // (không kiểm gettid == tgid ở đây).
        let st = read_status(false)?;
        if (single_threaded || !ALLOW_OPENBLAS_MULTITHREADED) && st.threads != 1 {
            return Err(Fail::retry(
                InitCode::N0038,
                Detail::Threads {
                    threads: st.threads,
                },
            ));
        }
        if st.vmlck_kb != 0 {
            return Err(Fail::retry(
                InitCode::N0038,
                Detail::VmLck { kb: st.vmlck_kb },
            ));
        }
        // Trạng thái hẹn giờ: báo sớm, trước ánh xạ thử; điều 4 kiểm lại ngay trước alarm.
        check_timer_state()?;
        // Điều 3(a), 3(b): ngay trước điều 4, một lần.
        let as_cur = soft_limit(RLIMIT_AS)?;
        let data_cur = soft_limit(RLIMIT_DATA)?;
        let headroom_as = check_headroom(RlimitKind::As, as_cur, st.vmsize_kb)?;
        let headroom_data = check_headroom(RlimitKind::Data, data_cur, st.vmdata_kb)?;
        // Điều 3(c).
        probe_mapping(as_cur, data_cur, &st)?;
        // Điều 4.
        let guard = AlarmGuard::arm(TIMER)?;
        let v0 = match read_status(false) {
            Ok(s) => s.vm(),
            Err(f) => return Err(undo(guard, f)),
        };
        let chain = run_chain(buf);
        let disarm = guard.disarm();
        // Báo lỗi đầu tiên: lỗi chuỗi trước lỗi gỡ guard (cả hai đều FailedTerminal).
        chain?;
        disarm.map_err(|errno| Fail::term(InitCode::X0214, Detail::TimerRestore { errno }))?;
        // Điều 5(b). Từ đây OpenBLAS đã được gọi: mọi lỗi là FailedTerminal.
        // Snapshot V1 giữ VmLck (bản cũ bỏ qua `.vm()` rồi mới tới check_delta) và
        // check_delta xét VmLck trước Δ qua classify_post_warmup.
        let v1 = read_status(true)?.vm();
        let (delta_vmsize_kb, delta_vmdata_kb) = check_delta(v0, v1)?;
        Ok(InitReport {
            overcommit,
            as_cur,
            data_cur,
            checked: st.vm(),
            headroom_as,
            headroom_data,
            v0,
            v1,
            delta_vmsize_kb,
            delta_vmdata_kb,
        })
    }

    // ---- Pha 2 ----

    /// Ô 512 × 512 f32 của pha 2, tính bằng từ u64 (hai phần tử một từ, căn 8 byte).
    const PAR_CELL_WORDS: usize = 512 * 512 / 2;
    /// Số ô: A, B (hai luồng cùng đọc), out của luồng chính, out của worker. Tổng 4 MiB.
    const PAR_CELLS: usize = 4;

    /// Bước `spec` của pha 2 vừa trong một ô (f32, M, N, K >= 1), kiểm lúc biên dịch như
    /// `layout_fits`: phòng ghi tràn ô và chồng ô.
    const fn par_fits(spec: WarmupStep) -> bool {
        let (sa, sb, so) = spec.strides();
        let cell = (PAR_CELL_WORDS * 8) as i64;
        let elem = spec.dtype.size_bytes() as i64;
        matches!(spec.dtype, DType::F32)
            && spec.m >= 1
            && spec.n >= 1
            && spec.k >= 1
            && span_elems(spec.m, spec.k, sa) * elem <= cell
            && span_elems(spec.k, spec.n, sb) * elem <= cell
            && span_elems(spec.m, spec.n, so) * elem <= cell
    }
    const _: () = assert!(par_fits(PARALLEL_WARM_STEP) && par_fits(PARALLEL_ROUND_STEP));

    /// Descriptor a, b, out của bước `spec` trên ba ô; bên gọi lấy con trỏ từ ô ngay trước lời gọi.
    fn par_desc(
        spec: &WarmupStep,
        a: *mut u64,
        b: *mut u64,
        out: *mut u64,
    ) -> (MllTensor, MllTensor, MllTensor) {
        let (sa, sb, so) = spec.strides();
        (
            tensor(a, spec.dtype, spec.m, spec.k, sa),
            tensor(b, spec.dtype, spec.k, spec.n, sb),
            tensor(out, spec.dtype, spec.m, spec.n, so),
        )
    }

    /// Điều 5(a) cho pha 2: `status` khác MLL_OK thì X-0213 (`StepStatus`).
    fn par_status(step: u8, spec: &WarmupStep, status: MllStatus) -> Result<(), InitError> {
        if status == MLL_OK {
            Ok(())
        } else {
            Err(InitError {
                code: InitCode::X0213,
                detail: Detail::StepStatus {
                    step,
                    spec: *spec,
                    status,
                },
            })
        }
    }

    /// Headroom của pha 2 dưới RLIMIT_AS (VmSize) và RLIMIT_DATA (VmData). Lỗi đọc (getrlimit,
    /// `/proc`) coi như không đủ: lúc này pha 2 chưa có tác dụng phụ nào, chỉ ở lại tuần tự.
    fn parallel_headroom_ok() -> bool {
        let (Ok(as_cur), Ok(data_cur), Ok(st)) = (
            soft_limit(RLIMIT_AS),
            soft_limit(RLIMIT_DATA),
            read_status(false),
        ) else {
            return false;
        };
        parallel_headroom_meets(headroom_kb(as_cur, st.vmsize_kb))
            && parallel_headroom_meets(headroom_kb(data_cur, st.vmdata_kb))
    }

    /// Bước 4–6 của [`super::init_parallel`]: dưới chốt OpenBLAS của dispatch (không lời gọi OpenBLAS
    /// nào khác của dispatch chen vào vòng ấm), headroom, rồi bộ hẹn giờ của init bọc phần còn lại.
    pub(super) fn parallel_phase() -> Result<ParallelOutcome, InitError> {
        let _gate = crate::dispatch::lock_openblas_gate();
        if !parallel_headroom_ok() {
            return Ok(ParallelOutcome::Sequential(SequentialReason::NoHeadroom));
        }
        // Cùng cơ chế với điều 4: kiểm getitimer và mask, lưu sigaction, SIG_DFL, alarm(TIMER_SECS).
        // Không đạt thì chưa tạo gì, chưa ánh xạ gì.
        let guard = match AlarmGuard::arm(TIMER) {
            Ok(guard) => guard,
            // Hoàn tác trong `arm` hỏng (sigaction cũ của SIGALRM không khôi phục được): X-0214
            // TimerRestore như init, không giấu thành Sequential.
            Err(f) if f.terminal => return Err(f.err),
            Err(_) => {
                return Ok(ParallelOutcome::Sequential(
                    SequentialReason::TimerUnavailable,
                ));
            }
        };
        let result = parallel_timed();
        let disarm = guard.disarm();
        // Báo lỗi đầu tiên: lỗi của pha 2 trước lỗi gỡ bộ hẹn giờ, như init.
        let outcome = result?;
        disarm.map_err(|errno| InitError {
            code: InitCode::X0214,
            detail: Detail::TimerRestore { errno },
        })?;
        Ok(outcome)
    }

    /// Phần trong bộ hẹn giờ: cấp ô, tạo worker, ấm nhỏ của worker, các vòng ấm đồng thời. Mọi lần chờ
    /// worker ở đây đều sau một `post` thành công và trong bộ hẹn giờ.
    fn parallel_timed() -> Result<ParallelOutcome, InitError> {
        // Bước 4: cấp trước mọi ô ấm của cả hai luồng, trước mọi lần đọc Δ.
        let mut cells = vec![0u64; PAR_CELLS * PAR_CELL_WORDS].into_boxed_slice();
        let (a_cell, rest) = cells
            .split_at_mut_checked(PAR_CELL_WORDS)
            .ok_or(BUFFER_FAIL.err)?;
        let (b_cell, rest) = rest
            .split_at_mut_checked(PAR_CELL_WORDS)
            .ok_or(BUFFER_FAIL.err)?;
        let (main_cell, worker_cell) = rest
            .split_at_mut_checked(PAR_CELL_WORDS)
            .ok_or(BUFFER_FAIL.err)?;
        if worker_cell.len() != PAR_CELL_WORDS {
            return Err(BUFFER_FAIL.err);
        }
        a_cell.fill(one_word(DType::F32));
        b_cell.fill(one_word(DType::F32));
        if !super::worker::spawn() {
            return Ok(ParallelOutcome::Sequential(
                SequentialReason::WorkerUnavailable,
            ));
        }

        // Bước 5: worker ấm nhỏ trong khi luồng này chờ. Luồng này không giữ vùng đệm OpenBLAS nào lúc
        // đó, nên worker dùng lại vùng đã có trong bảng đệm chung của tiến trình, không ánh xạ thêm.
        let warm = PARALLEL_WARM_STEP;
        let warm_out = usize::try_from(warm.m * warm.n).map_err(|_| BUFFER_FAIL.err)?;
        worker_cell
            .get_mut(..warm_out.div_ceil(2))
            .ok_or(BUFFER_FAIL.err)?
            .fill(nan_word(DType::F32));
        let (a, b, out) = par_desc(
            &warm,
            a_cell.as_mut_ptr(),
            b_cell.as_mut_ptr(),
            worker_cell.as_mut_ptr(),
        );
        let job = super::worker::Job {
            out,
            a,
            b,
            rows: None,
            reps: 1,
        };
        if !super::worker::post(job) {
            return Ok(ParallelOutcome::Sequential(
                SequentialReason::WorkerUnavailable,
            ));
        }
        let Some(status) = super::worker::wait_result() else {
            // Worker thoát khi luồng này đang rảnh: không có lời gọi đồng thời nào, không vùng mới.
            return Ok(ParallelOutcome::Sequential(
                SequentialReason::WorkerUnavailable,
            ));
        };
        par_status(PARALLEL_STEP_WORKER_WARM, &warm, status)?;
        check_out(PARALLEL_STEP_WORKER_WARM, &warm, worker_cell, warm_out).map_err(|f| f.err)?;

        // Bước 6: vòng ấm đồng thời.
        let round = PARALLEL_ROUND_STEP;
        let n_out = usize::try_from(round.m * round.n).map_err(|_| BUFFER_FAIL.err)?;
        let nan = nan_word(DType::F32);
        for _ in 0..PARALLEL_MAX_ROUNDS {
            main_cell.fill(nan);
            worker_cell.fill(nan);
            let before = read_status(true).map_err(|f| f.err)?.vm();
            let a_ptr = a_cell.as_mut_ptr();
            let b_ptr = b_cell.as_mut_ptr();
            let (a, b, main_out) = par_desc(&round, a_ptr, b_ptr, main_cell.as_mut_ptr());
            let (_, _, worker_out) = par_desc(&round, a_ptr, b_ptr, worker_cell.as_mut_ptr());
            // Barrier(2): đưa việc, chờ worker lấy việc, rồi hai bên cùng gọi.
            let job = super::worker::Job {
                out: worker_out,
                a,
                b,
                rows: None,
                reps: 2,
            };
            if !super::worker::post(job) || !super::worker::wait_started() {
                // Vòng này chưa có lời gọi đồng thời nào, các vòng trước Δ = 0: không vùng mới.
                return Ok(ParallelOutcome::Sequential(
                    SequentialReason::WorkerUnavailable,
                ));
            }
            let mut main_status = MLL_OK;
            for _ in 0..2 {
                // SAFETY: (1) a, b, main_out là biến cục bộ, hợp lệ suốt lời gọi. (2) data trỏ vào các
                // ô của `cells` (cấp ở trên, sống tới hết hàm); khoảng byte mà shape và stride mô tả
                // vừa trong ô 1 MiB của nó (assert par_fits), căn 8 byte; ô out của luồng này rời ô A,
                // B và ô out của worker; worker chỉ đọc A, B và ghi ô của nó; không tham chiếu Rust nào
                // tới các ô được dùng trong lúc gọi. (3) ws NULL, 0 hợp lệ với f32. (4) Kernel không
                // giữ con trỏ sau khi trả về.
                main_status = unsafe {
                    crate::kernels::mll_matmul(&main_out, &a, &b, core::ptr::null_mut(), 0)
                };
                if main_status != MLL_OK {
                    break;
                }
            }
            // Luôn chờ worker trước khi đọc ô của nó hay trả về: ô còn được worker dùng.
            let Some(worker_status) = super::worker::wait_result() else {
                return Err(InitError {
                    code: InitCode::X0213,
                    detail: Detail::StepStatus {
                        step: PARALLEL_STEP_ROUND_WORKER,
                        spec: round,
                        status: MLL_E_INTERNAL,
                    },
                });
            };
            par_status(PARALLEL_STEP_ROUND_MAIN, &round, main_status)?;
            par_status(PARALLEL_STEP_ROUND_WORKER, &round, worker_status)?;
            check_out(PARALLEL_STEP_ROUND_MAIN, &round, main_cell, n_out).map_err(|f| f.err)?;
            check_out(PARALLEL_STEP_ROUND_WORKER, &round, worker_cell, n_out).map_err(|f| f.err)?;
            let after = read_status(true).map_err(|f| f.err)?.vm();
            // VmLck của lần đọc sau xét trước Δ, như điều 5(b) của init.
            if after.vmlck_kb != 0 {
                return Err(InitError {
                    code: InitCode::N0038,
                    detail: Detail::VmLck { kb: after.vmlck_kb },
                });
            }
            let dsize = delta_kb(before.vmsize_kb, after.vmsize_kb);
            let ddata = delta_kb(before.vmdata_kb, after.vmdata_kb);
            if dsize == Some(0) && ddata == Some(0) {
                continue;
            }
            return match classify_delta(dsize, ddata) {
                None => Ok(ParallelOutcome::Enabled),
                Some(code) => Err(InitError {
                    code,
                    detail: Detail::Delta {
                        before,
                        after,
                        dsize,
                        ddata,
                    },
                }),
            };
        }
        Ok(ParallelOutcome::Sequential(SequentialReason::NoOverlap))
    }
}

// Test đơn vị nội bộ: guard Running qua `init_with` trên `AtomicU32` cục bộ, mã hoá
// trạng thái với R-0116. Không chạm `STATE`. File phải có mặt
// trước khi chạy `cargo test`.
#[cfg(test)]
#[path = "blas_init_tests.rs"]
mod unit_tests;

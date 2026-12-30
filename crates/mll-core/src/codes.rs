//! Bảng mã lỗi duy nhất của core.
//!
//! Nghĩa của từng mã nằm trong bảng dưới; ánh xạ
//! tiền tố sang trách nhiệm theo `Prefix`. File này sở hữu:
//! kiểu `Code`, hằng mã đã cấp trong `codes::`, bảng `REGISTERED`, và
//! `lookup`. `diag` chỉ re-export để giữ đường dẫn cũ
//! (`mll_core::diag::codes::...`, `mll_core::diag::REGISTERED`).
//!
//! Các mã đã cấp đều có hàng ở đây. U-0201..U-0205 là mã type checker
//! đã dùng trước khi có bảng này; nay đã đăng ký
//! — giữ nguyên nghĩa đã phát từ typeck, không tự mở rộng. U-0206 là mã của
//! bộ phân giải khai báo cấu hình (`schema`). Lỗi cú pháp là U-0102, trừ lồng
//! quá sâu là U-0101.
//! U-0305 đã bỏ
//! và không cấp lại. U-0304 có hai thời điểm (thiếu cận là
//! compile, append vượt là runtime); bảng một-mã-một-phase ghi Runtime vì
//! điểm phát hiện sau cùng nằm ở lần dùng dữ liệu, còn điểm compile do
//! kiểm vùng/planner phát hiện vẫn dùng cùng mã khi có hiện thực.

use crate::diag::{Phase, Prefix};
use std::fmt;

/// Mã lỗi: tiền tố và số 4 chữ số.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Code {
    prefix: Prefix,
    number: u16,
}

impl Code {
    /// Giá trị số lớn nhất (4 chữ số).
    pub const MAX_NUMBER: u16 = 9999;

    /// Số phải nằm trong 0..=9999 (4 chữ số); ngoài khoảng trả None.
    pub fn new(prefix: Prefix, number: u16) -> Option<Code> {
        if number > Self::MAX_NUMBER {
            None
        } else {
            Some(Code { prefix, number })
        }
    }

    pub fn prefix(self) -> Prefix {
        self.prefix
    }

    pub const fn number(self) -> u16 {
        self.number
    }
}

impl fmt::Display for Code {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}-{:04}", self.prefix.as_str(), self.number)
    }
}

/// Mã hằng cho bảng đăng ký; số > 9999 làm hỏng biên dịch (đánh giá const).
const fn reg(prefix: Prefix, number: u16) -> Code {
    assert!(number <= Code::MAX_NUMBER);
    Code { prefix, number }
}

/// Các mã đã đăng ký, đặt tên theo dạng hiển thị.
pub mod consts {
    use super::{Code, reg};
    use crate::diag::Prefix;

    // Parser / cú pháp: họ U-01xx.
    pub const U_0101: Code = reg(Prefix::U, 101);
    pub const U_0102: Code = reg(Prefix::U, 102);

    // Type checker: họ U-02xx. Đây là lần đăng ký chính thức đầu của
    // các số trước đây typeck.rs tự khai tạm; nghĩa theo TypeErrorKind.
    pub const U_0201: Code = reg(Prefix::U, 201);
    pub const U_0202: Code = reg(Prefix::U, 202);
    pub const U_0203: Code = reg(Prefix::U, 203);
    pub const U_0204: Code = reg(Prefix::U, 204);
    pub const U_0205: Code = reg(Prefix::U, 205);
    // Bộ phân giải khai báo cấu hình (`schema::resolve`).
    pub const U_0206: Code = reg(Prefix::U, 206);

    // Kiểm vùng: họ U-03xx. U-0305 đã bỏ, không cấp lại.
    pub const U_0301: Code = reg(Prefix::U, 301);
    pub const U_0302: Code = reg(Prefix::U, 302);
    pub const U_0303: Code = reg(Prefix::U, 303);
    pub const U_0304: Code = reg(Prefix::U, 304);
    pub const U_0306: Code = reg(Prefix::U, 306);

    // Dữ liệu: họ D-04xx.
    pub const D_0401: Code = reg(Prefix::D, 401);
    pub const D_0402: Code = reg(Prefix::D, 402);
    pub const D_0403: Code = reg(Prefix::D, 403);
    pub const D_0404: Code = reg(Prefix::D, 404);
    // Định dạng file dữ liệu. D-0405 cho tok
    // (data.rs), D-0406 cho checkpoint (checkpoint.rs); tiếp nối D-04xx.
    pub const D_0405: Code = reg(Prefix::D, 405);
    pub const D_0406: Code = reg(Prefix::D, 406);
    pub const D_0407: Code = reg(Prefix::D, 407);

    // Phần cứng: họ H-06xx.
    pub const H_0601: Code = reg(Prefix::H, 601);
    pub const H_0602: Code = reg(Prefix::H, 602);
    pub const H_0603: Code = reg(Prefix::H, 603);
    pub const H_0610: Code = reg(Prefix::H, 610);

    // Tài nguyên: họ R-01xx.
    pub const R_0110: Code = reg(Prefix::R, 110);
    pub const R_0111: Code = reg(Prefix::R, 111);
    pub const R_0112: Code = reg(Prefix::R, 112);
    pub const R_0113: Code = reg(Prefix::R, 113);
    pub const R_0114: Code = reg(Prefix::R, 114);
    pub const R_0115: Code = reg(Prefix::R, 115);
    pub const R_0116: Code = reg(Prefix::R, 116);
    pub const R_0120: Code = reg(Prefix::R, 120);
    pub const R_0121: Code = reg(Prefix::R, 121);
    pub const R_0122: Code = reg(Prefix::R, 122);
    pub const R_0130: Code = reg(Prefix::R, 130);

    // Chưa hỗ trợ: họ N-00xx.
    pub const N_0032: Code = reg(Prefix::N, 32);
    pub const N_0033: Code = reg(Prefix::N, 33);
    pub const N_0034: Code = reg(Prefix::N, 34);
    pub const N_0035: Code = reg(Prefix::N, 35);
    pub const N_0036: Code = reg(Prefix::N, 36);
    pub const N_0037: Code = reg(Prefix::N, 37);
    pub const N_0038: Code = reg(Prefix::N, 38);
    pub const N_0039: Code = reg(Prefix::N, 39);
    pub const N_0040: Code = reg(Prefix::N, 40);
    // Cấp cho E_UNSUPPORTED ở tầng backend và lỗi
    // autodiff chưa-hỗ-trợ (trước đây lần lượt None / ICE-0501).
    pub const N_0041: Code = reg(Prefix::N, 41);
    pub const N_0042: Code = reg(Prefix::N, 42);
    // Chương trình đúng ngôn ngữ nhưng `mll run` chưa hạ được.
    pub const N_0043: Code = reg(Prefix::N, 43);
    pub const N_0044: Code = reg(Prefix::N, 44);

    // Nội bộ / hợp đồng: họ X-xxxx.
    pub const X_0007: Code = reg(Prefix::X, 7);
    pub const X_0210: Code = reg(Prefix::X, 210);
    pub const X_0211: Code = reg(Prefix::X, 211);
    pub const X_0212: Code = reg(Prefix::X, 212);
    pub const X_0213: Code = reg(Prefix::X, 213);
    pub const X_0214: Code = reg(Prefix::X, 214);
    pub const X_0215: Code = reg(Prefix::X, 215);
    pub const X_0220: Code = reg(Prefix::X, 220);
    pub const X_0230: Code = reg(Prefix::X, 230);
    pub const X_0231: Code = reg(Prefix::X, 231);
    pub const X_0240: Code = reg(Prefix::X, 240);
    // Cho MLL_E_INVARIANT / MLL_E_INTERNAL của kernel.
    pub const X_0241: Code = reg(Prefix::X, 241);
    pub const X_0242: Code = reg(Prefix::X, 242);

    // Bất biến nội bộ của compiler: họ ICE-05xx.
    pub const ICE_0501: Code = reg(Prefix::Ice, 501);
    // Lỗi nội bộ của driver không có mã riêng (`DriverFailure::unregistered`).
    pub const ICE_0502: Code = reg(Prefix::Ice, 502);
    pub const ICE_0510: Code = reg(Prefix::Ice, 510);
    pub const ICE_0511: Code = reg(Prefix::Ice, 511);
    pub const ICE_0512: Code = reg(Prefix::Ice, 512);
    pub const ICE_0513: Code = reg(Prefix::Ice, 513);
    pub const ICE_0514: Code = reg(Prefix::Ice, 514);
}

/// Một mã đã đăng ký: mã, thời điểm phát hiện, nghĩa (tóm tắt).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Registered {
    pub code: Code,
    pub phase: Phase,
    pub meaning: &'static str,
}

const fn r(code: Code, phase: Phase, meaning: &'static str) -> Registered {
    Registered {
        code,
        phase,
        meaning,
    }
}

/// Bảng mã đã đăng ký, theo thứ tự tiền tố rồi số; mỗi mã đúng một hàng.
pub const REGISTERED: &[Registered] = &[
    r(
        consts::U_0101,
        Phase::Compile,
        "nesting too deep: parser depth limit (MAX_DEPTH) or expression height limit (MAX_EXPR_HEIGHT) exceeded",
    ),
    r(
        consts::U_0102,
        Phase::Compile,
        "syntax error: the source cannot be split into tokens or does not follow the grammar",
    ),
    r(
        consts::U_0201,
        Phase::Compile,
        "type mismatch: dtype, scalar literal dtype, or unsupported dtype combination",
    ),
    r(
        consts::U_0202,
        Phase::Compile,
        "unsupported op/dtype combination (no implicit promotion)",
    ),
    r(
        consts::U_0203,
        Phase::Compile,
        "shape mismatch or incompatible broadcast",
    ),
    r(
        consts::U_0204,
        Phase::Compile,
        "scalar constant out of range for its target compute type",
    ),
    r(
        consts::U_0205,
        Phase::Compile,
        "unknown name, wrong arity, or expression form not covered by the type checker",
    ),
    r(
        consts::U_0206,
        Phase::Compile,
        "invalid memory, enum or optimizer declaration or configuration block, an invalid `save_checkpoint` option, or a name or field declared more than once",
    ),
    r(
        consts::U_0301,
        Phase::Compile,
        "value from a shorter-lived region stored without keep",
    ),
    r(
        consts::U_0302,
        Phase::Compile,
        "region access not permitted in this phase",
    ),
    r(
        consts::U_0303,
        Phase::Compile,
        "memory-holding block without can_fail: true",
    ),
    r(
        consts::U_0304,
        Phase::Runtime,
        "missing declared bound or append beyond declared capacity",
    ),
    r(
        consts::U_0306,
        Phase::Runtime,
        "same-version ranks have different memory plans",
    ),
    r(
        consts::D_0401,
        Phase::Runtime,
        "runtime data outside its declared bounds: a prompt or tok file that is missing, too short or longer than declared (never truncated), data dimensions that disagree with the declaration, an index, token or scalar out of range, or an invalid KV page table",
    ),
    r(
        consts::D_0402,
        Phase::Runtime,
        "quantization saturation ratio exceeds declared threshold",
    ),
    r(
        consts::D_0403,
        Phase::Runtime,
        "checkpoint or quantized weights outside declared tolerance",
    ),
    r(
        consts::D_0404,
        Phase::Runtime,
        "invalid MLL_KERNEL_PATH or MLL_THREADS at startup",
    ),
    r(
        consts::D_0405,
        Phase::Runtime,
        "malformed tok data file (bad magic, unsupported version, nonzero reserved, truncated header or payload) or tok I/O failure",
    ),
    r(
        consts::D_0406,
        Phase::Runtime,
        "malformed checkpoint file or invalid checkpoint tensor (bad magic or version, invalid name or dtype code, ndim over 8, negative or overflowing shape, byte-size mismatch, truncated tensor or trailing bytes, missing or mismatched tensor) or checkpoint I/O failure",
    ),
    r(
        consts::D_0407,
        Phase::Runtime,
        "program file cannot be read, or the report cannot be written",
    ),
    r(
        consts::H_0601,
        Phase::Runtime,
        "collective timed out or a rank was lost",
    ),
    r(
        consts::H_0602,
        Phase::Runtime,
        "weight checksum mismatch across ranks",
    ),
    r(
        consts::H_0603,
        Phase::Runtime,
        "hardware error during update phase",
    ),
    r(
        consts::H_0610,
        Phase::Runtime,
        "process killed by an external signal (not confirmed OOM)",
    ),
    r(
        consts::R_0110,
        Phase::Compile,
        "memory plan exceeds declared budget",
    ),
    r(
        consts::R_0111,
        Phase::Runtime,
        "not enough free device memory at session start; pool syscall resource exhaustion; EMFILE/ENFILE/ENOMEM reading memory stats",
    ),
    r(
        consts::R_0112,
        Phase::Runtime,
        "enough total memory but no contiguous block large enough (fragmentation)",
    ),
    r(
        consts::R_0113,
        Phase::Runtime,
        "RLIMIT_AS or RLIMIT_DATA headroom too small for the OpenBLAS buffer",
    ),
    r(
        consts::R_0114,
        Phase::Runtime,
        "probe mapping for the OpenBLAS buffer failed with ENOMEM",
    ),
    r(
        consts::R_0115,
        Phase::Runtime,
        "backend init timed out: child killed by SIGALRM (cause unconfirmed)",
    ),
    r(
        consts::R_0116,
        Phase::Runtime,
        "out of process resources opening or reading /proc during init (EMFILE, ENFILE, ENOMEM)",
    ),
    r(
        consts::R_0120,
        Phase::Runtime,
        "cannot reserve a page for a new sequence",
    ),
    r(
        consts::R_0121,
        Phase::Runtime,
        "sequence cannot obtain a page on demand mid-sequence",
    ),
    r(
        consts::R_0122,
        Phase::Runtime,
        "request slots exhausted (max_sequences)",
    ),
    r(
        consts::R_0130,
        Phase::Runtime,
        "kernel OOM-killer killed the process (confirmed via cgroup)",
    ),
    r(
        consts::N_0032,
        Phase::Compile,
        "memory feature not implemented (e.g. prefix sharing between sequences)",
    ),
    r(
        consts::N_0033,
        Phase::Runtime,
        "backend cannot read through the page table and declares no gather method",
    ),
    r(
        consts::N_0034,
        Phase::Runtime,
        "OpenBLAS matmul path not supported on this target (not linux x86_64 gnu)",
    ),
    r(
        consts::N_0035,
        Phase::Runtime,
        "OpenBLAS build differs from the measured configuration (openblas_get_config)",
    ),
    r(
        consts::N_0036,
        Phase::Runtime,
        "vm.overcommit_memory outside the measured range (not 0/1, empty, garbage, missing)",
    ),
    r(
        consts::N_0037,
        Phase::Runtime,
        "process environment cannot be checked for OpenBLAS init (/proc unreadable, truncated, parse error; probe mapping EPERM/EACCES)",
    ),
    r(
        consts::N_0038,
        Phase::Runtime,
        "process state violates OpenBLAS init preconditions (Threads != 1, VmLck != 0, ITIMER_REAL running, SIGALRM blocked, alarm != 0, delta = 0)",
    ),
    r(
        consts::N_0039,
        Phase::Runtime,
        "MLL_KERNEL_PATH=fast but CPU or OS lacks AVX2, FMA, F16C, or YMM state",
    ),
    r(
        consts::N_0040,
        Phase::Runtime,
        "free memory cannot be determined at session start (unreadable /proc/meminfo or cgroup, missing MemAvailable, parse error or overflow)",
    ),
    r(
        consts::N_0041,
        Phase::Runtime,
        "mll kernel returned MLL_E_UNSUPPORTED (9): valid (op,dtype) combination this backend does not implement",
    ),
    r(
        consts::N_0042,
        Phase::Compile,
        "no backward for this loss: an op on the path to it has no backward kernel yet, or the loss is not computed by a differentiable op",
    ),
    r(
        consts::N_0043,
        Phase::Compile,
        "valid program form that `mll run` does not lower or plan yet",
    ),
    r(
        consts::N_0044,
        Phase::Runtime,
        "MLL_KERNEL_PATH=gpu but Vulkan compute is unavailable or failed (not built in, no GPU, or a Vulkan call failed)",
    ),
    r(
        consts::X_0007,
        Phase::Compile,
        "version mismatch between core, stdlib, and backend",
    ),
    r(
        consts::X_0210,
        Phase::Runtime,
        "op used more workspace than declared (measured at runtime)",
    ),
    r(
        consts::X_0211,
        Phase::Runtime,
        "canary region overwritten (kernel overrun, debug mode)",
    ),
    r(
        consts::X_0212,
        Phase::Runtime,
        "backend allocated outside its region, or kept a view after the region was returned",
    ),
    r(
        consts::X_0213,
        Phase::Runtime,
        "OpenBLAS warm-up self-check failed",
    ),
    r(
        consts::X_0214,
        Phase::Runtime,
        "Backend init internal error",
    ),
    r(
        consts::X_0215,
        Phase::Runtime,
        "pool syscall failed with EINVAL, EBADF, or EFAULT; bad pool parameters, corrupt descriptor, or ws overflow",
    ),
    r(
        consts::X_0220,
        Phase::Runtime,
        "backend stored or computed at a lower dtype than the contract",
    ),
    r(
        consts::X_0230,
        Phase::Runtime,
        "physical aliasing between descriptors violates; stops the whole session",
    ),
    r(
        consts::X_0231,
        Phase::Runtime,
        "MLL_E_ALIAS: output overlaps input bytes (runtime check, not ICE)",
    ),
    r(
        consts::X_0240,
        Phase::Runtime,
        "page table or page accounting is incorrect; stops the whole session",
    ),
    r(
        consts::X_0241,
        Phase::Runtime,
        "mll kernel returned MLL_E_INVARIANT (12): backend internal invariant failed, or caller violated the kernel contract; stops the whole session",
    ),
    r(
        consts::X_0242,
        Phase::Runtime,
        "mll kernel returned MLL_E_INTERNAL (10): reserved internal kernel error; stops the whole session",
    ),
    r(
        consts::ICE_0501,
        Phase::Compile,
        "verifier found two simultaneously live tensors sharing bytes",
    ),
    r(
        consts::ICE_0502,
        Phase::Compile,
        "internal driver error without a more specific code",
    ),
    r(
        consts::ICE_0510,
        Phase::Runtime,
        "mll kernel returned MLL_E_DTYPE (1) on a compiler-generated call",
    ),
    r(
        consts::ICE_0511,
        Phase::Runtime,
        "mll kernel returned MLL_E_SHAPE (2) on a compiler-generated call",
    ),
    r(
        consts::ICE_0512,
        Phase::Runtime,
        "mll kernel returned MLL_E_LAYOUT (3) on a compiler-generated call",
    ),
    r(
        consts::ICE_0513,
        Phase::Runtime,
        "mll kernel returned MLL_E_WORKSPACE (5) on a compiler-generated call",
    ),
    r(
        consts::ICE_0514,
        Phase::Runtime,
        "mll kernel returned MLL_E_ARG (8) on a compiler-generated call",
    ),
];

/// Hàng đăng ký của `code`, hoặc None nếu chưa đăng ký.
pub fn lookup(code: Code) -> Option<&'static Registered> {
    REGISTERED.iter().find(|entry| entry.code == code)
}

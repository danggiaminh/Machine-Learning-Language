//! Bộ nhớ byte của pool paged KV-cache trên memfd.
//!
//! Quy ước: alias vật lý là tiền điều kiện
//! của bên gọi (kernel chỉ so địa chỉ ảo); cấm mmap trong file C kernel; hai hàng mã
//! "(pool, memfd)": R-0111, X-0215; X-0230: runtime check của
//! pool so khoảng file-offset trước mỗi lời gọi kernel (X-0214 là mã riêng của init, pool không
//! dùng); cấp trang thật lúc bắt đầu session; pool không hưởng miễn trừ alias vật lý của cast. `mll_core::paged`
//! quản lý chỉ số trang; module này quản lý byte và bảng view.
//!
//! Mọi ánh xạ nằm trong file này, qua `extern "C"` tới glibc (linux x86_64 gnu); không crate
//! ngoài, không file C nào gọi mmap. Không hàm nào cấp phát heap: bảng view và bảng khoảng là
//! mảng cố định, lỗi là kiểu `Copy`.
//!
//! [`PoolMemory::create`], theo thứ tự:
//! 0. Kiểm `len`: khác 0, bội [`PAGE_BYTES`], ≤ [`MAX_POOL_BYTES`]. Chưa có syscall nào.
//! 1. `getrlimit(RLIMIT_FSIZE)`: `len` lớn hơn giới hạn mềm thì trả R-0111 (errno EFBIG), không
//!    gọi `ftruncate`: lời gọi đó gửi SIGXFSZ, mặc định giết tiến trình trước khi kịp in mã.
//! 2. `memfd_create(MEMFD_NAME, MFD_CLOEXEC)`.
//! 3. `ftruncate(fd, len)`.
//! 4. `fallocate(fd, 0, 0, len)`: cấp trang thật ngay; thiếu bộ nhớ lộ ra lúc bắt đầu session.
//! 5. `mmap(NULL, len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0)`: đúng một view. Không bao giờ
//!    dùng MAP_NORESERVE, MAP_FIXED hay MAP_PRIVATE.
//!
//! Hỏng ở bước 3–5 thì đóng fd: file đã unlink nên trang shmem được trả, không sót fd hay ánh xạ.
//! View thêm (double-mmap) chỉ tạo qua [`PoolMemory::map_view`]; mặc định không có.
//!
//! Trước MỖI lời gọi kernel paged, dispatcher gọi [`PoolMemory::check_call`]: đổi khoảng byte
//! `[lo, hi)` (như `mll_tensor_byte_range`) của từng descriptor và của ws sang khoảng file-offset
//! qua bảng view `{vaddr, len, memfd, file_off}`. Khoảng của out, inout hoặc ws giao khoảng của
//! toán hạng khác thì trả X-0230 và bên gọi không gọi kernel. Khoảng nằm ngoài mọi view (vùng
//! anonymous MAP_PRIVATE) được bỏ qua. Hai input được chồng nhau (đều chỉ đọc, như header paged).
//!
//! Mã ([`PoolError::code`] là ánh xạ duy nhất; errno → mã chỉ qua hàm thuần [`errno_code`]):
//! - R-0111, kèm hàm và errno: lỗi syscall của pool với errno khác EINVAL, EBADF, EFAULT (ENOMEM,
//!   EMFILE, ENFILE, ENOSPC, EAGAIN, errno lạ, kể cả ≤ 0), theo hàng "(pool, memfd)" thứ nhất;
//!   `len` vượt RLIMIT_FSIZE hoặc MAX_POOL_BYTES (errno EFBIG).
//! - X-0215 (X-0214 là lỗi nội bộ của init/dispatch
//!   "phạm vi hẹp"), theo hàng "(pool, memfd)" thứ hai:
//!   syscall của pool trả EINVAL, EBADF hoặc EFAULT (kèm hàm và errno; backend tự truyền tham số
//!   sai, không phải thiếu tài nguyên); tham số sai phát hiện trước syscall; descriptor hỏng (kèm
//!   mã kernel sẽ trả); ws tràn.
//! - X-0230: hai khoảng file-offset giao nhau, ít nhất một bên ghi; kể cả hai khoảng trong cùng
//!   một view (`same_view`, alias ảo mà kernel sẽ báo X-0231). Kể cả
//!   khoảng chạm một view mà không nằm trọn trong đúng một view.
//!
//! Phân tích hỏng (hỏng; phòng; khi không phục hồi được; chi phí; test):
//! - OOM muộn (kịch bản A): mmap không cấp trang, RAM cạn giữa chừng. Phòng: fallocate cấp
//!   đủ `len` lúc create; ENOMEM, ENOSPC → R-0111, không sót gì. Không phục hồi: OOM-killer (toàn
//!   cục hoặc cgroup) có thể giết tiến trình ngay trong fallocate, tức lúc bắt đầu session;
//!   supervisor báo R-0130 hoặc H-0610. Chi phí: `len` byte shmem một lần (tính vào
//!   Shmem và memcg), một fd; việc xóa 0 dồn tới lần chạm đầu. Test: st_blocks · 512 ≥ len trước
//!   khi chạm trang; ENOMEM ở mmap dưới RLIMIT_AS.
//! - Chết vì SIGXFSZ: kiểm RLIMIT_FSIZE trước ftruncate (bước 1). Không phục hồi: luồng khác hạ
//!   giới hạn giữa lúc kiểm và ftruncate (vi phạm tiền điều kiện một luồng). Chi phí: một syscall.
//!   Test: RLIMIT_FSIZE 1 MiB, create 2 MiB → R-0111 EFBIG, tiến trình còn sống.
//! - Sót fd, trang hoặc ánh xạ khi lỗi giữa chừng: pool được dựng ngay sau memfd_create với 0
//!   view, mọi lối ra lỗi đi qua Drop. Test: số fd và dòng memfd trong /proc/self/maps trước và
//!   sau.
//! - Lỗi munmap, close lúc gỡ pool bị nuốt im lặng (chỉ do lỗi ở nơi khác, ví dụ fd bị
//!   đóng ngoài module; close trả EINTR vẫn đã đóng fd trên Linux). Phòng: Drop, và nhánh gỡ ánh
//!   xạ của `push_view`, ghi đúng một dòng stderr gồm mã, hàm và errno (Display của
//!   [`PoolError`]). Dùng `writeln!` lên stderr và bỏ kết quả, không dùng `eprintln!`, vì
//!   `eprintln!` panic khi ghi stderr lỗi (EPIPE, EIO) và panic trong Drop lúc đang unwind là
//!   abort. Không phục hồi: ánh xạ hoặc fd còn sót tới hết tiến trình; không thử lại. Muốn nhận
//!   lỗi dạng giá trị thì gọi [`PoolMemory::release`]. Chi phí: không gì khi không lỗi; một lần
//!   ghi stderr khi lỗi; không cấp phát heap. Test: tiến trình con đóng fd của pool qua
//!   [`PoolMemory::memfd`] rồi drop: đúng một dòng stderr chứa "close: errno 9", thoát 0.
//! - Chồng byte qua hai địa chỉ ảo (alias vật lý): kernel ghi out làm đổi input, ra giá trị sai
//!   với MLL_OK. Phòng: check_call so khoảng file-offset → X-0230; kernel không chạy nên out không
//!   đổi. Chi phí O(n·V + n²), n ≤ 17, V ≤ 8, không cấp phát. Test: map_view hai lần cùng byte.
//! - Ghi tràn qua biên view: phần ngoài view có thể chưa map, thuộc view khác (offset file không
//!   liền) hay vùng khác. Phòng: khoảng chạm view mà không nằm trọn trong một view → X-0230. Test:
//!   descriptor vắt qua cuối view.
//! - Tràn số: span · elem, base + bytes, file_off + len, vaddr + len đều checked; đổi kiểu qua
//!   `try_from`; `len` ≤ i64::MAX (off_t). Tràn khi tính khoảng → X-0215 kèm MLL_E_SHAPE, như
//!   kernel. Test: stride 2^62, len 2^63, file_off gần u64::MAX.
//! - Số học suy giảm âm thầm: không có số thực; `len` không bội trang thì từ chối, không làm tròn
//!   ngầm; khoảng không đổi được thì từ chối, không bỏ qua.
//!
//! Giới hạn (không phát hiện): ánh xạ không tạo qua module này (kể cả mmap riêng trên
//! [`PoolMemory::memfd`]); `fork` không `exec` dùng chung view với tiến trình con;
//! descriptor hoặc bảng view đổi giữa check_call và kernel; con trỏ thô đã phát ra dùng
//! sau release hoặc drop (handle `View` hết hạn bị chặn bởi generation ở
//! [`PoolMemory::validate_view`] và [`PoolMemory::view_ptr`], nhưng con trỏ thô đã lấy ra thì
//! không truy vết được). Trang shmem vẫn có thể bị swap (không mlock).
//!
//! `View` move-only (bỏ `Copy`), `View::as_mut_ptr` là `unsafe fn`, pool mang
//! generation và [`PoolMemory::validate_view`]/[`PoolMemory::view_ptr`] chặn view hết hạn (X-0215).

use core::ffi::{CStr, c_void};
use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};

use mll_core::diag::{Code, Prefix};
use mll_core::dtype::DType;

use crate::ffi::{MLL_E_DTYPE, MLL_E_LAYOUT, MLL_E_SHAPE, MLL_MAX_DIMS, MllStatus, MllTensor};

// ---------------------------------------------------------------------------------------------
// Hằng
// ---------------------------------------------------------------------------------------------

// Mọi chuyển usize ↔ u64 trong file này không mất bit.
const _: () = assert!(usize::BITS == 64);

/// Cỡ trang cơ sở của linux x86_64 (cố định theo kiến trúc). `len` và `file_off` của view phải là
/// bội số này; nếu sai với máy thì `mmap` trả EINVAL và pool báo X-0215 ([`errno_code`]).
pub const PAGE_BYTES: u64 = 4096;
const PAGE_MASK: u64 = PAGE_BYTES - 1;
const _: () = assert!(PAGE_BYTES.is_power_of_two());

/// Cỡ file lớn nhất: bội lớn nhất của PAGE_BYTES không vượt i64::MAX (`off_t`).
pub const MAX_POOL_BYTES: u64 = (i64::MAX as u64) & !PAGE_MASK;

/// Số view tối đa của một pool (bảng cố định, không cấp phát). Mặc định chỉ dùng 1.
pub const MAX_VIEWS: usize = 8;

/// Số descriptor tối đa của một lời gọi mà [`PoolMemory::check_call`] nhận, chưa tính ws.
pub const MAX_OPERANDS: usize = 16;

/// Số ô của bảng khoảng: các descriptor rồi ws.
const MAX_SLOTS: usize = MAX_OPERANDS + 1;
const _: () = assert!(MAX_SLOTS <= u32::BITS as usize);
const _: () = assert!(MAX_SLOTS <= u8::MAX as usize);
const _: () = assert!(MAX_VIEWS <= u8::MAX as usize);

/// Số lần thử lại tối đa khi `ftruncate` hoặc `fallocate` trả EINTR (vòng có cận).
pub const MAX_EINTR: u32 = 16;

/// Tên memfd; /proc/self/maps hiện `/memfd:mll-kv-pool (deleted)`.
pub const MEMFD_NAME: &CStr = c"mll-kv-pool";

/// `RLIM_INFINITY` của glibc x86_64 (`rlim_t` 64 bit không dấu).
const RLIM_INFINITY: u64 = u64::MAX;

// errno của linux x86_64 (asm-generic/errno-base.h), kèm hai lỗi cỡ file kiểm trước syscall.
const EFBIG: i32 = 27;

// ---------------------------------------------------------------------------------------------
// Mã chẩn đoán
// ---------------------------------------------------------------------------------------------

/// Mã của pool. Cùng khuôn với `InitCode` (blas_init) và `PagedCode` (`mll_core::paged`). X-0215
/// đã cấp chính thức;
/// R-0111, X-0230 là mã đã có.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoolCode {
    /// Không giữ chỗ được bộ nhớ của pool lúc bắt đầu session.
    R0111,
    /// Lỗi nội bộ của pool: syscall trả EINVAL, EBADF hoặc EFAULT; tham số sai phát hiện
    /// trước syscall, descriptor hỏng, ws tràn. Không dùng X-0214: mã đó riêng cho init/dispatch.
    X0215,
    /// Alias vật lý giữa các toán hạng của một lời gọi kernel.
    X0230,
}

impl PoolCode {
    pub const fn prefix(self) -> Prefix {
        match self {
            PoolCode::R0111 => Prefix::R,
            PoolCode::X0215 | PoolCode::X0230 => Prefix::X,
        }
    }

    pub const fn number(self) -> u16 {
        match self {
            PoolCode::R0111 => 111,
            PoolCode::X0215 => 215,
            PoolCode::X0230 => 230,
        }
    }

    /// Dạng hiển thị, ví dụ "R-0111".
    pub const fn as_str(self) -> &'static str {
        match self {
            PoolCode::R0111 => "R-0111",
            PoolCode::X0215 => "X-0215",
            PoolCode::X0230 => "X-0230",
        }
    }

    /// Mã của `mll_core::diag` (số luôn ≤ 9999 nên luôn `Some`).
    pub fn to_code(self) -> Option<Code> {
        Code::new(self.prefix(), self.number())
    }
}

/// Hàm libc của pool có thể trả lỗi.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoolFn {
    Getrlimit,
    MemfdCreate,
    Ftruncate,
    Fallocate,
    Mmap,
    Munmap,
    Close,
}

impl PoolFn {
    /// Tên hàm C.
    pub const fn name(self) -> &'static str {
        match self {
            PoolFn::Getrlimit => "getrlimit",
            PoolFn::MemfdCreate => "memfd_create",
            PoolFn::Ftruncate => "ftruncate",
            PoolFn::Fallocate => "fallocate",
            PoolFn::Mmap => "mmap",
            PoolFn::Munmap => "munmap",
            PoolFn::Close => "close",
        }
    }
}

/// Hàm thuần errno → mã: kết quả chỉ phụ thuộc đối số, không đọc errno, rlimit hay trạng thái nào
/// của hệ thống; [`PoolError::code`] gọi hàm này cho mọi lỗi syscall. Hai hàng
/// "(pool, memfd)": EINVAL (22), EBADF (9), EFAULT (14) → X-0215:
/// backend tự truyền tham số sai cho syscall, không phải thiếu tài nguyên. Mọi errno khác (ENOMEM,
/// EMFILE, ENFILE, ENOSPC, EAGAIN, errno lạ, kể cả ≤ 0) → R-0111. Số errno của linux x86_64
/// (asm-generic/errno-base.h). Giữ hàm làm điểm ánh xạ duy nhất: đổi ánh xạ chỉ sửa ở đây.
pub const fn errno_code(errno: i32) -> PoolCode {
    match errno {
        // EINVAL | EBADF | EFAULT
        22 | 9 | 14 => PoolCode::X0215,
        _ => PoolCode::R0111,
    }
}

// ---------------------------------------------------------------------------------------------
// Kiểu
// ---------------------------------------------------------------------------------------------

/// Tham số sai, phát hiện trước syscall (X-0215).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConfigError {
    /// `len` = 0.
    ZeroLen,
    /// `len` không là bội PAGE_BYTES.
    UnalignedLen { len: u64 },
    /// `file_off` không là bội PAGE_BYTES.
    UnalignedOffset { file_off: u64 },
    /// `[file_off, file_off + len)` không nằm trong file, hoặc phép cộng tràn.
    ViewOutOfFile {
        file_off: u64,
        len: u64,
        file_len: u64,
    },
    /// Bảng view đã đủ MAX_VIEWS.
    ViewTableFull,
    /// Quá MAX_OPERANDS descriptor trong một lời gọi.
    TooManyOperands { got: usize },
    /// View hết hạn với pool này: `generation` bằng 0 hoặc lệch dấu hiện hành của pool (pool đã
    /// release/drop, hoặc view của pool khác).
    StaleView {
        view_generation: u64,
        pool_generation: u64,
    },
    /// Generation khớp nhưng không ô đang map nào khớp đủ trường số với view (view giả mạo hoặc
    /// bị sửa trường).
    ViewNotInPool { vaddr: usize, generation: u64 },
}

/// Vai trò của một toán hạng trong lời gọi kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    /// Chỉ đọc.
    In,
    /// Kernel ghi.
    Out,
    /// Kernel đọc và ghi (`inout`).
    InOut,
    /// Workspace; [`PoolMemory::check_call`] tự dựng từ `ws`. Truyền trong `ops` thì coi như ghi.
    Ws,
}

impl Role {
    /// Kernel có ghi vào toán hạng này không.
    pub const fn writes(self) -> bool {
        !matches!(self, Role::In)
    }
}

/// Một descriptor của lời gọi kernel kèm vai trò.
#[derive(Debug, Clone, Copy)]
pub struct Operand<'a> {
    pub role: Role,
    pub desc: &'a MllTensor,
}

/// Khoảng file-offset của một toán hạng nằm trong pool (số liệu kèm X-0230).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SpanInfo {
    /// Chỉ số trong `ops`; ws mang chỉ số `ops.len()`.
    pub index: u8,
    pub role: Role,
    /// Chỉ số view trong bảng.
    pub view: u8,
    /// Khoảng `[file_lo, file_hi)` trong file memfd.
    pub file_lo: u64,
    pub file_hi: u64,
}

/// Kết quả đạt của [`PoolMemory::check_call`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Checked {
    /// Bit i bật: toán hạng i nằm trọn trong một view và đã được so; bit `ops.len()` là ws.
    pub in_pool: u32,
}

/// Một mục của bảng view. Move-only (không `Copy`/`Clone`): nhân bản một `View` cho vài handle
/// cùng trỏ một ánh xạ, và sau [`PoolMemory::release`] hoặc drop mọi bản đều treo; handle được
/// chuyển quyền sở hữu thay vì nhân bản. Không mượn pool bằng lifetime: `generation` là dấu của
/// pool phát hành (0 ở view trống) và pool tăng dấu mỗi lần gỡ bảng, nên handle cũ bị
/// [`PoolMemory::validate_view`] từ chối. Các trường số vẫn đọc được sau release — chỉ là số,
/// không phải quyền dùng con trỏ.
#[derive(Debug, PartialEq, Eq)]
pub struct View {
    /// Địa chỉ ảo của byte đầu view (provenance đã expose; lấy con trỏ qua [`View::as_mut_ptr`]).
    pub vaddr: usize,
    /// Số byte, bội PAGE_BYTES.
    pub len: usize,
    /// Số định danh memfd của pool, dùng để so view (check_call). Không mở, đóng, mmap hay
    /// ftruncate qua số này; quan sát fd thì dùng [`PoolMemory::memfd`] (mượn, gắn đời pool).
    pub memfd: i32,
    /// Offset trong file của byte đầu view.
    pub file_off: u64,
    /// Dấu thế hệ của pool phát hành view; view thật luôn khác 0. Pool đổi dấu khi gỡ bảng
    /// (release/drop) nên [`PoolMemory::validate_view`] từ chối handle cũ bằng X-0215.
    pub generation: u64,
}

impl View {
    const EMPTY: View = View {
        vaddr: 0,
        len: 0,
        memfd: -1,
        file_off: 0,
        generation: 0,
    };

    /// Con trỏ thô tới byte đầu view. Lấy con trỏ luôn an toàn; mọi lần đọc ghi qua nó là `unsafe`
    /// ở bên gọi, với quy tắc dùng sau:
    /// 1. Chỉ dùng khi pool tạo ra view này còn sống và chưa `release`: sau release hoặc drop, vùng
    ///    đã bị gỡ ánh xạ, con trỏ treo (đọc ghi là hành vi không xác định, có thể SIGSEGV hoặc
    ///    chạm ánh xạ khác vừa lấy cùng địa chỉ).
    /// 2. Chỉ trong `[ptr, ptr + len)`.
    /// 3. Hai view có thể chung byte vật lý (double-mmap): không dựng `&`, `&mut` chồng nhau qua hai
    ///    view; không giữ `&mut [u8]` qua một view khi đọc ghi qua view khác.
    /// 4. Trước mỗi lời gọi kernel trên con trỏ suy ra từ view: gọi [`PoolMemory::check_call`] và
    ///    không gọi kernel khi lỗi (X-0230).
    ///
    /// # Safety
    /// Các quy tắc 1–4 phía trên là toàn bộ hợp đồng: hàm là `unsafe fn` vì con trỏ trả ra
    /// chỉ đúng nghĩa vụ khi pool tạo view còn sống — điều chữ ký `&self` không tự chứng được —
    /// và `View` không còn `Copy` để nhân bản handle lén. Khi còn giữ `&PoolMemory`, ưu tiên
    /// [`PoolMemory::view_ptr`] (kiểm generation rồi mới phát con trỏ, trả X-0215 khi hết hạn)
    /// thay vì gọi trực tiếp. Hàm panic — không phải UB — khi `generation == 0` (view trống,
    /// dấu không bao giờ do pool phát hành).
    pub unsafe fn as_mut_ptr(&self) -> *mut u8 {
        assert!(
            self.generation != 0,
            "View::as_mut_ptr called on an empty view (generation 0)"
        );
        core::ptr::with_exposed_provenance_mut(self.vaddr)
    }
}

/// Khoảng file-offset của một toán hạng, dùng nội bộ khi so.
#[derive(Clone, Copy)]
struct Span {
    info: SpanInfo,
    memfd: i32,
}

/// Lỗi của pool. `Copy`, không cấp phát.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolError {
    /// Một hàm libc trả lỗi; mã theo [`errno_code`].
    Sys { func: PoolFn, errno: i32 },
    /// R-0111, errno EFBIG: `len` > RLIMIT_FSIZE mềm. `ftruncate` không được gọi.
    FileSizeLimit { len: u64, rlim_cur: u64 },
    /// R-0111, errno EFBIG: `len` > MAX_POOL_BYTES, không biểu diễn được bằng off_t.
    FileTooLarge { len: u64 },
    /// X-0215: tham số sai, phát hiện trước syscall.
    Config(ConfigError),
    /// X-0215: descriptor không qua kiểm cấu trúc hoặc tràn khi tính `[lo, hi)`;
    /// `status` là mã kernel sẽ trả (`mll_tensor_byte_range`), dispatcher ánh xạ được như mã
    /// kernel.
    Descriptor { index: u8, status: MllStatus },
    /// X-0215: `ws + ws_bytes` tràn usize.
    Workspace { addr: usize, bytes: usize },
    /// X-0230: khoảng chạm một view nhưng không nằm trọn trong đúng một view.
    Straddle {
        index: u8,
        role: Role,
        lo: usize,
        hi: usize,
    },
    /// X-0230: hai khoảng file-offset giao nhau, ít nhất một bên ghi.
    Overlap {
        first: SpanInfo,
        second: SpanInfo,
        /// Cùng một view: alias ảo (kernel sẽ báo X-0231); khác view: alias vật lý.
        same_view: bool,
    },
}

impl PoolError {
    /// Ánh xạ duy nhất từ lỗi sang mã.
    pub const fn code(&self) -> PoolCode {
        match self {
            PoolError::Sys { errno, .. } => errno_code(*errno),
            PoolError::FileSizeLimit { .. } | PoolError::FileTooLarge { .. } => PoolCode::R0111,
            PoolError::Config(_) | PoolError::Descriptor { .. } | PoolError::Workspace { .. } => {
                PoolCode::X0215
            }
            PoolError::Straddle { .. } | PoolError::Overlap { .. } => PoolCode::X0230,
        }
    }

    /// errno kèm lỗi: errno của syscall, hoặc EFBIG cho hai lỗi cỡ file kiểm trước.
    pub const fn errno(&self) -> Option<i32> {
        match self {
            PoolError::Sys { errno, .. } => Some(*errno),
            PoolError::FileSizeLimit { .. } | PoolError::FileTooLarge { .. } => Some(EFBIG),
            _ => None,
        }
    }

    /// Hàm kèm lỗi: hàm trả lỗi, hoặc `ftruncate` (bị từ chối trước khi gọi) cho lỗi cỡ file.
    pub const fn func(&self) -> Option<PoolFn> {
        match self {
            PoolError::Sys { func, .. } => Some(*func),
            PoolError::FileSizeLimit { .. } | PoolError::FileTooLarge { .. } => {
                Some(PoolFn::Ftruncate)
            }
            _ => None,
        }
    }

    /// Tiêu đề cho khối chẩn đoán; bên gọi dựng `Diagnostic` kèm ngữ cảnh.
    pub const fn headline(&self) -> &'static str {
        match self.code() {
            PoolCode::R0111 => "cannot reserve memory for the paged pool at session start",
            PoolCode::X0215 => "internal error of the paged pool memory backend",
            PoolCode::X0230 => "physical alias between kernel operands in the paged pool",
        }
    }
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}: ", self.code().as_str(), self.headline())?;
        match *self {
            PoolError::Sys { func, errno } => write!(f, "{}: errno {errno}", func.name()),
            PoolError::FileSizeLimit { len, rlim_cur } => {
                write!(
                    f,
                    "pool file of {len} bytes exceeds RLIMIT_FSIZE soft limit "
                )?;
                write!(f, "{rlim_cur} (errno {EFBIG}); ftruncate not called")
            }
            PoolError::FileTooLarge { len } => {
                write!(
                    f,
                    "pool file of {len} bytes exceeds {MAX_POOL_BYTES} (errno {EFBIG})"
                )
            }
            PoolError::Config(c) => write!(f, "invalid pool argument: {c:?}"),
            PoolError::Descriptor { index, status } => {
                write!(f, "operand {index} is malformed (kernel status {status}); ")?;
                f.write_str("kernel not called")
            }
            PoolError::Workspace { addr, bytes } => {
                write!(
                    f,
                    "workspace {addr:#x} + {bytes} bytes overflows; kernel not called"
                )
            }
            PoolError::Straddle {
                index,
                role,
                lo,
                hi,
            } => {
                write!(
                    f,
                    "operand {index} ({role:?}) [{lo:#x}, {hi:#x}) is not inside "
                )?;
                f.write_str("exactly one pool view; kernel not called")
            }
            PoolError::Overlap {
                first: a,
                second: b,
                same_view,
            } => {
                let (ai, ar, alo, ahi) = (a.index, a.role, a.file_lo, a.file_hi);
                let (bi, br, blo, bhi) = (b.index, b.role, b.file_lo, b.file_hi);
                let how = if same_view {
                    "in the same view"
                } else {
                    "through different views"
                };
                write!(
                    f,
                    "operand {ai} ({ar:?}) file range [{alo}, {ahi}) overlaps "
                )?;
                write!(f, "operand {bi} ({br:?}) file range [{blo}, {bhi}) {how}; ")?;
                f.write_str("kernel not called")
            }
        }
    }
}

impl std::error::Error for PoolError {}

// ---------------------------------------------------------------------------------------------
// Pool
// ---------------------------------------------------------------------------------------------

/// Dãy generation toàn tiến trình: mỗi pool nhận một dấu khác nhau lúc create (bắt đầu từ 1 để
/// 0 chỉ dành cho view trống), nên handle của pool này không qua được kiểm của pool khác kể cả
/// khi số fd và địa chỉ ảo bị dùng lại. Chỉ tính duy nhất, không đồng bộ trạng thái.
static POOL_GENERATION_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_pool_generation() -> u64 {
    POOL_GENERATION_SEQ.fetch_add(1, Ordering::Relaxed)
}

/// Pool memfd và bảng view của nó. Sở hữu fd và mọi view; Drop gỡ view rồi đóng fd. Không
/// `Clone`: bản sao sẽ gỡ cùng ánh xạ hai lần.
#[derive(Debug)]
pub struct PoolMemory {
    /// memfd; -1 sau khi đã đóng.
    fd: i32,
    /// Cỡ file, byte.
    file_len: u64,
    /// `views[..nviews]` là các view đang map.
    views: [View; MAX_VIEWS],
    nviews: usize,
    /// Dấu thế hệ hiện hành; mọi `View` do pool phát mang dấu này. Tăng ở teardown.
    generation: u64,
}

impl PoolMemory {
    /// Tạo pool `len` byte: memfd, cỡ file, cấp trang thật, một view MAP_SHARED đọc ghi (trình tự
    /// ở đầu file). Mọi tham số kiểm trước syscall đầu tiên; lỗi thì không sót fd hay ánh xạ.
    pub fn create(len: u64) -> Result<PoolMemory, PoolError> {
        let (len_off, len_bytes) = check_len(len)?;
        let rlim_cur = sys::fsize_soft_limit()?;
        if rlim_cur != RLIM_INFINITY && len > rlim_cur {
            return Err(PoolError::FileSizeLimit { len, rlim_cur });
        }
        let fd = sys::create_memfd()?;
        // Từ đây mọi lối ra lỗi đi qua Drop của `pool`: đóng fd, file unlink nên trang được trả.
        let mut pool = PoolMemory {
            fd,
            file_len: len,
            views: std::array::from_fn(|_| View::EMPTY),
            nviews: 0,
            generation: next_pool_generation(),
        };
        sys::set_len(fd, len_off)?;
        sys::allocate_all(fd, len_off)?;
        let vaddr = sys::map_shared(fd, 0, len_bytes)?;
        // Đọc generation trước lời gọi &mut để không mượn pool hai cách trong cùng biểu thức.
        let generation = pool.generation;
        pool.push_view(View {
            vaddr,
            len: len_bytes,
            memfd: fd,
            file_off: 0,
            generation,
        })?;
        Ok(pool)
    }

    /// Cỡ file memfd, byte.
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// fd của memfd (CLOEXEC), dạng mượn gắn với đời của `&self`: không giữ được quá
    /// release hay drop. Chỉ để quan sát (fstat, fcntl qua `as_raw_fd`). Không mmap, ftruncate hay
    /// close trên fd này ngoài module: ánh xạ không qua bảng view thì check_call không thấy; close
    /// thì Drop gặp EBADF (ghi một dòng stderr) hoặc đóng nhầm fd khác đã lấy cùng số.
    #[cfg(unix)]
    pub fn memfd(&self) -> std::os::fd::BorrowedFd<'_> {
        // SAFETY: mọi `PoolMemory` có fd ≥ 0, mở, do pool sở hữu: `create` chỉ dựng pool sau khi
        // memfd_create trả fd ≥ 0; fd chỉ thành -1 trong `teardown`, mà `teardown` chỉ chạy trong
        // `release(self)` (lấy quyền sở hữu) và Drop, nên không thể chạy khi còn `&self`. Kết quả
        // mượn `&self` nên fd còn mở suốt đời của nó.
        unsafe { std::os::fd::BorrowedFd::borrow_raw(self.fd) }
    }

    /// Bảng view theo thứ tự tạo; view 0 là view mặc định phủ cả file.
    pub fn views(&self) -> &[View] {
        self.views.get(..self.nviews).unwrap_or(&[])
    }

    /// Kiểm view còn thuộc pool này và còn sống: `generation` khớp dấu hiện hành của pool và một
    /// ô đang map khớp đủ bốn trường số định danh. View hết hạn (pool đã release/drop), view của
    /// pool khác, hoặc view giả mạo/sửa trường đều lỗi X-0215; gọi trước khi phát con trỏ ra
    /// ngoài qua [`View::as_mut_ptr`]. Kiểm thuần: chỉ đọc bảng, không cấp phát.
    pub fn validate_view(&self, view: &View) -> Result<(), PoolError> {
        if view.generation == 0 || view.generation != self.generation {
            return Err(PoolError::Config(ConfigError::StaleView {
                view_generation: view.generation,
                pool_generation: self.generation,
            }));
        }
        let live = self.views().iter().any(|v| {
            v.vaddr == view.vaddr
                && v.len == view.len
                && v.memfd == view.memfd
                && v.file_off == view.file_off
        });
        if live {
            Ok(())
        } else {
            Err(PoolError::Config(ConfigError::ViewNotInPool {
                vaddr: view.vaddr,
                generation: view.generation,
            }))
        }
    }

    /// Con trỏ byte đầu của view đã qua [`PoolMemory::validate_view`]; view hết hạn trả X-0215
    /// thay vì con trỏ treo. Đây là đường phát con trỏ nên dùng khi còn giữ `&PoolMemory`.
    pub fn view_ptr(&self, view: &View) -> Result<*mut u8, PoolError> {
        self.validate_view(view)?;
        // SAFETY: validate_view vừa xác nhận generation khớp dấu hiện hành và một ô đang map khớp
        // đủ trường số; còn `&self` nên pool chưa release/drop, vùng còn map trong [ptr, ptr+len).
        Ok(unsafe { view.as_mut_ptr() })
    }

    /// Ánh xạ thêm một view MAP_SHARED đọc ghi của `[file_off, file_off + len)` (double-mmap).
    /// Kiểm hết tham số và chỗ trong bảng trước `mmap`; lỗi thì bảng không đổi.
    pub fn map_view(&mut self, file_off: u64, len: u64) -> Result<View, PoolError> {
        if len == 0 {
            return Err(PoolError::Config(ConfigError::ZeroLen));
        }
        if (len & PAGE_MASK) != 0 {
            return Err(PoolError::Config(ConfigError::UnalignedLen { len }));
        }
        if (file_off & PAGE_MASK) != 0 {
            return Err(PoolError::Config(ConfigError::UnalignedOffset { file_off }));
        }
        let out_of_file = PoolError::Config(ConfigError::ViewOutOfFile {
            file_off,
            len,
            file_len: self.file_len,
        });
        match file_off.checked_add(len) {
            Some(end) if end <= self.file_len => {}
            _ => return Err(out_of_file),
        }
        if self.nviews >= MAX_VIEWS {
            return Err(PoolError::Config(ConfigError::ViewTableFull));
        }
        // Không tới được nhánh lỗi: file_off + len ≤ file_len ≤ MAX_POOL_BYTES ≤ i64::MAX.
        let (Ok(off), Ok(bytes)) = (i64::try_from(file_off), usize::try_from(len)) else {
            return Err(out_of_file);
        };
        let vaddr = sys::map_shared(self.fd, off, bytes)?;
        let generation = self.generation;
        self.push_view(View {
            vaddr,
            len: bytes,
            memfd: self.fd,
            file_off,
            generation,
        })
    }

    /// Kiểm alias vật lý trước MỘT lời gọi kernel (X-0230).
    ///
    /// `ops`: các descriptor theo thứ tự tham số của kernel, kèm vai trò. `ws`, `ws_bytes`:
    /// workspace (NULL hoặc 0 byte là không có). Mỗi toán hạng: tính `[lo, hi)` như
    /// `mll_tensor_byte_range`; khoảng rỗng hoặc nằm ngoài mọi view thì bỏ qua (vùng anonymous
    /// MAP_PRIVATE); nằm trọn trong một view thì đổi sang khoảng file-offset. Đổi xong mọi toán
    /// hạng rồi mới so: hai khoảng file-offset giao nhau mà ít nhất một bên ghi (Out, InOut, ws)
    /// thì trả X-0230 với cặp (i, j), i < j, đầu tiên. Err thì bên gọi KHÔNG gọi kernel.
    ///
    /// Thứ tự lỗi: quá MAX_OPERANDS (X-0215); lần lượt từng toán hạng rồi ws, mỗi cái: descriptor
    /// hỏng hoặc ws tràn (X-0215), rồi vắt biên view (X-0230); sau cùng chồng khoảng (X-0230).
    /// Thuần: chỉ đọc descriptor và bảng view, không đọc data, không giữ con trỏ, không cấp phát.
    pub fn check_call(
        &self,
        ops: &[Operand<'_>],
        ws: *const c_void,
        ws_bytes: usize,
    ) -> Result<Checked, PoolError> {
        if ops.len() > MAX_OPERANDS {
            return Err(PoolError::Config(ConfigError::TooManyOperands {
                got: ops.len(),
            }));
        }
        let mut spans: [Option<Span>; MAX_SLOTS] = [None; MAX_SLOTS];
        for (i, (op, slot)) in ops.iter().zip(spans.iter_mut()).enumerate() {
            let index = small_index(i);
            let (lo, hi) = tensor_byte_range(op.desc)
                .map_err(|status| PoolError::Descriptor { index, status })?;
            *slot = self.locate(index, op.role, lo, hi)?;
        }
        if !ws.is_null() && ws_bytes > 0 {
            let index = small_index(ops.len());
            let lo = ws.addr();
            let Some(hi) = lo.checked_add(ws_bytes) else {
                return Err(PoolError::Workspace {
                    addr: lo,
                    bytes: ws_bytes,
                });
            };
            if let Some(slot) = spans.get_mut(ops.len()) {
                *slot = self.locate(index, Role::Ws, lo, hi)?;
            }
        }
        let mut in_pool = 0u32;
        for (i, slot) in spans.iter().enumerate() {
            if let Some(a) = slot {
                // i < MAX_SLOTS ≤ 32 (assert ở đầu file) nên phép dịch không tràn.
                in_pool |= 1u32 << i;
                for b in spans.iter().skip(i + 1).flatten() {
                    let writes = a.info.role.writes() || b.info.role.writes();
                    let overlap = a.memfd == b.memfd
                        && a.info.file_lo < b.info.file_hi
                        && b.info.file_lo < a.info.file_hi;
                    if writes && overlap {
                        return Err(PoolError::Overlap {
                            first: a.info,
                            second: b.info,
                            same_view: a.info.view == b.info.view,
                        });
                    }
                }
            }
        }
        Ok(Checked { in_pool })
    }

    /// Gỡ mọi view rồi đóng memfd; trả lỗi đầu tiên gặp (munmap, close). Bên gọi bảo đảm không
    /// kernel nào đang chạy trên pool và không dùng lại con trỏ vào view.
    pub fn release(mut self) -> Result<(), PoolError> {
        self.teardown()
    }

    /// Đổi `[lo, hi)` sang khoảng file-offset. `None`: khoảng rỗng, hoặc không giao view nào.
    fn locate(
        &self,
        index: u8,
        role: Role,
        lo: usize,
        hi: usize,
    ) -> Result<Option<Span>, PoolError> {
        if lo >= hi {
            return Ok(None);
        }
        let straddle = PoolError::Straddle {
            index,
            role,
            lo,
            hi,
        };
        let mut found: Option<Span> = None;
        for (vi, v) in self.views().iter().enumerate() {
            let Some(v_hi) = v.vaddr.checked_add(v.len) else {
                return Err(straddle);
            };
            if hi <= v.vaddr || v_hi <= lo {
                continue;
            }
            if found.is_some() || lo < v.vaddr || hi > v_hi {
                return Err(straddle);
            }
            // v.vaddr ≤ lo < hi ≤ v_hi: dịch tuyến tính sang file.
            let (Some(file_lo), Some(file_hi)) = (to_file(v, lo), to_file(v, hi)) else {
                return Err(straddle);
            };
            found = Some(Span {
                info: SpanInfo {
                    index,
                    role,
                    view: small_index(vi),
                    file_lo,
                    file_hi,
                },
                memfd: v.memfd,
            });
        }
        Ok(found)
    }

    /// Ghi view vừa map vào bảng. Hết ô (không tới được: đã kiểm trước mmap) thì gỡ ánh xạ ngay
    /// để không sót, trả X-0215.
    fn push_view(&mut self, v: View) -> Result<View, PoolError> {
        let Some(slot) = self.views.get_mut(self.nviews) else {
            // SAFETY: (v.vaddr, v.len) vừa do map_shared trả và chưa vào bảng, nên không ai khác
            // biết địa chỉ này; gỡ đúng một lần, không còn dùng lại.
            if let Err(e) = unsafe { sys::unmap(v.vaddr, v.len) } {
                // Lỗi chính trả về là ViewTableFull; lỗi gỡ chỉ ghi stderr.
                log_teardown_error("push_view", &e);
            }
            return Err(PoolError::Config(ConfigError::ViewTableFull));
        };
        // View move-only: chép các trường số (đều Copy) ra handle trả về trước khi chuyển `v`
        // vào bảng; handle và ô bảng cùng mô tả một ánh xạ nhưng chỉ ô bảng sở hữu nó.
        let out = View {
            vaddr: v.vaddr,
            len: v.len,
            memfd: v.memfd,
            file_off: v.file_off,
            generation: v.generation,
        };
        *slot = v;
        // nviews < MAX_VIEWS vì get_mut vừa thành công: không tràn.
        self.nviews += 1;
        Ok(out)
    }

    /// Gỡ view từ cuối bảng lên rồi đóng fd. Mỗi mục rời bảng trước khi gỡ, fd đặt -1 trước khi
    /// đóng, nên gọi lại (Drop sau release) không gỡ hay đóng hai lần.
    fn teardown(&mut self) -> Result<(), PoolError> {
        // Vô hiệu hoá mọi handle đã phát trước khi gỡ: pool đổi dấu thế hệ nên validate_view/
        // view_ptr (khi còn mượn được pool) từ chối view cũ. wrapping_add: chỉ tràn sau 2^64 lần.
        self.generation = self.generation.wrapping_add(1);
        let mut first: Option<PoolError> = None;
        while let Some(last) = self.nviews.checked_sub(1) {
            self.nviews = last;
            let v = match self.views.get_mut(last) {
                Some(slot) => core::mem::replace(slot, View::EMPTY),
                None => View::EMPTY,
            };
            if v.len == 0 {
                continue;
            }
            // SAFETY: v vừa rời bảng (ô đặt EMPTY, nviews đã giảm) nên mỗi view gỡ đúng một lần.
            // Pool chỉ phát con trỏ thô, không phát tham chiếu Rust vào view; bên gọi bảo đảm
            // không kernel nào đang chạy và không dùng con trỏ cũ sau release hoặc drop.
            if let Err(e) = unsafe { sys::unmap(v.vaddr, v.len) } {
                first = first.or(Some(e));
            }
        }
        if self.fd >= 0 {
            let fd = self.fd;
            self.fd = -1;
            // SAFETY: fd là memfd của chính pool, chưa đóng; self.fd đã đặt -1 trước lời gọi nên
            // đóng đúng một lần.
            if let Err(e) = unsafe { sys::close_fd(fd) } {
                first = first.or(Some(e));
            }
        }
        match first {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Drop for PoolMemory {
    fn drop(&mut self) {
        // Không trả lỗi được trong Drop: ghi một dòng stderr, không panic. Muốn nhận lỗi
        // dạng giá trị thì gọi release(). Sau release, teardown không còn gì để gỡ nên không ghi.
        if let Err(e) = self.teardown() {
            log_teardown_error("drop", &e);
        }
    }
}

/// Ghi đúng một dòng lên stderr cho lỗi gỡ pool không trả về được: `place` là nơi gỡ ("drop" hoặc
/// "push_view"), sau đó là Display của `e` (mã, hàm, errno; không xuống dòng). Không panic: kết
/// quả ghi bị bỏ, khác `eprintln!` (panic khi ghi stderr lỗi; trong Drop lúc unwind sẽ thành
/// abort). Không cấp phát.
fn log_teardown_error(place: &str, e: &PoolError) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stderr(), "mll paged_pool {place}: {e}");
}

// ---------------------------------------------------------------------------------------------
// Hàm thuần
// ---------------------------------------------------------------------------------------------

/// Khoảng byte `[lo, hi)` mà descriptor có thể chạm, cùng luật và cùng thứ tự kiểm với
/// `mll_tensor_byte_range` (`csrc/include/mll_common.h`): ndim ngoài 0..=8 hoặc shape âm →
/// MLL_E_SHAPE; stride âm → MLL_E_LAYOUT; dtype ngoài 1..=8 → MLL_E_DTYPE; numel = 0 → lo = hi =
/// data; tràn span · elem hoặc data + byte → MLL_E_SHAPE. Không đọc data.
pub fn tensor_byte_range(t: &MllTensor) -> Result<(usize, usize), MllStatus> {
    let nd = match usize::try_from(t.ndim) {
        Ok(n) if n <= MLL_MAX_DIMS => n,
        _ => return Err(MLL_E_SHAPE),
    };
    let (Some(shape), Some(stride)) = (t.shape.get(..nd), t.stride.get(..nd)) else {
        return Err(MLL_E_SHAPE);
    };
    if shape.iter().any(|&n| n < 0) {
        return Err(MLL_E_SHAPE);
    }
    if stride.iter().any(|&s| s < 0) {
        return Err(MLL_E_LAYOUT);
    }
    let Some(dtype) = DType::from_code(t.dtype) else {
        return Err(MLL_E_DTYPE);
    };
    let base = t.data.addr();
    if shape.contains(&0) {
        return Ok((base, base));
    }
    let mut span: i64 = 1;
    for (&n, &s) in shape.iter().zip(stride) {
        // n ≥ 1 ở đây (không âm, khác 0) nên n − 1 không tràn.
        let n1 = n.checked_sub(1).ok_or(MLL_E_SHAPE)?;
        if n1 == 0 || s == 0 {
            continue;
        }
        let step = n1.checked_mul(s).ok_or(MLL_E_SHAPE)?;
        span = span.checked_add(step).ok_or(MLL_E_SHAPE)?;
    }
    let elem = i64::try_from(dtype.size_bytes()).map_err(|_| MLL_E_DTYPE)?;
    let bytes = span.checked_mul(elem).ok_or(MLL_E_SHAPE)?;
    let bytes = usize::try_from(bytes).map_err(|_| MLL_E_SHAPE)?;
    let hi = base.checked_add(bytes).ok_or(MLL_E_SHAPE)?;
    Ok((base, hi))
}

/// Bước 0 của create: `len` dưới dạng off_t và usize.
fn check_len(len: u64) -> Result<(i64, usize), PoolError> {
    if len == 0 {
        return Err(PoolError::Config(ConfigError::ZeroLen));
    }
    if (len & PAGE_MASK) != 0 {
        return Err(PoolError::Config(ConfigError::UnalignedLen { len }));
    }
    if len > MAX_POOL_BYTES {
        return Err(PoolError::FileTooLarge { len });
    }
    // Không tới được nhánh lỗi: len ≤ MAX_POOL_BYTES ≤ i64::MAX ≤ usize::MAX.
    match (i64::try_from(len), usize::try_from(len)) {
        (Ok(off), Ok(bytes)) => Ok((off, bytes)),
        _ => Err(PoolError::FileTooLarge { len }),
    }
}

/// Chỉ số nhỏ (< MAX_SLOTS hoặc < MAX_VIEWS, đều ≤ u8::MAX theo assert) sang u8.
fn small_index(i: usize) -> u8 {
    u8::try_from(i).unwrap_or(u8::MAX)
}

/// Offset trong file của địa chỉ `a` thuộc view `v`; `None` khi `a` < `v.vaddr` hoặc tràn.
fn to_file(v: &View, a: usize) -> Option<u64> {
    let d = a.checked_sub(v.vaddr)?;
    v.file_off.checked_add(d as u64)
}

// ---------------------------------------------------------------------------------------------
// Syscall (linux x86_64 glibc)
// ---------------------------------------------------------------------------------------------

#[cfg(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu"))]
mod sys {
    use core::ffi::{c_char, c_int, c_uint, c_void};

    use super::{MAX_EINTR, MEMFD_NAME, PoolError, PoolFn};

    /// `struct rlimit` của glibc x86_64: hai `rlim_t` (u64). Cùng bố cục với khai báo ở blas_init.
    #[repr(C)]
    struct RLimit {
        cur: u64,
        _max: u64,
    }
    const _: () = assert!(core::mem::size_of::<RLimit>() == 16);

    const RLIMIT_FSIZE: c_int = 1;
    const MFD_CLOEXEC: c_uint = 0x0001;
    const PROT_READ: c_int = 0x1;
    const PROT_WRITE: c_int = 0x2;
    const MAP_SHARED: c_int = 0x01;
    const EINTR: i32 = 4;

    // SAFETY: nguyên mẫu glibc x86_64 (off_t = i64, size_t = usize), chép tay vì không dùng crate libc.
    // Khối này chỉ khai báo; mỗi lời gọi bên dưới có lý do an toàn riêng.
    unsafe extern "C" {
        fn getrlimit(resource: c_int, rlim: *mut RLimit) -> c_int;
        fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
        fn ftruncate(fd: c_int, length: i64) -> c_int;
        fn fallocate(fd: c_int, mode: c_int, offset: i64, len: i64) -> c_int;
        fn mmap(
            addr: *mut c_void,
            len: usize,
            prot: c_int,
            flags: c_int,
            fd: c_int,
            off: i64,
        ) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> c_int;
        fn close(fd: c_int) -> c_int;
    }

    /// errno của lời gọi libc vừa lỗi; gọi ngay sau lời gọi đó.
    fn last_errno() -> i32 {
        std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
    }

    /// Bước 1: giới hạn mềm RLIMIT_FSIZE, byte.
    pub(super) fn fsize_soft_limit() -> Result<u64, PoolError> {
        let mut r = RLimit { cur: 0, _max: 0 };
        // SAFETY: `r` là biến cục bộ đúng bố cục `struct rlimit` (assert cỡ 16 B); getrlimit chỉ
        // ghi vào nó trong lời gọi, không giữ con trỏ.
        if unsafe { getrlimit(RLIMIT_FSIZE, &mut r) } != 0 {
            return Err(PoolError::Sys {
                func: PoolFn::Getrlimit,
                errno: last_errno(),
            });
        }
        Ok(r.cur)
    }

    /// Bước 2: memfd mới, cờ đúng MFD_CLOEXEC.
    pub(super) fn create_memfd() -> Result<i32, PoolError> {
        // SAFETY: MEMFD_NAME là chuỗi C hằng, kết thúc NUL, sống suốt chương trình; memfd_create
        // chỉ đọc nó trong lời gọi. Không có con trỏ nào khác.
        let fd = unsafe { memfd_create(MEMFD_NAME.as_ptr(), MFD_CLOEXEC) };
        if fd < 0 {
            return Err(PoolError::Sys {
                func: PoolFn::MemfdCreate,
                errno: last_errno(),
            });
        }
        Ok(fd)
    }

    /// Bước 3: cỡ file bằng `len`. EINTR thử lại tối đa MAX_EINTR lần.
    pub(super) fn set_len(fd: i32, len: i64) -> Result<(), PoolError> {
        let mut eintr = 0u32;
        loop {
            // SAFETY: không có con trỏ. `fd` là memfd của pool đang dựng, không ai khác giữ
            // (CLOEXEC, không dup); `len` đã kiểm 0 < len ≤ MAX_POOL_BYTES và ≤ RLIMIT_FSIZE.
            if unsafe { ftruncate(fd, len) } == 0 {
                return Ok(());
            }
            let errno = last_errno();
            if errno == EINTR && eintr < MAX_EINTR {
                eintr += 1;
                continue;
            }
            return Err(PoolError::Sys {
                func: PoolFn::Ftruncate,
                errno,
            });
        }
    }

    /// Bước 4: cấp trang thật cho cả file. EINTR thử lại tối đa MAX_EINTR lần (shmem hoàn tác
    /// phần đã cấp khi lỗi, nên lần thử lại bắt đầu từ đầu).
    pub(super) fn allocate_all(fd: i32, len: i64) -> Result<(), PoolError> {
        let mut eintr = 0u32;
        loop {
            // SAFETY: không có con trỏ. `fd` như ở set_len; mode 0, offset 0, len bằng cỡ file
            // nên cỡ file không đổi.
            if unsafe { fallocate(fd, 0, 0, len) } == 0 {
                return Ok(());
            }
            let errno = last_errno();
            if errno == EINTR && eintr < MAX_EINTR {
                eintr += 1;
                continue;
            }
            return Err(PoolError::Sys {
                func: PoolFn::Fallocate,
                errno,
            });
        }
    }

    /// Bước 5 và map_view: ánh xạ MAP_SHARED đọc ghi; trả địa chỉ đã expose provenance.
    pub(super) fn map_shared(fd: i32, off: i64, len: usize) -> Result<usize, PoolError> {
        // SAFETY: addr NULL, không MAP_FIXED: kernel chọn vùng mới, không đè ánh xạ nào đang có.
        // `fd` là memfd của pool; bên gọi đã kiểm off, len căn trang và nằm trong file. Kết quả
        // chỉ được so với MAP_FAILED rồi ghi vào bảng view; hàm này không đọc ghi byte nào.
        let p = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                fd,
                off,
            )
        };
        if p.addr() == usize::MAX {
            return Err(PoolError::Sys {
                func: PoolFn::Mmap,
                errno: last_errno(),
            });
        }
        Ok(p.expose_provenance())
    }

    /// Gỡ một view.
    ///
    /// # Safety
    /// `(vaddr, len)` đúng là một ánh xạ do [`map_shared`] trả, chưa gỡ; sau lời gọi không ai
    /// dùng địa chỉ nào trong khoảng đó nữa.
    pub(super) unsafe fn unmap(vaddr: usize, len: usize) -> Result<(), PoolError> {
        let p = core::ptr::with_exposed_provenance_mut::<c_void>(vaddr);
        // SAFETY: theo tiền điều kiện của hàm: đúng một ánh xạ của pool, gỡ đúng một lần; pool
        // không phát tham chiếu Rust nào vào view, chỉ con trỏ thô.
        if unsafe { munmap(p, len) } != 0 {
            return Err(PoolError::Sys {
                func: PoolFn::Munmap,
                errno: last_errno(),
            });
        }
        Ok(())
    }

    /// Đóng memfd. EINTR coi như đã đóng: Linux luôn giải phóng fd, gọi lại có thể đóng nhầm fd
    /// mới cùng số.
    ///
    /// # Safety
    /// `fd` là memfd do [`create_memfd`] trả, của pool đang gọi, chưa đóng; không dùng lại sau đó.
    pub(super) unsafe fn close_fd(fd: i32) -> Result<(), PoolError> {
        // SAFETY: theo tiền điều kiện của hàm: fd của chính pool, đóng đúng một lần. Không có con
        // trỏ.
        if unsafe { close(fd) } == 0 {
            return Ok(());
        }
        let errno = last_errno();
        if errno == EINTR {
            return Ok(());
        }
        Err(PoolError::Sys {
            func: PoolFn::Close,
            errno,
        })
    }
}

/// Đích khác linux x86_64 gnu: không có memfd. Trả R-0111 với errno ENOSYS của linux.
#[cfg(not(all(target_os = "linux", target_arch = "x86_64", target_env = "gnu")))]
mod sys {
    use super::{PoolError, PoolFn};

    const ENOSYS: i32 = 38;

    const fn unsupported(func: PoolFn) -> PoolError {
        PoolError::Sys {
            func,
            errno: ENOSYS,
        }
    }

    pub(super) fn fsize_soft_limit() -> Result<u64, PoolError> {
        Ok(u64::MAX)
    }

    pub(super) fn create_memfd() -> Result<i32, PoolError> {
        Err(unsupported(PoolFn::MemfdCreate))
    }

    pub(super) fn set_len(_fd: i32, _len: i64) -> Result<(), PoolError> {
        Err(unsupported(PoolFn::Ftruncate))
    }

    pub(super) fn allocate_all(_fd: i32, _len: i64) -> Result<(), PoolError> {
        Err(unsupported(PoolFn::Fallocate))
    }

    pub(super) fn map_shared(_fd: i32, _off: i64, _len: usize) -> Result<usize, PoolError> {
        Err(unsupported(PoolFn::Mmap))
    }

    /// # Safety
    /// Đích này không có ánh xạ nào; luôn Ok.
    pub(super) unsafe fn unmap(_vaddr: usize, _len: usize) -> Result<(), PoolError> {
        Ok(())
    }

    /// # Safety
    /// Đích này không có fd nào; luôn Ok.
    pub(super) unsafe fn close_fd(_fd: i32) -> Result<(), PoolError> {
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Test trong file: đời sống của View — generation, handle hết hạn, hợp đồng as_mut_ptr
// ---------------------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// View thật qua được validate_view/view_ptr của pool phát hành; con trỏ khớp vaddr và ghi
    /// đọc được một byte trong khoảng.
    #[test]
    fn valid_view_passes_and_ptr_usable() {
        let pool = PoolMemory::create(PAGE_BYTES).expect("create pool");
        let v = &pool.views()[0];
        assert_ne!(v.generation, 0);
        pool.validate_view(v).expect("live view must validate");
        let p = pool.view_ptr(v).expect("live view ptr");
        assert_eq!(p as usize, v.vaddr);
        // SAFETY: p trỏ byte đầu view đang map của pool còn sống; ghi đúng 1 byte trong [p, p+len).
        unsafe { p.write(0xA5) };
        // SAFETY: như trên; byte vừa ghi bởi chính test này, vẫn trong khoảng view.
        let got = unsafe { p.read() };
        assert_eq!(got, 0xA5);
    }

    /// Handle của pool này bị pool khác từ chối (generation toàn tiến trình khác nhau); view giả
    /// generation 0 bị từ chối; view đúng generation nhưng lệch ô bảng bị từ chối.
    #[test]
    fn foreign_and_forged_views_rejected() {
        let pool_a = PoolMemory::create(PAGE_BYTES).expect("create a");
        let pool_b = PoolMemory::create(PAGE_BYTES).expect("create b");
        let va = &pool_a.views()[0];
        let err = pool_b
            .validate_view(va)
            .expect_err("foreign view must fail");
        assert!(
            matches!(err, PoolError::Config(ConfigError::StaleView { .. })),
            "foreign view: {err:?}"
        );
        let forged = View {
            vaddr: va.vaddr,
            len: va.len,
            memfd: va.memfd,
            file_off: va.file_off,
            generation: 0,
        };
        let err = pool_a
            .validate_view(&forged)
            .expect_err("generation 0 must fail");
        assert!(
            matches!(
                err,
                PoolError::Config(ConfigError::StaleView {
                    view_generation: 0,
                    ..
                })
            ),
            "forged view: {err:?}"
        );
        let mut wrong = forged;
        wrong.generation = pool_a.generation;
        wrong.vaddr = va.vaddr.wrapping_add(PAGE_BYTES as usize);
        let err = pool_a
            .validate_view(&wrong)
            .expect_err("slot mismatch must fail");
        assert!(
            matches!(err, PoolError::Config(ConfigError::ViewNotInPool { .. })),
            "wrong-slot view: {err:?}"
        );
    }

    /// map_view trả handle qua kiểm của chính pool; teardown tăng generation (vô hiệu hoá handle
    /// đã phát nếu còn mượn được pool).
    #[test]
    fn mapped_view_validates_and_teardown_bumps() {
        let mut pool = PoolMemory::create(2 * PAGE_BYTES).expect("create pool");
        let v = pool.map_view(0, PAGE_BYTES).expect("map_view");
        assert_ne!(v.generation, 0);
        pool.validate_view(&v).expect("mapped view must validate");
        assert_eq!(pool.view_ptr(&v).expect("ptr") as usize, v.vaddr);
        let g0 = pool.generation;
        pool.teardown().expect("teardown");
        assert_eq!(pool.generation, g0.wrapping_add(1));
    }

    /// as_mut_ptr trên view trống panic theo hợp đồng (không phát con trỏ treo im lặng).
    #[test]
    #[should_panic(expected = "empty view")]
    fn empty_view_as_mut_ptr_panics() {
        // SAFETY: gọi có chủ đích trên view trống để kiểm panic theo hợp đồng; không đọc ghi.
        let _p = unsafe { View::EMPTY.as_mut_ptr() };
    }
}

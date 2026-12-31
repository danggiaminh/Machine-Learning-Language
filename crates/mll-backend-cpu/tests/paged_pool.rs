//! Test tích hợp của pool bộ nhớ paged KV-cache trên memfd:
//! `crates/mll-backend-cpu/src/paged_pool.rs`.
//!
//! Phạm vi: descriptor, alias giữa out và
//! input (alias vật lý là tiền điều kiện của bên gọi), luồng, không MAP_NORESERVE,
//! hai hàng mã "(pool, memfd)" (R-0111, X-0215) và X-0230
//! (X-0214 riêng cho init nên lỗi cấu hình của pool là X-0215), cấp
//! trang thật lúc bắt đầu session. Kỳ vọng là hằng số viết tay
//! và từ rlimit đã đặt; không chép logic của paged_pool.rs.
//! Chỉ dùng API công khai: `mll_backend_cpu::paged_pool` và `mll_backend_cpu::ffi::MllTensor`.
//!
//! harness = false (Cargo.toml: [[test]] name = "paged_pool"). Mỗi ca in đúng một dòng
//! `PASS <ca>` hoặc `FAIL <ca>: <lý do>`; cuối cùng in `SUMMARY pass=<n> fail=<n>`; có ca FAIL thì exit 1.
//! Ca rlimit P4, P5, P6 chạy trong tiến trình con: cha chạy lại chính binary với `--case <tên>`, kiểm
//! con thoát mã 0, không chết vì signal, in `CHILD_OK`; timeout 30 s. Cha không in dòng của con.
//!
//! Ca 5b (kernel paged không thấy alias vật lý): CHƯA THỰC HIỆN. Crate chưa có liên kết FFI tới kernel paged,
//! và test này không gọi kernel C. Ca không tính pass/fail; dòng `CHUA_THUC_HIEN 5b` được in.
//!
//! Dung sai: không có dung sai số; mọi giá trị là đúng từng bit (bội trang, errno, mã, số byte).
//! Ngoại lệ có chủ đích, ghi trong báo cáo:
//! (1) P6 đặt RLIMIT_AS = VmSize + 8 MiB; mục 4 của nhiệm vụ ghi +4 MiB. Chọn 8 MiB để
//!     tiến trình con không bị ENOMEM không liên quan khi cấp phát nhỏ.
//! (2) P14 bỏ dòng chú thích (bắt đầu bằng `//`) khi tìm MAP_NORESERVE, vì doc của paged_pool.rs nhắc
//!     tên cờ trong câu cấm. Dòng mã vẫn bị kiểm.

#![allow(dead_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::{c_int, c_void};
use std::io::{Read, Write};
use std::os::fd::AsRawFd;
use std::os::unix::process::ExitStatusExt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use mll_backend_cpu::ffi::MllTensor;
use mll_backend_cpu::paged_pool::{
    Checked, ConfigError, Operand, PoolCode, PoolError, PoolFn, PoolMemory, Role, SpanInfo, View,
    errno_code, tensor_byte_range,
};

/// Trả `Err(String)` từ hàm bao quanh khi điều kiện sai.
macro_rules! ensure {
    ($cond:expr, $($arg:tt)+) => {
        if !($cond) {
            return Err(format!($($arg)+));
        }
    };
}

const KIB: u64 = 1024;
const MIB: u64 = 1024 * 1024;
/// Cỡ trang của linux x86_64 (paged_pool: PAGE_BYTES = 4096).
const PAGE: u64 = 4096;
/// Thời hạn của tiến trình con (phía cha).
const TIMEOUT: Duration = Duration::from_secs(30);

// dtype
const F64: i32 = 1;
const F32: i32 = 2;
const I8: i32 = 7;
const BOOL: i32 = 8;
/// MLL_MAX_DIMS.
const MAX_DIMS: usize = 8;

// errno, rlimit, signal, fcntl, stat của glibc linux x86_64.
const EFBIG: i32 = 27;
const EMFILE: i32 = 24;
const RLIMIT_FSIZE: c_int = 1;
const RLIMIT_NOFILE: c_int = 7;
const RLIMIT_AS: c_int = 9;
const SIGXFSZ: c_int = 25;
const SIG_IGN: usize = 1;
const F_GETFD: c_int = 1;
const FD_CLOEXEC: c_int = 1;
/// struct stat x86_64: st_size ở byte 48 (chỉ số 6 của mảng 18 u64), st_blocks ở byte 64 (chỉ số 8).
const ST_SIZE_IDX: usize = 6;
const ST_BLOCKS_IDX: usize = 8;

/// `struct rlimit` của glibc x86_64: hai u64.
#[repr(C)]
#[derive(Clone, Copy)]
struct RLimit {
    cur: u64,
    max: u64,
}

unsafe extern "C" {
    fn getrlimit(resource: c_int, rlim: *mut RLimit) -> c_int;
    fn setrlimit(resource: c_int, rlim: *const RLimit) -> c_int;
    fn signal(signum: c_int, handler: usize) -> usize;
    fn fcntl(fd: c_int, cmd: c_int, ...) -> c_int;
    fn fstat(fd: c_int, buf: *mut u64) -> c_int;
    fn close(fd: c_int) -> c_int;
}

// ---------------------------------------------------------------------------------------------
// Bộ đếm cấp phát: chỉ đếm allocator của Rust khi COUNTING bật.
// ---------------------------------------------------------------------------------------------

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static N_ALLOC: AtomicUsize = AtomicUsize::new(0);

// SAFETY: chuyển tiếp nguyên vẹn sang System; chỉ tăng bộ đếm khi COUNTING bật.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::SeqCst) {
            N_ALLOC.fetch_add(1, Ordering::SeqCst);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

/// Chạy `f` và trả (kết quả, số lần cấp phát Rust trong lúc chạy `f`).
fn count_allocs<T>(f: impl FnOnce() -> T) -> (T, usize) {
    N_ALLOC.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    let r = f();
    COUNTING.store(false, Ordering::SeqCst);
    (r, N_ALLOC.load(Ordering::SeqCst))
}

// ---------------------------------------------------------------------------------------------
// Trợ giúp
// ---------------------------------------------------------------------------------------------

fn create_ok(len: u64) -> Result<PoolMemory, String> {
    PoolMemory::create(len)
        .map_err(|e| format!("create({}) lỗi {} {:?}", len, e.code().as_str(), e))
}

/// create phải lỗi; trả lỗi để kiểm tiếp.
fn expect_create_err(len: u64) -> Result<PoolError, String> {
    match PoolMemory::create(len) {
        Ok(_) => Err(format!("create({}) phải lỗi, được Ok", len)),
        Err(e) => Ok(e),
    }
}

fn map_ok(pool: &mut PoolMemory, file_off: u64, len: u64) -> Result<View, String> {
    pool.map_view(file_off, len).map_err(|e| {
        format!(
            "map_view({}, {}) lỗi {} {:?}",
            file_off,
            len,
            e.code().as_str(),
            e
        )
    })
}

/// map_view phải lỗi; trả lỗi để kiểm tiếp.
fn expect_map_err(pool: &mut PoolMemory, file_off: u64, len: u64) -> Result<PoolError, String> {
    match pool.map_view(file_off, len) {
        Ok(v) => Err(format!(
            "map_view({}, {}) phải lỗi, được Ok vaddr {:#x}",
            file_off, len, v.vaddr
        )),
        Err(e) => Ok(e),
    }
}

/// map_view phải lỗi cấu hình (X-0215) với đúng một mẫu biến thể; views().len() không đổi.
fn expect_cfg(
    pool: &mut PoolMemory,
    file_off: u64,
    len: u64,
    want: &str,
    pat: impl Fn(&PoolError) -> bool,
) -> Result<(), String> {
    let n0 = pool.views().len();
    let e = expect_map_err(pool, file_off, len)?;
    ensure!(
        pat(&e),
        "map_view({}, {}): {:?}, cần {}",
        file_off,
        len,
        e,
        want
    );
    ensure!(
        e.code() == PoolCode::X0215,
        "map_view({}, {}): mã {}, cần X-0215",
        file_off,
        len,
        e.code().as_str()
    );
    ensure!(
        pool.views().len() == n0,
        "map_view({}, {}): views().len() đổi từ {} thành {} sau lỗi",
        file_off,
        len,
        n0,
        pool.views().len()
    );
    Ok(())
}

/// Pool 64 KiB: views()[0] phủ cả pool; views()[1] = file [0, 16 KiB); views()[2] = file [16 KiB, 32 KiB).
fn alias_pool() -> Result<PoolMemory, String> {
    let mut pool = create_ok(64 * KIB)?;
    map_ok(&mut pool, 0, 16 * KIB)?;
    map_ok(&mut pool, 16 * KIB, 16 * KIB)?;
    ensure!(
        pool.views().len() == 3,
        "alias_pool: views().len() = {}, cần 3",
        pool.views().len()
    );
    Ok(pool)
}

/// Con trỏ tới byte `off` của view `v`; không đọc, không ghi.
fn at(v: &View, off: usize) -> *mut c_void {
    // SAFETY: pool còn sống tại mọi điểm gọi trong ca test (biến cục bộ sống tới cuối ca); off nằm trong view theo từng ca.
    unsafe { v.as_mut_ptr() }.wrapping_add(off).cast()
}

/// Descriptor với shape và stride cho trước (ndim = độ dài shape, không quá 8).
fn tensor_nd(data: *mut c_void, dtype: i32, shape: &[i64], stride: &[i64]) -> MllTensor {
    let mut sh = [0i64; MAX_DIMS];
    let mut st = [0i64; MAX_DIMS];
    sh[..shape.len()].copy_from_slice(shape);
    st[..stride.len()].copy_from_slice(stride);
    MllTensor {
        data,
        dtype,
        ndim: shape.len() as i32,
        shape: sh,
        stride: st,
    }
}

/// check_call phải lỗi với mã cho trước; trả lỗi để kiểm tiếp.
fn expect_x(r: Result<Checked, PoolError>, want: PoolCode, ctx: &str) -> Result<PoolError, String> {
    match r {
        Ok(c) => Err(format!(
            "{}: mong {}, được Ok(in_pool = {})",
            ctx,
            want.as_str(),
            c.in_pool
        )),
        Err(e) if e.code() == want => Ok(e),
        Err(e) => Err(format!(
            "{}: mong {}, được {} {:?}",
            ctx,
            want.as_str(),
            e.code().as_str(),
            e
        )),
    }
}

/// check_call phải Ok.
fn expect_ok(r: Result<Checked, PoolError>, ctx: &str) -> Result<Checked, String> {
    r.map_err(|e| format!("{}: mong Ok, được {} {:?}", ctx, e.code().as_str(), e))
}

/// Descriptor đơn lẻ phải bị từ chối với mã kernel `status` (X-0215, PoolError::Descriptor).
fn expect_desc(pool: &PoolMemory, t: &MllTensor, status: i32, ctx: &str) -> Result<(), String> {
    let ops = [Operand {
        role: Role::In,
        desc: t,
    }];
    let e = expect_x(
        pool.check_call(&ops, std::ptr::null(), 0),
        PoolCode::X0215,
        ctx,
    )?;
    ensure!(
        matches!(e, PoolError::Descriptor { status: s, .. } if s == status),
        "{}: {:?}, cần Descriptor với status {}",
        ctx,
        e,
        status
    );
    Ok(())
}

fn range_ok(t: &MllTensor, ctx: &str) -> Result<(usize, usize), String> {
    tensor_byte_range(t).map_err(|s| format!("{}: Err({}), cần Ok", ctx, s))
}

fn range_err(t: &MllTensor, want: i32, ctx: &str) -> Result<(), String> {
    match tensor_byte_range(t) {
        Ok(r) => Err(format!("{}: Ok({}, {}), cần Err({})", ctx, r.0, r.1, want)),
        Err(s) if s == want => Ok(()),
        Err(s) => Err(format!("{}: Err({}), cần Err({})", ctx, s, want)),
    }
}

fn getrlimit_get(res: c_int) -> Result<RLimit, String> {
    let mut r = RLimit { cur: 0, max: 0 };
    // SAFETY: r là biến cục bộ đúng bố cục struct rlimit (hai u64 trên glibc x86_64).
    let rc = unsafe { getrlimit(res, &mut r) };
    if rc != 0 {
        return Err(format!("getrlimit({}) rc = {}", res, rc));
    }
    Ok(r)
}

/// Đặt giới hạn mềm `cur` và giới hạn cứng `max`.
fn setrlimit_set(res: c_int, cur: u64, max: u64) -> Result<(), String> {
    let r = RLimit { cur, max };
    // SAFETY: r là biến cục bộ đúng bố cục struct rlimit.
    let rc = unsafe { setrlimit(res, &r) };
    if rc != 0 {
        return Err(format!("setrlimit({}, {}) rc = {}", res, cur, rc));
    }
    Ok(())
}

/// Số mục trong /proc/self/fd (kể cả fd của chính lệnh đọc; hai lần đo cùng cách đếm).
fn fd_count() -> Result<usize, String> {
    let rd = std::fs::read_dir("/proc/self/fd").map_err(|e| format!("đọc /proc/self/fd: {}", e))?;
    Ok(rd.count())
}

/// Số dòng trong /proc/self/maps chứa tên memfd của pool.
fn pool_lines() -> Result<usize, String> {
    let text = std::fs::read_to_string("/proc/self/maps")
        .map_err(|e| format!("đọc /proc/self/maps: {}", e))?;
    Ok(text
        .lines()
        .filter(|l| l.contains("memfd:mll-kv-pool"))
        .count())
}

/// VmSize (kB) trong /proc/self/status.
fn vmsize_kb() -> Result<u64, String> {
    let text = std::fs::read_to_string("/proc/self/status")
        .map_err(|e| format!("đọc /proc/self/status: {}", e))?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("VmSize:") {
            let tok = rest
                .split_whitespace()
                .next()
                .ok_or_else(|| "VmSize không có giá trị".to_string())?;
            return tok
                .parse::<u64>()
                .map_err(|e| format!("parse VmSize: {}", e));
        }
    }
    Err("không thấy VmSize trong /proc/self/status".to_string())
}

/// Dòng tiêu đề smaps có dạng "start-end perms ...": token đầu có '-' và không có ':'.
fn is_smaps_header(line: &str) -> bool {
    match line.split_whitespace().next() {
        Some(tok) => tok.contains('-') && !tok.contains(':'),
        None => false,
    }
}

/// Mục smaps có địa chỉ đầu `start`: trả (dòng tiêu đề, dòng VmFlags của mục).
fn smaps_entry(text: &str, start: u64) -> Option<(&str, Option<&str>)> {
    let lines: Vec<&str> = text.lines().collect();
    for i in 0..lines.len() {
        if !is_smaps_header(lines[i]) {
            continue;
        }
        let start_tok = match lines[i]
            .split_whitespace()
            .next()
            .and_then(|t| t.split_once('-'))
        {
            Some((a, _)) => a,
            None => continue,
        };
        match u64::from_str_radix(start_tok, 16) {
            Ok(x) if x == start => {}
            _ => continue,
        }
        let mut flags = None;
        let mut j = i + 1;
        while j < lines.len() && !is_smaps_header(lines[j]) {
            if lines[j].starts_with("VmFlags:") {
                flags = Some(lines[j]);
            }
            j += 1;
        }
        return Some((lines[i], flags));
    }
    None
}

// ---------------------------------------------------------------------------------------------
// Ca 1–3
// ---------------------------------------------------------------------------------------------

/// P1: create(1 MiB) thành công; view v0 đúng; byte 0, mọi 4096·k và len−1 bằng 0; ghi rồi đọc lại được.
fn case_p1() -> Result<(), String> {
    let pool = create_ok(MIB)?;
    ensure!(
        pool.views().len() == 1,
        "views().len() = {}, cần 1",
        pool.views().len()
    );
    let v0 = &pool.views()[0];
    ensure!(v0.file_off == 0, "v0.file_off = {}, cần 0", v0.file_off);
    ensure!(v0.len == MIB as usize, "v0.len = {}, cần 1 MiB", v0.len);
    ensure!(
        v0.memfd >= 0 && v0.memfd == pool.memfd().as_raw_fd(),
        "v0.memfd = {}, memfd() = {}",
        v0.memfd,
        pool.memfd().as_raw_fd()
    );
    ensure!(
        v0.vaddr != 0 && v0.vaddr % 4096 == 0,
        "v0.vaddr = {:#x}, cần khác 0 và chia hết 4096",
        v0.vaddr
    );
    ensure!(
        pool.file_len() == MIB,
        "file_len() = {}, cần 1 MiB",
        pool.file_len()
    );
    // SAFETY: v0 là view còn sống của pool trong ca này.
    let base = unsafe { v0.as_mut_ptr() };
    let mut offs: Vec<usize> = (0..(MIB as usize / 4096)).map(|k| k * 4096).collect();
    offs.push(MIB as usize - 1);
    for off in offs {
        // SAFETY: base..base+1 MiB là view v0 của pool còn sống trong hàm này; off < 1 MiB.
        let b = unsafe { std::ptr::read_volatile(base.add(off)) };
        ensure!(b == 0, "byte tại {} = {:#x}, cần 0 (memfd mới)", off, b);
    }
    // SAFETY: như trên; offset 12345 < 1 MiB.
    unsafe { std::ptr::write_volatile(base.add(12345), 0xA5) };
    // SAFETY: như trên; cùng offset.
    let back = unsafe { std::ptr::read_volatile(base.add(12345)) };
    ensure!(back == 0xA5, "đọc lại {:#x}, cần 0xa5", back);
    Ok(())
}

/// P2: memfd có FD_CLOEXEC; st_size = 16 MiB; st_blocks cấp đủ trước khi chạm trang;
/// mục smaps của view v0 là ánh xạ chia sẻ memfd, không có MAP_NORESERVE (cờ nr).
fn case_p2() -> Result<(), String> {
    let pool = create_ok(16 * MIB)?;
    let fd = pool.memfd().as_raw_fd();
    // SAFETY: fcntl với F_GETFD không đọc bộ nhớ của chương trình; fd là descriptor còn mở của pool.
    let flags = unsafe { fcntl(fd, F_GETFD) };
    ensure!(
        flags >= 0 && (flags & FD_CLOEXEC) != 0,
        "F_GETFD = {}, cần bit FD_CLOEXEC",
        flags
    );
    let mut st = [0u64; 18];
    // SAFETY: st có 144 byte, đúng sizeof(struct stat) của x86_64 glibc; fd hợp lệ.
    let rc = unsafe { fstat(fd, st.as_mut_ptr()) };
    ensure!(rc == 0, "fstat rc = {}", rc);
    let st_size = st[ST_SIZE_IDX] as i64;
    let st_blocks = st[ST_BLOCKS_IDX] as i64;
    ensure!(
        st_size == (16 * MIB) as i64,
        "st_size = {}, cần 16 MiB",
        st_size
    );
    ensure!(
        st_blocks >= 0 && (st_blocks as u64) * 512 >= 16 * MIB,
        "st_blocks = {}, cần st_blocks * 512 >= 16 MiB",
        st_blocks
    );
    let v0 = &pool.views()[0];
    let text = std::fs::read_to_string("/proc/self/smaps")
        .map_err(|e| format!("đọc /proc/self/smaps: {}", e))?;
    let (header, flags_line) = match smaps_entry(&text, v0.vaddr as u64) {
        Some(x) => x,
        None => return Err(format!("không có mục smaps bắt đầu tại {:#x}", v0.vaddr)),
    };
    let toks: Vec<&str> = header.split_whitespace().collect();
    ensure!(
        toks.get(1) == Some(&"rw-s"),
        "perms dòng đầu = {:?}, cần rw-s",
        toks.get(1)
    );
    ensure!(
        header.contains("memfd:mll-kv-pool"),
        "dòng đầu không có memfd:mll-kv-pool: {}",
        header
    );
    let flags_line = match flags_line {
        Some(f) => f,
        None => return Err("mục smaps không có dòng VmFlags".to_string()),
    };
    let fl: Vec<&str> = flags_line.split_whitespace().collect();
    ensure!(fl.contains(&"sh"), "VmFlags không có sh: {}", flags_line);
    ensure!(
        !fl.contains(&"nr"),
        "VmFlags có nr (MAP_NORESERVE): {}",
        flags_line
    );
    Ok(())
}

/// P3: len sai cấu hình → X-0215 (ZeroLen, UnalignedLen); len > MAX_POOL_BYTES → R-0111, errno EFBIG,
/// func ftruncate; không rò fd.
fn case_p3() -> Result<(), String> {
    let fd0 = fd_count()?;
    let e = expect_create_err(0)?;
    ensure!(
        matches!(e, PoolError::Config(ConfigError::ZeroLen)),
        "create(0): {:?}, cần Config ZeroLen",
        e
    );
    ensure!(
        e.code() == PoolCode::X0215,
        "create(0): mã {}",
        e.code().as_str()
    );
    let e = expect_create_err(4097)?;
    ensure!(
        matches!(
            e,
            PoolError::Config(ConfigError::UnalignedLen { len: 4097 })
        ),
        "create(4097): {:?}, cần Config UnalignedLen 4097",
        e
    );
    ensure!(
        e.code() == PoolCode::X0215,
        "create(4097): mã {}",
        e.code().as_str()
    );
    let e = expect_create_err(u64::MAX)?;
    ensure!(
        matches!(e, PoolError::Config(ConfigError::UnalignedLen { .. })),
        "create(u64::MAX): {:?}, cần Config UnalignedLen",
        e
    );
    ensure!(
        e.code() == PoolCode::X0215,
        "create(u64::MAX): mã {}",
        e.code().as_str()
    );
    let big = 1u64 << 63;
    let e = expect_create_err(big)?;
    ensure!(
        matches!(e, PoolError::FileTooLarge { len } if len == big),
        "create(2^63): {:?}, cần FileTooLarge 2^63",
        e
    );
    ensure!(
        e.code() == PoolCode::R0111,
        "create(2^63): mã {}, cần R-0111",
        e.code().as_str()
    );
    ensure!(
        e.errno() == Some(EFBIG),
        "create(2^63): errno {:?}, cần Some(27)",
        e.errno()
    );
    ensure!(
        matches!(e.func(), Some(PoolFn::Ftruncate)),
        "create(2^63): func {:?}, cần Some(Ftruncate)",
        e.func()
    );
    let fd1 = fd_count()?;
    ensure!(fd1 == fd0, "số fd {} sau, {} trước", fd1, fd0);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Ca 4–6: rlimit, chạy trong tiến trình con
// ---------------------------------------------------------------------------------------------

/// P4 (tiến trình con): RLIMIT_FSIZE mềm = 1 MiB. create(2 MiB) → FileSizeLimit R-0111 errno EFBIG, không
/// gọi ftruncate; create(1 MiB) → Ok. SIGXFSZ bị bỏ qua để con không chết vì signal.
fn case_p4() -> Result<(), String> {
    // SAFETY: signal chỉ đổi disposition của SIGXFSZ sang SIG_IGN; không đọc bộ nhớ của chương trình.
    unsafe { signal(SIGXFSZ, SIG_IGN) };
    let old = getrlimit_get(RLIMIT_FSIZE)?;
    setrlimit_set(RLIMIT_FSIZE, MIB, old.max)?;
    let e = expect_create_err(2 * MIB)?;
    ensure!(
        matches!(e, PoolError::FileSizeLimit { len, rlim_cur } if len == 2 * MIB && rlim_cur == MIB),
        "create(2 MiB): {:?}, cần FileSizeLimit với len 2 MiB và rlim_cur 1 MiB",
        e
    );
    ensure!(
        e.code() == PoolCode::R0111,
        "create(2 MiB): mã {}, cần R-0111",
        e.code().as_str()
    );
    ensure!(
        e.errno() == Some(EFBIG),
        "create(2 MiB): errno {:?}, cần Some(27)",
        e.errno()
    );
    let p = create_ok(MIB)?;
    drop(p);
    Ok(())
}

/// P5 (tiến trình con): RLIMIT_NOFILE mềm = 0. create(1 MiB) → Sys MemfdCreate errno 24 (EMFILE), R-0111.
fn case_p5() -> Result<(), String> {
    let old = getrlimit_get(RLIMIT_NOFILE)?;
    setrlimit_set(RLIMIT_NOFILE, 0, old.max)?;
    let e = expect_create_err(MIB)?;
    ensure!(
        matches!(
            e,
            PoolError::Sys {
                func: PoolFn::MemfdCreate,
                errno: 24
            }
        ),
        "create(1 MiB): {:?}, cần Sys MemfdCreate errno 24",
        e
    );
    ensure!(
        e.code() == PoolCode::R0111,
        "create(1 MiB): mã {}, cần R-0111",
        e.code().as_str()
    );
    Ok(())
}

/// P6 (tiến trình con): RLIMIT_AS mềm = VmSize + 8 MiB. create(64 MiB) → Sys Mmap errno 12 (ENOMEM), R-0111;
/// số fd sau bằng trước (memfd đã đóng).
fn case_p6() -> Result<(), String> {
    let fd0 = fd_count()?;
    let vm_kb = vmsize_kb()?;
    let old = getrlimit_get(RLIMIT_AS)?;
    setrlimit_set(RLIMIT_AS, vm_kb * 1024 + 8 * MIB, old.max)?;
    let e = expect_create_err(64 * MIB)?;
    ensure!(
        matches!(
            e,
            PoolError::Sys {
                func: PoolFn::Mmap,
                errno: 12
            }
        ),
        "create(64 MiB): {:?}, cần Sys Mmap errno 12",
        e
    );
    ensure!(
        e.code() == PoolCode::R0111,
        "create(64 MiB): mã {}, cần R-0111",
        e.code().as_str()
    );
    let fd1 = fd_count()?;
    ensure!(fd1 == fd0, "số fd {} sau, {} trước", fd1, fd0);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Ca 7 và các biến thể alias (P7a–P7m, 5a)
// ---------------------------------------------------------------------------------------------

/// P7 (thiết lập): có ba view; v1 khác v0 về địa chỉ; ghi qua v1 thì đọc được qua v0 (cùng byte vật lý).
fn case_p7() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let v1 = &pool.views()[1];
    let v2 = &pool.views()[2];
    ensure!(
        v1.vaddr != v0.vaddr,
        "v1.vaddr trùng v0.vaddr = {:#x}",
        v0.vaddr
    );
    ensure!(
        v1.file_off == 0 && v1.len == (16 * KIB) as usize,
        "v1: file_off {}, len {}",
        v1.file_off,
        v1.len
    );
    ensure!(
        v2.file_off == 16 * KIB && v2.len == (16 * KIB) as usize,
        "v2: file_off {}, len {}",
        v2.file_off,
        v2.len
    );
    // SAFETY: v1 là view còn sống của pool; offset 100 < 16 KiB.
    unsafe { std::ptr::write_volatile(v1.as_mut_ptr().wrapping_add(100), 0x5A) };
    // SAFETY: v0 phủ cả pool; offset 100 < 64 KiB.
    let got = unsafe { std::ptr::read_volatile(v0.as_mut_ptr().wrapping_add(100)) };
    ensure!(got == 0x5A, "đọc qua v0+100 ra {:#x}, cần 0x5a", got);
    Ok(())
}

/// P7a: out f32[1024] tại v0+0 và in f32[1024] tại v1+0 cùng trang vật lý → X-0230, Overlap không cùng view.
fn case_p7a() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let v1 = &pool.views()[1];
    let out = tensor_nd(at(v0, 0), F32, &[1024], &[1]);
    let inp = tensor_nd(at(v1, 0), F32, &[1024], &[1]);
    let ops = [
        Operand {
            role: Role::Out,
            desc: &out,
        },
        Operand {
            role: Role::In,
            desc: &inp,
        },
    ];
    let e = expect_x(
        pool.check_call(&ops, std::ptr::null(), 0),
        PoolCode::X0230,
        "P7a",
    )?;
    let want = PoolError::Overlap {
        first: SpanInfo {
            index: 0,
            role: Role::Out,
            view: 0,
            file_lo: 0,
            file_hi: 4096,
        },
        second: SpanInfo {
            index: 1,
            role: Role::In,
            view: 1,
            file_lo: 0,
            file_hi: 4096,
        },
        same_view: false,
    };
    ensure!(e == want, "P7a: {:?}, cần {:?}", e, want);
    Ok(())
}

/// P7b: out tại v0+0 và in f32[1024] tại v1+4096 (file [4096, 8192)) không giao nhau → Ok, in_pool = 0b11.
fn case_p7b() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let v1 = &pool.views()[1];
    let out = tensor_nd(at(v0, 0), F32, &[1024], &[1]);
    let inp = tensor_nd(at(v1, 4096), F32, &[1024], &[1]);
    let ops = [
        Operand {
            role: Role::Out,
            desc: &out,
        },
        Operand {
            role: Role::In,
            desc: &inp,
        },
    ];
    let c = expect_ok(pool.check_call(&ops, std::ptr::null(), 0), "P7b")?;
    ensure!(
        c.in_pool == 0b11,
        "P7b: in_pool = {:#b}, cần 0b11",
        c.in_pool
    );
    Ok(())
}

/// P7c: out f32[1024] tại v0+0; in i8[1] tại v1+4095 chồng byte cuối của out → X-0230; rồi in i8[1] tại
/// v1+4096 (sau out) → Ok.
fn case_p7c() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let v1 = &pool.views()[1];
    let out = tensor_nd(at(v0, 0), F32, &[1024], &[1]);
    let i1 = tensor_nd(at(v1, 4095), I8, &[1], &[1]);
    let ops1 = [
        Operand {
            role: Role::Out,
            desc: &out,
        },
        Operand {
            role: Role::In,
            desc: &i1,
        },
    ];
    expect_x(
        pool.check_call(&ops1, std::ptr::null(), 0),
        PoolCode::X0230,
        "P7c (chồng byte 4095)",
    )?;
    let i2 = tensor_nd(at(v1, 4096), I8, &[1], &[1]);
    let ops2 = [
        Operand {
            role: Role::Out,
            desc: &out,
        },
        Operand {
            role: Role::In,
            desc: &i2,
        },
    ];
    expect_ok(
        pool.check_call(&ops2, std::ptr::null(), 0),
        "P7c (sát biên 4096)",
    )?;
    Ok(())
}

/// P7d: hai input f32[1024] tại v0+0 và v1+0 (chồng nhau, đều chỉ đọc) → Ok (module ghi nhận In–In được).
fn case_p7d() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let v1 = &pool.views()[1];
    let a = tensor_nd(at(v0, 0), F32, &[1024], &[1]);
    let b = tensor_nd(at(v1, 0), F32, &[1024], &[1]);
    let ops = [
        Operand {
            role: Role::In,
            desc: &a,
        },
        Operand {
            role: Role::In,
            desc: &b,
        },
    ];
    expect_ok(pool.check_call(&ops, std::ptr::null(), 0), "P7d")?;
    Ok(())
}

/// P7e: inout tại v0+0 với in tại v1+0 → X-0230; out tại v0+0 với out tại v1+0 → X-0230.
fn case_p7e() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let v1 = &pool.views()[1];
    let io = tensor_nd(at(v0, 0), F32, &[1024], &[1]);
    let i = tensor_nd(at(v1, 0), F32, &[1024], &[1]);
    let ops1 = [
        Operand {
            role: Role::InOut,
            desc: &io,
        },
        Operand {
            role: Role::In,
            desc: &i,
        },
    ];
    expect_x(
        pool.check_call(&ops1, std::ptr::null(), 0),
        PoolCode::X0230,
        "P7e (inout với in)",
    )?;
    let o1 = tensor_nd(at(v0, 0), F32, &[1024], &[1]);
    let o2 = tensor_nd(at(v1, 0), F32, &[1024], &[1]);
    let ops2 = [
        Operand {
            role: Role::Out,
            desc: &o1,
        },
        Operand {
            role: Role::Out,
            desc: &o2,
        },
    ];
    expect_x(
        pool.check_call(&ops2, std::ptr::null(), 0),
        PoolCode::X0230,
        "P7e (out với out)",
    )?;
    Ok(())
}

/// P7f: out f32[1024] tại v0+0 và in f32[1024] tại v0+2048 trong cùng một view → X-0230, same_view true.
fn case_p7f() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let out = tensor_nd(at(v0, 0), F32, &[1024], &[1]);
    let inp = tensor_nd(at(v0, 2048), F32, &[1024], &[1]);
    let ops = [
        Operand {
            role: Role::Out,
            desc: &out,
        },
        Operand {
            role: Role::In,
            desc: &inp,
        },
    ];
    let e = expect_x(
        pool.check_call(&ops, std::ptr::null(), 0),
        PoolCode::X0230,
        "P7f",
    )?;
    ensure!(
        matches!(
            e,
            PoolError::Overlap {
                same_view: true,
                ..
            }
        ),
        "P7f: {:?}, cần Overlap với same_view true",
        e
    );
    Ok(())
}

/// P7g: out tại v0+0 và in f32[1024] nằm trong Vec<f32> (ngoài pool) → Ok, in_pool = 0b01.
fn case_p7g() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let out = tensor_nd(at(v0, 0), F32, &[1024], &[1]);
    let heap: Vec<f32> = vec![0.0; 1024];
    let inp = tensor_nd(heap.as_ptr() as *mut c_void, F32, &[1024], &[1]);
    let ops = [
        Operand {
            role: Role::Out,
            desc: &out,
        },
        Operand {
            role: Role::In,
            desc: &inp,
        },
    ];
    let c = expect_ok(pool.check_call(&ops, std::ptr::null(), 0), "P7g")?;
    ensure!(
        c.in_pool == 0b01,
        "P7g: in_pool = {:#b}, cần 0b01",
        c.in_pool
    );
    Ok(())
}

/// P7h: in f32[2] tại v0+65532 vắt qua biên cuối của view → X-0230, Straddle index 0 role In.
fn case_p7h() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let inp = tensor_nd(at(v0, 65532), F32, &[2], &[1]);
    let ops = [Operand {
        role: Role::In,
        desc: &inp,
    }];
    let e = expect_x(
        pool.check_call(&ops, std::ptr::null(), 0),
        PoolCode::X0230,
        "P7h",
    )?;
    ensure!(
        matches!(
            e,
            PoolError::Straddle {
                index: 0,
                role: Role::In,
                ..
            }
        ),
        "P7h: {:?}, cần Straddle index 0 role In",
        e
    );
    Ok(())
}

/// P7i: in f32[1024] tại v0+0 với ws = v1+0, ws_bytes = 64 → X-0230 (Overlap, second là ws, index 1).
/// Sau đó ws = NULL → Ok; rồi ws = v1+0 với ws_bytes = 0 → Ok.
fn case_p7i() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let v1 = &pool.views()[1];
    let inp = tensor_nd(at(v0, 0), F32, &[1024], &[1]);
    let ops = [Operand {
        role: Role::In,
        desc: &inp,
    }];
    // SAFETY: v1 là view còn sống của pool trong ca này.
    let ws = unsafe { v1.as_mut_ptr() } as *const c_void;
    let e = expect_x(
        pool.check_call(&ops, ws, 64),
        PoolCode::X0230,
        "P7i (ws = v1, 64 byte)",
    )?;
    ensure!(
        matches!(e, PoolError::Overlap { second, .. } if second.index == 1 && matches!(second.role, Role::Ws)),
        "P7i: {:?}, cần Overlap với second.index 1 và second.role Ws",
        e
    );
    expect_ok(pool.check_call(&ops, std::ptr::null(), 64), "P7i (ws NULL)")?;
    expect_ok(pool.check_call(&ops, ws, 0), "P7i (ws_bytes = 0)")?;
    Ok(())
}

/// P7j: descriptor sai bị từ chối trước syscall với status 2 (ndim 9), 3 (stride âm), 1 (dtype 0),
/// 2 (tràn khi tính khoảng); đều X-0215.
fn case_p7j() -> Result<(), String> {
    let pool = alias_pool()?;
    let d = at(&pool.views()[0], 0);
    let t_ndim9 = MllTensor {
        data: d,
        dtype: F32,
        ndim: 9,
        shape: [2, 0, 0, 0, 0, 0, 0, 0],
        stride: [1, 0, 0, 0, 0, 0, 0, 0],
    };
    expect_desc(&pool, &t_ndim9, 2, "P7j ndim 9")?;
    let t_neg = tensor_nd(d, F32, &[2], &[-1]);
    expect_desc(&pool, &t_neg, 3, "P7j stride -1")?;
    let t_dt0 = tensor_nd(d, 0, &[2], &[1]);
    expect_desc(&pool, &t_dt0, 1, "P7j dtype 0")?;
    let t_ovf = tensor_nd(d, F32, &[3], &[1i64 << 62]);
    expect_desc(&pool, &t_ovf, 2, "P7j tràn stride 2^62")?;
    Ok(())
}

/// P7k: out f32[1024] tại v0+0 và in shape [0] tại v1+0 (rỗng) → Ok.
fn case_p7k() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let v1 = &pool.views()[1];
    let out = tensor_nd(at(v0, 0), F32, &[1024], &[1]);
    let empty = tensor_nd(at(v1, 0), F32, &[0], &[1]);
    let ops = [
        Operand {
            role: Role::Out,
            desc: &out,
        },
        Operand {
            role: Role::In,
            desc: &empty,
        },
    ];
    expect_ok(pool.check_call(&ops, std::ptr::null(), 0), "P7k")?;
    Ok(())
}

/// P7l: 17 toán hạng hợp lệ → X-0215 TooManyOperands got 17; ops rỗng với ws = (usize::MAX − 10) và
/// ws_bytes = 100 → X-0215 Workspace bytes 100.
fn case_p7l() -> Result<(), String> {
    let pool = alias_pool()?;
    let bufs: Vec<Vec<f32>> = (0..17).map(|_| vec![0.0f32; 1]).collect();
    let ts: Vec<MllTensor> = bufs
        .iter()
        .map(|b| tensor_nd(b.as_ptr() as *mut c_void, F32, &[1], &[1]))
        .collect();
    let ops: Vec<Operand> = ts
        .iter()
        .map(|t| Operand {
            role: Role::In,
            desc: t,
        })
        .collect();
    let e = expect_x(
        pool.check_call(&ops, std::ptr::null(), 0),
        PoolCode::X0215,
        "P7l (17 toán hạng)",
    )?;
    ensure!(
        matches!(
            e,
            PoolError::Config(ConfigError::TooManyOperands { got: 17 })
        ),
        "P7l: {:?}, cần TooManyOperands got 17",
        e
    );
    let e2 = expect_x(
        pool.check_call(&[], (usize::MAX - 10) as *const c_void, 100),
        PoolCode::X0215,
        "P7l (ws tràn)",
    )?;
    ensure!(
        matches!(e2, PoolError::Workspace { bytes: 100, .. }),
        "P7l: {:?}, cần Workspace bytes 100",
        e2
    );
    Ok(())
}

/// P7m: out f32[1024] tại v0+16384 và in f32[1024] tại v2+0; cả hai file [16384, 20480) → X-0230.
fn case_p7m() -> Result<(), String> {
    let pool = alias_pool()?;
    let v0 = &pool.views()[0];
    let v2 = &pool.views()[2];
    let out = tensor_nd(at(v0, 16384), F32, &[1024], &[1]);
    let inp = tensor_nd(at(v2, 0), F32, &[1024], &[1]);
    let ops = [
        Operand {
            role: Role::Out,
            desc: &out,
        },
        Operand {
            role: Role::In,
            desc: &inp,
        },
    ];
    let e = expect_x(
        pool.check_call(&ops, std::ptr::null(), 0),
        PoolCode::X0230,
        "P7m",
    )?;
    ensure!(
        matches!(
            e,
            PoolError::Overlap { first, second, same_view: false }
                if first.file_lo == 16384
                    && first.file_hi == 20480
                    && second.file_lo == 16384
                    && second.file_hi == 20480
        ),
        "P7m: {:?}, cần Overlap với cả hai khoảng [16384, 20480)",
        e
    );
    Ok(())
}

/// 5a: một trang memfd map hai lần (V1 và V2 cùng file [0, 4096)); out ở V1 và in (q) ở V2 → X-0230,
/// Overlap khác view, view 1 và view 2. Không gọi kernel.
fn case_5a() -> Result<(), String> {
    let mut pool = create_ok(64 * KIB)?;
    let v1 = map_ok(&mut pool, 0, PAGE)?;
    let v2 = map_ok(&mut pool, 0, PAGE)?;
    ensure!(
        pool.views().len() == 3,
        "views().len() = {}, cần 3",
        pool.views().len()
    );
    let out = tensor_nd(at(&v1, 0), F32, &[1024], &[1]);
    let q = tensor_nd(at(&v2, 0), F32, &[1024], &[1]);
    let ops = [
        Operand {
            role: Role::Out,
            desc: &out,
        },
        Operand {
            role: Role::In,
            desc: &q,
        },
    ];
    let e = expect_x(
        pool.check_call(&ops, std::ptr::null(), 0),
        PoolCode::X0230,
        "5a",
    )?;
    ensure!(
        matches!(e, PoolError::Overlap { first, second, same_view: false } if first.view == 1 && second.view == 2),
        "5a: {:?}, cần Overlap khác view với view 1 và view 2",
        e
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Ca 8–14
// ---------------------------------------------------------------------------------------------

/// P8: map_view sai → X-0215 đúng biến thể; views().len() không đổi sau mỗi lỗi; bảng view đầy (8) → ViewTableFull.
fn case_p8() -> Result<(), String> {
    let mut pool = create_ok(64 * KIB)?;
    expect_cfg(&mut pool, 4097, PAGE, "UnalignedOffset", |e| {
        matches!(e, PoolError::Config(ConfigError::UnalignedOffset { .. }))
    })?;
    expect_cfg(&mut pool, 0, 0, "ZeroLen", |e| {
        matches!(e, PoolError::Config(ConfigError::ZeroLen))
    })?;
    expect_cfg(&mut pool, 0, 100, "UnalignedLen", |e| {
        matches!(e, PoolError::Config(ConfigError::UnalignedLen { .. }))
    })?;
    expect_cfg(&mut pool, 61440, 8192, "ViewOutOfFile", |e| {
        matches!(e, PoolError::Config(ConfigError::ViewOutOfFile { .. }))
    })?;
    expect_cfg(&mut pool, !4095, PAGE, "ViewOutOfFile", |e| {
        matches!(e, PoolError::Config(ConfigError::ViewOutOfFile { .. }))
    })?;
    ensure!(
        pool.views().len() == 1,
        "sau các lỗi: views().len() = {}, cần 1",
        pool.views().len()
    );
    for _ in 0..7 {
        map_ok(&mut pool, 0, PAGE)?;
    }
    ensure!(
        pool.views().len() == 8,
        "sau 7 map_view: views().len() = {}, cần 8",
        pool.views().len()
    );
    expect_cfg(&mut pool, 0, PAGE, "ViewTableFull", |e| {
        matches!(e, PoolError::Config(ConfigError::ViewTableFull))
    })?;
    Ok(())
}

/// P9: ánh xạ errno sang mã, hai hàng "(pool, memfd)": 12, 24, 23, 27, 28, 1, 13, 38,
/// 11, 4, 5, 95 và errno lạ 0, −1 → R-0111; EINVAL (22), EBADF (9), EFAULT (14) → X-0215:
/// backend tự truyền tham số sai cho syscall, không phải thiếu tài nguyên.
fn case_p9() -> Result<(), String> {
    for e in [12, 24, 23, 27, 28] {
        ensure!(
            errno_code(e) == PoolCode::R0111,
            "errno {} cần R-0111, được {}",
            e,
            errno_code(e).as_str()
        );
    }
    for e in [1, 13, 38, 11, 4, 5, 95] {
        ensure!(
            errno_code(e) == PoolCode::R0111,
            "errno {} cần R-0111, được {}",
            e,
            errno_code(e).as_str()
        );
    }
    for e in [0, -1] {
        ensure!(
            errno_code(e) == PoolCode::R0111,
            "errno {} cần R-0111, được {}",
            e,
            errno_code(e).as_str()
        );
    }
    for e in [22, 9, 14] {
        ensure!(
            errno_code(e) == PoolCode::X0215,
            "errno {} cần X-0215, được {}",
            e,
            errno_code(e).as_str()
        );
    }
    Ok(())
}

/// P10: tensor_byte_range với data giả 0x1000 (không đọc bộ nhớ). Dương: hi − lo = 24, 24, 8; shape [4,0]
/// cho lo = hi = 0x1000; i8[5] stride 0 cho 1; bool[2,2] stride [0,1] cho 2. Lỗi: Err 2, 2, 2, 3, 1, 1, 2, 2.
fn case_p10() -> Result<(), String> {
    let d = 0x1000usize as *mut c_void;

    let t = tensor_nd(d, F32, &[2, 3], &[3, 1]);
    let (lo, hi) = range_ok(&t, "P10 f32[2,3] stride [3,1]")?;
    ensure!(
        lo == 0x1000 && hi - lo == 24,
        "P10 f32[2,3] stride [3,1]: lo {:#x}, hi {:#x}, cần hi − lo = 24",
        lo,
        hi
    );

    let t = tensor_nd(d, F32, &[2, 3], &[1, 2]);
    let (lo, hi) = range_ok(&t, "P10 f32[2,3] stride [1,2]")?;
    ensure!(
        lo == 0x1000 && hi - lo == 24,
        "P10 f32[2,3] stride [1,2]: lo {:#x}, hi {:#x}, cần hi − lo = 24",
        lo,
        hi
    );

    let t = MllTensor {
        data: d,
        dtype: F64,
        ndim: 0,
        shape: [0; 8],
        stride: [0; 8],
    };
    let (lo, hi) = range_ok(&t, "P10 f64 ndim 0")?;
    ensure!(
        lo == 0x1000 && hi - lo == 8,
        "P10 f64 ndim 0: lo {:#x}, hi {:#x}, cần hi − lo = 8",
        lo,
        hi
    );

    let t = tensor_nd(d, F32, &[4, 0], &[2, 1]);
    let (lo, hi) = range_ok(&t, "P10 f32 shape [4,0]")?;
    ensure!(
        lo == 0x1000 && hi == 0x1000,
        "P10 f32 shape [4,0]: lo {:#x}, hi {:#x}, cần lo = hi = 0x1000",
        lo,
        hi
    );

    let t = tensor_nd(d, I8, &[5], &[0]);
    let (lo, hi) = range_ok(&t, "P10 i8[5] stride [0]")?;
    ensure!(
        lo == 0x1000 && hi - lo == 1,
        "P10 i8[5] stride [0]: lo {:#x}, hi {:#x}, cần hi − lo = 1",
        lo,
        hi
    );

    let t = tensor_nd(d, BOOL, &[2, 2], &[0, 1]);
    let (lo, hi) = range_ok(&t, "P10 bool[2,2] stride [0,1]")?;
    ensure!(
        lo == 0x1000 && hi - lo == 2,
        "P10 bool[2,2] stride [0,1]: lo {:#x}, hi {:#x}, cần hi − lo = 2",
        lo,
        hi
    );

    range_err(
        &MllTensor {
            data: d,
            dtype: F32,
            ndim: -1,
            shape: [1; 8],
            stride: [1; 8],
        },
        2,
        "P10 ndim −1",
    )?;
    range_err(
        &MllTensor {
            data: d,
            dtype: F32,
            ndim: 9,
            shape: [1; 8],
            stride: [1; 8],
        },
        2,
        "P10 ndim 9",
    )?;
    range_err(&tensor_nd(d, F32, &[-1], &[1]), 2, "P10 shape [−1]")?;
    range_err(&tensor_nd(d, F32, &[4], &[-1]), 3, "P10 stride [−1]")?;
    range_err(&tensor_nd(d, 9, &[1], &[1]), 1, "P10 dtype 9")?;
    range_err(&tensor_nd(d, 0, &[1], &[1]), 1, "P10 dtype 0")?;
    range_err(
        &tensor_nd((usize::MAX - 2) as *mut c_void, F32, &[1], &[1]),
        2,
        "P10 data = usize::MAX − 2, f32[1]",
    )?;
    range_err(
        &tensor_nd(d, 0, &[-1], &[-1]),
        2,
        "P10 ndim 1, shape [−1], stride [−1], dtype 0",
    )?;
    Ok(())
}

/// P11: release() và drop đều đóng memfd, bỏ ánh xạ khỏi /proc/self/maps và trả số fd về ban đầu.
fn case_p11() -> Result<(), String> {
    let before_maps = pool_lines()?;
    ensure!(
        before_maps == 0,
        "tiền điều kiện: còn {} dòng memfd:mll-kv-pool từ ca khác",
        before_maps
    );
    let fd0 = fd_count()?;

    // Nhánh 1: release() tường minh.
    let mut p = create_ok(64 * KIB)?;
    map_ok(&mut p, 0, PAGE)?;
    let alive = pool_lines()?;
    ensure!(
        alive >= 1,
        "khi pool còn sống phải có dòng memfd, được {}",
        alive
    );
    match p.release() {
        Ok(()) => {}
        Err(e) => return Err(format!("release() lỗi {} {:?}", e.code().as_str(), e)),
    }
    let after_maps = pool_lines()?;
    ensure!(
        after_maps == 0,
        "sau release() còn {} dòng memfd trong /proc/self/maps",
        after_maps
    );
    let fd1 = fd_count()?;
    ensure!(fd1 == fd0, "sau release() số fd {}, trước {}", fd1, fd0);

    // Nhánh 2: để drop ở cuối phạm vi.
    {
        let mut q = create_ok(64 * KIB)?;
        map_ok(&mut q, 0, PAGE)?;
        let alive2 = pool_lines()?;
        ensure!(
            alive2 >= 1,
            "khi pool còn sống (drop) phải có dòng memfd, được {}",
            alive2
        );
    }
    let after_drop = pool_lines()?;
    ensure!(
        after_drop == 0,
        "sau drop còn {} dòng memfd trong /proc/self/maps",
        after_drop
    );
    let fd2 = fd_count()?;
    ensure!(fd2 == fd0, "sau drop số fd {}, trước {}", fd2, fd0);
    Ok(())
}

/// P12: không cấp phát heap trong create, map_view, check_call và release.
/// Pool B (alias) và descriptor được dựng ngoài vùng đo.
fn case_p12() -> Result<(), String> {
    let pool_b = alias_pool()?;
    let vb0 = &pool_b.views()[0];
    let vb1 = &pool_b.views()[1];
    let out = tensor_nd(at(vb0, 0), F32, &[1024], &[1]);
    let in_a = tensor_nd(at(vb1, 0), F32, &[1024], &[1]);
    let in_b = tensor_nd(at(vb1, 4096), F32, &[1024], &[1]);
    let ops_a = [
        Operand {
            role: Role::Out,
            desc: &out,
        },
        Operand {
            role: Role::In,
            desc: &in_a,
        },
    ];
    let ops_b = [
        Operand {
            role: Role::Out,
            desc: &out,
        },
        Operand {
            role: Role::In,
            desc: &in_b,
        },
    ];

    let (r, n) = count_allocs(|| PoolMemory::create(MIB));
    ensure!(n == 0, "create(1 MiB): {} lần cấp phát, cần 0", n);
    let mut pool_a = r.map_err(|e| format!("create(1 MiB) lỗi {:?}", e))?;

    let (r, n) = count_allocs(|| pool_a.map_view(0, PAGE));
    ensure!(n == 0, "map_view(0, 4096): {} lần cấp phát, cần 0", n);
    r.map_err(|e| format!("map_view(0, 4096) lỗi {:?}", e))?;

    let (r, n) = count_allocs(|| pool_b.check_call(&ops_a, std::ptr::null(), 0));
    ensure!(n == 0, "check_call (P7a): {} lần cấp phát, cần 0", n);
    expect_x(r, PoolCode::X0230, "P12 check_call (P7a)")?;

    let (r, n) = count_allocs(|| pool_b.check_call(&ops_b, std::ptr::null(), 0));
    ensure!(n == 0, "check_call (P7b): {} lần cấp phát, cần 0", n);
    expect_ok(r, "P12 check_call (P7b)")?;

    let (r, n) = count_allocs(|| pool_a.release());
    ensure!(n == 0, "release(): {} lần cấp phát, cần 0", n);
    r.map_err(|e| format!("release() lỗi {:?}", e))?;
    Ok(())
}

/// P13: mọi dòng của paged_pool.rs chứa "unsafe {" đều có dòng "// SAFETY:" trong 8 dòng ngay phía trên.
fn case_p13() -> Result<(), String> {
    const SRC: &str = include_str!("../src/paged_pool.rs");
    let lines: Vec<&str> = SRC.lines().collect();
    for (i, line) in lines.iter().enumerate() {
        if line.contains("unsafe {") {
            let lo = i.saturating_sub(8);
            let ok = lines[lo..i].iter().any(|l| l.contains("// SAFETY:"));
            ensure!(
                ok,
                "dòng {} có unsafe {{ nhưng không có // SAFETY: trong 8 dòng trên",
                i + 1
            );
        }
    }
    Ok(())
}

/// P14 (mục 8 của nhiệm vụ): không có MAP_NORESERVE trong dòng mã của paged_pool.rs và trong Cargo.toml.
/// Dòng chú thích (bắt đầu bằng //) được bỏ qua; xem dung sai (2) ở đầu file.
fn case_p14() -> Result<(), String> {
    const SRC: &str = include_str!("../src/paged_pool.rs");
    const TOML: &str = include_str!("../Cargo.toml");
    for (i, line) in SRC.lines().enumerate() {
        if line.trim_start().starts_with("//") {
            continue;
        }
        ensure!(
            !line.contains("MAP_NORESERVE"),
            "paged_pool.rs dòng {} chứa MAP_NORESERVE trong mã",
            i + 1
        );
    }
    ensure!(
        !TOML.contains("MAP_NORESERVE"),
        "Cargo.toml chứa MAP_NORESERVE"
    );
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// Chạy các ca
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Ca 15–17: BorrowedFd của memfd, lỗi close khi drop, EPIPE khi ghi stderr
// ---------------------------------------------------------------------------------------------

/// P15: memfd() là BorrowedFd của fd còn mở, bằng memfd của view v0, có FD_CLOEXEC; as_mut_ptr() của view khớp vaddr.
fn case_p15() -> Result<(), String> {
    let pool = create_ok(MIB)?;
    let b: std::os::fd::BorrowedFd<'_> = pool.memfd();
    let fd = b.as_raw_fd();
    ensure!(fd >= 0, "memfd().as_raw_fd() = {}, cần >= 0", fd);
    let v0 = &pool.views()[0];
    ensure!(
        fd == v0.memfd,
        "memfd().as_raw_fd() = {}, views()[0].memfd = {}",
        fd,
        v0.memfd
    );
    // SAFETY: F_GETFD không đọc bộ nhớ của chương trình; fd là descriptor còn mở của pool.
    let flags = unsafe { fcntl(fd, F_GETFD) };
    ensure!(
        flags >= 0 && (flags & FD_CLOEXEC) != 0,
        "F_GETFD = {}, cần bit FD_CLOEXEC",
        flags
    );
    let v = &pool.views()[0];
    // SAFETY: v là view còn sống của pool trong ca này; chỉ so địa chỉ, không đọc ghi.
    ensure!(
        unsafe { v.as_mut_ptr() } as usize == v.vaddr,
        "as_mut_ptr() = {:p}, vaddr = {:#x}",
        unsafe { v.as_mut_ptr() },
        v.vaddr
    );
    Ok(())
}

/// Chạy `current_exe --case <name>` với stdout và stderr là pipe, đọc trong luồng riêng; kill khi quá TIMEOUT.
/// `stdin_byte` có thì ghi đúng byte đó vào stdin rồi đóng. `drop_stderr_first`: đóng đầu đọc stderr trước khi ghi stdin.
fn spawn_case(
    exe: &Path,
    name: &str,
    stdin_byte: Option<u8>,
    drop_stderr_first: bool,
) -> Result<(std::process::ExitStatus, String, String), String> {
    let start = Instant::now();
    let mut child = Command::new(exe)
        .args(["--case", name])
        .stdin(if stdin_byte.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {}: {}", name, e))?;
    let mut so = child
        .stdout
        .take()
        .ok_or_else(|| "không có pipe stdout".to_string())?;
    let th_out = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = so.read_to_string(&mut s);
        s
    });
    let se = child
        .stderr
        .take()
        .ok_or_else(|| "không có pipe stderr".to_string())?;
    let th_err = if drop_stderr_first {
        drop(se);
        None
    } else {
        Some(std::thread::spawn(move || {
            let mut s = String::new();
            let mut se = se;
            let _ = se.read_to_string(&mut s);
            s
        }))
    };
    if let Some(byte) = stdin_byte {
        let mut si = child
            .stdin
            .take()
            .ok_or_else(|| "không có pipe stdin".to_string())?;
        // Lỗi ghi (EPIPE khi con đã thoát) không làm hỏng ca: mã thoát và stdout quyết định kết quả.
        let _ = si.write_all(&[byte]);
        drop(si);
    }
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    timed_out = true;
                    let _ = child.kill();
                    break child.wait().map_err(|e| format!("wait sau kill: {}", e))?;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(format!("try_wait: {}", e)),
        }
    };
    let stdout = th_out.join().unwrap_or_default();
    let stderr = th_err
        .map(|t| t.join().unwrap_or_default())
        .unwrap_or_default();
    if timed_out {
        return Err(format!("quá {:?}, tiến trình bị kill", TIMEOUT));
    }
    Ok((status, stdout, stderr))
}

/// P16: con đóng memfd rồi drop; drop báo lỗi close qua stderr đúng một dòng; con thoát 0, không chết vì signal.
fn case_p16() -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {}", e))?;
    let (status, stdout, stderr) = spawn_case(&exe, "P16-child", None, false)?;
    if let Some(sig) = status.signal() {
        return Err(format!("con chết vì signal {}", sig));
    }
    ensure!(
        status.code() == Some(0),
        "con thoát {:?}, cần 0; stderr: {}",
        status.code(),
        stderr
    );
    ensure!(
        stdout.lines().any(|l| l == "CHILD_OK P16-child"),
        "stdout thiếu dòng CHILD_OK P16-child: {:?}",
        stdout
    );
    let lines: Vec<&str> = stderr.lines().collect();
    ensure!(
        lines.len() == 1,
        "stderr có {} dòng, cần đúng 1: {:?}",
        lines.len(),
        stderr
    );
    ensure!(
        lines[0].starts_with("mll paged_pool drop: "),
        "stderr không bắt đầu bằng 'mll paged_pool drop: ': {}",
        lines[0]
    );
    ensure!(
        lines[0].contains("X-0215") && lines[0].contains("close: errno 9"),
        "stderr thiếu X-0215 hoặc 'close: errno 9': {}",
        lines[0]
    );
    Ok(())
}

/// P17: con đọc một byte từ stdin ngay trước drop; cha đóng đầu đọc stderr trước khi ghi stdin, nên ghi stderr
/// gặp EPIPE. Con không được panic: thoát 0, không chết vì signal, in CHILD_OK.
fn case_p17() -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {}", e))?;
    let (status, stdout, _stderr) = spawn_case(&exe, "P17-child", Some(b'x'), true)?;
    if let Some(sig) = status.signal() {
        return Err(format!("con chết vì signal {}", sig));
    }
    ensure!(
        status.code() == Some(0),
        "con thoát {:?}, cần 0",
        status.code()
    );
    ensure!(
        stdout.lines().any(|l| l == "CHILD_OK P17-child"),
        "stdout thiếu dòng CHILD_OK P17-child: {:?}",
        stdout
    );
    Ok(())
}

/// Ca con của P16: đóng fd của memfd trước, để drop của pool gặp lỗi close (EBADF).
fn case_p16_child() -> Result<(), String> {
    let pool = create_ok(MIB)?;
    let raw = pool.memfd().as_raw_fd();
    // SAFETY: raw là fd còn mở của pool; cố ý đóng để drop gặp lỗi close.
    let rc = unsafe { close(raw) };
    ensure!(rc == 0, "close({}) rc = {}", raw, rc);
    drop(pool);
    Ok(())
}

/// Ca con của P17: như P16, nhưng đọc một byte từ stdin ngay trước drop.
fn case_p17_child() -> Result<(), String> {
    let pool = create_ok(MIB)?;
    let raw = pool.memfd().as_raw_fd();
    // SAFETY: raw là fd còn mở của pool; cố ý đóng để drop gặp lỗi close.
    let rc = unsafe { close(raw) };
    ensure!(rc == 0, "close({}) rc = {}", raw, rc);
    let mut byte = [0u8; 1];
    std::io::stdin()
        .read_exact(&mut byte)
        .map_err(|e| format!("đọc stdin: {}", e))?;
    drop(pool);
    Ok(())
}

/// Thứ tự ca. 5b không có trong danh sách: CHƯA THỰC HIỆN (xem đầu file). P16-child và P17-child chỉ có trong run_named.
const CASES: &[&str] = &[
    "P1", "P2", "P3", "P4", "P5", "P6", "P7", "P7a", "P7b", "P7c", "P7d", "P7e", "P7f", "P7g",
    "P7h", "P7i", "P7j", "P7k", "P7l", "P7m", "5a", "P8", "P9", "P10", "P11", "P12", "P13", "P14",
    "P15", "P16", "P17",
];

/// Ca chạy trong tiến trình con (rlimit).
const CHILD_CASES: &[&str] = &["P4", "P5", "P6"];

fn run_named(name: &str) -> Result<(), String> {
    match name {
        "P1" => case_p1(),
        "P2" => case_p2(),
        "P3" => case_p3(),
        "P4" => case_p4(),
        "P5" => case_p5(),
        "P6" => case_p6(),
        "P7" => case_p7(),
        "P7a" => case_p7a(),
        "P7b" => case_p7b(),
        "P7c" => case_p7c(),
        "P7d" => case_p7d(),
        "P7e" => case_p7e(),
        "P7f" => case_p7f(),
        "P7g" => case_p7g(),
        "P7h" => case_p7h(),
        "P7i" => case_p7i(),
        "P7j" => case_p7j(),
        "P7k" => case_p7k(),
        "P7l" => case_p7l(),
        "P7m" => case_p7m(),
        "5a" => case_5a(),
        "P8" => case_p8(),
        "P9" => case_p9(),
        "P10" => case_p10(),
        "P11" => case_p11(),
        "P12" => case_p12(),
        "P13" => case_p13(),
        "P14" => case_p14(),
        "P15" => case_p15(),
        "P16" => case_p16(),
        "P17" => case_p17(),
        "P16-child" => case_p16_child(),
        "P17-child" => case_p17_child(),
        other => Err(format!("không có ca {}", other)),
    }
}

/// Tiến trình con: chạy đúng một ca; in CHILD_OK hoặc CHILD_FAIL; exit 0 khi đạt.
fn run_child(name: &str) -> i32 {
    match run_named(name) {
        Ok(()) => {
            println!("CHILD_OK {}", name);
            0
        }
        Err(msg) => {
            println!("CHILD_FAIL {}: {}", name, msg.replace('\n', " "));
            1
        }
    }
}

/// Ca chạy trong tiến trình hiện tại; panic được bắt và báo là FAIL.
fn run_in_process(name: &str) -> Result<(), String> {
    match catch_unwind(AssertUnwindSafe(|| run_named(name))) {
        Ok(r) => r,
        Err(payload) => {
            let msg = match payload.downcast_ref::<&str>() {
                Some(s) => s.to_string(),
                None => match payload.downcast_ref::<String>() {
                    Some(s) => s.clone(),
                    None => "panic không rõ nội dung".to_string(),
                },
            };
            Err(format!("panic: {}", msg))
        }
    }
}

/// Ca rlimit: cha chạy lại chính binary với `--case <tên>`, kiểm exit 0, không chết vì signal, có CHILD_OK,
/// và không quá TIMEOUT.
fn run_in_child(exe: &Path, name: &str) -> Result<(), String> {
    let start = Instant::now();
    let mut child = Command::new(exe)
        .args(["--case", name])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn lỗi: {}", e))?;
    let mut so = child
        .stdout
        .take()
        .ok_or_else(|| "không có pipe stdout".to_string())?;
    let mut se = child
        .stderr
        .take()
        .ok_or_else(|| "không có pipe stderr".to_string())?;
    let th_out = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = so.read_to_string(&mut s);
        s
    });
    let th_err = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = se.read_to_string(&mut s);
        s
    });
    let mut timed_out = false;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => {
                if start.elapsed() > TIMEOUT {
                    timed_out = true;
                    let _ = child.kill();
                    break child.wait().map_err(|e| format!("wait sau kill: {}", e))?;
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => return Err(format!("try_wait: {}", e)),
        }
    };
    let stdout = th_out.join().unwrap_or_default();
    let stderr = th_err.join().unwrap_or_default();
    if timed_out {
        return Err(format!("quá {:?}, tiến trình bị kill", TIMEOUT));
    }
    if let Some(sig) = status.signal() {
        return Err(format!("chết vì signal {}, không thoát bình thường", sig));
    }
    if status.code() == Some(0) && stdout.lines().any(|l| l.starts_with("CHILD_OK")) {
        return Ok(());
    }
    let detail = stdout
        .lines()
        .find(|l| l.starts_with("CHILD_FAIL"))
        .unwrap_or("không có dòng CHILD_OK");
    let head: String = stderr.chars().take(300).collect();
    Err(format!(
        "thoát {:?}; {}; stderr: {}",
        status.code(),
        detail,
        head
    ))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 3 && args[1] == "--case" {
        std::process::exit(run_child(&args[2]));
    }
    let exe = match std::env::current_exe() {
        Ok(p) => p,
        Err(e) => {
            println!("FAIL harness: current_exe: {}", e);
            std::process::exit(1);
        }
    };
    let mut n_pass = 0usize;
    let mut n_fail = 0usize;
    for &name in CASES {
        let r = if CHILD_CASES.contains(&name) {
            run_in_child(&exe, name)
        } else {
            run_in_process(name)
        };
        match r {
            Ok(()) => {
                println!("PASS {}", name);
                n_pass += 1;
            }
            Err(msg) => {
                println!("FAIL {}: {}", name, msg.replace('\n', " "));
                n_fail += 1;
            }
        }
    }
    println!(
        "CHUA_THUC_HIEN 5b: chưa có liên kết FFI tới kernel paged trong crate; yêu cầu test không gọi kernel C"
    );
    println!("SUMMARY pass={} fail={}", n_pass, n_fail);
    if n_fail > 0 {
        std::process::exit(1);
    }
}

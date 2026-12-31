//! Test tích hợp của init OpenBLAS, ca H1–H23.
//! "Điều N" là các điều kiện init nêu ở đầu `src/blas_init.rs`.
//! Dùng API công khai `mll_backend_cpu::blas_init`. FFI libc khai báo trong file này
//! (glibc x86_64); `mll_matmul` lấy từ khai báo chuẩn `mll_backend_cpu::kernels`
//! với kiểu descriptor `mll_backend_cpu::ffi::MllTensor`.
//!
//! harness = false. Cargo.toml cần: [[test]] name = "blas_init", path = "tests/blas_init.rs",
//! harness = false. Thiếu mục đó thì `cargo test` chạy 0 ca.
//! Lý do: trạng thái init là toàn tiến trình và chỉ init một lần, nên mỗi ca chạy trong tiến trình
//! con: cha chạy lại chính file này với `--case <tên>`, đọc exit status, signal và stdout, timeout 30 s.
//! Ca cần tiến trình riêng (sau init đầu, Threads, rlimit, SIGALRM) phải chạy đơn lệnh: một lần
//! `cargo test ... --test blas_init`, không song song với job khác.
//! H14 cần `strace` trên PATH (thiếu thì ca FAIL, không bỏ qua). H17 là kiểm thuần ở tiến trình cha (không đọc nguồn).
//! Chạy: cargo test -p mll-backend-cpu --offline --locked -j 2 --test blas_init

use std::alloc::{GlobalAlloc, Layout, System};
use std::ffi::{c_int, c_void};
use std::io::{Read, Write};
use std::num::NonZeroU32;
use std::os::unix::process::ExitStatusExt;
use std::path::Path;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use mll_backend_cpu::blas_init::{
    DELTA_MAX_KB, DELTA_MIN_KB, Detail, H_REQ_KB, Headroom, InitCode, InitError, InitOutcome,
    InitState, PROBE_BYTES, ProcFile, ProcStatus, RLIM_INFINITY, RlimitKind, SIGALRM, TIMER_SECS,
    WarmupBuffer, check_ready, headroom_kb, init, parse_overcommit, parse_status, state, timed,
};
use mll_backend_cpu::ffi::{MLL_OK, MllTensor};
use mll_backend_cpu::kernels::mll_matmul;

const _: () = assert!(H_REQ_KB == 264 * 1024);

/// Thời hạn của tiến trình con (phía cha).
const TIMEOUT: Duration = Duration::from_secs(30);
const RLIMIT_DATA: c_int = 2;
const RLIMIT_AS: c_int = 9;
const RLIMIT_NOFILE: c_int = 7;
const ITIMER_REAL: c_int = 0;
const SIG_BLOCK: c_int = 0;
const SIG_IGN: usize = 1;
const MLL_F32: i32 = 2;
const WS_BYTES: usize = 65536;

// ---------------------------------------------------------------------------------------------
// FFI khai báo theo chữ ký C (glibc x86_64) và csrc/ref/matmul.h
// ---------------------------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct RLimit {
    cur: u64,
    max: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct TimeVal {
    sec: i64,
    usec: i64,
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct ITimerVal {
    interval: TimeVal,
    value: TimeVal,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct SigSet {
    val: [u64; 16],
}

#[repr(C)]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct SigAction {
    handler: usize,
    mask: SigSet,
    flags: c_int,
    restorer: usize,
}

#[repr(C, align(64))]
struct WsBuf([u8; WS_BYTES]);

unsafe extern "C" {
    fn getrlimit(resource: c_int, rlim: *mut RLimit) -> c_int;
    fn setrlimit(resource: c_int, rlim: *const RLimit) -> c_int;
    fn getitimer(which: c_int, cur: *mut ITimerVal) -> c_int;
    fn setitimer(which: c_int, new: *const ITimerVal, old: *mut ITimerVal) -> c_int;
    fn sigprocmask(how: c_int, set: *const SigSet, old: *mut SigSet) -> c_int;
    fn sigaction(sig: c_int, act: *const SigAction, old: *mut SigAction) -> c_int;
}

// ---------------------------------------------------------------------------------------------
// Bộ đếm cấp phát: chỉ đếm allocator của Rust, không đếm malloc của C (OpenBLAS, csrc)
// ---------------------------------------------------------------------------------------------

struct CountingAlloc;

static COUNTING: AtomicBool = AtomicBool::new(false);
static N_ALLOC: AtomicUsize = AtomicUsize::new(0);
static N_FREE: AtomicUsize = AtomicUsize::new(0);

// SAFETY: chuyển tiếp nguyên vẹn sang System; chỉ tăng bộ đếm.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.load(Ordering::SeqCst) {
            N_ALLOC.fetch_add(1, Ordering::SeqCst);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if COUNTING.load(Ordering::SeqCst) {
            N_FREE.fetch_add(1, Ordering::SeqCst);
        }
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

// ---------------------------------------------------------------------------------------------
// Hàm trợ giúp (không cấp phát trên đường đi của ca rlimit: bộ đệm được cấp trước)
// ---------------------------------------------------------------------------------------------

fn rlimit_get(res: c_int) -> RLimit {
    let mut r = RLimit { cur: 0, max: 0 };
    // SAFETY: r là biến cục bộ đúng bố cục struct rlimit (hai u64 trên glibc x86_64).
    let rc = unsafe { getrlimit(res, &mut r) };
    assert_eq!(rc, 0, "getrlimit({}) lỗi", res);
    r
}

/// Đặt rlimit mềm; giữ nguyên hard limit.
fn rlimit_set_cur(res: c_int, cur: u64) {
    let mut r = rlimit_get(res);
    r.cur = cur;
    // SAFETY: r là biến cục bộ; max không đổi.
    let rc = unsafe { setrlimit(res, &r) };
    assert_eq!(rc, 0, "setrlimit({}, {}) lỗi", res, cur);
}

fn sigprocmask_get() -> SigSet {
    let mut old = SigSet { val: [0; 16] };
    // SAFETY: set = NULL: chỉ đọc mask hiện tại vào old (cục bộ, đúng bố cục 128 B).
    let rc = unsafe { sigprocmask(SIG_BLOCK, std::ptr::null(), &mut old) };
    assert_eq!(rc, 0, "sigprocmask(đọc) lỗi");
    old
}

fn sigprocmask_block_sigalrm() {
    let mut set = SigSet { val: [0; 16] };
    // Tín hiệu n nằm ở bit n − 1 của từ 0.
    set.val[0] |= 1u64 << (SIGALRM - 1);
    // SAFETY: set cục bộ; old = NULL.
    let rc = unsafe { sigprocmask(SIG_BLOCK, &set, std::ptr::null_mut()) };
    assert_eq!(rc, 0, "sigprocmask(chặn SIGALRM) lỗi");
}

fn sigaction_get(sig: c_int) -> SigAction {
    let mut old = SigAction {
        handler: 0,
        mask: SigSet { val: [0; 16] },
        flags: 0,
        restorer: 0,
    };
    // SAFETY: act = NULL: chỉ đọc action hiện tại vào old (cục bộ, đúng bố cục 152 B).
    let rc = unsafe { sigaction(sig, std::ptr::null(), &mut old) };
    assert_eq!(rc, 0, "sigaction(đọc) lỗi");
    old
}

fn sigaction_set_handler(sig: c_int, handler: usize) {
    let act = SigAction {
        handler,
        mask: SigSet { val: [0; 16] },
        flags: 0,
        restorer: 0,
    };
    // SAFETY: act cục bộ, đúng bố cục; old = NULL.
    let rc = unsafe { sigaction(sig, &act, std::ptr::null_mut()) };
    assert_eq!(rc, 0, "sigaction(đặt) lỗi");
}

fn itimer_get() -> ITimerVal {
    let mut cur = ITimerVal {
        interval: TimeVal { sec: 0, usec: 0 },
        value: TimeVal { sec: 0, usec: 0 },
    };
    // SAFETY: cur cục bộ, đúng bố cục struct itimerval.
    let rc = unsafe { getitimer(ITIMER_REAL, &mut cur) };
    assert_eq!(rc, 0, "getitimer lỗi");
    cur
}

fn itimer_set_value_secs(secs: i64) {
    let new = ITimerVal {
        interval: TimeVal { sec: 0, usec: 0 },
        value: TimeVal { sec: secs, usec: 0 },
    };
    // SAFETY: new cục bộ; old = NULL.
    let rc = unsafe { setitimer(ITIMER_REAL, &new, std::ptr::null_mut()) };
    assert_eq!(rc, 0, "setitimer lỗi");
}

/// Sau init Ran, getitimer(ITIMER_REAL) phải bằng 0 ở cả interval và value.
fn assert_itimer_zero(ctx: &str) {
    let t = itimer_get();
    assert!(
        t.interval.sec == 0 && t.interval.usec == 0 && t.value.sec == 0 && t.value.usec == 0,
        "{}: getitimer(ITIMER_REAL) khác 0 sau init Ran: interval = {} s {} us, value = {} s {} us",
        ctx,
        t.interval.sec,
        t.interval.usec,
        t.value.sec,
        t.value.usec
    );
}

fn mat_tensor(data: *mut c_void) -> MllTensor {
    let mut shape = [0i64; 8];
    let mut stride = [0i64; 8];
    shape[0] = 4;
    shape[1] = 4;
    stride[0] = 4;
    stride[1] = 1;
    MllTensor {
        data,
        dtype: MLL_F32,
        ndim: 2,
        shape,
        stride,
    }
}

/// Bộ đệm của mll_matmul f32 4×4 NN (A = B = 1, K = 4). Cấp trước mọi giới hạn rlimit.
/// ws không NULL và căn 64 byte (matmul.h: ws NULL bị coi là MLL_E_WORKSPACE, còn khi `_workspace` trả 0 thì kernel nhận `ws == NULL`).
struct MatmulBufs {
    a: [f32; 16],
    b: [f32; 16],
    out: [f32; 16],
    ws: Box<WsBuf>,
}

impl MatmulBufs {
    fn new() -> MatmulBufs {
        MatmulBufs {
            a: [1.0; 16],
            b: [1.0; 16],
            out: [f32::NAN; 16],
            ws: Box::new(WsBuf([0u8; WS_BYTES])),
        }
    }

    /// Gọi mll_matmul; trả mã trạng thái (MLL_OK = 0).
    fn run(&mut self) -> i32 {
        let ta = mat_tensor(self.a.as_ptr() as *mut c_void);
        let tb = mat_tensor(self.b.as_ptr() as *mut c_void);
        let to = mat_tensor(self.out.as_mut_ptr() as *mut c_void);
        let ws = self.ws.0.as_mut_ptr() as *mut c_void;
        // SAFETY: descriptor và bộ đệm sống tới hết lời gọi; ws căn 64 byte, WS_BYTES byte.
        unsafe { mll_matmul(&to, &ta, &tb, ws, WS_BYTES) }
    }
}

/// mll_matmul phải trả MLL_OK và mọi phần tử out = K = 4 (điều 5(a)).
fn matmul_checked(mb: &mut MatmulBufs) {
    let st = mb.run();
    assert_eq!(st, MLL_OK, "mll_matmul trả mã {}", st);
    assert!(
        mb.out.iter().all(|&v| v == 4.0),
        "out phải bằng K = 4 ở mọi phần tử: {:?}",
        mb.out
    );
}

#[derive(Clone, Copy)]
struct Snap {
    st: ProcStatus,
    rss_kb: u64,
}

/// Đọc /proc/self/status vào bộ đệm có sẵn (không cấp phát heap).
fn read_proc_status(buf: &mut [u8]) -> usize {
    let mut f = std::fs::File::open("/proc/self/status").expect("mở /proc/self/status");
    let mut len = 0usize;
    loop {
        let n = f.read(&mut buf[len..]).expect("đọc /proc/self/status");
        if n == 0 {
            return len;
        }
        len += n;
    }
}

/// VmRSS (kB) trong nội dung /proc/self/status.
fn scan_vmrss(text: &[u8]) -> u64 {
    let key: &[u8] = b"VmRSS:";
    for line in text.split(|&c| c == b'\n') {
        if let Some(rest) = line.strip_prefix(key) {
            let mut v = 0u64;
            for &c in rest {
                if c.is_ascii_digit() {
                    v = v * 10 + u64::from(c - b'0');
                }
            }
            return v;
        }
    }
    panic!("không thấy VmRSS trong /proc/self/status");
}

/// Đo VmSize, VmData (qua parse_status của blas_init) và VmRSS. Không cấp phát heap.
fn snap() -> Snap {
    let mut buf = [0u8; 8192];
    let n = read_proc_status(&mut buf);
    let text = &buf[..n];
    let st = parse_status(text).unwrap_or_else(|e| panic!("parse /proc/self/status: {:?}", e));
    Snap {
        st,
        rss_kb: scan_vmrss(text),
    }
}

fn expect_err(r: Result<InitOutcome, InitError>, ctx: &str) -> InitError {
    match r {
        Err(e) => e,
        Ok(o) => panic!("{}: mong Err, được Ok({:?})", ctx, o),
    }
}

/// Dấu cho strace ghi lại write(2, ...) trong vùng init.
fn trace_mark(msg: &[u8]) {
    let _ = std::io::stderr().write_all(msg);
}

// ---------------------------------------------------------------------------------------------
// Ca H (chạy trong tiến trình con)
// ---------------------------------------------------------------------------------------------

/// H1. Không đặt rlimit: init → Ran; ΔVmSize, ΔVmData ∈ [131072, 139264] kB; state Ok; check_ready Ok; getitimer(ITIMER_REAL) = 0 sau init.
/// Nguồn: điều 4, 5(b). Ghi Δ và thời gian. Thời gian phải dưới TIMER_SECS (điều 4).
fn h1() {
    let mut buf = WarmupBuffer::new();
    trace_mark(b"INIT_BEGIN\n");
    let t0 = Instant::now();
    let r = init(&mut buf);
    let dt = t0.elapsed();
    trace_mark(b"INIT_END\n");
    let rep = match r {
        Ok(InitOutcome::Ran(rep)) => rep,
        other => panic!("mong Ran, được {:?}", other),
    };
    assert!(
        (DELTA_MIN_KB..=DELTA_MAX_KB).contains(&rep.delta_vmsize_kb),
        "ΔVmSize = {} kB ngoài [131072, 139264]",
        rep.delta_vmsize_kb
    );
    assert!(
        (DELTA_MIN_KB..=DELTA_MAX_KB).contains(&rep.delta_vmdata_kb),
        "ΔVmData = {} kB ngoài [131072, 139264]",
        rep.delta_vmdata_kb
    );
    assert_eq!(
        rep.delta_vmsize_kb,
        rep.v1.vmsize_kb as i64 - rep.v0.vmsize_kb as i64,
        "ΔVmSize phải bằng V1 − V0"
    );
    assert_eq!(
        rep.delta_vmdata_kb,
        rep.v1.vmdata_kb as i64 - rep.v0.vmdata_kb as i64,
        "ΔVmData phải bằng V1 − V0"
    );
    assert!(
        dt < Duration::from_secs(u64::from(TIMER_SECS)),
        "init mất {:?}, không kịp TIMER_SECS",
        dt
    );
    assert_eq!(state(), InitState::Ok, "trạng thái");
    assert_itimer_zero("H1");
    assert_eq!(check_ready(), Ok(()), "check_ready");
    println!(
        "H1 ΔVmSize={} kB ΔVmData={} kB thời_gian={:.3} s",
        rep.delta_vmsize_kb,
        rep.delta_vmdata_kb,
        dt.as_secs_f64()
    );
}

/// H2 (AS) và H3 (DATA): RLIMIT = VmSize (VmData) sau new() + H MiB.
/// 127, 263 → R-0113 kèm số, FailedRetryable. 264, 265 → Ran bắt buộc (state Ok), ΔVmSize và ΔVmData ∈ [131072, 139264] kB; in số đo.
/// Nguồn: điều 3(a), (b); H_req = 270336 kB = 264 MiB.
/// Dung sai: VmSize, VmData và headroom ±64 kB so với lúc đo (chỉ áp dụng cho 127, 263).
/// Ca 264 không có dung sai: đúng ngưỡng.
fn rlimit_case(which: RlimitKind, h_mib: u64) {
    let mut buf = WarmupBuffer::new();
    let s = snap();
    let (res, vm0) = match which {
        RlimitKind::As => (RLIMIT_AS, s.st.vmsize_kb),
        RlimitKind::Data => (RLIMIT_DATA, s.st.vmdata_kb),
    };
    let limit = (vm0 + h_mib * 1024) * 1024;
    rlimit_set_cur(res, limit);
    let t0 = Instant::now();
    let r = init(&mut buf);
    let dt = t0.elapsed();
    println!(
        "H2/H3 {:?} {} MiB: trước init VmSize={} kB VmData={} kB rlim_cur={} kB thời gian init={:.3} s",
        which,
        h_mib,
        s.st.vmsize_kb,
        s.st.vmdata_kb,
        limit / 1024,
        dt.as_secs_f64()
    );
    check_rlimit_outcome(which, h_mib, limit, vm0, r);
}

fn check_rlimit_outcome(
    which: RlimitKind,
    h_mib: u64,
    limit: u64,
    vm0_kb: u64,
    r: Result<InitOutcome, InitError>,
) {
    if h_mib < 264 {
        let e = expect_err(r, "H2/H3");
        assert_eq!(e.code, InitCode::R0113, "H2/H3 {} MiB: mã", h_mib);
        match e.detail {
            Detail::Rlimit {
                which: w,
                rlim_cur,
                vm_kb,
                headroom,
            } => {
                println!(
                    "H2/H3 {:?} {} MiB: R-0113 vm_kb={} kB headroom={:?}",
                    which, h_mib, vm_kb, headroom
                );
                assert_eq!(w, which, "loại rlimit");
                assert_eq!(rlim_cur, limit, "rlim_cur");
                assert!(
                    vm_kb.abs_diff(vm0_kb) <= 64,
                    "vm_kb = {} lệch quá 64 kB so với lúc đo {}",
                    vm_kb,
                    vm0_kb
                );
                assert_eq!(
                    headroom,
                    headroom_kb(rlim_cur, vm_kb),
                    "headroom theo công thức điều 3"
                );
                assert!(!headroom.meets_req(), "H2/H3 {} MiB: không được đạt", h_mib);
                if let Headroom::Kb(k) = headroom {
                    assert!(
                        k.abs_diff(h_mib * 1024) <= 64,
                        "headroom {} kB lệch quá 64 kB so với {} MiB",
                        k,
                        h_mib
                    );
                }
            }
            other => panic!("mong Rlimit, được {:?}", other),
        }
        assert_eq!(
            state(),
            InitState::FailedRetryable(InitCode::R0113),
            "H2/H3 {} MiB: trạng thái",
            h_mib
        );
    } else {
        let rep = match r {
            Ok(InitOutcome::Ran(rep)) => rep,
            Ok(InitOutcome::AlreadyOk) => panic!("không mong AlreadyOk"),
            Err(e) => panic!(
                "H2/H3 {} MiB: BẮT BUỘC Ran, được {} {:?}",
                h_mib,
                e.code.as_str(),
                e.detail
            ),
        };
        let h = match which {
            RlimitKind::As => rep.headroom_as,
            RlimitKind::Data => rep.headroom_data,
        };
        println!(
            "H2/H3 {:?} {} MiB: ΔVmSize={} kB ΔVmData={} kB headroom={:?}",
            which, h_mib, rep.delta_vmsize_kb, rep.delta_vmdata_kb, h
        );
        assert!(
            (DELTA_MIN_KB..=DELTA_MAX_KB).contains(&rep.delta_vmsize_kb),
            "H2/H3 {} MiB: ΔVmSize = {} kB ngoài [131072, 139264]",
            h_mib,
            rep.delta_vmsize_kb
        );
        assert!(
            (DELTA_MIN_KB..=DELTA_MAX_KB).contains(&rep.delta_vmdata_kb),
            "H2/H3 {} MiB: ΔVmData = {} kB ngoài [131072, 139264]",
            h_mib,
            rep.delta_vmdata_kb
        );
        assert!(h.meets_req(), "H2/H3 {} MiB: headroom phải đạt", h_mib);
        assert_eq!(state(), InitState::Ok, "H2/H3 {} MiB: trạng thái", h_mib);
    }
}

/// H4. RLIMIT_AS = VmSize − 1 MiB → R-0113, headroom Negative (không quấn), FailedRetryable.
/// Nguồn: điều 3(a): kết quả âm là không đạt, không được quấn.
fn h4() {
    let mut buf = WarmupBuffer::new();
    let s = snap();
    let limit = (s.st.vmsize_kb - 1024) * 1024;
    rlimit_set_cur(RLIMIT_AS, limit);
    let r = init(&mut buf);
    let e = expect_err(r, "H4");
    assert_eq!(e.code, InitCode::R0113, "mã");
    match e.detail {
        Detail::Rlimit {
            which,
            rlim_cur,
            vm_kb,
            headroom,
        } => {
            assert_eq!(which, RlimitKind::As, "loại rlimit");
            assert_eq!(rlim_cur, limit, "rlim_cur");
            assert_eq!(headroom, Headroom::Negative, "headroom phải âm");
            assert_eq!(
                headroom_kb(rlim_cur, vm_kb),
                Headroom::Negative,
                "công thức điều 3"
            );
        }
        other => panic!("mong Rlimit, được {:?}", other),
    }
    assert_eq!(
        state(),
        InitState::FailedRetryable(InitCode::R0113),
        "trạng thái"
    );
    println!("H4 headroom Negative, R-0113, FailedRetryable");
}

/// H5. RLIM_INFINITY cho cả AS và DATA → headroom Unlimited cả hai; init Ran.
/// Nguồn: điều 3(a), (b) (RLIM_INFINITY là đạt, không tính). Cần hard limit = RLIM_INFINITY.
fn h5() {
    let mut buf = WarmupBuffer::new();
    assert_eq!(
        rlimit_get(RLIMIT_AS).max,
        RLIM_INFINITY,
        "môi trường phải có hard limit AS = RLIM_INFINITY"
    );
    assert_eq!(
        rlimit_get(RLIMIT_DATA).max,
        RLIM_INFINITY,
        "môi trường phải có hard limit DATA = RLIM_INFINITY"
    );
    rlimit_set_cur(RLIMIT_AS, RLIM_INFINITY);
    rlimit_set_cur(RLIMIT_DATA, RLIM_INFINITY);
    let r = init(&mut buf);
    match r {
        Ok(InitOutcome::Ran(rep)) => {
            assert_eq!(rep.headroom_as, Headroom::Unlimited, "headroom AS");
            assert_eq!(rep.headroom_data, Headroom::Unlimited, "headroom DATA");
        }
        other => panic!("mong Ran, được {:?}", other),
    }
    assert_eq!(state(), InitState::Ok, "trạng thái");
}

/// H6. init hai lần: lần hai AlreadyOk, state Ok, VmSize và VmData không đổi.
/// Nguồn: điều 3 (mỗi init chạy điều 2–3 một lần).
/// Cần chạy đơn lệnh: ca dựa vào trạng thái sau init đầu, tiến trình con riêng.
fn h6() {
    let mut buf = WarmupBuffer::new();
    let r1 = init(&mut buf);
    assert!(
        matches!(r1, Ok(InitOutcome::Ran(_))),
        "H6 lần 1 phải Ran: {:?}",
        r1
    );
    let before = snap();
    let r2 = init(&mut buf);
    let after = snap();
    assert_eq!(r2, Ok(InitOutcome::AlreadyOk), "H6 lần 2");
    assert_eq!(state(), InitState::Ok, "trạng thái");
    assert_eq!(
        after.st.vmsize_kb, before.st.vmsize_kb,
        "VmSize không đổi khi AlreadyOk"
    );
    assert_eq!(
        after.st.vmdata_kb, before.st.vmdata_kb,
        "VmData không đổi khi AlreadyOk"
    );
}

/// H7. mll_matmul f32 4×4 NN trước init; init → N-0038 Delta (Δ = 0), FailedTerminal;
/// check_ready → Err N-0038. Nguồn: điều 5(b); bảng mã (Δ = 0 → N-0038); điều 4–5 hỏng
/// thì vùng OpenBLAS còn tới khi thoát (FailedTerminal).
/// Cần chạy đơn lệnh: tiến trình con riêng (mll_matmul trước init là trạng thái toàn tiến trình).
fn h7() {
    let mut mb = MatmulBufs::new();
    matmul_checked(&mut mb);
    let mut buf = WarmupBuffer::new();
    let r = init(&mut buf);
    let e = expect_err(r, "H7");
    assert_eq!(e.code, InitCode::N0038, "mã");
    match e.detail {
        Detail::Delta { dsize, ddata, .. } => {
            assert_eq!(dsize, Some(0), "ΔVmSize phải 0");
            assert_eq!(ddata, Some(0), "ΔVmData phải 0");
        }
        other => panic!("mong Delta, được {:?}", other),
    }
    assert_eq!(
        state(),
        InitState::FailedTerminal(InitCode::N0038),
        "trạng thái"
    );
    let c = check_ready().expect_err("check_ready phải Err");
    assert_eq!(c.code, InitCode::N0038, "check_ready mã");
}

/// H8. SIGALRM = SIG_IGN trước init → Ran; sau init vẫn SIG_IGN; getitimer(ITIMER_REAL) = 0 sau init.
/// Nguồn: điều 4 (lưu sigaction cũ, khôi phục sau chuỗi ấm).
fn h8() {
    sigaction_set_handler(SIGALRM, SIG_IGN);
    let mut buf = WarmupBuffer::new();
    let r = init(&mut buf);
    assert!(
        matches!(r, Ok(InitOutcome::Ran(_))),
        "mong Ran khi SIG_IGN thừa kế: {:?}",
        r
    );
    assert_eq!(state(), InitState::Ok, "trạng thái");
    assert_itimer_zero("H8");
    assert_eq!(
        sigaction_get(SIGALRM).handler,
        SIG_IGN,
        "SIGALRM phải còn SIG_IGN sau init"
    );
}

/// H9. SIGALRM bị chặn → N-0038 SigalrmBlocked, FailedRetryable; mask không đổi;
/// VmSize không tăng 131072 kB (vùng chưa được ánh xạ).
/// Nguồn: điều 2(b), 4 (SIGALRM không bị chặn trong mask); bảng mã (N-0038).
/// Dung sai: VmSize tăng dưới 131072 kB (ngưỡng đủ để loại trừ vùng 128 MiB).
fn h9() {
    sigprocmask_block_sigalrm();
    let mask_before = sigprocmask_get();
    let mut buf = WarmupBuffer::new();
    let vm0 = snap();
    let r = init(&mut buf);
    let vm1 = snap();
    let mask_after = sigprocmask_get();
    let e = expect_err(r, "H9");
    assert_eq!(e.code, InitCode::N0038, "mã");
    assert_eq!(e.detail, Detail::SigalrmBlocked, "chi tiết");
    assert_eq!(
        state(),
        InitState::FailedRetryable(InitCode::N0038),
        "trạng thái"
    );
    assert_eq!(mask_after, mask_before, "mask không đổi");
    assert!(
        vm1.st.vmsize_kb.saturating_sub(vm0.st.vmsize_kb) < 131_072,
        "VmSize tăng ≥ 131072 kB, vùng OpenBLAS đã bị ánh xạ"
    );
}

/// H10. ITIMER_REAL = 100 s trước init → N-0038 Itimer, FailedRetryable; timer vẫn còn sau init.
/// Nguồn: điều 4 (getitimer(ITIMER_REAL) phải bằng 0); bảng mã (N-0038).
/// Dung sai: value_sec ∈ [90, 100] (100 s trừ thời gian đã trôi).
fn h10() {
    itimer_set_value_secs(100);
    let mut buf = WarmupBuffer::new();
    let s = snap();
    let t0 = Instant::now();
    let r = init(&mut buf);
    let dt = t0.elapsed();
    let t_log = itimer_get();
    println!(
        "H10 VmSize={} kB VmData={} kB headroom=không áp dụng (không đặt rlimit) thời gian init={:.3} s timer_value_sec={}",
        s.st.vmsize_kb,
        s.st.vmdata_kb,
        dt.as_secs_f64(),
        t_log.value.sec
    );
    let e = expect_err(r, "H10");
    assert_eq!(e.code, InitCode::N0038, "mã");
    match e.detail {
        Detail::Itimer { value_sec, .. } => assert!(
            (90..=100).contains(&value_sec),
            "value_sec = {} ngoài [90, 100]",
            value_sec
        ),
        other => panic!("mong Itimer, được {:?}", other),
    }
    assert_eq!(
        state(),
        InitState::FailedRetryable(InitCode::N0038),
        "trạng thái"
    );
    let t = itimer_get();
    assert!(
        (90..=100).contains(&t.value.sec),
        "timer phải còn sau init, value.sec = {}",
        t.value.sec
    );
}

/// H11. timed(1, ngủ 3 s): tiến trình chết bởi SIGALRM (14), không in "returned".
/// Nguồn: điều 4 (bộ hẹn giờ SIG_DFL; hết giờ thì tiến trình kết thúc bằng SIGALRM).
/// Cha kiểm: signal 14, không có "returned", và chết trong [0.9 s, 3 s).
fn h11() {
    let secs = NonZeroU32::new(1).expect("1 khác 0");
    let r = timed(secs, || std::thread::sleep(Duration::from_secs(3)));
    println!("returned {}", r.is_ok());
}

/// H12. timed(10, {RLIMIT = VmSize (VmData) + 127 MiB; mll_matmul f32 4×4 NN}): chết vì SIGALRM sau ~10 s.
/// Nguồn: điều 4, phép đo c4-alarm (AS: EXIT 142, không có dòng returned; DATA treo).
/// Dung sai (phía cha): chết trong [10 s, 12 s] quanh TIMER_SECS = 10 s, dưới thời hạn 30 s.
fn h12(which: RlimitKind) {
    let s = snap();
    let (res, vm0) = match which {
        RlimitKind::As => (RLIMIT_AS, s.st.vmsize_kb),
        RlimitKind::Data => (RLIMIT_DATA, s.st.vmdata_kb),
    };
    let limit = (vm0 + 127 * 1024) * 1024;
    let mut mb = MatmulBufs::new();
    let secs = NonZeroU32::new(TIMER_SECS).expect("TIMER_SECS khác 0");
    let r = timed(secs, || {
        rlimit_set_cur(res, limit);
        matmul_checked(&mut mb);
    });
    println!("returned {}", r.is_ok());
}

/// H13. Ghi overcommit_memory (không đổi được: cần root). Nguồn: điều 2(a): 0 hoặc 1.
fn h13() {
    let raw = std::fs::read("/proc/sys/vm/overcommit_memory").expect("đọc overcommit_memory");
    let v = parse_overcommit(&raw);
    println!("H13 overcommit_memory = {:?} (byte {:?})", v, raw);
    assert!(
        matches!(v, Some(0) | Some(1)),
        "contract điều 2(a) chỉ cho 0 hoặc 1, đọc được {:?}",
        raw
    );
}

/// H15. Không cấp phát và không giải phóng trong init (đếm allocator của Rust, bật sau WarmupBuffer::new()).
/// Nguồn: điều 3 ("từ điều 2 tới hết điều 4, runtime không cấp phát thêm").
/// Phạm vi: chỉ allocator của Rust. malloc của C (OpenBLAS, csrc) không được đếm.
fn h15() {
    let mut buf = WarmupBuffer::new();
    N_ALLOC.store(0, Ordering::SeqCst);
    N_FREE.store(0, Ordering::SeqCst);
    COUNTING.store(true, Ordering::SeqCst);
    let r = init(&mut buf);
    COUNTING.store(false, Ordering::SeqCst);
    let na = N_ALLOC.load(Ordering::SeqCst);
    let nf = N_FREE.load(Ordering::SeqCst);
    assert!(
        matches!(r, Ok(InitOutcome::Ran(_))),
        "init phải Ran để phép đếm có ý nghĩa: {:?}",
        r
    );
    assert_eq!(na, 0, "số lần cấp phát trong init");
    assert_eq!(nf, 0, "số lần giải phóng trong init");
    println!("H15 cấp_phát={} giải_phóng={}", na, nf);
}

/// H16. WarmupBuffer: ΔVmSize và ΔVmData sau new() ∈ [6, 9] MiB; sau init, VmData còn gồm bộ đệm
/// và vùng OpenBLAS; sau drop, VmSize giảm [6, 9] MiB.
/// Nguồn: điều 1 (cỡ 6–9 MiB, Suy luận), điều 4 (vùng còn tới khi thoát); bộ đệm trả lại sau init.
/// Dung sai: ΔVmRSS sau init ≤ 131072 + 9216 + 8192 kB.
fn h16() {
    let s0 = snap();
    let mut buf = WarmupBuffer::new();
    let s1 = snap();
    let r = init(&mut buf);
    let s2 = snap();
    assert!(
        matches!(r, Ok(InitOutcome::Ran(_))),
        "init phải Ran: {:?}",
        r
    );
    let lo: i64 = 6 * 1024;
    let hi: i64 = 9 * 1024;
    let d_size_new = s1.st.vmsize_kb as i64 - s0.st.vmsize_kb as i64;
    let d_data_new = s1.st.vmdata_kb as i64 - s0.st.vmdata_kb as i64;
    let d_data_init = s2.st.vmdata_kb as i64 - s0.st.vmdata_kb as i64;
    let d_rss_init = s2.rss_kb as i64 - s0.rss_kb as i64;
    assert!(
        (lo..=hi).contains(&d_size_new),
        "ΔVmSize sau new() = {} kB, cần [6144, 9216]",
        d_size_new
    );
    assert!(
        (lo..=hi).contains(&d_data_new),
        "ΔVmData sau new() = {} kB, cần [6144, 9216]",
        d_data_new
    );
    assert!(
        d_data_init >= lo + 131_072,
        "ΔVmData sau init = {} kB, phải ≥ 6144 + 131072",
        d_data_init
    );
    assert!(
        d_rss_init <= 131_072 + 9_216 + 8_192,
        "ΔVmRSS sau init = {} kB vượt dung sai",
        d_rss_init
    );
    let before_drop = snap();
    drop(buf);
    let after_drop = snap();
    let freed = before_drop.st.vmsize_kb as i64 - after_drop.st.vmsize_kb as i64;
    assert!(
        (lo..=hi).contains(&freed),
        "sau drop VmSize giảm {} kB, cần [6144, 9216]",
        freed
    );
    println!(
        "H16 sau_new: ΔVmSize={} ΔVmData={} kB; sau_init: ΔVmData={} ΔVmRSS={} kB; sau_drop giảm {} kB",
        d_size_new, d_data_new, d_data_init, d_rss_init, freed
    );
}

/// H18. Một luồng phụ đang sống khi init: Threads = 2 → N-0038 Threads, FailedRetryable.
/// Nguồn: điều 2(b) (Threads: 1); điều 3 (init chỉ chạy lại khi 2(b) còn đạt).
/// Cần chạy đơn lệnh (tiến trình con riêng).
fn h18() {
    let (tx, rx) = std::sync::mpsc::channel::<()>();
    let handle = std::thread::spawn(move || {
        let _ = rx.recv();
    });
    let mut buf = WarmupBuffer::new();
    let r = init(&mut buf);
    drop(tx);
    assert!(handle.join().is_ok(), "luồng phụ lỗi khi join");
    let e = expect_err(r, "H18");
    assert_eq!(e.code, InitCode::N0038, "mã");
    match e.detail {
        Detail::Threads { threads } => assert_eq!(threads, 2, "1 luồng chính + 1 luồng phụ"),
        other => panic!("mong Threads, được {:?}", other),
    }
    assert_eq!(
        state(),
        InitState::FailedRetryable(InitCode::N0038),
        "trạng thái"
    );
}

/// H19. init dưới RLIMIT_AS thấp → R-0113 (FailedRetryable); nâng rlimit; init lại → Ran.
/// Nguồn: điều 3 (chạy lại được khi chưa gọi OpenBLAS; lần chạy lại dùng 270336).
/// Cần chạy đơn lệnh (tiến trình con riêng).
fn h19() {
    let s = snap();
    let hard_as = rlimit_get(RLIMIT_AS).max;
    let mut buf = WarmupBuffer::new();
    rlimit_set_cur(RLIMIT_AS, (s.st.vmsize_kb + 127 * 1024) * 1024);
    let r1 = init(&mut buf);
    let e = expect_err(r1, "H19 lần 1");
    assert_eq!(e.code, InitCode::R0113, "H19 lần 1: mã");
    assert_eq!(
        state(),
        InitState::FailedRetryable(InitCode::R0113),
        "H19 lần 1: trạng thái"
    );
    rlimit_set_cur(RLIMIT_AS, hard_as);
    let r2 = init(&mut buf);
    assert!(
        matches!(r2, Ok(InitOutcome::Ran(_))),
        "H19 lần 2 phải Ran sau khi nâng rlimit: {:?}",
        r2
    );
    assert_eq!(state(), InitState::Ok, "H19 lần 2: trạng thái");
}

/// H20. Sau H7 (FailedTerminal N-0038), init lại → Err N-0038 PriorFailure; check_ready cũng Err.
/// Nguồn: điều 4–5 (hỏng thì không gọi OpenBLAS nữa).
/// Cần chạy đơn lệnh: ca dựa vào trạng thái sau init đầu, tiến trình con riêng.
fn h20() {
    h7();
    let mut buf = WarmupBuffer::new();
    let r = init(&mut buf);
    let e = expect_err(r, "H20 lần hai");
    assert_eq!(e.code, InitCode::N0038, "mã");
    assert_eq!(e.detail, Detail::PriorFailure, "chi tiết");
    assert_eq!(
        state(),
        InitState::FailedTerminal(InitCode::N0038),
        "trạng thái"
    );
    let c = check_ready().expect_err("check_ready phải Err");
    assert_eq!(c.detail, Detail::PriorFailure, "check_ready chi tiết");
}

/// H21_sig_ign_inherit. SIGALRM = SIG_IGN đặt tường minh trước timed(1, ngủ 3 s).
/// Bộ hẹn giờ phải đặt SIG_DFL, nên tiến trình chết vì SIGALRM sau khoảng 1 s và không tới phần sau ngủ.
/// Cha kiểm: signal 14, không có AFTER_SLEEP và returned, thời gian trong [0.9 s, 3 s) (cận của H11, dùng lại).
/// Nguồn: điều 4 (bộ hẹn giờ SIG_DFL). Ca FAIL là lỗi code thật: không sửa ca để che.
fn h21() {
    sigaction_set_handler(SIGALRM, SIG_IGN);
    assert_eq!(
        sigaction_get(SIGALRM).handler,
        SIG_IGN,
        "SIGALRM phải là SIG_IGN trước timed"
    );
    let secs = NonZeroU32::new(1).expect("1 khác 0");
    let r = timed(secs, || {
        std::thread::sleep(Duration::from_secs(3));
        println!("AFTER_SLEEP");
    });
    println!("returned {}", r.is_ok());
}

// ---------------------------------------------------------------------------------------------
// Chạy ca con
// ---------------------------------------------------------------------------------------------

/// H17-rerun: lần chạy lại dùng cùng ngưỡng 270336 kB, không dùng 139264. Ba lần trong một
/// tiến trình: lần 1 headroom 263 MiB → R-0113 FailedRetryable; lần 2 headroom 200 MiB → R-0113 với headroom
/// 204800 kB ± 64; lần 3 headroom 264 MiB → Ran, headroom đạt, state Ok. Cần tiến trình con riêng.
fn h17_rerun() {
    let mut buf = WarmupBuffer::new();

    let s1 = snap();
    rlimit_set_cur(RLIMIT_AS, (s1.st.vmsize_kb + 263 * 1024) * 1024);
    let e1 = expect_err(init(&mut buf), "H17-rerun lần 1");
    assert_eq!(e1.code, InitCode::R0113, "H17-rerun lần 1: mã");
    assert_eq!(
        state(),
        InitState::FailedRetryable(InitCode::R0113),
        "H17-rerun lần 1: trạng thái"
    );
    println!("H17-rerun lần 1: R-0113, detail {:?}", e1.detail);

    let s2 = snap();
    rlimit_set_cur(RLIMIT_AS, (s2.st.vmsize_kb + 200 * 1024) * 1024);
    let e2 = expect_err(init(&mut buf), "H17-rerun lần 2");
    assert_eq!(e2.code, InitCode::R0113, "H17-rerun lần 2: mã");
    let headroom2 = match e2.detail {
        Detail::Rlimit {
            which, headroom, ..
        } => {
            assert_eq!(which, RlimitKind::As, "H17-rerun lần 2: loại rlimit");
            headroom
        }
        other => panic!("H17-rerun lần 2: mong Rlimit, được {:?}", other),
    };
    let k = match headroom2 {
        Headroom::Kb(k) => k,
        other => panic!("H17-rerun lần 2: headroom {:?}, cần Kb", other),
    };
    println!("H17-rerun lần 2: headroom = {} kB", k);
    assert!(
        k.abs_diff(204_800) <= 64,
        "H17-rerun lần 2: headroom {} kB, cần 204800 ± 64 kB",
        k
    );
    assert_eq!(
        state(),
        InitState::FailedRetryable(InitCode::R0113),
        "H17-rerun lần 2: trạng thái"
    );

    let s3 = snap();
    rlimit_set_cur(RLIMIT_AS, (s3.st.vmsize_kb + 264 * 1024) * 1024);
    let rep = match init(&mut buf) {
        Ok(InitOutcome::Ran(rep)) => rep,
        other => panic!("H17-rerun lần 3: mong Ran, được {:?}", other),
    };
    println!("H17-rerun lần 3: headroom_as = {:?}", rep.headroom_as);
    assert!(
        rep.headroom_as.meets_req(),
        "H17-rerun lần 3: headroom phải đạt"
    );
    assert_eq!(state(), InitState::Ok, "H17-rerun lần 3: trạng thái");
}

/// H22-R0116: NOFILE mềm = 0 → open(/proc/sys/vm/overcommit_memory) gặp EMFILE (errno 24) → R-0116 FailedRetryable;
/// check_ready Err R-0116 PriorFailure; khôi phục NOFILE rồi init lại → Ran. Cần tiến trình con riêng.
/// Nguồn: điều 2 (đọc /proc); bảng mã (R-0116).
fn h22_r0116() {
    let mut buf = WarmupBuffer::new();
    let old = rlimit_get(RLIMIT_NOFILE);
    rlimit_set_cur(RLIMIT_NOFILE, 0);
    let r = init(&mut buf);
    rlimit_set_cur(RLIMIT_NOFILE, old.cur);
    assert_eq!(
        r,
        Err(InitError {
            code: InitCode::R0116,
            detail: Detail::ProcRead {
                file: ProcFile::Overcommit,
                errno: 24,
            },
        }),
        "init phải lỗi R-0116 ProcRead Overcommit errno 24"
    );
    assert_eq!(
        state(),
        InitState::FailedRetryable(InitCode::R0116),
        "trạng thái"
    );
    assert_eq!(
        check_ready(),
        Err(InitError {
            code: InitCode::R0116,
            detail: Detail::PriorFailure,
        }),
        "check_ready"
    );
    let r2 = init(&mut buf);
    assert!(
        matches!(r2, Ok(InitOutcome::Ran(_))),
        "init lại phải Ran: {:?}",
        r2
    );
    assert_eq!(state(), InitState::Ok, "trạng thái sau init lại");
}

/// Descriptor 2 chiều cho mll_matmul (cùng khuôn `tensor` của tests/blas_parallel.rs).
fn h23_desc(data: *mut c_void, dtype: i32, shape: [i64; 2], stride: [i64; 2]) -> MllTensor {
    let mut sh = [0i64; 8];
    let mut st = [0i64; 8];
    sh[..2].copy_from_slice(&shape);
    st[..2].copy_from_slice(&stride);
    MllTensor {
        data,
        dtype,
        ndim: 2,
        shape: sh,
        stride: st,
    }
}

/// C = A·B cỡ m×k×n theo dạng NN/NT/TN/TT qua stride (như `Problem::descs` ở blas_parallel):
/// a chuyển vị có stride (1, m); b chuyển vị có stride (1, k); out luôn có stride (n, 1).
#[allow(clippy::too_many_arguments)]
fn h23_matmul(
    dtype: i32,
    m: usize,
    k: usize,
    n: usize,
    tr_a: bool,
    tr_b: bool,
    a: *mut c_void,
    b: *mut c_void,
    out: *mut c_void,
    ws: *mut c_void,
) -> i32 {
    let (m, k, n) = (m as i64, k as i64, n as i64);
    let a_stride = if tr_a { [1, m] } else { [k, 1] };
    let b_stride = if tr_b { [1, k] } else { [n, 1] };
    let to = h23_desc(out, dtype, [m, n], [n, 1]);
    let ta = h23_desc(a, dtype, [m, k], a_stride);
    let tb = h23_desc(b, dtype, [k, n], b_stride);
    // SAFETY: descriptor và buffer (ws: WS_BYTES byte, căn 64) sống tới hết lời gọi.
    unsafe { mll_matmul(&to, &ta, &tb, ws, WS_BYTES) }
}

/// H23. Sau init theo chuỗi ấm mới (7 bước 128), matmul cỡ lớn
/// không ánh xạ thêm. f32 và f64, NN/NT/TN/TT ở 512³; f32 NN ở 1024³;
/// a = b = 1, out điền NaN trước. Mỗi lần: status OK và mọi phần tử out bằng K.
/// ΔVmSize và ΔVmData giữa hai lần đọc /proc/self/status đều phải bằng 0.
/// Mọi tensor và workspace được cấp TRƯỚC lần đọc VmSize đầu tiên.
fn h23_chuoi_am() {
    const MLL_F64_LOCAL: i32 = 1;
    let mut a32 = vec![1.0f32; 512 * 512];
    let mut b32 = vec![1.0f32; 512 * 512];
    let mut o32 = vec![f32::NAN; 512 * 512];
    let mut a64 = vec![1.0f64; 512 * 512];
    let mut b64 = vec![1.0f64; 512 * 512];
    let mut o64 = vec![f64::NAN; 512 * 512];
    let mut a32_big = vec![1.0f32; 1024 * 1024];
    let mut b32_big = vec![1.0f32; 1024 * 1024];
    let mut o32_big = vec![f32::NAN; 1024 * 1024];
    let mut ws = Box::new(WsBuf([0u8; WS_BYTES]));
    let ws_ptr = ws.0.as_mut_ptr() as *mut c_void;
    let mut buf = WarmupBuffer::new();
    let r = init(&mut buf);
    assert!(
        matches!(r, Ok(InitOutcome::Ran(_))),
        "init phải Ok (Ran): {:?}",
        r
    );
    let before = snap();
    let forms = [(false, false), (false, true), (true, false), (true, true)];
    for &(tr_a, tr_b) in &forms {
        o32.fill(f32::NAN);
        let st = h23_matmul(
            MLL_F32,
            512,
            512,
            512,
            tr_a,
            tr_b,
            a32.as_mut_ptr() as *mut c_void,
            b32.as_mut_ptr() as *mut c_void,
            o32.as_mut_ptr() as *mut c_void,
            ws_ptr,
        );
        assert_eq!(
            st, MLL_OK,
            "H23 f32 512 tr_a={tr_a} tr_b={tr_b}: mã trạng thái"
        );
        assert!(
            o32.iter().all(|&v| v == 512.0),
            "H23 f32 512 tr_a={tr_a} tr_b={tr_b}: out phải bằng K = 512"
        );
        o64.fill(f64::NAN);
        let st = h23_matmul(
            MLL_F64_LOCAL,
            512,
            512,
            512,
            tr_a,
            tr_b,
            a64.as_mut_ptr() as *mut c_void,
            b64.as_mut_ptr() as *mut c_void,
            o64.as_mut_ptr() as *mut c_void,
            ws_ptr,
        );
        assert_eq!(
            st, MLL_OK,
            "H23 f64 512 tr_a={tr_a} tr_b={tr_b}: mã trạng thái"
        );
        assert!(
            o64.iter().all(|&v| v == 512.0),
            "H23 f64 512 tr_a={tr_a} tr_b={tr_b}: out phải bằng K = 512"
        );
    }
    o32_big.fill(f32::NAN);
    let st = h23_matmul(
        MLL_F32,
        1024,
        1024,
        1024,
        false,
        false,
        a32_big.as_mut_ptr() as *mut c_void,
        b32_big.as_mut_ptr() as *mut c_void,
        o32_big.as_mut_ptr() as *mut c_void,
        ws_ptr,
    );
    assert_eq!(st, MLL_OK, "H23 f32 1024 NN: mã trạng thái");
    assert!(
        o32_big.iter().all(|&v| v == 1024.0),
        "H23 f32 1024 NN: out phải bằng K = 1024"
    );
    let after = snap();
    let d_size = after.st.vmsize_kb as i64 - before.st.vmsize_kb as i64;
    let d_data = after.st.vmdata_kb as i64 - before.st.vmdata_kb as i64;
    assert_eq!(
        d_size, 0,
        "ΔVmSize sau matmul phải 0 (sau init không ánh xạ)"
    );
    assert_eq!(
        d_data, 0,
        "ΔVmData sau matmul phải 0 (sau init không ánh xạ)"
    );
    println!("H23 ΔVmSize={} kB ΔVmData={} kB", d_size, d_data);
}

/// Tên các ca chạy trong tiến trình con (29 tiến trình). H14 và H17 chạy ở cha.
const CHILD_CASES: [&str; 29] = [
    "H1",
    "H2-127",
    "H2-263",
    "H2-264",
    "H2-265",
    "H3-127",
    "H3-263",
    "H3-264",
    "H3-265",
    "H4",
    "H5",
    "H6",
    "H7",
    "H8",
    "H9",
    "H10",
    "H11",
    "H12-AS",
    "H12-DATA",
    "H13",
    "H15",
    "H16",
    "H18",
    "H19",
    "H20",
    "H21_sig_ign_inherit",
    "H17-rerun",
    "H22-R0116",
    "H23",
];

fn run_case(name: &str) {
    match name {
        "H1" => h1(),
        "H2-127" => rlimit_case(RlimitKind::As, 127),
        "H2-263" => rlimit_case(RlimitKind::As, 263),
        "H2-264" => rlimit_case(RlimitKind::As, 264),
        "H2-265" => rlimit_case(RlimitKind::As, 265),
        "H3-127" => rlimit_case(RlimitKind::Data, 127),
        "H3-263" => rlimit_case(RlimitKind::Data, 263),
        "H3-264" => rlimit_case(RlimitKind::Data, 264),
        "H3-265" => rlimit_case(RlimitKind::Data, 265),
        "H4" => h4(),
        "H5" => h5(),
        "H6" => h6(),
        "H7" => h7(),
        "H8" => h8(),
        "H9" => h9(),
        "H10" => h10(),
        "H11" => h11(),
        "H12-AS" => h12(RlimitKind::As),
        "H12-DATA" => h12(RlimitKind::Data),
        "H13" => h13(),
        "H15" => h15(),
        "H16" => h16(),
        "H18" => h18(),
        "H19" => h19(),
        "H20" => h20(),
        "H21_sig_ign_inherit" => h21(),
        "H17-rerun" => h17_rerun(),
        "H22-R0116" => h22_r0116(),
        "H23" => h23_chuoi_am(),
        other => panic!("không có ca `{}`", other),
    }
}

fn run_child(name: &str) -> i32 {
    // Khởi tạo bộ đệm stdout trước mọi giới hạn rlimit (H2–H4 và H12 đặt rlimit trong ca).
    let _ = std::io::stdout().flush();
    run_case(name);
    println!("CASE_OK {}", name);
    0
}

struct Outcome {
    status: ExitStatus,
    stdout: String,
    stderr: String,
    elapsed: Duration,
    timed_out: bool,
}

/// Chạy `exe args` trong tiến trình con; đọc stdout và stderr trong luồng riêng; kill khi quá TIMEOUT.
fn spawn_child(exe: &Path, args: &[&str]) -> Outcome {
    let start = Instant::now();
    let mut child = Command::new(exe)
        .args(args)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn tiến trình con");
    let mut so = child.stdout.take().expect("pipe stdout");
    let mut se = child.stderr.take().expect("pipe stderr");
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
                    break child.wait().expect("wait sau kill");
                }
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => panic!("try_wait: {}", e),
        }
    };
    let elapsed = start.elapsed();
    let stdout = th_out.join().unwrap_or_default();
    let stderr = th_err.join().unwrap_or_default();
    Outcome {
        status,
        stdout,
        stderr,
        elapsed,
        timed_out,
    }
}

/// Kỳ vọng theo ca. chết vì SIGALRM trong [0.9, 3) s, không "returned". chết vì SIGALRM trong [10, 12] s. chết vì SIGALRM trong [0.9, 3) s, không AFTER_SLEEP và không "returned".
/// Ca còn lại: exit 0 và có dòng CASE_OK.
fn verdict(name: &str, o: &Outcome) -> Result<String, String> {
    if o.timed_out {
        return Err(format!("quá {:?}, tiến trình bị kill", TIMEOUT));
    }
    let t = o.elapsed.as_secs_f64();
    let sig = o.status.signal();
    if name == "H11" {
        if sig != Some(SIGALRM) {
            return Err(format!(
                "mong chết vì signal {}, được {:?}",
                SIGALRM, o.status
            ));
        }
        if o.stdout.contains("returned") {
            return Err("timed() đã trả về: bộ hẹn giờ không giết tiến trình".to_string());
        }
        if t < 0.9 {
            return Err(format!("chết sau {:.2} s, sớm hơn cận dưới 0.9 s", t));
        }
        if t >= 3.0 {
            return Err(format!("chết sau {:.2} s, không phải trước 3 s", t));
        }
        return Ok(format!("chết vì SIGALRM sau {:.2} s, không in returned", t));
    }
    if name.starts_with("H12") {
        if sig != Some(SIGALRM) {
            return Err(format!(
                "mong chết vì signal {}, được {:?}",
                SIGALRM, o.status
            ));
        }
        if o.stdout.contains("returned") {
            return Err("timed() trả về: OpenBLAS không treo dưới rlimit".to_string());
        }
        if !(10.0..=12.0).contains(&t) {
            return Err(format!(
                "chết sau {:.2} s, ngoài [10, 12] s quanh TIMER_SECS = 10",
                t
            ));
        }
        return Ok(format!("chết vì SIGALRM sau {:.2} s", t));
    }
    if name.starts_with("H21") {
        if sig != Some(SIGALRM) {
            return Err(format!(
                "mong chết vì signal {}, được {:?}",
                SIGALRM, o.status
            ));
        }
        if o.stdout.contains("AFTER_SLEEP") || o.stdout.contains("returned") {
            return Err(
                "chạy tới phần sau ngủ: SIGALRM bị bỏ qua, timed() không đặt lại SIG_DFL"
                    .to_string(),
            );
        }
        if t < 0.9 || t >= 3.0 {
            return Err(format!("chết sau {:.2} s, ngoài [0.9, 3) s quanh 1 s", t));
        }
        return Ok(format!(
            "chết vì SIGALRM sau {:.2} s, không chạy tới phần sau ngủ",
            t
        ));
    }
    if o.status.code() == Some(0) && o.stdout.contains("CASE_OK") {
        Ok(format!("{:.2} s", t))
    } else {
        let head: String = o.stderr.chars().take(400).collect();
        Err(format!("status {:?}; stderr: {}", o.status, head))
    }
}

fn record(name: &str, v: Result<String, String>, n_pass: &mut usize, fails: &mut Vec<String>) {
    match v {
        Ok(msg) => {
            *n_pass += 1;
            println!("PASS {}: {}", name, msg);
        }
        Err(msg) => {
            println!("FAIL {}: {}", name, msg);
            fails.push(format!("{}: {}", name, msg));
        }
    }
}

/// H17 (kiểm thuần ở tiến trình cha): hằng và phép tính headroom của crate, không đọc nguồn.
/// điều 3: một ngưỡng 270336 kB cho mọi lần chạy.
fn h17() -> Result<String, String> {
    let mut bad: Vec<String> = Vec::new();
    if H_REQ_KB != 270_336 {
        bad.push(format!("H_REQ_KB = {}", H_REQ_KB));
    }
    if PROBE_BYTES as u64 != 270_336 * 1024 {
        bad.push(format!("PROBE_BYTES = {}", PROBE_BYTES));
    }
    if !Headroom::Kb(270_336).meets_req() {
        bad.push("Kb(270336) phải đạt".to_string());
    }
    if Headroom::Kb(270_335).meets_req() {
        bad.push("Kb(270335) không được đạt".to_string());
    }
    if Headroom::Kb(DELTA_MAX_KB as u64).meets_req() {
        bad.push("Kb(139264) không được đạt".to_string());
    }
    if !Headroom::Unlimited.meets_req() {
        bad.push("Unlimited phải đạt".to_string());
    }
    if Headroom::Negative.meets_req() {
        bad.push("Negative không được đạt".to_string());
    }
    if headroom_kb((100_000 + 270_336) * 1024, 100_000) != Headroom::Kb(270_336) {
        bad.push("headroom_kb((100000 + 270336) * 1024, 100000) phải bằng Kb(270336)".to_string());
    }
    if headroom_kb(RLIM_INFINITY, 5) != Headroom::Unlimited {
        bad.push("headroom_kb(RLIM_INFINITY, 5) phải bằng Unlimited".to_string());
    }
    if headroom_kb(4096, 8) != Headroom::Negative {
        bad.push("headroom_kb(4096, 8) phải bằng Negative".to_string());
    }
    if bad.is_empty() {
        Ok("H_REQ 270336 kB; 9 phép kiểm headroom đạt".to_string())
    } else {
        Err(bad.join("; "))
    }
}

// ---------------------------------------------------------------------------------------------
// strace -f -e trace=memory,write trên ca H1; phân tích sự kiện mmap/munmap trong vùng init
// Nguồn: điều 1 (một vùng 134217728 B), 3(c) (mmap thử 276824064 B, munmap ngay,
// không MAP_SHARED, không MAP_NORESERVE), 4 (đúng một mmap 128 MiB trong chuỗi ấm).
// ---------------------------------------------------------------------------------------------

#[derive(Debug)]
struct MapEv {
    unmap: bool,
    addr: u64,
    len: u64,
    raw: String,
}

fn parse_hex(s: &str) -> Option<u64> {
    u64::from_str_radix(s.trim().trim_start_matches("0x"), 16).ok()
}

/// Một dòng `strace -f` thành sự kiện mmap/munmap; các dòng khác bị bỏ qua.
fn parse_map_event(line: &str) -> Option<MapEv> {
    let body = line.trim_start_matches(|c: char| c.is_ascii_digit() || c == ' ');
    let (unmap, rest) = if let Some(r) = body.strip_prefix("munmap(") {
        (true, r)
    } else {
        (false, body.strip_prefix("mmap(")?)
    };
    let parts: Vec<&str> = rest.split(", ").collect();
    let (addr, len) = if unmap {
        // munmap(ADDR, LEN) = 0
        let addr = parse_hex(parts.first()?)?;
        let len: u64 = parts.get(1)?.split(')').next()?.parse().ok()?;
        (addr, len)
    } else {
        // mmap(NULL, LEN, PROT, FLAGS, -1, 0) = ADDR
        let len: u64 = parts.get(1)?.parse().ok()?;
        let addr = parse_hex(line.rsplit("= ").next()?)?;
        (addr, len)
    };
    Some(MapEv {
        unmap,
        addr,
        len,
        raw: line.to_string(),
    })
}

fn analyze_trace(text: &str) -> Result<String, String> {
    const PROBE: u64 = 276_824_064;
    const REGION: u64 = 134_217_728;
    const TWO_MIB: u64 = 2 * 1024 * 1024;
    let lines: Vec<&str> = text.lines().collect();
    let b = match lines
        .iter()
        .position(|l| l.contains("write(2, \"INIT_BEGIN"))
    {
        Some(i) => i,
        None => return Err("không thấy INIT_BEGIN trong trace".to_string()),
    };
    let e = match lines.iter().position(|l| l.contains("write(2, \"INIT_END")) {
        Some(i) => i,
        None => return Err("không thấy INIT_END trong trace".to_string()),
    };
    if e <= b {
        return Err("INIT_END đứng trước INIT_BEGIN".to_string());
    }
    let evs: Vec<MapEv> = lines[b + 1..e]
        .iter()
        .filter_map(|l| parse_map_event(l))
        .collect();
    let probes: Vec<usize> = (0..evs.len())
        .filter(|&i| !evs[i].unmap && evs[i].len == PROBE)
        .collect();
    let regions: Vec<usize> = (0..evs.len())
        .filter(|&i| !evs[i].unmap && evs[i].len == REGION)
        .collect();
    if probes.len() != 1 || regions.len() != 1 {
        return Err(format!(
            "cần đúng 1 mmap {} và 1 mmap {} trong init; được {} và {}",
            PROBE,
            REGION,
            probes.len(),
            regions.len()
        ));
    }
    let p = probes[0];
    let g = regions[0];
    let others = evs
        .iter()
        .filter(|x| {
            !x.unmap
                && x.len >= TWO_MIB
                && x.len != PROBE
                && x.len != REGION
                && x.raw.contains("PROT_WRITE")
        })
        .count();
    if others != 0 {
        return Err(format!(
            "{} ánh xạ ghi được ≥ 2 MiB khác trong init",
            others
        ));
    }
    for &i in &[p, g] {
        let r = &evs[i].raw;
        if !(r.contains("MAP_PRIVATE|MAP_ANONYMOUS")
            && !r.contains("MAP_SHARED")
            && !r.contains("MAP_NORESERVE"))
        {
            return Err(format!("cờ ánh xạ không đúng: {}", r));
        }
    }
    let next = match evs.get(p + 1) {
        Some(n) => n,
        None => return Err("không có sự kiện sau mmap thử".to_string()),
    };
    if !(next.unmap && next.addr == evs[p].addr && next.len == PROBE) {
        return Err(format!("munmap không đi ngay sau mmap thử: {}", next.raw));
    }
    if g < p {
        return Err("vùng 128 MiB được ánh xạ trước mmap thử".to_string());
    }
    Ok(format!(
        "{} sự kiện trong init: mmap 264 MiB rồi munmap ngay; đúng 1 vùng 128 MiB; không ánh xạ ghi được khác ≥ 2 MiB",
        evs.len()
    ))
}

fn h14_strace(exe: &Path) -> Result<String, String> {
    let trace =
        std::env::temp_dir().join(format!("mll_blas_init_h14_{}.trace", std::process::id()));
    let st = Command::new("strace")
        .args(["-f", "-e", "trace=memory,write", "-o"])
        .arg(&trace)
        .arg(exe)
        .args(["--case", "H1"])
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map_err(|e| format!("không chạy được strace ({}); ca không được bỏ qua", e))?;
    if !st.success() {
        return Err(format!("strace/H1 thoát với {:?}", st));
    }
    let text = std::fs::read_to_string(&trace).map_err(|e| format!("đọc trace: {}", e))?;
    let _ = std::fs::remove_file(&trace);
    analyze_trace(&text)
}

// ---------------------------------------------------------------------------------------------
// main: cha điều phối; tiến trình con nhận `--case <tên>`
// ---------------------------------------------------------------------------------------------

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    if argv.len() == 3 && argv[1] == "--case" {
        std::process::exit(run_child(&argv[2]));
    }
    let exe = std::env::current_exe().expect("current_exe");
    let mut n_pass = 0usize;
    let mut fails: Vec<String> = Vec::new();

    let r17 = h17();
    record("H17", r17, &mut n_pass, &mut fails);

    for name in CHILD_CASES {
        let o = spawn_child(&exe, &["--case", name]);
        for line in o.stdout.lines().filter(|l| !l.starts_with("CASE_OK")) {
            println!("    {}", line);
        }
        let v = verdict(name, &o);
        record(name, v, &mut n_pass, &mut fails);
    }

    let r14 = h14_strace(&exe);
    record("H14", r14, &mut n_pass, &mut fails);

    println!(
        "KẾT QUẢ: {} PASS, {} FAIL (31 lần chạy: 29 tiến trình con, 1 strace, 1 kiểm thuần)",
        n_pass,
        fails.len()
    );
    if !fails.is_empty() {
        for f in &fails {
            eprintln!("FAIL {}", f);
        }
        std::process::exit(1);
    }
}

//! Pha 2 của init: `init_parallel`, worker `mll-blas-1`, dispatcher song song.
//!
//! Ca G1–G2 (thuần, tiến trình cha) và P1–P11 (P7 chỉ chạy khi gọi tường minh). Mọi ca chạy trong tiến trình con: init đặt trạng thái
//! theo tiến trình (bộ hẹn giờ, số vùng đệm OpenBLAS, worker), nên tiến trình test cha không gọi init.
//! harness = false (Cargo.toml), như tests/blas_init.rs: init đòi tiến trình đúng một luồng (N0038),
//! nên thân ca chạy trên luồng chính của tiến trình con, không trong luồng libtest. Tiến trình con:
//! chạy lại chính binary với `--case <tên ca>` và `MLL_BLAS_PAR_CPUS=<cpu,cpu>` (luồng chính tự ghim
//! bằng sched_setaffinity trước init).
//! Ca cần hai nhân vật lý khác nhau đọc
//! /sys/devices/system/cpu/cpu*/topology/core_id; không tìm được thì in `SKIP` kèm lý do và ca coi là qua
//! (đếm riêng trong dòng KẾT QUẢ).
//!
//! Chạy: `cargo test -p mll-backend-cpu --test blas_parallel`
//!       P7: `cargo test -p mll-backend-cpu --test blas_parallel -- --ignored` (chỉ P7) hoặc
//!       `-- --include-ignored` (mọi ca), hoặc đặt MLL_BLAS_PAR_P7=1.

use std::ffi::c_void;
use std::io::Read;
use std::process::Command;
use std::ptr;
use std::time::Instant;

use mll_backend_cpu::blas_init::{
    PARALLEL_MAX_ROUNDS, PARALLEL_THREADS, ParallelOutcome, SequentialReason, WarmupBuffer, init,
    init_parallel, openblas_regions, parallel_ready,
};
use mll_backend_cpu::dispatch::{
    DispatchError, blas_pair_backward_shape_ok, blas_pair_shape_ok,
    dispatch_matmul_backward_checked, dispatch_matmul_checked,
};
use mll_backend_cpu::ffi::{MLL_E_ALIAS, MLL_E_SHAPE, MLL_MAX_DIMS, MLL_OK, MllTensor};
use mll_backend_cpu::kernels::{
    mll_matmul, mll_matmul_backward, mll_matmul_backward_check, mll_matmul_backward_workspace,
};

const CPUS_ENV: &str = "MLL_BLAS_PAR_CPUS";
/// Kích thước một vùng đệm OpenBLAS (đo: 2 vùng 128 MiB sau pha 2).
const BUF_BYTES: u64 = 134_217_728;
const MASK_WORDS: usize = 16;
const DT_F64: i32 = 1;
const DT_F32: i32 = 2;

type Spec = (usize, usize, usize, bool, bool);

unsafe extern "C" {
    fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const u64) -> i32;
    fn sched_getaffinity(pid: i32, cpusetsize: usize, mask: *mut u64) -> i32;
}

// ---------------------------------------------------------------------------------------------
// Affinity và topology (chỉ đọc /sys và sched_*affinity)
// ---------------------------------------------------------------------------------------------

fn allowed_cpus() -> Option<Vec<usize>> {
    let mut mask = [0u64; MASK_WORDS];
    // SAFETY: mask có MASK_WORDS u64 (cpu_set_t 1024 bit); pid 0 là luồng gọi.
    let rc = unsafe { sched_getaffinity(0, std::mem::size_of_val(&mask), mask.as_mut_ptr()) };
    if rc != 0 {
        return None;
    }
    Some(
        (0..MASK_WORDS * 64)
            .filter(|&c| ((mask[c / 64] >> (c % 64)) & 1) == 1)
            .collect(),
    )
}

fn pin_to(cpus: &[usize]) -> bool {
    let mut mask = [0u64; MASK_WORDS];
    for &c in cpus {
        if c >= MASK_WORDS * 64 {
            return false;
        }
        mask[c / 64] |= 1u64 << (c % 64);
    }
    // SAFETY: mask đọc-only, đủ kích thước cpu_set_t; pid 0 là luồng gọi.
    unsafe { sched_setaffinity(0, std::mem::size_of_val(&mask), mask.as_ptr()) == 0 }
}

fn core_key(cpu: usize) -> Option<(i64, i64)> {
    let dir = format!("/sys/devices/system/cpu/cpu{cpu}/topology");
    let pkg = std::fs::read_to_string(format!("{dir}/physical_package_id")).ok()?;
    let core = std::fs::read_to_string(format!("{dir}/core_id")).ok()?;
    Some((
        pkg.trim().parse::<i64>().ok()?,
        core.trim().parse::<i64>().ok()?,
    ))
}

/// Hai CPU trong `cpus` thuộc hai nhân vật lý khác nhau (cặp (package, core_id) khác nhau).
fn distinct_core_pair(cpus: &[usize]) -> Option<(usize, usize)> {
    let keyed: Vec<(usize, (i64, i64))> = cpus
        .iter()
        .filter_map(|&c| core_key(c).map(|k| (c, k)))
        .collect();
    let &(first, key) = keyed.first()?;
    let &(second, _) = keyed.iter().find(|&&(_, k)| k != key)?;
    Some((first, second))
}

fn skip(label: &str, why: &str) {
    eprintln!("SKIP {label}: {why}");
}

fn two_core_cpus(label: &str) -> Option<Vec<usize>> {
    let allowed = allowed_cpus().unwrap_or_default();
    match distinct_core_pair(&allowed) {
        Some((a, b)) => Some(vec![a, b]),
        None => {
            skip(
                label,
                &format!(
                    "không có hai nhân vật lý khác nhau trong affinity {allowed:?} \
                     (core_id trong /sys/devices/system/cpu)"
                ),
            );
            None
        }
    }
}

fn one_cpu(label: &str) -> Option<Vec<usize>> {
    let allowed = allowed_cpus().unwrap_or_default();
    match allowed.first() {
        Some(&c) => Some(vec![c]),
        None => {
            skip(label, "affinity rỗng");
            None
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Tiến trình con
// ---------------------------------------------------------------------------------------------

/// Chạy trong tiến trình con, trên luồng chính (init đòi tiến trình đúng một luồng): ghim CPU (nếu
/// có) rồi chạy `body`. `WarmupBuffer` nằm trên stack luồng chính, như ở CLI.
fn run_child_case(name: &str, body: fn()) {
    let cpus: Vec<usize> = std::env::var(CPUS_ENV)
        .unwrap_or_default()
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    if !cpus.is_empty() {
        assert!(pin_to(&cpus), "sched_setaffinity {cpus:?} thất bại");
        assert_eq!(
            allowed_cpus(),
            Some(cpus.clone()),
            "affinity sau khi ghim không khớp"
        );
    }
    body();
    println!("CASE_OK {name}");
}

/// Chạy lại binary này cho đúng một ca trong tiến trình con; Err kèm stderr khi ca hỏng.
fn spawn_child(name: &str, cpus: &[usize]) -> Result<(), String> {
    let exe = std::env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
    let list = cpus
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    let out = Command::new(exe)
        .args(["--case", name])
        .env(CPUS_ENV, list)
        .env("OPENBLAS_NUM_THREADS", "1")
        .env("OMP_NUM_THREADS", "1")
        .output()
        .map_err(|e| format!("chạy tiến trình con {name}: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    print!("{stdout}");
    eprint!("{stderr}");
    if out.status.success() && stdout.contains(&format!("CASE_OK {name}")) {
        Ok(())
    } else {
        Err(format!(
            "ca {name}: tiến trình con {:?}\n--- stderr ---\n{stderr}",
            out.status
        ))
    }
}

// ---------------------------------------------------------------------------------------------
// Đo: vùng đệm 128 MiB (/proc/self/maps) và VmSize/VmData (/proc/self/status)
// ---------------------------------------------------------------------------------------------

/// Số vùng ánh xạ ẩn danh (inode 0) có kích thước đúng BUF_BYTES.
fn buffer_blocks() -> usize {
    let text = std::fs::read_to_string("/proc/self/maps").expect("đọc /proc/self/maps");
    text.lines()
        .filter(|line| {
            let mut f = line.split_whitespace();
            let range = f.next().unwrap_or_default();
            let inode = f.nth(3).unwrap_or_default();
            let Some((lo, hi)) = range.split_once('-') else {
                return false;
            };
            match (u64::from_str_radix(lo, 16), u64::from_str_radix(hi, 16)) {
                (Ok(lo), Ok(hi)) => inode == "0" && hi.checked_sub(lo) == Some(BUF_BYTES),
                _ => false,
            }
        })
        .count()
}

/// (VmSize kB, VmData kB). Không cấp phát heap: đọc vào mảng trên stack.
fn vm_kb() -> (u64, u64) {
    let mut buf = [0u8; 8192];
    let mut file = std::fs::File::open("/proc/self/status").expect("mở /proc/self/status");
    let mut n = 0;
    while n < buf.len() {
        let k = file.read(&mut buf[n..]).expect("đọc /proc/self/status");
        if k == 0 {
            break;
        }
        n += k;
    }
    (
        status_field(&buf[..n], b"VmSize:"),
        status_field(&buf[..n], b"VmData:"),
    )
}

fn status_field(text: &[u8], key: &[u8]) -> u64 {
    text.split(|&c| c == b'\n')
        .find_map(|line| {
            let rest = line.strip_prefix(key)?;
            std::str::from_utf8(rest)
                .ok()?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })
        .expect("thiếu trường trong /proc/self/status")
}

// ---------------------------------------------------------------------------------------------
// Dữ liệu và descriptor
// ---------------------------------------------------------------------------------------------

trait Elem: Copy + std::fmt::Debug {
    const CODE: i32;
    const NAME: &'static str;
    fn from_unit(x: f64) -> Self;
    fn nan() -> Self;
    fn bits(self) -> u64;
}

impl Elem for f32 {
    const CODE: i32 = DT_F32;
    const NAME: &'static str = "f32";
    fn from_unit(x: f64) -> Self {
        x as f32
    }
    fn nan() -> Self {
        f32::NAN
    }
    fn bits(self) -> u64 {
        u64::from(self.to_bits())
    }
}

impl Elem for f64 {
    const CODE: i32 = DT_F64;
    const NAME: &'static str = "f64";
    fn from_unit(x: f64) -> Self {
        x
    }
    fn nan() -> Self {
        f64::NAN
    }
    fn bits(self) -> u64 {
        self.to_bits()
    }
}

/// Giá trị có dấu trong [-1, 1), sinh từ seed (xorshift; không phụ thuộc crate ngoài).
fn unit_values<T: Elem>(len: usize, seed: u64) -> Vec<T> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..len)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 11) as f64 / (1u64 << 53) as f64;
            T::from_unit(2.0 * u - 1.0)
        })
        .collect()
}

fn tensor<T: Elem>(data: *mut T, shape: [i64; 2], stride: [i64; 2]) -> MllTensor {
    let mut sh = [0i64; MLL_MAX_DIMS];
    let mut st = [0i64; MLL_MAX_DIMS];
    sh[..2].copy_from_slice(&shape);
    st[..2].copy_from_slice(&stride);
    MllTensor {
        data: data.cast::<c_void>(),
        dtype: T::CODE,
        ndim: 2,
        shape: sh,
        stride: st,
    }
}

/// Bài toán C = A·B. ta: A lưu (K, M) rồi chuyển vị qua stride (1, M); tb: B lưu (N, K), stride (1, K).
/// Mọi buffer sở hữu bởi Problem, descriptor dựng lại mỗi lần gọi.
struct Problem<T: Elem> {
    m: usize,
    k: usize,
    n: usize,
    ta: bool,
    tb: bool,
    a: Vec<T>,
    b: Vec<T>,
    out: Vec<T>,
}

impl<T: Elem> Problem<T> {
    fn new(m: usize, k: usize, n: usize, ta: bool, tb: bool, seed: u64) -> Self {
        Problem {
            m,
            k,
            n,
            ta,
            tb,
            a: unit_values(m * k, seed),
            b: unit_values(k * n, seed ^ 0xB5AD_4ECE_DA1C_E2A9),
            out: vec![T::nan(); m * n],
        }
    }

    fn descs(&mut self) -> (MllTensor, MllTensor, MllTensor) {
        let (m, k, n) = (self.m as i64, self.k as i64, self.n as i64);
        let a_stride = if self.ta { [1, m] } else { [k, 1] };
        let b_stride = if self.tb { [1, k] } else { [n, 1] };
        let out = tensor(self.out.as_mut_ptr(), [m, n], [n, 1]);
        let a = tensor(self.a.as_mut_ptr(), [m, k], a_stride);
        let b = tensor(self.b.as_mut_ptr(), [k, n], b_stride);
        (out, a, b)
    }

    fn reset_out(&mut self) {
        self.out.fill(T::nan());
    }

    /// mll_matmul trực tiếp (f32/f64 cần 0 byte workspace: ws NULL).
    fn run_direct(&mut self) -> i32 {
        self.reset_out();
        let (o, a, b) = self.descs();
        // SAFETY: descriptor và buffer sống suốt lời gọi; f32/f64 không cần workspace.
        unsafe { mll_matmul(&o, &a, &b, ptr::null_mut(), 0) }
    }

    /// dispatch_matmul_checked (ws NULL, 0 byte: f32/f64 không cần workspace).
    fn run_dispatch(&mut self) -> Result<(), DispatchError> {
        self.reset_out();
        let (o, a, b) = self.descs();
        // SAFETY: như run_direct; gọi sau init trong tiến trình con.
        unsafe { dispatch_matmul_checked(&o, &a, &b, &[], ptr::null_mut(), 0) }
    }

    fn out_bits(&self) -> Vec<u64> {
        self.out.iter().map(|x| x.bits()).collect()
    }
}

/// Bits (grad_a, grad_b) của một lời gọi backward.
type GradBits = (Vec<u64>, Vec<u64>);

/// Bài toán backward của matmul: `a` [m,k] hàng-chính, hoặc lưu (k,m) với stride (1, m) khi
/// `ta`; `b` [k,n] stride (n,1); `grad_out` [m,n]; `grad_a` [m,k] và `grad_b` [k,n] khởi tạo
/// NaN. Mọi buffer sở hữu bởi struct; descriptor dựng lại mỗi lần gọi.
struct BwdProblem<T: Elem> {
    m: usize,
    k: usize,
    n: usize,
    ta: bool,
    a: Vec<T>,
    b: Vec<T>,
    grad_out: Vec<T>,
    grad_a: Vec<T>,
    grad_b: Vec<T>,
}

impl<T: Elem> BwdProblem<T> {
    fn new(m: usize, k: usize, n: usize, ta: bool, seed: u64) -> Self {
        BwdProblem {
            m,
            k,
            n,
            ta,
            a: unit_values(m * k, seed),
            b: unit_values(k * n, seed ^ 0xB5AD_4ECE_DA1C_E2A9),
            grad_out: unit_values(m * n, seed ^ 0x6A09_E667_F3BC_C908),
            grad_a: vec![T::nan(); m * k],
            grad_b: vec![T::nan(); k * n],
        }
    }

    /// Descriptor (grad_a, grad_b, grad_out, a, b), con trỏ lấy từ buffer của struct.
    fn descs(&mut self) -> (MllTensor, MllTensor, MllTensor, MllTensor, MllTensor) {
        let (m, k, n) = (self.m as i64, self.k as i64, self.n as i64);
        let a_stride = if self.ta { [1, m] } else { [k, 1] };
        let ga = tensor(self.grad_a.as_mut_ptr(), [m, k], [k, 1]);
        let gb = tensor(self.grad_b.as_mut_ptr(), [k, n], [n, 1]);
        let go = tensor(self.grad_out.as_mut_ptr(), [m, n], [n, 1]);
        let a = tensor(self.a.as_mut_ptr(), [m, k], a_stride);
        let b = tensor(self.b.as_mut_ptr(), [k, n], [n, 1]);
        (ga, gb, go, a, b)
    }

    fn reset_grads(&mut self) {
        self.grad_a.fill(T::nan());
        self.grad_b.fill(T::nan());
    }

    /// Đường trực tiếp: `mll_matmul_backward`, ws NULL 0 byte (f32/f64 không cần workspace).
    fn run_direct(&mut self) -> i32 {
        self.reset_grads();
        let (ga, gb, go, a, b) = self.descs();
        // SAFETY: descriptor và buffer sống suốt lời gọi; hàm chỉ đọc descriptor.
        let need = unsafe { mll_matmul_backward_workspace(&ga, &gb, &go, &a, &b) };
        assert_eq!(need, 0, "{} backward: workspace phải 0", T::NAME);
        direct_bwd([&ga, &gb, &go, &a, &b])
    }

    /// Đường dispatch: `dispatch_matmul_backward_checked`, ws NULL 0 byte, không cặp cấm.
    fn run_dispatch(&mut self) -> Result<(), DispatchError> {
        self.reset_grads();
        let (ga, gb, go, a, b) = self.descs();
        dispatch_bwd([&ga, &gb, &go, &a, &b])
    }

    /// (grad_a, grad_b) dạng bit.
    fn grad_bits(&self) -> GradBits {
        (bits_of(&self.grad_a), bits_of(&self.grad_b))
    }
}

/// Bit của từng phần tử.
fn bits_of<T: Elem>(xs: &[T]) -> Vec<u64> {
    xs.iter().map(|x| x.bits()).collect()
}

/// Bit của từng buffer f32 theo thứ tự truyền vào.
fn snapshot(bufs: &[&[f32]]) -> Vec<Vec<u64>> {
    bufs.iter().map(|buf| bits_of(buf)).collect()
}

/// `mll_matmul_backward_check`, ws NULL 0 byte; `d` là (grad_a, grad_b, grad_out, a, b).
fn check_bwd(d: [&MllTensor; 5]) -> i32 {
    let [ga, gb, go, a, b] = d;
    // SAFETY: descriptor và buffer sống suốt lời gọi; ws NULL 0 byte.
    unsafe { mll_matmul_backward_check(ga, gb, go, a, b, ptr::null_mut(), 0) }
}

/// `mll_matmul_backward`, ws NULL 0 byte (f32/f64 không cần workspace).
fn direct_bwd(d: [&MllTensor; 5]) -> i32 {
    let [ga, gb, go, a, b] = d;
    // SAFETY: như check_bwd.
    unsafe { mll_matmul_backward(ga, gb, go, a, b, ptr::null_mut(), 0) }
}

/// `dispatch_matmul_backward_checked`, ws NULL 0 byte, không cặp cấm.
fn dispatch_bwd(d: [&MllTensor; 5]) -> Result<(), DispatchError> {
    let [ga, gb, go, a, b] = d;
    // SAFETY: như check_bwd; gọi sau init trong tiến trình con.
    unsafe { dispatch_matmul_backward_checked(ga, gb, go, a, b, &[], ptr::null_mut(), 0) }
}

/// Đáp án của lời gọi trực tiếp (phải MLL_OK), trả bit (grad_a, grad_b).
fn direct_grad_bits<T: Elem>(p: &mut BwdProblem<T>) -> GradBits {
    let st = p.run_direct();
    assert_eq!(st, MLL_OK, "{}: mll_matmul_backward trả {st}", T::NAME);
    p.grad_bits()
}

/// Một lượt dispatch backward cho cả loạt; mỗi bài toán phải trùng bit đáp án.
fn dispatch_series<T: Elem>(jobs: &mut [(BwdProblem<T>, GradBits)]) {
    for (p, want) in jobs.iter_mut() {
        p.run_dispatch().expect("dispatch backward trong loạt");
        assert!(
            p.grad_bits() == *want,
            "{} {}x{}x{} ta={}: dispatch khác mll_matmul_backward",
            T::NAME,
            p.m,
            p.k,
            p.n,
            p.ta
        );
    }
}

/// Lưới P9 cho f32: (m, k, n, ta).
const BWD_F32: [(usize, usize, usize, bool); 6] = [
    (256, 256, 128, false),
    (512, 512, 512, false),
    (300, 7, 2048, false),
    (1, 4096, 1024, false),
    (64, 64, 64, false),
    (256, 384, 192, true),
];

/// Lưới P9 cho f64: (m, k, n, ta).
const BWD_F64: [(usize, usize, usize, bool); 2] = [(256, 256, 128, false), (512, 512, 512, true)];

/// Đầu vào xấu: check, mll_matmul_backward và dispatch đều từ chối với `want`; các buffer trong
/// `bufs` giữ nguyên bit.
fn reject_case(label: &str, want: i32, d: [&MllTensor; 5], bufs: &[&[f32]]) {
    let before = snapshot(bufs);
    assert_eq!(check_bwd(d), want, "{label}: mll_matmul_backward_check");
    assert_eq!(direct_bwd(d), want, "{label}: mll_matmul_backward");
    assert!(dispatch_bwd(d).is_err(), "{label}: dispatch phải Err");
    assert!(snapshot(bufs) == before, "{label}: buffer đổi bit");
}

const TRANSPOSES: [(bool, bool); 4] = [(false, false), (false, true), (true, false), (true, true)];

/// Lưới (M ∈ {24,25,36,37,65,100,257}, N ∈ {2,65,128}, K ∈ {1,7,64,300}) thêm (512, 512, 512).
fn grid_shapes() -> Vec<(usize, usize, usize)> {
    let mut v: Vec<(usize, usize, usize)> = Vec::new();
    for m in [24, 25, 36, 37, 65, 100, 257] {
        for n in [2, 65, 128] {
            for k in [1, 7, 64, 300] {
                v.push((m, k, n));
            }
        }
    }
    v.push((512, 512, 512));
    v
}

/// Mọi shape của lưới × 4 tổ hợp chuyển vị: dispatch (đã Enabled) trùng bit với mll_matmul. Trả số ca.
fn check_bit_identical<T: Elem>() -> usize {
    let mut cases = 0;
    for (idx, (m, k, n)) in grid_shapes().into_iter().enumerate() {
        for (ta, tb) in TRANSPOSES {
            let seed = (idx as u64) * 8 + u64::from(ta) * 2 + u64::from(tb) + 1;
            let mut p = Problem::<T>::new(m, k, n, ta, tb, seed);
            let st = p.run_direct();
            assert_eq!(
                st,
                MLL_OK,
                "{} {m}x{k}x{n} ta={ta} tb={tb}: mll_matmul {st}",
                T::NAME
            );
            let want = p.out_bits();
            p.run_dispatch().unwrap_or_else(|e| {
                panic!("dispatch {} {m}x{k}x{n} ta={ta} tb={tb}: {e:?}", T::NAME)
            });
            assert!(
                p.out_bits() == want,
                "{} {m}x{k}x{n} ta={ta} tb={tb}: dispatch khác mll_matmul từng bit",
                T::NAME
            );
            cases += 1;
        }
    }
    cases
}

/// init rồi init_parallel, mong đợi Enabled và hai vùng đệm.
fn init_ok() {
    let mut buf = WarmupBuffer::new();
    init(&mut buf).expect("init");
}

fn enable() {
    init_ok();
    assert_eq!(
        init_parallel().expect("init_parallel"),
        ParallelOutcome::Enabled
    );
    assert!(parallel_ready(), "parallel_ready phải true sau Enabled");
    assert_eq!(openblas_regions(), 2);
}

// ---------------------------------------------------------------------------------------------
// Thân ca (chạy trong tiến trình con)
// ---------------------------------------------------------------------------------------------

/// P1: ghim 2 nhân vật lý; init, init_parallel = Enabled; regions = 2; đúng một vùng 128 MiB mới.
fn p1_body() {
    assert_eq!(PARALLEL_THREADS, 2);
    assert_eq!(PARALLEL_MAX_ROUNDS, 8);
    init_ok();
    assert_eq!(openblas_regions(), 1, "sau init phải là 1 vùng");
    let before = buffer_blocks();
    let t0 = Instant::now();
    let outcome = init_parallel().expect("init_parallel");
    // Chi phí khởi động của pha 2 (thông tin, không assert): driver chỉ trả khi kế hoạch cần.
    println!(
        "P1 init_parallel_ms={:.1}",
        t0.elapsed().as_secs_f64() * 1e3
    );
    assert_eq!(outcome, ParallelOutcome::Enabled);
    assert!(parallel_ready());
    assert_eq!(openblas_regions(), 2);
    let after = buffer_blocks();
    assert_eq!(
        after,
        before + 1,
        "số vùng 128 MiB phải tăng đúng 1 qua init_parallel"
    );
    assert_eq!(after, 2);
}

/// P2: sau Enabled, loạt dispatch (chia được, gemv, f64, chuyển vị, nhỏ dưới ngưỡng):
/// ΔVmSize = ΔVmData = 0 quanh loạt; vẫn 2 vùng; kết quả đúng.
fn p2_body() {
    enable();
    let shapes32: [Spec; 6] = [
        (512, 512, 512, false, false), // chia được
        (1, 512, 512, false, false),   // gemv: M = 1
        (512, 512, 1, false, false),   // gemv: N = 1
        (256, 256, 256, true, false),  // chuyển vị qua stride (A)
        (256, 384, 192, false, true),  // chuyển vị qua stride (B)
        (24, 1, 2, false, false),      // nhỏ dưới ngưỡng
    ];
    let shapes64: [Spec; 2] = [
        (256, 256, 256, false, false), // f64
        (512, 512, 512, true, true),   // f64, chuyển vị hai bên
    ];
    let mut jobs32: Vec<(Problem<f32>, Vec<u64>)> = Vec::new();
    for (i, &(m, k, n, ta, tb)) in shapes32.iter().enumerate() {
        let mut p = Problem::<f32>::new(m, k, n, ta, tb, 100 + i as u64);
        assert_eq!(p.run_direct(), MLL_OK);
        let want = p.out_bits();
        jobs32.push((p, want));
    }
    let mut jobs64: Vec<(Problem<f64>, Vec<u64>)> = Vec::new();
    for (i, &(m, k, n, ta, tb)) in shapes64.iter().enumerate() {
        let mut p = Problem::<f64>::new(m, k, n, ta, tb, 200 + i as u64);
        assert_eq!(p.run_direct(), MLL_OK);
        let want = p.out_bits();
        jobs64.push((p, want));
    }
    assert_eq!(buffer_blocks(), 2);

    let before = vm_kb();
    for _ in 0..3 {
        for (p, _) in jobs32.iter_mut() {
            p.run_dispatch().expect("dispatch f32 (P2)");
        }
        for (p, _) in jobs64.iter_mut() {
            p.run_dispatch().expect("dispatch f64 (P2)");
        }
    }
    let after = vm_kb();
    assert_eq!(after.0, before.0, "ΔVmSize khác 0 qua loạt dispatch");
    assert_eq!(after.1, before.1, "ΔVmData khác 0 qua loạt dispatch");
    assert_eq!(
        buffer_blocks(),
        2,
        "số vùng 128 MiB phải vẫn 2 sau loạt dispatch"
    );
    for (p, want) in &jobs32 {
        assert!(
            p.out_bits() == *want,
            "f32 {}x{}x{}: dispatch khác mll_matmul",
            p.m,
            p.k,
            p.n
        );
    }
    for (p, want) in &jobs64 {
        assert!(
            p.out_bits() == *want,
            "f64 {}x{}x{}: dispatch khác mll_matmul",
            p.m,
            p.k,
            p.n
        );
    }
}

/// P3: trùng bit, lưới trên và (512, 512, 512), f32 và f64, bốn tổ hợp chuyển vị.
fn p3_body() {
    enable();
    let c32 = check_bit_identical::<f32>();
    let c64 = check_bit_identical::<f64>();
    println!("P3 ca trùng bit: f32={c32} f64={c64}");
}

/// P4: ghim 1 CPU; init_parallel = Sequential(SingleCore); regions = 1; dispatch vẫn đúng.
fn p4_body() {
    init_ok();
    assert_eq!(
        init_parallel().expect("init_parallel"),
        ParallelOutcome::Sequential(SequentialReason::SingleCore)
    );
    assert_eq!(openblas_regions(), 1);
    assert!(!parallel_ready());
    assert_eq!(
        buffer_blocks(),
        1,
        "đường tuần tự không được thêm vùng 128 MiB"
    );
    let c32 = check_bit_identical::<f32>();
    let c64 = check_bit_identical::<f64>();
    println!("P4 ca trùng bit (tuần tự): f32={c32} f64={c64}");
}

/// P5: init_parallel lần hai: cùng kết quả, không vùng mới.
fn p5_body() {
    enable();
    let blocks = buffer_blocks();
    let again = init_parallel().expect("init_parallel lần hai");
    assert_eq!(again, ParallelOutcome::Enabled);
    assert!(parallel_ready());
    assert_eq!(openblas_regions(), 2);
    assert_eq!(
        buffer_blocks(),
        blocks,
        "lần gọi thứ hai không được ánh xạ vùng mới"
    );
    assert_eq!(buffer_blocks(), 2);
}

/// P6: init_parallel khi chưa init: Sequential(NotInitialized).
fn p6_body() {
    let r = init_parallel().expect("init_parallel trước init");
    assert_eq!(
        r,
        ParallelOutcome::Sequential(SequentialReason::NotInitialized)
    );
    assert_eq!(openblas_regions(), 0);
    assert!(!parallel_ready());
}

fn time_median_ms(mut f: impl FnMut()) -> f64 {
    for _ in 0..3 {
        f();
    }
    let mut ms: Vec<f64> = (0..15)
        .map(|_| {
            let t0 = Instant::now();
            f();
            t0.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_by(f64::total_cmp);
    ms[ms.len() / 2]
}

/// Số vòng xen kẽ của P7: mỗi vòng đo tuần tự và song song (đảo thứ tự mỗi vòng) để trôi tần số
/// CPU không làm lệch tỉ số; in trung vị từng bên và trung vị tỉ số từng cặp.
const P7_ROUNDS: usize = 9;

fn p7_line<T: Elem>(m: usize, k: usize, n: usize) {
    let mut p = Problem::<T>::new(m, k, n, false, false, 7);
    let (mut seq, mut par, mut ratio) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..P7_ROUNDS {
        let (s, q) = if r % 2 == 0 {
            let s = time_median_ms(|| assert_eq!(p.run_direct(), MLL_OK));
            (s, time_median_ms(|| p.run_dispatch().expect("dispatch P7")))
        } else {
            let q = time_median_ms(|| p.run_dispatch().expect("dispatch P7"));
            (time_median_ms(|| assert_eq!(p.run_direct(), MLL_OK)), q)
        };
        seq.push(s);
        par.push(q);
        ratio.push(s / q);
    }
    let med = |mut v: Vec<f64>| {
        v.sort_by(f64::total_cmp);
        v[v.len() / 2]
    };
    println!(
        "P7 {} {m}x{k}x{n} seq_ms={:.3} par_ms={:.3} seq/par={:.2}",
        T::NAME,
        med(seq),
        med(par),
        med(ratio)
    );
}

/// P7: thời gian (ms, trung vị 15 lần sau 3 lần ấm) của mll_matmul tuần tự và dispatch song song.
fn p7_body() {
    enable();
    for (m, k, n) in [
        (24, 128, 128),
        (65, 512, 512),
        (128, 512, 512),
        (512, 512, 512),
        (64, 64, 64),
        (128, 128, 128),
        (256, 256, 256),
        // Biên quanh 2^21..2^22 (BLAS_PAR_MIN_WORK = 2^22 từ đo này) và lát chỉ 12 hàng.
        (24, 512, 512),
        (24, 300, 300),
        (36, 256, 256),
        (48, 256, 256),
        (100, 128, 200),
        (128, 256, 64),
        (64, 128, 256),
        (24, 2048, 128),
        (300, 64, 128),
    ] {
        p7_line::<f32>(m, k, n);
    }
    for (m, k, n) in [(128, 512, 512), (512, 512, 512)] {
        p7_line::<f64>(m, k, n);
    }
}

fn run_jobs<T: Elem>(mut jobs: Vec<(Problem<T>, Vec<u64>)>) {
    for _ in 0..3 {
        for (p, want) in jobs.iter_mut() {
            p.run_dispatch().expect("dispatch trong luồng");
            assert!(
                p.out_bits() == *want,
                "{}: dispatch song song khác mll_matmul",
                T::NAME
            );
        }
    }
}

/// P8: hai luồng gọi dispatch đồng thời (chốt OpenBLAS); kết quả đúng; vẫn 2 vùng.
fn p8_body() {
    enable();
    let shapes: [Spec; 4] = [
        (512, 512, 512, false, false),
        (256, 256, 256, true, false),
        (1, 512, 512, false, false),
        (24, 1, 2, false, false),
    ];
    // Tham chiếu tính trước trong luồng chính, không gọi mll_matmul trong các luồng dispatch.
    let mut jobs32: Vec<(Problem<f32>, Vec<u64>)> = Vec::new();
    let mut jobs64: Vec<(Problem<f64>, Vec<u64>)> = Vec::new();
    for (i, &(m, k, n, ta, tb)) in shapes.iter().enumerate() {
        let mut p32 = Problem::<f32>::new(m, k, n, ta, tb, 300 + i as u64);
        assert_eq!(p32.run_direct(), MLL_OK);
        let want32 = p32.out_bits();
        jobs32.push((p32, want32));
        let mut p64 = Problem::<f64>::new(m, k, n, ta, tb, 400 + i as u64);
        assert_eq!(p64.run_direct(), MLL_OK);
        let want64 = p64.out_bits();
        jobs64.push((p64, want64));
    }
    std::thread::scope(|s| {
        let h32 = s.spawn(move || run_jobs(jobs32));
        let h64 = s.spawn(move || run_jobs(jobs64));
        h32.join().expect("luồng f32 panic");
        h64.join().expect("luồng f64 panic");
    });
    assert_eq!(
        buffer_blocks(),
        2,
        "số vùng 128 MiB phải vẫn 2 sau gọi đồng thời"
    );
}

/// P9: cặp backward trùng bit (trực tiếp và dispatch) trên lưới. Sau một lượt ấm, ba lượt
/// dispatch không đổi VmSize/VmData, vẫn 2 vùng 128 MiB và đường song song sẵn sàng.
fn p9_body() {
    enable();
    let mut jobs32: Vec<(BwdProblem<f32>, GradBits)> = Vec::new();
    for (i, &(m, k, n, ta)) in BWD_F32.iter().enumerate() {
        let mut p = BwdProblem::<f32>::new(m, k, n, ta, 500 + i as u64);
        let want = direct_grad_bits(&mut p);
        p.run_dispatch().expect("dispatch backward f32 (P9)");
        assert!(
            p.grad_bits() == want,
            "f32 {m}x{k}x{n} ta={ta}: dispatch khác trực tiếp"
        );
        jobs32.push((p, want));
    }
    let mut jobs64: Vec<(BwdProblem<f64>, GradBits)> = Vec::new();
    for (i, &(m, k, n, ta)) in BWD_F64.iter().enumerate() {
        let mut p = BwdProblem::<f64>::new(m, k, n, ta, 600 + i as u64);
        let want = direct_grad_bits(&mut p);
        p.run_dispatch().expect("dispatch backward f64 (P9)");
        assert!(
            p.grad_bits() == want,
            "f64 {m}x{k}x{n} ta={ta}: dispatch khác trực tiếp"
        );
        jobs64.push((p, want));
    }
    // Lượt ấm, rồi đo VmSize/VmData quanh ba lượt của loạt.
    dispatch_series(&mut jobs32);
    dispatch_series(&mut jobs64);
    let before = vm_kb();
    for _ in 0..3 {
        dispatch_series(&mut jobs32);
        dispatch_series(&mut jobs64);
    }
    let after = vm_kb();
    assert_eq!(after.0, before.0, "ΔVmSize khác 0 qua loạt backward");
    assert_eq!(after.1, before.1, "ΔVmData khác 0 qua loạt backward");
    assert_eq!(buffer_blocks(), 2, "số vùng 128 MiB phải vẫn 2");
    assert_eq!(openblas_regions(), 2, "openblas_regions phải vẫn 2");
    assert!(parallel_ready(), "parallel_ready phải true");
}

/// P10: đầu vào xấu bị từ chối cùng mã ở ba đường, không buffer nào đổi bit. Đầu vào hợp lệ
/// qua `check`, còn grad_a và grad_b giữ NaN ban đầu.
fn p10_body() {
    enable();
    let mut a = unit_values::<f32>(256 * 256, 11);
    let mut b = unit_values::<f32>(256 * 128, 12);
    let mut go = unit_values::<f32>(256 * 128, 13);
    let mut go_wide = unit_values::<f32>(256 * 129, 14);
    let mut ga = vec![f32::NAN; 256 * 256];
    let mut gb = vec![f32::NAN; 256 * 128];
    let (a_ptr, b_ptr) = (a.as_mut_ptr(), b.as_mut_ptr());
    let (go_ptr, wide_ptr) = (go.as_mut_ptr(), go_wide.as_mut_ptr());
    let (ga_ptr, gb_ptr) = (ga.as_mut_ptr(), gb.as_mut_ptr());
    let a_t = tensor(a_ptr, [256, 256], [256, 1]);
    let b_t = tensor(b_ptr, [256, 128], [128, 1]);
    let go_t = tensor(go_ptr, [256, 128], [128, 1]);
    let ga_t = tensor(ga_ptr, [256, 256], [256, 1]);
    let gb_t = tensor(gb_ptr, [256, 128], [128, 1]);

    // (a) grad_a dùng buffer của a (cùng shape/stride) → ALIAS.
    let ga_alias = tensor(a_ptr, [256, 256], [256, 1]);
    reject_case(
        "(a) grad_a = a",
        MLL_E_ALIAS,
        [&ga_alias, &gb_t, &go_t, &a_t, &b_t],
        &[&a[..], &b[..], &go[..], &ga[..], &gb[..]],
    );
    // (b) grad_b nằm trong nửa đầu buffer của grad_a → ALIAS.
    let gb_alias = tensor(ga_ptr, [256, 128], [128, 1]);
    reject_case(
        "(b) grad_b trong grad_a",
        MLL_E_ALIAS,
        [&ga_t, &gb_alias, &go_t, &a_t, &b_t],
        &[&a[..], &b[..], &go[..], &ga[..], &gb[..]],
    );
    // (c) grad_out [256, 129] trên buffer 256·129 → SHAPE.
    let go_bad = tensor(wide_ptr, [256, 129], [129, 1]);
    reject_case(
        "(c) grad_out [256, 129]",
        MLL_E_SHAPE,
        [&ga_t, &gb_t, &go_bad, &a_t, &b_t],
        &[&a[..], &b[..], &go_wide[..], &ga[..], &gb[..]],
    );
    // (d) đầu vào hợp lệ: check == MLL_OK, grad_a và grad_b còn NaN ban đầu.
    assert_eq!(
        check_bwd([&ga_t, &gb_t, &go_t, &a_t, &b_t]),
        MLL_OK,
        "(d) đầu vào hợp lệ"
    );
    let nan = u64::from(f32::NAN.to_bits());
    assert!(bits_of(&ga).iter().all(|&x| x == nan), "(d) grad_a bị ghi");
    assert!(bits_of(&gb).iter().all(|&x| x == nan), "(d) grad_b bị ghi");
}

/// P11: một CPU. init_parallel = Sequential(SingleCore), không song song; trực tiếp và dispatch
/// trùng bit ở 512³.
fn p11_body() {
    init_ok();
    assert_eq!(
        init_parallel().expect("init_parallel"),
        ParallelOutcome::Sequential(SequentialReason::SingleCore)
    );
    assert!(!parallel_ready(), "parallel_ready phải false khi tuần tự");
    let mut p = BwdProblem::<f32>::new(512, 512, 512, false, 700);
    let want = direct_grad_bits(&mut p);
    p.run_dispatch().expect("dispatch backward (P11)");
    assert!(
        p.grad_bits() == want,
        "f32 512x512x512: dispatch khác trực tiếp"
    );
}

// ---------------------------------------------------------------------------------------------
// Ca test (cha: tìm CPU và spawn; con: chạy thân ca)
// ---------------------------------------------------------------------------------------------

// ---------------------------------------------------------------------------------------------
// Bảng ca và main (harness = false)
// ---------------------------------------------------------------------------------------------

/// CPU cần cho một ca.
#[derive(Clone, Copy)]
enum Pin {
    /// Hai nhân vật lý khác nhau (không có thì SKIP).
    TwoCores,
    /// Đúng một CPU (không có thì SKIP).
    OneCpu,
    /// Không ghim.
    Free,
}

/// (tên, nhãn, CPU, thân, chỉ chạy khi gọi tường minh).
type Case = (&'static str, &'static str, Pin, fn(), bool);

const CASES: [Case; 11] = [
    (
        "p1_enabled_with_two_physical_cores",
        "P1",
        Pin::TwoCores,
        p1_body,
        false,
    ),
    (
        "p2_dispatch_series_keeps_vm_and_regions",
        "P2",
        Pin::TwoCores,
        p2_body,
        false,
    ),
    (
        "p3_dispatch_bit_identical_to_direct",
        "P3",
        Pin::TwoCores,
        p3_body,
        false,
    ),
    (
        "p4_single_core_sequential_and_correct",
        "P4",
        Pin::OneCpu,
        p4_body,
        false,
    ),
    (
        "p5_second_init_parallel_same_no_new_region",
        "P5",
        Pin::TwoCores,
        p5_body,
        false,
    ),
    (
        "p6_init_parallel_before_init_is_not_initialized",
        "P6",
        Pin::Free,
        p6_body,
        false,
    ),
    ("p7_timing_seq_vs_par", "P7", Pin::TwoCores, p7_body, true),
    (
        "p8_two_threads_dispatch_keeps_regions",
        "P8",
        Pin::TwoCores,
        p8_body,
        false,
    ),
    (
        "p9_matmul_backward_pair_bit_identical",
        "P9",
        Pin::TwoCores,
        p9_body,
        false,
    ),
    (
        "p10_matmul_backward_pair_errors_write_nothing",
        "P10",
        Pin::TwoCores,
        p10_body,
        false,
    ),
    (
        "p11_matmul_backward_single_core_sequential",
        "P11",
        Pin::OneCpu,
        p11_body,
        false,
    ),
];

/// Kiểm thuần (tiến trình cha, không init): biên của `blas_pair_shape_ok`, điều kiện shape dùng
/// chung cho đường cặp của dispatch và cho driver khi quyết chạy pha 2.
fn shape_gate_check() -> Result<(), String> {
    let cases: [((i64, i64, i64), bool); 9] = [
        ((32, 256, 512), true),    // m·n·k = 2^22 đúng ngưỡng
        ((32, 256, 511), false),   // ngay dưới 2^22
        ((24, 1, 174_763), true),  // m = 24 nhỏ nhất, k = 1
        ((23, 4096, 4096), false), // m < 24: không đủ hai lát 12 hàng
        ((4096, 4096, 1), false),  // n = 1 (gemv)
        ((4096, 0, 4096), false),  // k = 0
        ((512, 512, 512), true),
        ((i64::MAX / 2, 4, 4), true), // tràn: nhân bão hòa
        ((128, 128, 128), false),     // 2^21: đo chậm đi ×0,95 khi chia
    ];
    for ((m, k, n), want) in cases {
        if blas_pair_shape_ok(m, k, n) != want {
            return Err(format!("blas_pair_shape_ok({m}, {k}, {n}) phải là {want}"));
        }
    }
    Ok(())
}

/// Kiểm thuần (tiến trình cha, không init): biên của `blas_pair_backward_shape_ok`, điều kiện
/// shape của đường cặp backward (dispatch và driver dùng chung).
fn backward_shape_gate_check() -> Result<(), String> {
    let cases: [((i64, i64, i64), bool); 10] = [
        ((32, 256, 512), true),
        ((32, 256, 511), false),
        ((1, 4096, 1024), true),
        ((4096, 1, 1024), true),
        ((0, 4096, 4096), false),
        ((4096, 0, 4096), false),
        ((4096, 4096, 0), false),
        ((-1, 4096, 4096), false),
        ((i64::MAX / 2, 4, 4), true),
        ((128, 128, 128), false),
    ];
    for ((m, k, n), want) in cases {
        if blas_pair_backward_shape_ok(m, k, n) != want {
            return Err(format!(
                "blas_pair_backward_shape_ok({m}, {k}, {n}) phải là {want}"
            ));
        }
    }
    Ok(())
}

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    if argv.len() == 3 && argv[1] == "--case" {
        let name = argv[2].as_str();
        let Some(&(_, _, _, body, _)) = CASES.iter().find(|c| c.0 == name) else {
            eprintln!("không có ca {name}");
            std::process::exit(2);
        };
        run_child_case(name, body);
        return;
    }
    // Tham số khác (vd. `--test-threads=1` cargo chuyển cho mọi binary test) bỏ qua, như blas_init.
    let only_manual = argv.iter().any(|a| a == "--ignored");
    let with_manual = only_manual
        || argv.iter().any(|a| a == "--include-ignored")
        || std::env::var_os("MLL_BLAS_PAR_P7").is_some();
    let (mut n_pass, mut n_skip) = (0usize, 0usize);
    let mut fails: Vec<String> = Vec::new();
    if !only_manual {
        match shape_gate_check() {
            Ok(()) => {
                println!("PASS G1 shape_gate_check");
                n_pass += 1;
            }
            Err(e) => {
                println!("FAIL G1 shape_gate_check");
                fails.push(e);
            }
        }
        match backward_shape_gate_check() {
            Ok(()) => {
                println!("PASS G2 backward_shape_gate_check");
                n_pass += 1;
            }
            Err(e) => {
                println!("FAIL G2 backward_shape_gate_check");
                fails.push(e);
            }
        }
    }
    for &(name, label, pin, _, manual) in &CASES {
        if (manual && !with_manual) || (!manual && only_manual) {
            continue;
        }
        let cpus = match pin {
            Pin::TwoCores => two_core_cpus(label),
            Pin::OneCpu => one_cpu(label),
            Pin::Free => Some(Vec::new()),
        };
        let Some(cpus) = cpus else {
            n_skip += 1;
            continue;
        };
        match spawn_child(name, &cpus) {
            Ok(()) => {
                println!("PASS {label} {name}");
                n_pass += 1;
            }
            Err(e) => {
                println!("FAIL {label} {name}");
                fails.push(e);
            }
        }
    }
    println!(
        "KẾT QUẢ blas_parallel: {n_pass} PASS, {} FAIL, {n_skip} SKIP",
        fails.len()
    );
    if !fails.is_empty() {
        for f in &fails {
            eprintln!("FAIL {f}");
        }
        std::process::exit(1);
    }
}

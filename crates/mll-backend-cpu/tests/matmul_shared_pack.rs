//! Đường nhanh f32 làn fast: panel A (khi có từ hai tile cột) và panel B (khi có từ hai tile
//! hàng) được đóng gói một lần cho cả lượt, vào đoạn ws dùng chung. Hai điều được kiểm:
//! kết quả khớp mô hình tham chiếu f64 trong dung sai (bắt lỗi bố cục panel), và đường tuần tự
//! bit-giống đường executor hai luồng (bắt lỗi thứ tự giữa pha đóng gói và pha tính).
use mll_backend_cpu::ffi::{MLL_MAX_DIMS, MLL_OK, MllTensor};
use mll_backend_cpu::kernels;
use mll_core::dtype::DType;
use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ffi::c_void;

/// Bộ nhớ căn 64 byte, giải phóng khi rơi khỏi phạm vi.
struct Buf {
    ptr: *mut u8,
    layout: Layout,
}

impl Buf {
    fn new(bytes: usize) -> Self {
        let layout = Layout::from_size_align(bytes.max(64), 64).unwrap();
        let ptr = unsafe { alloc_zeroed(layout) };
        assert!(!ptr.is_null());
        Buf { ptr, layout }
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        unsafe { dealloc(self.ptr, self.layout) }
    }
}

/// Executor do caller cấp và sở hữu. Hợp đồng executor: pool không được giải phóng khi còn
/// tiến trình, nên bộ nhớ của nó được giữ lại cố ý.
fn leaked_executor(threads: i32) -> *mut c_void {
    let size = unsafe { kernels::mll_matmul_avx2_executor_size() };
    let align = unsafe { kernels::mll_matmul_avx2_executor_align() };
    assert!(align <= 64);
    let ptr = unsafe { alloc_zeroed(Layout::from_size_align(size.max(64), 64).unwrap()) };
    assert!(!ptr.is_null());
    unsafe { kernels::mll_matmul_avx2_executor_init(ptr.cast(), threads) };
    ptr.cast()
}

fn desc(data: *mut c_void, rows: usize, cols: usize, s_row: i64, s_col: i64) -> MllTensor {
    let mut shape = [0i64; MLL_MAX_DIMS];
    let mut stride = [0i64; MLL_MAX_DIMS];
    shape[0] = rows as i64;
    shape[1] = cols as i64;
    stride[0] = s_row;
    stride[1] = s_col;
    MllTensor {
        data,
        dtype: DType::F32.code(),
        ndim: 2,
        shape,
        stride,
    }
}

fn fill(buf: &mut [f32], seed: &mut u64) {
    for v in buf.iter_mut() {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *v = ((*seed >> 40) as u32 as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
    }
}

/// Một bài toán: giá trị logic A [m x k] và B [k x n] theo hàng-chính, cùng cờ layout cột-chính.
struct Case {
    m: usize,
    k: usize,
    n: usize,
    col_a: bool,
    col_b: bool,
    a: Vec<f32>,
    b: Vec<f32>,
}

/// Bộ nhớ của A theo layout: hàng-chính (i*k + kk) hoặc cột-chính (i + kk*m).
fn mem_a(c: &Case) -> Vec<f32> {
    let mut mem = vec![0f32; c.m * c.k];
    for i in 0..c.m {
        for kk in 0..c.k {
            let idx = if c.col_a { i + kk * c.m } else { i * c.k + kk };
            mem[idx] = c.a[i * c.k + kk];
        }
    }
    mem
}

/// Bộ nhớ của B theo layout: hàng-chính (kk*n + j) hoặc cột-chính (kk + j*k).
fn mem_b(c: &Case) -> Vec<f32> {
    let mut mem = vec![0f32; c.k * c.n];
    for kk in 0..c.k {
        for j in 0..c.n {
            let idx = if c.col_b { kk + j * c.k } else { kk * c.n + j };
            mem[idx] = c.b[kk * c.n + j];
        }
    }
    mem
}

/// Chạy matmul; `exec` None là đường tuần tự, Some là đường executor. Trả về C hàng-chính.
fn run(c: &Case, exec: Option<*mut c_void>) -> Vec<f32> {
    let mut a_mem = mem_a(c);
    let mut b_mem = mem_b(c);
    let (a_s0, a_s1) = if c.col_a {
        (1, c.m as i64)
    } else {
        (c.k as i64, 1)
    };
    let (b_s0, b_s1) = if c.col_b {
        (1, c.k as i64)
    } else {
        (c.n as i64, 1)
    };
    let mut out = vec![0f32; c.m * c.n];
    let da = desc(a_mem.as_mut_ptr().cast(), c.m, c.k, a_s0, a_s1);
    let db = desc(b_mem.as_mut_ptr().cast(), c.k, c.n, b_s0, b_s1);
    let dout = desc(out.as_mut_ptr().cast(), c.m, c.n, c.n as i64, 1);
    let status = match exec {
        None => {
            let need = unsafe { kernels::mll_matmul_avx2_workspace(&dout, &da, &db) };
            let ws = Buf::new(need);
            unsafe { kernels::mll_matmul_avx2(&dout, &da, &db, ws.ptr.cast(), need) }
        }
        Some(e) => {
            let need = unsafe { kernels::mll_matmul_avx2_ctx_workspace(e, &dout, &da, &db) };
            let ws = Buf::new(need);
            unsafe { kernels::mll_matmul_avx2_ctx(e, &dout, &da, &db, ws.ptr.cast(), need) }
        }
    };
    assert_eq!(status, MLL_OK, "m={} k={} n={}", c.m, c.k, c.n);
    out
}

/// Tham chiếu f64 và tổng |a*b| theo từng ô, để đặt dung sai theo độ lớn của các số hạng.
fn reference(c: &Case) -> (Vec<f64>, Vec<f64>) {
    let mut val = vec![0f64; c.m * c.n];
    let mut abs_sum = vec![0f64; c.m * c.n];
    for i in 0..c.m {
        for j in 0..c.n {
            let mut s = 0f64;
            let mut sa = 0f64;
            for kk in 0..c.k {
                let p = c.a[i * c.k + kk] as f64 * c.b[kk * c.n + j] as f64;
                s += p;
                sa += p.abs();
            }
            val[i * c.n + j] = s;
            abs_sum[i * c.n + j] = sa;
        }
    }
    (val, abs_sum)
}

/// Các bài toán phủ ba đường đóng gói dùng chung: cả A và B (65x129x65, 70x300x150, 130x257x200,
/// 200x96x129), chỉ A (64x200x130: N > 64 nhưng M = 64), chỉ B (130x200x64: M > 64 nhưng N = 64).
fn cases() -> Vec<Case> {
    let shapes = [
        (65usize, 129usize, 65usize),
        (70, 300, 150),
        (130, 257, 200),
        (64, 200, 130),
        (200, 96, 129),
        (130, 200, 64),
    ];
    let layouts = [(false, false), (true, false), (false, true), (true, true)];
    let mut seed = 0x51A7_ED01_u64;
    let mut out = Vec::new();
    for &(m, k, n) in &shapes {
        for &(col_a, col_b) in &layouts {
            let mut a = vec![0f32; m * k];
            let mut b = vec![0f32; k * n];
            fill(&mut a, &mut seed);
            fill(&mut b, &mut seed);
            out.push(Case {
                m,
                k,
                n,
                col_a,
                col_b,
                a,
                b,
            });
        }
    }
    out
}

fn check_reference(c: &Case, got: &[f32], label: &str) {
    let (val, abs_sum) = reference(c);
    for (idx, (&g, &r)) in got.iter().zip(val.iter()).enumerate() {
        let tol = 1e-4 * abs_sum[idx] + 1e-5;
        assert!(
            (g as f64 - r).abs() <= tol,
            "{label}: m={} k={} n={} colA={} colB={} ô {idx}: {g} so với tham chiếu {r} (dung sai {tol})",
            c.m,
            c.k,
            c.n,
            c.col_a,
            c.col_b
        );
    }
}

/// Bỏ qua khi máy không có AVX2 và FMA, như các test matmul khác.
fn have_avx2_fma() -> bool {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        true
    } else {
        eprintln!("bỏ qua máy không có AVX2+FMA");
        false
    }
}

#[test]
fn shared_pack_matches_reference() {
    if !have_avx2_fma() {
        return;
    }
    let exec = leaked_executor(2);
    for c in cases() {
        let serial = run(&c, None);
        check_reference(&c, &serial, "tuần tự");
        let threaded = run(&c, Some(exec));
        check_reference(&c, &threaded, "executor 2 luồng");
    }
}

#[test]
fn shared_pack_threaded_bits_equal_serial() {
    if !have_avx2_fma() {
        return;
    }
    let exec = leaked_executor(2);
    for c in cases() {
        let serial = run(&c, None);
        let threaded = run(&c, Some(exec));
        for (idx, (s, t)) in serial.iter().zip(threaded.iter()).enumerate() {
            assert_eq!(
                s.to_bits(),
                t.to_bits(),
                "m={} k={} n={} colA={} colB={} ô {idx}: tuần tự {s} khác executor {t}",
                c.m,
                c.k,
                c.n,
                c.col_a,
                c.col_b
            );
        }
    }
}

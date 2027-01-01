//! Ca matmul mép/lớn qua đường runtime Rust (dispatch),
//! gồm các dạng vector M=1/N=1,
//! transposed, f64.
//!
//! Đường runtime: `plan_step` (mll_core) lập StepPlan →
//! `run_step` (crates/mll-backend-cpu/src/dispatch.rs) → theo `route` của planner:
//! Blas → `dispatch_matmul_checked`, Own → `dispatch_matmul_fast_checked`.
//!
//! `harness = false` (Cargo.toml): tiến trình libtest có >1 luồng nên
//! `blas_init::init` luôn bị từ chối ở điều 2(b) (Threads) — xem ghi chú
//! trong tests/dispatch.rs. File này dùng `main` riêng: init BLAS trên
//! luồng chính (tiến trình đúng 1 luồng) TRƯỚC mọi lời gọi kernel, rồi
//! chạy tuần tự mọi ca. Không skip lặng: init hỏng thì FAIL và exit 2,
//! assert trong ca hỏng thì FAIL theo tên ca và exit 1 cuối lượt.
//!
//! Batch broadcast: MatmulCallSpec của planner chỉ mô tả 2D
//! (crates/mll-core/src/plan/planner.rs: `MatmulOperandSpec{rows,cols,...}`,
//! OwnBatched chưa bao giờ được chọn) nên StepPlan không biểu diễn được
//! batch. Ca batch ở file này đi qua wrapper công khai
//! `dispatch_matmul_checked` với descriptor 3D (kernel ref hỗ trợ batch
//! broadcast theo csrc/ref/matmul.h) và được ghi rõ như vậy trong report.

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};

use mll_backend_cpu::blas_init::{WarmupBuffer, init as blas_init};
use mll_backend_cpu::dispatch::{
    StepRunOptions, TensorBinding, dispatch_matmul_checked, dispatch_matmul_fast_checked,
    require_blas_ready, run_step,
};
use mll_backend_cpu::ffi::MllTensor;
use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{
    KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanConfig, SessionPlanInput, TensorSpec,
    plan_step,
};

// ---------------------------------------------------------------------------------------------
// Giá trị kiểm tất định theo chỉ số (không RNG), chuyển về dtype lưu trữ.
// Công thức dùng mẫu `/3.0` (không phải dyadic) để phép cộng f32 thật sự có
// làm tròn; tham chiếu tự tính từ đúng giá trị đã lưu (cast một lần) sang f64.
// ---------------------------------------------------------------------------------------------

trait Val: Copy {
    const ESIZE: usize;
    const DTYPE: i32;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn nan_bytes() -> [u8; 8];
    fn write(&self, dst: &mut [u8]);
    fn read(src: &[u8]) -> Self;
}

impl Val for f32 {
    const ESIZE: usize = 4;
    const DTYPE: i32 = 2;
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    fn nan_bytes() -> [u8; 8] {
        padded()
    }
    fn write(&self, dst: &mut [u8]) {
        dst[..4].copy_from_slice(&self.to_ne_bytes());
    }
    fn read(src: &[u8]) -> Self {
        f32::from_ne_bytes(src[..4].try_into().unwrap())
    }
}

impl Val for f64 {
    const ESIZE: usize = 8;
    const DTYPE: i32 = 1;
    fn from_f64(v: f64) -> Self {
        v
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn nan_bytes() -> [u8; 8] {
        f64::NAN.to_ne_bytes()
    }
    fn write(&self, dst: &mut [u8]) {
        dst[..8].copy_from_slice(&self.to_ne_bytes());
    }
    fn read(src: &[u8]) -> Self {
        f64::from_ne_bytes(src[..8].try_into().unwrap())
    }
}

fn padded() -> [u8; 8] {
    let b = f32::NAN.to_ne_bytes();
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&b);
    out
}

fn a_val(i: usize, k: usize) -> f64 {
    (((i * 31 + k * 17 + 7) % 13) as f64 - 6.0) / 3.0
}

fn b_val(k: usize, j: usize) -> f64 {
    (((k * 19 + j * 23 + 5) % 13) as f64 - 6.0) / 3.0
}

/// Đóng gói ma trận logic hàng-chính [rows, cols] vào buffer vật lý theo
/// stride (s0, s1) theo phần tử, đệm 0 ở các ô không thuộc view.
fn scatter<T: Val>(logical: &[T], rows: usize, cols: usize, s0: i64, s1: i64) -> Vec<u8> {
    assert_eq!(logical.len(), rows * cols, "scatter: sai số phần tử logic");
    let extent = if rows == 0 || cols == 0 {
        0
    } else {
        (rows - 1) * (s0 as usize) + (cols - 1) * (s1 as usize) + 1
    };
    let mut buf = vec![0u8; extent * T::ESIZE];
    for i in 0..rows {
        for k in 0..cols {
            let pos = (i * (s0 as usize) + k * (s1 as usize)) * T::ESIZE;
            logical[i * cols + k].write(&mut buf[pos..pos + T::ESIZE]);
        }
    }
    buf
}

fn read_at<T: Val>(arena: &[u8], off: usize, row: usize, col: usize, s0: i64, s1: i64) -> T {
    let pos = off + (row * (s0 as usize) + col * (s1 as usize)) * T::ESIZE;
    T::read(&arena[pos..pos + T::ESIZE])
}

/// Dung sai theo phần tử, so với tham chiếu f64 tích luỹ tuần tự:
/// - f32: ngưỡng
///   `1e-6 + 1e-5 * max(1, sqrt(K)/4) * |ref| + K * 2^-23 * (|a|·|b|)` —
///   chặn `γ_K · (|a|·|b|)` đúng với mọi thứ tự cộng, nên không cần bit-exact
///   với OpenBLAS (thứ tự cộng/vector hoá của cblas không đảm bảo).
/// - f64: `1e-12 + 1e-9 * |ref|` (dung sai f64 chung là 1e-10/1e-12
///   nhưng ở đây tham chiếu là f64 từ đúng input đã lưu nên 1e-9 thừa đủ).
fn tol<T: Val>(k: usize, absret: f64, refv: f64) -> f64 {
    if T::DTYPE == 2 {
        let f = (k as f64).sqrt() / 4.0;
        let f = if f > 1.0 { f } else { 1.0 };
        1e-6 + 1e-5 * f * refv.abs() + (k as f64) * (2.0f64.powi(-23)) * absret
    } else {
        1e-12 + 1e-9 * refv.abs()
    }
}

fn tol_desc<T: Val>() -> &'static str {
    if T::DTYPE == 2 {
        "f32: atol=1e-6 rtol=1e-5*f(K) + K*2^-23*(|a|.|b|) (mọi thứ tự cộng)"
    } else {
        "f64: atol=1e-12 rtol=1e-9"
    }
}

/// Một ca 2D qua StepPlan: plan_step → run_step → dispatch theo route.
/// `a_stride`/`b_stride`/`out_stride` là stride phần tử của descriptor binding;
/// logic a là [m,k], b là [k,n] bất kể bố trí vật lý (chuyển vị = stride cột).
#[allow(clippy::too_many_arguments)]
fn run_step_case<T: Val>(
    name: &str,
    path: KernelPath,
    expected_route: MatmulRoute,
    m: usize,
    k: usize,
    n: usize,
    a_stride: (i64, i64),
    b_stride: (i64, i64),
    out_stride: (i64, i64),
) -> String {
    let a_logical: Vec<T> = (0..m)
        .flat_map(|i| (0..k).map(move |kk| T::from_f64(a_val(i, kk))))
        .collect();
    let b_logical: Vec<T> = (0..k)
        .flat_map(|kk| (0..n).map(move |j| T::from_f64(b_val(kk, j))))
        .collect();
    let a_phys = scatter(&a_logical, m, k, a_stride.0, a_stride.1);
    let b_phys = scatter(&b_logical, k, n, b_stride.0, b_stride.1);
    let out_phys_len =
        ((m - 1) * (out_stride.0 as usize) + (n - 1) * (out_stride.1 as usize) + 1) * T::ESIZE;

    let operand = |tensor: &str, rows: usize, cols: usize, s: (i64, i64)| MatmulOperandSpec {
        tensor: tensor.to_string(),
        rows: rows as u64,
        cols: cols as u64,
        stride0: s.0,
        stride1: s.1,
        element_size_bytes: T::ESIZE as u64,
    };
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: operand("a", m, k, a_stride),
        b: operand("b", k, n, b_stride),
        out: operand("out", m, n, out_stride),
    };
    let tensors = vec![
        TensorSpec::new("a", a_phys.len() as u64, 0, 1),
        TensorSpec::new("b", b_phys.len() as u64, 0, 1),
        TensorSpec::new("out", out_phys_len as u64, 1, 1),
    ];
    let mut config = PlanConfig::train(1 << 30);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: path,
        thread_count: 1,
    };
    let plan = plan_step(&input, &tensors, &[call])
        .unwrap_or_else(|e| panic!("{name}: plan_step lỗi: {e:?}"));
    assert_eq!(plan.matmuls.len(), 1, "{name}: plan phải có đúng 1 matmul");
    assert_eq!(
        plan.matmuls[0].route, expected_route,
        "{name}: route planner khác kỳ vọng (path={path:?})"
    );
    assert!(
        plan.copies.is_empty(),
        "{name}: planner chèn {} copy, kỳ vọng 0 (layout ở ca này kernel nhận thẳng)",
        plan.copies.len()
    );
    assert_eq!(plan.tensors.len(), 3, "{name}: plan phải có đúng 3 tensor");

    let offset_of = |tensor: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == tensor)
            .unwrap_or_else(|| panic!("{name}: thiếu tensor {tensor} trong plan"))
            .offset_bytes as usize
    };
    let (a_off, b_off, out_off) = (offset_of("a"), offset_of("b"), offset_of("out"));

    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    arena[a_off..a_off + a_phys.len()].copy_from_slice(&a_phys);
    arena[b_off..b_off + b_phys.len()].copy_from_slice(&b_phys);
    // Điền sentinel NaN vào mọi ô vật lý của out: ô nào kernel không ghi sẽ lộ.
    let nan = T::nan_bytes();
    for pos in (0..out_phys_len).step_by(T::ESIZE) {
        arena[out_off + pos..out_off + pos + T::ESIZE].copy_from_slice(&nan[..T::ESIZE]);
    }

    let binding = |tensor: &str, rows: i64, cols: i64, s: (i64, i64)| TensorBinding {
        name: tensor.to_string(),
        dtype_code: T::DTYPE,
        shape: vec![rows, cols],
        stride: vec![s.0, s.1],
    };
    let bindings = vec![
        binding("a", m as i64, k as i64, a_stride),
        binding("b", k as i64, n as i64, b_stride),
        binding("out", m as i64, n as i64, out_stride),
    ];
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result.unwrap_or_else(|e| panic!("{name}: run_step lỗi: {e:?}"));

    // So toàn bộ phần tử out với tham chiếu naive f64 tích luỹ theo k tăng dần.
    let mut max_ratio = 0.0f64;
    let mut worst = (0usize, 0usize, 0.0f64, 0.0f64, 0.0f64);
    for i in 0..m {
        for j in 0..n {
            let mut refv = 0.0f64;
            let mut absret = 0.0f64;
            for kk in 0..k {
                let av = a_logical[i * k + kk].to_f64();
                let bv = b_logical[kk * n + j].to_f64();
                refv += av * bv;
                absret += av.abs() * bv.abs();
            }
            let actual: T = read_at(&arena, out_off, i, j, out_stride.0, out_stride.1);
            let actual = actual.to_f64();
            let err = (actual - refv).abs();
            let t = tol::<T>(k, absret, refv);
            let ratio = err / t;
            if ratio > max_ratio {
                max_ratio = ratio;
                worst = (i, j, actual, refv, err);
            }
            assert!(
                actual.is_finite(),
                "{name}: out[{i},{j}] không hữu hạn (actual={actual}, ref={refv})"
            );
        }
    }
    assert!(
        max_ratio <= 1.0,
        "{name}: vượt dung sai: max err/tol={max_ratio:.3e} tại [{},{}] actual={} ref={} err={}",
        worst.0,
        worst.1,
        worst.2,
        worst.3,
        worst.4
    );
    format!(
        "route={expected_route:?} path={path:?} tol[{name}]={} max_err_over_tol={max_ratio:.3e}",
        tol_desc::<T>()
    )
}

// ---------------------------------------------------------------------------------------------
// Ca batch qua wrapper trực tiếp dispatch_matmul_checked (descriptor 3D).
// ---------------------------------------------------------------------------------------------

fn desc<T: Val>(data: *mut c_void, shape: &[i64], stride: &[i64]) -> MllTensor {
    let mut shape8 = [0i64; 8];
    let mut stride8 = [0i64; 8];
    shape8[..shape.len()].copy_from_slice(shape);
    stride8[..stride.len()].copy_from_slice(stride);
    MllTensor {
        data,
        dtype: T::DTYPE,
        ndim: shape.len() as i32,
        shape: shape8,
        stride: stride8,
    }
}

/// a [B, M, K] (f32, hàng-chính) nhân b [K, N] 2D broadcast batch → out [B, M, N].
fn run_batch_a_case() -> String {
    let name = "case6_batch_a3d_times_b2d_blas_wrapper";
    type T = f32;
    let (batch, m, k, n) = (2usize, 3usize, 5usize, 4usize);
    let a_logical: Vec<f32> = (0..batch)
        .flat_map(|bi| {
            (0..m).map(move |i| {
                (0..k).map(move |kk| {
                    T::from_f64((((bi * 101 + i * 31 + kk * 17 + 7) % 13) as f64 - 6.0) / 3.0)
                })
            })
        })
        .flatten()
        .collect();
    let b_logical: Vec<f32> = (0..k)
        .flat_map(|kk| (0..n).map(move |j| T::from_f64(b_val(kk, j))))
        .collect();
    let mut a = a_logical.clone();
    let mut b = b_logical.clone();
    let mut out = vec![f32::NAN; batch * m * n];

    let ta = desc::<T>(
        a.as_mut_ptr() as *mut c_void,
        &[batch as i64, m as i64, k as i64],
        &[(m * k) as i64, k as i64, 1],
    );
    let tb = desc::<T>(
        b.as_mut_ptr() as *mut c_void,
        &[k as i64, n as i64],
        &[n as i64, 1],
    );
    let to = desc::<T>(
        out.as_mut_ptr() as *mut c_void,
        &[batch as i64, m as i64, n as i64],
        &[(m * n) as i64, n as i64, 1],
    );
    let result = unsafe { dispatch_matmul_checked(&to, &ta, &tb, &[], std::ptr::null_mut(), 0) };
    result.unwrap_or_else(|e| panic!("{name}: dispatch_matmul_checked lỗi: {e:?}"));

    let mut max_ratio = 0.0f64;
    for bi in 0..batch {
        for i in 0..m {
            for j in 0..n {
                let mut refv = 0.0f64;
                let mut absret = 0.0f64;
                for kk in 0..k {
                    let av = a_logical[(bi * m + i) * k + kk].to_f64();
                    let bv = b_logical[kk * n + j].to_f64();
                    refv += av * bv;
                    absret += av.abs() * bv.abs();
                }
                let actual = out[(bi * m + i) * n + j].to_f64();
                let err = (actual - refv).abs();
                let ratio = err / tol::<T>(k, absret, refv);
                if ratio > max_ratio {
                    max_ratio = ratio;
                }
                assert!(
                    actual.is_finite() && ratio <= 1.0,
                    "{name}: batch {bi} out[{i},{j}] actual={actual} ref={refv} err/tol={ratio:.3e}"
                );
            }
        }
    }
    format!(
        "wrapper dispatch_matmul_checked (Blas) a[{batch},{m},{k}] x b[{k},{n}] -> out[{batch},{m},{n}] max_err_over_tol={max_ratio:.3e}"
    )
}

/// a [M, K] 2D nhân b [1, K, N] broadcast batch → out [B, M, N] với B=2 lát b khác nhau.
fn run_batch_b_case() -> String {
    let name = "case6_batch_a2d_times_b3d_blas_wrapper";
    type T = f32;
    let (batch, m, k, n) = (2usize, 3usize, 5usize, 4usize);
    let a_logical: Vec<f32> = (0..m)
        .flat_map(|i| (0..k).map(move |kk| T::from_f64(a_val(i, kk))))
        .collect();
    let b_logical: Vec<f32> = (0..batch)
        .flat_map(|bi| {
            (0..k).map(move |kk| {
                (0..n).map(move |j| {
                    T::from_f64((((bi * 77 + kk * 19 + j * 23 + 5) % 13) as f64 - 6.0) / 3.0)
                })
            })
        })
        .flatten()
        .collect();
    let mut a = a_logical.clone();
    let mut b = b_logical.clone();
    let mut out = vec![f32::NAN; batch * m * n];

    let ta = desc::<T>(
        a.as_mut_ptr() as *mut c_void,
        &[m as i64, k as i64],
        &[k as i64, 1],
    );
    let tb = desc::<T>(
        b.as_mut_ptr() as *mut c_void,
        &[batch as i64, k as i64, n as i64],
        &[(k * n) as i64, n as i64, 1],
    );
    let to = desc::<T>(
        out.as_mut_ptr() as *mut c_void,
        &[batch as i64, m as i64, n as i64],
        &[(m * n) as i64, n as i64, 1],
    );
    let result = unsafe { dispatch_matmul_checked(&to, &ta, &tb, &[], std::ptr::null_mut(), 0) };
    result.unwrap_or_else(|e| panic!("{name}: dispatch_matmul_checked lỗi: {e:?}"));

    let mut max_ratio = 0.0f64;
    for bi in 0..batch {
        for i in 0..m {
            for j in 0..n {
                let mut refv = 0.0f64;
                let mut absret = 0.0f64;
                for kk in 0..k {
                    let av = a_logical[i * k + kk].to_f64();
                    let bv = b_logical[(bi * k + kk) * n + j].to_f64();
                    refv += av * bv;
                    absret += av.abs() * bv.abs();
                }
                let actual = out[(bi * m + i) * n + j].to_f64();
                let err = (actual - refv).abs();
                let ratio = err / tol::<T>(k, absret, refv);
                if ratio > max_ratio {
                    max_ratio = ratio;
                }
                assert!(
                    actual.is_finite() && ratio <= 1.0,
                    "{name}: batch {bi} out[{i},{j}] actual={actual} ref={refv} err/tol={ratio:.3e}"
                );
            }
        }
    }
    format!(
        "wrapper dispatch_matmul_checked (Blas) a[{m},{k}] x b[{batch},{k},{n}] -> out[{batch},{m},{n}] max_err_over_tol={max_ratio:.3e}"
    )
}

// ---------------------------------------------------------------------------------------------
// NaN: lane fast trùng bit lane ref qua hai wrapper dispatch.
// ---------------------------------------------------------------------------------------------

/// Một dtype: mã, số byte, ba NaN khác dấu và payload, `inf`, và mẫu bit của 1, 2, -1.5.
type NanDtype = (i32, usize, [u64; 3], u64, [u64; 3]);

const NAN_DTYPES: [NanDtype; 4] = [
    (
        1,
        8,
        [
            0x7ff8_0000_0000_0001,
            0xfff8_0000_0000_0002,
            0x7ff8_0000_0000_0003,
        ],
        0x7ff0_0000_0000_0000,
        [
            0x3ff0_0000_0000_0000,
            0x4000_0000_0000_0000,
            0xbff8_0000_0000_0000,
        ],
    ),
    (
        2,
        4,
        [0x7fc0_0001, 0xffc0_0002, 0x7fc0_0003],
        0x7f80_0000,
        [0x3f80_0000, 0x4000_0000, 0xbfc0_0000],
    ),
    (
        3,
        2,
        [0x7fc1, 0xffc2, 0x7fc3],
        0x7f80,
        [0x3f80, 0x4000, 0xbfc0],
    ),
    (
        4,
        2,
        [0x7e01, 0xfe02, 0x7e03],
        0x7c00,
        [0x3c00, 0x4000, 0xbe00],
    ),
];

/// Nhiều NaN khác bit trong a và b (dày, thưa, và chỉ có inf): out của hai lane phải trùng từng
/// byte, kể cả khe giữa các hàng. Số thường là số nguyên nhỏ hoặc nửa nguyên nên phần hữu hạn chính
/// xác ở cả hai lane.
fn run_nan_bits_case() -> String {
    const GAP: usize = 3;
    let mut ws = vec![0u8; (4 << 20) + 64];
    let ws_ptr = {
        let pad = ws.as_ptr().align_offset(64);
        ws[pad..].as_mut_ptr().cast::<c_void>()
    };
    let (mut calls, mut nans) = (0usize, 0usize);
    for (dtype, bytes, nan, inf, values) in NAN_DTYPES {
        // (lát batch, m, k, n): dot, tile nhỏ, cột đuôi, nhiều khối, B chuyển vị ở mỗi shape.
        for (batch, m, k, n) in [
            (1, 1, 16, 1),
            (1, 2, 16, 2),
            (1, 1, 40, 9),
            (1, 40, 40, 1),
            (1, 13, 33, 21),
            (1, 70, 130, 71),
            (3, 9, 20, 10),
        ] {
            for (every, b_transposed) in [(7, false), (7, true), (61, false), (0, false)] {
                let fill = |len: usize, salt: usize| -> Vec<u64> {
                    let mut data = vec![0u64; (len * bytes).div_ceil(8)];
                    let base = data.as_mut_ptr().cast::<u8>();
                    for i in 0..len {
                        let h = (i + salt).wrapping_mul(0x9e37_79b1) >> 7;
                        let bits = if every == 0 {
                            if h.is_multiple_of(29) {
                                inf
                            } else {
                                values[h % 3]
                            }
                        } else if h.is_multiple_of(every) {
                            nan[h / every % 3]
                        } else {
                            values[h % 3]
                        };
                        let bits = bits.to_le_bytes();
                        // SAFETY: phần tử i nằm trong buffer vừa cấp.
                        unsafe {
                            base.add(i * bytes)
                                .copy_from_nonoverlapping(bits.as_ptr(), bytes);
                        }
                    }
                    data
                };
                let tensor = |data: &mut Vec<u64>, shape: [usize; 3], stride: [usize; 3]| {
                    let mut t = MllTensor {
                        data: data.as_mut_ptr().cast(),
                        dtype,
                        ndim: 3,
                        shape: [0; 8],
                        stride: [0; 8],
                    };
                    for d in 0..3 {
                        t.shape[d] = shape[d] as i64;
                        t.stride[d] = stride[d] as i64;
                    }
                    t
                };
                let mut a = fill(batch * m * k, 1);
                let mut b = fill(batch * k * n, 5);
                let ta = tensor(&mut a, [batch, m, k], [m * k, k, 1]);
                let tb = if b_transposed {
                    tensor(&mut b, [batch, k, n], [k * n, 1, k])
                } else {
                    tensor(&mut b, [batch, k, n], [k * n, n, 1])
                };
                let ld = n + GAP;
                let [want, got] = [false, true].map(|fast| {
                    let mut out =
                        vec![0x5a5a_5a5a_5a5a_5a5au64; (batch * m * ld * bytes).div_ceil(8)];
                    let to = tensor(&mut out, [batch, m, n], [m * ld, ld, 1]);
                    let f = if fast {
                        dispatch_matmul_fast_checked
                    } else {
                        dispatch_matmul_checked
                    };
                    // SAFETY: descriptor trỏ buffer còn sống, out và ws tách rời đầu vào.
                    unsafe { f(&to, &ta, &tb, &[], ws_ptr, 4 << 20) }
                        .unwrap_or_else(|e| panic!("dtype={dtype} fast={fast}: {e:?}"));
                    // SAFETY: như trên.
                    let has = unsafe { mll_backend_cpu::kernels::mll_matmul_avx2_has_nan(&to) };
                    (out, has)
                });
                assert!(
                    want == got,
                    "dtype={dtype} {batch}x[{m},{k}]x[{k},{n}] every={every} bt={b_transposed}: \
                     ref và fast lệch bit"
                );
                calls += 1;
                nans += usize::from(want.1 != 0);
            }
        }
    }
    assert!(nans * 2 > calls, "quá ít ca có NaN: {nans}/{calls}");
    format!("{calls} lời gọi, {nans} có NaN ở out, trùng bit ref")
}

// ---------------------------------------------------------------------------------------------
// Bảng ca
// ---------------------------------------------------------------------------------------------

const CASES: &[&str] = &[
    "nan_fast_matches_ref_bits",
    "case1_m1n_f32_fast",
    "case1b_m1n_f32_blas",
    "case2_mn1_f32_fast",
    "case2b_mn1_f32_blas",
    "case3_f64_m600_blas",
    "case3b_f64_m600_fast",
    "case4a_b_transposed_n600_f32_fast",
    "case4b_a_transposed_m600_f32_fast",
    "case4c_b_transposed_n600_f32_blas",
    "case4d_a_transposed_m600_f32_blas",
    "case5_n2100_f32_fast",
    "case5b_n2100_f32_blas",
    "case6_batch_a3d_times_b2d_blas_wrapper",
    "case6_batch_a2d_times_b3d_blas_wrapper",
];

fn run_case(name: &str) -> String {
    match name {
        "nan_fast_matches_ref_bits" => run_nan_bits_case(),
        // 1) (1, N) N>1: a [1,K], b [K,N] -> out [1,N]. Fast -> Own (min(M,N)=1).
        "case1_m1n_f32_fast" => run_step_case::<f32>(
            name,
            KernelPath::Fast,
            MatmulRoute::Own,
            1,
            17,
            9,
            (17, 1),
            (9, 1),
            (9, 1),
        ),
        "case1b_m1n_f32_blas" => run_step_case::<f32>(
            name,
            KernelPath::Ref,
            MatmulRoute::Blas,
            1,
            17,
            9,
            (17, 1),
            (9, 1),
            (9, 1),
        ),
        // 2) (M, 1): a [M,K], b [K,1] -> out [M,1].
        "case2_mn1_f32_fast" => run_step_case::<f32>(
            name,
            KernelPath::Fast,
            MatmulRoute::Own,
            9,
            17,
            1,
            (17, 1),
            (1, 1),
            (1, 1),
        ),
        "case2b_mn1_f32_blas" => run_step_case::<f32>(
            name,
            KernelPath::Ref,
            MatmulRoute::Blas,
            9,
            17,
            1,
            (17, 1),
            (1, 1),
            (1, 1),
        ),
        // 3) f64 chiều > 512: M=600, K=8, N=4.
        "case3_f64_m600_blas" => run_step_case::<f64>(
            name,
            KernelPath::Ref,
            MatmulRoute::Blas,
            600,
            8,
            4,
            (8, 1),
            (4, 1),
            (4, 1),
        ),
        "case3b_f64_m600_fast" => run_step_case::<f64>(
            name,
            KernelPath::Fast,
            MatmulRoute::Own,
            600,
            8,
            4,
            (8, 1),
            (4, 1),
            (4, 1),
        ),
        // 4a) b chuyển vị (stride cột (1,K)) với N=600 > 512.
        "case4a_b_transposed_n600_f32_fast" => run_step_case::<f32>(
            name,
            KernelPath::Fast,
            MatmulRoute::Own,
            4,
            8,
            600,
            (8, 1),
            (1, 8),
            (600, 1),
        ),
        // 4b) a chuyển vị (stride cột (1,M)) với M=600 > 512.
        "case4b_a_transposed_m600_f32_fast" => run_step_case::<f32>(
            name,
            KernelPath::Fast,
            MatmulRoute::Own,
            600,
            8,
            4,
            (1, 600),
            (4, 1),
            (4, 1),
        ),
        // 4c/4d) cùng hai dạng chuyển vị qua đường Blas (Ref ép route Blas).
        "case4c_b_transposed_n600_f32_blas" => run_step_case::<f32>(
            name,
            KernelPath::Ref,
            MatmulRoute::Blas,
            70,
            8,
            600,
            (8, 1),
            (1, 8),
            (600, 1),
        ),
        "case4d_a_transposed_m600_f32_blas" => run_step_case::<f32>(
            name,
            KernelPath::Ref,
            MatmulRoute::Blas,
            600,
            8,
            70,
            (1, 600),
            (70, 1),
            (70, 1),
        ),
        // 5) N > 2048: M=2, K=8, N=2100 f32, kiểm toàn bộ 4200 phần tử.
        "case5_n2100_f32_fast" => run_step_case::<f32>(
            name,
            KernelPath::Fast,
            MatmulRoute::Own,
            2,
            8,
            2100,
            (8, 1),
            (2100, 1),
            (2100, 1),
        ),
        "case5b_n2100_f32_blas" => run_step_case::<f32>(
            name,
            KernelPath::Ref,
            MatmulRoute::Blas,
            2,
            8,
            2100,
            (8, 1),
            (2100, 1),
            (2100, 1),
        ),
        // 6) Batch broadcast: StepPlan không biểu diễn được (2D-only) — xem đầu file.
        "case6_batch_a3d_times_b2d_blas_wrapper" => run_batch_a_case(),
        "case6_batch_a2d_times_b3d_blas_wrapper" => run_batch_b_case(),
        other => panic!("không có ca `{other}`"),
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic không rõ thông điệp".to_string()
    }
}

fn main() {
    // Init BLAS trên luồng chính của tiến trình 1 luồng, trước mọi kernel.
    let mut warm = WarmupBuffer::new();
    match blas_init(&mut warm) {
        Ok(outcome) => println!("INIT blas_init Ok ({outcome:?})"),
        Err(e) => {
            println!("FAIL init_blas: init OpenBLAS lỗi: {e:?} (không skip lặng)");
            std::process::exit(2);
        }
    }
    if let Err(e) = require_blas_ready() {
        println!("FAIL init_blas: require_blas_ready sau init lỗi: {e:?}");
        std::process::exit(2);
    }

    let mut n_pass = 0usize;
    let mut n_fail = 0usize;
    for &name in CASES {
        match catch_unwind(AssertUnwindSafe(|| run_case(name))) {
            Ok(info) => {
                println!("PASS {name}: {info}");
                n_pass += 1;
            }
            Err(payload) => {
                println!(
                    "FAIL {name}: {}",
                    panic_message(&*payload).replace('\n', " ")
                );
                n_fail += 1;
            }
        }
    }
    println!("SUMMARY pass={n_pass} fail={n_fail} total={}", CASES.len());
    if n_fail > 0 {
        std::process::exit(1);
    }
}

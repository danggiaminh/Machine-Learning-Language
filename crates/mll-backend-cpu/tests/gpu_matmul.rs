//! Làn `gpu`: matmul f32 2 chiều qua Vulkan compute, so với làn `ref`.
//!
//! `harness = false` (Cargo.toml): init OpenBLAS đòi tiến trình đúng một luồng (N-0038), và ca đường
//! lỗi phải đặt biến môi trường của loader Vulkan trước khi init, nên mỗi ca đó chạy trong tiến trình
//! con (`--case <tên>`).
//!
//! Máy không có GPU dùng được: các ca đúng-sai in `SKIP` kèm lý do và không tính là qua. Đặt
//! `MLL_REQUIRE_GPU=1` để thiếu GPU là lỗi. Ca đường lỗi chạy ở mọi máy.
//!
//! Riêng ca `denormal_inputs` đòi thiết bị giữ số dưới chuẩn: thiết bị khai rõ là không có
//! `shaderDenormPreserveFloat32` thì ca này in `SKIP` kèm lý do và không tính là qua, kể cả khi có
//! `MLL_REQUIRE_GPU`. Không hỏi được thiết bị thì ca vẫn chạy.
//! Đặt `MLL_REQUIRE_GPU_DENORM=1` (máy biết chắc có hỗ trợ) để mọi `SKIP` của ca này là lỗi.
//!
//! So sánh: GPU và `ref` cộng theo thứ tự khác nhau (GPU có thể dùng FMA), nên không khớp bit. Mỗi
//! phần tử được phép lệch `2 · K · 2^-24 · (|A|·|B|)` (chặn sai số chuẩn của tổng K số hạng, cho cả
//! hai phía), cộng một khoảng nhỏ cho số dưới chuẩn bị GPU đưa về 0.
//!
//! Chạy: `cargo test -p mll-backend-cpu --test gpu_matmul`

use std::ffi::c_void;
use std::process::Command;

use mll_backend_cpu::blas_init::{WarmupBuffer, init};
use mll_backend_cpu::dispatch::{
    DispatchError, dispatch_matmul_checked, dispatch_matmul_gpu_checked, dispatch_matmul_gpu_only,
};
use mll_backend_cpu::ffi::MllTensor;
use mll_backend_cpu::gpu;

const DT_F64: i32 = 1;
const DT_F32: i32 = 2;
const SENTINEL: f32 = -12345.5;

#[derive(Clone, Copy, Debug)]
enum Layout {
    RowMajor,
    /// Cột-chính (view chuyển vị).
    ColMajor,
    /// Hàng-chính có phần đệm cuối hàng.
    Padded,
}

/// Ma trận rows x cols trên một buffer f32, theo một trong ba layout.
struct Mat {
    rows: usize,
    cols: usize,
    stride: (usize, usize),
    data: Vec<f32>,
}

impl Mat {
    fn filled(rows: usize, cols: usize, layout: Layout, fill: f32) -> Mat {
        let (stride, len) = match layout {
            Layout::RowMajor => ((cols.max(1), 1), rows * cols),
            Layout::ColMajor => ((1, rows.max(1)), rows * cols),
            Layout::Padded => ((cols + 3, 1), rows * (cols + 3)),
        };
        Mat {
            rows,
            cols,
            stride,
            data: vec![fill; len.max(1)],
        }
    }

    fn random(rows: usize, cols: usize, layout: Layout, seed: u64) -> Mat {
        let mut m = Mat::filled(rows, cols, layout, SENTINEL);
        let mut state = seed | 1;
        for r in 0..rows {
            for c in 0..cols {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                // Trong (-1, 1), thỉnh thoảng lớn hơn để độ lớn không đều.
                let unit = (state % 2_000_001) as f32 / 1_000_000.0 - 1.0;
                let scale = if state.is_multiple_of(97) { 64.0 } else { 1.0 };
                m.set(r, c, unit * scale);
            }
        }
        m
    }

    fn at(&self, r: usize, c: usize) -> f32 {
        self.data[r * self.stride.0 + c * self.stride.1]
    }

    fn set(&mut self, r: usize, c: usize, v: f32) {
        self.data[r * self.stride.0 + c * self.stride.1] = v;
    }

    fn desc(&self) -> MllTensor {
        tensor(
            self.data.as_ptr() as *mut c_void,
            DT_F32,
            &[self.rows, self.cols],
            &[self.stride.0, self.stride.1],
        )
    }
}

fn tensor(data: *mut c_void, dtype: i32, shape: &[usize], stride: &[usize]) -> MllTensor {
    let mut s = [0i64; 8];
    let mut t = [0i64; 8];
    for (i, (&d, &st)) in shape.iter().zip(stride).enumerate() {
        s[i] = d as i64;
        t[i] = st as i64;
    }
    MllTensor {
        data,
        dtype,
        ndim: shape.len() as i32,
        shape: s,
        stride: t,
    }
}

fn run_ref(out: &MllTensor, a: &MllTensor, b: &MllTensor) -> Result<(), DispatchError> {
    // SAFETY: mọi descriptor trỏ vào Vec sống suốt lời gọi; f32 2 chiều cần ws 0.
    unsafe { dispatch_matmul_checked(out, a, b, &[], std::ptr::null_mut(), 0) }
}

fn run_gpu_only(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    max_work: u64,
) -> Result<bool, DispatchError> {
    // SAFETY: như `run_ref`.
    unsafe { dispatch_matmul_gpu_only(out, a, b, &[], max_work) }
}

fn run_gpu_lane(out: &MllTensor, a: &MllTensor, b: &MllTensor) -> Result<(), DispatchError> {
    // SAFETY: như `run_ref`.
    unsafe { dispatch_matmul_gpu_checked(out, a, b, &[], std::ptr::null_mut(), 0) }
}

/// |got - want| trong chặn sai số của phép nhân; trả tỉ số lớn nhất so với chặn.
fn check_close(a: &Mat, b: &Mat, got: &Mat, want: &Mat, what: &str) -> f64 {
    let u = 2f64.powi(-24);
    let k = a.cols;
    let mut worst = 0.0f64;
    for i in 0..a.rows {
        for j in 0..b.cols {
            let abs: f64 = (0..k)
                .map(|t| (f64::from(a.at(i, t)) * f64::from(b.at(t, j))).abs())
                .sum();
            let tol = 2.0 * k as f64 * u * abs + f64::from(f32::MIN_POSITIVE);
            let diff = (f64::from(got.at(i, j)) - f64::from(want.at(i, j))).abs();
            assert!(
                diff <= tol,
                "{what}: phần tử ({i},{j}) gpu={} ref={} lệch {diff:e} > {tol:e}",
                got.at(i, j),
                want.at(i, j)
            );
            worst = worst.max(diff / tol);
        }
    }
    worst
}

/// Phần đệm giữa các hàng của out không được bị ghi.
fn check_padding(out: &Mat, what: &str) {
    for (idx, &v) in out.data.iter().enumerate() {
        if out.stride.1 == 1 && idx % out.stride.0 >= out.cols {
            assert_eq!(v, SENTINEL, "{what}: phần đệm của out bị ghi ở {idx}");
        }
    }
}

fn compare_case(
    m: usize,
    k: usize,
    n: usize,
    layouts: (Layout, Layout, Layout),
    max_work: u64,
    seed: u64,
) -> f64 {
    let what = format!("{m}x{k}x{n} {layouts:?} max_work={max_work}");
    let a = Mat::random(m, k, layouts.0, seed);
    let b = Mat::random(k, n, layouts.1, seed.wrapping_mul(31) + 7);
    let mut want = Mat::filled(m, n, layouts.2, SENTINEL);
    let mut got = Mat::filled(m, n, layouts.2, SENTINEL);
    run_ref(&want.desc(), &a.desc(), &b.desc()).unwrap_or_else(|e| panic!("{what}: ref: {e}"));
    let before = gpu::matmul_calls();
    let done = run_gpu_only(&got.desc(), &a.desc(), &b.desc(), max_work)
        .unwrap_or_else(|e| panic!("{what}: gpu: {e}"));
    assert!(done, "{what}: GPU phải nhận ca f32 2 chiều này");
    assert_eq!(gpu::matmul_calls(), before + 1, "{what}: GPU phải chạy");
    let worst = check_close(&a, &b, &got, &want, &what);
    check_padding(&got, &what);
    // Đọc lại để trình biên dịch không bỏ buffer mà descriptor đang trỏ.
    want.data.clear();
    got.data.clear();
    worst
}

fn case_shapes() {
    let shapes = [
        (1, 1, 1),
        (16, 16, 16),
        (17, 31, 5),
        (15, 16, 17),
        (64, 64, 64),
        (100, 37, 53),
        (33, 1, 40),
        (1, 33, 40),
        (40, 33, 1),
        (5, 1000, 7),
        (256, 256, 256),
        (300, 65, 129),
    ];
    let mut worst = 0.0f64;
    for (i, &(m, k, n)) in shapes.iter().enumerate() {
        let rm = (Layout::RowMajor, Layout::RowMajor, Layout::RowMajor);
        worst = worst.max(compare_case(
            m,
            k,
            n,
            rm,
            gpu::DEFAULT_MAX_WORK,
            100 + i as u64,
        ));
    }
    println!("  shapes: lệch lớn nhất = {worst:.3} lần chặn");
}

fn case_layouts() {
    use Layout::{ColMajor, Padded, RowMajor};
    let mut seed = 500;
    for la in [RowMajor, ColMajor, Padded] {
        for lb in [RowMajor, ColMajor, Padded] {
            for lo in [RowMajor, ColMajor, Padded] {
                seed += 1;
                compare_case(37, 29, 41, (la, lb, lo), gpu::DEFAULT_MAX_WORK, seed);
            }
        }
    }
}

/// Giới hạn việc mỗi lần submit nhỏ buộc chia theo K và theo hàng.
fn case_chunked() {
    let rm = (Layout::RowMajor, Layout::RowMajor, Layout::RowMajor);
    for (i, &(m, k, n)) in [(70, 100, 50), (33, 17, 65), (100, 48, 16)]
        .iter()
        .enumerate()
    {
        for max_work in [1u64, 16 * 16 * 16, 16 * 16 * 64, 70 * 50 * 33] {
            compare_case(m, k, n, rm, max_work, 900 + i as u64);
        }
    }
}

/// K dài hơn một đoạn 256 và chia nhiều submit: mốc chia rơi giữa đoạn hoặc vắt qua mốc 256.
fn case_chunked_long_k() {
    use Layout::{ColMajor, Padded, RowMajor};
    let rm = (RowMajor, RowMajor, RowMajor);
    let mixed = (ColMajor, Padded, Padded);
    // B cột-chính: nhánh stride khác 1 của vkm_pack_b với K > 256.
    let b_col = (Padded, ColMajor, ColMajor);
    let mut seed = 1000;
    for &(m, k, n) in &[(37, 600, 45), (26, 513, 33), (12, 257, 64)] {
        for max_work in [1u64, (m * n * 96) as u64, (m * n * 288) as u64] {
            for layouts in [rm, mixed, b_col] {
                seed += 1;
                compare_case(m, k, n, layouts, max_work, seed);
            }
        }
    }
}

/// Đường đảo thứ tự dispatch: số hàng nhóm ít hơn số tấm cột, hoặc tấm cột nhiều hơn 64.
fn case_wide() {
    use Layout::{Padded, RowMajor};
    let rm = (RowMajor, RowMajor, RowMajor);
    let pad_out = (RowMajor, RowMajor, Padded);
    let d = gpu::DEFAULT_MAX_WORK;
    compare_case(24, 64, 400, rm, d, 2000);
    compare_case(13, 300, 700, pad_out, d, 2001);
    compare_case(25, 40, 2100, pad_out, d, 2002);
    // 67 hàng nhóm, 66 tấm cột: chỉ đảo nhờ luật tấm cột > 64.
    compare_case(800, 16, 2100, rm, d, 2003);
    compare_case(30, 600, 500, pad_out, (30 * 500 * 96) as u64, 2004);
    // Đảo cùng với chia theo hàng: mỗi submit 24 hàng (2 hàng nhóm), row_begin > 0.
    compare_case(48, 64, 100, rm, 100 * 32 * 24, 2005);
}

/// NaN, inf đi như `ref`, kể cả khi phép nhân bị chia theo K: phần tử K của đoạn sau không được
/// đem nhân với số 0 đệm của đoạn trước (0 * inf = NaN).
fn case_nan_inf() {
    let (m, k, n) = (20, 40, 18);
    let rm = Layout::RowMajor;
    let mut a = Mat::random(m, k, rm, 7);
    let mut b = Mat::random(k, n, rm, 8);
    a.set(3, 5, f32::NAN);
    a.set(4, 6, f32::INFINITY);
    b.set(6, 2, 0.0); // inf * 0 = NaN ở (4, 2)
    b.set(9, 11, f32::NEG_INFINITY);
    b.set(20, 14, f32::INFINITY); // đoạn K đầu (0..32) khi chia
    b.set(35, 15, f32::NAN); // đoạn K thứ hai
    let want = Mat::filled(m, n, rm, SENTINEL);
    run_ref(&want.desc(), &a.desc(), &b.desc()).expect("ref nan/inf");
    for max_work in [gpu::DEFAULT_MAX_WORK, 1] {
        let got = Mat::filled(m, n, rm, SENTINEL);
        assert!(
            run_gpu_only(&got.desc(), &a.desc(), &b.desc(), max_work).expect("gpu"),
            "GPU phải nhận ca nan/inf"
        );
        for i in 0..m {
            for j in 0..n {
                let (g, w) = (got.at(i, j), want.at(i, j));
                let at = format!("({i},{j}) max_work={max_work}: gpu={g} ref={w}");
                assert_eq!(g.is_nan(), w.is_nan(), "NaN ở {at}");
                assert_eq!(g.is_infinite(), w.is_infinite(), "inf ở {at}");
                if w.is_infinite() {
                    assert_eq!(g, w, "dấu inf ở {at}");
                }
            }
        }
    }
}

/// K không chia hết cho 4 và hai tấm cột: hàng B quá k phải là 0, không phải hàng 0 của tấm kế.
fn case_inf_odd_k() {
    let (m, k, n) = (4, 41, 40);
    let rm = Layout::RowMajor;
    let a = Mat::random(m, k, rm, 9);
    let mut b = Mat::random(k, n, rm, 10);
    b.set(0, 33, f32::INFINITY);
    let want = Mat::filled(m, n, rm, SENTINEL);
    run_ref(&want.desc(), &a.desc(), &b.desc()).expect("ref inf, k lẻ");
    let got = Mat::filled(m, n, rm, SENTINEL);
    assert!(
        run_gpu_only(&got.desc(), &a.desc(), &b.desc(), gpu::DEFAULT_MAX_WORK).expect("gpu"),
        "GPU phải nhận ca inf, k lẻ"
    );
    for i in 0..m {
        for j in 0..n {
            let (g, w) = (got.at(i, j), want.at(i, j));
            assert_eq!(g.is_nan(), w.is_nan(), "NaN ở ({i},{j}): gpu={g} ref={w}");
            assert_eq!(
                g.is_infinite(),
                w.is_infinite(),
                "inf ở ({i},{j}): gpu={g} ref={w}"
            );
        }
    }
}

/// Lỗi tham số: cùng mã như `ref`, không ghi out.
fn case_errors_match_ref() {
    let a = Mat::random(20, 30, Layout::RowMajor, 1);
    let bad_b = Mat::random(31, 10, Layout::RowMajor, 2);
    let out = Mat::filled(20, 10, Layout::RowMajor, SENTINEL);
    let same = |what: &str, o: &MllTensor, x: &MllTensor, y: &MllTensor| {
        let want = run_ref(o, x, y).expect_err("ref phải từ chối");
        let got = run_gpu_only(o, x, y, gpu::DEFAULT_MAX_WORK).expect_err("gpu phải từ chối");
        assert_eq!(format!("{got:?}"), format!("{want:?}"), "{what}");
    };
    same("sai shape", &out.desc(), &a.desc(), &bad_b.desc());

    let b = Mat::random(30, 10, Layout::RowMajor, 3);
    let mut alias = out.desc();
    alias.data = a.data.as_ptr() as *mut c_void;
    same("out trùng a", &alias, &a.desc(), &b.desc());

    let mut bad_layout = b.desc();
    bad_layout.stride[1] = 2;
    bad_layout.shape[1] = 5;
    let mut out5 = out.desc();
    out5.shape[1] = 5;
    same("layout của b", &out5, &a.desc(), &bad_layout);
    assert!(
        out.data.iter().all(|&v| v == SENTINEL),
        "đường lỗi không được ghi out"
    );
}

/// dtype khác f32: GPU không nhận và không ghi gì; làn `gpu` chạy trên CPU.
fn case_fallback() {
    let (m, k, n) = (64usize, 64, 64);
    let a = vec![1.5f64; m * k];
    let b = vec![2.0f64; k * n];
    let mut out = vec![-1.0f64; m * n];
    let desc =
        |p: *const f64, r: usize, c: usize| tensor(p as *mut c_void, DT_F64, &[r, c], &[c, 1]);
    let od = desc(out.as_mut_ptr(), m, n);
    let ad = desc(a.as_ptr(), m, k);
    let bd = desc(b.as_ptr(), k, n);
    let before = gpu::matmul_calls();
    assert!(
        !run_gpu_only(&od, &ad, &bd, gpu::DEFAULT_MAX_WORK).expect("f64"),
        "GPU không nhận f64"
    );
    assert!(out.iter().all(|&v| v == -1.0), "f64 không được ghi");
    run_gpu_lane(&od, &ad, &bd).expect("f64 lane gpu");
    assert_eq!(gpu::matmul_calls(), before, "f64 chạy CPU");
    assert!(out.iter().all(|&v| v == 3.0 * k as f64));
}

/// Từng ma trận vừa `maxStorageBufferRange` nhưng cả ba không vừa một buffer của thiết bị: GPU từ
/// chối trước khi chép, không báo lỗi, và ctx còn dùng được. Vec toàn 0 chưa được ghi nên không
/// chiếm RAM thật.
fn case_over_buffer_limit() {
    // Bội của 12 và 32 nên bản đóng gói không có phần đệm; C dưới 4 GiB.
    let (side, k) = (32736usize, 128usize);
    let total = (4 * (side * side + 2 * side * k)) as u64;
    let limit = gpu::device().expect("đã init").max_buffer_bytes;
    if limit >= total {
        println!("  SKIP: thiết bị nhận buffer {limit} byte, ca này chỉ cần {total}");
        return;
    }
    let a = vec![0.0f32; side * k];
    let b = vec![0.0f32; k * side];
    let out = vec![0.0f32; side * side];
    let desc = |v: &Vec<f32>, r: usize, c: usize| {
        tensor(v.as_ptr() as *mut c_void, DT_F32, &[r, c], &[c, 1])
    };
    let before = gpu::matmul_calls();
    let done = run_gpu_only(
        &desc(&out, side, side),
        &desc(&a, side, k),
        &desc(&b, k, side),
        gpu::DEFAULT_MAX_WORK,
    )
    .expect("vượt giới hạn buffer phải lùi về CPU, không phải lỗi");
    assert!(
        !done,
        "GPU không được nhận {total} byte khi trần là {limit}"
    );
    assert_eq!(gpu::matmul_calls(), before);
    let rm = (Layout::RowMajor, Layout::RowMajor, Layout::RowMajor);
    compare_case(40, 33, 50, rm, gpu::DEFAULT_MAX_WORK, 3000);
}

/// Dưới ngưỡng: chạy CPU, trùng bit với `ref`. Từ ngưỡng: chạy GPU.
fn case_threshold() {
    let small = (8usize, 8usize, 8usize);
    assert!(!gpu::offloads(
        small.0 as i64,
        small.2 as i64,
        small.1 as i64
    ));
    let a = Mat::random(small.0, small.1, Layout::RowMajor, 11);
    let b = Mat::random(small.1, small.2, Layout::RowMajor, 12);
    let want = Mat::filled(small.0, small.2, Layout::RowMajor, SENTINEL);
    let got = Mat::filled(small.0, small.2, Layout::RowMajor, SENTINEL);
    run_ref(&want.desc(), &a.desc(), &b.desc()).expect("ref nhỏ");
    let before = gpu::matmul_calls();
    run_gpu_lane(&got.desc(), &a.desc(), &b.desc()).expect("gpu nhỏ");
    assert_eq!(gpu::matmul_calls(), before, "shape nhỏ chạy CPU");
    let bits = |m: &Mat| m.data.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        bits(&got),
        bits(&want),
        "CPU trong làn gpu trùng bit với ref"
    );

    // (m, n, k): đủ việc mà một chiều mỏng thì GPU đo được là chậm hơn CPU.
    for (m, n, k) in [
        (1, 4096, 4096),
        (4096, 1, 4096),
        (4096, 4096, 16),
        (64, 4096, 4096),
    ] {
        assert!(!gpu::offloads(m, n, k), "{m}x{k}x{n} phải ở CPU");
    }
    assert!(
        gpu::offloads(128, 4096, 4096),
        "ba chiều đủ rộng thì lên GPU"
    );

    let side = (gpu::GPU_MIN_WORK as f64).cbrt().ceil() as usize + 1;
    assert!(gpu::offloads(side as i64, side as i64, side as i64));
    let a = Mat::random(side, side, Layout::RowMajor, 13);
    let b = Mat::random(side, side, Layout::RowMajor, 14);
    let want = Mat::filled(side, side, Layout::RowMajor, SENTINEL);
    let got = Mat::filled(side, side, Layout::RowMajor, SENTINEL);
    run_ref(&want.desc(), &a.desc(), &b.desc()).expect("ref lớn");
    run_gpu_lane(&got.desc(), &a.desc(), &b.desc()).expect("gpu lớn");
    assert_eq!(gpu::matmul_calls(), before + 1, "shape lớn chạy GPU");
    check_close(&a, &b, &got, &want, "lane ngưỡng");
}

/// Đầu vào f32 dưới chuẩn nhân với số lớn: tích nằm trong vùng chuẩn, nên GPU không được đưa
/// đầu vào dưới chuẩn về 0 (làm mọi tích thành 0 và lệch xa `ref`).
fn case_denormal_inputs() {
    let (m, k, n) = (16, 32, 16);
    let rm = Layout::RowMajor;
    let mut a = Mat::filled(m, k, rm, 0.0);
    let mut b = Mat::filled(k, n, rm, 0.0);
    for i in 0..m {
        for t in 0..k {
            // Bit 1..0x7fffff là f32 dưới chuẩn (không có số mũ).
            let bits = ((i * k + t) as u32 * 7919) % 0x007f_ffff + 1;
            let sign = if (i + t) % 3 == 0 { -1.0 } else { 1.0 };
            a.set(i, t, sign * f32::from_bits(bits));
        }
    }
    for t in 0..k {
        for j in 0..n {
            let sign = if (t * n + j) % 5 == 0 { -1.0 } else { 1.0 };
            b.set(t, j, sign * 1.0e30 * (1.0 + j as f32 / 16.0));
        }
    }
    let want = Mat::filled(m, n, rm, SENTINEL);
    let got = Mat::filled(m, n, rm, SENTINEL);
    run_ref(&want.desc(), &a.desc(), &b.desc()).expect("ref đầu vào dưới chuẩn");
    let before = gpu::matmul_calls();
    assert!(
        run_gpu_only(&got.desc(), &a.desc(), &b.desc(), 1).expect("gpu đầu vào dưới chuẩn"),
        "GPU phải nhận ca đầu vào dưới chuẩn"
    );
    assert_eq!(
        gpu::matmul_calls(),
        before + 1,
        "ca đầu vào dưới chuẩn phải chạy GPU"
    );
    assert!(
        got.data.iter().any(|&v| v != 0.0),
        "GPU trả toàn số 0 cho đầu vào dưới chuẩn"
    );
    check_close(&a, &b, &got, &want, "đầu vào dưới chuẩn");
}

/// Tiến trình con: loader Vulkan không thấy GPU nào; init phải báo N-0044.
fn case_init_unavailable() {
    match gpu::init() {
        Ok(device) => panic!("init phải lỗi, lại được thiết bị {}", device.name),
        Err(e) => {
            assert_eq!(e.code().to_string(), "N-0044", "{e}");
            println!("CHILD_ERR {e}");
        }
    }
    assert!(gpu::device().is_none(), "init hỏng thì không có thiết bị");
    assert_eq!(gpu::matmul_calls(), 0);
}

fn spawn_unavailable(label: &str, icd: &std::path::Path) {
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new(exe)
        .args(["--case", "init_unavailable"])
        .env("VK_ICD_FILENAMES", icd)
        .env("VK_DRIVER_FILES", icd)
        .env_remove("VK_ADD_DRIVER_FILES")
        .output()
        .expect("spawn child");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success() && stdout.contains("CHILD_ERR"),
        "{label}: {}\n{stdout}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr)
    );
    println!(
        "  {label}: {}",
        stdout
            .lines()
            .find(|l| l.starts_with("CHILD_ERR"))
            .unwrap_or("")
    );
}

fn error_paths() -> usize {
    let empty = std::env::temp_dir().join(format!("mll-empty-icd-{}.json", std::process::id()));
    std::fs::write(&empty, "").expect("write empty icd");
    spawn_unavailable("ICD rỗng", &empty);
    let _ = std::fs::remove_file(&empty);
    let mut passed = 1;
    // llvmpipe là Vulkan chạy trên CPU: làn gpu không được nhận nó.
    let lvp = std::path::Path::new("/usr/share/vulkan/icd.d/lvp_icd.x86_64.json");
    if lvp.is_file() {
        spawn_unavailable("chỉ có llvmpipe", lvp);
        passed += 1;
    } else {
        println!("  SKIP: không có {}", lvp.display());
    }
    passed
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--case") {
        assert_eq!(args.get(1).map(String::as_str), Some("init_unavailable"));
        case_init_unavailable();
        return;
    }

    let mut passed = error_paths();

    let mut warmup = WarmupBuffer::new();
    init(&mut warmup).unwrap_or_else(|e| panic!("blas init: {e:?}"));
    let device = match gpu::init() {
        Ok(device) => device,
        Err(e) => {
            // Chỉ bỏ qua khi máy không có GPU; lane hỏng trên máy có GPU phải làm test đỏ.
            assert!(e.is_absent(), "gpu::init hỏng: {e}");
            assert!(
                std::env::var_os("MLL_REQUIRE_GPU").is_none()
                    && std::env::var_os("MLL_REQUIRE_GPU_DENORM").is_none(),
                "MLL_REQUIRE_GPU: {e}"
            );
            println!("SKIP gpu_matmul (ca đúng-sai): {e}");
            println!("KẾT QUẢ gpu_matmul: {passed} PASS, phần GPU SKIP");
            return;
        }
    };
    println!("GPU: {} (driver {})", device.name, device.driver());
    let cases: [(&str, fn()); 12] = [
        ("denormal_inputs", case_denormal_inputs),
        ("shapes", case_shapes),
        ("layouts", case_layouts),
        ("chunked", case_chunked),
        ("chunked_long_k", case_chunked_long_k),
        ("wide", case_wide),
        ("nan_inf", case_nan_inf),
        ("inf_odd_k", case_inf_odd_k),
        ("errors_match_ref", case_errors_match_ref),
        ("fallback", case_fallback),
        ("threshold", case_threshold),
        ("over_buffer_limit", case_over_buffer_limit),
    ];
    let mut skipped = 0;
    for (name, case) in cases {
        // `None` (không hỏi được) không bỏ qua: ca chạy và tự đạt hay hỏng.
        if name == "denormal_inputs" && device.denorm_preserve_f32 == Some(false) {
            assert!(
                std::env::var_os("MLL_REQUIRE_GPU_DENORM").is_none(),
                "MLL_REQUIRE_GPU_DENORM: thiết bị {} không khai shaderDenormPreserveFloat32",
                device.name
            );
            println!(
                "SKIP {name}: thiết bị {} không khai shaderDenormPreserveFloat32, driver được đưa \
                 số dưới chuẩn về 0",
                device.name
            );
            skipped += 1;
            continue;
        }
        case();
        println!("ok {name}");
        passed += 1;
    }
    if skipped == 0 {
        println!("KẾT QUẢ gpu_matmul: {passed} PASS");
    } else {
        println!("KẾT QUẢ gpu_matmul: {passed} PASS, {skipped} SKIP");
    }
}

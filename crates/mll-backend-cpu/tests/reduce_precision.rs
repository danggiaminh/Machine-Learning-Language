//! sum, mean, cross_entropy trên tensor lớn: tổng không được trôi theo số phần tử,
//! ở cả hai làn, đường liền khối lẫn đường theo stride. Kỳ vọng tính tay: tensor
//! toàn hằng v có mean đúng bằng v và sum là N·v làm tròn một lần.

use std::ffi::c_void;

use mll_backend_cpu::ffi::{MLL_OK, MllTensor};
use mll_backend_cpu::kernels::*;

type Reduce = unsafe extern "C" fn(*const MllTensor, *const MllTensor, *mut c_void, usize) -> i32;
type Loss = unsafe extern "C" fn(
    *const MllTensor,
    *const MllTensor,
    *const MllTensor,
    *mut c_void,
    usize,
) -> i32;

const F32: i32 = 2;
const BF16: i32 = 3;
const F16: i32 = 4;
const I64: i32 = 5;

fn tensor<T>(data: *const T, dtype: i32, dims: &[(i64, i64)]) -> MllTensor {
    let mut t = MllTensor {
        data: data as *mut c_void,
        dtype,
        ndim: dims.len() as i32,
        shape: [0; 8],
        stride: [0; 8],
    };
    for (d, &(n, stride)) in dims.iter().enumerate() {
        t.shape[d] = n;
        t.stride[d] = stride;
    }
    t
}

fn reduce<T: Default>(op: Reduce, x: &MllTensor) -> T {
    let mut out = T::default();
    let o = tensor(&raw mut out, x.dtype, &[]);
    // SAFETY: descriptor trỏ dữ liệu còn sống, out là một phần tử đúng dtype.
    assert_eq!(unsafe { op(&o, x, std::ptr::null_mut(), 0) }, MLL_OK);
    out
}

fn loss(op: Loss, x: &MllTensor, target: &MllTensor) -> f32 {
    let mut out = 0.0f32;
    let o = tensor(&raw mut out, F32, &[]);
    // SAFETY: như `reduce`.
    assert_eq!(
        unsafe { op(&o, x, target, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    out
}

const SUMS: [(Reduce, Reduce); 2] = [(mll_sum, mll_mean), (mll_sum_avx2, mll_mean_avx2)];
const LOSSES: [Loss; 2] = [mll_cross_entropy, mll_cross_entropy_avx2];

#[test]
fn constant_tensor_has_exact_mean_and_sum() {
    // 2^22 + 5 phần tử: phần đuôi của đường vectơ cũng chạy.
    let n = (1i64 << 22) + 5;
    let v = 0.1f32;
    let flat = vec![v; n as usize];
    let want = (n as f64 * f64::from(v)) as f32;
    for (sum, mean) in SUMS {
        for x in [
            tensor(flat.as_ptr(), F32, &[(n, 1)]),
            tensor(&raw const v, F32, &[(n, 0)]),
        ] {
            assert_eq!(reduce::<f32>(mean, &x), v);
            assert_eq!(reduce::<f32>(sum, &x), want);
        }
    }
}

#[test]
fn mean_of_ones_does_not_stop_at_two_to_the_24() {
    let n = 20_480_000;
    let one = 1.0f32;
    for (sum, mean) in SUMS {
        let x = tensor(&raw const one, F32, &[(n, 0)]);
        assert_eq!(reduce::<f32>(mean, &x), 1.0);
        assert_eq!(reduce::<f32>(sum, &x), n as f32);
    }
}

#[test]
fn half_precision_mean_is_exact_on_constants() {
    // Mẫu bit gần 0.1 của từng dtype.
    let n = (1i64 << 21) + 3;
    for (dtype, bits) in [(BF16, 0x3DCDu16), (F16, 0x2E66)] {
        let flat = vec![bits; n as usize];
        for (_, mean) in SUMS {
            for x in [
                tensor(flat.as_ptr(), dtype, &[(n, 1)]),
                tensor(&raw const bits, dtype, &[(n, 0)]),
            ] {
                assert_eq!(reduce::<u16>(mean, &x), bits, "dtype {dtype}");
            }
        }
    }
}

#[test]
fn overflow_inf_and_nan_still_propagate() {
    for (values, check) in [
        (
            [f32::MAX, f32::MAX],
            (|s| s == f32::INFINITY) as fn(f32) -> bool,
        ),
        ([f32::INFINITY, 1.0], |s| s == f32::INFINITY),
        ([f32::INFINITY, f32::NEG_INFINITY], f32::is_nan),
        ([1.0, f32::NAN], f32::is_nan),
    ] {
        for (sum, _) in SUMS {
            let s = reduce::<f32>(sum, &tensor(values.as_ptr(), F32, &[(2, 1)]));
            assert!(check(s), "{values:?}: {s}");
        }
    }
}

/// Logit 0 ở 16 lớp cho ln 16 ở mọi hàng, nên trung bình cũng là ln 16.
#[test]
fn cross_entropy_does_not_drift_with_the_number_of_rows() {
    let rows = 1i64 << 19;
    let zeros = [0.0f32; 16];
    let label = 3i64;
    let t = tensor(&raw const label, I64, &[(rows, 0)]);
    for op in LOSSES {
        for stride in [1, 0] {
            let x = tensor(zeros.as_ptr(), F32, &[(rows, 0), (16, stride)]);
            let l = loss(op, &x, &t);
            assert!((l - 16f32.ln()).abs() < 5e-7, "stride {stride}: {l}");
        }
    }
}

/// Một logit 0, còn lại ln 0.1: loss của nhãn 0 là ln(1 + 0.1·(C - 1)).
#[test]
fn cross_entropy_does_not_drift_with_the_number_of_classes() {
    let classes = 1i64 << 20;
    let mut x = vec![0.1f32.ln(); classes as usize];
    x[0] = 0.0;
    let want = (f64::from(x[1]).exp() * (classes - 1) as f64).ln_1p() as f32;
    let label = 0i64;
    let t = tensor(&raw const label, I64, &[(1, 1)]);
    for op in LOSSES {
        let l = loss(
            op,
            &tensor(x.as_ptr(), F32, &[(1, classes), (classes, 1)]),
            &t,
        );
        assert!((l - want).abs() < 2e-6, "{l} != {want}");
    }
}

/// Hai logit bằng nhau và rất lớn: loss vẫn là ln 2, không mất vì 1e7 + ln 2.
#[test]
fn cross_entropy_keeps_small_loss_next_to_large_logits() {
    let mut x = [-1e7f32; 8];
    x[0] = 1e7;
    x[1] = 1e7;
    let label = 0i64;
    let t = tensor(&raw const label, I64, &[(1, 1)]);
    for op in LOSSES {
        for c in [2i64, 8] {
            let l = loss(op, &tensor(x.as_ptr(), F32, &[(1, c), (c, 1)]), &t);
            assert!((l - 2f32.ln()).abs() < 1e-6, "C = {c}: {l}");
        }
    }
}

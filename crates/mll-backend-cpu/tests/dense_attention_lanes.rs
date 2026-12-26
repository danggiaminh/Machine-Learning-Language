//! `mll_dense_attention_avx2` và `mll_paged_attention_avx2` cho NaN ở đúng những ô
//! mà `ref` cho NaN khi có điểm -inf và V chứa inf hay NaN: trọng số 0 của khóa đó
//! nhân với V không hữu hạn vẫn là NaN.

use std::ffi::c_void;

use mll_backend_cpu::ffi::MllTensor;
use mll_backend_cpu::kernels::{
    mll_dense_attention, mll_dense_attention_avx2, mll_dense_attention_avx2_workspace,
    mll_dense_attention_workspace, mll_paged_attention, mll_paged_attention_avx2,
    mll_paged_attention_workspace,
};

const F64: i32 = 1;
const F32: i32 = 2;
const I32: i32 = 6;

fn tensor<T>(data: &[T], dtype: i32, shape: &[usize]) -> MllTensor {
    let mut t = MllTensor {
        data: data.as_ptr().cast_mut().cast::<c_void>(),
        dtype,
        ndim: i32::try_from(shape.len()).unwrap(),
        shape: [0; 8],
        stride: [0; 8],
    };
    let mut stride = 1;
    for (d, &n) in shape.iter().enumerate().rev() {
        t.shape[d] = n as i64;
        t.stride[d] = stride;
        stride *= n as i64;
    }
    t
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u8; 64]);

fn workspace(bytes: usize) -> Vec<Line> {
    vec![Line([0; 64]); bytes.div_ceil(64).max(1)]
}

/// L = S = `n`, D = 2. Q toàn 1; K là 1, trừ khóa `cold` có điểm -inf; V là số
/// nhỏ, trừ `V[cold][0]` = `bad`. Trả kết quả của hai làn.
fn dense<T: Copy>(dtype: i32, n: usize, cold: usize, one: T, neg: T, bad: T) -> [Vec<T>; 2] {
    let d = 2;
    let q = vec![one; n * d];
    let mut k = vec![one; n * d];
    k[cold * d] = neg;
    let mut v = vec![one; n * d];
    v[cold * d] = bad;
    let shape = [n, d];
    let run = |fast: bool| {
        let out = vec![one; n * d];
        let (to, tq, tk, tv) = (
            tensor(&out, dtype, &shape),
            tensor(&q, dtype, &shape),
            tensor(&k, dtype, &shape),
            tensor(&v, dtype, &shape),
        );
        // SAFETY: bốn tensor nằm trọn trong Vec của chúng và không giao nhau; ws đủ
        // `need` byte, căn 64.
        let status = unsafe {
            if fast {
                let need = mll_dense_attention_avx2_workspace(&to, &tq, &tk, &tv);
                let mut ws = workspace(need);
                mll_dense_attention_avx2(&to, &tq, &tk, &tv, 1.0, 0, ws.as_mut_ptr().cast(), need)
            } else {
                let need = mll_dense_attention_workspace(&to, &tq, &tk, &tv);
                let mut ws = workspace(need);
                mll_dense_attention(&to, &tq, &tk, &tv, 1.0, 0, ws.as_mut_ptr().cast(), need)
            }
        };
        assert_eq!(status, 0);
        out
    };
    [run(false), run(true)]
}

/// n = 5 đi đường từng hàng, n = 128 đi đường GEMM; khóa -inf đứng đầu, giữa hay
/// trong khối sau.
#[test]
fn dense_attention_lanes_agree_on_nan_with_a_minus_inf_score() {
    for n in [5usize, 128] {
        for cold in [0, 3, n - 1] {
            for bad in [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 2.0] {
                let [reference, fast] = dense(F32, n, cold, 1.0f32, f32::NEG_INFINITY, bad);
                for (i, (r, f)) in reference.iter().zip(&fast).enumerate() {
                    let near = r.is_nan() == f.is_nan() && (r.is_nan() || (r - f).abs() < 1e-5);
                    assert!(near, "f32 n={n} cold={cold} bad={bad} [{i}]: {r} / {f}");
                }
                assert_eq!(reference[0].is_nan(), !bad.is_finite());
                let wide = f64::from(bad);
                let [reference, fast] = dense(F64, n, cold, 1.0f64, f64::NEG_INFINITY, wide);
                for (r, f) in reference.iter().zip(&fast) {
                    let near = r.is_nan() == f.is_nan() && (r.is_nan() || (r - f).abs() < 1e-12);
                    assert!(near, "f64 n={n} cold={cold} bad={bad}: {r} / {f}");
                }
            }
        }
    }
}

/// Cùng ca đó với `paged_attention`: một trang, một đầu, D = 2.
#[test]
fn paged_attention_lanes_agree_on_nan_with_a_minus_inf_score() {
    let (t, d) = (12usize, 2usize);
    for cold in [0usize, 5, 11] {
        for bad in [f32::INFINITY, f32::NAN] {
            let mut kv = vec![1.0f32; 2 * t * d];
            kv[cold * d] = f32::NEG_INFINITY;
            kv[(t + cold) * d] = bad;
            let q = vec![1.0f32; d];
            let (table, seq, len) = ([0i32], [0i32], [t as i32]);
            let [reference, fast] = [mll_paged_attention, mll_paged_attention_avx2].map(|kernel| {
                let out = vec![0.0f32; d];
                let to = tensor(&out, F32, &[1, 1, d]);
                let tq = tensor(&q, F32, &[1, 1, d]);
                let tkv = tensor(&kv, F32, &[1, 2, t, 1, d]);
                let tbt = tensor(&table, I32, &[1, 1]);
                let ts = tensor(&seq, I32, &[1]);
                let tl = tensor(&len, I32, &[1]);
                // SAFETY: mọi tensor nằm trọn trong vùng của chúng; ws đủ `need`
                // byte, căn 64.
                let status = unsafe {
                    let need = mll_paged_attention_workspace(&to, &tq, &tkv, &tbt, &ts, &tl);
                    let mut ws = workspace(need);
                    kernel(
                        &to,
                        &tq,
                        &tkv,
                        &tbt,
                        &ts,
                        &tl,
                        1.0,
                        ws.as_mut_ptr().cast(),
                        need,
                    )
                };
                assert_eq!(status, 0);
                out
            });
            assert!(reference[0].is_nan() && fast[0].is_nan(), "{cold} {bad}");
            assert_eq!(reference[1], fast[1], "{cold} {bad}");
        }
    }
}

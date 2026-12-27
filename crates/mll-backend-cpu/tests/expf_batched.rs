//! Các kernel tính `expf` theo lô (silu xuôi và ngược, cross-entropy ngược) phải
//! trùng từng bit với công thức từng phần tử dùng `f32::exp` (expf của libm).

use mll_backend_cpu::cpu_features::check_fast_cpu;
use mll_backend_cpu::dispatch::{
    dispatch_cross_entropy_backward_checked, dispatch_silu_backward_checked, dispatch_silu_checked,
};
use mll_backend_cpu::ffi::{MLL_MAX_DIMS, MllTensor};
use mll_core::dtype::DType;
use mll_core::plan::KernelPath;
use std::ffi::c_void;

fn desc<T>(data: &mut [T], dtype: DType, shape: &[usize], last_step: usize) -> MllTensor {
    let mut out_shape = [0i64; MLL_MAX_DIMS];
    let mut stride = [0i64; MLL_MAX_DIMS];
    let mut step = last_step as i64;
    for (axis, extent) in shape.iter().enumerate().rev() {
        out_shape[axis] = *extent as i64;
        stride[axis] = step;
        step *= *extent as i64;
    }
    MllTensor {
        data: data.as_mut_ptr().cast::<c_void>(),
        dtype: dtype.code(),
        ndim: shape.len() as i32,
        shape: out_shape,
        stride,
    }
}

/// Giá trị trải rộng, rải thêm biên của expf và giá trị đặc biệt.
fn values(n: usize) -> Vec<f32> {
    let special = [
        0.0,
        -0.0,
        87.9,
        88.0,
        -87.5,
        -88.5,
        -103.0,
        -120.0,
        120.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1.0e-42,
    ];
    let mut state = 7u32;
    let mut out: Vec<f32> = (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * 30.0
        })
        .collect();
    for (i, s) in special.iter().enumerate() {
        out[(i * 37 + 3) % n] = *s;
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn silu_forward_matches_libm_bit_for_bit() {
    if check_fast_cpu().is_err() {
        return;
    }
    for n in [1usize, 7, 8, 13, 509, 4096] {
        let mut x = values(n);
        let want: Vec<f32> = x.iter().map(|&v| v / (1.0 + (-v).exp())).collect();
        let mut out = vec![0.0f32; n];
        let (od, xd) = (
            desc(&mut out, DType::F32, &[1, n], 1),
            desc(&mut x, DType::F32, &[1, n], 1),
        );
        // SAFETY: hai buffer rời nhau, đủ cỡ.
        unsafe {
            dispatch_silu_checked(&od, &xd, KernelPath::Fast, &[], std::ptr::null_mut(), 0)
                .expect("silu");
        }
        assert!(bits(&out) == bits(&want), "n = {n}");
    }
}

#[test]
fn silu_backward_matches_libm_bit_for_bit() {
    // Có NaN trong kết quả thì kernel bỏ đường liền khối và tính lại theo đường
    // chung, nên phải có ca chỉ gồm giá trị hữu hạn.
    for (n, finite) in [1usize, 3, 4, 13, 509, 4096]
        .into_iter()
        .flat_map(|n| [(n, false), (n, true)])
    {
        let pick = |v: f32| if finite && !v.is_finite() { 0.5 } else { v };
        let mut x: Vec<f32> = values(n).into_iter().map(pick).collect();
        let mut go: Vec<f32> = x.iter().rev().map(|v| v * 0.01).collect();
        let want: Vec<f32> = x
            .iter()
            .zip(&go)
            .map(|(&v, &g)| {
                let sigma = 1.0 / (1.0 + (-v).exp());
                g * (sigma * (1.0 + v * (1.0 - sigma)))
            })
            .collect();
        let mut gx = vec![0.0f32; n];
        let (gxd, god, xd) = (
            desc(&mut gx, DType::F32, &[1, n], 1),
            desc(&mut go, DType::F32, &[1, n], 1),
            desc(&mut x, DType::F32, &[1, n], 1),
        );
        // SAFETY: ba buffer rời nhau, đủ cỡ.
        unsafe {
            dispatch_silu_backward_checked(&gxd, &god, &xd, &[], std::ptr::null_mut(), 0)
                .expect("silu backward");
        }
        // NaN: bit dấu/payload không được hứa, chỉ cần cùng là NaN.
        for (i, (a, b)) in gx.iter().zip(&want).enumerate() {
            assert!(
                a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
                "n = {n}, phần tử {i}: {a:e} != {b:e}"
            );
        }
    }
}

/// grad_logits của CE ngược, logits xếp theo stride cột `step`.
fn cross_entropy_grad(rows: usize, classes: usize, step: usize) -> Vec<u32> {
    let base: Vec<f32> = {
        let mut v = values(rows * classes);
        // Giữ NaN/vô cùng ở hàng đầu; các hàng sau hữu hạn để so được giá trị thật.
        for x in v.iter_mut().skip(classes) {
            if !x.is_finite() {
                *x = 0.5;
            }
        }
        v
    };
    let mut logits = vec![0.0f32; base.len() * step];
    for (i, v) in base.iter().enumerate() {
        logits[i * step] = *v;
    }
    let mut grad = vec![0.0f32; rows * classes * step];
    let mut target: Vec<i64> = (0..rows).map(|r| (r * 5 % classes) as i64).collect();
    let mut seed = [1.0f32];
    let gxd = desc(&mut grad, DType::F32, &[rows, classes], step);
    let god = desc(&mut seed, DType::F32, &[], 1);
    let xd = desc(&mut logits, DType::F32, &[rows, classes], step);
    let td = desc(&mut target, DType::I64, &[rows], 1);
    // SAFETY: bốn buffer rời nhau, đủ cỡ theo shape/stride.
    unsafe {
        dispatch_cross_entropy_backward_checked(&gxd, &god, &xd, &td, &[], std::ptr::null_mut(), 0)
            .expect("cross entropy backward");
    }
    grad.iter().step_by(step).map(|x| x.to_bits()).collect()
}

#[test]
fn cross_entropy_backward_contiguous_matches_strided() {
    for (rows, classes) in [(1, 1), (3, 7), (4, 512), (5, 2049)] {
        let (flat, strided) = (
            cross_entropy_grad(rows, classes, 1),
            cross_entropy_grad(rows, classes, 2),
        );
        for (i, (a, b)) in flat.iter().zip(&strided).enumerate() {
            let both_nan = f32::from_bits(*a).is_nan() && f32::from_bits(*b).is_nan();
            assert!(a == b || both_nan, "{rows}x{classes}, phần tử {i}");
        }
    }
}

//! AdamW f32: tensor liền khối và tensor xếp cách quãng (stride cột 2) phải cho
//! đúng từng bit. Hai cách xếp đi hai đường tính khác nhau trong kernel.

use mll_backend_cpu::dispatch::dispatch_adamw_step_checked;
use mll_backend_cpu::ffi::{MLL_MAX_DIMS, MllTensor};
use mll_core::dtype::DType;
use mll_core::plan::KernelPath;
use std::ffi::c_void;

fn desc(data: &mut [f32], rows: usize, cols: usize, step: usize) -> MllTensor {
    let mut shape = [0i64; MLL_MAX_DIMS];
    let mut stride = [0i64; MLL_MAX_DIMS];
    (shape[0], shape[1]) = (rows as i64, cols as i64);
    (stride[0], stride[1]) = ((cols * step) as i64, step as i64);
    MllTensor {
        data: data.as_mut_ptr().cast::<c_void>(),
        dtype: DType::F32.code(),
        ndim: 2,
        shape,
        stride,
    }
}

fn values(seed: u32, n: usize, spread: f32) -> Vec<f32> {
    let mut state = seed;
    let mut out: Vec<f32> = (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * spread
        })
        .collect();
    // Vài giá trị đặc biệt rải trong cả khối 4 phần tử lẫn phần dư.
    let special = [f32::NAN, f32::INFINITY, -0.0, 1.0e-42, -3.0e38];
    for (i, s) in special.iter().enumerate() {
        let at = (seed as usize + i * 5) % n;
        out[at] = *s;
    }
    out
}

/// param, exp_avg, exp_avg_sq sau ba bước, theo stride cột `step`.
fn run(rows: usize, cols: usize, step: usize, path: KernelPath) -> [Vec<u32>; 3] {
    let n = rows * cols;
    let spread = |v: &[f32]| {
        let mut data = vec![0.0f32; n * step];
        for (i, x) in v.iter().enumerate() {
            data[i * step] = *x;
        }
        data
    };
    let mut p = spread(&values(1, n, 1.5));
    let mut g = spread(&values(2, n, 0.3));
    let mut m = spread(&values(3, n, 0.1));
    let second: Vec<f32> = values(4, n, 0.01).iter().map(|x| x.abs()).collect();
    let mut v = spread(&second);
    let pd = desc(&mut p, rows, cols, step);
    let gd = desc(&mut g, rows, cols, step);
    let md = desc(&mut m, rows, cols, step);
    let vd = desc(&mut v, rows, cols, step);
    for t in 0..3 {
        // SAFETY: bốn buffer rời nhau, đủ cỡ theo shape/stride, sống qua lời gọi.
        unsafe {
            dispatch_adamw_step_checked(
                &pd,
                &gd,
                &md,
                &vd,
                t,
                0.003,
                0.9,
                0.999,
                0.01,
                1e-8,
                path,
                &[],
                std::ptr::null_mut(),
                0,
            )
            .expect("AdamW phải Ok");
        }
    }
    let bits = |d: &[f32]| d.iter().step_by(step).map(|x| x.to_bits()).collect();
    [bits(&p), bits(&m), bits(&v)]
}

#[test]
fn contiguous_adamw_matches_strided_bit_for_bit() {
    for path in [KernelPath::Ref, KernelPath::Fast] {
        if path == KernelPath::Fast && mll_backend_cpu::cpu_features::check_fast_cpu().is_err() {
            continue;
        }
        for (rows, cols) in [(3, 7), (5, 1), (4, 16), (1, 29), (17, 5)] {
            let (contiguous, strided) = (run(rows, cols, 1, path), run(rows, cols, 2, path));
            for (name, (a, b)) in ["param", "exp_avg", "exp_avg_sq"]
                .iter()
                .zip(contiguous.iter().zip(&strided))
            {
                assert!(a == b, "{rows}x{cols} {path:?}: {name} lệch bit");
            }
        }
    }
}

//! RMSNorm ngược f32: tensor liền khối (đường SSE2) và tensor xếp cách quãng
//! (đường vô hướng) phải cho đúng từng bit.

use mll_backend_cpu::dispatch::dispatch_rmsnorm_backward_checked;
use mll_backend_cpu::ffi::{MLL_MAX_DIMS, MllTensor};
use mll_core::dtype::DType;
use std::ffi::c_void;

fn desc(data: &mut [f32], shape: &[usize], last_step: usize) -> MllTensor {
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
        dtype: DType::F32.code(),
        ndim: shape.len() as i32,
        shape: out_shape,
        stride,
    }
}

fn values(seed: u32, n: usize, spread: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * spread
        })
        .collect()
}

fn spread_out(v: &[f32], step: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; v.len() * step];
    for (i, x) in v.iter().enumerate() {
        out[i * step] = *x;
    }
    out
}

/// grad_x và grad_weight theo stride cột `step`.
fn run(rows: usize, n: usize, step: usize, cancel: bool) -> (Vec<u32>, Vec<u32>) {
    let mut xv = values(1, rows * n, 3.0);
    let mut gv = values(2, rows * n, 0.01);
    if cancel {
        // Số hạng rất lớn triệt tiêu nhau: đổi thứ tự hay làn cộng dồn là lộ ngay
        // dù mean_c được làm tròn về float.
        xv = vec![1.0; rows * n];
        for (i, g) in gv.iter_mut().enumerate() {
            match (i % n) % 16 {
                1 => *g = 2.0f32.powi(80),
                5 => *g = -(2.0f32.powi(80)),
                _ => {}
            }
        }
    }
    let mut x = spread_out(&xv, step);
    let mut go = spread_out(&gv, step);
    let wv = if cancel {
        vec![1.0; n]
    } else {
        values(3, n, 1.5)
    };
    let mut w = spread_out(&wv, step);
    let mut gx = vec![0.0f32; rows * n * step];
    let mut gw = vec![0.0f32; n * step];
    let mut ws = vec![0u64; n + 64];
    let at = ws.as_mut_ptr().cast::<u8>().align_offset(64);
    let ws_bytes = ws.len() * 8 - 64;
    let gxd = desc(&mut gx, &[rows, n], step);
    let gwd = desc(&mut gw, &[n], step);
    let god = desc(&mut go, &[rows, n], step);
    let xd = desc(&mut x, &[rows, n], step);
    let wd = desc(&mut w, &[n], step);
    // SAFETY: các buffer rời nhau, đủ cỡ theo shape/stride; ws căn 64.
    unsafe {
        dispatch_rmsnorm_backward_checked(
            &gxd,
            &gwd,
            &god,
            &xd,
            &wd,
            1e-5,
            &[],
            ws.as_mut_ptr().cast::<u8>().add(at).cast::<c_void>(),
            ws_bytes,
        )
        .expect("rmsnorm backward");
    }
    let take = |v: &[f32]| v.iter().step_by(step).map(|x| x.to_bits()).collect();
    (take(&gx), take(&gw))
}

#[test]
fn contiguous_rmsnorm_backward_matches_strided() {
    for (rows, n) in [(1, 1), (3, 7), (2, 8), (5, 13), (4, 512), (3, 1029)] {
        for cancel in [false, true] {
            let (flat, strided) = (run(rows, n, 1, cancel), run(rows, n, 2, cancel));
            assert!(flat.0 == strided.0, "{rows}x{n} {cancel}: grad_x lệch bit");
            assert!(
                flat.1 == strided.1,
                "{rows}x{n} {cancel}: grad_weight lệch bit"
            );
        }
    }
}

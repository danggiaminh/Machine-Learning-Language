//! Matmul fast một hàng (M = 1): đường riêng phải cho đúng từng bit như hàng đầu của
//! đường lưới tile, lấy bằng cách chạy cùng hàng đó với M = 2.

use mll_backend_cpu::cpu_features::check_fast_cpu;
use mll_backend_cpu::ffi::{MLL_MAX_DIMS, MLL_OK, MllTensor};
use mll_backend_cpu::kernels;
use mll_core::dtype::DType;
use std::ffi::c_void;

fn desc(data: *mut f32, rows: usize, cols: usize) -> MllTensor {
    let mut shape = [0i64; MLL_MAX_DIMS];
    let mut stride = [0i64; MLL_MAX_DIMS];
    (shape[0], shape[1]) = (rows as i64, cols as i64);
    (stride[0], stride[1]) = (cols as i64, 1);
    MllTensor {
        data: data.cast::<c_void>(),
        dtype: DType::F32.code(),
        ndim: 2,
        shape,
        stride,
    }
}

fn matmul(a: &mut [f32], b: &mut [f32], rows: usize, k: usize, n: usize) -> Vec<f32> {
    let mut out = vec![7.0f32; rows * n];
    let (od, ad, bd) = (
        desc(out.as_mut_ptr(), rows, n),
        desc(a.as_mut_ptr(), rows, k),
        desc(b.as_mut_ptr(), k, n),
    );
    // SAFETY: ba buffer rời nhau, đủ cỡ; ws đúng cỡ kernel xin, căn 64.
    unsafe {
        let need = kernels::mll_matmul_avx2_workspace(&od, &ad, &bd);
        let mut ws = vec![0u8; need + 64];
        let at = ws.as_mut_ptr().align_offset(64);
        let status = kernels::mll_matmul_avx2(
            &od,
            &ad,
            &bd,
            ws.as_mut_ptr().add(at).cast::<c_void>(),
            need,
        );
        assert_eq!(status, MLL_OK);
    }
    out
}

fn values(seed: u32, len: usize) -> Vec<f32> {
    let mut state = seed;
    (0..len)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let v = (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0;
            // Độ lớn chênh nhau để thứ tự cộng lộ ra ở bit cuối.
            v * [1.0, 1024.0, 1.0 / 512.0][i % 3]
        })
        .collect()
}

#[test]
fn one_row_matches_the_tile_grid_bit_for_bit() {
    if check_fast_cpu().is_err() {
        return;
    }
    let mut cases = 0;
    for k in [1usize, 7, 8, 9, 64, 200, 513] {
        for n in [
            1usize, 7, 8, 13, 63, 64, 65, 72, 128, 192, 255, 256, 257, 640,
        ] {
            for special in [false, true] {
                let mut row = values(1, k);
                let mut b = values(2 + n as u32, k * n);
                if special {
                    row[0] = -0.0;
                    b[0] = f32::INFINITY;
                    let last = b.len() - 1;
                    b[last] = f32::NAN;
                    b[last / 2] = 1.0e-42;
                }
                let one = matmul(&mut row, &mut b, 1, k, n);
                let mut two_rows = [row.clone(), row.clone()].concat();
                let two = matmul(&mut two_rows, &mut b, 2, k, n);
                for (j, (x, y)) in one.iter().zip(&two[..n]).enumerate() {
                    assert!(
                        x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()),
                        "k = {k}, n = {n}, special = {special}, cột {j}: {x:e} != {y:e}"
                    );
                }
                cases += 1;
            }
        }
    }
    assert_eq!(cases, 7 * 14 * 2);
}

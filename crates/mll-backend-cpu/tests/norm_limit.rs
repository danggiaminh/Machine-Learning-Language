//! Giới hạn D của layernorm: hằng công khai của planner khớp với kernel qua FFI.
//!
//! Ranh giới lấy từ `mll_core::plan::LAYERNORM_MAX_D_F32` và `LAYERNORM_MAX_D_F64`. Mọi ca dùng
//! numel = 0 nên không cấp phát dữ liệu.
//! - Forward: norm.h bước 5a kiểm giới hạn trước bước 6 (numel(out) = 0 -> MLL_OK, không đọc
//!   data), nên con trỏ NULL được phép ở cả ba tensor [D]. Ở D = hằng phải MLL_OK.
//! - Backward: layernorm_bwd.h bước 4b kiểm giới hạn trước mọi bước ghi. Ở D = hằng, grad_weight
//!   và grad_bias bị zero-fill (D phần tử) và cần workspace D phần tử, nên ca này không khẳng định
//!   MLL_OK; chỉ khẳng định khác UNSUPPORTED (con trỏ NULL, kernel dừng ở bước 6). Ở D + 1 phải
//!   UNSUPPORTED; bốn tensor [D] trỏ bộ đệm 64 byte vì kernel dừng ở bước 4b trước mọi truy cập.

use mll_backend_cpu::ffi::{MLL_E_UNSUPPORTED, MLL_OK, MllTensor};
use mll_backend_cpu::kernels::*;
use std::ffi::c_void;

const DTYPE_F64: i32 = 1;
const DTYPE_F32: i32 = 2;
const EPS: f64 = 1e-5;

fn tensor(
    data: *mut c_void,
    dtype: i32,
    shape: [i64; 8],
    stride: [i64; 8],
    ndim: i32,
) -> MllTensor {
    MllTensor {
        data,
        dtype,
        ndim,
        shape,
        stride,
    }
}

/// Ma trận [rows, cols] liên tục, data NULL.
fn null_mat(dtype: i32, rows: i64, cols: i64) -> MllTensor {
    tensor(
        std::ptr::null_mut(),
        dtype,
        [rows, cols, 0, 0, 0, 0, 0, 0],
        [cols, 1, 0, 0, 0, 0, 0, 0],
        2,
    )
}

/// Vector [n] liên tục, data NULL.
fn null_vec(dtype: i32, n: i64) -> MllTensor {
    tensor(
        std::ptr::null_mut(),
        dtype,
        [n, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        1,
    )
}

/// `mll_layernorm` với out, x [0, d]; weight, bias [d]; mọi data NULL (numel(out) = 0).
fn ln_forward(dtype: i32, d: i64) -> i32 {
    let out = null_mat(dtype, 0, d);
    let x = null_mat(dtype, 0, d);
    let w = null_vec(dtype, d);
    let b = null_vec(dtype, d);
    unsafe {
        assert_eq!(
            mll_layernorm_workspace(&out, &x, &w, &b, EPS),
            0,
            "workspace phải 0 khi numel = 0"
        );
        mll_layernorm(&out, &x, &w, &b, EPS, std::ptr::null_mut(), 0)
    }
}

/// `mll_layernorm_backward`: grad_x, grad_out, x [0, d] (data NULL); weight, bias, grad_weight,
/// grad_bias [d]. Với `dummy` = true, bốn tensor [d] trỏ bộ đệm 64 byte; chỉ dùng ở D + 1, khi
/// kernel trả UNSUPPORTED trước mọi truy cập.
fn ln_backward_status(dtype: i32, d: i64, dummy: bool) -> i32 {
    let mut buf = [0u64; 8];
    let p = if dummy {
        buf.as_mut_ptr().cast::<c_void>()
    } else {
        std::ptr::null_mut()
    };
    let gx = null_mat(dtype, 0, d);
    let go = null_mat(dtype, 0, d);
    let x = null_mat(dtype, 0, d);
    let shape = [d, 0, 0, 0, 0, 0, 0, 0];
    let w = tensor(p, dtype, shape, [0; 8], 1);
    let b = tensor(p, dtype, shape, [0; 8], 1);
    let gw = tensor(p, dtype, shape, [1, 0, 0, 0, 0, 0, 0, 0], 1);
    let gb = tensor(p, dtype, shape, [1, 0, 0, 0, 0, 0, 0, 0], 1);
    unsafe { mll_layernorm_backward(&gx, &gw, &gb, &go, &x, &w, &b, EPS, std::ptr::null_mut(), 0) }
}

#[test]
fn layernorm_limit_matches_planner_const_f32() {
    let d = i64::try_from(mll_core::plan::LAYERNORM_MAX_D_F32).expect("hằng D nằm trong i64");
    assert_eq!(ln_forward(DTYPE_F32, d), MLL_OK, "D = hằng phải MLL_OK");
    assert_eq!(
        ln_forward(DTYPE_F32, d + 1),
        MLL_E_UNSUPPORTED,
        "D = hằng + 1 phải MLL_E_UNSUPPORTED"
    );
}

#[test]
fn layernorm_limit_matches_planner_const_f64() {
    let d = i64::try_from(mll_core::plan::LAYERNORM_MAX_D_F64).expect("hằng D nằm trong i64");
    assert_eq!(ln_forward(DTYPE_F64, d), MLL_OK, "D = hằng phải MLL_OK");
    assert_eq!(
        ln_forward(DTYPE_F64, d + 1),
        MLL_E_UNSUPPORTED,
        "D = hằng + 1 phải MLL_E_UNSUPPORTED"
    );
}

#[test]
fn layernorm_backward_limit_matches_planner_const() {
    let cases = [
        (DTYPE_F32, mll_core::plan::LAYERNORM_MAX_D_F32),
        (DTYPE_F64, mll_core::plan::LAYERNORM_MAX_D_F64),
    ];
    for (dtype, limit) in cases {
        let d = i64::try_from(limit).expect("hằng D nằm trong i64");
        // Ở D = hằng không khẳng định MLL_OK: grad_weight và grad_bias cần bộ nhớ D phần tử cùng
        // workspace, không phù hợp với ca đơn vị. Chỉ khẳng định khác UNSUPPORTED.
        assert_ne!(
            ln_backward_status(dtype, d, false),
            MLL_E_UNSUPPORTED,
            "dtype {dtype}: D = hằng không được UNSUPPORTED"
        );
        assert_eq!(
            ln_backward_status(dtype, d + 1, true),
            MLL_E_UNSUPPORTED,
            "dtype {dtype}: D = hằng + 1 phải UNSUPPORTED"
        );
    }
}

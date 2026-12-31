//! Kiểm thử liên kết FFI kernel: copy, compare,
//! dense attention, reduce, cross-entropy, select, adamw, sample,
//! matmul backward, rmsnorm backward, softmax backward, silu backward,
//! cross-entropy backward, binary backward.
//!
//! Lấy địa chỉ mọi symbol của kernel xuôi để linker bắt khai báo thiếu/sai tên.
//! Gọi workspace thuần (`*_workspace` với descriptor rỗng hợp lệ) để bắt sai
//! thứ tự tham số ở mức chạy, và một phép tính thật qua `mll_add`/`mll_matmul`/
//! `mll_copy`/`mll_eq` để chứng minh chữ ký đúng hành vi.
//! tensor đều nhỏ.

use mll_backend_cpu::ffi::{
    MLL_E_ALIAS, MLL_E_DTYPE, MLL_E_INDEX, MLL_E_LAYOUT, MLL_E_SHAPE, MLL_E_UNSUPPORTED, MLL_OK,
    MllTensor,
};
use mll_backend_cpu::kernels::*;
use std::ffi::c_void;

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

fn empty_tensor() -> MllTensor {
    // 0 phần tử, dtype f32 (code 2 theo mll_common.h), ndim 2.
    tensor(
        std::ptr::null_mut(),
        2,
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        2,
    )
}

#[test]
fn all_group123_symbols_link() {
    // Lấy địa chỉ từng symbol: link lỗi nếu thiếu/sai tên ở bất kỳ header nào.
    let addrs: [*const c_void; 26] = [
        mll_matmul_workspace as *const c_void,
        mll_matmul as *const c_void,
        mll_add_workspace as *const c_void,
        mll_add as *const c_void,
        mll_sub_workspace as *const c_void,
        mll_sub as *const c_void,
        mll_mul_workspace as *const c_void,
        mll_mul as *const c_void,
        mll_div_workspace as *const c_void,
        mll_div as *const c_void,
        mll_scale_workspace as *const c_void,
        mll_scale as *const c_void,
        mll_axpy_workspace as *const c_void,
        mll_axpy as *const c_void,
        mll_cast_workspace as *const c_void,
        mll_cast as *const c_void,
        mll_embedding_workspace as *const c_void,
        mll_embedding as *const c_void,
        mll_rmsnorm_workspace as *const c_void,
        mll_rmsnorm as *const c_void,
        mll_layernorm_workspace as *const c_void,
        mll_layernorm as *const c_void,
        mll_softmax_workspace as *const c_void,
        mll_softmax as *const c_void,
        mll_silu_workspace as *const c_void,
        mll_silu as *const c_void,
    ];
    for addr in addrs {
        assert!(!addr.is_null());
    }
    let more: [*const c_void; 12] = [
        mll_gelu_workspace as *const c_void,
        mll_gelu as *const c_void,
        mll_rope_workspace as *const c_void,
        mll_rope as *const c_void,
        mll_masked_fill_workspace as *const c_void,
        mll_masked_fill as *const c_void,
        mll_paged_kv_write_workspace as *const c_void,
        mll_paged_kv_write as *const c_void,
        mll_paged_attention_workspace as *const c_void,
        mll_paged_attention as *const c_void,
        mll_add_workspace as *const c_void,
        mll_cast_workspace as *const c_void,
    ];
    for addr in more {
        assert!(!addr.is_null());
    }
    let copy_addrs: [*const c_void; 2] = [
        mll_copy_workspace as *const c_void,
        mll_copy as *const c_void,
    ];
    for addr in copy_addrs {
        assert!(!addr.is_null());
    }
    let reduce_addrs: [*const c_void; 6] = [
        mll_sum_workspace as *const c_void,
        mll_sum as *const c_void,
        mll_mean_workspace as *const c_void,
        mll_mean as *const c_void,
        mll_max_workspace as *const c_void,
        mll_max as *const c_void,
    ];
    for addr in reduce_addrs {
        assert!(!addr.is_null());
    }
    let cross_entropy_addrs: [*const c_void; 2] = [
        mll_cross_entropy_workspace as *const c_void,
        mll_cross_entropy as *const c_void,
    ];
    for addr in cross_entropy_addrs {
        assert!(!addr.is_null());
    }
    let select_addrs: [*const c_void; 4] = [
        mll_argmax_workspace as *const c_void,
        mll_argmax as *const c_void,
        mll_topk_workspace as *const c_void,
        mll_topk as *const c_void,
    ];
    for addr in select_addrs {
        assert!(!addr.is_null());
    }
    let adamw_addrs: [*const c_void; 2] = [
        mll_adamw_step_workspace as *const c_void,
        mll_adamw_step as *const c_void,
    ];
    for addr in adamw_addrs {
        assert!(!addr.is_null());
    }
    let sample_addrs: [*const c_void; 2] = [
        mll_sample_workspace as *const c_void,
        mll_sample as *const c_void,
    ];
    for addr in sample_addrs {
        assert!(!addr.is_null());
    }
    let matmul_backward_addrs: [*const c_void; 2] = [
        mll_matmul_backward_workspace as *const c_void,
        mll_matmul_backward as *const c_void,
    ];
    for addr in matmul_backward_addrs {
        assert!(!addr.is_null());
    }
    let rmsnorm_bwd_addrs: [*const c_void; 2] = [
        mll_rmsnorm_backward_workspace as *const c_void,
        mll_rmsnorm_backward as *const c_void,
    ];
    for addr in rmsnorm_bwd_addrs {
        assert!(!addr.is_null());
    }
    let softmax_bwd_addrs: [*const c_void; 2] = [
        mll_softmax_backward_workspace as *const c_void,
        mll_softmax_backward as *const c_void,
    ];
    for addr in softmax_bwd_addrs {
        assert!(!addr.is_null());
    }
    let silu_bwd_addrs: [*const c_void; 6] = [
        mll_silu_backward_workspace as *const c_void,
        mll_silu_backward as *const c_void,
        mll_relu_backward_workspace as *const c_void,
        mll_relu_backward as *const c_void,
        mll_relu_workspace as *const c_void,
        mll_relu as *const c_void,
    ];
    for addr in silu_bwd_addrs {
        assert!(!addr.is_null());
    }
    let cross_entropy_bwd_addrs: [*const c_void; 2] = [
        mll_cross_entropy_backward_workspace as *const c_void,
        mll_cross_entropy_backward as *const c_void,
    ];
    for addr in cross_entropy_bwd_addrs {
        assert!(!addr.is_null());
    }
    let binary_bwd_addrs: [*const c_void; 12] = [
        mll_add_backward_workspace as *const c_void,
        mll_add_backward as *const c_void,
        mll_sub_backward_workspace as *const c_void,
        mll_sub_backward as *const c_void,
        mll_mul_backward_workspace as *const c_void,
        mll_mul_backward as *const c_void,
        mll_div_backward_workspace as *const c_void,
        mll_div_backward as *const c_void,
        mll_maximum_backward_workspace as *const c_void,
        mll_maximum_backward as *const c_void,
        mll_minimum_backward_workspace as *const c_void,
        mll_minimum_backward as *const c_void,
    ];
    for addr in binary_bwd_addrs {
        assert!(!addr.is_null());
    }
    let reduce_bwd_addrs: [*const c_void; 6] = [
        mll_sum_backward_workspace as *const c_void,
        mll_sum_backward as *const c_void,
        mll_mean_backward_workspace as *const c_void,
        mll_mean_backward as *const c_void,
        mll_max_backward_workspace as *const c_void,
        mll_max_backward as *const c_void,
    ];
    for addr in reduce_bwd_addrs {
        assert!(!addr.is_null());
    }
    let view_bwd_addrs: [*const c_void; 2] = [
        mll_view_backward_workspace as *const c_void,
        mll_view_backward as *const c_void,
    ];
    for addr in view_bwd_addrs {
        assert!(!addr.is_null());
    }
    let embedding_bwd_addrs: [*const c_void; 2] = [
        mll_embedding_backward_workspace as *const c_void,
        mll_embedding_backward as *const c_void,
    ];
    for addr in embedding_bwd_addrs {
        assert!(!addr.is_null());
    }
    let gelu_bwd_addrs: [*const c_void; 2] = [
        mll_gelu_backward_workspace as *const c_void,
        mll_gelu_backward as *const c_void,
    ];
    for addr in gelu_bwd_addrs {
        assert!(!addr.is_null());
    }
    let masked_fill_bwd_addrs: [*const c_void; 2] = [
        mll_masked_fill_backward_workspace as *const c_void,
        mll_masked_fill_backward as *const c_void,
    ];
    for addr in masked_fill_bwd_addrs {
        assert!(!addr.is_null());
    }
    let rope_bwd_addrs: [*const c_void; 2] = [
        mll_rope_backward_workspace as *const c_void,
        mll_rope_backward as *const c_void,
    ];
    for addr in rope_bwd_addrs {
        assert!(!addr.is_null());
    }
    let layernorm_bwd_addrs: [*const c_void; 2] = [
        mll_layernorm_backward_workspace as *const c_void,
        mll_layernorm_backward as *const c_void,
    ];
    for addr in layernorm_bwd_addrs {
        assert!(!addr.is_null());
    }
    let dense_bwd_addrs: [*const c_void; 2] = [
        mll_dense_attention_backward_workspace as *const c_void,
        mll_dense_attention_backward as *const c_void,
    ];
    for addr in dense_bwd_addrs {
        assert!(!addr.is_null());
    }
    let dense_addrs: [*const c_void; 2] = [
        mll_dense_attention_workspace as *const c_void,
        mll_dense_attention as *const c_void,
    ];
    for addr in dense_addrs {
        assert!(!addr.is_null());
    }
    let compare_addrs: [*const c_void; 8] = [
        mll_minimum_workspace as *const c_void,
        mll_minimum as *const c_void,
        mll_maximum_workspace as *const c_void,
        mll_maximum as *const c_void,
        mll_eq_workspace as *const c_void,
        mll_eq as *const c_void,
        mll_lt_workspace as *const c_void,
        mll_lt as *const c_void,
    ];
    for addr in compare_addrs {
        assert!(!addr.is_null());
    }
}

#[test]
fn workspace_pure_functions_return_zero_for_empty_operands() {
    let t = empty_tensor();
    let tp = &t as *const MllTensor;
    unsafe {
        assert_eq!(mll_add_workspace(tp, tp, tp), 0);
        assert_eq!(mll_matmul_workspace(tp, tp, tp), 0);
        assert_eq!(mll_cast_workspace(tp, tp), 0);
        assert_eq!(mll_softmax_workspace(tp, tp), 0);
        assert_eq!(mll_silu_workspace(tp, tp), 0);
        assert_eq!(mll_gelu_workspace(tp, tp), 0);
        assert_eq!(mll_embedding_workspace(tp, tp, tp), 0);
        assert_eq!(mll_rmsnorm_workspace(tp, tp, tp, 1e-5), 0);
        assert_eq!(mll_layernorm_workspace(tp, tp, tp, tp, 1e-5), 0);
        assert_eq!(mll_rope_workspace(tp, tp, tp, tp), 0);
        assert_eq!(mll_masked_fill_workspace(tp, tp, tp, 0.0), 0);
        assert_eq!(mll_scale_workspace(tp, tp, 1.0), 0);
        assert_eq!(mll_axpy_workspace(tp, tp, 1.0), 0);
        assert_eq!(mll_minimum_workspace(tp, tp, tp), 0);
        assert_eq!(mll_maximum_workspace(tp, tp, tp), 0);
        assert_eq!(mll_sum_workspace(tp, tp), 0);
        assert_eq!(mll_mean_workspace(tp, tp), 0);
        assert_eq!(mll_max_workspace(tp, tp), 0);
        assert_eq!(mll_sum_backward_workspace(tp, tp, tp), 0);
        assert_eq!(mll_mean_backward_workspace(tp, tp, tp), 0);
        assert_eq!(mll_max_backward_workspace(tp, tp, tp), 0);
        assert_eq!(mll_view_backward_workspace(tp, tp, tp, tp), 0);
        assert_eq!(mll_embedding_backward_workspace(tp, tp, tp, tp), 0);
        assert_eq!(mll_gelu_backward_workspace(tp, tp, tp), 0);
        assert_eq!(mll_masked_fill_backward_workspace(tp, tp, tp, tp), 0);
        assert_eq!(mll_rope_backward_workspace(tp, tp, tp, tp, tp), 0);
        assert_eq!(
            mll_layernorm_backward_workspace(tp, tp, tp, tp, tp, tp, tp, 1e-5),
            0
        );
        assert_eq!(
            mll_dense_attention_backward_workspace(tp, tp, tp, tp, tp, tp, tp),
            0
        );
        assert_eq!(mll_sum_workspace(std::ptr::null(), std::ptr::null()), 0);
        assert_eq!(mll_cross_entropy_workspace(tp, tp, tp), 0);
        assert_eq!(
            mll_cross_entropy_workspace(std::ptr::null(), std::ptr::null(), std::ptr::null()),
            0
        );
        assert_eq!(mll_argmax_workspace(tp, tp), 0);
        assert_eq!(mll_argmax_workspace(std::ptr::null(), std::ptr::null()), 0);
        assert_eq!(mll_topk_workspace(tp, tp, tp, 0), 0);
        assert_eq!(
            mll_topk_workspace(std::ptr::null(), std::ptr::null(), std::ptr::null(), -1),
            0
        );
        assert_eq!(
            mll_adamw_step_workspace(tp, tp, tp, tp, -1, f64::NAN, 2.0, -1.0, -1.0, -1.0),
            0
        );
        assert_eq!(
            mll_adamw_step_workspace(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0
            ),
            0
        );
        assert_eq!(mll_sample_workspace(tp, tp, f64::NAN, -1, 0), 0);
        assert_eq!(
            mll_sample_workspace(std::ptr::null(), std::ptr::null(), 1.0, 0, 0),
            0
        );
        assert_eq!(mll_matmul_backward_workspace(tp, tp, tp, tp, tp), 0);
        assert_eq!(
            mll_matmul_backward_workspace(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null()
            ),
            0
        );
        assert_eq!(
            mll_rmsnorm_backward_workspace(tp, tp, tp, tp, tp, f64::NAN),
            0
        );
        assert_eq!(
            mll_rmsnorm_backward_workspace(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                1e-6
            ),
            0
        );
        assert_eq!(mll_softmax_backward_workspace(tp, tp, tp), 0);
        assert_eq!(
            mll_softmax_backward_workspace(std::ptr::null(), std::ptr::null(), std::ptr::null()),
            0
        );
        assert_eq!(mll_silu_backward_workspace(tp, tp, tp), 0);
        assert_eq!(
            mll_silu_backward_workspace(std::ptr::null(), std::ptr::null(), std::ptr::null()),
            0
        );
        assert_eq!(mll_cross_entropy_backward_workspace(tp, tp, tp, tp), 0);
        assert_eq!(
            mll_cross_entropy_backward_workspace(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null()
            ),
            0
        );
        assert_eq!(mll_add_backward_workspace(tp, tp, tp, tp, tp), 0);
        assert_eq!(mll_sub_backward_workspace(tp, tp, tp, tp, tp), 0);
        assert_eq!(mll_mul_backward_workspace(tp, tp, tp, tp, tp), 0);
        assert_eq!(mll_div_backward_workspace(tp, tp, tp, tp, tp), 0);
        assert_eq!(
            mll_add_backward_workspace(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null()
            ),
            0
        );
        assert_eq!(mll_dense_attention_workspace(tp, tp, tp, tp), 0);
        assert_eq!(
            mll_dense_attention_workspace(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null()
            ),
            0
        );
        assert_eq!(mll_eq_workspace(tp, tp, tp), 0);
        assert_eq!(mll_lt_workspace(tp, tp, tp), 0);
        assert_eq!(
            mll_eq_workspace(std::ptr::null(), std::ptr::null(), std::ptr::null()),
            0
        );
        assert_eq!(mll_copy_workspace(tp, tp), 0);
        assert_eq!(mll_copy_workspace(std::ptr::null(), std::ptr::null()), 0);
    }
}

#[test]
fn add_f32_elementwise_through_ffi() {
    let mut a = [1.0f32, 2.0, 3.0];
    let mut b = [10.0f32, 20.0, 30.0];
    let mut out = [0.0f32; 3];
    let shape = [3, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let ta = tensor(a.as_mut_ptr() as *mut c_void, 2, shape, stride, 1);
    let tb = tensor(b.as_mut_ptr() as *mut c_void, 2, shape, stride, 1);
    let to = tensor(out.as_mut_ptr() as *mut c_void, 2, shape, stride, 1);
    let status = unsafe { mll_add(&to, &ta, &tb, std::ptr::null_mut(), 0) };
    assert_eq!(status, MLL_OK);
    assert_eq!(out, [11.0, 22.0, 33.0]);
}

#[test]
fn matmul_2x3_by_3x2_through_ffi() {
    let mut a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2,3]
    let mut b = [7.0f32, 8.0, 9.0, 10.0, 11.0, 12.0]; // [3,2]
    let mut out = [0.0f32; 4]; // [2,2]
    let ta = tensor(
        a.as_mut_ptr() as *mut c_void,
        2,
        [2, 3, 0, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tb = tensor(
        b.as_mut_ptr() as *mut c_void,
        2,
        [3, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let to = tensor(
        out.as_mut_ptr() as *mut c_void,
        2,
        [2, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let ws_need = unsafe { mll_matmul_workspace(&to, &ta, &tb) };
    assert_eq!(ws_need, 0, "f32 matmul không cần workspace");
    let status = unsafe { mll_matmul(&to, &ta, &tb, std::ptr::null_mut(), 0) };
    assert_eq!(status, MLL_OK);
    assert_eq!(out, [58.0, 64.0, 139.0, 154.0]);
}

#[test]
fn matmul_integer_dtype_is_unsupported_not_wrapped() {
    // i64 (code 5) qua FFI phải trả MLL_E_UNSUPPORTED (9) như matmul.h đã chốt, không tính sai.
    let mut a = [1i64, 2, 3, 4];
    let mut b = [5i64, 6, 7, 8];
    let mut out = [0i64; 4];
    let ta = tensor(
        a.as_mut_ptr() as *mut c_void,
        5,
        [2, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tb = tensor(
        b.as_mut_ptr() as *mut c_void,
        5,
        [2, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let to = tensor(
        out.as_mut_ptr() as *mut c_void,
        5,
        [2, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let status = unsafe { mll_matmul(&to, &ta, &tb, std::ptr::null_mut(), 0) };
    assert_eq!(status, MLL_E_UNSUPPORTED);
}

#[test]
fn copy_f32_contiguous_and_transposed_source_through_ffi() {
    // Nguồn liên tục [2,3] -> đích liên tục [2,3].
    let mut src = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut out = [0.0f32; 6];
    let shape = [2, 3, 0, 0, 0, 0, 0, 0];
    let tsrc = tensor(
        src.as_mut_ptr() as *mut c_void,
        2,
        shape,
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tout = tensor(
        out.as_mut_ptr() as *mut c_void,
        2,
        shape,
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let status = unsafe { mll_copy(&tout, &tsrc, std::ptr::null_mut(), 0) };
    assert_eq!(status, MLL_OK);
    assert_eq!(out, src);

    // Nguồn chuyển vị [3,2] stride [1,3] (cùng buffer trên): phần tử logic
    // (r,c) nằm ở c*3+r -> [[1,4],[2,5],[3,6]], đích liên tục [3,2].
    let mut logical = [0.0f32; 6];
    let tsrc_t = tensor(
        src.as_mut_ptr() as *mut c_void,
        2,
        [3, 2, 0, 0, 0, 0, 0, 0],
        [1, 3, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tout_t = tensor(
        logical.as_mut_ptr() as *mut c_void,
        2,
        [3, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let status = unsafe { mll_copy(&tout_t, &tsrc_t, std::ptr::null_mut(), 0) };
    assert_eq!(status, MLL_OK);
    assert_eq!(logical, [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
}

#[test]
fn copy_expand_source_and_padded_destination_do_not_touch_padding() {
    // Nguồn logic [3,4] stride [0,1] (expand một hàng) trên buffer 4 phần tử;
    // đích đệm hàng stride 5 không được chạm phần đệm.
    let src = [10.0f32, 20.0, 30.0, 40.0];
    let sentinel = -999.0f32;
    let mut buf = [sentinel; 15];
    let tout = tensor(
        buf.as_mut_ptr() as *mut c_void,
        2,
        [3, 4, 0, 0, 0, 0, 0, 0],
        [5, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    // Shape đích bằng nguồn theo hợp đồng copy; expand nằm ở stride 0,
    // không phải ở shape.
    let tsrc3 = tensor(
        src.as_ptr() as *mut c_void,
        2,
        [3, 4, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let status = unsafe { mll_copy(&tout, &tsrc3, std::ptr::null_mut(), 0) };
    assert_eq!(status, MLL_OK);
    for row in 0..3 {
        assert_eq!(&buf[row * 5..row * 5 + 4], &src[..]);
        assert_eq!(buf[row * 5 + 4], sentinel, "phần đệm không được chạm");
    }
}

#[test]
fn copy_rejects_dtype_shape_alias_and_bad_output_layout_without_writing() {
    let mut src = [1.0f32, 2.0, 3.0, 4.0];
    let mut out = [-1.0f32; 4];
    let shape = [2, 2, 0, 0, 0, 0, 0, 0];
    let stride = [2, 1, 0, 0, 0, 0, 0, 0];
    let tsrc = tensor(src.as_mut_ptr() as *mut c_void, 2, shape, stride, 2);

    // Dtype lệch: f32 -> i32.
    let mut out_i = [-7i32; 4];
    let tout_i = tensor(out_i.as_mut_ptr() as *mut c_void, 5, shape, stride, 2);
    assert_eq!(
        unsafe { mll_copy(&tout_i, &tsrc, std::ptr::null_mut(), 0) },
        MLL_E_DTYPE
    );
    assert_eq!(out_i, [-7; 4]);

    // Shape lệch ndim.
    let mut out12 = [-5.0f32; 4];
    let tout12 = tensor(
        out12.as_mut_ptr() as *mut c_void,
        2,
        [4, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        1,
    );
    assert_eq!(
        unsafe { mll_copy(&tout12, &tsrc, std::ptr::null_mut(), 0) },
        MLL_E_SHAPE
    );
    assert_eq!(out12, [-5.0; 4]);

    // Alias: out trùng buffer với src.
    let talias = tensor(src.as_mut_ptr() as *mut c_void, 2, shape, stride, 2);
    assert_eq!(
        unsafe { mll_copy(&talias, &tsrc, std::ptr::null_mut(), 0) },
        MLL_E_ALIAS
    );

    // Output tự chồng: [2,2] stride [1,1].
    let tout_bad = tensor(
        out.as_mut_ptr() as *mut c_void,
        2,
        shape,
        [1, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    assert_eq!(
        unsafe { mll_copy(&tout_bad, &tsrc, std::ptr::null_mut(), 0) },
        MLL_E_LAYOUT
    );
    assert_eq!(out, [-1.0; 4]);
}

#[test]
fn copy_bool_normalizes_nonzero_source_to_one() {
    let src = [0u8, 1, 2, 0];
    let mut out = [9u8; 4];
    let shape = [4, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let tsrc = tensor(src.as_ptr() as *mut c_void, 8, shape, stride, 1);
    let tout = tensor(out.as_mut_ptr() as *mut c_void, 8, shape, stride, 1);
    assert_eq!(
        unsafe { mll_copy(&tout, &tsrc, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(out, [0, 1, 1, 0]);
}

#[test]
fn eq_f64_to_bool_through_ffi() {
    // eq/lt ghi bool trong khi nguồn là f64: đường đặc thù của compare.
    let mut a = [1.0f64, 2.0, 2.0, -0.0];
    let mut b = [1.0f64, 3.0, 2.0, 0.0];
    let mut out_eq = [9u8; 4];
    let mut out_lt = [9u8; 4];
    let shape = [4, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let ta = tensor(a.as_mut_ptr() as *mut c_void, 1, shape, stride, 1);
    let tb = tensor(b.as_mut_ptr() as *mut c_void, 1, shape, stride, 1);
    let teq = tensor(out_eq.as_mut_ptr() as *mut c_void, 8, shape, stride, 1);
    let tlt = tensor(out_lt.as_mut_ptr() as *mut c_void, 8, shape, stride, 1);
    assert_eq!(
        unsafe { mll_eq(&teq, &ta, &tb, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(
        unsafe { mll_lt(&tlt, &ta, &tb, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(out_eq, [1, 0, 1, 1]);
    assert_eq!(out_lt, [0, 1, 0, 0]);
    // Nhánh còn lại của compare qua FFI: minimum giữ dtype nguồn.
    let mut a32 = [3.0f32, -1.0, 0.0];
    let mut b32 = [2.0f32, 5.0, -0.0];
    let mut out32 = [0.0f32; 3];
    let s3 = [3, 0, 0, 0, 0, 0, 0, 0];
    let st3 = [1, 0, 0, 0, 0, 0, 0, 0];
    let ta32 = tensor(a32.as_mut_ptr() as *mut c_void, 2, s3, st3, 1);
    let tb32 = tensor(b32.as_mut_ptr() as *mut c_void, 2, s3, st3, 1);
    let to32 = tensor(out32.as_mut_ptr() as *mut c_void, 2, s3, st3, 1);
    assert_eq!(
        unsafe { mll_minimum(&to32, &ta32, &tb32, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(out32[0], 2.0);
    assert_eq!(out32[1], -1.0);
    assert_eq!(
        out32[2].to_bits(),
        0.0f32.to_bits(),
        "toán hạng đầu thắng khi bằng nhau"
    );
}

#[test]
fn dense_attention_causal_2x2_through_ffi() {
    // Q=K=V đã biết trước: hàng 0 chỉ thấy khóa 0 -> out[0] = v[0];
    // hàng 1 là softmax([s00, s01]) trên v. Kiểm giá trị bằng tính tay
    // ở f32 với scale = 1.
    let qv = [1.0f32, 0.0, 0.0, 1.0];
    let kv = [1.0f32, 0.0, 0.0, 1.0];
    let vv = [2.0f32, 0.0, 0.0, 4.0];
    let mut out = [0.0f32; 4];
    let shape = [2, 2, 0, 0, 0, 0, 0, 0];
    let stride = [2, 1, 0, 0, 0, 0, 0, 0];
    let tq = tensor(qv.as_ptr() as *mut c_void, 2, shape, stride, 2);
    let tk = tensor(kv.as_ptr() as *mut c_void, 2, shape, stride, 2);
    let tv = tensor(vv.as_ptr() as *mut c_void, 2, shape, stride, 2);
    let tout = tensor(out.as_mut_ptr() as *mut c_void, 2, shape, stride, 2);
    let status =
        unsafe { mll_dense_attention(&tout, &tq, &tk, &tv, 1.0, 1, std::ptr::null_mut(), 0) };
    assert_eq!(status, MLL_OK);
    assert_eq!(out[0], 2.0);
    assert_eq!(out[1], 0.0);
    // Hàng 1: điểm [0, 1] -> softmax [1/(1+e), e/(1+e)] trên V=[[2,0],[0,4]].
    let e = std::f32::consts::E;
    assert!((out[2] - 2.0 / (1.0 + e)).abs() < 1e-6, "out[2]={}", out[2]);
    assert!(
        (out[3] - 4.0 * e / (1.0 + e)).abs() < 1e-6,
        "out[3]={}",
        out[3]
    );
}

#[test]
fn reduce_sum_mean_max_through_ffi() {
    // x = [1, 2, 3, 4] f32, giảm toàn bộ về scalar.
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let shape = [4, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let tx = tensor(x.as_ptr() as *mut c_void, 2, shape, stride, 1);
    let scalar_shape = [0, 0, 0, 0, 0, 0, 0, 0];
    let scalar_stride = [0, 0, 0, 0, 0, 0, 0, 0];
    let tout = |buf: &mut f32| {
        tensor(
            buf as *mut f32 as *mut c_void,
            2,
            scalar_shape,
            scalar_stride,
            0,
        )
    };
    let mut out_sum = 0.0f32;
    assert_eq!(
        unsafe { mll_sum(&tout(&mut out_sum), &tx, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(out_sum, 10.0);
    let mut out_mean = 0.0f32;
    assert_eq!(
        unsafe { mll_mean(&tout(&mut out_mean), &tx, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(out_mean, 2.5);
    let mut out_max = 0.0f32;
    assert_eq!(
        unsafe { mll_max(&tout(&mut out_max), &tx, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(out_max, 4.0);
}

#[test]
fn cross_entropy_through_ffi() {
    // logits hàng 0: [2,1,0] nhãn 0; hàng 1: [0,1,2] nhãn 2.
    // loss = log(1 + e^-1 + e^-2) ~= 0.4076059 ở cả hai hàng.
    let logits = [2.0f32, 1.0, 0.0, 0.0, 1.0, 2.0];
    let target = [0i64, 2];
    let shape_x = [2, 3, 0, 0, 0, 0, 0, 0];
    let stride_x = [3, 1, 0, 0, 0, 0, 0, 0];
    let shape_t = [2, 0, 0, 0, 0, 0, 0, 0];
    let stride_t = [1, 0, 0, 0, 0, 0, 0, 0];
    let tx = tensor(logits.as_ptr() as *mut c_void, 2, shape_x, stride_x, 2);
    let tt = tensor(target.as_ptr() as *mut c_void, 5, shape_t, stride_t, 1);
    let mut out = 0.0f32;
    let tout = tensor(
        &mut out as *mut f32 as *mut c_void,
        2,
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        0,
    );
    assert_eq!(
        unsafe { mll_cross_entropy(&tout, &tx, &tt, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert!((out - 0.4076059f32).abs() < 1e-6, "loss={out}");
}

#[test]
fn select_argmax_topk_through_ffi() {
    // x hàng 0: [1, 5, 5, 2] -> argmax toàn bộ theo thứ tự hàng là chỉ số phẳng 1
    // (hòa giữ chỉ số đầu); topk k=2 theo hàng cho values [5,5], indices [1,2].
    let x = [1.0f32, 5.0, 5.0, 2.0, 0.0, 3.0, 3.0, 1.0];
    let shape_x = [2, 4, 0, 0, 0, 0, 0, 0];
    let stride_x = [4, 1, 0, 0, 0, 0, 0, 0];
    let tx = tensor(x.as_ptr() as *mut c_void, 2, shape_x, stride_x, 2);
    let zero8 = [0, 0, 0, 0, 0, 0, 0, 0];
    let mut am = -1i64;
    let tout = tensor(&mut am as *mut i64 as *mut c_void, 5, zero8, zero8, 0);
    assert_eq!(
        unsafe { mll_argmax(&tout, &tx, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(am, 1);

    let shape_o = [2, 2, 0, 0, 0, 0, 0, 0];
    let stride_o = [2, 1, 0, 0, 0, 0, 0, 0];
    let mut values = [0.0f32; 4];
    let mut indices = [0i64; 4];
    let tv = tensor(values.as_mut_ptr() as *mut c_void, 2, shape_o, stride_o, 2);
    let ti = tensor(indices.as_mut_ptr() as *mut c_void, 5, shape_o, stride_o, 2);
    assert_eq!(
        unsafe { mll_topk(&tv, &ti, &tx, 2, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(values, [5.0, 5.0, 3.0, 3.0]);
    assert_eq!(indices, [1, 2, 1, 2]);
}

#[test]
fn adamw_step_through_ffi() {
    // Một phần tử f32, step=0 -> t=1: m'=0.05, v'=0.00025, mhat=0.5, vhat=0.25.
    // p' = 1 - 0.1*0.01*1 - 0.1*0.5/(0.5+1e-8) ~= 0.899000002.
    let mut p = [1.0f32];
    let grad = [0.5f32];
    let mut m = [0.0f32];
    let mut v = [0.0f32];
    let shape = [1, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let tp = |buf: *mut f32| tensor(buf as *mut c_void, 2, shape, stride, 1);
    let tp_param = tp(p.as_mut_ptr());
    let tp_grad = tp(grad.as_ptr() as *mut f32);
    let tp_m = tp(m.as_mut_ptr());
    let tp_v = tp(v.as_mut_ptr());
    assert_eq!(
        unsafe {
            mll_adamw_step(
                &tp_param,
                &tp_grad,
                &tp_m,
                &tp_v,
                0,
                0.1,
                0.9,
                0.999,
                0.01,
                1e-8,
                std::ptr::null_mut(),
                0,
            )
        },
        MLL_OK
    );
    assert!((m[0] - 0.05f32).abs() < 1e-7, "m={}", m[0]);
    // v' = (float)(1-0.999) * 0.25 ở f32 cho 0.00024999678, lệch kỳ vọng thập
    // phân 0.00025 đúng cỡ một ULP f32 quanh giá trị này; ngưỡng 1e-8 là chặt
    // mà không đòi bit của phép `1-beta2` tính bằng tay.
    assert!((v[0] - 0.00025f32).abs() < 1e-8, "v={}", v[0]);
    assert!((p[0] - 0.89900002f32).abs() < 1e-6, "p={}", p[0]);
    assert_eq!(grad[0], 0.5f32);
}

#[test]
fn sample_through_ffi() {
    // logits [2,1,0] f64, temperature 1, seed 0: u đầu = 0xe220a8397b1dcdaf>>11 * 2^-53
    // ~= 0.8833; xác suất softmax xấp xỉ [0.665, 0.245, 0.090], tích lũy
    // [0.665, 0.910, 1.0] so với u*total (total ~= 1.5032 trước chuẩn hóa exp)
    // cho chỉ số 1. Kiểm tất định bằng cách gọi hai lần cùng seed.
    let logits = [2.0f64, 1.0, 0.0];
    let shape_x = [3, 0, 0, 0, 0, 0, 0, 0];
    let stride_x = [1, 0, 0, 0, 0, 0, 0, 0];
    let tx = tensor(logits.as_ptr() as *mut c_void, 1, shape_x, stride_x, 1);
    let zero8 = [0, 0, 0, 0, 0, 0, 0, 0];
    let run = |seed: u64| {
        let mut out = -1i64;
        let tout = tensor(&mut out as *mut i64 as *mut c_void, 5, zero8, zero8, 0);
        assert_eq!(
            unsafe { mll_sample(&tout, &tx, 1.0, 0, seed, std::ptr::null_mut(), 0) },
            MLL_OK
        );
        out
    };
    let first = run(0);
    assert_eq!(first, run(0));
    assert!(first == 0 || first == 1 || first == 2, "out={first}");
    // seed 0, u ~= 0.8833 -> chỉ số 1 theo phép tính tay ở trên.
    assert_eq!(first, 1);
}

#[test]
fn matmul_backward_through_ffi() {
    // a = [[1,2],[3,4]], b = [[2,0],[1,1]], grad_out = đầy 1 (2x2).
    // grad_a = go @ b^T = [[2,2],[2,2]]; grad_b = a^T @ go = [[4,4],[6,6]].
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [2.0f32, 0.0, 1.0, 1.0];
    let go = [1.0f32; 4];
    let mut ga = [0.0f32; 4];
    let mut gb = [0.0f32; 4];
    let shape = [2, 2, 0, 0, 0, 0, 0, 0];
    let stride = [2, 1, 0, 0, 0, 0, 0, 0];
    let ta = tensor(a.as_ptr() as *mut c_void, 2, shape, stride, 2);
    let tb = tensor(b.as_ptr() as *mut c_void, 2, shape, stride, 2);
    let tgo = tensor(go.as_ptr() as *mut c_void, 2, shape, stride, 2);
    let tga = tensor(ga.as_mut_ptr() as *mut c_void, 2, shape, stride, 2);
    let tgb = tensor(gb.as_mut_ptr() as *mut c_void, 2, shape, stride, 2);
    assert_eq!(
        unsafe { mll_matmul_backward(&tga, &tgb, &tgo, &ta, &tb, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(ga, [2.0, 2.0, 2.0, 2.0]);
    assert_eq!(gb, [4.0, 4.0, 6.0, 6.0]);
}

#[test]
fn rmsnorm_backward_through_ffi() {
    // x=[1,2,3], w=[2,1,-1], go=[1,0,2], eps=1e-6, f64.
    // r = 1/sqrt(mean(x^2)+eps); grad_x theo công thức header, grad_weight = go*xn.
    let x = [1.0f64, 2.0, 3.0];
    let w = [2.0f64, 1.0, -1.0];
    let go = [1.0f64, 0.0, 2.0];
    let mut gx = [0.0f64; 3];
    let mut gw = [0.0f64; 3];
    let shape = [3, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let t = |buf: *mut f64| tensor(buf as *mut c_void, 1, shape, stride, 1);
    let tx = t(x.as_ptr() as *mut f64);
    let tw = t(w.as_ptr() as *mut f64);
    let tgo = t(go.as_ptr() as *mut f64);
    let tgx = t(gx.as_mut_ptr());
    let tgw = t(gw.as_mut_ptr());
    let need = unsafe { mll_rmsnorm_backward_workspace(&tgx, &tgw, &tgo, &tx, &tw, 1e-6) };
    assert_eq!(need, 64); // 3 * f64 = 24 -> align 64
    // Vec<u8> không bảo đảm căn 64; mảng u64 căn 8 và cần vẫn kiểm ws_lo % 64
    // ở kernel — dùng buffer [f64; 8] (64 byte, căn 8) không đủ bảo đảm 64.
    // Cấp thừa và tự căn theo địa chỉ như mllk.workspace làm.
    let raw = vec![0u8; need + 64];
    let ws_ptr = {
        let addr = raw.as_ptr() as usize;
        let aligned = (addr + 63) & !63usize;
        aligned as *mut c_void
    };
    assert_eq!(
        unsafe { mll_rmsnorm_backward(&tgx, &tgw, &tgo, &tx, &tw, 1e-6, ws_ptr, need,) },
        MLL_OK
    );
    // kỳ vọng tính tay ở f64:
    assert!(
        (gx[0] - 1.0580799723186423f64).abs() < 1e-12,
        "gx0={}",
        gx[0]
    );
    assert!(
        (gx[1] - 0.2645199434821711f64).abs() < 1e-12,
        "gx1={}",
        gx[1]
    );
    assert!((gx[2] + 0.5290400853543f64).abs() < 1e-12, "gx2={}", gx[2]);
    assert!(
        (gw[0] - 0.4629100002887783f64).abs() < 1e-12,
        "gw0={}",
        gw[0]
    );
    assert_eq!(gw[1], 0.0);
    assert!((gw[2] - 2.77746000173267f64).abs() < 1e-12, "gw2={}", gw[2]);
}

#[test]
fn softmax_backward_through_ffi() {
    // x=[0,0] -> y=[0.5,0.5]; go=[1,0] -> dot=0.5 -> grad_x=[0.25,-0.25].
    let x = [0.0f64, 0.0];
    let go = [1.0f64, 0.0];
    let mut gx = [0.0f64; 2];
    let shape = [2, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let tx = tensor(x.as_ptr() as *mut c_void, 1, shape, stride, 1);
    let tgo = tensor(go.as_ptr() as *mut c_void, 1, shape, stride, 1);
    let tgx = tensor(gx.as_mut_ptr() as *mut c_void, 1, shape, stride, 1);
    assert_eq!(
        unsafe { mll_softmax_backward(&tgx, &tgo, &tx, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(gx, [0.25, -0.25]);
}

#[test]
fn silu_backward_through_ffi() {
    // x=[0,0] -> sigma=0.5, deriv=0.5; go=[2,-1] -> grad_x=[1,-0.5].
    let x = [0.0f64, 0.0];
    let go = [2.0f64, -1.0];
    let mut gx = [0.0f64; 2];
    let shape = [2, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let tx = tensor(x.as_ptr() as *mut c_void, 1, shape, stride, 1);
    let tgo = tensor(go.as_ptr() as *mut c_void, 1, shape, stride, 1);
    let tgx = tensor(gx.as_mut_ptr() as *mut c_void, 1, shape, stride, 1);
    assert_eq!(
        unsafe { mll_silu_backward(&tgx, &tgo, &tx, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(gx, [1.0, -0.5]);
}

#[test]
fn cross_entropy_backward_through_ffi() {
    // logits [2,1,0] f64, target 0, grad_out=1, N=1:
    // grad = softmax([2,1,0]) - [1,0,0] ~= [-0.3348, 0.2447, 0.0900].
    let logits = [2.0f64, 1.0, 0.0];
    let target = [0i64];
    let go = [1.0f64];
    let mut gl = [0.0f64; 3];
    let shape_x = [3, 0, 0, 0, 0, 0, 0, 0];
    let stride_x = [1, 0, 0, 0, 0, 0, 0, 0];
    let zero8 = [0, 0, 0, 0, 0, 0, 0, 0];
    let tx = tensor(logits.as_ptr() as *mut c_void, 1, shape_x, stride_x, 1);
    // logits 1D [3] -> target scalar 0 chiều.
    let tt = tensor(target.as_ptr() as *mut c_void, 5, zero8, zero8, 0);
    let tgo = tensor(go.as_ptr() as *mut c_void, 1, zero8, zero8, 0);
    let tgl = tensor(gl.as_mut_ptr() as *mut c_void, 1, shape_x, stride_x, 1);
    assert_eq!(
        unsafe { mll_cross_entropy_backward(&tgl, &tgo, &tx, &tt, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    let expected = [-0.3347590f64, 0.2447285, 0.0900306];
    for (actual, want) in gl.iter().zip(expected) {
        assert!((actual - want).abs() < 1e-6, "gl={gl:?}");
    }
}

#[test]
fn binary_backward_through_ffi() {
    // a=[2,3] f64, b=[4,5], go=[1,1]:
    // add ga=gb=[1,1]; mul ga=[4,5], gb=[2,3]; div ga=[0.25,0.2],
    // gb=[-2/16, -3/25] = [-0.125, -0.12]; sub ga=[1,1], gb=[-1,-1].
    let a = [2.0f64, 3.0];
    let b = [4.0f64, 5.0];
    let go = [1.0f64, 1.0];
    let shape = [2, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let t = |buf: *mut f64| tensor(buf as *mut c_void, 1, shape, stride, 1);
    let ta = t(a.as_ptr() as *mut f64);
    let tb = t(b.as_ptr() as *mut f64);
    let tgo = t(go.as_ptr() as *mut f64);
    type BwdFn = unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> i32;
    type WsFn = unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
    ) -> usize;
    let run = |op: BwdFn, wsfn: WsFn| {
        let mut ga = [0.0f64; 2];
        let mut gb = [0.0f64; 2];
        let tga = t(ga.as_mut_ptr());
        let tgb = t(gb.as_mut_ptr());
        let need = unsafe { wsfn(&tga, &tgb, &tgo, &ta, &tb) };
        assert!(need > 0);
        let raw = vec![0u8; need + 64];
        let ws_ptr = {
            let addr = raw.as_ptr() as usize;
            ((addr + 63) & !63usize) as *mut c_void
        };
        assert_eq!(
            unsafe { op(&tga, &tgb, &tgo, &ta, &tb, ws_ptr, need) },
            MLL_OK
        );
        (ga, gb)
    };
    let (ga, gb) = run(mll_add_backward, mll_add_backward_workspace);
    assert_eq!(ga, [1.0, 1.0]);
    assert_eq!(gb, [1.0, 1.0]);
    let (ga, gb) = run(mll_mul_backward, mll_mul_backward_workspace);
    assert_eq!(ga, [4.0, 5.0]);
    assert_eq!(gb, [2.0, 3.0]);
    let (ga, gb) = run(mll_div_backward, mll_div_backward_workspace);
    assert!(
        (ga[0] - 0.25).abs() < 1e-12 && (ga[1] - 0.2).abs() < 1e-12,
        "ga={ga:?}"
    );
    assert!(
        (gb[0] + 0.125).abs() < 1e-12 && (gb[1] + 0.12).abs() < 1e-12,
        "gb={gb:?}"
    );
    let (ga, gb) = run(mll_sub_backward, mll_sub_backward_workspace);
    assert_eq!(ga, [1.0, 1.0]);
    assert_eq!(gb, [-1.0, -1.0]);
}

#[test]
fn reduce_backward_through_ffi() {
    // x đứng hàng [1,3,3,2; 3,1,4,2] (numel 8), grad_out = 6 (scalar):
    // sum -> mọi phần tử 6; mean -> 6/8 = 0.75 khắp nơi;
    // max -> cực đại duy nhất 4 ở vị trí (1,2) nhận toàn bộ 6, còn lại 0.
    let x = [1.0f64, 3.0, 3.0, 2.0, 3.0, 1.0, 4.0, 2.0];
    let go = [6.0f64];
    let shape = [2, 4, 0, 0, 0, 0, 0, 0];
    let stride = [4, 1, 0, 0, 0, 0, 0, 0];
    let t = |buf: *mut f64| tensor(buf as *mut c_void, 1, shape, stride, 2);
    let tx = t(x.as_ptr() as *mut f64);
    let tgo = tensor(go.as_ptr() as *mut c_void, 1, [0; 8], [0; 8], 0);
    type BwdFn = unsafe extern "C" fn(
        *const MllTensor,
        *const MllTensor,
        *const MllTensor,
        *mut c_void,
        usize,
    ) -> i32;
    type WsFn = unsafe extern "C" fn(*const MllTensor, *const MllTensor, *const MllTensor) -> usize;
    let run = |op: BwdFn, wsfn: WsFn| -> ([f64; 8], i32) {
        let mut gx = [f64::NAN; 8];
        let tgx = t(gx.as_mut_ptr());
        let need = unsafe { wsfn(&tgx, &tgo, &tx) };
        assert_eq!(need, 0);
        let st = unsafe { op(&tgx, &tgo, &tx, std::ptr::null_mut(), 0) };
        (gx, st)
    };
    let (gx, st) = run(mll_sum_backward, mll_sum_backward_workspace);
    assert_eq!(st, MLL_OK);
    assert_eq!(gx, [6.0; 8]);
    let (gx, st) = run(mll_mean_backward, mll_mean_backward_workspace);
    assert_eq!(st, MLL_OK);
    assert_eq!(gx, [0.75; 8]);
    let (gx, st) = run(mll_max_backward, mll_max_backward_workspace);
    assert_eq!(st, MLL_OK);
    // Cực đại của hàng là 4 ở vị trí (1,2): chỉ vị trí đó nhận 6.
    assert_eq!(gx, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 6.0, 0.0]);
    // Không ghi vào input.
    assert_eq!(x, [1.0, 3.0, 3.0, 2.0, 3.0, 1.0, 4.0, 2.0]);
    assert_eq!(go, [6.0]);
    // Nhánh rỗng: numel(x) = 0 -> MLL_OK, không ghi gì.
    let empty = tensor(
        std::ptr::null_mut(),
        1,
        [0, 3, 0, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    assert_eq!(
        unsafe { mll_max_backward(&empty, &tgo, &empty, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    // grad_x dùng chung bộ đệm với x (cùng descriptor) -> MLL_E_ALIAS.
    let gx2 = [0.0f64; 8];
    let talias = t(x.as_ptr() as *mut f64);
    assert_eq!(
        unsafe { mll_sum_backward(&talias, &tgo, &tx, std::ptr::null_mut(), 0) },
        MLL_E_ALIAS
    );
    assert_eq!(gx2, [0.0; 8]);
}

#[test]
fn view_backward_through_ffi() {
    // Transpose: x [1,2,3; 4,5,6] (2x3, strides 3,1), view_y cùng bộ đệm
    // với x nhưng shape/stride đã đổi (3x2, strides 1,3), grad_out vật
    // liệu hoá [10,20; 30,40; 50,60] -> [[10,30,50],[20,40,60]].
    let x = [1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0];
    let go = [10.0f64, 20.0, 30.0, 40.0, 50.0, 60.0];
    let tx = tensor(
        x.as_ptr() as *mut c_void,
        1,
        [2, 3, 0, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tvy = tensor(
        x.as_ptr() as *mut c_void,
        1,
        [3, 2, 0, 0, 0, 0, 0, 0],
        [1, 3, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tgo = tensor(
        go.as_ptr() as *mut c_void,
        1,
        [3, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let mut gx = [f64::NAN; 6];
    let tgx = tensor(
        gx.as_mut_ptr() as *mut c_void,
        1,
        [2, 3, 0, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let need = unsafe { mll_view_backward_workspace(&tgx, &tgo, &tvy, &tx) };
    assert!(need > 0);
    let raw = vec![0u8; need + 64];
    let ws_ptr = {
        let addr = raw.as_ptr() as usize;
        ((addr + 63) & !63usize) as *mut c_void
    };
    assert_eq!(
        unsafe { mll_view_backward(&tgx, &tgo, &tvy, &tx, ws_ptr, need) },
        MLL_OK
    );
    assert_eq!(gx, [10.0, 30.0, 50.0, 20.0, 40.0, 60.0]);
    assert_eq!(x, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(go, [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);
    // Expand: x (1,3) strides (3,1), view_y (2,3) cùng bộ đệm với
    // stride 0 ở chiều 0; hai hàng grad_out cộng dồn về một hàng.
    let xe = [1.0f64, 2.0, 3.0];
    let goe = [10.0f64, 20.0, 30.0, 1.0, 2.0, 3.0];
    let txe = tensor(
        xe.as_ptr() as *mut c_void,
        1,
        [1, 3, 0, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tvye = tensor(
        xe.as_ptr() as *mut c_void,
        1,
        [2, 3, 0, 0, 0, 0, 0, 0],
        [0, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tgoe = tensor(
        goe.as_ptr() as *mut c_void,
        1,
        [2, 3, 0, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let mut gxe = [f64::NAN; 3];
    let tgxe = tensor(
        gxe.as_mut_ptr() as *mut c_void,
        1,
        [1, 3, 0, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let neede = unsafe { mll_view_backward_workspace(&tgxe, &tgoe, &tvye, &txe) };
    assert!(neede > 0);
    let rawe = vec![0u8; neede + 64];
    let ws_ptre = {
        let addr = rawe.as_ptr() as usize;
        ((addr + 63) & !63usize) as *mut c_void
    };
    assert_eq!(
        unsafe { mll_view_backward(&tgxe, &tgoe, &tvye, &txe, ws_ptre, neede) },
        MLL_OK
    );
    assert_eq!(gxe, [11.0, 22.0, 33.0]);
    // Nhánh rỗng: numel 0 -> MLL_OK, không cần ws.
    let empty = tensor(
        std::ptr::null_mut(),
        1,
        [0, 3, 0, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let go_scalar = [1.0f64];
    let tgo0 = tensor(
        go_scalar.as_ptr() as *mut c_void,
        1,
        [0, 3, 0, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    assert_eq!(
        unsafe { mll_view_backward(&empty, &tgo0, &empty, &empty, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    // grad_x dùng chung buffer với x -> MLL_E_ALIAS, x không đổi.
    assert_eq!(
        unsafe { mll_view_backward(&tx, &tgo, &tvy, &tx, ws_ptr, need) },
        MLL_E_ALIAS
    );
    assert_eq!(x, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
}

#[test]
fn embedding_backward_through_ffi() {
    // weight 4x2, idx [[0,2,2],[1,0,3]] (i64), grad_out 2x2x2:
    // row0 = go[0,0]+go[1,1] = [10,12]; row1 = go[1,0] = [7,8];
    // row2 = go[0,1]+go[0,2] = [8,10]; row3 = go[1,2] = [11,12].
    let w = [10.0f64, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0];
    let idx = [0i64, 2, 2, 1, 0, 3];
    let go = [
        1.0f64, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
    ];
    let tw = tensor(
        w.as_ptr() as *mut c_void,
        1,
        [4, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tidx = tensor(
        idx.as_ptr() as *mut c_void,
        5,
        [2, 3, 0, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tgo = tensor(
        go.as_ptr() as *mut c_void,
        1,
        [2, 3, 2, 0, 0, 0, 0, 0],
        [6, 2, 1, 0, 0, 0, 0, 0],
        3,
    );
    let mut gw = [f64::NAN; 8];
    let tgw = tensor(
        gw.as_mut_ptr() as *mut c_void,
        1,
        [4, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let need = unsafe { mll_embedding_backward_workspace(&tgw, &tgo, &tidx, &tw) };
    assert!(need > 0);
    let raw = vec![0u8; need + 64];
    let ws_ptr = {
        let addr = raw.as_ptr() as usize;
        ((addr + 63) & !63usize) as *mut c_void
    };
    assert_eq!(
        unsafe { mll_embedding_backward(&tgw, &tgo, &tidx, &tw, ws_ptr, need) },
        MLL_OK
    );
    assert_eq!(gw, [10.0, 12.0, 7.0, 8.0, 8.0, 10.0, 11.0, 12.0]);
    assert_eq!(w, [10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0]);
    assert_eq!(idx, [0, 2, 2, 1, 0, 3]);
    // idx ngoài biên ở cuối: MLL_E_INDEX và grad_weight giữ nguyên byte.
    let idx_bad = [0i64, 2, 9];
    let tidx_bad = tensor(
        idx_bad.as_ptr() as *mut c_void,
        5,
        [1, 3, 0, 0, 0, 0, 0, 0],
        [3, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let go_bad_buf = [1.0f64; 6];
    let tgo_bad = tensor(
        go_bad_buf.as_ptr() as *mut c_void,
        1,
        [1, 3, 2, 0, 0, 0, 0, 0],
        [6, 2, 1, 0, 0, 0, 0, 0],
        3,
    );
    let mut gw2 = [777.0f64; 8];
    let tgw2 = tensor(
        gw2.as_mut_ptr() as *mut c_void,
        1,
        [4, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    assert_eq!(
        unsafe { mll_embedding_backward(&tgw2, &tgo_bad, &tidx_bad, &tw, ws_ptr, need) },
        MLL_E_INDEX
    );
    assert_eq!(gw2, [777.0; 8]);
    // grad_weight dùng chung buffer với weight -> MLL_E_ALIAS.
    assert_eq!(
        unsafe { mll_embedding_backward(&tw, &tgo, &tidx, &tw, ws_ptr, need) },
        MLL_E_ALIAS
    );
    assert_eq!(w, [10.0, 11.0, 20.0, 21.0, 30.0, 31.0, 40.0, 41.0]);
}

#[test]
fn gelu_backward_through_ffi() {
    // x = [-1, 0, 1, 2], grad_out = 2 khắp nơi: grad_x = 2 * gelu'(x)
    // với gelu'(0)=0.5, gelu'(1)=1.083315372467041, gelu'(-1)=0.083315372467041...
    // (đạo hàm tính tay: 2*gelu'(-1) = -0.16663094... với dấu của go).
    let x = [-1.0f64, 0.0, 1.0, 2.0];
    let go = [2.0f64, 2.0, 2.0, 2.0];
    let shape = [1, 4, 0, 0, 0, 0, 0, 0];
    let stride = [4, 1, 0, 0, 0, 0, 0, 0];
    let t = |buf: *mut f64| tensor(buf as *mut c_void, 1, shape, stride, 2);
    let tx = t(x.as_ptr() as *mut f64);
    let tgo = t(go.as_ptr() as *mut f64);
    let mut gx = [f64::NAN; 4];
    let tgx = t(gx.as_mut_ptr());
    assert_eq!(unsafe { mll_gelu_backward_workspace(&tgx, &tgo, &tx) }, 0);
    assert_eq!(
        unsafe { mll_gelu_backward(&tgx, &tgo, &tx, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    // gelu'(v) = 0.5*(1+erf(v/sqrt2)) + v*exp(-v^2/2)/sqrt(2pi)
    let expected = [
        -0.1666309411753727f64,
        1.0,
        2.166630941175373,
        2.170463602156394,
    ];
    for (actual, want) in gx.iter().zip(expected) {
        assert!((actual - want).abs() < 1e-12, "gx={gx:?}");
    }
    assert_eq!(x, [-1.0, 0.0, 1.0, 2.0]);
    assert_eq!(go, [2.0; 4]);
}

#[test]
fn masked_fill_backward_through_ffi() {
    // x 2x2, mask [[true,false],[false,true]], grad_out [[10,20],[30,40]]
    // -> grad_x = [[+0, 20], [30, +0]] (vị trí bị che là +0 kể cả dấu).
    let x = [1.0f64, 2.0, 3.0, 4.0];
    let go = [10.0f64, 20.0, 30.0, 40.0];
    let mask = [1u8, 0, 0, 1];
    let shape = [2, 2, 0, 0, 0, 0, 0, 0];
    let stride = [2, 1, 0, 0, 0, 0, 0, 0];
    let t = |buf: *mut f64| tensor(buf as *mut c_void, 1, shape, stride, 2);
    let tx = t(x.as_ptr() as *mut f64);
    let tgo = t(go.as_ptr() as *mut f64);
    let tm = tensor(mask.as_ptr() as *mut c_void, 8, shape, stride, 2);
    let mut gx = [f64::NAN; 4];
    let tgx = t(gx.as_mut_ptr());
    assert_eq!(
        unsafe { mll_masked_fill_backward_workspace(&tgx, &tgo, &tx, &tm) },
        0
    );
    assert_eq!(
        unsafe { mll_masked_fill_backward(&tgx, &tgo, &tx, &tm, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(gx, [0.0, 20.0, 30.0, 0.0]);
    assert!(gx[0].is_sign_positive() && gx[3].is_sign_positive());
    assert_eq!(x, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(go, [10.0, 20.0, 30.0, 40.0]);
    assert_eq!(mask, [1u8, 0, 0, 1]);
    // Mask broadcast theo hàng (2,1): hàng 0 bị che toàn bộ.
    let mask_row = [1u8, 0];
    let tm2 = tensor(
        mask_row.as_ptr() as *mut c_void,
        8,
        [2, 1, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        2,
    );
    let mut gx2 = [f64::NAN; 4];
    let tgx2 = t(gx2.as_mut_ptr());
    assert_eq!(
        unsafe { mll_masked_fill_backward(&tgx2, &tgo, &tx, &tm2, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    assert_eq!(gx2, [0.0, 0.0, 30.0, 40.0]);
}

#[test]
fn rope_backward_through_ffi() {
    // Một hàng D=4 (h=2): x=[1,2,3,4], cos=[0.6,0.8], sin=[0.8,-0.6],
    // grad_out=[10,20,30,40] -> grad_x = [g1*c+g2*s, g2*c-g1*s] từng cặp
    // nửa-khối: cặp (10,30): [10*0.6+30*0.8, 30*0.6-10*0.8] = [30, 10];
    // cặp (20,40): [20*0.8+40*(-0.6), 40*0.8-20*(-0.6)] = [-8, 44].
    let x = [1.0f64, 2.0, 3.0, 4.0];
    let go = [10.0f64, 20.0, 30.0, 40.0];
    let cos = [0.6f64, 0.8];
    let sin = [0.8f64, -0.6];
    let shape_x = [1, 4, 0, 0, 0, 0, 0, 0];
    let stride_x = [4, 1, 0, 0, 0, 0, 0, 0];
    let shape_t = [2, 0, 0, 0, 0, 0, 0, 0];
    let stride_t = [1, 0, 0, 0, 0, 0, 0, 0];
    let tx = tensor(x.as_ptr() as *mut c_void, 1, shape_x, stride_x, 2);
    let tgo = tensor(go.as_ptr() as *mut c_void, 1, shape_x, stride_x, 2);
    let tcos = tensor(cos.as_ptr() as *mut c_void, 1, shape_t, stride_t, 1);
    let tsin = tensor(sin.as_ptr() as *mut c_void, 1, shape_t, stride_t, 1);
    let mut gx = [f64::NAN; 4];
    let tgx = tensor(gx.as_mut_ptr() as *mut c_void, 1, shape_x, stride_x, 2);
    assert_eq!(
        unsafe { mll_rope_backward_workspace(&tgx, &tgo, &tx, &tcos, &tsin) },
        0
    );
    assert_eq!(
        unsafe { mll_rope_backward(&tgx, &tgo, &tx, &tcos, &tsin, std::ptr::null_mut(), 0) },
        MLL_OK
    );
    let expected = [30.0f64, -8.0, 10.0, 44.0];
    for (actual, want) in gx.iter().zip(expected) {
        assert!((actual - want).abs() < 1e-12, "gx={gx:?}");
    }
    assert_eq!(x, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(go, [10.0, 20.0, 30.0, 40.0]);
}

#[test]
fn layernorm_backward_through_ffi() {
    // Một hàng [1,2,3,4], w=[1,2,3,4], b=[.1,.2,.3,.4], go=[1,2,3,4], eps=1e-5:
    // giá trị kỳ vọng là đạo hàm tính độc lập với kernel.
    let x = [1.0f64, 2.0, 3.0, 4.0];
    let w = [1.0f64, 2.0, 3.0, 4.0];
    let b = [0.1f64, 0.2, 0.3, 0.4];
    let go = [1.0f64, 2.0, 3.0, 4.0];
    let shape = [1, 4, 0, 0, 0, 0, 0, 0];
    let stride = [4, 1, 0, 0, 0, 0, 0, 0];
    let shape1 = [4, 0, 0, 0, 0, 0, 0, 0];
    let stride1 = [1, 0, 0, 0, 0, 0, 0, 0];
    let t = |buf: *mut f64| tensor(buf as *mut c_void, 1, shape, stride, 2);
    let t1 = |buf: *mut f64| tensor(buf as *mut c_void, 1, shape1, stride1, 1);
    let tx = t(x.as_ptr() as *mut f64);
    let tgo = t(go.as_ptr() as *mut f64);
    let tw = t1(w.as_ptr() as *mut f64);
    let tb = t1(b.as_ptr() as *mut f64);
    let mut gx = [f64::NAN; 4];
    let mut gw = [f64::NAN; 4];
    let mut gb = [f64::NAN; 4];
    let tgx = t(gx.as_mut_ptr());
    let tgw = t1(gw.as_mut_ptr());
    let tgb = t1(gb.as_mut_ptr());
    let need =
        unsafe { mll_layernorm_backward_workspace(&tgx, &tgw, &tgb, &tgo, &tx, &tw, &tb, 1e-5) };
    assert!(need > 0);
    let raw = vec![0u8; need + 64];
    let ws_ptr = {
        let addr = raw.as_ptr() as usize;
        ((addr + 63) & !63usize) as *mut c_void
    };
    assert_eq!(
        unsafe {
            mll_layernorm_backward(&tgx, &tgw, &tgb, &tgo, &tx, &tw, &tb, 1e-5, ws_ptr, need)
        },
        MLL_OK
    );
    let egx = [
        0.8943699483251395f64,
        -0.8944415016417775,
        -0.8944057249834598,
        0.8944772783000969,
    ];
    let egw = [
        -1.341635419968927f64,
        -0.8944236133126182,
        1.3416354199689267,
        5.3665416798757075,
    ];
    let egb = [1.0f64, 2.0, 3.0, 4.0];
    for (actual, want) in gx.iter().zip(egx) {
        assert!((actual - want).abs() < 1e-12, "gx={gx:?}");
    }
    for (actual, want) in gw.iter().zip(egw) {
        assert!((actual - want).abs() < 1e-12, "gw={gw:?}");
    }
    assert_eq!(gb, egb);
    assert_eq!(x, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(go, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(w, [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(b, [0.1, 0.2, 0.3, 0.4]);
}

#[test]
fn dense_attention_backward_through_ffi() {
    // Một lát batch=1, L=S=D=2, causal, scale=1 (giá trị là đạo hàm tính độc lập với kernel):
    // q=k=I, v=[[10,20],[30,40]], grad_out toàn 1.
    let q = [1.0f64, 0.0, 0.0, 1.0];
    let k = [1.0f64, 0.0, 0.0, 1.0];
    let v = [10.0f64, 20.0, 30.0, 40.0];
    let go = [1.0f64, 1.0, 1.0, 1.0];
    let shape = [1, 2, 2, 0, 0, 0, 0, 0];
    let stride = [4, 2, 1, 0, 0, 0, 0, 0];
    let t = |buf: *mut f64| tensor(buf as *mut c_void, 1, shape, stride, 3);
    let tq = t(q.as_ptr() as *mut f64);
    let tk = t(k.as_ptr() as *mut f64);
    let tv = t(v.as_ptr() as *mut f64);
    let tgo = t(go.as_ptr() as *mut f64);
    let mut gq = [f64::NAN; 4];
    let mut gk = [f64::NAN; 4];
    let mut gv = [f64::NAN; 4];
    let tgq = t(gq.as_mut_ptr());
    let tgk = t(gk.as_mut_ptr());
    let tgv = t(gv.as_mut_ptr());
    let need =
        unsafe { mll_dense_attention_backward_workspace(&tgq, &tgk, &tgv, &tgo, &tq, &tk, &tv) };
    assert!(need > 0);
    let raw = vec![0u8; need + 64];
    let ws_ptr = {
        let addr = raw.as_ptr() as usize;
        ((addr + 63) & !63usize) as *mut c_void
    };
    assert_eq!(
        unsafe {
            mll_dense_attention_backward(
                &tgq, &tgk, &tgv, &tgo, &tq, &tk, &tv, 1.0, 1, ws_ptr, need,
            )
        },
        MLL_OK
    );
    let egq = [0.0f64, 0.0, -7.864477329659273, 7.864477329659274];
    let egk = [0.0f64, -7.864477329659273, 0.0, 7.864477329659274];
    let egv = [
        1.2689414213699952f64,
        1.2689414213699952,
        0.7310585786300049,
        0.7310585786300049,
    ];
    for (actual, want) in gq.iter().zip(egq) {
        assert!((actual - want).abs() < 1e-12, "gq={gq:?}");
    }
    for (actual, want) in gk.iter().zip(egk) {
        assert!((actual - want).abs() < 1e-12, "gk={gk:?}");
    }
    for (actual, want) in gv.iter().zip(egv) {
        assert!((actual - want).abs() < 1e-12, "gv={gv:?}");
    }
    assert_eq!(q, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(k, [1.0, 0.0, 0.0, 1.0]);
    assert_eq!(v, [10.0, 20.0, 30.0, 40.0]);
}

/// Giá trị của relu và đạo hàm của nó: 0 tại 0, NaN giữ NaN, -0 giữ -0.
#[test]
fn relu_and_its_backward_through_ffi() {
    let x = [
        -1.5f32,
        -0.0,
        0.0,
        2.0,
        f32::NAN,
        f32::INFINITY,
        -3.0,
        4.0,
        5.0,
    ];
    let go = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let run = |stride: i64| {
        let spread = |v: &[f32]| {
            let mut s = vec![0.0f32; 9 * stride as usize];
            for (i, &e) in v.iter().enumerate() {
                s[i * stride as usize] = e;
            }
            s
        };
        let (x, go) = (spread(&x), spread(&go));
        let mut y = [9.0f32; 9];
        let mut gx = [9.0f32; 9];
        let shape = [9, 0, 0, 0, 0, 0, 0, 0];
        let unit = [1, 0, 0, 0, 0, 0, 0, 0];
        let wide = [stride, 0, 0, 0, 0, 0, 0, 0];
        let tx = tensor(x.as_ptr() as *mut c_void, 2, shape, wide, 1);
        let tgo = tensor(go.as_ptr() as *mut c_void, 2, shape, wide, 1);
        let ty = tensor(y.as_mut_ptr() as *mut c_void, 2, shape, unit, 1);
        let tgx = tensor(gx.as_mut_ptr() as *mut c_void, 2, shape, unit, 1);
        // SAFETY: bốn tensor nằm trọn trong mảng của chúng và không giao nhau.
        unsafe {
            assert_eq!(mll_relu(&ty, &tx, std::ptr::null_mut(), 0), MLL_OK);
            assert_eq!(
                mll_relu_backward(&tgx, &tgo, &tx, std::ptr::null_mut(), 0),
                MLL_OK
            );
        }
        (y.map(f32::to_bits), gx)
    };
    for stride in [1, 2] {
        let (y, gx) = run(stride);
        let want = [0.0f32, -0.0, 0.0, 2.0, x[4], f32::INFINITY, 0.0, 4.0, 5.0];
        assert_eq!(y, want.map(f32::to_bits), "stride {stride}");
        assert_eq!(gx, [0.0, 0.0, 0.0, 4.0, 5.0, 6.0, 0.0, 8.0, 9.0]);
    }
}

/// Đạo hàm maximum/minimum: bên thắng nhận g, bằng nhau chia đôi, NaN thì cả
/// hai nhận g. Đường phẳng (không broadcast) và đường broadcast cho cùng giá trị.
#[test]
fn maximum_and_minimum_backward_through_ffi() {
    let a = [1.0f32, 5.0, 3.0, f32::NAN, 3.0, 1.0, 9.0, 3.0, 2.0];
    let go = [2.0f32; 9];
    let shape = [9, 0, 0, 0, 0, 0, 0, 0];
    let unit = [1, 0, 0, 0, 0, 0, 0, 0];
    let ta = tensor(a.as_ptr() as *mut c_void, 2, shape, unit, 1);
    let tgo = tensor(go.as_ptr() as *mut c_void, 2, shape, unit, 1);
    // a so với 3: thua, thắng, hòa, NaN, hòa, thua, thắng, hòa, thua.
    let max_a = [0.0f32, 2.0, 1.0, 2.0, 1.0, 0.0, 2.0, 1.0, 0.0];
    let max_b = [2.0f32, 0.0, 1.0, 2.0, 1.0, 2.0, 0.0, 1.0, 2.0];
    for (is_max, want_a, want_b) in [(true, max_a, max_b), (false, max_b, max_a)] {
        for nb in [9usize, 1] {
            let b = vec![3.0f32; nb];
            let mut ga = [7.0f32; 9];
            let mut gb = vec![7.0f32; nb];
            let shape_b = [nb as i64, 0, 0, 0, 0, 0, 0, 0];
            let tb = tensor(b.as_ptr() as *mut c_void, 2, shape_b, unit, 1);
            let tga = tensor(ga.as_mut_ptr() as *mut c_void, 2, shape, unit, 1);
            let tgb = tensor(gb.as_mut_ptr() as *mut c_void, 2, shape_b, unit, 1);
            // SAFETY: năm tensor nằm trọn trong vùng của chúng, output không giao input;
            // ws đủ `need` byte sau khi căn 64.
            let status = unsafe {
                let need = if is_max {
                    mll_maximum_backward_workspace(&tga, &tgb, &tgo, &ta, &tb)
                } else {
                    mll_minimum_backward_workspace(&tga, &tgb, &tgo, &ta, &tb)
                };
                let raw = vec![0u8; need + 64];
                let ws = ((raw.as_ptr() as usize + 63) & !63usize) as *mut c_void;
                if is_max {
                    mll_maximum_backward(&tga, &tgb, &tgo, &ta, &tb, ws, need)
                } else {
                    mll_minimum_backward(&tga, &tgb, &tgo, &ta, &tb, ws, need)
                }
            };
            assert_eq!(status, MLL_OK);
            assert_eq!(ga, want_a, "max={is_max} nb={nb}");
            if nb == 9 {
                assert_eq!(gb, want_b, "max={is_max}");
            } else {
                assert_eq!(gb, [want_b.iter().sum::<f32>()], "max={is_max}");
            }
        }
    }
}

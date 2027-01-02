//! Khai báo FFI Rust cho kernel C đã đóng của backend CPU.
//!
//! Mỗi khai báo chép đúng chữ ký trong header tương ứng dưới
//! `csrc/ref`, `csrc/backward`, `csrc/gpu`: thứ tự tham số output, input, tham số vô
//! hướng, cuối cùng `ws`/`ws_bytes`. Kiểu `MllTensor`/`MllStatus` lấy từ
//! [`crate::ffi`] — nguồn duy nhất cho descriptor và mã trạng thái, không
//! chép lại. File này chỉ khai báo symbol thô; wrapper an toàn và cách gọi
//! theo offset thuộc dispatcher.
//!
//! `csrc/ref` có cả reduce, cross-entropy, select, adamw, amp_unscale và sample;
//! `csrc/backward` có matmul_backward và các op backward khác.

use crate::ffi::{MllStatus, MllTensor};
use core::ffi::c_void;

// SAFETY: chữ ký chép theo khai báo `MLL_API` trong `csrc/`; điều kiện của từng lời gọi do nơi gọi
// bảo đảm.
unsafe extern "C" {
    // ---- csrc/ref và csrc/fast: matmul, binary, scale_axpy, cast ----

    pub fn mll_matmul_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_matmul(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    // Mục mll_matmul_rows của `ref/matmul.h`: các hàng [row_begin, row_end) của
    // `mll_matmul`, cùng chuỗi kiểm và cùng mã; ngoài vùng chia được trả MLL_E_UNSUPPORTED và không
    // ghi. Thứ tự tham số như các khai báo khác, hai tham số vô hướng của khoảng hàng đứng
    // sau `ws`/`ws_bytes` đúng như chữ ký C.
    pub fn mll_matmul_rows(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
        row_begin: i64,
        row_end: i64,
    ) -> MllStatus;
    // Đường fast tự viết (`fast/matmul.c`): chữ ký DPS như cặp ref
    // ở trên (`ref/matmul.h`).
    pub fn mll_matmul_avx2_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_matmul_avx2(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    // Executor đa luồng đường fast (`fast/matmul.c`): mọi trạng thái
    // pool nằm trong fa_executor do caller cấp và sở hữu; chữ ký tại
    // `ref/matmul.h`. Fa_executor là kiểu opaque phía Rust — repo dùng
    // `*mut c_void` cho mọi buffer trao đổi với C (xem các `ws` ở trên) nên
    // executor cũng đi bằng `*mut c_void`, không chế struct. Cặp không ctx ở
    // trên (`mll_matmul_avx2_workspace`/`mll_matmul_avx2`) luôn đơn luồng.
    pub fn mll_matmul_avx2_executor_size() -> usize;
    pub fn mll_matmul_avx2_executor_align() -> usize;
    pub fn mll_matmul_avx2_executor_init(exec: *mut c_void, threads: i32);
    pub fn mll_matmul_avx2_executor_set_threads(exec: *mut c_void, threads: i32);
    pub fn mll_matmul_avx2_executor_threads(exec: *const c_void) -> i32;
    pub fn mll_matmul_avx2_ctx_workspace(
        exec: *const c_void,
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_matmul_avx2_ctx(
        exec: *mut c_void,
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    // 1 khi `out` của một lời gọi mll_matmul_avx2* vừa trả MLL_OK có NaN, ngược lại 0.
    pub fn mll_matmul_avx2_has_nan(out: *const MllTensor) -> i32;
    // Bật FTZ/DAZ cho luồng gọi (`common/fp_mode.h`).
    pub fn mll_fp_set_ftz_daz();
    // Bằng `has_nan(out)`, nhưng quét A, B thay cho `out` khi việc đó rẻ hơn và đủ kết luận.
    pub fn mll_matmul_avx2_needs_recheck(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> i32;
    // Affinity và topology: định nghĩa tại `common/affinity.c` (làn ref), không nằm
    // trong `fast/matmul.c`; chữ ký tại `ref/matmul.h`.
    pub fn mll_matmul_avx2_affinity_mask_bytes() -> usize;
    pub fn mll_matmul_avx2_physical_cores() -> i32;
    pub fn mll_matmul_avx2_affinity_cores(mask: *mut c_void, mask_bytes: usize) -> i32;

    pub fn mll_add_avx2_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_sub_avx2_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_mul_avx2_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_div_avx2_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_add_avx2(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_sub_avx2(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_mul_avx2(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_div_avx2(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_add_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_add(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_sub_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_sub(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_mul_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_mul(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_div_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_div(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    pub fn mll_scale_workspace(out: *const MllTensor, x: *const MllTensor, alpha: f64) -> usize;
    pub fn mll_scale(
        out: *const MllTensor,
        x: *const MllTensor,
        alpha: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_scale_avx2_workspace(
        out: *const MllTensor,
        x: *const MllTensor,
        alpha: f64,
    ) -> usize;
    pub fn mll_scale_avx2(
        out: *const MllTensor,
        x: *const MllTensor,
        alpha: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_axpy_avx2_workspace(y: *const MllTensor, x: *const MllTensor, alpha: f64) -> usize;
    pub fn mll_axpy_avx2(
        y: *const MllTensor,
        x: *const MllTensor,
        alpha: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_axpy_workspace(y: *const MllTensor, x: *const MllTensor, alpha: f64) -> usize;
    pub fn mll_axpy(
        y: *const MllTensor,
        x: *const MllTensor,
        alpha: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    pub fn mll_cast_avx2_workspace(out: *const MllTensor, input: *const MllTensor) -> usize;
    pub fn mll_cast_avx2(
        out: *const MllTensor,
        input: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_cast_workspace(out: *const MllTensor, input: *const MllTensor) -> usize;
    pub fn mll_cast(
        out: *const MllTensor,
        input: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/ref và csrc/fast: embedding, norm, softmax, act, rope, masked_fill ----

    pub fn mll_embedding_avx2_workspace(
        out: *const MllTensor,
        idx: *const MllTensor,
        weight: *const MllTensor,
    ) -> usize;
    pub fn mll_embedding_avx2(
        out: *const MllTensor,
        idx: *const MllTensor,
        weight: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_embedding_workspace(
        out: *const MllTensor,
        idx: *const MllTensor,
        weight: *const MllTensor,
    ) -> usize;
    pub fn mll_embedding(
        out: *const MllTensor,
        idx: *const MllTensor,
        weight: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    pub fn mll_rmsnorm_avx2_workspace(
        out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        eps: f64,
    ) -> usize;
    pub fn mll_rmsnorm_avx2(
        out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        eps: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_layernorm_avx2_workspace(
        out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        bias: *const MllTensor,
        eps: f64,
    ) -> usize;
    pub fn mll_layernorm_avx2(
        out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        bias: *const MllTensor,
        eps: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_rmsnorm_workspace(
        out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        eps: f64,
    ) -> usize;
    pub fn mll_rmsnorm(
        out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        eps: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_layernorm_workspace(
        out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        bias: *const MllTensor,
        eps: f64,
    ) -> usize;
    pub fn mll_layernorm(
        out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        bias: *const MllTensor,
        eps: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    pub fn mll_softmax_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_softmax(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_softmax_avx2_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_softmax_avx2(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    pub fn mll_silu_avx2_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_silu_avx2(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_gelu_avx2_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_gelu_avx2(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_silu_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_silu(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_relu_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_relu(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_gelu_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_gelu(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    pub fn mll_rope_avx2_workspace(
        out: *const MllTensor,
        x: *const MllTensor,
        cos: *const MllTensor,
        sin: *const MllTensor,
    ) -> usize;
    pub fn mll_rope_avx2(
        out: *const MllTensor,
        x: *const MllTensor,
        cos: *const MllTensor,
        sin: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_rope_workspace(
        out: *const MllTensor,
        x: *const MllTensor,
        cos: *const MllTensor,
        sin: *const MllTensor,
    ) -> usize;
    pub fn mll_rope(
        out: *const MllTensor,
        x: *const MllTensor,
        cos: *const MllTensor,
        sin: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    pub fn mll_masked_fill_avx2_workspace(
        out: *const MllTensor,
        x: *const MllTensor,
        mask: *const MllTensor,
        value: f64,
    ) -> usize;
    pub fn mll_masked_fill_avx2(
        out: *const MllTensor,
        x: *const MllTensor,
        mask: *const MllTensor,
        value: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_masked_fill_workspace(
        out: *const MllTensor,
        x: *const MllTensor,
        mask: *const MllTensor,
        value: f64,
    ) -> usize;
    pub fn mll_masked_fill(
        out: *const MllTensor,
        x: *const MllTensor,
        mask: *const MllTensor,
        value: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/ref và csrc/fast: paged_kv_write, paged_attention, dense_attention ----

    pub fn mll_paged_kv_write_workspace(
        kv_cache: *const MllTensor,
        k_new: *const MllTensor,
        v_new: *const MllTensor,
        block_table: *const MllTensor,
        tok_seq: *const MllTensor,
        tok_pos: *const MllTensor,
    ) -> usize;
    pub fn mll_paged_kv_write(
        kv_cache: *const MllTensor,
        k_new: *const MllTensor,
        v_new: *const MllTensor,
        block_table: *const MllTensor,
        tok_seq: *const MllTensor,
        tok_pos: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    pub fn mll_paged_attention_workspace(
        out: *const MllTensor,
        q: *const MllTensor,
        kv_cache: *const MllTensor,
        block_table: *const MllTensor,
        tok_seq: *const MllTensor,
        ctx_len: *const MllTensor,
    ) -> usize;
    pub fn mll_paged_attention(
        out: *const MllTensor,
        q: *const MllTensor,
        kv_cache: *const MllTensor,
        block_table: *const MllTensor,
        tok_seq: *const MllTensor,
        ctx_len: *const MllTensor,
        scale: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_paged_attention_avx2(
        out: *const MllTensor,
        q: *const MllTensor,
        kv_cache: *const MllTensor,
        block_table: *const MllTensor,
        tok_seq: *const MllTensor,
        ctx_len: *const MllTensor,
        scale: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    pub fn mll_dense_attention_workspace(
        out: *const MllTensor,
        q: *const MllTensor,
        k: *const MllTensor,
        v: *const MllTensor,
    ) -> usize;
    pub fn mll_dense_attention(
        out: *const MllTensor,
        q: *const MllTensor,
        k: *const MllTensor,
        v: *const MllTensor,
        scale: f64,
        is_causal: i32,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_dense_attention_avx2_workspace(
        out: *const MllTensor,
        q: *const MllTensor,
        k: *const MllTensor,
        v: *const MllTensor,
    ) -> usize;
    pub fn mll_dense_attention_avx2(
        out: *const MllTensor,
        q: *const MllTensor,
        k: *const MllTensor,
        v: *const MllTensor,
        scale: f64,
        is_causal: i32,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/ref/compare ----

    pub fn mll_minimum_avx2_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_maximum_avx2_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_eq_avx2_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_lt_avx2_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_minimum_avx2(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_maximum_avx2(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_eq_avx2(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_lt_avx2(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_minimum_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_minimum(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_maximum_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_maximum(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_eq_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_eq(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_lt_workspace(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_lt(
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/ref/reduce ----

    pub fn mll_sum_avx2_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_mean_avx2_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_max_avx2_workspace(out: *const MllTensor, a: *const MllTensor) -> usize;
    pub fn mll_sum_avx2(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_mean_avx2(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_max_avx2(
        out: *const MllTensor,
        a: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_sum_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_sum(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_mean_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_mean(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_max_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_max(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/ref/cross_entropy ----

    pub fn mll_cross_entropy_avx2_workspace(
        out: *const MllTensor,
        logits: *const MllTensor,
        target: *const MllTensor,
    ) -> usize;
    pub fn mll_cross_entropy_avx2(
        out: *const MllTensor,
        logits: *const MllTensor,
        target: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_cross_entropy_workspace(
        out: *const MllTensor,
        logits: *const MllTensor,
        target: *const MllTensor,
    ) -> usize;
    pub fn mll_cross_entropy(
        out: *const MllTensor,
        logits: *const MllTensor,
        target: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/ref/select ----

    pub fn mll_argmax_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_argmax(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_topk_workspace(
        values: *const MllTensor,
        indices: *const MllTensor,
        x: *const MllTensor,
        k: i64,
    ) -> usize;
    pub fn mll_topk(
        values: *const MllTensor,
        indices: *const MllTensor,
        x: *const MllTensor,
        k: i64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_argmax_avx2_workspace(out: *const MllTensor, x: *const MllTensor) -> usize;
    pub fn mll_argmax_avx2(
        out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_topk_avx2_workspace(
        values: *const MllTensor,
        indices: *const MllTensor,
        x: *const MllTensor,
        k: i64,
    ) -> usize;
    pub fn mll_topk_avx2(
        values: *const MllTensor,
        indices: *const MllTensor,
        x: *const MllTensor,
        k: i64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/ref/adamw ----

    pub fn mll_adamw_step_avx2_workspace(
        param: *const MllTensor,
        grad: *const MllTensor,
        exp_avg: *const MllTensor,
        exp_avg_sq: *const MllTensor,
        step: i64,
        lr: f64,
        beta1: f64,
        beta2: f64,
        weight_decay: f64,
        eps: f64,
    ) -> usize;
    pub fn mll_adamw_step_avx2(
        param: *const MllTensor,
        grad: *const MllTensor,
        exp_avg: *const MllTensor,
        exp_avg_sq: *const MllTensor,
        step: i64,
        lr: f64,
        beta1: f64,
        beta2: f64,
        weight_decay: f64,
        eps: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_adamw_step_workspace(
        param: *const MllTensor,
        grad: *const MllTensor,
        exp_avg: *const MllTensor,
        exp_avg_sq: *const MllTensor,
        step: i64,
        lr: f64,
        beta1: f64,
        beta2: f64,
        weight_decay: f64,
        eps: f64,
    ) -> usize;
    pub fn mll_adamw_step(
        param: *const MllTensor,
        grad: *const MllTensor,
        exp_avg: *const MllTensor,
        exp_avg_sq: *const MllTensor,
        step: i64,
        lr: f64,
        beta1: f64,
        beta2: f64,
        weight_decay: f64,
        eps: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/ref/amp_unscale ----
    // `grad` và `found_inf` đều inout, nên không có tham số output riêng; chữ ký
    // chép đúng `ref/amp_unscale.h`, lane fast cùng chữ ký.

    pub fn mll_amp_unscale_check_avx2_workspace(
        grad: *const MllTensor,
        found_inf: *const MllTensor,
        inv_scale: f64,
    ) -> usize;
    pub fn mll_amp_unscale_check_avx2(
        grad: *const MllTensor,
        found_inf: *const MllTensor,
        inv_scale: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_amp_unscale_check_workspace(
        grad: *const MllTensor,
        found_inf: *const MllTensor,
        inv_scale: f64,
    ) -> usize;
    pub fn mll_amp_unscale_check(
        grad: *const MllTensor,
        found_inf: *const MllTensor,
        inv_scale: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/ref/sample ----

    pub fn mll_sample_workspace(
        out: *const MllTensor,
        logits: *const MllTensor,
        temperature: f64,
        top_k: i64,
        seed: u64,
    ) -> usize;
    pub fn mll_sample(
        out: *const MllTensor,
        logits: *const MllTensor,
        temperature: f64,
        top_k: i64,
        seed: u64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/matmul_backward ----

    pub fn mll_matmul_backward_workspace(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_matmul_backward(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    /// Bước kiểm 1-8 và dựng plan của `mll_matmul_backward`, không ghi byte
    /// nào (`backward/matmul_backward.h`).
    pub fn mll_matmul_backward_check(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/rmsnorm_bwd ----

    pub fn mll_rmsnorm_backward_workspace(
        grad_x: *const MllTensor,
        grad_weight: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        eps: f64,
    ) -> usize;
    pub fn mll_rmsnorm_backward(
        grad_x: *const MllTensor,
        grad_weight: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        eps: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/softmax_bwd ----

    pub fn mll_softmax_backward_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
    ) -> usize;
    pub fn mll_softmax_backward(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/silu_bwd ----

    pub fn mll_silu_backward_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
    ) -> usize;
    pub fn mll_silu_backward(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_relu_backward_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
    ) -> usize;
    pub fn mll_relu_backward(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/fast/relu_bwd ----

    pub fn mll_relu_backward_avx2_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
    ) -> usize;
    pub fn mll_relu_backward_avx2(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/cross_entropy_backward ----

    pub fn mll_cross_entropy_backward_workspace(
        grad_logits: *const MllTensor,
        grad_out: *const MllTensor,
        logits: *const MllTensor,
        target: *const MllTensor,
    ) -> usize;
    pub fn mll_cross_entropy_backward(
        grad_logits: *const MllTensor,
        grad_out: *const MllTensor,
        logits: *const MllTensor,
        target: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/fast/cross_entropy_bwd ----

    pub fn mll_cross_entropy_backward_avx2_workspace(
        grad_logits: *const MllTensor,
        grad_out: *const MllTensor,
        logits: *const MllTensor,
        target: *const MllTensor,
    ) -> usize;
    pub fn mll_cross_entropy_backward_avx2(
        grad_logits: *const MllTensor,
        grad_out: *const MllTensor,
        logits: *const MllTensor,
        target: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/binary_bwd ----

    pub fn mll_add_backward_workspace(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_add_backward(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_sub_backward_workspace(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_sub_backward(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_mul_backward_workspace(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_mul_backward(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_div_backward_workspace(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_div_backward(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_maximum_backward_workspace(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_maximum_backward(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_minimum_backward_workspace(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_minimum_backward(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/fast/binary_bwd ----

    pub fn mll_add_backward_avx2_workspace(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_add_backward_avx2(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_sub_backward_avx2_workspace(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_sub_backward_avx2(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_mul_backward_avx2_workspace(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
    ) -> usize;
    pub fn mll_mul_backward_avx2(
        grad_a: *const MllTensor,
        grad_b: *const MllTensor,
        grad_out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/reduce_bwd ----

    pub fn mll_sum_backward_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
    ) -> usize;
    pub fn mll_sum_backward(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_mean_backward_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
    ) -> usize;
    pub fn mll_mean_backward(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    pub fn mll_max_backward_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
    ) -> usize;
    pub fn mll_max_backward(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/view_bwd ----

    pub fn mll_view_backward_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        view_y: *const MllTensor,
        x: *const MllTensor,
    ) -> usize;
    pub fn mll_view_backward(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        view_y: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/embedding_bwd ----

    pub fn mll_embedding_backward_workspace(
        grad_weight: *const MllTensor,
        grad_out: *const MllTensor,
        idx: *const MllTensor,
        weight: *const MllTensor,
    ) -> usize;
    pub fn mll_embedding_backward(
        grad_weight: *const MllTensor,
        grad_out: *const MllTensor,
        idx: *const MllTensor,
        weight: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/gelu_bwd ----

    pub fn mll_gelu_backward_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
    ) -> usize;
    pub fn mll_gelu_backward(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/fast/gelu_bwd ----

    pub fn mll_gelu_backward_avx2_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
    ) -> usize;
    pub fn mll_gelu_backward_avx2(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/masked_fill_bwd ----

    pub fn mll_masked_fill_backward_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        mask: *const MllTensor,
    ) -> usize;
    pub fn mll_masked_fill_backward(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        mask: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/rope_bwd ----

    pub fn mll_rope_backward_workspace(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        cos: *const MllTensor,
        sin: *const MllTensor,
    ) -> usize;
    pub fn mll_rope_backward(
        grad_x: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        cos: *const MllTensor,
        sin: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/layernorm_bwd ----

    pub fn mll_layernorm_backward_workspace(
        grad_x: *const MllTensor,
        grad_weight: *const MllTensor,
        grad_bias: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        bias: *const MllTensor,
        eps: f64,
    ) -> usize;
    pub fn mll_layernorm_backward(
        grad_x: *const MllTensor,
        grad_weight: *const MllTensor,
        grad_bias: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        bias: *const MllTensor,
        eps: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/fast/layernorm_bwd ----

    pub fn mll_layernorm_backward_avx2_workspace(
        grad_x: *const MllTensor,
        grad_weight: *const MllTensor,
        grad_bias: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        bias: *const MllTensor,
        eps: f64,
    ) -> usize;
    pub fn mll_layernorm_backward_avx2(
        grad_x: *const MllTensor,
        grad_weight: *const MllTensor,
        grad_bias: *const MllTensor,
        grad_out: *const MllTensor,
        x: *const MllTensor,
        weight: *const MllTensor,
        bias: *const MllTensor,
        eps: f64,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/backward/dense_attention_bwd ----

    pub fn mll_dense_attention_backward_workspace(
        grad_q: *const MllTensor,
        grad_k: *const MllTensor,
        grad_v: *const MllTensor,
        grad_out: *const MllTensor,
        q: *const MllTensor,
        k: *const MllTensor,
        v: *const MllTensor,
    ) -> usize;
    pub fn mll_dense_attention_backward(
        grad_q: *const MllTensor,
        grad_k: *const MllTensor,
        grad_v: *const MllTensor,
        grad_out: *const MllTensor,
        q: *const MllTensor,
        k: *const MllTensor,
        v: *const MllTensor,
        scale: f64,
        is_causal: i32,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
    /// Đường nhanh của `mll_dense_attention_backward`
    /// (csrc/fast/dense_attention_backward.c): cùng chữ ký và
    /// workspace với ref; ngoài phạm vi thân vector f32 thì chạy chính ref.
    pub fn mll_dense_attention_backward_avx2_workspace(
        grad_q: *const MllTensor,
        grad_k: *const MllTensor,
        grad_v: *const MllTensor,
        grad_out: *const MllTensor,
        q: *const MllTensor,
        k: *const MllTensor,
        v: *const MllTensor,
    ) -> usize;
    pub fn mll_dense_attention_backward_avx2(
        grad_q: *const MllTensor,
        grad_k: *const MllTensor,
        grad_v: *const MllTensor,
        grad_out: *const MllTensor,
        q: *const MllTensor,
        k: *const MllTensor,
        v: *const MllTensor,
        scale: f64,
        is_causal: i32,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;

    // ---- csrc/ref/copy ----

    pub fn mll_copy_workspace(out: *const MllTensor, src: *const MllTensor) -> usize;
    pub fn mll_copy(
        out: *const MllTensor,
        src: *const MllTensor,
        ws: *mut c_void,
        ws_bytes: usize,
    ) -> MllStatus;
}

// ---- Làn gpu (csrc/gpu), chỉ khi build tìm thấy libvulkan ----
// SAFETY: chữ ký chép theo khai báo trong `csrc/gpu`; điều kiện của từng lời gọi do nơi gọi bảo đảm.
#[cfg(mll_vulkan)]
unsafe extern "C" {
    pub fn mll_vk_ctx_size() -> usize;
    pub fn mll_vk_ctx_init(
        ctx: *mut c_void,
        ctx_bytes: usize,
        info: *mut crate::ffi::MllVkInfo,
        err: *mut crate::ffi::MllVkError,
    ) -> MllStatus;
    pub fn mll_vk_matmul(
        ctx: *mut c_void,
        out: *const MllTensor,
        a: *const MllTensor,
        b: *const MllTensor,
        max_work: u64,
        err: *mut crate::ffi::MllVkError,
    ) -> MllStatus;
}

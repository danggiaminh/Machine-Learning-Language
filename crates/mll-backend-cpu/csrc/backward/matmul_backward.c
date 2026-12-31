/*
 * matmul_backward.c: mll_matmul_backward = hai lời gọi mll_matmul (xem .h).
 * Phạm vi, thứ tự kiểm và mã lỗi: matmul_backward.h. Khuôn layout/workspace
 * chép từ ref/matmul.c; descriptor con dựng từ bản chụp.
 * Không cấp phát động, không biến toàn cục hay static ghi được .
 */
#include "matmul_backward.h"

#include <limits.h>

#include "../ref/matmul.h"

static size_t mb_align_up(size_t x) {
    size_t a = (size_t)MLL_WS_ALIGN;
    if (x > SIZE_MAX - (a - 1u)) {
        return 0;
    }
    return (x + (a - 1u)) & ~(a - 1u);
}

/* Mức ws của một tích con [rows x cols] được mở rộng f32 từ hai input có
 * tổng số phần tử rows*inner và inner*cols; chép khuôn mm_f32_segment của
 * matmul.c cho ba đoạn [rows*inner], [inner*cols], [rows*cols]. */
static int mb_f32_segment(int64_t rows, int64_t cols, size_t *seg) {
    const size_t align = (size_t)MLL_WS_ALIGN;
    size_t r = (size_t)rows;
    size_t c = (size_t)cols;
    size_t bytes;

    if (r != 0u && c > SIZE_MAX / r) {
        return 0;
    }
    bytes = r * c;
    if (bytes > SIZE_MAX / sizeof(float)) {
        return 0;
    }
    bytes *= sizeof(float);
    if (bytes > SIZE_MAX - (align - 1u)) {
        return 0;
    }
    *seg = (bytes + (align - 1u)) & ~(align - 1u);
    return 1;
}

static size_t mb_half_need(int64_t m, int64_t n, int64_t k) {
    size_t sa = 0, sb = 0, sc = 0;
    if (m <= 0 || n <= 0 || k <= 0) {
        return 0;
    }
    if (!mb_f32_segment(m, k, &sa) || !mb_f32_segment(k, n, &sb) || !mb_f32_segment(m, n, &sc)) {
        return 0;
    }
    if (sa > SIZE_MAX - sb || sa + sb > SIZE_MAX - sc) {
        return 0;
    }
    return mb_align_up(sa + sb + sc);
}

static int mb_is_half(int32_t dtype) { return dtype == MLL_BF16 || dtype == MLL_F16; }

static int mb_supported(int32_t dtype) {
    return dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16;
}

/* Kiểm shape/dtype cho cả năm tensor; không đọc data. Ghi M,N,K khi được. */
static mll_status mb_plan_shape(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                const mll_tensor *grad_out, const mll_tensor *a,
                                const mll_tensor *b, int64_t *pm, int64_t *pn, int64_t *pk) {
    mll_status st;

    st = mll_tensor_check(grad_a);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_b);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(a);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(b);
    if (st != MLL_OK) return st;

    if (grad_b->dtype != grad_a->dtype || grad_out->dtype != grad_a->dtype ||
        a->dtype != grad_a->dtype || b->dtype != grad_a->dtype) {
        return MLL_E_DTYPE;
    }
    if (!mb_supported(grad_a->dtype)) return MLL_E_UNSUPPORTED;

    if (grad_a->ndim != 2 || grad_b->ndim != 2 || grad_out->ndim != 2 || a->ndim != 2 ||
        b->ndim != 2) {
        return MLL_E_SHAPE;
    }
    *pm = a->shape[0];
    *pk = a->shape[1];
    *pn = b->shape[1];
    if (b->shape[0] != *pk || grad_out->shape[0] != *pm || grad_out->shape[1] != *pn ||
        grad_a->shape[0] != *pm || grad_a->shape[1] != *pk || grad_b->shape[0] != *pk ||
        grad_b->shape[1] != *pn) {
        return MLL_E_SHAPE;
    }
    return MLL_OK;
}

/* Hàng-chính kiểu matmul cho một ma trận rows x cols với stride (s0,s1). */
static int mb_row_major(int64_t rows, int64_t cols, int64_t s0, int64_t s1, int64_t *ld) {
    if (cols > 1 && s1 != 1) {
        return 0;
    }
    if (rows == 1) {
        *ld = cols;
        return 1;
    }
    if (s0 < cols) {
        return 0;
    }
    *ld = s0;
    return 1;
}

/* Dạng cblas của một input rows x cols (hàng-chính hoặc cột-chính/chuyển vị),
 * chép khuôn mm_input_layout2 của matmul.c. */
static int mb_input_layout(int64_t rows, int64_t cols, int64_t s0, int64_t s1, int64_t *ld) {
    if (mb_row_major(rows, cols, s0, s1, ld)) {
        return 1;
    }
    if (mb_row_major(cols, rows, s1, s0, ld)) {
        return 1;
    }
    return 0;
}

static int mb_aligned(const void *ptr, size_t elem) {
    return (((uintptr_t)ptr % elem) == 0u) ? 1 : 0;
}

/* Ghi +0 (mọi bit 0) vào output hàng-chính rows x cols, khoảng cách hàng
 * ld phần tử; chép khuôn mm_zero_rows của matmul.c. Chỉ gọi sau khi layout,
 * căn lề và khoảng byte của output đã được kiểm. */
static void mb_zero_rows(void *base, int64_t rows, int64_t cols, int64_t ld, size_t elem) {
    unsigned char *dst = (unsigned char *)base;
    size_t row_bytes = (size_t)cols * elem;
    int64_t r;

    if (rows == 1 || ld == cols) {
        memset(dst, 0, (size_t)rows * row_bytes);
        return;
    }
    for (r = 0; r < rows; ++r) {
        memset(dst + (size_t)r * (size_t)ld * elem, 0, row_bytes);
    }
}

/* need hai tích con + mức ws cha đã làm tròn, tính một lượt từ (m,n,k) đã
 * plan: *pneed_a = mb_half_need(m,k,n) cho [M,N]x[N,K]->[M,K],
 * *pneed_b = mb_half_need(k,n,m) cho [K,M]x[M,N]->[K,N]. Caller bảo đảm
 * dtype nửa, m,n,k > 0 và layout từng vai trò đã hợp lệ (mb_workspace_of
 * kiểm layout trước khi gọi; mb_exec đã qua bước 7). Hai tích con chạy
 * tuần tự trên cùng gốc ws (bước 9, ws_b = ws) nên mức cha là max của hai
 * need con, không phải tổng: sau tích 1 kết thúc, ws của nó không còn
 * được giữ nữa khi tích 2 bắt đầu. Khi một need con bằng 0 do tràn, trả
 * 0 như hợp đồng "mô tả bị từ chối trả 0"; hai need con vẫn được ghi để
 * mb_exec bước 9 truyền nguyên vẹn cho từng lời gọi con như cũ
 * (mll_matmul tự kiểm ws của nó). Các đoạn của need_a là tập con của
 * need_b (cùng ba tích m*k, k*n, m*n cộng thêm m*n nữa) nên tràn ở
 * need_b kéo theo tràn ở need_a; trường hợp đúng một need bằng 0 không
 * xảy ra với m,n,k > 0. */
static size_t mb_workspace_needs(int64_t m, int64_t n, int64_t k, size_t *pneed_a,
                                 size_t *pneed_b) {
    size_t need_a = mb_half_need(m, k, n); /* [M,N]x[N,K] -> [M,K] */
    size_t need_b = mb_half_need(k, n, m); /* [K,M]x[M,N] -> [K,N] */

    *pneed_a = need_a;
    *pneed_b = need_b;
    if (need_a == 0 || need_b == 0) {
        return 0;
    }
    return mb_align_up(need_a > need_b ? need_a : need_b);
}

static size_t mb_workspace_of(const mll_tensor *grad_a, const mll_tensor *grad_b,
                              const mll_tensor *grad_out, const mll_tensor *a,
                              const mll_tensor *b) {
    int64_t m = 0, n = 0, k = 0;
    size_t need_a, need_b;

    if (mb_plan_shape(grad_a, grad_b, grad_out, a, b, &m, &n, &k) != MLL_OK) {
        return 0;
    }
    if (!mb_is_half(grad_a->dtype)) {
        return 0; /* f32/f64 không cần ws; dtype khác đã bị plan_shape chặn */
    }
    if (m == 0 || n == 0 || k == 0) {
        return 0;
    }
    /* Kiểm layout cblas của từng vai trò như forward; sai thì mô tả bị từ
     * chối và mức cần là 0 (kernel sẽ trả mã lỗi tương ứng). */
    {
        int64_t ld = 0;
        /* Tích 1: grad_a [M,K] = grad_out [M,N] @ b^T [N,K]. */
        if (!mb_row_major(m, n, grad_out->stride[0], grad_out->stride[1], &ld) &&
            !mb_input_layout(m, n, grad_out->stride[0], grad_out->stride[1], &ld)) {
            return 0;
        }
        if (!mb_input_layout(n, k, b->stride[1], b->stride[0], &ld)) {
            return 0;
        }
        if (!mb_row_major(m, k, grad_a->stride[0], grad_a->stride[1], &ld)) {
            return 0;
        }
        /* Tích 2: grad_b [K,N] = a^T [K,M] @ grad_out [M,N]. */
        if (!mb_input_layout(k, m, a->stride[1], a->stride[0], &ld)) {
            return 0;
        }
        if (!mb_input_layout(m, n, grad_out->stride[0], grad_out->stride[1], &ld)) {
            return 0;
        }
        if (!mb_row_major(k, n, grad_b->stride[0], grad_b->stride[1], &ld)) {
            return 0;
        }
        if (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX) {
            return 0;
        }
    }
    return mb_workspace_needs(m, n, k, &need_a, &need_b);
}

/* ---- Thân ---- */

/* check_only != 0 (K4b, mll_matmul_backward_check): chạy đúng mọi bước kiểm
 * 1-8 và bước dựng hai plan con, rồi trả MLL_OK ngay trước byte ghi đầu tiên
 * (trước zero-fill của nhánh rỗng và trước hai lần exec). check_only = 0 là
 * đường của mll_matmul_backward, không đổi. */
static mll_status mb_exec(const mll_tensor *grad_a, const mll_tensor *grad_b,
                          const mll_tensor *grad_out, const mll_tensor *a, const mll_tensor *b,
                          void *ws, size_t ws_bytes, int check_only) {
    mll_status st;
    mll_tensor ga_snap, gb_snap, go_snap, a_snap, b_snap;
    mll_tensor a_t, b_t;
    int64_t m = 0, n = 0, k = 0;
    uintptr_t ga_lo = 0, ga_hi = 0, gb_lo = 0, gb_hi = 0, go_lo = 0, go_hi = 0, a_lo = 0,
            a_hi = 0, b_lo = 0, b_hi = 0;
    size_t need = 0;
    size_t need_a = 0, need_b = 0;
    int64_t ld_dummy = 0;

    /* Chụp descriptor ngay; NULL giữ NULL để bước 1 trả ARG. */
    if (grad_a != NULL) {
        ga_snap = *grad_a;
        grad_a = &ga_snap;
    }
    if (grad_b != NULL) {
        gb_snap = *grad_b;
        grad_b = &gb_snap;
    }
    if (grad_out != NULL) {
        go_snap = *grad_out;
        grad_out = &go_snap;
    }
    if (a != NULL) {
        a_snap = *a;
        a = &a_snap;
    }
    if (b != NULL) {
        b_snap = *b;
        b = &b_snap;
    }

    st = mb_plan_shape(grad_a, grad_b, grad_out, a, b, &m, &n, &k);
    if (st != MLL_OK) return st;

    /* 4-7: kiểm theo tensor sẽ được truy cập. Khi có chiều bằng 0, input
     * không bị đọc và layout của chúng không bị kiểm; output còn numel > 0
     * vẫn được kiểm đầy đủ rồi zero-fill ở bước 9. */
    {
        int any_zero = (m == 0 || n == 0 || k == 0);
        int64_t ga_numel, gb_numel, go_numel;

        if ((m != 0 && k > INT64_MAX / m) || (k != 0 && n > INT64_MAX / k) ||
            (m != 0 && n > INT64_MAX / m)) {
            return MLL_E_SHAPE;
        }
        ga_numel = m * k;
        gb_numel = k * n;
        go_numel = m * n;

        /* 5 */
        if (ga_numel > 0 && grad_a->data == NULL) return MLL_E_ARG;
        if (gb_numel > 0 && grad_b->data == NULL) return MLL_E_ARG;
        if (!any_zero && (grad_out->data == NULL || a->data == NULL || b->data == NULL)) {
            return MLL_E_ARG;
        }
        (void)go_numel;

        /* 6: byte-range cho tensor sẽ được truy cập. Input không được đọc
         * khi có chiều bằng 0: data của chúng được là NULL và khoảng giữ
         * [0,0) không giao gì; khi data có mặt thì vẫn tính khoảng để alias
         * với output sẽ ghi bị phát hiện. */
        if (ga_numel > 0) {
            st = mll_tensor_byte_range(grad_a, &ga_lo, &ga_hi);
            if (st != MLL_OK) return st;
        }
        if (gb_numel > 0) {
            st = mll_tensor_byte_range(grad_b, &gb_lo, &gb_hi);
            if (st != MLL_OK) return st;
        }
        if (!any_zero) {
            st = mll_tensor_byte_range(grad_out, &go_lo, &go_hi);
            if (st != MLL_OK) return st;
            st = mll_tensor_byte_range(a, &a_lo, &a_hi);
            if (st != MLL_OK) return st;
            st = mll_tensor_byte_range(b, &b_lo, &b_hi);
            if (st != MLL_OK) return st;
        } else {
            /* Khi có chiều bằng 0, input không bị đọc và data của chúng được
             * là NULL; khi data có mặt thì vẫn tính khoảng byte để alias với
             * output sẽ ghi bị phát hiện. Data NULL giữ khoảng rỗng [0,0). */
            if (grad_out->data != NULL) {
                st = mll_tensor_byte_range(grad_out, &go_lo, &go_hi);
                if (st != MLL_OK) return st;
            }
            if (a->data != NULL) {
                st = mll_tensor_byte_range(a, &a_lo, &a_hi);
                if (st != MLL_OK) return st;
            }
            if (b->data != NULL) {
                st = mll_tensor_byte_range(b, &b_lo, &b_hi);
                if (st != MLL_OK) return st;
            }
            (void)go_numel;
        }
        if ((ga_numel > 0 &&
             (mll_ranges_overlap(ga_lo, ga_hi, go_lo, go_hi) ||
              mll_ranges_overlap(ga_lo, ga_hi, a_lo, a_hi) ||
              mll_ranges_overlap(ga_lo, ga_hi, b_lo, b_hi))) ||
            (gb_numel > 0 &&
             (mll_ranges_overlap(gb_lo, gb_hi, go_lo, go_hi) ||
              mll_ranges_overlap(gb_lo, gb_hi, a_lo, a_hi) ||
              mll_ranges_overlap(gb_lo, gb_hi, b_lo, b_hi))) ||
            (ga_numel > 0 && gb_numel > 0 && mll_ranges_overlap(ga_lo, ga_hi, gb_lo, gb_hi))) {
            return MLL_E_ALIAS;
        }

        /* 7: layout output sẽ ghi (hàng-chính) + căn lề tensor được truy cập. */
        {
            size_t elem = mll_dtype_size(grad_a->dtype);
            if (ga_numel > 0) {
                if (!mb_row_major(m, k, grad_a->stride[0], grad_a->stride[1], &ld_dummy)) {
                    return MLL_E_LAYOUT;
                }
                if (ld_dummy > INT32_MAX) return MLL_E_UNSUPPORTED;
                if (!mb_aligned(grad_a->data, elem)) return MLL_E_LAYOUT;
            }
            if (gb_numel > 0) {
                if (!mb_row_major(k, n, grad_b->stride[0], grad_b->stride[1], &ld_dummy)) {
                    return MLL_E_LAYOUT;
                }
                if (ld_dummy > INT32_MAX) return MLL_E_UNSUPPORTED;
                if (!mb_aligned(grad_b->data, elem)) return MLL_E_LAYOUT;
            }
            if (!any_zero) {
                if (!mb_input_layout(m, n, grad_out->stride[0], grad_out->stride[1],
                                     &ld_dummy)) {
                    return MLL_E_LAYOUT;
                }
                if (ld_dummy > INT32_MAX) return MLL_E_UNSUPPORTED;
                if (!mb_input_layout(n, k, b->stride[1], b->stride[0], &ld_dummy)) {
                    return MLL_E_LAYOUT;
                }
                if (ld_dummy > INT32_MAX) return MLL_E_UNSUPPORTED;
                if (!mb_input_layout(k, m, a->stride[1], a->stride[0], &ld_dummy)) {
                    return MLL_E_LAYOUT;
                }
                if (ld_dummy > INT32_MAX) return MLL_E_UNSUPPORTED;
                if (!mb_aligned(grad_out->data, elem) || !mb_aligned(a->data, elem) ||
                    !mb_aligned(b->data, elem)) {
                    return MLL_E_LAYOUT;
                }
            }
        }
        /* 7b: cận int32 của cblas (chỉ khi thực sự gọi GEMM). */
        if (!any_zero && (m > INT32_MAX || n > INT32_MAX || k > INT32_MAX)) {
            return MLL_E_UNSUPPORTED;
        }

        /* 8: workspace chỉ khi chạy tích con (bf16/f16 và M,N,K > 0).
         * Hoist: shape đã plan ở bước 1-3 và layout đã kiểm ở bước 7/7b
         * trên đúng các bản chụp này; tính hai need con một lần tại đây
         * thay cho mb_workspace_of tự plan lại shape+layout, dùng lại ở
         * bước 9. Tổng trả về không đổi vì mọi điều kiện mb_workspace_of
         * kiểm (half, >0, layout, INT32_MAX) đều đã qua ở các bước trên. */
        if (!any_zero && mb_is_half(grad_a->dtype)) {
            need = mb_workspace_needs(m, n, k, &need_a, &need_b);
        }
        if (need > 0u) {
            uintptr_t ws_lo = (uintptr_t)ws;
            uintptr_t ws_hi;
            if (ws == NULL || ws_bytes < need || ws_lo % (uintptr_t)MLL_WS_ALIGN != 0u ||
                need > UINTPTR_MAX - ws_lo) {
                return MLL_E_WORKSPACE;
            }
            ws_hi = ws_lo + need;
            if (mll_ranges_overlap(ws_lo, ws_hi, ga_lo, ga_hi) ||
                mll_ranges_overlap(ws_lo, ws_hi, gb_lo, gb_hi) ||
                mll_ranges_overlap(ws_lo, ws_hi, go_lo, go_hi) ||
                mll_ranges_overlap(ws_lo, ws_hi, a_lo, a_hi) ||
                mll_ranges_overlap(ws_lo, ws_hi, b_lo, b_hi)) {
                return MLL_E_ALIAS;
            }
        }

        /* 9 (rỗng): zero-fill đúng output còn numel > 0, như autograd. */
        if (any_zero) {
            size_t elem = mll_dtype_size(grad_a->dtype);
            if (check_only != 0) {
                return MLL_OK;
            }
            if (ga_numel > 0) {
                int64_t ld = 0;
                (void)mb_row_major(m, k, grad_a->stride[0], grad_a->stride[1], &ld);
                mb_zero_rows(grad_a->data, m, k, ld, elem);
            }
            if (gb_numel > 0) {
                int64_t ld = 0;
                (void)mb_row_major(k, n, grad_b->stride[0], grad_b->stride[1], &ld);
                mb_zero_rows(grad_b->data, k, n, ld, elem);
            }
            return MLL_OK;
        }
    }

    /* 9: hai tích con (chỉ khi M,N,K > 0). a_t/b_t là bản chụp đã hoán đổi stride của a/b
     * (shape của b_t là [N,K] cho tích 1; của a_t là [K,M] cho tích 2). */
    b_t = *b;
    b_t.shape[0] = b->shape[1];
    b_t.shape[1] = b->shape[0];
    b_t.stride[0] = b->stride[1];
    b_t.stride[1] = b->stride[0];

    a_t = *a;
    a_t.shape[0] = a->shape[1];
    a_t.shape[1] = a->shape[0];
    a_t.stride[0] = a->stride[1];
    a_t.stride[1] = a->stride[0];

    /*
     * 9 (R33 planned-exec): build cả hai plan con một lần bằng đường internal
     * của g1, rồi exec tuần tự với đúng cap ws như cũ (need_a/need_b từ
     * mb_workspace_needs bản max của W28; ws của tích 2 là cùng gốc ws như
     * trước — mức cha là max, không phải tổng). Build trả lỗi -> trả nguyên
     * mã đó tại đúng vị trí này (trước byte ghi đầu tiên). Đối chiếu mã lỗi
     * cũ/mới theo từng nhánh: xem khối INTERNAL trong ref/matmul.h. Khác biệt
     * thứ tự duy nhất (layout bước 7 của tích con được build kiểm trước
     * data/byte-range bước 5-6 trong exec) không quan sát được qua kernel
     * này: các bước 5-7b ở trên đã chặn data NULL, tràn và alias theo khoảng
     * của cả 5 tensor cha, nên tích con nào tới được bước 9 này cũng đạt
     * mọi tiền điều kiện đó; snapshot ở build tương đương snapshot của
     * mll_matmul con cũ. Thứ tự trọng số kiểm của cha, tính số học từng tích,
     * widening và thứ tự cộng giữ nguyên (cùng thân mm_exec_planned).
     * Buffer plan cấp trên stack của khung này, căn 8 byte (_Alignas(8):
     * mm_plan chứa int64/size_t nên cần đúng alignment của chúng; mảng
     * unsigned char thường không bảo đảm và cast sang mm_plan* sẽ là UB).
     * Kích thước thật của mm_plan mở rộng (thêm 3 snapshot + 2 cờ) hiện tại
     * là 856 byte; dung lượng mỗi buffer là hằng 1024 trong file này.
     * Trước khi build, kiểm plan_size_internal() <= dung lượng buffer; nếu
     * struct phình quá 1024 thì trả MLL_E_ARG ngay (đường fail an toàn, không
     * ghi tràn stack) thay vì truyền plan_bytes = sizeof thật vào build.
     * Buffer sống tới hết hai lần exec; không dùng ws cho plan.
     */
    _Alignas(8) unsigned char plan_a_buf[1024];
    _Alignas(8) unsigned char plan_b_buf[1024];
    size_t plan_bytes = mll_matmul_plan_size_internal();
    size_t need_a_plan = 0;
    size_t need_b_plan = 0;
    void *ws_a = need_a > 0u ? ws : NULL;
    size_t bytes_a = need_a;
    void *ws_b = need_b > 0u ? (void *)((unsigned char *)ws) : NULL;
    size_t bytes_b = need_b;

    if (plan_bytes > sizeof plan_a_buf || plan_bytes > sizeof plan_b_buf) {
        return MLL_E_ARG; /* B2: fail an toàn, không build vào buffer quá nhỏ */
    }

    st = mll_matmul_build_plan_internal(grad_a, grad_out, &b_t, plan_a_buf, plan_bytes,
                                        &need_a_plan);
    if (st != MLL_OK) return st;
    st = mll_matmul_build_plan_internal(grad_b, &a_t, grad_out, plan_b_buf, plan_bytes,
                                        &need_b_plan);
    if (st != MLL_OK) return st;
    (void)need_a_plan;
    (void)need_b_plan;
    if (check_only != 0) {
        return MLL_OK;
    }
    st = mll_matmul_exec_planned_internal(plan_a_buf, ws_a, bytes_a);
    if (st != MLL_OK) return st;
    st = mll_matmul_exec_planned_internal(plan_b_buf, ws_b, bytes_b);
    if (st != MLL_OK) return st;
    return MLL_OK;
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_matmul_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                             const mll_tensor *grad_out, const mll_tensor *a,
                                             const mll_tensor *b) {
    return mb_workspace_of(grad_a, grad_b, grad_out, a, b);
}

MLL_API mll_status mll_matmul_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                       const mll_tensor *grad_out, const mll_tensor *a,
                                       const mll_tensor *b, void *ws, size_t ws_bytes) {
    return mb_exec(grad_a, grad_b, grad_out, a, b, ws, ws_bytes, 0);
}

MLL_API mll_status mll_matmul_backward_check(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                             const mll_tensor *grad_out, const mll_tensor *a,
                                             const mll_tensor *b, void *ws, size_t ws_bytes) {
    return mb_exec(grad_a, grad_b, grad_out, a, b, ws, ws_bytes, 1);
}

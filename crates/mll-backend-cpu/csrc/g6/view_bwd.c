/*
 * view_bwd.c: mll_view_backward. Phạm vi và thứ tự kiểm: view_bwd.h.
 *
 * Quy ước ánh xạ:
 * - view_y là descriptor của đầu ra của phép biến đổi view: cùng bộ đệm
 *   với x, shape/stride của view (transpose hoán đổi cả hai cách đã
 *   chứa trong descriptor; view/reshape do mll-core/src/view.rs dựng;
 *   expand có stride 0 ở chiều được nới).
 * - grad_out là tensor vật liệu hoá độc lập cùng shape như view_y và
 *   cùng dtype với x (thường là contiguous, nhưng kernel chỉ dùng
 *   shape/stride của nó để đọc giá trị).
 * - Duyệt mọi vị trí theo thứ tự hàng của shape view_y. Tại mỗi vị trí,
 *   offset_view = sum(idx_d * stride_d của view_y) là offset vật lý của
 *   ô gốc trong x; đọc giá trị grad_out tại sum(idx_d * stride_d của
 *   grad_out) (chỉ số hàng cùng vị trí, không phụ thuộc shape của x) và
 *   cộng dồn vào accumulator[offset_view]. Expand làm nhiều vị trí cùng
 *   offset_view nên cộng dồn tự nhiên.
 * - Vòng ghi duyệt các ô của grad_x theo thứ tự hàng của grad_x; ô có
 *   chỉ số hàng idx ghi acc tại đúng offset vật lý sum(idx_d *
 *   stride_d của x) (khi grad_x cùng shape với x, offset đó được duy
 *   trì bằng odometer thứ hai tiến theo stride của x).
 *
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi
 * được. Không gọi BLAS hay hàm libm nào.
 */
#include "view_bwd.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "view_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "view_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "view_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "view_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "view_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* Span lưu của x: mọi offset_view hợp lệ đều nằm trong [0, span).
 * Tràn int64: trả -1 (hàm thuần trả 0; đường thực thi trả MLL_E_SHAPE
 * ở bước 6 theo header). Kiểm trước mỗi phép nhân/cộng như
 * mll_tensor_byte_range trong mll_common.h. */
static int64_t vb_span(const mll_tensor *x) {
    int64_t span = 1;
    int32_t d;
    for (d = 0; d < x->ndim; ++d) {
        int64_t n1, s;
        if (x->shape[d] <= 1) continue;
        n1 = x->shape[d] - 1;
        s = x->stride[d];
        if (n1 == 0 || s == 0) continue;
        if (s > (INT64_MAX - span) / n1) return -1;
        span += n1 * s;
    }
    return span;
}

static float vb_ld(int32_t dtype, const void *p, int64_t i) {
    if (dtype == MLL_F32) return ((const float *)p)[i];
    if (dtype == MLL_BF16) return mll_bf16_to_f32(((const uint16_t *)p)[i]);
    return mll_f16_to_f32(((const uint16_t *)p)[i]);
}

static void vb_st(int32_t dtype, void *p, int64_t i, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[i] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[i] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[i] = mll_f32_to_f16(v);
    }
}

/* ---- Kiểm (chép khuôn binary_bwd) ---- */

static int vb_supported(int32_t dtype) {
    switch (dtype) {
    case MLL_F64:
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16:
        return 1;
    default:
        return 0;
    }
}

static int64_t vb_checked_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t i;
    if (mll_tensor_is_empty(t)) return 0;
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] == 0) return 0;
        if (n > INT64_MAX / t->shape[i]) return -1;
        n *= t->shape[i];
    }
    return n;
}

/* Tiền kiểm mọi offset_view thuộc [0, span): duyệt vị trí của view_y
 * mà không ghi gì; sai -> MLL_E_SHAPE trước byte ghi đầu tiên. Chặn
 * descriptor view_y giả mạo ghi ra ngoài accumulator đã cấp (F-02). */
static mll_status vb_check_offsets(const mll_tensor *view_y, int64_t span) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t off_vy = 0;
    int64_t flat, ny;
    int32_t d;
    ny = vb_checked_numel(view_y);
    if (ny <= 0) return MLL_OK;
    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < ny; ++flat) {
        if (off_vy < 0 || off_vy >= span) return MLL_E_SHAPE;
        d = view_y->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < view_y->shape[d]) {
                idx[d] += 1;
                off_vy += view_y->stride[d];
                break;
            }
            off_vy -= view_y->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    return MLL_OK;
}

static size_t vb_segment(int64_t numel, size_t elem) {
    size_t align = (size_t)MLL_WS_ALIGN;
    size_t bytes;
    if (numel <= 0) return 0;
    if ((size_t)numel > SIZE_MAX / elem) return 0;
    bytes = (size_t)numel * elem;
    if (bytes > SIZE_MAX - (align - 1u)) return 0;
    return (bytes + (align - 1u)) & ~(align - 1u);
}

static size_t vb_ws_need(int32_t dtype, int64_t nx, int64_t span) {
    size_t elem;
    size_t seg;
    if (nx <= 0) return 0;
    elem = (dtype == MLL_F64) ? sizeof(double) : sizeof(float);
    seg = vb_segment(span, elem);
    if (seg == 0) return 0;
    return seg;
}

static int vb_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static mll_status vb_check_dst_layout(const mll_tensor *t) {
    int64_t st_[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) return MLL_E_INVARIANT;
    for (i = 0; i < MLL_MAX_DIMS; ++i) {
        st_[i] = 0;
        sh[i] = 0;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] > 1) {
            if (t->stride[i] == 0) return MLL_E_LAYOUT;
            st_[n] = t->stride[i];
            sh[n] = t->shape[i];
            ++n;
        }
    }
    for (i = 1; i < n; ++i) {
        int64_t ks = st_[i];
        int64_t kn = sh[i];
        int32_t j = i - 1;
        while (j >= 0 && st_[j] > ks) {
            st_[j + 1] = st_[j];
            sh[j + 1] = sh[j];
            --j;
        }
        st_[j + 1] = ks;
        sh[j + 1] = kn;
    }
    for (i = 0; i < n; ++i) {
        if (st_[i] <= reach) return MLL_E_LAYOUT;
        if (st_[i] > (INT64_MAX - reach) / (sh[i] - 1)) return MLL_E_INVARIANT;
        reach += st_[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

static mll_status vb_check_shape(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                 const mll_tensor *view_y, const mll_tensor *x) {
    int32_t d;
    int64_t nx, ng, ny;

    if (grad_x->ndim != x->ndim) return MLL_E_SHAPE;
    for (d = 0; d < x->ndim; ++d) {
        if (grad_x->shape[d] != x->shape[d]) return MLL_E_SHAPE;
    }
    if (grad_out->ndim != view_y->ndim) return MLL_E_SHAPE;
    for (d = 0; d < view_y->ndim; ++d) {
        if (grad_out->shape[d] != view_y->shape[d]) return MLL_E_SHAPE;
    }
    nx = vb_checked_numel(x);
    ng = vb_checked_numel(grad_out);
    ny = vb_checked_numel(view_y);
    if (nx < 0 || ng < 0 || ny < 0) return MLL_E_SHAPE;
    if (ng != ny) return MLL_E_SHAPE;
    /* view_y mô tả lại cùng bộ đệm với x: khi còn phần tử, numel của
     * view có thể lớn hơn numel(x) (expand) hoặc bằng (view/reshape/
     * transpose). Nhỏ hơn numel(x) không xảy ra với một view đúng
     * nghĩa giữ bộ đệm (mọi ô của view đều là ô của x); kernel tự
     * không suy diễn thêm: chỉ cộng dồn các vị trí của view có mặt. */
    return MLL_OK;
}

static size_t vb_workspace_common(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                  const mll_tensor *view_y, const mll_tensor *x) {
    mll_tensor gx_snap, go_snap, vy_snap, x_snap;
    int64_t nx, ny;

    if (grad_x != NULL) {
        gx_snap = *grad_x;
        grad_x = &gx_snap;
    }
    if (grad_out != NULL) {
        go_snap = *grad_out;
        grad_out = &go_snap;
    }
    if (view_y != NULL) {
        vy_snap = *view_y;
        view_y = &vy_snap;
    }
    if (x != NULL) {
        x_snap = *x;
        x = &x_snap;
    }
    if (mll_tensor_check(grad_x) != MLL_OK) return 0;
    if (mll_tensor_check(grad_out) != MLL_OK) return 0;
    if (mll_tensor_check(view_y) != MLL_OK) return 0;
    if (mll_tensor_check(x) != MLL_OK) return 0;
    if (grad_out->dtype != grad_x->dtype || view_y->dtype != grad_x->dtype ||
        x->dtype != grad_x->dtype) {
        return 0;
    }
    if (!vb_supported(grad_x->dtype)) return 0;
    if (vb_check_shape(grad_x, grad_out, view_y, x) != MLL_OK) return 0;
    nx = vb_checked_numel(x);
    ny = vb_checked_numel(view_y);
    if (nx < 0 || ny < 0 || vb_checked_numel(grad_out) < 0) return 0;
    if (nx > 0 && vb_check_dst_layout(grad_x) != MLL_OK) return 0;
    return vb_ws_need(grad_x->dtype, nx, vb_span(x));
    /* vb_span tràn (-1): vb_ws_need/vb_segment trả 0 cho numel<=0. */
}

static mll_status vb_exec(const mll_tensor *grad_x, const mll_tensor *grad_out,
                          const mll_tensor *view_y, const mll_tensor *x, void *ws,
                          size_t ws_bytes) {
    mll_status st;
    mll_tensor gx_snap, go_snap, vy_snap, x_snap;
    uintptr_t gx_lo = 0, gx_hi = 0, go_lo = 0, go_hi = 0, vy_lo = 0, vy_hi = 0, x_lo = 0,
            x_hi = 0;
    int64_t nx, ng, ny, span;
    size_t elem, seg, need;

    if (grad_x != NULL) {
        gx_snap = *grad_x;
        grad_x = &gx_snap;
    }
    if (grad_out != NULL) {
        go_snap = *grad_out;
        grad_out = &go_snap;
    }
    if (view_y != NULL) {
        vy_snap = *view_y;
        view_y = &vy_snap;
    }
    if (x != NULL) {
        x_snap = *x;
        x = &x_snap;
    }

    /* 1 */
    st = mll_tensor_check(grad_x);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(view_y);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    /* 2 */
    if (grad_out->dtype != grad_x->dtype || view_y->dtype != grad_x->dtype ||
        x->dtype != grad_x->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!vb_supported(grad_x->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    st = vb_check_shape(grad_x, grad_out, view_y, x);
    if (st != MLL_OK) return st;
    nx = vb_checked_numel(x);
    ng = vb_checked_numel(grad_out);
    ny = vb_checked_numel(view_y);
    if (nx < 0 || ng < 0 || ny < 0) return MLL_E_SHAPE;
    span = vb_span(x);
    if (span < 0 && nx > 0) {
        /* Tràn span được báo ở bước 6 (sau ARG bước 5) theo header;
         * giữ cờ bằng span âm và kiểm lại tại bước 6. */
    }
    /* 5 */
    if (nx > 0 && grad_x->data == NULL) return MLL_E_ARG;
    if (ny > 0 && (grad_out->data == NULL || view_y->data == NULL || x->data == NULL)) {
        return MLL_E_ARG;
    }
    /* 6 */
    if (nx > 0 && span < 0) return MLL_E_SHAPE;
    if (nx > 0) {
        st = mll_tensor_byte_range(grad_x, &gx_lo, &gx_hi);
        if (st != MLL_OK) return st;
    }
    if (ny > 0) {
        st = mll_tensor_byte_range(grad_out, &go_lo, &go_hi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(view_y, &vy_lo, &vy_hi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(x, &x_lo, &x_hi);
        if (st != MLL_OK) return st;
    } else {
        if (grad_out->data != NULL) {
            st = mll_tensor_byte_range(grad_out, &go_lo, &go_hi);
            if (st != MLL_OK) return st;
        }
        if (view_y->data != NULL) {
            st = mll_tensor_byte_range(view_y, &vy_lo, &vy_hi);
            if (st != MLL_OK) return st;
        }
        if (x->data != NULL) {
            st = mll_tensor_byte_range(x, &x_lo, &x_hi);
            if (st != MLL_OK) return st;
        }
    }
    /* 7 */
    if (nx > 0 &&
        (mll_ranges_overlap(gx_lo, gx_hi, go_lo, go_hi) ||
         mll_ranges_overlap(gx_lo, gx_hi, vy_lo, vy_hi) ||
         mll_ranges_overlap(gx_lo, gx_hi, x_lo, x_hi))) {
        return MLL_E_ALIAS;
    }
    /* 8 */
    if (nx > 0) {
        st = vb_check_dst_layout(grad_x);
        if (st != MLL_OK) return st;
    }
    if (nx > 0 && vb_misaligned(grad_x)) return MLL_E_LAYOUT;
    if (ny > 0 && (vb_misaligned(grad_out) || vb_misaligned(view_y) || vb_misaligned(x))) {
        return MLL_E_LAYOUT;
    }
    elem = (grad_x->dtype == MLL_F64) ? sizeof(double) : sizeof(float);
    seg = vb_segment(span, elem);
    need = (nx > 0 && seg == 0) ? 0u : seg;
    if (nx > 0) {
        uintptr_t ws_lo = (uintptr_t)ws;
        uintptr_t ws_hi;
        if (need == 0u || ws == NULL || ws_bytes < need ||
            ws_lo % (uintptr_t)MLL_WS_ALIGN != 0u || need > UINTPTR_MAX - ws_lo) {
            return MLL_E_WORKSPACE;
        }
        ws_hi = ws_lo + need;
        if (mll_ranges_overlap(ws_lo, ws_hi, gx_lo, gx_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, go_lo, go_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, vy_lo, vy_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, x_lo, x_hi)) {
            return MLL_E_ALIAS;
        }
    }

    /* Tiền kiểm offset_view thuộc [0, span) trước khi ghi byte nào
     * (F-02): descriptor view_y giả mạo dừng ở đây bằng MLL_E_SHAPE. */
    if (ny > 0) {
        st = vb_check_offsets(view_y, span);
        if (st != MLL_OK) return st;
    }

    /* 9: zero accumulator, cộng dồn theo thứ tự hàng của view, ghi một lần. */
    if (nx == 0) {
        return MLL_OK;
    }
    {
        unsigned char *w = (unsigned char *)ws;
        if (grad_x->dtype == MLL_F64) {
            double *acc = (double *)w;
            const double *go_data = (const double *)grad_out->data;
            int64_t idx[MLL_MAX_DIMS];
            int64_t off_vy = 0, off_go = 0;
            int64_t flat, j;
            int32_t d;
            for (j = 0; j < span; ++j) acc[j] = 0.0;
            if (ny > 0) {
                for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
                for (flat = 0; flat < ny; ++flat) {
                    acc[off_vy] += go_data[off_go];
                    d = view_y->ndim - 1;
                    while (d >= 0) {
                        if (idx[d] + 1 < view_y->shape[d]) {
                            idx[d] += 1;
                            off_vy += view_y->stride[d];
                            off_go += grad_out->stride[d];
                            break;
                        }
                        off_vy -= view_y->stride[d] * idx[d];
                        off_go -= grad_out->stride[d] * idx[d];
                        idx[d] = 0;
                        --d;
                    }
                    if (d < 0) break;
                }
            }
            if (grad_x->ndim == 0) {
                ((double *)grad_x->data)[0] = acc[0];
            } else {
                int64_t idx2[MLL_MAX_DIMS];
                int64_t oo = 0, oa = 0;
                int32_t nd = grad_x->ndim;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idx2[dd] = 0;
                for (;;) {
                    ((double *)grad_x->data)[oo] = acc[oa];
                    dd = nd - 1;
                    while (dd >= 0) {
                        if (idx2[dd] + 1 < grad_x->shape[dd]) {
                            idx2[dd] += 1;
                            oo += grad_x->stride[dd];
                            oa += x->stride[dd];
                            break;
                        }
                        oo -= grad_x->stride[dd] * idx2[dd];
                        oa -= x->stride[dd] * idx2[dd];
                        idx2[dd] = 0;
                        --dd;
                    }
                    if (dd < 0) break;
                }
            }
            return MLL_OK;
        }
        {
            float *acc = (float *)w;
            int64_t idx[MLL_MAX_DIMS];
            int64_t off_vy = 0, off_go = 0;
            int64_t flat, j;
            int32_t d;
            for (j = 0; j < span; ++j) acc[j] = 0.0f;
            if (ny > 0) {
                for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
                for (flat = 0; flat < ny; ++flat) {
                    acc[off_vy] += vb_ld(grad_x->dtype, grad_out->data, off_go);
                    d = view_y->ndim - 1;
                    while (d >= 0) {
                        if (idx[d] + 1 < view_y->shape[d]) {
                            idx[d] += 1;
                            off_vy += view_y->stride[d];
                            off_go += grad_out->stride[d];
                            break;
                        }
                        off_vy -= view_y->stride[d] * idx[d];
                        off_go -= grad_out->stride[d] * idx[d];
                        idx[d] = 0;
                        --d;
                    }
                    if (d < 0) break;
                }
            }
            if (grad_x->ndim == 0) {
                vb_st(grad_x->dtype, grad_x->data, 0, acc[0]);
            } else {
                int64_t idx2[MLL_MAX_DIMS];
                int64_t oo = 0, oa = 0;
                int32_t nd = grad_x->ndim;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idx2[dd] = 0;
                for (;;) {
                    vb_st(grad_x->dtype, grad_x->data, oo, acc[oa]);
                    dd = nd - 1;
                    while (dd >= 0) {
                        if (idx2[dd] + 1 < grad_x->shape[dd]) {
                            idx2[dd] += 1;
                            oo += grad_x->stride[dd];
                            oa += x->stride[dd];
                            break;
                        }
                        oo -= grad_x->stride[dd] * idx2[dd];
                        oa -= x->stride[dd] * idx2[dd];
                        idx2[dd] = 0;
                        --dd;
                    }
                    if (dd < 0) break;
                }
            }
            return MLL_OK;
        }
    }
}

MLL_API size_t mll_view_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                           const mll_tensor *view_y, const mll_tensor *x) {
    return vb_workspace_common(grad_x, grad_out, view_y, x);
}

MLL_API mll_status mll_view_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                     const mll_tensor *view_y, const mll_tensor *x, void *ws,
                                     size_t ws_bytes) {
    return vb_exec(grad_x, grad_out, view_y, x, ws, ws_bytes);
}

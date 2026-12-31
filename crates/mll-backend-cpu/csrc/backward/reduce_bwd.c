/*
 * reduce_bwd.c: mll_sum_backward, mll_mean_backward, mll_max_backward.
 * Phạm vi, công thức, thứ tự kiểm và mã lỗi: reduce_bwd.h. Odometer và
 * helper kiểm chép từ ref/reduce.c.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được.
 * Không gọi BLAS hay hàm libm nào (phép chia cho numel/count là phép của C).
 */
#include "reduce_bwd.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "reduce_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "reduce_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "reduce_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "reduce_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "reduce_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

enum { RB_SUM = 0, RB_MEAN = 1, RB_MAX = 2 };

static float rb_ld(int32_t dtype, const void *p, int64_t i) {
    if (dtype == MLL_F32) return ((const float *)p)[i];
    if (dtype == MLL_BF16) return mll_bf16_to_f32(((const uint16_t *)p)[i]);
    return mll_f16_to_f32(((const uint16_t *)p)[i]);
}

static void rb_st(int32_t dtype, void *p, int64_t i, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[i] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[i] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[i] = mll_f32_to_f16(v);
    }
}

static int64_t rb_load_i64(const void *p, int64_t i) {
    uint64_t u = ((const uint64_t *)p)[i];
    if (u <= (uint64_t)INT64_MAX) {
        return (int64_t)u;
    }
    return -1 - (int64_t)(UINT64_MAX - u);
}

static void rb_store_i64(void *p, int64_t i, int64_t v) {
    ((uint64_t *)p)[i] = (uint64_t)v;
}

/* Tiến odometer dùng chung của x/grad_x (cùng shape, stride riêng). */
static int rb_advance(int32_t nd, const int64_t *shape, int64_t *idx, int64_t *off_x,
                      int64_t *off_g, const mll_tensor *x, const mll_tensor *gx) {
    int32_t d = nd - 1;
    while (d >= 0) {
        if (idx[d] + 1 < shape[d]) {
            idx[d] += 1;
            *off_x += x->stride[d];
            *off_g += gx->stride[d];
            return 1;
        }
        *off_x -= x->stride[d] * idx[d];
        *off_g -= gx->stride[d] * idx[d];
        idx[d] = 0;
        --d;
    }
    return 0;
}

/* sum/mean/max trên f64. Trả 0 sau khi ghi xong (không còn đường lỗi). */
static void rb_run_f64(int32_t op, const mll_tensor *gx_t, const mll_tensor *x_t,
                       const double *x, double *gx, double go_scalar, int64_t numel) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t off_x = 0, off_g = 0;
    int64_t flat;
    int32_t d;

    if (op == RB_SUM) {
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        for (flat = 0; flat < numel; ++flat) {
            gx[off_g] = go_scalar;
            if (!rb_advance(x_t->ndim, x_t->shape, idx, &off_x, &off_g, x_t, gx_t)) break;
        }
        return;
    }
    if (op == RB_MEAN) {
        double v = go_scalar / (double)numel;
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        for (flat = 0; flat < numel; ++flat) {
            gx[off_g] = v;
            if (!rb_advance(x_t->ndim, x_t->shape, idx, &off_x, &off_g, x_t, gx_t)) break;
        }
        return;
    }
    /* RB_MAX: lượt 1 tìm m, lượt 2 đếm |W|, lượt 3 ghi. m là NaN thì W là các
     * phần tử NaN (như header). */
    {
        double m = 0.0;
        int64_t count = 0;
        int has_nan = 0;

        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        for (flat = 0; flat < numel; ++flat) {
            double val = x[off_x];
            if (flat == 0) {
                m = val;
            } else if (val != val) {
                m = val;
                break;
            } else if (val > m) {
                m = val;
            }
            if (!rb_advance(x_t->ndim, x_t->shape, idx, &off_x, &off_g, x_t, gx_t)) break;
        }
        has_nan = (m != m);
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        off_x = 0;
        off_g = 0;
        for (flat = 0; flat < numel; ++flat) {
            double val = x[off_x];
            /* m NaN: W là các phần tử NaN. Không thì val >= m theo thứ tự thường
             * (m hữu hạn hoặc ±inf đều so được); -0/+0 bằng nhau đều vào W. */
            if (has_nan ? (val != val) : !(val < m)) {
                count += 1;
            }
            if (!rb_advance(x_t->ndim, x_t->shape, idx, &off_x, &off_g, x_t, gx_t)) break;
        }
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        off_x = 0;
        off_g = 0;
        for (flat = 0; flat < numel; ++flat) {
            double val = x[off_x];
            double out;
            if (has_nan ? (val != val) : !(val < m)) {
                out = go_scalar / (double)count;
            } else {
                out = go_scalar * 0.0;
            }
            gx[off_g] = out;
            if (!rb_advance(x_t->ndim, x_t->shape, idx, &off_x, &off_g, x_t, gx_t)) break;
        }
    }
}

static void rb_run_f32kind(int32_t dtype, int32_t op, const mll_tensor *gx_t,
                           const mll_tensor *x_t, const void *x, void *gx, float go_scalar,
                           int64_t numel) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t off_x = 0, off_g = 0;
    int64_t flat;
    int32_t d;

    if (op == RB_SUM) {
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        for (flat = 0; flat < numel; ++flat) {
            rb_st(dtype, gx, off_g, go_scalar);
            if (!rb_advance(x_t->ndim, x_t->shape, idx, &off_x, &off_g, x_t, gx_t)) break;
        }
        return;
    }
    if (op == RB_MEAN) {
        float v = go_scalar / (float)numel;
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        for (flat = 0; flat < numel; ++flat) {
            rb_st(dtype, gx, off_g, v);
            if (!rb_advance(x_t->ndim, x_t->shape, idx, &off_x, &off_g, x_t, gx_t)) break;
        }
        return;
    }
    {
        float m = 0.0f;
        int64_t count = 0;
        int has_nan = 0;

        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        for (flat = 0; flat < numel; ++flat) {
            float val = rb_ld(dtype, x, off_x);
            if (flat == 0) {
                m = val;
            } else if (val != val) {
                m = val;
                break;
            } else if (val > m) {
                m = val;
            }
            if (!rb_advance(x_t->ndim, x_t->shape, idx, &off_x, &off_g, x_t, gx_t)) break;
        }
        has_nan = (m != m);
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        off_x = 0;
        off_g = 0;
        for (flat = 0; flat < numel; ++flat) {
            float val = rb_ld(dtype, x, off_x);
            if (has_nan ? (val != val) : !(val < m)) {
                count += 1;
            }
            if (!rb_advance(x_t->ndim, x_t->shape, idx, &off_x, &off_g, x_t, gx_t)) break;
        }
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        off_x = 0;
        off_g = 0;
        for (flat = 0; flat < numel; ++flat) {
            float val = rb_ld(dtype, x, off_x);
            float out;
            if (has_nan ? (val != val) : !(val < m)) {
                out = go_scalar / (float)count;
            } else {
                out = go_scalar * 0.0f;
            }
            rb_st(dtype, gx, off_g, out);
            if (!rb_advance(x_t->ndim, x_t->shape, idx, &off_x, &off_g, x_t, gx_t)) break;
        }
    }
}

static void rb_run_i64_sum(const mll_tensor *gx_t, const mll_tensor *x_t, const void *x,
                           void *gx, int64_t go_scalar, int64_t numel) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t off_x = 0, off_g = 0;
    int64_t flat;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < numel; ++flat) {
        rb_store_i64(gx, off_g, go_scalar);
        (void)x;
        if (!rb_advance(x_t->ndim, x_t->shape, idx, &off_x, &off_g, x_t, gx_t)) break;
    }
}

/* ---- Kiểm/result (chép khuôn reduce.c) ---- */

static int rb_supported(int32_t op, int32_t dtype) {
    switch (dtype) {
    case MLL_F64:
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16:
        return 1;
    case MLL_I64:
        return op == RB_SUM;
    default:
        return 0;
    }
}

static int64_t rb_checked_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t i;
    if (mll_tensor_is_empty(t)) return 0;
    for (i = 0; i < t->ndim; ++i) {
        if (n > INT64_MAX / t->shape[i]) return -1;
        n *= t->shape[i];
    }
    return n;
}

static int rb_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static mll_status rb_check_dst_layout(const mll_tensor *t) {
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

static mll_status rb_exec(int32_t op, const mll_tensor *grad_x, const mll_tensor *grad_out,
                          const mll_tensor *x) {
    mll_status st;
    mll_tensor gx_snap, go_snap, x_snap;
    uintptr_t gx_lo = 0, gx_hi = 0, go_lo = 0, go_hi = 0, x_lo = 0, x_hi = 0;
    int64_t numel;
    int32_t d;

    if (grad_x != NULL) {
        gx_snap = *grad_x;
        grad_x = &gx_snap;
    }
    if (grad_out != NULL) {
        go_snap = *grad_out;
        grad_out = &go_snap;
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
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    /* 2 */
    if (grad_out->dtype != grad_x->dtype || x->dtype != grad_x->dtype) return MLL_E_DTYPE;
    /* 3 */
    if (!rb_supported(op, x->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    if (grad_out->ndim != 0 || grad_x->ndim != x->ndim) return MLL_E_SHAPE;
    for (d = 0; d < x->ndim; ++d) {
        if (grad_x->shape[d] != x->shape[d]) return MLL_E_SHAPE;
    }
    numel = rb_checked_numel(x);
    if (numel < 0 || rb_checked_numel(grad_x) < 0) return MLL_E_SHAPE;
    /* 5 */
    if (grad_out->data == NULL) return MLL_E_ARG;
    if (numel > 0 && (grad_x->data == NULL || x->data == NULL)) return MLL_E_ARG;
    /* 6 */
    st = mll_tensor_byte_range(grad_out, &go_lo, &go_hi);
    if (st != MLL_OK) return st;
    if (numel > 0) {
        st = mll_tensor_byte_range(grad_x, &gx_lo, &gx_hi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(x, &x_lo, &x_hi);
        if (st != MLL_OK) return st;
    }
    /* 7 */
    if (numel > 0 &&
        (mll_ranges_overlap(gx_lo, gx_hi, go_lo, go_hi) ||
         mll_ranges_overlap(gx_lo, gx_hi, x_lo, x_hi))) {
        return MLL_E_ALIAS;
    }
    /* 8 */
    if (numel > 0) {
        st = rb_check_dst_layout(grad_x);
        if (st != MLL_OK) return st;
        if (rb_misaligned(grad_x) || rb_misaligned(x)) return MLL_E_LAYOUT;
    }
    if (rb_misaligned(grad_out)) return MLL_E_LAYOUT;

    /* 9: ghi. */
    if (numel == 0) {
        return MLL_OK;
    }
    if (x->dtype == MLL_F64) {
        double go_scalar = ((const double *)grad_out->data)[0];
        rb_run_f64(op, grad_x, x, (const double *)x->data, (double *)grad_x->data, go_scalar,
                   numel);
    } else if (x->dtype == MLL_I64) {
        int64_t go_scalar = rb_load_i64(grad_out->data, 0);
        rb_run_i64_sum(grad_x, x, x->data, grad_x->data, go_scalar, numel);
    } else {
        float go_scalar = rb_ld(x->dtype, grad_out->data, 0);
        rb_run_f32kind(x->dtype, op, grad_x, x, x->data, grad_x->data, go_scalar, numel);
    }
    return MLL_OK;
}

MLL_API size_t mll_sum_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                          const mll_tensor *x) {
    (void)grad_x;
    (void)grad_out;
    (void)x;
    return 0;
}
MLL_API size_t mll_mean_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                           const mll_tensor *x) {
    (void)grad_x;
    (void)grad_out;
    (void)x;
    return 0;
}
MLL_API size_t mll_max_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                          const mll_tensor *x) {
    (void)grad_x;
    (void)grad_out;
    (void)x;
    return 0;
}

MLL_API mll_status mll_sum_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                    const mll_tensor *x, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return rb_exec(RB_SUM, grad_x, grad_out, x);
}
MLL_API mll_status mll_mean_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                     const mll_tensor *x, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return rb_exec(RB_MEAN, grad_x, grad_out, x);
}
MLL_API mll_status mll_max_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                    const mll_tensor *x, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return rb_exec(RB_MAX, grad_x, grad_out, x);
}

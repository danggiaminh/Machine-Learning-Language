/*
 * gelu_bwd.c: mll_gelu_backward. Phạm vi, công thức, thứ tự kiểm và mã lỗi:
 * gelu_bwd.h. Khuôn iterator/layout chép từ backward/silu_bwd.c.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 * Chỉ gọi libm: exp/expf, erf/erff.
 */
#include "gelu_bwd.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "gelu_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "gelu_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "gelu_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "gelu_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "gelu_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

typedef struct gb2_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t sg[MLL_MAX_DIMS];
} gb2_iter;

static float gb2_ld(int32_t dtype, const void *p, int64_t i) {
    if (dtype == MLL_F32) return ((const float *)p)[i];
    if (dtype == MLL_BF16) return mll_bf16_to_f32(((const uint16_t *)p)[i]);
    return mll_f16_to_f32(((const uint16_t *)p)[i]);
}

static void gb2_st(int32_t dtype, void *p, int64_t i, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[i] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[i] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[i] = mll_f32_to_f16(v);
    }
}

static void gb2_run_f64(const gb2_iter *it, void *od, const void *gd, const void *xd) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0, og = 0, ox = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (;;) {
        double xv = ((const double *)xd)[ox];
        const double kk = 0.70710678118654752440;
        const double coef = 0.39894228040143267794;
        double a = xv * kk;
        double e = erf(a);
        double aa = a * a;
        double ex = exp(-aa);
        double term = xv * coef;
        double term2 = term * ex;
        double deriv = 0.5 * (1.0 + e) + term2;
        double gov = ((const double *)gd)[og];
        double dx = gov * deriv;
        ((double *)od)[oo] = dx;
        d = it->nd - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                og += it->sg[d];
                ox += it->sx[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            og -= it->sg[d] * idx[d];
            ox -= it->sx[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    (void)idx;
}

static void gb2_run_f32(int32_t dtype, const gb2_iter *it, void *od, const void *gd,
                        const void *xd) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0, og = 0, ox = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (;;) {
        float xv = gb2_ld(dtype, xd, ox);
        const float kk = 0.70710678118654752440f;
        const float coef = 0.39894228040143267794f;
        float a = xv * kk;
        float e = erff(a);
        float aa = a * a;
        float ex = expf(-aa);
        float term = xv * coef;
        float term2 = term * ex;
        float deriv = 0.5f * (1.0f + e) + term2;
        float gov = gb2_ld(dtype, gd, og);
        float dx = gov * deriv;
        gb2_st(dtype, od, oo, dx);
        d = it->nd - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                og += it->sg[d];
                ox += it->sx[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            og -= it->sg[d] * idx[d];
            ox -= it->sx[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
}

/* ---- Đường nhanh f32 ----
 * Dùng khi x, grad_out, grad_x liền khối theo hàng: cùng chuỗi phép của
 * gb2_run_f32 trên mảng phẳng. Không -ffast-math, không FMA nên chỉ mẫu bit của
 * NaN có thể khác giữa hai bản biên dịch; hễ có đầu ra NaN thì đường nhanh bỏ và
 * gb2_run_f32 ghi đè toàn bộ grad_x. */

/* numel(t) nếu t liền khối theo hàng, -1 nếu không (kể cả khi có chiều 0). Chiều
 * kích thước 1 không xét stride vì chỉ số của nó luôn 0. */
static int64_t gb2_flat_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t d;
    for (d = t->ndim - 1; d >= 0; --d) {
        int64_t len = t->shape[d];
        if (len == 1) continue;
        if (len < 1 || t->stride[d] != n || n > INT64_MAX / len) return -1;
        n *= len;
    }
    return n;
}

/* Trả 1 nếu không có NaN. restrict đúng vì bước 8 đã chặn grad_x giao input. */
static int gb2_flat_loop_f32(float *restrict od, const float *restrict gd,
                             const float *restrict xd, int64_t n) {
    int64_t i;
    int32_t bad = 0;

    for (i = 0; i < n; ++i) {
        float xv = xd[i];
        const float kk = 0.70710678118654752440f;
        const float coef = 0.39894228040143267794f;
        float a = xv * kk;
        float e = erff(a);
        float aa = a * a;
        float ex = expf(-aa);
        float term = xv * coef;
        float term2 = term * ex;
        float deriv = 0.5f * (1.0f + e) + term2;
        float gov = gd[i];
        float dx = gov * deriv;
        od[i] = dx;
        bad |= (int32_t)(dx != dx);
    }
    return bad == 0;
}

/* Trả 1 khi đã ghi đủ grad_x mà không gặp NaN. Chỉ gọi khi mọi kiểm đã qua, dtype
 * f32 và numel > 0; ba tensor cùng shape (bước 4). */
static int gb2_try_flat_f32(const mll_tensor *grad_x, const mll_tensor *grad_out,
                            const mll_tensor *x) {
    int64_t n = gb2_flat_numel(x);
    if (n < 0 || gb2_flat_numel(grad_x) != n || gb2_flat_numel(grad_out) != n) return 0;
    return gb2_flat_loop_f32((float *)grad_x->data, (const float *)grad_out->data,
                             (const float *)x->data, n);
}

/* ---- Kiểm (chép khuôn act.c) ---- */

static int gb2_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

static mll_status gb2_check_dst_layout(const mll_tensor *t) {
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

static int gb2_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static int gb2_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) return 0;
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

static mll_status gb2_plan(gb2_iter *it, const mll_tensor *grad_x, const mll_tensor *grad_out,
                           const mll_tensor *x) {
    int32_t nd = x->ndim;
    int32_t n = 0;
    int32_t d, w, r;

    it->nd = 0;
    if (nd < 0 || nd > MLL_MAX_DIMS || grad_x->ndim != nd || grad_out->ndim != nd) {
        return MLL_E_INVARIANT;
    }
    if (!gb2_supported(grad_x->dtype) || grad_out->dtype != grad_x->dtype ||
        x->dtype != grad_x->dtype) {
        return MLL_E_INVARIANT;
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
        it->sg[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        int64_t len = x->shape[d];
        if (len == 1) continue;
        if (grad_x->shape[d] != len || grad_out->shape[d] != len) return MLL_E_INVARIANT;
        it->shape[n] = len;
        it->so[n] = grad_x->stride[d];
        it->sx[n] = x->stride[d];
        it->sg[n] = grad_out->stride[d];
        ++n;
    }
    if (n > 0) {
        w = 0;
        for (r = 1; r < n; ++r) {
            int64_t len = it->shape[r];
            if (gb2_eq_mul(it->so[w], it->so[r], len) && gb2_eq_mul(it->sx[w], it->sx[r], len) &&
                gb2_eq_mul(it->sg[w], it->sg[r], len) && it->shape[w] <= INT64_MAX / len) {
                it->shape[w] *= len;
            } else {
                ++w;
                it->shape[w] = len;
            }
            it->so[w] = it->so[r];
            it->sx[w] = it->sx[r];
            it->sg[w] = it->sg[r];
        }
        n = w + 1;
    }
    it->nd = n;
    return MLL_OK;
}

static mll_status gb2_exec(const mll_tensor *grad_x, const mll_tensor *grad_out,
                           const mll_tensor *x) {
    mll_status st;
    mll_tensor gx_snap, go_snap, x_snap;
    uintptr_t gxlo = 0, gxhi = 0, golo = 0, gohi = 0, xlo = 0, xhi = 0;
    gb2_iter it;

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
    if (!gb2_supported(grad_x->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    if (grad_x->ndim != x->ndim || grad_out->ndim != x->ndim) return MLL_E_SHAPE;
    {
        int32_t d;
        for (d = 0; d < x->ndim; ++d) {
            if (grad_x->shape[d] != x->shape[d] || grad_out->shape[d] != x->shape[d]) {
                return MLL_E_SHAPE;
            }
        }
    }
    /* 5 */
    if (mll_tensor_is_empty(grad_x)) return MLL_OK;
    /* 6 */
    if (grad_x->data == NULL || grad_out->data == NULL || x->data == NULL) return MLL_E_ARG;
    /* 7 */
    st = mll_tensor_byte_range(grad_x, &gxlo, &gxhi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(grad_out, &golo, &gohi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) return st;
    /* 8 */
    if (mll_ranges_overlap(gxlo, gxhi, golo, gohi) || mll_ranges_overlap(gxlo, gxhi, xlo, xhi)) {
        return MLL_E_ALIAS;
    }
    /* 9 */
    st = gb2_check_dst_layout(grad_x);
    if (st != MLL_OK) return st;
    /* 10 */
    if (gb2_misaligned(grad_x) || gb2_misaligned(grad_out) || gb2_misaligned(x)) {
        return MLL_E_LAYOUT;
    }
    /* 11 */
    st = gb2_plan(&it, grad_x, grad_out, x);
    if (st != MLL_OK) return st;
    /* 12 */
    if (grad_x->dtype == MLL_F64) {
        gb2_run_f64(&it, grad_x->data, grad_out->data, x->data);
    } else if (grad_x->dtype != MLL_F32 || !gb2_try_flat_f32(grad_x, grad_out, x)) {
        gb2_run_f32(grad_x->dtype, &it, grad_x->data, grad_out->data, x->data);
    }
    return MLL_OK;
}

MLL_API size_t mll_gelu_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                           const mll_tensor *x) {
    (void)grad_x;
    (void)grad_out;
    (void)x;
    return 0;
}

MLL_API mll_status mll_gelu_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                     const mll_tensor *x, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return gb2_exec(grad_x, grad_out, x);
}

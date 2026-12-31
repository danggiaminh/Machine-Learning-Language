/*
 * silu_bwd.c: mll_silu_backward, mll_relu_backward. Phạm vi, công thức, thứ tự kiểm và mã lỗi:
 * silu_bwd.h. Khuôn iterator/layout chép từ ref/act.c.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 * Chỉ gọi libm: exp/expf.
 */
#include "common/mll_expf.h"
#include "silu_bwd.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "silu_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "silu_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "silu_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "silu_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "silu_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

enum { SB2_SILU = 0, SB2_RELU = 1 };

typedef struct sb2_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t sg[MLL_MAX_DIMS];
} sb2_iter;

static float sb2_ld(int32_t dtype, const void *p, int64_t i) {
    if (dtype == MLL_F32) return ((const float *)p)[i];
    if (dtype == MLL_BF16) return mll_bf16_to_f32(((const uint16_t *)p)[i]);
    return mll_f16_to_f32(((const uint16_t *)p)[i]);
}

static void sb2_st(int32_t dtype, void *p, int64_t i, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[i] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[i] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[i] = mll_f32_to_f16(v);
    }
}

/* Đóng góp của một phần tử ở f64 (silu_bwd.h). */
static inline __attribute__((always_inline)) double sb2_grad_f64(int32_t op, double gov, double xv) {
    if (op == SB2_RELU) {
        return (xv <= 0.0) ? 0.0 : gov;
    } else {
        double t = exp(-xv);
        double denom = 1.0 + t;
        double sigma = 1.0 / denom;
        double one_minus = 1.0 - sigma;
        double prod = xv * one_minus;
        double inner = 1.0 + prod;
        double deriv = sigma * inner;
        double dx = gov * deriv;
        return dx;
    }
}

/* Đóng góp của một phần tử ở f32 (silu_bwd.h). */
static inline __attribute__((always_inline)) float sb2_grad_f32(int32_t op, float gov, float xv) {
    if (op == SB2_RELU) {
        return (xv <= 0.0f) ? 0.0f : gov;
    } else {
        float t = expf(-xv);
        float denom = 1.0f + t;
        float sigma = 1.0f / denom;
        float one_minus = 1.0f - sigma;
        float prod = xv * one_minus;
        float inner = 1.0f + prod;
        float deriv = sigma * inner;
        float dx = gov * deriv;
        return dx;
    }
}

static void sb2_run_f64(int32_t op, const sb2_iter *it, void *od, const void *gd,
                        const void *xd) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0, og = 0, ox = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (;;) {
        double xv = ((const double *)xd)[ox];
        double gov = ((const double *)gd)[og];
        ((double *)od)[oo] = sb2_grad_f64(op, gov, xv);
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

static void sb2_run_f32(int32_t op, int32_t dtype, const sb2_iter *it, void *od,
                        const void *gd, const void *xd) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0, og = 0, ox = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (;;) {
        float xv = sb2_ld(dtype, xd, ox);
        float gov = sb2_ld(dtype, gd, og);
        sb2_st(dtype, od, oo, sb2_grad_f32(op, gov, xv));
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
 * sb2_run_f32 trên mảng phẳng. Không -ffast-math, không FMA nên chỉ mẫu bit của
 * NaN có thể khác giữa hai bản biên dịch; hễ có đầu ra NaN thì đường nhanh bỏ và
 * sb2_run_f32 ghi đè toàn bộ grad_x. */

/* numel(t) nếu t liền khối theo hàng, -1 nếu không (kể cả khi có chiều 0). Chiều
 * kích thước 1 không xét stride vì chỉ số của nó luôn 0. */
static int64_t sb2_flat_numel(const mll_tensor *t) {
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

/* Trả 1 nếu không có NaN. restrict đúng vì bước 8 đã chặn grad_x giao input. Gọi với
 * op hằng để vòng lặp không rẽ nhánh. */
static inline __attribute__((always_inline)) int sb2_flat_loop_f32(int32_t op,
                                                                   float *restrict od,
                                                                   const float *restrict gd,
                                                                   const float *restrict xd,
                                                                   int64_t n) {
    int64_t i = 0;
    int32_t bad = 0;

#if defined(__SSE2__)
    if (op == SB2_SILU) {
        /* sb2_grad_f32 cho bốn phần tử một lượt, cùng phép và cùng thứ tự. */
        const __m128 one = _mm_set1_ps(1.0f);
        const __m128 sign = _mm_set1_ps(-0.0f);
        __m128 nans = _mm_setzero_ps();
        for (; i + 4 <= n; i += 4) {
            const __m128 xv = _mm_loadu_ps(xd + i);
            const __m128 t = mll_expf4(_mm_xor_ps(xv, sign));
            const __m128 sigma = _mm_div_ps(one, _mm_add_ps(one, t));
            const __m128 inner = _mm_add_ps(one, _mm_mul_ps(xv, _mm_sub_ps(one, sigma)));
            const __m128 dx = _mm_mul_ps(_mm_loadu_ps(gd + i), _mm_mul_ps(sigma, inner));
            _mm_storeu_ps(od + i, dx);
            nans = _mm_or_ps(nans, _mm_cmpunord_ps(dx, dx));
        }
        bad = _mm_movemask_ps(nans) != 0;
    }
#endif
    for (; i < n; ++i) {
        float dx = sb2_grad_f32(op, gd[i], xd[i]);
        od[i] = dx;
        bad |= (int32_t)(dx != dx);
    }
    return bad == 0;
}

/* Trả 1 khi đã ghi đủ grad_x mà không gặp NaN. Chỉ gọi khi mọi kiểm đã qua, dtype
 * f32 và numel > 0; ba tensor cùng shape (bước 4). */
static int sb2_try_flat_f32(int32_t op, const mll_tensor *grad_x, const mll_tensor *grad_out,
                            const mll_tensor *x) {
    float *od = (float *)grad_x->data;
    const float *gd = (const float *)grad_out->data;
    const float *xd = (const float *)x->data;
    int64_t n = sb2_flat_numel(x);
    if (n < 0 || sb2_flat_numel(grad_x) != n || sb2_flat_numel(grad_out) != n) return 0;
    if (op == SB2_RELU) return sb2_flat_loop_f32(SB2_RELU, od, gd, xd, n);
    return sb2_flat_loop_f32(SB2_SILU, od, gd, xd, n);
}

/* ---- Kiểm (chép khuôn act.c) ---- */

static int sb2_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

static mll_status sb2_check_dst_layout(const mll_tensor *t) {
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

static int sb2_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static int sb2_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) return 0;
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

static mll_status sb2_plan(sb2_iter *it, const mll_tensor *grad_x, const mll_tensor *grad_out,
                           const mll_tensor *x) {
    int32_t nd = x->ndim;
    int32_t n = 0;
    int32_t d, w, r;

    it->nd = 0;
    if (nd < 0 || nd > MLL_MAX_DIMS || grad_x->ndim != nd || grad_out->ndim != nd) {
        return MLL_E_INVARIANT;
    }
    if (!sb2_supported(grad_x->dtype) || grad_out->dtype != grad_x->dtype ||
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
            if (sb2_eq_mul(it->so[w], it->so[r], len) && sb2_eq_mul(it->sx[w], it->sx[r], len) &&
                sb2_eq_mul(it->sg[w], it->sg[r], len) && it->shape[w] <= INT64_MAX / len) {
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

static mll_status sb2_exec(int32_t op, const mll_tensor *grad_x, const mll_tensor *grad_out,
                           const mll_tensor *x) {
    mll_status st;
    mll_tensor gx_snap, go_snap, x_snap;
    uintptr_t gxlo = 0, gxhi = 0, golo = 0, gohi = 0, xlo = 0, xhi = 0;
    sb2_iter it;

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
    if (!sb2_supported(grad_x->dtype)) return MLL_E_UNSUPPORTED;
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
    st = sb2_check_dst_layout(grad_x);
    if (st != MLL_OK) return st;
    /* 10 */
    if (sb2_misaligned(grad_x) || sb2_misaligned(grad_out) || sb2_misaligned(x)) {
        return MLL_E_LAYOUT;
    }
    /* 11 */
    st = sb2_plan(&it, grad_x, grad_out, x);
    if (st != MLL_OK) return st;
    /* 12 */
    if (grad_x->dtype == MLL_F64) {
        sb2_run_f64(op, &it, grad_x->data, grad_out->data, x->data);
    } else if (grad_x->dtype != MLL_F32 || !sb2_try_flat_f32(op, grad_x, grad_out, x)) {
        sb2_run_f32(op, grad_x->dtype, &it, grad_x->data, grad_out->data, x->data);
    }
    return MLL_OK;
}

MLL_API size_t mll_silu_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                           const mll_tensor *x) {
    (void)grad_x;
    (void)grad_out;
    (void)x;
    return 0;
}

MLL_API mll_status mll_silu_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                     const mll_tensor *x, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return sb2_exec(SB2_SILU, grad_x, grad_out, x);
}

MLL_API size_t mll_relu_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                           const mll_tensor *x) {
    (void)grad_x;
    (void)grad_out;
    (void)x;
    return 0;
}

MLL_API mll_status mll_relu_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                     const mll_tensor *x, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return sb2_exec(SB2_RELU, grad_x, grad_out, x);
}

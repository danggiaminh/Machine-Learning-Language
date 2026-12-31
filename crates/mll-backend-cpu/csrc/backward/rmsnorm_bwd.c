/*
 * rmsnorm_bwd.c: mll_rmsnorm_backward. Phạm vi, công thức, thứ tự kiểm và mã
 * lỗi: rmsnorm_bwd.h. Khuôn hàng/layout chép từ ref/norm.c; kiểm ws chép từ
 * khuôn matmul (bước 10). Tổng Σx² và c của hàng f32-kind theo acc8,
 * xem rmsnorm_bwd.h.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được.
 * Chỉ gọi libm: sqrtf (f32, bf16, f16), sqrt (f64).
 */
#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include "rmsnorm_bwd.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "rmsnorm_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "rmsnorm_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "rmsnorm_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "rmsnorm_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "rmsnorm_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* Kế hoạch duyệt theo hàng, như norm.c (grad_out cùng shape x nên dùng chung
 * offset kiểu stride của x cho cả x và grad_out chỉ khi stride bằng nhau;
 * vì vậy iterator mang riêng so (grad_x), sx (x), sg (grad_out)). */
typedef struct rb_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t sg[MLL_MAX_DIMS];
    int64_t n;
    int64_t iso;
    int64_t isx;
    int64_t isg;
    int64_t isw;
} rb_iter;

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

/* ---- Kiểm dùng chung (chép khuôn norm.c) ---- */

static int rb_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

static int rb_bad_eps(int32_t dtype, double eps) {
    if (eps != eps || eps < 0.0 || eps == INFINITY) return 1;
    if (dtype != MLL_F64 && eps > (double)FLT_MAX) return 1;
    return 0;
}

static int rb_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static mll_status rb_check_dst_layout(const mll_tensor *t) {
    int64_t st[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) return MLL_E_INVARIANT;
    for (i = 0; i < MLL_MAX_DIMS; ++i) {
        st[i] = 0;
        sh[i] = 0;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] > 1) {
            if (t->stride[i] == 0) return MLL_E_LAYOUT;
            st[n] = t->stride[i];
            sh[n] = t->shape[i];
            ++n;
        }
    }
    for (i = 1; i < n; ++i) {
        int64_t ks = st[i];
        int64_t kn = sh[i];
        int32_t j = i - 1;
        while (j >= 0 && st[j] > ks) {
            st[j + 1] = st[j];
            sh[j + 1] = sh[j];
            --j;
        }
        st[j + 1] = ks;
        sh[j + 1] = kn;
    }
    for (i = 0; i < n; ++i) {
        if (st[i] <= reach) return MLL_E_LAYOUT;
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) return MLL_E_INVARIANT;
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

static int rb_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) return 0;
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/* Kế hoạch theo HÀNG như norm.c, mở rộng stride của grad_out. */
static mll_status rb_plan(rb_iter *it, const mll_tensor *grad_x, const mll_tensor *grad_out,
                          const mll_tensor *x, const mll_tensor *weight) {
    int32_t nd = x->ndim;
    int32_t n = 0;
    int32_t d, w, r;

    it->nd = 0;
    it->n = 0;
    if (nd < 1 || nd > MLL_MAX_DIMS || grad_x->ndim != nd || grad_out->ndim != nd) {
        return MLL_E_INVARIANT;
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
        it->sg[d] = 0;
    }
    it->n = x->shape[nd - 1];
    it->iso = grad_x->stride[nd - 1];
    it->isx = x->stride[nd - 1];
    it->isg = grad_out->stride[nd - 1];
    it->isw = (weight->ndim == 1) ? weight->stride[0] : 0;
    for (d = 0; d < nd - 1; ++d) {
        if (x->shape[d] == 1) continue;
        it->shape[n] = x->shape[d];
        it->so[n] = grad_x->stride[d];
        it->sx[n] = x->stride[d];
        it->sg[n] = grad_out->stride[d];
        ++n;
    }
    if (n > 0) {
        w = 0;
        for (r = 1; r < n; ++r) {
            int64_t len = it->shape[r];
            if (rb_eq_mul(it->so[w], it->so[r], len) && rb_eq_mul(it->sx[w], it->sx[r], len) &&
                rb_eq_mul(it->sg[w], it->sg[r], len) && it->shape[w] <= INT64_MAX / len) {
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

/* ---- Một hàng f64 ---- */
static void rb_row_f64(double *gx, const double *go, const double *x, const double *w,
                       double *acc, const rb_iter *it, double eps) {
    int64_t n = it->n;
    int64_t j;
    double s = 0.0, m, a, t, r, c = 0.0, mean_c;

    for (j = 0; j < n; ++j) {
        double xj = x[j * it->isx];
        double q = xj * xj;
        s = s + q;
    }
    m = s / (double)n;
    a = m + eps;
    t = sqrt(a);
    r = 1.0 / t;
    for (j = 0; j < n; ++j) {
        double xj = x[j * it->isx];
        double xn = xj * r;
        double gw = go[j * it->isg] * w[j * it->isw];
        double q = gw * xn;
        c = c + q;
    }
    mean_c = c / (double)n;
    for (j = 0; j < n; ++j) {
        double xj = x[j * it->isx];
        double xn = xj * r;
        double gj = go[j * it->isg];
        double wj = w[j * it->isw];
        double gw = gj * wj;
        double inner = gw - xn * mean_c;
        double dx = r * inner;
        gx[j * it->iso] = dx;
        acc[j] = acc[j] + gj * xn;
    }
}

/* ---- acc8: tám làn double theo khối 8 ----
 * Gộp tám làn: ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7)), mỗi phép một câu lệnh,
 * làm tròn đúng một lần, không FMA. Tám làn +0.0 (D < 8) gộp ra +0.0; phần đuôi do nơi
 * gọi cộng tiếp theo j tăng dần. Thứ tự chỉ phụ thuộc D, không phụ thuộc địa chỉ/stride. */
static double rb_fold8(const double *v) {
    double p04 = v[0] + v[4];
    double p26 = v[2] + v[6];
    double p15 = v[1] + v[5];
    double p37 = v[3] + v[7];
    double lo = p04 + p26;
    double hi = p15 + p37;
    double q = lo + hi;
    return q;
}

/* Số hạng Σx² tại k: e = (double)x_k, trả e * e (tích hai số 24 bit, đúng tuyệt đối). */
static double rb_sq_term(int32_t dtype, const void *x, const rb_iter *it, int64_t k) {
    float xk = rb_ld(dtype, x, k * it->isx);
    double e = (double)xk;
    double e2 = e * e;
    return e2;
}

/* Số hạng c tại k: xn = x_k * r (f32, như cũ); trả ((double)g_k * (double)w_k) * (double)xn
 * (tích đầu đúng tuyệt đối, tích sau làm tròn một lần). */
static double rb_c_term(int32_t dtype, const void *go, const void *x, const void *w,
                        const rb_iter *it, int64_t k, float r) {
    float xk = rb_ld(dtype, x, k * it->isx);
    float xn = xk * r;
    double gd = (double)rb_ld(dtype, go, k * it->isg);
    double wd = (double)rb_ld(dtype, w, k * it->isw);
    double xd = (double)xn;
    double gw = gd * wd;
    double p = gw * xd;
    return p;
}

/* ---- Một hàng f32-kind: Σx² và c theo acc8 (S8), đúng bit như rmsnorm forward mới ----
 * Vòng khối dùng điều kiện n - j >= 8 (0 <= j <= n nên không tràn int64). n >= 1 vì hàm
 * chỉ được gọi khi có hàng và D > 0. Làn cộng là mảng cỡ cố định trên stack (không VLA,
 * không đụng workspace). */
#if defined(__SSE2__)
/* rb_row_f32 cho f32 liền khối: cùng phép, cùng kiểu, cùng 8 làn cộng dồn
 * (làn l nhận phần tử j + l) nên trùng bit; các vòng từng phần tử chia làn 4. */
static void rb_row_f32_sse(float *restrict gx, const float *restrict go, const float *restrict x,
                           const float *restrict w, float *restrict acc, int64_t n, float eps) {
    __m128d a0 = _mm_setzero_pd(), a1 = _mm_setzero_pd();
    __m128d a2 = _mm_setzero_pd(), a3 = _mm_setzero_pd();
    double lanes[8];
    double s, md, c, mc;
    float m, t, r, mean_c;
    int64_t j;

    for (j = 0; n - j >= 8; j += 8) {
        const __m128 lo = _mm_loadu_ps(x + j), hi = _mm_loadu_ps(x + j + 4);
        const __m128d d0 = _mm_cvtps_pd(lo), d1 = _mm_cvtps_pd(_mm_movehl_ps(lo, lo));
        const __m128d d2 = _mm_cvtps_pd(hi), d3 = _mm_cvtps_pd(_mm_movehl_ps(hi, hi));
        a0 = _mm_add_pd(a0, _mm_mul_pd(d0, d0));
        a1 = _mm_add_pd(a1, _mm_mul_pd(d1, d1));
        a2 = _mm_add_pd(a2, _mm_mul_pd(d2, d2));
        a3 = _mm_add_pd(a3, _mm_mul_pd(d3, d3));
    }
    _mm_storeu_pd(lanes, a0);
    _mm_storeu_pd(lanes + 2, a1);
    _mm_storeu_pd(lanes + 4, a2);
    _mm_storeu_pd(lanes + 6, a3);
    s = rb_fold8(lanes);
    for (; j < n; ++j) {
        double e = (double)x[j];
        s = s + e * e;
    }
    md = s / (double)n;
    m = (float)md;
    t = sqrtf(m + eps);
    r = 1.0f / t;

    a0 = a1 = a2 = a3 = _mm_setzero_pd();
    for (j = 0; n - j >= 8; j += 8) {
        const __m128 vr = _mm_set1_ps(r);
        __m128d sum[4] = {a0, a1, a2, a3};
        int h;
        for (h = 0; h < 2; ++h) {
            const __m128 xn = _mm_mul_ps(_mm_loadu_ps(x + j + 4 * h), vr);
            const __m128 g = _mm_loadu_ps(go + j + 4 * h);
            const __m128 wv = _mm_loadu_ps(w + j + 4 * h);
            const __m128d gw_lo = _mm_mul_pd(_mm_cvtps_pd(g), _mm_cvtps_pd(wv));
            const __m128d gw_hi = _mm_mul_pd(_mm_cvtps_pd(_mm_movehl_ps(g, g)),
                                             _mm_cvtps_pd(_mm_movehl_ps(wv, wv)));
            sum[2 * h] = _mm_add_pd(sum[2 * h], _mm_mul_pd(gw_lo, _mm_cvtps_pd(xn)));
            sum[2 * h + 1] =
                _mm_add_pd(sum[2 * h + 1], _mm_mul_pd(gw_hi, _mm_cvtps_pd(_mm_movehl_ps(xn, xn))));
        }
        a0 = sum[0];
        a1 = sum[1];
        a2 = sum[2];
        a3 = sum[3];
    }
    _mm_storeu_pd(lanes, a0);
    _mm_storeu_pd(lanes + 2, a1);
    _mm_storeu_pd(lanes + 4, a2);
    _mm_storeu_pd(lanes + 6, a3);
    c = rb_fold8(lanes);
    for (; j < n; ++j) {
        float xn = x[j] * r;
        double gw = (double)go[j] * (double)w[j];
        c = c + gw * (double)xn;
    }
    mc = c / (double)n;
    mean_c = (float)mc;

    for (j = 0; n - j >= 4; j += 4) {
        const __m128 vr = _mm_set1_ps(r);
        const __m128 xn = _mm_mul_ps(_mm_loadu_ps(x + j), vr);
        const __m128 g = _mm_loadu_ps(go + j);
        const __m128 gw = _mm_mul_ps(g, _mm_loadu_ps(w + j));
        const __m128 inner = _mm_sub_ps(gw, _mm_mul_ps(xn, _mm_set1_ps(mean_c)));
        _mm_storeu_ps(gx + j, _mm_mul_ps(vr, inner));
        _mm_storeu_ps(acc + j, _mm_add_ps(_mm_loadu_ps(acc + j), _mm_mul_ps(g, xn)));
    }
    for (; j < n; ++j) {
        float xn = x[j] * r;
        float gw = go[j] * w[j];
        float inner = gw - xn * mean_c;
        gx[j] = r * inner;
        acc[j] = acc[j] + go[j] * xn;
    }
}
#endif

static void rb_row_f32(int32_t dtype, void *gx, const void *go, const void *x, const void *w,
                       float *acc, const rb_iter *it, float eps) {
    int64_t n = it->n;
    int64_t j;
    int32_t l;
    double sa[8];
    double ca[8];
    double s, md, c, mc;
    float m, a, t, r, mean_c;

#if defined(__SSE2__)
    if (dtype == MLL_F32 && it->isx == 1 && it->isg == 1 && it->isw == 1 && it->iso == 1) {
        rb_row_f32_sse((float *)gx, (const float *)go, (const float *)x, (const float *)w, acc, n,
                       eps);
        return;
    }
#endif
    /* m = (float)(acc8((double)x_j * (double)x_j) / (double)n). */
    for (l = 0; l < 8; ++l) sa[l] = 0.0;
    for (j = 0; n - j >= 8; j += 8) {
        for (l = 0; l < 8; ++l) {
            double e2 = rb_sq_term(dtype, x, it, j + l);
            sa[l] = sa[l] + e2;
        }
    }
    s = rb_fold8(sa);
    for (; j < n; ++j) {
        double e2 = rb_sq_term(dtype, x, it, j);
        s = s + e2;
    }
    md = s / (double)n;
    m = (float)md;
    a = m + eps;
    t = sqrtf(a);
    r = 1.0f / t;
    /* mean_c = (float)(acc8(((double)g_j * (double)w_j) * (double)xn_j) / (double)n). */
    for (l = 0; l < 8; ++l) ca[l] = 0.0;
    for (j = 0; n - j >= 8; j += 8) {
        for (l = 0; l < 8; ++l) {
            double p = rb_c_term(dtype, go, x, w, it, j + l, r);
            ca[l] = ca[l] + p;
        }
    }
    c = rb_fold8(ca);
    for (; j < n; ++j) {
        double p = rb_c_term(dtype, go, x, w, it, j, r);
        c = c + p;
    }
    mc = c / (double)n;
    mean_c = (float)mc;
    for (j = 0; j < n; ++j) {
        float xj = rb_ld(dtype, x, j * it->isx);
        float xn = xj * r;
        float gj = rb_ld(dtype, go, j * it->isg);
        float wj = rb_ld(dtype, w, j * it->isw);
        float gw = gj * wj;
        float inner = gw - xn * mean_c;
        float dx = r * inner;
        rb_st(dtype, gx, j * it->iso, dx);
        acc[j] = acc[j] + gj * xn;
    }
}

static size_t rb_ws_need(int32_t dtype, int64_t d) {
    size_t elem;
    size_t bytes;
    size_t align = (size_t)MLL_WS_ALIGN;
    if (d <= 0) return 0;
    elem = (dtype == MLL_F64) ? sizeof(double) : sizeof(float);
    if ((size_t)d > SIZE_MAX / elem) return 0;
    bytes = (size_t)d * elem;
    if (bytes > SIZE_MAX - (align - 1u)) return 0;
    return (bytes + (align - 1u)) & ~(align - 1u);
}

static mll_status rb_exec(const mll_tensor *grad_x, const mll_tensor *grad_weight,
                          const mll_tensor *grad_out, const mll_tensor *x,
                          const mll_tensor *weight, double eps, void *ws, size_t ws_bytes) {
    mll_status st;
    mll_tensor gx_snap, gw_snap, go_snap, x_snap, w_snap;
    uintptr_t gxlo = 0, gxhi = 0, gwlo = 0, gwhi = 0, golo = 0, gohi = 0, xlo = 0, xhi = 0,
            wlo = 0, whi = 0;
    int64_t dlast;
    int64_t rows_numel;
    rb_iter it;
    size_t need;

    if (grad_x != NULL) { gx_snap = *grad_x; grad_x = &gx_snap; }
    if (grad_weight != NULL) { gw_snap = *grad_weight; grad_weight = &gw_snap; }
    if (grad_out != NULL) { go_snap = *grad_out; grad_out = &go_snap; }
    if (x != NULL) { x_snap = *x; x = &x_snap; }
    if (weight != NULL) { w_snap = *weight; weight = &w_snap; }

    /* 1 */
    st = mll_tensor_check(grad_x);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_weight);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(weight);
    if (st != MLL_OK) return st;
    /* 2 */
    if (grad_weight->dtype != grad_x->dtype || grad_out->dtype != grad_x->dtype ||
        x->dtype != grad_x->dtype || weight->dtype != grad_x->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!rb_supported(grad_x->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    if (rb_bad_eps(grad_x->dtype, eps)) return MLL_E_ARG;
    /* 5 */
    if (x->ndim < 1 || grad_x->ndim != x->ndim || grad_out->ndim != x->ndim) return MLL_E_SHAPE;
    dlast = x->shape[x->ndim - 1];
    {
        int32_t dd;
        for (dd = 0; dd < x->ndim; ++dd) {
            if (grad_x->shape[dd] != x->shape[dd] || grad_out->shape[dd] != x->shape[dd]) {
                return MLL_E_SHAPE;
            }
        }
    }
    if (weight->ndim != 1 || weight->shape[0] != dlast) return MLL_E_SHAPE;
    if (grad_weight->ndim != 1 || grad_weight->shape[0] != dlast) return MLL_E_SHAPE;
    rows_numel = mll_tensor_is_empty(x) ? 0 : 1;
    if (!mll_tensor_is_empty(x)) {
        int64_t np = 1;
        int32_t dd;
        for (dd = 0; dd < x->ndim; ++dd) {
            if (x->shape[dd] != 0 && np > INT64_MAX / x->shape[dd]) return MLL_E_SHAPE;
            np *= x->shape[dd];
        }
        rows_numel = np;
    }

    /* 6 */
    if (rows_numel > 0 && (grad_x->data == NULL || grad_out->data == NULL || x->data == NULL ||
                           weight->data == NULL)) {
        return MLL_E_ARG;
    }
    if (dlast > 0 && grad_weight->data == NULL) return MLL_E_ARG;
    /* 7 */
    if (dlast == 0) return MLL_OK;

    /* 8-9: byte-range các tensor được truy cập; alias output với input. */
    st = mll_tensor_byte_range(grad_weight, &gwlo, &gwhi);
    if (st != MLL_OK) return st;
    if (rows_numel > 0) {
        st = mll_tensor_byte_range(grad_x, &gxlo, &gxhi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(grad_out, &golo, &gohi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(x, &xlo, &xhi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(weight, &wlo, &whi);
        if (st != MLL_OK) return st;
    } else {
        /* Không có hàng: chỉ grad_weight được ghi; khoảng của nó vẫn phải
         * không giao input có data (tiền điều kiện alias của lời gọi). */
        if (grad_x->data != NULL) {
            st = mll_tensor_byte_range(grad_x, &gxlo, &gxhi);
            if (st != MLL_OK) return st;
        }
        if (grad_out->data != NULL) {
            st = mll_tensor_byte_range(grad_out, &golo, &gohi);
            if (st != MLL_OK) return st;
        }
        if (x->data != NULL) {
            st = mll_tensor_byte_range(x, &xlo, &xhi);
            if (st != MLL_OK) return st;
        }
        if (weight->data != NULL) {
            st = mll_tensor_byte_range(weight, &wlo, &whi);
            if (st != MLL_OK) return st;
        }
    }
    if ((rows_numel > 0 &&
         (mll_ranges_overlap(gxlo, gxhi, golo, gohi) || mll_ranges_overlap(gxlo, gxhi, xlo, xhi) ||
          mll_ranges_overlap(gxlo, gxhi, wlo, whi))) ||
        mll_ranges_overlap(gwlo, gwhi, gxlo, gxhi) || mll_ranges_overlap(gwlo, gwhi, golo, gohi) ||
        mll_ranges_overlap(gwlo, gwhi, xlo, xhi) || mll_ranges_overlap(gwlo, gwhi, wlo, whi)) {
        return MLL_E_ALIAS;
    }

    /* 10: layout ghi + căn lề + ws. */
    st = rb_check_dst_layout(grad_weight);
    if (st != MLL_OK) return st;
    if (rows_numel > 0) {
        st = rb_check_dst_layout(grad_x);
        if (st != MLL_OK) return st;
        if (rb_misaligned(grad_x) || rb_misaligned(grad_out) || rb_misaligned(x) ||
            rb_misaligned(weight)) {
            return MLL_E_LAYOUT;
        }
    }
    if (rb_misaligned(grad_weight)) return MLL_E_LAYOUT;
    need = rb_ws_need(grad_x->dtype, dlast);
    if (need == 0u) return MLL_E_UNSUPPORTED; /* tràn size_t/D>0 không biểu diễn được */
    {
        uintptr_t ws_lo = (uintptr_t)ws;
        uintptr_t ws_hi;
        if (ws == NULL || ws_bytes < need || ws_lo % (uintptr_t)MLL_WS_ALIGN != 0u ||
            need > UINTPTR_MAX - ws_lo) {
            return MLL_E_WORKSPACE;
        }
        ws_hi = ws_lo + need;
        if (mll_ranges_overlap(ws_lo, ws_hi, gxlo, gxhi) ||
            mll_ranges_overlap(ws_lo, ws_hi, golo, gohi) ||
            mll_ranges_overlap(ws_lo, ws_hi, xlo, xhi) ||
            mll_ranges_overlap(ws_lo, ws_hi, wlo, whi) ||
            mll_ranges_overlap(ws_lo, ws_hi, gwlo, gwhi)) {
            return MLL_E_ALIAS;
        }
    }

    /* 11: ghi. Accumulator tự zero ở đây. */
    if (grad_x->dtype == MLL_F64) {
        double *acc = (double *)ws;
        double *gw = (double *)grad_weight->data;
        int64_t j;
        for (j = 0; j < dlast; ++j) acc[j] = 0.0;
        if (rows_numel > 0) {
            int64_t idx[MLL_MAX_DIMS];
            int64_t oo = 0, ox = 0, og = 0;
            int32_t d;
            st = rb_plan(&it, grad_x, grad_out, x, weight);
            if (st != MLL_OK) return st;
            for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
            for (;;) {
                rb_row_f64((double *)grad_x->data + oo, (const double *)grad_out->data + og,
                           (const double *)x->data + ox, (const double *)weight->data, acc, &it,
                           eps);
                d = it.nd - 1;
                while (d >= 0) {
                    if (idx[d] + 1 < it.shape[d]) {
                        idx[d] += 1;
                        oo += it.so[d];
                        ox += it.sx[d];
                        og += it.sg[d];
                        break;
                    }
                    oo -= it.so[d] * idx[d];
                    ox -= it.sx[d] * idx[d];
                    og -= it.sg[d] * idx[d];
                    idx[d] = 0;
                    --d;
                }
                if (d < 0) break;
            }
        }
        for (j = 0; j < dlast; ++j) {
            gw[j * grad_weight->stride[0]] = acc[j];
        }
        return MLL_OK;
    }
    {
        float *acc = (float *)ws;
        float epsf = (float)eps;
        int64_t j;
        for (j = 0; j < dlast; ++j) acc[j] = 0.0f;
        if (rows_numel > 0) {
            int64_t idx[MLL_MAX_DIMS];
            int64_t oo = 0, ox = 0, og = 0;
            int32_t d;
            st = rb_plan(&it, grad_x, grad_out, x, weight);
            if (st != MLL_OK) return st;
            for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
            for (;;) {
                rb_row_f32(grad_x->dtype, (char *)grad_x->data + oo * (int64_t)mll_dtype_size(grad_x->dtype),
                           (const char *)grad_out->data + og * (int64_t)mll_dtype_size(grad_out->dtype),
                           (const char *)x->data + ox * (int64_t)mll_dtype_size(x->dtype),
                           (const char *)weight->data, acc, &it, epsf);
                d = it.nd - 1;
                while (d >= 0) {
                    if (idx[d] + 1 < it.shape[d]) {
                        idx[d] += 1;
                        oo += it.so[d];
                        ox += it.sx[d];
                        og += it.sg[d];
                        break;
                    }
                    oo -= it.so[d] * idx[d];
                    ox -= it.sx[d] * idx[d];
                    og -= it.sg[d] * idx[d];
                    idx[d] = 0;
                    --d;
                }
                if (d < 0) break;
            }
        }
        for (j = 0; j < dlast; ++j) {
            rb_st(grad_weight->dtype, grad_weight->data, j * grad_weight->stride[0], acc[j]);
        }
        return MLL_OK;
    }
}

MLL_API size_t mll_rmsnorm_backward_workspace(const mll_tensor *grad_x,
                                              const mll_tensor *grad_weight,
                                              const mll_tensor *grad_out, const mll_tensor *x,
                                              const mll_tensor *weight, double eps) {
    mll_tensor gx_snap, gw_snap, go_snap, x_snap, w_snap;
    const mll_tensor *gx = grad_x, *gw = grad_weight, *go = grad_out, *xx = x, *ww = weight;
    int64_t dlast;
    if (gx != NULL) { gx_snap = *gx; gx = &gx_snap; }
    if (gw != NULL) { gw_snap = *gw; gw = &gw_snap; }
    if (go != NULL) { go_snap = *go; go = &go_snap; }
    if (xx != NULL) { x_snap = *xx; xx = &x_snap; }
    if (ww != NULL) { w_snap = *ww; ww = &w_snap; }
    if (mll_tensor_check(gx) != MLL_OK || mll_tensor_check(gw) != MLL_OK ||
        mll_tensor_check(go) != MLL_OK || mll_tensor_check(xx) != MLL_OK ||
        mll_tensor_check(ww) != MLL_OK) {
        return 0;
    }
    if (gw->dtype != gx->dtype || go->dtype != gx->dtype || xx->dtype != gx->dtype ||
        ww->dtype != gx->dtype || !rb_supported(gx->dtype)) {
        return 0;
    }
    if (xx->ndim < 1 || gx->ndim != xx->ndim || go->ndim != xx->ndim) return 0;
    dlast = xx->shape[xx->ndim - 1];
    {
        int32_t dd;
        for (dd = 0; dd < xx->ndim; ++dd) {
            if (gx->shape[dd] != xx->shape[dd] || go->shape[dd] != xx->shape[dd]) {
                return 0;
            }
        }
    }
    if (ww->ndim != 1 || ww->shape[0] != dlast || gw->ndim != 1 || gw->shape[0] != dlast) {
        return 0;
    }
    /* Layout ghi như kernel (bước 10): mô tả layout-ghi sai trả 0. */
    if (rb_check_dst_layout(gw) != MLL_OK) return 0;
    if (!mll_tensor_is_empty(xx) && rb_check_dst_layout(gx) != MLL_OK) return 0;
    if (rb_bad_eps(gx->dtype, eps)) return 0;
    return rb_ws_need(gx->dtype, dlast);
}

MLL_API mll_status mll_rmsnorm_backward(const mll_tensor *grad_x, const mll_tensor *grad_weight,
                                        const mll_tensor *grad_out, const mll_tensor *x,
                                        const mll_tensor *weight, double eps, void *ws,
                                        size_t ws_bytes) {
    return rb_exec(grad_x, grad_weight, grad_out, x, weight, eps, ws, ws_bytes);
}

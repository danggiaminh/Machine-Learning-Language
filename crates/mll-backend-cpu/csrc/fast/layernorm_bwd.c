/*
 * fast/layernorm_bwd.c: mll_layernorm_backward_avx2, đường nhanh của mll_layernorm_backward
 * (backward/layernorm_bwd.h). Cùng chữ ký, cùng workspace với ref.
 *
 * Thân vector chỉ nhận f32 liền khối theo hàng ở cả bảy tensor. Cùng chuỗi phép và cùng kiểu
 * tích lũy của lb_flat_row_f32: mu cộng double tuần tự theo j; var, c1, c2 theo tám làn double
 * rồi gộp đúng thứ tự của lb_fold8; accw, accb cộng float theo hàng tăng dần trong ws. Tổng mu
 * của bốn hàng đi cùng lúc, mỗi hàng một làn riêng: thứ tự cộng trong từng hàng không đổi.
 *
 * Không qua cổng (mọi lỗi, f64/bf16/f16, rỗng, layout khác) hoặc có đầu ra NaN (bit NaN tuỳ
 * thứ tự toán hạng) thì gọi ref với đúng bảy bản chụp: mã lỗi, thứ tự kiểm và mọi byte ghi
 * là của ref. NaN nào vào accw/accb ở một hàng cũng làm grad_x của hàng đó NaN.
 *
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được; một luồng;
 * không BLAS, chỉ libm (sqrtf).
 */
#include "backward/layernorm_bwd.h"
#include "fast/bwd_gate.h"
#include "ref/norm.h"

#include <float.h>
#include <math.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/layernorm_bwd.c needs AVX2+FMA"
#endif
#if defined(__FAST_MATH__)
#error "fast/layernorm_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/layernorm_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/layernorm_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/layernorm_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif

/* Thứ tự tensor trong mọi mảng t của file này. */
enum { FLB_GX = 0, FLB_GW = 1, FLB_GB = 2, FLB_GO = 3, FLB_X = 4, FLB_W = 5, FLB_B = 6, FLB_N = 7 };

/* Trả D khi bảy bản chụp, eps và ws thuộc phạm vi thân vector (kéo theo ref trả MLL_OK), 0
 * khi phải giao cho ref. *numel nhận số phần tử của x. */
static int64_t flb_gate(const mll_tensor *const t[FLB_N], double eps, const void *ws,
                        size_t ws_bytes, int64_t *numel) {
    static const int vec[4] = {FLB_GW, FLB_GB, FLB_W, FLB_B};
    uintptr_t lo[FLB_N], hi[FLB_N];
    int64_t n, d;
    size_t need;
    int i;

    if (!fbw_all_f32(t, FLB_N) || !(eps >= 0.0 && eps <= (double)FLT_MAX)) return 0;
    if (t[FLB_X]->ndim < 1 || !fbw_same_shape(t[FLB_GX], t[FLB_X]) ||
        !fbw_same_shape(t[FLB_GO], t[FLB_X])) {
        return 0;
    }
    n = fbw_flat_numel(t[FLB_X]);
    d = t[FLB_X]->shape[t[FLB_X]->ndim - 1];
    if (n < 1 || d < 8 || d > MLL_LN_MAX_D_F32 || fbw_flat_numel(t[FLB_GX]) != n ||
        fbw_flat_numel(t[FLB_GO]) != n) {
        return 0;
    }
    for (i = 0; i < 4; ++i) {
        const mll_tensor *v = t[vec[i]];
        if (v->ndim != 1 || v->shape[0] != d || fbw_flat_numel(v) != d) return 0;
    }
    /* Ba tensor đầu là đầu ra. */
    if (!fbw_ranges(t, FLB_N, 3, lo, hi)) return 0;
    need = mll_layernorm_backward_workspace(t[0], t[1], t[2], t[3], t[4], t[5], t[6], eps);
    if (!fbw_ws_ok(ws, ws_bytes, need, lo, hi, FLB_N)) return 0;
    *numel = n;
    return d;
}

/* Tổng double tuần tự của bốn hàng x liên tiếp, mỗi hàng một làn. */
static void flb_sum4(const float *x, int64_t n, double out[4]) {
    __m256d s = _mm256_setzero_pd();
    int64_t j = 0;
    int k;

    for (; j + 4 <= n; j += 4) {
        __m128 a = _mm_loadu_ps(x + j);
        __m128 b = _mm_loadu_ps(x + n + j);
        __m128 c = _mm_loadu_ps(x + 2 * n + j);
        __m128 d = _mm_loadu_ps(x + 3 * n + j);
        _MM_TRANSPOSE4_PS(a, b, c, d);
        s = _mm256_add_pd(s, _mm256_cvtps_pd(a));
        s = _mm256_add_pd(s, _mm256_cvtps_pd(b));
        s = _mm256_add_pd(s, _mm256_cvtps_pd(c));
        s = _mm256_add_pd(s, _mm256_cvtps_pd(d));
    }
    _mm256_storeu_pd(out, s);
    for (; j < n; ++j) {
        for (k = 0; k < 4; ++k) out[k] = out[k] + (double)x[k * n + j];
    }
}

static double flb_sum1(const float *x, int64_t n) {
    double s = 0.0;
    int64_t j;
    for (j = 0; j < n; ++j) s = s + (double)x[j];
    return s;
}

/* ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7)), lo = a0..a3, hi = a4..a7. */
static inline __attribute__((always_inline)) double flb_fold8(__m256d lo, __m256d hi) {
    const __m256d p = _mm256_add_pd(lo, hi);
    const __m128d q = _mm_add_pd(_mm256_castpd256_pd128(p), _mm256_extractf128_pd(p, 1));
    return _mm_cvtsd_f64(_mm_add_sd(q, _mm_unpackhi_pd(q, q)));
}

static inline __attribute__((always_inline)) __m256d flb_lo(__m256 v) {
    return _mm256_cvtps_pd(_mm256_castps256_ps128(v));
}

static inline __attribute__((always_inline)) __m256d flb_hi(__m256 v) {
    return _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
}

/* Một hàng D = n >= 8, s là tổng của hàng. Trả 1 nếu grad_x của hàng không có NaN. restrict
 * đúng vì cổng đã chặn grad_x, ws giao nhau và giao đầu vào. */
static int flb_row(float *restrict gx, const float *restrict go, const float *restrict x,
                   const float *restrict w, float *restrict accw, float *restrict accb, int64_t n,
                   float eps, double s) {
    const double dn = (double)n;
    const double md = s / dn;
    const float mu = (float)md;
    const float mu_lo = (float)(md - (double)mu);
    const __m256 vmu = _mm256_set1_ps(mu);
    const __m256 vlo = _mm256_set1_ps(mu_lo);
    __m256d q0 = _mm256_setzero_pd(), q1 = q0, a0 = q0, a1 = q0, b0 = q0, b1 = q0;
    __m256 vr, vgw, vgwx, nan = _mm256_setzero_ps();
    double q, c1, c2;
    float var, a, t, r, mean_gw, mean_gwx;
    int bad = 0;
    int64_t j;

    for (j = 0; j + 8 <= n; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(x + j), vmu), vlo);
        const __m256d e0 = flb_lo(d);
        const __m256d e1 = flb_hi(d);
        q0 = _mm256_add_pd(q0, _mm256_mul_pd(e0, e0));
        q1 = _mm256_add_pd(q1, _mm256_mul_pd(e1, e1));
    }
    q = flb_fold8(q0, q1);
    for (; j < n; ++j) {
        float d = (x[j] - mu) - mu_lo;
        double e = (double)d;
        double e2 = e * e;
        q = q + e2;
    }
    var = (float)(q / dn);
    a = var + eps;
    t = sqrtf(a);
    r = 1.0f / t;
    vr = _mm256_set1_ps(r);
    for (j = 0; j + 8 <= n; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(x + j), vmu), vlo);
        const __m256 xn = _mm256_mul_ps(d, vr);
        const __m256 gv = _mm256_loadu_ps(go + j);
        const __m256 wv = _mm256_loadu_ps(w + j);
        const __m256d p0 = _mm256_mul_pd(flb_lo(gv), flb_lo(wv));
        const __m256d p1 = _mm256_mul_pd(flb_hi(gv), flb_hi(wv));
        a0 = _mm256_add_pd(a0, p0);
        a1 = _mm256_add_pd(a1, p1);
        b0 = _mm256_add_pd(b0, _mm256_mul_pd(p0, flb_lo(xn)));
        b1 = _mm256_add_pd(b1, _mm256_mul_pd(p1, flb_hi(xn)));
    }
    c1 = flb_fold8(a0, a1);
    c2 = flb_fold8(b0, b1);
    for (; j < n; ++j) {
        float d = (x[j] - mu) - mu_lo;
        float xn = d * r;
        double p1 = (double)go[j] * (double)w[j];
        double p2 = p1 * (double)xn;
        c1 = c1 + p1;
        c2 = c2 + p2;
    }
    mean_gw = (float)(c1 / dn);
    mean_gwx = (float)(c2 / dn);
    vgw = _mm256_set1_ps(mean_gw);
    vgwx = _mm256_set1_ps(mean_gwx);
    for (j = 0; j + 8 <= n; j += 8) {
        const __m256 d = _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(x + j), vmu), vlo);
        const __m256 xn = _mm256_mul_ps(d, vr);
        const __m256 gv = _mm256_loadu_ps(go + j);
        const __m256 gw = _mm256_mul_ps(gv, _mm256_loadu_ps(w + j));
        const __m256 inner = _mm256_sub_ps(gw, vgw);
        const __m256 dx = _mm256_mul_ps(vr, _mm256_sub_ps(inner, _mm256_mul_ps(xn, vgwx)));
        _mm256_storeu_ps(gx + j, dx);
        _mm256_storeu_ps(accw + j,
                         _mm256_add_ps(_mm256_loadu_ps(accw + j), _mm256_mul_ps(gv, xn)));
        _mm256_storeu_ps(accb + j, _mm256_add_ps(_mm256_loadu_ps(accb + j), gv));
        nan = _mm256_or_ps(nan, _mm256_cmp_ps(dx, dx, _CMP_UNORD_Q));
    }
    for (; j < n; ++j) {
        float d = (x[j] - mu) - mu_lo;
        float xn = d * r;
        float gw = go[j] * w[j];
        float term = xn * mean_gwx;
        float inner = gw - mean_gw;
        float inner2 = inner - term;
        float dx = r * inner2;
        gx[j] = dx;
        accw[j] = accw[j] + go[j] * xn;
        accb[j] = accb[j] + go[j];
        bad |= (int)(dx != dx);
    }
    return bad == 0 && _mm256_movemask_ps(nan) == 0;
}

/* Trả 1 khi đã ghi đủ ba đầu ra mà không gặp NaN. */
static int flb_run(const mll_tensor *const t[FLB_N], int64_t numel, int64_t n, float eps,
                   void *ws) {
    const size_t align = (size_t)MLL_WS_ALIGN;
    const size_t seg = ((size_t)n * sizeof(float) + (align - 1u)) & ~(align - 1u);
    float *accw = (float *)ws;
    float *accb = (float *)(void *)((unsigned char *)ws + seg);
    float *gx = (float *)t[FLB_GX]->data;
    float *gw = (float *)t[FLB_GW]->data;
    float *gb = (float *)t[FLB_GB]->data;
    const float *go = (const float *)t[FLB_GO]->data;
    const float *x = (const float *)t[FLB_X]->data;
    const float *w = (const float *)t[FLB_W]->data;
    int64_t rows = numel / n;
    int64_t r, j;

    for (j = 0; j < n; ++j) {
        accw[j] = 0.0f;
        accb[j] = 0.0f;
    }
    for (r = 0; r < rows;) {
        double s[4];
        int k, m = 1;
        if (rows - r >= 4) {
            m = 4;
            flb_sum4(x + r * n, n, s);
        } else {
            s[0] = flb_sum1(x + r * n, n);
        }
        for (k = 0; k < m; ++k, ++r) {
            if (!flb_row(gx + r * n, go + r * n, x + r * n, w, accw, accb, n, eps, s[k])) return 0;
        }
    }
    for (j = 0; j < n; ++j) {
        gw[j] = accw[j];
        gb[j] = accb[j];
    }
    return 1;
}

MLL_API size_t mll_layernorm_backward_avx2_workspace(const mll_tensor *grad_x,
                                                     const mll_tensor *grad_weight,
                                                     const mll_tensor *grad_bias,
                                                     const mll_tensor *grad_out,
                                                     const mll_tensor *x, const mll_tensor *weight,
                                                     const mll_tensor *bias, double eps) {
    return mll_layernorm_backward_workspace(grad_x, grad_weight, grad_bias, grad_out, x, weight,
                                            bias, eps);
}

MLL_API mll_status mll_layernorm_backward_avx2(const mll_tensor *grad_x,
                                               const mll_tensor *grad_weight,
                                               const mll_tensor *grad_bias,
                                               const mll_tensor *grad_out, const mll_tensor *x,
                                               const mll_tensor *weight, const mll_tensor *bias,
                                               double eps, void *ws, size_t ws_bytes) {
    const mll_tensor *const in[FLB_N] = {grad_x, grad_weight, grad_bias, grad_out, x, weight, bias};
    const mll_tensor *t[FLB_N];
    mll_tensor snaps[FLB_N];
    int64_t numel = 0;
    int64_t d;

    if (fbw_too_small(x, 8)) {
        return mll_layernorm_backward(grad_x, grad_weight, grad_bias, grad_out, x, weight, bias, eps,
                                      ws, ws_bytes);
    }
    fbw_snap(in, snaps, t, FLB_N);
    d = flb_gate(t, eps, ws, ws_bytes, &numel);
    if (d > 0 && flb_run(t, numel, d, (float)eps, ws)) return MLL_OK;
    return mll_layernorm_backward(t[0], t[1], t[2], t[3], t[4], t[5], t[6], eps, ws, ws_bytes);
}

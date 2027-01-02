/*
 * fast/cross_entropy_bwd.c: mll_cross_entropy_backward_avx2, đường nhanh của
 * mll_cross_entropy_backward (backward/cross_entropy_backward.h). Cùng chữ ký, workspace 0.
 *
 * Thân vector chỉ nhận logits, grad_logits f32 và target liền khối theo hàng, C >= 8, mọi
 * nhãn hợp lệ. Cùng chuỗi phép của ceb_flat_row_f32: e_j = expf(x_j - m) giữ ở ô đầu ra, s
 * cộng float theo j tăng dần, rồi p, diff, scaled, dx. Bốn hàng đi cùng lúc, mỗi hàng một làn
 * tổng riêng: thứ tự cộng trong từng hàng không đổi, chỉ che độ trễ của phép cộng.
 *
 * Không qua cổng (mọi lỗi, nhãn ngoài khoảng, f64/bf16/f16, layout khác) hoặc có đầu ra NaN
 * (bit NaN tuỳ thứ tự toán hạng) thì gọi ref với đúng bốn bản chụp: mã lỗi, thứ tự kiểm và
 * mọi byte ghi là của ref.
 *
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được; một luồng;
 * không BLAS, chỉ libm (expf).
 */
#include "backward/cross_entropy_backward.h"
#include "common/mll_expf.h"
#include "fast/bwd_gate.h"

#include <float.h>
#include <math.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/cross_entropy_bwd.c needs AVX2+FMA"
#endif
#if defined(__FAST_MATH__)
#error "fast/cross_entropy_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/cross_entropy_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/cross_entropy_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/cross_entropy_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif

/* Số hàng đi cùng lúc. */
#define FCB_LANES 4

/* Thứ tự tensor: grad_logits, grad_out, logits, target. Trả số hàng khi bốn bản chụp thuộc
 * phạm vi thân vector (kéo theo ref trả MLL_OK), 0 khi phải giao cho ref. */
static int64_t fcb_gate(const mll_tensor *const t[4], int64_t *classes) {
    uintptr_t lo[4], hi[4];
    const int64_t *y;
    int64_t rows, n, c, r;
    int32_t d;

    if (!fbw_all_f32(t, 3) || mll_tensor_check(t[3]) != MLL_OK || t[3]->dtype != MLL_I64) return 0;
    if (t[1]->ndim != 0 || t[2]->ndim < 1 || t[3]->ndim != t[2]->ndim - 1 ||
        !fbw_same_shape(t[0], t[2])) {
        return 0;
    }
    for (d = 0; d < t[3]->ndim; ++d) {
        if (t[3]->shape[d] != t[2]->shape[d]) return 0;
    }
    n = fbw_flat_numel(t[2]);
    rows = fbw_flat_numel(t[3]);
    c = t[2]->shape[t[2]->ndim - 1];
    if (n < 1 || rows < 1 || c < 8 || fbw_flat_numel(t[0]) != n) return 0;
    if (!fbw_ranges(t, 4, 1, lo, hi)) return 0;
    y = (const int64_t *)t[3]->data;
    for (r = 0; r < rows; ++r) {
        if (y[r] < 0 || y[r] >= c) return 0;
    }
    *classes = c;
    return rows;
}

/* Giá trị lớn nhất của hàng. Hàng có NaN trả giá trị bất kỳ: khi đó s và cả hàng đầu ra là
 * NaN nên ref tính lại. Dấu của số 0 không ảnh hưởng expf(x - m). */
static float fcb_max(const float *x, int64_t c) {
    __m256 m = _mm256_loadu_ps(x);
    __m128 q;
    float v;
    int64_t j;

    for (j = 8; j + 8 <= c; j += 8) m = _mm256_max_ps(m, _mm256_loadu_ps(x + j));
    q = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    q = _mm_max_ps(q, _mm_movehl_ps(q, q));
    q = _mm_max_ss(q, _mm_shuffle_ps(q, q, 1));
    v = _mm_cvtss_f32(q);
    for (; j < c; ++j) {
        if (x[j] > v) v = x[j];
    }
    return v;
}

/* Cộng bốn cột liên tiếp vào s: làn k cộng e[k] theo cột tăng dần. */
static inline __attribute__((always_inline)) __m128 fcb_add4(__m128 s, __m128 e0, __m128 e1,
                                                             __m128 e2, __m128 e3) {
    _MM_TRANSPOSE4_PS(e0, e1, e2, e3);
    s = _mm_add_ps(s, e0);
    s = _mm_add_ps(s, e1);
    s = _mm_add_ps(s, e2);
    return _mm_add_ps(s, e3);
}

/* e và s của bốn hàng liên tiếp. */
static void fcb_exp4(float *restrict o, const float *restrict x, int64_t c,
                     float sum[FCB_LANES]) {
    float m[FCB_LANES];
    __m128 s = _mm_setzero_ps();
    int64_t j = 0;
    int k;

    for (k = 0; k < FCB_LANES; ++k) m[k] = fcb_max(x + k * c, c);
    for (; j + 8 <= c; j += 8) {
        __m256 e[FCB_LANES];
        for (k = 0; k < FCB_LANES; ++k) {
            e[k] = mll_expf8(_mm256_sub_ps(_mm256_loadu_ps(x + k * c + j), _mm256_set1_ps(m[k])));
            _mm256_storeu_ps(o + k * c + j, e[k]);
        }
        s = fcb_add4(s, _mm256_castps256_ps128(e[0]), _mm256_castps256_ps128(e[1]),
                     _mm256_castps256_ps128(e[2]), _mm256_castps256_ps128(e[3]));
        s = fcb_add4(s, _mm256_extractf128_ps(e[0], 1), _mm256_extractf128_ps(e[1], 1),
                     _mm256_extractf128_ps(e[2], 1), _mm256_extractf128_ps(e[3], 1));
    }
    _mm_storeu_ps(sum, s);
    for (k = 0; k < FCB_LANES; ++k) {
        int64_t i;
        for (i = j; i < c; ++i) {
            float e = expf(x[k * c + i] - m[k]);
            o[k * c + i] = e;
            sum[k] = sum[k] + e;
        }
    }
}

/* e và s của một hàng. */
static float fcb_exp1(float *restrict o, const float *restrict x, int64_t c) {
    const float m = fcb_max(x, c);
    const __m256 vm = _mm256_set1_ps(m);
    float s = 0.0f;
    int64_t j = 0;
    int k;

    for (; j + 8 <= c; j += 8) {
        _mm256_storeu_ps(o + j, mll_expf8(_mm256_sub_ps(_mm256_loadu_ps(x + j), vm)));
        for (k = 0; k < 8; ++k) s = s + o[j + k];
    }
    for (; j < c; ++j) {
        float e = expf(x[j] - m);
        o[j] = e;
        s = s + e;
    }
    return s;
}

static float fcb_dx(float e, float s, float onehot, float go, float inv_n) {
    float p = e / s;
    float diff = p - onehot;
    float scaled = go * diff;
    return scaled * inv_n;
}

/* dx của một hàng từ e đang nằm trong o. Trả 1 nếu không có NaN. */
static int fcb_dx_row(float *o, int64_t c, int64_t y, float s, float go, float inv_n) {
    const __m256 vs = _mm256_set1_ps(s);
    const __m256 vgo = _mm256_set1_ps(go);
    const __m256 vinv = _mm256_set1_ps(inv_n);
    const __m256 zero = _mm256_setzero_ps();
    const float hot = fcb_dx(o[y], s, 1.0f, go, inv_n);
    __m256 nan = _mm256_setzero_ps();
    int bad = (int)(hot != hot);
    int64_t j = 0;

    for (; j + 8 <= c; j += 8) {
        const __m256 diff = _mm256_sub_ps(_mm256_div_ps(_mm256_loadu_ps(o + j), vs), zero);
        const __m256 dx = _mm256_mul_ps(_mm256_mul_ps(vgo, diff), vinv);
        _mm256_storeu_ps(o + j, dx);
        nan = _mm256_or_ps(nan, _mm256_cmp_ps(dx, dx, _CMP_UNORD_Q));
    }
    for (; j < c; ++j) {
        float dx = fcb_dx(o[j], s, 0.0f, go, inv_n);
        o[j] = dx;
        bad |= (int)(dx != dx);
    }
    o[y] = hot;
    return bad == 0 && _mm256_movemask_ps(nan) == 0;
}

/* Trả 1 khi đã ghi đủ grad_logits mà không gặp NaN. restrict đúng vì cổng đã chặn
 * grad_logits giao đầu vào. */
static int fcb_run(float *restrict o, const float *restrict x, const int64_t *restrict y,
                   int64_t rows, int64_t c, float go) {
    const float inv_n = 1.0f / (float)rows;
    int64_t r = 0;
    int k;

    for (; r + FCB_LANES <= rows; r += FCB_LANES) {
        float s[FCB_LANES];
        fcb_exp4(o + r * c, x + r * c, c, s);
        for (k = 0; k < FCB_LANES; ++k) {
            if (!fcb_dx_row(o + (r + k) * c, c, y[r + k], s[k], go, inv_n)) return 0;
        }
    }
    for (; r < rows; ++r) {
        float s = fcb_exp1(o + r * c, x + r * c, c);
        if (!fcb_dx_row(o + r * c, c, y[r], s, go, inv_n)) return 0;
    }
    return 1;
}

MLL_API size_t mll_cross_entropy_backward_avx2_workspace(const mll_tensor *grad_logits,
                                                         const mll_tensor *grad_out,
                                                         const mll_tensor *logits,
                                                         const mll_tensor *target) {
    return mll_cross_entropy_backward_workspace(grad_logits, grad_out, logits, target);
}

MLL_API mll_status mll_cross_entropy_backward_avx2(const mll_tensor *grad_logits,
                                                   const mll_tensor *grad_out,
                                                   const mll_tensor *logits,
                                                   const mll_tensor *target, void *ws,
                                                   size_t ws_bytes) {
    const mll_tensor *const in[4] = {grad_logits, grad_out, logits, target};
    const mll_tensor *t[4];
    mll_tensor snaps[4];
    int64_t classes = 0;
    int64_t rows;

    if (fbw_too_small(logits, 8)) {
        return mll_cross_entropy_backward(grad_logits, grad_out, logits, target, ws, ws_bytes);
    }
    fbw_snap(in, snaps, t, 4);
    rows = fcb_gate(t, &classes);
    if (rows > 0 && fcb_run((float *)t[0]->data, (const float *)t[2]->data,
                            (const int64_t *)t[3]->data, rows, classes,
                            ((const float *)t[1]->data)[0])) {
        return MLL_OK;
    }
    return mll_cross_entropy_backward(t[0], t[1], t[2], t[3], ws, ws_bytes);
}

/*
 * fast/gelu_bwd.c: mll_gelu_backward_avx2, đường nhanh của mll_gelu_backward
 * (backward/gelu_bwd.h). Cùng chữ ký, workspace 0.
 *
 * Thân vector chỉ nhận f32 liền khối theo hàng ở cả ba tensor và tính 8 phần tử
 * một lượt bằng mll_erff8/mll_expf8, giữ đúng chuỗi phép của gb2_run_f32 (mỗi
 * phép làm tròn một lần, không gộp FMA) nên trùng từng bit với ref. Chỉ dùng khi
 * erff của libm đúng thuật toán mà mll_erff8 chép (mll_erff8_matches_libm).
 *
 * Cổng (fgb_gate) chỉ được chặt hơn các bước kiểm 1-11 của ref, không được lỏng
 * hơn. Không qua cổng (mọi lỗi, f64/bf16/f16, rỗng, layout khác) hoặc có đầu ra
 * NaN (bit NaN tuỳ thứ tự toán hạng) thì gọi ref với đúng ba bản chụp: mã lỗi,
 * thứ tự kiểm và mọi byte ghi là của ref.
 *
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được; một
 * luồng; không BLAS, chỉ libm (erff, expf).
 */
#include "backward/gelu_bwd.h"
#include "common/mll_erff.h"
#include "common/mll_expf.h"

#include <float.h>
#include <math.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/gelu_bwd.c needs AVX2+FMA"
#endif
#if defined(__FAST_MATH__)
#error "fast/gelu_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/gelu_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/gelu_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/gelu_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif

/* Dưới ngưỡng này lần dò libm (8 erff) tốn hơn phần lợi: để ref tính. */
#define FGB_MIN_NUMEL 32

/* numel(t) nếu t liền khối theo hàng, -1 nếu không (kể cả khi có chiều 0). Chiều
 * kích thước 1 không xét stride vì chỉ số của nó luôn 0. */
static int64_t fgb_flat_numel(const mll_tensor *t) {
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

/* numel khi cả ba bản chụp thuộc phạm vi thân vector (kéo theo ref trả MLL_OK),
 * 0 khi phải giao cho ref. t: grad_x, grad_out, x. */
static int64_t fgb_gate(const mll_tensor *const t[3]) {
    uintptr_t lo[3] = {0};
    uintptr_t hi[3] = {0};
    int64_t n;
    int32_t d;
    int i;

    /* 1, 2, 3 */
    for (i = 0; i < 3; ++i) {
        if (mll_tensor_check(t[i]) != MLL_OK || t[i]->dtype != MLL_F32) return 0;
    }
    /* 4 */
    for (i = 1; i < 3; ++i) {
        if (t[i]->ndim != t[0]->ndim) return 0;
        for (d = 0; d < t[0]->ndim; ++d) {
            if (t[i]->shape[d] != t[0]->shape[d]) return 0;
        }
    }
    /* 5, 9: liền khối nên không rỗng và grad_x không tự chồng. */
    n = fgb_flat_numel(t[0]);
    if (n < FGB_MIN_NUMEL || fgb_flat_numel(t[1]) != n || fgb_flat_numel(t[2]) != n) return 0;
    /* 6, 7, 10 */
    for (i = 0; i < 3; ++i) {
        if (t[i]->data == NULL || (uintptr_t)t[i]->data % sizeof(float) != 0u) return 0;
        if (mll_tensor_byte_range(t[i], &lo[i], &hi[i]) != MLL_OK) return 0;
    }
    /* 8 */
    if (mll_ranges_overlap(lo[0], hi[0], lo[1], hi[1]) ||
        mll_ranges_overlap(lo[0], hi[0], lo[2], hi[2])) {
        return 0;
    }
    return n;
}

/* Trả 1 nếu không có đầu ra NaN. restrict đúng vì cổng đã chặn grad_x giao input. */
static int fgb_run(float *restrict od, const float *restrict gd, const float *restrict xd,
                   int64_t n) {
    const float kk = 0.70710678118654752440f;
    const float coef = 0.39894228040143267794f;
    const __m256 vkk = _mm256_set1_ps(kk);
    const __m256 vcoef = _mm256_set1_ps(coef);
    const __m256 half = _mm256_set1_ps(0.5f);
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 sign = _mm256_set1_ps(-0.0f);
    __m256 nan = _mm256_setzero_ps();
    int bad = 0;
    int64_t i = 0;

    for (; i + 8 <= n; i += 8) {
        const __m256 xv = _mm256_loadu_ps(xd + i);
        const __m256 a = _mm256_mul_ps(xv, vkk);
        const __m256 e = mll_erff8(a);
        const __m256 aa = _mm256_mul_ps(a, a);
        const __m256 ex = mll_expf8(_mm256_xor_ps(aa, sign));
        const __m256 term = _mm256_mul_ps(xv, vcoef);
        const __m256 term2 = _mm256_mul_ps(term, ex);
        const __m256 deriv = _mm256_add_ps(_mm256_mul_ps(half, _mm256_add_ps(one, e)), term2);
        const __m256 dx = _mm256_mul_ps(_mm256_loadu_ps(gd + i), deriv);
        _mm256_storeu_ps(od + i, dx);
        nan = _mm256_or_ps(nan, _mm256_cmp_ps(dx, dx, _CMP_UNORD_Q));
    }
    for (; i < n; ++i) {
        float a = xd[i] * kk;
        float e = erff(a);
        float aa = a * a;
        float ex = expf(-aa);
        float term = xd[i] * coef;
        float term2 = term * ex;
        float deriv = 0.5f * (1.0f + e) + term2;
        float dx = gd[i] * deriv;
        od[i] = dx;
        bad |= (int)(dx != dx);
    }
    return bad == 0 && _mm256_movemask_ps(nan) == 0;
}

MLL_API size_t mll_gelu_backward_avx2_workspace(const mll_tensor *grad_x,
                                                const mll_tensor *grad_out, const mll_tensor *x) {
    (void)grad_x;
    (void)grad_out;
    (void)x;
    return 0;
}

MLL_API mll_status mll_gelu_backward_avx2(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                          const mll_tensor *x, void *ws, size_t ws_bytes) {
    const mll_tensor *const in[3] = {grad_x, grad_out, x};
    const mll_tensor *t[3] = {NULL, NULL, NULL};
    mll_tensor snaps[3];
    int64_t n;
    int i;

    for (i = 0; i < 3; ++i) {
        if (in[i] != NULL) {
            snaps[i] = *in[i];
            t[i] = &snaps[i];
        }
    }
    n = fgb_gate(t);
    if (n > 0 && mll_erff8_matches_libm() &&
        fgb_run((float *)t[0]->data, (const float *)t[1]->data, (const float *)t[2]->data, n)) {
        return MLL_OK;
    }
    return mll_gelu_backward(t[0], t[1], t[2], ws, ws_bytes);
}

/*
 * Phép SSE cho attention làn ref trên dữ liệu f32 liền khối theo chiều D.
 * Mọi phần tử đi qua đúng các phép nhân, cộng của đường vô hướng theo đúng thứ
 * tự đó nên trùng bit: tích vô hướng cộng theo d tăng dần, nên không chia làn
 * theo d mà chạy 4 hàng cùng lúc, mỗi làn một hàng; cập nhật từng phần tử thì
 * chia làn theo d.
 */
#ifndef MLL_ATTENTION_SSE_H
#define MLL_ATTENTION_SSE_H

#if defined(__SSE2__)
#include <stdint.h>
#include <xmmintrin.h>

/* t[l] = tổng theo d tăng dần của a[d] * m[(j + l) * step + d], l = 0..3. */
static inline __m128 mll_att_dot4(const float *a, const float *m, int64_t step, int64_t D) {
    const float *r0 = m, *r1 = m + step, *r2 = m + 2 * step, *r3 = m + 3 * step;
    __m128 t = _mm_setzero_ps();
    int64_t d = 0;
    for (; d + 4 <= D; d += 4) {
        __m128 c0 = _mm_loadu_ps(r0 + d), c1 = _mm_loadu_ps(r1 + d);
        __m128 c2 = _mm_loadu_ps(r2 + d), c3 = _mm_loadu_ps(r3 + d);
        _MM_TRANSPOSE4_PS(c0, c1, c2, c3);
        t = _mm_add_ps(t, _mm_mul_ps(_mm_set1_ps(a[d]), c0));
        t = _mm_add_ps(t, _mm_mul_ps(_mm_set1_ps(a[d + 1]), c1));
        t = _mm_add_ps(t, _mm_mul_ps(_mm_set1_ps(a[d + 2]), c2));
        t = _mm_add_ps(t, _mm_mul_ps(_mm_set1_ps(a[d + 3]), c3));
    }
    for (; d < D; ++d) {
        __m128 c = _mm_setr_ps(r0[d], r1[d], r2[d], r3[d]);
        t = _mm_add_ps(t, _mm_mul_ps(_mm_set1_ps(a[d]), c));
    }
    return t;
}

static inline float mll_att_dot1(const float *a, const float *b, int64_t D) {
    float t = 0.0f;
    int64_t d;
    for (d = 0; d < D; ++d) {
        float p = a[d] * b[d];
        t = t + p;
    }
    return t;
}

/* y[d] = y[d] + c * x[d]. */
static inline void mll_att_axpy(float *restrict y, float c, const float *restrict x, int64_t n) {
    const __m128 cc = _mm_set1_ps(c);
    int64_t d = 0;
    for (; d + 4 <= n; d += 4) {
        __m128 w = _mm_mul_ps(cc, _mm_loadu_ps(x + d));
        _mm_storeu_ps(y + d, _mm_add_ps(_mm_loadu_ps(y + d), w));
    }
    for (; d < n; ++d) {
        float w = c * x[d];
        y[d] = y[d] + w;
    }
}

#endif
#endif

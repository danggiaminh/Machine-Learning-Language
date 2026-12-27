/*
 * expf theo lô, trùng từng bit với expf của libm.
 *
 * Cùng thuật toán với expf của glibc (bảng 2^(i/32) và đa thức bậc 3 tính ở
 * double). Kết quả double của hai bên lệch nhau cỡ 2^-52, nên chỉ có thể làm
 * tròn khác sang float khi nằm sát ranh làm tròn: lô nào có phần tử cách ranh
 * dưới 2^-40 (tương đối), hoặc có |x| >= 88, vô cùng hay NaN thì gọi libm cho
 * cả lô. So hết 2^32 giá trị float với libm cho 0 sai khác.
 */
#ifndef MLL_EXPF_H
#define MLL_EXPF_H

#if defined(__SSE2__)
#include <math.h>
#include <stdint.h>

#include <emmintrin.h>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

/* bits(2^(i/32)) - (i << 47). */
static const uint64_t mll_exp2f_tab[32] = {
    0x3ff0000000000000u, 0x3fefd9b0d3158574u, 0x3fefb5586cf9890fu, 0x3fef9301d0125b51u,
    0x3fef72b83c7d517bu, 0x3fef54873168b9aau, 0x3fef387a6e756238u, 0x3fef1e9df51fdee1u,
    0x3fef06fe0a31b715u, 0x3feef1a7373aa9cbu, 0x3feedea64c123422u, 0x3feece086061892du,
    0x3feebfdad5362a27u, 0x3feeb42b569d4f82u, 0x3feeab07dd485429u, 0x3feea47eb03a5585u,
    0x3feea09e667f3bcdu, 0x3fee9f75e8ec5f74u, 0x3feea11473eb0187u, 0x3feea589994cce13u,
    0x3feeace5422aa0dbu, 0x3feeb737b0cdc5e5u, 0x3feec49182a3f090u, 0x3feed503b23e255du,
    0x3feee89f995ad3adu, 0x3feeff76f2fb5e47u, 0x3fef199bdd85529cu, 0x3fef3720dcef9069u,
    0x3fef5818dcfba487u, 0x3fef7c97337b9b5fu, 0x3fefa4afa2a490dau, 0x3fefd0765b6e4540u};

#define MLL_EXPF_INVLN2N 0x1.71547652b82fep+5
#define MLL_EXPF_SHIFT 0x1.8p52
#define MLL_EXPF_C0 (0x1.c6af84b912394p-5 / 32 / 32 / 32)
#define MLL_EXPF_C1 (0x1.ebfce50fac4f3p-3 / 32 / 32)
#define MLL_EXPF_C2 (0x1.62e42ff0c52d6p-1 / 32)
#define MLL_EXPF_GUARD 0x1p-40

/* e^x ở double cho hai phần tử đã biết |x| < 88. */
static inline __m128d mll_expf_pd(__m128d x) {
    const __m128d shift = _mm_set1_pd(MLL_EXPF_SHIFT);
    const __m128d z = _mm_mul_pd(_mm_set1_pd(MLL_EXPF_INVLN2N), x);
    const __m128d sum = _mm_add_pd(z, shift);
    const __m128d r = _mm_sub_pd(z, _mm_sub_pd(sum, shift));
    const __m128i ki = _mm_castpd_si128(sum);
    const uint64_t k0 = (uint64_t)_mm_cvtsi128_si64(ki);
    const uint64_t k1 = (uint64_t)_mm_cvtsi128_si64(_mm_unpackhi_epi64(ki, ki));
    const __m128i s = _mm_add_epi64(
        _mm_set_epi64x((int64_t)mll_exp2f_tab[k1 % 32u], (int64_t)mll_exp2f_tab[k0 % 32u]),
        _mm_slli_epi64(ki, 47));
    const __m128d p = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(MLL_EXPF_C0), r),
                                 _mm_set1_pd(MLL_EXPF_C1));
    const __m128d r2 = _mm_mul_pd(r, r);
    __m128d y = _mm_add_pd(_mm_mul_pd(_mm_set1_pd(MLL_EXPF_C2), r), _mm_set1_pd(1.0));
    y = _mm_add_pd(_mm_mul_pd(p, r2), y);
    return _mm_mul_pd(y, _mm_castsi128_pd(s));
}

static inline __m128 mll_expf4_libm(__m128 x) {
    float v[4];
    int i;
    _mm_storeu_ps(v, x);
    for (i = 0; i < 4; ++i) v[i] = expf(v[i]);
    return _mm_loadu_ps(v);
}

static inline __m128 mll_expf4(__m128 x) {
    const __m128 mag = _mm_andnot_ps(_mm_set1_ps(-0.0f), x);
    __m128d y0, y1;
    __m128 lo, hi, f;
    const __m128d down = _mm_set1_pd(1.0 - MLL_EXPF_GUARD);
    const __m128d up = _mm_set1_pd(1.0 + MLL_EXPF_GUARD);

    if (_mm_movemask_ps(_mm_cmplt_ps(mag, _mm_set1_ps(88.0f))) != 0xf) return mll_expf4_libm(x);
    y0 = mll_expf_pd(_mm_cvtps_pd(x));
    y1 = mll_expf_pd(_mm_cvtps_pd(_mm_movehl_ps(x, x)));
    lo = _mm_movelh_ps(_mm_cvtpd_ps(_mm_mul_pd(y0, down)), _mm_cvtpd_ps(_mm_mul_pd(y1, down)));
    hi = _mm_movelh_ps(_mm_cvtpd_ps(_mm_mul_pd(y0, up)), _mm_cvtpd_ps(_mm_mul_pd(y1, up)));
    if (_mm_movemask_ps(_mm_cmpneq_ps(lo, hi)) != 0) return mll_expf4_libm(x);
    f = _mm_movelh_ps(_mm_cvtpd_ps(y0), _mm_cvtpd_ps(y1));
    return f;
}

#if defined(__AVX2__)
/* e^x ở double cho bốn phần tử đã biết |x| < 88. */
static inline __m256d mll_expf_pd4(__m256d x) {
    const __m256d shift = _mm256_set1_pd(MLL_EXPF_SHIFT);
    const __m256d z = _mm256_mul_pd(_mm256_set1_pd(MLL_EXPF_INVLN2N), x);
    const __m256d sum = _mm256_add_pd(z, shift);
    const __m256d r = _mm256_sub_pd(z, _mm256_sub_pd(sum, shift));
    const __m256i ki = _mm256_castpd_si256(sum);
    const __m256i t = _mm256_i64gather_epi64((const long long *)mll_exp2f_tab,
                                             _mm256_and_si256(ki, _mm256_set1_epi64x(31)), 8);
    const __m256i s = _mm256_add_epi64(t, _mm256_slli_epi64(ki, 47));
    const __m256d p = _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(MLL_EXPF_C0), r),
                                    _mm256_set1_pd(MLL_EXPF_C1));
    const __m256d r2 = _mm256_mul_pd(r, r);
    __m256d y = _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(MLL_EXPF_C2), r), _mm256_set1_pd(1.0));
    y = _mm256_add_pd(_mm256_mul_pd(p, r2), y);
    return _mm256_mul_pd(y, _mm256_castsi256_pd(s));
}

static inline __m256 mll_expf8(__m256 x) {
    const __m256 mag = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
    const __m256d down = _mm256_set1_pd(1.0 - MLL_EXPF_GUARD);
    const __m256d up = _mm256_set1_pd(1.0 + MLL_EXPF_GUARD);
    __m256d y0, y1;
    __m256 lo, hi;

    if (_mm256_movemask_ps(_mm256_cmp_ps(mag, _mm256_set1_ps(88.0f), _CMP_LT_OQ)) == 0xff) {
        y0 = mll_expf_pd4(_mm256_cvtps_pd(_mm256_castps256_ps128(x)));
        y1 = mll_expf_pd4(_mm256_cvtps_pd(_mm256_extractf128_ps(x, 1)));
        lo = _mm256_set_m128(_mm256_cvtpd_ps(_mm256_mul_pd(y1, down)),
                             _mm256_cvtpd_ps(_mm256_mul_pd(y0, down)));
        hi = _mm256_set_m128(_mm256_cvtpd_ps(_mm256_mul_pd(y1, up)),
                             _mm256_cvtpd_ps(_mm256_mul_pd(y0, up)));
        if (_mm256_movemask_ps(_mm256_cmp_ps(lo, hi, _CMP_NEQ_UQ)) == 0) {
            return _mm256_set_m128(_mm256_cvtpd_ps(y1), _mm256_cvtpd_ps(y0));
        }
    }
    {
        float v[8];
        int i;
        _mm256_storeu_ps(v, x);
        for (i = 0; i < 8; ++i) v[i] = expf(v[i]);
        return _mm256_loadu_ps(v);
    }
}
#endif /* __AVX2__ */
#endif /* __SSE2__ */
#endif

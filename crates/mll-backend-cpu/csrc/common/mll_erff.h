/*
 * erff theo lô, trùng từng bit với erff của libm trên máy đang chạy.
 *
 * Cùng thuật toán fdlibm mà glibc 2.39 dùng cho erff, theo đúng thứ tự làm
 * tròn của bản biên dịch có FMA (x86-64-v3): đa thức gộp FMA; x*x, chia và
 * cộng erx làm tròn riêng. Lô có vô cùng hay NaN thì gọi libm cho cả lô. So
 * hết 2^32 giá trị float với libm cho 0 sai khác trên glibc 2.39 có FMA.
 *
 * Bản libm khác (glibc không gộp FMA, hay erff làm tròn đúng) cho bit khác:
 * người gọi phải hỏi mll_erff8_matches_libm trước, sai thì dùng đường vô hướng.
 *
 * Thuật toán và hằng số của erff (ghi dạng mẫu bit):
 * Copyright (C) 1993 by Sun Microsystems, Inc. All rights reserved.
 * Developed at SunPro, a Sun Microsystems, Inc. business.
 * Permission to use, copy, modify, and distribute this software is freely
 * granted, provided that this notice is preserved.
 */
#ifndef MLL_ERFF_H
#define MLL_ERFF_H

#if defined(__AVX2__) && defined(__FMA__)
#include "common/mll_expf.h"

#include <math.h>
#include <stdint.h>

#include <immintrin.h>

/* Tám làn cùng mẫu bit b. */
static inline __m256 mll_erff_bits(uint32_t b) {
    return _mm256_castsi256_ps(_mm256_set1_epi32((int)b));
}

/* p*z + c, làm tròn một lần. */
static inline __m256 mll_erff_step(__m256 p, __m256 z, uint32_t c) {
    return _mm256_fmadd_ps(p, z, mll_erff_bits(c));
}

/* 0.84375 > |x| >= 2^-28: x + x*r(x^2)/s(x^2). */
static inline __m256 mll_erff_small(__m256 x) {
    const __m256 z = _mm256_mul_ps(x, x);
    __m256 r = mll_erff_bits(0xb7c756b1u);
    __m256 s = mll_erff_bits(0xb684e21au);

    r = mll_erff_step(r, z, 0xbbbd1489u);
    r = mll_erff_step(r, z, 0xbce9528fu);
    r = mll_erff_step(r, z, 0xbea66bebu);
    r = mll_erff_step(r, z, 0x3e0375d4u);
    s = mll_erff_step(s, z, 0x390aee49u);
    s = mll_erff_step(s, z, 0x3ba68116u);
    s = mll_erff_step(s, z, 0x3d852a63u);
    s = mll_erff_step(s, z, 0x3ecbbbceu);
    s = mll_erff_step(s, z, 0x3f800000u);
    return _mm256_fmadd_ps(x, _mm256_div_ps(r, s), x);
}

/* |x| < 2^-28: x + efx*x; dưới 2^-119 nhân 16 trước để khỏi hụt số. */
static inline __m256 mll_erff_tiny(__m256 x, __m256i ix) {
    const __m256 plain = _mm256_fmadd_ps(x, mll_erff_bits(0x3e0375d4u), x);
    const __m256 scaled = _mm256_mul_ps(
        _mm256_fmadd_ps(x, mll_erff_bits(0x41800000u),
                        _mm256_mul_ps(x, mll_erff_bits(0x400375d4u))),
        mll_erff_bits(0x3d800000u));
    const __m256 under =
        _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(0x04000000), ix));

    return _mm256_blendv_ps(plain, scaled, under);
}

/* 0.84375 <= |x| < 1.25: +-(erx + p(|x|-1)/q(|x|-1)). */
static inline __m256 mll_erff_mid(__m256 x, __m256 mag) {
    const __m256 s = _mm256_sub_ps(mag, mll_erff_bits(0x3f800000u));
    __m256 p = mll_erff_bits(0xbb0df9c0u);
    __m256 q = mll_erff_bits(0x3c445aa3u);
    __m256 pq, pos, neg;

    p = mll_erff_step(p, s, 0x3d1151b3u);
    p = mll_erff_step(p, s, 0xbde31cc2u);
    p = mll_erff_step(p, s, 0x3ea2fe54u);
    p = mll_erff_step(p, s, 0xbebe9208u);
    p = mll_erff_step(p, s, 0x3ed46805u);
    p = mll_erff_step(p, s, 0xbb1acdc6u);
    q = mll_erff_step(q, s, 0x3c5f6e13u);
    q = mll_erff_step(q, s, 0x3e013307u);
    q = mll_erff_step(q, s, 0x3d931ae7u);
    q = mll_erff_step(q, s, 0x3f0a5785u);
    q = mll_erff_step(q, s, 0x3dd9f331u);
    q = mll_erff_step(q, s, 0x3f800000u);
    pq = _mm256_div_ps(p, q);
    pos = _mm256_add_ps(pq, mll_erff_bits(0x3f58560bu));
    neg = _mm256_sub_ps(mll_erff_bits(0xbf58560bu), pq);
    return _mm256_blendv_ps(pos, neg, x);
}

/*
 * 1.25 <= |x| < 6: 1 - exp(-z*z - 0.5625) * exp((z-|x|)*(z+|x|) + R/S) / |x|,
 * z là |x| cắt 12 bit thấp; R, S đổi bộ hệ số tại 1/0.35. Làn ngoài miền phải
 * được người gọi thay bằng một giá trị trong miền.
 */
static inline __m256 mll_erff_tail(__m256 x, __m256 mag) {
    const __m256 one = mll_erff_bits(0x3f800000u);
    const __m256 sq = _mm256_div_ps(one, _mm256_mul_ps(mag, mag));
    const __m256 upper = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_castps_si256(mag),
                                                                _mm256_set1_epi32(0x4036db6d)));
    const int high = _mm256_movemask_ps(upper);
    __m256 r = _mm256_setzero_ps();
    __m256 s = one;
    __m256 z, e1, e2, y;

    if (high != 0xff) {
        r = mll_erff_bits(0xc11d077eu);
        r = mll_erff_step(r, sq, 0xc2a2932bu);
        r = mll_erff_step(r, sq, 0xc3389ae7u);
        r = mll_erff_step(r, sq, 0xc322658cu);
        r = mll_erff_step(r, sq, 0xc2798057u);
        r = mll_erff_step(r, sq, 0xc128f022u);
        r = mll_erff_step(r, sq, 0xbf31a0b7u);
        r = mll_erff_step(r, sq, 0xbc21a093u);
        s = mll_erff_bits(0xbd777f97u);
        s = mll_erff_step(s, sq, 0x40d23f7cu);
        s = mll_erff_step(s, sq, 0x42d9451fu);
        s = mll_erff_step(s, sq, 0x43d6810bu);
        s = mll_erff_step(s, sq, 0x442158c9u);
        s = mll_erff_step(s, sq, 0x43d9486fu);
        s = mll_erff_step(s, sq, 0x4309a863u);
        s = mll_erff_step(s, sq, 0x419d35ceu);
        s = mll_erff_step(s, sq, 0x3f800000u);
    }
    if (high != 0) {
        __m256 rb = mll_erff_bits(0xc3f1c275u);
        __m256 sb = mll_erff_bits(0xc1b38712u);
        rb = mll_erff_step(rb, sq, 0xc480230bu);
        rb = mll_erff_step(rb, sq, 0xc41f6441u);
        rb = mll_erff_step(rb, sq, 0xc320a2eau);
        rb = mll_erff_step(rb, sq, 0xc18e104bu);
        rb = mll_erff_step(rb, sq, 0xbf4c9dd4u);
        rb = mll_erff_step(rb, sq, 0xbc21a092u);
        sb = mll_erff_step(sb, sq, 0x43ed43a7u);
        sb = mll_erff_step(sb, sq, 0x451f90ceu);
        sb = mll_erff_step(sb, sq, 0x4547fdbbu);
        sb = mll_erff_step(sb, sq, 0x44c01759u);
        sb = mll_erff_step(sb, sq, 0x43a2e571u);
        sb = mll_erff_step(sb, sq, 0x41f2b459u);
        sb = mll_erff_step(sb, sq, 0x3f800000u);
        r = _mm256_blendv_ps(r, rb, upper);
        s = _mm256_blendv_ps(s, sb, upper);
    }
    z = _mm256_and_ps(mag, mll_erff_bits(0xfffff000u));
    e1 = mll_expf8(_mm256_fnmadd_ps(z, z, mll_erff_bits(0xbf100000u)));
    e2 = mll_expf8(_mm256_fmadd_ps(_mm256_sub_ps(z, mag), _mm256_add_ps(mag, z),
                                   _mm256_div_ps(r, s)));
    y = _mm256_div_ps(_mm256_mul_ps(e2, e1), mag);
    return _mm256_blendv_ps(_mm256_sub_ps(one, y), _mm256_sub_ps(y, one), x);
}

/* erff của tám phần tử. */
static inline __m256 mll_erff8(__m256 x) {
    const __m256i ix = _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(0x7fffffff));
    const __m256 mag = _mm256_castsi256_ps(ix);
    __m256i lt_tiny, lt_small, lt_mid, lt_big;
    __m256 big, y;
    int tiny, small, mid, tail;

    if (_mm256_movemask_ps(_mm256_castsi256_ps(
            _mm256_cmpgt_epi32(ix, _mm256_set1_epi32(0x7f7fffff)))) != 0) {
        float v[8];
        int i;
        _mm256_storeu_ps(v, x);
        for (i = 0; i < 8; ++i) v[i] = erff(v[i]);
        return _mm256_loadu_ps(v);
    }
    lt_tiny = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x31800000), ix);
    lt_small = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x3f580000), ix);
    lt_mid = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x3fa00000), ix);
    lt_big = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x40c00000), ix);
    tiny = _mm256_movemask_ps(_mm256_castsi256_ps(lt_tiny));
    small = _mm256_movemask_ps(_mm256_castsi256_ps(lt_small));
    mid = _mm256_movemask_ps(_mm256_castsi256_ps(lt_mid));
    tail = _mm256_movemask_ps(_mm256_castsi256_ps(lt_big));

    /* |x| >= 6: +-1. Rồi các miền dưới đè lên làn của chúng. */
    big = _mm256_or_ps(mll_erff_bits(0x3f800000u), _mm256_and_ps(x, mll_erff_bits(0x80000000u)));
    y = big;
    if ((tail & ~mid) != 0) {
        const __m256 in = _mm256_castsi256_ps(_mm256_andnot_si256(lt_mid, lt_big));
        const __m256 safe = _mm256_blendv_ps(mll_erff_bits(0x40000000u), mag, in);
        y = _mm256_blendv_ps(y, mll_erff_tail(x, safe), in);
    }
    if ((mid & ~small) != 0) {
        y = _mm256_blendv_ps(y, mll_erff_mid(x, mag),
                             _mm256_castsi256_ps(_mm256_andnot_si256(lt_small, lt_mid)));
    }
    if (small != 0) {
        y = _mm256_blendv_ps(y, mll_erff_small(x), _mm256_castsi256_ps(lt_small));
    }
    if (tiny != 0) {
        y = _mm256_blendv_ps(y, mll_erff_tiny(x, ix), _mm256_castsi256_ps(lt_tiny));
    }
    return y;
}

/*
 * 1 khi mll_erff8 cho đúng bit của erff libm trên tám giá trị thăm dò. Ở mỗi
 * giá trị, erff của glibc 2.39 có FMA khác bản không FMA và khác bản làm tròn
 * đúng (tìm ở |x| < 1.25 và dưới 2.86; lớn hơn thì erff quá sát 1 nên không có
 * giá trị phân biệt), nên libm khác thuật toán bị phát hiện.
 */
static inline int mll_erff8_matches_libm(void) {
    static const uint32_t probe[8] = {0x3e000733u, 0x3f000918u, 0x3f583327u, 0x3f900bbfu,
                                      0x3fa0fea0u, 0x3fe0831au, 0xbf000918u, 0xbfa0fea0u};
    /* volatile: không để trình biên dịch tính sẵn erff lúc dịch. */
    float x[8], want[8], got[8];
    int i;

    for (i = 0; i < 8; ++i) {
        volatile uint32_t bits = probe[i];
        uint32_t b = bits;
        __builtin_memcpy(&x[i], &b, sizeof b);
        want[i] = erff(x[i]);
    }
    _mm256_storeu_ps(got, mll_erff8(_mm256_loadu_ps(x)));
    return __builtin_memcmp(got, want, sizeof got) == 0;
}
#endif /* __AVX2__ && __FMA__ */
#endif

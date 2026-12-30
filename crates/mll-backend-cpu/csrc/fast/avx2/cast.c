/*
 * fast/avx2/cast.c: mll_cast_avx2 — đường nhanh của g1/cast.c. Cùng thứ tự kiểm
 * và mã lỗi (thân kiểm chép nguyên văn); chỉ cv_row thêm đường vec8 cho các
 * cặp float->float unit-stride có ngữ nghĩa trùng RNE một lần của ref. Mọi
 * cặp khác (int/bool, f64->f16 hai-lần-làm-tròn, f16<->bf16 qua f32, hàng
 * không unit-stride) giữ đường scalar nguyên văn của ref. Workspace vẫn 0.
 */
#include "g1/cast.h"

#include <float.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__) && defined(__F16C__))
#error "fast/avx2/cast.c needs AVX2+FMA+F16C"
#endif
#if defined(__FAST_MATH__)
#error "fast/avx2/cast.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/avx2/cast.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/avx2/cast.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/avx2/cast.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/avx2/cast.c needs IEEE 754 binary32 float and binary64 double"
#endif

enum { CV_K_FLOAT = 0, CV_K_INT = 1, CV_K_BOOL = 2 };

enum { CV_ZERO = 0, CV_FIN = 1, CV_INF = 2, CV_NAN = 3 };

/*
 * Giá trị chính xác của một phần tử, chưa làm tròn.
 * - CV_FIN: (-1)^neg * sig * 2^ex với sig > 0 (số thực khác 0, số nguyên khác 0, bool true).
 * - CV_ZERO: ±0; neg là bit dấu (số nguyên và bool luôn neg = 0).
 * - CV_INF: ±inf.
 * - CV_NAN: sig là trường định trị NaN của nguồn, dồn trái (bit cao nhất của trường ở bit 63).
 */
typedef struct cv_val {
    int32_t cls;
    uint32_t neg;
    int32_t ex;
    uint64_t sig;
} cv_val;

/*
 * Tham số đổi kiểu, tính một lần mỗi lời gọi. Số thực: mb là số bit định trị lưu (không kể bit
 * ẩn), eb là số bit mũ: f64 (52, 11), f32 (23, 8), bf16 (7, 8), f16 (10, 5). Số nguyên: bits là
 * độ rộng: i64 64, i32 32, i8 8 (bool ghi 8 cho đủ, không dùng).
 */
typedef struct cv_conv {
    int32_t idt;
    int32_t odt;
    int32_t copy; /* 1: cùng dtype khác bool, sao chép từng bit (cast.h, Quyết định (5)) */
    int32_t ikind;
    int32_t imb;
    int32_t ieb;
    int32_t ibits;
    int32_t okind;
    int32_t omb;
    int32_t oeb;
    int32_t obits;
    size_t isz;
    size_t osz;
} cv_conv;

/*
 * Kế hoạch duyệt (như sa_iter của scale_axpy.c): các chiều của out sau khi bỏ chiều kích thước 1
 * và gộp chiều liền kề. so là stride của out, si là stride của in, theo phần tử.
 */
typedef struct cv_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t si[MLL_MAX_DIMS];
} cv_iter;

/* ---- Bit, đọc và ghi một phần tử ---- */

/* Vị trí bit cao nhất của v (0..63). Chỉ gọi với v > 0; trả 0 khi v = 0. */
static int32_t cv_msb(uint64_t v) {
    int32_t r = 0;
    if ((v >> 32) != 0u) {
        v >>= 32;
        r += 32;
    }
    if ((v >> 16) != 0u) {
        v >>= 16;
        r += 16;
    }
    if ((v >> 8) != 0u) {
        v >>= 8;
        r += 8;
    }
    if ((v >> 4) != 0u) {
        v >>= 4;
        r += 4;
    }
    if ((v >> 2) != 0u) {
        v >>= 2;
        r += 2;
    }
    if ((v >> 1) != 0u) {
        r += 1;
    }
    return r;
}

/* Đọc một phần tử sz byte (8, 4, 2 hoặc 1) tại p, mở rộng không dấu lên 64 bit. */
static uint64_t cv_load(const unsigned char *p, size_t sz) {
    switch (sz) {
    case 8: {
        uint64_t u;
        memcpy(&u, p, sizeof u);
        return u;
    }
    case 4: {
        uint32_t u;
        memcpy(&u, p, sizeof u);
        return u;
    }
    case 2: {
        uint16_t u;
        memcpy(&u, p, sizeof u);
        return u;
    }
    default:
        return *p; /* sz == 1: i8, bool */
    }
}

/* Ghi sz byte (8, 4, 2 hoặc 1) tại p: giá trị là các bit thấp của bits, đổi qua kiểu không dấu. */
static void cv_store(unsigned char *p, size_t sz, uint64_t bits) {
    switch (sz) {
    case 8: {
        uint64_t u = bits;
        memcpy(p, &u, sizeof u);
        break;
    }
    case 4: {
        uint32_t u = (uint32_t)bits;
        memcpy(p, &u, sizeof u);
        break;
    }
    case 2: {
        uint16_t u = (uint16_t)bits;
        memcpy(p, &u, sizeof u);
        break;
    }
    default:
        *p = (unsigned char)bits;
        break;
    }
}

/* ---- Giải mã: mẫu bit nguồn -> giá trị chính xác ---- */

/* Số thực IEEE có mb bit định trị lưu và eb bit mũ; bit dấu ở vị trí mb + eb. */
static void cv_dec_float(uint64_t raw, int32_t mb, int32_t eb, cv_val *v) {
    uint64_t emask = ((uint64_t)1 << eb) - 1u;
    uint64_t m = raw & (((uint64_t)1 << mb) - 1u);
    uint64_t e = (raw >> mb) & emask;
    int32_t bias = (1 << (eb - 1)) - 1;

    v->neg = (uint32_t)((raw >> (mb + eb)) & 1u);
    v->ex = 0;
    v->sig = 0u;
    if (e == emask) {
        v->cls = (m != 0u) ? CV_NAN : CV_INF;
        v->sig = m << (64 - mb); /* NaN: trường định trị dồn trái; inf: 0 */
    } else if (e == 0u) {
        v->cls = (m != 0u) ? CV_FIN : CV_ZERO; /* subnormal hoặc ±0 */
        v->sig = m;
        v->ex = 1 - bias - mb;
    } else {
        v->cls = CV_FIN;
        v->sig = m | ((uint64_t)1 << mb);
        v->ex = (int32_t)e - bias - mb;
    }
}

/* Số nguyên bù hai nbits bit (raw mở rộng không dấu): mở rộng dấu, tách dấu và trị tuyệt đối. */
static void cv_dec_int(uint64_t raw, int32_t nbits, cv_val *v) {
    uint64_t sb = (uint64_t)1 << (nbits - 1);
    uint64_t x = (raw ^ sb) - sb; /* giá trị mod 2^64: mở rộng dấu, không có số có dấu */

    v->neg = (uint32_t)(x >> 63);
    v->sig = (v->neg != 0u) ? (0u - x) : x; /* |giá trị|; -2^63 cho 2^63, đúng */
    v->ex = 0;
    v->cls = (x != 0u) ? CV_FIN : CV_ZERO;
}

/* bool: byte khác 0 là true (cast.h, Quyết định (5)). */
static void cv_dec_bool(uint64_t raw, cv_val *v) {
    v->neg = 0u;
    v->ex = 0;
    v->sig = (raw != 0u) ? 1u : 0u;
    v->cls = (raw != 0u) ? CV_FIN : CV_ZERO;
}

/* ---- Mã hóa: giá trị chính xác -> mẫu bit đích ---- */

/*
 * Quyết định (1) của cast.h: làm tròn RNE đúng một lần |x| = sig * 2^ex (sig > 0) về số thực có mb
 * bit định trị lưu, eb bit mũ (p = mb + 1, emax = bias, emin = 1 - bias). Trả mẫu bit trị tuyệt đối
 * (chưa có bit dấu); tràn trả mẫu của inf.
 * - e: 2^e <= |x| < 2^(e+1). e > emax: |x| >= 2^(emax+1), trên ngưỡng tràn, ra inf ngay.
 * - q = max(e, emin) - mb: lũy thừa của ulp đích tại |x|; qmin = emin - mb (vùng subnormal).
 * - s = q - ex. s <= 0: m = sig << -s chính xác, vì bit cao nhất của m ở vị trí e - q <= mb.
 *   0 < s < 64: m = sig >> s, phần dư so với nửa 2^(s-1). s == 64: sig < 2^64 nên m là 0 hoặc 1 (lớn
 *   hơn nửa 2^63 mới lên 1; bằng nửa là hòa, 0 chẵn). s > 64: |x| / 2^q < 1/2, m = 0.
 * - Mẫu bit = ((q - qmin) << mb) + m: đúng cho subnormal và số thường; m = 2^(mb+1) (nhớ) tự tăng
 *   trường mũ; >= mẫu của inf nghĩa là tràn do làm tròn. e <= emax nên mẫu bit <= mẫu của inf, không
 *   tràn uint64_t.
 */
static uint64_t cv_round(uint64_t sig, int32_t ex, int32_t mb, int32_t eb) {
    int32_t bias = (1 << (eb - 1)) - 1;
    int32_t emin = 1 - bias;
    int32_t qmin = emin - mb;
    uint64_t infb = (((uint64_t)1 << eb) - 1u) << mb;
    int32_t e = cv_msb(sig) + ex;
    int32_t q;
    int32_t s;
    uint64_t m;
    uint64_t r;

    if (e > bias) {
        return infb;
    }
    q = ((e > emin) ? e : emin) - mb;
    s = q - ex;
    if (s <= 0) {
        m = sig << (-s);
    } else if (s < 64) {
        uint64_t rem = sig & (((uint64_t)1 << s) - 1u);
        uint64_t half = (uint64_t)1 << (s - 1);
        m = sig >> s;
        if (rem > half || (rem == half && (m & 1u) != 0u)) {
            m += 1u;
        }
    } else if (s == 64) {
        m = (sig > ((uint64_t)1 << 63)) ? 1u : 0u;
    } else {
        m = 0u;
    }
    r = ((uint64_t)(q - qmin) << mb) + m;
    return (r >= infb) ? infb : r;
}

/* Giá trị chính xác -> mẫu bit số thực (mb, eb). NaN theo Quyết định (4) của cast.h. */
static uint64_t cv_enc_float(const cv_val *v, int32_t mb, int32_t eb) {
    uint64_t sbit = (uint64_t)v->neg << (mb + eb);
    uint64_t infb = (((uint64_t)1 << eb) - 1u) << mb;

    switch (v->cls) {
    case CV_ZERO:
        return sbit;
    case CV_INF:
        return sbit | infb;
    case CV_NAN:
        /* bit cao của trường nguồn, cộng bit quiet: luôn khác 0, nên luôn là NaN */
        return sbit | infb | ((uint64_t)1 << (mb - 1)) | (v->sig >> (64 - mb));
    default:
        return sbit | cv_round(v->sig, v->ex, mb, eb);
    }
}

/*
 * Số thực -> số nguyên nbits bit (64, 32, 8), cắt về 0. Trả 1 và *bits = trunc(x) mod 2^64 (bù hai,
 * cv_store giữ nbits bit thấp) khi trunc(x) thuộc [-2^(nbits-1), 2^(nbits-1) - 1]; trả 0 và
 * *bits = 0 khi x là NaN, ±inf hoặc trunc(x) ngoài khoảng. Chỉ số học số nguyên.
 * - e > 63: |x| >= 2^64, ngoài mọi khoảng.
 * - ex >= 0: t = sig << ex, bit cao nhất ở vị trí e <= 63, không mất bit.
 * - ex < 0: t = sig >> -ex (0 khi -ex >= 64).
 */
static int cv_trunc(const cv_val *v, int32_t nbits, uint64_t *bits) {
    uint64_t t;
    uint64_t lim;
    int32_t e;

    *bits = 0u;
    if (v->cls == CV_ZERO) {
        return 1; /* ±0 -> 0 */
    }
    if (v->cls != CV_FIN) {
        return 0; /* NaN, ±inf */
    }
    e = cv_msb(v->sig) + v->ex;
    if (e > 63) {
        return 0;
    }
    if (v->ex >= 0) {
        t = v->sig << v->ex;
    } else if (v->ex > -64) {
        t = v->sig >> (-v->ex);
    } else {
        t = 0u;
    }
    lim = ((uint64_t)1 << (nbits - 1)) - ((v->neg != 0u) ? 0u : 1u);
    if (t > lim) {
        return 0;
    }
    *bits = (v->neg != 0u) ? (0u - t) : t;
    return 1;
}

/* ---- Một phần tử, một hàng, duyệt ---- */

/*
 * Đổi một phần tử: raw là mẫu bit nguồn (mở rộng không dấu); trả mẫu bit đích (osz byte thấp có
 * nghĩa). Số thực sang số nguyên ngoài miền: trả 0 và gán *bad = 1 (bước 9 đã loại; Quyết định (7)).
 */
static uint64_t cv_elem(const cv_conv *c, uint64_t raw, int *bad) {
    cv_val v = {CV_ZERO, 0u, 0, 0u};
    uint64_t bits = 0u;

    if (c->copy != 0) {
        return raw;
    }
    switch (c->ikind) {
    case CV_K_FLOAT:
        cv_dec_float(raw, c->imb, c->ieb, &v);
        break;
    case CV_K_INT:
        cv_dec_int(raw, c->ibits, &v);
        break;
    default:
        cv_dec_bool(raw, &v);
        break;
    }
    switch (c->okind) {
    case CV_K_FLOAT:
        return cv_enc_float(&v, c->omb, c->oeb);
    case CV_K_INT:
        if (c->ikind != CV_K_FLOAT) {
            /* số nguyên, bool: giá trị mod 2^64; cv_store giữ obits bit thấp (quấn vòng bù hai) */
            return (v.neg != 0u) ? (0u - v.sig) : v.sig;
        }
        if (!cv_trunc(&v, c->obits, &bits)) {
            *bad = 1;
        }
        return bits;
    default:
        return (v.cls != CV_ZERO) ? 1u : 0u; /* bool: x != 0 */
    }
}

/*
 * Một hàng của bước 10: n phần tử bắt đầu ở o (out) và ip (in); so, si là stride theo phần tử. Trả
 * số phần tử xấu (0 khi bước 9 đã qua). Offset byte i * so * osz <= (span - 1) * osz của out đã
 * kiểm không tràn ở bước 5; tương tự cho in. out không giao in (bước 6).
 *
 * row_copy != 0 (kiểm một lần ở cv_walk): cùng dtype khác bool (c->copy) và so == si == 1 theo
 * phần tử, tức stride byte của hàng bằng esz ở cả hai phía (isz == osz khi copy), nên cả hàng là
 * một khối liên tục và memcpy một lần nặng bằng n lần cv_load/cv_store của nhánh copy (cv_elem
 * trả nguyên mẫu bit), kết quả từng bit như nhau; nd == 1 thì đó là memcpy toàn bộ buffer.
 * memcpy hợp lệ vì khoảng byte của out không giao của in (bước 6); n * osz không tràn size_t vì
 * n <= span của cả hai phía, đã kiểm ở bước 5. Hàng strided đi đường cũ từng phần tử.
 */

/* 8 phần tử bf16 hoặc f16 mở rộng về f32, cùng mẫu bit với đường scalar. NaN phải bật bit quiet
 * (cast.h, Quyết định (4)): _mm256_cvtph_ps tự bật, còn dịch 16 bit của bf16 giữ nguyên NaN báo
 * hiệu nên OR thêm 0x00400000 vào các làn NaN. */
static __m256 cv_widen8(const unsigned char *p, int32_t dt) {
    const uint16_t *h = (const uint16_t *)p;
    if (dt == MLL_BF16) {
        __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)h));
        __m256i bits = _mm256_slli_epi32(v, 16);
        __m256i isnan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7FFFFFFF)),
                                           _mm256_set1_epi32(0x7F800000));
        __m256i quiet = _mm256_and_si256(isnan, _mm256_set1_epi32(0x00400000));
        return _mm256_castsi256_ps(_mm256_or_si256(bits, quiet));
    }
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)h));
}
/* 8 phần tử f32 về bf16, RNE một lần, cùng kết quả với mll_f32_to_bf16. Làn NaN lấy
 * (b >> 16) | 0x40 qua blend (cast.h, Quyết định (4)): cộng bias làm tròn vào NaN
 * payload cao nhớ tràn qua mũ và dấu, ra số hữu hạn. Mọi làn sau dịch nằm trong
 * [0, 0xFFFF] nên packus không bão hoà. */
static void cv_narrow8_bf16(unsigned char *p, __m256 v) {
    __m256i bits = _mm256_castps_si256(v);
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    __m256i rne = _mm256_srli_epi32(
        _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb)), 16);
    __m256i quiet = _mm256_or_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(0x40));
    __m256i isnan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7FFFFFFF)),
                                      _mm256_set1_epi32(0x7F800000));
    __m256i h = _mm256_blendv_epi8(rne, quiet, isnan);
    _mm_storeu_si128((__m128i *)p,
                     _mm_packus_epi32(_mm256_castsi256_si128(h), _mm256_extractf128_si256(h, 1)));
}
static int cv_row_vec8(const cv_conv *c, unsigned char *o, const unsigned char *ip,
                       int64_t n, int32_t idt, int32_t odt) {
    int64_t v = 0;
    (void)c;
    if (idt == MLL_F16 && odt == MLL_F32) {
        for (; v + 8 <= n; v += 8)
            _mm256_storeu_ps((float *)o + v, cv_widen8(ip + v * 2, idt));
        for (; v < n; ++v) { uint64_t b = cv_elem(c, cv_load(ip + v * 2, 2), &(int){0});
            cv_store(o + v * 4, 4, b); }
        return 1;
    }
    if (idt == MLL_BF16 && odt == MLL_F32) {
        for (; v + 8 <= n; v += 8)
            _mm256_storeu_ps((float *)o + v, cv_widen8(ip + v * 2, idt));
        for (; v < n; ++v) { int b = 0; uint64_t x = cv_elem(c, cv_load(ip + v * 2, 2), &b);
            cv_store(o + v * 4, 4, x); }
        return 1;
    }
    if (idt == MLL_F32 && odt == MLL_F16) {
        for (; v + 8 <= n; v += 8)
            _mm_storeu_si128((__m128i *)(o + v * 2),
                _mm256_cvtps_ph(_mm256_loadu_ps((const float *)ip + v), _MM_FROUND_TO_NEAREST_INT));
        for (; v < n; ++v) { int b = 0; uint64_t x = cv_elem(c, cv_load(ip + v * 4, 4), &b);
            cv_store(o + v * 2, 2, x); }
        return 1;
    }
    if (idt == MLL_F32 && odt == MLL_BF16) {
        for (; v + 8 <= n; v += 8)
            cv_narrow8_bf16(o + v * 2, _mm256_loadu_ps((const float *)ip + v));
        for (; v < n; ++v) { int b = 0; uint64_t x = cv_elem(c, cv_load(ip + v * 4, 4), &b);
            cv_store(o + v * 2, 2, x); }
        return 1;
    }
    if (idt == MLL_F32 && odt == MLL_F64) {
        for (; v + 4 <= n; v += 4) {
            __m128 a = _mm_loadu_ps((const float *)ip + v);
            _mm256_storeu_pd((double *)o + v, _mm256_cvtps_pd(a));
        }
        for (; v < n; ++v) { int b = 0; uint64_t x = cv_elem(c, cv_load(ip + v * 4, 4), &b);
            cv_store(o + v * 8, 8, x); }
        return 1;
    }
    if (idt == MLL_F64 && odt == MLL_F32) {
        for (; v + 4 <= n; v += 4) {
            __m256d a = _mm256_loadu_pd((const double *)ip + v);
            _mm_storeu_ps((float *)o + v, _mm256_cvtpd_ps(a));
        }
        for (; v < n; ++v) { int b = 0; uint64_t x = cv_elem(c, cv_load(ip + v * 8, 8), &b);
            cv_store(o + v * 4, 4, x); }
        return 1;
    }
    return 0;
}

static int64_t cv_row(const cv_conv *c, unsigned char *o, const unsigned char *ip, int64_t n,
                      int64_t so, int64_t si, int row_copy) {
    int64_t sob = so * (int64_t)c->osz;
    int64_t sib = si * (int64_t)c->isz;
    int64_t bad = 0;
    int64_t i;

    if (row_copy != 0) {
        memcpy(o, ip, (size_t)n * c->osz);
        return 0;
    }
    if (so == 1 && si == 1 && cv_row_vec8(c, o, ip, n, c->idt, c->odt) != 0) {
        return 0;
    }
    for (i = 0; i < n; ++i) {
        int b = 0;
        uint64_t bits = cv_elem(c, cv_load(ip + i * sib, c->isz), &b);
        cv_store(o + i * sob, c->osz, bits);
        bad += b;
    }
    return bad;
}

/* Bước 9, một hàng của in (số thực, đích số nguyên): 1 ở phần tử xấu đầu tiên, 0 nếu không có. */
static int cv_scan_row(const cv_conv *c, const unsigned char *ip, int64_t n, int64_t si) {
    int64_t sib = si * (int64_t)c->isz;
    int64_t i;

    for (i = 0; i < n; ++i) {
        cv_val v = {CV_ZERO, 0u, 0, 0u};
        uint64_t bits = 0u;
        cv_dec_float(cv_load(ip + i * sib, c->isz), c->imb, c->ieb, &v);
        if (!cv_trunc(&v, c->obits, &bits)) {
            return 1;
        }
    }
    return 0;
}

/*
 * Duyệt theo kế hoạch it, thứ tự hàng của out, chiều cuối là vòng trong (như sa_run của
 * scale_axpy.c). scan != 0 (bước 9): chỉ đọc in, od không dùng (được là NULL); trả 1 ở phần tử xấu
 * đầu tiên, 0 nếu không có. scan == 0 (bước 10): đổi và ghi mọi phần tử; trả tổng số phần tử xấu.
 * Hai chế độ dùng cùng vòng lặp và cùng kế hoạch, nên cùng tập offset (Quyết định (6)). Offset của mỗi
 * tensor luôn nằm trong [0, span) đã kiểm ở bước 5 (mỗi lần lùi về 0 trừ đúng stride * chỉ số hiện
 * tại), nên không có tràn số và không tạo con trỏ ra ngoài vùng.
 */
static int64_t cv_walk(const cv_conv *c, const cv_iter *it, unsigned char *od,
                       const unsigned char *id, int scan) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t oi = 0;
    int64_t bad = 0;
    int32_t last = it->nd - 1;
    int32_t d;
    int row_copy;

    /*
     * Kiểm fast-path một lần mỗi lời gọi, dùng cho bước 10: c->copy (cùng dtype khác bool) và
     * chiều cuối liên tục ở cả hai phía (stride theo phần tử 1, tức stride byte bằng esz vì khi
     * copy isz == osz). Mọi hàng cùng dùng so/si của chiều cuối nên một lần kiểm là đủ; chế độ
     * quét (scan, số thực sang số nguyên) luôn có c->copy == 0 nên không bao giờ bật.
     */
    row_copy = (c->copy != 0 && it->so[last] == 1 && it->si[last] == 1) ? 1 : 0;
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (;;) {
        const unsigned char *ip = id + oi * (int64_t)c->isz;
        if (scan != 0) {
            if (cv_scan_row(c, ip, it->shape[last], it->si[last]) != 0) {
                return 1;
            }
        } else {
            bad += cv_row(c, od + oo * (int64_t)c->osz, ip, it->shape[last], it->so[last],
                          it->si[last], row_copy);
        }
        d = last - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                oi += it->si[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            oi -= it->si[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) {
            break;
        }
    }
    return bad;
}

/* ---- Kiểm và lập kế hoạch ---- */

/* Lớp và tham số của dtype. Trả 0 khi mã sai (đã chặn ở bước 1). */
static int cv_kind(int32_t dtype, int32_t *kind, int32_t *mb, int32_t *eb, int32_t *nbits) {
    *kind = CV_K_BOOL;
    *mb = 0;
    *eb = 0;
    *nbits = 8;
    switch (dtype) {
    case MLL_F64:
        *kind = CV_K_FLOAT;
        *mb = 52;
        *eb = 11;
        return 1;
    case MLL_F32:
        *kind = CV_K_FLOAT;
        *mb = 23;
        *eb = 8;
        return 1;
    case MLL_BF16:
        *kind = CV_K_FLOAT;
        *mb = 7;
        *eb = 8;
        return 1;
    case MLL_F16:
        *kind = CV_K_FLOAT;
        *mb = 10;
        *eb = 5;
        return 1;
    case MLL_I64:
        *kind = CV_K_INT;
        *nbits = 64;
        return 1;
    case MLL_I32:
        *kind = CV_K_INT;
        *nbits = 32;
        return 1;
    case MLL_I8:
        *kind = CV_K_INT;
        *nbits = 8;
        return 1;
    case MLL_BOOL:
        return 1;
    default:
        return 0;
    }
}

/* Tham số đổi kiểu từ in (idt) sang out (odt); MLL_E_INVARIANT khi mã sai (đã kiểm ở bước 1). */
static mll_status cv_make_conv(cv_conv *c, int32_t odt, int32_t idt) {
    if (!cv_kind(idt, &c->ikind, &c->imb, &c->ieb, &c->ibits) ||
        !cv_kind(odt, &c->okind, &c->omb, &c->oeb, &c->obits)) {
        return MLL_E_INVARIANT;
    }
    c->idt = idt;
    c->odt = odt;
    c->isz = mll_dtype_size(idt);
    c->osz = mll_dtype_size(odt);
    c->copy = (idt == odt && idt != MLL_BOOL) ? 1 : 0;
    return MLL_OK;
}

/*
 * Bước 7 (chép sa_check_dst_layout của scale_axpy.c): chiều kích thước lớn hơn 1 của out có stride
 * khác 0, và out không tự chồng. Điều kiện lồng nhau (như bin_check_out_layout của binary.c): sắp
 * theo stride tăng dần, stride[k] > reach[k] với reach[k] = tổng stride[j] * (shape[j] - 1), j < k.
 * Khi đúng với mọi k, hai bộ chỉ số khác nhau cho offset khác nhau.
 */
static mll_status cv_check_out_layout(const mll_tensor *t) {
    int64_t st[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
    }
    for (i = 0; i < MLL_MAX_DIMS; ++i) {
        st[i] = 0;
        sh[i] = 0;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] > 1) {
            if (t->stride[i] == 0) {
                return MLL_E_LAYOUT;
            }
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
        if (st[i] <= reach) {
            return MLL_E_LAYOUT;
        }
        /* reach <= span - 1 đã kiểm ở bước 5; giữ để không bao giờ tràn số có dấu. */
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Bước 8: data căn theo kích thước phần tử của dtype của chính tensor đó. */
static int cv_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi v == u * n (v, u >= 0, n >= 1); so bằng phép chia nên không tràn số. */
static int cv_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/*
 * Lập kế hoạch duyệt (bước 9 khi cần quét, và bước 10; thuần, cùng đầu vào cho cùng kết quả). Bỏ
 * chiều kích thước 1: ở đó out và in chỉ có chỉ số 0. Gộp chiều u (ngoài) với chiều v (trong, ngay
 * sau u) khi stride[u] == stride[v] * shape[v] với cả out và in: i * stride[u] + j * stride[v]
 * = (i * shape[v] + j) * stride[v], nên thứ tự và offset giữ nguyên với cả hai tensor.
 * Kiểm lại bất biến của bước 1, 2, 3 (phòng thủ): sai thì MLL_E_INVARIANT, chưa ghi gì.
 */
static mll_status cv_plan(cv_iter *it, const mll_tensor *out, const mll_tensor *in) {
    int32_t nd = out->ndim;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;

    it->nd = 0;
    if (nd < 0 || nd > MLL_MAX_DIMS || in->ndim != nd) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1, 2 */
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->si[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        if (in->shape[d] != out->shape[d]) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 2 */
        }
        if (out->stride[d] < 0 || in->stride[d] < 0) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
        }
        if (out->shape[d] == 1) {
            continue;
        }
        if (out->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 3 */
        }
        it->shape[n] = out->shape[d];
        it->so[n] = out->stride[d];
        it->si[n] = in->stride[d];
        ++n;
    }
    if (n == 0) {
        n = 1; /* numel = 1: một chiều kích thước 1, mọi stride 0 */
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        if (cv_eq_mul(it->so[w], it->so[r], len) && cv_eq_mul(it->si[w], it->si[r], len) &&
            it->shape[w] <= INT64_MAX / len) {
            it->shape[w] *= len;
        } else {
            ++w;
            it->shape[w] = len;
        }
        it->so[w] = it->so[r];
        it->si[w] = it->si[r];
    }
    it->nd = w + 1;
    return MLL_OK;
}

/* Thân của mll_cast. Thứ tự kiểm đúng như cast.h. */
static mll_status cv_exec(const mll_tensor *out, const mll_tensor *in) {
    mll_status st;
    uintptr_t olo = 0u;
    uintptr_t ohi = 0u;
    uintptr_t ilo = 0u;
    uintptr_t ihi = 0u;
    cv_conv c;
    cv_iter it;
    int32_t d;

    /* 1: theo thứ tự tham số, out rồi in. */
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(in);
    if (st != MLL_OK) {
        return st;
    }
    /* 2: không broadcast. */
    if (out->ndim != in->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < out->ndim; ++d) {
        if (out->shape[d] != in->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    /* 3: out rỗng thì không đọc, không ghi gì. */
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /* 4: sau bước 2, out không rỗng kéo theo in không rỗng. */
    if (out->data == NULL || in->data == NULL) {
        return MLL_E_ARG;
    }
    /* 5 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(in, &ilo, &ihi);
    if (st != MLL_OK) {
        return st;
    }
    /* 6: kể cả trùng nhau; cast không có tham số inout. */
    if (mll_ranges_overlap(olo, ohi, ilo, ihi)) {
        return MLL_E_ALIAS;
    }
    /* 7 */
    st = cv_check_out_layout(out);
    if (st != MLL_OK) {
        return st;
    }
    /* 8 */
    if (cv_misaligned(out) || cv_misaligned(in)) {
        return MLL_E_LAYOUT;
    }
    /*
     * 9: tham số đổi kiểu cho mọi cặp (kiểm phòng thủ mã dtype, MLL_E_INVARIANT); quét chỉ khi số
     * thực sang số nguyên, cùng kế hoạch với bước 10 (Quyết định (6)); không ghi.
     */
    st = cv_make_conv(&c, out->dtype, in->dtype);
    if (st != MLL_OK) {
        return st;
    }
    if (c.ikind == CV_K_FLOAT && c.okind == CV_K_INT) {
        st = cv_plan(&it, out, in);
        if (st != MLL_OK) {
            return st;
        }
        if (cv_walk(&c, &it, NULL, (const unsigned char *)in->data, 1) != 0) {
            return MLL_E_INDEX;
        }
    }
    /* 10 */
    st = cv_plan(&it, out, in);
    if (st != MLL_OK) {
        return st;
    }
    /* Từ đây ghi out; đường lỗi duy nhất còn lại là Quyết định (7). */
    if (cv_walk(&c, &it, (unsigned char *)out->data, (const unsigned char *)in->data, 0) != 0) {
        return MLL_E_ALIAS_PHYS; /* alias vật lý, mã X-0230, phát hiện tình cờ */
    }
    return MLL_OK;
}


MLL_API size_t mll_cast_avx2_workspace(const mll_tensor *out, const mll_tensor *in) {
    (void)out;
    (void)in;
    return 0;
}

MLL_API mll_status mll_cast_avx2(const mll_tensor *out, const mll_tensor *in, void *ws,
                                 size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return cv_exec(out, in);
}

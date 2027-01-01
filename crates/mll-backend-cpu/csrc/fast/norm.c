/*
 * fast/norm.c: mll_rmsnorm_avx2 / mll_layernorm_avx2. Cùng thứ tự kiểm và
 * mã lỗi (thân kiểm chép nguyên văn). mu giữ tổng double tuần tự của ref
 * (giữ chứng minh mu hằng-số của layernorm);
 * d = (x - mu) - mu_lo như ref. Tổng bình phương họ f32 theo
 * acc8: đường unit dùng hai __m256d, đuôi scalar; strided
 * scalar acc8; trùng bit ref ở mọi D, mọi stride. Vòng áp chuẩn hóa cuối
 * bằng vec8 mul/add tách riêng (không FMA) và widen/narrow half. f64 giữ
 * scalar nguyên văn. Workspace vẫn 0.
 * Đầu ra có NaN thì cả lời gọi chạy lại bằng kernel ref để trùng cả bit của NaN (nan_scan.h).
 * f32 đường unit: tổng của 4 hàng tính xen kẽ, và chỉ quét hàng mà bit NaN có thể lệch (xem
 * nm_rms_apply, nm_ln_apply).
 */
#include "ref/norm.h"
#include "fast/nan_scan.h"

#include <float.h>
#include <math.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__) && defined(__F16C__))
#error "fast/norm.c needs AVX2+FMA+F16C"
#endif
#if defined(__FAST_MATH__)
#error "fast/norm.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/norm.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/norm.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/norm.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/norm.c needs IEEE 754 binary32 float and binary64 double"
#endif

enum { NM_RMS = 1, NM_LN = 2 };

/*
 * Kế hoạch duyệt theo hàng. nd chiều ngoài (có thể 0: một hàng duy nhất) với shape, so, sx là
 * stride (phần tử) của out, x. Vòng trong: n = D phần tử, stride iso (out), isx (x), isw (weight),
 * isb (bias, 0 khi rmsnorm). unit: 1 khi iso == isx == isw == 1 và (không có bias hoặc isb == 1)
 * — đường chuyên biệt con trỏ đi dần ở nm_row; 0 khi còn lại.
 */
typedef struct nm_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t n;
    int64_t iso;
    int64_t isx;
    int64_t isw;
    int64_t isb;
    int32_t unit;
} nm_iter;

/* ---- Đọc, ghi một phần tử họ f32 (f32, bf16, f16): đường strided tổng quát ---- */

static float nm_ld(int32_t dtype, const void *p, int64_t i) {
    switch (dtype) {
    case MLL_F32:
        return ((const float *)p)[i];
    case MLL_BF16:
        return mll_bf16_to_f32(((const uint16_t *)p)[i]);
    case MLL_F16:
        return mll_f16_to_f32(((const uint16_t *)p)[i]);
    default:
        return 0.0f; /* bước 3, 12 đã chặn */
    }
}

/* Ghi: bf16, f16 làm tròn RNE đúng một lần ở đây. */
static void nm_st(int32_t dtype, void *p, int64_t i, float v) {
    switch (dtype) {
    case MLL_F32:
        ((float *)p)[i] = v;
        break;
    case MLL_BF16:
        ((uint16_t *)p)[i] = mll_f32_to_bf16(v);
        break;
    case MLL_F16:
        ((uint16_t *)p)[i] = mll_f32_to_f16(v);
        break;
    default:
        break; /* bước 3, 12 đã chặn */
    }
}

/*
 * ---- acc8 (norm.h), chép từ ref/norm.c ----
 * Tám làn double a[l], gộp ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7)), đuôi tăng dần.
 */
static void nm_zero8(double a[8]) {
    int l;
    for (l = 0; l < 8; ++l) {
        a[l] = 0.0;
    }
}

static double nm_fold8(const double a[8]) {
    double p0 = a[0] + a[4];
    double p2 = a[2] + a[6];
    double p1 = a[1] + a[5];
    double p3 = a[3] + a[7];
    double h0 = p0 + p2;
    double h1 = p1 + p3;
    double q = h0 + h1;
    return q;
}

/*
 * Bản vec của acc8 cho đường unit: A0 giữ làn 0..3, A1 giữ làn 4..7. nm_sq8 cộng e * e của tám
 * float trong v (cvtps_pd đổi chính xác; mul_pd, add_pd tách riêng, không FMA). nm_hfold8: v = A0 +
 * A1 = (a0+a4, a1+a5, a2+a6, a3+a7); t = (v0 + v2, v1 + v3); q = t0 + t1, trùng nm_fold8 theo bit.
 */
static void nm_sq8(__m256 v, __m256d *A0, __m256d *A1) {
    __m256d e0 = _mm256_cvtps_pd(_mm256_castps256_ps128(v));
    __m256d e1 = _mm256_cvtps_pd(_mm256_extractf128_ps(v, 1));
    __m256d s0 = _mm256_mul_pd(e0, e0);
    __m256d s1 = _mm256_mul_pd(e1, e1);
    *A0 = _mm256_add_pd(*A0, s0);
    *A1 = _mm256_add_pd(*A1, s1);
}

static double nm_hfold8(__m256d A0, __m256d A1) {
    __m256d v = _mm256_add_pd(A0, A1);
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d t = _mm_add_pd(lo, hi);
    __m128d th = _mm_unpackhi_pd(t, t);
    __m128d q = _mm_add_sd(t, th);
    return _mm_cvtsd_f64(q);
}

/*
 * ---- Một hàng (norm.h); mỗi phép một câu lệnh, làm tròn một lần ----
 * o, x, w, b đã trỏ tới phần tử đầu của hàng (w, b: phần tử 0). out không giao x, w, b (bước 9),
 * và mọi lần đọc x xong trước lần ghi đầu của hàng.
 */

static void nm_rms_row_f64(double *o, const double *x, const double *w, const nm_iter *it,
                           double eps) {
    int64_t n = it->n;
    int64_t j;
    double s = 0.0;
    double m;
    double a;
    double t;
    double r;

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
        double u = xj * r;
        double y = u * w[j * it->isw];
        o[j * it->iso] = y;
    }
}

static void nm_ln_row_f64(double *o, const double *x, const double *w, const double *b,
                          const nm_iter *it, double eps) {
    int64_t n = it->n;
    int64_t j;
    double s = 0.0;
    double cs = 0.0;
    double q = 0.0;
    double mu1;
    double g;
    double mu;
    double var;
    double a;
    double t;
    double r;

    /*
     * mu hai lượt (corrected two-pass): mu1 = s / D; cs = Σ(x_j - mu1); mu = mu1 + cs / D.
     * Lý do: hàng hằng x_j = c (hữu hạn) phải cho mu = c đúng tuyệt đối để d_j = 0, var = 0
     * (eps = 0 ra NaN). Một lượt sai: 0.1 x 8 cho s = 0.7999999999999999, d = 2^-56, eps = 0
     * ra w + b. Chứng minh (D <= 2^25, u = 2^-53): tổng tuần tự lệch |s - D*c| <= u|c|D(D+1)/2 *
     * (1 + 2^-26) nên |mu1 - c| < (D + 4)/2 ulp(c) (vì u|c| < ulp(c)); Sterbenz cho e = c - mu1
     * đúng, là bội của ulp(c)/2 với hệ số < D + 4; mọi tổng riêng k*e (k <= D) có hệ số
     * < D(D + 4) < 2^53 nên cs = D*e đúng, cs / D = e đúng, mu = mu1 + e = c. D > 2^25: không bảo
     * đảm tuyệt đối, vẫn chính xác hơn một lượt. Chi phí: thêm một lượt đọc x. Tràn (|x| sát
     * DBL_MAX): inf/NaN theo IEEE, hàng ra NaN, không UB.
     */
    for (j = 0; j < n; ++j) {
        s = s + x[j * it->isx];
    }
    mu1 = s / (double)n;
    for (j = 0; j < n; ++j) {
        double e = x[j * it->isx] - mu1;
        cs = cs + e;
    }
    g = cs / (double)n;
    mu = mu1 + g;
    for (j = 0; j < n; ++j) {
        double d = x[j * it->isx] - mu;
        double d2 = d * d;
        q = q + d2;
    }
    var = q / (double)n;
    a = var + eps;
    t = sqrt(a);
    r = 1.0 / t;
    for (j = 0; j < n; ++j) {
        double d = x[j * it->isx] - mu;
        double u = d * r;
        double v = u * w[j * it->isw];
        double y = v + b[j * it->isb];
        o[j * it->iso] = y;
    }
}

static void nm_rms_row_f32(int32_t dtype, void *o, const void *x, const void *w,
                           const nm_iter *it, float eps) {
    int64_t n = it->n;
    int64_t j;
    int l;
    double a8[8];
    double s;
    double sd;
    float m;
    float a;
    float t;
    float r;

    /* Σx² bằng acc8, scalar như ref. */
    nm_zero8(a8);
    for (j = 0; j + 8 <= n; j += 8) {
        for (l = 0; l < 8; ++l) {
            float xj = nm_ld(dtype, x, (j + l) * it->isx);
            double e = (double)xj;
            double q = e * e;
            a8[l] = a8[l] + q;
        }
    }
    s = nm_fold8(a8);
    for (; j < n; ++j) {
        float xj = nm_ld(dtype, x, j * it->isx);
        double e = (double)xj;
        double q = e * e;
        s = s + q;
    }
    sd = s / (double)n;
    m = (float)sd;
    a = m + eps;
    t = sqrtf(a);
    r = 1.0f / t;
    for (j = 0; j < n; ++j) {
        float xj = nm_ld(dtype, x, j * it->isx);
        float wj = nm_ld(dtype, w, j * it->isw);
        float u = xj * r;
        float y = u * wj;
        nm_st(dtype, o, j * it->iso, y);
    }
}

static void nm_ln_row_f32(int32_t dtype, void *o, const void *x, const void *w, const void *b,
                          const nm_iter *it, float eps) {
    int64_t n = it->n;
    int64_t j;
    int l;
    double s = 0.0;
    double md;
    double a8[8];
    double q;
    double vd;
    float mu;
    float mu_lo;
    float var;
    float a;
    float t;
    float r;

    /*
     * mu: cộng x_j bằng double (float nâng lên double là chính xác), chia double, làm tròn về float
     * một lần. Tích lũy chính xác hơn kiểu tính f32; vẫn tuần tự j = 0..D-1,
     * không FMA. Lý do: hàng hằng x_j = c phải cho mu = c đúng tuyệt đối để d_j = 0, var = 0
     * (eps = 0 ra NaN). Tổng f32 sai: 0.1f x 8 cho mu = 0x3DCCCCCE, d = -2^-27, var = 2^-54,
     * eps = 0 ra b - w. Chứng minh (D <= 2^29): c = m * 2^k với |m| < 2^24 nên mọi tổng riêng i*c
     * có hệ số < 2^53, s = D*c đúng, s / D = c đúng, (float)c = c. Tổng double không tràn
     * (D * FLT_MAX < DBL_MAX); (float)md thành ±inf chỉ khi D >= 2^28 và |x| sát FLT_MAX (IEEE,
     * hàng ra NaN, không UB). D > 2^29: không bảo đảm tuyệt đối. Chi phí: một phép đổi float sang
     * double mỗi phần tử, không thêm lượt đọc.
     */
    for (j = 0; j < n; ++j) {
        float xj = nm_ld(dtype, x, j * it->isx);
        double xd = (double)xj;
        s = s + xd;
    }
    md = s / (double)n;
    mu = (float)md;
    mu_lo = (float)(md - (double)mu);
    /* var: d f32 như cũ, Σ(double)d² bằng acc8, scalar như ref. */
    nm_zero8(a8);
    for (j = 0; j + 8 <= n; j += 8) {
        for (l = 0; l < 8; ++l) {
            float xj = nm_ld(dtype, x, (j + l) * it->isx);
            float d = (xj - mu) - mu_lo;
            double e = (double)d;
            double d2 = e * e;
            a8[l] = a8[l] + d2;
        }
    }
    q = nm_fold8(a8);
    for (; j < n; ++j) {
        float xj = nm_ld(dtype, x, j * it->isx);
        float d = (xj - mu) - mu_lo;
        double e = (double)d;
        double d2 = e * e;
        q = q + d2;
    }
    vd = q / (double)n;
    var = (float)vd;
    a = var + eps;
    t = sqrtf(a);
    r = 1.0f / t;
    for (j = 0; j < n; ++j) {
        float xj = nm_ld(dtype, x, j * it->isx);
        float wj = nm_ld(dtype, w, j * it->isw);
        float bj = nm_ld(dtype, b, j * it->isb);
        float d = (xj - mu) - mu_lo;
        float u = d * r;
        float v = u * wj;
        float y = v + bj;
        nm_st(dtype, o, j * it->iso, y);
    }
}

/*
 * ---- Đường chuyên biệt stride cuối đều bằng 1 (unit; điều kiện đặt ở nm_plan) ----
 * Cùng số lượt đọc, cùng thứ tự cộng và cùng từng câu lệnh tính như nm_rms_row_f32 /
 * nm_ln_row_f32; chỉ khác cơ chế quanh chúng: con trỏ đi dần thay cho j*stride, chuyển đổi
 * chuyên theo dtype (widen bằng mll_bf16_to_f32/mll_f16_to_f32 khi đọc, làm tròn RNE đúng một
 * lần bằng mll_f32_to_bf16/mll_f32_to_f16 khi ghi) thay cho switch trong nm_ld/nm_st. Phần tử
 * đọc ở bước j qua con trỏ đã đi j bước chính là phần tử cũ ở chỉ số j*1, và f32 đọc/ghi là
 * đồng nhất, nên mọi giá trị đưa vào phép tính giống hệt theo bit. Không cache x dạng f32, kể
 * cả mượn out: out bf16/f16 chỉ có 2 byte mỗi phần tử, không chứa nổi một float mỗi phần tử,
 * workspace luôn 0 và cấm cấp phát động nên không có buffer chứa cache; mỗi lượt vẫn
 * widen từ x đúng số lần như đường tổng quát.
 */


static __m256 nm_widen8(const uint16_t *p, int is_bf16) {
    if (is_bf16) {
        __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p));
        return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
    }
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}
/* bf16: làn NaN lấy (b >> 16) | 0x40 qua blend như mll_f32_to_bf16; cộng bias làm
 * tròn vào NaN payload cao nhớ tràn qua mũ và dấu, ra số hữu hạn. */
static void nm_narrow8(uint16_t *p, __m256 v, int is_bf16) {
    if (is_bf16) {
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
    } else {
        _mm_storeu_si128((__m128i *)p, _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
}

/*
 * ---- Đường unit f32 ----
 * Mỗi hàng gồm hai phần: các tổng (bị giới hạn bởi độ trễ phép cộng, vì thứ tự cộng trong một hàng
 * phải giữ như ref) và vòng áp chuẩn hoá. Các hàm *4 tính tổng của NM_BLOCK hàng xen kẽ: mỗi hàng có
 * bộ tích luỹ riêng, cùng số hạng, cùng thứ tự, nên trùng bit với khi tính từng hàng, mà không hàng
 * nào phải chờ hàng nào. Số hạng e * e của một float nâng lên double là chính xác (48 bit định trị),
 * nên fmadd(e, e, a) làm tròn đúng một lần giống a + e * e.
 */
#define NM_BLOCK 4

static double nm_sumsq_row(const float *x, int64_t n) {
    int64_t j;
    __m256d A0 = _mm256_setzero_pd();
    __m256d A1 = _mm256_setzero_pd();
    double s;

    /* Σx² bằng acc8: khối 8 đầy vec, đuôi scalar tăng dần; trùng bit ref. */
    for (j = 0; j + 8 <= n; j += 8) {
        nm_sq8(_mm256_loadu_ps(x + j), &A0, &A1);
    }
    s = nm_hfold8(A0, A1);
    for (; j < n; ++j) {
        double e = (double)x[j];
        double q = e * e;
        s = s + q;
    }
    return s;
}

/* Cộng e * e của bốn float từ mỗi con trỏ vào hai bộ tích luỹ: A0 là làn 0..3, A1 là làn 4..7 của
 * acc8. Macro, không phải vòng lặp trên mảng: tám bộ tích luỹ phải nằm trong thanh ghi. */
#define NM_FMA8(A0, A1, lo, hi)                                                                   \
    do {                                                                                           \
        __m256d e0 = _mm256_cvtps_pd(lo);                                                          \
        __m256d e1 = _mm256_cvtps_pd(hi);                                                          \
        A0 = _mm256_fmadd_pd(e0, e0, A0);                                                          \
        A1 = _mm256_fmadd_pd(e1, e1, A1);                                                          \
    } while (0)

/* Đuôi vô hướng của một hàng sau khối 8, từ phần tử j. */
static double nm_sumsq_tail(const float *x, int64_t j, int64_t n, double s) {
    for (; j < n; ++j) {
        double e = (double)x[j];
        double q = e * e;
        s = s + q;
    }
    return s;
}

static void nm_sumsq_block(const float *const x[NM_BLOCK], int64_t n, double s[NM_BLOCK]) {
    const float *x0 = x[0];
    const float *x1 = x[1];
    const float *x2 = x[2];
    const float *x3 = x[3];
    __m256d A0 = _mm256_setzero_pd(), B0 = _mm256_setzero_pd();
    __m256d A1 = _mm256_setzero_pd(), B1 = _mm256_setzero_pd();
    __m256d A2 = _mm256_setzero_pd(), B2 = _mm256_setzero_pd();
    __m256d A3 = _mm256_setzero_pd(), B3 = _mm256_setzero_pd();
    int64_t j;

    for (j = 0; j + 8 <= n; j += 8) {
        NM_FMA8(A0, B0, _mm_loadu_ps(x0 + j), _mm_loadu_ps(x0 + j + 4));
        NM_FMA8(A1, B1, _mm_loadu_ps(x1 + j), _mm_loadu_ps(x1 + j + 4));
        NM_FMA8(A2, B2, _mm_loadu_ps(x2 + j), _mm_loadu_ps(x2 + j + 4));
        NM_FMA8(A3, B3, _mm_loadu_ps(x3 + j), _mm_loadu_ps(x3 + j + 4));
    }
    s[0] = nm_sumsq_tail(x0, j, n, nm_hfold8(A0, B0));
    s[1] = nm_sumsq_tail(x1, j, n, nm_hfold8(A1, B1));
    s[2] = nm_sumsq_tail(x2, j, n, nm_hfold8(A2, B2));
    s[3] = nm_sumsq_tail(x3, j, n, nm_hfold8(A3, B3));
}

/* Trả 1 khi hàng ra có thể mang NaN mà bit khác ref, tức r không hữu hạn hoặc bằng 0: x có NaN
 * hay inf, hoặc mean(x²) + eps bằng 0 hay tràn. Với 0 < r < inf, x hữu hạn và u = x * r bị chặn,
 * nên phép u * w có nhiều nhất một toán hạng NaN (của w) hay là 0 * inf: bit không phụ thuộc thứ tự
 * toán hạng. */
static int nm_rms_apply(float *o, const float *x, const float *w, int64_t n, double s, float eps) {
    double sd = s / (double)n;
    float m = (float)sd;
    float a = m + eps;
    float t = sqrtf(a);
    float r = 1.0f / t;
    __m256 vr = _mm256_set1_ps(r);
    int64_t v = 0;

    for (; v + 8 <= n; v += 8) {
        __m256 u = _mm256_mul_ps(_mm256_loadu_ps(x + v), vr);
        _mm256_storeu_ps(o + v, _mm256_mul_ps(u, _mm256_loadu_ps(w + v)));
    }
    for (; v < n; ++v) {
        float u = x[v] * r;
        o[v] = u * w[v];
    }
    return !(r > 0.0f && r < INFINITY);
}

/* mu: cùng chứng minh ở nm_ln_row_f32 (cùng số hạng double, cùng thứ tự j = 0..D-1). */
static void nm_mean_block(const float *const x[NM_BLOCK], int64_t n, int rows, float mu[NM_BLOCK],
                          float mu_lo[NM_BLOCK]) {
    double s[NM_BLOCK] = {0.0};
    int64_t j;
    int k;

    if (rows == NM_BLOCK) {
        double s0 = 0.0;
        double s1 = 0.0;
        double s2 = 0.0;
        double s3 = 0.0;
        for (j = 0; j < n; ++j) {
            s0 = s0 + (double)x[0][j];
            s1 = s1 + (double)x[1][j];
            s2 = s2 + (double)x[2][j];
            s3 = s3 + (double)x[3][j];
        }
        s[0] = s0;
        s[1] = s1;
        s[2] = s2;
        s[3] = s3;
    } else {
        for (k = 0; k < rows; ++k) {
            double acc = 0.0;
            for (j = 0; j < n; ++j) {
                acc = acc + (double)x[k][j];
            }
            s[k] = acc;
        }
    }
    for (k = 0; k < rows; ++k) {
        double md = s[k] / (double)n;
        mu[k] = (float)md;
        mu_lo[k] = (float)(md - (double)mu[k]);
    }
}

/* Σd² bằng acc8, d = (x - mu) - mu_lo bằng phép trừ f32, trùng phép scalar; trùng bit ref. */
static double nm_ssd_tail(const float *x, int64_t j, int64_t n, float mu, float mu_lo, double q) {
    for (; j < n; ++j) {
        float d = (x[j] - mu) - mu_lo;
        double e = (double)d;
        double d2 = e * e;
        q = q + d2;
    }
    return q;
}

static __m128 nm_dev4(const float *x, __m128 mu, __m128 mu_lo) {
    return _mm_sub_ps(_mm_sub_ps(_mm_loadu_ps(x), mu), mu_lo);
}

static double nm_ssd_row(const float *x, int64_t n, float mu, float mu_lo) {
    __m128 vmu = _mm_set1_ps(mu);
    __m128 vlo = _mm_set1_ps(mu_lo);
    __m256d A0 = _mm256_setzero_pd(), B0 = _mm256_setzero_pd();
    int64_t j;

    for (j = 0; j + 8 <= n; j += 8) {
        NM_FMA8(A0, B0, nm_dev4(x + j, vmu, vlo), nm_dev4(x + j + 4, vmu, vlo));
    }
    return nm_ssd_tail(x, j, n, mu, mu_lo, nm_hfold8(A0, B0));
}

static void nm_ssd_block(const float *const x[NM_BLOCK], int64_t n, int rows,
                         const float mu[NM_BLOCK], const float mu_lo[NM_BLOCK],
                         double q[NM_BLOCK]) {
    int k;

    if (rows != NM_BLOCK) {
        for (k = 0; k < rows; ++k) {
            q[k] = nm_ssd_row(x[k], n, mu[k], mu_lo[k]);
        }
        return;
    }
    {
        const float *x0 = x[0];
        const float *x1 = x[1];
        const float *x2 = x[2];
        const float *x3 = x[3];
        __m128 m0 = _mm_set1_ps(mu[0]), l0 = _mm_set1_ps(mu_lo[0]);
        __m128 m1 = _mm_set1_ps(mu[1]), l1 = _mm_set1_ps(mu_lo[1]);
        __m128 m2 = _mm_set1_ps(mu[2]), l2 = _mm_set1_ps(mu_lo[2]);
        __m128 m3 = _mm_set1_ps(mu[3]), l3 = _mm_set1_ps(mu_lo[3]);
        __m256d A0 = _mm256_setzero_pd(), B0 = _mm256_setzero_pd();
        __m256d A1 = _mm256_setzero_pd(), B1 = _mm256_setzero_pd();
        __m256d A2 = _mm256_setzero_pd(), B2 = _mm256_setzero_pd();
        __m256d A3 = _mm256_setzero_pd(), B3 = _mm256_setzero_pd();
        int64_t j;

        for (j = 0; j + 8 <= n; j += 8) {
            NM_FMA8(A0, B0, nm_dev4(x0 + j, m0, l0), nm_dev4(x0 + j + 4, m0, l0));
            NM_FMA8(A1, B1, nm_dev4(x1 + j, m1, l1), nm_dev4(x1 + j + 4, m1, l1));
            NM_FMA8(A2, B2, nm_dev4(x2 + j, m2, l2), nm_dev4(x2 + j + 4, m2, l2));
            NM_FMA8(A3, B3, nm_dev4(x3 + j, m3, l3), nm_dev4(x3 + j + 4, m3, l3));
        }
        q[0] = nm_ssd_tail(x0, j, n, mu[0], mu_lo[0], nm_hfold8(A0, B0));
        q[1] = nm_ssd_tail(x1, j, n, mu[1], mu_lo[1], nm_hfold8(A1, B1));
        q[2] = nm_ssd_tail(x2, j, n, mu[2], mu_lo[2], nm_hfold8(A2, B2));
        q[3] = nm_ssd_tail(x3, j, n, mu[3], mu_lo[3], nm_hfold8(A3, B3));
    }
}

/* Trả 1 khi r không nằm trong (0, inf). Khi r nằm trong, x và mu hữu hạn, u = d * r bị chặn, nên
 * u * w có nhiều nhất một toán hạng NaN. Phép cộng bias sau đó chỉ gặp hai NaN khi bias có NaN:
 * người gọi phải quét bias. */
static int nm_ln_apply(float *o, const float *x, const float *w, const float *b, int64_t n,
                       float mu, float mu_lo, double q, float eps) {
    double vd = q / (double)n;
    float var = (float)vd;
    float a = var + eps;
    float t = sqrtf(a);
    float r = 1.0f / t;
    __m256 vr = _mm256_set1_ps(r);
    __m256 vmu = _mm256_set1_ps(mu);
    __m256 vmu_lo = _mm256_set1_ps(mu_lo);
    int64_t v = 0;

    for (; v + 8 <= n; v += 8) {
        __m256 d = _mm256_sub_ps(_mm256_sub_ps(_mm256_loadu_ps(x + v), vmu), vmu_lo);
        __m256 u = _mm256_mul_ps(d, vr);
        __m256 y = _mm256_add_ps(_mm256_mul_ps(u, _mm256_loadu_ps(w + v)), _mm256_loadu_ps(b + v));
        _mm256_storeu_ps(o + v, y);
    }
    for (; v < n; ++v) {
        float d = (x[v] - mu) - mu_lo;
        float u = d * r;
        o[v] = u * w[v] + b[v];
    }
    return !(r > 0.0f && r < INFINITY);
}

/* Tới NM_BLOCK hàng unit f32 ở các offset oo[k], ox[k]. Bit k của giá trị trả về bật khi hàng k
 * cần quét NaN. Hàng còn lẻ (rows < NM_BLOCK) tính tuần tự. */
static unsigned nm_block_f32(int op, const nm_iter *it, float *od, const float *xd,
                             const float *w, const float *b, const int64_t oo[NM_BLOCK],
                             const int64_t ox[NM_BLOCK], int rows, float eps) {
    const float *x[NM_BLOCK] = {NULL};
    int64_t n = it->n;
    unsigned scan = 0u;
    int k;

    for (k = 0; k < rows; ++k) {
        x[k] = xd + ox[k];
    }
    if (op == NM_RMS) {
        double sq[NM_BLOCK] = {0.0};
        if (rows == NM_BLOCK) {
            nm_sumsq_block(x, n, sq);
        } else {
            for (k = 0; k < rows; ++k) {
                sq[k] = nm_sumsq_row(x[k], n);
            }
        }
        for (k = 0; k < rows; ++k) {
            scan |= (unsigned)nm_rms_apply(od + oo[k], x[k], w, n, sq[k], eps) << k;
        }
    } else {
        float mu[NM_BLOCK] = {0.0f};
        float mu_lo[NM_BLOCK] = {0.0f};
        double q[NM_BLOCK] = {0.0};
        nm_mean_block(x, n, rows, mu, mu_lo);
        nm_ssd_block(x, n, rows, mu, mu_lo, q);
        for (k = 0; k < rows; ++k) {
            scan |= (unsigned)nm_ln_apply(od + oo[k], x[k], w, b, n, mu[k], mu_lo[k], q[k], eps)
                    << k;
        }
    }
    return scan;
}

static void nm_rms_row_bf16_unit(uint16_t *o, const uint16_t *x, const uint16_t *w, int64_t n,
                                 float eps) {
    int64_t j;
    __m256d A0 = _mm256_setzero_pd();
    __m256d A1 = _mm256_setzero_pd();
    double s;
    double sd;
    float m;
    float a;
    float t;
    float r;

    /* Σx² bằng acc8; widen bf16 chính xác như mll_bf16_to_f32; trùng bit ref. */
    for (j = 0; j + 8 <= n; j += 8) {
        nm_sq8(nm_widen8(x + j, 1), &A0, &A1);
    }
    s = nm_hfold8(A0, A1);
    for (; j < n; ++j) {
        double e = (double)mll_bf16_to_f32(x[j]);
        double q = e * e;
        s = s + q;
    }
    sd = s / (double)n;
    m = (float)sd;
    a = m + eps;
    t = sqrtf(a);
    r = 1.0f / t;
    {
        __m256 vr = _mm256_set1_ps(r);
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            __m256 u = _mm256_mul_ps(nm_widen8(x + v, 1), vr);
            nm_narrow8(o + v, _mm256_mul_ps(u, nm_widen8(w + v, 1)), 1);
        }
        for (; v < n; ++v) {
            float u = mll_bf16_to_f32(x[v]) * r;
            o[v] = mll_f32_to_bf16(u * mll_bf16_to_f32(w[v]));
        }
    }
}

static void nm_ln_row_bf16_unit(uint16_t *o, const uint16_t *x, const uint16_t *w,
                                const uint16_t *b, int64_t n, float eps) {
    const uint16_t *xp = x;
    int64_t j;
    double s = 0.0;
    double md;
    double q;
    double vd;
    float mu;
    float mu_lo;
    float var;
    float a;
    float t;
    float r;

    /* mu: cùng chứng minh ở nm_ln_row_f32 (cùng số hạng double, cùng thứ tự j = 0..D-1). */
    for (j = 0; j < n; ++j) {
        float xj = mll_bf16_to_f32(*xp);
        double xd = (double)xj;
        s = s + xd;
        ++xp;
    }
    md = s / (double)n;
    mu = (float)md;
    mu_lo = (float)(md - (double)mu);
    /* var: acc8; widen chính xác rồi d = x - mu bằng sub_ps f32; trùng bit ref. */
    {
        __m256 vmu = _mm256_set1_ps(mu);
        __m256 vmu_lo = _mm256_set1_ps(mu_lo);
        __m256d A0 = _mm256_setzero_pd();
        __m256d A1 = _mm256_setzero_pd();
        for (j = 0; j + 8 <= n; j += 8) {
            __m256 d = _mm256_sub_ps(_mm256_sub_ps(nm_widen8(x + j, 1), vmu), vmu_lo);
            nm_sq8(d, &A0, &A1);
        }
        q = nm_hfold8(A0, A1);
    }
    for (; j < n; ++j) {
        float d = (mll_bf16_to_f32(x[j]) - mu) - mu_lo;
        double e = (double)d;
        double d2 = e * e;
        q = q + d2;
    }
    vd = q / (double)n;
    var = (float)vd;
    a = var + eps;
    t = sqrtf(a);
    r = 1.0f / t;
    {
        __m256 vr = _mm256_set1_ps(r);
        __m256 vmu = _mm256_set1_ps(mu);
        __m256 vmu_lo = _mm256_set1_ps(mu_lo);
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            __m256 d = _mm256_sub_ps(_mm256_sub_ps(nm_widen8(x + v, 1), vmu), vmu_lo);
            __m256 u = _mm256_mul_ps(d, vr);
            __m256 y = _mm256_add_ps(_mm256_mul_ps(u, nm_widen8(w + v, 1)),
                                     nm_widen8(b + v, 1));
            nm_narrow8(o + v, y, 1);
        }
        for (; v < n; ++v) {
            float d = (mll_bf16_to_f32(x[v]) - mu) - mu_lo;
            float u = d * r;
            o[v] = mll_f32_to_bf16(u * mll_bf16_to_f32(w[v]) + mll_bf16_to_f32(b[v]));
        }
    }
}

/* f16: như bf16. */
static void nm_rms_row_f16_unit(uint16_t *o, const uint16_t *x, const uint16_t *w, int64_t n,
                                float eps) {
    int64_t j;
    __m256d A0 = _mm256_setzero_pd();
    __m256d A1 = _mm256_setzero_pd();
    double s;
    double sd;
    float m;
    float a;
    float t;
    float r;

    /* Σx² bằng acc8; widen f16 chính xác (cvtph_ps) như mll_f16_to_f32; trùng bit ref. */
    for (j = 0; j + 8 <= n; j += 8) {
        nm_sq8(nm_widen8(x + j, 0), &A0, &A1);
    }
    s = nm_hfold8(A0, A1);
    for (; j < n; ++j) {
        double e = (double)mll_f16_to_f32(x[j]);
        double q = e * e;
        s = s + q;
    }
    sd = s / (double)n;
    m = (float)sd;
    a = m + eps;
    t = sqrtf(a);
    r = 1.0f / t;
    {
        __m256 vr = _mm256_set1_ps(r);
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            __m256 u = _mm256_mul_ps(nm_widen8(x + v, 0), vr);
            nm_narrow8(o + v, _mm256_mul_ps(u, nm_widen8(w + v, 0)), 0);
        }
        for (; v < n; ++v) {
            float u = mll_f16_to_f32(x[v]) * r;
            o[v] = mll_f32_to_f16(u * mll_f16_to_f32(w[v]));
        }
    }
}

static void nm_ln_row_f16_unit(uint16_t *o, const uint16_t *x, const uint16_t *w,
                               const uint16_t *b, int64_t n, float eps) {
    const uint16_t *xp = x;
    int64_t j;
    double s = 0.0;
    double md;
    double q;
    double vd;
    float mu;
    float mu_lo;
    float var;
    float a;
    float t;
    float r;

    /* mu: cùng chứng minh ở nm_ln_row_f32 (cùng số hạng double, cùng thứ tự j = 0..D-1). */
    for (j = 0; j < n; ++j) {
        float xj = mll_f16_to_f32(*xp);
        double xd = (double)xj;
        s = s + xd;
        ++xp;
    }
    md = s / (double)n;
    mu = (float)md;
    mu_lo = (float)(md - (double)mu);
    /* var: acc8; widen chính xác rồi d = x - mu bằng sub_ps f32; trùng bit ref. */
    {
        __m256 vmu = _mm256_set1_ps(mu);
        __m256 vmu_lo = _mm256_set1_ps(mu_lo);
        __m256d A0 = _mm256_setzero_pd();
        __m256d A1 = _mm256_setzero_pd();
        for (j = 0; j + 8 <= n; j += 8) {
            __m256 d = _mm256_sub_ps(_mm256_sub_ps(nm_widen8(x + j, 0), vmu), vmu_lo);
            nm_sq8(d, &A0, &A1);
        }
        q = nm_hfold8(A0, A1);
    }
    for (; j < n; ++j) {
        float d = (mll_f16_to_f32(x[j]) - mu) - mu_lo;
        double e = (double)d;
        double d2 = e * e;
        q = q + d2;
    }
    vd = q / (double)n;
    var = (float)vd;
    a = var + eps;
    t = sqrtf(a);
    r = 1.0f / t;
    {
        __m256 vr = _mm256_set1_ps(r);
        __m256 vmu = _mm256_set1_ps(mu);
        __m256 vmu_lo = _mm256_set1_ps(mu_lo);
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            __m256 d = _mm256_sub_ps(_mm256_sub_ps(nm_widen8(x + v, 0), vmu), vmu_lo);
            __m256 u = _mm256_mul_ps(d, vr);
            __m256 y = _mm256_add_ps(_mm256_mul_ps(u, nm_widen8(w + v, 0)),
                                     nm_widen8(b + v, 0));
            nm_narrow8(o + v, y, 0);
        }
        for (; v < n; ++v) {
            float d = (mll_f16_to_f32(x[v]) - mu) - mu_lo;
            float u = d * r;
            o[v] = mll_f32_to_f16(u * mll_f16_to_f32(w[v]) + mll_f16_to_f32(b[v]));
        }
    }
}

/* Một hàng bắt đầu ở offset (phần tử) oo, ox; chọn hàm theo op và dtype. Khi it->unit (nm_plan
 * bảo đảm iso == isx == isw == 1, thêm isb == 1 với layernorm) đi đường chuyên biệt ngay trên;
 * còn lại giữ nguyên nm_ld/nm_st từng phần tử như cũ. */
static void nm_row(int op, int32_t dtype, const nm_iter *it, void *od, const void *xd,
                   const void *wd, const void *bd, int64_t oo, int64_t ox, double eps,
                   float eps_f) {
    if (dtype == MLL_F64) {
        double *o = (double *)od + oo;
        const double *x = (const double *)xd + ox;
        if (op == NM_RMS) {
            nm_rms_row_f64(o, x, (const double *)wd, it, eps);
        } else {
            nm_ln_row_f64(o, x, (const double *)wd, (const double *)bd, it, eps);
        }
        return;
    }
    if (it->unit) {
        switch (dtype) {
        case MLL_BF16: {
            uint16_t *o = (uint16_t *)od + oo;
            const uint16_t *x = (const uint16_t *)xd + ox;
            if (op == NM_RMS) {
                nm_rms_row_bf16_unit(o, x, (const uint16_t *)wd, it->n, eps_f);
            } else {
                nm_ln_row_bf16_unit(o, x, (const uint16_t *)wd, (const uint16_t *)bd, it->n, eps_f);
            }
            break;
        }
        case MLL_F16: {
            uint16_t *o = (uint16_t *)od + oo;
            const uint16_t *x = (const uint16_t *)xd + ox;
            if (op == NM_RMS) {
                nm_rms_row_f16_unit(o, x, (const uint16_t *)wd, it->n, eps_f);
            } else {
                nm_ln_row_f16_unit(o, x, (const uint16_t *)wd, (const uint16_t *)bd, it->n, eps_f);
            }
            break;
        }
        default:
            break; /* bước 3, 12 đã chặn; f32 unit đi nm_block_f32 */
        }
        return;
    }
    {
        size_t e = mll_dtype_size(dtype); /* 4 hoặc 2, bước 3 đã chặn dtype khác */
        void *o = (unsigned char *)od + (size_t)oo * e;
        const void *x = (const unsigned char *)xd + (size_t)ox * e;
        if (op == NM_RMS) {
            nm_rms_row_f32(dtype, o, x, wd, it, eps_f);
        } else {
            nm_ln_row_f32(dtype, o, x, wd, bd, it, eps_f);
        }
    }
}

/* Duyệt các hàng theo thứ tự hàng của out; offset luôn nằm trong khoảng đã kiểm ở bước 8.
 * f32 unit gom NM_BLOCK hàng một lần (nm_block_f32). Trả 1 và dừng khi một hàng vừa ghi có NaN cần
 * tính lại bằng ref: đường f32 unit chỉ quét hàng mà nm_block_f32 đánh dấu (layernorm có NaN trong
 * bias thì quét mọi hàng), các đường khác quét mọi hàng. */
static int nm_run(int op, int32_t dtype, const nm_iter *it, void *od, const void *xd,
                  const void *wd, const void *bd, double eps, float eps_f) {
    const size_t e = mll_dtype_size(dtype);
    const int block = it->unit && dtype == MLL_F32;
    const unsigned all =
        (block && op == NM_LN && mll_row_has_nan(MLL_F32, bd, it->n, 1)) ? (1u << NM_BLOCK) - 1u : 0u;
    int64_t bo[NM_BLOCK] = {0};
    int64_t bx[NM_BLOCK] = {0};
    int rows = 0;
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t ox = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (;;) {
        if (block) {
            bo[rows] = oo;
            bx[rows] = ox;
            ++rows;
        } else {
            nm_row(op, dtype, it, od, xd, wd, bd, oo, ox, eps, eps_f);
            if (mll_row_has_nan(dtype, (const unsigned char *)od + (size_t)oo * e, it->n,
                                it->iso)) {
                return 1;
            }
        }
        d = it->nd - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                ox += it->sx[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            ox -= it->sx[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (rows == NM_BLOCK || (rows > 0 && d < 0)) {
            unsigned scan = all | nm_block_f32(op, it, (float *)od, (const float *)xd,
                                               (const float *)wd, (const float *)bd, bo, bx, rows,
                                               eps_f);
            int k;
            for (k = 0; k < rows; ++k) {
                if (((scan >> k) & 1u) != 0u &&
                    mll_row_has_nan(MLL_F32, (const float *)od + bo[k], it->n, 1)) {
                    return 1;
                }
            }
            rows = 0;
        }
        if (d < 0) {
            return 0;
        }
    }
}

/* ---- Kiểm ---- */

/* Bước 3: chỉ dtype số thực. */
static int nm_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1
                                                                                          : 0;
}

/* Bước 4: eps hữu hạn, >= 0; họ f32 thêm eps <= FLT_MAX. */
static int nm_eps_ok(int32_t dtype, double eps) {
    if (isnan(eps) || isinf(eps) || eps < 0.0) {
        return 0;
    }
    if (dtype != MLL_F64 && eps > (double)FLT_MAX) {
        return 0;
    }
    return 1;
}

/* Bước 5 cho weight, bias: ndim == 1 và shape[0] == D. */
static int nm_is_vec(const mll_tensor *t, int64_t dlen) {
    return (t->ndim == 1 && t->shape[0] == dlen) ? 1 : 0;
}

/* Bước 5: x.ndim >= 1, out.shape == x.shape, weight [D], bias [D] (bias NULL khi rmsnorm). */
static mll_status nm_check_shape(const mll_tensor *out, const mll_tensor *x,
                                 const mll_tensor *weight, const mll_tensor *bias) {
    int64_t dlen;
    int32_t d;

    if (x->ndim < 1) {
        return MLL_E_SHAPE;
    }
    if (out->ndim != x->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < out->ndim; ++d) {
        if (out->shape[d] != x->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    dlen = x->shape[x->ndim - 1];
    if (!nm_is_vec(weight, dlen)) {
        return MLL_E_SHAPE;
    }
    if (bias != NULL && !nm_is_vec(bias, dlen)) {
        return MLL_E_SHAPE;
    }
    return MLL_OK;
}

/* Bước 10: chép act_check_dst_layout của act.c (stride 0, điều kiện lồng nhau). */
static mll_status nm_check_dst_layout(const mll_tensor *t) {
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
        /* reach <= span - 1 đã kiểm ở bước 8; giữ để không bao giờ tràn số có dấu. */
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Bước 11: data căn theo kích thước phần tử. */
static int nm_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi v == u * n (n >= 1); so bằng phép chia nên không tràn số. */
static int nm_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/*
 * Bước 12: kế hoạch theo hàng. Vòng trong là chiều cuối (D phần tử, không gộp với chiều ngoài vì
 * mỗi hàng cần thống kê riêng). Các chiều ngoài 0..ndim-2: bỏ chiều kích thước 1, gộp chiều u
 * (ngoài) với v (trong) khi stride[u] == stride[v] * shape[v] với cả out và x. Kiểm lại bất biến
 * của bước 1, 2, 3, 5, 6 (phòng thủ): sai thì MLL_E_INVARIANT, chưa ghi gì.
 */
static mll_status nm_plan(nm_iter *it, const mll_tensor *out, const mll_tensor *x,
                          const mll_tensor *weight, const mll_tensor *bias) {
    int32_t nd = out->ndim;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;

    it->nd = 0;
    it->n = 0;
    it->unit = 0;
    if (nd < 1 || nd > MLL_MAX_DIMS || x->ndim != nd) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1, 5 */
    }
    if (!nm_supported(out->dtype) || x->dtype != out->dtype || weight->dtype != out->dtype ||
        (bias != NULL && bias->dtype != out->dtype)) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 2, 3 */
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        if (x->shape[d] != out->shape[d]) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 5 */
        }
        if (out->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 6 */
        }
    }
    it->n = out->shape[nd - 1];
    if (!nm_is_vec(weight, it->n) || (bias != NULL && !nm_is_vec(bias, it->n))) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 5 */
    }
    it->iso = out->stride[nd - 1];
    it->isx = x->stride[nd - 1];
    it->isw = weight->stride[0];
    it->isb = (bias != NULL) ? bias->stride[0] : 0;
    /* Đường chuyên biệt con trỏ đi dần (nm_row): chỉ khi mọi stride cuối bằng 1; isb chỉ xét với
     * layernorm (bias != NULL ở đây vào). Sai một stride thì giữ nguyên nm_ld/nm_st như cũ. */
    it->unit = (it->iso == 1 && it->isx == 1 && it->isw == 1 && (bias == NULL || it->isb == 1))
                   ? 1
                   : 0;

    for (d = 0; d < nd - 1; ++d) {
        if (out->shape[d] == 1) {
            continue;
        }
        it->shape[n] = out->shape[d];
        it->so[n] = out->stride[d];
        it->sx[n] = x->stride[d];
        ++n;
    }
    if (n == 0) {
        it->nd = 0; /* một hàng duy nhất */
        return MLL_OK;
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        if (nm_eq_mul(it->so[w], it->so[r], len) && nm_eq_mul(it->sx[w], it->sx[r], len) &&
            it->shape[w] <= INT64_MAX / len) {
            it->shape[w] *= len;
        } else {
            ++w;
            it->shape[w] = len;
        }
        it->so[w] = it->so[r];
        it->sx[w] = it->sx[r];
    }
    it->nd = w + 1;
    return MLL_OK;
}

/* Thân chung; bias == NULL khi op == NM_RMS. Thứ tự kiểm đúng như norm.h. */
static mll_status nm_exec(int op, const mll_tensor *out, const mll_tensor *x,
                          const mll_tensor *weight, const mll_tensor *bias, double eps) {
    mll_status st;
    uintptr_t olo = 0u;
    uintptr_t ohi = 0u;
    uintptr_t xlo = 0u;
    uintptr_t xhi = 0u;
    uintptr_t wlo = 0u;
    uintptr_t whi = 0u;
    uintptr_t blo = 0u;
    uintptr_t bhi = 0u;
    float eps_f;
    nm_iter it;

    /* 1: theo thứ tự tham số. */
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(x);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(weight);
    if (st != MLL_OK) {
        return st;
    }
    if (op == NM_LN) {
        st = mll_tensor_check(bias); /* bias NULL: MLL_E_ARG */
        if (st != MLL_OK) {
            return st;
        }
    }
    /* 2 */
    if (out->dtype != x->dtype || weight->dtype != x->dtype ||
        (op == NM_LN && bias->dtype != x->dtype)) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!nm_supported(x->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4 */
    if (!nm_eps_ok(x->dtype, eps)) {
        return MLL_E_ARG;
    }
    /* 5 */
    st = nm_check_shape(out, x, weight, (op == NM_LN) ? bias : NULL);
    if (st != MLL_OK) {
        return st;
    }
    /* 5a: layernorm, D vượt giới hạn mu (chứng minh ở nm_ln_row_f64, nm_ln_row_f32). */
    if (op == NM_LN &&
        x->shape[x->ndim - 1] > ((x->dtype == MLL_F64) ? MLL_LN_MAX_D_F64 : MLL_LN_MAX_D_F32)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 6: out rỗng thì không đọc, không ghi gì. */
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /* 7: sau bước 5, out không rỗng kéo theo x không rỗng và D >= 1 nên weight, bias không rỗng. */
    if (out->data == NULL || x->data == NULL || weight->data == NULL ||
        (op == NM_LN && bias->data == NULL)) {
        return MLL_E_ARG;
    }
    /* 8 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(weight, &wlo, &whi);
    if (st != MLL_OK) {
        return st;
    }
    if (op == NM_LN) {
        st = mll_tensor_byte_range(bias, &blo, &bhi);
        if (st != MLL_OK) {
            return st;
        }
    }
    /* 9: kể cả trùng nhau; khoảng rỗng của bias (rmsnorm) không giao gì. */
    if (mll_ranges_overlap(olo, ohi, xlo, xhi) || mll_ranges_overlap(olo, ohi, wlo, whi) ||
        mll_ranges_overlap(olo, ohi, blo, bhi)) {
        return MLL_E_ALIAS;
    }
    /* 10 */
    st = nm_check_dst_layout(out);
    if (st != MLL_OK) {
        return st;
    }
    /* 11 */
    if (nm_misaligned(out) || nm_misaligned(x) || nm_misaligned(weight) ||
        (op == NM_LN && nm_misaligned(bias))) {
        return MLL_E_LAYOUT;
    }
    /* 12 */
    if (op != NM_RMS && op != NM_LN) {
        return MLL_E_INVARIANT; /* chỉ gọi từ hai hàm công khai bên dưới */
    }
    st = nm_plan(&it, out, x, weight, (op == NM_LN) ? bias : NULL);
    if (st != MLL_OK) {
        return st;
    }
    eps_f = (float)eps; /* bước 4 bảo đảm hữu hạn với họ f32 */
    /* 13: từ đây chỉ ghi, không còn đường trả lỗi. */
    if (nm_run(op, out->dtype, &it, out->data, x->data, weight->data,
               (op == NM_LN) ? bias->data : NULL, eps, eps_f)) {
        return (op == NM_LN) ? mll_layernorm(out, x, weight, bias, eps, NULL, 0)
                             : mll_rmsnorm(out, x, weight, eps, NULL, 0);
    }
    return MLL_OK;
}


MLL_API size_t mll_rmsnorm_avx2_workspace(const mll_tensor *out, const mll_tensor *x,
                                         const mll_tensor *weight, double eps) {
    (void)out; (void)x; (void)weight; (void)eps; return 0;
}
MLL_API mll_status mll_rmsnorm_avx2(const mll_tensor *out, const mll_tensor *x,
                                   const mll_tensor *weight, double eps, void *ws,
                                   size_t ws_bytes) {
    (void)ws; (void)ws_bytes; return nm_exec(NM_RMS, out, x, weight, NULL, eps);
}
MLL_API size_t mll_layernorm_avx2_workspace(const mll_tensor *out, const mll_tensor *x,
                                           const mll_tensor *weight, const mll_tensor *bias,
                                           double eps) {
    (void)out; (void)x; (void)weight; (void)bias; (void)eps; return 0;
}
MLL_API mll_status mll_layernorm_avx2(const mll_tensor *out, const mll_tensor *x,
                                     const mll_tensor *weight, const mll_tensor *bias,
                                     double eps, void *ws, size_t ws_bytes) {
    (void)ws; (void)ws_bytes; return nm_exec(NM_LN, out, x, weight, bias, eps);
}

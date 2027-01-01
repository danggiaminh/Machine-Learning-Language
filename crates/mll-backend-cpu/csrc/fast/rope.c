/*
 * fast/rope.c: mll_rope_avx2 — đường nhanh của ref/rope.c. Cùng thứ tự
 * kiểm và mã lỗi (thân kiểm chép nguyên văn). Chỉ hàng unit-stride được
 * vectơ hoá theo cặp nửa-đầu; mul/sub/add tách riêng, không FMA, nên vẫn
 * bit-identical với ref trên mọi dtype đã vectơ hoá. Hàng strided giữ scalar.
 * Đầu ra có NaN thì cả lời gọi chạy lại bằng mll_rope để trùng cả bit của NaN
 * (nan_scan.h).
 */
#include "ref/rope.h"
#include "fast/nan_scan.h"

#include <float.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/rope.c needs AVX2+FMA (__AVX2__ and __FMA__)"
#endif
#if defined(__FAST_MATH__)
#error "fast/rope.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/rope.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/rope.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/rope.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/rope.c needs IEEE 754 binary32 float and binary64 double"
#endif

typedef struct rope_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t sc[MLL_MAX_DIMS];
    int64_t ss[MLL_MAX_DIMS];
    int64_t h;
    int64_t iso;
    int64_t isx;
    int64_t isc;
    int64_t iss;
} rope_iter;

/* ---- Công thức (rope.h); mỗi phép một câu lệnh, làm tròn một lần ---- */

static void rope_pair_f64(double x1, double x2, double c, double s, double *y1, double *y2) {
    double t1 = x1 * c;
    double t2 = x2 * s;
    double r1 = t1 - t2;
    double t3 = x2 * c;
    double t4 = x1 * s;
    double r2 = t3 + t4;
    *y1 = r1;
    *y2 = r2;
}

static void rope_pair_f32(float x1, float x2, float c, float s, float *y1, float *y2) {
    float t1 = x1 * c;
    float t2 = x2 * s;
    float r1 = t1 - t2;
    float t3 = x2 * c;
    float t4 = x1 * s;
    float r2 = t3 + t4;
    *y1 = r1;
    *y2 = r2;
}

/*
 * ---- Một hàng: h cặp, stride so (out), sx (x), sc (cos), ss (sin) của chiều cuối ----
 * out không giao x, cos, sin (bước 8) nên restrict trên out là đúng; x, cos, sin được tự chồng.
 * Mỗi cặp đọc đủ bốn giá trị rồi mới ghi hai phần tử out.
 *
 * Đường chuyên biệt stride cuối đều bằng 1 (điểm chèn rẻ ở rope_row: so == sx == sc == ss == 1
 * so với it->iso/isx/isc/iss, đã chép vào kế hoạch ở bước 11): duyệt bằng con trỏ tăng dần thay
 * bốn phép nhân stride mỗi phần tử; hai nửa hàng vẫn là i và i + h. Khi stride đều 1,
 * i * 1 == i và (i + h) * 1 == i + h nên cùng phần tử, cùng biểu thức tính (nhất là thứ tự phép
 * trong rope_pair_*), cùng thứ tự duyệt, nên kết quả bit-identical với đường strided. Đường
 * strided/broadcast stride-0 giữ nguyên toàn bộ code cũ bên dưới; chỉ khi cả bốn stride đều 1
 * mới vào đường này (stride 0 hay khác 1 đều rơi về đường cũ).
 */

static void rope_row_f64(double *restrict o, const double *x, const double *c, const double *s,
                         int64_t h, int64_t so, int64_t sx, int64_t sc, int64_t ss) {
    int64_t i;
    for (i = 0; i < h; ++i) {
        double y1;
        double y2;
        rope_pair_f64(x[i * sx], x[(i + h) * sx], c[i * sc], s[i * ss], &y1, &y2);
        o[i * so] = y1;
        o[(i + h) * so] = y2;
    }
}

static void rope_row_f32(float *restrict o, const float *x, const float *c, const float *s,
                         int64_t h, int64_t so, int64_t sx, int64_t sc, int64_t ss) {
    int64_t i;
    for (i = 0; i < h; ++i) {
        float y1;
        float y2;
        rope_pair_f32(x[i * sx], x[(i + h) * sx], c[i * sc], s[i * ss], &y1, &y2);
        o[i * so] = y1;
        o[(i + h) * so] = y2;
    }
}

/* bf16: nâng f32 chính xác, tính f32, RNE một lần khi ghi. */
static void rope_row_bf16(uint16_t *restrict o, const uint16_t *x, const uint16_t *c,
                          const uint16_t *s, int64_t h, int64_t so, int64_t sx, int64_t sc,
                          int64_t ss) {
    int64_t i;
    for (i = 0; i < h; ++i) {
        float x1 = mll_bf16_to_f32(x[i * sx]);
        float x2 = mll_bf16_to_f32(x[(i + h) * sx]);
        float cf = mll_bf16_to_f32(c[i * sc]);
        float sf = mll_bf16_to_f32(s[i * ss]);
        float y1;
        float y2;
        rope_pair_f32(x1, x2, cf, sf, &y1, &y2);
        o[i * so] = mll_f32_to_bf16(y1);
        o[(i + h) * so] = mll_f32_to_bf16(y2);
    }
}

/* f16: như bf16. */
static void rope_row_f16(uint16_t *restrict o, const uint16_t *x, const uint16_t *c,
                         const uint16_t *s, int64_t h, int64_t so, int64_t sx, int64_t sc,
                         int64_t ss) {
    int64_t i;
    for (i = 0; i < h; ++i) {
        float x1 = mll_f16_to_f32(x[i * sx]);
        float x2 = mll_f16_to_f32(x[(i + h) * sx]);
        float cf = mll_f16_to_f32(c[i * sc]);
        float sf = mll_f16_to_f32(s[i * ss]);
        float y1;
        float y2;
        rope_pair_f32(x1, x2, cf, sf, &y1, &y2);
        o[i * so] = mll_f32_to_f16(y1);
        o[(i + h) * so] = mll_f32_to_f16(y2);
    }
}

/*
 * Đường chuyên biệt stride cuối đều bằng 1: con trỏ x, cos, sin tăng dần theo i;
 * hai nửa hàng ở p_x[i] và p_x[i + h], ghi ở p_o[i] và p_o[i + h]. Cùng biểu thức tính
 * và thứ tự đọc-ghi như đường strided phía trên (đọc đủ bốn giá trị rồi mới ghi).
 */

/* ---- Véc hoá hàng unit-stride theo khối cặp ---- */
static __m256 rp_widen8(const uint16_t *p, int is_bf16) {
    if (is_bf16) {
        __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p));
        return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
    }
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}
/* bf16: làn NaN lấy (b >> 16) | 0x40 qua blend như mll_f32_to_bf16; cộng bias làm
 * tròn vào NaN payload cao nhớ tràn qua mũ và dấu, ra số hữu hạn. */
static void rp_narrow8(uint16_t *p, __m256 v, int is_bf16) {
    if (is_bf16) {
        __m256i bits = _mm256_castps_si256(v);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        __m256i rne = _mm256_srli_epi32(
            _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb)), 16);
        __m256i quiet = _mm256_or_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(0x40));
        __m256i isnan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7FFFFFFF)),
                                          _mm256_set1_epi32(0x7F800000));
        __m256i h = _mm256_blendv_epi8(rne, quiet, isnan);
        _mm_storeu_si128((__m128i *)p, _mm_packus_epi32(_mm256_castsi256_si128(h), _mm256_extractf128_si256(h, 1)));
    } else {
        _mm_storeu_si128((__m128i *)p, _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
}
static void rope_row_unit_f64(double *restrict o, const double *x, const double *c,
                              const double *s, int64_t h) {
    const double *px = x;
    const double *pc = c;
    const double *ps = s;
    int64_t i;
    {
        int64_t v = 0;
        for (; v + 4 <= h; v += 4) {
            __m256d x1 = _mm256_loadu_pd(px + v);
            __m256d x2 = _mm256_loadu_pd(px + v + h);
            __m256d cc = _mm256_loadu_pd(pc + v);
            __m256d ss = _mm256_loadu_pd(ps + v);
            __m256d y1 = _mm256_sub_pd(_mm256_mul_pd(x1, cc), _mm256_mul_pd(x2, ss));
            __m256d y2 = _mm256_add_pd(_mm256_mul_pd(x2, cc), _mm256_mul_pd(x1, ss));
            _mm256_storeu_pd(o + v, y1);
            _mm256_storeu_pd(o + v + h, y2);
        }
        for (; v < h; ++v) {
            double y1; double y2;
            rope_pair_f64(px[v], px[v + h], pc[v], ps[v], &y1, &y2);
            o[v] = y1; o[v + h] = y2;
        }
        return;
    }
    for (i = 0; i < h; ++i) {
        double y1;
        double y2;
        rope_pair_f64(px[i], px[i + h], *pc, *ps, &y1, &y2);
        o[i] = y1;
        o[i + h] = y2;
        ++pc;
        ++ps;
    }
}

static void rope_row_unit_f32(float *restrict o, const float *x, const float *c, const float *s,
                              int64_t h) {
    const float *pc = c;
    const float *ps = s;
    int64_t i;
    {
        int64_t v = 0;
        for (; v + 8 <= h; v += 8) {
            __m256 x1 = _mm256_loadu_ps(x + v);
            __m256 x2 = _mm256_loadu_ps(x + v + h);
            __m256 cc = _mm256_loadu_ps(pc + v);
            __m256 ss = _mm256_loadu_ps(ps + v);
            __m256 y1 = _mm256_sub_ps(_mm256_mul_ps(x1, cc), _mm256_mul_ps(x2, ss));
            __m256 y2 = _mm256_add_ps(_mm256_mul_ps(x2, cc), _mm256_mul_ps(x1, ss));
            _mm256_storeu_ps(o + v, y1);
            _mm256_storeu_ps(o + v + h, y2);
        }
        for (; v < h; ++v) {
            float y1; float y2;
            rope_pair_f32(x[v], x[v + h], pc[v], ps[v], &y1, &y2);
            o[v] = y1; o[v + h] = y2;
        }
        return;
    }
    for (i = 0; i < h; ++i) {
        float y1;
        float y2;
        rope_pair_f32(x[i], x[i + h], *pc, *ps, &y1, &y2);
        o[i] = y1;
        o[i + h] = y2;
        ++pc;
        ++ps;
    }
}

/* bf16: nâng f32 chính xác, tính f32, RNE một lần khi ghi. Như đường strided. */
static void rope_row_unit_bf16(uint16_t *restrict o, const uint16_t *x, const uint16_t *c,
                               const uint16_t *s, int64_t h) {
    const uint16_t *pc = c;
    const uint16_t *ps = s;
    int64_t i;
    {
        int64_t v = 0;
        for (; v + 8 <= h; v += 8) {
            __m256 x1 = rp_widen8(x + v, 1);
            __m256 x2 = rp_widen8(x + v + h, 1);
            __m256 cc = rp_widen8(pc + v, 1);
            __m256 ss = rp_widen8(ps + v, 1);
            __m256 y1 = _mm256_sub_ps(_mm256_mul_ps(x1, cc), _mm256_mul_ps(x2, ss));
            __m256 y2 = _mm256_add_ps(_mm256_mul_ps(x2, cc), _mm256_mul_ps(x1, ss));
            rp_narrow8(o + v, y1, 1);
            rp_narrow8(o + v + h, y2, 1);
        }
        for (; v < h; ++v) {
            float x1 = mll_bf16_to_f32(x[v]);
            float x2 = mll_bf16_to_f32(x[v + h]);
            float y1; float y2;
            rope_pair_f32(x1, x2, mll_bf16_to_f32(pc[v]), mll_bf16_to_f32(ps[v]), &y1, &y2);
            o[v] = mll_f32_to_bf16(y1);
            o[v + h] = mll_f32_to_bf16(y2);
        }
        return;
    }
    for (i = 0; i < h; ++i) {
        float x1 = mll_bf16_to_f32(x[i]);
        float x2 = mll_bf16_to_f32(x[i + h]);
        float cf = mll_bf16_to_f32(*pc);
        float sf = mll_bf16_to_f32(*ps);
        float y1;
        float y2;
        rope_pair_f32(x1, x2, cf, sf, &y1, &y2);
        o[i] = mll_f32_to_bf16(y1);
        o[i + h] = mll_f32_to_bf16(y2);
        ++pc;
        ++ps;
    }
}

/* f16: như bf16. */
static void rope_row_unit_f16(uint16_t *restrict o, const uint16_t *x, const uint16_t *c,
                              const uint16_t *s, int64_t h) {
    const uint16_t *pc = c;
    const uint16_t *ps = s;
    int64_t i;
    {
        int64_t v = 0;
        for (; v + 8 <= h; v += 8) {
            __m256 x1 = rp_widen8(x + v, 0);
            __m256 x2 = rp_widen8(x + v + h, 0);
            __m256 cc = rp_widen8(pc + v, 0);
            __m256 ss = rp_widen8(ps + v, 0);
            __m256 y1 = _mm256_sub_ps(_mm256_mul_ps(x1, cc), _mm256_mul_ps(x2, ss));
            __m256 y2 = _mm256_add_ps(_mm256_mul_ps(x2, cc), _mm256_mul_ps(x1, ss));
            rp_narrow8(o + v, y1, 0);
            rp_narrow8(o + v + h, y2, 0);
        }
        for (; v < h; ++v) {
            float x1 = mll_f16_to_f32(x[v]);
            float x2 = mll_f16_to_f32(x[v + h]);
            float y1; float y2;
            rope_pair_f32(x1, x2, mll_f16_to_f32(pc[v]), mll_f16_to_f32(ps[v]), &y1, &y2);
            o[v] = mll_f32_to_f16(y1);
            o[v + h] = mll_f32_to_f16(y2);
        }
        return;
    }
    for (i = 0; i < h; ++i) {
        float x1 = mll_f16_to_f32(x[i]);
        float x2 = mll_f16_to_f32(x[i + h]);
        float cf = mll_f16_to_f32(*pc);
        float sf = mll_f16_to_f32(*ps);
        float y1;
        float y2;
        rope_pair_f32(x1, x2, cf, sf, &y1, &y2);
        o[i] = mll_f32_to_f16(y1);
        o[i + h] = mll_f32_to_f16(y2);
        ++pc;
        ++ps;
    }
}

/* Một hàng bắt đầu ở offset (phần tử) oo, ox, oc, os; chọn hàm theo dtype. */
static void rope_row(int32_t dtype, const rope_iter *it, void *od, const void *xd,
                     const void *cd, const void *sd, int64_t oo, int64_t ox, int64_t oc,
                     int64_t os) {
    /* Chuyên biệt khi cả bốn stride chiều cuối đều bằng 1; còn lại giữ đường cũ nguyên vẹn. */
    if (it->iso == 1 && it->isx == 1 && it->isc == 1 && it->iss == 1) {
        switch (dtype) {
        case MLL_F64:
            rope_row_unit_f64((double *)od + oo, (const double *)xd + ox, (const double *)cd + oc,
                              (const double *)sd + os, it->h);
            break;
        case MLL_F32:
            rope_row_unit_f32((float *)od + oo, (const float *)xd + ox, (const float *)cd + oc,
                              (const float *)sd + os, it->h);
            break;
        case MLL_BF16:
            rope_row_unit_bf16((uint16_t *)od + oo, (const uint16_t *)xd + ox,
                               (const uint16_t *)cd + oc, (const uint16_t *)sd + os, it->h);
            break;
        case MLL_F16:
            rope_row_unit_f16((uint16_t *)od + oo, (const uint16_t *)xd + ox,
                              (const uint16_t *)cd + oc, (const uint16_t *)sd + os, it->h);
            break;
        default:
            break; /* bước 3, 11 đã chặn */
        }
        return;
    }
    switch (dtype) {
    case MLL_F64:
        rope_row_f64((double *)od + oo, (const double *)xd + ox, (const double *)cd + oc,
                     (const double *)sd + os, it->h, it->iso, it->isx, it->isc, it->iss);
        break;
    case MLL_F32:
        rope_row_f32((float *)od + oo, (const float *)xd + ox, (const float *)cd + oc,
                     (const float *)sd + os, it->h, it->iso, it->isx, it->isc, it->iss);
        break;
    case MLL_BF16:
        rope_row_bf16((uint16_t *)od + oo, (const uint16_t *)xd + ox, (const uint16_t *)cd + oc,
                      (const uint16_t *)sd + os, it->h, it->iso, it->isx, it->isc, it->iss);
        break;
    case MLL_F16:
        rope_row_f16((uint16_t *)od + oo, (const uint16_t *)xd + ox, (const uint16_t *)cd + oc,
                     (const uint16_t *)sd + os, it->h, it->iso, it->isx, it->isc, it->iss);
        break;
    default:
        break; /* bước 3, 11 đã chặn */
    }
}

/*
 * Duyệt các hàng theo thứ tự hàng (chỉ số chiều ngoài cuối tăng nhanh nhất); nd = 0 là đúng một
 * hàng. Offset luôn nằm trong khoảng đã kiểm ở bước 7. Trả 1 và dừng ngay khi hàng vừa ghi có NaN.
 */
static int rope_run(int32_t dtype, const rope_iter *it, void *od, const void *xd,
                    const void *cd, const void *sd) {
    const size_t e = mll_dtype_size(dtype);
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t ox = 0;
    int64_t oc = 0;
    int64_t os = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (;;) {
        rope_row(dtype, it, od, xd, cd, sd, oo, ox, oc, os);
        if (mll_row_has_nan(dtype, (const unsigned char *)od + (size_t)oo * e, 2 * it->h,
                            it->iso)) {
            return 1;
        }
        d = it->nd - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                ox += it->sx[d];
                oc += it->sc[d];
                os += it->ss[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            ox -= it->sx[d] * idx[d];
            oc -= it->sc[d] * idx[d];
            os -= it->ss[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) {
            return 0;
        }
    }
}

/* ---- Kiểm ---- */

/* Bước 3: chỉ dtype số thực. */
static int rope_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1
                                                                                          : 0;
}

/* Kích thước chiều d (đánh số theo nd chiều của x) của t, căn phải; chiều thiếu bên trái là 1. */
static int64_t rope_dim(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    return (k < 0) ? 1 : t->shape[k];
}

/* Stride hiệu dụng của t ở chiều d của x: 0 khi chiều đó thiếu hoặc có kích thước 1. */
static int64_t rope_stride(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    if (k < 0 || t->shape[k] == 1) {
        return 0;
    }
    return t->stride[k];
}

/*
 * cos hoặc sin broadcast được vào x.shape[:-1] + [h] : 1 <= ndim <= x.ndim, chiều cuối
 * bằng h, chiều khác bằng chiều của x hoặc bằng 1.
 */
static int rope_table_ok(const mll_tensor *t, const mll_tensor *x, int64_t h) {
    int32_t nd = x->ndim;
    int32_t d;

    if (t->ndim < 1 || t->ndim > nd) {
        return 0;
    }
    if (t->shape[t->ndim - 1] != h) {
        return 0;
    }
    for (d = 0; d < nd - 1; ++d) {
        int64_t n = rope_dim(t, nd, d);
        if (n != 1 && n != x->shape[d]) {
            return 0;
        }
    }
    return 1;
}

/* Bước 4: x.ndim >= 1, D chẵn >= 2; out.shape == x.shape; cos, sin broadcast được. */
static mll_status rope_check_shape(const mll_tensor *out, const mll_tensor *x,
                                   const mll_tensor *tc, const mll_tensor *ts) {
    int64_t dlast;
    int64_t h;
    int32_t d;

    if (x->ndim < 1) {
        return MLL_E_SHAPE;
    }
    dlast = x->shape[x->ndim - 1];
    if (dlast < 2 || (dlast % 2) != 0) {
        return MLL_E_SHAPE;
    }
    h = dlast / 2;
    if (out->ndim != x->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < out->ndim; ++d) {
        if (out->shape[d] != x->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    if (!rope_table_ok(tc, x, h) || !rope_table_ok(ts, x, h)) {
        return MLL_E_SHAPE;
    }
    return MLL_OK;
}

/* Bước 9: chép act_check_dst_layout của act.c (stride 0, điều kiện lồng nhau). */
static mll_status rope_check_dst_layout(const mll_tensor *t) {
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
        /* reach <= span - 1 đã kiểm ở bước 7; giữ để không bao giờ tràn số có dấu. */
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Bước 10: data căn theo kích thước phần tử. */
static int rope_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi v == u * n (n >= 1); so bằng phép chia nên không tràn số. */
static int rope_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/*
 * Bước 11. Chiều cuối của x là chiều cặp (h, stride iso, isx, isc, iss). Các chiều ngoài
 * x.shape[:-1]: bỏ chiều kích thước 1; gộp chiều u (ngoài) với v (trong) khi
 * stride[u] == stride[v] * shape[v] với cả out, x, cos và sin. Kiểm lại bất biến của bước 1-5
 * (phòng thủ): sai thì MLL_E_INVARIANT, chưa ghi gì.
 */
static mll_status rope_plan(rope_iter *it, const mll_tensor *out, const mll_tensor *x,
                            const mll_tensor *tc, const mll_tensor *ts) {
    int32_t nd = x->ndim;
    int32_t last;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;
    int64_t dlast;

    it->nd = 0;
    it->h = 0;
    it->iso = 0;
    it->isx = 0;
    it->isc = 0;
    it->iss = 0;
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
        it->sc[d] = 0;
        it->ss[d] = 0;
    }
    if (nd < 1 || nd > MLL_MAX_DIMS || out->ndim != nd || tc->ndim < 1 || tc->ndim > nd ||
        ts->ndim < 1 || ts->ndim > nd) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1, 4 */
    }
    if (!rope_supported(x->dtype) || out->dtype != x->dtype || tc->dtype != x->dtype ||
        ts->dtype != x->dtype) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 2, 3 */
    }
    last = nd - 1;
    dlast = x->shape[last];
    if (dlast < 2 || (dlast % 2) != 0 || out->shape[last] != dlast ||
        tc->shape[tc->ndim - 1] != dlast / 2 || ts->shape[ts->ndim - 1] != dlast / 2) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 4 */
    }
    it->h = dlast / 2;
    it->iso = out->stride[last];
    it->isx = x->stride[last];
    it->isc = rope_stride(tc, nd, last);
    it->iss = rope_stride(ts, nd, last);

    for (d = 0; d < last; ++d) {
        int64_t cn = rope_dim(tc, nd, d);
        int64_t sn = rope_dim(ts, nd, d);
        if (out->shape[d] != x->shape[d] || (cn != 1 && cn != x->shape[d]) ||
            (sn != 1 && sn != x->shape[d])) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 4 */
        }
        if (x->shape[d] == 1) {
            continue;
        }
        if (x->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 5 */
        }
        it->shape[n] = x->shape[d];
        it->so[n] = out->stride[d];
        it->sx[n] = x->stride[d];
        it->sc[n] = rope_stride(tc, nd, d);
        it->ss[n] = rope_stride(ts, nd, d);
        ++n;
    }
    if (n == 0) {
        it->nd = 0; /* x.shape[:-1] có numel 1: đúng một hàng */
        return MLL_OK;
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        if (rope_eq_mul(it->so[w], it->so[r], len) && rope_eq_mul(it->sx[w], it->sx[r], len) &&
            rope_eq_mul(it->sc[w], it->sc[r], len) && rope_eq_mul(it->ss[w], it->ss[r], len) &&
            it->shape[w] <= INT64_MAX / len) {
            it->shape[w] *= len;
        } else {
            ++w;
            it->shape[w] = len;
        }
        it->so[w] = it->so[r];
        it->sx[w] = it->sx[r];
        it->sc[w] = it->sc[r];
        it->ss[w] = it->ss[r];
    }
    /* Ô từ w + 1 đến n - 1 không còn dùng; đặt lại để kế hoạch sạch. */
    for (d = w + 1; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
        it->sc[d] = 0;
        it->ss[d] = 0;
    }
    it->nd = w + 1;
    return MLL_OK;
}

/* Thân của mll_rope. Thứ tự kiểm đúng như rope.h. */
static mll_status rope_exec(const mll_tensor *out, const mll_tensor *x, const mll_tensor *tc,
                            const mll_tensor *ts) {
    mll_status st;
    uintptr_t olo = 0u;
    uintptr_t ohi = 0u;
    uintptr_t xlo = 0u;
    uintptr_t xhi = 0u;
    uintptr_t clo = 0u;
    uintptr_t chi = 0u;
    uintptr_t slo = 0u;
    uintptr_t shi = 0u;
    rope_iter it;

    /* 1: theo thứ tự tham số. */
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(x);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(tc);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(ts);
    if (st != MLL_OK) {
        return st;
    }
    /* 2 */
    if (out->dtype != x->dtype || tc->dtype != x->dtype || ts->dtype != x->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!rope_supported(x->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4 */
    st = rope_check_shape(out, x, tc, ts);
    if (st != MLL_OK) {
        return st;
    }
    /* 5: out rỗng thì không đọc, không ghi gì. */
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /*
     * 6: sau bước 4, out không rỗng kéo theo x không rỗng; mọi chiều của cos, sin bằng chiều
     * (khác 0) của x hoặc bằng 1, nên cos, sin cũng không rỗng.
     */
    if (out->data == NULL || x->data == NULL || tc->data == NULL || ts->data == NULL) {
        return MLL_E_ARG;
    }
    /* 7 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(tc, &clo, &chi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(ts, &slo, &shi);
    if (st != MLL_OK) {
        return st;
    }
    /* 8: kể cả trùng nhau; x, cos, sin được giao nhau. */
    if (mll_ranges_overlap(olo, ohi, xlo, xhi) || mll_ranges_overlap(olo, ohi, clo, chi) ||
        mll_ranges_overlap(olo, ohi, slo, shi)) {
        return MLL_E_ALIAS;
    }
    /* 9 */
    st = rope_check_dst_layout(out);
    if (st != MLL_OK) {
        return st;
    }
    /* 10 */
    if (rope_misaligned(out) || rope_misaligned(x) || rope_misaligned(tc) ||
        rope_misaligned(ts)) {
        return MLL_E_LAYOUT;
    }
    /* 11 */
    st = rope_plan(&it, out, x, tc, ts);
    if (st != MLL_OK) {
        return st;
    }
    /* 12: từ đây chỉ ghi, không còn đường trả lỗi. */
    if (rope_run(x->dtype, &it, out->data, x->data, tc->data, ts->data)) {
        return mll_rope(out, x, tc, ts, NULL, 0);
    }
    return MLL_OK;
}


MLL_API size_t mll_rope_avx2_workspace(const mll_tensor *out, const mll_tensor *x,
                                      const mll_tensor *cos, const mll_tensor *sin) {
    (void)out; (void)x; (void)cos; (void)sin;
    return 0;
}
MLL_API mll_status mll_rope_avx2(const mll_tensor *out, const mll_tensor *x, const mll_tensor *cos,
                                 const mll_tensor *sin, void *ws, size_t ws_bytes) {
    (void)ws; (void)ws_bytes;
    return rope_exec(out, x, cos, sin);
}

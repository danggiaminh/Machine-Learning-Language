/*
 * fast/avx2/adamw.c: mll_adamw_step_avx2 — đường nhanh của g5/adamw.c. Cùng
 * thứ tự kiểm, alias/layout và các hệ số vô hướng (pow/powf một lần trước
 * vòng). Thân kiểm chép nguyên văn; chỉ vòng ghi trong khi cả bốn tensor
 * cùng stride hiệu dụng theo thứ tự phẳng được vectơ hoá theo khối 8 phần
 * tử bằng mul/add/div/sqrt tách riêng (không FMA), gồm widen/narrow cho
 * bf16/f16. Mọi bố cục khác giữ vòng scalar nguyên văn của ref.
 */
#include "g5/adamw.h"

#include <float.h>
#include <math.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/avx2/adamw.c needs AVX2+FMA (__AVX2__ and __FMA__)"
#endif
#if defined(__FAST_MATH__)
#error "fast/avx2/adamw.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/avx2/adamw.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/avx2/adamw.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/avx2/adamw.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/avx2/adamw.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* ---- Đọc/ghi một phần tử theo dtype ---- */

static float aw_load_f32kind(int32_t dtype, const void *p, int64_t off) {
    if (dtype == MLL_F32) {
        return ((const float *)p)[off];
    }
    if (dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)p)[off]);
    }
    return mll_f16_to_f32(((const uint16_t *)p)[off]);
}

static void aw_store_f32kind(int32_t dtype, void *p, int64_t off, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[off] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[off] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[off] = mll_f32_to_f16(v);
    }
}

/* ---- Kiểm tham số vô hướng (adamw.h) ---- */

/* Với kiểu tính float, giá trị hữu hạn > FLT_MAX cũng bị coi là không hợp lệ
 * đối với các tham số bị chặn bởi miền ngữ nghĩa (beta, eps, wd). Kiểm bằng
 * so sánh trên double trước khi đổi kiểu, không bật cờ FP trên NaN. */
static int aw_scalar_bad(int32_t dtype, double lr, double beta1, double beta2,
                         double weight_decay, double eps) {
    int float_kind = (dtype != MLL_F64);

    if (lr != lr || lr < 0.0 || lr == INFINITY) {
        return 1;
    }
    if (beta1 != beta1 || beta1 < 0.0 || beta1 >= 1.0 || beta2 != beta2 || beta2 < 0.0 ||
        beta2 >= 1.0) {
        return 1;
    }
    if (eps != eps || eps < 0.0 || eps == INFINITY) {
        return 1;
    }
    if (weight_decay != weight_decay || weight_decay < 0.0 || weight_decay == INFINITY) {
        return 1;
    }
    if (float_kind) {
        if (eps > (double)FLT_MAX || weight_decay > (double)FLT_MAX) {
            return 1;
        }
    }
    return 0;
}

static int aw_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

static int aw_same_shape(const mll_tensor *a, const mll_tensor *b) {
    int32_t d;
    if (a->ndim != b->ndim) {
        return 0;
    }
    for (d = 0; d < a->ndim; ++d) {
        if (a->shape[d] != b->shape[d]) {
            return 0;
        }
    }
    return 1;
}

static int aw_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1;
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* Layout của tensor bị ghi (chép khuôn softmax/act): stride 0 ở chiều >1, hoặc tự chồng. */
static mll_status aw_check_dst_layout(const mll_tensor *t) {
    int64_t st[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT;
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
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}


/* ---- Véc hoá khối phần tử độc lập ---- */
/* Cả bốn toán hạng liền khối theo hàng (stride của chiều d bằng tích các chiều
   sau nó) thì quét phẳng được. */
static int aw_all_contiguous(const mll_tensor *p, const mll_tensor *g,
                             const mll_tensor *m, const mll_tensor *v) {
    int32_t d;
    int64_t expect = 1;
    if (p->ndim != g->ndim || p->ndim != m->ndim || p->ndim != v->ndim) return 0;
    for (d = p->ndim - 1; d >= 0; --d) {
        if (p->shape[d] <= 1) continue;
        if (p->stride[d] != expect || g->stride[d] != expect ||
            m->stride[d] != expect || v->stride[d] != expect) {
            return 0;
        }
        expect *= p->shape[d];
    }
    return 1;
}
static void aw_apply8_f32(float *restrict pp, const float *restrict gg,
                          float *restrict mm, float *restrict vv, int64_t n,
                          float b1, float b2, float c1, float c2,
                          float bc1, float bc2, float lr, float lrwd, float eps) {
    __m256 vb1 = _mm256_set1_ps(b1); __m256 vb2 = _mm256_set1_ps(b2);
    __m256 vc1 = _mm256_set1_ps(c1); __m256 vc2 = _mm256_set1_ps(c2);
    __m256 vbc1 = _mm256_set1_ps(bc1); __m256 vbc2 = _mm256_set1_ps(bc2);
    __m256 vlr = _mm256_set1_ps(lr); __m256 vlrwd = _mm256_set1_ps(lrwd);
    __m256 veps = _mm256_set1_ps(eps);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 p = _mm256_loadu_ps(pp + i);
        __m256 g = _mm256_loadu_ps(gg + i);
        __m256 m = _mm256_loadu_ps(mm + i);
        __m256 v = _mm256_loadu_ps(vv + i);
        __m256 m2 = _mm256_add_ps(_mm256_mul_ps(vb1, m), _mm256_mul_ps(vc1, g));
        __m256 v2 = _mm256_add_ps(_mm256_mul_ps(vb2, v), _mm256_mul_ps(_mm256_mul_ps(vc2, g), g));
        __m256 mhat = _mm256_div_ps(m2, vbc1);
        __m256 vhat = _mm256_div_ps(v2, vbc2);
        __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(vhat), veps);
        __m256 stepv = _mm256_mul_ps(vlr, mhat);
        __m256 decayed = _mm256_sub_ps(p, _mm256_mul_ps(vlrwd, p));
        __m256 p2 = _mm256_sub_ps(decayed, _mm256_div_ps(stepv, denom));
        _mm256_storeu_ps(mm + i, m2);
        _mm256_storeu_ps(vv + i, v2);
        _mm256_storeu_ps(pp + i, p2);
    }
    for (; i < n; ++i) {
        float p = pp[i]; float g = gg[i]; float m = mm[i]; float v = vv[i];
        float m2 = b1 * m + c1 * g;
        float v2 = b2 * v + c2 * g * g;
        float mhat = m2 / bc1;
        float vhat = v2 / bc2;
        float denom = sqrtf(vhat) + eps;
        float stepv = lr * mhat;
        float decayed = p - lrwd * p;
        float p2 = decayed - stepv / denom;
        mm[i] = m2; vv[i] = v2; pp[i] = p2;
    }
}
static void aw_apply4_f64(double *restrict pp, const double *restrict gg,
                          double *restrict mm, double *restrict vv, int64_t n,
                          double b1, double b2, double c1, double c2,
                          double bc1, double bc2, double lr, double lrwd, double eps) {
    __m256d vb1 = _mm256_set1_pd(b1); __m256d vb2 = _mm256_set1_pd(b2);
    __m256d vc1 = _mm256_set1_pd(c1); __m256d vc2 = _mm256_set1_pd(c2);
    __m256d vbc1 = _mm256_set1_pd(bc1); __m256d vbc2 = _mm256_set1_pd(bc2);
    __m256d vlr = _mm256_set1_pd(lr); __m256d vlrwd = _mm256_set1_pd(lrwd);
    __m256d veps = _mm256_set1_pd(eps);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d p = _mm256_loadu_pd(pp + i);
        __m256d g = _mm256_loadu_pd(gg + i);
        __m256d m = _mm256_loadu_pd(mm + i);
        __m256d v = _mm256_loadu_pd(vv + i);
        __m256d m2 = _mm256_add_pd(_mm256_mul_pd(vb1, m), _mm256_mul_pd(vc1, g));
        __m256d v2 = _mm256_add_pd(_mm256_mul_pd(vb2, v), _mm256_mul_pd(_mm256_mul_pd(vc2, g), g));
        __m256d mhat = _mm256_div_pd(m2, vbc1);
        __m256d vhat = _mm256_div_pd(v2, vbc2);
        __m256d denom = _mm256_add_pd(_mm256_sqrt_pd(vhat), veps);
        __m256d stepv = _mm256_mul_pd(vlr, mhat);
        __m256d decayed = _mm256_sub_pd(p, _mm256_mul_pd(vlrwd, p));
        __m256d p2 = _mm256_sub_pd(decayed, _mm256_div_pd(stepv, denom));
        _mm256_storeu_pd(mm + i, m2);
        _mm256_storeu_pd(vv + i, v2);
        _mm256_storeu_pd(pp + i, p2);
    }
    for (; i < n; ++i) {
        double p = pp[i]; double g = gg[i]; double m = mm[i]; double v = vv[i];
        double m2 = b1 * m + c1 * g;
        double v2 = b2 * v + c2 * g * g;
        double mhat = m2 / bc1;
        double vhat = v2 / bc2;
        double denom = sqrt(vhat) + eps;
        double stepv = lr * mhat;
        double decayed = p - lrwd * p;
        double p2 = decayed - stepv / denom;
        mm[i] = m2; vv[i] = v2; pp[i] = p2;
    }
}
static __m256 aw_widen8(const uint16_t *p, int is_bf16) {
    if (is_bf16) {
        __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p));
        return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
    }
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}
/* 8 f32 về half. bf16: làn NaN lấy (b >> 16) | 0x40 qua blend như mll_f32_to_bf16;
 * cộng bias làm tròn vào NaN payload cao nhớ tràn qua mũ và dấu, ra số hữu hạn. */
static void aw_narrow8(uint16_t *p, __m256 v, int is_bf16) {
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
static void aw_apply8_half(uint16_t *restrict pp, const uint16_t *restrict gg,
                           uint16_t *restrict mm, uint16_t *restrict vv, int64_t n, int is_bf16,
                           float b1, float b2, float c1, float c2,
                           float bc1, float bc2, float lr, float lrwd, float eps) {
    __m256 vb1 = _mm256_set1_ps(b1); __m256 vb2 = _mm256_set1_ps(b2);
    __m256 vc1 = _mm256_set1_ps(c1); __m256 vc2 = _mm256_set1_ps(c2);
    __m256 vbc1 = _mm256_set1_ps(bc1); __m256 vbc2 = _mm256_set1_ps(bc2);
    __m256 vlr = _mm256_set1_ps(lr); __m256 vlrwd = _mm256_set1_ps(lrwd);
    __m256 veps = _mm256_set1_ps(eps);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 p = aw_widen8(pp + i, is_bf16);
        __m256 g = aw_widen8(gg + i, is_bf16);
        __m256 m = aw_widen8(mm + i, is_bf16);
        __m256 v = aw_widen8(vv + i, is_bf16);
        __m256 m2 = _mm256_add_ps(_mm256_mul_ps(vb1, m), _mm256_mul_ps(vc1, g));
        __m256 v2 = _mm256_add_ps(_mm256_mul_ps(vb2, v), _mm256_mul_ps(_mm256_mul_ps(vc2, g), g));
        __m256 mhat = _mm256_div_ps(m2, vbc1);
        __m256 vhat = _mm256_div_ps(v2, vbc2);
        __m256 denom = _mm256_add_ps(_mm256_sqrt_ps(vhat), veps);
        __m256 stepv = _mm256_mul_ps(vlr, mhat);
        __m256 decayed = _mm256_sub_ps(p, _mm256_mul_ps(vlrwd, p));
        __m256 p2 = _mm256_sub_ps(decayed, _mm256_div_ps(stepv, denom));
        aw_narrow8(mm + i, m2, is_bf16);
        aw_narrow8(vv + i, v2, is_bf16);
        aw_narrow8(pp + i, p2, is_bf16);
    }
    for (; i < n; ++i) {
        float p = aw_load_f32kind(is_bf16 ? MLL_BF16 : MLL_F16, pp, i);
        float g = aw_load_f32kind(is_bf16 ? MLL_BF16 : MLL_F16, gg, i);
        float m = aw_load_f32kind(is_bf16 ? MLL_BF16 : MLL_F16, mm, i);
        float v = aw_load_f32kind(is_bf16 ? MLL_BF16 : MLL_F16, vv, i);
        float m2 = b1 * m + c1 * g;
        float v2 = b2 * v + c2 * g * g;
        float mhat = m2 / bc1;
        float vhat = v2 / bc2;
        float denom = sqrtf(vhat) + eps;
        float stepv = lr * mhat;
        float decayed = p - lrwd * p;
        float p2 = decayed - stepv / denom;
        aw_store_f32kind(is_bf16 ? MLL_BF16 : MLL_F16, mm, i, m2);
        aw_store_f32kind(is_bf16 ? MLL_BF16 : MLL_F16, vv, i, v2);
        aw_store_f32kind(is_bf16 ? MLL_BF16 : MLL_F16, pp, i, p2);
    }
}

/* ---- Hệ số vô hướng của kiểu tính float: chép nguyên văn g5/adamw.c ----
 * f32: c, bc tính ở double từ beta double rồi ép float một lần;
 * bf16/f16 tính c, bc ở float khi (float)beta < 1, và dùng hệ số double khi
 * (float)beta thành 1.0f (tính ở float khi đó cho 0/0). Lý do và chặn dưới
 * bc > 0: g5/adamw.c. */
static void aw_coef_f32kind(int32_t dtype, double beta, int64_t t, float *b, float *c,
                            float *bc) {
    float bf = (float)beta;
    *b = bf;
    if (dtype != MLL_F32 && bf < 1.0f) {
        *c = 1.0f - bf;
        *bc = 1.0f - powf(bf, (float)t);
        return;
    }
    *c = (float)(1.0 - beta);
    *bc = (float)(1.0 - pow(beta, (double)t));
}

/* ---- Thân ---- */

static mll_status aw_exec(const mll_tensor *param, const mll_tensor *grad,
                          const mll_tensor *exp_avg, const mll_tensor *exp_avg_sq,
                          int64_t step, double lr_d, double beta1_d, double beta2_d,
                          double wd_d, double eps_d) {
    mll_status st;
    uintptr_t plo = 0u, phi = 0u, glo = 0u, ghi = 0u, mlo = 0u, mhi = 0u, vlo = 0u, vhi = 0u;
    mll_tensor cp, cg, cm, cv;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int64_t t;
    int32_t d;

    /* 1 */
    st = mll_tensor_check(param);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(exp_avg);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(exp_avg_sq);
    if (st != MLL_OK) return st;
    /* 2 */
    if (grad->dtype != param->dtype || exp_avg->dtype != param->dtype ||
        exp_avg_sq->dtype != param->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!aw_supported(param->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    if (step < 0 || step == INT64_MAX) return MLL_E_ARG;
    if (aw_scalar_bad(param->dtype, lr_d, beta1_d, beta2_d, wd_d, eps_d)) return MLL_E_ARG;
    /* 5 */
    if (!aw_same_shape(param, grad) || !aw_same_shape(param, exp_avg) ||
        !aw_same_shape(param, exp_avg_sq)) {
        return MLL_E_SHAPE;
    }
    /* 6 */
    if (mll_tensor_is_empty(param)) return MLL_OK;
    /* 7 */
    if (param->data == NULL || grad->data == NULL || exp_avg->data == NULL ||
        exp_avg_sq->data == NULL) {
        return MLL_E_ARG;
    }
    /* 8 */
    st = mll_tensor_byte_range(param, &plo, &phi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(grad, &glo, &ghi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(exp_avg, &mlo, &mhi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(exp_avg_sq, &vlo, &vhi);
    if (st != MLL_OK) return st;
    /* 9: alias giữa các tensor khác nhau; tự giao của từng inout được phép. */
    if (mll_ranges_overlap(plo, phi, glo, ghi) || mll_ranges_overlap(plo, phi, mlo, mhi) ||
        mll_ranges_overlap(plo, phi, vlo, vhi) || mll_ranges_overlap(glo, ghi, mlo, mhi) ||
        mll_ranges_overlap(glo, ghi, vlo, vhi) || mll_ranges_overlap(mlo, mhi, vlo, vhi)) {
        return MLL_E_ALIAS;
    }
    /* 10 */
    st = aw_check_dst_layout(param);
    if (st != MLL_OK) return st;
    st = aw_check_dst_layout(exp_avg);
    if (st != MLL_OK) return st;
    st = aw_check_dst_layout(exp_avg_sq);
    if (st != MLL_OK) return st;
    if (aw_misaligned(param) || aw_misaligned(grad) || aw_misaligned(exp_avg) ||
        aw_misaligned(exp_avg_sq)) {
        return MLL_E_LAYOUT;
    }
    /* 11/12: chụp descriptor trước khi ghi, rồi vòng ghi không lỗi. */
    cp = *param;
    cg = *grad;
    cm = *exp_avg;
    cv = *exp_avg_sq;
    t = step + 1;

    if (cp.dtype == MLL_F64) {
        double b1 = beta1_d;
        double b2 = beta2_d;
        double c1 = 1.0 - b1;
        double c2 = 1.0 - b2;
        double bc1 = 1.0 - pow(b1, (double)t);
        double bc2 = 1.0 - pow(b2, (double)t);
        double lrwd = lr_d * wd_d;
        int64_t off64_g = 0, off64_m = 0, off64_v = 0;
        if (aw_all_contiguous(&cp, &cg, &cm, &cv)) {
            int64_t total = 1;
            int32_t dd;
            for (dd = 0; dd < cp.ndim; ++dd) total *= cp.shape[dd];
            aw_apply4_f64((double *)cp.data, (const double *)cg.data,
                          (double *)cm.data, (double *)cv.data, total,
                          b1, b2, c1, c2, bc1, bc2, lr_d, lrwd, eps_d);
            return MLL_OK;
        }

        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        off = 0;
        off64_g = 0;
        off64_m = 0;
        off64_v = 0;
        for (;;) {
            double p = ((const double *)cp.data)[off];
            double g = ((const double *)cg.data)[off64_g];
            double m = ((const double *)cm.data)[off64_m];
            double v = ((const double *)cv.data)[off64_v];
            double m2 = b1 * m + c1 * g;
            double v2 = b2 * v + c2 * g * g;
            double mhat = m2 / bc1;
            double vhat = v2 / bc2;
            double denom = sqrt(vhat) + eps_d;
            double stepv = lr_d * mhat;
            double decayed = p - lrwd * p;
            double p2 = decayed - stepv / denom;

            ((double *)cm.data)[off64_m] = m2;
            ((double *)cv.data)[off64_v] = v2;
            ((double *)cp.data)[off] = p2;

            d = cp.ndim - 1;
            while (d >= 0) {
                if (idx[d] + 1 < cp.shape[d]) {
                    idx[d] += 1;
                    off += cp.stride[d];
                    off64_g += cg.stride[d];
                    off64_m += cm.stride[d];
                    off64_v += cv.stride[d];
                    break;
                }
                off -= cp.stride[d] * idx[d];
                off64_g -= cg.stride[d] * idx[d];
                off64_m -= cm.stride[d] * idx[d];
                off64_v -= cv.stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
        return MLL_OK;
    }

    {
        float lr = (float)lr_d;
        float b1 = 0.0f, b2 = 0.0f, c1 = 0.0f, c2 = 0.0f, bc1 = 0.0f, bc2 = 0.0f;
        float wd = (float)wd_d;
        float eps = (float)eps_d;
        float lrwd = lr * wd;
        int64_t off_g = 0, off_m = 0, off_v = 0;
        aw_coef_f32kind(cp.dtype, beta1_d, t, &b1, &c1, &bc1);
        aw_coef_f32kind(cp.dtype, beta2_d, t, &b2, &c2, &bc2);
        /* Phòng thủ như ref (bước 11, chưa ghi byte nào). */
        if (!(bc1 > 0.0f) || !(bc2 > 0.0f)) return MLL_E_INVARIANT;
        if (aw_all_contiguous(&cp, &cg, &cm, &cv)) {
            int64_t total = 1;
            int32_t dd;
            for (dd = 0; dd < cp.ndim; ++dd) total *= cp.shape[dd];
            if (cp.dtype == MLL_F32) {
                aw_apply8_f32((float *)cp.data, (const float *)cg.data,
                              (float *)cm.data, (float *)cv.data, total,
                              b1, b2, c1, c2, bc1, bc2, lr, lrwd, eps);
            } else {
                aw_apply8_half((uint16_t *)cp.data, (const uint16_t *)cg.data,
                               (uint16_t *)cm.data, (uint16_t *)cv.data, total,
                               cp.dtype == MLL_BF16, b1, b2, c1, c2, bc1, bc2, lr, lrwd, eps);
            }
            return MLL_OK;
        }

        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        off = 0;
        off_g = 0;
        off_m = 0;
        off_v = 0;
        for (;;) {
            float p = aw_load_f32kind(cp.dtype, cp.data, off);
            float g = aw_load_f32kind(cg.dtype, cg.data, off_g);
            float m = aw_load_f32kind(cm.dtype, cm.data, off_m);
            float v = aw_load_f32kind(cv.dtype, cv.data, off_v);
            float m2 = b1 * m + c1 * g;
            float v2 = b2 * v + c2 * g * g;
            float mhat = m2 / bc1;
            float vhat = v2 / bc2;
            float denom = sqrtf(vhat) + eps;
            float stepv = lr * mhat;
            float decayed = p - lrwd * p;
            float p2 = decayed - stepv / denom;

            aw_store_f32kind(cm.dtype, cm.data, off_m, m2);
            aw_store_f32kind(cv.dtype, cv.data, off_v, v2);
            aw_store_f32kind(cp.dtype, cp.data, off, p2);

            d = cp.ndim - 1;
            while (d >= 0) {
                if (idx[d] + 1 < cp.shape[d]) {
                    idx[d] += 1;
                    off += cp.stride[d];
                    off_g += cg.stride[d];
                    off_m += cm.stride[d];
                    off_v += cv.stride[d];
                    break;
                }
                off -= cp.stride[d] * idx[d];
                off_g -= cg.stride[d] * idx[d];
                off_m -= cm.stride[d] * idx[d];
                off_v -= cv.stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
        return MLL_OK;
    }
}


MLL_API size_t mll_adamw_step_avx2_workspace(const mll_tensor *param, const mll_tensor *grad,
                                            const mll_tensor *exp_avg, const mll_tensor *exp_avg_sq,
                                            int64_t step, double lr, double beta1, double beta2,
                                            double weight_decay, double eps) {
    (void)param; (void)grad; (void)exp_avg; (void)exp_avg_sq;
    (void)step; (void)lr; (void)beta1; (void)beta2; (void)weight_decay; (void)eps;
    return 0;
}
MLL_API mll_status mll_adamw_step_avx2(const mll_tensor *param, const mll_tensor *grad,
                                      const mll_tensor *exp_avg, const mll_tensor *exp_avg_sq,
                                      int64_t step, double lr, double beta1, double beta2,
                                      double weight_decay, double eps, void *ws, size_t ws_bytes) {
    (void)ws; (void)ws_bytes;
    return aw_exec(param, grad, exp_avg, exp_avg_sq, step, lr, beta1, beta2, weight_decay, eps);
}

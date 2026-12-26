/*
 * fast/avx2/cross_entropy.c: mll_cross_entropy_avx2 — đường nhanh AVX2 của
 * g5/cross_entropy.c. Cùng thứ tự kiểm (gồm quét toàn bộ nhãn trước khi ghi)
 * và mã lỗi; thân kiểm chép nguyên văn từ g5/cross_entropy.c.
 *
 * Chỉ hàng f32 unit-stride (logits dtype f32 và stride cuối sx == 1) dùng
 * exp8/max/sum vectơ: max vectơ phát hiện NaN từng khối 8; hàng chứa NaN
 * hoặc max không hữu hạn quay về đúng thân scalar f32 của ref (xét cả tail
 * trước mọi phép exp). exp dùng fa_exp8 (Cephes Cody-Waite, chép từ
 * fast/avx2/softmax.c) với d = x - m <= 0, tail < 8 bằng fa_exp_tail; tổng, log
 * và loss tính ở double như ref nên sai số thuộc dung sai của f32. Mọi dtype,
 * stride và hàng còn lại giữ thân scalar nguyên văn của ref (bf16/f16 giữ
 * cộng tuần tự double với expf từng phần tử như ref). Workspace vẫn 0.
 */
#include "g5/cross_entropy.h"

#include <float.h>
#include <math.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/avx2/cross_entropy.c needs AVX2+FMA (__AVX2__ and __FMA__)"
#endif
#if defined(__FAST_MATH__)
#error "fast/avx2/cross_entropy.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/avx2/cross_entropy.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/avx2/cross_entropy.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/avx2/cross_entropy.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/avx2/cross_entropy.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* ---- Đọc/ghi theo dtype ---- */

static float ce_load_f32kind(int32_t dtype, const void *x, int64_t off) {
    if (dtype == MLL_F32) {
        return ((const float *)x)[off];
    }
    if (dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)x)[off]);
    }
    return mll_f16_to_f32(((const uint16_t *)x)[off]);
}

/* Đọc i64 qua uint64_t rồi đổi bù hai thủ công: không phụ thuộc cast tràn. */
static int64_t ce_load_i64(const void *x, int64_t off) {
    uint64_t u = ((const uint64_t *)x)[off];
    if (u <= (uint64_t)INT64_MAX) {
        return (int64_t)u;
    }
    return -1 - (int64_t)(UINT64_MAX - u);
}

static void ce_store_result(int32_t dtype, void *out, double v64, float v32) {
    if (dtype == MLL_F64) {
        ((double *)out)[0] = v64;
    } else if (dtype == MLL_F32) {
        ((float *)out)[0] = v32;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)out)[0] = mll_f32_to_bf16(v32);
    } else { /* MLL_F16 */
        ((uint16_t *)out)[0] = mll_f32_to_f16(v32);
    }
}

/* loss_r = (m - x_y) + log(s) ở double: m và x_y triệt tiêu trước khi cộng log(s),
 * nên loss nhỏ không mất khi logit rất lớn. */
static double ce_loss_f32kind(float m, double s, float xy) {
    return ((double)m - (double)xy) + log(s);
}

/* ---- Kiểm ---- */

static int ce_supported_float(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

/* checked numel: 0 nếu rỗng, -1 nếu tràn int64. Descriptor đã qua bước 1. */
static int64_t ce_checked_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t i;
    if (mll_tensor_is_empty(t)) {
        return 0;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (n > INT64_MAX / t->shape[i]) {
            return -1;
        }
        n *= t->shape[i];
    }
    return n;
}

static int ce_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1;
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static mll_status ce_check_shape(const mll_tensor *out, const mll_tensor *logits,
                                 const mll_tensor *target) {
    int32_t d;
    if (logits->ndim < 1 || out->ndim != 0) {
        return MLL_E_SHAPE;
    }
    if (target->ndim != logits->ndim - 1) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < target->ndim; ++d) {
        if (target->shape[d] != logits->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

/* Bước 10 phòng thủ: lặp lại các bất biến đã kiểm ở bước 2-4 và số hàng. */
static mll_status ce_check_invariants(const mll_tensor *out, const mll_tensor *logits,
                                      const mll_tensor *target, int64_t rows) {
    if (out->ndim != 0 || logits->ndim < 1 || logits->ndim > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT;
    }
    if (target->ndim != logits->ndim - 1 || out->dtype != logits->dtype ||
        !ce_supported_float(logits->dtype) || target->dtype != MLL_I64) {
        return MLL_E_INVARIANT;
    }
    if (ce_check_shape(out, logits, target) != MLL_OK ||
        ce_checked_numel(target) != rows || ce_checked_numel(logits) < 0) {
        return MLL_E_INVARIANT;
    }
    return MLL_OK;
}


/* ---- exp8/max/sum vectơ cho hàng f32 unit-stride (chép từ fast softmax) ---- */
static __m256 ce_exp8(__m256 d) {
    const __m256 floor_d = _mm256_set1_ps(-87.336544f);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 dc = _mm256_max_ps(d, floor_d);
    __m256 kr = _mm256_round_ps(_mm256_mul_ps(dc, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256i ki = _mm256_cvtps_epi32(kr);
    __m256 kf = _mm256_cvtepi32_ps(ki);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, dc);
    __m256 z; __m256 e; __m256 o; __m256i bits; __m256 tiny;
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    z = _mm256_mul_ps(r, r);
    e = _mm256_set1_ps(1.0f / 3628800.0f);
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f / 40320.0f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f / 720.0f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f / 24.0f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(0.5f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f));
    o = _mm256_set1_ps(1.0f / 362880.0f);
    o = _mm256_fmadd_ps(o, z, _mm256_set1_ps(1.0f / 5040.0f));
    o = _mm256_fmadd_ps(o, z, _mm256_set1_ps(1.0f / 120.0f));
    o = _mm256_fmadd_ps(o, z, _mm256_set1_ps(1.0f / 6.0f));
    o = _mm256_fmadd_ps(o, z, _mm256_set1_ps(1.0f));
    e = _mm256_fmadd_ps(r, o, e);
    bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    e = _mm256_mul_ps(e, _mm256_castsi256_ps(bits));
    tiny = _mm256_cmp_ps(d, _mm256_set1_ps(-100.0f), _CMP_LT_OQ);
    e = _mm256_blendv_ps(e, _mm256_setzero_ps(), tiny);
    return e;
}
static float ce_exp_tail(float d) {
    if (d < -100.0f) return 0.0f;
    if (d < -87.336544f) return expf(-87.336544f);
    return expf(d);
}
static double ce_hsum4_pd(__m256d v) {
    __m128d t = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
}
static float ce_hmax8(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 0, 3, 2)));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(0, 1, 0, 1)));
    return _mm_cvtss_f32(m);
}
/* Trả 1 khi tính trọn loss_r bằng vectơ; 0 khi hàng phải về scalar (NaN hoặc
 * max không hữu hạn được phát hiện trước xấp xỉ). Chỉ gọi khi sx == 1. */
static int ce_row_f32_vec(const float *x, int64_t classes, int64_t y, double *loss_out) {
    __m256 vm = _mm256_set1_ps(-INFINITY);
    int64_t j = 0;
    float m; double s;
    __m256d lo; __m256d hi; __m256 mv;
    if (classes < 8) return 0;
    while (j + 8 <= classes) {
        __m256 v = _mm256_loadu_ps(x + j);
        if (_mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)) != 0) return 0;
        vm = _mm256_max_ps(vm, v);
        j += 8;
    }
    m = ce_hmax8(vm);
    while (j < classes) {
        float v = x[j];
        if (v != v) return 0;
        if (v > m) m = v;
        ++j;
    }
    if (!isfinite(m)) return 0;
    mv = _mm256_set1_ps(m);
    lo = _mm256_setzero_pd();
    hi = _mm256_setzero_pd();
    j = 0;
    while (j + 8 <= classes) {
        __m256 e = ce_exp8(_mm256_sub_ps(_mm256_loadu_ps(x + j), mv));
        lo = _mm256_add_pd(lo, _mm256_cvtps_pd(_mm256_castps256_ps128(e)));
        hi = _mm256_add_pd(hi, _mm256_cvtps_pd(_mm256_extractf128_ps(e, 1)));
        j += 8;
    }
    s = ce_hsum4_pd(_mm256_add_pd(lo, hi));
    while (j < classes) {
        s = s + (double)ce_exp_tail(x[j] - m);
        ++j;
    }
    *loss_out = ce_loss_f32kind(m, s, x[y]);
    return 1;
}

static mll_status ce_exec(const mll_tensor *out, const mll_tensor *logits,
                          const mll_tensor *target) {
    mll_status st;
    uintptr_t olo = 0u, ohi = 0u, xlo = 0u, xhi = 0u, tlo = 0u, thi = 0u;
    int64_t rows;
    int64_t classes;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off_t = 0;
    int32_t d;

    /* 1 */
    st = mll_tensor_check(out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(logits);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(target);
    if (st != MLL_OK) return st;
    /* 2 */
    if (out->dtype != logits->dtype) return MLL_E_DTYPE;
    if (target->dtype != MLL_I64) return MLL_E_DTYPE;
    /* 3 */
    if (!ce_supported_float(logits->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    st = ce_check_shape(out, logits, target);
    if (st != MLL_OK) return st;
    rows = ce_checked_numel(target);
    classes = logits->shape[logits->ndim - 1];
    if (rows < 0 || ce_checked_numel(logits) < 0) return MLL_E_SHAPE;
    /* 4b: C = 0, N > 0: mọi nhãn đều ngoài [0, 0). Trả INDEX trước khi đòi data
     * của logits rỗng/target (xem header); out chưa bị ghi. */
    if (classes == 0 && rows > 0) return MLL_E_INDEX;
    /* 5 */
    if (out->data == NULL) return MLL_E_ARG;
    if (rows > 0 && (logits->data == NULL || target->data == NULL)) return MLL_E_ARG;
    /* 6 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(logits, &xlo, &xhi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(target, &tlo, &thi);
    if (st != MLL_OK) return st;
    /* 7 */
    if (mll_ranges_overlap(olo, ohi, xlo, xhi) || mll_ranges_overlap(olo, ohi, tlo, thi)) {
        return MLL_E_ALIAS;
    }
    /* 8 */
    if (ce_misaligned(out)) return MLL_E_LAYOUT;
    if (rows > 0 && (ce_misaligned(logits) || ce_misaligned(target))) return MLL_E_LAYOUT;

    /* 9: quét toàn bộ nhãn trước byte ghi đầu tiên. */
    if (rows > 0) {
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        off_t = 0;
        for (;;) {
            int64_t y = ce_load_i64(target->data, off_t);
            if (y < 0 || y >= classes) return MLL_E_INDEX;
            d = target->ndim - 1;
            while (d >= 0) {
                if (idx[d] + 1 < target->shape[d]) {
                    idx[d] += 1;
                    off_t += target->stride[d];
                    break;
                }
                off_t -= target->stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
    }
    /* 10 */
    st = ce_check_invariants(out, logits, target, rows);
    if (st != MLL_OK) return st;

    /* 11: ghi. Số hàng 0 -> NaN (xem header). */
    if (rows == 0) {
        double v64 = 0.0 / 0.0;
        float v32 = 0.0f / 0.0f;
        ce_store_result(logits->dtype, out->data, v64, v32);
        return MLL_OK;
    }

    {
        int64_t sx = logits->stride[logits->ndim - 1];
        int64_t off_x = 0;
        double acc64 = 0.0;

        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        off_t = 0;
        off_x = 0;
        for (;;) {
            int64_t y = ce_load_i64(target->data, off_t);
            if (logits->dtype == MLL_F64) {
                const double *x = (const double *)logits->data;
                double m = x[off_x];
                double s = 0.0;
                double lse;
                double loss;
                int64_t j;
                for (j = 1; j < classes; ++j) {
                    double v = x[off_x + j * sx];
                    if (v != v) {
                        m = v;
                        break;
                    }
                    if (v > m) m = v;
                }
                for (j = 0; j < classes; ++j) {
                    double v = x[off_x + j * sx];
                    double e = exp(v - m);
                    s = s + e;
                }
                lse = m + log(s);
                loss = lse - x[off_x + y * sx];
                acc64 = acc64 + loss;
            } else if (logits->dtype == MLL_F32 && sx == 1) {
                double loss;
                if (ce_row_f32_vec((const float *)logits->data + off_x, classes, y, &loss) != 0) {
                    acc64 = acc64 + loss;
                } else {
                    float m = ce_load_f32kind(logits->dtype, logits->data, off_x);
                    double s = 0.0;
                    int64_t j;
                    for (j = 1; j < classes; ++j) {
                        float v = ce_load_f32kind(logits->dtype, logits->data, off_x + j * sx);
                        if (v != v) { m = v; break; }
                        if (v > m) m = v;
                    }
                    for (j = 0; j < classes; ++j) {
                        float v = ce_load_f32kind(logits->dtype, logits->data, off_x + j * sx);
                        s = s + (double)expf(v - m);
                    }
                    acc64 = acc64 + ce_loss_f32kind(
                        m, s, ce_load_f32kind(logits->dtype, logits->data, off_x + y * sx));
                }
            } else {
                float m = ce_load_f32kind(logits->dtype, logits->data, off_x);
                double s = 0.0;
                int64_t j;
                for (j = 1; j < classes; ++j) {
                    float v = ce_load_f32kind(logits->dtype, logits->data, off_x + j * sx);
                    if (v != v) {
                        m = v;
                        break;
                    }
                    if (v > m) m = v;
                }
                for (j = 0; j < classes; ++j) {
                    float v = ce_load_f32kind(logits->dtype, logits->data, off_x + j * sx);
                    s = s + (double)expf(v - m);
                }
                acc64 = acc64 + ce_loss_f32kind(
                    m, s, ce_load_f32kind(logits->dtype, logits->data, off_x + y * sx));
            }
            d = target->ndim - 1;
            while (d >= 0) {
                if (idx[d] + 1 < target->shape[d]) {
                    idx[d] += 1;
                    off_x += logits->stride[d];
                    off_t += target->stride[d];
                    break;
                }
                off_x -= logits->stride[d] * idx[d];
                off_t -= target->stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) {
                break; /* seen == rows đã bảo đảm ở bước 10; không còn đường lỗi sau khi ghi */
            }
        }
        if (logits->dtype == MLL_F64) {
            double r = acc64 / (double)rows;
            ce_store_result(logits->dtype, out->data, r, 0.0f);
        } else {
            float r = (float)(acc64 / (double)rows);
            ce_store_result(logits->dtype, out->data, 0.0, r);
        }
        return MLL_OK;
    }
}


MLL_API size_t mll_cross_entropy_avx2_workspace(const mll_tensor *out, const mll_tensor *logits,
                                                const mll_tensor *target) {
    (void)out; (void)logits; (void)target;
    return 0;
}
MLL_API mll_status mll_cross_entropy_avx2(const mll_tensor *out, const mll_tensor *logits,
                                          const mll_tensor *target, void *ws, size_t ws_bytes) {
    (void)ws; (void)ws_bytes;
    return ce_exec(out, logits, target);
}

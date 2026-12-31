/*
 * cross_entropy.c: mll_cross_entropy. Phạm vi, công thức, thứ tự kiểm, mã lỗi:
 * cross_entropy.h. Helper kiểm chép khuôn từ ref/softmax.c, ref/embedding.c và
 * ref/reduce.c; vòng duyệt hàng chép khuôn odometer của reduce/softmax.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 * Chỉ gọi libm: expf (f32, bf16, f16), exp (f64), log.
 */
#include "cross_entropy.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "cross_entropy.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "cross_entropy.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "cross_entropy.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "cross_entropy.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "cross_entropy.c needs IEEE 754 binary32 float and binary64 double"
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

/* ---- Hàm công khai ---- */

MLL_API size_t mll_cross_entropy_workspace(const mll_tensor *out, const mll_tensor *logits,
                                           const mll_tensor *target) {
    (void)out;
    (void)logits;
    (void)target;
    return 0;
}

MLL_API mll_status mll_cross_entropy(const mll_tensor *out, const mll_tensor *logits,
                                     const mll_tensor *target, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return ce_exec(out, logits, target);
}

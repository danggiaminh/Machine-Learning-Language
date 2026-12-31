/*
 * amp_unscale.c: mll_amp_unscale_check. Phạm vi, công thức, miền inv_scale, thứ tự kiểm
 * và mã lỗi: amp_unscale.h. Helper kiểm layout, căn lề và duyệt odometer chép khuôn từ
 * ref/adamw.c.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 * Không gọi libm: kiểm hữu hạn bằng mẫu bit, không bật cờ ngoại lệ FP.
 */
#include "amp_unscale.h"

#include <float.h>

#if defined(__FAST_MATH__)
#error "amp_unscale.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "amp_unscale.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "amp_unscale.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "amp_unscale.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "amp_unscale.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* ---- Kiểm hữu hạn bằng mẫu bit (mũ toàn 1 là inf hoặc NaN) ---- */

static int au_f32_nonfinite(float x) {
    return ((mll_f32_bits(x) & 0x7F800000u) == 0x7F800000u) ? 1 : 0;
}

static int au_f64_nonfinite(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof b);
    return ((b & UINT64_C(0x7FF0000000000000)) == UINT64_C(0x7FF0000000000000)) ? 1 : 0;
}

/* ---- Đọc/ghi một phần tử kiểu tính float theo dtype ---- */

static float au_load_f32kind(int32_t dtype, const void *p, int64_t off) {
    if (dtype == MLL_F32) {
        return ((const float *)p)[off];
    }
    if (dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)p)[off]);
    }
    return mll_f16_to_f32(((const uint16_t *)p)[off]);
}

static void au_store_f32kind(int32_t dtype, void *p, int64_t off, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[off] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[off] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[off] = mll_f32_to_f16(v);
    }
}

/* ---- Kiểm tham số (amp_unscale.h) ---- */

static int au_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

/* Miền inv_scale: NaN lọc bằng so sánh lặng trước; so sánh thứ tự sau đó bao cả ±inf
 * và giá trị hữu hạn ngoài miền float. Không đổi kiểu ở đây . */
static int au_inv_bad(double inv_scale) {
    if (inv_scale != inv_scale) {
        return 1;
    }
    if (inv_scale > (double)FLT_MAX || inv_scale < -(double)FLT_MAX) {
        return 1;
    }
    return 0;
}

static int au_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1;
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* Layout của tensor bị ghi (chép khuôn adamw.c): stride 0 ở chiều > 1, hoặc tự chồng. */
static mll_status au_check_dst_layout(const mll_tensor *t) {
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

/* ---- Thân ---- */

static mll_status au_exec(const mll_tensor *grad, const mll_tensor *found_inf, double inv_scale) {
    mll_status st;
    uintptr_t glo = 0u, ghi = 0u, flo = 0u, fhi = 0u;
    mll_tensor cg;
    void *found_data;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int32_t d;
    int bad = 0;

    /* 1 */
    st = mll_tensor_check(grad);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(found_inf);
    if (st != MLL_OK) return st;
    /* 2 */
    if (found_inf->dtype != MLL_F32) return MLL_E_DTYPE;
    /* 3 */
    if (!au_supported(grad->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    if (au_inv_bad(inv_scale)) return MLL_E_ARG;
    /* 5 */
    if (found_inf->ndim != 0) return MLL_E_SHAPE;
    /* 6 */
    if (mll_tensor_is_empty(grad)) return MLL_OK;
    /* 7 */
    if (grad->data == NULL || found_inf->data == NULL) return MLL_E_ARG;
    /* 8 */
    st = mll_tensor_byte_range(grad, &glo, &ghi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(found_inf, &flo, &fhi);
    if (st != MLL_OK) return st;
    /* 9 */
    if (mll_ranges_overlap(glo, ghi, flo, fhi)) return MLL_E_ALIAS;
    /* 10 */
    st = au_check_dst_layout(grad);
    if (st != MLL_OK) return st;
    if (au_misaligned(grad) || au_misaligned(found_inf)) return MLL_E_LAYOUT;
    /* 11: chụp descriptor trước byte ghi đầu tiên. */
    cg = *grad;
    found_data = found_inf->data;

    /* 12: |inv_scale| <= FLT_MAX đã kiểm ở bước 4 nên đổi sang float nằm trong miền. */
    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    off = 0;
    if (cg.dtype == MLL_F64) {
        double inv64 = (double)(float)inv_scale;
        for (;;) {
            double x = ((const double *)cg.data)[off];
            bad |= au_f64_nonfinite(x);
            ((double *)cg.data)[off] = x * inv64;

            d = cg.ndim - 1;
            while (d >= 0) {
                if (idx[d] + 1 < cg.shape[d]) {
                    idx[d] += 1;
                    off += cg.stride[d];
                    break;
                }
                off -= cg.stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
    } else {
        float inv32 = (float)inv_scale;
        for (;;) {
            float x = au_load_f32kind(cg.dtype, cg.data, off);
            bad |= au_f32_nonfinite(x);
            au_store_f32kind(cg.dtype, cg.data, off, x * inv32);

            d = cg.ndim - 1;
            while (d >= 0) {
                if (idx[d] + 1 < cg.shape[d]) {
                    idx[d] += 1;
                    off += cg.stride[d];
                    break;
                }
                off -= cg.stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
    }
    if (bad) {
        *(float *)found_data = 1.0f;
    }
    return MLL_OK;
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_amp_unscale_check_workspace(const mll_tensor *grad,
                                               const mll_tensor *found_inf, double inv_scale) {
    (void)grad;
    (void)found_inf;
    (void)inv_scale;
    return 0;
}

MLL_API mll_status mll_amp_unscale_check(const mll_tensor *grad, const mll_tensor *found_inf,
                                         double inv_scale, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return au_exec(grad, found_inf, inv_scale);
}

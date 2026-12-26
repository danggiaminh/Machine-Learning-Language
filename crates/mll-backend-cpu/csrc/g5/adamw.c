/*
 * adamw.c: mll_adamw_step. Phạm vi, công thức, miền tham số, thứ tự kiểm và mã
 * lỗi: adamw.h. Helper kiểm và duyệt chép khuôn từ g2/norm.c (miền eps),
 * g1/scale_axpy.c (inout) và g5/reduce.c (odometer).
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được.
 * Chỉ gọi libm: sqrt/sqrtf, pow/powf.
 */
#include "adamw.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "adamw.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "adamw.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "adamw.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "adamw.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "adamw.c needs IEEE 754 binary32 float and binary64 double"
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

/* ---- Hệ số vô hướng của kiểu tính float (adamw.h, "Hệ số") ----
 * b = (float)beta: moment nhân với beta đã ép về kiểu tham số.
 * f32: c = (float)(1 - beta) và bc = (float)(1 - pow(beta, t)) tính ở double
 * từ beta double rồi ép float một lần (1 - beta và bias
 * correction là phép double). bf16/f16 giữ cách tính float (hệ số tính ở float
 * từ (float)beta, trùng bit bản trước) khi (float)beta < 1; khi beta > 1 -
 * 2^-25 thì (float)beta thành 1.0f, cách tính đó cho c = bc = 0 và 0/0 = NaN im lặng,
 * nên nhánh đó cũng dùng hệ số double. Với 0 <= beta < 1 (đã kiểm ở bước 4)
 * và t >= 1: 1 - beta >= 2^-53 đúng (Sterbenz), pow(beta, t) <= beta < 1 nên
 * bc >= 2^-53 > 0, ép float vẫn là số chuẩn dương. */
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
        /* Phòng thủ (bước 11, chưa ghi byte nào): mẫu số bias correction phải
         * dương. Không đạt được với libm đúng (aw_coef_f32kind); nếu libm hỏng
         * thì báo lỗi thay vì chia 0 ra NaN im lặng. */
        if (!(bc1 > 0.0f) || !(bc2 > 0.0f)) return MLL_E_INVARIANT;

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

/* ---- Hàm công khai ---- */

MLL_API size_t mll_adamw_step_workspace(const mll_tensor *param, const mll_tensor *grad,
                                        const mll_tensor *exp_avg, const mll_tensor *exp_avg_sq,
                                        int64_t step, double lr, double beta1, double beta2,
                                        double weight_decay, double eps) {
    (void)param;
    (void)grad;
    (void)exp_avg;
    (void)exp_avg_sq;
    (void)step;
    (void)lr;
    (void)beta1;
    (void)beta2;
    (void)weight_decay;
    (void)eps;
    return 0;
}

MLL_API mll_status mll_adamw_step(const mll_tensor *param, const mll_tensor *grad,
                                  const mll_tensor *exp_avg, const mll_tensor *exp_avg_sq,
                                  int64_t step, double lr, double beta1, double beta2,
                                  double weight_decay, double eps, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return aw_exec(param, grad, exp_avg, exp_avg_sq, step, lr, beta1, beta2, weight_decay, eps);
}

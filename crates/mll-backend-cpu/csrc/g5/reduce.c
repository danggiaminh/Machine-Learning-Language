/*
 * reduce.c: mll_sum, mll_mean, mll_max. Phạm vi, thứ tự kiểm và mã lỗi:
 * reduce.h. Khuôn kiểm chép từ binary.c thành static ở đây.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được.
 * Không gọi BLAS hay hàm thư viện toán; phép chia cho numel là phép của C
 * trên float/double như binary.c.
 */
#include "reduce.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "reduce.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "reduce.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "reduce.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "reduce.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "reduce.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* Mã op nội bộ; chỉ ba hàm công khai ở cuối file truyền vào. */
enum { RED_SUM = 0, RED_MEAN = 1, RED_MAX = 2 };

/* Thân tích luỹ trực tiếp (không qua callback) để thứ tự cộng và dừng ở
 * NaN của max đọc được tại một chỗ. */
static double red_reduce_f64(int32_t op, const double *x, const mll_tensor *t, int64_t numel) {
    double acc = 0.0;
    int64_t flat;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int32_t d;

    (void)t;
    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < numel; ++flat) {
        double val = x[off];
        if (op == RED_MAX) {
            if (flat == 0) {
                acc = val;
            } else if (val != val) {
                acc = val;
                break;
            } else if (val > acc) {
                acc = val;
            }
        } else {
            acc = acc + val;
        }
        d = t->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < t->shape[d]) {
                idx[d] += 1;
                off += t->stride[d];
                break;
            }
            off -= t->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    if (op == RED_MEAN) {
        acc = acc / (double)numel;
    }
    return acc;
}

/* Kết của sum/mean f32-kind: tổng double, làm tròn về float đúng một lần. */
static float red_finish_f32(int32_t op, double total, int64_t numel) {
    return (float)((op == RED_MEAN) ? total / (double)numel : total);
}

static float red_reduce_f32kind(int32_t dtype, int32_t op, const void *xbase,
                                const mll_tensor *t, int64_t numel) {
    float acc = 0.0f; /* max */
    double total = 0.0; /* sum, mean */
    int64_t flat;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < numel; ++flat) {
        float val;
        if (dtype == MLL_F32) {
            val = ((const float *)xbase)[off];
        } else if (dtype == MLL_BF16) {
            val = mll_bf16_to_f32(((const uint16_t *)xbase)[off]);
        } else {
            val = mll_f16_to_f32(((const uint16_t *)xbase)[off]);
        }
        if (op == RED_MAX) {
            if (flat == 0) {
                acc = val;
            } else if (val != val) {
                acc = val;
                break;
            } else if (val > acc) {
                acc = val;
            }
        } else {
            total = total + (double)val;
        }
        d = t->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < t->shape[d]) {
                idx[d] += 1;
                off += t->stride[d];
                break;
            }
            off -= t->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    return (op == RED_MAX) ? acc : red_finish_f32(op, total, numel);
}

static int64_t red_reduce_i64(int32_t op, const uint64_t *x, const mll_tensor *t,
                              int64_t numel) {
    uint64_t acc = 0;
    int64_t flat;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int32_t d;

    (void)op;
    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < numel; ++flat) {
        acc = acc + x[off];
        d = t->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < t->shape[d]) {
                idx[d] += 1;
                off += t->stride[d];
                break;
            }
            off -= t->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    if (acc <= (uint64_t)INT64_MAX) {
        return (int64_t)acc;
    }
    return -1 - (int64_t)(UINT64_MAX - acc);
}

static int64_t red_reduce_max_i64(const uint64_t *x, const mll_tensor *t, int64_t numel,
                                  int32_t *started) {
    int64_t acc = 0;
    int64_t flat;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int32_t d;

    *started = 0;
    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < numel; ++flat) {
        uint64_t u = x[off];
        int64_t val = (u <= (uint64_t)INT64_MAX) ? (int64_t)u : -1 - (int64_t)(UINT64_MAX - u);
        if (flat == 0) {
            acc = val;
            *started = 1;
        } else if (val > acc) {
            acc = val;
        }
        d = t->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < t->shape[d]) {
                idx[d] += 1;
                off += t->stride[d];
                break;
            }
            off -= t->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    return acc;
}

static int32_t red_reduce_max_smallint(int32_t dtype, const void *xbase,
                                       const mll_tensor *t, int64_t numel) {
    int32_t acc = 0;
    int64_t flat;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < numel; ++flat) {
        int32_t val;
        if (dtype == MLL_I32) {
            uint32_t u = ((const uint32_t *)xbase)[off];
            val = (u <= (uint32_t)INT32_MAX) ? (int32_t)u : -1 - (int32_t)(UINT32_MAX - u);
        } else if (dtype == MLL_I8) {
            uint8_t u = ((const uint8_t *)xbase)[off];
            val = (u <= (uint8_t)INT8_MAX) ? (int32_t)u : -1 - (int32_t)(UINT8_MAX - u);
        } else { /* MLL_BOOL */
            val = (((const uint8_t *)xbase)[off] != 0) ? 1 : 0;
        }
        if (flat == 0) {
            acc = val;
        } else if (val > acc) {
            acc = val;
        }
        d = t->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < t->shape[d]) {
                idx[d] += 1;
                off += t->stride[d];
                break;
            }
            off -= t->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    return acc;
}

/* ---- Đường phẳng cho tensor contiguous ----
 * Định nghĩa contiguous chép từ layout.rs is_contiguous (mll-core): duyệt
 * từ phải sang trái; chiều kích thước 1 bỏ qua (không kiểm stride lưu);
 * chiều kích thước > 1 phải có stride bằng tích kỳ vọng hiện tại, rồi kỳ
 * vọng nhân kích thước chiều; tích kỳ vọng tràn thì không contiguous.
 * Tensor rỗng (có chiều 0) coi là contiguous như layout.rs, nhưng không
 * tới được đây vì numel == 0 đã xử lý ở bước 5. Rẻ: tối đa 2 * MLL_MAX_DIMS
 * phép toán ở điểm lập kế hoạch, không cấp phát.
 *
 * Vì sao cùng thứ tự phần tử như odometer: odometer liệt kê chỉ số đa
 * chiều theo hàng (chiều phải nhất chạy nhanh nhất) với offset =
 * sum(idx[d] * stride[d]). Theo định nghĩa trên, stride[d] bằng tích các
 * shape[k] với k > d (nhân thêm chiều kích thước 1 không đổi tích, và các
 * chiều đó có idx luôn 0), đúng hệ số mixed-radix hàng-chính của idx[d].
 * Do đó offset tại bước thứ i bằng i, dãy x[offset] của odometer trùng dãy
 * x[i] tuyến tính: cùng thứ tự cộng/so sánh, kể cả vị trí dừng ở NaN của
 * max và dấu của 0 đầu tiên đạt cực đại. Kết quả bit-identical.
 * Hàm chuyên theo dtype/op chọn một lần ở red_exec (như act_row của act.c);
 * vòng trong không còn switch dtype/op. numel >= 1 ở mọi hàm dưới. */
static int red_is_contiguous(const mll_tensor *t) {
    int64_t expected = 1;
    int32_t d;

    for (d = 0; d < t->ndim; ++d) {
        if (t->shape[d] == 0) return 1;
    }
    for (d = t->ndim - 1; d >= 0; --d) {
        int64_t n = t->shape[d];
        if (n == 1) continue;
        if (t->stride[d] != expected) return 0;
        if (expected > INT64_MAX / n) return 0;
        expected *= n;
    }
    return 1;
}

static double red_flat_f64(int32_t op, const double *x, int64_t numel) {
    double acc = 0.0;
    int64_t i;

    if (op == RED_MAX) {
        acc = x[0];
        for (i = 1; i < numel; ++i) {
            double val = x[i];
            if (val != val) return val;
            if (val > acc) acc = val;
        }
        return acc;
    }
    for (i = 0; i < numel; ++i) {
        acc = acc + x[i];
    }
    if (op == RED_MEAN) {
        acc = acc / (double)numel;
    }
    return acc;
}

static float red_flat_f32(int32_t op, const float *x, int64_t numel) {
    float acc = 0.0f;
    double total = 0.0;
    int64_t i;

    if (op == RED_MAX) {
        acc = x[0];
        for (i = 1; i < numel; ++i) {
            float val = x[i];
            if (val != val) return val;
            if (val > acc) acc = val;
        }
        return acc;
    }
    for (i = 0; i < numel; ++i) {
        total = total + (double)x[i];
    }
    return red_finish_f32(op, total, numel);
}

static float red_flat_bf16(int32_t op, const uint16_t *x, int64_t numel) {
    float acc = 0.0f;
    double total = 0.0;
    int64_t i;

    if (op == RED_MAX) {
        acc = mll_bf16_to_f32(x[0]);
        for (i = 1; i < numel; ++i) {
            float val = mll_bf16_to_f32(x[i]);
            if (val != val) return val;
            if (val > acc) acc = val;
        }
        return acc;
    }
    for (i = 0; i < numel; ++i) {
        total = total + (double)mll_bf16_to_f32(x[i]);
    }
    return red_finish_f32(op, total, numel);
}

static float red_flat_f16(int32_t op, const uint16_t *x, int64_t numel) {
    float acc = 0.0f;
    double total = 0.0;
    int64_t i;

    if (op == RED_MAX) {
        acc = mll_f16_to_f32(x[0]);
        for (i = 1; i < numel; ++i) {
            float val = mll_f16_to_f32(x[i]);
            if (val != val) return val;
            if (val > acc) acc = val;
        }
        return acc;
    }
    for (i = 0; i < numel; ++i) {
        total = total + (double)mll_f16_to_f32(x[i]);
    }
    return red_finish_f32(op, total, numel);
}

static int64_t red_flat_i64_sum(const uint64_t *x, int64_t numel) {
    uint64_t acc = 0;
    int64_t i;

    for (i = 0; i < numel; ++i) {
        acc = acc + x[i];
    }
    if (acc <= (uint64_t)INT64_MAX) {
        return (int64_t)acc;
    }
    return -1 - (int64_t)(UINT64_MAX - acc);
}

static int64_t red_flat_i64_max(const uint64_t *x, int64_t numel) {
    int64_t acc;
    int64_t i;
    uint64_t u0 = x[0];

    acc = (u0 <= (uint64_t)INT64_MAX) ? (int64_t)u0 : -1 - (int64_t)(UINT64_MAX - u0);
    for (i = 1; i < numel; ++i) {
        uint64_t u = x[i];
        int64_t val = (u <= (uint64_t)INT64_MAX) ? (int64_t)u : -1 - (int64_t)(UINT64_MAX - u);
        if (val > acc) acc = val;
    }
    return acc;
}

static int32_t red_flat_max_i32(const uint32_t *x, int64_t numel) {
    int32_t acc;
    int64_t i;
    uint32_t u0 = x[0];

    acc = (u0 <= (uint32_t)INT32_MAX) ? (int32_t)u0 : -1 - (int32_t)(UINT32_MAX - u0);
    for (i = 1; i < numel; ++i) {
        uint32_t u = x[i];
        int32_t val = (u <= (uint32_t)INT32_MAX) ? (int32_t)u : -1 - (int32_t)(UINT32_MAX - u);
        if (val > acc) acc = val;
    }
    return acc;
}

static int32_t red_flat_max_i8(const uint8_t *x, int64_t numel) {
    int32_t acc;
    int64_t i;
    uint8_t u0 = x[0];

    acc = (u0 <= (uint8_t)INT8_MAX) ? (int32_t)u0 : -1 - (int32_t)(UINT8_MAX - u0);
    for (i = 1; i < numel; ++i) {
        uint8_t u = x[i];
        int32_t val = (u <= (uint8_t)INT8_MAX) ? (int32_t)u : -1 - (int32_t)(UINT8_MAX - u);
        if (val > acc) acc = val;
    }
    return acc;
}

static int32_t red_flat_max_bool(const uint8_t *x, int64_t numel) {
    int32_t acc;
    int64_t i;

    acc = (x[0] != 0) ? 1 : 0;
    for (i = 1; i < numel; ++i) {
        int32_t val = (x[i] != 0) ? 1 : 0;
        if (val > acc) acc = val;
    }
    return acc;
}

/* ---- Kiểm ---- */

static int red_supported(int32_t op, int32_t dtype) {
    switch (dtype) {
    case MLL_F64:
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16:
        return 1;
    case MLL_I64:
        return op != RED_MEAN;
    case MLL_I32:
    case MLL_I8:
    case MLL_BOOL:
        return op == RED_MAX;
    default:
        return 0;
    }
}

/* Nhân shape có kiểm tràn: trả 0 khi tràn int64 (điều kiện này cũng bị
 * bước 7 byte-range chặn bằng MLL_E_SHAPE trước vòng duyệt, nhưng numel
 * không được dựa vào thứ tự đó). Shape không âm vì descriptor đã qua
 * mll_tensor_check ở bước 1. */
static int64_t red_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t i;
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] != 0 && n > INT64_MAX / t->shape[i]) return 0;
        n *= t->shape[i];
    }
    return n;
}

static int red_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static void red_store_empty(int32_t op, int32_t dtype, void *out) {
    if (dtype == MLL_F64) {
        double v = (op == RED_MAX) ? -INFINITY : ((op == RED_MEAN) ? (0.0 / 0.0) : 0.0);
        ((double *)out)[0] = v;
    } else if (dtype == MLL_F32) {
        float v = (op == RED_MAX) ? -INFINITY : ((op == RED_MEAN) ? (0.0f / 0.0f) : 0.0f);
        ((float *)out)[0] = v;
    } else if (dtype == MLL_BF16) {
        float v = (op == RED_MAX) ? -INFINITY : ((op == RED_MEAN) ? (0.0f / 0.0f) : 0.0f);
        ((uint16_t *)out)[0] = mll_f32_to_bf16(v);
    } else if (dtype == MLL_F16) {
        float v = (op == RED_MAX) ? -INFINITY : ((op == RED_MEAN) ? (0.0f / 0.0f) : 0.0f);
        ((uint16_t *)out)[0] = mll_f32_to_f16(v);
    } else if (dtype == MLL_I64) {
        ((uint64_t *)out)[0] = (op == RED_MAX) ? (uint64_t)INT64_MIN : 0u;
    } else if (dtype == MLL_I32) {
        ((uint32_t *)out)[0] = (uint32_t)INT32_MIN;
    } else if (dtype == MLL_I8) {
        ((uint8_t *)out)[0] = (uint8_t)INT8_MIN;
    } else { /* MLL_BOOL max */
        ((uint8_t *)out)[0] = 0u;
    }
}

static mll_status red_exec(int32_t op, const mll_tensor *out, const mll_tensor *x) {
    mll_status st;
    uintptr_t olo = 0, xlo = 0, ohi = 0, xhi = 0;
    int64_t numel;
    int contiguous = 0;

    /* 1 */
    st = mll_tensor_check(out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    /* 2 */
    if (out->dtype != x->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!red_supported(op, x->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4 */
    if (out->ndim != 0) {
        return MLL_E_SHAPE;
    }
    numel = red_numel(x); /* đã kiểm tràn; 0 khi x rỗng hoặc tràn (bước 7 chặn tràn) */
    if (mll_tensor_is_empty(x)) numel = 0;
    /* 5/6: out luôn có 1 phần tử; x rỗng thì không cần data của x. */
    if (out->data == NULL) {
        return MLL_E_ARG;
    }
    if (numel > 0 && x->data == NULL) {
        return MLL_E_ARG;
    }
    /* 7 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) return st;
    /* 8 */
    if (mll_ranges_overlap(olo, ohi, xlo, xhi)) {
        return MLL_E_ALIAS;
    }
    /* 10 (bước 9 không có vì out 0 chiều) */
    if (red_misaligned(out)) {
        return MLL_E_LAYOUT;
    }
    if (numel > 0 && red_misaligned(x)) {
        return MLL_E_LAYOUT;
    }

    /* Từ đây không còn đường trả lỗi (bước 11 không có lượt lập kế hoạch riêng). */
    if (numel == 0) {
        red_store_empty(op, x->dtype, out->data);
        return MLL_OK;
    }
    /* Lập kế hoạch: contiguous thì đi đường phẳng, không thì giữ nguyên
     * odometer. Chỉ tính ở đây (numel >= 1), tối đa 2 * MLL_MAX_DIMS phép. */
    contiguous = red_is_contiguous(x);

    switch (x->dtype) {
    case MLL_F64: {
        double r = contiguous ? red_flat_f64(op, (const double *)x->data, numel)
                              : red_reduce_f64(op, (const double *)x->data, x, numel);
        ((double *)out->data)[0] = r;
        break;
    }
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16: {
        float r;
        if (!contiguous) {
            r = red_reduce_f32kind(x->dtype, op, x->data, x, numel);
        } else if (x->dtype == MLL_F32) {
            r = red_flat_f32(op, (const float *)x->data, numel);
        } else if (x->dtype == MLL_BF16) {
            r = red_flat_bf16(op, (const uint16_t *)x->data, numel);
        } else {
            r = red_flat_f16(op, (const uint16_t *)x->data, numel);
        }
        if (x->dtype == MLL_F32) {
            ((float *)out->data)[0] = r;
        } else if (x->dtype == MLL_BF16) {
            ((uint16_t *)out->data)[0] = mll_f32_to_bf16(r);
        } else {
            ((uint16_t *)out->data)[0] = mll_f32_to_f16(r);
        }
        break;
    }
    case MLL_I64: {
        int64_t r;
        if (op == RED_MAX) {
            if (contiguous) {
                r = red_flat_i64_max((const uint64_t *)x->data, numel);
            } else {
                int32_t started = 0;
                r = red_reduce_max_i64((const uint64_t *)x->data, x, numel, &started);
            }
        } else { /* RED_SUM; RED_MEAN đã chặn ở bước 3 */
            r = contiguous ? red_flat_i64_sum((const uint64_t *)x->data, numel)
                           : red_reduce_i64(op, (const uint64_t *)x->data, x, numel);
        }
        ((uint64_t *)out->data)[0] = (uint64_t)r;
        break;
    }
    case MLL_I32:
    case MLL_I8:
    case MLL_BOOL: { /* chỉ RED_MAX tới được đây */
        int32_t r;
        if (!contiguous) {
            r = red_reduce_max_smallint(x->dtype, x->data, x, numel);
        } else if (x->dtype == MLL_I32) {
            r = red_flat_max_i32((const uint32_t *)x->data, numel);
        } else if (x->dtype == MLL_I8) {
            r = red_flat_max_i8((const uint8_t *)x->data, numel);
        } else {
            r = red_flat_max_bool((const uint8_t *)x->data, numel);
        }
        if (x->dtype == MLL_I32) {
            ((uint32_t *)out->data)[0] = (uint32_t)r;
        } else if (x->dtype == MLL_I8) {
            ((uint8_t *)out->data)[0] = (uint8_t)r;
        } else {
            ((uint8_t *)out->data)[0] = (uint8_t)(r != 0 ? 1 : 0);
        }
        break;
    }
    default:
        break; /* dtype đã kiểm ở bước 1-3 */
    }
    return MLL_OK;
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_sum_workspace(const mll_tensor *out, const mll_tensor *x) {
    (void)out;
    (void)x;
    return 0;
}

MLL_API size_t mll_mean_workspace(const mll_tensor *out, const mll_tensor *x) {
    (void)out;
    (void)x;
    return 0;
}

MLL_API size_t mll_max_workspace(const mll_tensor *out, const mll_tensor *a) {
    (void)out;
    (void)a;
    return 0;
}

MLL_API mll_status mll_sum(const mll_tensor *out, const mll_tensor *x, void *ws,
                           size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return red_exec(RED_SUM, out, x);
}

MLL_API mll_status mll_mean(const mll_tensor *out, const mll_tensor *x, void *ws,
                            size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return red_exec(RED_MEAN, out, x);
}

MLL_API mll_status mll_max(const mll_tensor *out, const mll_tensor *a, void *ws,
                           size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return red_exec(RED_MAX, out, a);
}

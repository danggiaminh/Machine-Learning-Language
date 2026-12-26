/*
 * compare.c: mll_minimum, mll_maximum, mll_eq, mll_lt. Phạm vi, thứ tự kiểm,
 * mã lỗi và rủi ro: compare.h. Khuôn kiểm/kế hoạch duyệt theo binary.c,
 * chép thành static ở đây (không đưa helper vào mll_common.h đã đóng băng).
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được.
 */
#include "compare.h"

#include <float.h>

#if defined(__FAST_MATH__)
#error "compare.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "compare.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "compare.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "compare.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "compare.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* Mã op nội bộ; chỉ bốn hàm công khai ở cuối file truyền vào. */
enum { CMP_MINIMUM = 0, CMP_MAXIMUM = 1, CMP_EQ = 2, CMP_LT = 3 };

/*
 * Kế hoạch duyệt: các chiều của out sau khi bỏ chiều kích thước 1 và gộp
 * chiều liền kề. Stride theo phần tử; sa, sb là stride hiệu dụng của a, b
 * (0 ở chiều được broadcast), so là stride của out.
 */
typedef struct cmp_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sa[MLL_MAX_DIMS];
    int64_t sb[MLL_MAX_DIMS];
} cmp_iter;

/* ---- Phép tính trên một phần tử; dtype đã qua bước 2 ---- */

/*
 * Chọn cho minimum/maximum ở kiểu tính (double/float đã mở rộng chính xác
 * từ bf16/f16 cũng qua đây): NaN ở một bên cho NaN của bên đó (toán hạng
 * đầu thắng khi cả hai đều NaN); khi bằng nhau (kể cả -0/+0) toán hạng
 * đầu thắng. Điều kiện viết dưới đây cố ý dùng phủ định của so sánh
 * ngược để cả NaN lẫn bằng nhau đều rơi về nhánh chọn đúng toán hạng,
 * còn NaN được xử lý tường minh trước để mẫu bit không trôi qua phép
 * chọn của phần cứng.
 */
static inline double f64_minimum(double p, double q) {
    if (p != p) {
        return p;
    }
    if (q != q) {
        return q;
    }
    return (q < p) ? q : p;
}

static inline double f64_maximum(double p, double q) {
    if (p != p) {
        return p;
    }
    if (q != q) {
        return q;
    }
    return (p < q) ? q : p;
}

static inline float f32_minimum(float p, float q) {
    if (p != p) {
        return p;
    }
    if (q != q) {
        return q;
    }
    return (q < p) ? q : p;
}

static inline float f32_maximum(float p, float q) {
    if (p != p) {
        return p;
    }
    if (q != q) {
        return q;
    }
    return (p < q) ? q : p;
}

/* So sánh trả bool 0/1; NaN làm cả eq lẫn lt đều false theo IEEE. */
static inline uint8_t f64_compare(int32_t op, double p, double q) {
    if (op == CMP_EQ) {
        return (uint8_t)(p == q);
    }
    return (uint8_t)(p < q);
}

static inline uint8_t f32_compare(int32_t op, float p, float q) {
    if (op == CMP_EQ) {
        return (uint8_t)(p == q);
    }
    return (uint8_t)(p < q);
}

/* Mở rộng dấu từ mẫu bit không dấu cùng độ rộng (không tràn có dấu). */
static inline int64_t i64_from_bits(uint64_t u) {
    if (u <= (uint64_t)INT64_MAX) {
        return (int64_t)u;
    }
    return -1 - (int64_t)(UINT64_MAX - u);
}

static inline int32_t i32_from_bits(uint32_t u) {
    if (u <= (uint32_t)INT32_MAX) {
        return (int32_t)u;
    }
    return -1 - (int32_t)(UINT32_MAX - u);
}

static inline int32_t i8_from_bits(uint8_t u) {
    if (u <= (uint8_t)INT8_MAX) {
        return (int32_t)u;
    }
    return -1 - (int32_t)(UINT8_MAX - u);
}

static inline int64_t i64_minimum(int64_t p, int64_t q) {
    return (q < p) ? q : p;
}

static inline int64_t i64_maximum(int64_t p, int64_t q) {
    return (p < q) ? q : p;
}

static inline uint8_t i64_compare(int32_t op, int64_t p, int64_t q) {
    if (op == CMP_EQ) {
        return (uint8_t)(p == q);
    }
    return (uint8_t)(p < q);
}

static inline int32_t i32_minimum(int32_t p, int32_t q) {
    return (q < p) ? q : p;
}

static inline int32_t i32_maximum(int32_t p, int32_t q) {
    return (p < q) ? q : p;
}

static inline uint8_t i32_compare(int32_t op, int32_t p, int32_t q) {
    if (op == CMP_EQ) {
        return (uint8_t)(p == q);
    }
    return (uint8_t)(p < q);
}

static inline int32_t i8_minimum(int32_t p, int32_t q) {
    return (q < p) ? q : p;
}

static inline int32_t i8_maximum(int32_t p, int32_t q) {
    return (p < q) ? q : p;
}

static inline uint8_t i8_compare(int32_t op, int32_t p, int32_t q) {
    if (op == CMP_EQ) {
        return (uint8_t)(p == q);
    }
    return (uint8_t)(p < q);
}

/* bool: byte khác 0 là true (false=0 < true=1); kết quả chỉ là 0 hoặc 1. */
static inline uint8_t bool_norm(uint8_t v) {
    return (uint8_t)(v != 0);
}

static inline uint8_t bool_minimum(uint8_t p, uint8_t q) {
    uint8_t a = bool_norm(p);
    uint8_t b = bool_norm(q);
    return (uint8_t)(a < b ? a : b);
}

static inline uint8_t bool_maximum(uint8_t p, uint8_t q) {
    uint8_t a = bool_norm(p);
    uint8_t b = bool_norm(q);
    return (uint8_t)(a < b ? b : a);
}

static inline uint8_t bool_compare(int32_t op, uint8_t p, uint8_t q) {
    uint8_t a = bool_norm(p);
    uint8_t b = bool_norm(q);
    if (op == CMP_EQ) {
        return (uint8_t)(a == b);
    }
    return (uint8_t)(a < b);
}

/*
 * ---- Một hàng: n phần tử, stride so, sx, sy (phần tử) ----
 * o không giao x, y (bước 8 đã kiểm), nên restrict trên o là đúng.
 * Với eq/lt, dtype nguồn là sdtype còn out luôn là bool (uint8_t*).
 */

static void row_f64(int32_t op, double *restrict o, const double *x, const double *y,
                    int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    if (op == CMP_MINIMUM) {
        for (i = 0; i < n; ++i) o[i * so] = f64_minimum(x[i * sx], y[i * sy]);
    } else if (op == CMP_MAXIMUM) {
        for (i = 0; i < n; ++i) o[i * so] = f64_maximum(x[i * sx], y[i * sy]);
    } else {
        for (i = 0; i < n; ++i) o[i * so] = f64_compare(op, x[i * sx], y[i * sy]);
    }
}

static void row_f64_bool(int32_t op, uint8_t *restrict o, const double *x, const double *y,
                         int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) o[i * so] = f64_compare(op, x[i * sx], y[i * sy]);
}

static void row_f32(int32_t op, float *restrict o, const float *x, const float *y, int64_t n,
                    int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    if (op == CMP_MINIMUM) {
        for (i = 0; i < n; ++i) o[i * so] = f32_minimum(x[i * sx], y[i * sy]);
    } else if (op == CMP_MAXIMUM) {
        for (i = 0; i < n; ++i) o[i * so] = f32_maximum(x[i * sx], y[i * sy]);
    } else {
        for (i = 0; i < n; ++i) o[i * so] = f32_compare(op, x[i * sx], y[i * sy]);
    }
}

static void row_f32_bool(int32_t op, uint8_t *restrict o, const float *x, const float *y,
                         int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) o[i * so] = f32_compare(op, x[i * sx], y[i * sy]);
}

/* bf16 minimum/maximum: đổi chính xác sang f32, chọn ở f32, RNE một lần khi ghi. */
static void row_bf16(int32_t op, uint16_t *restrict o, const uint16_t *x, const uint16_t *y,
                     int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        float p = mll_bf16_to_f32(x[i * sx]);
        float q = mll_bf16_to_f32(y[i * sy]);
        float r = (op == CMP_MINIMUM) ? f32_minimum(p, q) : f32_maximum(p, q);
        o[i * so] = mll_f32_to_bf16(r);
    }
}

static void row_bf16_bool(int32_t op, uint8_t *restrict o, const uint16_t *x,
                          const uint16_t *y, int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        float p = mll_bf16_to_f32(x[i * sx]);
        float q = mll_bf16_to_f32(y[i * sy]);
        o[i * so] = f32_compare(op, p, q);
    }
}

static void row_f16(int32_t op, uint16_t *restrict o, const uint16_t *x, const uint16_t *y,
                    int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        float p = mll_f16_to_f32(x[i * sx]);
        float q = mll_f16_to_f32(y[i * sy]);
        float r = (op == CMP_MINIMUM) ? f32_minimum(p, q) : f32_maximum(p, q);
        o[i * so] = mll_f32_to_f16(r);
    }
}

static void row_f16_bool(int32_t op, uint8_t *restrict o, const uint16_t *x,
                         const uint16_t *y, int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        float p = mll_f16_to_f32(x[i * sx]);
        float q = mll_f16_to_f32(y[i * sy]);
        o[i * so] = f32_compare(op, p, q);
    }
}

static void row_i64(int32_t op, uint64_t *restrict o, const uint64_t *x, const uint64_t *y,
                    int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        int64_t p = i64_from_bits(x[i * sx]);
        int64_t q = i64_from_bits(y[i * sy]);
        int64_t r = (op == CMP_MINIMUM) ? i64_minimum(p, q) : i64_maximum(p, q);
        o[i * so] = (uint64_t)r;
    }
}

static void row_i64_bool(int32_t op, uint8_t *restrict o, const uint64_t *x, const uint64_t *y,
                         int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        o[i * so] = i64_compare(op, i64_from_bits(x[i * sx]), i64_from_bits(y[i * sy]));
    }
}

static void row_i32(int32_t op, uint32_t *restrict o, const uint32_t *x, const uint32_t *y,
                    int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        int32_t p = i32_from_bits(x[i * sx]);
        int32_t q = i32_from_bits(y[i * sy]);
        int32_t r = (op == CMP_MINIMUM) ? i32_minimum(p, q) : i32_maximum(p, q);
        o[i * so] = (uint32_t)r;
    }
}

static void row_i32_bool(int32_t op, uint8_t *restrict o, const uint32_t *x, const uint32_t *y,
                         int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        o[i * so] = i32_compare(op, i32_from_bits(x[i * sx]), i32_from_bits(y[i * sy]));
    }
}

static void row_i8(int32_t op, uint8_t *restrict o, const uint8_t *x, const uint8_t *y,
                   int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        int32_t p = i8_from_bits(x[i * sx]);
        int32_t q = i8_from_bits(y[i * sy]);
        int32_t r = (op == CMP_MINIMUM) ? i8_minimum(p, q) : i8_maximum(p, q);
        o[i * so] = (uint8_t)r;
    }
}

static void row_i8_bool(int32_t op, uint8_t *restrict o, const uint8_t *x, const uint8_t *y,
                        int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        o[i * so] = i8_compare(op, i8_from_bits(x[i * sx]), i8_from_bits(y[i * sy]));
    }
}

static void row_bool_mm(int32_t op, uint8_t *restrict o, const uint8_t *x, const uint8_t *y,
                        int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        o[i * so] = (op == CMP_MINIMUM) ? bool_minimum(x[i * sx], y[i * sy])
                                         : bool_maximum(x[i * sx], y[i * sy]);
    }
}

static void row_bool_cmp(int32_t op, uint8_t *restrict o, const uint8_t *x, const uint8_t *y,
                         int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    for (i = 0; i < n; ++i) o[i * so] = bool_compare(op, x[i * sx], y[i * sy]);
}

/* Một hàng bắt đầu ở offset (phần tử) oo, oa, ob; chọn hàm theo (op, dtype nguồn).
 * dtype nguồn đã qua bước 2; với eq/lt, out luôn là bool. */
static void cmp_row(int32_t op, int32_t sdtype, void *od, const void *ad, const void *bd,
                    int64_t oo, int64_t oa, int64_t ob, int64_t n, int64_t so, int64_t sa,
                    int64_t sb) {
    const int is_cmp = (op == CMP_EQ || op == CMP_LT);
    switch (sdtype) {
    case MLL_F64:
        if (is_cmp) {
            row_f64_bool(op, (uint8_t *)od + oo, (const double *)ad + oa,
                         (const double *)bd + ob, n, so, sa, sb);
        } else {
            row_f64(op, (double *)od + oo, (const double *)ad + oa, (const double *)bd + ob,
                    n, so, sa, sb);
        }
        break;
    case MLL_F32:
        if (is_cmp) {
            row_f32_bool(op, (uint8_t *)od + oo, (const float *)ad + oa,
                         (const float *)bd + ob, n, so, sa, sb);
        } else {
            row_f32(op, (float *)od + oo, (const float *)ad + oa, (const float *)bd + ob, n,
                    so, sa, sb);
        }
        break;
    case MLL_BF16:
        if (is_cmp) {
            row_bf16_bool(op, (uint8_t *)od + oo, (const uint16_t *)ad + oa,
                          (const uint16_t *)bd + ob, n, so, sa, sb);
        } else {
            row_bf16(op, (uint16_t *)od + oo, (const uint16_t *)ad + oa,
                     (const uint16_t *)bd + ob, n, so, sa, sb);
        }
        break;
    case MLL_F16:
        if (is_cmp) {
            row_f16_bool(op, (uint8_t *)od + oo, (const uint16_t *)ad + oa,
                         (const uint16_t *)bd + ob, n, so, sa, sb);
        } else {
            row_f16(op, (uint16_t *)od + oo, (const uint16_t *)ad + oa,
                    (const uint16_t *)bd + ob, n, so, sa, sb);
        }
        break;
    case MLL_I64:
        if (is_cmp) {
            row_i64_bool(op, (uint8_t *)od + oo, (const uint64_t *)ad + oa,
                         (const uint64_t *)bd + ob, n, so, sa, sb);
        } else {
            row_i64(op, (uint64_t *)od + oo, (const uint64_t *)ad + oa,
                    (const uint64_t *)bd + ob, n, so, sa, sb);
        }
        break;
    case MLL_I32:
        if (is_cmp) {
            row_i32_bool(op, (uint8_t *)od + oo, (const uint32_t *)ad + oa,
                         (const uint32_t *)bd + ob, n, so, sa, sb);
        } else {
            row_i32(op, (uint32_t *)od + oo, (const uint32_t *)ad + oa,
                    (const uint32_t *)bd + ob, n, so, sa, sb);
        }
        break;
    case MLL_I8:
        if (is_cmp) {
            row_i8_bool(op, (uint8_t *)od + oo, (const uint8_t *)ad + oa,
                        (const uint8_t *)bd + ob, n, so, sa, sb);
        } else {
            row_i8(op, (uint8_t *)od + oo, (const uint8_t *)ad + oa, (const uint8_t *)bd + ob,
                   n, so, sa, sb);
        }
        break;
    case MLL_BOOL:
        if (is_cmp) {
            row_bool_cmp(op, (uint8_t *)od + oo, (const uint8_t *)ad + oa,
                         (const uint8_t *)bd + ob, n, so, sa, sb);
        } else {
            row_bool_mm(op, (uint8_t *)od + oo, (const uint8_t *)ad + oa,
                        (const uint8_t *)bd + ob, n, so, sa, sb);
        }
        break;
    default:
        break; /* dtype đã kiểm ở bước 1, 2 */
    }
}

/*
 * Duyệt out theo thứ tự hàng; chiều cuối của kế hoạch là vòng trong. Offset
 * của mỗi tensor luôn nằm trong [0, span) đã kiểm ở bước 7.
 */
static void cmp_run(int32_t op, int32_t sdtype, const cmp_iter *it, void *od, const void *ad,
                    const void *bd) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t oa = 0;
    int64_t ob = 0;
    int32_t last = it->nd - 1;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (;;) {
        cmp_row(op, sdtype, od, ad, bd, oo, oa, ob, it->shape[last], it->so[last], it->sa[last],
                it->sb[last]);
        d = last - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                oa += it->sa[d];
                ob += it->sb[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            oa -= it->sa[d] * idx[d];
            ob -= it->sb[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) {
            break;
        }
    }
}

/* ---- Kiểm ---- */

/* Kích thước chiều d (đánh số theo nd chiều của out) của t; chiều thiếu bên trái là 1. */
static int64_t cmp_dim(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    return (k < 0) ? 1 : t->shape[k];
}

/* Stride hiệu dụng của t ở chiều d của out: 0 khi chiều đó thiếu hoặc có kích thước 1. */
static int64_t cmp_stride(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    if (k < 0 || t->shape[k] == 1) {
        return 0;
    }
    return t->stride[k];
}

/* Bước 4: broadcast, rồi out.ndim, rồi out.shape. */
static mll_status cmp_check_shape(const mll_tensor *out, const mll_tensor *a,
                                  const mll_tensor *b) {
    int32_t nd = (a->ndim > b->ndim) ? a->ndim : b->ndim;
    int32_t d;

    for (d = 0; d < nd; ++d) {
        int64_t da = cmp_dim(a, nd, d);
        int64_t db = cmp_dim(b, nd, d);
        if (da != db && da != 1 && db != 1) {
            return MLL_E_SHAPE;
        }
    }
    if (out->ndim != nd) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < nd; ++d) {
        int64_t da = cmp_dim(a, nd, d);
        int64_t db = cmp_dim(b, nd, d);
        if (out->shape[d] != ((da == 1) ? db : da)) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

/*
 * Bước 9: chiều kích thước lớn hơn 1 của out có stride khác 0, và out không
 * tự chồng (điều kiện lồng nhau như binary.h).
 */
static mll_status cmp_check_out_layout(const mll_tensor *out) {
    int64_t st[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (out->ndim < 0 || out->ndim > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
    }
    for (i = 0; i < MLL_MAX_DIMS; ++i) {
        st[i] = 0;
        sh[i] = 0;
    }
    for (i = 0; i < out->ndim; ++i) {
        if (out->shape[i] > 1) {
            if (out->stride[i] == 0) {
                return MLL_E_LAYOUT;
            }
            st[n] = out->stride[i];
            sh[n] = out->shape[i];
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

/* Bước 10: data căn theo kích thước phần tử của dtype của chính tensor đó. */
static int cmp_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi x == y * n (x, y >= 0, n >= 1); so bằng phép chia nên không tràn số. */
static int cmp_eq_mul(int64_t x, int64_t y, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (x % n == 0 && x / n == y) ? 1 : 0;
}

/*
 * Lập kế hoạch duyệt (gọi sau bước 1-10). Bỏ chiều kích thước 1 của out:
 * ở đó out, a, b đều chỉ có chỉ số 0. Gộp chiều u (ngoài) với chiều v
 * (trong, ngay sau u) khi stride[u] == stride[v] * shape[v] với cả out,
 * a, b: i * stride[u] + j * stride[v] = (i * shape[v] + j) * stride[v].
 */
static mll_status cmp_plan(cmp_iter *it, const mll_tensor *out, const mll_tensor *a,
                           const mll_tensor *b) {
    int32_t nd = out->ndim;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;

    it->nd = 0;
    if (nd < 0 || nd > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sa[d] = 0;
        it->sb[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        if (out->shape[d] == 1) {
            continue;
        }
        if (out->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 5 */
        }
        it->shape[n] = out->shape[d];
        it->so[n] = out->stride[d];
        it->sa[n] = cmp_stride(a, nd, d);
        it->sb[n] = cmp_stride(b, nd, d);
        ++n;
    }
    if (n == 0) {
        n = 1; /* numel = 1: một chiều kích thước 1, mọi stride 0 */
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        if (cmp_eq_mul(it->so[w], it->so[r], len) && cmp_eq_mul(it->sa[w], it->sa[r], len) &&
            cmp_eq_mul(it->sb[w], it->sb[r], len) && it->shape[w] <= INT64_MAX / len) {
            it->shape[w] *= len;
        } else {
            ++w;
            it->shape[w] = len;
        }
        it->so[w] = it->so[r];
        it->sa[w] = it->sa[r];
        it->sb[w] = it->sb[r];
    }
    it->nd = w + 1;
    return MLL_OK;
}

/* Thân chung của bốn op; thứ tự kiểm đúng như compare.h. */
static mll_status cmp_exec(int32_t op, const mll_tensor *out, const mll_tensor *a,
                           const mll_tensor *b) {
    mll_status st;
    uintptr_t olo = 0u;
    uintptr_t ohi = 0u;
    uintptr_t alo = 0u;
    uintptr_t ahi = 0u;
    uintptr_t blo = 0u;
    uintptr_t bhi = 0u;
    cmp_iter it;
    int32_t sdtype;

    /* 1 */
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(a);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(b);
    if (st != MLL_OK) {
        return st;
    }
    /* 2: minimum/maximum giữ dtype nguồn; eq/lt ghi bool. */
    if (a->dtype != b->dtype) {
        return MLL_E_DTYPE;
    }
    sdtype = a->dtype;
    if (op == CMP_EQ || op == CMP_LT) {
        if (out->dtype != MLL_BOOL) {
            return MLL_E_DTYPE;
        }
    } else if (out->dtype != sdtype) {
        return MLL_E_DTYPE;
    }
    /* 3: không có tổ hợp (op, dtype) bị cấm khi đã qua bước 2. */
    /* 4 */
    st = cmp_check_shape(out, a, b);
    if (st != MLL_OK) {
        return st;
    }
    /* 5: out rỗng thì a, b cũng không cần đọc. */
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /* 6 */
    if (out->data == NULL || a->data == NULL || b->data == NULL) {
        return MLL_E_ARG;
    }
    /* 7 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(a, &alo, &ahi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(b, &blo, &bhi);
    if (st != MLL_OK) {
        return st;
    }
    /* 8 */
    if (mll_ranges_overlap(olo, ohi, alo, ahi) || mll_ranges_overlap(olo, ohi, blo, bhi)) {
        return MLL_E_ALIAS;
    }
    /* 9 */
    st = cmp_check_out_layout(out);
    if (st != MLL_OK) {
        return st;
    }
    /* 10 */
    if (cmp_misaligned(out) || cmp_misaligned(a) || cmp_misaligned(b)) {
        return MLL_E_LAYOUT;
    }
    /* 11 */
    st = cmp_plan(&it, out, a, b);
    if (st != MLL_OK) {
        return st;
    }
    /* Từ đây chỉ ghi, không còn đường trả lỗi. */
    cmp_run(op, sdtype, &it, out->data, a->data, b->data);
    return MLL_OK;
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_minimum_workspace(const mll_tensor *out, const mll_tensor *a,
                                     const mll_tensor *b) {
    (void)out;
    (void)a;
    (void)b;
    return 0;
}

MLL_API size_t mll_maximum_workspace(const mll_tensor *out, const mll_tensor *a,
                                     const mll_tensor *b) {
    (void)out;
    (void)a;
    (void)b;
    return 0;
}

MLL_API size_t mll_eq_workspace(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b) {
    (void)out;
    (void)a;
    (void)b;
    return 0;
}

MLL_API size_t mll_lt_workspace(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b) {
    (void)out;
    (void)a;
    (void)b;
    return 0;
}

MLL_API mll_status mll_minimum(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                               void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return cmp_exec(CMP_MINIMUM, out, a, b);
}

MLL_API mll_status mll_maximum(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                               void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return cmp_exec(CMP_MAXIMUM, out, a, b);
}

MLL_API mll_status mll_eq(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                          void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return cmp_exec(CMP_EQ, out, a, b);
}

MLL_API mll_status mll_lt(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                          void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return cmp_exec(CMP_LT, out, a, b);
}

/*
 * softmax.c: mll_softmax. Phạm vi, công thức, thứ tự kiểm, mã lỗi: softmax.h.
 * Helper kiểm chép từ ref/act.c thành static ở đây; kế hoạch duyệt giữ chiều cuối làm hàng.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 * Chỉ gọi libm: expf (f32, bf16, f16), exp (f64).
 */
#include "softmax.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "softmax.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "softmax.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "softmax.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
/* Khối #error chung; mẫu scale_axpy.c:11-27. */
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "softmax.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "softmax.c needs IEEE 754 binary32 float and binary64 double"
#endif

/*
 * Kế hoạch duyệt. Chiều hàng (shape[:-1] sau khi bỏ chiều 1 và gộp): nd chiều (có thể 0),
 * shape, so, sx (stride phần tử của out, x). Chiều cuối: n phần tử, stride son (out), sxn (x).
 */
typedef struct sm_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t n;
    int64_t son;
    int64_t sxn;
} sm_iter;

/* ---- Một hàng (softmax.h); mỗi phép một câu lệnh, làm tròn một lần ---- */

/*
 * f64. out không giao x (bước 8) nên restrict trên o là đúng; x được tự chồng.
 * out còn chứa e_j tạm giữa lượt cộng tổng và lượt chuẩn hóa: bước 8, 9 bảo đảm
 * không alias x và không tự chồng nên vị trí nào ghi e_j thì đọc lại đúng vị trí đó.
 * v != v là phép thử NaN (không cần isnan, -ffinite-math-only đã bị chặn ở trên).
 */
static void sm_row_f64(double *restrict o, const double *x, int64_t n, int64_t so,
                       int64_t sx) {
    double m = x[0];
    double s = 0.0;
    int64_t j;

    for (j = 1; j < n; ++j) {
        double v = x[j * sx];
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) {
            m = v;
        }
    }
    /* Một lượt exp duy nhất: e_j lưu vào out, lượt sau đọc lại e_j từ out. */
    for (j = 0; j < n; ++j) {
        double v = x[j * sx];
        double d = v - m;
        double e = exp(d);
        s = s + e;
        o[j * so] = e;
    }
    for (j = 0; j < n; ++j) {
        double e = o[j * so];
        double y = e / s;
        o[j * so] = y;
    }
}

/*
 * f32 thuần. Kiểu tính và kiểu out trùng nhau nên một lượt expf là đủ: e_j lưu vào
 * out làm scratch giữa lượt cộng tổng và lượt chuẩn hóa (như sm_row_f64). Đọc x trực
 * tiếp cho cùng giá trị như qua sm_load_f32 ở dtype f32.
 */
static void sm_row_f32_pure(float *restrict o, const float *x, int64_t n, int64_t so,
                            int64_t sx) {
    float m = x[0];
    float s = 0.0f;
    int64_t j;

    for (j = 1; j < n; ++j) {
        float v = x[j * sx];
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) {
            m = v;
        }
    }
    for (j = 0; j < n; ++j) {
        float v = x[j * sx];
        float d = v - m;
        float e = expf(d);
        s = s + e;
        o[j * so] = e;
    }
    for (j = 0; j < n; ++j) {
        float e = o[j * so];
        float y = e / s;
        o[j * so] = y;
    }
}

/* Đọc phần tử i (offset phần tử) của x kiểu f32/bf16/f16, nâng lên f32 chính xác. */
static float sm_load_f32(int32_t dtype, const void *x, int64_t i) {
    if (dtype == MLL_F32) {
        return ((const float *)x)[i];
    }
    if (dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)x)[i]);
    }
    return mll_f16_to_f32(((const uint16_t *)x)[i]);
}

/* Ghi y (f32) vào phần tử i của out; bf16, f16 làm tròn RNE đúng một lần. */
static void sm_store_f32(int32_t dtype, void *o, int64_t i, float y) {
    if (dtype == MLL_F32) {
        ((float *)o)[i] = y;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)o)[i] = mll_f32_to_bf16(y);
    } else {
        ((uint16_t *)o)[i] = mll_f32_to_f16(y);
    }
}

/*
 * bf16, f16: tính ở f32 nhưng vẫn hai lượt expf như trước. e_j kiểu tính f32 không
 * lưu vào out 16-bit được mà không làm tròn sớm một lần, sẽ đổi bit kết quả cuối;
 * tile ngăn xếp kích thước cố định cũng không chứa trọn hàng có N tùy ý.
 */
static void sm_row_f32_half(int32_t dtype, void *o, const void *x, int64_t n, int64_t so,
                            int64_t sx) {
    float m = sm_load_f32(dtype, x, 0);
    float s = 0.0f;
    int64_t j;

    for (j = 1; j < n; ++j) {
        float v = sm_load_f32(dtype, x, j * sx);
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) {
            m = v;
        }
    }
    for (j = 0; j < n; ++j) {
        float v = sm_load_f32(dtype, x, j * sx);
        float d = v - m;
        float e = expf(d);
        s = s + e;
    }
    for (j = 0; j < n; ++j) {
        float v = sm_load_f32(dtype, x, j * sx);
        float d = v - m;
        float e = expf(d);
        float y = e / s;
        sm_store_f32(dtype, o, j * so, y);
    }
}

/* Một hàng bắt đầu ở offset (phần tử) oo, ox; chọn hàm theo dtype. */
static void sm_row(int32_t dtype, void *od, const void *xd, int64_t oo, int64_t ox,
                   const sm_iter *it) {
    switch (dtype) {
    case MLL_F64:
        sm_row_f64((double *)od + oo, (const double *)xd + ox, it->n, it->son, it->sxn);
        break;
    case MLL_F32:
        sm_row_f32_pure((float *)od + oo, (const float *)xd + ox, it->n, it->son, it->sxn);
        break;
    case MLL_BF16:
    case MLL_F16:
        sm_row_f32_half(dtype, (uint16_t *)od + oo, (const uint16_t *)xd + ox, it->n, it->son,
                        it->sxn);
        break;
    default:
        break; /* bước 3, 11 đã chặn */
    }
}

/* Duyệt các hàng theo thứ tự hàng; offset luôn nằm trong khoảng đã kiểm ở bước 7. */
static void sm_run(int32_t dtype, const sm_iter *it, void *od, const void *xd) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t ox = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (;;) {
        sm_row(dtype, od, xd, oo, ox, it);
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
        if (d < 0) {
            break;
        }
    }
}

/* ---- Kiểm ---- */

/* Bước 3: chỉ dtype số thực. */
static int sm_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1
                                                                                          : 0;
}

/* Bước 4: x.ndim >= 1, out.shape == x.shape, không broadcast. */
static mll_status sm_check_shape(const mll_tensor *out, const mll_tensor *x) {
    int32_t d;

    if (x->ndim < 1 || out->ndim != x->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < out->ndim; ++d) {
        if (out->shape[d] != x->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

/* Bước 9: chép act_check_dst_layout của act.c (stride 0, điều kiện lồng nhau). */
static mll_status sm_check_dst_layout(const mll_tensor *t) {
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
static int sm_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi v == u * n (n >= 1); so bằng phép chia nên không tràn số. */
static int sm_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/*
 * Bước 11. Chiều cuối giữ nguyên làm vòng trong (kể cả khi dài 1). Chiều hàng (0..ndim-2): bỏ
 * chiều kích thước 1; gộp chiều u (ngoài) với v (trong) khi stride[u] == stride[v] * shape[v] với
 * cả out và x. Kiểm lại bất biến của bước 1, 3, 4, 5 (phòng thủ): sai thì MLL_E_INVARIANT,
 * chưa ghi gì.
 */
static mll_status sm_plan(sm_iter *it, const mll_tensor *out, const mll_tensor *x) {
    int32_t nd = out->ndim;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;

    it->nd = 0;
    it->n = 0;
    it->son = 0;
    it->sxn = 0;
    if (nd < 1 || nd > MLL_MAX_DIMS || x->ndim != nd) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1, 4 */
    }
    if (!sm_supported(out->dtype) || x->dtype != out->dtype) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 2, 3 */
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        if (x->shape[d] != out->shape[d]) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 4 */
        }
        if (out->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 5 */
        }
    }
    /* Chiều cuối. */
    it->n = out->shape[nd - 1];
    it->son = out->stride[nd - 1];
    it->sxn = x->stride[nd - 1];
    /* Chiều hàng. */
    for (d = 0; d < nd - 1; ++d) {
        if (out->shape[d] == 1) {
            continue;
        }
        it->shape[n] = out->shape[d];
        it->so[n] = out->stride[d];
        it->sx[n] = x->stride[d];
        ++n;
    }
    if (n > 0) {
        w = 0;
        for (r = 1; r < n; ++r) {
            int64_t len = it->shape[r];
            if (sm_eq_mul(it->so[w], it->so[r], len) && sm_eq_mul(it->sx[w], it->sx[r], len) &&
                it->shape[w] <= INT64_MAX / len) {
                it->shape[w] *= len;
            } else {
                ++w;
                it->shape[w] = len;
            }
            it->so[w] = it->so[r];
            it->sx[w] = it->sx[r];
        }
        n = w + 1;
    }
    it->nd = n; /* 0: chỉ một hàng */
    return MLL_OK;
}

/* Thân của mll_softmax. Thứ tự kiểm đúng như softmax.h. */
static mll_status sm_exec(const mll_tensor *out, const mll_tensor *x) {
    mll_status st;
    uintptr_t olo = 0u;
    uintptr_t ohi = 0u;
    uintptr_t xlo = 0u;
    uintptr_t xhi = 0u;
    sm_iter it;

    /* 1: theo thứ tự tham số. */
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(x);
    if (st != MLL_OK) {
        return st;
    }
    /* 2 */
    if (x->dtype != out->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!sm_supported(out->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4 */
    st = sm_check_shape(out, x);
    if (st != MLL_OK) {
        return st;
    }
    /* 5: out rỗng thì không đọc, không ghi gì. */
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /* 6: sau bước 4, out không rỗng kéo theo x không rỗng. */
    if (out->data == NULL || x->data == NULL) {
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
    /* 8: kể cả trùng nhau. */
    if (mll_ranges_overlap(olo, ohi, xlo, xhi)) {
        return MLL_E_ALIAS;
    }
    /* 9 */
    st = sm_check_dst_layout(out);
    if (st != MLL_OK) {
        return st;
    }
    /* 10 */
    if (sm_misaligned(out) || sm_misaligned(x)) {
        return MLL_E_LAYOUT;
    }
    /* 11 */
    st = sm_plan(&it, out, x);
    if (st != MLL_OK) {
        return st;
    }
    if (it.n < 1) {
        return MLL_E_INVARIANT; /* bước 5 đã trả khi numel = 0 */
    }
    /* 12: từ đây chỉ ghi, không còn đường trả lỗi. */
    sm_run(out->dtype, &it, out->data, x->data);
    return MLL_OK;
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_softmax_workspace(const mll_tensor *out, const mll_tensor *x) {
    (void)out;
    (void)x;
    return 0;
}

MLL_API mll_status mll_softmax(const mll_tensor *out, const mll_tensor *x, void *ws,
                               size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return sm_exec(out, x);
}

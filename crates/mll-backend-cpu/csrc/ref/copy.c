/*
 * copy.c: mll_copy (sao chép từng phần tử src -> out cùng dtype/shape).
 * Hợp đồng, thứ tự kiểm và rủi ro: copy.h.
 * Helper kiểm layout, căn lề và lập kế hoạch duyệt chép theo khuôn
 * cast.c/scale_axpy.c thành static ở đây, không đưa vào mll_common.h.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được.
 * Không gọi BLAS hay hàm thư viện toán; mọi phần tử được đọc/ghi bằng
 * memcpy trên mẫu bit, không có phép toán số thực của C.
 */
#include "copy.h"

#include <float.h>

#if defined(__FAST_MATH__)
#error "copy.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "copy.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "copy.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "copy.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "copy.c needs IEEE 754 binary32 float and binary64 double"
#endif
#if defined(__BYTE_ORDER__) && defined(__FLOAT_WORD_ORDER__) && \
    __BYTE_ORDER__ != __FLOAT_WORD_ORDER__
#error "copy.c reads floating point data as same-width integers: float word order must match byte order"
#endif

/*
 * Kế hoạch duyệt (như cv_iter của cast.c): các chiều của out sau khi bỏ
 * chiều kích thước 1 và gộp chiều liền kề. so/ss là stride của out/src
 * theo phần tử.
 */
typedef struct cp_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t ss[MLL_MAX_DIMS];
} cp_iter;

/* Bước 8 (chép điều kiện lồng nhau của binary.c): chiều kích thước lớn
 * hơn 1 của out có stride khác 0, và out không tự chồng. */
static mll_status cp_check_out_layout(const mll_tensor *t) {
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
        /* reach <= span - 1 đã kiểm ở bước 6; giữ để không tràn số có dấu. */
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Bước 9: data căn theo kích thước phần tử của dtype chung. */
static int cp_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi v == u * n (v, u >= 0, n >= 1); so bằng phép chia nên không tràn số. */
static int cp_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/*
 * Lập kế hoạch duyệt (bước 10; thuần). Bỏ chiều kích thước 1: ở đó out
 * và src chỉ có chỉ số 0. Gộp chiều u (ngoài) với chiều v (trong, ngay
 * sau u) khi stride[u] == stride[v] * shape[v] với cả out và src:
 * i * stride[u] + j * stride[v] = (i * shape[v] + j) * stride[v], nên
 * thứ tự và offset giữ nguyên với cả hai tensor. Kiểm lại bất biến của
 * bước 1-3 (phòng thủ): sai thì MLL_E_INVARIANT, chưa ghi gì.
 */
static mll_status cp_plan(cp_iter *it, const mll_tensor *out, const mll_tensor *src) {
    int32_t nd = out->ndim;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;

    it->nd = 0;
    if (nd < 0 || nd > MLL_MAX_DIMS || src->ndim != nd) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1, 3 */
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->ss[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        if (src->shape[d] != out->shape[d]) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 3 */
        }
        if (src->dtype != out->dtype) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 2 */
        }
        if (out->stride[d] < 0 || src->stride[d] < 0) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
        }
        if (out->shape[d] == 1) {
            continue;
        }
        if (out->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 4 */
        }
        it->shape[n] = out->shape[d];
        it->so[n] = out->stride[d];
        it->ss[n] = src->stride[d];
        ++n;
    }
    if (n == 0) {
        n = 1; /* numel = 1: một chiều kích thước 1, mọi stride 0 */
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        if (cp_eq_mul(it->so[w], it->so[r], len) && cp_eq_mul(it->ss[w], it->ss[r], len) &&
            it->shape[w] <= INT64_MAX / len) {
            it->shape[w] *= len;
        } else {
            ++w;
            it->shape[w] = len;
        }
        it->so[w] = it->so[r];
        it->ss[w] = it->ss[r];
    }
    it->nd = w + 1;
    return MLL_OK;
}

/*
 * Sao chép một hàng trong cùng: n phần tử, bước sob/ssb theo byte.
 *
 * row_copy != 0 (kiểm một lần ở cp_walk): sob == ssb == esz, tức stride byte của hàng bằng esz ở
 * cả hai phía, nên cả hàng là một khối liên tục và memcpy một lần nặng bằng n lần memcpy từng
 * phần tử của nhánh không bool (chép nguyên mẫu bit), kết quả từng bit như nhau; nd == 1 thì đó
 * là memcpy toàn bộ buffer. memcpy hợp lệ vì khoảng byte của out không giao của src (bước 7);
 * n * esz không tràn size_t vì n <= span của cả hai phía, đã kiểm ở bước 6. Bool không bao giờ
 * bật row_copy (xem cp_walk): byte khác 0 phải chuẩn hoá về 1 ở vòng lặp dưới. Hàng strided
 * cũng đi đường cũ từng phần tử.
 */
static void cp_row(unsigned char *o, const unsigned char *ip, int64_t n, int64_t sob,
                   int64_t ssb, size_t esz, int is_bool, int row_copy) {
    int64_t i;

    if (row_copy != 0) {
        memcpy(o, ip, (size_t)n * esz);
        return;
    }
    for (i = 0; i < n; ++i) {
        if (is_bool) {
            o[i * sob] = (unsigned char)(ip[i * ssb] != 0u ? 1u : 0u);
        } else {
            memcpy(o + i * sob, ip + i * ssb, esz);
        }
    }
}

/*
 * Duyệt theo kế hoạch it, thứ tự hàng của out, chiều cuối là vòng trong
 * (như cv_walk của cast.c). Offset của mỗi tensor luôn nằm trong
 * [0, span) đã kiểm ở bước 6 (mỗi lần lùi về 0 trừ đúng stride * chỉ số
 * hiện tại), nên không tràn số và không tạo con trỏ ra ngoài vùng.
 */
static void cp_walk(const cp_iter *it, unsigned char *od, const unsigned char *id,
                    size_t esz, int is_bool) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t oi = 0;
    int32_t last = it->nd - 1;
    int32_t d;
    int row_copy;

    /*
     * Kiểm fast-path một lần mỗi lời gọi: không bool và chiều cuối liên tục ở cả hai phía
     * (stride theo phần tử 1, tức stride byte bằng esz). Mọi hàng cùng dùng so/ss của chiều
     * cuối nên một lần kiểm là đủ. Bool bị loại: là cùng dtype nhưng phải chuẩn hoá byte khác 0
     * về 1 (copy.h), memcpy thô sẽ phá hợp đồng đó.
     */
    row_copy = (is_bool == 0 && it->so[last] == 1 && it->ss[last] == 1) ? 1 : 0;
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (;;) {
        cp_row(od + oo * (int64_t)esz, id + oi * (int64_t)esz, it->shape[last],
               it->so[last] * (int64_t)esz, it->ss[last] * (int64_t)esz, esz, is_bool, row_copy);
        d = last - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                oi += it->ss[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            oi -= it->ss[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) {
            break;
        }
    }
}

/* Thân của mll_copy. Thứ tự kiểm đúng như copy.h. */
static mll_status cp_exec(const mll_tensor *out, const mll_tensor *src) {
    mll_status st;
    uintptr_t olo = 0u;
    uintptr_t ohi = 0u;
    uintptr_t slo = 0u;
    uintptr_t shi = 0u;
    cp_iter it;
    int32_t d;
    size_t esz;

    /* 1: theo thứ tự tham số, out rồi src. */
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(src);
    if (st != MLL_OK) {
        return st;
    }
    /* 2: copy không đổi dtype; việc đó thuộc cast tường minh. */
    if (src->dtype != out->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3: không broadcast. */
    if (out->ndim != src->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < out->ndim; ++d) {
        if (out->shape[d] != src->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    /* 4: out rỗng thì không đọc, không ghi gì. */
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /* 5: sau bước 3, out không rỗng kéo theo src không rỗng. */
    if (out->data == NULL || src->data == NULL) {
        return MLL_E_ARG;
    }
    /* 6 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(src, &slo, &shi);
    if (st != MLL_OK) {
        return st;
    }
    /* 7: kể cả trùng nhau; copy không có tham số inout. */
    if (mll_ranges_overlap(olo, ohi, slo, shi)) {
        return MLL_E_ALIAS;
    }
    /* 8 */
    st = cp_check_out_layout(out);
    if (st != MLL_OK) {
        return st;
    }
    /* 9 */
    if (cp_misaligned(out) || cp_misaligned(src)) {
        return MLL_E_LAYOUT;
    }
    /* 10 */
    st = cp_plan(&it, out, src);
    if (st != MLL_OK) {
        return st;
    }
    esz = mll_dtype_size(out->dtype);
    if (esz == 0u) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
    }
    /* Từ đây chỉ ghi, không còn đường trả lỗi. */
    cp_walk(&it, (unsigned char *)out->data, (const unsigned char *)src->data, esz,
            out->dtype == MLL_BOOL ? 1 : 0);
    return MLL_OK;
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_copy_workspace(const mll_tensor *out, const mll_tensor *src) {
    (void)out;
    (void)src;
    return 0;
}

MLL_API mll_status mll_copy(const mll_tensor *out, const mll_tensor *src, void *ws,
                            size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return cp_exec(out, src);
}

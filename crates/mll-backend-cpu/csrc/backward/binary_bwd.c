/*
 * binary_bwd.c: kernel backward của add/sub/mul/div, maximum/minimum. Phạm vi, công thức,
 * thứ tự kiểm và mã lỗi: binary_bwd.h. Khuôn broadcast/plan/layout chép từ
 * ref/binary.c; accumulator trong ws chép khuôn workspace của matmul_backward.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 * Không gọi BLAS hay hàm libm nào.
 */
#include "binary_bwd.h"

#include <float.h>

#if defined(__FAST_MATH__)
#error "binary_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "binary_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "binary_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "binary_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "binary_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

enum { BB_ADD = 0, BB_SUB = 1, BB_MUL = 2, BB_DIV = 3, BB_MAX = 4, BB_MIN = 5 };

typedef struct bb_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t sg[MLL_MAX_DIMS];  /* grad_out */
    int64_t sa[MLL_MAX_DIMS];  /* a */
    int64_t sb[MLL_MAX_DIMS];  /* b */
    int64_t saa[MLL_MAX_DIMS]; /* accumulator a (stride gốc của a) */
    int64_t sbb[MLL_MAX_DIMS]; /* accumulator b */
} bb_iter;

static float bb_ld(int32_t dtype, const void *p, int64_t i) {
    if (dtype == MLL_F32) return ((const float *)p)[i];
    if (dtype == MLL_BF16) return mll_bf16_to_f32(((const uint16_t *)p)[i]);
    return mll_f16_to_f32(((const uint16_t *)p)[i]);
}

static void bb_st(int32_t dtype, void *p, int64_t i, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[i] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[i] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[i] = mll_f32_to_f16(v);
    }
}

/* Đóng góp của một vị trí đã broadcast ở f64. */
static void bb_contrib_f64(int32_t op, double g, double av, double bv, double *da, double *db) {
    if (op == BB_ADD) {
        *da = *da + g;
        *db = *db + g;
    } else if (op == BB_SUB) {
        double neg = -g;
        *da = *da + g;
        *db = *db + neg;
    } else if (op == BB_MUL) {
        double ca = g * bv;
        double cb = g * av;
        *da = *da + ca;
        *db = *db + cb;
    } else if (op == BB_MAX || op == BB_MIN) {
        /* a thua khi lo < hi, b thua khi hi < lo; NaN thì không bên nào thua. */
        double lo = (op == BB_MAX) ? av : bv;
        double hi = (op == BB_MAX) ? bv : av;
        double half = g * 0.5;
        double ca = (av == bv) ? half : ((lo < hi) ? 0.0 : g);
        double cb = (av == bv) ? half : ((hi < lo) ? 0.0 : g);
        *da = *da + ca;
        *db = *db + cb;
    } else {
        double ca = g / bv;
        double neg_a = -av;
        double quot = neg_a / bv;
        double ratio = quot / bv;
        double cb = g * ratio;
        *da = *da + ca;
        *db = *db + cb;
    }
}

static inline __attribute__((always_inline)) void bb_contrib_f32(int32_t op, float g, float av,
                                                                float bv, float *da, float *db) {
    if (op == BB_ADD) {
        *da = *da + g;
        *db = *db + g;
    } else if (op == BB_SUB) {
        float neg = -g;
        *da = *da + g;
        *db = *db + neg;
    } else if (op == BB_MUL) {
        float ca = g * bv;
        float cb = g * av;
        *da = *da + ca;
        *db = *db + cb;
    } else if (op == BB_MAX || op == BB_MIN) {
        /* a thua khi lo < hi, b thua khi hi < lo; NaN thì không bên nào thua. */
        float lo = (op == BB_MAX) ? av : bv;
        float hi = (op == BB_MAX) ? bv : av;
        float half = g * 0.5f;
        float ca = (av == bv) ? half : ((lo < hi) ? 0.0f : g);
        float cb = (av == bv) ? half : ((hi < lo) ? 0.0f : g);
        *da = *da + ca;
        *db = *db + cb;
    } else {
        float ca = g / bv;
        float neg_a = -av;
        float quot = neg_a / bv;
        float ratio = quot / bv;
        float cb = g * ratio;
        *da = *da + ca;
        *db = *db + cb;
    }
}

static void bb_run_f64(int32_t op, const bb_iter *it, const double *go, const double *a,
                       const double *b, double *acc_a, double *acc_b) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t og = 0, oa = 0, ob = 0, oaa = 0, obb = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (;;) {
        bb_contrib_f64(op, go[og], a[oa], b[ob], &acc_a[oaa], &acc_b[obb]);
        d = it->nd - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                og += it->sg[d];
                oa += it->sa[d];
                ob += it->sb[d];
                oaa += it->saa[d];
                obb += it->sbb[d];
                break;
            }
            og -= it->sg[d] * idx[d];
            oa -= it->sa[d] * idx[d];
            ob -= it->sb[d] * idx[d];
            oaa -= it->saa[d] * idx[d];
            obb -= it->sbb[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
}

/* Accumulator f32-kind: wide = toán hạng bị rút gọn, cộng dồn bằng double. */
static inline __attribute__((always_inline)) void bb_acc_add(void *acc, int wide, int64_t i,
                                                             float v) {
    if (wide) {
        ((double *)acc)[i] += (double)v;
    } else {
        ((float *)acc)[i] += v;
    }
}

/* Đọc một ô: tổng double làm tròn về f32 đúng một lần. */
static inline float bb_acc_get(const void *acc, int wide, int64_t i) {
    return wide ? (float)((const double *)acc)[i] : ((const float *)acc)[i];
}

static void bb_run_f32(int32_t dtype, int32_t op, const bb_iter *it, const void *go,
                       const void *a, const void *b, void *acc_a, void *acc_b, int wide_a,
                       int wide_b) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t og = 0, oa = 0, ob = 0, oaa = 0, obb = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (;;) {
        float g = bb_ld(dtype, go, og);
        float av = bb_ld(dtype, a, oa);
        float bv = bb_ld(dtype, b, ob);
        float ca = 0.0f;
        float cb = 0.0f;
        bb_contrib_f32(op, g, av, bv, &ca, &cb);
        bb_acc_add(acc_a, wide_a, oaa, ca);
        bb_acc_add(acc_b, wide_b, obb, cb);
        d = it->nd - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                og += it->sg[d];
                oa += it->sa[d];
                ob += it->sb[d];
                oaa += it->saa[d];
                obb += it->sbb[d];
                break;
            }
            og -= it->sg[d] * idx[d];
            oa -= it->sa[d] * idx[d];
            ob -= it->sb[d] * idx[d];
            oaa -= it->saa[d] * idx[d];
            obb -= it->sbb[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
}

/* ---- Đường nhanh f32 ----
 * Dùng khi a, b, grad_out cùng shape (không broadcast) và cả năm tensor liền khối
 * theo hàng. Khi đó vị trí thứ i của y ứng với phần tử i của cả năm tensor, mỗi ô
 * accumulator nhận đúng một đóng góp, nên ghi thẳng 0.0f + đóng góp ra grad, không
 * qua ws. Đóng góp tính bằng chính bb_contrib_f32 của đường tổng quát.
 * Trùng bit: không -ffast-math, không FMA thì hai bản biên dịch của cùng chuỗi phép
 * chỉ có thể khác nhau ở mẫu bit của NaN (thứ tự toán hạng do trình biên dịch chọn).
 * Vì vậy hễ có đầu ra NaN thì đường nhanh bỏ, đường tổng quát tính lại từ đầu và
 * ghi đè toàn bộ grad_a, grad_b. */

/* numel(t) nếu t liền khối theo hàng, -1 nếu không (kể cả khi có chiều 0). Chiều
 * kích thước 1 không xét stride vì chỉ số của nó luôn 0. */
static int64_t bb_flat_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t d;
    for (d = t->ndim - 1; d >= 0; --d) {
        int64_t len = t->shape[d];
        if (len == 1) continue;
        if (len < 1 || t->stride[d] != n || n > INT64_MAX / len) return -1;
        n *= len;
    }
    return n;
}

/* Trả khác 0 nếu một trong hai đóng góp là NaN. */
static inline __attribute__((always_inline)) int32_t bb_flat_elem(int32_t op, float g, float av,
                                                                 float bv, float *ga,
                                                                 float *gb) {
    float da = 0.0f;
    float db = 0.0f;
    bb_contrib_f32(op, g, av, bv, &da, &db);
    *ga = da;
    *gb = db;
    return (int32_t)(da != da) | (int32_t)(db != db);
}

/* Gọi với op hằng để vòng lặp không rẽ nhánh. Khối trong có số vòng hằng (8) để -O2
 * được phép vector hóa; các phần tử độc lập nên vector hóa không đổi bit. restrict
 * đúng vì bước 7 đã chặn hai output giao nhau hoặc giao input. */
static inline __attribute__((always_inline)) int32_t bb_flat_loop(
    int32_t op, float *restrict ga, float *restrict gb, const float *restrict go,
    const float *restrict a, const float *restrict b, int64_t n) {
    int64_t i;
    int32_t l;
    int32_t bad = 0;

    for (i = 0; n - i >= 8; i += 8) {
        for (l = 0; l < 8; ++l) {
            bad |= bb_flat_elem(op, go[i + l], a[i + l], b[i + l], &ga[i + l], &gb[i + l]);
        }
    }
    for (; i < n; ++i) bad |= bb_flat_elem(op, go[i], a[i], b[i], &ga[i], &gb[i]);
    return bad;
}

/* Chỉ gọi khi mọi kiểm đã qua, dtype f32 và numel(y) > 0. Trả 1 khi đã ghi xong cả
 * hai output; 0 khi không đủ điều kiện hoặc gặp NaN (bên gọi chạy đường tổng quát). */
static int bb_try_flat_f32(int32_t op, const mll_tensor *grad_a, const mll_tensor *grad_b,
                           const mll_tensor *grad_out, const mll_tensor *a,
                           const mll_tensor *b) {
    float *ga = (float *)grad_a->data;
    float *gb = (float *)grad_b->data;
    const float *go = (const float *)grad_out->data;
    const float *ad = (const float *)a->data;
    const float *bd = (const float *)b->data;
    int64_t n;
    int32_t d, bad;

    if (a->ndim != b->ndim) return 0;
    for (d = 0; d < a->ndim; ++d) {
        if (a->shape[d] != b->shape[d]) return 0;
    }
    /* Bước 4 đã kiểm: khi a, b cùng shape thì grad_a, grad_b, grad_out cũng vậy. */
    n = bb_flat_numel(a);
    if (n < 0 || bb_flat_numel(b) != n || bb_flat_numel(grad_out) != n ||
        bb_flat_numel(grad_a) != n || bb_flat_numel(grad_b) != n) {
        return 0;
    }
    if (op == BB_ADD) {
        bad = bb_flat_loop(BB_ADD, ga, gb, go, ad, bd, n);
    } else if (op == BB_SUB) {
        bad = bb_flat_loop(BB_SUB, ga, gb, go, ad, bd, n);
    } else if (op == BB_MUL) {
        bad = bb_flat_loop(BB_MUL, ga, gb, go, ad, bd, n);
    } else if (op == BB_MAX) {
        bad = bb_flat_loop(BB_MAX, ga, gb, go, ad, bd, n);
    } else if (op == BB_MIN) {
        bad = bb_flat_loop(BB_MIN, ga, gb, go, ad, bd, n);
    } else {
        bad = bb_flat_loop(BB_DIV, ga, gb, go, ad, bd, n);
    }
    return bad == 0;
}

/* ---- Kiểm (chép khuôn binary.c) ---- */

static int bb_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

static int64_t bb_dim(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    return (k < 0) ? 1 : t->shape[k];
}

static int64_t bb_stride(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    if (k < 0 || t->shape[k] == 1) return 0;
    return t->stride[k];
}

/* Stride liền của shape t ở chiều d của grad_out: tích các kích thước
 * bên trong của t (0 khi chiều vắng mặt hoặc kích thước 1 trong t).
 * Accumulator được cấp theo numel(t) phần tử liên tiếp, nên phải lập chỉ
 * mục bằng stride liền này, không phải stride gốc của t (nếu không,
 * stride gốc + đệm/expand sẽ tràn segment hoặc gom sai ô). */
static int64_t bb_contig_stride(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    int64_t acc = 1;
    int32_t i;
    if (k < 0 || t->shape[k] == 1) return 0;
    for (i = k + 1; i < t->ndim; ++i) {
        acc *= t->shape[i];
    }
    return acc;
}

static mll_status bb_check_shape(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                 const mll_tensor *grad_out, const mll_tensor *a,
                                 const mll_tensor *b) {
    int32_t nd = (a->ndim > b->ndim) ? a->ndim : b->ndim;
    int32_t d;

    for (d = 0; d < nd; ++d) {
        int64_t da = bb_dim(a, nd, d);
        int64_t db = bb_dim(b, nd, d);
        if (da != db && da != 1 && db != 1) return MLL_E_SHAPE;
    }
    if (grad_out->ndim != nd) return MLL_E_SHAPE;
    for (d = 0; d < nd; ++d) {
        int64_t da = bb_dim(a, nd, d);
        int64_t db = bb_dim(b, nd, d);
        if (grad_out->shape[d] != ((da == 1) ? db : da)) return MLL_E_SHAPE;
    }
    if (grad_a->ndim != a->ndim || grad_b->ndim != b->ndim) return MLL_E_SHAPE;
    for (d = 0; d < a->ndim; ++d) {
        if (grad_a->shape[d] != a->shape[d]) return MLL_E_SHAPE;
    }
    for (d = 0; d < b->ndim; ++d) {
        if (grad_b->shape[d] != b->shape[d]) return MLL_E_SHAPE;
    }
    return MLL_OK;
}

static mll_status bb_check_dst_layout(const mll_tensor *t) {
    int64_t st_[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) return MLL_E_INVARIANT;
    for (i = 0; i < MLL_MAX_DIMS; ++i) {
        st_[i] = 0;
        sh[i] = 0;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] > 1) {
            if (t->stride[i] == 0) return MLL_E_LAYOUT;
            st_[n] = t->stride[i];
            sh[n] = t->shape[i];
            ++n;
        }
    }
    for (i = 1; i < n; ++i) {
        int64_t ks = st_[i];
        int64_t kn = sh[i];
        int32_t j = i - 1;
        while (j >= 0 && st_[j] > ks) {
            st_[j + 1] = st_[j];
            sh[j + 1] = sh[j];
            --j;
        }
        st_[j + 1] = ks;
        sh[j + 1] = kn;
    }
    for (i = 0; i < n; ++i) {
        if (st_[i] <= reach) return MLL_E_LAYOUT;
        if (st_[i] > (INT64_MAX - reach) / (sh[i] - 1)) return MLL_E_INVARIANT;
        reach += st_[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

static int bb_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static int bb_eq_mul(int64_t x, int64_t y, int64_t n) {
    if (n < 1) return 0;
    return (x % n == 0 && x / n == y) ? 1 : 0;
}

static mll_status bb_plan(bb_iter *it, const mll_tensor *grad_out, const mll_tensor *a,
                          const mll_tensor *b) {
    int32_t nd = grad_out->ndim;
    int32_t n = 0;
    int32_t d, w, r;

    it->nd = 0;
    if (nd < 0 || nd > MLL_MAX_DIMS) return MLL_E_INVARIANT;
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->sg[d] = 0;
        it->sa[d] = 0;
        it->sb[d] = 0;
        it->saa[d] = 0;
        it->sbb[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        if (grad_out->shape[d] == 1) continue;
        if (grad_out->shape[d] < 1) return MLL_E_INVARIANT;
        it->shape[n] = grad_out->shape[d];
        it->sg[n] = grad_out->stride[d];
        it->sa[n] = bb_stride(a, nd, d);
        it->sb[n] = bb_stride(b, nd, d);
        it->saa[n] = bb_contig_stride(a, nd, d);
        it->sbb[n] = bb_contig_stride(b, nd, d);
        ++n;
    }
    if (n == 0) {
        n = 1;
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        if (bb_eq_mul(it->sg[w], it->sg[r], len) && bb_eq_mul(it->sa[w], it->sa[r], len) &&
            bb_eq_mul(it->sb[w], it->sb[r], len) && bb_eq_mul(it->saa[w], it->saa[r], len) &&
            bb_eq_mul(it->sbb[w], it->sbb[r], len) && it->shape[w] <= INT64_MAX / len) {
            it->shape[w] *= len;
        } else {
            ++w;
            it->shape[w] = len;
        }
        it->sg[w] = it->sg[r];
        it->sa[w] = it->sa[r];
        it->sb[w] = it->sb[r];
        it->saa[w] = it->saa[r];
        it->sbb[w] = it->sbb[r];
    }
    it->nd = w + 1;
    return MLL_OK;
}

static int64_t bb_checked_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t i;
    if (mll_tensor_is_empty(t)) return 0;
    for (i = 0; i < t->ndim; ++i) {
        if (n > INT64_MAX / t->shape[i]) return -1;
        n *= t->shape[i];
    }
    return n;
}

static size_t bb_segment(int64_t numel, size_t elem) {
    size_t align = (size_t)MLL_WS_ALIGN;
    size_t bytes;
    if (numel <= 0) return 0;
    if ((size_t)numel > SIZE_MAX / elem) return 0;
    bytes = (size_t)numel * elem;
    if (bytes > SIZE_MAX - (align - 1u)) return 0;
    return (bytes + (align - 1u)) & ~(align - 1u);
}

/* Cỡ một ô accumulator của toán hạng n phần tử khi y có ny phần tử. n < ny nghĩa là
 * toán hạng bị rút gọn (nhiều đóng góp một ô): f32-kind cộng bằng double. */
static size_t bb_elem(int32_t dtype, int64_t n, int64_t ny) {
    return (dtype == MLL_F64 || n < ny) ? sizeof(double) : sizeof(float);
}

static size_t bb_ws_need(int32_t dtype, int64_t na, int64_t nb, int64_t ny) {
    size_t sa = bb_segment(na, bb_elem(dtype, na, ny));
    size_t sb = bb_segment(nb, bb_elem(dtype, nb, ny));
    if ((na > 0 && sa == 0) || (nb > 0 && sb == 0)) return 0;
    if (sa > SIZE_MAX - sb) return 0;
    return sa + sb;
}

static mll_status bb_exec(int32_t op, const mll_tensor *grad_a, const mll_tensor *grad_b,
                          const mll_tensor *grad_out, const mll_tensor *a, const mll_tensor *b,
                          void *ws, size_t ws_bytes) {
    mll_status st;
    mll_tensor ga_snap, gb_snap, go_snap, a_snap, b_snap;
    uintptr_t ga_lo = 0, ga_hi = 0, gb_lo = 0, gb_hi = 0, go_lo = 0, go_hi = 0, a_lo = 0,
            a_hi = 0, b_lo = 0, b_hi = 0;
    int64_t na, nb, ny;
    size_t seg_a, seg_b, need;
    bb_iter it;

    if (grad_a != NULL) {
        ga_snap = *grad_a;
        grad_a = &ga_snap;
    }
    if (grad_b != NULL) {
        gb_snap = *grad_b;
        grad_b = &gb_snap;
    }
    if (grad_out != NULL) {
        go_snap = *grad_out;
        grad_out = &go_snap;
    }
    if (a != NULL) {
        a_snap = *a;
        a = &a_snap;
    }
    if (b != NULL) {
        b_snap = *b;
        b = &b_snap;
    }

    /* 1 */
    st = mll_tensor_check(grad_a);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_b);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(a);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(b);
    if (st != MLL_OK) return st;
    /* 2 */
    if (grad_b->dtype != grad_a->dtype || grad_out->dtype != grad_a->dtype ||
        a->dtype != grad_a->dtype || b->dtype != grad_a->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!bb_supported(grad_a->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    st = bb_check_shape(grad_a, grad_b, grad_out, a, b);
    if (st != MLL_OK) return st;
    na = bb_checked_numel(a);
    nb = bb_checked_numel(b);
    ny = bb_checked_numel(grad_out);
    if (na < 0 || nb < 0 || ny < 0) return MLL_E_SHAPE;
    /* 5 */
    if (na > 0 && grad_a->data == NULL) return MLL_E_ARG;
    if (nb > 0 && grad_b->data == NULL) return MLL_E_ARG;
    if (ny > 0 && (grad_out->data == NULL || a->data == NULL || b->data == NULL)) {
        return MLL_E_ARG;
    }
    /* 6 */
    if (na > 0) {
        st = mll_tensor_byte_range(grad_a, &ga_lo, &ga_hi);
        if (st != MLL_OK) return st;
    }
    if (nb > 0) {
        st = mll_tensor_byte_range(grad_b, &gb_lo, &gb_hi);
        if (st != MLL_OK) return st;
    }
    if (ny > 0) {
        st = mll_tensor_byte_range(grad_out, &go_lo, &go_hi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(a, &a_lo, &a_hi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(b, &b_lo, &b_hi);
        if (st != MLL_OK) return st;
    } else {
        /* ny == 0: input không bị đọc, nhưng khoảng byte của input có data
         * vẫn phải được tính để alias với output sẽ zero-fill bị phát hiện.
         * Data NULL giữ khoảng rỗng [0,0). */
        if (grad_out->data != NULL) {
            st = mll_tensor_byte_range(grad_out, &go_lo, &go_hi);
            if (st != MLL_OK) return st;
        }
        if (a->data != NULL) {
            st = mll_tensor_byte_range(a, &a_lo, &a_hi);
            if (st != MLL_OK) return st;
        }
        if (b->data != NULL) {
            st = mll_tensor_byte_range(b, &b_lo, &b_hi);
            if (st != MLL_OK) return st;
        }
    }
    /* 7 */
    if ((na > 0 && nb > 0 && mll_ranges_overlap(ga_lo, ga_hi, gb_lo, gb_hi)) ||
        ((na > 0 &&
          (mll_ranges_overlap(ga_lo, ga_hi, go_lo, go_hi) ||
           mll_ranges_overlap(ga_lo, ga_hi, a_lo, a_hi) ||
           mll_ranges_overlap(ga_lo, ga_hi, b_lo, b_hi))) ||
         (nb > 0 &&
          (mll_ranges_overlap(gb_lo, gb_hi, go_lo, go_hi) ||
           mll_ranges_overlap(gb_lo, gb_hi, a_lo, a_hi) ||
           mll_ranges_overlap(gb_lo, gb_hi, b_lo, b_hi))))) {
        return MLL_E_ALIAS;
    }
    /* 8 */
    if (na > 0) {
        st = bb_check_dst_layout(grad_a);
        if (st != MLL_OK) return st;
    }
    if (nb > 0) {
        st = bb_check_dst_layout(grad_b);
        if (st != MLL_OK) return st;
    }
    if (na > 0 && bb_misaligned(grad_a)) return MLL_E_LAYOUT;
    if (nb > 0 && bb_misaligned(grad_b)) return MLL_E_LAYOUT;
    if (ny > 0 && (bb_misaligned(grad_out) || bb_misaligned(a) || bb_misaligned(b))) {
        return MLL_E_LAYOUT;
    }
    seg_a = bb_segment(na, bb_elem(grad_a->dtype, na, ny));
    seg_b = bb_segment(nb, bb_elem(grad_a->dtype, nb, ny));
    need = ((na > 0 && seg_a == 0) || (nb > 0 && seg_b == 0)) ? 0u : seg_a + seg_b;
    if ((na > 0 || nb > 0)) {
        uintptr_t ws_lo = (uintptr_t)ws;
        uintptr_t ws_hi;
        if (need == 0u || ws == NULL || ws_bytes < need ||
            ws_lo % (uintptr_t)MLL_WS_ALIGN != 0u || need > UINTPTR_MAX - ws_lo) {
            return MLL_E_WORKSPACE;
        }
        ws_hi = ws_lo + need;
        if (mll_ranges_overlap(ws_lo, ws_hi, ga_lo, ga_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, gb_lo, gb_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, go_lo, go_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, a_lo, a_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, b_lo, b_hi)) {
            return MLL_E_ALIAS;
        }
    }

    /* 9, đường nhanh f32 (khối "Đường nhanh f32"): không xong thì xuống đường tổng quát. */
    if (grad_a->dtype == MLL_F32 && ny > 0 &&
        bb_try_flat_f32(op, grad_a, grad_b, grad_out, a, b)) {
        return MLL_OK;
    }

    /* 9: zero accumulator, cộng dồn, ghi một lần. */
    {
        unsigned char *w = (unsigned char *)ws;
        if (grad_a->dtype == MLL_F64) {
            double *acc_a = (double *)w;
            double *acc_b = (double *)(w + seg_a);
            int64_t j;
            for (j = 0; j < na; ++j) acc_a[j] = 0.0;
            for (j = 0; j < nb; ++j) acc_b[j] = 0.0;
            if (ny > 0) {
                st = bb_plan(&it, grad_out, a, b);
                if (st != MLL_OK) return st;
                bb_run_f64(op, &it, (const double *)grad_out->data, (const double *)a->data,
                           (const double *)b->data, acc_a, acc_b);
            }
            /* Accumulator được lập chỉ mục theo thứ tự hàng của a/b gốc
             * (stride gốc), nên ghi thẳng theo stride của grad. */
            if (na > 0) {
                int64_t idx[MLL_MAX_DIMS];
                int64_t oo = 0, oa = 0;
                int32_t d;
                for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
                /* Vòng ghi theo odometer trên shape của grad_a. */
                {
                    int64_t shp[MLL_MAX_DIMS];
                    int64_t sgo[MLL_MAX_DIMS];
                    int64_t saa[MLL_MAX_DIMS];
                    int32_t nd = grad_a->ndim;
                    int32_t dd;
                    for (dd = 0; dd < MLL_MAX_DIMS; ++dd) {
                        shp[dd] = 1;
                        sgo[dd] = 0;
                        saa[dd] = 0;
                        idx[dd] = 0;
                    }
                    for (dd = 0; dd < nd; ++dd) {
                        shp[dd] = grad_a->shape[dd];
                        sgo[dd] = grad_a->stride[dd];
                        saa[dd] = bb_contig_stride(a, grad_a->ndim, dd);
                    }
                    if (nd == 0) {
                        ((double *)grad_a->data)[0] = acc_a[0];
                    } else {
                        for (;;) {
                            ((double *)grad_a->data)[oo] = acc_a[oa];
                            dd = nd - 1;
                            while (dd >= 0) {
                                if (idx[dd] + 1 < shp[dd]) {
                                    idx[dd] += 1;
                                    oo += sgo[dd];
                                    oa += saa[dd];
                                    break;
                                }
                                oo -= sgo[dd] * idx[dd];
                                oa -= saa[dd] * idx[dd];
                                idx[dd] = 0;
                                --dd;
                            }
                            if (dd < 0) break;
                        }
                    }
                }
            }
            if (nb > 0) {
                int64_t idx2[MLL_MAX_DIMS];
                int64_t oo = 0, oa = 0;
                int32_t nd = grad_b->ndim;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idx2[dd] = 0;
                if (nd == 0) {
                    ((double *)grad_b->data)[0] = acc_b[0];
                } else {
                    for (;;) {
                        ((double *)grad_b->data)[oo] = acc_b[oa];
                        dd = nd - 1;
                        while (dd >= 0) {
                            if (idx2[dd] + 1 < grad_b->shape[dd]) {
                                idx2[dd] += 1;
                                oo += grad_b->stride[dd];
                                oa += bb_contig_stride(b, grad_b->ndim, dd);
                                break;
                            }
                            oo -= grad_b->stride[dd] * idx2[dd];
                            oa -= bb_contig_stride(b, grad_b->ndim, dd) * idx2[dd];
                            idx2[dd] = 0;
                            --dd;
                        }
                        if (dd < 0) break;
                    }
                }
            }
            return MLL_OK;
        }
        {
            void *acc_a = (void *)w;
            void *acc_b = (void *)(w + seg_a);
            int wide_a = na < ny;
            int wide_b = nb < ny;
            int64_t j;
            for (j = 0; j < na; ++j) {
                if (wide_a) {
                    ((double *)acc_a)[j] = 0.0;
                } else {
                    ((float *)acc_a)[j] = 0.0f;
                }
            }
            for (j = 0; j < nb; ++j) {
                if (wide_b) {
                    ((double *)acc_b)[j] = 0.0;
                } else {
                    ((float *)acc_b)[j] = 0.0f;
                }
            }
            if (ny > 0) {
                st = bb_plan(&it, grad_out, a, b);
                if (st != MLL_OK) return st;
                bb_run_f32(grad_a->dtype, op, &it, grad_out->data, a->data, b->data, acc_a,
                           acc_b, wide_a, wide_b);
            }
            if (na > 0) {
                int64_t idx[MLL_MAX_DIMS];
                int64_t oo = 0, oa = 0;
                int32_t nd = grad_a->ndim;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idx[dd] = 0;
                if (nd == 0) {
                    bb_st(grad_a->dtype, grad_a->data, 0,
                          bb_acc_get(acc_a, wide_a, 0));
                } else {
                    for (;;) {
                        bb_st(grad_a->dtype, grad_a->data, oo,
                              bb_acc_get(acc_a, wide_a, oa));
                        dd = nd - 1;
                        while (dd >= 0) {
                            if (idx[dd] + 1 < grad_a->shape[dd]) {
                                idx[dd] += 1;
                                oo += grad_a->stride[dd];
                                oa += bb_contig_stride(a, grad_a->ndim, dd);
                                break;
                            }
                            oo -= grad_a->stride[dd] * idx[dd];
                            oa -= bb_contig_stride(a, grad_a->ndim, dd) * idx[dd];
                            idx[dd] = 0;
                            --dd;
                        }
                        if (dd < 0) break;
                    }
                }
            }
            if (nb > 0) {
                int64_t idx[MLL_MAX_DIMS];
                int64_t oo = 0, oa = 0;
                int32_t nd = grad_b->ndim;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idx[dd] = 0;
                if (nd == 0) {
                    bb_st(grad_b->dtype, grad_b->data, 0,
                          bb_acc_get(acc_b, wide_b, 0));
                } else {
                    for (;;) {
                        bb_st(grad_b->dtype, grad_b->data, oo,
                              bb_acc_get(acc_b, wide_b, oa));
                        dd = nd - 1;
                        while (dd >= 0) {
                            if (idx[dd] + 1 < grad_b->shape[dd]) {
                                idx[dd] += 1;
                                oo += grad_b->stride[dd];
                                oa += bb_contig_stride(b, grad_b->ndim, dd);
                                break;
                            }
                            oo -= grad_b->stride[dd] * idx[dd];
                            oa -= bb_contig_stride(b, grad_b->ndim, dd) * idx[dd];
                            idx[dd] = 0;
                            --dd;
                        }
                        if (dd < 0) break;
                    }
                }
            }
            return MLL_OK;
        }
    }
}

static size_t bb_workspace_common(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                  const mll_tensor *grad_out, const mll_tensor *a,
                                  const mll_tensor *b) {
    int64_t na, nb, ny;
    if (grad_a == NULL || grad_b == NULL || grad_out == NULL || a == NULL || b == NULL) {
        return 0;
    }
    {
        mll_tensor ga = *grad_a, gb = *grad_b, go = *grad_out, aa = *a, bb = *b;
        if (mll_tensor_check(&ga) != MLL_OK || mll_tensor_check(&gb) != MLL_OK ||
            mll_tensor_check(&go) != MLL_OK || mll_tensor_check(&aa) != MLL_OK ||
            mll_tensor_check(&bb) != MLL_OK) {
            return 0;
        }
        if (gb.dtype != ga.dtype || go.dtype != ga.dtype || aa.dtype != ga.dtype ||
            bb.dtype != ga.dtype || !bb_supported(ga.dtype)) {
            return 0;
        }
        if (bb_check_shape(&ga, &gb, &go, &aa, &bb) != MLL_OK) return 0;
        /* Layout ghi như kernel (khi numel tương ứng > 0) để mô tả bị từ
         * chối trả 0 đúng khuôn các kernel vừa đóng. */
        na = bb_checked_numel(&aa);
        nb = bb_checked_numel(&bb);
        ny = bb_checked_numel(&go);
        if (na < 0 || nb < 0 || ny < 0) return 0;
        if (na > 0 && bb_check_dst_layout(&ga) != MLL_OK) return 0;
        if (nb > 0 && bb_check_dst_layout(&gb) != MLL_OK) return 0;
        return bb_ws_need(ga.dtype, na, nb, ny);
    }
}

MLL_API size_t mll_add_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                          const mll_tensor *grad_out, const mll_tensor *a,
                                          const mll_tensor *b) {
    return bb_workspace_common(grad_a, grad_b, grad_out, a, b);
}
MLL_API size_t mll_sub_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                          const mll_tensor *grad_out, const mll_tensor *a,
                                          const mll_tensor *b) {
    return bb_workspace_common(grad_a, grad_b, grad_out, a, b);
}
MLL_API size_t mll_mul_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                          const mll_tensor *grad_out, const mll_tensor *a,
                                          const mll_tensor *b) {
    return bb_workspace_common(grad_a, grad_b, grad_out, a, b);
}
MLL_API size_t mll_div_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                          const mll_tensor *grad_out, const mll_tensor *a,
                                          const mll_tensor *b) {
    return bb_workspace_common(grad_a, grad_b, grad_out, a, b);
}

MLL_API mll_status mll_add_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                    const mll_tensor *grad_out, const mll_tensor *a,
                                    const mll_tensor *b, void *ws, size_t ws_bytes) {
    return bb_exec(BB_ADD, grad_a, grad_b, grad_out, a, b, ws, ws_bytes);
}
MLL_API mll_status mll_sub_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                    const mll_tensor *grad_out, const mll_tensor *a,
                                    const mll_tensor *b, void *ws, size_t ws_bytes) {
    return bb_exec(BB_SUB, grad_a, grad_b, grad_out, a, b, ws, ws_bytes);
}
MLL_API mll_status mll_mul_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                    const mll_tensor *grad_out, const mll_tensor *a,
                                    const mll_tensor *b, void *ws, size_t ws_bytes) {
    return bb_exec(BB_MUL, grad_a, grad_b, grad_out, a, b, ws, ws_bytes);
}
MLL_API mll_status mll_div_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                    const mll_tensor *grad_out, const mll_tensor *a,
                                    const mll_tensor *b, void *ws, size_t ws_bytes) {
    return bb_exec(BB_DIV, grad_a, grad_b, grad_out, a, b, ws, ws_bytes);
}

MLL_API size_t mll_maximum_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                              const mll_tensor *grad_out, const mll_tensor *a,
                                              const mll_tensor *b) {
    return bb_workspace_common(grad_a, grad_b, grad_out, a, b);
}
MLL_API mll_status mll_maximum_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                        const mll_tensor *grad_out, const mll_tensor *a,
                                        const mll_tensor *b, void *ws, size_t ws_bytes) {
    return bb_exec(BB_MAX, grad_a, grad_b, grad_out, a, b, ws, ws_bytes);
}

MLL_API size_t mll_minimum_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                              const mll_tensor *grad_out, const mll_tensor *a,
                                              const mll_tensor *b) {
    return bb_workspace_common(grad_a, grad_b, grad_out, a, b);
}
MLL_API mll_status mll_minimum_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                        const mll_tensor *grad_out, const mll_tensor *a,
                                        const mll_tensor *b, void *ws, size_t ws_bytes) {
    return bb_exec(BB_MIN, grad_a, grad_b, grad_out, a, b, ws, ws_bytes);
}

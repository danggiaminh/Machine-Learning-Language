/*
 * softmax_bwd.c: mll_softmax_backward. Phạm vi, công thức, thứ tự kiểm và mã
 * lỗi: softmax_bwd.h. Khuôn hàng/layout/planner chép từ ref/softmax.c.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 * Chỉ gọi libm: exp/expf.
 */
#include "softmax_bwd.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "softmax_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "softmax_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "softmax_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "softmax_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "softmax_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

typedef struct sb_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t sg[MLL_MAX_DIMS];
    int64_t n;
    int64_t son;
    int64_t sxn;
    int64_t sgn;
} sb_iter;

static float sb_ld(int32_t dtype, const void *p, int64_t i) {
    if (dtype == MLL_F32) return ((const float *)p)[i];
    if (dtype == MLL_BF16) return mll_bf16_to_f32(((const uint16_t *)p)[i]);
    return mll_f16_to_f32(((const uint16_t *)p)[i]);
}

static void sb_st(int32_t dtype, void *p, int64_t i, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[i] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[i] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[i] = mll_f32_to_f16(v);
    }
}

/*
 * Một hàng f64: tính lại softmax như forward rồi dot và grad_x.
 * e_j = exp(x_j - m) tính đúng một lần, lưu tạm vào grad_x (o) của hàng
 * (bước 8 cấm grad_x giao x/grad_out và bước 9 cấm grad_x tự chồng, nên o
 * là bộ nhớ rời với x, mỗi vị trí đúng một phần tử) rồi tái dùng cho s,
 * y_j = e_j / s và dot. Thứ tự cộng s và dot giữ nguyên j tăng dần
 * như bản tính lại. Vòng cuối ghi đè e_j bằng grad_x_j.
 */
static void sb_row_f64(double *o, const double *go, const double *x, const sb_iter *it) {
    int64_t n = it->n;
    int64_t j;
    double m = x[0];
    double s = 0.0;
    double dot = 0.0;

    for (j = 1; j < n; ++j) {
        double v = x[j * it->sxn];
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) m = v;
    }
    for (j = 0; j < n; ++j) {
        double v = x[j * it->sxn];
        double e = exp(v - m);
        s = s + e;
        o[j * it->son] = e;
    }
    for (j = 0; j < n; ++j) {
        double e = o[j * it->son];
        double y = e / s;
        double q = go[j * it->sgn] * y;
        dot = dot + q;
    }
    for (j = 0; j < n; ++j) {
        double e = o[j * it->son];
        double y = e / s;
        double inner = go[j * it->sgn] - dot;
        double dx = y * inner;
        o[j * it->son] = dx;
    }
}

/*
 * Một hàng f32-kind. f32: e_j lưu vào grad_x (float) đúng như f64 ở trên.
 * bf16/f16 giữ đường tính lại expf của bản cũ: buffer grad_x chỉ 2 byte/
 * phần tử, lưu e_j (f32) vào đó làm tròn RNE sớm và đổi bit y_j/dot/dx;
 * tile ngăn xếp tĩnh theo chiều cuối lại giới hạn N tùy ý. Xem softmax_bwd.h.
 */
static void sb_row_f32(int32_t dtype, void *o, const void *go, const void *x, const sb_iter *it) {
    int64_t n = it->n;
    int64_t j;
    float m = sb_ld(dtype, x, 0);
    float s = 0.0f;
    float dot = 0.0f;

    for (j = 1; j < n; ++j) {
        float v = sb_ld(dtype, x, j * it->sxn);
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) m = v;
    }
    if (dtype == MLL_F32) {
        for (j = 0; j < n; ++j) {
            float v = sb_ld(dtype, x, j * it->sxn);
            float e = expf(v - m);
            s = s + e;
            ((float *)o)[j * it->son] = e;
        }
        for (j = 0; j < n; ++j) {
            float e = ((float *)o)[j * it->son];
            float y = e / s;
            float q = sb_ld(dtype, go, j * it->sgn) * y;
            dot = dot + q;
        }
        for (j = 0; j < n; ++j) {
            float e = ((float *)o)[j * it->son];
            float y = e / s;
            float inner = sb_ld(dtype, go, j * it->sgn) - dot;
            float dx = y * inner;
            sb_st(dtype, o, j * it->son, dx);
        }
    } else {
        for (j = 0; j < n; ++j) {
            float v = sb_ld(dtype, x, j * it->sxn);
            float e = expf(v - m);
            s = s + e;
        }
        for (j = 0; j < n; ++j) {
            float v = sb_ld(dtype, x, j * it->sxn);
            float e = expf(v - m);
            float y = e / s;
            float q = sb_ld(dtype, go, j * it->sgn) * y;
            dot = dot + q;
        }
        for (j = 0; j < n; ++j) {
            float v = sb_ld(dtype, x, j * it->sxn);
            float e = expf(v - m);
            float y = e / s;
            float inner = sb_ld(dtype, go, j * it->sgn) - dot;
            float dx = y * inner;
            sb_st(dtype, o, j * it->son, dx);
        }
    }
}

static void sb_row(int32_t dtype, void *od, const void *gd, const void *xd, int64_t oo,
                   int64_t og, int64_t ox, const sb_iter *it) {
    if (dtype == MLL_F64) {
        sb_row_f64((double *)od + oo, (const double *)gd + og, (const double *)xd + ox, it);
    } else if (dtype == MLL_F32) {
        sb_row_f32(dtype, (float *)od + oo, (const float *)gd + og, (const float *)xd + ox, it);
    } else {
        sb_row_f32(dtype, (uint16_t *)od + oo, (const uint16_t *)gd + og,
                   (const uint16_t *)xd + ox, it);
    }
}

static void sb_run(int32_t dtype, const sb_iter *it, void *od, const void *gd, const void *xd) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0, og = 0, ox = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (;;) {
        sb_row(dtype, od, gd, xd, oo, og, ox, it);
        d = it->nd - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                og += it->sg[d];
                ox += it->sx[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            og -= it->sg[d] * idx[d];
            ox -= it->sx[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
}

/* ---- Đường nhanh f32 ----
 * Dùng khi x, grad_out, grad_x liền khối theo hàng (hàng r bắt đầu ở r * N). Cùng
 * phép như nhánh f32 của sb_row_f32, khác hai chỗ không đổi bit: đọc ghi thẳng
 * float; y_j = e_j / s chia một lần rồi giữ trong grad_x (lưu rồi đọc float là
 * phép đồng nhất), dùng cho dot và cho dx. Thứ tự cộng s, dot giữ j tăng dần.
 * Không -ffast-math, không FMA nên chỉ mẫu bit của NaN có thể khác giữa hai bản
 * biên dịch; hàng nào ra NaN thì sb_row_f32 tính lại và ghi đè hàng đó. */

/* numel(t) nếu t liền khối theo hàng, -1 nếu không (kể cả khi có chiều 0). Chiều
 * kích thước 1 không xét stride vì chỉ số của nó luôn 0. */
static int64_t sb_flat_numel(const mll_tensor *t) {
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

/* Một hàng N >= 1. Trả 1 nếu không có NaN. restrict đúng vì bước 8 đã chặn grad_x
 * giao input. Khối 8 có số vòng hằng để -O2 được vector hóa phép theo phần tử. */
static int sb_flat_row_f32(float *restrict o, const float *restrict go,
                           const float *restrict x, int64_t n) {
    int64_t j;
    int32_t l;
    int32_t bad = 0;
    float m = x[0];
    float s = 0.0f;
    float dot = 0.0f;

    for (j = 1; j < n; ++j) {
        float v = x[j];
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) m = v;
    }
    for (j = 0; j < n; ++j) {
        float e = expf(x[j] - m);
        s = s + e;
        o[j] = e;
    }
    for (j = 0; n - j >= 8; j += 8) {
        for (l = 0; l < 8; ++l) o[j + l] = o[j + l] / s;
    }
    for (; j < n; ++j) o[j] = o[j] / s;
    for (j = 0; j < n; ++j) {
        float q = go[j] * o[j];
        dot = dot + q;
    }
    for (j = 0; n - j >= 8; j += 8) {
        for (l = 0; l < 8; ++l) {
            float inner = go[j + l] - dot;
            float dx = o[j + l] * inner;
            o[j + l] = dx;
            bad |= (int32_t)(dx != dx);
        }
    }
    for (; j < n; ++j) {
        float inner = go[j] - dot;
        float dx = o[j] * inner;
        o[j] = dx;
        bad |= (int32_t)(dx != dx);
    }
    return bad == 0;
}

/* Trả 1 khi đã ghi đủ grad_x. Chỉ gọi khi mọi kiểm đã qua, dtype f32, numel > 0 và
 * it đã lập kế hoạch (it->n >= 1); ba tensor cùng shape (bước 4). */
static int sb_try_flat_f32(const mll_tensor *grad_x, const mll_tensor *grad_out,
                           const mll_tensor *x, const sb_iter *it) {
    float *od = (float *)grad_x->data;
    const float *gd = (const float *)grad_out->data;
    const float *xd = (const float *)x->data;
    int64_t n = it->n;
    int64_t numel = sb_flat_numel(x);
    int64_t off;

    if (numel < 0 || sb_flat_numel(grad_x) != numel || sb_flat_numel(grad_out) != numel) {
        return 0;
    }
    for (off = 0; off < numel; off += n) {
        if (!sb_flat_row_f32(od + off, gd + off, xd + off, n)) {
            sb_row_f32(MLL_F32, od + off, gd + off, xd + off, it);
        }
    }
    return 1;
}

/* ---- Kiểm (chép khuôn softmax.c) ---- */

static int sb_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

static mll_status sb_check_shape(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                 const mll_tensor *x) {
    int32_t d;
    if (x->ndim < 1 || grad_x->ndim != x->ndim || grad_out->ndim != x->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < x->ndim; ++d) {
        if (grad_x->shape[d] != x->shape[d] || grad_out->shape[d] != x->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

static mll_status sb_check_dst_layout(const mll_tensor *t) {
    int64_t st[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) return MLL_E_INVARIANT;
    for (i = 0; i < MLL_MAX_DIMS; ++i) {
        st[i] = 0;
        sh[i] = 0;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] > 1) {
            if (t->stride[i] == 0) return MLL_E_LAYOUT;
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
        if (st[i] <= reach) return MLL_E_LAYOUT;
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) return MLL_E_INVARIANT;
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

static int sb_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static int sb_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) return 0;
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

static mll_status sb_plan(sb_iter *it, const mll_tensor *grad_x, const mll_tensor *grad_out,
                          const mll_tensor *x) {
    int32_t nd = x->ndim;
    int32_t n = 0;
    int32_t d, w, r;

    it->nd = 0;
    it->n = 0;
    it->son = 0;
    it->sxn = 0;
    it->sgn = 0;
    if (nd < 1 || nd > MLL_MAX_DIMS || grad_x->ndim != nd || grad_out->ndim != nd) {
        return MLL_E_INVARIANT;
    }
    if (!sb_supported(grad_x->dtype) || grad_out->dtype != grad_x->dtype ||
        x->dtype != grad_x->dtype) {
        return MLL_E_INVARIANT;
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
        it->sg[d] = 0;
    }
    it->n = x->shape[nd - 1];
    it->son = grad_x->stride[nd - 1];
    it->sxn = x->stride[nd - 1];
    it->sgn = grad_out->stride[nd - 1];
    for (d = 0; d < nd - 1; ++d) {
        if (x->shape[d] == 1) continue;
        it->shape[n] = x->shape[d];
        it->so[n] = grad_x->stride[d];
        it->sx[n] = x->stride[d];
        it->sg[n] = grad_out->stride[d];
        ++n;
    }
    if (n > 0) {
        w = 0;
        for (r = 1; r < n; ++r) {
            int64_t len = it->shape[r];
            if (sb_eq_mul(it->so[w], it->so[r], len) && sb_eq_mul(it->sx[w], it->sx[r], len) &&
                sb_eq_mul(it->sg[w], it->sg[r], len) && it->shape[w] <= INT64_MAX / len) {
                it->shape[w] *= len;
            } else {
                ++w;
                it->shape[w] = len;
            }
            it->so[w] = it->so[r];
            it->sx[w] = it->sx[r];
            it->sg[w] = it->sg[r];
        }
        n = w + 1;
    }
    it->nd = n;
    return MLL_OK;
}

static mll_status sb_exec(const mll_tensor *grad_x, const mll_tensor *grad_out,
                          const mll_tensor *x) {
    mll_status st;
    mll_tensor gx_snap, go_snap, x_snap;
    uintptr_t gxlo = 0, gxhi = 0, golo = 0, gohi = 0, xlo = 0, xhi = 0;
    sb_iter it;

    if (grad_x != NULL) { gx_snap = *grad_x; grad_x = &gx_snap; }
    if (grad_out != NULL) { go_snap = *grad_out; grad_out = &go_snap; }
    if (x != NULL) { x_snap = *x; x = &x_snap; }

    /* 1 */
    st = mll_tensor_check(grad_x);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    /* 2 */
    if (grad_out->dtype != grad_x->dtype || x->dtype != grad_x->dtype) return MLL_E_DTYPE;
    /* 3 */
    if (!sb_supported(grad_x->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    st = sb_check_shape(grad_x, grad_out, x);
    if (st != MLL_OK) return st;
    /* 5 */
    if (mll_tensor_is_empty(grad_x)) return MLL_OK;
    /* 6 */
    if (grad_x->data == NULL || grad_out->data == NULL || x->data == NULL) return MLL_E_ARG;
    /* 7 */
    st = mll_tensor_byte_range(grad_x, &gxlo, &gxhi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(grad_out, &golo, &gohi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) return st;
    /* 8 */
    if (mll_ranges_overlap(gxlo, gxhi, golo, gohi) || mll_ranges_overlap(gxlo, gxhi, xlo, xhi)) {
        return MLL_E_ALIAS;
    }
    /* 9 */
    st = sb_check_dst_layout(grad_x);
    if (st != MLL_OK) return st;
    /* 10 */
    if (sb_misaligned(grad_x) || sb_misaligned(grad_out) || sb_misaligned(x)) {
        return MLL_E_LAYOUT;
    }
    /* 11 */
    st = sb_plan(&it, grad_x, grad_out, x);
    if (st != MLL_OK) return st;
    if (it.n < 1) return MLL_E_INVARIANT;
    /* 12 */
    if (grad_x->dtype != MLL_F32 || !sb_try_flat_f32(grad_x, grad_out, x, &it)) {
        sb_run(grad_x->dtype, &it, grad_x->data, grad_out->data, x->data);
    }
    return MLL_OK;
}

MLL_API size_t mll_softmax_backward_workspace(const mll_tensor *grad_x,
                                              const mll_tensor *grad_out, const mll_tensor *x) {
    (void)grad_x;
    (void)grad_out;
    (void)x;
    return 0;
}

MLL_API mll_status mll_softmax_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                        const mll_tensor *x, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return sb_exec(grad_x, grad_out, x);
}

/*
 * rope_bwd.c: mll_rope_backward. Phạm vi, công thức, thứ tự kiểm, mã lỗi:
 * rope_bwd.h. Helper kiểm và duyệt chép từ ref/rope.c (forward) thành
 * static ở đây, mở rộng cho năm tensor (grad_x ghi, grad_out, x, cos,
 * sin) và duyệt theo hàng (chiều cuối xử lý theo cặp i, i + h).
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi
 * được . Không gọi BLAS hay libm: chỉ nhân, cộng, trừ.
 * Tham số bảng đặt tên tc, ts (không dùng cos, sin) để không che hàm
 * dựng sẵn của trình dịch.
 */
#include "rope_bwd.h"

#include <float.h>

#if defined(__FAST_MATH__)
#error "rope_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "rope_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "rope_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "rope_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "rope_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

/*
 * Kế hoạch duyệt. nd chiều ngoài (đã bỏ chiều 1 và gộp), đánh số theo
 * x.shape[:-1]; so, sg, sx, sc, ss là stride (phần tử) của grad_x,
 * grad_out, x, cos, sin ở chiều đó (0 khi cos/sin broadcast; sx chỉ để
 * phòng thủ/khớp khuôn, hàng không đọc x). Chiều cuối: h cặp; iso, isg,
 * isx, isc, iss là stride chiều cuối.
 */
typedef struct rb_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sg[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t sc[MLL_MAX_DIMS];
    int64_t ss[MLL_MAX_DIMS];
    int64_t h;
    int64_t iso;
    int64_t isg;
    int64_t isx;
    int64_t isc;
    int64_t iss;
} rb_iter;

/* ---- Công thức (rope_bwd.h); mỗi phép một câu lệnh, làm tròn một lần ---- */

static void rb_pair_f64(double g1, double g2, double c, double s, double *y1, double *y2) {
    double t1 = g1 * c;
    double t2 = g2 * s;
    double r1 = t1 + t2;
    double t3 = g2 * c;
    double t4 = g1 * s;
    double r2 = t3 - t4;
    *y1 = r1;
    *y2 = r2;
}

static void rb_pair_f32(float g1, float g2, float c, float s, float *y1, float *y2) {
    float t1 = g1 * c;
    float t2 = g2 * s;
    float r1 = t1 + t2;
    float t3 = g2 * c;
    float t4 = g1 * s;
    float r2 = t3 - t4;
    *y1 = r1;
    *y2 = r2;
}

/*
 * ---- Một hàng: h cặp, stride so (grad_x), sg (grad_out), sc (cos),
 * ss (sin) của chiều cuối. grad_x không giao grad_out, x, cos, sin nên
 * restrict trên grad_x là đúng; các đầu vào được tự chồng. Mỗi cặp đọc
 * đủ bốn giá trị rồi mới ghi hai phần tử grad_x.
 */

static void rb_row_f64(double *restrict o, const double *g, const double *c, const double *s,
                       int64_t h, int64_t so, int64_t sg, int64_t sc, int64_t ss) {
    int64_t i;
    for (i = 0; i < h; ++i) {
        double y1;
        double y2;
        rb_pair_f64(g[i * sg], g[(i + h) * sg], c[i * sc], s[i * ss], &y1, &y2);
        o[i * so] = y1;
        o[(i + h) * so] = y2;
    }
}

static void rb_row_f32(float *restrict o, const float *g, const float *c, const float *s,
                       int64_t h, int64_t so, int64_t sg, int64_t sc, int64_t ss) {
    int64_t i;
    for (i = 0; i < h; ++i) {
        float y1;
        float y2;
        rb_pair_f32(g[i * sg], g[(i + h) * sg], c[i * sc], s[i * ss], &y1, &y2);
        o[i * so] = y1;
        o[(i + h) * so] = y2;
    }
}

/* bf16: nâng f32 chính xác, tính f32, RNE một lần khi ghi. */
static void rb_row_bf16(uint16_t *restrict o, const uint16_t *g, const uint16_t *c,
                        const uint16_t *s, int64_t h, int64_t so, int64_t sg, int64_t sc,
                        int64_t ss) {
    int64_t i;
    for (i = 0; i < h; ++i) {
        float g1 = mll_bf16_to_f32(g[i * sg]);
        float g2 = mll_bf16_to_f32(g[(i + h) * sg]);
        float cf = mll_bf16_to_f32(c[i * sc]);
        float sf = mll_bf16_to_f32(s[i * ss]);
        float y1;
        float y2;
        rb_pair_f32(g1, g2, cf, sf, &y1, &y2);
        o[i * so] = mll_f32_to_bf16(y1);
        o[(i + h) * so] = mll_f32_to_bf16(y2);
    }
}

/* f16: như bf16. */
static void rb_row_f16(uint16_t *restrict o, const uint16_t *g, const uint16_t *c,
                       const uint16_t *s, int64_t h, int64_t so, int64_t sg, int64_t sc,
                       int64_t ss) {
    int64_t i;
    for (i = 0; i < h; ++i) {
        float g1 = mll_f16_to_f32(g[i * sg]);
        float g2 = mll_f16_to_f32(g[(i + h) * sg]);
        float cf = mll_f16_to_f32(c[i * sc]);
        float sf = mll_f16_to_f32(s[i * ss]);
        float y1;
        float y2;
        rb_pair_f32(g1, g2, cf, sf, &y1, &y2);
        o[i * so] = mll_f32_to_f16(y1);
        o[(i + h) * so] = mll_f32_to_f16(y2);
    }
}

/* Một hàng bắt đầu ở offset (phần tử) oo, og, oc, os; chọn hàm theo dtype. */
static void rb_row(int32_t dtype, const rb_iter *it, void *od, const void *gd,
                   const void *cd, const void *sd, int64_t oo, int64_t og, int64_t oc,
                   int64_t os) {
    switch (dtype) {
    case MLL_F64:
        rb_row_f64((double *)od + oo, (const double *)gd + og, (const double *)cd + oc,
                   (const double *)sd + os, it->h, it->iso, it->isg, it->isc, it->iss);
        break;
    case MLL_F32:
        rb_row_f32((float *)od + oo, (const float *)gd + og, (const float *)cd + oc,
                   (const float *)sd + os, it->h, it->iso, it->isg, it->isc, it->iss);
        break;
    case MLL_BF16:
        rb_row_bf16((uint16_t *)od + oo, (const uint16_t *)gd + og, (const uint16_t *)cd + oc,
                    (const uint16_t *)sd + os, it->h, it->iso, it->isg, it->isc, it->iss);
        break;
    case MLL_F16:
        rb_row_f16((uint16_t *)od + oo, (const uint16_t *)gd + og, (const uint16_t *)cd + oc,
                   (const uint16_t *)sd + os, it->h, it->iso, it->isg, it->isc, it->iss);
        break;
    default:
        break; /* bước 3, 11 đã chặn */
    }
}

/*
 * Duyệt các hàng theo thứ tự hàng; nd = 0 là đúng một hàng. Offset luôn
 * nằm trong khoảng đã kiểm ở bước 7.
 */
static void rb_run(int32_t dtype, const rb_iter *it, void *od, const void *gd,
                   const void *cd, const void *sd) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t og = 0;
    int64_t ox = 0;
    int64_t oc = 0;
    int64_t os = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (;;) {
        rb_row(dtype, it, od, gd, cd, sd, oo, og, oc, os);
        (void)ox;
        d = it->nd - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                og += it->sg[d];
                ox += it->sx[d];
                oc += it->sc[d];
                os += it->ss[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            og -= it->sg[d] * idx[d];
            ox -= it->sx[d] * idx[d];
            oc -= it->sc[d] * idx[d];
            os -= it->ss[d] * idx[d];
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
static int rb_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1
                                                                                          : 0;
}

/* Kích thước chiều d (đánh số theo nd chiều của x) của t, căn phải; chiều thiếu bên trái là 1. */
static int64_t rb_dim(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    return (k < 0) ? 1 : t->shape[k];
}

/* Stride hiệu dụng của t ở chiều d của x: 0 khi chiều đó thiếu hoặc có kích thước 1. */
static int64_t rb_stride(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    if (k < 0 || t->shape[k] == 1) {
        return 0;
    }
    return t->stride[k];
}

/*
 * cos hoặc sin broadcast được vào x.shape[:-1] + [h] : 1 <= ndim <= x.ndim, chiều cuối
 * bằng h, chiều khác bằng chiều của x hoặc bằng 1.
 */
static int rb_table_ok(const mll_tensor *t, const mll_tensor *x, int64_t h) {
    int32_t nd = x->ndim;
    int32_t d;

    if (t->ndim < 1 || t->ndim > nd) {
        return 0;
    }
    if (t->shape[t->ndim - 1] != h) {
        return 0;
    }
    for (d = 0; d < nd - 1; ++d) {
        int64_t n = rb_dim(t, nd, d);
        if (n != 1 && n != x->shape[d]) {
            return 0;
        }
    }
    return 1;
}

/* Bước 4: x.ndim >= 1, D chẵn >= 2; grad_x/grad_out.shape == x.shape; cos, sin broadcast được. */
static mll_status rb_check_shape(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                 const mll_tensor *x, const mll_tensor *tc,
                                 const mll_tensor *ts) {
    int64_t dlast;
    int64_t h;
    int32_t d;

    if (x->ndim < 1) {
        return MLL_E_SHAPE;
    }
    dlast = x->shape[x->ndim - 1];
    if (dlast < 2 || (dlast % 2) != 0) {
        return MLL_E_SHAPE;
    }
    h = dlast / 2;
    if (grad_x->ndim != x->ndim || grad_out->ndim != x->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < x->ndim; ++d) {
        if (grad_x->shape[d] != x->shape[d] || grad_out->shape[d] != x->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    if (!rb_table_ok(tc, x, h) || !rb_table_ok(ts, x, h)) {
        return MLL_E_SHAPE;
    }
    return MLL_OK;
}

/* Bước 9: chép rope_check_dst_layout của forward (stride 0, điều kiện lồng nhau). */
static mll_status rb_check_dst_layout(const mll_tensor *t) {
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
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Bước 10: data căn theo kích thước phần tử. */
static int rb_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi v == u * n (n >= 1); so bằng phép chia nên không tràn số. */
static int rb_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/*
 * Bước 11. Chiều cuối của x là chiều cặp (h, iso, isg, isx, isc, iss). Các chiều ngoài
 * x.shape[:-1]: bỏ chiều kích thước 1; gộp chiều u (ngoài) với v (trong) khi
 * stride[u] == stride[v] * shape[v] với cả grad_x, grad_out, x, cos và sin. Kiểm lại bất
 * biến của bước 1-5 (phòng thủ): sai thì MLL_E_INVARIANT, chưa ghi gì.
 */
static mll_status rb_plan(rb_iter *it, const mll_tensor *grad_x, const mll_tensor *grad_out,
                          const mll_tensor *x, const mll_tensor *tc, const mll_tensor *ts) {
    int32_t nd = x->ndim;
    int32_t last;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;
    int64_t dlast;

    it->nd = 0;
    it->h = 0;
    it->iso = 0;
    it->isg = 0;
    it->isx = 0;
    it->isc = 0;
    it->iss = 0;
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sg[d] = 0;
        it->sx[d] = 0;
        it->sc[d] = 0;
        it->ss[d] = 0;
    }
    if (nd < 1 || nd > MLL_MAX_DIMS || grad_x->ndim != nd || grad_out->ndim != nd ||
        tc->ndim < 1 || tc->ndim > nd || ts->ndim < 1 || ts->ndim > nd) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1, 4 */
    }
    if (!rb_supported(x->dtype) || grad_x->dtype != x->dtype ||
        grad_out->dtype != x->dtype || tc->dtype != x->dtype || ts->dtype != x->dtype) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 2, 3 */
    }
    last = nd - 1;
    dlast = x->shape[last];
    if (dlast < 2 || (dlast % 2) != 0 || grad_x->shape[last] != dlast ||
        grad_out->shape[last] != dlast || tc->shape[tc->ndim - 1] != dlast / 2 ||
        ts->shape[ts->ndim - 1] != dlast / 2) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 4 */
    }
    it->h = dlast / 2;
    it->iso = grad_x->stride[last];
    it->isg = grad_out->stride[last];
    it->isx = x->stride[last];
    it->isc = rb_stride(tc, nd, last);
    it->iss = rb_stride(ts, nd, last);

    for (d = 0; d < last; ++d) {
        int64_t cn = rb_dim(tc, nd, d);
        int64_t sn = rb_dim(ts, nd, d);
        if (grad_x->shape[d] != x->shape[d] || grad_out->shape[d] != x->shape[d] ||
            (cn != 1 && cn != x->shape[d]) || (sn != 1 && sn != x->shape[d])) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 4 */
        }
        if (x->shape[d] == 1) {
            continue;
        }
        if (x->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 5 */
        }
        it->shape[n] = x->shape[d];
        it->so[n] = grad_x->stride[d];
        it->sg[n] = grad_out->stride[d];
        it->sx[n] = x->stride[d];
        it->sc[n] = rb_stride(tc, nd, d);
        it->ss[n] = rb_stride(ts, nd, d);
        ++n;
    }
    if (n == 0) {
        it->nd = 0; /* x.shape[:-1] có numel 1: đúng một hàng */
        return MLL_OK;
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        if (rb_eq_mul(it->so[w], it->so[r], len) && rb_eq_mul(it->sg[w], it->sg[r], len) &&
            rb_eq_mul(it->sx[w], it->sx[r], len) && rb_eq_mul(it->sc[w], it->sc[r], len) &&
            rb_eq_mul(it->ss[w], it->ss[r], len) && it->shape[w] <= INT64_MAX / len) {
            it->shape[w] *= len;
        } else {
            ++w;
            it->shape[w] = len;
        }
        it->so[w] = it->so[r];
        it->sg[w] = it->sg[r];
        it->sx[w] = it->sx[r];
        it->sc[w] = it->sc[r];
        it->ss[w] = it->ss[r];
    }
    for (d = w + 1; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sg[d] = 0;
        it->sx[d] = 0;
        it->sc[d] = 0;
        it->ss[d] = 0;
    }
    it->nd = w + 1;
    return MLL_OK;
}

/* Thân của mll_rope_backward. Thứ tự kiểm đúng như rope_bwd.h. */
static mll_status rb_exec(const mll_tensor *grad_x, const mll_tensor *grad_out,
                          const mll_tensor *x, const mll_tensor *tc, const mll_tensor *ts) {
    mll_status st;
    mll_tensor gx_snap, go_snap, x_snap, vy_c_snap, vy_s_snap;
    uintptr_t gxlo = 0u;
    uintptr_t gxhi = 0u;
    uintptr_t golo = 0u;
    uintptr_t gohi = 0u;
    uintptr_t xlo = 0u;
    uintptr_t xhi = 0u;
    uintptr_t clo = 0u;
    uintptr_t chi = 0u;
    uintptr_t slo = 0u;
    uintptr_t shi = 0u;
    rb_iter it;

    if (grad_x != NULL) {
        gx_snap = *grad_x;
        grad_x = &gx_snap;
    }
    if (grad_out != NULL) {
        go_snap = *grad_out;
        grad_out = &go_snap;
    }
    if (x != NULL) {
        x_snap = *x;
        x = &x_snap;
    }
    if (tc != NULL) {
        vy_c_snap = *tc;
        tc = &vy_c_snap;
    }
    if (ts != NULL) {
        vy_s_snap = *ts;
        ts = &vy_s_snap;
    }

    /* 1: theo thứ tự tham số. */
    st = mll_tensor_check(grad_x);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(grad_out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(x);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(tc);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(ts);
    if (st != MLL_OK) {
        return st;
    }
    /* 2 */
    if (grad_x->dtype != x->dtype || grad_out->dtype != x->dtype ||
        tc->dtype != x->dtype || ts->dtype != x->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!rb_supported(x->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4 */
    st = rb_check_shape(grad_x, grad_out, x, tc, ts);
    if (st != MLL_OK) {
        return st;
    }
    /* 5: grad_x rỗng thì không đọc, không ghi gì. */
    if (mll_tensor_is_empty(grad_x)) {
        return MLL_OK;
    }
    /*
     * 6: sau bước 4, grad_x không rỗng kéo theo x/grad_out không rỗng; mọi chiều của cos, sin
     * bằng chiều (khác 0) của x hoặc bằng 1, nên cos, sin cũng không rỗng.
     */
    if (grad_x->data == NULL || grad_out->data == NULL || x->data == NULL ||
        tc->data == NULL || ts->data == NULL) {
        return MLL_E_ARG;
    }
    /* 7 */
    st = mll_tensor_byte_range(grad_x, &gxlo, &gxhi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(grad_out, &golo, &gohi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(tc, &clo, &chi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(ts, &slo, &shi);
    if (st != MLL_OK) {
        return st;
    }
    /* 8: kể cả trùng nhau; các đầu vào được giao nhau. */
    if (mll_ranges_overlap(gxlo, gxhi, golo, gohi) ||
        mll_ranges_overlap(gxlo, gxhi, xlo, xhi) ||
        mll_ranges_overlap(gxlo, gxhi, clo, chi) ||
        mll_ranges_overlap(gxlo, gxhi, slo, shi)) {
        return MLL_E_ALIAS;
    }
    /* 9 */
    st = rb_check_dst_layout(grad_x);
    if (st != MLL_OK) {
        return st;
    }
    /* 10 */
    if (rb_misaligned(grad_x) || rb_misaligned(grad_out) || rb_misaligned(x) ||
        rb_misaligned(tc) || rb_misaligned(ts)) {
        return MLL_E_LAYOUT;
    }
    /* 11 */
    st = rb_plan(&it, grad_x, grad_out, x, tc, ts);
    if (st != MLL_OK) {
        return st;
    }
    /* 12: từ đây chỉ ghi, không còn đường trả lỗi. */
    rb_run(x->dtype, &it, grad_x->data, grad_out->data, tc->data, ts->data);
    return MLL_OK;
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_rope_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                          const mll_tensor *x, const mll_tensor *tc,
                                          const mll_tensor *ts) {
    (void)grad_x;
    (void)grad_out;
    (void)x;
    (void)tc;
    (void)ts;
    return 0;
}

MLL_API mll_status mll_rope_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                    const mll_tensor *x, const mll_tensor *tc,
                                    const mll_tensor *ts, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return rb_exec(grad_x, grad_out, x, tc, ts);
}

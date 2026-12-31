/*
 * masked_fill_bwd.c: mll_masked_fill_backward. Phạm vi, công thức, thứ tự
 * kiểm và mã lỗi: masked_fill_bwd.h. Khuôn kiểm/layout chép từ
 * ref/masked_fill.c (forward) và backward/silu_bwd.c.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi
 * được . Không gọi BLAS hay hàm libm nào.
 */
#include "masked_fill_bwd.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "masked_fill_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "masked_fill_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "masked_fill_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "masked_fill_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "masked_fill_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

typedef struct mb_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t sg[MLL_MAX_DIMS];
    int64_t sm[MLL_MAX_DIMS];
} mb_iter;

static void mb_run_f64(const mb_iter *it, void *od, const void *gd, const uint8_t *md) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0, og = 0, om = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (;;) {
        /* Chép bit nguyên như forward (không qua float): giữ sNaN. */
        uint64_t bits = (md[om] != 0) ? 0u : ((const uint64_t *)gd)[og];
        ((uint64_t *)od)[oo] = bits;
        d = it->nd - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                og += it->sg[d];
                om += it->sm[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            og -= it->sg[d] * idx[d];
            om -= it->sm[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    (void)idx;
}

static void mb_run_f32(int32_t dtype, const mb_iter *it, void *od, const void *gd,
                       const uint8_t *md) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0, og = 0, om = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (;;) {
        /* Chép bit nguyên theo kích thước phần tử (không qua f32-kind
         * đổi dtype): sNaN giữ nguyên như forward. */
        if (dtype == MLL_F32) {
            uint32_t bits = (md[om] != 0) ? 0u : ((const uint32_t *)gd)[og];
            ((uint32_t *)od)[oo] = bits;
        } else if (dtype == MLL_BF16) {
            uint16_t bits = (md[om] != 0) ? (uint16_t)0u : ((const uint16_t *)gd)[og];
            ((uint16_t *)od)[oo] = bits;
        } else { /* MLL_F16 */
            uint16_t bits = (md[om] != 0) ? (uint16_t)0u : ((const uint16_t *)gd)[og];
            ((uint16_t *)od)[oo] = bits;
        }
        d = it->nd - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                og += it->sg[d];
                om += it->sm[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            og -= it->sg[d] * idx[d];
            om -= it->sm[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    (void)idx;
}

/* ---- Kiểm (chép khuôn masked_fill forward) ---- */

static int mb_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

static int64_t mb_checked_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t i;
    if (mll_tensor_is_empty(t)) return 0;
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] == 0) return 0;
        if (n > INT64_MAX / t->shape[i]) return -1;
        n *= t->shape[i];
    }
    return n;
}

static int mb_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static mll_status mb_check_dst_layout(const mll_tensor *t) {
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

static mll_status mb_check_shape(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                 const mll_tensor *x, const mll_tensor *mask) {
    int32_t d;
    int32_t off;

    if (grad_x->ndim != x->ndim || grad_out->ndim != x->ndim) return MLL_E_SHAPE;
    for (d = 0; d < x->ndim; ++d) {
        if (grad_x->shape[d] != x->shape[d] || grad_out->shape[d] != x->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    if (mask->ndim > x->ndim) return MLL_E_SHAPE;
    off = x->ndim - mask->ndim;
    for (d = 0; d < mask->ndim; ++d) {
        if (mask->shape[d] != 1 && mask->shape[d] != x->shape[d + off]) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

static int64_t mb_mask_stride(const mll_tensor *x, const mll_tensor *mask, int32_t d) {
    int32_t off = x->ndim - mask->ndim;
    int32_t md = d - off;
    if (md < 0) return 0;
    if (mask->shape[md] == 1) return 0;
    return mask->stride[md];
}

static mll_status mb_plan(mb_iter *it, const mll_tensor *grad_x, const mll_tensor *grad_out,
                          const mll_tensor *x, const mll_tensor *mask) {
    int32_t nd = x->ndim;
    int32_t n = 0;
    int32_t d, w, r;

    it->nd = 0;
    if (nd < 0 || nd > MLL_MAX_DIMS) return MLL_E_INVARIANT;
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
        it->sg[d] = 0;
        it->sm[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        if (x->shape[d] == 1) continue;
        if (x->shape[d] < 1) return MLL_E_INVARIANT;
        it->shape[n] = x->shape[d];
        it->so[n] = grad_x->stride[d];
        it->sx[n] = x->stride[d];
        it->sg[n] = grad_out->stride[d];
        it->sm[n] = mb_mask_stride(x, mask, d);
        ++n;
    }
    if (n == 0) {
        n = 1;
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        /* Gộp hai chiều liền kề chỉ khi cả bốn stride đều thỏa
         * stride_outer == stride_inner * shape_r (khuôn act/silu). */
        int merge = 1;
        int64_t cand[4];
        int64_t inn[4];
        int k;
        cand[0] = it->so[w];
        cand[1] = it->sx[w];
        cand[2] = it->sg[w];
        cand[3] = it->sm[w];
        inn[0] = it->so[r];
        inn[1] = it->sx[r];
        inn[2] = it->sg[r];
        inn[3] = it->sm[r];
        for (k = 0; k < 4; ++k) {
            if (inn[k] == 0) {
                if (cand[k] != 0) merge = 0;
            } else if (cand[k] % len != 0 || cand[k] / len != inn[k]) {
                merge = 0;
            }
        }
        if (merge && it->shape[w] <= INT64_MAX / len) {
            it->shape[w] *= len;
        } else {
            ++w;
            it->shape[w] = len;
        }
        it->so[w] = it->so[r];
        it->sx[w] = it->sx[r];
        it->sg[w] = it->sg[r];
        it->sm[w] = it->sm[r];
    }
    it->nd = w + 1;
    return MLL_OK;
}

static mll_status mb_exec(const mll_tensor *grad_x, const mll_tensor *grad_out,
                          const mll_tensor *x, const mll_tensor *mask) {
    mll_status st;
    mll_tensor gx_snap, go_snap, x_snap, m_snap;
    mb_iter it;
    uintptr_t gx_lo = 0, gx_hi = 0, go_lo = 0, go_hi = 0, x_lo = 0, x_hi = 0, m_lo = 0,
            m_hi = 0;
    int64_t nx;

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
    if (mask != NULL) {
        m_snap = *mask;
        mask = &m_snap;
    }

    /* 1 */
    st = mll_tensor_check(grad_x);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(mask);
    if (st != MLL_OK) return st;
    /* 2 */
    if (grad_out->dtype != grad_x->dtype || x->dtype != grad_x->dtype) {
        return MLL_E_DTYPE;
    }
    if (mask->dtype != MLL_BOOL) return MLL_E_DTYPE;
    /* 3 */
    if (!mb_supported(grad_x->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    st = mb_check_shape(grad_x, grad_out, x, mask);
    if (st != MLL_OK) return st;
    nx = mb_checked_numel(x);
    if (nx < 0 || mb_checked_numel(grad_x) < 0 || mb_checked_numel(grad_out) < 0 ||
        mb_checked_numel(mask) < 0) {
        return MLL_E_SHAPE;
    }
    /* 5 */
    if (nx == 0) return MLL_OK;
    /* 6 */
    if (grad_x->data == NULL || grad_out->data == NULL || x->data == NULL ||
        mask->data == NULL) {
        return MLL_E_ARG;
    }
    /* 7 */
    st = mll_tensor_byte_range(grad_x, &gx_lo, &gx_hi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(grad_out, &go_lo, &go_hi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(x, &x_lo, &x_hi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(mask, &m_lo, &m_hi);
    if (st != MLL_OK) return st;
    /* 8 */
    if (mll_ranges_overlap(gx_lo, gx_hi, go_lo, go_hi) ||
        mll_ranges_overlap(gx_lo, gx_hi, x_lo, x_hi) ||
        mll_ranges_overlap(gx_lo, gx_hi, m_lo, m_hi)) {
        return MLL_E_ALIAS;
    }
    /* 9 */
    st = mb_check_dst_layout(grad_x);
    if (st != MLL_OK) return st;
    /* 10 */
    if (mb_misaligned(grad_x) || mb_misaligned(grad_out) || mb_misaligned(x) ||
        mb_misaligned(mask)) {
        return MLL_E_LAYOUT;
    }
    /* 11 */
    st = mb_plan(&it, grad_x, grad_out, x, mask);
    if (st != MLL_OK) return st;

    /* 12: ghi. */
    if (x->dtype == MLL_F64) {
        mb_run_f64(&it, grad_x->data, grad_out->data, (const uint8_t *)mask->data);
    } else {
        mb_run_f32(x->dtype, &it, grad_x->data, grad_out->data,
                   (const uint8_t *)mask->data);
    }
    return MLL_OK;
}

MLL_API size_t mll_masked_fill_backward_workspace(const mll_tensor *grad_x,
                                                  const mll_tensor *grad_out,
                                                  const mll_tensor *x,
                                                  const mll_tensor *mask) {
    (void)grad_x;
    (void)grad_out;
    (void)x;
    (void)mask;
    return 0;
}

MLL_API mll_status mll_masked_fill_backward(const mll_tensor *grad_x,
                                            const mll_tensor *grad_out, const mll_tensor *x,
                                            const mll_tensor *mask, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return mb_exec(grad_x, grad_out, x, mask);
}

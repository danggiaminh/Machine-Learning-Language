/*
 * dense_attention_bwd.c: mll_dense_attention_backward. Phạm vi, công
 * thức, thứ tự kiểm và mã lỗi: dense_attention_bwd.h. Khuôn điểm/
 * softmax/batch chép từ ref/dense_attention.c (forward đã đóng); cộng
 * dồn grad_k/grad_v theo offset vật lý như view_bwd/binary_bwd. Với
 * bf16/f16, grad_q cũng cộng dồn trong accumulator f32 theo offset vật
 * lý của chính grad_q rồi hẹp về dtype lưu đúng một lần.
 * Chỉ gọi libm (expf, exp); không cấp phát động, không VLA, không biến
 * toàn cục hay static ghi được.
 */
#include "dense_attention_bwd.h"
#include "../ref/attention_sse.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "dense_attention_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "dense_attention_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "dense_attention_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "dense_attention_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "dense_attention_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

/*
 * Kế hoạch duyệt theo lát batch đã broadcast (như forward da_plan, mở
 * rộng thêm grad_q/grad_out và ba span accumulator; span_q chỉ khác 0
 * với bf16/f16).
 */
typedef struct dab_plan {
    int32_t dtype;
    int32_t batch_ndim;
    int64_t batch_shape[MLL_MAX_DIMS];
    int64_t sq_batch[MLL_MAX_DIMS];
    int64_t sk_batch[MLL_MAX_DIMS];
    int64_t sv_batch[MLL_MAX_DIMS];
    int64_t so_batch[MLL_MAX_DIMS];
    int64_t sgq_batch[MLL_MAX_DIMS];
    int64_t sgk_batch[MLL_MAX_DIMS];
    int64_t sgv_batch[MLL_MAX_DIMS];
    int64_t batch_numel;
    int64_t L;
    int64_t S;
    int64_t D;
    int64_t span_k;
    int64_t span_v;
    int64_t span_q;
    size_t elem;
    double scale;
} dab_plan;

static float dab_ld(int32_t dtype, const void *base, int64_t off) {
    if (dtype == MLL_F32) {
        return ((const float *)base)[off];
    }
    if (dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)base)[off]);
    }
    return mll_f16_to_f32(((const uint16_t *)base)[off]);
}

static void dab_st(int32_t dtype, void *base, int64_t off, float y) {
    if (dtype == MLL_F32) {
        ((float *)base)[off] = y;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)base)[off] = mll_f32_to_bf16(y);
    } else {
        ((uint16_t *)base)[off] = mll_f32_to_f16(y);
    }
}

static int64_t dab_span(const mll_tensor *t) {
    int64_t span = 1;
    if (mll_tensor_is_empty(t)) return 0;
    int32_t d;
    for (d = 0; d < t->ndim; ++d) {
        int64_t n1, s;
        if (t->shape[d] <= 1) continue;
        n1 = t->shape[d] - 1;
        s = t->stride[d];
        if (s == 0) continue;
        if (s > (INT64_MAX - span) / n1) return -1;
        span += n1 * s;
    }
    return span;
}

static size_t dab_segment(int64_t span, size_t elem) {
    size_t align = (size_t)MLL_WS_ALIGN;
    size_t bytes;
    if (span <= 0) return 0;
    if ((size_t)span > SIZE_MAX / elem) return 0;
    bytes = (size_t)span * elem;
    if (bytes > SIZE_MAX - (align - 1u)) return 0;
    return (bytes + (align - 1u)) & ~(align - 1u);
}

/* ---- Kiểm (chép khuôn forward) ---- */

static int64_t dab_dim_at(const int64_t *shape, int32_t ndim, int32_t target_ndim, int32_t dim) {
    int32_t shift = target_ndim - ndim;
    if (dim < shift) {
        return 1;
    }
    return shape[dim - shift];
}

static int64_t dab_batch_stride(const mll_tensor *t, int32_t target_ndim, int32_t dim,
                                int64_t target_dim_size) {
    int32_t shift = target_ndim - t->ndim;
    int32_t orig;
    if (dim < shift) {
        return 0;
    }
    orig = dim - shift;
    if (t->shape[orig] == 1 && target_dim_size != 1) {
        return 0;
    }
    return t->stride[orig];
}

static int dab_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

static mll_status dab_plan_shape(const mll_tensor *grad_q, const mll_tensor *grad_k,
                                 const mll_tensor *grad_v, const mll_tensor *grad_out,
                                 const mll_tensor *q, const mll_tensor *k, const mll_tensor *v,
                                 double scale, dab_plan *p) {
    mll_status st;
    int32_t d;
    int32_t out_batch_ndim;
    int64_t batch_numel;

    memset(p, 0, sizeof *p);
    st = mll_tensor_check(grad_q);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_k);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_v);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(q);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(k);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(v);
    if (st != MLL_OK) return st;

    /* 2: dtype so với grad_q */
    if (grad_k->dtype != grad_q->dtype || grad_v->dtype != grad_q->dtype ||
        grad_out->dtype != grad_q->dtype || q->dtype != grad_q->dtype ||
        k->dtype != grad_q->dtype || v->dtype != grad_q->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!dab_supported(grad_q->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4: scale */
    if (grad_q->dtype != MLL_F64) {
        double as = scale < 0.0 ? -scale : scale;
        if (as == as && as != (double)INFINITY && as > (double)FLT_MAX) {
            return MLL_E_ARG;
        }
    }

    /* 5: shape */
    if (q->ndim < 2 || k->ndim < 2 || v->ndim < 2 || grad_out->ndim < 2 ||
        grad_q->ndim < 2 || grad_k->ndim < 2 || grad_v->ndim < 2) {
        return MLL_E_SHAPE;
    }
    if (k->ndim != v->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < k->ndim; ++d) {
        if (k->shape[d] != v->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    if (grad_k->ndim != k->ndim || grad_v->ndim != v->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < k->ndim; ++d) {
        if (grad_k->shape[d] != k->shape[d] || grad_v->shape[d] != v->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    if (grad_q->ndim != q->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < q->ndim; ++d) {
        if (grad_q->shape[d] != q->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    {
        const int64_t L = q->shape[q->ndim - 2];
        const int64_t S = k->shape[k->ndim - 2];
        const int64_t Dq = q->shape[q->ndim - 1];
        const int64_t Dk = k->shape[k->ndim - 1];
        const int32_t qb = q->ndim - 2;
        const int32_t kb = k->ndim - 2;
        int64_t expected[MLL_MAX_DIMS];
        int32_t exp_ndim;
        int32_t bd;

        if (Dk != Dq) {
            return MLL_E_SHAPE;
        }
        out_batch_ndim = qb > kb ? qb : kb;
        batch_numel = 1;
        for (bd = 0; bd < out_batch_ndim; ++bd) {
            const int64_t dq = dab_dim_at(q->shape, q->ndim, out_batch_ndim + 2, bd);
            const int64_t dk = dab_dim_at(k->shape, k->ndim, out_batch_ndim + 2, bd);
            int64_t bsz;
            if (dq == dk) {
                bsz = dq;
            } else if (dq == 1) {
                bsz = dk;
            } else if (dk == 1) {
                bsz = dq;
            } else {
                return MLL_E_SHAPE;
            }
            p->batch_shape[bd] = bsz;
            if (bsz != 0 && batch_numel > INT64_MAX / bsz) {
                return MLL_E_SHAPE;
            }
            batch_numel *= bsz;
        }
        exp_ndim = out_batch_ndim + 2;
        if (exp_ndim > MLL_MAX_DIMS) {
            return MLL_E_SHAPE;
        }
        for (bd = 0; bd < out_batch_ndim; ++bd) expected[bd] = p->batch_shape[bd];
        expected[exp_ndim - 2] = L;
        expected[exp_ndim - 1] = Dq;
        if (grad_out->ndim != exp_ndim) {
            return MLL_E_SHAPE;
        }
        for (bd = 0; bd < exp_ndim; ++bd) {
            if (grad_out->shape[bd] != expected[bd]) {
                return MLL_E_SHAPE;
            }
        }
        for (bd = 0; bd < out_batch_ndim; ++bd) {
            p->sq_batch[bd] = dab_batch_stride(q, out_batch_ndim + 2, bd, p->batch_shape[bd]);
            p->sk_batch[bd] = dab_batch_stride(k, out_batch_ndim + 2, bd, p->batch_shape[bd]);
            p->sv_batch[bd] = dab_batch_stride(v, out_batch_ndim + 2, bd, p->batch_shape[bd]);
            p->so_batch[bd] = dab_batch_stride(grad_out, out_batch_ndim + 2, bd,
                                              p->batch_shape[bd]);
            p->sgq_batch[bd] = dab_batch_stride(grad_q, out_batch_ndim + 2, bd,
                                               p->batch_shape[bd]);
            p->sgk_batch[bd] = dab_batch_stride(grad_k, out_batch_ndim + 2, bd,
                                               p->batch_shape[bd]);
            p->sgv_batch[bd] = dab_batch_stride(grad_v, out_batch_ndim + 2, bd,
                                               p->batch_shape[bd]);
        }
        p->dtype = grad_q->dtype;
        p->batch_ndim = out_batch_ndim;
        p->batch_numel = batch_numel;
        p->L = L;
        p->S = S;
        p->D = Dq;
        p->elem = mll_dtype_size(grad_q->dtype);
        p->scale = scale;
        p->span_k = dab_span(k);
        p->span_v = dab_span(v);
        /* Accumulator f32 của grad_q chỉ có với bf16/f16, lập chỉ
         * mục theo offset vật lý của chính grad_q (bóng f32 của bộ đệm
         * grad_q, nên span là span lưu của grad_q chứ không phải của q).
         * f32/f64 cộng dồn thẳng trên bộ đệm grad_q (load/store chính
         * xác, không làm tròn thêm) nên span_q = 0 và need giữ nguyên. */
        if (grad_q->dtype == MLL_BF16 || grad_q->dtype == MLL_F16) {
            p->span_q = dab_span(grad_q);
        } else {
            p->span_q = 0;
        }
        /* Tràn span (-1) không chặn ở đây: bước ws trả MLL_E_UNSUPPORTED
         * đúng vị trí (sau byte-range, trước WORKSPACE). */
        return MLL_OK;
    }
}

static mll_status dab_check_out_layout(const mll_tensor *t) {
    int64_t st_[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT;
    }
    for (i = 0; i < MLL_MAX_DIMS; ++i) {
        st_[i] = 0;
        sh[i] = 0;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] > 1) {
            if (t->stride[i] == 0) {
                return MLL_E_LAYOUT;
            }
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
        if (st_[i] <= reach) {
            return MLL_E_LAYOUT;
        }
        if (st_[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st_[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

static int dab_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static size_t dab_ws_need_from_plan(int32_t dtype, int64_t span_k, int64_t span_v,
                                    int64_t span_q, int64_t S, int64_t D) {
    size_t elem = (dtype == MLL_F64) ? sizeof(double) : sizeof(float);
    size_t sk, sv, sq;
    size_t sc, sa;
    /* Tràn span (âm) là mô tả bị từ chối: trả thẳng 0. Không để
     * dab_segment nuốt span âm thành đoạn 0 rồi cộng các đoạn cache
     * S/D còn lại thành một need nhỏ khác 0. span_q (accumulator
     * grad_q) chỉ khác 0 với bf16/f16 nên f32/f64 giữ đúng need cũ. */
    if (span_k < 0 || span_v < 0 || span_q < 0) return 0;
    sk = dab_segment(span_k, elem);
    sv = dab_segment(span_v, elem);
    sq = dab_segment(span_q, elem);
    if ((span_k > 0 && sk == 0) || (span_v > 0 && sv == 0) || (span_q > 0 && sq == 0)) return 0;
    /* Đoạn cache theo hàng, ở kiểu tính kể cả với bf16/f16: S phần tử
     * cho s_j/e_j và D phần tử cho bộ cộng a_d của hàng out (API không
     * nhận out của forward). Mỗi phép nhân đều kiểm tràn trước như
     * dab_segment/pa_need: tràn thì đoạn về 0 và need về 0, bước ws dịch
     * thành UNSUPPORTED. */
    if (S > 0) {
        if ((size_t)S > SIZE_MAX / elem) return 0;
        sc = (size_t)S * elem;
        if (sc > SIZE_MAX - ((size_t)MLL_WS_ALIGN - 1u)) return 0;
        sc = (sc + ((size_t)MLL_WS_ALIGN - 1u)) & ~((size_t)MLL_WS_ALIGN - 1u);
    } else {
        sc = 0;
    }
    if (D > 0) {
        if ((size_t)D > SIZE_MAX / elem) return 0;
        sa = (size_t)D * elem;
        if (sa > SIZE_MAX - ((size_t)MLL_WS_ALIGN - 1u)) return 0;
        sa = (sa + ((size_t)MLL_WS_ALIGN - 1u)) & ~((size_t)MLL_WS_ALIGN - 1u);
    } else {
        sa = 0;
    }
    /* span <= 0 của một phía chỉ khi tensor đó rỗng thật (segment của nó
     * bằng 0); phía còn lại vẫn cần đoạn của nó. Tràn (âm) cũng về 0 ở
     * đây và được bước ws dịch thành UNSUPPORTED. Bố cục ws theo đúng
     * thứ tự cộng dưới đây: acc_k, acc_v, cache s_j/e_j, cache a_d, rồi
     * acc_q ở cuối (đặt cuối để offset của bốn đoạn cũ không đổi). */
    if (sk == 0 && sv == 0 && sc == 0 && sa == 0 && sq == 0) return 0;
    if (sk > SIZE_MAX - sv) return 0;
    if (sk + sv > SIZE_MAX - sc) return 0;
    if (sk + sv + sc > SIZE_MAX - sa) return 0;
    if (sk + sv + sc + sa > SIZE_MAX - sq) return 0;
    return sk + sv + sc + sa + sq;
}

MLL_API size_t mll_dense_attention_backward_workspace(const mll_tensor *grad_q,
                                                      const mll_tensor *grad_k,
                                                      const mll_tensor *grad_v,
                                                      const mll_tensor *grad_out,
                                                      const mll_tensor *q,
                                                      const mll_tensor *k,
                                                      const mll_tensor *v) {
    mll_tensor snaps[7];
    const mll_tensor *in[7] = {grad_q, grad_k, grad_v, grad_out, q, k, v};
    const mll_tensor *t[7];
    dab_plan p;
    int32_t i;
    for (i = 0; i < 7; ++i) {
        if (in[i] != NULL) {
            snaps[i] = *in[i];
            t[i] = &snaps[i];
        } else {
            t[i] = NULL;
        }
    }
    if (dab_plan_shape(t[0], t[1], t[2], t[3], t[4], t[5], t[6], 1.0, &p) != MLL_OK) {
        return 0;
    }
    if (dab_check_out_layout(t[0]) != MLL_OK || dab_check_out_layout(t[1]) != MLL_OK ||
        dab_check_out_layout(t[2]) != MLL_OK) {
        return 0;
    }
    if (mll_tensor_is_empty(q) && mll_tensor_is_empty(k) && mll_tensor_is_empty(v)) {
        /* Vẫn cần accumulator khi S>0 nhưng batch rỗng? numel q có thể 0
         * do L=0 trong khi k/v có phần tử: không lát nào chạm tới nên
         * grad_k/grad_v vẫn phải zero-fill toàn bộ -> cần ws. */
    }
    return dab_ws_need_from_plan(p.dtype, p.span_k, p.span_v, p.span_q, p.S, p.D);
}

/* ---- Một hàng backward f64 ---- */
static void dab_row_f64(const double *qa, const double *kb, const double *vb,
                        const double *gob, double *gqb, double *acc_k, double *acc_v,
                        double *cache_s, double *cache_a,
                        int64_t q_off, int64_t k_off, int64_t v_off,
                        int64_t Sseen, int64_t D,
                        int64_t sq0, int64_t sq1, int64_t sk0, int64_t sk1,
                        int64_t sv0, int64_t sv1, int64_t sg0, int64_t sg1,
                        int64_t sgq0, int64_t sgq1, double sc, int64_t i) {
    double m;
    double z = 0.0;
    int64_t j;
    int64_t d;

    if (Sseen == 0) {
        return;
    }
    /* Một lượt tính điểm theo hàng: cache_s[j] lưu s_j = sc * <q[i], k[j]>
     * (đúng phép tính của bản cũ), đồng thời lấy m theo đúng khuôn
     * forward (j = 0 qua t dồn từ phần tử đầu; NaN dừng vòng). Mọi bước
     * sau đọc s_j/e_j từ cache này thay vì tính lại dot và exp. zero-fill
     * trước để các ô sau điểm NaN (vòng max đã dừng) vẫn xác định: m là
     * NaN nên u = s - m vẫn NaN như bản cũ ở mọi j. */
    for (j = 0; j < Sseen; ++j) cache_s[j] = 0.0;
    {
        double t = qa[i * sq0] * kb[0 * sk1];
        for (d = 1; d < D; ++d) {
            double pp = qa[i * sq0 + d * sq1] * kb[d * sk1];
            t = t + pp;
        }
        m = sc * t;
        cache_s[0] = m;
    }
    for (j = 1; j < Sseen; ++j) {
        double t = 0.0;
        double s;
        for (d = 0; d < D; ++d) {
            double p = qa[i * sq0 + d * sq1] * kb[j * sk0 + d * sk1];
            t = t + p;
        }
        s = sc * t;
        cache_s[j] = s;
        if (s != s) {
            m = s;
            break;
        }
        if (s > m) m = s;
    }
    /* exp đúng một lần cho mỗi (i, j): cache_s[j] biến thành e_j tại chỗ;
     * z cộng theo j tăng dần từ +0.0 như bản cũ. */
    for (j = 0; j < Sseen; ++j) {
        double u = cache_s[j] - m;
        double e = exp(u);
        cache_s[j] = e;
        z = z + e;
    }
    {
        double delta = 0.0;
        /* API backward không nhận out của forward nên out[i,:] được dựng
         * lại trong hàng: bộ cộng a_d nằm ở cache_a, cộng theo j tăng
         * dần từ +0.0 và delta cộng theo d tăng dần, đúng thứ tự bản cũ
         * (ở đó a tính lại theo từng d). */
        for (d = 0; d < D; ++d) cache_a[d] = 0.0;
        for (j = 0; j < Sseen; ++j) {
            double e = cache_s[j];
            for (d = 0; d < D; ++d) {
                double w = e * vb[j * sv0 + d * sv1];
                cache_a[d] = cache_a[d] + w;
            }
        }
        for (d = 0; d < D; ++d) {
            double outd = cache_a[d] / z;
            double term = gob[i * sg0 + d * sg1] * outd;
            delta = delta + term;
        }
        /* Một lượt j tăng dần: dot dj = <gO[i,:], v[j,:]> chỉ tính một
         * lần (thứ tự cộng d tăng dần như bản cũ) rồi dùng chung cho
         * grad_q, grad_k và grad_v. cache_a đã hết giữ a_d sau khi
         * delta tính xong nên zero lại và dùng làm bộ cộng từng hàng
         * của grad_q ở kiểu tính, cộng theo j tăng dần cho từng ô d
         * đúng thứ tự sum cục bộ của bản gốc; sau vòng j mới cộng bộ
         * cộng vào ô đích đúng một lần. p_j, ds_j, delta, cache_a lúc
         * dựng out và thứ tự ghi grad_k/grad_v giữ nguyên như bản cũ. */
        for (d = 0; d < D; ++d) cache_a[d] = 0.0;
        for (j = 0; j < Sseen; ++j) {
            double pj = cache_s[j] / z;
            double dj = 0.0;
            double dsj;
            double gk;
            for (d = 0; d < D; ++d) {
                double pp = gob[i * sg0 + d * sg1] * vb[j * sv0 + d * sv1];
                dj = dj + pp;
            }
            dsj = pj * (dj - delta);
            gk = dsj * sc;
            for (d = 0; d < D; ++d) {
                double termq = gk * kb[j * sk0 + d * sk1];
                cache_a[d] = cache_a[d] + termq;
                double termk = gk * qa[i * sq0 + d * sq1];
                acc_k[k_off + j * sk0 + d * sk1] += termk;
                double termv = pj * gob[i * sg0 + d * sg1];
                acc_v[v_off + j * sv0 + d * sv1] += termv;
            }
        }
        for (d = 0; d < D; ++d) {
            gqb[i * sgq0 + d * sgq1] += cache_a[d];
        }
        (void)q_off;
    }
}

#if defined(__SSE2__)
/* ---- Đường SSE cho f32 liền khối theo chiều D (xem attention_sse.h) ---- */

static void dab_row_f32_sse(const float *qi, const float *k, const float *v, const float *goi,
                            float *gqi, float *acc_k, float *acc_v, float *cache_s,
                            float *cache_a, int64_t Sseen, int64_t D, int64_t sk0, int64_t sv0,
                            float sc) {
    float m;
    float z = 0.0f;
    float delta = 0.0f;
    int64_t j;
    int64_t d;

    for (j = 0; j + 4 <= Sseen; j += 4) {
        __m128 t = mll_att_dot4(qi, k + j * sk0, sk0, D);
        _mm_storeu_ps(cache_s + j, _mm_mul_ps(_mm_set1_ps(sc), t));
    }
    for (; j < Sseen; ++j) cache_s[j] = sc * mll_att_dot1(qi, k + j * sk0, D);
    /* Max như dab_row_f32: dừng ở NaN đầu tiên từ j = 1, các ô sau về 0. */
    m = cache_s[0];
    for (j = 1; j < Sseen; ++j) {
        float s = cache_s[j];
        if (s != s) {
            m = s;
            for (++j; j < Sseen; ++j) cache_s[j] = 0.0f;
            break;
        }
        if (s > m) m = s;
    }
    for (j = 0; j < Sseen; ++j) {
        float u = cache_s[j] - m;
        float e = expf(u);
        cache_s[j] = e;
        z = z + e;
    }
    for (d = 0; d < D; ++d) cache_a[d] = 0.0f;
    for (j = 0; j < Sseen; ++j) mll_att_axpy(cache_a, cache_s[j], v + j * sv0, D);
    for (d = 0; d < D; ++d) {
        float outd = cache_a[d] / z;
        float term = goi[d] * outd;
        delta = delta + term;
    }
    for (d = 0; d < D; ++d) cache_a[d] = 0.0f;
    for (j = 0; j < Sseen; j += 4) {
        float dj[4];
        int64_t n = Sseen - j < 4 ? Sseen - j : 4;
        int64_t l;
        /* dj chỉ đọc grad_out và v, không đọc ô nào đang cộng dồn. */
        if (n == 4) {
            _mm_storeu_ps(dj, mll_att_dot4(goi, v + j * sv0, sv0, D));
        } else {
            for (l = 0; l < n; ++l) dj[l] = mll_att_dot1(goi, v + (j + l) * sv0, D);
        }
        for (l = 0; l < n; ++l) {
            float pj = cache_s[j + l] / z;
            float dsj = pj * (dj[l] - delta);
            float gk = dsj * sc;
            mll_att_axpy(cache_a, gk, k + (j + l) * sk0, D);
            mll_att_axpy(acc_k + (j + l) * sk0, gk, qi, D);
            mll_att_axpy(acc_v + (j + l) * sv0, pj, goi, D);
        }
    }
    for (d = 0; d < D; ++d) gqi[d] = gqi[d] + cache_a[d];
}
#endif

/* ---- Một hàng backward f32-kind ----
 * acc_qb: NULL với f32 (cộng thẳng trên gqb như cũ); với bf16/f16 là
 * accumulator f32 của grad_q đã dời tới lát hiện tại, cùng offset
 * i * sgq0 + d * sgq1 như gqb. */
static void dab_row_f32(int32_t dtype, const void *qa, const void *kb, const void *vb,
                        const void *gob, void *gqb, float *acc_qb, float *acc_k, float *acc_v,
                        float *cache_s, float *cache_a,
                        int64_t q_off, int64_t k_off, int64_t v_off,
                        int64_t Sseen, int64_t D,
                        int64_t sq0, int64_t sq1, int64_t sk0, int64_t sk1,
                        int64_t sv0, int64_t sv1, int64_t sg0, int64_t sg1,
                        int64_t sgq0, int64_t sgq1, float sc, int64_t i,
                        size_t elem) {
    float m;
    float z = 0.0f;
    int64_t j;
    int64_t d;
    const unsigned char *qbase = (const unsigned char *)qa;
    const unsigned char *kbase = (const unsigned char *)kb;
    const unsigned char *vbase = (const unsigned char *)vb;
    const unsigned char *gobase = (const unsigned char *)gob;
    unsigned char *gqbase = (unsigned char *)gqb;

    (void)elem;
    if (Sseen == 0) {
        return;
    }
#if defined(__SSE2__)
    if (dtype == MLL_F32 && acc_qb == NULL && sq1 == 1 && sk1 == 1 && sv1 == 1 && sg1 == 1 &&
        sgq1 == 1) {
        dab_row_f32_sse((const float *)qa + i * sq0, (const float *)kb, (const float *)vb,
                        (const float *)gob + i * sg0, (float *)gqb + i * sgq0, acc_k + k_off,
                        acc_v + v_off, cache_s, cache_a, Sseen, D, sk0, sv0, sc);
        return;
    }
#endif
    /* Một lượt tính điểm theo hàng như dab_row_f64: cache_s giữ s_j rồi
     * e_j ở kiểu tính float kể cả với bf16/f16 (không hạ xuống 2 byte),
     * mỗi (i, j) đúng một dot Q·K và một expf; thứ tự cộng dot (d tăng),
     * z (j tăng) và khuôn NaN dừng vòng giữ nguyên như forward. */
    for (j = 0; j < Sseen; ++j) cache_s[j] = 0.0f;
    {
        float t = 0.0f;
        float p0 = dab_ld(dtype, qbase, i * sq0) * dab_ld(dtype, kbase, 0);
        t = t + p0;
        for (d = 1; d < D; ++d) {
            float pp = dab_ld(dtype, qbase, i * sq0 + d * sq1) *
                       dab_ld(dtype, kbase, d * sk1);
            t = t + pp;
        }
        m = sc * t;
        cache_s[0] = m;
    }
    for (j = 1; j < Sseen; ++j) {
        float t = 0.0f;
        float s;
        for (d = 0; d < D; ++d) {
            float p = dab_ld(dtype, qbase, i * sq0 + d * sq1) *
                      dab_ld(dtype, kbase, j * sk0 + d * sk1);
            t = t + p;
        }
        s = sc * t;
        cache_s[j] = s;
        if (s != s) {
            m = s;
            break;
        }
        if (s > m) m = s;
    }
    for (j = 0; j < Sseen; ++j) {
        float u = cache_s[j] - m;
        float e = expf(u);
        cache_s[j] = e;
        z = z + e;
    }
    {
        float delta = 0.0f;
        /* out[i,:] dựng lại trong cache_a (API không nhận out của
         * forward), cộng theo j tăng dần từ +0.0; delta theo d tăng dần. */
        for (d = 0; d < D; ++d) cache_a[d] = 0.0f;
        for (j = 0; j < Sseen; ++j) {
            float e = cache_s[j];
            for (d = 0; d < D; ++d) {
                float w = e * dab_ld(dtype, vbase, j * sv0 + d * sv1);
                cache_a[d] = cache_a[d] + w;
            }
        }
        for (d = 0; d < D; ++d) {
            float outd = cache_a[d] / z;
            float term = dab_ld(dtype, gobase, i * sg0 + d * sg1) * outd;
            delta = delta + term;
        }
        /* Một lượt j tăng dần: dot dj = <gO[i,:], v[j,:]> chỉ tính một
         * lần (thứ tự cộng d tăng dần như bản cũ) rồi dùng chung cho
         * grad_q, grad_k và grad_v. cache_a đã hết giữ a_d sau khi
         * delta tính xong nên zero lại và dùng làm bộ cộng từng hàng
         * của grad_q ở kiểu tính f32, cộng theo j tăng dần cho từng ô
         * d đúng thứ tự sum cục bộ của bản gốc; sau vòng j mới cộng bộ
         * cộng vào ô đích của grad_q (xem vòng cuối hàm). p_j, ds_j,
         * delta, cache_a lúc dựng out và thứ tự ghi grad_k/grad_v giữ
         * nguyên như bản cũ. */
        for (d = 0; d < D; ++d) cache_a[d] = 0.0f;
        for (j = 0; j < Sseen; ++j) {
            float pj = cache_s[j] / z;
            float dj = 0.0f;
            float dsj;
            float gk;
            for (d = 0; d < D; ++d) {
                float pp = dab_ld(dtype, gobase, i * sg0 + d * sg1) *
                           dab_ld(dtype, vbase, j * sv0 + d * sv1);
                dj = dj + pp;
            }
            dsj = pj * (dj - delta);
            gk = dsj * sc;
            for (d = 0; d < D; ++d) {
                float termq = gk * dab_ld(dtype, kbase, j * sk0 + d * sk1);
                cache_a[d] = cache_a[d] + termq;
                float termk = gk * dab_ld(dtype, qbase, i * sq0 + d * sq1);
                acc_k[k_off + j * sk0 + d * sk1] += termk;
                float termv = pj * dab_ld(dtype, gobase, i * sg0 + d * sg1);
                acc_v[v_off + j * sv0 + d * sv1] += termv;
            }
        }
        if (acc_qb != NULL) {
            /* bf16/f16: cộng bộ cộng của hàng vào accumulator
             * f32, không làm tròn ở đây. Khi q có chiều batch 1 được
             * broadcast, cùng một ô nhận đóng góp của nhiều lát; thứ tự
             * cộng giữ nguyên (lát, rồi i, rồi d). Kernel hẹp sang grad_q
             * đúng một lần cho mọi ô sau khi duyệt hết các lát. */
            for (d = 0; d < D; ++d) {
                float cur = acc_qb[i * sgq0 + d * sgq1];
                float nv = cur + cache_a[d];
                acc_qb[i * sgq0 + d * sgq1] = nv;
            }
        } else {
            /* f32: nạp ô đích, cộng, ghi lại ngay trên grad_q. Load/store
             * f32 chính xác nên tương đương cộng dồn f32 rồi ghi một lần. */
            for (d = 0; d < D; ++d) {
                float cur = dab_ld(dtype, gqbase, i * sgq0 + d * sgq1);
                float nv = cur + cache_a[d];
                dab_st(dtype, gqbase, i * sgq0 + d * sgq1, nv);
            }
        }
        (void)q_off;
    }
}

MLL_API mll_status mll_dense_attention_backward(const mll_tensor *grad_q,
                                                const mll_tensor *grad_k,
                                                const mll_tensor *grad_v,
                                                const mll_tensor *grad_out,
                                                const mll_tensor *q, const mll_tensor *k,
                                                const mll_tensor *v, double scale,
                                                int32_t is_causal, void *ws, size_t ws_bytes) {
    mll_tensor snaps[7];
    const mll_tensor *in[7] = {grad_q, grad_k, grad_v, grad_out, q, k, v};
    const mll_tensor *t[7];
    dab_plan p;
    mll_status st;
    uintptr_t lo[7] = {0};
    uintptr_t hi[7] = {0};
    int64_t idx[MLL_MAX_DIMS];
    int64_t qo = 0, ko = 0, vo = 0, oo = 0, gqo = 0, gko = 0, gvo = 0;
    int64_t flat;
    int32_t d;
    int64_t sq0, sq1, sk0, sk1, sv0, sv1, so0, so1, sgq0, sgq1;
    size_t need;
    int i;

    (void)ws_bytes;
    for (i = 0; i < 7; ++i) {
        if (in[i] != NULL) {
            snaps[i] = *in[i];
            t[i] = &snaps[i];
        } else {
            t[i] = NULL;
        }
    }

    st = dab_plan_shape(t[0], t[1], t[2], t[3], t[4], t[5], t[6], scale, &p);
    if (st != MLL_OK) return st;

    {
        const mll_tensor *gq = t[0], *gk = t[1], *gv = t[2], *go = t[3], *qq = t[4],
                         *kk = t[5], *vv = t[6];
        int64_t num_gq = mll_tensor_is_empty(gq) ? 0 : 1;
        int64_t num_gk = mll_tensor_is_empty(gk) ? 0 : 1;
        int64_t num_gv = mll_tensor_is_empty(gv) ? 0 : 1;
        size_t seg_k, seg_v, seg_q;

        (void)num_gq;
        (void)num_gk;
        (void)num_gv;
        /* 7: data NULL của tensor được truy cập. grad_q/grad_k/grad_v được
         * ghi (zero-fill) khi chúng có phần tử; grad_out/q/k/v khi còn lát. */
        /* Chỉ đòi data của tensor thực sự được đọc ở nhánh này: grad_out
         * chỉ khi có lát được đọc (numel>0, S>0, batch>0); q/k/v chỉ khi
         * S>0 và có lát. Ở nhánh không hàng, các gradient vẫn được ghi
         * (zero-fill) nên data của chúng vẫn bắt buộc khi có phần tử. */
        if (!mll_tensor_is_empty(go) && p.S != 0 && p.batch_numel > 0) {
            if (go->data == NULL) return MLL_E_ARG;
            if (qq->data == NULL || kk->data == NULL || vv->data == NULL) {
                return MLL_E_ARG;
            }
        }
        if (!mll_tensor_is_empty(gq) && gq->data == NULL) return MLL_E_ARG;
        if (!mll_tensor_is_empty(gk) && gk->data == NULL) return MLL_E_ARG;
        if (!mll_tensor_is_empty(gv) && gv->data == NULL) return MLL_E_ARG;
        if (!mll_tensor_is_empty(go) && p.S == 0) {
            /* S=0: không đọc q/k/v/grad_out; chỉ out của grad_q vẫn bắt buộc. */
        }

        /* 8: byte-range */
        {
            const mll_tensor *all[7] = {gq, gk, gv, go, qq, kk, vv};
            int ai;
            for (ai = 0; ai < 7; ++ai) {
                if (all[ai]->data == NULL && mll_tensor_is_empty(all[ai])) {
                    lo[ai] = 0;
                    hi[ai] = 0;
                    continue;
                }
                st = mll_tensor_byte_range(all[ai], &lo[ai], &hi[ai]);
                if (st != MLL_OK) return st;
            }
        }
        /* 9: alias output với input/output */
        {
            int oi, ii;
            const int outs[3] = {0, 1, 2};
            const int ins[4] = {3, 4, 5, 6};
            for (oi = 0; oi < 3; ++oi) {
                for (ii = 0; ii < 4; ++ii) {
                    if (mll_ranges_overlap(lo[outs[oi]], hi[outs[oi]], lo[ins[ii]], hi[ins[ii]])) {
                        return MLL_E_ALIAS;
                    }
                }
                for (ii = oi + 1; ii < 3; ++ii) {
                    if (mll_ranges_overlap(lo[outs[oi]], hi[outs[oi]], lo[outs[ii]],
                                           hi[outs[ii]])) {
                        return MLL_E_ALIAS;
                    }
                }
            }
        }
        /* 10: layout ghi */
        st = dab_check_out_layout(gq);
        if (st != MLL_OK) return st;
        st = dab_check_out_layout(gk);
        if (st != MLL_OK) return st;
        st = dab_check_out_layout(gv);
        if (st != MLL_OK) return st;
        /* 11: căn lề của tensor được truy cập */
        if ((!mll_tensor_is_empty(gq) && dab_misaligned(gq)) ||
            (!mll_tensor_is_empty(gk) && dab_misaligned(gk)) ||
            (!mll_tensor_is_empty(gv) && dab_misaligned(gv)) ||
            (!mll_tensor_is_empty(go) && dab_misaligned(go)) ||
            (p.S != 0 && (dab_misaligned(qq) || dab_misaligned(kk) || dab_misaligned(vv)))) {
            return MLL_E_LAYOUT;
        }
        /* 12: ws */
        need = dab_ws_need_from_plan(p.dtype, p.span_k, p.span_v, p.span_q, p.S, p.D);
        seg_k = dab_segment(p.span_k, (p.dtype == MLL_F64) ? sizeof(double) : sizeof(float));
        seg_v = dab_segment(p.span_v, (p.dtype == MLL_F64) ? sizeof(double) : sizeof(float));
        /* span_q = 0 với f32/f64 nên seg_q = 0: bố cục và need như cũ. */
        seg_q = dab_segment(p.span_q, (p.dtype == MLL_F64) ? sizeof(double) : sizeof(float));
        if (p.span_k < 0 || p.span_v < 0 || p.span_q < 0) {
            return MLL_E_UNSUPPORTED; /* tràn span (đúng vị trí bước ws) */
        }
        if ((p.span_k > 0 || p.span_v > 0 || p.span_q > 0 || p.S > 0 || p.D > 0) &&
            need == 0u) {
            return MLL_E_UNSUPPORTED; /* tràn segment  */
        }
        if (need > 0) {
            uintptr_t ws_lo = (uintptr_t)ws;
            uintptr_t ws_hi;
            int ai;
            if (ws == NULL || ws_bytes < need || ws_lo % (uintptr_t)MLL_WS_ALIGN != 0u ||
                need > UINTPTR_MAX - ws_lo) {
                return MLL_E_WORKSPACE;
            }
            ws_hi = ws_lo + need;
            for (ai = 0; ai < 7; ++ai) {
                if (mll_ranges_overlap(ws_lo, ws_hi, lo[ai], hi[ai])) {
                    return MLL_E_ALIAS;
                }
            }
        }

        /* 13: ghi. */
        sq0 = qq->stride[qq->ndim - 2];
        sq1 = qq->stride[qq->ndim - 1];
        sk0 = kk->stride[kk->ndim - 2];
        sk1 = kk->stride[kk->ndim - 1];
        sv0 = vv->stride[vv->ndim - 2];
        sv1 = vv->stride[vv->ndim - 1];
        so0 = go->stride[go->ndim - 2];
        so1 = go->stride[go->ndim - 1];
        sgq0 = gq->stride[gq->ndim - 2];
        sgq1 = gq->stride[gq->ndim - 1];

        if (p.dtype == MLL_F64) {
            double *acc_k = (ws != NULL) ? (double *)ws : NULL;
            double *acc_v = (ws != NULL) ? (double *)((unsigned char *)ws + seg_k) : NULL;
            double *cache_s = (ws != NULL) ? (double *)((unsigned char *)ws + seg_k + seg_v) : NULL;
            double *cache_a = (ws != NULL) ? (double *)((unsigned char *)ws + seg_k + seg_v + dab_segment(p.S, sizeof(double))) : NULL;
            int64_t j;
            for (j = 0; j < p.span_k; ++j) acc_k[j] = 0.0;
            for (j = 0; j < p.span_v; ++j) acc_v[j] = 0.0;
            /* zero-fill grad_q toàn bộ (cộng dồn trực tiếp trên bộ đệm của nó) */
            if (!mll_tensor_is_empty(gq)) {
                int64_t idxz[MLL_MAX_DIMS];
                int64_t oz = 0;
                int64_t total = 1;
                int32_t dd;
                for (dd = 0; dd < gq->ndim; ++dd) {
                    if (gq->shape[dd] == 0) { total = 0; break; }
                    total *= gq->shape[dd];
                }
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idxz[dd] = 0;
                if (total > 0) {
                    for (;;) {
                        ((double *)gq->data)[oz] = 0.0;
                        dd = gq->ndim - 1;
                        while (dd >= 0) {
                            if (idxz[dd] + 1 < gq->shape[dd]) {
                                idxz[dd] += 1;
                                oz += gq->stride[dd];
                                break;
                            }
                            oz -= gq->stride[dd] * idxz[dd];
                            idxz[dd] = 0;
                            --dd;
                        }
                        if (dd < 0) break;
                    }
                }
            }
            if (!mll_tensor_is_empty(go) && p.S != 0 && p.batch_numel > 0) {
                for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
                qo = ko = vo = oo = gqo = 0;
                (void)gko;
                (void)gvo;
                for (flat = 0; flat < p.batch_numel; ++flat) {
                    const double *qa = (const double *)qq->data + qo;
                    const double *kb = (const double *)kk->data + ko;
                    const double *vb = (const double *)vv->data + vo;
                    const double *gob = (const double *)go->data + oo;
                    double *gqb = (double *)gq->data + gqo;
                    int64_t ii;
                    for (ii = 0; ii < p.L; ++ii) {
                        int64_t seen;
                        if (is_causal != 0) {
                            int64_t lim = ii + 1;
                            seen = lim > p.S ? p.S : lim;
                        } else {
                            seen = p.S;
                        }
                        dab_row_f64(qa, kb, vb, gob, gqb, acc_k, acc_v, cache_s, cache_a, qo, ko, vo, seen,
                                    p.D, sq0, sq1, sk0, sk1, sv0, sv1, so0, so1, sgq0,
                                    sgq1, p.scale, ii);
                    }
                    d = p.batch_ndim - 1;
                    while (d >= 0) {
                        if (idx[d] + 1 < p.batch_shape[d]) {
                            idx[d] += 1;
                            qo += p.sq_batch[d];
                            ko += p.sk_batch[d];
                            vo += p.sv_batch[d];
                            oo += p.so_batch[d];
                            gqo += p.sgq_batch[d];
                            break;
                        }
                        qo -= p.sq_batch[d] * idx[d];
                        ko -= p.sk_batch[d] * idx[d];
                        vo -= p.sv_batch[d] * idx[d];
                        oo -= p.so_batch[d] * idx[d];
                        gqo -= p.sgq_batch[d] * idx[d];
                        idx[d] = 0;
                        --d;
                    }
                }
            }
            /* ghi grad_k/grad_v từ accumulator theo stride của chúng */
            if (!mll_tensor_is_empty(gk)) {
                int64_t idxz[MLL_MAX_DIMS];
                int64_t oz = 0, oa;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idxz[dd] = 0;
                for (;;) {
                    oa = 0;
                    for (dd = 0; dd < gk->ndim; ++dd) oa += idxz[dd] * kk->stride[dd];
                    ((double *)gk->data)[oz] = acc_k[oa];
                    dd = gk->ndim - 1;
                    while (dd >= 0) {
                        if (idxz[dd] + 1 < gk->shape[dd]) {
                            idxz[dd] += 1;
                            oz += gk->stride[dd];
                            break;
                        }
                        oz -= gk->stride[dd] * idxz[dd];
                        idxz[dd] = 0;
                        --dd;
                    }
                    if (dd < 0) break;
                }
            }
            if (!mll_tensor_is_empty(gv)) {
                int64_t idxz[MLL_MAX_DIMS];
                int64_t oz = 0, oa;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idxz[dd] = 0;
                for (;;) {
                    oa = 0;
                    for (dd = 0; dd < gv->ndim; ++dd) oa += idxz[dd] * vv->stride[dd];
                    ((double *)gv->data)[oz] = acc_v[oa];
                    dd = gv->ndim - 1;
                    while (dd >= 0) {
                        if (idxz[dd] + 1 < gv->shape[dd]) {
                            idxz[dd] += 1;
                            oz += gv->stride[dd];
                            break;
                        }
                        oz -= gv->stride[dd] * idxz[dd];
                        idxz[dd] = 0;
                        --dd;
                    }
                    if (dd < 0) break;
                }
            }
            return MLL_OK;
        }
        {
            float *acc_k = (ws != NULL) ? (float *)ws : NULL;
            float *acc_v = (ws != NULL) ? (float *)((unsigned char *)ws + seg_k) : NULL;
            float *cache_s = (ws != NULL) ? (float *)((unsigned char *)ws + seg_k + seg_v) : NULL;
            float *cache_a = (ws != NULL) ? (float *)((unsigned char *)ws + seg_k + seg_v + dab_segment(p.S, sizeof(float))) : NULL;
            /* Accumulator f32 của grad_q (chỉ bf16/f16, seg_q > 0)
             * nằm cuối ws, sau hai đoạn cache theo hàng. Mọi đoạn là bội
             * MLL_WS_ALIGN nên acc_q căn như ws. seg_q > 0 kéo theo
             * need > 0, mà need > 0 thì bước 12 đã bắt ws khác NULL. */
            float *acc_q = (ws != NULL && seg_q > 0u)
                               ? (float *)((unsigned char *)ws + seg_k + seg_v +
                                           dab_segment(p.S, sizeof(float)) +
                                           dab_segment(p.D, sizeof(float)))
                               : NULL;
            float scf = (float)p.scale;
            int64_t j;
            for (j = 0; j < p.span_k; ++j) acc_k[j] = 0.0f;
            for (j = 0; j < p.span_v; ++j) acc_v[j] = 0.0f;
            /* bf16/f16: zero accumulator grad_q cùng lúc với acc_k/acc_v;
             * grad_q chỉ được ghi một lần ở bước hẹp cuối. f32: zero-fill
             * grad_q rồi cộng dồn thẳng trên bộ đệm của nó như cũ. */
            if (acc_q != NULL) {
                for (j = 0; j < p.span_q; ++j) acc_q[j] = 0.0f;
            } else if (!mll_tensor_is_empty(gq)) {
                int64_t idxz[MLL_MAX_DIMS];
                int64_t oz = 0;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idxz[dd] = 0;
                for (;;) {
                    float zero = 0.0f;
                    dab_st(p.dtype, (char *)gq->data, oz, zero);
                    dd = gq->ndim - 1;
                    while (dd >= 0) {
                        if (idxz[dd] + 1 < gq->shape[dd]) {
                            idxz[dd] += 1;
                            oz += gq->stride[dd];
                            break;
                        }
                        oz -= gq->stride[dd] * idxz[dd];
                        idxz[dd] = 0;
                        --dd;
                    }
                    if (dd < 0) break;
                }
            }
            if (!mll_tensor_is_empty(go) && p.S != 0 && p.batch_numel > 0) {
                for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
                qo = ko = vo = oo = gqo = 0;
                for (flat = 0; flat < p.batch_numel; ++flat) {
                    const void *qa = (const unsigned char *)qq->data + (size_t)qo * p.elem;
                    const void *kb = (const unsigned char *)kk->data + (size_t)ko * p.elem;
                    const void *vb = (const unsigned char *)vv->data + (size_t)vo * p.elem;
                    const void *gob = (const unsigned char *)go->data + (size_t)oo * p.elem;
                    void *gqb = (unsigned char *)gq->data + (size_t)gqo * p.elem;
                    /* Bóng f32 của gqb: cùng offset vật lý gqo của grad_q
                     * (0 <= gqo < span_q nên con trỏ nằm trong acc_q). */
                    float *acc_qb = (acc_q != NULL) ? acc_q + gqo : NULL;
                    int64_t ii;
                    for (ii = 0; ii < p.L; ++ii) {
                        int64_t seen;
                        if (is_causal != 0) {
                            int64_t lim = ii + 1;
                            seen = lim > p.S ? p.S : lim;
                        } else {
                            seen = p.S;
                        }
                        dab_row_f32(p.dtype, qa, kb, vb, gob, gqb, acc_qb, acc_k, acc_v, cache_s,
                                    cache_a, qo, ko, vo, seen, p.D, sq0, sq1, sk0, sk1, sv0, sv1,
                                    so0, so1, sgq0, sgq1, scf, ii, p.elem);
                    }
                    d = p.batch_ndim - 1;
                    while (d >= 0) {
                        if (idx[d] + 1 < p.batch_shape[d]) {
                            idx[d] += 1;
                            qo += p.sq_batch[d];
                            ko += p.sk_batch[d];
                            vo += p.sv_batch[d];
                            oo += p.so_batch[d];
                            gqo += p.sgq_batch[d];
                            break;
                        }
                        qo -= p.sq_batch[d] * idx[d];
                        ko -= p.sk_batch[d] * idx[d];
                        vo -= p.sv_batch[d] * idx[d];
                        oo -= p.so_batch[d] * idx[d];
                        gqo -= p.sgq_batch[d] * idx[d];
                        idx[d] = 0;
                        --d;
                    }
                }
            }
            if (!mll_tensor_is_empty(gk)) {
                int64_t idxz[MLL_MAX_DIMS];
                int64_t oz = 0, oa;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idxz[dd] = 0;
                for (;;) {
                    oa = 0;
                    for (dd = 0; dd < gk->ndim; ++dd) oa += idxz[dd] * kk->stride[dd];
                    dab_st(p.dtype, (char *)gk->data, oz, acc_k[oa]);
                    dd = gk->ndim - 1;
                    while (dd >= 0) {
                        if (idxz[dd] + 1 < gk->shape[dd]) {
                            idxz[dd] += 1;
                            oz += gk->stride[dd];
                            break;
                        }
                        oz -= gk->stride[dd] * idxz[dd];
                        idxz[dd] = 0;
                        --dd;
                    }
                    if (dd < 0) break;
                }
            }
            if (!mll_tensor_is_empty(gv)) {
                int64_t idxz[MLL_MAX_DIMS];
                int64_t oz = 0, oa;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idxz[dd] = 0;
                for (;;) {
                    oa = 0;
                    for (dd = 0; dd < gv->ndim; ++dd) oa += idxz[dd] * vv->stride[dd];
                    dab_st(p.dtype, (char *)gv->data, oz, acc_v[oa]);
                    dd = gv->ndim - 1;
                    while (dd >= 0) {
                        if (idxz[dd] + 1 < gv->shape[dd]) {
                            idxz[dd] += 1;
                            oz += gv->stride[dd];
                            break;
                        }
                        oz -= gv->stride[dd] * idxz[dd];
                        idxz[dd] = 0;
                        --dd;
                    }
                    if (dd < 0) break;
                }
            }
            /* bf16/f16: hẹp accumulator f32 sang grad_q (RNE)
             * đúng một lần cho mọi ô logic, kể cả ô không lát nào chạm
             * tới (accumulator +0 nên ghi +0, đúng byte của zero-fill cũ).
             * acc_q lập chỉ mục theo offset vật lý của chính grad_q nên
             * oz dùng chung cho cả hai phía. */
            if (acc_q != NULL && !mll_tensor_is_empty(gq)) {
                int64_t idxz[MLL_MAX_DIMS];
                int64_t oz = 0;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idxz[dd] = 0;
                for (;;) {
                    dab_st(p.dtype, (char *)gq->data, oz, acc_q[oz]);
                    dd = gq->ndim - 1;
                    while (dd >= 0) {
                        if (idxz[dd] + 1 < gq->shape[dd]) {
                            idxz[dd] += 1;
                            oz += gq->stride[dd];
                            break;
                        }
                        oz -= gq->stride[dd] * idxz[dd];
                        idxz[dd] = 0;
                        --dd;
                    }
                    if (dd < 0) break;
                }
            }
            (void)seg_v;
            return MLL_OK;
        }
    }
}

/*
 * fast/dense_attention_backward.c: mll_dense_attention_backward_avx2 —
 * đường nhanh của mll_dense_attention_backward (backward/dense_attention_bwd.h,
 * mục "Đường nhanh").
 *
 * Cùng chữ ký DPS với ref; cổng đòi đúng need của ref và thân vector dùng đúng
 * bố cục của ref với f32 (acc_k, acc_v, cache S, cache D; không có đoạn acc_q
 * vì đoạn đó chỉ có với bf16/f16). Riêng _avx2_workspace xin thêm 7 hàng đệm
 * (cache S, cache D) để gom hàng; phần sau need chỉ được ghi khi không giao
 * tensor nào.
 *
 * Cổng (fdb_gate) chép các bước kiểm 1-12 của ref (backward/dense_attention_bwd.c,
 * đổi tiền tố dab_ thành fdb_) rồi đòi thêm phạm vi của thân vector: dtype
 * f32, cả bảy tensor có phần tử, stride chiều cuối của q, k, v, grad_out,
 * grad_q bằng 1. Không qua cổng (mọi mô tả lỗi, bf16/f16/f64, tensor rỗng,
 * layout lạ) thì gọi thẳng kernel ref với đúng bảy bản chụp: mã trạng thái,
 * thứ tự kiểm và mọi byte ghi là của ref. Cổng chỉ được chặt hơn ref, không
 * được lỏng hơn: qua cổng kéo theo ref cũng qua mọi bước kiểm.
 *
 * Thân vector giữ thuật toán theo hàng của ref (dab_row_f32): mỗi (i, j) một
 * dot Q·K và một expf của libm; m theo khuôn NaN dừng vòng của ref; dựng lại
 * out[i,:] trong cache D để lấy delta; rồi một lượt j tăng dần cộng dồn
 * grad_q (cache D), acc_k, acc_v theo offset vật lý của k, v như ref. Dot và
 * axpy theo d dùng AVX2+FMA (8 làn, dot bốn bộ cộng) nên thứ tự cộng và làm
 * tròn khác ref: so theo dung sai, không so bit. NaN/inf lan như ref:
 * một s_j NaN làm m NaN và cả hàng NaN; s_j = +inf cho u = inf - inf = NaN.
 * Gradient có phần tử không hữu hạn thì cả lời gọi chạy lại bằng ref, nên
 * trùng bit với ref kể cả dấu và payload của NaN (xem fdb_finite).
 *
 * Không gọi BLAS (không cần chốt OpenBLAS), chỉ libm (expf); không cấp phát
 * động, không VLA, không biến toàn cục hay static ghi được; một luồng; không
 * giữ con trỏ nào sau khi trả về.
 */
#include "backward/dense_attention_bwd.h"
#include "common/mll_expf.h"

#include <float.h>
#include <math.h>
#include <string.h>

#include <immintrin.h>

/* Cần cờ đường nhanh (cflags-fast.txt: -mavx2 -mfma -mf16c). Không dùng
 * pragma/attribute target để lách cờ: việc tách cờ thuộc lane build riêng. */
#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/dense_attention_backward.c needs AVX2+FMA (__AVX2__ and __FMA__): build CSRC/fast/** with cflags-fast.txt (-mavx2 -mfma -mf16c)"
#endif

#if defined(__FAST_MATH__)
#error "fast/dense_attention_backward.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/dense_attention_backward.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/dense_attention_backward.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/dense_attention_backward.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/dense_attention_backward.c needs IEEE 754 binary32 float and binary64 double"
#endif

/*
 * Kế hoạch duyệt theo lát batch đã broadcast (chép dab_plan của ref, bỏ các
 * trường thân vector không dùng: stride batch của grad_k/grad_v, span_q,
 * elem).
 */
typedef struct fdb_plan {
    int32_t dtype;
    int32_t batch_ndim;
    int64_t batch_shape[MLL_MAX_DIMS];
    int64_t sq_batch[MLL_MAX_DIMS];
    int64_t sk_batch[MLL_MAX_DIMS];
    int64_t sv_batch[MLL_MAX_DIMS];
    int64_t so_batch[MLL_MAX_DIMS];
    int64_t sgq_batch[MLL_MAX_DIMS];
    int64_t batch_numel;
    int64_t L;
    int64_t S;
    int64_t D;
    int64_t span_k;
    int64_t span_v;
    double scale;
} fdb_plan;

/* ---- Kiểm: chép từ backward/dense_attention_bwd.c, đổi tiền tố dab_ -> fdb_ ---- */

static int64_t fdb_span(const mll_tensor *t) {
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

static size_t fdb_segment(int64_t span, size_t elem) {
    size_t align = (size_t)MLL_WS_ALIGN;
    size_t bytes;
    if (span <= 0) return 0;
    if ((size_t)span > SIZE_MAX / elem) return 0;
    bytes = (size_t)span * elem;
    if (bytes > SIZE_MAX - (align - 1u)) return 0;
    return (bytes + (align - 1u)) & ~(align - 1u);
}

static int64_t fdb_dim_at(const int64_t *shape, int32_t ndim, int32_t target_ndim, int32_t dim) {
    int32_t shift = target_ndim - ndim;
    if (dim < shift) {
        return 1;
    }
    return shape[dim - shift];
}

static int64_t fdb_batch_stride(const mll_tensor *t, int32_t target_ndim, int32_t dim,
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

static int fdb_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

/* Bước 1-5 của ref (dab_plan_shape), cùng thứ tự và cùng mã. */
static mll_status fdb_plan_shape(const mll_tensor *grad_q, const mll_tensor *grad_k,
                                 const mll_tensor *grad_v, const mll_tensor *grad_out,
                                 const mll_tensor *q, const mll_tensor *k, const mll_tensor *v,
                                 double scale, fdb_plan *p) {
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
    if (!fdb_supported(grad_q->dtype)) {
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
            const int64_t dq = fdb_dim_at(q->shape, q->ndim, out_batch_ndim + 2, bd);
            const int64_t dk = fdb_dim_at(k->shape, k->ndim, out_batch_ndim + 2, bd);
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
            p->sq_batch[bd] = fdb_batch_stride(q, out_batch_ndim + 2, bd, p->batch_shape[bd]);
            p->sk_batch[bd] = fdb_batch_stride(k, out_batch_ndim + 2, bd, p->batch_shape[bd]);
            p->sv_batch[bd] = fdb_batch_stride(v, out_batch_ndim + 2, bd, p->batch_shape[bd]);
            p->so_batch[bd] = fdb_batch_stride(grad_out, out_batch_ndim + 2, bd,
                                               p->batch_shape[bd]);
            p->sgq_batch[bd] = fdb_batch_stride(grad_q, out_batch_ndim + 2, bd,
                                                p->batch_shape[bd]);
        }
        p->dtype = grad_q->dtype;
        p->batch_ndim = out_batch_ndim;
        p->batch_numel = batch_numel;
        p->L = L;
        p->S = S;
        p->D = Dq;
        p->scale = scale;
        p->span_k = fdb_span(k);
        p->span_v = fdb_span(v);
        return MLL_OK;
    }
}

/* Bước 10 của ref (dab_check_out_layout), nguyên văn. */
static mll_status fdb_check_out_layout(const mll_tensor *t) {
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

static int fdb_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/*
 * Need của ref (dab_ws_need_from_plan) chuyên cho f32: span_q = 0 nên không
 * có đoạn acc_q. Mọi phép nhân/cộng đoạn kiểm tràn như ref; tràn trả 0.
 */
static size_t fdb_ws_need_f32(int64_t span_k, int64_t span_v, int64_t S, int64_t D) {
    const size_t elem = sizeof(float);
    size_t sk, sv, sc, sa;
    if (span_k < 0 || span_v < 0 || S < 0 || D < 0) return 0;
    sk = fdb_segment(span_k, elem);
    sv = fdb_segment(span_v, elem);
    sc = fdb_segment(S, elem);
    sa = fdb_segment(D, elem);
    if ((span_k > 0 && sk == 0) || (span_v > 0 && sv == 0) || (S > 0 && sc == 0) ||
        (D > 0 && sa == 0)) {
        return 0;
    }
    if (sk > SIZE_MAX - sv) return 0;
    if (sk + sv > SIZE_MAX - sc) return 0;
    if (sk + sv + sc > SIZE_MAX - sa) return 0;
    return sk + sv + sc + sa;
}

/*
 * Cổng của thân vector. Trả 1 khi bảy bản chụp qua mọi bước kiểm 1-12 của
 * ref (nên ref cũng trả MLL_OK) và thuộc phạm vi thân vector; trả 0 thì
 * caller giao cả lời gọi cho ref. Không ghi byte nào ngoài *p và *usable.
 * Khi trả 1, *usable là số byte đầu của ws mà thân vector được ghi: ws_bytes,
 * cắt trước tensor đầu tiên nằm sau need byte đầu (luôn >= need). Bước 12 như
 * ref chỉ kiểm need byte đầu, còn gom hàng ghi quá need (fdb_block_rows).
 */
static int fdb_gate(const mll_tensor **t, double scale, const void *ws, size_t ws_bytes,
                    fdb_plan *p, size_t *usable) {
    uintptr_t lo[7] = {0};
    uintptr_t hi[7] = {0};
    size_t need;
    int i;
    int oi;
    int ii;

    for (i = 0; i < 7; ++i) {
        if (t[i] == NULL) return 0;
    }
    /* 1-5 */
    if (fdb_plan_shape(t[0], t[1], t[2], t[3], t[4], t[5], t[6], scale, p) != MLL_OK) {
        return 0;
    }
    /* Phạm vi thân vector: f32, có lát và có hàng để tính. */
    if (p->dtype != MLL_F32 || p->L < 1 || p->S < 1 || p->D < 1 || p->batch_numel < 1) {
        return 0;
    }
    /* 7, 8, 11 cho cả bảy tensor (đều có phần tử ở phạm vi này). */
    for (i = 0; i < 7; ++i) {
        if (mll_tensor_is_empty(t[i]) || t[i]->data == NULL) return 0;
        if (mll_tensor_byte_range(t[i], &lo[i], &hi[i]) != MLL_OK) return 0;
        if (fdb_misaligned(t[i])) return 0;
    }
    /* 9: output (0, 1, 2) với input (3..6) và với nhau. */
    for (oi = 0; oi < 3; ++oi) {
        for (ii = 3; ii < 7; ++ii) {
            if (mll_ranges_overlap(lo[oi], hi[oi], lo[ii], hi[ii])) return 0;
        }
        for (ii = oi + 1; ii < 3; ++ii) {
            if (mll_ranges_overlap(lo[oi], hi[oi], lo[ii], hi[ii])) return 0;
        }
    }
    /* 10 */
    if (fdb_check_out_layout(t[0]) != MLL_OK || fdb_check_out_layout(t[1]) != MLL_OK ||
        fdb_check_out_layout(t[2]) != MLL_OK) {
        return 0;
    }
    /* Phạm vi thân vector: chiều cuối liên tiếp ở grad_q, grad_out, q, k, v. */
    if (t[0]->stride[t[0]->ndim - 1] != 1 || t[3]->stride[t[3]->ndim - 1] != 1 ||
        t[4]->stride[t[4]->ndim - 1] != 1 || t[5]->stride[t[5]->ndim - 1] != 1 ||
        t[6]->stride[t[6]->ndim - 1] != 1) {
        return 0;
    }
    /* 12: need như ref; k, v có phần tử nên span >= 1 và need > 0. */
    if (p->span_k < 1 || p->span_v < 1) return 0;
    need = fdb_ws_need_f32(p->span_k, p->span_v, p->S, p->D);
    if (need == 0u) return 0;
    {
        uintptr_t wlo = (uintptr_t)ws;
        uintptr_t whi;
        if (ws == NULL || ws_bytes < need || wlo % (uintptr_t)MLL_WS_ALIGN != 0u ||
            need > UINTPTR_MAX - wlo) {
            return 0;
        }
        whi = wlo + need;
        *usable = ws_bytes;
        for (i = 0; i < 7; ++i) {
            if (mll_ranges_overlap(wlo, whi, lo[i], hi[i])) return 0;
            /* Không giao [wlo, whi) và không rỗng: nằm hẳn trước wlo hoặc từ
             * whi trở lên; chỉ tensor phía trên chặn được hàng đệm thêm. */
            if (lo[i] >= whi && lo[i] - wlo < *usable) *usable = (size_t)(lo[i] - wlo);
        }
    }
    return 1;
}

/* ---- Thân vector f32 ---- */

static float fdb_hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

/* <a, b> trên n phần tử liên tiếp: bốn bộ cộng 8 làn bằng FMA (khối 32),
 * rồi một bộ cộng cho khối 8, gộp theo thứ tự cố định, đuôi vô hướng theo d
 * tăng dần (nhân rồi cộng, không FMA). */
static float fdb_dot(const float *a, const float *b, int64_t n) {
    __m256 c0 = _mm256_setzero_ps();
    __m256 c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps();
    __m256 c3 = _mm256_setzero_ps();
    int64_t d = 0;
    float t;
    for (; d + 32 <= n; d += 32) {
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), c0);
        c1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 8), _mm256_loadu_ps(b + d + 8), c1);
        c2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 16), _mm256_loadu_ps(b + d + 16), c2);
        c3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d + 24), _mm256_loadu_ps(b + d + 24), c3);
    }
    for (; d + 8 <= n; d += 8) {
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + d), _mm256_loadu_ps(b + d), c0);
    }
    t = fdb_hsum8(_mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)));
    for (; d < n; ++d) {
        float pp = a[d] * b[d];
        t = t + pp;
    }
    return t;
}

/* y[d] = y[d] + a * x[d] trên n phần tử liên tiếp. */
static void fdb_axpy(float *y, float a, const float *x, int64_t n) {
    const __m256 va = _mm256_set1_ps(a);
    int64_t d = 0;
    for (; d + 8 <= n; d += 8) {
        _mm256_storeu_ps(y + d,
                         _mm256_fmadd_ps(va, _mm256_loadu_ps(x + d), _mm256_loadu_ps(y + d)));
    }
    for (; d < n; ++d) {
        float w = a * x[d];
        y[d] = y[d] + w;
    }
}

/* delta = sum_d g[d] * (a[d] / z): out[i,:] = a / z dựng lại như ref. */
static float fdb_delta(const float *g, const float *a, float z, int64_t n) {
    const __m256 vz = _mm256_set1_ps(z);
    __m256 c0 = _mm256_setzero_ps();
    int64_t d = 0;
    float t;
    for (; d + 8 <= n; d += 8) {
        __m256 outd = _mm256_div_ps(_mm256_loadu_ps(a + d), vz);
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(g + d), outd, c0);
    }
    t = fdb_hsum8(c0);
    for (; d < n; ++d) {
        float outd = a[d] / z;
        float term = g[d] * outd;
        t = t + term;
    }
    return t;
}

/* y[d] = y[d] + x[d] (bộ cộng hàng của grad_q cộng vào ô đích một lần). */
static void fdb_add_into(float *y, const float *x, int64_t n) {
    int64_t d = 0;
    for (; d + 8 <= n; d += 8) {
        _mm256_storeu_ps(y + d, _mm256_add_ps(_mm256_loadu_ps(y + d), _mm256_loadu_ps(x + d)));
    }
    for (; d < n; ++d) {
        y[d] = y[d] + x[d];
    }
}

/* 1 khi mọi phần tử hữu hạn. Gradient không hữu hạn thì kernel chạy lại bằng
 * ref (vì sao không viết lại biểu thức cho khớp được: xem nan_scan.h). Phải
 * chạy lại cả lời gọi, không riêng hàng i như chiều xuôi: mỗi ô grad_k, grad_v
 * cộng dồn qua mọi hàng, nên NaN còn lại tùy cả phép cộng giữa các hàng. */
static int fdb_finite(const float *x, int64_t n) {
    /* Phần không dấu của mẫu bit: inf là 0x7F800000, NaN lớn hơn. */
    const __m256i abs = _mm256_set1_epi32(0x7FFFFFFF);
    const __m256i vmax = _mm256_set1_epi32(0x7F7FFFFF);
    __m256i m0 = _mm256_setzero_si256();
    __m256i m1 = _mm256_setzero_si256();
    int bad;
    int64_t d = 0;
    for (; d + 16 <= n; d += 16) {
        __m256i x0 = _mm256_castps_si256(_mm256_loadu_ps(x + d));
        __m256i x1 = _mm256_castps_si256(_mm256_loadu_ps(x + d + 8));
        m0 = _mm256_max_epi32(m0, _mm256_and_si256(abs, x0));
        m1 = _mm256_max_epi32(m1, _mm256_and_si256(abs, x1));
    }
    bad = _mm256_movemask_epi8(_mm256_cmpgt_epi32(_mm256_max_epi32(m0, m1), vmax)) != 0;
    for (; d < n; ++d) bad |= !(fabsf(x[d]) <= FLT_MAX);
    return !bad;
}

static void fdb_zero(float *y, int64_t n) {
    int64_t d;
    for (d = 0; d < n; ++d) y[d] = 0.0f;
}

/* Số hàng i tối đa gom trong một khối khi workspace đủ rộng. */
#define FDB_ROWS 8

/* t[0] = fdb_dot(a0, b, n), t[1] = fdb_dot(a1, b, n), trùng bit: mỗi hàng giữ
 * đúng bốn bộ cộng và thứ tự của fdb_dot, b chỉ nạp một lần cho cả hai. */
static void fdb_dot2(const float *a0, const float *a1, const float *b, int64_t n, float *t) {
    __m256 c0 = _mm256_setzero_ps(), c1 = _mm256_setzero_ps();
    __m256 c2 = _mm256_setzero_ps(), c3 = _mm256_setzero_ps();
    __m256 e0 = _mm256_setzero_ps(), e1 = _mm256_setzero_ps();
    __m256 e2 = _mm256_setzero_ps(), e3 = _mm256_setzero_ps();
    int64_t d = 0;
    float t0, t1;

    for (; d + 32 <= n; d += 32) {
        const __m256 b0 = _mm256_loadu_ps(b + d), b1 = _mm256_loadu_ps(b + d + 8);
        const __m256 b2 = _mm256_loadu_ps(b + d + 16), b3 = _mm256_loadu_ps(b + d + 24);
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + d), b0, c0);
        e0 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + d), b0, e0);
        c1 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + d + 8), b1, c1);
        e1 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + d + 8), b1, e1);
        c2 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + d + 16), b2, c2);
        e2 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + d + 16), b2, e2);
        c3 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + d + 24), b3, c3);
        e3 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + d + 24), b3, e3);
    }
    for (; d + 8 <= n; d += 8) {
        const __m256 b0 = _mm256_loadu_ps(b + d);
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(a0 + d), b0, c0);
        e0 = _mm256_fmadd_ps(_mm256_loadu_ps(a1 + d), b0, e0);
    }
    t0 = fdb_hsum8(_mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)));
    t1 = fdb_hsum8(_mm256_add_ps(_mm256_add_ps(e0, e1), _mm256_add_ps(e2, e3)));
    for (; d < n; ++d) {
        float p0 = a0[d] * b[d];
        float p1 = a1[d] * b[d];
        t0 = t0 + p0;
        t1 = t1 + p1;
    }
    t[0] = t0;
    t[1] = t1;
}

/* y[d] cộng lần lượt c[t] * x[t][d], t = 0..m-1 (m là 4 hoặc 8): như m lần
 * fdb_axpy liên tiếp, nhưng y chỉ nạp và ghi một lần. */
static inline __attribute__((always_inline)) void fdb_axpym(float *y, const float *c,
                                                            const float *const *x, const int m,
                                                            int64_t n) {
    __m256 vc[FDB_ROWS];
    int64_t d = 0;
    int t;

    for (t = 0; t < m; ++t) vc[t] = _mm256_set1_ps(c[t]);
    for (; d + 8 <= n; d += 8) {
        __m256 acc = _mm256_loadu_ps(y + d);
        for (t = 0; t < m; ++t) acc = _mm256_fmadd_ps(vc[t], _mm256_loadu_ps(x[t] + d), acc);
        _mm256_storeu_ps(y + d, acc);
    }
    for (; d < n; ++d) {
        float acc = y[d];
        for (t = 0; t < m; ++t) {
            float w = c[t] * x[t][d];
            acc = acc + w;
        }
        y[d] = acc;
    }
}

/* y += c[t] * x[t] với t = 0..m-1 theo thứ tự, m bất kỳ. */
static void fdb_axpy_many(float *y, const float *c, const float *const *x, int64_t m, int64_t n) {
    for (; m >= 8; m -= 8, c += 8, x += 8) fdb_axpym(y, c, x, 8, n);
    if (m >= 4) {
        fdb_axpym(y, c, x, 4, n);
        m -= 4;
        c += 4;
        x += 4;
    }
    for (; m > 0; --m, ++c, ++x) fdb_axpy(y, c[0], x[0], n);
}

/* out[r] = fdb_dot(a[r], b, n) cho r = r0 .. r1 - 1. */
static void fdb_dots(const float *const *a, const float *b, int64_t n, int64_t r0, int64_t r1,
                     float *out) {
    int64_t r = r0;
    for (; r + 2 <= r1; r += 2) fdb_dot2(a[r], a[r + 1], b, n, out + r);
    if (r < r1) out[r] = fdb_dot(a[r], b, n);
}

/* Một khối hàng của một lát: kb, vb trỏ lát của k, v; akb, avb trỏ acc_k,
 * acc_v đã dời tới offset vật lý của lát đó. Hàng đệm r nằm tại
 * cache + r * row_floats: s_floats float cho điểm rồi D float cho bộ cộng. */
typedef struct {
    const float *qa, *kb, *vb, *goa;
    float *gqa, *akb, *avb, *cache;
    int64_t row_floats, s_floats, S, D, sq0, so0, sgq0, sk0, sv0;
    int32_t is_causal;
    float sc;
} fdb_slice;

/*
 * Các hàng ii .. ii + n - 1 (khuôn dab_row_f32 của ref, f32, chiều cuối liên
 * tiếp). Vòng j nằm ngoài vòng hàng để mỗi k[j], v[j], acc_k[j], acc_v[j] chỉ
 * đi qua bộ nhớ đệm một lần cho cả khối. Thứ tự cộng vào từng phần tử như khi
 * n = 1: theo j tăng trong một hàng, theo hàng tăng ở acc_k[j] và acc_v[j].
 * n > 1 đòi các hàng của k và của v rời nhau (xem fdb_block_rows).
 * Trả 0 khi grad_q của một hàng không hữu hạn.
 */
static int fdb_block(const fdb_slice *c, int64_t ii, int64_t n) {
    const int64_t D = c->D;
    const float *qs[FDB_ROWS];
    const float *gos[FDB_ROWS];
    float *cache[FDB_ROWS];
    int64_t seen[FDB_ROWS];
    float z[FDB_ROWS];
    float delta[FDB_ROWS];
    /* Hệ số grad_q của tối đa 4 j liên tiếp, chờ cộng một lượt. */
    float gk4[FDB_ROWS][4];
    const float *k4[4];
    int64_t last;
    int64_t first;
    int64_t j;
    int64_t r;

    for (r = 0; r < n; ++r) {
        qs[r] = c->qa + (ii + r) * c->sq0;
        gos[r] = c->goa + (ii + r) * c->so0;
        cache[r] = c->cache + r * c->row_floats;
        seen[r] = c->S;
        if (c->is_causal != 0 && ii + r + 1 < c->S) seen[r] = ii + r + 1;
    }
    last = seen[n - 1];
    /* seen không giảm theo r: các hàng còn dùng j là đoạn r = first .. n - 1.
     * s_j = sc * <q[i], k[j]> cho mọi j < seen. */
    for (j = 0, first = 0; j < last; ++j) {
        float t[FDB_ROWS];
        while (seen[first] <= j) ++first;
        fdb_dots(qs, c->kb + j * c->sk0, D, first, n, t);
        for (r = first; r < n; ++r) cache[r][j] = c->sc * t[r];
    }
    for (r = 0; r < n; ++r) {
        float *cache_s = cache[r];
        /* m theo đúng khuôn ref: s_0 rồi j tăng, NaN đầu tiên dừng vòng và làm
         * m NaN (ref không tính s_j sau điểm đó; ở đây có tính nhưng m NaN nên
         * mọi u, e của hàng đều NaN như ref). */
        float m = cache_s[0];
        float sum = 0.0f;
        for (j = 1; j < seen[r]; ++j) {
            float s = cache_s[j];
            if (s != s) {
                m = s;
                break;
            }
            if (s > m) m = s;
        }
        /* e_j = expf(s_j - m) tại chỗ, z cộng theo j tăng dần từ +0. */
        for (j = 0; j + 8 <= seen[r]; j += 8) {
            int t;
            _mm256_storeu_ps(cache_s + j, mll_expf8(_mm256_sub_ps(_mm256_loadu_ps(cache_s + j),
                                                                 _mm256_set1_ps(m))));
            for (t = 0; t < 8; ++t) sum = sum + cache_s[j + t];
        }
        for (; j < seen[r]; ++j) {
            float u = cache_s[j] - m;
            float e = expf(u);
            cache_s[j] = e;
            sum = sum + e;
        }
        z[r] = sum;
        fdb_zero(cache_s + c->s_floats, D);
    }
    /* out[i,:] dựng lại (a = sum_j e_j v_j), delta = <gO[i], a / z>. */
    for (r = 0; r < n; ++r) {
        float *cache_a = cache[r] + c->s_floats;
        for (j = 0; j + 4 <= seen[r]; j += 4) {
            const float *v4[4];
            int t;
            for (t = 0; t < 4; ++t) v4[t] = c->vb + (j + t) * c->sv0;
            fdb_axpym(cache_a, cache[r] + j, v4, 4, D);
        }
        for (; j < seen[r]; ++j) fdb_axpy(cache_a, cache[r][j], c->vb + j * c->sv0, D);
        delta[r] = fdb_delta(gos[r], cache_a, z[r], D);
        fdb_zero(cache_a, D);
    }
    /* Một lượt j tăng dần: cache_a thành bộ cộng hàng của grad_q, cộng theo
     * từng nhóm 4 j; acc_k[j], acc_v[j] nhận mọi hàng của khối một lượt. */
    for (j = 0, first = 0; j < last; ++j) {
        const float *vj = c->vb + j * c->sv0;
        const int64_t slot = j & 3;
        float dj[FDB_ROWS];
        float gk[FDB_ROWS];
        float pj[FDB_ROWS];

        while (seen[first] <= j) ++first;
        k4[slot] = c->kb + j * c->sk0;
        fdb_dots(gos, vj, D, first, n, dj);
        for (r = first; r < n; ++r) {
            float dsj;
            pj[r] = cache[r][j] / z[r];
            dsj = pj[r] * (dj[r] - delta[r]);
            gk[r] = dsj * c->sc;
            gk4[r][slot] = gk[r];
        }
        fdb_axpy_many(c->akb + j * c->sk0, gk + first, qs + first, n - first, D);
        fdb_axpy_many(c->avb + j * c->sv0, pj + first, gos + first, n - first, D);
        if (slot == 3 || j + 1 == last) {
            const int64_t base = j - slot;
            for (r = 0; r < n; ++r) {
                /* Hàng r dùng các j < seen[r] của nhóm này (có thể đã hết
                 * giữa nhóm nên không bắt đầu từ first). */
                int64_t m = seen[r] - base;
                if (m > slot + 1) m = slot + 1;
                if (m > 0) fdb_axpy_many(cache[r] + c->s_floats, gk4[r], k4, m, D);
            }
        }
    }
    for (r = 0; r < n; ++r) {
        float *gqi = c->gqa + (ii + r) * c->sgq0;
        fdb_add_into(gqi, cache[r] + c->s_floats, D);
        if (!fdb_finite(gqi, D)) return 0;
    }
    return 1;
}

/* Số hàng gom được trong ws_bytes (phần ws thân vector được ghi, *usable của
 * fdb_gate): rows hàng đệm chiếm need + (rows - 1) * row byte đầu. Gom đổi thứ
 * tự (hàng, j) nên chỉ an toàn khi hai j khác nhau không chung ô acc_k, acc_v
 * (k, v không broadcast theo hàng). */
static int64_t fdb_block_rows(const fdb_plan *p, size_t ws_bytes, int64_t sk0, int64_t sv0) {
    const size_t need = fdb_ws_need_f32(p->span_k, p->span_v, p->S, p->D);
    const size_t row = fdb_segment(p->S, sizeof(float)) + fdb_segment(p->D, sizeof(float));
    size_t extra;

    if (sk0 < p->D || sv0 < p->D || ws_bytes <= need) return 1;
    extra = (ws_bytes - need) / row;
    return extra >= FDB_ROWS - 1 ? FDB_ROWS : 1 + (int64_t)extra;
}

/* Số phần tử nếu t xếp đặc (hàng nối hàng, không khe), ngược lại -1. */
static int64_t fdb_dense_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t dd;
    for (dd = t->ndim - 1; dd >= 0; --dd) {
        if (t->shape[dd] != 1 && t->stride[dd] != n) return -1;
        n *= t->shape[dd];
    }
    return n;
}

/* Zero-fill mọi ô logic của t (f32, có phần tử) theo stride của nó (ref). */
static void fdb_zero_out(const mll_tensor *t) {
    float *base = (float *)t->data;
    const int64_t dense = fdb_dense_numel(t);
    int64_t idxz[MLL_MAX_DIMS];
    int64_t oz = 0;
    int32_t dd;
    if (dense >= 0) {
        memset(base, 0, (size_t)dense * sizeof(float));
        return;
    }
    for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idxz[dd] = 0;
    for (;;) {
        base[oz] = 0.0f;
        dd = t->ndim - 1;
        while (dd >= 0) {
            if (idxz[dd] + 1 < t->shape[dd]) {
                idxz[dd] += 1;
                oz += t->stride[dd];
                break;
            }
            oz -= t->stride[dd] * idxz[dd];
            idxz[dd] = 0;
            --dd;
        }
        if (dd < 0) break;
    }
}

/* Ghi out (grad_k/grad_v, f32, có phần tử) từ accumulator: duyệt chỉ số
 * logic, đọc acc tại offset vật lý theo stride của src (k/v), ghi tại offset
 * của out — đúng vòng ghi của ref. */
static void fdb_scatter(const mll_tensor *out, const mll_tensor *src, const float *acc) {
    float *base = (float *)out->data;
    int64_t idxz[MLL_MAX_DIMS];
    int64_t oz = 0;
    int64_t oa;
    int32_t dd;
    const int64_t dense = fdb_dense_numel(out);
    int same = dense >= 0;
    for (dd = 0; same && dd < out->ndim; ++dd) same = src->stride[dd] == out->stride[dd];
    if (same) {
        memcpy(base, acc, (size_t)dense * sizeof(float));
        return;
    }
    for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idxz[dd] = 0;
    for (;;) {
        oa = 0;
        for (dd = 0; dd < out->ndim; ++dd) oa += idxz[dd] * src->stride[dd];
        base[oz] = acc[oa];
        dd = out->ndim - 1;
        while (dd >= 0) {
            if (idxz[dd] + 1 < out->shape[dd]) {
                idxz[dd] += 1;
                oz += out->stride[dd];
                break;
            }
            oz -= out->stride[dd] * idxz[dd];
            idxz[dd] = 0;
            --dd;
        }
        if (dd < 0) break;
    }
}

/* Bước 13 của ref cho f32 trên thân vector; chỉ gọi sau fdb_gate = 1. Trả 0
 * khi có gradient không hữu hạn: ws và ba gradient đang dở, caller phải chạy
 * lại bằng ref (ref ghi mới toàn bộ). Đầu vào không bị chạm. */
static int fdb_run(const fdb_plan *p, const mll_tensor **t, int32_t is_causal, void *ws,
                    size_t ws_bytes) {
    const mll_tensor *gq = t[0];
    const mll_tensor *gk = t[1];
    const mll_tensor *gv = t[2];
    const mll_tensor *go = t[3];
    const mll_tensor *qq = t[4];
    const mll_tensor *kk = t[5];
    const mll_tensor *vv = t[6];
    const size_t seg_k = fdb_segment(p->span_k, sizeof(float));
    const size_t seg_v = fdb_segment(p->span_v, sizeof(float));
    const size_t seg_s = fdb_segment(p->S, sizeof(float));
    unsigned char *wsb = (unsigned char *)ws;
    float *acc_k = (float *)wsb;
    float *acc_v = (float *)(wsb + seg_k);
    float *cache_s = (float *)(wsb + seg_k + seg_v);
    const float scf = (float)p->scale;
    const int64_t sq0 = qq->stride[qq->ndim - 2];
    const int64_t sk0 = kk->stride[kk->ndim - 2];
    const int64_t sv0 = vv->stride[vv->ndim - 2];
    const int64_t so0 = go->stride[go->ndim - 2];
    const int64_t sgq0 = gq->stride[gq->ndim - 2];
    const int64_t rows = fdb_block_rows(p, ws_bytes, sk0, sv0);
    fdb_slice c;
    int64_t idx[MLL_MAX_DIMS];
    int64_t qo = 0, ko = 0, vo = 0, oo = 0, gqo = 0;
    int64_t flat;
    int32_t d;

    fdb_zero(acc_k, p->span_k);
    fdb_zero(acc_v, p->span_v);
    fdb_zero_out(gq);
    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    c.cache = cache_s;
    c.s_floats = (int64_t)(seg_s / sizeof(float));
    c.row_floats = (int64_t)((seg_s + fdb_segment(p->D, sizeof(float))) / sizeof(float));
    c.S = p->S;
    c.D = p->D;
    c.sq0 = sq0;
    c.so0 = so0;
    c.sgq0 = sgq0;
    c.sk0 = sk0;
    c.sv0 = sv0;
    c.is_causal = is_causal;
    c.sc = scf;
    for (flat = 0; flat < p->batch_numel; ++flat) {
        int64_t ii;
        c.qa = (const float *)qq->data + qo;
        c.kb = (const float *)kk->data + ko;
        c.vb = (const float *)vv->data + vo;
        c.goa = (const float *)go->data + oo;
        c.gqa = (float *)gq->data + gqo;
        c.akb = acc_k + ko;
        c.avb = acc_v + vo;
        for (ii = 0; ii < p->L; ii += rows) {
            if (!fdb_block(&c, ii, p->L - ii < rows ? p->L - ii : rows)) return 0;
        }
        d = p->batch_ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < p->batch_shape[d]) {
                idx[d] += 1;
                qo += p->sq_batch[d];
                ko += p->sk_batch[d];
                vo += p->sv_batch[d];
                oo += p->so_batch[d];
                gqo += p->sgq_batch[d];
                break;
            }
            qo -= p->sq_batch[d] * idx[d];
            ko -= p->sk_batch[d] * idx[d];
            vo -= p->sv_batch[d] * idx[d];
            oo -= p->so_batch[d] * idx[d];
            gqo -= p->sgq_batch[d] * idx[d];
            idx[d] = 0;
            --d;
        }
    }
    if (!fdb_finite(acc_k, p->span_k) || !fdb_finite(acc_v, p->span_v)) return 0;
    fdb_scatter(gk, kk, acc_k);
    fdb_scatter(gv, vv, acc_v);
    return 1;
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_dense_attention_backward_avx2_workspace(const mll_tensor *grad_q,
                                                           const mll_tensor *grad_k,
                                                           const mll_tensor *grad_v,
                                                           const mll_tensor *grad_out,
                                                           const mll_tensor *q,
                                                           const mll_tensor *k,
                                                           const mll_tensor *v) {
    /* Cổng của kernel chỉ đòi need của ref (bố cục f32 của ref là hàng đệm đầu
     * tiên); ở đây xin thêm FDB_ROWS - 1 hàng đệm để thân vector gom hàng. */
    const size_t base =
        mll_dense_attention_backward_workspace(grad_q, grad_k, grad_v, grad_out, q, k, v);
    fdb_plan p;
    size_t extra;

    if (base == 0u || grad_q == NULL || grad_k == NULL || grad_v == NULL || grad_out == NULL ||
        q == NULL || k == NULL || v == NULL) {
        return base;
    }
    if (fdb_plan_shape(grad_q, grad_k, grad_v, grad_out, q, k, v, 1.0, &p) != MLL_OK ||
        p.dtype != MLL_F32 || p.S < 1 || p.D < 1) {
        return base;
    }
    extra = fdb_segment(p.S, sizeof(float)) + fdb_segment(p.D, sizeof(float));
    if (extra > (SIZE_MAX - base) / (FDB_ROWS - 1)) return base;
    return base + (FDB_ROWS - 1) * extra;
}

MLL_API mll_status mll_dense_attention_backward_avx2(const mll_tensor *grad_q,
                                                     const mll_tensor *grad_k,
                                                     const mll_tensor *grad_v,
                                                     const mll_tensor *grad_out,
                                                     const mll_tensor *q, const mll_tensor *k,
                                                     const mll_tensor *v, double scale,
                                                     int32_t is_causal, void *ws,
                                                     size_t ws_bytes) {
    mll_tensor snaps[7];
    const mll_tensor *in[7] = {grad_q, grad_k, grad_v, grad_out, q, k, v};
    const mll_tensor *t[7];
    fdb_plan p;
    size_t usable = 0;
    int i;

    for (i = 0; i < 7; ++i) {
        if (in[i] != NULL) {
            snaps[i] = *in[i];
            t[i] = &snaps[i];
        } else {
            t[i] = NULL;
        }
    }
    if (!fdb_gate(t, scale, ws, ws_bytes, &p, &usable) || !fdb_run(&p, t, is_causal, ws, usable)) {
        /* Ngoài phạm vi thân vector hoặc mô tả lỗi: ref quyết định mã và
         * byte ghi, trên đúng các bản chụp mà cổng đã xem. Gradient không hữu
         * hạn: ref tính lại từ đầu trong cùng ws (cổng đã đòi đủ need của ref). */
        return mll_dense_attention_backward(t[0], t[1], t[2], t[3], t[4], t[5], t[6], scale,
                                            is_causal, ws, ws_bytes);
    }
    return MLL_OK;
}

/*
 * dense_attention.c: mll_dense_attention. Phạm vi, công thức, thứ
 * tự kiểm và mã lỗi: dense_attention.h. Khung kiểm chép từ softmax.c /
 * paged_attention.h thành static ở đây. Chỉ gọi libm (expf, exp); không
 * cấp phát động, không VLA, không biến toàn cục hay static ghi được.
 */
#include "dense_attention.h"
#include "attention_sse.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "dense_attention.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "dense_attention.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "dense_attention.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "dense_attention.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "dense_attention.c needs IEEE 754 binary32 float and binary64 double"
#endif

/*
 * Kế hoạch duyệt theo lát batch đã broadcast. batch_* là số chiều batch
 * của out (= max(batch của q, batch của k)) và stride hiệu dụng của từng
 * chiều batch (0 cho chiều vắng mặt/broadcast). Các chiều cuối L, S, D và
 * stride lát của q/k/v/out được suy trực tiếp từ descriptor tại điểm gọi.
 */
typedef struct da_plan {
    int32_t dtype;
    int32_t batch_ndim;
    int64_t batch_shape[MLL_MAX_DIMS];
    int64_t sq_batch[MLL_MAX_DIMS];
    int64_t sk_batch[MLL_MAX_DIMS];
    int64_t sv_batch[MLL_MAX_DIMS];
    int64_t so_batch[MLL_MAX_DIMS];
    int64_t batch_numel;
    int64_t L;
    int64_t S;
    int64_t D;
    size_t elem;
    double scale; /* đã đổi sang kiểu tính ở bước ghi: f64 giữ nguyên, f32-kind ở float */
} da_plan;

/* ---- Đọc/ghi một phần tử ở kiểu tính ---- */

/* Đọc phần tử ở offset (phần tử, theo stride lát đã cộng bởi caller) cho f64. */
static inline double da_load_f64(const double *base, int64_t off) {
    return base[off];
}

/* Đọc phần tử cho f32/bf16/f16, nâng chính xác lên f32. */
static float da_load_f32(int32_t dtype, const void *base, int64_t off) {
    if (dtype == MLL_F32) {
        return ((const float *)base)[off];
    }
    if (dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)base)[off]);
    }
    return mll_f16_to_f32(((const uint16_t *)base)[off]);
}

/* Ghi một phần tử f64. */
static inline void da_store_f64(double *base, int64_t off, double y) {
    base[off] = y;
}

/* Ghi một phần tử f32-kind; bf16/f16 làm tròn RNE đúng một lần. */
static void da_store_f32(int32_t dtype, void *base, int64_t off, float y) {
    if (dtype == MLL_F32) {
        ((float *)base)[off] = y;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)base)[off] = mll_f32_to_bf16(y);
    } else {
        ((uint16_t *)base)[off] = mll_f32_to_f16(y);
    }
}

/*
 * Một hàng truy vấn của một lát: tính điểm cho j được nhìn, softmax ổn
 * định, rồi kết hợp V. `qa`, `kb`, `vb`, `ob` là con trỏ phần tử đầu của
 * lát (đã cộng offset batch, đã kiểm nằm trong span của tensor). Stride
 * lát theo phần tử: sq0/sq1 cho q (hàng/query, chiều đầu), sk0/sk1 cho k,
 * sv0/sv1 cho v, so0/so1 cho out. mask_limit là số khóa đầu được nhìn
 * (đã áp causal): j chạy 0..mask_limit-1.
 */
static void da_row_f64(const double *qa, const double *kb, const double *vb, double *ob,
                       int64_t L, int64_t Sseen, int64_t D,
                       int64_t sq0, int64_t sq1, int64_t sk0, int64_t sk1,
                       int64_t sv0, int64_t sv1, int64_t so0, int64_t so1,
                       double sc, int64_t i) {
    double m;
    double z = 0.0;
    int64_t j;
    int64_t d;

    if (Sseen == 0) {
        for (d = 0; d < D; ++d) ob[i * so0 + d * so1] = 0.0;
        return;
    }
    /* Bước 2: max trên các điểm đã tính; NaN dừng vòng như softmax.h. */
    {
        double t = 0.0;
        double p = qa[i * sq0 + 0 * sq1] * kb[0 * sk0 + 0 * sk1];
        t = t + p;
        for (d = 1; d < D; ++d) {
            double pp = qa[i * sq0 + d * sq1] * kb[0 * sk0 + d * sk1];
            t = t + pp;
        }
        m = sc * t;
    }
    for (j = 1; j < Sseen; ++j) {
        double t = 0.0;
        double s;
        for (d = 0; d < D; ++d) {
            double p = qa[i * sq0 + d * sq1] * kb[j * sk0 + d * sk1];
            t = t + p;
        }
        s = sc * t;
        if (s != s) {
            m = s;
            break;
        }
        if (s > m) m = s;
    }
    /* Bước 3-4 gộp: một vòng theo j tăng dần tính dot lần 2 và exp
     * duy nhất cho mỗi (i, j); bộ cộng a_d nằm ngay trong hàng out. Thứ tự
     * cộng của dot (d tăng), z (j tăng) và từng a_d (j tăng từ +0.0) giữ
     * nguyên như khi d là vòng ngoài nên bit-identical; không bỏ qua PV khi z NaN. */
    for (d = 0; d < D; ++d) ob[i * so0 + d * so1] = 0.0;
    for (j = 0; j < Sseen; ++j) {
        double t = 0.0;
        double s;
        double u;
        double e;
        for (d = 0; d < D; ++d) {
            double p = qa[i * sq0 + d * sq1] * kb[j * sk0 + d * sk1];
            t = t + p;
        }
        s = sc * t;
        u = s - m;
        e = exp(u);
        z = z + e;
        for (d = 0; d < D; ++d) {
            double w = e * vb[j * sv0 + d * sv1];
            double a = ob[i * so0 + d * so1];
            double na = a + w;
            ob[i * so0 + d * so1] = na;
        }
    }
    for (d = 0; d < D; ++d) {
        double a = ob[i * so0 + d * so1];
        double y = a / z;
        ob[i * so0 + d * so1] = y;
    }
    (void)L;
    (void)Sseen;
}

#if defined(__SSE2__)
/* da_row_f32 cho f32 liền khối theo chiều D, trùng bit (xem attention_sse.h). */
static void da_row_f32_sse(const float *qi, const float *k, const float *v, float *oi,
                           int64_t Sseen, int64_t D, int64_t sk0, int64_t sv0, float sc) {
    float s4[4];
    float m = 0.0f;
    float z = 0.0f;
    int64_t j;
    int64_t l;
    int64_t d;
    int stop = 0;

    /* Max, dừng ở NaN đầu tiên từ j = 1. */
    for (j = 0; j < Sseen && !stop; j += 4) {
        int64_t n = Sseen - j < 4 ? Sseen - j : 4;
        if (n == 4) {
            _mm_storeu_ps(s4, _mm_mul_ps(_mm_set1_ps(sc), mll_att_dot4(qi, k + j * sk0, sk0, D)));
        } else {
            for (l = 0; l < n; ++l) s4[l] = sc * mll_att_dot1(qi, k + (j + l) * sk0, D);
        }
        for (l = 0; l < n && !stop; ++l) {
            float s = s4[l];
            if (j + l == 0) {
                m = s;
            } else if (s != s) {
                m = s;
                stop = 1;
            } else if (s > m) {
                m = s;
            }
        }
    }
    for (d = 0; d < D; ++d) oi[d] = 0.0f;
    for (j = 0; j < Sseen; j += 4) {
        int64_t n = Sseen - j < 4 ? Sseen - j : 4;
        if (n == 4) {
            _mm_storeu_ps(s4, _mm_mul_ps(_mm_set1_ps(sc), mll_att_dot4(qi, k + j * sk0, sk0, D)));
        } else {
            for (l = 0; l < n; ++l) s4[l] = sc * mll_att_dot1(qi, k + (j + l) * sk0, D);
        }
        for (l = 0; l < n; ++l) {
            float u = s4[l] - m;
            float e = expf(u);
            z = z + e;
            mll_att_axpy(oi, e, v + (j + l) * sv0, D);
        }
    }
    for (d = 0; d < D; ++d) oi[d] = oi[d] / z;
}
#endif

static void da_row_f32(int32_t dtype, const void *qa, const void *kb, const void *vb,
                       void *ob, int64_t L, int64_t Sseen, int64_t D,
                       int64_t sq0, int64_t sq1, int64_t sk0, int64_t sk1,
                       int64_t sv0, int64_t sv1, int64_t so0, int64_t so1,
                       float sc, int64_t i) {
    float m;
    float z = 0.0f;
    int64_t j;
    int64_t d;

    (void)L;
    if (Sseen == 0) {
        for (d = 0; d < D; ++d) da_store_f32(dtype, ob, i * so0 + d * so1, 0.0f);
        return;
    }
#if defined(__SSE2__)
    if (dtype == MLL_F32 && sq1 == 1 && sk1 == 1 && sv1 == 1 && so1 == 1) {
        da_row_f32_sse((const float *)qa + i * sq0, (const float *)kb, (const float *)vb,
                       (float *)ob + i * so0, Sseen, D, sk0, sv0, sc);
        return;
    }
#endif
    {
        float t = 0.0f;
        float p = da_load_f32(dtype, qa, i * sq0) * da_load_f32(dtype, kb, 0);
        t = t + p;
        for (d = 1; d < D; ++d) {
            float pp = da_load_f32(dtype, qa, i * sq0 + d * sq1) *
                       da_load_f32(dtype, kb, d * sk1);
            t = t + pp;
        }
        m = sc * t;
    }
    for (j = 1; j < Sseen; ++j) {
        float t = 0.0f;
        float s;
        for (d = 0; d < D; ++d) {
            float p = da_load_f32(dtype, qa, i * sq0 + d * sq1) *
                      da_load_f32(dtype, kb, j * sk0 + d * sk1);
            t = t + p;
        }
        s = sc * t;
        if (s != s) {
            m = s;
            break;
        }
        if (s > m) m = s;
    }
    /* Bước 3-4 gộp: một vòng theo j tăng dần tính dot lần 2 và exp
     * duy nhất cho mỗi (i, j). f32: bộ cộng a_d nằm ngay trong hàng out.
     * bf16/f16: hàng out lưu 2-byte làm tròn khi ghi nên bộ cộng f32 nằm
     * trong tile ngăn xếp cố định 64 phần tử theo d, lượt z gộp vào tile
     * đầu; mỗi tile tính lại dot/exp một lần cho tile đó. Thứ tự cộng
     * của dot (d tăng), z (j tăng) và từng a_d (j tăng từ +0.0) giữ nguyên
     * như khi d là vòng ngoài nên bit-identical; không bỏ qua PV khi z NaN. */
    if (dtype == MLL_F32) {
        for (d = 0; d < D; ++d) da_store_f32(dtype, ob, i * so0 + d * so1, 0.0f);
        for (j = 0; j < Sseen; ++j) {
            float t = 0.0f;
            float s;
            float u;
            float e;
            for (d = 0; d < D; ++d) {
                float p = da_load_f32(dtype, qa, i * sq0 + d * sq1) *
                          da_load_f32(dtype, kb, j * sk0 + d * sk1);
                t = t + p;
            }
            s = sc * t;
            u = s - m;
            e = expf(u);
            z = z + e;
            for (d = 0; d < D; ++d) {
                float w = e * da_load_f32(dtype, vb, j * sv0 + d * sv1);
                float a = da_load_f32(dtype, ob, i * so0 + d * so1);
                float na = a + w;
                da_store_f32(dtype, ob, i * so0 + d * so1, na);
            }
        }
        for (d = 0; d < D; ++d) {
            float a = da_load_f32(dtype, ob, i * so0 + d * so1);
            float y = a / z;
            da_store_f32(dtype, ob, i * so0 + d * so1, y);
        }
        return;
    }
    {
        float tile[64];
        int64_t d0;
        for (d0 = 0; d0 < D; d0 += 64) {
            int64_t tn = D - d0 < 64 ? D - d0 : 64;
            int64_t k;
            for (k = 0; k < tn; ++k) tile[k] = 0.0f;
            for (j = 0; j < Sseen; ++j) {
                float t = 0.0f;
                float s;
                float u;
                float e;
                for (d = 0; d < D; ++d) {
                    float p = da_load_f32(dtype, qa, i * sq0 + d * sq1) *
                              da_load_f32(dtype, kb, j * sk0 + d * sk1);
                    t = t + p;
                }
                s = sc * t;
                u = s - m;
                e = expf(u);
                if (d0 == 0) z = z + e;
                for (k = 0; k < tn; ++k) {
                    float w = e * da_load_f32(dtype, vb, j * sv0 + (d0 + k) * sv1);
                    float a = tile[k];
                    float na = a + w;
                    tile[k] = na;
                }
            }
            for (k = 0; k < tn; ++k) {
                float y = tile[k] / z;
                da_store_f32(dtype, ob, i * so0 + (d0 + k) * so1, y);
            }
        }
    }
}

/* ---- Kiểm ---- */

/* Kích thước chiều d (đánh số theo nd chiều của tensor đích đã chuẩn hoá). */
static int64_t da_dim_at(const int64_t *shape, int32_t ndim, int32_t target_ndim,
                         int32_t dim) {
    int32_t shift = target_ndim - ndim;
    if (dim < shift) {
        return 1;
    }
    return shape[dim - shift];
}

/* Stride hiệu dụng của chiều batch `dim` (đếm từ trái trong target_ndim
 * chiều đã chuẩn hoá): chiều vắng mặt hoặc chiều gốc bằng 1 trong khi
 * đích > 1 đều có stride 0. */
static int64_t da_batch_stride(const mll_tensor *t, int32_t target_ndim, int32_t dim,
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

static int da_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1
                                                                                          : 0;
}

/* Bước 1-5: descriptor đã chụp, dtype, scale, shape/broadcast. */
static mll_status da_plan_shape(const mll_tensor *out, const mll_tensor *q,
                                const mll_tensor *k, const mll_tensor *v, double scale,
                                da_plan *p) {
    mll_status st;
    int32_t d;
    int32_t out_batch_ndim;
    int64_t batch_numel;

    memset(p, 0, sizeof *p);
    st = mll_tensor_check(out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(q);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(k);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(v);
    if (st != MLL_OK) return st;

    /* 2: dtype */
    if (q->dtype != out->dtype || k->dtype != out->dtype || v->dtype != out->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3: chỉ bốn dtype số thực */
    if (!da_supported(out->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4: scale — chỉ chặn giá trị hữu hạn vượt FLT_MAX cho kiểu tính float.
     * NaN (as != as) và ±inf (as == INFINITY) đều hợp lệ và lan truyền. */
    if (out->dtype != MLL_F64) {
        double as = scale < 0.0 ? -scale : scale;
        if (as == as && as != (double)INFINITY && as > (double)FLT_MAX) {
            return MLL_E_ARG;
        }
    }

    /* 5: shape */
    if (q->ndim < 2 || k->ndim < 2 || v->ndim < 2 || out->ndim < 2) {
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
            const int64_t dq = da_dim_at(q->shape, q->ndim, out_batch_ndim + 2, bd);
            const int64_t dk = da_dim_at(k->shape, k->ndim, out_batch_ndim + 2, bd);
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
        if (out->ndim != exp_ndim) {
            return MLL_E_SHAPE;
        }
        for (bd = 0; bd < exp_ndim; ++bd) {
            if (out->shape[bd] != expected[bd]) {
                return MLL_E_SHAPE;
            }
        }
        for (bd = 0; bd < out_batch_ndim; ++bd) {
            p->sq_batch[bd] = da_batch_stride(q, out_batch_ndim + 2, bd, p->batch_shape[bd]);
            p->sk_batch[bd] = da_batch_stride(k, out_batch_ndim + 2, bd, p->batch_shape[bd]);
            p->sv_batch[bd] = da_batch_stride(v, out_batch_ndim + 2, bd, p->batch_shape[bd]);
            p->so_batch[bd] = out->stride[bd];
        }
        p->dtype = out->dtype;
        p->batch_ndim = out_batch_ndim;
        p->batch_numel = batch_numel;
        p->L = L;
        p->S = S;
        p->D = Dq;
        p->elem = mll_dtype_size(out->dtype);
        p->scale = scale;
        return MLL_OK;
    }
}

/* Bước 10: chép điều kiện lồng nhau của binary.h (out không tự chồng). */
static mll_status da_check_out_layout(const mll_tensor *out) {
    int64_t st[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (out->ndim < 0 || out->ndim > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT;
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
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

static int da_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

MLL_API size_t mll_dense_attention_workspace(const mll_tensor *out, const mll_tensor *q,
                                             const mll_tensor *k, const mll_tensor *v) {
    (void)out;
    (void)q;
    (void)k;
    (void)v;
    return 0;
}

/*
 * Bản chụp descriptor: chép cả struct vào bản chụp cục
 * bộ trước mọi kiểm khác. src NULL thì trả NULL để bước 1 trả MLL_E_ARG
 * đúng thứ tự out, q, k, v.
 */
static const mll_tensor *da_snapshot(const mll_tensor *src, mll_tensor *dst) {
    if (src == NULL) return NULL;
    *dst = *src;
    return dst;
}

MLL_API mll_status mll_dense_attention(const mll_tensor *out, const mll_tensor *q,
                                       const mll_tensor *k, const mll_tensor *v, double scale,
                                       int32_t is_causal, void *ws, size_t ws_bytes) {
    mll_tensor out_snap, q_snap, k_snap, v_snap;
    da_plan p;
    mll_status st;
    uintptr_t olo = 0, qlo = 0, klo = 0, vlo = 0;
    uintptr_t ohi = 0, qhi = 0, khi = 0, vhi = 0;
    int64_t idx[MLL_MAX_DIMS];
    int64_t qo = 0, ko = 0, vo = 0, oo = 0;
    int64_t flat;
    int32_t d;
    int64_t sq0, sq1, sk0, sk1, sv0, sv1, so0, so1;

    (void)ws;
    (void)ws_bytes;

    out = da_snapshot(out, &out_snap);
    q = da_snapshot(q, &q_snap);
    k = da_snapshot(k, &k_snap);
    v = da_snapshot(v, &v_snap);

    st = da_plan_shape(out, q, k, v, scale, &p);
    if (st != MLL_OK) return st;
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /* k/v khi S = 0 không bao giờ được đọc (không khóa nào được nhìn),
     * nên data NULL của chúng hợp lệ; q vẫn được truy cập về mặt hình
     * dạng nhưng hàng không có khóa nào thì kernel ghi +0 mà không đọc
     * q, nên data NULL của q khi S = 0 cũng hợp lệ. out luôn phải có
     * data vì numel(out) > 0 ở điểm này. */
    if (out->data == NULL) {
        return MLL_E_ARG;
    }
    if (p.S != 0 && (q->data == NULL || k->data == NULL || v->data == NULL)) {
        return MLL_E_ARG;
    }
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(q, &qlo, &qhi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(k, &klo, &khi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(v, &vlo, &vhi);
    if (st != MLL_OK) return st;
    if (mll_ranges_overlap(olo, ohi, qlo, qhi) || mll_ranges_overlap(olo, ohi, klo, khi) ||
        mll_ranges_overlap(olo, ohi, vlo, vhi)) {
        return MLL_E_ALIAS;
    }
    st = da_check_out_layout(out);
    if (st != MLL_OK) return st;
    if (da_misaligned(out) || da_misaligned(q) || da_misaligned(k) || da_misaligned(v)) {
        return MLL_E_LAYOUT;
    }

    /* Stride lát của q/k/v/out: hai chiều cuối của từng tensor gốc. */
    sq0 = q->stride[q->ndim - 2];
    sq1 = q->stride[q->ndim - 1];
    sk0 = k->stride[k->ndim - 2];
    sk1 = k->stride[k->ndim - 1];
    sv0 = v->stride[v->ndim - 2];
    sv1 = v->stride[v->ndim - 1];
    so0 = out->stride[out->ndim - 2];
    so1 = out->stride[out->ndim - 1];

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < p.batch_numel; ++flat) {
        const unsigned char *qa = (const unsigned char *)q->data + (size_t)qo * p.elem;
        const unsigned char *kb = (const unsigned char *)k->data + (size_t)ko * p.elem;
        const unsigned char *vb = (const unsigned char *)v->data + (size_t)vo * p.elem;
        unsigned char *ob = (unsigned char *)out->data + (size_t)oo * p.elem;
        int64_t i;
        for (i = 0; i < p.L; ++i) {
            int64_t seen;
            if (is_causal != 0) {
                /* Căn góc trên-trái: query i thấy j < min(S, i+1). */
                int64_t lim = i + 1;
                seen = lim > p.S ? p.S : lim;
            } else {
                seen = p.S;
            }
            if (p.dtype == MLL_F64) {
                da_row_f64((const double *)qa, (const double *)kb, (const double *)vb,
                           (double *)ob, p.L, seen, p.D, sq0, sq1, sk0, sk1, sv0, sv1, so0,
                           so1, p.scale, i);
            } else {
                da_row_f32(p.dtype, qa, kb, vb, ob, p.L, seen, p.D, sq0, sq1, sk0, sk1,
                           sv0, sv1, so0, so1, (float)p.scale, i);
            }
        }
        d = p.batch_ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < p.batch_shape[d]) {
                idx[d] += 1;
                qo += p.sq_batch[d];
                ko += p.sk_batch[d];
                vo += p.sv_batch[d];
                oo += p.so_batch[d];
                break;
            }
            qo -= p.sq_batch[d] * idx[d];
            ko -= p.sk_batch[d] * idx[d];
            vo -= p.sv_batch[d] * idx[d];
            oo -= p.so_batch[d] * idx[d];
            idx[d] = 0;
            --d;
        }
    }
    return MLL_OK;
}

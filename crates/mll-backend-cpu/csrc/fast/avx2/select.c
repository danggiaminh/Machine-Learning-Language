/*
 * fast/avx2/select.c: mll_argmax_avx2 / mll_topk_avx2 — đường nhanh AVX2 của
 * g5/select.c. Cùng thứ tự kiểm và mã lỗi (thân kiểm chép nguyên văn).
 * Chỉ argmax trên tensor phẳng contiguous dùng quét khối vec8 để thu hẹp
 * cực đại theo khối; quyết định cuối theo đúng sel_better_* (NaN thắng,
 * hòa theo chỉ số nhỏ nhất) nên thứ hạng không đổi. Topk và mọi bố cục
 * khác giữ thân scalar nguyên văn của ref. Workspace vẫn 0.
 */
#include "g5/select.h"

#include <float.h>
#include <math.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/avx2/select.c needs AVX2+FMA (__AVX2__ and __FMA__)"
#endif
#if defined(__FAST_MATH__)
#error "fast/avx2/select.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/avx2/select.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/avx2/select.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/avx2/select.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/avx2/select.c needs IEEE 754 binary32 float and binary64 double"
#endif

enum { SEL_ARGMAX = 0, SEL_TOPK = 1 };

/* ---- Thứ hạng: NaN thắng; hòa thì chỉ số nhỏ hơn thắng ---- */

static int sel_is_nan_f64(double v) { return v != v; }
static int sel_is_nan_f32(float v) { return v != v; }

/* 1 nếu phần tử tại (v, idx) thắng (best_v, best_idx) theo thứ hạng của header. */
static int sel_better_f64(double v, int64_t idx, double best_v, int64_t best_idx) {
    int v_nan = sel_is_nan_f64(v);
    int b_nan = sel_is_nan_f64(best_v);
    if (v_nan && !b_nan) {
        return 1;
    }
    if (!v_nan && b_nan) {
        return 0;
    }
    if (v_nan && b_nan) {
        return idx < best_idx;
    }
    if (v > best_v) {
        return 1;
    }
    if (v < best_v) {
        return 0;
    }
    return idx < best_idx; /* bằng nhau kể cả -0/+0 */
}

static int sel_better_f32(float v, int64_t idx, float best_v, int64_t best_idx) {
    int v_nan = sel_is_nan_f32(v);
    int b_nan = sel_is_nan_f32(best_v);
    if (v_nan && !b_nan) {
        return 1;
    }
    if (!v_nan && b_nan) {
        return 0;
    }
    if (v_nan && b_nan) {
        return idx < best_idx;
    }
    if (v > best_v) {
        return 1;
    }
    if (v < best_v) {
        return 0;
    }
    return idx < best_idx;
}

/* So phần tử nguyên theo giá trị thật (không đổi dấu tràn): a thắng b khi a>b,
 * hoặc bằng nhau và idx nhỏ hơn. */
static int sel_better_i64(int64_t v, int64_t idx, int64_t best_v, int64_t best_idx) {
    if (v > best_v) {
        return 1;
    }
    if (v < best_v) {
        return 0;
    }
    return idx < best_idx;
}

/* ---- Đọc phần tử theo dtype ---- */

static double sel_load_f64(const mll_tensor *t, int64_t off) {
    return ((const double *)t->data)[off];
}

static float sel_load_f32kind(const mll_tensor *t, int64_t off) {
    if (t->dtype == MLL_F32) {
        return ((const float *)t->data)[off];
    }
    if (t->dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)t->data)[off]);
    }
    return mll_f16_to_f32(((const uint16_t *)t->data)[off]);
}

static int64_t sel_load_int(const mll_tensor *t, int64_t off) {
    if (t->dtype == MLL_I64) {
        uint64_t u = ((const uint64_t *)t->data)[off];
        if (u <= (uint64_t)INT64_MAX) {
            return (int64_t)u;
        }
        return -1 - (int64_t)(UINT64_MAX - u);
    }
    if (t->dtype == MLL_I32) {
        uint32_t u = ((const uint32_t *)t->data)[off];
        if (u <= (uint32_t)INT32_MAX) {
            return (int32_t)u;
        }
        return -1 - (int32_t)(UINT32_MAX - u);
    }
    /* MLL_I8 */
    {
        uint8_t u = ((const uint8_t *)t->data)[off];
        if (u <= (uint8_t)INT8_MAX) {
            return (int32_t)u;
        }
        return -1 - (int32_t)(UINT8_MAX - u);
    }
}

static void sel_store_i64(void *p, int64_t off, int64_t v) {
    ((uint64_t *)p)[off] = (uint64_t)v;
}

static void sel_store_value(int32_t dtype, void *p, int64_t off, double v64, float v32,
                            int64_t vint) {
    if (dtype == MLL_F64) {
        ((double *)p)[off] = v64;
    } else if (dtype == MLL_F32) {
        ((float *)p)[off] = v32;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[off] = mll_f32_to_bf16(v32);
    } else if (dtype == MLL_F16) {
        ((uint16_t *)p)[off] = mll_f32_to_f16(v32);
    } else if (dtype == MLL_I64) {
        ((uint64_t *)p)[off] = (uint64_t)vint;
    } else if (dtype == MLL_I32) {
        ((uint32_t *)p)[off] = (uint32_t)vint;
    } else { /* MLL_I8 */
        ((uint8_t *)p)[off] = (uint8_t)vint;
    }
}

/* ---- Kiểm dùng chung ---- */

static int sel_supported(int32_t dtype) {
    return dtype != MLL_BOOL;
}

static int64_t sel_checked_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t i;
    if (mll_tensor_is_empty(t)) {
        return 0;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (n > INT64_MAX / t->shape[i]) {
            return -1;
        }
        n *= t->shape[i];
    }
    return n;
}

static int sel_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1;
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* Layout của output ghi (chép khuôn softmax/act): stride 0 ở chiều >1, hoặc tự chồng. */
static mll_status sel_check_dst_layout(const mll_tensor *t) {
    int64_t st[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT;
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

/* ---- argmax trên toàn bộ x (thứ tự hàng) ---- */


/* ---- Quét argmax phẳng contiguous bằng khối vec8 ---- */
static int sel_is_contiguous_flat(const mll_tensor *t) {
    int64_t expected = 1;
    int32_t d;
    if (t->ndim <= 0) return 1;
    for (d = t->ndim - 1; d >= 0; --d) {
        int64_t n = t->shape[d];
        if (n == 1) continue;
        if (t->stride[d] != expected) return 0;
        if (expected > INT64_MAX / n) return 0;
        expected *= n;
    }
    return 1;
}
static __m256 sel_widen8_half(const uint16_t *p, int is_bf16) {
    if (is_bf16) {
        __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p));
        return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
    }
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}
static float sel_hmax8_ps(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 0, 3, 2)));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(0, 1, 0, 1)));
    return _mm_cvtss_f32(m);
}
static double sel_hmax4_pd(__m256d v) {
    __m128d m = _mm_max_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));
    m = _mm_max_pd(m, _mm_shuffle_pd(m, m, 1));
    return _mm_cvtsd_f64(m);
}
/* Ứng viên cực đại của một khối f32/f64: giá trị lớn nhất không NaN trong
 * khối nếu có NaN thì trả NaN (để scalar quyết định theo thứ hạng). */
static int64_t sel_argmax_flat_f32kind(int32_t dtype, const void *data, int64_t numel) {
    const float *xf = (const float *)data;
    const uint16_t *xh = (const uint16_t *)data;
    float best = 0.0f;
    int64_t best_idx = 0;
    int64_t i = 0;
    for (; i + 8 <= numel; i += 8) {
        __m256 v = (dtype == MLL_F32) ? _mm256_loadu_ps(xf + i) : sel_widen8_half(xh + i, dtype == MLL_BF16);
        if (_mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)) != 0) {
            int64_t k;
            for (k = i; k < i + 8; ++k) {
                float val = (dtype == MLL_F32) ? xf[k] : (dtype == MLL_BF16 ? mll_bf16_to_f32(xh[k]) : mll_f16_to_f32(xh[k]));
                if (k == 0 || sel_better_f32(val, k, best, best_idx)) { best = val; best_idx = k; }
            }
            continue;
        }
        {
            float block_best = sel_hmax8_ps(v);
            int64_t k;
            /* Chỉ quét scalar trong khối khi khối có thể thắng best hiện tại;
             * nếu không, cả khối đều thua và bị bỏ qua đúng thứ hạng. */
            int block_can_win = (i == 0) || sel_better_f32(block_best, i, best, best_idx) || block_best == best;
            if (!block_can_win) continue;
            for (k = i; k < i + 8; ++k) {
                float val = (dtype == MLL_F32) ? xf[k] : (dtype == MLL_BF16 ? mll_bf16_to_f32(xh[k]) : mll_f16_to_f32(xh[k]));
                if (k == 0 || sel_better_f32(val, k, best, best_idx)) { best = val; best_idx = k; }
            }
        }
    }
    for (; i < numel; ++i) {
        float val = (dtype == MLL_F32) ? xf[i] : (dtype == MLL_BF16 ? mll_bf16_to_f32(xh[i]) : mll_f16_to_f32(xh[i]));
        if (i == 0 || sel_better_f32(val, i, best, best_idx)) { best = val; best_idx = i; }
    }
    return best_idx;
}
static int64_t sel_argmax_flat_f64(const double *x, int64_t numel) {
    double best = 0.0;
    int64_t best_idx = 0;
    int64_t i = 0;
    for (; i + 4 <= numel; i += 4) {
        __m256d v = _mm256_loadu_pd(x + i);
        if (_mm256_movemask_pd(_mm256_cmp_pd(v, v, _CMP_UNORD_Q)) != 0) {
            int64_t k;
            for (k = i; k < i + 4; ++k) {
                if (k == 0 || sel_better_f64(x[k], k, best, best_idx)) { best = x[k]; best_idx = k; }
            }
            continue;
        }
        {
            double block_best = sel_hmax4_pd(v);
            int block_can_win = (i == 0) || sel_better_f64(block_best, i, best, best_idx) || block_best == best;
            if (!block_can_win) continue;
            {
                int64_t k;
                for (k = i; k < i + 4; ++k) {
                    if (k == 0 || sel_better_f64(x[k], k, best, best_idx)) { best = x[k]; best_idx = k; }
                }
            }
        }
    }
    for (; i < numel; ++i) {
        if (i == 0 || sel_better_f64(x[i], i, best, best_idx)) { best = x[i]; best_idx = i; }
    }
    return best_idx;
}
static int64_t sel_argmax_flat_i64(const uint64_t *x, int64_t numel) {
    int64_t best = 0;
    int64_t best_idx = 0;
    int64_t i = 0;
    __m256i vacc = _mm256_setzero_si256();
    int have_vec = 0;
    int64_t lanes[4];
    if (numel >= 4) {
        vacc = _mm256_loadu_si256((const __m256i *)x);
        have_vec = 1;
        for (i = 4; i + 4 <= numel; i += 4) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
            __m256i gt = _mm256_cmpgt_epi64(v, vacc);
            vacc = _mm256_blendv_epi8(vacc, v, gt);
        }
        _mm256_storeu_si256((__m256i *)lanes, vacc);
        best = lanes[0];
        {
            int t;
            for (t = 1; t < 4; ++t) if (lanes[t] > best) best = lanes[t];
        }
        {
            int64_t k;
            for (k = 0; k < i; ++k) {
                uint64_t u = x[k];
                int64_t val = (u <= (uint64_t)INT64_MAX) ? (int64_t)u : -1 - (int64_t)(UINT64_MAX - u);
                if (val == best) { best_idx = k; break; }
            }
        }
        for (; i < numel; ++i) {
            uint64_t u = x[i];
            int64_t val = (u <= (uint64_t)INT64_MAX) ? (int64_t)u : -1 - (int64_t)(UINT64_MAX - u);
            if (sel_better_i64(val, i, best, best_idx)) { best = val; best_idx = i; }
        }
        (void)have_vec;
        return best_idx;
    }
    for (i = 0; i < numel; ++i) {
        uint64_t u = x[i];
        int64_t val = (u <= (uint64_t)INT64_MAX) ? (int64_t)u : -1 - (int64_t)(UINT64_MAX - u);
        if (i == 0 || sel_better_i64(val, i, best, best_idx)) { best = val; best_idx = i; }
    }
    return best_idx;
}

static int64_t sel_argmax_scan(const mll_tensor *x, int64_t numel) {
    int64_t idx[MLL_MAX_DIMS];
    if (sel_is_contiguous_flat(x)) {
        if (x->dtype == MLL_F64) return sel_argmax_flat_f64((const double *)x->data, numel);
        if (x->dtype == MLL_F32 || x->dtype == MLL_BF16 || x->dtype == MLL_F16)
            return sel_argmax_flat_f32kind(x->dtype, x->data, numel);
        if (x->dtype == MLL_I64) return sel_argmax_flat_i64((const uint64_t *)x->data, numel);
        /* i32/i8 giữ quét scalar bên dưới. */
    }
    int64_t off = 0;
    int64_t flat = 0;
    int64_t best_idx = 0;
    double best64 = 0.0;
    float best32 = 0.0f;
    int64_t bestint = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (flat = 0; flat < numel; ++flat) {
        if (x->dtype == MLL_F64) {
            double v = sel_load_f64(x, off);
            if (flat == 0 || sel_better_f64(v, flat, best64, best_idx)) {
                best64 = v;
                best_idx = flat;
            }
        } else if (x->dtype == MLL_F32 || x->dtype == MLL_BF16 || x->dtype == MLL_F16) {
            float v = sel_load_f32kind(x, off);
            if (flat == 0 || sel_better_f32(v, flat, best32, best_idx)) {
                best32 = v;
                best_idx = flat;
            }
        } else { /* số nguyên */
            int64_t v = sel_load_int(x, off);
            if (flat == 0 || sel_better_i64(v, flat, bestint, best_idx)) {
                bestint = v;
                best_idx = flat;
            }
        }
        d = x->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < x->shape[d]) {
                idx[d] += 1;
                off += x->stride[d];
                break;
            }
            off -= x->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) {
            break;
        }
    }
    return best_idx;
}

static mll_status sel_argmax_exec(const mll_tensor *out, const mll_tensor *x) {
    mll_status st;
    uintptr_t olo = 0u, ohi = 0u, xlo = 0u, xhi = 0u;
    int64_t numel;

    /* 1 */
    st = mll_tensor_check(out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    /* 2 */
    if (out->dtype != MLL_I64) return MLL_E_DTYPE;
    /* 3 */
    if (!sel_supported(x->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    if (out->ndim != 0) return MLL_E_SHAPE;
    numel = sel_checked_numel(x);
    if (numel < 0) return MLL_E_SHAPE;
    /* 7 (ngoại lệ argmax rỗng, trước data NULL; header bước 7) */
    if (numel == 0) return MLL_E_INDEX;
    /* 8 */
    if (out->data == NULL || x->data == NULL) return MLL_E_ARG;
    /* 9 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) return st;
    /* 10 */
    if (mll_ranges_overlap(olo, ohi, xlo, xhi)) return MLL_E_ALIAS;
    /* 11 */
    if (sel_misaligned(out) || sel_misaligned(x)) return MLL_E_LAYOUT;
    /* 12 */
    sel_store_i64(out->data, 0, sel_argmax_scan(x, numel));
    return MLL_OK;
}

/* ---- topk trên chiều cuối ---- */

/* Shape cơ bản của topk (bước 4): ndim và các chiều hàng. Chiều cuối so với
 * k là bước 6, sau khi k đã được kiểm miền ở bước 5. */
static mll_status sel_topk_check_basic_shape(const mll_tensor *values,
                                             const mll_tensor *indices, const mll_tensor *x) {
    int32_t d;
    if (x->ndim < 1) return MLL_E_SHAPE;
    if (values->ndim != x->ndim || indices->ndim != x->ndim) return MLL_E_SHAPE;
    for (d = 0; d < x->ndim - 1; ++d) {
        if (values->shape[d] != x->shape[d] || indices->shape[d] != x->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

static mll_status sel_topk_check_last_shape(const mll_tensor *values,
                                            const mll_tensor *indices, const mll_tensor *x,
                                            int64_t k) {
    if (values->shape[x->ndim - 1] != k || indices->shape[x->ndim - 1] != k) {
        return MLL_E_SHAPE;
    }
    return MLL_OK;
}

static mll_status sel_topk_exec(const mll_tensor *values, const mll_tensor *indices,
                                const mll_tensor *x, int64_t k) {
    mll_status st;
    uintptr_t vlo = 0u, vhi = 0u, ilo = 0u, ihi = 0u, xlo = 0u, xhi = 0u;
    int64_t rows;
    int64_t out_numel;
    int64_t classes;

    /* 1 */
    st = mll_tensor_check(values);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(indices);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    /* 2 */
    if (values->dtype != x->dtype) return MLL_E_DTYPE;
    if (indices->dtype != MLL_I64) return MLL_E_DTYPE;
    /* 3 */
    if (!sel_supported(x->dtype)) return MLL_E_UNSUPPORTED;
    /* 4: shape cơ bản (chưa so chiều cuối với k). */
    st = sel_topk_check_basic_shape(values, indices, x);
    if (st != MLL_OK) return st;
    classes = x->shape[x->ndim - 1];
    /* 5: k là dữ liệu runtime (lớp D), trước khi so chiều cuối với k. */
    if (k < 0 || k > classes) return MLL_E_INDEX;
    /* 6: chiều cuối bằng k, và tràn numel. */
    st = sel_topk_check_last_shape(values, indices, x, k);
    if (st != MLL_OK) return st;
    rows = sel_checked_numel(values); /* bằng numel(indices); x có numel = rows*C khi C>0 */
    if (rows < 0) return MLL_E_SHAPE;
    if (sel_checked_numel(x) < 0 || sel_checked_numel(indices) < 0) return MLL_E_SHAPE;
    /* 7 */
    out_numel = rows;
    if (out_numel == 0) return MLL_OK;
    /* 8 */
    if (values->data == NULL || indices->data == NULL || x->data == NULL) return MLL_E_ARG;
    /* 9 */
    st = mll_tensor_byte_range(values, &vlo, &vhi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(indices, &ilo, &ihi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) return st;
    /* 10 */
    if (mll_ranges_overlap(vlo, vhi, xlo, xhi) || mll_ranges_overlap(ilo, ihi, xlo, xhi) ||
        mll_ranges_overlap(vlo, vhi, ilo, ihi)) {
        return MLL_E_ALIAS;
    }
    /* 11 */
    st = sel_check_dst_layout(values);
    if (st != MLL_OK) return st;
    st = sel_check_dst_layout(indices);
    if (st != MLL_OK) return st;
    if (sel_misaligned(values) || sel_misaligned(indices) || sel_misaligned(x)) {
        return MLL_E_LAYOUT;
    }
    /* 12: ghi. Hạng của ứng viên j = số phần tử thắng j theo thứ hạng header
     * (toàn phần, phân biệt theo chỉ số khi hòa) nên mỗi hạng có đúng một j;
     * hạng < k thì ghi vào vị trí hạng đó. Không có đường lỗi trong vòng này. */
    {
        int32_t nd = x->ndim;
        int64_t sx_last = x->stride[nd - 1];
        int64_t sv_last = values->stride[nd - 1];
        int64_t si_last = indices->stride[nd - 1];
        int64_t idx[MLL_MAX_DIMS];
        int64_t off_x = 0, off_v = 0, off_i = 0;
        int32_t d;

        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        for (;;) {
            int64_t j;
            for (j = 0; j < classes; ++j) {
                int64_t rank = 0;
                int64_t m;
                for (m = 0; m < classes; ++m) {
                    if (m == j) continue;
                    if (x->dtype == MLL_F64) {
                        double vm = sel_load_f64(x, off_x + m * sx_last);
                        double vj = sel_load_f64(x, off_x + j * sx_last);
                        if (sel_better_f64(vm, m, vj, j)) rank += 1;
                    } else if (x->dtype == MLL_F32 || x->dtype == MLL_BF16 ||
                               x->dtype == MLL_F16) {
                        float vm = sel_load_f32kind(x, off_x + m * sx_last);
                        float vj = sel_load_f32kind(x, off_x + j * sx_last);
                        if (sel_better_f32(vm, m, vj, j)) rank += 1;
                    } else {
                        int64_t vm = sel_load_int(x, off_x + m * sx_last);
                        int64_t vj = sel_load_int(x, off_x + j * sx_last);
                        if (sel_better_i64(vm, m, vj, j)) rank += 1;
                    }
                }
                if (rank < k) {
                    if (x->dtype == MLL_F64) {
                        double v = sel_load_f64(x, off_x + j * sx_last);
                        sel_store_value(x->dtype, values->data, off_v + rank * sv_last, v, 0.0f, 0);
                    } else if (x->dtype == MLL_F32 || x->dtype == MLL_BF16 ||
                               x->dtype == MLL_F16) {
                        float v = sel_load_f32kind(x, off_x + j * sx_last);
                        sel_store_value(x->dtype, values->data, off_v + rank * sv_last, 0.0, v, 0);
                    } else {
                        int64_t v = sel_load_int(x, off_x + j * sx_last);
                        sel_store_value(x->dtype, values->data, off_v + rank * sv_last, 0.0, 0.0f, v);
                    }
                    sel_store_i64(indices->data, off_i + rank * si_last, j);
                }
            }
            d = nd - 2;
            while (d >= 0) {
                if (idx[d] + 1 < x->shape[d]) {
                    idx[d] += 1;
                    off_x += x->stride[d];
                    off_v += values->stride[d];
                    off_i += indices->stride[d];
                    break;
                }
                off_x -= x->stride[d] * idx[d];
                off_v -= values->stride[d] * idx[d];
                off_i -= indices->stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
        return MLL_OK;
    }
}


MLL_API size_t mll_argmax_avx2_workspace(const mll_tensor *out, const mll_tensor *x) {
    (void)out; (void)x;
    return 0;
}
MLL_API mll_status mll_argmax_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                   size_t ws_bytes) {
    (void)ws; (void)ws_bytes;
    return sel_argmax_exec(out, x);
}
MLL_API size_t mll_topk_avx2_workspace(const mll_tensor *values, const mll_tensor *indices,
                                      const mll_tensor *x, int64_t k) {
    (void)values; (void)indices; (void)x; (void)k;
    return 0;
}
MLL_API mll_status mll_topk_avx2(const mll_tensor *values, const mll_tensor *indices,
                                 const mll_tensor *x, int64_t k, void *ws, size_t ws_bytes) {
    (void)ws; (void)ws_bytes;
    return sel_topk_exec(values, indices, x, k);
}

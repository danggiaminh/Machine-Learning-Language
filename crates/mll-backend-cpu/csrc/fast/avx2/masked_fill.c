/*
 * fast/avx2/masked_fill.c: mll_masked_fill_avx2 — đường nhanh của
 * g2/masked_fill.c. Cùng thứ tự kiểm và mã lỗi (thân kiểm chép nguyên văn).
 * Chỉ hàng so == sx == sm == 1 được vectơ hoá bằng blend trên mẫu bit
 * nguyên; broadcast mask (sm == 0) và mọi stride khác giữ scalar nguyên văn.
 * Workspace vẫn 0.
 */
#include "g2/masked_fill.h"

#include <float.h>
#include <string.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/avx2/masked_fill.c needs AVX2+FMA (__AVX2__ and __FMA__)"
#endif
#if defined(__FAST_MATH__)
#error "fast/avx2/masked_fill.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/avx2/masked_fill.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/avx2/masked_fill.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/avx2/masked_fill.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/avx2/masked_fill.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* Kế hoạch duyệt theo chiều của out; so, sx, sm là stride (phần tử) của out, x, mask. */
typedef struct mf_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t sm[MLL_MAX_DIMS];
} mf_iter;

/* value đã đổi sang dtype của out, dạng mẫu bit theo kích thước phần tử. */
typedef struct mf_value {
    uint64_t b8;
    uint32_t b4;
    uint16_t b2;
    uint8_t b1;
} mf_value;

/*
 * ---- Một hàng: n phần tử, stride so (out), sx (x), sm (mask) ----
 * Chép bit bằng kiểu số nguyên không dấu: không có load/store số thực, NaN báo hiệu giữ nguyên.
 * out không giao x, mask (bước 9) nên restrict trên out là đúng; x, mask được tự chồng.
 */


/* ---- Véc hoá hàng unit-stride ----
 * Chỉ khi so == sx == sm == 1. Mask byte khác 0 là true: mở rộng 4 byte
 * thành mặt nạ lane 0xFF/0x00 cho blendv epi8/epi32/epi64. Chỉ chép
 * bit (blend trên mẫu bit nguyên), không load/store số thực. Chỉ đọc đúng
 * 4 byte mask của nhóm (không đọc quá n): mask có thể kết thúc ở cuối trang. */
static __m256i mf_mask4_epi8(const uint8_t *m) {
    uint32_t w;
    memcpy(&w, m, 4);
    __m128i v = _mm_cvtsi32_si128((int)w);
    __m256i z = _mm256_cvtepu8_epi64(v);
    return _mm256_cmpgt_epi64(z, _mm256_setzero_si256());
}
static void mf_row8_vec(uint64_t *restrict o, const uint64_t *x, const uint8_t *m, uint64_t v, int64_t n) {
    __m256i vv = _mm256_set1_epi64x((long long)v);
    int64_t i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256i mm = mf_mask4_epi8(m + i);
        __m256i xm = _mm256_blendv_epi8(_mm256_loadu_si256((const __m256i *)(x + i)), vv, mm);
        _mm256_storeu_si256((__m256i *)(o + i), xm);
    }
    for (; i < n; ++i) o[i] = (m[i] != 0) ? v : x[i];
}
static void mf_row4_vec(uint32_t *restrict o, const uint32_t *x, const uint8_t *m, uint32_t v, int64_t n) {
    __m256i vv = _mm256_set1_epi32((int)v);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256i mm = _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(m + i)));
        mm = _mm256_cmpgt_epi32(mm, _mm256_setzero_si256());
        __m256i xm = _mm256_blendv_epi8(_mm256_loadu_si256((const __m256i *)(x + i)), vv, mm);
        _mm256_storeu_si256((__m256i *)(o + i), xm);
    }
    for (; i < n; ++i) o[i] = (m[i] != 0) ? v : x[i];
}
static void mf_row2_vec(uint16_t *restrict o, const uint16_t *x, const uint8_t *m, uint16_t v, int64_t n) {
    __m128i vv = _mm_set1_epi16((short)v);
    int64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m128i mv = _mm_loadl_epi64((const __m128i *)(m + i));
        __m128i me = _mm_cvtepu8_epi16(mv);
        me = _mm_cmpgt_epi16(me, _mm_setzero_si128());
        __m128i xm = _mm_blendv_epi8(_mm_loadu_si128((const __m128i *)(x + i)), vv, me);
        _mm_storeu_si128((__m128i *)(o + i), xm);
    }
    for (; i < n; ++i) o[i] = (m[i] != 0) ? v : x[i];
}
static void mf_row1_vec(uint8_t *restrict o, const uint8_t *x, const uint8_t *m, uint8_t v, int64_t n) {
    __m128i vv = _mm_set1_epi8((char)v);
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i mv = _mm_loadu_si128((const __m128i *)(m + i));
        __m128i me = _mm_cmpgt_epi8(mv, _mm_setzero_si128());
        /* cmpgt_epi8 là so sánh có dấu: byte mask >127 (ví dụ 255) sẽ âm và
         * không được coi là >0. Mask hợp lệ chỉ 0/1 theo hợp đồng, nhưng để
         * đúng ngữ nghĩa "khác 0" với mọi byte, dùng cmpneq qua xor với 0
         * bằng _mm_cmpeq_epi8 rồi xor all-ones. */
        me = _mm_xor_si128(_mm_cmpeq_epi8(mv, _mm_setzero_si128()), _mm_set1_epi8(-1));
        __m128i xm = _mm_blendv_epi8(_mm_loadu_si128((const __m128i *)(x + i)), vv, me);
        _mm_storeu_si128((__m128i *)(o + i), xm);
    }
    for (; i < n; ++i) o[i] = (m[i] != 0) ? v : x[i];
}

static void mf_row8(uint64_t *restrict o, const uint64_t *x, const uint8_t *m, uint64_t v,
                    int64_t n, int64_t so, int64_t sx, int64_t sm) {
    int64_t i;
    if (so == 1 && sx == 1 && sm == 1) {
        mf_row8_vec(o, x, m, v, n);
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = (m[i * sm] != 0) ? v : x[i * sx];
    }
}

static void mf_row4(uint32_t *restrict o, const uint32_t *x, const uint8_t *m, uint32_t v,
                    int64_t n, int64_t so, int64_t sx, int64_t sm) {
    int64_t i;
    if (so == 1 && sx == 1 && sm == 1) {
        mf_row4_vec(o, x, m, v, n);
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = (m[i * sm] != 0) ? v : x[i * sx];
    }
}

static void mf_row2(uint16_t *restrict o, const uint16_t *x, const uint8_t *m, uint16_t v,
                    int64_t n, int64_t so, int64_t sx, int64_t sm) {
    int64_t i;
    if (so == 1 && sx == 1 && sm == 1) {
        mf_row2_vec(o, x, m, v, n);
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = (m[i * sm] != 0) ? v : x[i * sx];
    }
}

static void mf_row1(uint8_t *restrict o, const uint8_t *x, const uint8_t *m, uint8_t v,
                    int64_t n, int64_t so, int64_t sx, int64_t sm) {
    int64_t i;
    if (so == 1 && sx == 1 && sm == 1) {
        mf_row1_vec(o, x, m, v, n);
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = (m[i * sm] != 0) ? v : x[i * sx];
    }
}

/* Một hàng bắt đầu ở offset (phần tử) oo, ox, om; chọn hàm theo kích thước phần tử es. */
static void mf_row(size_t es, void *od, const void *xd, const uint8_t *md, const mf_value *v,
                   int64_t oo, int64_t ox, int64_t om, int64_t n, int64_t so, int64_t sx,
                   int64_t sm) {
    switch (es) {
    case 8:
        mf_row8((uint64_t *)od + oo, (const uint64_t *)xd + ox, md + om, v->b8, n, so, sx, sm);
        break;
    case 4:
        mf_row4((uint32_t *)od + oo, (const uint32_t *)xd + ox, md + om, v->b4, n, so, sx, sm);
        break;
    case 2:
        mf_row2((uint16_t *)od + oo, (const uint16_t *)xd + ox, md + om, v->b2, n, so, sx, sm);
        break;
    case 1:
        mf_row1((uint8_t *)od + oo, (const uint8_t *)xd + ox, md + om, v->b1, n, so, sx, sm);
        break;
    default:
        break; /* bước 12 đã chặn */
    }
}

/* Duyệt out theo thứ tự hàng như sa_run; offset luôn nằm trong khoảng đã kiểm ở bước 8. */
static void mf_run(size_t es, const mf_iter *it, void *od, const void *xd, const uint8_t *md,
                   const mf_value *v) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t ox = 0;
    int64_t om = 0;
    int32_t last = it->nd - 1;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (;;) {
        mf_row(es, od, xd, md, v, oo, ox, om, it->shape[last], it->so[last], it->sx[last],
               it->sm[last]);
        d = last - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                ox += it->sx[d];
                om += it->sm[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            ox -= it->sx[d] * idx[d];
            om -= it->sm[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) {
            break;
        }
    }
}

/* ---- Kiểm ---- */

/* Bước 3: cả 8 dtype đều hỗ trợ; giữ hàm để thứ tự kiểm giống khung của scale_axpy.c. */
static int mf_supported(int32_t dtype) {
    return (mll_dtype_size(dtype) != 0u) ? 1 : 0;
}

/*
 * 1 khi v là số nguyên trong [lo, hi_excl). Gọi sau khi đã loại NaN, ±inf. [lo, hi_excl) nằm
 * trong miền int64_t, nên phép đổi (int64_t)v có định nghĩa (C11 6.3.1.4).
 */
static int mf_int_ok(double v, double lo, double hi_excl) {
    if (!(v >= lo && v < hi_excl)) {
        return 0;
    }
    return ((double)(int64_t)v == v) ? 1 : 0;
}

/*
 * Bước 4: value hợp lệ theo dtype của out (masked_fill.h). Không so thứ tự trên NaN. Với bf16,
 * f16, hàm tính thử mẫu bit (thuần, không lưu) để biết có thành ±inf không; giá trị dùng để ghi
 * được đổi ở mf_make_value sau mọi bước kiểm.
 */
static int mf_value_ok(int32_t dtype, double v) {
    int is_nan = (v != v) ? 1 : 0;
    int is_inf = (!is_nan && (v > DBL_MAX || v < -DBL_MAX)) ? 1 : 0;

    switch (dtype) {
    case MLL_F64:
        return 1;
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16:
        if (is_nan || is_inf) {
            return 1;
        }
        if (!(v <= (double)FLT_MAX && v >= -(double)FLT_MAX)) {
            return 0;
        }
        if (dtype == MLL_BF16) {
            return ((mll_f32_to_bf16((float)v) & 0x7FFFu) == 0x7F80u) ? 0 : 1;
        }
        if (dtype == MLL_F16) {
            return ((mll_f32_to_f16((float)v) & 0x7FFFu) == 0x7C00u) ? 0 : 1;
        }
        return 1; /* f32: |v| <= FLT_MAX nên (float)v hữu hạn */
    case MLL_I64:
        return (is_nan || is_inf) ? 0
                                  : mf_int_ok(v, -9223372036854775808.0, 9223372036854775808.0);
    case MLL_I32:
        return (is_nan || is_inf) ? 0 : mf_int_ok(v, -2147483648.0, 2147483648.0);
    case MLL_I8:
        return (is_nan || is_inf) ? 0 : mf_int_ok(v, -128.0, 128.0);
    case MLL_BOOL:
        return (v == 0.0 || v == 1.0) ? 1 : 0;
    default:
        return 0; /* mã dtype đã kiểm ở bước 1 */
    }
}

/* Kích thước chiều d (đánh số theo nd chiều của out) của t; chiều thiếu bên trái là 1. */
static int64_t mf_dim(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    return (k < 0) ? 1 : t->shape[k];
}

/* Stride hiệu dụng của t ở chiều d của out: 0 khi chiều đó thiếu hoặc có kích thước 1. */
static int64_t mf_stride(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    if (k < 0 || t->shape[k] == 1) {
        return 0;
    }
    return t->stride[k];
}

/* Bước 5: out.shape == x.shape; mask broadcast vào x . */
static mll_status mf_check_shape(const mll_tensor *out, const mll_tensor *x,
                                 const mll_tensor *mask) {
    int32_t d;

    if (out->ndim != x->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < out->ndim; ++d) {
        if (out->shape[d] != x->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    if (mask->ndim > x->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < x->ndim; ++d) {
        int64_t mn = mf_dim(mask, x->ndim, d);
        if (mn != x->shape[d] && mn != 1) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

/* Bước 10: chép sa_check_dst_layout của scale_axpy.c (stride 0, điều kiện lồng nhau). */
static mll_status mf_check_dst_layout(const mll_tensor *t) {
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
        /* reach <= span - 1 đã kiểm ở bước 8; giữ để không bao giờ tràn số có dấu. */
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Bước 11: data căn theo kích thước phần tử. */
static int mf_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi v == u * n (v, u >= 0, n >= 1); so bằng phép chia nên không tràn số. */
static int mf_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/*
 * Bước 12, như sa_plan của scale_axpy.c, thêm mask. Bỏ chiều kích thước 1 của out; gộp chiều u
 * (ngoài) với v (trong) khi stride[u] == stride[v] * shape[v] với cả out, x và mask. Kiểm lại
 * bất biến của bước 1, 5, 6 (phòng thủ): sai thì MLL_E_INVARIANT, chưa ghi gì.
 */
static mll_status mf_plan(mf_iter *it, const mll_tensor *out, const mll_tensor *x,
                          const mll_tensor *mask) {
    int32_t nd = out->ndim;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;

    it->nd = 0;
    if (nd < 0 || nd > MLL_MAX_DIMS || x->ndim != nd || mask->ndim < 0 || mask->ndim > nd) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1, 5 */
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
        it->sm[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        int64_t mn = mf_dim(mask, nd, d);
        if (x->shape[d] != out->shape[d] || (mn != 1 && mn != out->shape[d])) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 5 */
        }
        if (out->shape[d] == 1) {
            continue;
        }
        if (out->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 6 */
        }
        it->shape[n] = out->shape[d];
        it->so[n] = out->stride[d];
        it->sx[n] = x->stride[d];
        it->sm[n] = mf_stride(mask, nd, d);
        ++n;
    }
    if (n == 0) {
        n = 1; /* numel = 1: một chiều kích thước 1, mọi stride 0 */
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        if (mf_eq_mul(it->so[w], it->so[r], len) && mf_eq_mul(it->sx[w], it->sx[r], len) &&
            mf_eq_mul(it->sm[w], it->sm[r], len) && it->shape[w] <= INT64_MAX / len) {
            it->shape[w] *= len;
        } else {
            ++w;
            it->shape[w] = len;
        }
        it->so[w] = it->so[r];
        it->sx[w] = it->sx[r];
        it->sm[w] = it->sm[r];
    }
    it->nd = w + 1;
    return MLL_OK;
}

/*
 * Đổi value sang dtype của out đúng một lần (masked_fill.h). Gọi sau bước 4: mọi phép đổi ở đây
 * nằm trong miền (số nguyên đã được kiểm nguyên và trong miền; float có |value| <= FLT_MAX hoặc
 * là NaN, ±inf).
 */
static mf_value mf_make_value(int32_t dtype, double value) {
    mf_value v;
    v.b8 = 0u;
    v.b4 = 0u;
    v.b2 = 0u;
    v.b1 = 0u;
    switch (dtype) {
    case MLL_F64:
        memcpy(&v.b8, &value, sizeof v.b8);
        break;
    case MLL_F32:
        v.b4 = mll_f32_bits((float)value);
        break;
    case MLL_BF16:
        v.b2 = mll_f32_to_bf16((float)value);
        break;
    case MLL_F16:
        v.b2 = mll_f32_to_f16((float)value);
        break;
    case MLL_I64:
        v.b8 = (uint64_t)(int64_t)value;
        break;
    case MLL_I32:
        v.b4 = (uint32_t)(int32_t)value;
        break;
    case MLL_I8:
        v.b1 = (uint8_t)(int8_t)value;
        break;
    case MLL_BOOL:
        v.b1 = (value == 1.0) ? 1u : 0u;
        break;
    default:
        break; /* bước 1 đã chặn */
    }
    return v;
}

/* Thân của mll_masked_fill. Thứ tự kiểm đúng như masked_fill.h. */
static mll_status mf_exec(const mll_tensor *out, const mll_tensor *x, const mll_tensor *mask,
                          double value) {
    mll_status st;
    uintptr_t olo = 0u;
    uintptr_t ohi = 0u;
    uintptr_t xlo = 0u;
    uintptr_t xhi = 0u;
    uintptr_t mlo = 0u;
    uintptr_t mhi = 0u;
    size_t es;
    mf_iter it;
    mf_value v;

    /* 1: theo thứ tự tham số. */
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(x);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(mask);
    if (st != MLL_OK) {
        return st;
    }
    /* 2 */
    if (x->dtype != out->dtype || mask->dtype != MLL_BOOL) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!mf_supported(out->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4 */
    if (!mf_value_ok(out->dtype, value)) {
        return MLL_E_ARG;
    }
    /* 5 */
    st = mf_check_shape(out, x, mask);
    if (st != MLL_OK) {
        return st;
    }
    /* 6: out rỗng thì không đọc, không ghi gì. */
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /* 7: sau bước 5, out không rỗng kéo theo x và mask không rỗng. */
    if (out->data == NULL || x->data == NULL || mask->data == NULL) {
        return MLL_E_ARG;
    }
    /* 8 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(mask, &mlo, &mhi);
    if (st != MLL_OK) {
        return st;
    }
    /* 9: kể cả trùng nhau; x và mask được giao nhau. */
    if (mll_ranges_overlap(olo, ohi, xlo, xhi) || mll_ranges_overlap(olo, ohi, mlo, mhi)) {
        return MLL_E_ALIAS;
    }
    /* 10 */
    st = mf_check_dst_layout(out);
    if (st != MLL_OK) {
        return st;
    }
    /* 11 */
    if (mf_misaligned(out) || mf_misaligned(x) || mf_misaligned(mask)) {
        return MLL_E_LAYOUT;
    }
    /* 12 */
    st = mf_plan(&it, out, x, mask);
    if (st != MLL_OK) {
        return st;
    }
    es = mll_dtype_size(out->dtype);
    if (es != 8u && es != 4u && es != 2u && es != 1u) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
    }
    v = mf_make_value(out->dtype, value);
    /* 13: từ đây chỉ ghi, không còn đường trả lỗi. */
    mf_run(es, &it, out->data, x->data, (const uint8_t *)mask->data, &v);
    return MLL_OK;
}


/* ---- Hàm công khai đường nhanh ---- */

MLL_API size_t mll_masked_fill_avx2_workspace(const mll_tensor *out, const mll_tensor *x,
                                              const mll_tensor *mask, double value) {
    (void)out; (void)x; (void)mask; (void)value;
    return 0;
}

MLL_API mll_status mll_masked_fill_avx2(const mll_tensor *out, const mll_tensor *x,
                                        const mll_tensor *mask, double value, void *ws,
                                        size_t ws_bytes) {
    (void)ws; (void)ws_bytes;
    return mf_exec(out, x, mask, value);
}

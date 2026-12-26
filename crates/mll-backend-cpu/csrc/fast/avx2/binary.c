/*
 * fast/avx2/binary.c: mll_add_avx2/sub/mul/div đường nhanh của g1/binary.c.
 * Cùng chữ ký DPS, cùng thứ tự kiểm và mã lỗi; chỉ bước 12 khác (phần kiểm
 * chép nguyên văn từ g1/binary.c). Hàng unit-stride f32: vec8 add/sub/mul/div
 * (_mm256_add_ps/sub_ps/mul_ps/div_ps) — mỗi lane đúng một phép IEEE như ref,
 * bit-identical. bf16/f16: widen vec8 -> tính f32 -> hẹp RNE một lần (như
 * scale_axpy fast). f64/i64/i32/i8/bool và hàng không unit-stride giữ thân
 * scalar nguyên văn của ref. Workspace vẫn 0.
 */
#include "g1/binary.h"

#include <float.h>

#include <immintrin.h>


#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/avx2/binary.c needs AVX2+FMA (__AVX2__ and __FMA__)"
#endif
#if defined(__FAST_MATH__)
#error "fast/avx2/binary.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/avx2/binary.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/avx2/binary.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/avx2/binary.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/avx2/binary.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* Mã op nội bộ; chỉ bốn hàm công khai ở cuối file truyền vào. */
enum { BIN_ADD = 0, BIN_SUB = 1, BIN_MUL = 2, BIN_DIV = 3 };

/*
 * Kế hoạch duyệt: các chiều của out sau khi bỏ chiều kích thước 1 và gộp chiều liền kề.
 * Stride theo phần tử; sa, sb là stride hiệu dụng của a, b (0 ở chiều được broadcast).
 */

/* widen/narrow vec8 half dùng chung với scale_axpy fast (bản sao độc lập
 * trong TU này theo quy ước header-static của repo). */
static __m256 bin_widen8(const uint16_t *p, int is_bf16) {
    if (is_bf16) {
        __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p));
        return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
    }
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}
/* bf16: làn NaN lấy (b >> 16) | 0x40 qua blend như mll_f32_to_bf16; cộng bias làm
 * tròn vào NaN payload cao nhớ tràn qua mũ và dấu, ra số hữu hạn. */
static void bin_narrow8(uint16_t *p, __m256 v, int is_bf16) {
    if (is_bf16) {
        __m256i bits = _mm256_castps_si256(v);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        __m256i rne = _mm256_srli_epi32(
            _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb)), 16);
        __m256i quiet = _mm256_or_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(0x40));
        __m256i isnan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7FFFFFFF)),
                                          _mm256_set1_epi32(0x7F800000));
        __m256i h = _mm256_blendv_epi8(rne, quiet, isnan);
        _mm_storeu_si128((__m128i *)p,
                         _mm_packus_epi32(_mm256_castsi256_si128(h), _mm256_extractf128_si256(h, 1)));
    } else {
        _mm_storeu_si128((__m128i *)p, _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
}
static __m256 bin_apply8(int32_t op, __m256 p, __m256 q) {
    switch (op) {
    case BIN_ADD: return _mm256_add_ps(p, q);
    case BIN_SUB: return _mm256_sub_ps(p, q);
    case BIN_MUL: return _mm256_mul_ps(p, q);
    default: return _mm256_div_ps(p, q);
    }
}

typedef struct bin_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sa[MLL_MAX_DIMS];
    int64_t sb[MLL_MAX_DIMS];
} bin_iter;

/* ---- Phép tính trên một phần tử; op đã qua bước 3 ---- */

static inline double f64_apply(int32_t op, double p, double q) {
    switch (op) {
    case BIN_ADD: return p + q;
    case BIN_SUB: return p - q;
    case BIN_MUL: return p * q;
    default: return p / q; /* BIN_DIV: IEEE 754, x / 0 = ±inf, 0 / 0 = NaN */
    }
}

static inline float f32_apply(int32_t op, float p, float q) {
    switch (op) {
    case BIN_ADD: return p + q;
    case BIN_SUB: return p - q;
    case BIN_MUL: return p * q;
    default: return p / q; /* BIN_DIV */
    }
}

/* Số nguyên: modulo 2^64 trên kiểu không dấu, không có tràn số có dấu. */
static inline uint64_t u64_apply(int32_t op, uint64_t p, uint64_t q) {
    switch (op) {
    case BIN_ADD: return p + q;
    case BIN_SUB: return p - q;
    default: return p * q; /* BIN_MUL; chia nguyên bị chặn ở bước 3 */
    }
}

/* bool: byte khác 0 là true; kết quả chỉ là 0 hoặc 1. */
static inline uint8_t bool_apply(int32_t op, uint8_t p, uint8_t q) {
    if (op == BIN_ADD) {
        return (uint8_t)((p | q) != 0); /* OR */
    }
    return (uint8_t)(p != 0 && q != 0); /* BIN_MUL: AND; sub, div bị chặn ở bước 3 */
}

/*
 * ---- Một hàng: n phần tử, stride so, sx, sy (phần tử) ----
 * o không giao x, y (bước 8 đã kiểm), nên restrict trên o là đúng. x, y có thể giao nhau.
 * Đường nhanh unit-stride: khi so == 1 && sx == 1 && sy == 1, vòng dùng chỉ số trực tiếp
 * o[i], x[i], y[i] thay cho o[i * so], x[i * sx], y[i * sy] (cùng offset, cùng thân tính
 * từng phần tử, cùng thứ tự). Mọi trường hợp khác, kể cả broadcast stride 0, dùng đường
 * strided bên dưới đúng nguyên văn.
 */

static void row_f64(int32_t op, double *restrict o, const double *x, const double *y, int64_t n,
                    int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    if (so == 1 && sx == 1 && sy == 1) {
        for (i = 0; i < n; ++i) {
            o[i] = f64_apply(op, x[i], y[i]);
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = f64_apply(op, x[i * sx], y[i * sy]);
    }
}

static void row_f32(int32_t op, float *restrict o, const float *x, const float *y, int64_t n,
                    int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    if (so == 1 && sx == 1 && sy == 1) {
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            _mm256_storeu_ps(o + v, bin_apply8(op, _mm256_loadu_ps(x + v), _mm256_loadu_ps(y + v)));
        }
        for (; v < n; ++v) {
            o[v] = f32_apply(op, x[v], y[v]);
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = f32_apply(op, x[i * sx], y[i * sy]);
    }
}

/* bf16: đổi chính xác sang f32, một phép f32, làm tròn RNE một lần khi ghi. */
static void row_bf16(int32_t op, uint16_t *restrict o, const uint16_t *x, const uint16_t *y,
                     int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    if (so == 1 && sx == 1 && sy == 1) {
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            __m256 r = bin_apply8(op, bin_widen8(x + v, 1), bin_widen8(y + v, 1));
            bin_narrow8(o + v, r, 1);
        }
        for (; v < n; ++v) {
            float p = mll_bf16_to_f32(x[v]);
            float q = mll_bf16_to_f32(y[v]);
            o[v] = mll_f32_to_bf16(f32_apply(op, p, q));
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        float p = mll_bf16_to_f32(x[i * sx]);
        float q = mll_bf16_to_f32(y[i * sy]);
        o[i * so] = mll_f32_to_bf16(f32_apply(op, p, q));
    }
}

/* f16: như bf16. */
static void row_f16(int32_t op, uint16_t *restrict o, const uint16_t *x, const uint16_t *y,
                    int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    if (so == 1 && sx == 1 && sy == 1) {
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            __m256 r = bin_apply8(op, bin_widen8(x + v, 0), bin_widen8(y + v, 0));
            bin_narrow8(o + v, r, 0);
        }
        for (; v < n; ++v) {
            float p = mll_f16_to_f32(x[v]);
            float q = mll_f16_to_f32(y[v]);
            o[v] = mll_f32_to_f16(f32_apply(op, p, q));
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        float p = mll_f16_to_f32(x[i * sx]);
        float q = mll_f16_to_f32(y[i * sy]);
        o[i * so] = mll_f32_to_f16(f32_apply(op, p, q));
    }
}

/* i64 đọc, ghi qua uint64_t (cùng độ rộng, được phép theo quy tắc alias của C). */
static void row_i64(int32_t op, uint64_t *restrict o, const uint64_t *x, const uint64_t *y,
                    int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    if (so == 1 && sx == 1 && sy == 1) {
        for (i = 0; i < n; ++i) {
            o[i] = u64_apply(op, x[i], y[i]);
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = u64_apply(op, x[i * sx], y[i * sy]);
    }
}

/* i32 qua uint32_t: tính modulo 2^64, cắt về 32 bit (modulo 2^32, quấn vòng bù hai). */
static void row_i32(int32_t op, uint32_t *restrict o, const uint32_t *x, const uint32_t *y,
                    int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    if (so == 1 && sx == 1 && sy == 1) {
        for (i = 0; i < n; ++i) {
            o[i] = (uint32_t)u64_apply(op, (uint64_t)x[i], (uint64_t)y[i]);
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = (uint32_t)u64_apply(op, (uint64_t)x[i * sx], (uint64_t)y[i * sy]);
    }
}

/* i8 qua uint8_t: tính modulo 2^64, cắt về 8 bit. */
static void row_i8(int32_t op, uint8_t *restrict o, const uint8_t *x, const uint8_t *y,
                   int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    if (so == 1 && sx == 1 && sy == 1) {
        for (i = 0; i < n; ++i) {
            o[i] = (uint8_t)u64_apply(op, (uint64_t)x[i], (uint64_t)y[i]);
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = (uint8_t)u64_apply(op, (uint64_t)x[i * sx], (uint64_t)y[i * sy]);
    }
}

static void row_bool(int32_t op, uint8_t *restrict o, const uint8_t *x, const uint8_t *y,
                     int64_t n, int64_t so, int64_t sx, int64_t sy) {
    int64_t i;
    if (so == 1 && sx == 1 && sy == 1) {
        for (i = 0; i < n; ++i) {
            o[i] = bool_apply(op, x[i], y[i]);
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = bool_apply(op, x[i * sx], y[i * sy]);
    }
}

/* Một hàng bắt đầu ở offset (phần tử) oo, oa, ob; chọn hàm theo dtype. */
static void bin_row(int32_t op, int32_t dtype, void *od, const void *ad, const void *bd,
                    int64_t oo, int64_t oa, int64_t ob, int64_t n, int64_t so, int64_t sa,
                    int64_t sb) {
    switch (dtype) {
    case MLL_F64:
        row_f64(op, (double *)od + oo, (const double *)ad + oa, (const double *)bd + ob, n, so,
                sa, sb);
        break;
    case MLL_F32:
        row_f32(op, (float *)od + oo, (const float *)ad + oa, (const float *)bd + ob, n, so, sa,
                sb);
        break;
    case MLL_BF16:
        row_bf16(op, (uint16_t *)od + oo, (const uint16_t *)ad + oa, (const uint16_t *)bd + ob,
                 n, so, sa, sb);
        break;
    case MLL_F16:
        row_f16(op, (uint16_t *)od + oo, (const uint16_t *)ad + oa, (const uint16_t *)bd + ob,
                n, so, sa, sb);
        break;
    case MLL_I64:
        row_i64(op, (uint64_t *)od + oo, (const uint64_t *)ad + oa, (const uint64_t *)bd + ob,
                n, so, sa, sb);
        break;
    case MLL_I32:
        row_i32(op, (uint32_t *)od + oo, (const uint32_t *)ad + oa, (const uint32_t *)bd + ob,
                n, so, sa, sb);
        break;
    case MLL_I8:
        row_i8(op, (uint8_t *)od + oo, (const uint8_t *)ad + oa, (const uint8_t *)bd + ob, n,
               so, sa, sb);
        break;
    case MLL_BOOL:
        row_bool(op, (uint8_t *)od + oo, (const uint8_t *)ad + oa, (const uint8_t *)bd + ob, n,
                 so, sa, sb);
        break;
    default:
        break; /* dtype đã kiểm ở bước 1 */
    }
}

/*
 * Duyệt out theo thứ tự hàng; chiều cuối của kế hoạch là vòng trong. Offset của mỗi tensor
 * luôn nằm trong [0, span) đã kiểm ở bước 7 (mỗi lần lùi về 0 trừ đúng stride * chỉ số hiện tại),
 * nên không có tràn số và không tạo con trỏ ra ngoài vùng.
 */
static void bin_run(int32_t op, int32_t dtype, const bin_iter *it, void *od, const void *ad,
                    const void *bd) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t oa = 0;
    int64_t ob = 0;
    int32_t last = it->nd - 1;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (;;) {
        bin_row(op, dtype, od, ad, bd, oo, oa, ob, it->shape[last], it->so[last], it->sa[last],
                it->sb[last]);
        d = last - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                oa += it->sa[d];
                ob += it->sb[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            oa -= it->sa[d] * idx[d];
            ob -= it->sb[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) {
            break;
        }
    }
}

/* ---- Kiểm ---- */

/* Bước 3. */
static int bin_supported(int32_t op, int32_t dtype) {
    if (op < BIN_ADD || op > BIN_DIV) {
        return 0;
    }
    switch (dtype) {
    case MLL_F64:
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16:
        return 1;
    case MLL_I64:
    case MLL_I32:
    case MLL_I8:
        return (op != BIN_DIV) ? 1 : 0;
    case MLL_BOOL:
        return (op == BIN_ADD || op == BIN_MUL) ? 1 : 0;
    default:
        return 0;
    }
}

/* Kích thước chiều d (đánh số theo nd chiều của out) của t; chiều thiếu bên trái là 1. */
static int64_t bin_dim(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    return (k < 0) ? 1 : t->shape[k];
}

/* Stride hiệu dụng của t ở chiều d của out: 0 khi chiều đó thiếu hoặc có kích thước 1. */
static int64_t bin_stride(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    if (k < 0 || t->shape[k] == 1) {
        return 0;
    }
    return t->stride[k];
}

/* Bước 4: broadcast, rồi out.ndim, rồi out.shape. */
static mll_status bin_check_shape(const mll_tensor *out, const mll_tensor *a,
                                  const mll_tensor *b) {
    int32_t nd = (a->ndim > b->ndim) ? a->ndim : b->ndim;
    int32_t d;

    for (d = 0; d < nd; ++d) {
        int64_t da = bin_dim(a, nd, d);
        int64_t db = bin_dim(b, nd, d);
        if (da != db && da != 1 && db != 1) {
            return MLL_E_SHAPE;
        }
    }
    if (out->ndim != nd) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < nd; ++d) {
        int64_t da = bin_dim(a, nd, d);
        int64_t db = bin_dim(b, nd, d);
        if (out->shape[d] != ((da == 1) ? db : da)) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

/*
 * Bước 9: chiều kích thước lớn hơn 1 của out có stride khác 0, và out không tự chồng.
 * Điều kiện lồng nhau: sắp theo stride tăng dần, stride[k] > reach[k] với
 * reach[k] = tổng stride[j] * (shape[j] - 1), j < k. Khi đúng với mọi k, hai bộ chỉ số khác
 * nhau cho offset khác nhau (xét chiều lớn nhất mà hai bộ khác nhau).
 */
static mll_status bin_check_out_layout(const mll_tensor *out) {
    int64_t st[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (out->ndim < 0 || out->ndim > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
    }
    for (i = 0; i < MLL_MAX_DIMS; ++i) {
        st[i] = 0;
        sh[i] = 0;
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
        /* reach <= span - 1 đã kiểm ở bước 7; giữ để không bao giờ tràn số có dấu. */
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Bước 10: data căn theo kích thước phần tử. */
static int bin_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi x == y * n (x, y >= 0, n >= 1); so bằng phép chia nên không tràn số. */
static int bin_eq_mul(int64_t x, int64_t y, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (x % n == 0 && x / n == y) ? 1 : 0;
}

/*
 * Lập kế hoạch duyệt (gọi sau bước 1-10). Bỏ chiều kích thước 1 của out: ở đó out, a, b đều
 * chỉ có chỉ số 0. Gộp chiều u (ngoài) với chiều v (trong, ngay sau u) khi
 * stride[u] == stride[v] * shape[v] với cả out, a, b: i * stride[u] + j * stride[v]
 * = (i * shape[v] + j) * stride[v], nên thứ tự và offset giữ nguyên với cả ba tensor.
 */
static mll_status bin_plan(bin_iter *it, const mll_tensor *out, const mll_tensor *a,
                           const mll_tensor *b) {
    int32_t nd = out->ndim;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;

    it->nd = 0;
    if (nd < 0 || nd > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sa[d] = 0;
        it->sb[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        if (out->shape[d] == 1) {
            continue;
        }
        if (out->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 5 */
        }
        it->shape[n] = out->shape[d];
        it->so[n] = out->stride[d];
        it->sa[n] = bin_stride(a, nd, d);
        it->sb[n] = bin_stride(b, nd, d);
        ++n;
    }
    if (n == 0) {
        n = 1; /* numel = 1: một chiều kích thước 1, mọi stride 0 */
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        if (bin_eq_mul(it->so[w], it->so[r], len) && bin_eq_mul(it->sa[w], it->sa[r], len) &&
            bin_eq_mul(it->sb[w], it->sb[r], len) && it->shape[w] <= INT64_MAX / len) {
            it->shape[w] *= len;
        } else {
            ++w;
            it->shape[w] = len;
        }
        it->so[w] = it->so[r];
        it->sa[w] = it->sa[r];
        it->sb[w] = it->sb[r];
    }
    it->nd = w + 1;
    return MLL_OK;
}

/* Thân chung của bốn op; thứ tự kiểm đúng như binary.h. */
static mll_status bin_exec(int32_t op, const mll_tensor *out, const mll_tensor *a,
                           const mll_tensor *b) {
    mll_status st;
    uintptr_t olo = 0u;
    uintptr_t ohi = 0u;
    uintptr_t alo = 0u;
    uintptr_t ahi = 0u;
    uintptr_t blo = 0u;
    uintptr_t bhi = 0u;
    bin_iter it;

    /* 1 */
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(a);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(b);
    if (st != MLL_OK) {
        return st;
    }
    /* 2 */
    if (a->dtype != out->dtype || b->dtype != out->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!bin_supported(op, out->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4 */
    st = bin_check_shape(out, a, b);
    if (st != MLL_OK) {
        return st;
    }
    /* 5: out rỗng thì a, b cũng không cần đọc. */
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /* 6 */
    if (out->data == NULL || a->data == NULL || b->data == NULL) {
        return MLL_E_ARG;
    }
    /* 7 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(a, &alo, &ahi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(b, &blo, &bhi);
    if (st != MLL_OK) {
        return st;
    }
    /* 8 */
    if (mll_ranges_overlap(olo, ohi, alo, ahi) || mll_ranges_overlap(olo, ohi, blo, bhi)) {
        return MLL_E_ALIAS;
    }
    /* 9 */
    st = bin_check_out_layout(out);
    if (st != MLL_OK) {
        return st;
    }
    /* 10 */
    if (bin_misaligned(out) || bin_misaligned(a) || bin_misaligned(b)) {
        return MLL_E_LAYOUT;
    }
    /* 11 */
    st = bin_plan(&it, out, a, b);
    if (st != MLL_OK) {
        return st;
    }
    /* Từ đây chỉ ghi, không còn đường trả lỗi. */
    bin_run(op, out->dtype, &it, out->data, a->data, b->data);
    return MLL_OK;
}


/* ---- Hàm công khai đường nhanh ---- */
#define BIN_AVX2_WS(NAME, OP) \
    MLL_API size_t NAME##_workspace(const mll_tensor *out, const mll_tensor *a, \
                                    const mll_tensor *b) { \
        (void)out; (void)a; (void)b; \
        return 0; \
    } \
    MLL_API mll_status NAME(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b, \
                            void *ws, size_t ws_bytes) { \
        (void)ws; (void)ws_bytes; \
        return bin_exec(OP, out, a, b); \
    }
BIN_AVX2_WS(mll_add_avx2, BIN_ADD)
BIN_AVX2_WS(mll_sub_avx2, BIN_SUB)
BIN_AVX2_WS(mll_mul_avx2, BIN_MUL)
BIN_AVX2_WS(mll_div_avx2, BIN_DIV)
#undef BIN_AVX2_WS

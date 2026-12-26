/*
 * fast/avx2/scale_axpy.c: mll_scale_avx2 / mll_axpy_avx2 — đường nhanh AVX2 của
 * mll_scale/mll_axpy (g1/scale_axpy.h). Cùng chữ ký DPS, cùng thứ tự kiểm và mã
 * lỗi; chỉ bước 12 khác. Phần kiểm chép nguyên văn từ g1/scale_axpy.c.
 *
 * Hàng vectơ (chỉ khi đã qua kiểm chung và stride chiều cuối của cả dst và x
 * đều bằng 1): f32 dùng _mm256_mul_ps (scale) và mul rồi add tách riêng
 * (axpy, KHÔNG FMA — giữ đúng hai lần làm tròn và 0*inf = NaN như ref, nên
 * bit-identical với ref trên dtype f32). bf16/f16: widen vec8 sang f32
 * (bf16 dịch trái 16; f16 _mm256_cvtph_ps), mul (rồi add cho axpy) ở f32,
 * hẹp một lần khi ghi bằng _mm256_cvtps_ph (f16) / cộng bias rồi dịch 16,
 * làn NaN tách riêng qua blend (bf16) — cùng kết quả với helper scalar của
 * mll_common; payload NaN chỉ có thể khác khi một phép tính có hai toán hạng
 * NaN (test so NaN bằng mặt nạ). Mọi hàng không thỏa unit-stride (kể cả
 * f64) chạy thân scalar nguyên văn của ref. Workspace vẫn 0.
 */
#include "g1/scale_axpy.h"

#include <immintrin.h>

#include <float.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/avx2/scale_axpy.c needs AVX2+FMA (__AVX2__ and __FMA__): build CSRC/fast/** with cflags-fast.txt (-mavx2 -mfma)"
#endif
#if defined(__FAST_MATH__)
#error "fast/avx2/scale_axpy.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/avx2/scale_axpy.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/avx2/scale_axpy.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/avx2/scale_axpy.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 ||     DBL_MAX_EXP != 1024
#error "fast/avx2/scale_axpy.c needs IEEE 754 binary32 float and binary64 double"
#endif


/* Mã op nội bộ; chỉ hai hàm công khai ở cuối file truyền vào. */
enum { SA_SCALE = 0, SA_AXPY = 1 };

/*
 * Kế hoạch duyệt: các chiều của out (scale) hoặc y (axpy) sau khi bỏ chiều kích thước 1 và gộp
 * chiều liền kề. Stride theo phần tử; so là của out/y, sx là stride hiệu dụng của x (0 ở chiều
 * được broadcast).
 */
typedef struct sa_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
} sa_iter;

/* alpha trong kiểu tính: d cho f64; f cho f32, bf16, f16. */
typedef struct sa_alpha {
    double d;
    float f;
} sa_alpha;

/* Widen 8 phần tử half liên tiếp sang f32 (bf16 dịch trái; f16 bằng F16C). */
static __m256 sa_widen8(const uint16_t *p, int is_bf16) {
    if (is_bf16) {
        __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p));
        return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
    }
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}

/* Hẹp 8 f32 về half với RNE một lần: f16 bằng _mm256_cvtps_ph; bf16 như
 * mll_f32_to_bf16: làn số là (b + 0x7FFF + lsb) >> 16, làn NaN là (b >> 16) | 0x40,
 * chọn bằng blend (cộng bias vào NaN payload cao nhớ tràn qua mũ và dấu). */
static void sa_narrow8(uint16_t *p, __m256 v, int is_bf16) {
    if (is_bf16) {
        __m256i bits = _mm256_castps_si256(v);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16),
                                       _mm256_set1_epi32(1));
        __m256i rne = _mm256_srli_epi32(
            _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb)), 16);
        __m256i quiet = _mm256_or_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(0x40));
        __m256i isnan = _mm256_cmpgt_epi32(_mm256_and_si256(bits, _mm256_set1_epi32(0x7FFFFFFF)),
                                          _mm256_set1_epi32(0x7F800000));
        __m256i h = _mm256_blendv_epi8(rne, quiet, isnan);
        __m128i lo = _mm256_castsi256_si128(h);
        __m128i hi = _mm256_extractf128_si256(h, 1);
        _mm_storeu_si128((__m128i *)p, _mm_packus_epi32(lo, hi));
    } else {
        _mm_storeu_si128((__m128i *)p, _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
}

/*
 * ---- Một hàng: n phần tử, stride so (out hoặc y) và sx (x), theo phần tử ----
 * out, y không giao x (bước 9), nên restrict trên out, y là đúng; x được tự chồng (chỉ đọc).
 * y không tự chồng (bước 10), nên mỗi phần tử của y được đọc rồi ghi đúng một lần.
 * Đường nhanh unit-stride: khi so == 1 && sx == 1 (với axpy, sy == 1 chính là so),
 * vòng dùng chỉ số trực tiếp o[i], x[i] (y[i]) thay cho o[i * so], x[i * sx] (cùng offset,
 * cùng thân tính từng phần tử, cùng thứ tự; axpy vẫn hai câu lệnh riêng, không FMA).
 * Mọi trường hợp khác, kể cả broadcast stride 0, dùng đường strided bên dưới đúng nguyên văn.
 */

static void scale_f64(double *restrict o, const double *x, double a, int64_t n, int64_t so,
                      int64_t sx) {
    int64_t i;
    if (so == 1 && sx == 1) {
        for (i = 0; i < n; ++i) {
            o[i] = x[i] * a;
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = x[i * sx] * a;
    }
}

static void scale_f32(float *restrict o, const float *x, float a, int64_t n, int64_t so,
                      int64_t sx) {
    int64_t i;
    if (so == 1 && sx == 1) {
        __m256 va = _mm256_set1_ps(a);
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            _mm256_storeu_ps(o + v, _mm256_mul_ps(_mm256_loadu_ps(x + v), va));
        }
        for (; v < n; ++v) {
            o[v] = x[v] * a;
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = x[i * sx] * a;
    }
}

/* bf16: đổi chính xác sang f32, một phép nhân f32, làm tròn RNE một lần khi ghi. */
static void scale_bf16(uint16_t *restrict o, const uint16_t *x, float a, int64_t n, int64_t so,
                       int64_t sx) {
    int64_t i;
    if (so == 1 && sx == 1) {
        __m256 va = _mm256_set1_ps(a);
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            sa_narrow8(o + v, _mm256_mul_ps(sa_widen8(x + v, 1), va), 1);
        }
        for (; v < n; ++v) {
            o[v] = mll_f32_to_bf16(mll_bf16_to_f32(x[v]) * a);
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = mll_f32_to_bf16(mll_bf16_to_f32(x[i * sx]) * a);
    }
}

/* f16: như bf16. */
static void scale_f16(uint16_t *restrict o, const uint16_t *x, float a, int64_t n, int64_t so,
                      int64_t sx) {
    int64_t i;
    if (so == 1 && sx == 1) {
        __m256 va = _mm256_set1_ps(a);
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            sa_narrow8(o + v, _mm256_mul_ps(sa_widen8(x + v, 0), va), 0);
        }
        for (; v < n; ++v) {
            o[v] = mll_f32_to_f16(mll_f16_to_f32(x[v]) * a);
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        o[i * so] = mll_f32_to_f16(mll_f16_to_f32(x[i * sx]) * a);
    }
}

/* axpy: t = x * a làm tròn trong kiểu tính, rồi y + t làm tròn; hai câu lệnh, không FMA. */
static void axpy_f64(double *restrict y, const double *x, double a, int64_t n, int64_t sy,
                     int64_t sx) {
    int64_t i;
    if (sy == 1 && sx == 1) {
        for (i = 0; i < n; ++i) {
            double t = x[i] * a;
            y[i] = y[i] + t;
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        double t = x[i * sx] * a;
        y[i * sy] = y[i * sy] + t;
    }
}

static void axpy_f32(float *restrict y, const float *x, float a, int64_t n, int64_t sy,
                     int64_t sx) {
    int64_t i;
    if (sy == 1 && sx == 1) {
        __m256 va = _mm256_set1_ps(a);
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            __m256 t = _mm256_mul_ps(_mm256_loadu_ps(x + v), va);
            _mm256_storeu_ps(y + v, _mm256_add_ps(_mm256_loadu_ps(y + v), t));
        }
        for (; v < n; ++v) {
            float t = x[v] * a;
            y[v] = y[v] + t;
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        float t = x[i * sx] * a;
        y[i * sy] = y[i * sy] + t;
    }
}

/* bf16: t và tổng làm tròn ở f32; làm tròn RNE về bf16 một lần khi ghi. */
static void axpy_bf16(uint16_t *restrict y, const uint16_t *x, float a, int64_t n, int64_t sy,
                      int64_t sx) {
    int64_t i;
    if (sy == 1 && sx == 1) {
        __m256 va = _mm256_set1_ps(a);
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            __m256 t = _mm256_mul_ps(sa_widen8(x + v, 1), va);
            sa_narrow8(y + v, _mm256_add_ps(sa_widen8(y + v, 1), t), 1);
        }
        for (; v < n; ++v) {
            float t = mll_bf16_to_f32(x[v]) * a;
            float sv = mll_bf16_to_f32(y[v]) + t;
            y[v] = mll_f32_to_bf16(sv);
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        float t = mll_bf16_to_f32(x[i * sx]) * a;
        float s = mll_bf16_to_f32(y[i * sy]) + t;
        y[i * sy] = mll_f32_to_bf16(s);
    }
}

/* f16: như bf16. */
static void axpy_f16(uint16_t *restrict y, const uint16_t *x, float a, int64_t n, int64_t sy,
                     int64_t sx) {
    int64_t i;
    if (sy == 1 && sx == 1) {
        __m256 va = _mm256_set1_ps(a);
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            __m256 t = _mm256_mul_ps(sa_widen8(x + v, 0), va);
            sa_narrow8(y + v, _mm256_add_ps(sa_widen8(y + v, 0), t), 0);
        }
        for (; v < n; ++v) {
            float t = mll_f16_to_f32(x[v]) * a;
            float sv = mll_f16_to_f32(y[v]) + t;
            y[v] = mll_f32_to_f16(sv);
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        float t = mll_f16_to_f32(x[i * sx]) * a;
        float s = mll_f16_to_f32(y[i * sy]) + t;
        y[i * sy] = mll_f32_to_f16(s);
    }
}

/* Một hàng bắt đầu ở offset (phần tử) oo của out/y và ox của x; chọn hàm theo op và dtype. */
static void sa_row(int32_t op, int32_t dtype, void *od, const void *xd, const sa_alpha *a,
                   int64_t oo, int64_t ox, int64_t n, int64_t so, int64_t sx) {
    if (op == SA_SCALE) {
        switch (dtype) {
        case MLL_F64:
            scale_f64((double *)od + oo, (const double *)xd + ox, a->d, n, so, sx);
            break;
        case MLL_F32:
            scale_f32((float *)od + oo, (const float *)xd + ox, a->f, n, so, sx);
            break;
        case MLL_BF16:
            scale_bf16((uint16_t *)od + oo, (const uint16_t *)xd + ox, a->f, n, so, sx);
            break;
        case MLL_F16:
            scale_f16((uint16_t *)od + oo, (const uint16_t *)xd + ox, a->f, n, so, sx);
            break;
        default:
            break; /* bước 3 đã chặn */
        }
        return;
    }
    switch (dtype) {
    case MLL_F64:
        axpy_f64((double *)od + oo, (const double *)xd + ox, a->d, n, so, sx);
        break;
    case MLL_F32:
        axpy_f32((float *)od + oo, (const float *)xd + ox, a->f, n, so, sx);
        break;
    case MLL_BF16:
        axpy_bf16((uint16_t *)od + oo, (const uint16_t *)xd + ox, a->f, n, so, sx);
        break;
    case MLL_F16:
        axpy_f16((uint16_t *)od + oo, (const uint16_t *)xd + ox, a->f, n, so, sx);
        break;
    default:
        break; /* bước 3 đã chặn */
    }
}

/*
 * Duyệt out/y theo thứ tự hàng; chiều cuối của kế hoạch là vòng trong. Offset của mỗi tensor
 * luôn nằm trong [0, span) đã kiểm ở bước 8 (mỗi lần lùi về 0 trừ đúng stride * chỉ số hiện
 * tại), nên không có tràn số và không tạo con trỏ ra ngoài vùng.
 */
static void sa_run(int32_t op, int32_t dtype, const sa_iter *it, void *od, const void *xd,
                   const sa_alpha *a) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t ox = 0;
    int32_t last = it->nd - 1;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (;;) {
        sa_row(op, dtype, od, xd, a, oo, ox, it->shape[last], it->so[last], it->sx[last]);
        d = last - 1;
        while (d >= 0) {
            if (idx[d] + 1 < it->shape[d]) {
                idx[d] += 1;
                oo += it->so[d];
                ox += it->sx[d];
                break;
            }
            oo -= it->so[d] * idx[d];
            ox -= it->sx[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) {
            break;
        }
    }
}

/* ---- Kiểm ---- */

/* Bước 3: f64, f32, bf16, f16. i64, i32, i8, bool: Quyết định (2). */
static int sa_supported(int32_t dtype) {
    switch (dtype) {
    case MLL_F64:
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16:
        return 1;
    default:
        return 0;
    }
}

/*
 * Bước 4, Quyết định (1): với kiểu tính float, alpha hữu hạn và
 * |alpha| > FLT_MAX là sai; ±inf và NaN hợp lệ. Thử NaN bằng != (so sánh lặng), rồi ±inf bằng so
 * với DBL_MAX, nên không có phép so thứ tự nào trên NaN (Quyết định (6)). Hàm này không
 * đổi kiểu alpha.
 */
static int sa_alpha_ok(int32_t dtype, double alpha) {
    if (dtype == MLL_F64) {
        return 1;
    }
    if (alpha != alpha) {
        return 1; /* NaN */
    }
    if (alpha > DBL_MAX || alpha < -DBL_MAX) {
        return 1; /* +inf, -inf */
    }
    return (alpha <= (double)FLT_MAX && alpha >= -(double)FLT_MAX) ? 1 : 0;
}

/* Kích thước chiều d (đánh số theo nd chiều của out/y) của t; chiều thiếu bên trái là 1. */
static int64_t sa_dim(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    return (k < 0) ? 1 : t->shape[k];
}

/* Stride hiệu dụng của t ở chiều d của out/y: 0 khi chiều đó thiếu hoặc có kích thước 1. */
static int64_t sa_stride(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    if (k < 0 || t->shape[k] == 1) {
        return 0;
    }
    return t->stride[k];
}

/* Bước 5, scale: out.ndim == x.ndim và từng chiều bằng nhau; không broadcast. */
static mll_status scale_check_shape(const mll_tensor *out, const mll_tensor *x) {
    int32_t d;

    if (out->ndim != x->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < out->ndim; ++d) {
        if (out->shape[d] != x->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

/*
 * Bước 5, axpy: broadcast(y.shape, x.shape) == y.shape, tức x.ndim <= y.ndim và mỗi
 * chiều của x (căn phải) bằng chiều tương ứng của y hoặc bằng 1. y không bao giờ broadcast.
 */
static mll_status axpy_check_shape(const mll_tensor *y, const mll_tensor *x) {
    int32_t d;

    if (x->ndim > y->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < y->ndim; ++d) {
        int64_t xn = sa_dim(x, y->ndim, d);
        if (xn != y->shape[d] && xn != 1) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

/*
 * Bước 10: chiều kích thước lớn hơn 1 của out/y có stride khác 0, và out/y không tự chồng.
 * Điều kiện lồng nhau (như bin_check_out_layout của binary.c): sắp theo stride tăng dần,
 * stride[k] > reach[k] với reach[k] = tổng stride[j] * (shape[j] - 1), j < k. Khi đúng với mọi
 * k, hai bộ chỉ số khác nhau cho offset khác nhau (xét chiều lớn nhất mà hai bộ khác nhau).
 */
static mll_status sa_check_dst_layout(const mll_tensor *t) {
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
static int sa_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi v == u * n (v, u >= 0, n >= 1); so bằng phép chia nên không tràn số. */
static int sa_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/*
 * Bước 12, lập kế hoạch duyệt (gọi sau bước 1-11). Bỏ chiều kích thước 1 của out/y: ở đó out/y
 * và x đều chỉ có chỉ số 0. Gộp chiều u (ngoài) với chiều v (trong, ngay sau u) khi
 * stride[u] == stride[v] * shape[v] với cả out/y và x: i * stride[u] + j * stride[v]
 * = (i * shape[v] + j) * stride[v], nên thứ tự và offset giữ nguyên với cả hai tensor.
 * Kiểm lại bất biến của bước 1, 5, 6 (phòng thủ): sai thì MLL_E_INVARIANT, chưa ghi gì.
 */
static mll_status sa_plan(sa_iter *it, const mll_tensor *dst, const mll_tensor *x) {
    int32_t nd = dst->ndim;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;

    it->nd = 0;
    if (nd < 0 || nd > MLL_MAX_DIMS || x->ndim < 0 || x->ndim > nd) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1, 5 */
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        int64_t xn = sa_dim(x, nd, d);
        if (xn != 1 && xn != dst->shape[d]) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 5 */
        }
        if (dst->shape[d] == 1) {
            continue;
        }
        if (dst->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 6 */
        }
        it->shape[n] = dst->shape[d];
        it->so[n] = dst->stride[d];
        it->sx[n] = sa_stride(x, nd, d);
        ++n;
    }
    if (n == 0) {
        n = 1; /* numel = 1: một chiều kích thước 1, mọi stride 0 */
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        if (sa_eq_mul(it->so[w], it->so[r], len) && sa_eq_mul(it->sx[w], it->sx[r], len) &&
            it->shape[w] <= INT64_MAX / len) {
            it->shape[w] *= len;
        } else {
            ++w;
            it->shape[w] = len;
        }
        it->so[w] = it->so[r];
        it->sx[w] = it->sx[r];
    }
    it->nd = w + 1;
    return MLL_OK;
}

/*
 * Đổi alpha sang kiểu tính đúng một lần . Gọi sau bước 4: với dtype khác f64, alpha là
 * NaN, ±inf hoặc |alpha| <= FLT_MAX, nên phép đổi double -> float không ra ngoài miền. f64 không
 * đổi kiểu (mọi alpha hợp lệ, kể cả |alpha| > FLT_MAX).
 */
static sa_alpha sa_make_alpha(int32_t dtype, double alpha) {
    sa_alpha a;
    a.d = alpha;
    a.f = 0.0f;
    if (dtype != MLL_F64) {
        a.f = (float)alpha;
    }
    return a;
}


/* Thân chung của hai op; dst là out (scale) hoặc y (axpy). Thứ tự kiểm đúng như scale_axpy.h. */
static mll_status sa_exec(int32_t op, const mll_tensor *dst, const mll_tensor *x, double alpha) {
    mll_status st;
    uintptr_t dlo = 0u;
    uintptr_t dhi = 0u;
    uintptr_t xlo = 0u;
    uintptr_t xhi = 0u;
    sa_iter it;
    sa_alpha a;

    /* 1: theo thứ tự tham số, out/y rồi x. */
    st = mll_tensor_check(dst);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(x);
    if (st != MLL_OK) {
        return st;
    }
    /* 2 */
    if (x->dtype != dst->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!sa_supported(dst->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4 */
    if (!sa_alpha_ok(dst->dtype, alpha)) {
        return MLL_E_ARG;
    }
    /* 5 */
    st = (op == SA_SCALE) ? scale_check_shape(dst, x) : axpy_check_shape(dst, x);
    if (st != MLL_OK) {
        return st;
    }
    /* 6: out/y rỗng thì không đọc, không ghi gì. */
    if (mll_tensor_is_empty(dst)) {
        return MLL_OK;
    }
    /* 7: sau bước 5, out/y không rỗng kéo theo x không rỗng. */
    if (dst->data == NULL || x->data == NULL) {
        return MLL_E_ARG;
    }
    /* 8 */
    st = mll_tensor_byte_range(dst, &dlo, &dhi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) {
        return st;
    }
    /* 9: kể cả trùng nhau; ngoại lệ inout của y không mở cho x . */
    if (mll_ranges_overlap(dlo, dhi, xlo, xhi)) {
        return MLL_E_ALIAS;
    }
    /* 10 */
    st = sa_check_dst_layout(dst);
    if (st != MLL_OK) {
        return st;
    }
    /* 11 */
    if (sa_misaligned(dst) || sa_misaligned(x)) {
        return MLL_E_LAYOUT;
    }
    /* 12 */
    st = sa_plan(&it, dst, x);
    if (st != MLL_OK) {
        return st;
    }
    a = sa_make_alpha(dst->dtype, alpha);
    /* Từ đây chỉ ghi, không còn đường trả lỗi. */
    sa_run(op, dst->dtype, &it, dst->data, x->data, &a);
    return MLL_OK;
}


/* ---- Hàm công khai đường nhanh ---- */

MLL_API size_t mll_scale_avx2_workspace(const mll_tensor *out, const mll_tensor *x, double alpha) {
    (void)out;
    (void)x;
    (void)alpha;
    return 0;
}

MLL_API mll_status mll_scale_avx2(const mll_tensor *out, const mll_tensor *x, double alpha, void *ws,
                                  size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return sa_exec(SA_SCALE, out, x, alpha);
}

MLL_API size_t mll_axpy_avx2_workspace(const mll_tensor *y, const mll_tensor *x, double alpha) {
    (void)y;
    (void)x;
    (void)alpha;
    return 0;
}

MLL_API mll_status mll_axpy_avx2(const mll_tensor *y, const mll_tensor *x, double alpha, void *ws,
                                 size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return sa_exec(SA_AXPY, y, x, alpha);
}

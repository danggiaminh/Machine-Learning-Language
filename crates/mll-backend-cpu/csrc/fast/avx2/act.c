/*
 * fast/avx2/act.c: mll_silu_avx2 / mll_gelu_avx2. Cùng thứ tự kiểm và mã lỗi
 * (thân kiểm chép nguyên văn). Hàng unit-stride gom 8 phần tử quanh phép tính
 * scalar act_f32 (expf/erff libm) rồi store/narrow vec8: kết quả trùng bit
 * với phép tính scalar libm. SiLU f32 và GELU (cả bf16/f16) tính theo lô bằng
 * mll_expf8/mll_erff8, cũng trùng bit; GELU chỉ đi lô khi erff của libm đúng
 * thuật toán mà mll_erff8 chép. f64/strided giữ scalar nguyên văn. Workspace 0.
 */
#include "g2/act.h"
#include "common/mll_erff.h"
#include "common/mll_expf.h"

#include <float.h>
#include <math.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__) && defined(__F16C__))
#error "fast/avx2/act.c needs AVX2+FMA+F16C"
#endif
#if defined(__FAST_MATH__)
#error "fast/avx2/act.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/avx2/act.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/avx2/act.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/avx2/act.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/avx2/act.c needs IEEE 754 binary32 float and binary64 double"
#endif

#define ACT_SQRT1_2 0.70710678118654752440

/* Phép kích hoạt. ACT_GELU_VEC: GELU với libm đã được dò là khớp mll_erff8. */
enum { ACT_SILU = 1, ACT_GELU = 2, ACT_GELU_VEC = 3 };

/* Kế hoạch duyệt theo chiều của out; so, sx là stride (phần tử) của out, x. */
typedef struct act_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
} act_iter;

/* ---- Công thức (act.h); mỗi phép một câu lệnh, làm tròn một lần ---- */

static double act_silu_f64(double x) {
    double nx = -x;
    double t = exp(nx);
    double d = 1.0 + t;
    double y = x / d;
    return y;
}

static double act_gelu_f64(double x) {
    const double k = ACT_SQRT1_2;
    double a = x * k;
    double e = erf(a);
    double h = x * 0.5;
    double g = 1.0 + e;
    double y = h * g;
    return y;
}

static float act_silu_f32(float x) {
    float nx = -x;
    float t = expf(nx);
    float d = 1.0f + t;
    float y = x / d;
    return y;
}

static float act_gelu_f32(float x) {
    const float k = (float)ACT_SQRT1_2;
    float a = x * k;
    float e = erff(a);
    float h = x * 0.5f;
    float g = 1.0f + e;
    float y = h * g;
    return y;
}

static float act_f32(int op, float x) {
    return (op == ACT_SILU) ? act_silu_f32(x) : act_gelu_f32(x);
}

/*
 * act_f32 cho tám phần tử. GELU theo lô giữ chuỗi phép của act_gelu_f32. Lô có
 * vô cùng hay NaN đi vô hướng: bit NaN tuỳ thứ tự toán hạng.
 */
static __m256 act_f32_8(int op, const float *in) {
    float tmp[8];
    int t;
    if (op == ACT_GELU_VEC) {
        const __m256 x = _mm256_loadu_ps(in);
        const __m256 mag = _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x);
        const __m256 finite = _mm256_cmp_ps(mag, _mm256_set1_ps(INFINITY), _CMP_LT_OQ);
        if (_mm256_movemask_ps(finite) == 0xff) {
            const __m256 a = _mm256_mul_ps(x, _mm256_set1_ps((float)ACT_SQRT1_2));
            const __m256 e = mll_erff8(a);
            const __m256 h = _mm256_mul_ps(x, _mm256_set1_ps(0.5f));
            const __m256 g = _mm256_add_ps(_mm256_set1_ps(1.0f), e);
            return _mm256_mul_ps(h, g);
        }
    }
    for (t = 0; t < 8; ++t) tmp[t] = act_f32(op, in[t]);
    return _mm256_loadu_ps(tmp);
}

/*
 * ---- Một hàng: n phần tử, stride so (out), sx (x) ----
 * out không giao x (bước 8) nên restrict trên out là đúng; x được tự chồng.
 * Đường nhanh unit-stride: khi so == 1 && sx == 1, vòng dùng chỉ số trực tiếp o[i], x[i]
 * thay cho o[i * so], x[i * sx] (cùng offset, cùng thân tính theo phần tử, cùng thứ tự).
 * Mọi trường hợp khác, kể cả stride 0, dùng đường strided bên dưới đúng nguyên văn.
 */

static void act_row_f64(int op, double *restrict o, const double *x, int64_t n, int64_t so,
                        int64_t sx) {
    int64_t i;
    if (so == 1 && sx == 1) {
        if (op == ACT_SILU) {
            for (i = 0; i < n; ++i) {
                o[i] = act_silu_f64(x[i]);
            }
        } else {
            for (i = 0; i < n; ++i) {
                o[i] = act_gelu_f64(x[i]);
            }
        }
        return;
    }
    if (op == ACT_SILU) {
        for (i = 0; i < n; ++i) {
            o[i * so] = act_silu_f64(x[i * sx]);
        }
    } else {
        for (i = 0; i < n; ++i) {
            o[i * so] = act_gelu_f64(x[i * sx]);
        }
    }
}


/* 8 f32 về half. bf16: làn NaN lấy (b >> 16) | 0x40 qua blend như mll_f32_to_bf16;
 * cộng bias làm tròn vào NaN payload cao nhớ tràn qua mũ và dấu, ra số hữu hạn. */
static void act_narrow8(uint16_t *p, __m256 v, int is_bf16) {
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

static void act_row_f32(int op, float *restrict o, const float *x, int64_t n, int64_t so,
                        int64_t sx) {
    int64_t i;
    if (so == 1 && sx == 1) {
        int64_t v = 0;
        if (op == ACT_SILU) {
            /* act_silu_f32 cho tám phần tử một lượt: y = x / (1 + expf(-x)). */
            const __m256 one = _mm256_set1_ps(1.0f);
            const __m256 sign = _mm256_set1_ps(-0.0f);
            for (; v + 8 <= n; v += 8) {
                const __m256 xv = _mm256_loadu_ps(x + v);
                const __m256 t = mll_expf8(_mm256_xor_ps(xv, sign));
                _mm256_storeu_ps(o + v, _mm256_div_ps(xv, _mm256_add_ps(one, t)));
            }
        }
        for (; v + 8 <= n; v += 8) {
            _mm256_storeu_ps(o + v, act_f32_8(op, x + v));
        }
        for (; v < n; ++v) o[v] = act_f32(op, x[v]);
        return;
    }
    if (op == ACT_SILU) {
        for (i = 0; i < n; ++i) {
            o[i * so] = act_silu_f32(x[i * sx]);
        }
    } else {
        for (i = 0; i < n; ++i) {
            o[i * so] = act_gelu_f32(x[i * sx]);
        }
    }
}

/* bf16: nâng f32 chính xác, tính f32, RNE một lần khi ghi. */
static void act_row_bf16(int op, uint16_t *restrict o, const uint16_t *x, int64_t n, int64_t so,
                         int64_t sx) {
    int64_t i;
    if (so == 1 && sx == 1) {
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            float tmp[8];
            int t;
            for (t = 0; t < 8; ++t) tmp[t] = mll_bf16_to_f32(x[v + t]);
            act_narrow8(o + v, act_f32_8(op, tmp), 1);
        }
        for (; v < n; ++v) {
            float xf = mll_bf16_to_f32(x[v]);
            o[v] = mll_f32_to_bf16(act_f32(op, xf));
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        float xf = mll_bf16_to_f32(x[i * sx]);
        float yf = act_f32(op, xf);
        o[i * so] = mll_f32_to_bf16(yf);
    }
}

/* f16: như bf16. */
static void act_row_f16(int op, uint16_t *restrict o, const uint16_t *x, int64_t n, int64_t so,
                        int64_t sx) {
    int64_t i;
    if (so == 1 && sx == 1) {
        int64_t v = 0;
        for (; v + 8 <= n; v += 8) {
            float tmp[8];
            int t;
            for (t = 0; t < 8; ++t) tmp[t] = mll_f16_to_f32(x[v + t]);
            act_narrow8(o + v, act_f32_8(op, tmp), 0);
        }
        for (; v < n; ++v) {
            float xf = mll_f16_to_f32(x[v]);
            o[v] = mll_f32_to_f16(act_f32(op, xf));
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        float xf = mll_f16_to_f32(x[i * sx]);
        float yf = act_f32(op, xf);
        o[i * so] = mll_f32_to_f16(yf);
    }
}

/* Một hàng bắt đầu ở offset (phần tử) oo, ox; chọn hàm theo dtype. */
static void act_row(int op, int32_t dtype, void *od, const void *xd, int64_t oo, int64_t ox,
                    int64_t n, int64_t so, int64_t sx) {
    switch (dtype) {
    case MLL_F64:
        act_row_f64(op, (double *)od + oo, (const double *)xd + ox, n, so, sx);
        break;
    case MLL_F32:
        act_row_f32(op, (float *)od + oo, (const float *)xd + ox, n, so, sx);
        break;
    case MLL_BF16:
        act_row_bf16(op, (uint16_t *)od + oo, (const uint16_t *)xd + ox, n, so, sx);
        break;
    case MLL_F16:
        act_row_f16(op, (uint16_t *)od + oo, (const uint16_t *)xd + ox, n, so, sx);
        break;
    default:
        break; /* bước 3, 11 đã chặn */
    }
}

/* Duyệt out theo thứ tự hàng như mf_run; offset luôn nằm trong khoảng đã kiểm ở bước 7. */
static void act_run(int op, int32_t dtype, const act_iter *it, void *od, const void *xd) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t ox = 0;
    int32_t last = it->nd - 1;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    /* Một lần dò mỗi lời gọi, chỉ khi có hàng đủ dài để đi lô. */
    if (op == ACT_GELU && dtype != MLL_F64 && it->so[last] == 1 && it->sx[last] == 1 &&
        it->shape[last] >= 8 && mll_erff8_matches_libm()) {
        op = ACT_GELU_VEC;
    }
    for (;;) {
        act_row(op, dtype, od, xd, oo, ox, it->shape[last], it->so[last], it->sx[last]);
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

/* Bước 3: chỉ dtype số thực. */
static int act_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1
                                                                                          : 0;
}

/* Bước 4: out.shape == x.shape, không broadcast. */
static mll_status act_check_shape(const mll_tensor *out, const mll_tensor *x) {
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

/* Bước 9: chép mf_check_dst_layout của masked_fill.c (stride 0, điều kiện lồng nhau). */
static mll_status act_check_dst_layout(const mll_tensor *t) {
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
        /* reach <= span - 1 đã kiểm ở bước 7; giữ để không bao giờ tràn số có dấu. */
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Bước 10: data căn theo kích thước phần tử. */
static int act_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi v == u * n (n >= 1); so bằng phép chia nên không tràn số. */
static int act_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/*
 * Bước 11, như mf_plan của masked_fill.c, rút còn out và x. Bỏ chiều kích thước 1 của out; gộp
 * chiều u (ngoài) với v (trong) khi stride[u] == stride[v] * shape[v] với cả out và x. Kiểm lại
 * bất biến của bước 1, 3, 4, 5 (phòng thủ): sai thì MLL_E_INVARIANT, chưa ghi gì.
 */
static mll_status act_plan(act_iter *it, const mll_tensor *out, const mll_tensor *x) {
    int32_t nd = out->ndim;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;

    it->nd = 0;
    if (nd < 0 || nd > MLL_MAX_DIMS || x->ndim != nd) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1, 4 */
    }
    if (!act_supported(out->dtype) || x->dtype != out->dtype) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 2, 3 */
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
    }
    for (d = 0; d < nd; ++d) {
        if (x->shape[d] != out->shape[d]) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 4 */
        }
        if (out->shape[d] == 1) {
            continue;
        }
        if (out->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 5 */
        }
        it->shape[n] = out->shape[d];
        it->so[n] = out->stride[d];
        it->sx[n] = x->stride[d];
        ++n;
    }
    if (n == 0) {
        n = 1; /* numel = 1: một chiều kích thước 1, mọi stride 0 */
    }
    w = 0;
    for (r = 1; r < n; ++r) {
        int64_t len = it->shape[r];
        if (act_eq_mul(it->so[w], it->so[r], len) && act_eq_mul(it->sx[w], it->sx[r], len) &&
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

/* Thân chung của mll_silu, mll_gelu. Thứ tự kiểm đúng như act.h. */
static mll_status act_exec(int op, const mll_tensor *out, const mll_tensor *x) {
    mll_status st;
    uintptr_t olo = 0u;
    uintptr_t ohi = 0u;
    uintptr_t xlo = 0u;
    uintptr_t xhi = 0u;
    act_iter it;

    /* 1: theo thứ tự tham số. */
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(x);
    if (st != MLL_OK) {
        return st;
    }
    /* 2 */
    if (x->dtype != out->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!act_supported(out->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4 */
    st = act_check_shape(out, x);
    if (st != MLL_OK) {
        return st;
    }
    /* 5: out rỗng thì không đọc, không ghi gì. */
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /* 6: sau bước 4, out không rỗng kéo theo x không rỗng. */
    if (out->data == NULL || x->data == NULL) {
        return MLL_E_ARG;
    }
    /* 7 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) {
        return st;
    }
    /* 8: kể cả trùng nhau. */
    if (mll_ranges_overlap(olo, ohi, xlo, xhi)) {
        return MLL_E_ALIAS;
    }
    /* 9 */
    st = act_check_dst_layout(out);
    if (st != MLL_OK) {
        return st;
    }
    /* 10 */
    if (act_misaligned(out) || act_misaligned(x)) {
        return MLL_E_LAYOUT;
    }
    /* 11 */
    st = act_plan(&it, out, x);
    if (st != MLL_OK) {
        return st;
    }
    if (op != ACT_SILU && op != ACT_GELU) {
        return MLL_E_INVARIANT; /* chỉ gọi từ hai hàm công khai bên dưới */
    }
    /* 12: từ đây chỉ ghi, không còn đường trả lỗi. */
    act_run(op, out->dtype, &it, out->data, x->data);
    return MLL_OK;
}


MLL_API size_t mll_silu_avx2_workspace(const mll_tensor *out, const mll_tensor *x) {
    (void)out; (void)x; return 0;
}
MLL_API mll_status mll_silu_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                 size_t ws_bytes) {
    (void)ws; (void)ws_bytes; return act_exec(ACT_SILU, out, x);
}
MLL_API size_t mll_gelu_avx2_workspace(const mll_tensor *out, const mll_tensor *x) {
    (void)out; (void)x; return 0;
}
MLL_API mll_status mll_gelu_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                 size_t ws_bytes) {
    (void)ws; (void)ws_bytes; return act_exec(ACT_GELU, out, x);
}

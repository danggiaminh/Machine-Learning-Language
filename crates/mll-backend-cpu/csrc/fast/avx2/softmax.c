/*
 * fast/avx2/softmax.c: mll_softmax_avx2 — đường nhanh AVX2 của mll_softmax (g2/softmax.h).
 * Cùng chữ ký DPS, cùng thứ tự kiểm và mã lỗi với đường ref; khác chỉ ở bước 12.
 *
 * Chép nguyên văn từ ../../g2/softmax.c (bản scalar một-lượt-exp, W02): struct sm_iter, ba
 * hàm hàng scalar sm_row_f64/sm_row_f32_pure/sm_row_f32_half cùng sm_load_f32/sm_store_f32,
 * toàn bộ hàm kiểm (sm_supported, sm_check_shape, sm_check_dst_layout, sm_misaligned,
 * sm_eq_mul, sm_plan) và thân kiểm bước 1-11 trong fa_exec dưới đây. Thứ tự kiểm và mã lỗi
 * không đổi một bước. Phần mới là fa_exp8/fa_row_f32_vec và cách chọn row-kernel ở fa_row.
 *
 * Hàng vectơ (chỉ khi đã qua kiểm chung và thỏa cả ba: dtype f32, stride chiều cuối của x
 * và out đều bằng 1, N >= 8 ở mức chọn; fa_row_f32_vec tự xử lý tail < 8):
 * lượt 1 max vectơ kèm phát hiện NaN (cmp UNORD + movemask) từng khối 8 — hàng chứa NaN
 * hoặc max không hữu hạn (+inf, toàn -inf) quay về đúng hàng scalar của ref, out chưa bị
 * ghi trước quyết định này; lượt 2 d = x - m, e = exp8, lưu e vào out (out làm đệm trung
 * gian: hợp lệ vì bước kiểm 8 cấm alias với x và bước 9 cấm out tự chồng — tiền điều kiện
 * ghi ở g2/softmax.h, mục đường nhanh), cộng dồn 4 accumulator theo khối 8; lượt 3 nhân
 * toàn hàng với 1/s (một lần mỗi hàng, s >= 1 với hàng hữu hạn) tại chỗ. Kết quả khác ref
 * tối đa vài ULP của exp xấp xỉ nên so theo dung sai, không so bit.
 * Mọi hàng không thỏa điều kiện vectơ chạy nguyên văn row scalar một-lượt-exp của ref
 * (bit-identical với ref trên hàng đó). Workspace vẫn 0 như ref (thiết kế đệm out).
 */
#include "g2/softmax.h"

#include <float.h>
#include <math.h>

/* Cần cờ đường nhanh (cflags-fast.txt: -mavx2 -mfma -mf16c). Không dùng
 * pragma/attribute target để lách cờ: việc tách cờ thuộc lane build riêng. */
#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/avx2/softmax.c needs AVX2+FMA (__AVX2__ and __FMA__): build CSRC/fast/** with cflags-fast.txt (-mavx2 -mfma)"
#endif

#include <immintrin.h>

#if defined(__FAST_MATH__)
#error "fast/avx2/softmax.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/avx2/softmax.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/avx2/softmax.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
/* Khối #error chung; mẫu scale_axpy.c:11-27. Không cấm FMA intrinsic:
 * đường nhanh dùng _mm256_fmadd_ps/_mm256_fnmadd_ps tường minh theo thiết kế. */
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/avx2/softmax.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/avx2/softmax.c needs IEEE 754 binary32 float and binary64 double"
#endif

/*
 * Kế hoạch duyệt (chép từ g2/softmax.c). Chiều hàng (shape[:-1] sau khi bỏ chiều 1 và gộp):
 * nd chiều (có thể 0), shape, so, sx (stride phần tử của out, x). Chiều cuối: n phần tử,
 * stride son (out), sxn (x).
 */
typedef struct sm_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t n;
    int64_t son;
    int64_t sxn;
} sm_iter;

/* ---- Hàng scalar: chép nguyên văn từ g2/softmax.c (đường ref một lượt exp) ---- */

/*
 * f64. out không giao x (bước 8) nên restrict trên o là đúng; x được tự chồng.
 * out còn chứa e_j tạm giữa lượt cộng tổng và lượt chuẩn hóa: bước 8, 9 bảo đảm
 * không alias x và không tự chồng nên vị trí nào ghi e_j thì đọc lại đúng vị trí đó.
 * v != v là phép thử NaN (không cần isnan, -ffinite-math-only đã bị chặn ở trên).
 */
static void sm_row_f64(double *restrict o, const double *x, int64_t n, int64_t so,
                       int64_t sx) {
    double m = x[0];
    double s = 0.0;
    int64_t j;

    for (j = 1; j < n; ++j) {
        double v = x[j * sx];
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) {
            m = v;
        }
    }
    /* Một lượt exp duy nhất: e_j lưu vào out, lượt sau đọc lại e_j từ out. */
    for (j = 0; j < n; ++j) {
        double v = x[j * sx];
        double d = v - m;
        double e = exp(d);
        s = s + e;
        o[j * so] = e;
    }
    for (j = 0; j < n; ++j) {
        double e = o[j * so];
        double y = e / s;
        o[j * so] = y;
    }
}

/*
 * f32 thuần. Kiểu tính và kiểu out trùng nhau nên một lượt expf là đủ: e_j lưu vào
 * out làm scratch giữa lượt cộng tổng và lượt chuẩn hóa (như sm_row_f64). Đọc x trực
 * tiếp cho cùng giá trị như qua sm_load_f32 ở dtype f32.
 */
static void sm_row_f32_pure(float *restrict o, const float *x, int64_t n, int64_t so,
                            int64_t sx) {
    float m = x[0];
    float s = 0.0f;
    int64_t j;

    for (j = 1; j < n; ++j) {
        float v = x[j * sx];
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) {
            m = v;
        }
    }
    for (j = 0; j < n; ++j) {
        float v = x[j * sx];
        float d = v - m;
        float e = expf(d);
        s = s + e;
        o[j * so] = e;
    }
    for (j = 0; j < n; ++j) {
        float e = o[j * so];
        float y = e / s;
        o[j * so] = y;
    }
}

/* Đọc phần tử i (offset phần tử) của x kiểu f32/bf16/f16, nâng lên f32 chính xác. */
static float sm_load_f32(int32_t dtype, const void *x, int64_t i) {
    if (dtype == MLL_F32) {
        return ((const float *)x)[i];
    }
    if (dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)x)[i]);
    }
    return mll_f16_to_f32(((const uint16_t *)x)[i]);
}

/* Ghi y (f32) vào phần tử i của out; bf16, f16 làm tròn RNE đúng một lần. */
static void sm_store_f32(int32_t dtype, void *o, int64_t i, float y) {
    if (dtype == MLL_F32) {
        ((float *)o)[i] = y;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)o)[i] = mll_f32_to_bf16(y);
    } else {
        ((uint16_t *)o)[i] = mll_f32_to_f16(y);
    }
}

/*
 * bf16, f16: tính ở f32 nhưng vẫn hai lượt expf như trước. e_j kiểu tính f32 không
 * lưu vào out 16-bit được mà không làm tròn sớm một lần, sẽ đổi bit kết quả cuối;
 * tile ngăn xếp kích thước cố định cũng không chứa trọn hàng có N tùy ý.
 */
static void sm_row_f32_half(int32_t dtype, void *o, const void *x, int64_t n, int64_t so,
                            int64_t sx) {
    float m = sm_load_f32(dtype, x, 0);
    float s = 0.0f;
    int64_t j;

    for (j = 1; j < n; ++j) {
        float v = sm_load_f32(dtype, x, j * sx);
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) {
            m = v;
        }
    }
    for (j = 0; j < n; ++j) {
        float v = sm_load_f32(dtype, x, j * sx);
        float d = v - m;
        float e = expf(d);
        s = s + e;
    }
    for (j = 0; j < n; ++j) {
        float v = sm_load_f32(dtype, x, j * sx);
        float d = v - m;
        float e = expf(d);
        float y = e / s;
        sm_store_f32(dtype, o, j * so, y);
    }
}

/* ---- exp vectơ 8-lane kiểu Cephes (đường nhanh) ---- */

/*
 * exp(d) cho 8 lane; gọi với hàng đã kiểm: m hữu hạn và không có NaN nên d <= 0 hoặc
 * d = -inf (phần tử -inf trong hàng hữu hạn). Giảm khoảng Cody-Waite hai đoạn: k =
 * round_to_nearest_even(dc * log2e) qua round_ps + cvtps (không cộng 0.5); r = dc -
 * k*ln2_hi - k*ln2_lo với |r| <= ln2/2 (dc đã kẹp dưới -126*ln2, xem dưới); đa thức
 * chẵn/lẻ trên z = r*r bằng fmadd tường minh, một biến z, hai Horner (một đa thức thuần
 * z cộng (1 + r) không biểu diễn được các số hạng lẻ r^3, r^5, ... nên tách chẵn/lẻ);
 * hệ số là 1/k! viết dạng biểu thức hằng, sai số cắt < 3e-10 tương đối nên chỉ còn
 * làm tròn f32 vài ULP. 2^k dựng bằng dịch mũ thỉ (k + 127) << 23.
 * Kẹp dc >= -126*ln2 giữ k >= -126 nên dịch mũ không tràn và r luôn nhỏ; lane bị kẹp
 * có exp thật < 2^-126 ≈ 1.2e-38 nên sai số tuyệt đối <= 2^-126, nhỏ hơn nhiều atol
 * (f32: 1e-6). Lane d < -100 (kể cả -inf) mask về 0.0 bằng blend sau đa thức:
 * exp(-100) ≈ 3.7e-44 < atol, và sau khi chia cho s >= 1 đóng góp vẫn không đáng kể.
 */
static __m256 fa_exp8(__m256 d) {
    const __m256 floor_d = _mm256_set1_ps(-87.336544f); /* -126 * ln2 (xấp xỉ f32) */
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);     /* cephes exp_C1 */
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f); /* cephes exp_C2 */
    __m256 dc = _mm256_max_ps(d, floor_d);
    __m256 kr = _mm256_round_ps(_mm256_mul_ps(dc, log2e),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256i ki = _mm256_cvtps_epi32(kr); /* -126..0 với dc đã kẹp và d <= 0 */
    __m256 kf = _mm256_cvtepi32_ps(ki);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, dc);
    __m256 z;
    __m256 e;
    __m256 o;
    __m256i bits;
    __m256 tiny;

    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    z = _mm256_mul_ps(r, r);
    /* Phần chẵn: 1 + z/2! + z^2/4! + z^3/6! + z^4/8! + z^5/10! (Horner trên z). */
    e = _mm256_set1_ps(1.0f / 3628800.0f);
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f / 40320.0f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f / 720.0f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f / 24.0f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(0.5f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f));
    /* Phần lẻ: 1 + z/3! + z^2/5! + z^3/7! + z^4/9! (Horner trên z). */
    o = _mm256_set1_ps(1.0f / 362880.0f);
    o = _mm256_fmadd_ps(o, z, _mm256_set1_ps(1.0f / 5040.0f));
    o = _mm256_fmadd_ps(o, z, _mm256_set1_ps(1.0f / 120.0f));
    o = _mm256_fmadd_ps(o, z, _mm256_set1_ps(1.0f / 6.0f));
    o = _mm256_fmadd_ps(o, z, _mm256_set1_ps(1.0f));
    e = _mm256_fmadd_ps(r, o, e);
    bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    e = _mm256_mul_ps(e, _mm256_castsi256_ps(bits));
    tiny = _mm256_cmp_ps(d, _mm256_set1_ps(-100.0f), _CMP_LT_OQ);
    e = _mm256_blendv_ps(e, _mm256_setzero_ps(), tiny);
    return e;
}

/* exp scalar cho tail < 8 của hàng vectơ: cùng ngưỡng kẹp/mask như fa_exp8, một expf. */
static float fa_exp_tail(float d) {
    float e;

    if (d < -100.0f) {
        return 0.0f; /* kể cả d = -inf */
    }
    if (d < -87.336544f) {
        return expf(-87.336544f);
    }
    e = expf(d);
    return e;
}

/* Giảm ngang 8 lane: cộng cây (lo + hi) rồi xáo trộn; thứ tự khác ref, dung sai */
static float fa_hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_ps(s, _mm_shuffle_ps(s, s, _MM_SHUFFLE(0, 1, 0, 1)));
    return _mm_cvtss_f32(s);
}

/* Max ngang 8 lane (chỉ gọi khi không lane nào là NaN). */
static float fa_hmax8(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 0, 3, 2)));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(0, 1, 0, 1)));
    return _mm_cvtss_f32(m);
}

/*
 * Một hàng f32 unit-stride bằng vectơ (fa_row chỉ gọi khi n >= 8). o không giao x và
 * không tự chồng (bước 8, 9) nên dùng o làm đệm e_j là hợp lệ. Hàng chứa NaN hoặc max
 * không hữu hạn: chạy đúng sm_row_f32_pure của hàng đó (cả hàng NaN như ref) — quyết
 * định này xảy ra trước mọi lần ghi vào o.
 */
static void fa_row_f32_vec(float *restrict o, const float *x, int64_t n) {
    __m256 vm = _mm256_set1_ps(-INFINITY);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    __m256 mv;
    float m;
    float s;
    float stail = 0.0f;
    float inv;
    __m256 vinv;
    int64_t j = 0;
    int64_t nb;
    int64_t b = 0;

    /* Lượt 1: max vectơ kèm phát hiện NaN từng khối 8 (cmp UNORD + movemask). */
    while (j + 8 <= n) {
        __m256 v = _mm256_loadu_ps(x + j);
        if (_mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)) != 0) {
            sm_row_f32_pure(o, x, n, 1, 1);
            return;
        }
        vm = _mm256_max_ps(vm, v);
        j += 8;
    }
    m = fa_hmax8(vm);
    while (j < n) {
        float v = x[j];
        if (v != v) {
            sm_row_f32_pure(o, x, n, 1, 1);
            return;
        }
        if (v > m) {
            m = v;
        }
        ++j;
    }
    if (!isfinite(m)) { /* +inf, toàn -inf, hoặc NaN còn sót: đúng ngữ nghĩa ref */
        sm_row_f32_pure(o, x, n, 1, 1);
        return;
    }
    /* Lượt 2: e = exp8(x - m) lưu vào out; 4 accumulator theo làn của khối 8. */
    mv = _mm256_set1_ps(m);
    nb = n / 8;
    while (b + 4 <= nb) {
        __m256 e0 = fa_exp8(_mm256_sub_ps(_mm256_loadu_ps(x + b * 8), mv));
        __m256 e1 = fa_exp8(_mm256_sub_ps(_mm256_loadu_ps(x + (b + 1) * 8), mv));
        __m256 e2 = fa_exp8(_mm256_sub_ps(_mm256_loadu_ps(x + (b + 2) * 8), mv));
        __m256 e3 = fa_exp8(_mm256_sub_ps(_mm256_loadu_ps(x + (b + 3) * 8), mv));
        _mm256_storeu_ps(o + b * 8, e0);
        _mm256_storeu_ps(o + (b + 1) * 8, e1);
        _mm256_storeu_ps(o + (b + 2) * 8, e2);
        _mm256_storeu_ps(o + (b + 3) * 8, e3);
        acc0 = _mm256_add_ps(acc0, e0);
        acc1 = _mm256_add_ps(acc1, e1);
        acc2 = _mm256_add_ps(acc2, e2);
        acc3 = _mm256_add_ps(acc3, e3);
        b += 4;
    }
    while (b < nb) {
        __m256 e = fa_exp8(_mm256_sub_ps(_mm256_loadu_ps(x + b * 8), mv));
        _mm256_storeu_ps(o + b * 8, e);
        acc0 = _mm256_add_ps(acc0, e);
        ++b;
    }
    j = nb * 8;
    while (j < n) {
        float d = x[j] - m;
        float e = fa_exp_tail(d);
        o[j] = e;
        stail = stail + e;
        ++j;
    }
    /* Cộng cây 4 accumulator cuối hàng, cộng tổng tail scalar. Phần tử đạt max cho
     * e = 1 chính xác ở cả khối vectơ (r = 0, 2^0) lẫn tail (expf(0)) nên s >= 1. */
    s = fa_hsum8(_mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3)));
    s = s + stail;
    inv = 1.0f / s;
    vinv = _mm256_set1_ps(inv);
    /* Lượt 3: nhân tại chỗ với 1/s (một phép cho cả hàng thay chia từng phần tử). */
    b = 0;
    while (b < nb) {
        __m256 e = _mm256_loadu_ps(o + b * 8);
        _mm256_storeu_ps(o + b * 8, _mm256_mul_ps(e, vinv));
        ++b;
    }
    j = nb * 8;
    while (j < n) {
        float e = o[j];
        float y = e * inv;
        o[j] = y;
        ++j;
    }
}

/*
 * Một hàng bắt đầu ở offset (phần tử) oo, ox. Chọn row-kernel vectơ chỉ khi dtype f32,
 * stride chiều cuối của cả out và x bằng 1, và n >= 8; mọi trường hợp còn lại (f64,
 * bf16, f16, stride cuối khác 1, n < 8) chạy đúng row scalar của ref. Việc chọn này
 * không đổi mã trạng thái: hàng nào cũng ghi trọn hàng và không có đường trả lỗi.
 * CPU không tự kiểm cpuid trong kernel: chọn symbol là việc của runtime.
 */
static void fa_row(int32_t dtype, void *od, const void *xd, int64_t oo, int64_t ox,
                   const sm_iter *it) {
    if (dtype == MLL_F32 && it->son == 1 && it->sxn == 1 && it->n >= 8) {
        fa_row_f32_vec((float *)od + oo, (const float *)xd + ox, it->n);
        return;
    }
    switch (dtype) {
    case MLL_F64:
        sm_row_f64((double *)od + oo, (const double *)xd + ox, it->n, it->son, it->sxn);
        break;
    case MLL_F32:
        sm_row_f32_pure((float *)od + oo, (const float *)xd + ox, it->n, it->son, it->sxn);
        break;
    case MLL_BF16:
    case MLL_F16:
        sm_row_f32_half(dtype, (uint16_t *)od + oo, (const uint16_t *)xd + ox, it->n, it->son,
                        it->sxn);
        break;
    default:
        break; /* bước 3, 11 đã chặn */
    }
}

/* Duyệt các hàng theo thứ tự hàng (như sm_run của ref). */
static void fa_run(int32_t dtype, const sm_iter *it, void *od, const void *xd) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t oo = 0;
    int64_t ox = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (;;) {
        fa_row(dtype, od, xd, oo, ox, it);
        d = it->nd - 1;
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

/* ---- Kiểm: chép nguyên văn từ g2/softmax.c ---- */

/* Bước 3: chỉ dtype số thực. */
static int sm_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1
                                                                                          : 0;
}

/* Bước 4: x.ndim >= 1, out.shape == x.shape, không broadcast. */
static mll_status sm_check_shape(const mll_tensor *out, const mll_tensor *x) {
    int32_t d;

    if (x->ndim < 1 || out->ndim != x->ndim) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < out->ndim; ++d) {
        if (out->shape[d] != x->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

/* Bước 9: chép act_check_dst_layout của act.c (stride 0, điều kiện lồng nhau). */
static mll_status sm_check_dst_layout(const mll_tensor *t) {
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
static int sm_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* 1 khi v == u * n (n >= 1); so bằng phép chia nên không tràn số. */
static int sm_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) {
        return 0;
    }
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/*
 * Bước 11. Chiều cuối giữ nguyên làm vòng trong (kể cả khi dài 1). Chiều hàng (0..ndim-2): bỏ
 * chiều kích thước 1; gộp chiều u (ngoài) với v (trong) khi stride[u] == stride[v] * shape[v] với
 * cả out và x. Kiểm lại bất biến của bước 1, 3, 4, 5 (phòng thủ): sai thì MLL_E_INVARIANT,
 * chưa ghi gì.
 */
static mll_status sm_plan(sm_iter *it, const mll_tensor *out, const mll_tensor *x) {
    int32_t nd = out->ndim;
    int32_t n = 0;
    int32_t d;
    int32_t w;
    int32_t r;

    it->nd = 0;
    it->n = 0;
    it->son = 0;
    it->sxn = 0;
    if (nd < 1 || nd > MLL_MAX_DIMS || x->ndim != nd) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1, 4 */
    }
    if (!sm_supported(out->dtype) || x->dtype != out->dtype) {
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
        if (out->shape[d] < 1) {
            return MLL_E_INVARIANT; /* numel = 0 đã trả ở bước 5 */
        }
    }
    /* Chiều cuối. */
    it->n = out->shape[nd - 1];
    it->son = out->stride[nd - 1];
    it->sxn = x->stride[nd - 1];
    /* Chiều hàng. */
    for (d = 0; d < nd - 1; ++d) {
        if (out->shape[d] == 1) {
            continue;
        }
        it->shape[n] = out->shape[d];
        it->so[n] = out->stride[d];
        it->sx[n] = x->stride[d];
        ++n;
    }
    if (n > 0) {
        w = 0;
        for (r = 1; r < n; ++r) {
            int64_t len = it->shape[r];
            if (sm_eq_mul(it->so[w], it->so[r], len) && sm_eq_mul(it->sx[w], it->sx[r], len) &&
                it->shape[w] <= INT64_MAX / len) {
                it->shape[w] *= len;
            } else {
                ++w;
                it->shape[w] = len;
            }
            it->so[w] = it->so[r];
            it->sx[w] = it->sx[r];
        }
        n = w + 1;
    }
    it->nd = n; /* 0: chỉ một hàng */
    return MLL_OK;
}

/* Thân của mll_softmax_avx2. Thứ tự kiểm đúng như softmax.h (bước 1-11 chép từ ref). */
static mll_status fa_exec(const mll_tensor *out, const mll_tensor *x) {
    mll_status st;
    uintptr_t olo = 0u;
    uintptr_t ohi = 0u;
    uintptr_t xlo = 0u;
    uintptr_t xhi = 0u;
    sm_iter it;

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
    if (!sm_supported(out->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4 */
    st = sm_check_shape(out, x);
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
    st = sm_check_dst_layout(out);
    if (st != MLL_OK) {
        return st;
    }
    /* 10 */
    if (sm_misaligned(out) || sm_misaligned(x)) {
        return MLL_E_LAYOUT;
    }
    /* 11 */
    st = sm_plan(&it, out, x);
    if (st != MLL_OK) {
        return st;
    }
    if (it.n < 1) {
        return MLL_E_INVARIANT; /* bước 5 đã trả khi numel = 0 */
    }
    /* 12: từ đây chỉ ghi, không còn đường trả lỗi. Khác ref duy nhất ở lựa chọn
     * row-kernel trong fa_run (vectơ cho hàng đủ điều kiện, scalar nguyên văn còn lại). */
    fa_run(out->dtype, &it, out->data, x->data);
    return MLL_OK;
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_softmax_avx2_workspace(const mll_tensor *out, const mll_tensor *x) {
    (void)out;
    (void)x;
    return 0;
}

MLL_API mll_status mll_softmax_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                   size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return fa_exec(out, x);
}

/*
 * fast/dense_attention.c: mll_dense_attention_avx2 — đường nhanh của
 * mll_dense_attention (ref/dense_attention.h, mục "Đường nhanh").
 *
 * Cùng chữ ký DPS, cùng thứ tự kiểm và mã lỗi với đường ref ở bước 1-11;
 * bước 12 là kiểm workspace theo tiền lệ paged_attention (need tràn ->
 * MLL_E_UNSUPPORTED; thiếu/không căn 64 -> MLL_E_WORKSPACE; ws giao tensor
 * -> MLL_E_ALIAS), bước 13 là lập kế hoạch phòng thủ, bước 14 là tính.
 *
 * Thân tính blocked + online softmax + hai GEMM nhỏ qua mll_matmul sẵn có
 * (gọi trong C; descriptor lát dựng trên stack, thuần theo lát, không cấp
 * phát). Không gọi thẳng cblas_sgemm/cblas_dgemm từ file này: ngoại lệ
 * chỉ phủ ref/matmul.c. Exp trong đường blocked dùng vector exp8
 * (`fa_exp8_ps`, FMA Horner) cho scores trong ws theo dung sai;
 * hàng causal/scalar (W2) vẫn dùng scalar `expf` của libm. File dùng
 * intrinsic AVX2 cho exp8 và các vec row bên dưới; phần thắng nằm ở
 * GEMM của OpenBLAS cộng các vòng vec này.
 * Thứ tự cộng khác ref (GEMM + rescale online) nên kết quả so theo dung
 * sai, không so bit. Hàng có NaN hay inf (điểm hoặc acc) gọi lại chính kernel ref cho
 * riêng hàng đó (fa_ref_row) nên trùng bit với ref, kể cả bit của NaN.
 *
 * Khối: Lb = FA_BLOCK_Q hàng truy vấn x Sb = FA_BLOCK_K khóa mỗi lượt.
 * Ứng viên thay thế của R09 (Lb=32, Sb=128) chỉ là hai hằng đặt tên ngay
 * dưới khối guard: tester ablation đổi giá trị ở đây sau; file này không
 * có cơ chế chọn khối động.
 */
#include "ref/dense_attention.h"

#include "fast/nan_scan.h"
#include "ref/matmul.h"

#include <float.h>
#include <limits.h>
#include <math.h>

#include <immintrin.h>

/* Cần cờ đường nhanh (cflags-fast.txt: -mavx2 -mfma -mf16c). Không dùng
 * pragma/attribute target để lách cờ: việc tách cờ thuộc lane build riêng. */
#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/dense_attention.c needs AVX2+FMA (__AVX2__ and __FMA__): build CSRC/fast/** with cflags-fast.txt (-mavx2 -mfma -mf16c)"
#endif

#if defined(__FAST_MATH__)
#error "fast/dense_attention.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/dense_attention.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/dense_attention.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/dense_attention.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/dense_attention.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* need là int64_t không âm, đổi sang size_t không mất giá trị (đích linux x86_64). */
_Static_assert(SIZE_MAX >= (uint64_t)INT64_MAX, "size_t must hold every non-negative int64_t");
_Static_assert(sizeof(double) == 8, "double must be binary64");

/* Kích thước khối mặc định đợt này (R09): ứng viên thay thế Lb=32/Sb=128
 * đổi đúng hai hằng này khi ablation. */
#define FA_BLOCK_Q 64
#define FA_BLOCK_K 64

/*
 * Kế hoạch duyệt theo lát batch đã broadcast (chép từ ref/dense_attention.c
 * bản W01: struct da_plan và thân kiểm bước 1-5, đổi tiền tố da_ thành
 * fa_). batch_* là số chiều batch của out (= max(batch của q, batch của
 * k)) và stride hiệu dụng của từng chiều batch (0 cho chiều vắng
 * mặt/broadcast).
 */
typedef struct fa_plan {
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
    double scale; /* f64 giữ nguyên, f32-kind đổi sang float ở bước ghi */
} fa_plan;

/* Ngữ cảnh tính một lời gọi (dựng ở bước 13 từ plan + lay). Stride lát
 * theo phần tử của hai chiều cuối từng tensor gốc. */
typedef struct fa_ctx {
    int32_t dtype;
    int32_t is_causal;
    int64_t L;
    int64_t S;
    int64_t D;
    int64_t sq0;
    int64_t sq1;
    int64_t sk0;
    int64_t sk1;
    int64_t sv0;
    int64_t sv1;
    int64_t so0;
    int64_t so1;
    float sc32;
    double sc64;
    int gemm_ok; /* layout lát của Q/K^T/V đều thuộc tập cblas mll_matmul nhận */
    unsigned char *wsb;
    size_t off_scores;
    size_t off_tmp;
    size_t off_acc;
    size_t off_m;
    size_t off_l;
} fa_ctx;

/* Bố cục ws (bước 12 và _workspace; công thức ở ref/dense_attention.h, mục
 * Đường nhanh). Offset theo byte; mỗi offset đầu đoạn là bội của acc
 * (4 với f32-kind, 8 với f64) nên cast sang con trỏ float/double đúng căn. */
typedef struct fa_lay {
    int64_t lblk;     /* min(FA_BLOCK_Q, L): số hàng acc của một khối Q */
    int64_t sblk;     /* min(FA_BLOCK_K, S): 0 khi S = 0 */
    size_t off_scores;
    size_t off_tmp;
    size_t off_acc;
    size_t off_m;
    size_t off_l;
    size_t need; /* tổng từng đoạn làm tròn lên bội MLL_WS_ALIGN */
} fa_lay;

/* ---- Đọc/ghi phần tử ở kiểu tính (chép từ bản W01) ---- */

/* Đọc phần tử cho f32/bf16/f16, nâng chính xác lên f32. */
static float fa_load_f32(int32_t dtype, const void *base, int64_t off) {
    if (dtype == MLL_F32) {
        return ((const float *)base)[off];
    }
    if (dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)base)[off]);
    }
    return mll_f16_to_f32(((const uint16_t *)base)[off]);
}

/* Ghi một phần tử f32-kind; bf16/f16 làm tròn RNE đúng một lần. */
static void fa_store_f32(int32_t dtype, void *base, int64_t off, float y) {
    if (dtype == MLL_F32) {
        ((float *)base)[off] = y;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)base)[off] = mll_f32_to_bf16(y);
    } else {
        ((uint16_t *)base)[off] = mll_f32_to_f16(y);
    }
}

/*
 * ---- bf16, f16 liền khối theo D ----
 * Cùng số hạng và thứ tự cộng với da_row_f32 của ref: mỗi khóa một bộ tích luỹ, cộng d tăng dần; bốn
 * khóa tính xen kẽ bằng bốn làn của một thanh ghi. Đổi bf16/f16 sang f32 là chính xác. acc của V cộng
 * theo từng cột d độc lập (nhân rồi cộng, không FMA). Ghi kết quả vẫn dùng fa_store_f32.
 */
#define FA_HALF_TILE 1024

static __m128 fa_half4(int32_t dtype, const uint16_t *p) {
    __m128i h = _mm_loadl_epi64((const __m128i *)(const void *)p);

    if (dtype == MLL_F16) {
        return _mm_cvtph_ps(h);
    }
    return _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(h), 16));
}

static __m256 fa_half8(int32_t dtype, const uint16_t *p) {
    __m128i h = _mm_loadu_si128((const __m128i *)(const void *)p);

    if (dtype == MLL_F16) {
        return _mm256_cvtph_ps(h);
    }
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
}

/* Σ_d q[d] * k_l[d] cho bốn khóa k_l = k + l * sk0. */
static void fa_half_dot4(int32_t dtype, const uint16_t *q, const uint16_t *k, int64_t sk0, int64_t D,
                         float t[4]) {
    __m128 acc = _mm_setzero_ps();
    int64_t d = 0;

    for (; d + 4 <= D; d += 4) {
        const __m128 qv = fa_half4(dtype, q + d);
        __m128 p0 = _mm_mul_ps(qv, fa_half4(dtype, k + d));
        __m128 p1 = _mm_mul_ps(qv, fa_half4(dtype, k + sk0 + d));
        __m128 p2 = _mm_mul_ps(qv, fa_half4(dtype, k + 2 * sk0 + d));
        __m128 p3 = _mm_mul_ps(qv, fa_half4(dtype, k + 3 * sk0 + d));
        /* Chuyển vị: p_j giữ tích ở cột d + j của cả bốn khóa. */
        _MM_TRANSPOSE4_PS(p0, p1, p2, p3);
        acc = _mm_add_ps(acc, p0);
        acc = _mm_add_ps(acc, p1);
        acc = _mm_add_ps(acc, p2);
        acc = _mm_add_ps(acc, p3);
    }
    _mm_storeu_ps(t, acc);
    for (; d < D; ++d) {
        const float qv = fa_load_f32(dtype, q, d);
        int l;
        for (l = 0; l < 4; ++l) {
            const float p = qv * fa_load_f32(dtype, k, l * sk0 + d);
            t[l] = t[l] + p;
        }
    }
}

static float fa_half_dot1(int32_t dtype, const uint16_t *q, const uint16_t *k, int64_t D) {
    float t = 0.0f;
    int64_t d;

    for (d = 0; d < D; ++d) {
        const float p = fa_load_f32(dtype, q, d) * fa_load_f32(dtype, k, d);
        t = t + p;
    }
    return t;
}

/* Điểm đã nhân scale của tối đa bốn khóa, bắt đầu ở khóa j. */
static void fa_half_scores(int32_t dtype, const uint16_t *q, const uint16_t *k, int64_t sk0,
                           int64_t D, float sc, int64_t j, int64_t n, float s4[4]) {
    int64_t l;

    if (n == 4) {
        float t[4];
        fa_half_dot4(dtype, q, k + j * sk0, sk0, D, t);
        for (l = 0; l < 4; ++l) s4[l] = sc * t[l];
    } else {
        for (l = 0; l < n; ++l) s4[l] = sc * fa_half_dot1(dtype, q, k + (j + l) * sk0, D);
    }
}

/* Một hàng, Sseen >= 1; q trỏ đầu hàng, ob trỏ phần tử đầu của lát out. */
static void fa_half_row_unit(int32_t dtype, const uint16_t *q, const uint16_t *k, const uint16_t *v,
                             void *ob, int64_t Sseen, int64_t D, int64_t sk0, int64_t sv0,
                             int64_t row, int64_t so1, float sc) {
    float tile[FA_HALF_TILE];
    float s4[4];
    float m = 0.0f;
    float z = 0.0f;
    int64_t j;
    int64_t l;
    int64_t d0;
    int stop = 0;

    /* Max, dừng ở NaN đầu tiên từ j = 1. */
    for (j = 0; j < Sseen && !stop; j += 4) {
        const int64_t n = Sseen - j < 4 ? Sseen - j : 4;
        fa_half_scores(dtype, q, k, sk0, D, sc, j, n, s4);
        for (l = 0; l < n && !stop; ++l) {
            const float s = s4[l];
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
    /* D quá một tile thì điểm được tính lại cho từng tile, cùng giá trị. */
    for (d0 = 0; d0 < D; d0 += FA_HALF_TILE) {
        const int64_t tn = D - d0 < FA_HALF_TILE ? D - d0 : FA_HALF_TILE;
        int64_t t;

        for (t = 0; t < tn; ++t) tile[t] = 0.0f;
        for (j = 0; j < Sseen; j += 4) {
            const int64_t n = Sseen - j < 4 ? Sseen - j : 4;
            fa_half_scores(dtype, q, k, sk0, D, sc, j, n, s4);
            for (l = 0; l < n; ++l) {
                const float u = s4[l] - m;
                const float e = expf(u);
                const __m256 ve = _mm256_set1_ps(e);
                const uint16_t *vj = v + (j + l) * sv0 + d0;

                if (d0 == 0) z = z + e;
                for (t = 0; t + 8 <= tn; t += 8) {
                    const __m256 w = _mm256_mul_ps(ve, fa_half8(dtype, vj + t));
                    _mm256_storeu_ps(tile + t, _mm256_add_ps(_mm256_loadu_ps(tile + t), w));
                }
                for (; t < tn; ++t) {
                    const float w = e * fa_load_f32(dtype, vj, t);
                    tile[t] = tile[t] + w;
                }
            }
        }
        for (t = 0; t < tn; ++t) {
            const float y = tile[t] / z;
            fa_store_f32(dtype, ob, row + (d0 + t) * so1, y);
        }
    }
}

/*
 * Một hàng truy vấn của lát bf16/f16 với Sseen khóa đầu được nhìn: cùng công thức và thứ
 * tự cộng với da_row_f32 của ref nên trùng bit khi hàng không có NaN. Hàng có NaN thì
 * caller gọi lại ref (fa_ref_row). Hàng Sseen = 0 ghi +0.
 */
static void fa_half_row(int32_t dtype, const void *qa, const void *kb, const void *vb,
                        void *ob, int64_t Sseen, int64_t D, int64_t sq0, int64_t sq1,
                        int64_t sk0, int64_t sk1, int64_t sv0, int64_t sv1, int64_t so0,
                        int64_t so1, float sc, int64_t i) {
    float m;
    float z = 0.0f;
    int64_t j;
    int64_t d;

    if (Sseen == 0) {
        for (d = 0; d < D; ++d) fa_store_f32(dtype, ob, i * so0 + d * so1, 0.0f);
        return;
    }
    if (dtype != MLL_F32 && sq1 == 1 && sk1 == 1 && sv1 == 1) {
        fa_half_row_unit(dtype, (const uint16_t *)qa + i * sq0, (const uint16_t *)kb,
                         (const uint16_t *)vb, ob, Sseen, D, sk0, sv0, i * so0, so1, sc);
        return;
    }
    {
        float t = 0.0f;
        float p = fa_load_f32(dtype, qa, i * sq0) * fa_load_f32(dtype, kb, 0);
        t = t + p;
        for (d = 1; d < D; ++d) {
            float pp = fa_load_f32(dtype, qa, i * sq0 + d * sq1) *
                       fa_load_f32(dtype, kb, d * sk1);
            t = t + pp;
        }
        m = sc * t;
    }
    for (j = 1; j < Sseen; ++j) {
        float t = 0.0f;
        float s;
        for (d = 0; d < D; ++d) {
            float p = fa_load_f32(dtype, qa, i * sq0 + d * sq1) *
                      fa_load_f32(dtype, kb, j * sk0 + d * sk1);
            t = t + p;
        }
        s = sc * t;
        if (s != s) {
            m = s;
            break;
        }
        if (s > m) m = s;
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
                    float p = fa_load_f32(dtype, qa, i * sq0 + d * sq1) *
                              fa_load_f32(dtype, kb, j * sk0 + d * sk1);
                    t = t + p;
                }
                s = sc * t;
                u = s - m;
                e = expf(u);
                if (d0 == 0) z = z + e;
                for (k = 0; k < tn; ++k) {
                    float w = e * fa_load_f32(dtype, vb, j * sv0 + (d0 + k) * sv1);
                    float a = tile[k];
                    float na = a + w;
                    tile[k] = na;
                }
            }
            for (k = 0; k < tn; ++k) {
                float y = tile[k] / z;
                fa_store_f32(dtype, ob, i * so0 + (d0 + k) * so1, y);
            }
        }
    }
}

/* ---- Cập nhật online một hàng theo một khối khóa bằng đường scalar ----
 *
 * Điểm từng khóa tính scalar như ref (dot cộng theo d tăng từ
 * +0, s = sc * t, mỗi phép một câu lệnh). Trạng thái (m, l, acc) nằm
 * ngoài và được cập nhật tại chỗ theo khóa tăng dần:
 * - s NaN hay -inf ở khóa được nhìn: đặt *badp = 1 và dừng hàng; fa_slice
 *   gọi ref cho trọn hàng khi chốt khối Q (acc của hàng bị bỏ).
 *   Khóa -inf có trọng số 0 nhưng 0 * V_j vẫn là NaN khi V_j là inf hay NaN,
 *   nên không bỏ qua nó được.
 * - m tăng lên ngưỡng hữu hạn lần đầu (m cũ = -inf): corr coi như 0 một
 *   cách xác định — acc đang toàn +0 nên bỏ phép nhân acc, không nhân
 *   0*inf hay 0*NaN bao giờ.
 * - m tăng hữu hạn: acc và l đều nhân exp(m cũ - m mới) (cả hai cùng
 *   tham chiếu m cũ); rồi cộng e_j = exp(s - m mới) vào l và
 *   e_j * V_j vào acc.
 * j1 đã được caller cắt theo causal và S nên khóa bị mask không đọc.
 */
static void fa_scal_row_f64(const double *qa, const double *kb, const double *vb, int64_t D,
                            int64_t sq0, int64_t sq1, int64_t sk0, int64_t sk1, int64_t sv0,
                            int64_t sv1, double sc, int64_t i, int64_t j0, int64_t j1,
                            double *accr, double *mp, double *lp, int *badp) {
    int64_t j;
    int64_t d;

    if (*badp) {
        return;
    }
    for (j = j0; j < j1; ++j) {
        double t = 0.0;
        double s;
        double u;
        double e;
        for (d = 0; d < D; ++d) {
            double p = qa[i * sq0 + d * sq1] * kb[j * sk0 + d * sk1];
            t = t + p;
        }
        s = sc * t;
        if (s != s || s == -INFINITY) {
            *badp = 1;
            return;
        }
        if (s > *mp) {
            if (*mp != -INFINITY) {
                double corr = exp(*mp - s);
                if (corr != 1.0) {
                    double nl = *lp * corr;
                    *lp = nl;
                    for (d = 0; d < D; ++d) {
                        double a = accr[d] * corr;
                        accr[d] = a;
                    }
                }
            }
            *mp = s;
        }
        u = s - *mp;
        e = exp(u);
        *lp = *lp + e;
        for (d = 0; d < D; ++d) {
            double w = e * vb[j * sv0 + d * sv1];
            double a = accr[d] + w;
            accr[d] = a;
        }
    }
}

static void fa_scal_row_f32(const float *qa, const float *kb, const float *vb, int64_t D,
                            int64_t sq0, int64_t sq1, int64_t sk0, int64_t sk1, int64_t sv0,
                            int64_t sv1, float sc, int64_t i, int64_t j0, int64_t j1,
                            float *accr, float *mp, float *lp, int *badp) {
    int64_t j;
    int64_t d;

    if (*badp) {
        return;
    }
    for (j = j0; j < j1; ++j) {
        float t = 0.0f;
        float s;
        float u;
        float e;
        if (sq1 == 1 && sk1 == 1) {
            __m256 vacc = _mm256_setzero_ps();
            int64_t vd = 0;
            for (; vd + 8 <= D; vd += 8) {
                __m256 pp = _mm256_mul_ps(_mm256_loadu_ps(qa + i * sq0 + vd),
                                      _mm256_loadu_ps(kb + j * sk0 + vd));
                vacc = _mm256_add_ps(vacc, pp);
            }
            t = vacc[0] + vacc[1] + vacc[2] + vacc[3] + vacc[4] + vacc[5] + vacc[6] + vacc[7];
            for (; vd < D; ++vd) {
                float pp = qa[i * sq0 + vd * sq1] * kb[j * sk0 + vd * sk1];
                t = t + pp;
            }
        } else {
            for (d = 0; d < D; ++d) {
                float p = qa[i * sq0 + d * sq1] * kb[j * sk0 + d * sk1];
                t = t + p;
            }
        }
        s = sc * t;
        if (s != s || s == -INFINITY) {
            *badp = 1;
            return;
        }
        if (s > *mp) {
            if (*mp != -INFINITY) {
                float corr = expf(*mp - s);
                if (corr != 1.0f) {
                    __m256 vc = _mm256_set1_ps(corr);
                    int64_t vd = 0;
                    float nl = *lp * corr;
                    *lp = nl;
                    for (; vd + 8 <= D; vd += 8) {
                        _mm256_storeu_ps(accr + vd,
                            _mm256_mul_ps(_mm256_loadu_ps(accr + vd), vc));
                    }
                    for (; vd < D; ++vd) {
                        float a = accr[vd] * corr;
                        accr[vd] = a;
                    }
                }
            }
            *mp = s;
        }
        u = s - *mp;
        e = expf(u);
        *lp = *lp + e;
        if (sv1 == 1) {
            __m256 ve = _mm256_set1_ps(e);
            int64_t vd = 0;
            for (; vd + 8 <= D; vd += 8) {
                __m256 w = _mm256_mul_ps(ve, _mm256_loadu_ps(vb + j * sv0 + vd));
                _mm256_storeu_ps(accr + vd,
                                 _mm256_add_ps(_mm256_loadu_ps(accr + vd), w));
            }
            for (; vd < D; ++vd) {
                float w = e * vb[j * sv0 + vd * sv1];
                float a = accr[vd] + w;
                accr[vd] = a;
            }
        } else {
            for (d = 0; d < D; ++d) {
                float w = e * vb[j * sv0 + d * sv1];
                float a = accr[d] + w;
                accr[d] = a;
            }
        }
    }
}

/* ---- Descriptor lát 2D cho mll_matmul (thuần, dựng trên stack) ---- */

static mll_tensor fa_desc(void *data, int32_t dtype, int64_t rows, int64_t cols, int64_t s0,
                          int64_t s1) {
    mll_tensor t;

    memset(&t, 0, sizeof t);
    t.data = data;
    t.dtype = dtype;
    t.ndim = 2;
    t.shape[0] = rows;
    t.shape[1] = cols;
    t.stride[0] = s0;
    t.stride[1] = s1;
    return t;
}

/* Ma trận rows x cols, stride (s_row, s_col): hàng-chính cho cblas không,
 * tức phần tử (r, c) ở r * ld + c với ld >= cols. Chiều dài 1 không ràng
 * buộc stride của nó. (Chép logic mm_row_major của ref/matmul.c; chỉ dùng
 * để kiểm tiền điều kiện gọi mll_matmul, không gọi cblas trực tiếp.) */
static int fa_row_major_ld(int64_t rows, int64_t cols, int64_t s_row, int64_t s_col,
                           int64_t *ld) {
    if (cols > 1 && s_col != 1) {
        return 0;
    }
    if (rows == 1) {
        *ld = cols;
        return 1;
    }
    if (s_row < cols) {
        return 0;
    }
    *ld = s_row;
    return 1;
}

/* a hoặc b cho cblas qua mll_matmul: hàng-chính, hoặc cột-chính (ma trận
 * chuyển vị hàng-chính). Ưu tiên hàng-chính. Kèm kiểm ld vừa int 32 bit
 * của cblas để lời gọi mll_matmul sau đó không thể trả E_UNSUPPORTED vì
 * layout. */
static int fa_input_ok(int64_t rows, int64_t cols, int64_t s0, int64_t s1) {
    int64_t ld = 0;

    if (fa_row_major_ld(rows, cols, s0, s1, &ld)) {
        return ld <= (int64_t)INT_MAX;
    }
    if (fa_row_major_ld(cols, rows, s1, s0, &ld)) {
        return ld <= (int64_t)INT_MAX;
    }
    return 0;
}

/*
 * Một khối full FA_BLOCK_Q x FA_BLOCK_K (khối chồng chéo causal và khối
 * mép không qua hàm này; xem fa_slice_*): GEMM-1 scores = Q_blk @ K_blk^T
 * qua mll_matmul (alpha = 1 cố định của mll_matmul nên nhân scale trong
 * ws ngay sau GEMM), online softmax trên ws rồi GEMM-2 tmp = P_blk @ V_blk
 * qua mll_matmul (beta = 0 + zero-fill nội bộ của mll_matmul, tmp cộng vào
 * acc bằng vòng scalar FA_BLOCK_Q x D vì mll_matmul luôn bắt đầu từ
 * zero). Exp dùng exp/expf scalar. Trả MLL_E_INVARIANT khi mll_matmul
 * lỗi: không đạt được khi bước 12-13 đã kiểm ws, layout lát và giới hạn
 * int như trên; giữ làm đường phòng thủ duy nhất sau byte ghi đầu (chỉ
 * ghi vào ws cho tới khi chốt hàng ở fa_slice_*).
 *
 * Biên online: hàng có score NaN hay -inf -> bad[r] = 1, hàng P bằng 0,
 * acc/l bị bỏ và hàng được tính lại trọn bằng ref ở chốt khối. m cũ = -inf
 * (khối đầu của hàng) -> bỏ corr, acc đang toàn +0.
 * m mới == m cũ hữu hạn -> corr = 1, bỏ phép nhân acc.
 * m tăng hữu hạn: acc và l đều nhân corr = exp(m cũ - m mới).
 */

/* ---- exp8 vectơ 8-lane (chép từ fast/softmax.c fa_exp8/fa_exp_tail) ----
 * Chỉ gọi khi hàng không bad, mn hữu hạn (caller đã loại mn == +inf và mọi
 * score -inf): mọi lane d = s - mn <= 0, không NaN. */
static __m256 fa_exp8_ps(__m256 d) {
    const __m256 floor_d = _mm256_set1_ps(-87.336544f);
    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 dc = _mm256_max_ps(d, floor_d);
    __m256 kr = _mm256_round_ps(_mm256_mul_ps(dc, log2e),
                                _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256i ki = _mm256_cvtps_epi32(kr);
    __m256 kf = _mm256_cvtepi32_ps(ki);
    __m256 r = _mm256_fnmadd_ps(kf, ln2_hi, dc);
    __m256 z;
    __m256 e;
    __m256 o;
    __m256i bits;
    __m256 tiny;
    r = _mm256_fnmadd_ps(kf, ln2_lo, r);
    z = _mm256_mul_ps(r, r);
    e = _mm256_set1_ps(1.0f / 3628800.0f);
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f / 40320.0f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f / 720.0f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f / 24.0f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(0.5f));
    e = _mm256_fmadd_ps(e, z, _mm256_set1_ps(1.0f));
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

static float fa_exp_tail_f32(float d) {
    if (d < -100.0f) {
        return 0.0f;
    }
    if (d < -87.336544f) {
        return expf(-87.336544f);
    }
    return expf(d);
}

static float fa_hsum8_ps(__m256 v) {
    __m128 t = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    t = _mm_add_ps(t, _mm_shuffle_ps(t, t, _MM_SHUFFLE(1, 0, 3, 2)));
    t = _mm_add_ps(t, _mm_shuffle_ps(t, t, _MM_SHUFFLE(0, 1, 0, 1)));
    return _mm_cvtss_f32(t);
}

static mll_status fa_gemm_f64(const fa_ctx *c, const unsigned char *qa,
                              const unsigned char *kb, const unsigned char *vb, int64_t qb,
                              int64_t kb0, double *m, double *l, double *acc, int *bad) {
    double *scores = (double *)(void *)(c->wsb + c->off_scores);
    double *tmp = (double *)(void *)(c->wsb + c->off_tmp);
    const int64_t qn = FA_BLOCK_Q;
    const int64_t kn = FA_BLOCK_K;
    const int64_t D = c->D;
    mll_tensor scores_t;
    mll_tensor q_t;
    mll_tensor kt_t;
    mll_tensor tmp_t;
    mll_tensor p_t;
    mll_tensor v_t;
    mll_status st;
    int64_t r;
    int64_t cc;
    int64_t d;

    scores_t = fa_desc(scores, MLL_F64, qn, kn, kn, 1);
    q_t = fa_desc((void *)(qa + (size_t)(qb * c->sq0) * sizeof(double)), MLL_F64, qn, D,
                  c->sq0, c->sq1);
    kt_t = fa_desc((void *)(kb + (size_t)(kb0 * c->sk0) * sizeof(double)), MLL_F64, D, kn,
                   c->sk1, c->sk0);
    st = mll_matmul(&scores_t, &q_t, &kt_t, NULL, 0);
    if (st != MLL_OK) {
        return MLL_E_INVARIANT;
    }
    /* Nhân scale và quét NaN/max từng hàng ngay trong ws. */
    for (r = 0; r < qn; ++r) {
        double bm = -INFINITY;
        if (!bad[r]) {
            for (cc = 0; cc < kn; ++cc) {
                double raw = scores[r * kn + cc];
                double s = c->sc64 * raw;
                scores[r * kn + cc] = s;
                if (s != s || s == -INFINITY) {
                    bad[r] = 1;
                } else if (s > bm) {
                    bm = s;
                }
            }
        }
        {
            double mn = m[r] > bm ? m[r] : bm;
            if (bad[r]) {
                m[r] = mn;
                for (cc = 0; cc < kn; ++cc) scores[r * kn + cc] = 0.0;
            } else {
                if (m[r] != -INFINITY && mn > m[r]) {
                    double corr = exp(m[r] - mn);
                    if (corr != 1.0) {
                        double nl = l[r] * corr;
                        l[r] = nl;
                        for (d = 0; d < D; ++d) {
                            double a = acc[r * D + d] * corr;
                            acc[r * D + d] = a;
                        }
                    }
                }
                m[r] = mn;
                for (cc = 0; cc < kn; ++cc) {
                    double u = scores[r * kn + cc] - mn;
                    double e = exp(u);
                    double nl;
                    scores[r * kn + cc] = e;
                    nl = l[r] + e;
                    l[r] = nl;
                }
            }
        }
    }
    tmp_t = fa_desc(tmp, MLL_F64, qn, D, D, 1);
    p_t = fa_desc(scores, MLL_F64, qn, kn, kn, 1);
    v_t = fa_desc((void *)(vb + (size_t)(kb0 * c->sv0) * sizeof(double)), MLL_F64, kn, D,
                  c->sv0, c->sv1);
    st = mll_matmul(&tmp_t, &p_t, &v_t, NULL, 0);
    if (st != MLL_OK) {
        return MLL_E_INVARIANT;
    }
    for (r = 0; r < qn; ++r) {
        if (bad[r]) {
            continue;
        }
        for (d = 0; d < D; ++d) {
            double a = acc[r * D + d] + tmp[r * D + d];
            acc[r * D + d] = a;
        }
    }
    return MLL_OK;
}

static mll_status fa_gemm_f32(const fa_ctx *c, const unsigned char *qa,
                              const unsigned char *kb, const unsigned char *vb, int64_t qb,
                              int64_t kb0, float *m, float *l, float *acc, int *bad) {
    float *scores = (float *)(void *)(c->wsb + c->off_scores);
    float *tmp = (float *)(void *)(c->wsb + c->off_tmp);
    const int64_t qn = FA_BLOCK_Q;
    const int64_t kn = FA_BLOCK_K;
    const int64_t D = c->D;
    mll_tensor scores_t;
    mll_tensor q_t;
    mll_tensor kt_t;
    mll_tensor tmp_t;
    mll_tensor p_t;
    mll_tensor v_t;
    mll_status st;
    int64_t r;
    int64_t cc;

    scores_t = fa_desc(scores, MLL_F32, qn, kn, kn, 1);
    q_t = fa_desc((void *)(qa + (size_t)(qb * c->sq0) * sizeof(float)), MLL_F32, qn, D,
                  c->sq0, c->sq1);
    kt_t = fa_desc((void *)(kb + (size_t)(kb0 * c->sk0) * sizeof(float)), MLL_F32, D, kn,
                   c->sk1, c->sk0);
    st = mll_matmul(&scores_t, &q_t, &kt_t, NULL, 0);
    if (st != MLL_OK) {
        return MLL_E_INVARIANT;
    }
    for (r = 0; r < qn; ++r) {
        float bm = -INFINITY;
        if (!bad[r]) {
            __m256 vsc = _mm256_set1_ps(c->sc32);
            const __m256 vninf = _mm256_set1_ps(-INFINITY);
            __m256 vmax = vninf;
            int redo = 0;
            int64_t vc = 0;
            for (; vc + 8 <= kn; vc += 8) {
                __m256 v = _mm256_mul_ps(_mm256_loadu_ps(scores + r * kn + vc), vsc);
                _mm256_storeu_ps(scores + r * kn + vc, v);
                /* Đúng khi v là NaN hay -inf. */
                if (_mm256_movemask_ps(_mm256_cmp_ps(v, vninf, _CMP_NGT_UQ)) != 0) {
                    redo = 1;
                }
                vmax = _mm256_max_ps(vmax, v);
            }
            for (; vc < kn; ++vc) {
                float raw = scores[r * kn + vc];
                float sv = c->sc32 * raw;
                scores[r * kn + vc] = sv;
                if (sv != sv || sv == -INFINITY) {
                    redo = 1;
                } else if (sv > bm) {
                    bm = sv;
                }
            }
            if (vc == kn) {
                __m128 h = _mm_max_ps(_mm256_castps256_ps128(vmax),
                                      _mm256_extractf128_ps(vmax, 1));
                h = _mm_max_ps(h, _mm_shuffle_ps(h, h, _MM_SHUFFLE(1, 0, 3, 2)));
                h = _mm_max_ps(h, _mm_shuffle_ps(h, h, _MM_SHUFFLE(0, 1, 0, 1)));
                {
                    float hv = _mm_cvtss_f32(h);
                    bm = hv > bm ? hv : bm;
                }
            }
            if (redo) {
                bad[r] = 1;
            }
        }
        {
            float mn = m[r] > bm ? m[r] : bm;
            if (bad[r] || mn == INFINITY) {
                /* mn == +inf: exp8 không mô phỏng đúng (d có thể NaN ở
                 * vị trí +inf); đánh dấu bad để hàng tính lại trọn bằng
                 * ref như hàng NaN. */
                bad[r] = 1;
                m[r] = mn;
                for (cc = 0; cc < kn; ++cc) scores[r * kn + cc] = 0.0f;
            } else {
                if (m[r] != -INFINITY && mn > m[r]) {
                    float corr = expf(m[r] - mn);
                    if (corr != 1.0f) {
                        __m256 vcorr = _mm256_set1_ps(corr);
                        int64_t vd = 0;
                        float nl = l[r] * corr;
                        l[r] = nl;
                        for (; vd + 8 <= D; vd += 8) {
                            __m256 av = _mm256_loadu_ps(acc + r * D + vd);
                            _mm256_storeu_ps(acc + r * D + vd,
                                             _mm256_mul_ps(av, vcorr));
                        }
                        for (; vd < D; ++vd) {
                            float a = acc[r * D + vd] * corr;
                            acc[r * D + vd] = a;
                        }
                    }
                }
                m[r] = mn;
                {
                    __m256 vmn = _mm256_set1_ps(mn);
                    __m256 vacc = _mm256_setzero_ps();
                    int64_t vc2 = 0;
                    for (; vc2 + 8 <= kn; vc2 += 8) {
                        __m256 e = fa_exp8_ps(
                            _mm256_sub_ps(_mm256_loadu_ps(scores + r * kn + vc2), vmn));
                        _mm256_storeu_ps(scores + r * kn + vc2, e);
                        vacc = _mm256_add_ps(vacc, e);
                    }
                    {
                        float lsum = fa_hsum8_ps(vacc);
                        l[r] = l[r] + lsum;
                    }
                    for (; vc2 < kn; ++vc2) {
                        float u = scores[r * kn + vc2] - mn;
                        float e = fa_exp_tail_f32(u);
                        float nl;
                        scores[r * kn + vc2] = e;
                        nl = l[r] + e;
                        l[r] = nl;
                    }
                }
            }
        }
    }
    tmp_t = fa_desc(tmp, MLL_F32, qn, D, D, 1);
    p_t = fa_desc(scores, MLL_F32, qn, kn, kn, 1);
    v_t = fa_desc((void *)(vb + (size_t)(kb0 * c->sv0) * sizeof(float)), MLL_F32, kn, D,
                  c->sv0, c->sv1);
    st = mll_matmul(&tmp_t, &p_t, &v_t, NULL, 0);
    if (st != MLL_OK) {
        return MLL_E_INVARIANT;
    }
    for (r = 0; r < qn; ++r) {
        int64_t vd;
        if (bad[r]) {
            continue;
        }
        vd = 0;
        for (; vd + 8 <= D; vd += 8) {
            __m256 av = _mm256_loadu_ps(acc + r * D + vd);
            __m256 tv = _mm256_loadu_ps(tmp + r * D + vd);
            _mm256_storeu_ps(acc + r * D + vd, _mm256_add_ps(av, tv));
        }
        for (; vd < D; ++vd) {
            float a = acc[r * D + vd] + tmp[r * D + vd];
            acc[r * D + vd] = a;
        }
    }
    return MLL_OK;
}

/* ---- Thân theo lát batch ----
 *
 * f64/f32: duyệt khối Q FA_BLOCK_Q hàng; trạng thái online m/l/acc và cờ
 * bad nằm trong ws (bad là mảng ngăn xếp cố định FA_BLOCK_Q phần tử).
 * Mỗi khối KV: kb0 >= qb + qn (causal) thì dừng toàn bộ khối Q (không
 * đọc K/V); khối full (không causal, hoặc kb0 + kn <= qb) đủ cỡ
 * FA_BLOCK_Q x FA_BLOCK_K và layout lát thuộc tập cblas thì qua GEMM;
 * mọi khối còn lại (chồng chéo causal gồm khối chéo, khối mép khi qn
 * hoặc kn nhỏ hơn cỡ khối, layout lát ngoài tập cblas) cập nhật scalar
 * từng hàng như ref với khóa bị mask bị loại khỏi khoảng duyệt (tương
 * đương -inf trước rowmax; khóa tương lai chứa NaN không bao giờ đọc).
 * Chốt khối Q: bad hoặc acc có phần tử không hữu hạn -> ref tính trọn hàng
 * (fa_ref_row); seen = 0 (chỉ khi S = 0) -> ghi +0 không chia; còn lại
 * out = acc / l một lượt cuối.
 */

/* Hàng truy vấn i tính bằng chính kernel ref, trên lát 1 x D của q, out và seen khóa đầu của
 * k, v. Ref không cần workspace và không gọi OpenBLAS. Tham số đã qua bước 1-11 nên lời gọi này
 * không lỗi được; MLL_E_INVARIANT chỉ để phòng thủ như ở fa_gemm_*.
 *
 * Vì sao phải gọi ref thay vì chép lại công thức: xem nan_scan.h. Ngoài thứ tự toán hạng, khối
 * GEMM còn cộng V theo thứ tự của OpenBLAS, và chính ref cũng giữ NaN khác nhau giữa đường SSE
 * và đường vô hướng. */
static mll_status fa_ref_row(const fa_ctx *c, const unsigned char *qa, const unsigned char *kb,
                             const unsigned char *vb, unsigned char *ob, int64_t seen,
                             int64_t i) {
    const size_t e = mll_dtype_size(c->dtype);
    const mll_tensor o = fa_desc(ob + (size_t)(i * c->so0) * e, c->dtype, 1, c->D, c->so0, c->so1);
    const mll_tensor q =
        fa_desc((void *)(qa + (size_t)(i * c->sq0) * e), c->dtype, 1, c->D, c->sq0, c->sq1);
    const mll_tensor k = fa_desc((void *)kb, c->dtype, seen, c->D, c->sk0, c->sk1);
    const mll_tensor v = fa_desc((void *)vb, c->dtype, seen, c->D, c->sv0, c->sv1);

    return mll_dense_attention(&o, &q, &k, &v, c->sc64, 0, NULL, 0) == MLL_OK ? MLL_OK
                                                                              : MLL_E_INVARIANT;
}

/* 1 khi mọi phần tử của acc hữu hạn. Xét cả inf chứ không chỉ NaN: V = inf ở một khóa có trọng số
 * về 0 cho 0 * inf = NaN ở ref, còn ở đây có thể giữ inf vì acc được nhân dần với các corr > 0. */
static int fa_finite_f64(const double *acc, int64_t n) {
    int64_t bad = 0;
    int64_t d;

    for (d = 0; d < n; ++d) bad |= !(fabs(acc[d]) <= DBL_MAX);
    return bad == 0;
}

static int fa_finite_f32(const float *acc, int64_t n) {
    int32_t bad = 0;
    int64_t d;

    for (d = 0; d < n; ++d) bad |= !(fabsf(acc[d]) <= FLT_MAX);
    return bad == 0;
}

static mll_status fa_slice_f64(const fa_ctx *c, const unsigned char *qa,
                               const unsigned char *kb, const unsigned char *vb,
                               unsigned char *ob) {
    double *acc = (double *)(void *)(c->wsb + c->off_acc);
    double *m = (double *)(void *)(c->wsb + c->off_m);
    double *l = (double *)(void *)(c->wsb + c->off_l);
    const double *qad = (const double *)qa;
    const double *kbd = (const double *)kb;
    const double *vbd = (const double *)vb;
    double *obd = (double *)ob;
    int64_t qb;

    for (qb = 0; qb < c->L; qb += FA_BLOCK_Q) {
        int64_t qn = c->L - qb < FA_BLOCK_Q ? c->L - qb : FA_BLOCK_Q;
        int bad[FA_BLOCK_Q];
        int64_t kb0;
        int64_t r;
        int64_t d;

        for (r = 0; r < qn; ++r) {
            bad[r] = 0;
            m[r] = -INFINITY;
            l[r] = 0.0;
            for (d = 0; d < c->D; ++d) acc[r * c->D + d] = 0.0;
        }
        for (kb0 = 0; kb0 < c->S; kb0 += FA_BLOCK_K) {
            int64_t kn = c->S - kb0 < FA_BLOCK_K ? c->S - kb0 : FA_BLOCK_K;
            int full = (c->is_causal == 0) || (kb0 + kn <= qb);
            if (c->is_causal != 0 && kb0 >= qb + qn) {
                break;
            }
            if (full && qn == FA_BLOCK_Q && kn == FA_BLOCK_K && c->gemm_ok) {
                mll_status st = fa_gemm_f64(c, qa, kb, vb, qb, kb0, m, l, acc, bad);
                if (st != MLL_OK) {
                    return st;
                }
            } else {
                for (r = 0; r < qn; ++r) {
                    int64_t i = qb + r;
                    int64_t j1 = kb0 + kn;
                    if (c->is_causal != 0 && j1 > i + 1) {
                        j1 = i + 1;
                    }
                    fa_scal_row_f64(qad, kbd, vbd, c->D, c->sq0, c->sq1, c->sk0, c->sk1,
                                    c->sv0, c->sv1, c->sc64, i, kb0, j1, acc + r * c->D,
                                    &m[r], &l[r], &bad[r]);
                }
            }
        }
        for (r = 0; r < qn; ++r) {
            int64_t i = qb + r;
            int64_t seen = c->S;
            if (c->is_causal != 0 && i + 1 < seen) {
                seen = i + 1;
            }
            if (bad[r] || !fa_finite_f64(acc + r * c->D, c->D)) {
                mll_status st = fa_ref_row(c, qa, kb, vb, ob, seen, i);
                if (st != MLL_OK) {
                    return st;
                }
            } else if (seen == 0) {
                for (d = 0; d < c->D; ++d) obd[i * c->so0 + d * c->so1] = 0.0;
            } else {
                for (d = 0; d < c->D; ++d) {
                    double y = acc[r * c->D + d] / l[r];
                    obd[i * c->so0 + d * c->so1] = y;
                }
            }
        }
    }
    return MLL_OK;
}

static mll_status fa_slice_f32(const fa_ctx *c, const unsigned char *qa,
                               const unsigned char *kb, const unsigned char *vb,
                               unsigned char *ob) {
    float *acc = (float *)(void *)(c->wsb + c->off_acc);
    float *m = (float *)(void *)(c->wsb + c->off_m);
    float *l = (float *)(void *)(c->wsb + c->off_l);
    const float *qad = (const float *)qa;
    const float *kbd = (const float *)kb;
    const float *vbd = (const float *)vb;
    float *obd = (float *)ob;
    int64_t qb;

    for (qb = 0; qb < c->L; qb += FA_BLOCK_Q) {
        int64_t qn = c->L - qb < FA_BLOCK_Q ? c->L - qb : FA_BLOCK_Q;
        int bad[FA_BLOCK_Q];
        int64_t kb0;
        int64_t r;
        int64_t d;

        for (r = 0; r < qn; ++r) {
            bad[r] = 0;
            m[r] = -INFINITY;
            l[r] = 0.0f;
            for (d = 0; d < c->D; ++d) acc[r * c->D + d] = 0.0f;
        }
        for (kb0 = 0; kb0 < c->S; kb0 += FA_BLOCK_K) {
            int64_t kn = c->S - kb0 < FA_BLOCK_K ? c->S - kb0 : FA_BLOCK_K;
            int full = (c->is_causal == 0) || (kb0 + kn <= qb);
            if (c->is_causal != 0 && kb0 >= qb + qn) {
                break;
            }
            if (full && qn == FA_BLOCK_Q && kn == FA_BLOCK_K && c->gemm_ok) {
                mll_status st = fa_gemm_f32(c, qa, kb, vb, qb, kb0, m, l, acc, bad);
                if (st != MLL_OK) {
                    return st;
                }
            } else {
                for (r = 0; r < qn; ++r) {
                    int64_t i = qb + r;
                    int64_t j1 = kb0 + kn;
                    if (c->is_causal != 0 && j1 > i + 1) {
                        j1 = i + 1;
                    }
                    fa_scal_row_f32(qad, kbd, vbd, c->D, c->sq0, c->sq1, c->sk0, c->sk1,
                                    c->sv0, c->sv1, c->sc32, i, kb0, j1, acc + r * c->D,
                                    &m[r], &l[r], &bad[r]);
                }
            }
        }
        for (r = 0; r < qn; ++r) {
            int64_t i = qb + r;
            int64_t seen = c->S;
            if (c->is_causal != 0 && i + 1 < seen) {
                seen = i + 1;
            }
            if (bad[r] || !fa_finite_f32(acc + r * c->D, c->D)) {
                mll_status st = fa_ref_row(c, qa, kb, vb, ob, seen, i);
                if (st != MLL_OK) {
                    return st;
                }
            } else if (seen == 0) {
                for (d = 0; d < c->D; ++d) obd[i * c->so0 + d * c->so1] = 0.0f;
            } else if (c->so1 == 1 && l[r] > 0.0f && l[r] < INFINITY) {
                int64_t vd = 0;
                __m256 vrcp = _mm256_set1_ps(1.0f / l[r]);
                float *orow = obd + i * c->so0;
                for (; vd + 8 <= c->D; vd += 8) {
                    __m256 av = _mm256_loadu_ps(acc + r * c->D + vd);
                    _mm256_storeu_ps(orow + vd, _mm256_mul_ps(av, vrcp));
                }
                for (; vd < c->D; ++vd) {
                    float y = acc[r * c->D + vd] / l[r];
                    orow[vd] = y;
                }
            } else {
                for (d = 0; d < c->D; ++d) {
                    float y = acc[r * c->D + d] / l[r];
                    obd[i * c->so0 + d * c->so1] = y;
                }
            }
        }
    }
    return MLL_OK;
}

/* bf16/f16: toàn lát chạy từng hàng như ref (nâng f32 chính xác bằng
 * fa_load_f32); hàng ra NaN thì gọi lại ref. ws đã kiểm ở bước 12
 * theo công thức chung nhưng không dùng tới ở đường này. */
static mll_status fa_slice_half(const fa_ctx *c, const unsigned char *qa,
                                const unsigned char *kb, const unsigned char *vb,
                                unsigned char *ob) {
    int64_t i;

    for (i = 0; i < c->L; ++i) {
        int64_t seen = c->S;
        if (c->is_causal != 0 && i + 1 < seen) {
            seen = i + 1;
        }
        fa_half_row(c->dtype, qa, kb, vb, ob, seen, c->D, c->sq0, c->sq1, c->sk0, c->sk1,
                    c->sv0, c->sv1, c->so0, c->so1, c->sc32, i);
        if (mll_row_has_nan(c->dtype, ob + (size_t)(i * c->so0) * sizeof(uint16_t), c->D,
                            c->so1)) {
            mll_status st = fa_ref_row(c, qa, kb, vb, ob, seen, i);
            if (st != MLL_OK) {
                return st;
            }
        }
    }
    return MLL_OK;
}

/* ---- Kiểm: chép từ ref/dense_attention.c bản W01, đổi tiền tố da_ -> fa_ ---- */

static int64_t fa_dim_at(const int64_t *shape, int32_t ndim, int32_t target_ndim,
                         int32_t dim) {
    int32_t shift = target_ndim - ndim;
    if (dim < shift) {
        return 1;
    }
    return shape[dim - shift];
}

static int64_t fa_batch_stride(const mll_tensor *t, int32_t target_ndim, int32_t dim,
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

static int fa_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1
                                                                                          : 0;
}

/* Bước 1-5: descriptor đã chụp, dtype, scale, shape/broadcast. Thứ tự và
 * mã lỗi đúng như ref; mll_dense_attention_avx2_workspace gọi với
 * scale = 0 (bước 4 luôn đạt) nên dùng chung hàm này. */
static mll_status fa_plan_shape(const mll_tensor *out, const mll_tensor *q,
                                const mll_tensor *k, const mll_tensor *v, double scale,
                                fa_plan *p) {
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

    if (q->dtype != out->dtype || k->dtype != out->dtype || v->dtype != out->dtype) {
        return MLL_E_DTYPE;
    }
    if (!fa_supported(out->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    if (out->dtype != MLL_F64) {
        double as = scale < 0.0 ? -scale : scale;
        if (as == as && as != (double)INFINITY && as > (double)FLT_MAX) {
            return MLL_E_ARG;
        }
    }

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
            const int64_t dq = fa_dim_at(q->shape, q->ndim, out_batch_ndim + 2, bd);
            const int64_t dk = fa_dim_at(k->shape, k->ndim, out_batch_ndim + 2, bd);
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
            p->sq_batch[bd] = fa_batch_stride(q, out_batch_ndim + 2, bd, p->batch_shape[bd]);
            p->sk_batch[bd] = fa_batch_stride(k, out_batch_ndim + 2, bd, p->batch_shape[bd]);
            p->sv_batch[bd] = fa_batch_stride(v, out_batch_ndim + 2, bd, p->batch_shape[bd]);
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
static mll_status fa_check_out_layout(const mll_tensor *out) {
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

static int fa_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/*
 * Bước 12 và mll_dense_attention_avx2_workspace: need =
 * align64(Lblk*Sblk*acc + Lblk*D*acc + Lblk*D*acc + 2*Lblk*acc) với
 * Lblk = min(FA_BLOCK_Q, L), Sblk = min(FA_BLOCK_K, S) và acc = sizeof
 * kiểu tính của dtype đích (double với f64, float với f32/bf16/f16).
 * Theo thứ tự đoạn: scores [Lblk*Sblk], tmp [Lblk*D], acc [Lblk*D], m
 * [Lblk], l [Lblk]. Trả 0 khi L < 1 hoặc D < 1 (ca rỗng đã trả ở bước
 * 6) hoặc một phép nhân/cộng tràn int64_t — từng phép kiểm trước khi
 * tính như pa_need của paged_attention.c; kernel trả MLL_E_UNSUPPORTED
 * còn _workspace trả 0 .
 */
static int fa_need(const fa_plan *p, fa_lay *lay) {
    const int64_t acc = (p->dtype == MLL_F64) ? (int64_t)sizeof(double) : (int64_t)sizeof(float);
    const int64_t lblk = p->L < FA_BLOCK_Q ? p->L : FA_BLOCK_Q;
    const int64_t sblk = p->S < FA_BLOCK_K ? p->S : FA_BLOCK_K;
    int64_t c_scores;
    int64_t c_rows;
    int64_t b_scores;
    int64_t b_rows;
    int64_t b_ml;
    int64_t total;
    int64_t aligned;

    memset(lay, 0, sizeof *lay);
    if (p->L < 1 || p->D < 1 || p->S < 0) {
        return 0;
    }
    if ((sblk != 0 && lblk > INT64_MAX / sblk) || lblk > INT64_MAX / p->D) {
        return 0;
    }
    c_scores = lblk * sblk;
    c_rows = lblk * p->D;
    if (c_scores > INT64_MAX / acc || c_rows > INT64_MAX / acc) {
        return 0;
    }
    b_scores = c_scores * acc;
    b_rows = c_rows * acc;
    b_ml = lblk * acc;
    if (b_ml > INT64_MAX / 2) {
        return 0;
    }
    total = b_scores;
    if (b_rows > INT64_MAX - total) {
        return 0;
    }
    total += b_rows;
    if (b_rows > INT64_MAX - total) {
        return 0;
    }
    total += b_rows;
    if (2 * b_ml > INT64_MAX - total) {
        return 0;
    }
    total += 2 * b_ml;
    if (total > INT64_MAX - (MLL_WS_ALIGN - 1)) {
        return 0;
    }
    aligned = (total + (MLL_WS_ALIGN - 1)) & ~(int64_t)(MLL_WS_ALIGN - 1);
    lay->lblk = lblk;
    lay->sblk = sblk;
    lay->off_scores = 0u;
    lay->off_tmp = (size_t)b_scores;
    lay->off_acc = (size_t)(b_scores + b_rows);
    lay->off_m = (size_t)(b_scores + 2 * b_rows);
    lay->off_l = (size_t)(b_scores + 2 * b_rows + b_ml);
    lay->need = (size_t)aligned;
    return 1;
}

/*
 * Bản chụp descriptor: chép cả struct vào bản chụp cục
 * bộ trước mọi kiểm khác. src NULL thì trả NULL để bước 1 trả MLL_E_ARG
 * đúng thứ tự out, q, k, v.
 */
static const mll_tensor *fa_snapshot(const mll_tensor *src, mll_tensor *dst) {
    if (src == NULL) return NULL;
    *dst = *src;
    return dst;
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_dense_attention_avx2_workspace(const mll_tensor *out, const mll_tensor *q,
                                                  const mll_tensor *k, const mll_tensor *v) {
    mll_tensor out_snap;
    mll_tensor q_snap;
    mll_tensor k_snap;
    mll_tensor v_snap;
    fa_plan p;
    fa_lay lay;

    out = fa_snapshot(out, &out_snap);
    q = fa_snapshot(q, &q_snap);
    k = fa_snapshot(k, &k_snap);
    v = fa_snapshot(v, &v_snap);
    if (fa_plan_shape(out, q, k, v, 0.0, &p) != MLL_OK) {
        return 0;
    }
    if (mll_tensor_is_empty(out)) {
        return 0;
    }
    if (!fa_need(&p, &lay)) {
        return 0;
    }
    return lay.need;
}

MLL_API mll_status mll_dense_attention_avx2(const mll_tensor *out, const mll_tensor *q,
                                            const mll_tensor *k, const mll_tensor *v,
                                            double scale, int32_t is_causal, void *ws,
                                            size_t ws_bytes) {
    mll_tensor out_snap;
    mll_tensor q_snap;
    mll_tensor k_snap;
    mll_tensor v_snap;
    fa_plan p;
    fa_lay lay;
    fa_ctx c;
    mll_status st;
    uintptr_t olo = 0, qlo = 0, klo = 0, vlo = 0;
    uintptr_t ohi = 0, qhi = 0, khi = 0, vhi = 0;
    int64_t idx[MLL_MAX_DIMS];
    int64_t qo = 0, ko = 0, vo = 0, oo = 0;
    int64_t flat;
    int32_t d;
    int64_t sq0, sq1, sk0, sk1, sv0, sv1, so0, so1;

    out = fa_snapshot(out, &out_snap);
    q = fa_snapshot(q, &q_snap);
    k = fa_snapshot(k, &k_snap);
    v = fa_snapshot(v, &v_snap);

    /* 1-5 (thứ tự và mã lỗi đúng như ref). */
    st = fa_plan_shape(out, q, k, v, scale, &p);
    if (st != MLL_OK) return st;
    /* 6 */
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /* 7: ngoại lệ S = 0 như ref (q/k/v được NULL, không đọc chúng). */
    if (out->data == NULL) {
        return MLL_E_ARG;
    }
    if (p.S != 0 && (q->data == NULL || k->data == NULL || v->data == NULL)) {
        return MLL_E_ARG;
    }
    /* 8 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(q, &qlo, &qhi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(k, &klo, &khi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(v, &vlo, &vhi);
    if (st != MLL_OK) return st;
    /* 9 */
    if (mll_ranges_overlap(olo, ohi, qlo, qhi) || mll_ranges_overlap(olo, ohi, klo, khi) ||
        mll_ranges_overlap(olo, ohi, vlo, vhi)) {
        return MLL_E_ALIAS;
    }
    /* 10 */
    st = fa_check_out_layout(out);
    if (st != MLL_OK) return st;
    /* 11 */
    if (fa_misaligned(out) || fa_misaligned(q) || fa_misaligned(k) || fa_misaligned(v)) {
        return MLL_E_LAYOUT;
    }
    /* 12: workspace, theo tiền lệ bước 12 của paged_attention. */
    if (!fa_need(&p, &lay)) {
        return MLL_E_UNSUPPORTED;
    }
    if (lay.need > 0u) {
        uintptr_t wlo = (uintptr_t)ws;
        uintptr_t whi;
        if (ws == NULL || ws_bytes < lay.need || wlo % (uintptr_t)MLL_WS_ALIGN != 0u ||
            lay.need > UINTPTR_MAX - wlo) {
            return MLL_E_WORKSPACE;
        }
        whi = wlo + lay.need;
        if (mll_ranges_overlap(wlo, whi, olo, ohi) || mll_ranges_overlap(wlo, whi, qlo, qhi) ||
            mll_ranges_overlap(wlo, whi, klo, khi) || mll_ranges_overlap(wlo, whi, vlo, vhi)) {
            return MLL_E_ALIAS;
        }
    }
    /* 13: dựng ngữ cảnh; kiểm tiền điều kiện GEMM của khối full
     * FA_BLOCK_Q x FA_BLOCK_K (layout lát thuộc tập cblas mà mll_matmul
     * nhận và ld/M/N/K vừa int 32 bit). Không đạt thì mọi khối đi đường
     * scalar — không đổi mã trạng thái so với ref. */
    memset(&c, 0, sizeof c);
    sq0 = q->stride[q->ndim - 2];
    sq1 = q->stride[q->ndim - 1];
    sk0 = k->stride[k->ndim - 2];
    sk1 = k->stride[k->ndim - 1];
    sv0 = v->stride[v->ndim - 2];
    sv1 = v->stride[v->ndim - 1];
    so0 = out->stride[out->ndim - 2];
    so1 = out->stride[out->ndim - 1];
    c.dtype = p.dtype;
    c.is_causal = is_causal;
    c.L = p.L;
    c.S = p.S;
    c.D = p.D;
    c.sq0 = sq0;
    c.sq1 = sq1;
    c.sk0 = sk0;
    c.sk1 = sk1;
    c.sv0 = sv0;
    c.sv1 = sv1;
    c.so0 = so0;
    c.so1 = so1;
    c.sc64 = p.scale;
    c.sc32 = 0.0f;
    if (p.dtype != MLL_F64) {
        c.sc32 = (float)p.scale;
    }
    c.gemm_ok = 0;
    if ((p.dtype == MLL_F32 || p.dtype == MLL_F64) && p.D <= (int64_t)INT_MAX &&
        fa_input_ok(FA_BLOCK_Q, p.D, sq0, sq1) && fa_input_ok(p.D, FA_BLOCK_K, sk1, sk0) &&
        fa_input_ok(FA_BLOCK_K, p.D, sv0, sv1)) {
        c.gemm_ok = 1;
    }
    c.wsb = (unsigned char *)ws;
    c.off_scores = lay.off_scores;
    c.off_tmp = lay.off_tmp;
    c.off_acc = lay.off_acc;
    c.off_m = lay.off_m;
    c.off_l = lay.off_l;

    /* 14: tính và ghi theo lát batch như ref. Đường lỗi duy nhất là
     * MLL_E_INVARIANT phòng thủ khi mll_matmul lỗi (không đạt được khi
     * bước 12-13 đạt; xem fa_gemm_*). */
    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < p.batch_numel; ++flat) {
        const unsigned char *qa = (const unsigned char *)q->data + (size_t)qo * p.elem;
        const unsigned char *kb = (const unsigned char *)k->data + (size_t)ko * p.elem;
        const unsigned char *vb = (const unsigned char *)v->data + (size_t)vo * p.elem;
        unsigned char *ob = (unsigned char *)out->data + (size_t)oo * p.elem;

        if (p.dtype == MLL_F64) {
            st = fa_slice_f64(&c, qa, kb, vb, ob);
        } else if (p.dtype == MLL_F32) {
            st = fa_slice_f32(&c, qa, kb, vb, ob);
        } else {
            st = fa_slice_half(&c, qa, kb, vb, ob);
        }
        if (st != MLL_OK) {
            return st;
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

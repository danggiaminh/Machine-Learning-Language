/*
 * fast/paged_attention.c: mll_paged_attention_avx2, đường nhanh của ref/paged_attention.h.
 * Bước kiểm, ws và vòng (token, đầu) nằm ở ref/paged_attention.c (paged_attention_impl.h); file này
 * chỉ có phép tính một (token, đầu) f32 với q, K, V, out liền theo D.
 */
#include "ref/paged_attention_impl.h"

#include <float.h>
#include <math.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/paged_attention.c needs AVX2+FMA (__AVX2__ and __FMA__): build CSRC/fast/** with cflags-fast.txt (-mavx2 -mfma -mf16c)"
#endif
#if defined(__FAST_MATH__)
#error "fast/paged_attention.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/paged_attention.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/paged_attention.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/paged_attention.c needs signed zeros and no reassociation of floating point operations"
#endif

enum {
    FP_W = 8,      /* float mỗi vectơ */
    FP_ROWS = 4,   /* số K_j tính điểm cùng lúc */
    FP_COLS = 64   /* số cột của V cộng dồn trong thanh ghi mỗi lượt */
};

/* Mặt nạ n phần tử đầu, 0 <= n <= 8. */
static __m256i fp_mask(int64_t n) {
    static const int32_t bits[16] = {-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0};

    return _mm256_loadu_si256((const __m256i *)(const void *)(bits + FP_W - n));
}

/* Cộng ngang bốn vectơ; phần tử r của kết quả là tổng của a[r]. */
static __m128 fp_hsum4(__m256 a0, __m256 a1, __m256 a2, __m256 a3) {
    const __m256 s = _mm256_hadd_ps(_mm256_hadd_ps(a0, a1), _mm256_hadd_ps(a2, a3));

    return _mm_add_ps(_mm256_castps256_ps128(s), _mm256_extractf128_ps(s, 1));
}

/* Đa thức như fa_exp8 của fast/softmax.c, u <= 0 hoặc -inf, không NaN. Dưới -103,97 thì
 * expf trả 0; từ đó tới -87,34 lấy exp(-87,34). */
static __m256 fp_exp8(__m256 u) {
    const __m256 uc = _mm256_max_ps(u, _mm256_set1_ps(-87.336544f));
    const __m256 kf = _mm256_round_ps(_mm256_mul_ps(uc, _mm256_set1_ps(1.44269504088896341f)),
                                      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m256i ki = _mm256_cvtps_epi32(kf);
    const __m256i bits = _mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23);
    const __m256 tiny = _mm256_cmp_ps(u, _mm256_set1_ps(-103.972084f), _CMP_LT_OQ);
    __m256 r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(0.693359375f), uc);
    __m256 e = _mm256_set1_ps(1.0f / 5040.0f);

    r = _mm256_fnmadd_ps(kf, _mm256_set1_ps(-2.12194440e-4f), r);
    e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0f / 720.0f));
    e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0f / 120.0f));
    e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0f / 24.0f));
    e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0f / 6.0f));
    e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(0.5f));
    e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0f));
    e = _mm256_fmadd_ps(e, r, _mm256_set1_ps(1.0f));
    return _mm256_andnot_ps(tiny, _mm256_mul_ps(e, _mm256_castsi256_ps(bits)));
}

/* s_j = sc * <q, K_j> cho ns khóa liền nhau, cách nhau step phần tử. */
static void fp_scores(const float *q, const float *k, int64_t step, int64_t ns, int64_t dim,
                      float sc, float *s) {
    const int64_t vec = dim / FP_W * FP_W;
    const __m256i mask = fp_mask(dim - vec);
    int64_t j;

    for (j = 0; j < ns; j += FP_ROWS) {
        const int64_t rows = ns - j < FP_ROWS ? ns - j : FP_ROWS;
        const float *p[FP_ROWS];
        __m256 a[FP_ROWS];
        __m256 b[FP_ROWS];
        float t[FP_ROWS];
        int64_t r;
        int64_t d = 0;

        /* Nhóm thiếu lặp lại hàng cuối; phần thừa của t bị bỏ. */
        for (r = 0; r < FP_ROWS; ++r) {
            p[r] = k + (j + (r < rows ? r : rows - 1)) * step;
            a[r] = _mm256_setzero_ps();
            b[r] = _mm256_setzero_ps();
        }
        for (; d + 2 * FP_W <= vec; d += 2 * FP_W) {
            const __m256 q0 = _mm256_loadu_ps(q + d);
            const __m256 q1 = _mm256_loadu_ps(q + d + FP_W);

            for (r = 0; r < FP_ROWS; ++r) {
                a[r] = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p[r] + d), a[r]);
                b[r] = _mm256_fmadd_ps(q1, _mm256_loadu_ps(p[r] + d + FP_W), b[r]);
            }
        }
        if (d < vec) {
            const __m256 q0 = _mm256_loadu_ps(q + d);

            for (r = 0; r < FP_ROWS; ++r) {
                a[r] = _mm256_fmadd_ps(q0, _mm256_loadu_ps(p[r] + d), a[r]);
            }
        }
        if (vec < dim) {
            const __m256 q0 = _mm256_maskload_ps(q + vec, mask);

            for (r = 0; r < FP_ROWS; ++r) {
                b[r] = _mm256_fmadd_ps(q0, _mm256_maskload_ps(p[r] + vec, mask), b[r]);
            }
        }
        for (r = 0; r < FP_ROWS; ++r) {
            a[r] = _mm256_add_ps(a[r], b[r]);
        }
        _mm_storeu_ps(t, _mm_mul_ps(fp_hsum4(a[0], a[1], a[2], a[3]), _mm_set1_ps(sc)));
        for (r = 0; r < rows; ++r) {
            s[j + r] = t[r];
        }
    }
}

/* Max của s; 0 khi có NaN hoặc max không hữu hạn. */
static int fp_max(const float *s, int64_t len, float *max_out) {
    __m256 m = _mm256_set1_ps(-INFINITY);
    __m256 nan = _mm256_setzero_ps();
    float lane[FP_W];
    float best = -INFINITY;
    int64_t j;

    for (j = 0; j + FP_W <= len; j += FP_W) {
        const __m256 v = _mm256_loadu_ps(s + j);

        m = _mm256_max_ps(m, v);
        nan = _mm256_or_ps(nan, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
    }
    if (_mm256_movemask_ps(nan) != 0) {
        return 0;
    }
    for (; j < len; ++j) {
        if (s[j] != s[j]) {
            return 0;
        }
        if (s[j] > best) {
            best = s[j];
        }
    }
    _mm256_storeu_ps(lane, m);
    for (j = 0; j < FP_W; ++j) {
        if (lane[j] > best) {
            best = lane[j];
        }
    }
    *max_out = best;
    return best >= -FLT_MAX && best <= FLT_MAX;
}

/* s_j thành e_j = exp(s_j - m); trả tổng e_j. */
static float fp_weights(float *s, int64_t len, float m) {
    const __m256 vm = _mm256_set1_ps(m);
    __m256 sum = _mm256_setzero_ps();
    float lane[FP_W];
    float z = 0.0f;
    int64_t j;

    for (j = 0; j < len; j += FP_W) {
        const __m256i mask = fp_mask(len - j < FP_W ? len - j : FP_W);
        const __m256 u = _mm256_sub_ps(_mm256_maskload_ps(s + j, mask), vm);
        /* Ô ngoài mặt nạ có u = -m, có thể dương: thay bằng 0 trước khi tính. */
        const __m256 e = _mm256_and_ps(
            fp_exp8(_mm256_and_ps(u, _mm256_castsi256_ps(mask))), _mm256_castsi256_ps(mask));

        _mm256_maskstore_ps(s + j, mask, e);
        sum = _mm256_add_ps(sum, e);
    }
    _mm256_storeu_ps(lane, sum);
    for (j = 0; j < FP_W; ++j) {
        z = z + lane[j];
    }
    return z;
}

/* a[0, cols) += sum_j e_j * V_j[0, cols), 1 <= cols <= FP_COLS. */
static void fp_values(const float *e, const float *v, int64_t step, int64_t ns, int64_t cols,
                      float *a) {
    const int64_t nv = (cols + FP_W - 1) / FP_W;
    const __m256i mask = fp_mask(cols - (nv - 1) * FP_W);
    __m256 acc[FP_COLS / FP_W];
    int64_t j;
    int64_t g;

    if (cols == FP_COLS) {
        for (g = 0; g < FP_COLS / FP_W; ++g) {
            acc[g] = _mm256_loadu_ps(a + g * FP_W);
        }
        for (j = 0; j < ns; ++j) {
            const __m256 ej = _mm256_broadcast_ss(e + j);
            const float *row = v + j * step;

            for (g = 0; g < FP_COLS / FP_W; ++g) {
                acc[g] = _mm256_fmadd_ps(ej, _mm256_loadu_ps(row + g * FP_W), acc[g]);
            }
        }
        for (g = 0; g < FP_COLS / FP_W; ++g) {
            _mm256_storeu_ps(a + g * FP_W, acc[g]);
        }
        return;
    }
    for (g = 0; g < nv; ++g) {
        const __m256i gm = g + 1 < nv ? fp_mask(FP_W) : mask;
        __m256 s0 = _mm256_maskload_ps(a + g * FP_W, gm);
        __m256 s1 = _mm256_setzero_ps();
        __m256 s2 = _mm256_setzero_ps();
        __m256 s3 = _mm256_setzero_ps();
        const float *col = v + g * FP_W;

        for (j = 0; j + 4 <= ns; j += 4) {
            const float *row = col + j * step;

            s0 = _mm256_fmadd_ps(_mm256_broadcast_ss(e + j), _mm256_maskload_ps(row, gm), s0);
            s1 = _mm256_fmadd_ps(_mm256_broadcast_ss(e + j + 1),
                                 _mm256_maskload_ps(row + step, gm), s1);
            s2 = _mm256_fmadd_ps(_mm256_broadcast_ss(e + j + 2),
                                 _mm256_maskload_ps(row + 2 * step, gm), s2);
            s3 = _mm256_fmadd_ps(_mm256_broadcast_ss(e + j + 3),
                                 _mm256_maskload_ps(row + 3 * step, gm), s3);
        }
        for (; j < ns; ++j) {
            s0 = _mm256_fmadd_ps(_mm256_broadcast_ss(e + j),
                                 _mm256_maskload_ps(col + j * step, gm), s0);
        }
        s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
        _mm256_maskstore_ps(a + g * FP_W, gm, s0);
    }
}

/* 1 khi cả n phần tử hữu hạn. Xét cả inf: có một giá trị u mà expf(u) = 0 còn fp_exp8(u) > 0, nên
 * V = inf cho NaN ở ref và inf ở đây. */
static int fp_finite(const float *a, int64_t n) {
    int32_t bad = 0;
    int64_t d;

    for (d = 0; d < n; ++d) {
        bad |= !(fabsf(a[d]) <= FLT_MAX);
    }
    return bad == 0;
}

/* Một (token i, đầu h): công thức 0-5 của paged_attention.h. */
static int fp_head_f32(const pa_ctx *c, int64_t i, int64_t h, int64_t seq, int64_t len,
                       int64_t nb, float sc) {
    const int64_t dim = c->n_dim;
    const int64_t step = c->kvs[2];
    const int64_t head = (h / c->n_grp) * c->kvs[3];
    const float *q = (const float *)c->q + i * c->qs[0] + h * c->qs[1];
    const float *kv = (const float *)c->kv;
    float *out = (float *)c->out + i * c->os[0] + h * c->os[1];
    float *s = (float *)c->ws;
    float *a = s + c->n_ctx;
    int64_t b;
    int64_t d;
    float m = 0.0f;
    float z;

    if (c->dtype != MLL_F32 ||
        (dim > 1 && (c->qs[2] != 1 || c->kvs[4] != 1 || c->os[2] != 1))) {
        return mll_pa_head_f32(c, i, h, seq, len, nb, sc);
    }
    for (b = 0; b < nb; ++b) {
        const int64_t j = b * c->n_slot;
        int64_t pg = 0;

        if (!pa_page_get(c, seq, b, &pg)) {
            return 0;
        }
        fp_scores(q, kv + pg * c->kvs[0] + head, step, len - j < c->n_slot ? len - j : c->n_slot,
                  dim, sc, s + j);
    }
    if (!fp_max(s, len, &m)) {
        return mll_pa_head_f32(c, i, h, seq, len, nb, sc);
    }
    z = fp_weights(s, len, m);
    memset(a, 0, (size_t)dim * sizeof(float));
    for (b = 0; b < nb; ++b) {
        const int64_t j = b * c->n_slot;
        int64_t pg = 0;

        if (!pa_page_get(c, seq, b, &pg)) {
            return 0;
        }
        for (d = 0; d < dim; d += FP_COLS) {
            fp_values(s + j, kv + pg * c->kvs[0] + c->kvs[1] + head + d, step,
                      len - j < c->n_slot ? len - j : c->n_slot,
                      dim - d < FP_COLS ? dim - d : FP_COLS, a + d);
        }
    }
    /* fp_values cộng các khóa theo bốn tổng riêng, nên nhiều NaN cùng cột thì NaN còn lại khác ref (xem
     * nan_scan.h): để ref tính lại. out chưa ghi, thân ref ghi lại từ đầu s và a. */
    if (!fp_finite(a, dim)) {
        return mll_pa_head_f32(c, i, h, seq, len, nb, sc);
    }
    for (d = 0; d < dim; ++d) {
        out[d] = a[d] / z;
    }
    return 1;
}

MLL_API mll_status mll_paged_attention_avx2(const mll_tensor *out, const mll_tensor *q,
                                            const mll_tensor *kv_cache,
                                            const mll_tensor *block_table,
                                            const mll_tensor *tok_seq, const mll_tensor *ctx_len,
                                            double scale, void *ws, size_t ws_bytes) {
    return mll_pa_exec(out, q, kv_cache, block_table, tok_seq, ctx_len, scale, ws, ws_bytes,
                       fp_head_f32);
}

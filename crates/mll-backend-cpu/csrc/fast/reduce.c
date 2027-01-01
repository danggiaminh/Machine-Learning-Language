/*
 * fast/reduce.c: mll_sum_avx2/mean/max đường nhanh của ref/reduce.c.
 * Cùng thứ tự kiểm và mã lỗi (thân kiểm chép nguyên văn). Chỉ đường phẳng
 * contiguous được vectơ hoá: sum/mean f32/f64 dùng cộng cây trong dung sai
 * (f32 cộng ở double như ref); bf16/f16 sum/mean giữ cộng tuần tự ở double,
 * trùng bit với ref;
 * max float trả đúng NaN của ref (NaN đầu tiên từ phần tử thứ hai, không có thì
 * phần tử đầu; phát hiện theo khối) và dấu
 * của 0 đầu tiên đạt cực đại; i64 sum/max và i32 max chính xác trên số
 * nguyên theo modulo/dấu. Đường không contiguous và i8/bool giữ scalar.
 */
#include "ref/reduce.h"

#include <float.h>
#include <math.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/reduce.c needs AVX2+FMA (__AVX2__ and __FMA__)"
#endif
#if defined(__FAST_MATH__)
#error "fast/reduce.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/reduce.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/reduce.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/reduce.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/reduce.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* Mã op nội bộ; chỉ ba hàm công khai ở cuối file truyền vào. */
enum { RED_SUM = 0, RED_MEAN = 1, RED_MAX = 2 };

/* Thân tích luỹ trực tiếp (không qua callback) để thứ tự cộng và dừng ở
 * NaN của max đọc được tại một chỗ. */
static double red_reduce_f64(int32_t op, const double *x, const mll_tensor *t, int64_t numel) {
    double acc = 0.0;
    int64_t flat;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int32_t d;

    (void)t;
    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < numel; ++flat) {
        double val = x[off];
        if (op == RED_MAX) {
            if (flat == 0) {
                acc = val;
            } else if (val != val) {
                acc = val;
                break;
            } else if (val > acc) {
                acc = val;
            }
        } else {
            acc = acc + val;
        }
        d = t->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < t->shape[d]) {
                idx[d] += 1;
                off += t->stride[d];
                break;
            }
            off -= t->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    if (op == RED_MEAN) {
        acc = acc / (double)numel;
    }
    return acc;
}

/* Kết của sum/mean f32-kind: tổng double, làm tròn về float đúng một lần. */
static float red_finish_f32(int32_t op, double total, int64_t numel) {
    return (float)((op == RED_MEAN) ? total / (double)numel : total);
}

static float red_reduce_f32kind(int32_t dtype, int32_t op, const void *xbase,
                                const mll_tensor *t, int64_t numel) {
    float acc = 0.0f; /* max */
    double total = 0.0; /* sum, mean */
    int64_t flat;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < numel; ++flat) {
        float val;
        if (dtype == MLL_F32) {
            val = ((const float *)xbase)[off];
        } else if (dtype == MLL_BF16) {
            val = mll_bf16_to_f32(((const uint16_t *)xbase)[off]);
        } else {
            val = mll_f16_to_f32(((const uint16_t *)xbase)[off]);
        }
        if (op == RED_MAX) {
            if (flat == 0) {
                acc = val;
            } else if (val != val) {
                acc = val;
                break;
            } else if (val > acc) {
                acc = val;
            }
        } else {
            total = total + (double)val;
        }
        d = t->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < t->shape[d]) {
                idx[d] += 1;
                off += t->stride[d];
                break;
            }
            off -= t->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    return (op == RED_MAX) ? acc : red_finish_f32(op, total, numel);
}

static int64_t red_reduce_i64(int32_t op, const uint64_t *x, const mll_tensor *t,
                              int64_t numel) {
    uint64_t acc = 0;
    int64_t flat;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int32_t d;

    (void)op;
    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < numel; ++flat) {
        acc = acc + x[off];
        d = t->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < t->shape[d]) {
                idx[d] += 1;
                off += t->stride[d];
                break;
            }
            off -= t->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    if (acc <= (uint64_t)INT64_MAX) {
        return (int64_t)acc;
    }
    return -1 - (int64_t)(UINT64_MAX - acc);
}

static int64_t red_reduce_max_i64(const uint64_t *x, const mll_tensor *t, int64_t numel,
                                  int32_t *started) {
    int64_t acc = 0;
    int64_t flat;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int32_t d;

    *started = 0;
    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < numel; ++flat) {
        uint64_t u = x[off];
        int64_t val = (u <= (uint64_t)INT64_MAX) ? (int64_t)u : -1 - (int64_t)(UINT64_MAX - u);
        if (flat == 0) {
            acc = val;
            *started = 1;
        } else if (val > acc) {
            acc = val;
        }
        d = t->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < t->shape[d]) {
                idx[d] += 1;
                off += t->stride[d];
                break;
            }
            off -= t->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    return acc;
}

static int32_t red_reduce_max_smallint(int32_t dtype, const void *xbase,
                                       const mll_tensor *t, int64_t numel) {
    int32_t acc = 0;
    int64_t flat;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    for (flat = 0; flat < numel; ++flat) {
        int32_t val;
        if (dtype == MLL_I32) {
            uint32_t u = ((const uint32_t *)xbase)[off];
            val = (u <= (uint32_t)INT32_MAX) ? (int32_t)u : -1 - (int32_t)(UINT32_MAX - u);
        } else if (dtype == MLL_I8) {
            uint8_t u = ((const uint8_t *)xbase)[off];
            val = (u <= (uint8_t)INT8_MAX) ? (int32_t)u : -1 - (int32_t)(UINT8_MAX - u);
        } else { /* MLL_BOOL */
            val = (((const uint8_t *)xbase)[off] != 0) ? 1 : 0;
        }
        if (flat == 0) {
            acc = val;
        } else if (val > acc) {
            acc = val;
        }
        d = t->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < t->shape[d]) {
                idx[d] += 1;
                off += t->stride[d];
                break;
            }
            off -= t->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) break;
    }
    return acc;
}

/* ---- Đường phẳng cho tensor contiguous ----
 * Định nghĩa contiguous chép từ layout.rs is_contiguous (mll-core): duyệt
 * từ phải sang trái; chiều kích thước 1 bỏ qua (không kiểm stride lưu);
 * chiều kích thước > 1 phải có stride bằng tích kỳ vọng hiện tại, rồi kỳ
 * vọng nhân kích thước chiều; tích kỳ vọng tràn thì không contiguous.
 * Tensor rỗng (có chiều 0) coi là contiguous như layout.rs, nhưng không
 * tới được đây vì numel == 0 đã xử lý ở bước 5. Rẻ: tối đa 2 * MLL_MAX_DIMS
 * phép toán ở điểm lập kế hoạch, không cấp phát.
 *
 * Vì sao cùng thứ tự phần tử như odometer: odometer liệt kê chỉ số đa
 * chiều theo hàng (chiều phải nhất chạy nhanh nhất) với offset =
 * sum(idx[d] * stride[d]). Theo định nghĩa trên, stride[d] bằng tích các
 * shape[k] với k > d (nhân thêm chiều kích thước 1 không đổi tích, và các
 * chiều đó có idx luôn 0), đúng hệ số mixed-radix hàng-chính của idx[d].
 * Do đó offset tại bước thứ i bằng i, dãy x[offset] của odometer trùng dãy
 * x[i] tuyến tính: cùng thứ tự cộng/so sánh, kể cả vị trí dừng ở NaN của
 * max và dấu của 0 đầu tiên đạt cực đại. Kết quả bit-identical.
 * Hàm chuyên theo dtype/op chọn một lần ở red_exec (như act_row của act.c);
 * vòng trong không còn switch dtype/op. numel >= 1 ở mọi hàm dưới. */
static int red_is_contiguous(const mll_tensor *t) {
    int64_t expected = 1;
    int32_t d;

    for (d = 0; d < t->ndim; ++d) {
        if (t->shape[d] == 0) return 1;
    }
    for (d = t->ndim - 1; d >= 0; --d) {
        int64_t n = t->shape[d];
        if (n == 1) continue;
        if (t->stride[d] != expected) return 0;
        if (expected > INT64_MAX / n) return 0;
        expected *= n;
    }
    return 1;
}


/* ---- Véc hoá đường phẳng contiguous ---- */
static double red_hsum4_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d s = _mm_add_pd(lo, hi);
    s = _mm_add_sd(s, _mm_shuffle_pd(s, s, 1));
    return _mm_cvtsd_f64(s);
}
static __m256 red_widen8_half(const uint16_t *p, int is_bf16) {
    if (is_bf16) {
        __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)p));
        return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
    }
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)p));
}
static float red_hmax8_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(1, 0, 3, 2)));
    m = _mm_max_ps(m, _mm_shuffle_ps(m, m, _MM_SHUFFLE(0, 1, 0, 1)));
    return _mm_cvtss_f32(m);
}
static double red_hmax4_pd(__m256d v) {
    __m128d lo = _mm256_castpd256_pd128(v);
    __m128d hi = _mm256_extractf128_pd(v, 1);
    __m128d m = _mm_max_pd(lo, hi);
    m = _mm_max_pd(m, _mm_shuffle_pd(m, m, 1));
    return _mm_cvtsd_f64(m);
}

static double red_flat_f64(int32_t op, const double *x, int64_t numel) {
    int64_t i = 0;
    if (op == RED_MAX) {
        const double first = x[0];
        __m256d vacc = _mm256_set1_pd(first);
        double acc;
        /* Phần tử đầu là NaN: ref giữ nó tới khi gặp NaN kế tiếp. */
        if (first != first) {
            int64_t k;
            for (k = 1; k < numel; ++k) {
                const double val = x[k];
                if (val != val) return val;
            }
            return first;
        }
        for (; i + 4 <= numel; i += 4) {
            __m256d v = _mm256_loadu_pd(x + i);
            if (_mm256_movemask_pd(_mm256_cmp_pd(v, v, _CMP_UNORD_Q)) != 0) {
                int64_t k;
                for (k = i; k < numel; ++k) if (x[k] != x[k]) return x[k];
            }
            vacc = _mm256_max_pd(vacc, v);
        }
        acc = red_hmax4_pd(vacc);
        for (; i < numel; ++i) {
            if (x[i] != x[i]) return x[i];
            if (x[i] > acc) acc = x[i];
        }
        if (acc == 0.0) {
            int64_t k;
            for (k = 0; k < numel; ++k) if (x[k] == 0.0) return x[k];
        }
        return acc;
    }
    {
        __m256d a0 = _mm256_setzero_pd();
        __m256d a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd();
        __m256d a3 = _mm256_setzero_pd();
        double acc;
        for (; i + 16 <= numel; i += 16) {
            a0 = _mm256_add_pd(a0, _mm256_loadu_pd(x + i));
            a1 = _mm256_add_pd(a1, _mm256_loadu_pd(x + i + 4));
            a2 = _mm256_add_pd(a2, _mm256_loadu_pd(x + i + 8));
            a3 = _mm256_add_pd(a3, _mm256_loadu_pd(x + i + 12));
        }
        for (; i + 4 <= numel; i += 4)
            a0 = _mm256_add_pd(a0, _mm256_loadu_pd(x + i));
        acc = red_hsum4_pd(_mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)));
        for (; i < numel; ++i) acc = acc + x[i];
        if (op == RED_MEAN) acc = acc / (double)numel;
        return acc;
    }
}

static float red_flat_f32(int32_t op, const float *x, int64_t numel) {
    int64_t i = 0;
    if (op == RED_MAX) {
        const float first = x[0];
        __m256 vacc = _mm256_set1_ps(first);
        float acc;
        /* Phần tử đầu là NaN: ref giữ nó tới khi gặp NaN kế tiếp. */
        if (first != first) {
            int64_t k;
            for (k = 1; k < numel; ++k) {
                const float val = x[k];
                if (val != val) return val;
            }
            return first;
        }
        for (; i + 8 <= numel; i += 8) {
            __m256 v = _mm256_loadu_ps(x + i);
            if (_mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)) != 0) {
                int64_t k;
                for (k = i; k < numel; ++k) if (x[k] != x[k]) return x[k];
            }
            vacc = _mm256_max_ps(vacc, v);
        }
        acc = red_hmax8_ps(vacc);
        for (; i < numel; ++i) {
            if (x[i] != x[i]) return x[i];
            if (x[i] > acc) acc = x[i];
        }
        if (acc == 0.0f) {
            int64_t k;
            for (k = 0; k < numel; ++k) if (x[k] == 0.0f) return x[k];
        }
        return acc;
    }
    {
        __m256d a0 = _mm256_setzero_pd();
        __m256d a1 = _mm256_setzero_pd();
        __m256d a2 = _mm256_setzero_pd();
        __m256d a3 = _mm256_setzero_pd();
        double total;
        for (; i + 16 <= numel; i += 16) {
            a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(x + i)));
            a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(_mm_loadu_ps(x + i + 4)));
            a2 = _mm256_add_pd(a2, _mm256_cvtps_pd(_mm_loadu_ps(x + i + 8)));
            a3 = _mm256_add_pd(a3, _mm256_cvtps_pd(_mm_loadu_ps(x + i + 12)));
        }
        for (; i + 4 <= numel; i += 4)
            a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(_mm_loadu_ps(x + i)));
        total = red_hsum4_pd(_mm256_add_pd(_mm256_add_pd(a0, a1), _mm256_add_pd(a2, a3)));
        for (; i < numel; ++i) total = total + (double)x[i];
        return red_finish_f32(op, total, numel);
    }
}

static float red_flat_bf16(int32_t op, const uint16_t *x, int64_t numel) {
    float acc = 0.0f;
    double total = 0.0;
    int64_t i;
    if (op == RED_MAX) {
        const float first = mll_bf16_to_f32(x[0]);
        __m256 vacc = _mm256_set1_ps(first);
        /* Phần tử đầu là NaN: ref giữ nó tới khi gặp NaN kế tiếp. */
        if (first != first) {
            int64_t k;
            for (k = 1; k < numel; ++k) {
                const float val = mll_bf16_to_f32(x[k]);
                if (val != val) return val;
            }
            return first;
        }
        for (i = 0; i + 8 <= numel; i += 8) {
            __m256 v = red_widen8_half(x + i, 1);
            if (_mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)) != 0) {
                int64_t k;
                for (k = i; k < numel; ++k) {
                    float val = mll_bf16_to_f32(x[k]);
                    if (val != val) return val;
                }
            }
            vacc = _mm256_max_ps(vacc, v);
        }
        acc = red_hmax8_ps(vacc);
        for (; i < numel; ++i) {
            float val = mll_bf16_to_f32(x[i]);
            if (val != val) return val;
            if (val > acc) acc = val;
        }
        if (acc == 0.0f) {
            int64_t k;
            for (k = 0; k < numel; ++k) {
                float val = mll_bf16_to_f32(x[k]);
                if (val == 0.0f) return val;
            }
        }
        return acc;
    }
    for (i = 0; i < numel; ++i) {
        total = total + (double)mll_bf16_to_f32(x[i]);
    }
    return red_finish_f32(op, total, numel);
}

static float red_flat_f16(int32_t op, const uint16_t *x, int64_t numel) {
    float acc = 0.0f;
    double total = 0.0;
    int64_t i;
    if (op == RED_MAX) {
        const float first = mll_f16_to_f32(x[0]);
        __m256 vacc = _mm256_set1_ps(first);
        /* Phần tử đầu là NaN: ref giữ nó tới khi gặp NaN kế tiếp. */
        if (first != first) {
            int64_t k;
            for (k = 1; k < numel; ++k) {
                const float val = mll_f16_to_f32(x[k]);
                if (val != val) return val;
            }
            return first;
        }
        for (i = 0; i + 8 <= numel; i += 8) {
            __m256 v = red_widen8_half(x + i, 0);
            if (_mm256_movemask_ps(_mm256_cmp_ps(v, v, _CMP_UNORD_Q)) != 0) {
                int64_t k;
                for (k = i; k < numel; ++k) {
                    float val = mll_f16_to_f32(x[k]);
                    if (val != val) return val;
                }
            }
            vacc = _mm256_max_ps(vacc, v);
        }
        acc = red_hmax8_ps(vacc);
        for (; i < numel; ++i) {
            float val = mll_f16_to_f32(x[i]);
            if (val != val) return val;
            if (val > acc) acc = val;
        }
        if (acc == 0.0f) {
            int64_t k;
            for (k = 0; k < numel; ++k) {
                float val = mll_f16_to_f32(x[k]);
                if (val == 0.0f) return val;
            }
        }
        return acc;
    }
    for (i = 0; i < numel; ++i) {
        total = total + (double)mll_f16_to_f32(x[i]);
    }
    return red_finish_f32(op, total, numel);
}

static int64_t red_flat_i64_sum(const uint64_t *x, int64_t numel) {
    __m256i a0 = _mm256_setzero_si256();
    __m256i a1 = _mm256_setzero_si256();
    __m256i a2 = _mm256_setzero_si256();
    __m256i a3 = _mm256_setzero_si256();
    uint64_t acc;
    uint64_t lanes[4];
    int64_t i = 0;
    for (; i + 16 <= numel; i += 16) {
        a0 = _mm256_add_epi64(a0, _mm256_loadu_si256((const __m256i *)(x + i)));
        a1 = _mm256_add_epi64(a1, _mm256_loadu_si256((const __m256i *)(x + i + 4)));
        a2 = _mm256_add_epi64(a2, _mm256_loadu_si256((const __m256i *)(x + i + 8)));
        a3 = _mm256_add_epi64(a3, _mm256_loadu_si256((const __m256i *)(x + i + 12)));
    }
    for (; i + 4 <= numel; i += 4)
        a0 = _mm256_add_epi64(a0, _mm256_loadu_si256((const __m256i *)(x + i)));
    _mm256_storeu_si256((__m256i *)lanes,
                        _mm256_add_epi64(_mm256_add_epi64(a0, a1), _mm256_add_epi64(a2, a3)));
    acc = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
    for (; i < numel; ++i) acc = acc + x[i];
    if (acc <= (uint64_t)INT64_MAX) {
        return (int64_t)acc;
    }
    return -1 - (int64_t)(UINT64_MAX - acc);
}

static int64_t red_flat_i64_max(const uint64_t *x, int64_t numel) {
    int64_t acc;
    int64_t i = 0;
    uint64_t u0 = x[0];
    __m256i vacc;
    int64_t lanes[4];

    acc = (u0 <= (uint64_t)INT64_MAX) ? (int64_t)u0 : -1 - (int64_t)(UINT64_MAX - u0);
    vacc = _mm256_set1_epi64x((long long)acc);
    for (; i + 4 <= numel; i += 4) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        __m256i gt = _mm256_cmpgt_epi64(v, vacc);
        vacc = _mm256_blendv_epi8(vacc, v, gt);
    }
    _mm256_storeu_si256((__m256i *)lanes, vacc);
    acc = lanes[0];
    if (lanes[1] > acc) acc = lanes[1];
    if (lanes[2] > acc) acc = lanes[2];
    if (lanes[3] > acc) acc = lanes[3];
    for (; i < numel; ++i) {
        uint64_t u = x[i];
        int64_t val = (u <= (uint64_t)INT64_MAX) ? (int64_t)u : -1 - (int64_t)(UINT64_MAX - u);
        if (val > acc) acc = val;
    }
    return acc;
}

static int32_t red_flat_max_i32(const uint32_t *x, int64_t numel) {
    int32_t acc;
    int64_t i = 0;
    uint32_t u0 = x[0];
    __m256i vacc;
    int32_t lanes[8];

    acc = (u0 <= (uint32_t)INT32_MAX) ? (int32_t)u0 : -1 - (int32_t)(UINT32_MAX - u0);
    vacc = _mm256_set1_epi32(acc);
    for (; i + 8 <= numel; i += 8) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(x + i));
        vacc = _mm256_max_epi32(vacc, v);
    }
    _mm256_storeu_si256((__m256i *)lanes, vacc);
    {
        int t;
        for (t = 0; t < 8; ++t) if (lanes[t] > acc) acc = lanes[t];
    }
    for (; i < numel; ++i) {
        uint32_t u = x[i];
        int32_t val = (u <= (uint32_t)INT32_MAX) ? (int32_t)u : -1 - (int32_t)(UINT32_MAX - u);
        if (val > acc) acc = val;
    }
    return acc;
}

static int32_t red_flat_max_i8(const uint8_t *x, int64_t numel) {
    int32_t acc;
    int64_t i;
    uint8_t u0 = x[0];

    acc = (u0 <= (uint8_t)INT8_MAX) ? (int32_t)u0 : -1 - (int32_t)(UINT8_MAX - u0);
    for (i = 1; i < numel; ++i) {
        uint8_t u = x[i];
        int32_t val = (u <= (uint8_t)INT8_MAX) ? (int32_t)u : -1 - (int32_t)(UINT8_MAX - u);
        if (val > acc) acc = val;
    }
    return acc;
}

static int32_t red_flat_max_bool(const uint8_t *x, int64_t numel) {
    int32_t acc;
    int64_t i;

    acc = (x[0] != 0) ? 1 : 0;
    for (i = 1; i < numel; ++i) {
        int32_t val = (x[i] != 0) ? 1 : 0;
        if (val > acc) acc = val;
    }
    return acc;
}

/* ---- Kiểm ---- */

static int red_supported(int32_t op, int32_t dtype) {
    switch (dtype) {
    case MLL_F64:
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16:
        return 1;
    case MLL_I64:
        return op != RED_MEAN;
    case MLL_I32:
    case MLL_I8:
    case MLL_BOOL:
        return op == RED_MAX;
    default:
        return 0;
    }
}

/* Nhân shape có kiểm tràn: trả 0 khi tràn int64 (điều kiện này cũng bị
 * bước 7 byte-range chặn bằng MLL_E_SHAPE trước vòng duyệt, nhưng numel
 * không được dựa vào thứ tự đó). Shape không âm vì descriptor đã qua
 * mll_tensor_check ở bước 1. */
static int64_t red_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t i;
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] != 0 && n > INT64_MAX / t->shape[i]) return 0;
        n *= t->shape[i];
    }
    return n;
}

static int red_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static void red_store_empty(int32_t op, int32_t dtype, void *out) {
    if (dtype == MLL_F64) {
        double v = (op == RED_MAX) ? -INFINITY : ((op == RED_MEAN) ? (0.0 / 0.0) : 0.0);
        ((double *)out)[0] = v;
    } else if (dtype == MLL_F32) {
        float v = (op == RED_MAX) ? -INFINITY : ((op == RED_MEAN) ? (0.0f / 0.0f) : 0.0f);
        ((float *)out)[0] = v;
    } else if (dtype == MLL_BF16) {
        float v = (op == RED_MAX) ? -INFINITY : ((op == RED_MEAN) ? (0.0f / 0.0f) : 0.0f);
        ((uint16_t *)out)[0] = mll_f32_to_bf16(v);
    } else if (dtype == MLL_F16) {
        float v = (op == RED_MAX) ? -INFINITY : ((op == RED_MEAN) ? (0.0f / 0.0f) : 0.0f);
        ((uint16_t *)out)[0] = mll_f32_to_f16(v);
    } else if (dtype == MLL_I64) {
        ((uint64_t *)out)[0] = (op == RED_MAX) ? (uint64_t)INT64_MIN : 0u;
    } else if (dtype == MLL_I32) {
        ((uint32_t *)out)[0] = (uint32_t)INT32_MIN;
    } else if (dtype == MLL_I8) {
        ((uint8_t *)out)[0] = (uint8_t)INT8_MIN;
    } else { /* MLL_BOOL max */
        ((uint8_t *)out)[0] = 0u;
    }
}

static mll_status red_exec(int32_t op, const mll_tensor *out, const mll_tensor *x) {
    mll_status st;
    uintptr_t olo = 0, xlo = 0, ohi = 0, xhi = 0;
    int64_t numel;
    int contiguous = 0;

    /* 1 */
    st = mll_tensor_check(out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    /* 2 */
    if (out->dtype != x->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!red_supported(op, x->dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 4 */
    if (out->ndim != 0) {
        return MLL_E_SHAPE;
    }
    numel = red_numel(x); /* đã kiểm tràn; 0 khi x rỗng hoặc tràn (bước 7 chặn tràn) */
    if (mll_tensor_is_empty(x)) numel = 0;
    /* 5/6: out luôn có 1 phần tử; x rỗng thì không cần data của x. */
    if (out->data == NULL) {
        return MLL_E_ARG;
    }
    if (numel > 0 && x->data == NULL) {
        return MLL_E_ARG;
    }
    /* 7 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) return st;
    /* 8 */
    if (mll_ranges_overlap(olo, ohi, xlo, xhi)) {
        return MLL_E_ALIAS;
    }
    /* 10 (bước 9 không có vì out 0 chiều) */
    if (red_misaligned(out)) {
        return MLL_E_LAYOUT;
    }
    if (numel > 0 && red_misaligned(x)) {
        return MLL_E_LAYOUT;
    }

    /* Từ đây không còn đường trả lỗi (bước 11 không có lượt lập kế hoạch riêng). */
    if (numel == 0) {
        red_store_empty(op, x->dtype, out->data);
        return MLL_OK;
    }
    /* Lập kế hoạch: contiguous thì đi đường phẳng, không thì giữ nguyên
     * odometer. Chỉ tính ở đây (numel >= 1), tối đa 2 * MLL_MAX_DIMS phép. */
    contiguous = red_is_contiguous(x);

    switch (x->dtype) {
    case MLL_F64: {
        double r = contiguous ? red_flat_f64(op, (const double *)x->data, numel)
                              : red_reduce_f64(op, (const double *)x->data, x, numel);
        ((double *)out->data)[0] = r;
        break;
    }
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16: {
        float r;
        if (!contiguous) {
            r = red_reduce_f32kind(x->dtype, op, x->data, x, numel);
        } else if (x->dtype == MLL_F32) {
            r = red_flat_f32(op, (const float *)x->data, numel);
        } else if (x->dtype == MLL_BF16) {
            r = red_flat_bf16(op, (const uint16_t *)x->data, numel);
        } else {
            r = red_flat_f16(op, (const uint16_t *)x->data, numel);
        }
        if (x->dtype == MLL_F32) {
            ((float *)out->data)[0] = r;
        } else if (x->dtype == MLL_BF16) {
            ((uint16_t *)out->data)[0] = mll_f32_to_bf16(r);
        } else {
            ((uint16_t *)out->data)[0] = mll_f32_to_f16(r);
        }
        break;
    }
    case MLL_I64: {
        int64_t r;
        if (op == RED_MAX) {
            if (contiguous) {
                r = red_flat_i64_max((const uint64_t *)x->data, numel);
            } else {
                int32_t started = 0;
                r = red_reduce_max_i64((const uint64_t *)x->data, x, numel, &started);
            }
        } else { /* RED_SUM; RED_MEAN đã chặn ở bước 3 */
            r = contiguous ? red_flat_i64_sum((const uint64_t *)x->data, numel)
                           : red_reduce_i64(op, (const uint64_t *)x->data, x, numel);
        }
        ((uint64_t *)out->data)[0] = (uint64_t)r;
        break;
    }
    case MLL_I32:
    case MLL_I8:
    case MLL_BOOL: { /* chỉ RED_MAX tới được đây */
        int32_t r;
        if (!contiguous) {
            r = red_reduce_max_smallint(x->dtype, x->data, x, numel);
        } else if (x->dtype == MLL_I32) {
            r = red_flat_max_i32((const uint32_t *)x->data, numel);
        } else if (x->dtype == MLL_I8) {
            r = red_flat_max_i8((const uint8_t *)x->data, numel);
        } else {
            r = red_flat_max_bool((const uint8_t *)x->data, numel);
        }
        if (x->dtype == MLL_I32) {
            ((uint32_t *)out->data)[0] = (uint32_t)r;
        } else if (x->dtype == MLL_I8) {
            ((uint8_t *)out->data)[0] = (uint8_t)r;
        } else {
            ((uint8_t *)out->data)[0] = (uint8_t)(r != 0 ? 1 : 0);
        }
        break;
    }
    default:
        break; /* dtype đã kiểm ở bước 1-3 */
    }
    return MLL_OK;
}


/* ---- Hàm công khai đường nhanh ---- */

MLL_API size_t mll_sum_avx2_workspace(const mll_tensor *out, const mll_tensor *x) {
    (void)out; (void)x;
    return 0;
}
MLL_API size_t mll_mean_avx2_workspace(const mll_tensor *out, const mll_tensor *x) {
    (void)out; (void)x;
    return 0;
}
MLL_API size_t mll_max_avx2_workspace(const mll_tensor *out, const mll_tensor *a) {
    (void)out; (void)a;
    return 0;
}
MLL_API mll_status mll_sum_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                size_t ws_bytes) {
    (void)ws; (void)ws_bytes;
    return red_exec(RED_SUM, out, x);
}
MLL_API mll_status mll_mean_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                 size_t ws_bytes) {
    (void)ws; (void)ws_bytes;
    return red_exec(RED_MEAN, out, x);
}
MLL_API mll_status mll_max_avx2(const mll_tensor *out, const mll_tensor *a, void *ws,
                                size_t ws_bytes) {
    (void)ws; (void)ws_bytes;
    return red_exec(RED_MAX, out, a);
}

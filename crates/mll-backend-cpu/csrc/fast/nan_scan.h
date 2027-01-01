/*
 * nan_scan.h: tìm NaN trong một hàng đầu ra, dùng chung cho fast/norm.c, fast/rope.c,
 * fast/matmul.c và fast/dense_attention.c.
 *
 * Khi hai toán hạng cùng là NaN, x86 giữ dấu và payload của toán hạng thứ nhất, mà thứ tự toán
 * hạng của một phép * hay + là do trình dịch chọn. Vì vậy cùng công thức vẫn cho NaN khác bit giữa
 * hai file, và viết lại biểu thức không cố định được điều đó. Kernel fast gặp NaN ở đầu ra thì gọi
 * lại chính kernel ref cho cả lời gọi (dense_attention: cho riêng hàng đó): out không giao đầu vào nên
 * đầu vào còn nguyên. Riêng matmul do dispatcher gọi lại, vì ref dùng OpenBLAS (xem
 * mll_matmul_avx2_needs_recheck, hàm này bỏ quét out khi đầu vào chứng tỏ out không thể có NaN).
 */
#ifndef MLL_FAST_NAN_SCAN_H
#define MLL_FAST_NAN_SCAN_H

#include <immintrin.h>

#include "mll_common.h"

/* 1 khi n phần tử số thực từ p, cách nhau stride phần tử, có NaN. dtype: f64, f32, bf16, f16. */
static int mll_row_has_nan(int32_t dtype, const void *p, int64_t n, int64_t stride) {
    int64_t i = 0;
    int bad = 0;

    if (dtype == MLL_F64) {
        const double *v = (const double *)p;
        if (stride == 1) {
            __m256d m = _mm256_setzero_pd();
            for (; i + 8 <= n; i += 8) {
                m = _mm256_or_pd(m, _mm256_cmp_pd(_mm256_loadu_pd(v + i),
                                                  _mm256_loadu_pd(v + i + 4), _CMP_UNORD_Q));
            }
            bad = _mm256_movemask_pd(m) != 0;
        }
        for (; i < n; ++i) {
            bad |= v[i * stride] != v[i * stride];
        }
    } else if (dtype == MLL_F32) {
        const float *v = (const float *)p;
        if (stride == 1) {
            __m256 m = _mm256_setzero_ps();
            for (; i + 16 <= n; i += 16) {
                m = _mm256_or_ps(m, _mm256_cmp_ps(_mm256_loadu_ps(v + i),
                                                  _mm256_loadu_ps(v + i + 8), _CMP_UNORD_Q));
            }
            bad = _mm256_movemask_ps(m) != 0;
        }
        for (; i < n; ++i) {
            bad |= v[i * stride] != v[i * stride];
        }
    } else {
        /* bf16, f16: NaN khi phần không dấu lớn hơn mẫu bit của inf. */
        const uint16_t *v = (const uint16_t *)p;
        const int inf = dtype == MLL_BF16 ? 0x7F80 : 0x7C00;
        if (stride == 1) {
            const __m256i abs = _mm256_set1_epi16(0x7FFF);
            const __m256i vinf = _mm256_set1_epi16((short)inf);
            __m256i m = _mm256_setzero_si256();
            for (; i + 16 <= n; i += 16) {
                __m256i h = _mm256_loadu_si256((const __m256i *)(const void *)(v + i));
                m = _mm256_or_si256(m, _mm256_cmpgt_epi16(_mm256_and_si256(h, abs), vinf));
            }
            bad = _mm256_movemask_epi8(m) != 0;
        }
        for (; i < n; ++i) {
            bad |= (v[i * stride] & 0x7FFF) > inf;
        }
    }
    return bad;
}

#endif /* MLL_FAST_NAN_SCAN_H */

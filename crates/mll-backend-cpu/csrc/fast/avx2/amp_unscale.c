/*
 * fast/avx2/amp_unscale.c: mll_amp_unscale_check_avx2, đường nhanh của g5/amp_unscale.c.
 * Thân kiểm (bước 1-11 của amp_unscale.h) chép nguyên văn từ ref nên cùng thứ tự kiểm
 * và cùng mã trạng thái. Khi grad liền theo thứ tự hàng (bỏ qua chiều kích thước 1),
 * vòng ghi duyệt phẳng numel phần tử theo khối 8 (f32, bf16, f16) hoặc 4 (f64): kiểm
 * hữu hạn bằng mẫu bit của mũ, nhân bằng mul tách riêng (không FMA), bf16 làm tròn RNE
 * bằng phép nguyên như mll_f32_to_bf16, f16 bằng vcvtps2ph với RNE. Phần đuôi và mọi
 * bố cục khác giữ vòng scalar nguyên văn của ref. Kết quả trùng bit với ref.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 */
#include "g5/amp_unscale.h"

#include <float.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__) && defined(__F16C__))
#error "fast/avx2/amp_unscale.c needs AVX2+FMA+F16C (__AVX2__, __FMA__ and __F16C__)"
#endif
#if defined(__FAST_MATH__)
#error "fast/avx2/amp_unscale.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/avx2/amp_unscale.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/avx2/amp_unscale.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/avx2/amp_unscale.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/avx2/amp_unscale.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* ---- Kiểm hữu hạn bằng mẫu bit (mũ toàn 1 là inf hoặc NaN) ---- */

static int au_f32_nonfinite(float x) {
    return ((mll_f32_bits(x) & 0x7F800000u) == 0x7F800000u) ? 1 : 0;
}

static int au_f64_nonfinite(double x) {
    uint64_t b;
    memcpy(&b, &x, sizeof b);
    return ((b & UINT64_C(0x7FF0000000000000)) == UINT64_C(0x7FF0000000000000)) ? 1 : 0;
}

/* ---- Đọc/ghi một phần tử kiểu tính float theo dtype ---- */

static float au_load_f32kind(int32_t dtype, const void *p, int64_t off) {
    if (dtype == MLL_F32) {
        return ((const float *)p)[off];
    }
    if (dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)p)[off]);
    }
    return mll_f16_to_f32(((const uint16_t *)p)[off]);
}

static void au_store_f32kind(int32_t dtype, void *p, int64_t off, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[off] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[off] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[off] = mll_f32_to_f16(v);
    }
}

/* ---- Kiểm tham số (amp_unscale.h) ---- */

static int au_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

/* Miền inv_scale: NaN lọc bằng so sánh lặng trước; so sánh thứ tự sau đó bao cả ±inf
 * và giá trị hữu hạn ngoài miền float. Không đổi kiểu ở đây . */
static int au_inv_bad(double inv_scale) {
    if (inv_scale != inv_scale) {
        return 1;
    }
    if (inv_scale > (double)FLT_MAX || inv_scale < -(double)FLT_MAX) {
        return 1;
    }
    return 0;
}

static int au_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1;
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* Layout của tensor bị ghi (chép khuôn adamw.c): stride 0 ở chiều > 1, hoặc tự chồng. */
static mll_status au_check_dst_layout(const mll_tensor *t) {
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

/* ---- Duyệt phẳng khi grad liền theo thứ tự hàng ---- */

/* 1 khi mọi chiều kích thước > 1 có stride bằng tích kích thước các chiều sau nó (bỏ
 * qua chiều kích thước 1): khi đó phần tử logic là đúng numel phần tử liên tiếp từ
 * data, cùng tập với odometer. Gọi sau bước 6 và 8 (numel > 0, khoảng byte không
 * tràn); vẫn kiểm tràn của tích và trả 0 (về vòng scalar) thay vì quấn vòng. */
static int au_flat_numel(const mll_tensor *t, int64_t *numel) {
    int64_t expect = 1;
    int32_t d;
    for (d = t->ndim - 1; d >= 0; --d) {
        if (t->shape[d] == 1) {
            continue;
        }
        if (t->shape[d] < 1 || t->stride[d] != expect) {
            return 0;
        }
        if (t->shape[d] > INT64_MAX / expect) {
            return 0;
        }
        expect *= t->shape[d];
    }
    *numel = expect;
    return 1;
}

/* Trả 1 khi gặp inf/NaN trong n phần tử f32 liên tiếp; nhân tại chỗ mọi phần tử. */
static int au_apply_f32(float *p, int64_t n, float inv) {
    const __m256i expmask = _mm256_set1_epi32(0x7F800000);
    const __m256 vinv = _mm256_set1_ps(inv);
    __m256i acc = _mm256_setzero_si256();
    int64_t i = 0;
    int bad = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = _mm256_loadu_ps(p + i);
        __m256i e = _mm256_and_si256(_mm256_castps_si256(x), expmask);
        acc = _mm256_or_si256(acc, _mm256_cmpeq_epi32(e, expmask));
        _mm256_storeu_ps(p + i, _mm256_mul_ps(x, vinv));
    }
    for (; i < n; ++i) {
        float x = p[i];
        bad |= au_f32_nonfinite(x);
        p[i] = x * inv;
    }
    if (_mm256_movemask_epi8(acc) != 0) {
        bad = 1;
    }
    return bad;
}

/* Như au_apply_f32 cho f64, khối 4 phần tử. */
static int au_apply_f64(double *p, int64_t n, double inv) {
    const __m256i expmask = _mm256_set1_epi64x(INT64_C(0x7FF0000000000000));
    const __m256d vinv = _mm256_set1_pd(inv);
    __m256i acc = _mm256_setzero_si256();
    int64_t i = 0;
    int bad = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d x = _mm256_loadu_pd(p + i);
        __m256i e = _mm256_and_si256(_mm256_castpd_si256(x), expmask);
        acc = _mm256_or_si256(acc, _mm256_cmpeq_epi64(e, expmask));
        _mm256_storeu_pd(p + i, _mm256_mul_pd(x, vinv));
    }
    for (; i < n; ++i) {
        double x = p[i];
        bad |= au_f64_nonfinite(x);
        p[i] = x * inv;
    }
    if (_mm256_movemask_epi8(acc) != 0) {
        bad = 1;
    }
    return bad;
}

/* 8 phần tử bf16/f16 nâng lên f32 chính xác. bf16: dịch trái 16 bit (NaN báo hiệu chưa
 * ép quiet; phép nhân sau đó ép quiet như ref). f16: vcvtph2ps. */
static __m256 au_widen8(const uint16_t *p, int is_bf16) {
    __m128i h = _mm_loadu_si128((const __m128i *)p);
    if (is_bf16) {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
    }
    return _mm256_cvtph_ps(h);
}

/* 8 phần tử f32 về bf16/f16, RNE đúng một lần. bf16: như mll_f32_to_bf16, cả nhánh NaN
 * ((b >> 16) | 0x40, chọn bằng blend nên không có carry từ nhánh làm tròn). Mọi làn
 * sau dịch phải 16 bit nằm trong [0, 0xFFFF] nên packus không bão hoà. f16: vcvtps2ph
 * với RNE từ imm8, không theo MXCSR. */
static void au_narrow8(uint16_t *p, __m256 v, int is_bf16) {
    if (is_bf16) {
        __m256i bits = _mm256_castps_si256(v);
        __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
        __m256i rne = _mm256_srli_epi32(
            _mm256_add_epi32(bits, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), lsb)), 16);
        __m256i quiet = _mm256_or_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(0x40));
        __m256i nan_lane = _mm256_cmpgt_epi32(
            _mm256_and_si256(bits, _mm256_set1_epi32(0x7FFFFFFF)), _mm256_set1_epi32(0x7F800000));
        __m256i h = _mm256_blendv_epi8(rne, quiet, nan_lane);
        _mm_storeu_si128((__m128i *)p, _mm_packus_epi32(_mm256_castsi256_si128(h),
                                                        _mm256_extracti128_si256(h, 1)));
    } else {
        _mm_storeu_si128((__m128i *)p, _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT));
    }
}

/* Như au_apply_f32 cho bf16/f16: kiểm hữu hạn trên giá trị đã nâng f32, trước khi nhân. */
static int au_apply_half(uint16_t *p, int64_t n, int is_bf16, float inv) {
    const __m256i expmask = _mm256_set1_epi32(0x7F800000);
    const __m256 vinv = _mm256_set1_ps(inv);
    const int32_t dtype = is_bf16 ? MLL_BF16 : MLL_F16;
    __m256i acc = _mm256_setzero_si256();
    int64_t i = 0;
    int bad = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 x = au_widen8(p + i, is_bf16);
        __m256i e = _mm256_and_si256(_mm256_castps_si256(x), expmask);
        acc = _mm256_or_si256(acc, _mm256_cmpeq_epi32(e, expmask));
        au_narrow8(p + i, _mm256_mul_ps(x, vinv), is_bf16);
    }
    for (; i < n; ++i) {
        float x = au_load_f32kind(dtype, p, i);
        bad |= au_f32_nonfinite(x);
        au_store_f32kind(dtype, p, i, x * inv);
    }
    if (_mm256_movemask_epi8(acc) != 0) {
        bad = 1;
    }
    return bad;
}

/* ---- Thân ---- */

static mll_status au_exec(const mll_tensor *grad, const mll_tensor *found_inf, double inv_scale) {
    mll_status st;
    uintptr_t glo = 0u, ghi = 0u, flo = 0u, fhi = 0u;
    mll_tensor cg;
    void *found_data;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int64_t total = 0;
    int32_t d;
    int bad = 0;

    /* 1 */
    st = mll_tensor_check(grad);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(found_inf);
    if (st != MLL_OK) return st;
    /* 2 */
    if (found_inf->dtype != MLL_F32) return MLL_E_DTYPE;
    /* 3 */
    if (!au_supported(grad->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    if (au_inv_bad(inv_scale)) return MLL_E_ARG;
    /* 5 */
    if (found_inf->ndim != 0) return MLL_E_SHAPE;
    /* 6 */
    if (mll_tensor_is_empty(grad)) return MLL_OK;
    /* 7 */
    if (grad->data == NULL || found_inf->data == NULL) return MLL_E_ARG;
    /* 8 */
    st = mll_tensor_byte_range(grad, &glo, &ghi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(found_inf, &flo, &fhi);
    if (st != MLL_OK) return st;
    /* 9 */
    if (mll_ranges_overlap(glo, ghi, flo, fhi)) return MLL_E_ALIAS;
    /* 10 */
    st = au_check_dst_layout(grad);
    if (st != MLL_OK) return st;
    if (au_misaligned(grad) || au_misaligned(found_inf)) return MLL_E_LAYOUT;
    /* 11: chụp descriptor trước byte ghi đầu tiên. */
    cg = *grad;
    found_data = found_inf->data;

    /* 12: |inv_scale| <= FLT_MAX đã kiểm ở bước 4 nên đổi sang float nằm trong miền. */
    if (au_flat_numel(&cg, &total)) {
        if (cg.dtype == MLL_F64) {
            bad = au_apply_f64((double *)cg.data, total, (double)(float)inv_scale);
        } else if (cg.dtype == MLL_F32) {
            bad = au_apply_f32((float *)cg.data, total, (float)inv_scale);
        } else {
            bad = au_apply_half((uint16_t *)cg.data, total, cg.dtype == MLL_BF16,
                                (float)inv_scale);
        }
        if (bad) {
            *(float *)found_data = 1.0f;
        }
        return MLL_OK;
    }

    for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
    off = 0;
    if (cg.dtype == MLL_F64) {
        double inv64 = (double)(float)inv_scale;
        for (;;) {
            double x = ((const double *)cg.data)[off];
            bad |= au_f64_nonfinite(x);
            ((double *)cg.data)[off] = x * inv64;

            d = cg.ndim - 1;
            while (d >= 0) {
                if (idx[d] + 1 < cg.shape[d]) {
                    idx[d] += 1;
                    off += cg.stride[d];
                    break;
                }
                off -= cg.stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
    } else {
        float inv32 = (float)inv_scale;
        for (;;) {
            float x = au_load_f32kind(cg.dtype, cg.data, off);
            bad |= au_f32_nonfinite(x);
            au_store_f32kind(cg.dtype, cg.data, off, x * inv32);

            d = cg.ndim - 1;
            while (d >= 0) {
                if (idx[d] + 1 < cg.shape[d]) {
                    idx[d] += 1;
                    off += cg.stride[d];
                    break;
                }
                off -= cg.stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
    }
    if (bad) {
        *(float *)found_data = 1.0f;
    }
    return MLL_OK;
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_amp_unscale_check_avx2_workspace(const mll_tensor *grad,
                                                    const mll_tensor *found_inf,
                                                    double inv_scale) {
    (void)grad;
    (void)found_inf;
    (void)inv_scale;
    return 0;
}

MLL_API mll_status mll_amp_unscale_check_avx2(const mll_tensor *grad,
                                              const mll_tensor *found_inf, double inv_scale,
                                              void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return au_exec(grad, found_inf, inv_scale);
}

/*
 * fast/relu_bwd.c: mll_relu_backward_avx2, đường nhanh của mll_relu_backward
 * (backward/silu_bwd.h). Cùng chữ ký, workspace 0.
 *
 * Thân vector chỉ nhận f32 liền khối theo hàng ở cả ba tensor. Mỗi phần tử là một phép
 * chọn (x <= 0 thì +0, không thì chép grad_out), không có phép tính nào làm tròn, nên trùng
 * từng bit với ref kể cả khi grad_out là NaN: payload được chép nguyên.
 *
 * Không qua cổng (mọi lỗi, f64/bf16/f16, rỗng, layout khác) thì gọi ref với đúng ba bản
 * chụp: mã lỗi, thứ tự kiểm và mọi byte ghi là của ref.
 *
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được; một luồng;
 * không BLAS, không libm.
 */
#include "backward/silu_bwd.h"
#include "fast/bwd_gate.h"

#include <float.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/relu_bwd.c needs AVX2+FMA"
#endif
#if defined(__FAST_MATH__)
#error "fast/relu_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/relu_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/relu_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/relu_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif

/* numel khi cả ba bản chụp thuộc phạm vi thân vector (kéo theo ref trả MLL_OK), 0 khi phải
 * giao cho ref. t: grad_x, grad_out, x. */
static int64_t frb_gate(const mll_tensor *const t[3]) {
    uintptr_t lo[3], hi[3];
    int64_t n;

    if (!fbw_all_f32(t, 3) || !fbw_same_shape(t[0], t[1]) || !fbw_same_shape(t[0], t[2])) return 0;
    n = fbw_flat_numel(t[0]);
    if (n < 1 || fbw_flat_numel(t[1]) != n || fbw_flat_numel(t[2]) != n) return 0;
    return fbw_ranges(t, 3, 1, lo, hi) ? n : 0;
}

static void frb_run(float *restrict od, const float *restrict gd, const float *restrict xd,
                    int64_t n) {
    const __m256 zero = _mm256_setzero_ps();
    int64_t i = 0;

    for (; i + 8 <= n; i += 8) {
        const __m256 off = _mm256_cmp_ps(_mm256_loadu_ps(xd + i), zero, _CMP_LE_OQ);
        _mm256_storeu_ps(od + i, _mm256_andnot_ps(off, _mm256_loadu_ps(gd + i)));
    }
    for (; i < n; ++i) od[i] = (xd[i] <= 0.0f) ? 0.0f : gd[i];
}

MLL_API size_t mll_relu_backward_avx2_workspace(const mll_tensor *grad_x,
                                                const mll_tensor *grad_out, const mll_tensor *x) {
    return mll_relu_backward_workspace(grad_x, grad_out, x);
}

MLL_API mll_status mll_relu_backward_avx2(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                          const mll_tensor *x, void *ws, size_t ws_bytes) {
    const mll_tensor *const in[3] = {grad_x, grad_out, x};
    const mll_tensor *t[3];
    mll_tensor snaps[3];
    int64_t n;

    fbw_snap(in, snaps, t, 3);
    n = frb_gate(t);
    if (n > 0) {
        frb_run((float *)t[0]->data, (const float *)t[1]->data, (const float *)t[2]->data, n);
        return MLL_OK;
    }
    return mll_relu_backward(t[0], t[1], t[2], ws, ws_bytes);
}

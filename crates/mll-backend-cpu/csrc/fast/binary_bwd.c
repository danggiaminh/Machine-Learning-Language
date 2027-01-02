/*
 * fast/binary_bwd.c: mll_add_backward_avx2, mll_sub_backward_avx2, mll_mul_backward_avx2,
 * đường nhanh của ba kernel cùng tên bỏ "_avx2" (backward/binary_bwd.h). Cùng chữ ký, cùng
 * workspace với ref.
 *
 * Thân vector nhận f32, cả năm tensor liền khối theo hàng, trong hai dạng:
 * - a, b cùng shape với y = grad_out: ghi thẳng 0.0f + đóng góp;
 * - một bên đủ như y, bên kia chỉ broadcast ở các chiều đầu (vd bias [D] hay [1, D] với
 *   y = [R, D]): bên đủ ghi 0.0f + (0.0f + đóng góp), bên rút gọn cộng dồn bằng double trong
 *   ws từ 0.0 theo hàng tăng dần rồi làm tròn về f32 một lần, đúng thứ tự và kiểu tích lũy của
 *   đường tổng quát ở ref.
 * Giữ đủ các phép 0.0f + của ref: chúng đổi -0 thành +0. Khi bật FTZ mà không bật DAZ, một
 * lần cộng có thể tự ra -0 (số dưới chuẩn âm bị xoá), nên lần cộng thứ hai cũng đổi bit.
 *
 * Không qua cổng (mọi lỗi, dtype, broadcast hay layout khác) hoặc có đầu ra NaN (bit NaN tuỳ
 * thứ tự toán hạng) thì gọi ref với đúng năm bản chụp: mã lỗi, thứ tự kiểm và mọi byte ghi
 * là của ref.
 *
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được; một luồng;
 * không BLAS, không libm.
 */
#include "backward/binary_bwd.h"
#include "fast/bwd_gate.h"

#include <float.h>

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/binary_bwd.c needs AVX2+FMA"
#endif
#if defined(__FAST_MATH__)
#error "fast/binary_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/binary_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/binary_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/binary_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif

/* Dưới ngưỡng này phần cổng tốn hơn phần lợi: để ref tính. */
#define FBB_MIN_NUMEL 16

enum { FBB_ADD = 0, FBB_SUB = 1, FBB_MUL = 2 };

/* Thứ tự tensor trong mọi mảng t của file này. */
enum { FBB_GA = 0, FBB_GB = 1, FBB_GO = 2, FBB_A = 3, FBB_B = 4 };

typedef size_t (*fbb_ws_fn)(const mll_tensor *, const mll_tensor *, const mll_tensor *,
                            const mll_tensor *, const mll_tensor *);
typedef mll_status (*fbb_ref_fn)(const mll_tensor *, const mll_tensor *, const mll_tensor *,
                                 const mll_tensor *, const mll_tensor *, void *, size_t);

/* Kết quả của cổng: y có rows hàng, mỗi hàng cols phần tử. small = 0: a, b cùng shape
 * (rows == 1); 1: a rút gọn thành [cols]; 2: b rút gọn. */
typedef struct fbb_plan {
    int64_t rows;
    int64_t cols;
    int small;
} fbb_plan;

static int64_t fbb_dim(const mll_tensor *t, int32_t nd, int32_t d) {
    int32_t k = d - (nd - t->ndim);
    return (k < 0) ? 1 : t->shape[k];
}

/* Số phần tử của t nếu t khớp y ở mọi chiều cuối và bằng 1 ở các chiều đầu còn lại, 0 nếu
 * không phải dạng đó. */
static int64_t fbb_tail(const mll_tensor *t, const mll_tensor *y) {
    int32_t d = y->ndim - 1;
    int64_t n = 1;
    if (t->ndim > y->ndim) return 0;
    for (; d >= 0 && fbb_dim(t, y->ndim, d) == y->shape[d]; --d) n *= y->shape[d];
    for (; d >= 0; --d) {
        if (fbb_dim(t, y->ndim, d) != 1) return 0;
    }
    return n;
}

/* 1 khi năm bản chụp và ws thuộc phạm vi thân vector (kéo theo ref trả MLL_OK). */
static int fbb_gate(const mll_tensor *const t[5], fbb_ws_fn need, const void *ws, size_t ws_bytes,
                    fbb_plan *p) {
    uintptr_t lo[5], hi[5];
    int64_t na, nb, ny;
    const mll_tensor *y = t[FBB_GO];
    int32_t nd;

    if (!fbw_all_f32(t, 5) || !fbw_same_shape(t[FBB_GA], t[FBB_A]) ||
        !fbw_same_shape(t[FBB_GB], t[FBB_B])) {
        return 0;
    }
    nd = (t[FBB_A]->ndim > t[FBB_B]->ndim) ? t[FBB_A]->ndim : t[FBB_B]->ndim;
    ny = fbw_flat_numel(y);
    na = fbw_flat_numel(t[FBB_A]);
    nb = fbw_flat_numel(t[FBB_B]);
    if (y->ndim != nd || ny < 1 || na < 1 || nb < 1 || fbw_flat_numel(t[FBB_GA]) != na ||
        fbw_flat_numel(t[FBB_GB]) != nb || fbb_tail(t[FBB_A], y) != na ||
        fbb_tail(t[FBB_B], y) != nb) {
        return 0;
    }
    /* Ít nhất một bên phải đủ như y. Khi đó y đúng là shape broadcast của a và b. Hai bên đủ
     * mà khác số chiều thì ref đi đường tổng quát: giao cho ref. */
    if (na == ny && nb == ny) {
        if (!fbw_same_shape(t[FBB_A], t[FBB_B])) return 0;
        p->small = 0;
        p->cols = ny;
    } else if (nb == ny) {
        p->small = 1;
        p->cols = na;
    } else if (na == ny) {
        p->small = 2;
        p->cols = nb;
    } else {
        return 0;
    }
    /* Hàng ngắn hơn một vector thì thân vector không có gì để làm. */
    if (p->small != 0 && p->cols < 8) return 0;
    p->rows = ny / p->cols;
    return fbw_ranges(t, 5, 2, lo, hi) &&
           fbw_ws_ok(ws, ws_bytes, need(t[0], t[1], t[2], t[3], t[4]), lo, hi, 5);
}

/* 0.0f + đóng góp của bên side (0: a, 1: b); other là giá trị của toán hạng bên kia. */
static inline __attribute__((always_inline)) __m256 fbb_term8(int op, int side, __m256 g,
                                                              __m256 other) {
    const __m256 zero = _mm256_setzero_ps();
    if (op == FBB_MUL) return _mm256_add_ps(zero, _mm256_mul_ps(g, other));
    if (op == FBB_SUB && side == 1) g = _mm256_xor_ps(g, _mm256_set1_ps(-0.0f));
    return _mm256_add_ps(zero, g);
}

static inline __attribute__((always_inline)) float fbb_term1(int op, int side, float g,
                                                             float other) {
    if (op == FBB_MUL) return 0.0f + g * other;
    if (op == FBB_SUB && side == 1) return 0.0f + -g;
    return 0.0f + g;
}

/* 0.0f + v với v đã là 0.0f + đóng góp, viết thành phép chọn: ngoài số 0 thì phép cộng này không
 * đổi gì, mà 0.0f + (0.0f + g) thì trình dịch được phép gộp còn một lần cộng. */
static inline __attribute__((always_inline)) __m256 fbb_again8(__m256 v) {
    return _mm256_andnot_ps(_mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_EQ_OQ), v);
}

static inline __attribute__((always_inline)) float fbb_again1(float v) {
    return (v == 0.0f) ? 0.0f : v;
}

/* a, b cùng shape. Trả 1 nếu không có đầu ra NaN. restrict đúng vì cổng đã chặn đầu ra giao
 * nhau hoặc giao đầu vào. */
static inline __attribute__((always_inline)) int fbb_flat(int op, float *restrict ga,
                                                          float *restrict gb,
                                                          const float *restrict go,
                                                          const float *restrict a,
                                                          const float *restrict b, int64_t n) {
    __m256 nan = _mm256_setzero_ps();
    int bad = 0;
    int64_t i = 0;

    for (; i + 8 <= n; i += 8) {
        const __m256 g = _mm256_loadu_ps(go + i);
        const __m256 da = fbb_term8(op, 0, g, _mm256_loadu_ps(b + i));
        const __m256 db = fbb_term8(op, 1, g, _mm256_loadu_ps(a + i));
        _mm256_storeu_ps(ga + i, da);
        _mm256_storeu_ps(gb + i, db);
        nan = _mm256_or_ps(nan, _mm256_cmp_ps(da, db, _CMP_UNORD_Q));
    }
    for (; i < n; ++i) {
        float da = fbb_term1(op, 0, go[i], b[i]);
        float db = fbb_term1(op, 1, go[i], a[i]);
        ga[i] = da;
        gb[i] = db;
        bad |= (int)(da != da) | (int)(db != db);
    }
    return bad == 0 && _mm256_movemask_ps(nan) == 0;
}

/* Một bên rút gọn. side: bên rút gọn (0: a, 1: b). gf, f: grad và giá trị của bên đủ; gs, s:
 * của bên rút gọn; acc: cols ô double trong ws. Trả 1 nếu không có đầu ra NaN. */
static inline __attribute__((always_inline)) int fbb_rows(
    int op, int side, float *restrict gf, float *restrict gs, const float *restrict go,
    const float *restrict f, const float *restrict s, double *restrict acc, int64_t rows,
    int64_t cols) {
    __m256 nan = _mm256_setzero_ps();
    int bad = 0;
    int64_t r, j;

    for (j = 0; j < cols; ++j) acc[j] = 0.0;
    for (r = 0; r < rows; ++r) {
        for (j = 0; j + 8 <= cols; j += 8) {
            const __m256 g = _mm256_loadu_ps(go + j);
            const __m256 df = fbb_again8(fbb_term8(op, 1 - side, g, _mm256_loadu_ps(s + j)));
            const __m256 ds = fbb_term8(op, side, g, _mm256_loadu_ps(f + j));
            const __m256d d0 = _mm256_cvtps_pd(_mm256_castps256_ps128(ds));
            const __m256d d1 = _mm256_cvtps_pd(_mm256_extractf128_ps(ds, 1));
            _mm256_storeu_ps(gf + j, df);
            nan = _mm256_or_ps(nan, _mm256_cmp_ps(df, df, _CMP_UNORD_Q));
            _mm256_storeu_pd(acc + j, _mm256_add_pd(_mm256_loadu_pd(acc + j), d0));
            _mm256_storeu_pd(acc + j + 4, _mm256_add_pd(_mm256_loadu_pd(acc + j + 4), d1));
        }
        for (; j < cols; ++j) {
            float df = fbb_again1(fbb_term1(op, 1 - side, go[j], s[j]));
            gf[j] = df;
            bad |= (int)(df != df);
            acc[j] = acc[j] + (double)fbb_term1(op, side, go[j], f[j]);
        }
        gf += cols;
        go += cols;
        f += cols;
    }
    for (j = 0; j < cols; ++j) {
        float v = (float)acc[j];
        gs[j] = v;
        bad |= (int)(v != v);
    }
    return bad == 0 && _mm256_movemask_ps(nan) == 0;
}

static inline __attribute__((always_inline)) int fbb_run(int op, const mll_tensor *const t[5],
                                                         const fbb_plan *p, void *ws) {
    float *ga = (float *)t[FBB_GA]->data;
    float *gb = (float *)t[FBB_GB]->data;
    const float *go = (const float *)t[FBB_GO]->data;
    const float *a = (const float *)t[FBB_A]->data;
    const float *b = (const float *)t[FBB_B]->data;

    if (p->small == 0) return fbb_flat(op, ga, gb, go, a, b, p->cols);
    if (p->small == 1) return fbb_rows(op, 0, gb, ga, go, b, a, (double *)ws, p->rows, p->cols);
    return fbb_rows(op, 1, ga, gb, go, a, b, (double *)ws, p->rows, p->cols);
}

/* Gọi với op hằng để vòng lặp không rẽ nhánh. */
static inline __attribute__((always_inline)) mll_status fbb_exec(int op, fbb_ws_fn need,
                                                                 fbb_ref_fn ref,
                                                                 const mll_tensor *const in[5],
                                                                 void *ws, size_t ws_bytes) {
    const mll_tensor *t[5];
    mll_tensor snaps[5];
    fbb_plan p;

    if (fbw_too_small(in[FBB_GO], FBB_MIN_NUMEL)) {
        return ref(in[0], in[1], in[2], in[3], in[4], ws, ws_bytes);
    }
    fbw_snap(in, snaps, t, 5);
    if (fbb_gate(t, need, ws, ws_bytes, &p) && fbb_run(op, t, &p, ws)) return MLL_OK;
    return ref(t[0], t[1], t[2], t[3], t[4], ws, ws_bytes);
}

MLL_API size_t mll_add_backward_avx2_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                               const mll_tensor *grad_out, const mll_tensor *a,
                                               const mll_tensor *b) {
    return mll_add_backward_workspace(grad_a, grad_b, grad_out, a, b);
}

MLL_API mll_status mll_add_backward_avx2(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                         const mll_tensor *grad_out, const mll_tensor *a,
                                         const mll_tensor *b, void *ws, size_t ws_bytes) {
    const mll_tensor *const in[5] = {grad_a, grad_b, grad_out, a, b};
    return fbb_exec(FBB_ADD, mll_add_backward_workspace, mll_add_backward, in, ws, ws_bytes);
}

MLL_API size_t mll_sub_backward_avx2_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                               const mll_tensor *grad_out, const mll_tensor *a,
                                               const mll_tensor *b) {
    return mll_sub_backward_workspace(grad_a, grad_b, grad_out, a, b);
}

MLL_API mll_status mll_sub_backward_avx2(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                         const mll_tensor *grad_out, const mll_tensor *a,
                                         const mll_tensor *b, void *ws, size_t ws_bytes) {
    const mll_tensor *const in[5] = {grad_a, grad_b, grad_out, a, b};
    return fbb_exec(FBB_SUB, mll_sub_backward_workspace, mll_sub_backward, in, ws, ws_bytes);
}

MLL_API size_t mll_mul_backward_avx2_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                               const mll_tensor *grad_out, const mll_tensor *a,
                                               const mll_tensor *b) {
    return mll_mul_backward_workspace(grad_a, grad_b, grad_out, a, b);
}

MLL_API mll_status mll_mul_backward_avx2(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                         const mll_tensor *grad_out, const mll_tensor *a,
                                         const mll_tensor *b, void *ws, size_t ws_bytes) {
    const mll_tensor *const in[5] = {grad_a, grad_b, grad_out, a, b};
    return fbb_exec(FBB_MUL, mll_mul_backward_workspace, mll_mul_backward, in, ws, ws_bytes);
}

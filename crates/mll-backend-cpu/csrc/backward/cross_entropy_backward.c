/*
 * cross_entropy_backward.c: mll_cross_entropy_backward. Phạm vi, công thức,
 * thứ tự kiểm và mã lỗi: cross_entropy_backward.h. Khuôn hàng/layout/planner
 * chép từ ref/cross_entropy.c và ref/softmax.c.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 * Mỗi hàng tính exp một lần: e_j lưu vào ô đầu ra cùng vị trí (f64/f32; an toàn
 * nhờ bước 7-8 của ceb_exec) hay tile tĩnh cỡ cố định (bf16/f16 khi C vừa tile;
 * quá tile thì vòng hai tính lại expf) rồi dùng lại cho tổng s và p_j = e_j/s.
 * Chỉ gọi libm: exp/expf.
 */
#include "common/mll_expf.h"
#include "cross_entropy_backward.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "cross_entropy_backward.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "cross_entropy_backward.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "cross_entropy_backward.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "cross_entropy_backward.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "cross_entropy_backward.c needs IEEE 754 binary32 float and binary64 double"
#endif

static float ceb_ld(int32_t dtype, const void *p, int64_t i) {
    if (dtype == MLL_F32) return ((const float *)p)[i];
    if (dtype == MLL_BF16) return mll_bf16_to_f32(((const uint16_t *)p)[i]);
    return mll_f16_to_f32(((const uint16_t *)p)[i]);
}

static void ceb_st(int32_t dtype, void *p, int64_t i, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[i] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[i] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[i] = mll_f32_to_f16(v);
    }
}

static int64_t ceb_load_i64(const void *p, int64_t off) {
    uint64_t u = ((const uint64_t *)p)[off];
    if (u <= (uint64_t)INT64_MAX) {
        return (int64_t)u;
    }
    return -1 - (int64_t)(UINT64_MAX - u);
}

static int ceb_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

static int64_t ceb_checked_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t i;
    if (mll_tensor_is_empty(t)) return 0;
    for (i = 0; i < t->ndim; ++i) {
        if (n > INT64_MAX / t->shape[i]) return -1;
        n *= t->shape[i];
    }
    return n;
}

static int ceb_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static mll_status ceb_check_dst_layout(const mll_tensor *t) {
    int64_t st_[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) return MLL_E_INVARIANT;
    for (i = 0; i < MLL_MAX_DIMS; ++i) {
        st_[i] = 0;
        sh[i] = 0;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] > 1) {
            if (t->stride[i] == 0) return MLL_E_LAYOUT;
            st_[n] = t->stride[i];
            sh[n] = t->shape[i];
            ++n;
        }
    }
    for (i = 1; i < n; ++i) {
        int64_t ks = st_[i];
        int64_t kn = sh[i];
        int32_t j = i - 1;
        while (j >= 0 && st_[j] > ks) {
            st_[j + 1] = st_[j];
            sh[j + 1] = sh[j];
            --j;
        }
        st_[j + 1] = ks;
        sh[j + 1] = kn;
    }
    for (i = 0; i < n; ++i) {
        if (st_[i] <= reach) return MLL_E_LAYOUT;
        if (st_[i] > (INT64_MAX - reach) / (sh[i] - 1)) return MLL_E_INVARIANT;
        reach += st_[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Cỡ tile tĩnh chứa e_j trên ngăn xếp cho đường bf16/f16 của ceb_row_f32. */
#define CEB_E_TILE 1024

static void ceb_row_f64(const mll_tensor *gx_t, const mll_tensor *x_t, int64_t off_o,
                        int64_t off_x, int64_t classes, int64_t y, double go_scalar,
                        double inv_n) {
    int64_t sx = x_t->stride[x_t->ndim - 1];
    int64_t so = gx_t->stride[gx_t->ndim - 1];
    const double *x = (const double *)x_t->data;
    double m = x[off_x];
    double s = 0.0;
    int64_t j;

    for (j = 1; j < classes; ++j) {
        double v = x[off_x + j * sx];
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) m = v;
    }
    /* exp một lần mỗi phần tử: e_j nằm tạm ngay ô đầu ra sẽ ghi dx_j. An toàn
       nhờ tiền điều kiện của ceb_exec: bước 7 (grad_logits không giao byte với
       logits/target/grad_out) và bước 8 (layout ghi không chồng, stride chiều
       cuối > 0 khi classes > 1) nên e_j không phá đầu vào, các ô phân biệt và
       vòng hai đọc ô nào ghi đè ô đó. */
    for (j = 0; j < classes; ++j) {
        double e = exp(x[off_x + j * sx] - m);
        ((double *)gx_t->data)[off_o + j * so] = e;
        s = s + e;
    }
    for (j = 0; j < classes; ++j) {
        double e = ((double *)gx_t->data)[off_o + j * so];
        double p = e / s;
        double diff = p - (j == y ? 1.0 : 0.0);
        double scaled = go_scalar * diff;
        double dx = scaled * inv_n;
        ((double *)gx_t->data)[off_o + j * so] = dx;
    }
}

static void ceb_row_f32_impl(const mll_tensor *gx_t, const mll_tensor *x_t, int64_t off_o,
                             int64_t off_x, int64_t classes, int64_t y, float go_scalar,
                             float inv_n, float *e_tile) {
    int64_t sx = x_t->stride[x_t->ndim - 1];
    int64_t so = gx_t->stride[gx_t->ndim - 1];
    int32_t dtype = x_t->dtype;
    float m = ceb_ld(dtype, x_t->data, off_x);
    float s = 0.0f;
    int64_t j;
    float *e_scratch = NULL;
    int64_t e_off = 0;
    int64_t e_stride = 1;

    /* Nơi giữ e_j để exp chỉ tính một lần: f32 dùng ô đầu ra cùng vị trí (tiền
       điều kiện bước 7-8 trong ceb_exec như ở ceb_row_f64); bf16/f16 không dùng
       ô đầu ra 2 byte vì e_j chưa chuẩn hóa bị làm tròn sớm khi lưu, mà dùng
       tile tĩnh float do lớp vỏ cấp (chỉ khi classes vừa CEB_E_TILE); quá cỡ đó
       e_scratch giữ NULL và vòng hai tính lại expf như đường cũ (không VLA,
       workspace vẫn 0). */
    if (dtype == MLL_F32) {
        e_scratch = (float *)gx_t->data;
        e_off = off_o;
        e_stride = so;
    } else if (e_tile != NULL) {
        e_scratch = e_tile;
    }

    for (j = 1; j < classes; ++j) {
        float v = ceb_ld(dtype, x_t->data, off_x + j * sx);
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) m = v;
    }
    for (j = 0; j < classes; ++j) {
        float e = expf(ceb_ld(dtype, x_t->data, off_x + j * sx) - m);
        if (e_scratch != NULL) {
            e_scratch[e_off + j * e_stride] = e;
        }
        s = s + e;
    }
    for (j = 0; j < classes; ++j) {
        float e = (e_scratch != NULL) ? e_scratch[e_off + j * e_stride]
                                      : expf(ceb_ld(dtype, x_t->data, off_x + j * sx) - m);
        float p = e / s;
        float diff = p - (j == y ? 1.0f : 0.0f);
        float scaled = go_scalar * diff;
        float dx = scaled * inv_n;
        ceb_st(dtype, gx_t->data, off_o + j * so, dx);
    }
}

static void ceb_row_f32(const mll_tensor *gx_t, const mll_tensor *x_t, int64_t off_o,
                        int64_t off_x, int64_t classes, int64_t y, float go_scalar, float inv_n) {
    /* Lớp vỏ chỉ cấp tile tĩnh cho đường bf16/f16 vừa cỡ (tránh tốn ngăn xếp ở
       đường f32); các trường hợp còn lại truyền NULL. */
    if (x_t->dtype != MLL_F32 && classes <= CEB_E_TILE) {
        float e_tile[CEB_E_TILE];
        ceb_row_f32_impl(gx_t, x_t, off_o, off_x, classes, y, go_scalar, inv_n, e_tile);
    } else {
        ceb_row_f32_impl(gx_t, x_t, off_o, off_x, classes, y, go_scalar, inv_n, NULL);
    }
}

/* ---- Đường nhanh f32 ----
 * Dùng khi logits, grad_logits, target liền khối theo hàng (hàng r bắt đầu ở
 * r * C). Cùng phép như đường f32 của ceb_row_f32_impl (e_j giữ ở ô đầu ra, s
 * cộng theo j tăng dần, rồi p, diff, scaled, dx), chỉ đọc ghi thẳng float; one-hot
 * tách thành ba đoạn j < y, j == y, j > y nên vòng trong không so chỉ số. Không
 * -ffast-math, không FMA nên chỉ mẫu bit của NaN có thể khác giữa hai bản biên
 * dịch; hàng nào ra NaN thì ceb_row_f32 tính lại và ghi đè hàng đó. */

/* numel(t) nếu t liền khối theo hàng, -1 nếu không (kể cả khi có chiều 0). Chiều
 * kích thước 1 không xét stride vì chỉ số của nó luôn 0. */
static int64_t ceb_flat_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t d;
    for (d = t->ndim - 1; d >= 0; --d) {
        int64_t len = t->shape[d];
        if (len == 1) continue;
        if (len < 1 || t->stride[d] != n || n > INT64_MAX / len) return -1;
        n *= len;
    }
    return n;
}

/* Vòng dx của đoạn [lo, hi) cùng giá trị one-hot; trả khác 0 nếu có NaN. Khối 8
 * có số vòng hằng để -O2 được vector hóa. */
static int32_t ceb_flat_dx(float *restrict o, int64_t lo, int64_t hi, float s, float onehot,
                           float go_scalar, float inv_n) {
    int64_t j;
    int32_t l;
    int32_t bad = 0;

    for (j = lo; hi - j >= 8; j += 8) {
        for (l = 0; l < 8; ++l) {
            float p = o[j + l] / s;
            float diff = p - onehot;
            float scaled = go_scalar * diff;
            float dx = scaled * inv_n;
            o[j + l] = dx;
            bad |= (int32_t)(dx != dx);
        }
    }
    for (; j < hi; ++j) {
        float p = o[j] / s;
        float diff = p - onehot;
        float scaled = go_scalar * diff;
        float dx = scaled * inv_n;
        o[j] = dx;
        bad |= (int32_t)(dx != dx);
    }
    return bad;
}

/* Một hàng C = classes >= 1. Trả 1 nếu không có NaN. restrict đúng vì bước 7 đã
 * chặn grad_logits giao input. */
static int ceb_flat_row_f32(float *restrict o, const float *restrict x, int64_t classes,
                            int64_t y, float go_scalar, float inv_n) {
    float m = x[0];
    float s = 0.0f;
    int64_t j;
    int64_t hot;
    int32_t bad;

    for (j = 1; j < classes; ++j) {
        float v = x[j];
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) m = v;
    }
    j = 0;
#if defined(__SSE2__)
    for (; j + 4 <= classes; j += 4) {
        /* exp theo lô; s vẫn cộng từng phần tử theo j tăng. */
        _mm_storeu_ps(o + j, mll_expf4(_mm_sub_ps(_mm_loadu_ps(x + j), _mm_set1_ps(m))));
        s = s + o[j];
        s = s + o[j + 1];
        s = s + o[j + 2];
        s = s + o[j + 3];
    }
#endif
    for (; j < classes; ++j) {
        float e = expf(x[j] - m);
        o[j] = e;
        s = s + e;
    }
    /* Bước 9 đã kiểm 0 <= y < classes; kẹp thêm để không bao giờ ghi ngoài hàng. */
    hot = (y >= 0 && y < classes) ? y : classes;
    bad = ceb_flat_dx(o, 0, hot, s, 0.0f, go_scalar, inv_n);
    if (hot < classes) {
        bad |= ceb_flat_dx(o, hot, hot + 1, s, 1.0f, go_scalar, inv_n);
        bad |= ceb_flat_dx(o, hot + 1, classes, s, 0.0f, go_scalar, inv_n);
    }
    return bad == 0;
}

/* Chỉ gọi khi mọi kiểm đã qua (kể cả quét nhãn), dtype f32 và rows > 0. Trả 1 khi
 * đã ghi đủ grad_logits; 0 khi không liền khối. */
static int ceb_try_flat_f32(const mll_tensor *grad_logits, const mll_tensor *logits,
                            const mll_tensor *target, int64_t rows, int64_t classes,
                            float go_scalar) {
    float *od = (float *)grad_logits->data;
    const float *xd = (const float *)logits->data;
    float inv_n = 1.0f / (float)rows;
    int64_t numel = ceb_flat_numel(logits);
    int64_t r;

    if (numel < 0 || ceb_flat_numel(grad_logits) != numel || ceb_flat_numel(target) != rows) {
        return 0;
    }
    for (r = 0; r < rows; ++r) {
        int64_t y = ceb_load_i64(target->data, r);
        int64_t off = r * classes;
        if (!ceb_flat_row_f32(od + off, xd + off, classes, y, go_scalar, inv_n)) {
            ceb_row_f32(grad_logits, logits, off, off, classes, y, go_scalar, inv_n);
        }
    }
    return 1;
}

static mll_status ceb_exec(const mll_tensor *grad_logits, const mll_tensor *grad_out,
                           const mll_tensor *logits, const mll_tensor *target) {
    mll_status st;
    mll_tensor gl_snap, go_snap, x_snap, t_snap;
    uintptr_t gl_lo = 0, gl_hi = 0, go_lo = 0, go_hi = 0, x_lo = 0, x_hi = 0, t_lo = 0, t_hi = 0;
    int64_t classes, rows;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off_t = 0;
    int32_t d;

    if (grad_logits != NULL) {
        gl_snap = *grad_logits;
        grad_logits = &gl_snap;
    }
    if (grad_out != NULL) {
        go_snap = *grad_out;
        grad_out = &go_snap;
    }
    if (logits != NULL) {
        x_snap = *logits;
        logits = &x_snap;
    }
    if (target != NULL) {
        t_snap = *target;
        target = &t_snap;
    }

    /* 1 */
    st = mll_tensor_check(grad_logits);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(logits);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(target);
    if (st != MLL_OK) return st;
    /* 2 */
    if (grad_out->dtype != grad_logits->dtype || logits->dtype != grad_logits->dtype) {
        return MLL_E_DTYPE;
    }
    if (target->dtype != MLL_I64) return MLL_E_DTYPE;
    /* 3 */
    if (!ceb_supported(logits->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    if (logits->ndim < 1 || grad_out->ndim != 0 || grad_logits->ndim != logits->ndim ||
        target->ndim != logits->ndim - 1) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < target->ndim; ++d) {
        if (target->shape[d] != logits->shape[d] || grad_logits->shape[d] != logits->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    if (grad_logits->shape[logits->ndim - 1] != logits->shape[logits->ndim - 1]) {
        return MLL_E_SHAPE;
    }
    classes = logits->shape[logits->ndim - 1];
    rows = ceb_checked_numel(target);
    if (rows < 0 || ceb_checked_numel(logits) < 0 || ceb_checked_numel(grad_logits) < 0) {
        return MLL_E_SHAPE;
    }
    /* 4b */
    if (classes == 0 && rows > 0) return MLL_E_INDEX;
    /* 5 */
    if (grad_out->data == NULL) return MLL_E_ARG;
    if (rows > 0 && (grad_logits->data == NULL || logits->data == NULL || target->data == NULL)) {
        return MLL_E_ARG;
    }
    /* 6 */
    st = mll_tensor_byte_range(grad_out, &go_lo, &go_hi);
    if (st != MLL_OK) return st;
    if (rows > 0) {
        st = mll_tensor_byte_range(grad_logits, &gl_lo, &gl_hi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(logits, &x_lo, &x_hi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(target, &t_lo, &t_hi);
        if (st != MLL_OK) return st;
    }
    /* 7 */
    if (rows > 0 &&
        (mll_ranges_overlap(gl_lo, gl_hi, go_lo, go_hi) ||
         mll_ranges_overlap(gl_lo, gl_hi, x_lo, x_hi) ||
         mll_ranges_overlap(gl_lo, gl_hi, t_lo, t_hi))) {
        return MLL_E_ALIAS;
    }
    /* 8 */
    if (rows > 0) {
        st = ceb_check_dst_layout(grad_logits);
        if (st != MLL_OK) return st;
        if (ceb_misaligned(grad_logits) || ceb_misaligned(logits) || ceb_misaligned(target)) {
            return MLL_E_LAYOUT;
        }
    }
    if (ceb_misaligned(grad_out)) return MLL_E_LAYOUT;

    /* 9: quét toàn bộ nhãn trước ghi. */
    if (rows > 0) {
        int64_t off_scan = 0;
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        for (;;) {
            int64_t y = ceb_load_i64(target->data, off_scan);
            if (y < 0 || y >= classes) return MLL_E_INDEX;
            d = target->ndim - 1;
            while (d >= 0) {
                if (idx[d] + 1 < target->shape[d]) {
                    idx[d] += 1;
                    off_scan += target->stride[d];
                    break;
                }
                off_scan -= target->stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
    }

    /* 10/11: ghi từng hàng (N=0 không có gì để ghi là đúng). Hàng f64/f32 giữ
       e_j ngay trong ô đầu ra làm scratch cho vòng hai (an toàn nhờ bước 7
       không alias đầu vào và bước 8 layout ghi không chồng, xem ceb_row_f64). */
    if (rows == 0) {
        return MLL_OK;
    }
    {
        int64_t off_o = 0;
        int64_t off_x = 0;
        int32_t row_nd = target->ndim;
        double go64 = 0.0;
        float go32 = 0.0f;

        if (logits->dtype == MLL_F64) {
            go64 = ((const double *)grad_out->data)[0];
        } else {
            go32 = ceb_ld(logits->dtype, grad_out->data, 0);
        }
        if (logits->dtype == MLL_F32 &&
            ceb_try_flat_f32(grad_logits, logits, target, rows, classes, go32)) {
            return MLL_OK;
        }
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        for (;;) {
            int64_t y = ceb_load_i64(target->data, off_t);
            if (logits->dtype == MLL_F64) {
                double inv_n = 1.0 / (double)rows;
                ceb_row_f64(grad_logits, logits, off_o, off_x, classes, y, go64, inv_n);
            } else {
                float inv_n = 1.0f / (float)rows;
                ceb_row_f32(grad_logits, logits, off_o, off_x, classes, y, go32, inv_n);
            }
            d = row_nd - 1;
            while (d >= 0) {
                if (idx[d] + 1 < target->shape[d]) {
                    idx[d] += 1;
                    off_o += grad_logits->stride[d];
                    off_x += logits->stride[d];
                    off_t += target->stride[d];
                    break;
                }
                off_o -= grad_logits->stride[d] * idx[d];
                off_x -= logits->stride[d] * idx[d];
                off_t -= target->stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
        return MLL_OK;
    }
}

MLL_API size_t mll_cross_entropy_backward_workspace(const mll_tensor *grad_logits,
                                                    const mll_tensor *grad_out,
                                                    const mll_tensor *logits,
                                                    const mll_tensor *target) {
    (void)grad_logits;
    (void)grad_out;
    (void)logits;
    (void)target;
    return 0;
}

MLL_API mll_status mll_cross_entropy_backward(const mll_tensor *grad_logits,
                                              const mll_tensor *grad_out,
                                              const mll_tensor *logits,
                                              const mll_tensor *target, void *ws,
                                              size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return ceb_exec(grad_logits, grad_out, logits, target);
}

/*
 * layernorm_bwd.c: mll_layernorm_backward. Phạm vi, công thức, thứ tự
 * kiểm và mã lỗi: layernorm_bwd.h. Khuôn hàng/layout/workspace chép từ
 * backward/rmsnorm_bwd.c và ref/norm.c (mu của layernorm). Giới hạn D lấy từ
 * macro của ref/norm.h (#12), không chép số. Tổng var/c1/c2 của hàng
 * f32-kind theo acc8, xem layernorm_bwd.h.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi
 * được . Chỉ gọi libm: sqrtf (f32, bf16, f16), sqrt (f64).
 */
#include "layernorm_bwd.h"
#include "ref/norm.h"

#include <float.h>
#include <math.h>

#if !defined(MLL_LN_MAX_D_F64) || !defined(MLL_LN_MAX_D_F32)
#error "layernorm_bwd.c needs MLL_LN_MAX_D_F64 and MLL_LN_MAX_D_F32 from ref/norm.h (#12)"
#endif

#if defined(__FAST_MATH__)
#error "layernorm_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "layernorm_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "layernorm_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "layernorm_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "layernorm_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* Kế hoạch duyệt theo hàng như rmsnorm_bwd (thêm stride bias isb; bias
 * không được đọc ở backward nhưng giữ để kiểm căn lề/alias nhất quán
 * và cho kế hoạch phòng thủ). */
typedef struct lb_iter {
    int32_t nd;
    int64_t shape[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t sx[MLL_MAX_DIMS];
    int64_t sg[MLL_MAX_DIMS];
    int64_t n;
    int64_t iso;
    int64_t isx;
    int64_t isg;
    int64_t isw;
    int64_t isb;
} lb_iter;

static float lb_ld(int32_t dtype, const void *p, int64_t i) {
    if (dtype == MLL_F32) return ((const float *)p)[i];
    if (dtype == MLL_BF16) return mll_bf16_to_f32(((const uint16_t *)p)[i]);
    return mll_f16_to_f32(((const uint16_t *)p)[i]);
}

static void lb_st(int32_t dtype, void *p, int64_t i, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[i] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[i] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[i] = mll_f32_to_f16(v);
    }
}

/* ---- Kiểm dùng chung (chép khuôn norm.c/rmsnorm_bwd.c) ---- */

static int lb_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

/* Bước 4b: D lớn nhất của layernorm mà mu còn được bảo đảm. Giá trị định nghĩa một lần
 * ở ref/norm.h (MLL_LN_MAX_D_F64, MLL_LN_MAX_D_F32; #12), dùng chung với forward hai lane;
 * hàm này chỉ chọn macro theo dtype để kernel và hàm workspace không lệch nhau. */
static int64_t lb_mu_limit(int32_t dtype) {
    return (dtype == MLL_F64) ? MLL_LN_MAX_D_F64 : MLL_LN_MAX_D_F32;
}

static int lb_bad_eps(int32_t dtype, double eps) {
    if (eps != eps || eps < 0.0 || eps == INFINITY) return 1;
    if (dtype != MLL_F64 && eps > (double)FLT_MAX) return 1;
    return 0;
}

static int lb_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static mll_status lb_check_dst_layout(const mll_tensor *t) {
    int64_t st[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) return MLL_E_INVARIANT;
    for (i = 0; i < MLL_MAX_DIMS; ++i) {
        st[i] = 0;
        sh[i] = 0;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] > 1) {
            if (t->stride[i] == 0) return MLL_E_LAYOUT;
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
        if (st[i] <= reach) return MLL_E_LAYOUT;
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) return MLL_E_INVARIANT;
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

static int lb_eq_mul(int64_t v, int64_t u, int64_t n) {
    if (n < 1) return 0;
    return (v % n == 0 && v / n == u) ? 1 : 0;
}

/* Kế hoạch theo HÀNG như rmsnorm_bwd, mở rộng stride bias. */
static mll_status lb_plan(lb_iter *it, const mll_tensor *grad_x, const mll_tensor *grad_out,
                          const mll_tensor *x, const mll_tensor *weight,
                          const mll_tensor *bias) {
    int32_t nd = x->ndim;
    int32_t n = 0;
    int32_t d, w, r;

    it->nd = 0;
    it->n = 0;
    if (nd < 1 || nd > MLL_MAX_DIMS || grad_x->ndim != nd || grad_out->ndim != nd) {
        return MLL_E_INVARIANT;
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->so[d] = 0;
        it->sx[d] = 0;
        it->sg[d] = 0;
    }
    it->n = x->shape[nd - 1];
    it->iso = grad_x->stride[nd - 1];
    it->isx = x->stride[nd - 1];
    it->isg = grad_out->stride[nd - 1];
    it->isw = (weight->ndim == 1) ? weight->stride[0] : 0;
    it->isb = (bias->ndim == 1) ? bias->stride[0] : 0;
    for (d = 0; d < nd - 1; ++d) {
        if (x->shape[d] == 1) continue;
        it->shape[n] = x->shape[d];
        it->so[n] = grad_x->stride[d];
        it->sx[n] = x->stride[d];
        it->sg[n] = grad_out->stride[d];
        ++n;
    }
    if (n > 0) {
        w = 0;
        for (r = 1; r < n; ++r) {
            int64_t len = it->shape[r];
            if (lb_eq_mul(it->so[w], it->so[r], len) && lb_eq_mul(it->sx[w], it->sx[r], len) &&
                lb_eq_mul(it->sg[w], it->sg[r], len) && it->shape[w] <= INT64_MAX / len) {
                it->shape[w] *= len;
            } else {
                ++w;
                it->shape[w] = len;
            }
            it->so[w] = it->so[r];
            it->sx[w] = it->sx[r];
            it->sg[w] = it->sg[r];
        }
        n = w + 1;
    }
    it->nd = n;
    return MLL_OK;
}

/* ---- Một hàng f64 (mu hai lượt như forward) ---- */
static void lb_row_f64(double *gx, const double *go, const double *x, const double *w,
                       double *accw, double *accb, const lb_iter *it, double eps) {
    int64_t n = it->n;
    int64_t j;
    double s = 0.0, cs = 0.0, q = 0.0, mu1, g, mu, var, a, t, r;
    double c1 = 0.0, c2 = 0.0, mean_gw, mean_gwx;

    for (j = 0; j < n; ++j) {
        s = s + x[j * it->isx];
    }
    mu1 = s / (double)n;
    for (j = 0; j < n; ++j) {
        double e = x[j * it->isx] - mu1;
        cs = cs + e;
    }
    g = cs / (double)n;
    mu = mu1 + g;
    for (j = 0; j < n; ++j) {
        double d = x[j * it->isx] - mu;
        double d2 = d * d;
        q = q + d2;
    }
    var = q / (double)n;
    a = var + eps;
    t = sqrt(a);
    r = 1.0 / t;
    for (j = 0; j < n; ++j) {
        double xj = x[j * it->isx];
        double xn = (xj - mu) * r;
        double gw = go[j * it->isg] * w[j * it->isw];
        double p1 = gw;
        double p2 = gw * xn;
        c1 = c1 + p1;
        c2 = c2 + p2;
    }
    mean_gw = c1 / (double)n;
    mean_gwx = c2 / (double)n;
    for (j = 0; j < n; ++j) {
        double xj = x[j * it->isx];
        double xn = (xj - mu) * r;
        double gj = go[j * it->isg];
        double wj = w[j * it->isw];
        double gw = gj * wj;
        double term = xn * mean_gwx;
        double inner = gw - mean_gw;
        double inner2 = inner - term;
        double dx = r * inner2;
        gx[j * it->iso] = dx;
        accw[j] = accw[j] + gj * xn;
        accb[j] = accb[j] + gj;
    }
}

/* ---- acc8: tám làn double theo khối 8 ----
 * Gộp tám làn: ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7)), mỗi phép một câu lệnh,
 * làm tròn đúng một lần, không FMA. Tám làn +0.0 (D < 8) gộp ra +0.0; phần đuôi do nơi
 * gọi cộng tiếp theo j tăng dần. Thứ tự chỉ phụ thuộc D, không phụ thuộc địa chỉ/stride. */
static double lb_fold8(const double *v) {
    double p04 = v[0] + v[4];
    double p26 = v[2] + v[6];
    double p15 = v[1] + v[5];
    double p37 = v[3] + v[7];
    double lo = p04 + p26;
    double hi = p15 + p37;
    double q = lo + hi;
    return q;
}

/* Số hạng var tại k: d = x_k - mu (f32, như forward), e = (double)d, trả e * e (tích hai
 * số 24 bit, đúng tuyệt đối trong double, không tràn: |e| <= FLT_MAX hoặc inf/NaN). */
static double lb_var_term(int32_t dtype, const void *x_, const lb_iter *it, int64_t k,
                          float mu, float mu_lo) {
    float xk = lb_ld(dtype, x_, k * it->isx);
    float d = (xk - mu) - mu_lo;
    double e = (double)d;
    double e2 = e * e;
    return e2;
}

/* Hai số hạng c1, c2 tại k: xn = (x_k - mu) * r (f32, như cũ);
 * t1 = (double)g_k * (double)w_k (đúng tuyệt đối); t2 = t1 * (double)xn (làm tròn một lần).
 * Chỉ ghi vào hai biến cục bộ của nơi gọi, không giữ con trỏ. */
static void lb_c_terms(int32_t dtype, const void *go_, const void *x_, const void *w_,
                       const lb_iter *it, int64_t k, float mu, float mu_lo, float r, double *t1,
                       double *t2) {
    float xk = lb_ld(dtype, x_, k * it->isx);
    float d = (xk - mu) - mu_lo;
    float xn = d * r;
    double gd = (double)lb_ld(dtype, go_, k * it->isg);
    double wd = (double)lb_ld(dtype, w_, k * it->isw);
    double xd = (double)xn;
    double p1 = gd * wd;
    double p2 = p1 * xd;
    *t1 = p1;
    *t2 = p2;
}

/* ---- Một hàng f32-kind: mu cộng double tuần tự như forward; var, c1, c2 theo acc8 (S8) ----
 * Vòng khối dùng điều kiện n - j >= 8 (0 <= j <= n nên không tràn int64). n >= 1 vì hàm
 * chỉ được gọi khi có hàng và D > 0. Làn cộng là mảng cỡ cố định trên stack (không VLA,
 * không đụng workspace). */
static void lb_row_f32(int32_t dtype, void *gx_, const void *go_, const void *x_,
                       const void *w_, float *accw, float *accb, const lb_iter *it,
                       float eps) {
    int64_t n = it->n;
    int64_t j;
    int32_t l;
    double s = 0.0;
    double md;
    double qa[8];
    double c1a[8];
    double c2a[8];
    double q, vd, c1, c2, m1, m2;
    float mu, mu_lo, var, a, t, r;
    float mean_gw, mean_gwx;

    for (j = 0; j < n; ++j) {
        float xj = lb_ld(dtype, x_, j * it->isx);
        double xd = (double)xj;
        s = s + xd;
    }
    md = s / (double)n;
    mu = (float)md;
    mu_lo = (float)(md - (double)mu);
    /* var = (float)(acc8(e_j * e_j) / (double)n), e_j = (double)((x_j - mu) - mu_lo): đúng bit như
     * forward mới, nên r của backward trùng bit r của forward. */
    for (l = 0; l < 8; ++l) qa[l] = 0.0;
    for (j = 0; n - j >= 8; j += 8) {
        for (l = 0; l < 8; ++l) {
            double e2 = lb_var_term(dtype, x_, it, j + l, mu, mu_lo);
            qa[l] = qa[l] + e2;
        }
    }
    q = lb_fold8(qa);
    for (; j < n; ++j) {
        double e2 = lb_var_term(dtype, x_, it, j, mu, mu_lo);
        q = q + e2;
    }
    vd = q / (double)n;
    var = (float)vd;
    a = var + eps;
    t = sqrtf(a);
    r = 1.0f / t;
    /* c1 = acc8(g*w), c2 = acc8((g*w)*xn) cộng song song, hai bộ làn riêng. */
    for (l = 0; l < 8; ++l) {
        c1a[l] = 0.0;
        c2a[l] = 0.0;
    }
    for (j = 0; n - j >= 8; j += 8) {
        for (l = 0; l < 8; ++l) {
            double t1 = 0.0;
            double t2 = 0.0;
            lb_c_terms(dtype, go_, x_, w_, it, j + l, mu, mu_lo, r, &t1, &t2);
            c1a[l] = c1a[l] + t1;
            c2a[l] = c2a[l] + t2;
        }
    }
    c1 = lb_fold8(c1a);
    c2 = lb_fold8(c2a);
    for (; j < n; ++j) {
        double t1 = 0.0;
        double t2 = 0.0;
        lb_c_terms(dtype, go_, x_, w_, it, j, mu, mu_lo, r, &t1, &t2);
        c1 = c1 + t1;
        c2 = c2 + t2;
    }
    m1 = c1 / (double)n;
    m2 = c2 / (double)n;
    mean_gw = (float)m1;
    mean_gwx = (float)m2;
    for (j = 0; j < n; ++j) {
        float xj = lb_ld(dtype, x_, j * it->isx);
        float d = (xj - mu) - mu_lo;
        float xn = d * r;
        float gj = lb_ld(dtype, go_, j * it->isg);
        float wj = lb_ld(dtype, w_, j * it->isw);
        float gw = gj * wj;
        float term = xn * mean_gwx;
        float inner = gw - mean_gw;
        float inner2 = inner - term;
        float dx = r * inner2;
        lb_st(dtype, gx_, j * it->iso, dx);
        accw[j] = accw[j] + gj * xn;
        accb[j] = accb[j] + gj;
    }
}

/* ---- Đường nhanh f32 ----
 * Dùng khi x, grad_out, grad_x, weight liền khối theo hàng (hàng r bắt đầu ở
 * r * D). Cùng chuỗi phép, cùng kiểu tích lũy (mu: double tuần tự; var, c1, c2:
 * acc8 theo đúng làn và thứ tự gộp) như lb_row_f32, chỉ đọc ghi thẳng float.
 * Không -ffast-math, không FMA nên chỉ mẫu bit của NaN có thể khác giữa hai bản
 * biên dịch; hễ grad_x có NaN thì đường nhanh bỏ, bên gọi xóa accumulator và
 * chạy lại đường tổng quát từ hàng đầu. NaN nào vào accw/accb ở một hàng cũng
 * làm grad_x của hàng đó NaN, nên không cần kiểm riêng accumulator. */

/* numel(t) nếu t liền khối theo hàng, -1 nếu không (kể cả khi có chiều 0). Chiều
 * kích thước 1 không xét stride vì chỉ số của nó luôn 0. */
static int64_t lb_flat_numel(const mll_tensor *t) {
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

/* Một hàng D = n >= 1. Trả 1 nếu grad_x của hàng không có NaN. restrict đúng vì
 * bước 8 và bước kiểm ws đã chặn grad_x, ws giao input và giao nhau. Khối 8 có số
 * vòng hằng để -O2 được vector hóa phép theo phần tử và theo làn. */
static int lb_flat_row_f32(float *restrict gx, const float *restrict go,
                           const float *restrict x, const float *restrict w,
                           float *restrict accw, float *restrict accb, int64_t n, float eps) {
    int64_t j;
    int32_t l;
    int32_t bad = 0;
    double s = 0.0;
    double md;
    double qa[8];
    double c1a[8];
    double c2a[8];
    double q, vd, c1, c2, m1, m2;
    float mu, mu_lo, var, a, t, r;
    float mean_gw, mean_gwx;

    for (j = 0; j < n; ++j) {
        double xd = (double)x[j];
        s = s + xd;
    }
    md = s / (double)n;
    mu = (float)md;
    mu_lo = (float)(md - (double)mu);
    for (l = 0; l < 8; ++l) qa[l] = 0.0;
    for (j = 0; n - j >= 8; j += 8) {
        for (l = 0; l < 8; ++l) {
            float d = (x[j + l] - mu) - mu_lo;
            double e = (double)d;
            double e2 = e * e;
            qa[l] = qa[l] + e2;
        }
    }
    q = lb_fold8(qa);
    for (; j < n; ++j) {
        float d = (x[j] - mu) - mu_lo;
        double e = (double)d;
        double e2 = e * e;
        q = q + e2;
    }
    vd = q / (double)n;
    var = (float)vd;
    a = var + eps;
    t = sqrtf(a);
    r = 1.0f / t;
    for (l = 0; l < 8; ++l) {
        c1a[l] = 0.0;
        c2a[l] = 0.0;
    }
    for (j = 0; n - j >= 8; j += 8) {
        for (l = 0; l < 8; ++l) {
            float d = (x[j + l] - mu) - mu_lo;
            float xn = d * r;
            double gd = (double)go[j + l];
            double wd = (double)w[j + l];
            double xd = (double)xn;
            double p1 = gd * wd;
            double p2 = p1 * xd;
            c1a[l] = c1a[l] + p1;
            c2a[l] = c2a[l] + p2;
        }
    }
    c1 = lb_fold8(c1a);
    c2 = lb_fold8(c2a);
    for (; j < n; ++j) {
        float d = (x[j] - mu) - mu_lo;
        float xn = d * r;
        double gd = (double)go[j];
        double wd = (double)w[j];
        double xd = (double)xn;
        double p1 = gd * wd;
        double p2 = p1 * xd;
        c1 = c1 + p1;
        c2 = c2 + p2;
    }
    m1 = c1 / (double)n;
    m2 = c2 / (double)n;
    mean_gw = (float)m1;
    mean_gwx = (float)m2;
    for (j = 0; n - j >= 8; j += 8) {
        for (l = 0; l < 8; ++l) {
            float d = (x[j + l] - mu) - mu_lo;
            float xn = d * r;
            float gj = go[j + l];
            float wj = w[j + l];
            float gw = gj * wj;
            float term = xn * mean_gwx;
            float inner = gw - mean_gw;
            float inner2 = inner - term;
            float dx = r * inner2;
            gx[j + l] = dx;
            accw[j + l] = accw[j + l] + gj * xn;
            accb[j + l] = accb[j + l] + gj;
            bad |= (int32_t)(dx != dx);
        }
    }
    for (; j < n; ++j) {
        float d = (x[j] - mu) - mu_lo;
        float xn = d * r;
        float gj = go[j];
        float wj = w[j];
        float gw = gj * wj;
        float term = xn * mean_gwx;
        float inner = gw - mean_gw;
        float inner2 = inner - term;
        float dx = r * inner2;
        gx[j] = dx;
        accw[j] = accw[j] + gj * xn;
        accb[j] = accb[j] + gj;
        bad |= (int32_t)(dx != dx);
    }
    return bad == 0;
}

/* Trả 1 khi đã ghi đủ grad_x và cộng xong accw/accb. Chỉ gọi khi mọi kiểm đã qua,
 * dtype f32, numel = numel(x) > 0, D >= 1; grad_x, grad_out cùng shape với x,
 * weight shape [D]. Trả 0 thì accw/accb có thể đã bị cộng dở. */
static int lb_try_flat_f32(const mll_tensor *grad_x, const mll_tensor *grad_out,
                           const mll_tensor *x, const mll_tensor *weight, float *accw,
                           float *accb, int64_t numel, int64_t n, float eps) {
    float *gx = (float *)grad_x->data;
    const float *go = (const float *)grad_out->data;
    const float *xd = (const float *)x->data;
    int64_t off;

    if (lb_flat_numel(x) != numel || lb_flat_numel(grad_x) != numel ||
        lb_flat_numel(grad_out) != numel || lb_flat_numel(weight) != n) {
        return 0;
    }
    for (off = 0; off < numel; off += n) {
        if (!lb_flat_row_f32(gx + off, go + off, xd + off, (const float *)weight->data, accw,
                             accb, n, eps)) {
            return 0;
        }
    }
    return 1;
}

static size_t lb_segment(int64_t d, size_t elem) {
    size_t align = (size_t)MLL_WS_ALIGN;
    size_t bytes;
    if (d <= 0) return 0;
    if ((size_t)d > SIZE_MAX / elem) return 0;
    bytes = (size_t)d * elem;
    if (bytes > SIZE_MAX - (align - 1u)) return 0;
    return (bytes + (align - 1u)) & ~(align - 1u);
}

static size_t lb_ws_need(int32_t dtype, int64_t d) {
    size_t elem, sw, sb;
    if (d <= 0) return 0;
    elem = (dtype == MLL_F64) ? sizeof(double) : sizeof(float);
    sw = lb_segment(d, elem);
    sb = lb_segment(d, elem);
    if (sw == 0 || sb == 0) return 0;
    if (sw > SIZE_MAX - sb) return 0;
    return sw + sb;
}

static mll_status lb_exec(const mll_tensor *grad_x, const mll_tensor *grad_weight,
                          const mll_tensor *grad_bias, const mll_tensor *grad_out,
                          const mll_tensor *x, const mll_tensor *weight,
                          const mll_tensor *bias, double eps, void *ws, size_t ws_bytes) {
    mll_status st;
    mll_tensor gx_snap, gw_snap, gb_snap, go_snap, x_snap, w_snap, b_snap;
    uintptr_t gxlo = 0, gxhi = 0, gwlo = 0, gwhi = 0, gblo = 0, gbhi = 0, golo = 0, gohi = 0,
            xlo = 0, xhi = 0, wlo = 0, whi = 0, blo = 0, bhi = 0;
    int64_t dlast;
    int64_t rows_numel;
    lb_iter it;
    size_t need;

    if (grad_x != NULL) { gx_snap = *grad_x; grad_x = &gx_snap; }
    if (grad_weight != NULL) { gw_snap = *grad_weight; grad_weight = &gw_snap; }
    if (grad_bias != NULL) { gb_snap = *grad_bias; grad_bias = &gb_snap; }
    if (grad_out != NULL) { go_snap = *grad_out; grad_out = &go_snap; }
    if (x != NULL) { x_snap = *x; x = &x_snap; }
    if (weight != NULL) { w_snap = *weight; weight = &w_snap; }
    if (bias != NULL) { b_snap = *bias; bias = &b_snap; }

    /* 1 */
    st = mll_tensor_check(grad_x);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_weight);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_bias);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(weight);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(bias);
    if (st != MLL_OK) return st;
    /* 2 */
    if (grad_weight->dtype != grad_x->dtype || grad_bias->dtype != grad_x->dtype ||
        grad_out->dtype != grad_x->dtype || x->dtype != grad_x->dtype ||
        weight->dtype != grad_x->dtype || bias->dtype != grad_x->dtype) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!lb_supported(grad_x->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    if (lb_bad_eps(grad_x->dtype, eps)) return MLL_E_ARG;
    /* 4a */
    if (x->ndim < 1 || grad_x->ndim != x->ndim || grad_out->ndim != x->ndim) return MLL_E_SHAPE;
    dlast = x->shape[x->ndim - 1];
    {
        int32_t dd;
        for (dd = 0; dd < x->ndim; ++dd) {
            if (grad_x->shape[dd] != x->shape[dd] || grad_out->shape[dd] != x->shape[dd]) {
                return MLL_E_SHAPE;
            }
        }
    }
    if (weight->ndim != 1 || weight->shape[0] != dlast) return MLL_E_SHAPE;
    if (bias->ndim != 1 || bias->shape[0] != dlast) return MLL_E_SHAPE;
    if (grad_weight->ndim != 1 || grad_weight->shape[0] != dlast) return MLL_E_SHAPE;
    if (grad_bias->ndim != 1 || grad_bias->shape[0] != dlast) return MLL_E_SHAPE;
    /* 4b */
    if (dlast > lb_mu_limit(grad_x->dtype)) return MLL_E_UNSUPPORTED;
    rows_numel = 0;
    if (!mll_tensor_is_empty(x)) {
        int64_t np = 1;
        int32_t dd;
        for (dd = 0; dd < x->ndim; ++dd) {
            if (x->shape[dd] != 0 && np > INT64_MAX / x->shape[dd]) return MLL_E_SHAPE;
            np *= x->shape[dd];
        }
        rows_numel = np;
    }

    /* 6 */
    if (rows_numel > 0 && (grad_x->data == NULL || grad_out->data == NULL ||
                           x->data == NULL || weight->data == NULL ||
                           bias->data == NULL)) {
        return MLL_E_ARG;
    }
    if (dlast > 0 && (grad_weight->data == NULL || grad_bias->data == NULL)) return MLL_E_ARG;
    /* 7 */
    if (dlast == 0) return MLL_OK;

    /* 8-9: byte-range các tensor được truy cập; alias output với input/output. */
    st = mll_tensor_byte_range(grad_weight, &gwlo, &gwhi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(grad_bias, &gblo, &gbhi);
    if (st != MLL_OK) return st;
    if (rows_numel > 0) {
        st = mll_tensor_byte_range(grad_x, &gxlo, &gxhi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(grad_out, &golo, &gohi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(x, &xlo, &xhi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(weight, &wlo, &whi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(bias, &blo, &bhi);
        if (st != MLL_OK) return st;
    } else {
        if (grad_x->data != NULL) {
            st = mll_tensor_byte_range(grad_x, &gxlo, &gxhi);
            if (st != MLL_OK) return st;
        }
        if (grad_out->data != NULL) {
            st = mll_tensor_byte_range(grad_out, &golo, &gohi);
            if (st != MLL_OK) return st;
        }
        if (x->data != NULL) {
            st = mll_tensor_byte_range(x, &xlo, &xhi);
            if (st != MLL_OK) return st;
        }
        if (weight->data != NULL) {
            st = mll_tensor_byte_range(weight, &wlo, &whi);
            if (st != MLL_OK) return st;
        }
        if (bias->data != NULL) {
            st = mll_tensor_byte_range(bias, &blo, &bhi);
            if (st != MLL_OK) return st;
        }
    }
    if ((rows_numel > 0 &&
         (mll_ranges_overlap(gxlo, gxhi, golo, gohi) ||
          mll_ranges_overlap(gxlo, gxhi, xlo, xhi) ||
          mll_ranges_overlap(gxlo, gxhi, wlo, whi) ||
          mll_ranges_overlap(gxlo, gxhi, blo, bhi))) ||
        mll_ranges_overlap(gwlo, gwhi, gxlo, gxhi) ||
        mll_ranges_overlap(gwlo, gwhi, gblo, gbhi) ||
        mll_ranges_overlap(gwlo, gwhi, golo, gohi) ||
        mll_ranges_overlap(gwlo, gwhi, xlo, xhi) ||
        mll_ranges_overlap(gwlo, gwhi, wlo, whi) ||
        mll_ranges_overlap(gwlo, gwhi, blo, bhi) ||
        mll_ranges_overlap(gblo, gbhi, gxlo, gxhi) ||
        mll_ranges_overlap(gblo, gbhi, golo, gohi) ||
        mll_ranges_overlap(gblo, gbhi, xlo, xhi) ||
        mll_ranges_overlap(gblo, gbhi, wlo, whi) ||
        mll_ranges_overlap(gblo, gbhi, blo, bhi)) {
        return MLL_E_ALIAS;
    }

    /* 9: layout ghi + căn lề + ws. */
    st = lb_check_dst_layout(grad_weight);
    if (st != MLL_OK) return st;
    st = lb_check_dst_layout(grad_bias);
    if (st != MLL_OK) return st;
    if (rows_numel > 0) {
        st = lb_check_dst_layout(grad_x);
        if (st != MLL_OK) return st;
        if (lb_misaligned(grad_x) || lb_misaligned(grad_out) || lb_misaligned(x) ||
            lb_misaligned(weight) || lb_misaligned(bias)) {
            return MLL_E_LAYOUT;
        }
    }
    if (lb_misaligned(grad_weight) || lb_misaligned(grad_bias)) return MLL_E_LAYOUT;
    need = lb_ws_need(grad_x->dtype, dlast);
    if (need == 0u) return MLL_E_UNSUPPORTED; /* tràn segment  */
    {
        uintptr_t ws_lo = (uintptr_t)ws;
        uintptr_t ws_hi;
        if (ws == NULL || ws_bytes < need || ws_lo % (uintptr_t)MLL_WS_ALIGN != 0u ||
            need > UINTPTR_MAX - ws_lo) {
            return MLL_E_WORKSPACE;
        }
        ws_hi = ws_lo + need;
        if (mll_ranges_overlap(ws_lo, ws_hi, gxlo, gxhi) ||
            mll_ranges_overlap(ws_lo, ws_hi, golo, gohi) ||
            mll_ranges_overlap(ws_lo, ws_hi, xlo, xhi) ||
            mll_ranges_overlap(ws_lo, ws_hi, wlo, whi) ||
            mll_ranges_overlap(ws_lo, ws_hi, blo, bhi) ||
            mll_ranges_overlap(ws_lo, ws_hi, gwlo, gwhi) ||
            mll_ranges_overlap(ws_lo, ws_hi, gblo, gbhi)) {
            return MLL_E_ALIAS;
        }
    }

    /* 10: ghi. Accumulator tự zero ở đây. */
    if (grad_x->dtype == MLL_F64) {
        double *accw = (double *)ws;
        double *accb = accw + dlast;
        /* segment đã làm tròn lên bội 64 byte nên accb căn đúng; nhưng cộng
         * theo phần tử dlast (không theo byte) là đủ vì accumulator đầu
         * thứ hai bắt đầu ngay sau đoạn đầu tiên đã làm tròn: dùng byte
         * offset chính xác từ lb_segment. */
        {
            size_t seg = lb_segment(dlast, sizeof(double));
            accb = (double *)((unsigned char *)ws + seg);
        }
        double *gw = (double *)grad_weight->data;
        double *gb = (double *)grad_bias->data;
        int64_t j;
        for (j = 0; j < dlast; ++j) { accw[j] = 0.0; accb[j] = 0.0; }
        if (rows_numel > 0) {
            int64_t idx[MLL_MAX_DIMS];
            int64_t oo = 0, ox = 0, og = 0;
            int32_t d;
            st = lb_plan(&it, grad_x, grad_out, x, weight, bias);
            if (st != MLL_OK) return st;
            for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
            for (;;) {
                lb_row_f64((double *)grad_x->data + oo, (const double *)grad_out->data + og,
                           (const double *)x->data + ox, (const double *)weight->data, accw,
                           accb, &it, eps);
                d = it.nd - 1;
                while (d >= 0) {
                    if (idx[d] + 1 < it.shape[d]) {
                        idx[d] += 1;
                        oo += it.so[d];
                        ox += it.sx[d];
                        og += it.sg[d];
                        break;
                    }
                    oo -= it.so[d] * idx[d];
                    ox -= it.sx[d] * idx[d];
                    og -= it.sg[d] * idx[d];
                    idx[d] = 0;
                    --d;
                }
                if (d < 0) break;
            }
        }
        for (j = 0; j < dlast; ++j) {
            gw[j * grad_weight->stride[0]] = accw[j];
            gb[j * grad_bias->stride[0]] = accb[j];
        }
        return MLL_OK;
    }
    {
        float *accw = (float *)ws;
        float *accb;
        {
            size_t seg = lb_segment(dlast, sizeof(float));
            accb = (float *)((unsigned char *)ws + seg);
        }
        float epsf = (float)eps;
        int64_t j;
        for (j = 0; j < dlast; ++j) { accw[j] = 0.0f; accb[j] = 0.0f; }
        if (rows_numel > 0) {
            int64_t idx[MLL_MAX_DIMS];
            int64_t oo = 0, ox = 0, og = 0;
            int32_t d;
            st = lb_plan(&it, grad_x, grad_out, x, weight, bias);
            if (st != MLL_OK) return st;
            /* Đường nhanh f32 (khối "Đường nhanh f32"): không xong thì xóa lại
             * accumulator và chạy vòng tổng quát từ hàng đầu. */
            if (grad_x->dtype != MLL_F32 ||
                !lb_try_flat_f32(grad_x, grad_out, x, weight, accw, accb, rows_numel, dlast,
                                 epsf)) {
                for (j = 0; j < dlast; ++j) { accw[j] = 0.0f; accb[j] = 0.0f; }
                for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
                for (;;) {
                    lb_row_f32(grad_x->dtype,
                               (char *)grad_x->data + oo * (int64_t)mll_dtype_size(grad_x->dtype),
                               (const char *)grad_out->data + og * (int64_t)mll_dtype_size(grad_out->dtype),
                               (const char *)x->data + ox * (int64_t)mll_dtype_size(x->dtype),
                               (const char *)weight->data, accw, accb, &it, epsf);
                    d = it.nd - 1;
                    while (d >= 0) {
                        if (idx[d] + 1 < it.shape[d]) {
                            idx[d] += 1;
                            oo += it.so[d];
                            ox += it.sx[d];
                            og += it.sg[d];
                            break;
                        }
                        oo -= it.so[d] * idx[d];
                        ox -= it.sx[d] * idx[d];
                        og -= it.sg[d] * idx[d];
                        idx[d] = 0;
                        --d;
                    }
                    if (d < 0) break;
                }
            }
        }
        for (j = 0; j < dlast; ++j) {
            lb_st(grad_weight->dtype, grad_weight->data, j * grad_weight->stride[0], accw[j]);
            lb_st(grad_bias->dtype, grad_bias->data, j * grad_bias->stride[0], accb[j]);
        }
        return MLL_OK;
    }
}

MLL_API size_t mll_layernorm_backward_workspace(const mll_tensor *grad_x,
                                                const mll_tensor *grad_weight,
                                                const mll_tensor *grad_bias,
                                                const mll_tensor *grad_out,
                                                const mll_tensor *x,
                                                const mll_tensor *weight,
                                                const mll_tensor *bias, double eps) {
    mll_tensor gx_snap, gw_snap, gb_snap, go_snap, x_snap, w_snap, b_snap;
    const mll_tensor *gx = grad_x, *gw = grad_weight, *gb = grad_bias, *go = grad_out,
                     *xx = x, *ww = weight, *bb = bias;
    int64_t dlast;
    if (gx != NULL) { gx_snap = *gx; gx = &gx_snap; }
    if (gw != NULL) { gw_snap = *gw; gw = &gw_snap; }
    if (gb != NULL) { gb_snap = *gb; gb = &gb_snap; }
    if (go != NULL) { go_snap = *go; go = &go_snap; }
    if (xx != NULL) { x_snap = *xx; xx = &x_snap; }
    if (ww != NULL) { w_snap = *ww; ww = &w_snap; }
    if (bb != NULL) { b_snap = *bb; bb = &b_snap; }
    if (mll_tensor_check(gx) != MLL_OK || mll_tensor_check(gw) != MLL_OK ||
        mll_tensor_check(gb) != MLL_OK || mll_tensor_check(go) != MLL_OK ||
        mll_tensor_check(xx) != MLL_OK || mll_tensor_check(ww) != MLL_OK ||
        mll_tensor_check(bb) != MLL_OK) {
        return 0;
    }
    if (gw->dtype != gx->dtype || gb->dtype != gx->dtype || go->dtype != gx->dtype ||
        xx->dtype != gx->dtype || ww->dtype != gx->dtype || bb->dtype != gx->dtype ||
        !lb_supported(gx->dtype)) {
        return 0;
    }
    if (lb_bad_eps(gx->dtype, eps)) return 0;
    if (xx->ndim < 1 || gx->ndim != xx->ndim || go->ndim != xx->ndim) return 0;
    dlast = xx->shape[xx->ndim - 1];
    {
        int32_t dd;
        for (dd = 0; dd < xx->ndim; ++dd) {
            if (gx->shape[dd] != xx->shape[dd] || go->shape[dd] != xx->shape[dd]) {
                return 0;
            }
        }
    }
    if (ww->ndim != 1 || ww->shape[0] != dlast || bb->ndim != 1 || bb->shape[0] != dlast ||
        gw->ndim != 1 || gw->shape[0] != dlast || gb->ndim != 1 || gb->shape[0] != dlast) {
        return 0;
    }
    if (dlast > lb_mu_limit(gx->dtype)) return 0;
    if (lb_check_dst_layout(gw) != MLL_OK) return 0;
    if (lb_check_dst_layout(gb) != MLL_OK) return 0;
    if (!mll_tensor_is_empty(xx) && lb_check_dst_layout(gx) != MLL_OK) return 0;
    return lb_ws_need(gx->dtype, dlast);
}

MLL_API mll_status mll_layernorm_backward(const mll_tensor *grad_x,
                                          const mll_tensor *grad_weight,
                                          const mll_tensor *grad_bias,
                                          const mll_tensor *grad_out, const mll_tensor *x,
                                          const mll_tensor *weight, const mll_tensor *bias,
                                          double eps, void *ws, size_t ws_bytes) {
    return lb_exec(grad_x, grad_weight, grad_bias, grad_out, x, weight, bias, eps, ws, ws_bytes);
}

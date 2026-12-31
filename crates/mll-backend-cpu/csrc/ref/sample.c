/*
 * sample.c: mll_sample. Phạm vi, bộ sinh/phép chọn, cài đặt top-k, hàng lỗi,
 * thứ tự kiểm và mã lỗi: sample.h. Helper kiểm và duyệt chép khuôn từ
 * ref/softmax.c và ref/reduce.c (odometer). Tập top-k theo thứ hạng của
 * ref/select.c, tìm bằng radix-select trên khóa thứ tự (sample.h, Cài đặt top-k).
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 * Hàm ngoài: exp/expf của libm cho softmax; vòng xóa histogram 2 KiB trên stack
 * có thể được trình biên dịch đổi thành memset (không thuộc danh sách cấm).
 */
#include "sample.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "sample.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "sample.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "sample.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "sample.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "sample.c needs IEEE 754 binary32 float and binary64 double"
#endif

_Static_assert(sizeof(double) == sizeof(uint64_t), "order key reads double as uint64_t");

/* ---- SplitMix64 (sample.h) ---- */

static uint64_t smp_next_u64(uint64_t *state) {
    uint64_t z;
    *state = *state + 0x9E3779B97F4A7C15ull;
    z = *state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double smp_uniform(uint64_t *state) {
    uint64_t z = smp_next_u64(state);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0); /* 2^-53 */
}

/* ---- Đọc logit đã chia temperature, ở kiểu tính ---- */

static double smp_div_temp_f64(double v, double temp) { return v / temp; }

static float smp_load_div_temp(int32_t dtype, const void *p, int64_t off, float temp) {
    float v;
    if (dtype == MLL_F32) {
        v = ((const float *)p)[off];
    } else if (dtype == MLL_BF16) {
        v = mll_bf16_to_f32(((const uint16_t *)p)[off]);
    } else {
        v = mll_f16_to_f32(((const uint16_t *)p)[off]);
    }
    return v / temp;
}

/* ---- Khóa thứ tự và biên top-k (sample.h, Cài đặt top-k) ---- */

/* Khóa không dấu đơn điệu của giá trị đã chia temperature. Với a, b không NaN:
 * a > b khi và chỉ khi khóa(a) > khóa(b); a == b khi và chỉ khi khóa(a) ==
 * khóa(b) (+0 và -0 cùng khóa của +0). Mọi NaN cùng một khóa lớn nhất, lớn hơn
 * khóa của +inf. Âm: đảo mọi bit; không âm: bật bit dấu. Thứ tự (khóa giảm
 * dần, chỉ số tăng dần) vì vậy trùng thứ hạng của select.h. */
static uint64_t smp_key_f64(double v) {
    uint64_t b;
    if (v != v) {
        return UINT64_MAX;
    }
    if (v == 0.0) {
        return 0x8000000000000000ull; /* -0 chuẩn hóa về +0 */
    }
    memcpy(&b, &v, sizeof b);
    return ((b & 0x8000000000000000ull) != 0u) ? ~b : (b | 0x8000000000000000ull);
}

static uint32_t smp_key_f32(float v) {
    uint32_t b;
    if (v != v) {
        return UINT32_MAX;
    }
    if (v == 0.0f) {
        return 0x80000000u; /* -0 chuẩn hóa về +0 */
    }
    b = mll_f32_bits(v);
    return ((b & 0x80000000u) != 0u) ? ~b : (b | 0x80000000u);
}

/* Biên top-k của một hàng: tập giữ là mọi phần tử khóa > key, cộng m phần tử
 * khóa == key đầu tiên theo chỉ số tăng dần (tổng đúng keep phần tử). on = 0:
 * không lọc (keep >= C), giữ mọi ứng viên, key và m không dùng. */
typedef struct smp_cut64 {
    uint64_t key;
    int64_t m;
    int on;
} smp_cut64;

typedef struct smp_cut32 {
    uint32_t key;
    int64_t m;
    int on;
} smp_cut32;

/* Radix-select từ byte cao xuống: khóa K của phần tử thứ keep (đếm từ 1) theo
 * thứ tự khóa giảm dần. Mỗi lượt đếm byte hiện tại của các phần tử khớp tiền
 * tố đã chọn vào histogram 256 ô, rồi đi từ bin 255 xuống: bin đầu tiên có số
 * đếm >= need là byte của K; các bin trên nó toàn phần tử khóa > K nên trừ khỏi
 * need. Bất biến: 1 <= need <= số phần tử khớp tiền tố, nên bin được chọn luôn
 * có (bin 0 khi mọi bin trên không đủ) và chỉ số bin là một byte (0..255). Ra
 * m = need: số phần tử khóa K được giữ; số phần tử khóa > K là keep - m. Bộ
 * đếm int64_t không vượt classes. Chỉ lọc khi keep < classes. */
static void smp_cut_find_f64(const mll_tensor *x, int64_t off_x, int64_t classes, int64_t keep,
                             double temp, smp_cut64 *cut) {
    int64_t hist[256];
    int64_t sx = x->stride[x->ndim - 1];
    const double *p = (const double *)x->data;
    int64_t need = keep;
    uint64_t pfx = 0u;
    uint64_t msk = 0u;
    int64_t j;
    int sh;
    int b;

    cut->key = 0u;
    cut->m = 0;
    cut->on = 0;
    if (keep >= classes) {
        return;
    }
    for (sh = 56; sh >= 0; sh -= 8) {
        for (b = 0; b < 256; ++b) {
            hist[b] = 0;
        }
        for (j = 0; j < classes; ++j) {
            uint64_t k = smp_key_f64(smp_div_temp_f64(p[off_x + j * sx], temp));
            if ((k & msk) == pfx) {
                hist[(k >> sh) & 0xFFu] += 1;
            }
        }
        for (b = 255; b > 0; --b) {
            if (hist[b] >= need) {
                break;
            }
            need -= hist[b];
        }
        pfx |= (uint64_t)b << sh;
        msk |= (uint64_t)0xFFu << sh;
    }
    cut->key = pfx;
    cut->m = need;
    cut->on = 1;
}

static void smp_cut_find_f32kind(const mll_tensor *x, int64_t off_x, int64_t classes,
                                 int64_t keep, float temp, smp_cut32 *cut) {
    int64_t hist[256];
    int64_t sx = x->stride[x->ndim - 1];
    int64_t need = keep;
    uint32_t pfx = 0u;
    uint32_t msk = 0u;
    int64_t j;
    int sh;
    int b;

    cut->key = 0u;
    cut->m = 0;
    cut->on = 0;
    if (keep >= classes) {
        return;
    }
    for (sh = 24; sh >= 0; sh -= 8) {
        for (b = 0; b < 256; ++b) {
            hist[b] = 0;
        }
        for (j = 0; j < classes; ++j) {
            uint32_t k = smp_key_f32(smp_load_div_temp(x->dtype, x->data, off_x + j * sx, temp));
            if ((k & msk) == pfx) {
                hist[(k >> sh) & 0xFFu] += 1;
            }
        }
        for (b = 255; b > 0; --b) {
            if (hist[b] >= need) {
                break;
            }
            need -= hist[b];
        }
        pfx |= (uint32_t)b << sh;
        msk |= (uint32_t)0xFFu << sh;
    }
    cut->key = pfx;
    cut->m = need;
    cut->on = 1;
}

/* 1 nếu phần tử giá trị v thuộc tập giữ. Gọi theo chỉ số tăng dần trong một
 * lượt duyệt hàng, *eq_seen = 0 lúc đầu lượt: đếm số phần tử khóa == key đã
 * giữ, nên chỉ m phần tử khóa == key đầu tiên được giữ. */
static int smp_cut_take_f64(const smp_cut64 *cut, double v, int64_t *eq_seen) {
    uint64_t k;
    if (!cut->on) {
        return 1;
    }
    k = smp_key_f64(v);
    if (k != cut->key) {
        return (k > cut->key) ? 1 : 0;
    }
    if (*eq_seen >= cut->m) {
        return 0;
    }
    *eq_seen += 1;
    return 1;
}

static int smp_cut_take_f32(const smp_cut32 *cut, float v, int64_t *eq_seen) {
    uint32_t k;
    if (!cut->on) {
        return 1;
    }
    k = smp_key_f32(v);
    if (k != cut->key) {
        return (k > cut->key) ? 1 : 0;
    }
    if (*eq_seen >= cut->m) {
        return 0;
    }
    *eq_seen += 1;
    return 1;
}

/* ---- Một hàng: tiền kiểm (bước 11) và chọn (bước 12) ---- */

/* Tiền kiểm một hàng (sample.h, Hàng lỗi): biên top-k, max và tổng exp của tập
 * giữ (không chuẩn hóa: tổng exp sau trừ max có một số hạng bằng 1 nếu còn
 * ứng viên giữ hữu hạn hoặc +inf không phải NaN). Trả 1 nếu mẫu được; khi đó
 * *mx_out, *total_out nhận max và tổng. *cut luôn được gán. Phép tính như bản
 * đếm hạng trước: max dừng ở NaN, cộng tuần tự theo chỉ số tăng dần. */
static int smp_row_check_f64(const mll_tensor *x, int64_t off_x, int64_t classes, int64_t keep,
                             double temp, smp_cut64 *cut, double *mx_out, double *total_out) {
    int64_t sx = x->stride[x->ndim - 1];
    const double *p = (const double *)x->data;
    double mx = 0.0;
    double total = 0.0;
    int64_t eq_seen = 0;
    int64_t j;
    int started = 0;

    smp_cut_find_f64(x, off_x, classes, keep, temp, cut);
    if (classes == 0) {
        return 0;
    }
    for (j = 0; j < classes; ++j) {
        double v = smp_div_temp_f64(p[off_x + j * sx], temp);
        if (!smp_cut_take_f64(cut, v, &eq_seen)) {
            continue;
        }
        if (!started) {
            mx = v;
            started = 1;
        } else if (v != v) {
            mx = v;
            break;
        } else if (v > mx) {
            mx = v;
        }
    }
    if (!started) {
        return 0;
    }
    if (mx != mx) {
        return 0;
    }
    eq_seen = 0;
    for (j = 0; j < classes; ++j) {
        double v = smp_div_temp_f64(p[off_x + j * sx], temp);
        double e;
        if (!smp_cut_take_f64(cut, v, &eq_seen)) {
            continue;
        }
        e = exp(v - mx);
        total = total + e;
    }
    if (total != total || total == 0.0 || total == INFINITY) {
        return 0;
    }
    *mx_out = mx;
    *total_out = total;
    return 1;
}

static int smp_row_check_f32kind(const mll_tensor *x, int64_t off_x, int64_t classes,
                                 int64_t keep, float temp, smp_cut32 *cut, float *mx_out,
                                 float *total_out) {
    int64_t sx = x->stride[x->ndim - 1];
    float mx = 0.0f;
    float total = 0.0f;
    int64_t eq_seen = 0;
    int64_t j;
    int started = 0;

    smp_cut_find_f32kind(x, off_x, classes, keep, temp, cut);
    if (classes == 0) {
        return 0;
    }
    for (j = 0; j < classes; ++j) {
        float v = smp_load_div_temp(x->dtype, x->data, off_x + j * sx, temp);
        if (!smp_cut_take_f32(cut, v, &eq_seen)) {
            continue;
        }
        if (!started) {
            mx = v;
            started = 1;
        } else if (v != v) {
            mx = v;
            break;
        } else if (v > mx) {
            mx = v;
        }
    }
    if (!started) {
        return 0;
    }
    if (mx != mx) {
        return 0;
    }
    eq_seen = 0;
    for (j = 0; j < classes; ++j) {
        float v = smp_load_div_temp(x->dtype, x->data, off_x + j * sx, temp);
        float e;
        if (!smp_cut_take_f32(cut, v, &eq_seen)) {
            continue;
        }
        e = expf(v - mx);
        total = total + e;
    }
    if (total != total || total == 0.0f || total == INFINITY) {
        return 0;
    }
    *mx_out = mx;
    *total_out = total;
    return 1;
}

/* Chọn của một hàng đã tiền kiểm (cut, mx, total của chính hàng đó): ứng viên
 * giữ đầu tiên theo chỉ số tăng dần có tổng exp tích lũy > u * total; ứng viên
 * giữ cuối cùng làm mặc định. Trả -1 chỉ khi tập giữ rỗng, không đạt được khi
 * logits không đổi kể từ lần tính cut. */
static int64_t smp_row_pick_f64(const mll_tensor *x, int64_t off_x, int64_t classes, double temp,
                                const smp_cut64 *cut, double mx, double total, double u) {
    int64_t sx = x->stride[x->ndim - 1];
    const double *p = (const double *)x->data;
    double acc = 0.0;
    double threshold = u * total;
    int64_t eq_seen = 0;
    int64_t chosen = -1;
    int64_t j;

    for (j = 0; j < classes; ++j) {
        double v = smp_div_temp_f64(p[off_x + j * sx], temp);
        double e;
        if (!smp_cut_take_f64(cut, v, &eq_seen)) {
            continue;
        }
        e = exp(v - mx);
        acc = acc + e;
        chosen = j; /* ứng viên được giữ cuối cùng làm mặc định */
        if (acc > threshold) {
            break;
        }
    }
    return chosen;
}

static int64_t smp_row_pick_f32kind(const mll_tensor *x, int64_t off_x, int64_t classes,
                                    float temp, const smp_cut32 *cut, float mx, float total,
                                    double u) {
    int64_t sx = x->stride[x->ndim - 1];
    float acc = 0.0f;
    /* Ngưỡng ở double: u < 1 từng bit 53, không làm tròn lên 1 khi ép sang
     * float. acc (float) được nâng lên double khi so. */
    double threshold = u * (double)total;
    int64_t eq_seen = 0;
    int64_t chosen = -1;
    int64_t j;

    for (j = 0; j < classes; ++j) {
        float v = smp_load_div_temp(x->dtype, x->data, off_x + j * sx, temp);
        float e;
        if (!smp_cut_take_f32(cut, v, &eq_seen)) {
            continue;
        }
        e = expf(v - mx);
        acc = acc + e;
        chosen = j; /* ứng viên được giữ cuối cùng làm mặc định */
        if ((double)acc > threshold) {
            break;
        }
    }
    return chosen;
}

/* ---- Một hàng trên logit thô (sample.h, Nhiệt độ rất nhỏ) ---- */

/* Logit thô ở double; f32/bf16/f16 đổi chính xác. */
static double smp_load_raw(const mll_tensor *x, int64_t off) {
    if (x->dtype == MLL_F64) {
        return ((const double *)x->data)[off];
    }
    return (double)smp_load_div_temp(x->dtype, x->data, off, 1.0f);
}

/* smp_cut_take_* trên logit thô v, biên tính ở temperature = 1. */
static int smp_take_raw(int32_t dtype, const smp_cut64 *cut64, const smp_cut32 *cut32, double v,
                        int64_t *eq_seen) {
    return (dtype == MLL_F64) ? smp_cut_take_f64(cut64, v, eq_seen)
                              : smp_cut_take_f32(cut32, (float)v, eq_seen);
}

/* Tiền kiểm và chọn một hàng: top-k theo thứ hạng của logit, trọng số
 * exp((logit - max) / temperature) ở double. Trả chỉ số chọn theo u như
 * smp_row_pick_*, hoặc -1 khi hàng không mẫu được (NaN hay +inf trong tập giữ,
 * hay tập giữ không có logit hữu hạn). */
static int64_t smp_row_raw(const mll_tensor *x, int64_t off_x, int64_t classes, int64_t keep,
                           double temp, double u) {
    int64_t sx = x->stride[x->ndim - 1];
    smp_cut64 cut64 = {0u, 0, 0};
    smp_cut32 cut32 = {0u, 0, 0};
    double mx = -INFINITY;
    double total = 0.0;
    double acc = 0.0;
    double threshold;
    int64_t eq_seen = 0;
    int64_t chosen = -1;
    int64_t j;

    if (x->dtype == MLL_F64) {
        smp_cut_find_f64(x, off_x, classes, keep, 1.0, &cut64);
    } else {
        smp_cut_find_f32kind(x, off_x, classes, keep, 1.0f, &cut32);
    }
    for (j = 0; j < classes; ++j) {
        double v = smp_load_raw(x, off_x + j * sx);
        if (!smp_take_raw(x->dtype, &cut64, &cut32, v, &eq_seen)) {
            continue;
        }
        if (v != v || v == INFINITY) {
            return -1;
        }
        if (v > mx) {
            mx = v;
        }
    }
    if (mx == -INFINITY) {
        return -1;
    }
    eq_seen = 0;
    for (j = 0; j < classes; ++j) {
        double v = smp_load_raw(x, off_x + j * sx);
        if (smp_take_raw(x->dtype, &cut64, &cut32, v, &eq_seen)) {
            total = total + exp((v - mx) / temp);
        }
    }
    threshold = u * total;
    eq_seen = 0;
    for (j = 0; j < classes; ++j) {
        double v = smp_load_raw(x, off_x + j * sx);
        if (!smp_take_raw(x->dtype, &cut64, &cut32, v, &eq_seen)) {
            continue;
        }
        acc = acc + exp((v - mx) / temp);
        chosen = j;
        if (acc > threshold) {
            break;
        }
    }
    return chosen;
}

/* ---- Kiểm ---- */

static int smp_supported(int32_t dtype) {
    return (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) ? 1 : 0;
}

static int smp_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1;
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static mll_status smp_check_dst_layout(const mll_tensor *t) {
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

static mll_status smp_exec(const mll_tensor *out, const mll_tensor *logits, double temp_d,
                           int64_t top_k, uint64_t seed) {
    mll_status st;
    uintptr_t olo = 0u, ohi = 0u, xlo = 0u, xhi = 0u;
    mll_tensor co, cx;
    int64_t classes;
    int64_t keep;
    int64_t idx[MLL_MAX_DIMS];
    int64_t off_x = 0, off_o = 0;
    uint64_t rng_state = seed;
    int32_t d;
    /* Kết quả tiền kiểm của hàng vừa xét (biên top-k, max, tổng exp); khi chỉ
     * có một hàng, bước 12 dùng lại, không tính lại. */
    smp_cut64 cut64 = {0u, 0, 0};
    smp_cut32 cut32 = {0u, 0, 0};
    double mx64 = 0.0;
    double total64 = 0.0;
    float mx32 = 0.0f;
    float total32 = 0.0f;
    float temp32 = 0.0f;
    int single = 1;
    /* f32/bf16/f16: temperature đổi sang float không còn là số chuẩn. */
    int tiny = 0;
    /* Kiểu tính mẫu được hàng vừa tiền kiểm (không thì đi đường logit thô). */
    int direct = 0;

    /* 1 */
    st = mll_tensor_check(out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(logits);
    if (st != MLL_OK) return st;
    /* 2 */
    if (out->dtype != MLL_I64) return MLL_E_DTYPE;
    /* 3 */
    if (!smp_supported(logits->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    if (temp_d != temp_d || temp_d <= 0.0 || temp_d == INFINITY) return MLL_E_ARG;
    if (top_k < 0) return MLL_E_ARG;
    if (logits->dtype != MLL_F64 && temp_d > (double)FLT_MAX) {
        /* Đổi sang float (một lần, trước bước 11) sẽ thành +inf; chặn ở đây
         * bằng cùng một điều kiện đổi kiểu của để không bao giờ đổi
         * ngoài miền. */
        return MLL_E_ARG;
    }
    /* 5 */
    if (logits->ndim < 1 || out->ndim != logits->ndim - 1) return MLL_E_SHAPE;
    for (d = 0; d < out->ndim; ++d) {
        if (out->shape[d] != logits->shape[d]) return MLL_E_SHAPE;
    }
    classes = logits->shape[logits->ndim - 1];
    /* 5b: C = 0 với output không rỗng -> INDEX trước khi đòi data */
    if (classes == 0 && !mll_tensor_is_empty(out)) return MLL_E_INDEX;
    /* 6 */
    if (mll_tensor_is_empty(out)) return MLL_OK;
    /* 7 */
    if (out->data == NULL || logits->data == NULL) return MLL_E_ARG;
    /* 8 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(logits, &xlo, &xhi);
    if (st != MLL_OK) return st;
    /* 9 */
    if (mll_ranges_overlap(olo, ohi, xlo, xhi)) return MLL_E_ALIAS;
    /* 10 */
    st = smp_check_dst_layout(out);
    if (st != MLL_OK) return st;
    if (smp_misaligned(out) || smp_misaligned(logits)) return MLL_E_LAYOUT;

    /* Chụp descriptor trước khi ghi. */
    co = *out;
    cx = *logits;
    keep = top_k;
    if (keep == 0 || keep == 1 || keep > classes) {
        keep = classes;
    }
    if (cx.dtype != MLL_F64) {
        temp32 = (float)temp_d; /* bước 4 đã bảo đảm temp_d <= FLT_MAX */
        tiny = (temp32 < FLT_MIN) ? 1 : 0;
    }
    /* Một hàng khi mọi chiều hàng bằng 1 (numel(out) > 0 sau bước 6). */
    for (d = 0; d < cx.ndim - 1; ++d) {
        if (cx.shape[d] != 1) {
            single = 0;
        }
    }

    /* 11: tiền kiểm mọi hàng. */
    {
        int32_t row_nd = cx.ndim - 1;
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        off_x = 0;
        for (;;) {
            direct = 0;
            if (!tiny) {
                if (cx.dtype == MLL_F64) {
                    direct = smp_row_check_f64(&cx, off_x, classes, keep, temp_d, &cut64,
                                               &mx64, &total64);
                } else {
                    direct = smp_row_check_f32kind(&cx, off_x, classes, keep, temp32, &cut32,
                                                   &mx32, &total32);
                }
            }
            if (!direct && smp_row_raw(&cx, off_x, classes, keep, temp_d, 0.0) < 0) {
                return MLL_E_INDEX;
            }
            d = row_nd - 1;
            while (d >= 0) {
                if (idx[d] + 1 < cx.shape[d]) {
                    idx[d] += 1;
                    off_x += cx.stride[d];
                    break;
                }
                off_x -= cx.stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
    }

    /* 12: ghi. Mỗi hàng sinh đúng một u64 theo thứ tự hàng. Nhiều hàng: tính
     * lại biên top-k, max và tổng của hàng (không có bộ nhớ phụ để lưu); một
     * hàng: dùng lại kết quả của bước 11. */
    {
        int32_t row_nd = cx.ndim - 1;
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        off_x = 0;
        off_o = 0;
        for (;;) {
            double u = smp_uniform(&rng_state);
            int64_t chosen = -1;
            int ok = direct;
            if (!single && !tiny) {
                ok = (cx.dtype == MLL_F64)
                         ? smp_row_check_f64(&cx, off_x, classes, keep, temp_d, &cut64, &mx64,
                                             &total64)
                         : smp_row_check_f32kind(&cx, off_x, classes, keep, temp32, &cut32,
                                                 &mx32, &total32);
            }
            if (!ok) {
                chosen = smp_row_raw(&cx, off_x, classes, keep, temp_d, u);
            } else if (cx.dtype == MLL_F64) {
                chosen = smp_row_pick_f64(&cx, off_x, classes, temp_d, &cut64, mx64, total64, u);
            } else {
                chosen = smp_row_pick_f32kind(&cx, off_x, classes, temp32, &cut32, mx32, total32,
                                              u);
            }
            if (chosen < 0) {
                /* X-0230: hàng đã qua bước 11 mà tính lại không mẫu
                 * được hoặc không còn ứng viên giữ chỉ khi logits đổi giữa hai
                 * bước (alias vật lý với out, hoặc luồng khác ghi: vi phạm
                 * điều kiện của bên gọi). Dừng ngay: hàng này chưa ghi, hàng trước đã ghi. */
                return MLL_E_ALIAS_PHYS;
            }
            ((uint64_t *)co.data)[off_o] = (uint64_t)chosen;

            d = row_nd - 1;
            while (d >= 0) {
                if (idx[d] + 1 < cx.shape[d]) {
                    idx[d] += 1;
                    off_x += cx.stride[d];
                    off_o += co.stride[d];
                    break;
                }
                off_x -= cx.stride[d] * idx[d];
                off_o -= co.stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
        return MLL_OK;
    }
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_sample_workspace(const mll_tensor *out, const mll_tensor *logits,
                                    double temperature, int64_t top_k, uint64_t seed) {
    (void)out;
    (void)logits;
    (void)temperature;
    (void)top_k;
    (void)seed;
    return 0;
}

MLL_API mll_status mll_sample(const mll_tensor *out, const mll_tensor *logits,
                              double temperature, int64_t top_k, uint64_t seed, void *ws,
                              size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return smp_exec(out, logits, temperature, top_k, seed);
}

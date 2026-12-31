/*
 * paged_attention.c: mll_paged_attention. Phạm vi, công thức, thứ tự kiểm, mã lỗi, phân tích hỏng:
 * paged_attention.h. Helper kiểm (bản chụp, layout, căn lề) chép từ ref/paged_kv_write.c thành static
 * ở đây. Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 * Không gọi BLAS. Chỉ gọi libm: expf (f32, bf16, f16), exp (f64).
 */
#include "paged_attention_impl.h"

#include <float.h>
#include <math.h>

/*
 * Khối #error chung (mẫu scale_axpy.c):
 * lớp phòng thủ thứ hai cho cflags.txt. Công thức của paged_attention.h cần thứ tự cộng cố định và
 * dấu của 0 (L = 1: -0 thành +0), nên cấm cả kết hợp lại phép tính lẫn bỏ dấu của 0.
 */
#if defined(__FAST_MATH__)
#error "paged_attention.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "paged_attention.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "paged_attention.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "paged_attention.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "paged_attention.c needs IEEE 754 binary32 float and binary64 double"
#endif

/* need là int64_t không âm, đổi sang size_t không mất giá trị (đích linux x86_64). */
_Static_assert(SIZE_MAX >= (uint64_t)INT64_MAX, "size_t must hold every non-negative int64_t");
_Static_assert(sizeof(double) == 8, "double must be binary64");

/* Số tensor của một lời gọi: chỉ số 0 là out, 1..5 là input theo thứ tự tham số. */
#define PA_NT 6

/* Bản chụp 6 descriptor, chép đúng một lần ở bước 1; mọi bước sau chỉ đọc bản chụp. */
typedef struct pa_snap {
    mll_tensor out;
    mll_tensor q;
    mll_tensor kv;
    mll_tensor bt;
    mll_tensor ts;
    mll_tensor cl;
} pa_snap;

/* Bố cục ws (bước 12 và _workspace; paged_attention.h, mục Workspace). Offset theo byte. */
typedef struct pa_lay {
    int64_t n_ctx;  /* M * T */
    size_t off_tk;  /* (M * T + D) * acc */
    size_t off_nb;  /* off_tk + 8 * N */
    size_t off_pc;  /* off_nb + 4 * B */
    size_t need;    /* off_pc + 4 * B * M */
} pa_lay;

/* ---- Đọc, ghi phần tử ---- */

/*
 * Đọc một chỉ số i32 đúng một lần qua con trỏ volatile vào biến cục bộ (paged_attention.h, bước
 * 13): giá trị được kiểm và giá trị được dùng là một, kể cả khi bên gọi vi phạm off nằm
 * trong khoảng byte đã kiểm ở bước 8 vì bên gọi hàm này chỉ truyền chỉ số trong shape.
 */
static int64_t pa_ld_idx(const int32_t *base, int64_t off) {
    const volatile int32_t *p = base + off;
    int32_t v = *p;
    return (int64_t)v;
}

/*
 * Đọc/ghi phần tử theo dtype (f32, bf16, f16) không còn là hàm rẽ nhánh theo từng phần tử: lựa
 * chọn dtype được chốt một lần tại đầu mll_pa_head_f32 (dt và con trỏ typed), các vòng trong chỉ còn
 * nhánh ngoài vòng d trong nhất (xem ghi chú của mll_pa_head_f32). Phép chuyển bf16/f16 tại điểm
 * đọc/ghi vẫn dùng đúng helper mll_bf16_to_f32/mll_f16_to_f32/mll_f32_to_bf16/mll_f32_to_f16.
 */

/* ---- Chỉ số: pre-pass (bước 13) và đọc lại từ ws (bước 14) ---- */

/*
 * Bước 13, lượt A: N token theo thứ tự. tok_seq[i], ctx_len[i] mỗi giá trị đọc đúng một lần
 * (pa_ld_idx) vào biến cục bộ và kiểm miền; chính giá trị đó được ghi vào tk của ws, bước 14 chỉ
 * dùng tk. nbm[seq] = max ceil(L / T) trên các token của hàng seq. Kiểm phòng thủ, trước byte ghi
 * đầu tiên: T >= 1 (suy từ 1 <= L <= M * T) và (nb - 1) * T < L <= nb * T, nên tổng số slot của nb
 * khối ở bước 14 đúng bằng L. seq, L, nb <= INT32_MAX (i32; nb <= L) nên ép int32_t không mất giá trị.
 * tok_seq, ctx_len ngoài miền là giá trị dữ liệu chỉ số ngoài khoảng: MLL_E_INDEX
 * (D-0401), không phải MLL_E_PAGE (dành cho mục block_table, lượt B). Lượt A chạy hết N
 * token trước lượt B nên MLL_E_INDEX thắng MLL_E_PAGE bất kể token nào đứng trước.
 */
static mll_status pa_scan_tok(const pa_ctx *c) {
    int64_t s;
    int64_t i;

    for (s = 0; s < c->n_seq; ++s) {
        c->nbm[s] = 0;
    }
    for (i = 0; i < c->n_tok; ++i) {
        int64_t seq = pa_ld_idx(c->ts, i * c->tss);
        int64_t len = pa_ld_idx(c->cl, i * c->cls);
        int64_t nb;

        if (seq < 0 || seq >= c->n_seq) {
            return MLL_E_INDEX; /* gồm B = 0 */
        }
        if (len < 1 || len > c->n_ctx) {
            return MLL_E_INDEX; /* gồm M = 0 hoặc T = 0 (n_ctx = 0) */
        }
        if (c->n_slot < 1) {
            return MLL_E_INVARIANT;
        }
        nb = (len - 1) / c->n_slot + 1;
        if (nb > c->n_blk || (nb - 1) * c->n_slot >= len || len > nb * c->n_slot) {
            return MLL_E_INVARIANT; /* 1 <= L <= M * T nên 1 <= nb <= M */
        }
        c->tk[2 * i] = (int32_t)seq;
        c->tk[2 * i + 1] = (int32_t)len;
        if (nb > (int64_t)c->nbm[seq]) {
            c->nbm[seq] = (int32_t)nb;
        }
    }
    return MLL_OK;
}

/*
 * Bước 13, lượt B: với mỗi hàng s < B và b < nbm[s], mục block_table[s][b] đọc đúng một lần
 * (pa_ld_idx), kiểm miền, rồi ghi vào pc[s * M + b] của ws. Mục b >= nbm[s] (ngoài ctx của mọi
 * token của hàng) và hàng không token nào trỏ tới không được đọc. s * M + b < B * M, không tràn vì
 * B * M đã tính không tràn ở bước 12. pg < P, pg từ i32, nên ép int32_t không mất giá trị.
 */
static mll_status pa_scan_page(const pa_ctx *c) {
    int64_t s;

    for (s = 0; s < c->n_seq; ++s) {
        int64_t nb = (int64_t)c->nbm[s];
        int64_t b;

        if (nb < 0 || nb > c->n_blk) {
            return MLL_E_INVARIANT; /* lượt A chỉ ghi 0 hoặc nb trong 1..M */
        }
        for (b = 0; b < nb; ++b) {
            int64_t pg = pa_ld_idx(c->bt, s * c->bts[0] + b * c->bts[1]);

            if (pg < 0 || pg >= c->n_page) {
                return MLL_E_PAGE; /* kể cả sentinel -1 */
            }
            c->pc[s * c->n_blk + b] = (int32_t)pg;
        }
    }
    return MLL_OK;
}

/*
 * Bước 14: (seq, L) của token i đọc từ tk của ws, mỗi giá trị đúng một lần qua volatile vào biến
 * cục bộ; biến đó vừa được kiểm lại miền của bước 13 vừa được dùng (lượt dùng bản chụp chỉ
 * số trong ws). Ngoài miền thì trả 0, trước mọi lần ghi out của token i; pa_run dừng và trả
 * MLL_E_ALIAS_PHYS (chỉ đạt khi bên gọi vi phạm). n_slot < 1 không đạt được khi L đã
 * qua kiểm (1 <= L <= M * T kéo theo T >= 1); giữ để chặn phép chia. Trả 1 kèm nb = ceil(L / T),
 * trong 1..M vì 1 <= L <= M * T.
 */
static int pa_tok_get(const pa_ctx *c, int64_t i, int64_t *seq_out, int64_t *len_out,
                      int64_t *nb_out) {
    const volatile int32_t *p = c->tk + 2 * i;
    int64_t seq = (int64_t)p[0];
    int64_t len = (int64_t)p[1];

    if (seq < 0 || seq >= c->n_seq || len < 1 || len > c->n_ctx || c->n_slot < 1) {
        return 0;
    }
    *seq_out = seq;
    *len_out = len;
    *nb_out = (len - 1) / c->n_slot + 1;
    return 1;
}

/* ---- Tính (bước 14; công thức 0-5 của paged_attention.h, mỗi phép một câu lệnh) ---- */

/*
 * Một (token i, đầu h), f32, bf16, f16. Trang lấy từ pc của ws (pa_page_get) ở lượt 1 và lượt 4,
 * không đọc lại block_table. out[i, h, :] chỉ được ghi ở lượt 5, sau cả hai lượt đọc pc, và lượt 5
 * không có đường lỗi: trả 1 khi đã ghi đủ D phần tử; trả 0 khi pa_page_get trả 0, khi đó out[i, h, :]
 * chưa bị ghi byte nào (pa_run trả MLL_E_ALIAS_PHYS). Offset đọc kv_cache nằm trong khoảng của bước 8
 * vì pg < P, sl < T, g < Hkv, d < D; offset q, out vì i < N, h < Hq, d < D; chỉ số ws nằm trong need
 * byte vì j < L <= M * T và d < D. Tổng ns của nb khối bằng L (bước 13 đã kiểm). v != v là phép thử
 * NaN (fast-math đã bị chặn ở trên). dtype được chốt một lần tại đầu hàm (dt và con trỏ typed
 * q32/q16/kv32/kv16/o32/o16 dựng từ c->q, c->kv, c->out; mỗi con trỏ chỉ được dereference ở nhánh
 * dtype tương ứng): vòng trong không còn rẽ nhánh theo dtype ở mỗi phần tử đọc/ghi.
 * Nhánh theo dt nằm ngoài vòng d trong nhất: bước 0 và 5 bao trọn vòng, bước 1 và 4 đặt ngay trước
 * vòng d trong thân vòng sl. dt ngoài {f32, bf16} là f16 (bước 3 đã chặn các dtype khác và pa_run
 * chỉ gọi hàm này khi dtype khác f64). Thứ tự vòng, thứ tự cộng và phép chuyển bf16/f16 giữ nguyên
 * từng câu lệnh nên kết quả bit-identical.
 */
int mll_pa_head_f32(const pa_ctx *c, int64_t i, int64_t h, int64_t seq, int64_t len, int64_t nb,
                    float sc) {
    float *sv = (float *)c->ws; /* s_j (lượt 1-2), rồi e_j (lượt 3-4) */
    float *rv = sv + c->n_ctx;  /* r_d (lượt 0-1), rồi a_d (lượt 4-5) */
    const int32_t dt = c->dtype; /* chốt dtype một lần cho cả hàm này (bước 2-3 đã kiểm) */
    const float *q32 = (const float *)c->q;
    const uint16_t *q16 = (const uint16_t *)c->q;
    const float *kv32 = (const float *)c->kv;
    const uint16_t *kv16 = (const uint16_t *)c->kv;
    float *o32 = (float *)c->out;
    uint16_t *o16 = (uint16_t *)c->out;
    int64_t gk = (h / c->n_grp) * c->kvs[3];
    int64_t qo = i * c->qs[0] + h * c->qs[1];
    int64_t oo = i * c->os[0] + h * c->os[1];
    int64_t b;
    int64_t j;
    int64_t d;
    float m;
    float z;

    /* 0 */
    if (dt == MLL_F32) {
        for (d = 0; d < c->n_dim; ++d) {
            rv[d] = q32[qo + d * c->qs[2]];
        }
    } else if (dt == MLL_BF16) {
        for (d = 0; d < c->n_dim; ++d) {
            rv[d] = mll_bf16_to_f32(q16[qo + d * c->qs[2]]);
        }
    } else { /* f16: các dtype khác đã bị chặn ở bước 3 */
        for (d = 0; d < c->n_dim; ++d) {
            rv[d] = mll_f16_to_f32(q16[qo + d * c->qs[2]]);
        }
    }
    /* 1 */
    j = 0;
    for (b = 0; b < nb; ++b) {
        int64_t pg = 0;
        int64_t ns;
        int64_t sl;

        if (!pa_page_get(c, seq, b, &pg)) {
            return 0; /* out[i, h, :] chưa ghi; chỉ đạt khi ws bị ghi từ ngoài */
        }
        ns = len - j;
        if (ns > c->n_slot) {
            ns = c->n_slot;
        }
        for (sl = 0; sl < ns; ++sl) {
            int64_t ko = pg * c->kvs[0] + sl * c->kvs[2] + gk;
            float t = 0.0f;
            float s;

            if (dt == MLL_F32) {
                for (d = 0; d < c->n_dim; ++d) {
                    float k = kv32[ko + d * c->kvs[4]];
                    float p = rv[d] * k;
                    t = t + p;
                }
            } else if (dt == MLL_BF16) {
                for (d = 0; d < c->n_dim; ++d) {
                    float k = mll_bf16_to_f32(kv16[ko + d * c->kvs[4]]);
                    float p = rv[d] * k;
                    t = t + p;
                }
            } else { /* f16 */
                for (d = 0; d < c->n_dim; ++d) {
                    float k = mll_f16_to_f32(kv16[ko + d * c->kvs[4]]);
                    float p = rv[d] * k;
                    t = t + p;
                }
            }
            s = sc * t;
            sv[j] = s;
            ++j;
        }
    }
    /* 2 */
    m = sv[0];
    for (j = 1; j < len; ++j) {
        float v = sv[j];
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) {
            m = v;
        }
    }
    /* 3 */
    z = 0.0f;
    for (j = 0; j < len; ++j) {
        float u = sv[j] - m;
        float e = expf(u);
        sv[j] = e;
        z = z + e;
    }
    /* 4 */
    for (d = 0; d < c->n_dim; ++d) {
        rv[d] = 0.0f;
    }
    j = 0;
    for (b = 0; b < nb; ++b) {
        int64_t pg = 0;
        int64_t ns;
        int64_t sl;

        if (!pa_page_get(c, seq, b, &pg)) {
            return 0; /* out[i, h, :] chưa ghi; chỉ đạt khi ws bị ghi từ ngoài */
        }
        ns = len - j;
        if (ns > c->n_slot) {
            ns = c->n_slot;
        }
        for (sl = 0; sl < ns; ++sl) {
            int64_t vo = pg * c->kvs[0] + c->kvs[1] + sl * c->kvs[2] + gk;
            float e = sv[j];

            if (dt == MLL_F32) {
                for (d = 0; d < c->n_dim; ++d) {
                    float v = kv32[vo + d * c->kvs[4]];
                    float w = e * v;
                    float a = rv[d] + w;
                    rv[d] = a;
                }
            } else if (dt == MLL_BF16) {
                for (d = 0; d < c->n_dim; ++d) {
                    float v = mll_bf16_to_f32(kv16[vo + d * c->kvs[4]]);
                    float w = e * v;
                    float a = rv[d] + w;
                    rv[d] = a;
                }
            } else { /* f16 */
                for (d = 0; d < c->n_dim; ++d) {
                    float v = mll_f16_to_f32(kv16[vo + d * c->kvs[4]]);
                    float w = e * v;
                    float a = rv[d] + w;
                    rv[d] = a;
                }
            }
            ++j;
        }
    }
    /* 5: lần ghi out duy nhất, sau cả hai lượt đọc pc; không có đường lỗi. */
    if (dt == MLL_F32) {
        for (d = 0; d < c->n_dim; ++d) {
            float y = rv[d] / z;
            o32[oo + d * c->os[2]] = y;
        }
    } else if (dt == MLL_BF16) {
        for (d = 0; d < c->n_dim; ++d) {
            float y = rv[d] / z;
            o16[oo + d * c->os[2]] = mll_f32_to_bf16(y);
        }
    } else { /* f16 */
        for (d = 0; d < c->n_dim; ++d) {
            float y = rv[d] / z;
            o16[oo + d * c->os[2]] = mll_f32_to_f16(y);
        }
    }
    return 1;
}

/* Một (token i, đầu h), f64: như mll_pa_head_f32 với double, exp thay expf; cùng quy ước trả 1 hoặc 0. */
static int pa_head_f64(const pa_ctx *c, int64_t i, int64_t h, int64_t seq, int64_t len,
                       int64_t nb, double sc) {
    double *sv = (double *)c->ws; /* s_j (lượt 1-2), rồi e_j (lượt 3-4) */
    double *rv = sv + c->n_ctx;   /* r_d (lượt 0-1), rồi a_d (lượt 4-5) */
    const double *qd = (const double *)c->q;
    const double *kd = (const double *)c->kv;
    double *od = (double *)c->out;
    int64_t gk = (h / c->n_grp) * c->kvs[3];
    int64_t qo = i * c->qs[0] + h * c->qs[1];
    int64_t oo = i * c->os[0] + h * c->os[1];
    int64_t b;
    int64_t j;
    int64_t d;
    double m;
    double z;

    /* 0 */
    for (d = 0; d < c->n_dim; ++d) {
        rv[d] = qd[qo + d * c->qs[2]];
    }
    /* 1 */
    j = 0;
    for (b = 0; b < nb; ++b) {
        int64_t pg = 0;
        int64_t ns;
        int64_t sl;

        if (!pa_page_get(c, seq, b, &pg)) {
            return 0; /* out[i, h, :] chưa ghi; chỉ đạt khi ws bị ghi từ ngoài */
        }
        ns = len - j;
        if (ns > c->n_slot) {
            ns = c->n_slot;
        }
        for (sl = 0; sl < ns; ++sl) {
            int64_t ko = pg * c->kvs[0] + sl * c->kvs[2] + gk;
            double t = 0.0;
            double s;

            for (d = 0; d < c->n_dim; ++d) {
                double k = kd[ko + d * c->kvs[4]];
                double p = rv[d] * k;
                t = t + p;
            }
            s = sc * t;
            sv[j] = s;
            ++j;
        }
    }
    /* 2 */
    m = sv[0];
    for (j = 1; j < len; ++j) {
        double v = sv[j];
        if (v != v) {
            m = v;
            break;
        }
        if (v > m) {
            m = v;
        }
    }
    /* 3 */
    z = 0.0;
    for (j = 0; j < len; ++j) {
        double u = sv[j] - m;
        double e = exp(u);
        sv[j] = e;
        z = z + e;
    }
    /* 4 */
    for (d = 0; d < c->n_dim; ++d) {
        rv[d] = 0.0;
    }
    j = 0;
    for (b = 0; b < nb; ++b) {
        int64_t pg = 0;
        int64_t ns;
        int64_t sl;

        if (!pa_page_get(c, seq, b, &pg)) {
            return 0; /* out[i, h, :] chưa ghi; chỉ đạt khi ws bị ghi từ ngoài */
        }
        ns = len - j;
        if (ns > c->n_slot) {
            ns = c->n_slot;
        }
        for (sl = 0; sl < ns; ++sl) {
            int64_t vo = pg * c->kvs[0] + c->kvs[1] + sl * c->kvs[2] + gk;
            double e = sv[j];

            for (d = 0; d < c->n_dim; ++d) {
                double v = kd[vo + d * c->kvs[4]];
                double w = e * v;
                double a = rv[d] + w;
                rv[d] = a;
            }
            ++j;
        }
    }
    /* 5: lần ghi out duy nhất, sau cả hai lượt đọc pc; không có đường lỗi. */
    for (d = 0; d < c->n_dim; ++d) {
        double y = rv[d] / z;
        od[oo + d * c->os[2]] = y;
    }
    return 1;
}

/*
 * Bước 14: tính và ghi, token tăng dần, trong mỗi token đầu tăng dần; không kiểm INVARIANT (mọi kiểm
 * phòng thủ xong ở bước 1-13), không đọc lại tok_seq, ctx_len, block_table. Đường lỗi duy nhất:
 * pa_tok_get hay pa_head_* trả 0 (giá trị của tk hay pc trong ws ra ngoài miền của bước 13, chỉ đạt
 * khi bên gọi vi phạm) → dừng ngay, trả MLL_E_ALIAS_PHYS (X-0230;, ngoại lệ
 * paged_attention bước 14). Khi đó mọi (i, h) trước theo thứ tự ghi đã ghi đủ D phần tử; (i, h) đang
 * xét và mọi (i, h) sau chưa bị ghi; không ghi ngoài out và need byte đầu của ws. scale đổi sang
 * float đúng một lần; bước 4 bảo đảm scale là NaN, ±inf hoặc |scale| <= FLT_MAX với f32,
 * bf16, f16 nên phép đổi không ra ngoài miền.
 */
static mll_status pa_run(const pa_ctx *c, double scale, pa_head32_fn head32) {
    float sc32 = 0.0f;
    int64_t i;

    if (c->dtype != MLL_F64) {
        sc32 = (float)scale;
    }
    for (i = 0; i < c->n_tok; ++i) {
        int64_t seq = 0;
        int64_t len = 0;
        int64_t nb = 0;
        int64_t h;

        if (!pa_tok_get(c, i, &seq, &len, &nb)) {
            return MLL_E_ALIAS_PHYS; /* token i..N-1 chưa ghi */
        }
        for (h = 0; h < c->n_qh; ++h) {
            int done;

            if (c->dtype == MLL_F64) {
                done = pa_head_f64(c, i, h, seq, len, nb, scale);
            } else {
                done = head32(c, i, h, seq, len, nb, sc32);
            }
            if (!done) {
                return MLL_E_ALIAS_PHYS; /* (i, h) và mọi (i, h) sau chưa ghi */
            }
        }
    }
    return MLL_OK;
}

/* ---- Kiểm ---- */

/* Bước 1: descriptor NULL → MLL_E_ARG; chép vào bản chụp rồi kiểm cấu trúc trên bản chụp. */
static mll_status pa_take(mll_tensor *dst, const mll_tensor *src) {
    if (src == NULL) {
        return MLL_E_ARG;
    }
    *dst = *src;
    return mll_tensor_check(dst);
}

/* Bước 3: 4 dtype số thực. */
static int pa_supported(int32_t dtype) {
    if (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) {
        return 1;
    }
    return 0;
}

/* Bước 2: out, q, kv_cache cùng dtype; block_table, tok_seq, ctx_len là i32. 1 khi đạt. */
static int pa_dtype_ok(const pa_snap *s) {
    if (s->q.dtype != s->out.dtype || s->kv.dtype != s->out.dtype) {
        return 0;
    }
    if (s->bt.dtype != MLL_I32 || s->ts.dtype != MLL_I32 || s->cl.dtype != MLL_I32) {
        return 0;
    }
    return 1;
}

/* Bước 1-3, dùng chung cho mll_paged_attention_workspace và kernel. */
static mll_status pa_head(pa_snap *s, const mll_tensor *out, const mll_tensor *q,
                          const mll_tensor *kv_cache, const mll_tensor *block_table,
                          const mll_tensor *tok_seq, const mll_tensor *ctx_len) {
    mll_status st;

    /* 1: theo thứ tự tham số. */
    st = pa_take(&s->out, out);
    if (st != MLL_OK) {
        return st;
    }
    st = pa_take(&s->q, q);
    if (st != MLL_OK) {
        return st;
    }
    st = pa_take(&s->kv, kv_cache);
    if (st != MLL_OK) {
        return st;
    }
    st = pa_take(&s->bt, block_table);
    if (st != MLL_OK) {
        return st;
    }
    st = pa_take(&s->ts, tok_seq);
    if (st != MLL_OK) {
        return st;
    }
    st = pa_take(&s->cl, ctx_len);
    if (st != MLL_OK) {
        return st;
    }
    /* 2: mọi MLL_E_DTYPE trước MLL_E_UNSUPPORTED. */
    if (!pa_dtype_ok(s)) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    if (!pa_supported(s->out.dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    return MLL_OK;
}

/*
 * Bước 4: với kiểu tính float, scale hữu hạn và
 * |scale| > FLT_MAX là sai, vì đổi giá trị đó sang float là hành vi không xác định (C11);
 * ±inf và NaN hợp lệ. Thử NaN bằng != rồi ±inf bằng so với DBL_MAX, nên không có phép so thứ tự nào
 * trên NaN. Hàm này không đổi kiểu scale.
 */
static int pa_scale_ok(int32_t dtype, double scale) {
    if (dtype == MLL_F64) {
        return 1;
    }
    if (scale != scale) {
        return 1; /* NaN */
    }
    if (scale > DBL_MAX || scale < -DBL_MAX) {
        return 1; /* +inf, -inf */
    }
    return (scale <= (double)FLT_MAX && scale >= -(double)FLT_MAX) ? 1 : 0;
}

/*
 * Bước 5: out, q [N, Hq, D]; kv_cache [P, 2, T, Hkv, D]; block_table [B, M]; tok_seq, ctx_len [N].
 * Hkv >= 1 được kiểm trước phép lấy dư Hq % Hkv. Shape không âm (bước 1). M * T tính bằng int64_t
 * (kiểm tràn int64_t trước khi nhân); M * T > INT32_MAX → MLL_E_SHAPE, mã g1 dùng khi span · elem
 * tràn (mll_tensor_byte_range), trước mọi truy cập bộ nhớ: ctx_len là i32 nên L <= INT32_MAX.
 */
static mll_status pa_check_shape(const pa_snap *s) {
    int64_t mt;

    if (s->out.ndim != 3 || s->q.ndim != 3 || s->kv.ndim != 5 || s->bt.ndim != 2 ||
        s->ts.ndim != 1 || s->cl.ndim != 1) {
        return MLL_E_SHAPE;
    }
    if (s->kv.shape[2] != 0 && s->bt.shape[1] > INT64_MAX / s->kv.shape[2]) {
        return MLL_E_SHAPE;
    }
    mt = s->bt.shape[1] * s->kv.shape[2];
    if (mt > (int64_t)INT32_MAX) {
        return MLL_E_SHAPE;
    }
    if (s->q.shape[0] != s->out.shape[0] || s->q.shape[1] != s->out.shape[1] ||
        s->q.shape[2] != s->out.shape[2]) {
        return MLL_E_SHAPE;
    }
    if (s->kv.shape[1] != 2 || s->kv.shape[4] != s->out.shape[2]) {
        return MLL_E_SHAPE;
    }
    if (s->kv.shape[3] < 1 || s->out.shape[1] % s->kv.shape[3] != 0) {
        return MLL_E_SHAPE;
    }
    if (s->ts.shape[0] != s->out.shape[0] || s->cl.shape[0] != s->out.shape[0]) {
        return MLL_E_SHAPE;
    }
    return MLL_OK;
}

/* Bước 7: 1 khi tensor không rỗng mà data NULL. */
static int pa_null_data(const mll_tensor *t) {
    return (t->data == NULL && !mll_tensor_is_empty(t)) ? 1 : 0;
}

/* Bước 10: chép pkw_check_dst_layout của paged_kv_write.c (stride 0, điều kiện lồng nhau). */
static mll_status pa_check_dst_layout(const mll_tensor *t) {
    int64_t st[MLL_MAX_DIMS];
    int64_t sh[MLL_MAX_DIMS];
    int64_t reach = 0;
    int32_t n = 0;
    int32_t i;

    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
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
        /* reach <= span - 1 đã kiểm ở bước 8 (out không rỗng); giữ để không tràn số có dấu. */
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Bước 11: data căn theo kích thước phần tử. */
static int pa_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/*
 * Bước 12 và mll_paged_attention_workspace: bố cục ws vào *l; acc = 8 (f64) hoặc 4 (f32, bf16,
 * f16). Trả 1 khi đạt; 0 khi có số âm hoặc một phép tràn int64_t; mỗi phép được kiểm trước khi tính:
 * M * T, + D, * acc, 8 * N, 4 * B, B * M, 4 * B * M và ba phép cộng offset.
 */
static int pa_need(const pa_snap *s, pa_lay *l) {
    int64_t acc = (s->out.dtype == MLL_F64) ? (int64_t)sizeof(double) : (int64_t)sizeof(float);
    int64_t n_blk = s->bt.shape[1];
    int64_t n_slot = s->kv.shape[2];
    int64_t n_dim = s->out.shape[2];
    int64_t n_tok = s->out.shape[0];
    int64_t n_seq = s->bt.shape[0];
    int64_t mt;
    int64_t cnt;
    int64_t sc;
    int64_t tk;
    int64_t nb;
    int64_t bm;
    int64_t pc;

    memset(l, 0, sizeof *l);
    if (n_blk < 0 || n_slot < 0 || n_dim < 0 || n_tok < 0 || n_seq < 0) {
        return 0;
    }
    if (n_slot != 0 && n_blk > INT64_MAX / n_slot) {
        return 0;
    }
    mt = n_blk * n_slot;
    if (n_dim > INT64_MAX - mt) {
        return 0;
    }
    cnt = mt + n_dim;
    if (cnt > INT64_MAX / acc) {
        return 0;
    }
    sc = cnt * acc;
    if (n_tok > INT64_MAX / 8 || n_seq > INT64_MAX / 4) {
        return 0;
    }
    tk = 8 * n_tok;
    nb = 4 * n_seq;
    if (n_blk != 0 && n_seq > INT64_MAX / n_blk) {
        return 0;
    }
    bm = n_seq * n_blk;
    if (bm > INT64_MAX / 4) {
        return 0;
    }
    pc = 4 * bm;
    if (tk > INT64_MAX - sc || nb > INT64_MAX - (sc + tk) || pc > INT64_MAX - (sc + tk + nb)) {
        return 0;
    }
    l->n_ctx = mt;
    l->off_tk = (size_t)sc;
    l->off_nb = (size_t)(sc + tk);
    l->off_pc = (size_t)(sc + tk + nb);
    l->need = (size_t)(sc + tk + nb + pc);
    return 1;
}

/*
 * Bước 13, đầu pre-pass: dựng ngữ cảnh từ bản chụp. Kiểm lại bất biến của bước 2, 3, 5, 6 và 12
 * (phòng thủ): sai thì MLL_E_INVARIANT, chưa ghi gì.
 */
static mll_status pa_make_ctx(pa_ctx *c, const pa_snap *s, void *ws, const pa_lay *l) {
    pa_lay chk;
    int32_t k;

    memset(c, 0, sizeof *c);
    if (!pa_dtype_ok(s) || !pa_supported(s->out.dtype)) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 2, 3 */
    }
    if (pa_check_shape(s) != MLL_OK) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 5 */
    }
    if (s->out.shape[0] < 1 || s->out.shape[1] < 1 || s->out.shape[2] < 1) {
        return MLL_E_INVARIANT; /* numel(out) = 0 đã trả ở bước 6 */
    }
    if (!pa_need(s, &chk) || chk.n_ctx != l->n_ctx || chk.off_tk != l->off_tk ||
        chk.off_nb != l->off_nb || chk.off_pc != l->off_pc || chk.need != l->need ||
        l->need == 0u || ws == NULL) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 12 */
    }
    if (s->kv.shape[3] < 1 || s->out.shape[1] % s->kv.shape[3] != 0) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 5; giữ ngay trước phép chia */
    }
    c->dtype = s->out.dtype;
    c->n_tok = s->out.shape[0];
    c->n_qh = s->out.shape[1];
    c->n_dim = s->out.shape[2];
    c->n_kvh = s->kv.shape[3];
    c->n_grp = c->n_qh / c->n_kvh; /* >= 1 vì Hq >= 1 và Hkv chia hết Hq */
    c->n_page = s->kv.shape[0];
    c->n_slot = s->kv.shape[2];
    c->n_seq = s->bt.shape[0];
    c->n_blk = s->bt.shape[1];
    c->n_ctx = l->n_ctx;
    for (k = 0; k < 3; ++k) {
        c->os[k] = s->out.stride[k];
        c->qs[k] = s->q.stride[k];
    }
    for (k = 0; k < 5; ++k) {
        c->kvs[k] = s->kv.stride[k];
    }
    c->bts[0] = s->bt.stride[0];
    c->bts[1] = s->bt.stride[1];
    c->tss = s->ts.stride[0];
    c->cls = s->cl.stride[0];
    c->out = s->out.data;
    c->q = s->q.data;
    c->kv = s->kv.data;
    c->bt = (const int32_t *)s->bt.data;
    c->ts = (const int32_t *)s->ts.data;
    c->cl = (const int32_t *)s->cl.data;
    c->ws = ws;
    /* off_tk, off_nb, off_pc là bội 4 ((M * T + D) * acc với acc 4 hoặc 8): căn đủ cho int32_t. */
    c->tk = (int32_t *)(void *)((uint8_t *)ws + l->off_tk);
    c->nbm = (int32_t *)(void *)((uint8_t *)ws + l->off_nb);
    c->pc = (int32_t *)(void *)((uint8_t *)ws + l->off_pc);
    return MLL_OK;
}

/* Thân của hai làn. Thứ tự kiểm đúng như paged_attention.h. */
mll_status mll_pa_exec(const mll_tensor *out, const mll_tensor *q, const mll_tensor *kv_cache,
                       const mll_tensor *block_table, const mll_tensor *tok_seq,
                       const mll_tensor *ctx_len, double scale, void *ws, size_t ws_bytes,
                       pa_head32_fn head32) {
    pa_snap s;
    pa_ctx c;
    pa_lay lay;
    const mll_tensor *all[PA_NT] = {&s.out, &s.q, &s.kv, &s.bt, &s.ts, &s.cl};
    uintptr_t lo[PA_NT];
    uintptr_t hi[PA_NT];
    size_t need = 0u;
    mll_status st;
    int32_t j;

    memset(&s, 0, sizeof s);
    memset(&c, 0, sizeof c);
    memset(&lay, 0, sizeof lay);
    for (j = 0; j < PA_NT; ++j) {
        lo[j] = 0u;
        hi[j] = 0u;
    }
    /* 1-3 */
    st = pa_head(&s, out, q, kv_cache, block_table, tok_seq, ctx_len);
    if (st != MLL_OK) {
        return st;
    }
    /* 4 */
    if (!pa_scale_ok(s.out.dtype, scale)) {
        return MLL_E_ARG;
    }
    /* 5 */
    st = pa_check_shape(&s);
    if (st != MLL_OK) {
        return st;
    }
    /* 6: out rỗng thì không đọc, không ghi gì. */
    if (mll_tensor_is_empty(&s.out)) {
        return MLL_OK;
    }
    /* 7 */
    for (j = 0; j < PA_NT; ++j) {
        if (pa_null_data(all[j])) {
            return MLL_E_ARG;
        }
    }
    /* 8 */
    for (j = 0; j < PA_NT; ++j) {
        st = mll_tensor_byte_range(all[j], &lo[j], &hi[j]);
        if (st != MLL_OK) {
            return st;
        }
    }
    /* 9: kể cả trùng nhau; các input được giao nhau. */
    for (j = 1; j < PA_NT; ++j) {
        if (mll_ranges_overlap(lo[0], hi[0], lo[j], hi[j])) {
            return MLL_E_ALIAS;
        }
    }
    /* 10: out không rỗng (bước 6). */
    st = pa_check_dst_layout(&s.out);
    if (st != MLL_OK) {
        return st;
    }
    /* 11 */
    for (j = 0; j < PA_NT; ++j) {
        if (pa_misaligned(all[j])) {
            return MLL_E_LAYOUT;
        }
    }
    /* 12 */
    if (!pa_need(&s, &lay)) {
        return MLL_E_UNSUPPORTED;
    }
    need = lay.need;
    if (need > 0u) {
        uintptr_t wlo = (uintptr_t)ws;
        uintptr_t whi;

        if (ws == NULL || ws_bytes < need || wlo % (uintptr_t)MLL_WS_ALIGN != 0u ||
            need > UINTPTR_MAX - wlo) {
            return MLL_E_WORKSPACE;
        }
        whi = wlo + need;
        for (j = 0; j < PA_NT; ++j) {
            if (mll_ranges_overlap(wlo, whi, lo[j], hi[j])) {
                return MLL_E_ALIAS;
            }
        }
    }
    /* 13: pre-pass, mỗi chỉ số đọc đúng một lần, chép vào ws. */
    st = pa_make_ctx(&c, &s, ws, &lay);
    if (st != MLL_OK) {
        return st;
    }
    st = pa_scan_tok(&c);
    if (st != MLL_OK) {
        return st;
    }
    st = pa_scan_page(&c);
    if (st != MLL_OK) {
        return st;
    }
    /*
     * 14: tính và ghi. Đường lỗi duy nhất sau byte ghi đầu tiên là MLL_E_ALIAS_PHYS (bên gọi vi phạm
     *, xem pa_run); khi, giữ thì trả MLL_OK.
     */
    return pa_run(&c, scale, head32);
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_paged_attention_workspace(const mll_tensor *out, const mll_tensor *q,
                                             const mll_tensor *kv_cache,
                                             const mll_tensor *block_table,
                                             const mll_tensor *tok_seq,
                                             const mll_tensor *ctx_len) {
    pa_snap s;
    pa_lay lay;

    memset(&s, 0, sizeof s);
    memset(&lay, 0, sizeof lay);
    if (pa_head(&s, out, q, kv_cache, block_table, tok_seq, ctx_len) != MLL_OK) {
        return 0;
    }
    if (pa_check_shape(&s) != MLL_OK) {
        return 0;
    }
    if (mll_tensor_is_empty(&s.out)) {
        return 0;
    }
    if (!pa_need(&s, &lay)) {
        return 0;
    }
    return lay.need;
}

MLL_API mll_status mll_paged_attention(const mll_tensor *out, const mll_tensor *q,
                                       const mll_tensor *kv_cache, const mll_tensor *block_table,
                                       const mll_tensor *tok_seq, const mll_tensor *ctx_len,
                                       double scale, void *ws, size_t ws_bytes) {
    return mll_pa_exec(out, q, kv_cache, block_table, tok_seq, ctx_len, scale, ws, ws_bytes,
                       mll_pa_head_f32);
}

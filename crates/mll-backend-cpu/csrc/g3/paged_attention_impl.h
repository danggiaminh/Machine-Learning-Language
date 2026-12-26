/*
 * paged_attention_impl.h: phần dùng chung của hai làn paged_attention, chỉ cho
 * g3/paged_attention.c và fast/avx2/paged_attention.c. Hai làn chung mọi bước kiểm, ws và thân
 * f64; làn nhanh chỉ thay phép tính một (token, đầu) của f32, bf16, f16.
 */
#ifndef MLL_G3_PAGED_ATTENTION_IMPL_H
#define MLL_G3_PAGED_ATTENTION_IMPL_H

#include "paged_attention.h"

/* Ngữ cảnh quét và tính, dựng từ bản chụp ở bước 13. Stride theo phần tử. */
typedef struct pa_ctx {
    int32_t dtype;   /* dtype chung của out, q, kv_cache */
    int64_t n_tok;   /* N */
    int64_t n_qh;    /* Hq */
    int64_t n_kvh;   /* Hkv */
    int64_t n_grp;   /* G = Hq / Hkv */
    int64_t n_dim;   /* D */
    int64_t n_page;  /* P */
    int64_t n_slot;  /* T */
    int64_t n_seq;   /* B */
    int64_t n_blk;   /* M */
    int64_t n_ctx;   /* M * T: cận trên của L, số phần tử acc của đoạn đầu ws */
    int64_t os[3];   /* stride out */
    int64_t qs[3];   /* stride q */
    int64_t kvs[5];  /* stride kv_cache */
    int64_t bts[2];  /* stride block_table */
    int64_t tss;     /* stride tok_seq */
    int64_t cls;     /* stride ctx_len */
    void *out;
    const void *q;
    const void *kv;
    const int32_t *bt;
    const int32_t *ts;
    const int32_t *cl;
    void *ws;        /* need byte, căn MLL_WS_ALIGN; đoạn đầu: s_j/e_j rồi r_d/a_d */
    int32_t *tk;     /* bảng token trong ws: tk[2i] = seq, tk[2i + 1] = L (bước 13 ghi) */
    int32_t *nbm;    /* B phần tử trong ws: max ceil(L / T) trên các token của mỗi hàng */
    int32_t *pc;     /* bảng trang trong ws: pc[s * M + b], b < nbm[s] (bước 13 ghi) */
} pa_ctx;

/*
 * Bước 14: trang của khối b của hàng seq, đọc từ pc của ws đúng một lần qua volatile vào biến cục bộ.
 * seq < B và b < nb <= M (pa_tok_get) nên chỉ số trong B * M phần tử của pc. Trang ngoài [0, P) thì
 * trả 0; pa_head_* trả 0 trước khi ghi out[i, h, :] và pa_run trả MLL_E_ALIAS_PHYS .
 */
static inline int pa_page_get(const pa_ctx *c, int64_t seq, int64_t b, int64_t *pg_out) {
    const volatile int32_t *p = c->pc + (seq * c->n_blk + b);
    int64_t pg = (int64_t)*p;

    if (pg < 0 || pg >= c->n_page) {
        return 0;
    }
    *pg_out = pg;
    return 1;
}

/*
 * Tính và ghi out[i, h, :]. Trả 1 khi đã ghi đủ D phần tử; 0 khi một mục pc ra ngoài miền, khi đó
 * out[i, h, :] chưa bị ghi byte nào.
 */
typedef int (*pa_head32_fn)(const pa_ctx *c, int64_t i, int64_t h, int64_t seq, int64_t len,
                            int64_t nb, float sc);

/* Thân scalar của ref. */
int mll_pa_head_f32(const pa_ctx *c, int64_t i, int64_t h, int64_t seq, int64_t len, int64_t nb,
                    float sc);

mll_status mll_pa_exec(const mll_tensor *out, const mll_tensor *q, const mll_tensor *kv_cache,
                       const mll_tensor *block_table, const mll_tensor *tok_seq,
                       const mll_tensor *ctx_len, double scale, void *ws, size_t ws_bytes,
                       pa_head32_fn head32);

#endif /* MLL_G3_PAGED_ATTENTION_IMPL_H */

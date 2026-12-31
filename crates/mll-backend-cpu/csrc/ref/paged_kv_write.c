/*
 * paged_kv_write.c: mll_paged_kv_write. Phạm vi, thứ tự kiểm, mã lỗi, phân tích hỏng:
 * paged_kv_write.h. Helper kiểm layout và căn lề chép từ ref/embedding.c thành static ở đây.
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được.
 * Không gọi BLAS hay hàm thư viện toán: vòng lặp C thuần, chỉ chép bit.
 */
#include "paged_kv_write.h"

/* need là int64_t không âm, đổi sang size_t không mất giá trị (đích linux x86_64). */
_Static_assert(SIZE_MAX >= (uint64_t)INT64_MAX, "size_t must hold every non-negative int64_t");

/* Số tensor của một lời gọi: chỉ số 0 là kv_cache, 1..5 là input theo thứ tự tham số. */
#define PKW_NT 6

/* Bản chụp 6 descriptor, chép đúng một lần ở bước 1; mọi bước sau chỉ đọc bản chụp. */
typedef struct pkw_snap {
    mll_tensor kv;
    mll_tensor k;
    mll_tensor v;
    mll_tensor bt;
    mll_tensor ts;
    mll_tensor tp;
} pkw_snap;

/* Ngữ cảnh pre-pass và ghi, dựng từ bản chụp ở bước 11. Stride theo phần tử. */
typedef struct pkw_ctx {
    size_t es;       /* byte mỗi phần tử của kv_cache, k_new, v_new: 8, 4 hoặc 2 */
    int64_t n_tok;   /* N */
    int64_t n_head;  /* Hkv */
    int64_t n_dim;   /* D */
    int64_t n_page;  /* P */
    int64_t n_slot;  /* T */
    int64_t n_seq;   /* B */
    int64_t n_blk;   /* M */
    int64_t n_pt;    /* P * T, đã tính không tràn ở bước 10 */
    int64_t kvs[5];  /* stride kv_cache */
    int64_t ks[3];   /* stride k_new */
    int64_t vs[3];   /* stride v_new */
    int64_t bts[2];  /* stride block_table */
    int64_t tss;     /* stride tok_seq */
    int64_t tps;     /* stride tok_pos */
    void *kv;
    const void *k;
    const void *v;
    const int32_t *bt;
    const int32_t *ts;
    const int32_t *tp;
    uint8_t *bm;     /* bitmap, bm_bytes byte đầu của ws; NULL khi need = 0 */
    size_t bm_bytes; /* ceil(P * T / 8) */
    int64_t *uv;     /* u_i = pg * T + slot của token i (N phần tử), sau bitmap; NULL khi need = 0 */
} pkw_ctx;

/* Bố cục ws (bước 10 và _workspace; paged_kv_write.h, mục Workspace). Offset theo byte. */
typedef struct pkw_lay {
    int64_t pt;      /* P * T */
    size_t bm_bytes; /* ceil(P * T / 8) */
    size_t uv_off;   /* bm_bytes làm tròn lên bội 8: offset của mảng u */
    size_t need;     /* 0 khi P * T = 0; ngược lại uv_off + 8 * N */
} pkw_lay;

/*
 * ---- Một hàng: n phần tử, stride so (kv_cache), sx (k_new hoặc v_new) ----
 * Chép bit bằng kiểu số nguyên không dấu: không load/store số thực, NaN báo hiệu giữ nguyên.
 * kv_cache không giao k_new, v_new (bước 6) nên restrict trên đích là đúng; nguồn được tự chồng.
 */

static void pkw_row8(uint64_t *restrict o, const uint64_t *x, int64_t n, int64_t so, int64_t sx) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        o[i * so] = x[i * sx];
    }
}

static void pkw_row4(uint32_t *restrict o, const uint32_t *x, int64_t n, int64_t so, int64_t sx) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        o[i * so] = x[i * sx];
    }
}

static void pkw_row2(uint16_t *restrict o, const uint16_t *x, int64_t n, int64_t so, int64_t sx) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        o[i * so] = x[i * sx];
    }
}

/* Một hàng bắt đầu ở offset (phần tử) oo của kv_cache, ox của nguồn; chọn hàm theo es. */
static void pkw_row(size_t es, void *od, const void *xd, int64_t oo, int64_t ox, int64_t n,
                    int64_t so, int64_t sx) {
    switch (es) {
    case 8:
        pkw_row8((uint64_t *)od + oo, (const uint64_t *)xd + ox, n, so, sx);
        break;
    case 4:
        pkw_row4((uint32_t *)od + oo, (const uint32_t *)xd + ox, n, so, sx);
        break;
    case 2:
        pkw_row2((uint16_t *)od + oo, (const uint16_t *)xd + ox, n, so, sx);
        break;
    default:
        break; /* pkw_make_ctx đã chặn */
    }
}

/* ---- Kiểm ---- */

/* Bước 1: descriptor NULL → MLL_E_ARG; chép vào bản chụp rồi kiểm cấu trúc trên bản chụp. */
static mll_status pkw_take(mll_tensor *dst, const mll_tensor *src) {
    if (src == NULL) {
        return MLL_E_ARG;
    }
    *dst = *src;
    return mll_tensor_check(dst);
}

/* Bước 2: 4 dtype số thực. */
static int pkw_supported(int32_t dtype) {
    if (dtype == MLL_F64 || dtype == MLL_F32 || dtype == MLL_BF16 || dtype == MLL_F16) {
        return 1;
    }
    return 0;
}

/* Bước 3: kv_cache [P, 2, T, Hkv, D]; k_new, v_new [N, Hkv, D]; block_table [B, M]; tok_* [N]. */
static mll_status pkw_check_shape(const pkw_snap *s) {
    if (s->kv.ndim != 5 || s->k.ndim != 3 || s->v.ndim != 3 || s->bt.ndim != 2 ||
        s->ts.ndim != 1 || s->tp.ndim != 1) {
        return MLL_E_SHAPE;
    }
    if (s->kv.shape[1] != 2) {
        return MLL_E_SHAPE;
    }
    if (s->v.shape[0] != s->k.shape[0] || s->v.shape[1] != s->k.shape[1] ||
        s->v.shape[2] != s->k.shape[2]) {
        return MLL_E_SHAPE;
    }
    if (s->k.shape[1] != s->kv.shape[3] || s->k.shape[2] != s->kv.shape[4]) {
        return MLL_E_SHAPE;
    }
    if (s->ts.shape[0] != s->k.shape[0] || s->tp.shape[0] != s->k.shape[0]) {
        return MLL_E_SHAPE;
    }
    return MLL_OK;
}

/* Bước 1-3, dùng chung cho mll_paged_kv_write_workspace và kernel. */
static mll_status pkw_head(pkw_snap *s, const mll_tensor *kv_cache, const mll_tensor *k_new,
                           const mll_tensor *v_new, const mll_tensor *block_table,
                           const mll_tensor *tok_seq, const mll_tensor *tok_pos) {
    mll_status st;

    /* 1: theo thứ tự tham số. */
    st = pkw_take(&s->kv, kv_cache);
    if (st != MLL_OK) {
        return st;
    }
    st = pkw_take(&s->k, k_new);
    if (st != MLL_OK) {
        return st;
    }
    st = pkw_take(&s->v, v_new);
    if (st != MLL_OK) {
        return st;
    }
    st = pkw_take(&s->bt, block_table);
    if (st != MLL_OK) {
        return st;
    }
    st = pkw_take(&s->ts, tok_seq);
    if (st != MLL_OK) {
        return st;
    }
    st = pkw_take(&s->tp, tok_pos);
    if (st != MLL_OK) {
        return st;
    }
    /* 2: mọi MLL_E_DTYPE trước MLL_E_UNSUPPORTED. */
    if (s->k.dtype != s->kv.dtype || s->v.dtype != s->kv.dtype) {
        return MLL_E_DTYPE;
    }
    if (s->bt.dtype != MLL_I32 || s->ts.dtype != MLL_I32 || s->tp.dtype != MLL_I32) {
        return MLL_E_DTYPE;
    }
    if (!pkw_supported(s->kv.dtype)) {
        return MLL_E_UNSUPPORTED;
    }
    /* 3 */
    return pkw_check_shape(s);
}

/* Bước 4: 1 khi tensor không rỗng mà data NULL. */
static int pkw_null_data(const mll_tensor *t) {
    return (t->data == NULL && !mll_tensor_is_empty(t)) ? 1 : 0;
}

/* Bước 7: chép em_check_dst_layout của embedding.c (stride 0, điều kiện lồng nhau). */
static mll_status pkw_check_dst_layout(const mll_tensor *t) {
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
        /* reach <= span - 1 đã kiểm ở bước 5 (chỉ gọi khi kv_cache không rỗng); giữ để không tràn. */
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Bước 8: data căn theo kích thước phần tử. */
static int pkw_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/*
 * Bố cục ws vào *l (bước 10 và _workspace; chỉ gọi khi numel(k_new) > 0). Trả 1 khi đạt; 0 khi P,
 * T hoặc N âm, hoặc một phép tràn int64_t (P * T; uv_off + 8 * N), mỗi phép kiểm trước khi tính.
 * P * T = 0 cho need = 0: không có slot nào, bước 11 trả MLL_E_PAGE trước khi đọc chỉ số nào, không
 * chạm ws. bm <= INT64_MAX / 8 + 1 nên bm + 7 không tràn.
 */
static int pkw_need(int64_t n_page, int64_t n_slot, int64_t n_tok, pkw_lay *l) {
    int64_t pt;
    int64_t bm;
    int64_t off;

    l->pt = 0;
    l->bm_bytes = 0u;
    l->uv_off = 0u;
    l->need = 0u;
    if (n_page < 0 || n_slot < 0 || n_tok < 0) {
        return 0;
    }
    if (n_slot != 0 && n_page > INT64_MAX / n_slot) {
        return 0;
    }
    pt = n_page * n_slot;
    if (pt == 0) {
        return 1;
    }
    bm = pt / 8 + ((pt % 8 != 0) ? 1 : 0);
    off = (bm + 7) / 8 * 8;
    if (n_tok > (INT64_MAX - off) / 8) {
        return 0;
    }
    l->pt = pt;
    l->bm_bytes = (size_t)bm;
    l->uv_off = (size_t)off;
    l->need = (size_t)(off + 8 * n_tok);
    return 1;
}

/*
 * Bước 11, đầu pre-pass: dựng ngữ cảnh từ bản chụp. Kiểm lại bất biến của bước 2, 3, 9 và 10
 * (phòng thủ): sai thì MLL_E_INVARIANT, chưa ghi gì.
 */
static mll_status pkw_make_ctx(pkw_ctx *c, const pkw_snap *s, void *ws, const pkw_lay *l) {
    size_t es = mll_dtype_size(s->kv.dtype);
    pkw_lay chk;
    int32_t i;

    memset(c, 0, sizeof *c);
    if (pkw_check_shape(s) != MLL_OK) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 3 */
    }
    if (!pkw_supported(s->kv.dtype) || (es != 8u && es != 4u && es != 2u)) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 2 */
    }
    if (s->k.shape[0] < 1 || s->k.shape[1] < 1 || s->k.shape[2] < 1) {
        return MLL_E_INVARIANT; /* numel(k_new) = 0 đã trả ở bước 9 */
    }
    if (!pkw_need(s->kv.shape[0], s->kv.shape[2], s->k.shape[0], &chk) || chk.pt != l->pt ||
        chk.bm_bytes != l->bm_bytes || chk.uv_off != l->uv_off || chk.need != l->need ||
        (l->need > 0u && ws == NULL)) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 10 */
    }
    c->es = es;
    c->n_tok = s->k.shape[0];
    c->n_head = s->k.shape[1];
    c->n_dim = s->k.shape[2];
    c->n_page = s->kv.shape[0];
    c->n_slot = s->kv.shape[2];
    c->n_seq = s->bt.shape[0];
    c->n_blk = s->bt.shape[1];
    for (i = 0; i < 5; ++i) {
        c->kvs[i] = s->kv.stride[i];
    }
    for (i = 0; i < 3; ++i) {
        c->ks[i] = s->k.stride[i];
        c->vs[i] = s->v.stride[i];
    }
    c->bts[0] = s->bt.stride[0];
    c->bts[1] = s->bt.stride[1];
    c->tss = s->ts.stride[0];
    c->tps = s->tp.stride[0];
    c->kv = s->kv.data;
    c->k = s->k.data;
    c->v = s->v.data;
    c->bt = (const int32_t *)s->bt.data;
    c->ts = (const int32_t *)s->ts.data;
    c->tp = (const int32_t *)s->tp.data;
    c->n_pt = l->pt;
    c->bm = (l->need > 0u) ? (uint8_t *)ws : NULL;
    c->bm_bytes = l->bm_bytes;
    /* ws căn MLL_WS_ALIGN (bước 10), uv_off bội 8: mảng u căn 8 byte. */
    c->uv = (l->need > 0u) ? (int64_t *)(void *)((uint8_t *)ws + l->uv_off) : NULL;
    return MLL_OK;
}

/* ---- Pre-pass (bước 11, 12) và ghi (bước 13) ---- */

/*
 * Đọc một chỉ số i32 đúng một lần qua con trỏ volatile vào biến cục bộ: giá trị được kiểm và giá
 * trị được dùng là một, kể cả khi bên gọi vi phạm tiền điều kiện alias/luồng. off nằm trong khoảng byte đã kiểm ở
 * bước 5 vì bên gọi hàm này chỉ truyền chỉ số trong shape.
 */
static int64_t pkw_ld_idx(const int32_t *base, int64_t off) {
    const volatile int32_t *p = base + off;
    int32_t v = *p;
    return (int64_t)v;
}

/* Đọc phần tử i của mảng u trong ws đúng một lần qua con trỏ volatile (bước 12, 13). */
static int64_t pkw_ld_u(const int64_t *uv, int64_t i) {
    const volatile int64_t *p = uv + i;
    int64_t v = *p;
    return v;
}

/*
 * Token i → u = pg * T + slot (bước 11). tok_seq[i], tok_pos[i] và mục bảng trang, mỗi giá trị
 * đọc đúng một lần (pkw_ld_idx) vào biến cục bộ, kiểm miền, rồi chính biến đó được dùng. Mục bảng
 * trang chỉ được đọc khi seq < B và pos / T < M, nên block_table rỗng không bao giờ được đọc.
 * pg < P, slot < T nên u <= P * T - 1, không tràn vì P * T đã tính không tràn ở bước 10.
 * tok_seq, tok_pos ngoài miền (kể cả B = 0, M = 0) là giá trị dữ liệu chỉ số ngoài khoảng:
 * MLL_E_INDEX (D-0401). Mục bảng trang ngoài [0, P): MLL_E_PAGE. T >= 1 đã được
 * pkw_scan bảo đảm (P * T >= 1), nên T < 1 ở đây là kiểm phòng thủ trước phép chia.
 */
static mll_status pkw_resolve(const pkw_ctx *c, int64_t i, int64_t *u_out) {
    int64_t seq = pkw_ld_idx(c->ts, i * c->tss);
    int64_t pos = pkw_ld_idx(c->tp, i * c->tps);
    int64_t blk;
    int64_t pg;

    if (seq < 0 || seq >= c->n_seq) {
        return MLL_E_INDEX;
    }
    if (pos < 0) {
        return MLL_E_INDEX;
    }
    if (c->n_slot < 1) {
        return MLL_E_INVARIANT; /* pkw_scan đã trả MLL_E_PAGE khi P * T = 0 */
    }
    blk = pos / c->n_slot;
    if (blk >= c->n_blk) {
        return MLL_E_INDEX; /* gồm M = 0 */
    }
    pg = pkw_ld_idx(c->bt, seq * c->bts[0] + blk * c->bts[1]);
    if (pg < 0 || pg >= c->n_page) {
        return MLL_E_PAGE; /* kể cả sentinel -1 */
    }
    *u_out = pg * c->n_slot + pos % c->n_slot;
    return MLL_OK;
}

/*
 * Byte và mặt nạ của bit u trong bitmap. Trả 0 (phòng thủ) khi u ngoài [0, P * T) hoặc bitmap
 * không có byte đó; không đạt được với u của pkw_resolve vì P * T >= 1 kéo theo need >= 1.
 */
static int pkw_bit(const pkw_ctx *c, int64_t u, size_t *byte_out, uint8_t *mask_out) {
    if (c->bm == NULL || u < 0 || u >= c->n_pt || u / 8 >= (int64_t)c->bm_bytes) {
        return 0;
    }
    *byte_out = (size_t)(u / 8);
    *mask_out = (uint8_t)(1u << (unsigned)(u % 8));
    return 1;
}

/*
 * Bước 11: quét TOÀN BỘ N token theo thứ tự, trước byte ghi đầu tiên vào kv_cache. Bitmap đã
 * xóa; bit đã bật nghĩa là một token trước đó ghi cùng (pg, slot): MLL_E_PAGE. u của token i ghi
 * vào uv[i]; bước 12, 13 chỉ dùng mảng này, không đọc lại chỉ số. Gọi chỉ khi numel(k_new) > 0
 * (N >= 1): kv_cache rỗng (P * T = 0) thì không có (pg, slot) nào nhận được token, trả MLL_E_PAGE
 * trước khi đọc chỉ số nào (không trả MLL_OK; kiểm trước MLL_E_INDEX vì là điều kiện cấu trúc,
 * không phụ thuộc giá trị chỉ số, và tok_pos / T cần T >= 1). Ngoài ra mã do token lỗi đầu tiên quyết định (MLL_E_INDEX hay
 * MLL_E_PAGE).
 */
static mll_status pkw_scan(const pkw_ctx *c) {
    int64_t i;

    if (c->n_pt < 1) {
        return MLL_E_PAGE;
    }
    for (i = 0; i < c->n_tok; ++i) {
        int64_t u = 0;
        size_t q = 0u;
        uint8_t mask = 0u;
        mll_status st = pkw_resolve(c, i, &u);

        if (st != MLL_OK) {
            return st;
        }
        if (!pkw_bit(c, u, &q, &mask) || c->uv == NULL) {
            return MLL_E_INVARIANT;
        }
        if ((c->bm[q] & mask) != 0) {
            return MLL_E_PAGE;
        }
        c->bm[q] = (uint8_t)(c->bm[q] | mask);
        c->uv[i] = u;
    }
    return MLL_OK;
}

/*
 * Bước 12, vẫn trong pre-pass (kiểm phòng thủ, đặt trước byte ghi đầu tiên): đọc mỗi uv[i] đúng một lần, kiểm uv[i] trong [0, P * T) và bit của nó đang bật rồi
 * xóa bit. Sai → MLL_E_INVARIANT, kv_cache chưa đổi byte nào. Bước 11 bật mỗi bit nhiều nhất một
 * lần nên mỗi bit được xóa đúng một lần. Chỉ đạt được khi kernel có lỗi, hoặc bên gọi vi phạm
 * tiền điều kiện alias/luồng (ws bị ghi từ ngoài trong lúc gọi).
 */
static mll_status pkw_verify(const pkw_ctx *c) {
    int64_t i;

    if (c->n_slot < 1 || c->n_pt < 1 || c->uv == NULL) {
        return MLL_E_INVARIANT; /* N >= 1 token đã qua bước 11 nên P * T >= 1 */
    }
    for (i = 0; i < c->n_tok; ++i) {
        int64_t u = pkw_ld_u(c->uv, i);
        size_t q = 0u;
        uint8_t mask = 0u;

        if (!pkw_bit(c, u, &q, &mask) || (c->bm[q] & mask) == 0) {
            return MLL_E_INVARIANT;
        }
        c->bm[q] = (uint8_t)(c->bm[q] & (uint8_t)(0xFFu ^ (unsigned)mask));
    }
    return MLL_OK;
}

/*
 * Bước 12b, vẫn trong pre-pass: mỗi trang mà lời gọi này ghi chỉ được có
 * đúng một mục block_table trỏ tới. Hai vị trí (sequence, khối) cùng một trang thì lời gọi sau đè dữ
 * liệu lời gọi trước mà bitmap của bước 11 (chỉ trong một lời gọi) không thấy. Trang không được ghi
 * ở lời gọi này được có nhiều mục (chỉ đọc); mục âm hoặc >= P không bị chối ở đây.
 *
 * Dùng lại bitmap đã sạch sau bước 12, một bit mỗi trang (bit pg; P <= P * T vì T >= 1 nên đủ byte).
 * D = số trang khác nhau trong u[]; đếm mục block_table trỏ vào trang đã đánh dấu. Mỗi trang được ghi
 * có ít nhất một mục (mục đã sinh u[i] ở bước 11), nên số mục > D khi và chỉ khi một trang được ghi
 * có từ hai mục: dừng ngay. Số mục < D sau cùng chỉ khi bảng đổi giữa bước 11 và đây (vi phạm tiền
 * điều kiện luồng):
 * MLL_E_INVARIANT. Chiều dài >= 2 có stride 0 lặp mọi mục dọc chiều đó nên trang được ghi nào cũng có
 * hai mục: MLL_E_PAGE ngay, không quét bảng khai cỡ tùy ý mà không có bộ nhớ đi kèm.
 * Chi phí O(N + B * M), không thêm ws, không đụng kv_cache.
 */
static mll_status pkw_page_unique(const pkw_ctx *c) {
    int64_t i;
    int64_t s;
    int64_t b;
    int64_t n_written = 0; /* D */
    int64_t n_mapped = 0;

    if (c->n_slot < 1 || c->uv == NULL) {
        return MLL_E_INVARIANT; /* bước 12 đã bảo đảm ngược lại */
    }
    if ((c->n_seq > 1 && c->bts[0] == 0) || (c->n_blk > 1 && c->bts[1] == 0)) {
        return MLL_E_PAGE;
    }
    for (i = 0; i < c->n_tok; ++i) {
        int64_t u = pkw_ld_u(c->uv, i);
        size_t q = 0u;
        uint8_t mask = 0u;

        if (u < 0 || u >= c->n_pt || !pkw_bit(c, u / c->n_slot, &q, &mask)) {
            return MLL_E_INVARIANT;
        }
        if ((c->bm[q] & mask) == 0) {
            c->bm[q] = (uint8_t)(c->bm[q] | mask);
            ++n_written;
        }
    }
    for (s = 0; s < c->n_seq; ++s) {
        for (b = 0; b < c->n_blk; ++b) {
            int64_t pg = pkw_ld_idx(c->bt, s * c->bts[0] + b * c->bts[1]);
            size_t q = 0u;
            uint8_t mask = 0u;

            if (pg < 0 || pg >= c->n_page) {
                continue;
            }
            if (!pkw_bit(c, pg, &q, &mask)) {
                return MLL_E_INVARIANT;
            }
            if ((c->bm[q] & mask) != 0 && ++n_mapped > n_written) {
                return MLL_E_PAGE;
            }
        }
    }
    return (n_mapped == n_written) ? MLL_OK : MLL_E_INVARIANT;
}

/*
 * Bước 13: ghi theo thứ tự token. uv[i] đọc đúng một lần vào biến cục bộ, rồi biến đó vừa được
 * kiểm vừa được dùng. Kiểm phòng thủ đầu hàm (bước 12 đã bảo đảm ngược lại): MLL_E_INVARIANT, chưa
 * ghi byte nào. uv[i] ngoài [0, P * T): dừng ngay, trả MLL_E_ALIAS_PHYS (X-0230), không bỏ qua
 * token rồi trả MLL_OK. Chỉ đạt được khi bên gọi vi phạm tiền điều kiện alias/luồng sau bước 12 (ws
 * chung trang vật lý với kv_cache nên lần ghi của token trước đè uv[i], hay tác nhân khác ghi ws);
 * khi đó token 0..i-1 đã được ghi, token i..N-1 không được ghi: ngoại lệ ghi một phần như bước 10
 * của cast. Offset ghi nằm
 * trong khoảng byte của kv_cache (bước 5) vì pg < P, slot < T, h < Hkv, d < D; offset đọc nằm trong
 * khoảng của k_new, v_new vì i < N.
 */
static mll_status pkw_write(const pkw_ctx *c) {
    int64_t i;

    if (c->uv == NULL || c->n_slot < 1) {
        return MLL_E_INVARIANT; /* bước 12 đã bảo đảm ngược lại */
    }
    for (i = 0; i < c->n_tok; ++i) {
        int64_t u = pkw_ld_u(c->uv, i);
        int64_t pg;
        int64_t slot;
        int64_t dk;
        int64_t dv;
        int64_t sk;
        int64_t sv;
        int64_t h;

        if (u < 0 || u >= c->n_pt) {
            return MLL_E_ALIAS_PHYS;
        }
        pg = u / c->n_slot;
        slot = u % c->n_slot;
        dk = pg * c->kvs[0] + slot * c->kvs[2];
        dv = dk + c->kvs[1];
        sk = i * c->ks[0];
        sv = i * c->vs[0];
        for (h = 0; h < c->n_head; ++h) {
            pkw_row(c->es, c->kv, c->k, dk + h * c->kvs[3], sk + h * c->ks[1], c->n_dim,
                    c->kvs[4], c->ks[2]);
            pkw_row(c->es, c->kv, c->v, dv + h * c->kvs[3], sv + h * c->vs[1], c->n_dim,
                    c->kvs[4], c->vs[2]);
        }
    }
    return MLL_OK;
}

/* Thân của mll_paged_kv_write. Thứ tự kiểm đúng như paged_kv_write.h. */
static mll_status pkw_exec(const mll_tensor *kv_cache, const mll_tensor *k_new,
                           const mll_tensor *v_new, const mll_tensor *block_table,
                           const mll_tensor *tok_seq, const mll_tensor *tok_pos, void *ws,
                           size_t ws_bytes) {
    pkw_snap s;
    pkw_ctx c;
    pkw_lay lay;
    const mll_tensor *all[PKW_NT] = {&s.kv, &s.k, &s.v, &s.bt, &s.ts, &s.tp};
    uintptr_t lo[PKW_NT];
    uintptr_t hi[PKW_NT];
    mll_status st;
    int32_t j;

    memset(&s, 0, sizeof s);
    memset(&c, 0, sizeof c);
    memset(&lay, 0, sizeof lay);
    for (j = 0; j < PKW_NT; ++j) {
        lo[j] = 0u;
        hi[j] = 0u;
    }
    /* 1-3 */
    st = pkw_head(&s, kv_cache, k_new, v_new, block_table, tok_seq, tok_pos);
    if (st != MLL_OK) {
        return st;
    }
    /* 4: kể cả khi numel(k_new) = 0 (cấu trúc được kiểm trước khi trả MLL_OK ở bước 9). */
    for (j = 0; j < PKW_NT; ++j) {
        if (pkw_null_data(all[j])) {
            return MLL_E_ARG;
        }
    }
    /* 5 */
    for (j = 0; j < PKW_NT; ++j) {
        st = mll_tensor_byte_range(all[j], &lo[j], &hi[j]);
        if (st != MLL_OK) {
            return st;
        }
    }
    /* 6: kể cả trùng nhau; các input được giao nhau. */
    for (j = 1; j < PKW_NT; ++j) {
        if (mll_ranges_overlap(lo[0], hi[0], lo[j], hi[j])) {
            return MLL_E_ALIAS;
        }
    }
    /*
     * 7: kv_cache rỗng thì không byte nào được ghi. Bỏ qua để không kiểm stride mà bước 5 chưa
     * kiểm (khoảng byte của tensor rỗng không xét stride).
     */
    if (!mll_tensor_is_empty(&s.kv)) {
        st = pkw_check_dst_layout(&s.kv);
        if (st != MLL_OK) {
            return st;
        }
    }
    /* 8 */
    for (j = 0; j < PKW_NT; ++j) {
        if (pkw_misaligned(all[j])) {
            return MLL_E_LAYOUT;
        }
    }
    /* 9: numel(k_new) = 0: không đọc data, không ghi, bỏ qua ws. */
    if (mll_tensor_is_empty(&s.k)) {
        return MLL_OK;
    }
    /* 10: need tràn (đạt được: N lớn với input stride 0) → MLL_E_UNSUPPORTED. */
    if (!pkw_need(s.kv.shape[0], s.kv.shape[2], s.k.shape[0], &lay)) {
        return MLL_E_UNSUPPORTED;
    }
    if (lay.need > 0u) {
        uintptr_t wlo = (uintptr_t)ws;
        uintptr_t whi;

        if (ws == NULL || ws_bytes < lay.need || wlo % (uintptr_t)MLL_WS_ALIGN != 0u ||
            lay.need > UINTPTR_MAX - wlo) {
            return MLL_E_WORKSPACE;
        }
        whi = wlo + lay.need;
        for (j = 0; j < PKW_NT; ++j) {
            if (mll_ranges_overlap(wlo, whi, lo[j], hi[j])) {
                return MLL_E_ALIAS;
            }
        }
    }
    /* 11: pre-pass, mỗi chỉ số đọc đúng một lần. */
    st = pkw_make_ctx(&c, &s, ws, &lay);
    if (st != MLL_OK) {
        return st;
    }
    if (c.bm != NULL && c.bm_bytes > 0u) {
        memset(c.bm, 0, c.bm_bytes);
    }
    st = pkw_scan(&c);
    if (st != MLL_OK) {
        return st;
    }
    /* 12: kiểm phòng thủ, vẫn trước byte ghi đầu tiên. */
    st = pkw_verify(&c);
    if (st != MLL_OK) {
        return st;
    }
    /* 12b: trang sắp ghi chỉ có một mục bảng trang, vẫn trước byte ghi đầu tiên. */
    st = pkw_page_unique(&c);
    if (st != MLL_OK) {
        return st;
    }
    /*
     * 13: ghi. Đường lỗi duy nhất sau byte ghi đầu tiên là MLL_E_ALIAS_PHYS (bên gọi vi phạm
     * tiền điều kiện alias/luồng, xem pkw_write); khi hai tiền điều kiện đó giữ thì trả MLL_OK.
     */
    return pkw_write(&c);
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_paged_kv_write_workspace(const mll_tensor *kv_cache, const mll_tensor *k_new,
                                            const mll_tensor *v_new,
                                            const mll_tensor *block_table,
                                            const mll_tensor *tok_seq,
                                            const mll_tensor *tok_pos) {
    pkw_snap s;
    pkw_lay lay;

    memset(&s, 0, sizeof s);
    memset(&lay, 0, sizeof lay);
    if (pkw_head(&s, kv_cache, k_new, v_new, block_table, tok_seq, tok_pos) != MLL_OK) {
        return 0;
    }
    if (mll_tensor_is_empty(&s.k)) {
        return 0;
    }
    if (!pkw_need(s.kv.shape[0], s.kv.shape[2], s.k.shape[0], &lay)) {
        return 0;
    }
    return lay.need;
}

MLL_API mll_status mll_paged_kv_write(const mll_tensor *kv_cache, const mll_tensor *k_new,
                                      const mll_tensor *v_new, const mll_tensor *block_table,
                                      const mll_tensor *tok_seq, const mll_tensor *tok_pos,
                                      void *ws, size_t ws_bytes) {
    return pkw_exec(kv_cache, k_new, v_new, block_table, tok_seq, tok_pos, ws, ws_bytes);
}

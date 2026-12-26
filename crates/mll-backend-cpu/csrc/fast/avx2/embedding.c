/*
 * fast/avx2/embedding.c: mll_embedding_avx2 — đường nhanh của g2/embedding.c.
 * Cùng thứ tự kiểm (gồm quét toàn bộ idx trước khi ghi) và mã lỗi; thân kiểm
 * chép nguyên văn. Chỉ hàng có out liên tục (sd==1) nhưng weight stride cuối
 * là 2 hoặc 4 phần tử dùng gather vec8 theo khối 8 phần tử cho es=4/es=2;
 * hàng liên tục cả hai phía vẫn memcpy nguyên văn của ref, mọi bố cục còn
 * lại giữ scalar nguyên văn. Chỉ chép bit, không phép tính FP.
 */
#include "g2/embedding.h"

#include <immintrin.h>

#if !(defined(__AVX2__) && defined(__FMA__))
#error "fast/avx2/embedding.c needs AVX2+FMA (__AVX2__ and __FMA__)"
#endif

typedef struct em_iter {
    int32_t k;
    int64_t shape[MLL_MAX_DIMS];
    int64_t si[MLL_MAX_DIMS];
    int64_t so[MLL_MAX_DIMS];
    int64_t v;
    int64_t d;
    int64_t sd;
    int64_t sw0;
    int64_t sw1;
} em_iter;

/*
 * ---- Một hàng: n phần tử, stride so (out), sw (weight) ----
 * Chép bit bằng kiểu số nguyên không dấu. out không giao weight (bước 7) nên restrict trên out
 * là đúng; weight được tự chồng.
 */

static void em_row8(uint64_t *restrict o, const uint64_t *w, int64_t n, int64_t so, int64_t sw) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        o[i * so] = w[i * sw];
    }
}

static void em_row4(uint32_t *restrict o, const uint32_t *w, int64_t n, int64_t so, int64_t sw) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        o[i * so] = w[i * sw];
    }
}

static void em_row2(uint16_t *restrict o, const uint16_t *w, int64_t n, int64_t so, int64_t sw) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        o[i * so] = w[i * sw];
    }
}

static void em_row1(uint8_t *restrict o, const uint8_t *w, int64_t n, int64_t so, int64_t sw) {
    int64_t i;
    for (i = 0; i < n; ++i) {
        o[i * so] = w[i * sw];
    }
}

/*
 * Hàng liên tục (R09): sd == sw == 1 nên hàng là một khối n phần tử liên tục ở cả hai phía; một
 * memcpy nặng bằng n lần chép từng phần tử của em_row8/4/2/1 (chép nguyên dãy byte/mẫu bit, kể
 * cả dtype bool/i8 vốn không chuẩn hoá ở kernel này), kết quả từng bit như nhau. memcpy hợp lệ vì
 * khoảng byte của out không giao của weight (bước 7 của em_exec); số byte không tràn size_t vì
 * n <= span của cả hai phía, đã kiểm ở bước 6. Chỉ gọi khi em_run đã kiểm sd/sw1 cùng bằng 1 ở
 * điểm plan; không đổi kiểm hay thứ tự duyệt nào (bước 10 đã chặn idx ngoài miền trước bước 12).
 */
static void em_row_contig(size_t es, void *od, const void *wd, int64_t oo, int64_t ow, int64_t n) {
    memcpy((unsigned char *)od + oo * (int64_t)es, (const unsigned char *)wd + ow * (int64_t)es,
           (size_t)n * es);
}

/* Một hàng bắt đầu ở offset (phần tử) oo của out, ow của weight; chọn hàm theo es. */

/* ---- Hàng gather vec8 cho weight stride cuối 2/4, out liên tục ---- */
static void em_row_gather4_vec(const uint32_t *w, uint32_t *o, int64_t n, int sw) {
    int64_t v = 0;
    __m256i idx = _mm256_setr_epi32(0, sw, 2 * sw, 3 * sw, 4 * sw, 5 * sw, 6 * sw, 7 * sw);
    for (; v + 8 <= n; v += 8)
        _mm256_storeu_si256((__m256i *)(o + v),
                            _mm256_i32gather_epi32((const int32_t *)(w + v * sw), idx, 4));
    for (; v < n; ++v) o[v] = w[v * sw];
}

static void em_row(size_t es, void *od, const void *wd, int64_t oo, int64_t ow, int64_t n,
                   int64_t so, int64_t sw) {
    switch (es) {
    case 8:
        em_row8((uint64_t *)od + oo, (const uint64_t *)wd + ow, n, so, sw);
        break;
    case 4:
        em_row4((uint32_t *)od + oo, (const uint32_t *)wd + ow, n, so, sw);
        break;
    case 2:
        em_row2((uint16_t *)od + oo, (const uint16_t *)wd + ow, n, so, sw);
        break;
    case 1:
        em_row1((uint8_t *)od + oo, (const uint8_t *)wd + ow, n, so, sw);
        break;
    default:
        break; /* bước 11 đã chặn */
    }
}

/*
 * Đọc idx ở offset (phần tử) io đúng một lần qua con trỏ volatile (như pkw_ld_idx của
 * g3/paged_kv_write.c và em_load_idx của g2/embedding.c): giá trị được kiểm là giá trị
 * được dùng, kể cả khi bên gọi vi phạm dtype đã kiểm ở bước 2 (chỉ i64, i32).
 */
static int64_t em_load_idx(int32_t dtype, const void *id, int64_t io) {
    if (dtype == MLL_I64) {
        const volatile int64_t *p = (const volatile int64_t *)id + io;
        int64_t v = *p;
        return v;
    }
    {
        const volatile int32_t *p = (const volatile int32_t *)id + io;
        int32_t v = *p;
        return (int64_t)v;
    }
}

/*
 * Bước tới vị trí kế (thứ tự hàng) trên k chiều; cập nhật offset a (stride sa) và b (stride sb).
 * Trả 0 khi đã hết. k = 0: chỉ một vị trí. Offset luôn nằm trong khoảng đã kiểm ở bước 6.
 */
static int em_next(int32_t k, const int64_t *shape, const int64_t *sa, const int64_t *sb,
                   int64_t *pos, int64_t *a, int64_t *b) {
    int32_t d = k - 1;
    while (d >= 0) {
        if (pos[d] + 1 < shape[d]) {
            pos[d] += 1;
            *a += sa[d];
            *b += sb[d];
            return 1;
        }
        *a -= sa[d] * pos[d];
        *b -= sb[d] * pos[d];
        pos[d] = 0;
        --d;
    }
    return 0;
}

/* ---- Kiểm ---- */

/* Bước 3: weight [V, D]; out.shape == idx.shape + [D]. */
static mll_status em_check_shape(const mll_tensor *out, const mll_tensor *idx,
                                 const mll_tensor *weight) {
    int32_t d;

    if (weight->ndim != 2) {
        return MLL_E_SHAPE;
    }
    if (out->ndim != idx->ndim + 1) {
        return MLL_E_SHAPE;
    }
    for (d = 0; d < idx->ndim; ++d) {
        if (out->shape[d] != idx->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    if (out->shape[idx->ndim] != weight->shape[1]) {
        return MLL_E_SHAPE;
    }
    return MLL_OK;
}

/* Bước 8: chép mf_check_dst_layout của masked_fill.c (stride 0, điều kiện lồng nhau). */
static mll_status em_check_dst_layout(const mll_tensor *t) {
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
        /* reach <= span - 1 đã kiểm ở bước 6; giữ để không bao giờ tràn số có dấu. */
        if (st[i] > (INT64_MAX - reach) / (sh[i] - 1)) {
            return MLL_E_INVARIANT;
        }
        reach += st[i] * (sh[i] - 1);
    }
    return MLL_OK;
}

/* Bước 9: data căn theo kích thước phần tử. */
static int em_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1; /* mã dtype đã kiểm ở bước 1; giữ để không chia cho 0 */
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/*
 * Bước 10 (D-0401): quét toàn bộ idx theo shape và stride của idx, chỉ đọc. Gọi khi idx không
 * rỗng (bước 4) và data khác NULL (bước 5). V = 0 thì mọi idx đều vượt cận.
 */
static mll_status em_scan(const mll_tensor *idx, int64_t v) {
    int64_t pos[MLL_MAX_DIMS];
    int64_t zero[MLL_MAX_DIMS];
    int64_t io = 0;
    int64_t dummy = 0;
    int32_t d;

    if (idx->ndim < 0 || idx->ndim > MLL_MAX_DIMS) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        pos[d] = 0;
        zero[d] = 0;
    }
    do {
        int64_t x = em_load_idx(idx->dtype, idx->data, io);
        if (x < 0 || x >= v) {
            return MLL_E_INDEX;
        }
    } while (em_next(idx->ndim, idx->shape, idx->stride, zero, pos, &io, &dummy));
    return MLL_OK;
}

/*
 * Bước 11: lập kế hoạch. Kiểm lại bất biến của bước 1-4 và 10 (phòng thủ): sai thì
 * MLL_E_INVARIANT, chưa ghi gì.
 */
static mll_status em_plan(em_iter *it, const mll_tensor *out, const mll_tensor *idx,
                          const mll_tensor *weight) {
    int32_t k = idx->ndim;
    int32_t d;

    it->k = 0;
    if (k < 0 || k >= MLL_MAX_DIMS || out->ndim != k + 1 || weight->ndim != 2) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1, 3 */
    }
    if (idx->dtype != MLL_I64 && idx->dtype != MLL_I32) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 2 */
    }
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        it->shape[d] = 1;
        it->si[d] = 0;
        it->so[d] = 0;
    }
    for (d = 0; d < k; ++d) {
        if (out->shape[d] != idx->shape[d] || idx->shape[d] < 1) {
            return MLL_E_INVARIANT; /* đã kiểm ở bước 3, 4 */
        }
        it->shape[d] = idx->shape[d];
        it->si[d] = idx->stride[d];
        it->so[d] = out->stride[d];
    }
    it->v = weight->shape[0];
    it->d = weight->shape[1];
    if (out->shape[k] != it->d || it->d < 1 || it->v < 1) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 3, 4, 10 */
    }
    it->sd = out->stride[k];
    it->sw0 = weight->stride[0];
    it->sw1 = weight->stride[1];
    it->k = k;
    return MLL_OK;
}

/*
 * Bước 12: mỗi vị trí của idx ghi một hàng. idx được đọc lại đúng một lần (em_load_idx qua
 * volatile) và kiểm lại miền 0 <= x < V tại điểm dùng; chính giá trị đã kiểm đó mới nhân với
 * sw0, kèm kiểm tràn phép nhân — giống hệt g2/embedding.c: bên gọi vi phạm
 * (out chung trang vật lý với idx) hay có thể đổi idx giữa bước 10 và bước 12;
 * giá trị ngoài miền hay tràn thì dừng ngay, trả MLL_E_ALIAS_PHYS, hàng hiện tại chưa ghi
 * byte nào. row_contig kiểm một lần mỗi lời gọi: mọi hàng dùng chung sd (stride cuối của
 * out, em_plan gán it->sd = out->stride[k]) và sw1 như ref; hàng liên tục cả hai phía vẫn
 * memcpy, các đường vec8 giữ nguyên. Hợp đồng không có padding_idx (embedding.h) và không
 * có hành vi hàng 0 đặc biệt nào: mọi x hợp lệ đều chép hàng weight[x] như nhau, nên
 * fast-path dùng cùng x * sw0, cùng oo và thứ tự duyệt như đường cũ. Với caller tuân thủ
 *, kết quả bit-identical vì chỉ sao cùng chuỗi byte/phần tử.
 */
static mll_status em_run(size_t es, const em_iter *it, void *od, int32_t idt, const void *id,
                         const void *wd) {
    int64_t pos[MLL_MAX_DIMS];
    int64_t io = 0;
    int64_t oo = 0;
    int32_t d;
    int row_contig;

    row_contig = (it->sd == 1 && it->sw1 == 1) ? 1 : 0;
    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        pos[d] = 0;
    }
    do {
        int64_t x = em_load_idx(idt, id, io);
        int64_t ow;

        if (x < 0 || x >= it->v) {
            return MLL_E_ALIAS_PHYS; /* chỉ đạt khi vi phạm sau bước 10 */
        }
        if (it->sw0 > 0 && x > INT64_MAX / it->sw0) {
            return MLL_E_ALIAS_PHYS; /* phòng thủ sâu; bước 6 đã chặn với x trong miền */
        }
        ow = x * it->sw0;
        if (row_contig != 0) {
            em_row_contig(es, od, wd, oo, ow, it->d);
        } else if (it->sd == 1 && it->sw1 == 4 && it->sw1 <= INT32_MAX / 7 && es == 4u) {
            em_row_gather4_vec((const uint32_t *)wd + ow, (uint32_t *)od + oo, it->d, (int)it->sw1);
        } else if (it->sd == 1 && it->sw1 == 2 && es == 2u) {
            /* Gather 16-bit bằng widen tạm qua ngăn xếp: chỉ 8 phần tử/lượt,
             * nạp nguồn bằng scalar vào tmp rồi store vec8-equivalent (16B). */
            const uint16_t *wrow = (const uint16_t *)wd + ow;
            uint16_t *orow = (uint16_t *)od + oo;
            int64_t v = 0;
            for (; v + 8 <= it->d; v += 8) {
                uint16_t tmp16[8];
                int t;
                for (t = 0; t < 8; ++t) tmp16[t] = wrow[(v + t) * it->sw1];
                _mm_storeu_si128((__m128i *)(orow + v), _mm_loadu_si128((const __m128i *)tmp16));
            }
            for (; v < it->d; ++v) orow[v] = wrow[v * it->sw1];
        } else {
            em_row(es, od, wd, oo, ow, it->d, it->sd, it->sw1);
        }
    } while (em_next(it->k, it->shape, it->si, it->so, pos, &io, &oo));
    return MLL_OK;
}

/* Thân của mll_embedding. Thứ tự kiểm đúng như embedding.h. */
static mll_status em_exec(const mll_tensor *out, const mll_tensor *idx,
                          const mll_tensor *weight) {
    mll_status st;
    uintptr_t olo = 0u;
    uintptr_t ohi = 0u;
    uintptr_t ilo = 0u;
    uintptr_t ihi = 0u;
    uintptr_t wlo = 0u;
    uintptr_t whi = 0u;
    size_t es;
    em_iter it;

    /* 1: theo thứ tự tham số. */
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(idx);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(weight);
    if (st != MLL_OK) {
        return st;
    }
    /* 2 */
    if (out->dtype != weight->dtype) {
        return MLL_E_DTYPE;
    }
    if (idx->dtype != MLL_I64 && idx->dtype != MLL_I32) {
        return MLL_E_DTYPE;
    }
    /* 3 */
    st = em_check_shape(out, idx, weight);
    if (st != MLL_OK) {
        return st;
    }
    /* 4: out rỗng (idx rỗng hoặc D = 0) thì không đọc, không ghi gì. */
    if (mll_tensor_is_empty(out)) {
        return MLL_OK;
    }
    /* 5: sau bước 3, out không rỗng kéo theo idx không rỗng; weight rỗng khi V = 0. */
    if (out->data == NULL || idx->data == NULL) {
        return MLL_E_ARG;
    }
    if (weight->data == NULL && !mll_tensor_is_empty(weight)) {
        return MLL_E_ARG;
    }
    /* 6 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(idx, &ilo, &ihi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(weight, &wlo, &whi);
    if (st != MLL_OK) {
        return st;
    }
    /* 7: kể cả trùng nhau; idx và weight được giao nhau. */
    if (mll_ranges_overlap(olo, ohi, ilo, ihi) || mll_ranges_overlap(olo, ohi, wlo, whi)) {
        return MLL_E_ALIAS;
    }
    /* 8 */
    st = em_check_dst_layout(out);
    if (st != MLL_OK) {
        return st;
    }
    /* 9 */
    if (em_misaligned(out) || em_misaligned(idx) || em_misaligned(weight)) {
        return MLL_E_LAYOUT;
    }
    /* 10: D-0401, quét hết idx trước byte ghi đầu tiên. */
    st = em_scan(idx, weight->shape[0]);
    if (st != MLL_OK) {
        return st;
    }
    /* 11 */
    st = em_plan(&it, out, idx, weight);
    if (st != MLL_OK) {
        return st;
    }
    es = mll_dtype_size(out->dtype);
    if (es != 8u && es != 4u && es != 2u && es != 1u) {
        return MLL_E_INVARIANT; /* đã kiểm ở bước 1 */
    }
    /* 12: kiểm lại miền tại điểm dùng nằm trong em_run; lỗi duy nhất
     * còn có thể trả từ đây là MLL_E_ALIAS_PHYS khi caller vi phạm */
    return em_run(es, &it, out->data, idx->dtype, idx->data, weight->data);
}


MLL_API size_t mll_embedding_avx2_workspace(const mll_tensor *out, const mll_tensor *idx,
                                            const mll_tensor *weight) {
    (void)out; (void)idx; (void)weight;
    return 0;
}
MLL_API mll_status mll_embedding_avx2(const mll_tensor *out, const mll_tensor *idx,
                                     const mll_tensor *weight, void *ws, size_t ws_bytes) {
    (void)ws; (void)ws_bytes;
    return em_exec(out, idx, weight);
}

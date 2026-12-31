/*
 * embedding_bwd.c: mll_embedding_backward. Phạm vi và thứ tự kiểm:
 * embedding_bwd.h. Thân chép khuôn từ ref/embedding.c (đọc idx) và
 * backward/binary_bwd.c (accumulator/workspace).
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi
 * được. Không gọi BLAS hay hàm libm nào.
 */
#include "embedding_bwd.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "embedding_bwd.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "embedding_bwd.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "embedding_bwd.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "embedding_bwd.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "embedding_bwd.c needs IEEE 754 binary32 float and binary64 double"
#endif

static float eb_ld(int32_t dtype, const void *p, int64_t i) {
    if (dtype == MLL_F32) return ((const float *)p)[i];
    if (dtype == MLL_BF16) return mll_bf16_to_f32(((const uint16_t *)p)[i]);
    return mll_f16_to_f32(((const uint16_t *)p)[i]);
}

static void eb_st(int32_t dtype, void *p, int64_t i, float v) {
    if (dtype == MLL_F32) {
        ((float *)p)[i] = v;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[i] = mll_f32_to_bf16(v);
    } else {
        ((uint16_t *)p)[i] = mll_f32_to_f16(v);
    }
}

static int64_t eb_load_idx(int32_t dtype, const void *id, int64_t io) {
    if (dtype == MLL_I64) {
        return ((const int64_t *)id)[io];
    }
    return (int64_t)((const int32_t *)id)[io];
}

/* Tiến odometer trên các chiều của idx thêm một vị trí; trả 0 khi hết.
 * off_go_prefix tiến theo stride của grad_out ở cùng chiều tiền tố
 * (grad_out có thêm chiều D ở cuối, các chiều tiền tố dùng stride của
 * chính grad_out, độc lập với stride của idx). Khi go_prefix không
 * được dùng (lượt quét biên), truyền stride của idx qua go = idx. */
static int eb_advance_idx(const mll_tensor *idx, const mll_tensor *go, int64_t *idx_pos,
                          int64_t *off_idx, int64_t *off_go_prefix) {
    int32_t d = idx->ndim - 1;
    while (d >= 0) {
        if (idx_pos[d] + 1 < idx->shape[d]) {
            idx_pos[d] += 1;
            *off_idx += idx->stride[d];
            *off_go_prefix += go->stride[d];
            return 1;
        }
        *off_idx -= idx->stride[d] * idx_pos[d];
        *off_go_prefix -= go->stride[d] * idx_pos[d];
        idx_pos[d] = 0;
        --d;
    }
    return 0;
}

/* ---- Đường nhanh f32 ----
 * Dùng khi idx, grad_out, grad_weight liền khối theo hàng: hàng i của grad_out
 * bắt đầu ở i * D. Vẫn zero accumulator trong ws, cộng dồn theo i tăng dần rồi
 * chép sang grad_weight như đường tổng quát, chỉ bỏ odometer. weight không được
 * đọc nên không xét layout. Không -ffast-math, không FMA nên chỉ mẫu bit của NaN
 * có thể khác giữa hai bản biên dịch; hễ kết quả có NaN thì đường tổng quát tính
 * lại từ đầu và ghi đè toàn bộ grad_weight. */

/* numel(t) nếu t liền khối theo hàng, -1 nếu không (kể cả khi có chiều 0). Chiều
 * kích thước 1 không xét stride vì chỉ số của nó luôn 0. */
static int64_t eb_flat_numel(const mll_tensor *t) {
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

/* Trả 1 nếu không có NaN. idx đã quét miền ở bước 9. restrict đúng vì bước 7 và
 * bước kiểm ws đã chặn grad_weight, ws giao input và giao nhau. */
static int eb_flat_run_f32(float *restrict gw, float *restrict acc, const float *restrict go,
                           int32_t idx_dtype, const void *id, int64_t nidx, int64_t D,
                           int64_t nw) {
    int64_t i, c, j;
    int32_t l;
    int32_t bad = 0;

    for (j = 0; j < nw; ++j) acc[j] = 0.0f;
    for (i = 0; i < nidx; ++i) {
        int64_t v = eb_load_idx(idx_dtype, id, i);
        float *row = acc + v * D;
        const float *src = go + i * D;
        for (c = 0; D - c >= 8; c += 8) {
            for (l = 0; l < 8; ++l) row[c + l] += src[c + l];
        }
        for (; c < D; ++c) row[c] += src[c];
    }
    for (j = 0; nw - j >= 8; j += 8) {
        for (l = 0; l < 8; ++l) {
            float a = acc[j + l];
            gw[j + l] = a;
            bad |= (int32_t)(a != a);
        }
    }
    for (; j < nw; ++j) {
        float a = acc[j];
        gw[j] = a;
        bad |= (int32_t)(a != a);
    }
    return bad == 0;
}

/* Chỉ gọi khi mọi kiểm đã qua (kể cả quét idx), dtype f32, nw > 0 và nidx > 0.
 * Trả 1 khi đã ghi xong grad_weight. */
static int eb_try_flat_f32(const mll_tensor *grad_weight, const mll_tensor *grad_out,
                           const mll_tensor *idx, float *acc, int64_t nidx, int64_t D,
                           int64_t nw) {
    if (eb_flat_numel(idx) != nidx || eb_flat_numel(grad_out) != nidx * D ||
        eb_flat_numel(grad_weight) != nw) {
        return 0;
    }
    return eb_flat_run_f32((float *)grad_weight->data, acc, (const float *)grad_out->data,
                           idx->dtype, idx->data, nidx, D, nw);
}

/* ---- Kiểm (chép khuôn embedding forward/binary_bwd) ---- */

static int eb_supported(int32_t dtype) {
    switch (dtype) {
    case MLL_F64:
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16:
        return 1;
    default:
        return 0;
    }
}

static int64_t eb_checked_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t i;
    if (mll_tensor_is_empty(t)) return 0;
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] == 0) return 0;
        if (n > INT64_MAX / t->shape[i]) return -1;
        n *= t->shape[i];
    }
    return n;
}

static size_t eb_segment(int64_t numel, size_t elem) {
    size_t align = (size_t)MLL_WS_ALIGN;
    size_t bytes;
    if (numel <= 0) return 0;
    if ((size_t)numel > SIZE_MAX / elem) return 0;
    bytes = (size_t)numel * elem;
    if (bytes > SIZE_MAX - (align - 1u)) return 0;
    return (bytes + (align - 1u)) & ~(align - 1u);
}

static size_t eb_ws_need(int32_t dtype, int64_t nw) {
    size_t elem = (dtype == MLL_F64) ? sizeof(double) : sizeof(float);
    size_t seg;
    if (nw <= 0) return 0;
    seg = eb_segment(nw, elem);
    if (seg == 0) return 0;
    return seg;
}

static int eb_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) return 1;
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

static mll_status eb_check_dst_layout(const mll_tensor *t) {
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

static mll_status eb_check_shape(const mll_tensor *grad_weight, const mll_tensor *grad_out,
                                 const mll_tensor *idx, const mll_tensor *weight) {
    int32_t d;

    if (weight->ndim != 2) return MLL_E_SHAPE;
    if (grad_weight->ndim != 2) return MLL_E_SHAPE;
    if (grad_weight->shape[0] != weight->shape[0] ||
        grad_weight->shape[1] != weight->shape[1]) {
        return MLL_E_SHAPE;
    }
    if (grad_out->ndim != idx->ndim + 1) return MLL_E_SHAPE;
    for (d = 0; d < idx->ndim; ++d) {
        if (grad_out->shape[d] != idx->shape[d]) return MLL_E_SHAPE;
    }
    if (grad_out->shape[idx->ndim] != weight->shape[1]) return MLL_E_SHAPE;
    return MLL_OK;
}

static size_t eb_workspace_common(const mll_tensor *grad_weight, const mll_tensor *grad_out,
                                  const mll_tensor *idx, const mll_tensor *weight) {
    mll_tensor gw_snap, go_snap, idx_snap, w_snap;
    int64_t nw;

    if (grad_weight != NULL) {
        gw_snap = *grad_weight;
        grad_weight = &gw_snap;
    }
    if (grad_out != NULL) {
        go_snap = *grad_out;
        grad_out = &go_snap;
    }
    if (idx != NULL) {
        idx_snap = *idx;
        idx = &idx_snap;
    }
    if (weight != NULL) {
        w_snap = *weight;
        weight = &w_snap;
    }
    if (mll_tensor_check(grad_weight) != MLL_OK) return 0;
    if (mll_tensor_check(grad_out) != MLL_OK) return 0;
    if (mll_tensor_check(idx) != MLL_OK) return 0;
    if (mll_tensor_check(weight) != MLL_OK) return 0;
    if (grad_out->dtype != grad_weight->dtype || weight->dtype != grad_weight->dtype) {
        return 0;
    }
    if (idx->dtype != MLL_I64 && idx->dtype != MLL_I32) return 0;
    if (!eb_supported(grad_weight->dtype)) return 0;
    if (eb_check_shape(grad_weight, grad_out, idx, weight) != MLL_OK) return 0;
    nw = eb_checked_numel(weight);
    if (nw < 0 || eb_checked_numel(idx) < 0 || eb_checked_numel(grad_out) < 0) return 0;
    if (nw > 0 && eb_check_dst_layout(grad_weight) != MLL_OK) return 0;
    return eb_ws_need(grad_weight->dtype, nw);
}

static mll_status eb_exec(const mll_tensor *grad_weight, const mll_tensor *grad_out,
                          const mll_tensor *idx, const mll_tensor *weight, void *ws,
                          size_t ws_bytes) {
    mll_status st;
    mll_tensor gw_snap, go_snap, idx_snap, w_snap;
    uintptr_t gw_lo = 0, gw_hi = 0, go_lo = 0, go_hi = 0, idx_lo = 0, idx_hi = 0, w_lo = 0,
            w_hi = 0;
    int64_t nw, nidx, V, D;
    size_t elem, seg, need;

    if (grad_weight != NULL) {
        gw_snap = *grad_weight;
        grad_weight = &gw_snap;
    }
    if (grad_out != NULL) {
        go_snap = *grad_out;
        grad_out = &go_snap;
    }
    if (idx != NULL) {
        idx_snap = *idx;
        idx = &idx_snap;
    }
    if (weight != NULL) {
        w_snap = *weight;
        weight = &w_snap;
    }

    /* 1 */
    st = mll_tensor_check(grad_weight);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(grad_out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(idx);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(weight);
    if (st != MLL_OK) return st;
    /* 2 */
    if (grad_out->dtype != grad_weight->dtype || weight->dtype != grad_weight->dtype) {
        return MLL_E_DTYPE;
    }
    if (idx->dtype != MLL_I64 && idx->dtype != MLL_I32) return MLL_E_DTYPE;
    /* 3 */
    if (!eb_supported(grad_weight->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    st = eb_check_shape(grad_weight, grad_out, idx, weight);
    if (st != MLL_OK) return st;
    nw = eb_checked_numel(weight);
    nidx = eb_checked_numel(idx);
    if (nw < 0 || nidx < 0 || eb_checked_numel(grad_out) < 0) return MLL_E_SHAPE;
    V = weight->shape[0];
    D = weight->shape[1];
    /* 5: idx luôn bị đọc ở bước 9 khi nidx > 0 kể cả D = 0 (quét biên);
     * grad_out chỉ bị đọc khi D > 0 (vòng trong không chạy khi D = 0).
     * Khi D = 0 và V > 0, grad_weight rỗng vẫn ghi (không phần tử). */
    if (nw > 0 && grad_weight->data == NULL) return MLL_E_ARG;
    if (nidx > 0 && idx->data == NULL) return MLL_E_ARG;
    if (nidx > 0 && D > 0 && grad_out->data == NULL) return MLL_E_ARG;
    /* 6 */
    if (nw > 0) {
        st = mll_tensor_byte_range(grad_weight, &gw_lo, &gw_hi);
        if (st != MLL_OK) return st;
    }
    if (nidx > 0) {
        st = mll_tensor_byte_range(grad_out, &go_lo, &go_hi);
        if (st != MLL_OK) return st;
        st = mll_tensor_byte_range(idx, &idx_lo, &idx_hi);
        if (st != MLL_OK) return st;
        if (eb_checked_numel(weight) > 0) {
            st = mll_tensor_byte_range(weight, &w_lo, &w_hi);
            if (st != MLL_OK) return st;
        }
    } else {
        if (grad_out->data != NULL) {
            st = mll_tensor_byte_range(grad_out, &go_lo, &go_hi);
            if (st != MLL_OK) return st;
        }
        if (idx->data != NULL) {
            st = mll_tensor_byte_range(idx, &idx_lo, &idx_hi);
            if (st != MLL_OK) return st;
        }
        if (weight->data != NULL) {
            st = mll_tensor_byte_range(weight, &w_lo, &w_hi);
            if (st != MLL_OK) return st;
        }
    }
    /* 7 */
    if (nw > 0 &&
        (mll_ranges_overlap(gw_lo, gw_hi, go_lo, go_hi) ||
         mll_ranges_overlap(gw_lo, gw_hi, idx_lo, idx_hi) ||
         mll_ranges_overlap(gw_lo, gw_hi, w_lo, w_hi))) {
        return MLL_E_ALIAS;
    }
    /* 8 */
    if (nw > 0) {
        st = eb_check_dst_layout(grad_weight);
        if (st != MLL_OK) return st;
    }
    if (nw > 0 && eb_misaligned(grad_weight)) return MLL_E_LAYOUT;
    if (nidx > 0 && (eb_misaligned(grad_out) || eb_misaligned(idx) ||
                     (nw > 0 && eb_misaligned(weight)))) {
        return MLL_E_LAYOUT;
    }
    elem = (grad_weight->dtype == MLL_F64) ? sizeof(double) : sizeof(float);
    seg = eb_segment(nw, elem);
    need = (nw > 0 && seg == 0) ? 0u : seg;
    if (nw > 0) {
        uintptr_t ws_lo = (uintptr_t)ws;
        uintptr_t ws_hi;
        if (need == 0u) return MLL_E_UNSUPPORTED; /*: tràn segment */
        if (ws == NULL || ws_bytes < need ||
            ws_lo % (uintptr_t)MLL_WS_ALIGN != 0u || need > UINTPTR_MAX - ws_lo) {
            return MLL_E_WORKSPACE;
        }
        ws_hi = ws_lo + need;
        if (mll_ranges_overlap(ws_lo, ws_hi, gw_lo, gw_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, go_lo, go_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, idx_lo, idx_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, w_lo, w_hi)) {
            return MLL_E_ALIAS;
        }
    }

    /* 9: quét toàn bộ idx trước khi ghi gì (D-0401). */
    if (nidx > 0) {
        int64_t idx_pos[MLL_MAX_DIMS];
        int64_t off_idx = 0, dummy = 0;
        int64_t flat;
        int32_t d;
        for (d = 0; d < MLL_MAX_DIMS; ++d) idx_pos[d] = 0;
        for (flat = 0; flat < nidx; ++flat) {
            int64_t v = eb_load_idx(idx->dtype, idx->data, off_idx);
            if (v < 0 || v >= V) return MLL_E_INDEX;
            if (!eb_advance_idx(idx, idx, idx_pos, &off_idx, &dummy)) break;
        }
    }

    /* 10: zero accumulator, cộng dồn theo thứ tự hàng của idx, ghi một lần. */
    if (nw == 0) {
        return MLL_OK;
    }
    {
        unsigned char *w = (unsigned char *)ws;
        if (grad_weight->dtype == MLL_F64) {
            double *acc = (double *)w;
            const double *go_data = (const double *)grad_out->data;
            int64_t idx_pos[MLL_MAX_DIMS];
            int64_t off_idx = 0, off_go = 0;
            int64_t flat, j, c;
            int32_t d;
            int64_t sd_go = (grad_out->ndim > 0) ? grad_out->stride[idx->ndim] : 1;
            for (j = 0; j < nw; ++j) acc[j] = 0.0;
            if (nidx > 0) {
                for (d = 0; d < MLL_MAX_DIMS; ++d) idx_pos[d] = 0;
                for (flat = 0; flat < nidx; ++flat) {
                    int64_t v = eb_load_idx(idx->dtype, idx->data, off_idx);
                    int64_t base = v * D;
                    /* off_go hiện là offset tiền tố cố định của grad_out
                     * tại vị trí idx này (các chiều của idx); cộng thêm
                     * c*sd_go cho chiều D ở vòng trong. */
                    for (c = 0; c < D; ++c) {
                        acc[base + c] += go_data[off_go + c * sd_go];
                    }
                    if (!eb_advance_idx(idx, grad_out, idx_pos, &off_idx, &off_go)) break;
                }
            }
            /* Ghi: duyệt ô của grad_weight theo hàng; oa tiến theo
             * stride hàng-phẳng của weight (acc lập chỉ mục theo vị
             * trí phẳng hàng của weight, không theo offset lưu). */
            {
                int64_t idx2[MLL_MAX_DIMS];
                int64_t oo = 0, oa = 0;
                int32_t nd = grad_weight->ndim;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idx2[dd] = 0;
                if (nd == 0) {
                    ((double *)grad_weight->data)[0] = acc[0];
                } else {
                    for (;;) {
                        ((double *)grad_weight->data)[oo] = acc[oa];
                        dd = nd - 1;
                        while (dd >= 0) {
                            if (idx2[dd] + 1 < grad_weight->shape[dd]) {
                                idx2[dd] += 1;
                                oo += grad_weight->stride[dd];
                                {
                                    int64_t rs = 1;
                                    int32_t e;
                                    for (e = dd + 1; e < nd; ++e) rs *= weight->shape[e];
                                    oa += (weight->shape[dd] <= 1) ? 0 : rs;
                                }
                                break;
                            }
                            oo -= grad_weight->stride[dd] * idx2[dd];
                            {
                                int64_t rs = 1;
                                int32_t e;
                                for (e = dd + 1; e < nd; ++e) rs *= weight->shape[e];
                                oa -= ((weight->shape[dd] <= 1) ? 0 : rs) * idx2[dd];
                            }
                            idx2[dd] = 0;
                            --dd;
                        }
                        if (dd < 0) break;
                    }
                }
            }
            return MLL_OK;
        }
        {
            float *acc = (float *)w;
            int64_t idx_pos[MLL_MAX_DIMS];
            int64_t off_idx = 0, off_go = 0;
            int64_t flat, j, c;
            int32_t d;
            int64_t sd_go = (grad_out->ndim > 0) ? grad_out->stride[idx->ndim] : 1;
            if (grad_weight->dtype == MLL_F32 && nidx > 0 &&
                eb_try_flat_f32(grad_weight, grad_out, idx, acc, nidx, D, nw)) {
                return MLL_OK;
            }
            for (j = 0; j < nw; ++j) acc[j] = 0.0f;
            if (nidx > 0) {
                for (d = 0; d < MLL_MAX_DIMS; ++d) idx_pos[d] = 0;
                for (flat = 0; flat < nidx; ++flat) {
                    int64_t v = eb_load_idx(idx->dtype, idx->data, off_idx);
                    int64_t base = v * D;
                    for (c = 0; c < D; ++c) {
                        acc[base + c] += eb_ld(grad_weight->dtype, grad_out->data,
                                                off_go + c * sd_go);
                    }
                    if (!eb_advance_idx(idx, grad_out, idx_pos, &off_idx, &off_go)) break;
                }
            }
            {
                int64_t idx2[MLL_MAX_DIMS];
                int64_t oo = 0, oa = 0;
                int32_t nd = grad_weight->ndim;
                int32_t dd;
                for (dd = 0; dd < MLL_MAX_DIMS; ++dd) idx2[dd] = 0;
                if (nd == 0) {
                    eb_st(grad_weight->dtype, grad_weight->data, 0, acc[0]);
                } else {
                    for (;;) {
                        eb_st(grad_weight->dtype, grad_weight->data, oo, acc[oa]);
                        dd = nd - 1;
                        while (dd >= 0) {
                            if (idx2[dd] + 1 < grad_weight->shape[dd]) {
                                idx2[dd] += 1;
                                oo += grad_weight->stride[dd];
                                {
                                    int64_t rs = 1;
                                    int32_t e;
                                    for (e = dd + 1; e < nd; ++e) rs *= weight->shape[e];
                                    oa += (weight->shape[dd] <= 1) ? 0 : rs;
                                }
                                break;
                            }
                            oo -= grad_weight->stride[dd] * idx2[dd];
                            {
                                int64_t rs = 1;
                                int32_t e;
                                for (e = dd + 1; e < nd; ++e) rs *= weight->shape[e];
                                oa -= ((weight->shape[dd] <= 1) ? 0 : rs) * idx2[dd];
                            }
                            idx2[dd] = 0;
                            --dd;
                        }
                        if (dd < 0) break;
                    }
                }
            }
            return MLL_OK;
        }
    }
}

MLL_API size_t mll_embedding_backward_workspace(const mll_tensor *grad_weight,
                                                const mll_tensor *grad_out,
                                                const mll_tensor *idx,
                                                const mll_tensor *weight) {
    return eb_workspace_common(grad_weight, grad_out, idx, weight);
}

MLL_API mll_status mll_embedding_backward(const mll_tensor *grad_weight,
                                          const mll_tensor *grad_out, const mll_tensor *idx,
                                          const mll_tensor *weight, void *ws, size_t ws_bytes) {
    return eb_exec(grad_weight, grad_out, idx, weight, ws, ws_bytes);
}

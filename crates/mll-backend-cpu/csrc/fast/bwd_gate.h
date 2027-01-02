/*
 * bwd_gate.h: phần cổng dùng chung của các đường nhanh backward f32 (fast/relu_bwd.c,
 * fast/binary_bwd.c, fast/cross_entropy_bwd.c, fast/layernorm_bwd.c).
 *
 * Mọi hàm ở đây chỉ trả lời "chắc chắn hợp lệ" hay "không chắc". Không chắc thì kernel gọi ref
 * với đúng các bản chụp descriptor, nên mã lỗi và thứ tự kiểm luôn là của ref.
 */
#ifndef MLL_FAST_BWD_GATE_H
#define MLL_FAST_BWD_GATE_H

#include "mll_common.h"

/* numel(t) nếu t liền khối theo hàng, -1 nếu không (kể cả khi có chiều 0). Chiều
 * kích thước 1 không xét stride vì chỉ số của nó luôn 0. */
static inline int64_t fbw_flat_numel(const mll_tensor *t) {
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

/* 1 khi t (con trỏ của nơi gọi, chưa kiểm) không đáng chụp descriptor và qua cổng: NULL, ndim
 * sai, hoặc dưới min phần tử. Chỉ để lời gọi nhỏ khỏi chậm đi; ref vẫn tự kiểm từ đầu. */
static inline int fbw_too_small(const mll_tensor *t, int64_t min) {
    int64_t n = 1;
    int32_t d;
    if (t == NULL || t->ndim < 0 || t->ndim > MLL_MAX_DIMS) return 1;
    for (d = t->ndim - 1; d >= 0; --d) {
        if (t->shape[d] < 1) return 1;
        if (t->shape[d] >= min) return 0;
        n *= t->shape[d];
        if (n >= min) return 0;
    }
    return 1;
}

static inline int fbw_same_shape(const mll_tensor *a, const mll_tensor *b) {
    int32_t d;
    if (a->ndim != b->ndim) return 0;
    for (d = 0; d < a->ndim; ++d) {
        if (a->shape[d] != b->shape[d]) return 0;
    }
    return 1;
}

/* Chụp k descriptor; con trỏ NULL giữ nguyên NULL để ref báo lỗi. */
static inline void fbw_snap(const mll_tensor *const *in, mll_tensor *snaps, const mll_tensor **t,
                            int k) {
    int i;
    for (i = 0; i < k; ++i) {
        t[i] = NULL;
        if (in[i] != NULL) {
            snaps[i] = *in[i];
            t[i] = &snaps[i];
        }
    }
}

/* 1 khi cả k descriptor hợp lệ và cùng f32. */
static inline int fbw_all_f32(const mll_tensor *const *t, int k) {
    int i;
    for (i = 0; i < k; ++i) {
        if (mll_tensor_check(t[i]) != MLL_OK || t[i]->dtype != MLL_F32) return 0;
    }
    return 1;
}

/* 1 khi cả k tensor có dữ liệu, căn lề đúng và khoảng byte tính được, đồng thời nout tensor
 * đầu (các đầu ra) không giao nhau và không giao tensor nào còn lại. Ghi khoảng vào lo, hi. */
static inline int fbw_ranges(const mll_tensor *const *t, int k, int nout, uintptr_t *lo,
                             uintptr_t *hi) {
    int i, j;
    for (i = 0; i < k; ++i) {
        if (t[i]->data == NULL || (uintptr_t)t[i]->data % mll_dtype_size(t[i]->dtype) != 0u) {
            return 0;
        }
        if (mll_tensor_byte_range(t[i], &lo[i], &hi[i]) != MLL_OK) return 0;
    }
    for (i = 0; i < nout; ++i) {
        for (j = i + 1; j < k; ++j) {
            if (mll_ranges_overlap(lo[i], hi[i], lo[j], hi[j])) return 0;
        }
    }
    return 1;
}

/* 1 khi ws đủ need byte (need là số byte ref đòi), căn MLL_WS_ALIGN và không giao tensor nào. */
static inline int fbw_ws_ok(const void *ws, size_t ws_bytes, size_t need, const uintptr_t *lo,
                            const uintptr_t *hi, int k) {
    uintptr_t w = (uintptr_t)ws;
    int i;
    if (need == 0u || ws == NULL || ws_bytes < need || w % (uintptr_t)MLL_WS_ALIGN != 0u ||
        need > UINTPTR_MAX - w) {
        return 0;
    }
    for (i = 0; i < k; ++i) {
        if (mll_ranges_overlap(w, w + need, lo[i], hi[i])) return 0;
    }
    return 1;
}

#endif /* MLL_FAST_BWD_GATE_H */

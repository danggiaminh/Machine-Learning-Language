/*
 * select.c: mll_argmax, mll_topk. Phạm vi, thứ hạng/tie-break, thứ tự kiểm và
 * mã lỗi: select.h. Helper kiểm và duyệt chép khuôn từ ref/reduce.c và
 * ref/softmax.c; layout output chép khuôn act/softmax (stride 0, tự chồng).
 * Không cấp phát động, không VLA, không biến toàn cục hay static ghi được .
 * Không gọi BLAS hay hàm thư viện toán nào.
 */
#include "select.h"

#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "select.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "select.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "select.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "select.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "select.c needs IEEE 754 binary32 float and binary64 double"
#endif

enum { SEL_ARGMAX = 0, SEL_TOPK = 1 };

/* ---- Thứ hạng: NaN thắng; hòa thì chỉ số nhỏ hơn thắng ---- */

static int sel_is_nan_f64(double v) { return v != v; }
static int sel_is_nan_f32(float v) { return v != v; }

/* 1 nếu phần tử tại (v, idx) thắng (best_v, best_idx) theo thứ hạng của header. */
static int sel_better_f64(double v, int64_t idx, double best_v, int64_t best_idx) {
    int v_nan = sel_is_nan_f64(v);
    int b_nan = sel_is_nan_f64(best_v);
    if (v_nan && !b_nan) {
        return 1;
    }
    if (!v_nan && b_nan) {
        return 0;
    }
    if (v_nan && b_nan) {
        return idx < best_idx;
    }
    if (v > best_v) {
        return 1;
    }
    if (v < best_v) {
        return 0;
    }
    return idx < best_idx; /* bằng nhau kể cả -0/+0 */
}

static int sel_better_f32(float v, int64_t idx, float best_v, int64_t best_idx) {
    int v_nan = sel_is_nan_f32(v);
    int b_nan = sel_is_nan_f32(best_v);
    if (v_nan && !b_nan) {
        return 1;
    }
    if (!v_nan && b_nan) {
        return 0;
    }
    if (v_nan && b_nan) {
        return idx < best_idx;
    }
    if (v > best_v) {
        return 1;
    }
    if (v < best_v) {
        return 0;
    }
    return idx < best_idx;
}

/* So phần tử nguyên theo giá trị thật (không đổi dấu tràn): a thắng b khi a>b,
 * hoặc bằng nhau và idx nhỏ hơn. */
static int sel_better_i64(int64_t v, int64_t idx, int64_t best_v, int64_t best_idx) {
    if (v > best_v) {
        return 1;
    }
    if (v < best_v) {
        return 0;
    }
    return idx < best_idx;
}

/* ---- Đọc phần tử theo dtype ---- */

static double sel_load_f64(const mll_tensor *t, int64_t off) {
    return ((const double *)t->data)[off];
}

static float sel_load_f32kind(const mll_tensor *t, int64_t off) {
    if (t->dtype == MLL_F32) {
        return ((const float *)t->data)[off];
    }
    if (t->dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)t->data)[off]);
    }
    return mll_f16_to_f32(((const uint16_t *)t->data)[off]);
}

static int64_t sel_load_int(const mll_tensor *t, int64_t off) {
    if (t->dtype == MLL_I64) {
        uint64_t u = ((const uint64_t *)t->data)[off];
        if (u <= (uint64_t)INT64_MAX) {
            return (int64_t)u;
        }
        return -1 - (int64_t)(UINT64_MAX - u);
    }
    if (t->dtype == MLL_I32) {
        uint32_t u = ((const uint32_t *)t->data)[off];
        if (u <= (uint32_t)INT32_MAX) {
            return (int32_t)u;
        }
        return -1 - (int32_t)(UINT32_MAX - u);
    }
    /* MLL_I8 */
    {
        uint8_t u = ((const uint8_t *)t->data)[off];
        if (u <= (uint8_t)INT8_MAX) {
            return (int32_t)u;
        }
        return -1 - (int32_t)(UINT8_MAX - u);
    }
}

static void sel_store_i64(void *p, int64_t off, int64_t v) {
    ((uint64_t *)p)[off] = (uint64_t)v;
}

static void sel_store_value(int32_t dtype, void *p, int64_t off, double v64, float v32,
                            int64_t vint) {
    if (dtype == MLL_F64) {
        ((double *)p)[off] = v64;
    } else if (dtype == MLL_F32) {
        ((float *)p)[off] = v32;
    } else if (dtype == MLL_BF16) {
        ((uint16_t *)p)[off] = mll_f32_to_bf16(v32);
    } else if (dtype == MLL_F16) {
        ((uint16_t *)p)[off] = mll_f32_to_f16(v32);
    } else if (dtype == MLL_I64) {
        ((uint64_t *)p)[off] = (uint64_t)vint;
    } else if (dtype == MLL_I32) {
        ((uint32_t *)p)[off] = (uint32_t)vint;
    } else { /* MLL_I8 */
        ((uint8_t *)p)[off] = (uint8_t)vint;
    }
}

/* ---- Kiểm dùng chung ---- */

static int sel_supported(int32_t dtype) {
    return dtype != MLL_BOOL;
}

static int64_t sel_checked_numel(const mll_tensor *t) {
    int64_t n = 1;
    int32_t i;
    if (mll_tensor_is_empty(t)) {
        return 0;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (n > INT64_MAX / t->shape[i]) {
            return -1;
        }
        n *= t->shape[i];
    }
    return n;
}

static int sel_misaligned(const mll_tensor *t) {
    uintptr_t e = (uintptr_t)mll_dtype_size(t->dtype);
    if (e == 0u) {
        return 1;
    }
    return (((uintptr_t)t->data % e) != 0u) ? 1 : 0;
}

/* Layout của output ghi (chép khuôn softmax/act): stride 0 ở chiều >1, hoặc tự chồng. */
static mll_status sel_check_dst_layout(const mll_tensor *t) {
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

/* ---- argmax trên toàn bộ x (thứ tự hàng) ---- */

static int64_t sel_argmax_scan(const mll_tensor *x, int64_t numel) {
    int64_t idx[MLL_MAX_DIMS];
    int64_t off = 0;
    int64_t flat = 0;
    int64_t best_idx = 0;
    double best64 = 0.0;
    float best32 = 0.0f;
    int64_t bestint = 0;
    int32_t d;

    for (d = 0; d < MLL_MAX_DIMS; ++d) {
        idx[d] = 0;
    }
    for (flat = 0; flat < numel; ++flat) {
        if (x->dtype == MLL_F64) {
            double v = sel_load_f64(x, off);
            if (flat == 0 || sel_better_f64(v, flat, best64, best_idx)) {
                best64 = v;
                best_idx = flat;
            }
        } else if (x->dtype == MLL_F32 || x->dtype == MLL_BF16 || x->dtype == MLL_F16) {
            float v = sel_load_f32kind(x, off);
            if (flat == 0 || sel_better_f32(v, flat, best32, best_idx)) {
                best32 = v;
                best_idx = flat;
            }
        } else { /* số nguyên */
            int64_t v = sel_load_int(x, off);
            if (flat == 0 || sel_better_i64(v, flat, bestint, best_idx)) {
                bestint = v;
                best_idx = flat;
            }
        }
        d = x->ndim - 1;
        while (d >= 0) {
            if (idx[d] + 1 < x->shape[d]) {
                idx[d] += 1;
                off += x->stride[d];
                break;
            }
            off -= x->stride[d] * idx[d];
            idx[d] = 0;
            --d;
        }
        if (d < 0) {
            break;
        }
    }
    return best_idx;
}

static mll_status sel_argmax_exec(const mll_tensor *out, const mll_tensor *x) {
    mll_status st;
    uintptr_t olo = 0u, ohi = 0u, xlo = 0u, xhi = 0u;
    int64_t numel;

    /* 1 */
    st = mll_tensor_check(out);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    /* 2 */
    if (out->dtype != MLL_I64) return MLL_E_DTYPE;
    /* 3 */
    if (!sel_supported(x->dtype)) return MLL_E_UNSUPPORTED;
    /* 4 */
    if (out->ndim != 0) return MLL_E_SHAPE;
    numel = sel_checked_numel(x);
    if (numel < 0) return MLL_E_SHAPE;
    /* 7 (ngoại lệ argmax rỗng, trước data NULL; header bước 7) */
    if (numel == 0) return MLL_E_INDEX;
    /* 8 */
    if (out->data == NULL || x->data == NULL) return MLL_E_ARG;
    /* 9 */
    st = mll_tensor_byte_range(out, &olo, &ohi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) return st;
    /* 10 */
    if (mll_ranges_overlap(olo, ohi, xlo, xhi)) return MLL_E_ALIAS;
    /* 11 */
    if (sel_misaligned(out) || sel_misaligned(x)) return MLL_E_LAYOUT;
    /* 12 */
    sel_store_i64(out->data, 0, sel_argmax_scan(x, numel));
    return MLL_OK;
}

/* ---- topk trên chiều cuối ---- */

/* Shape cơ bản của topk (bước 4): ndim và các chiều hàng. Chiều cuối so với
 * k là bước 6, sau khi k đã được kiểm miền ở bước 5. */
static mll_status sel_topk_check_basic_shape(const mll_tensor *values,
                                             const mll_tensor *indices, const mll_tensor *x) {
    int32_t d;
    if (x->ndim < 1) return MLL_E_SHAPE;
    if (values->ndim != x->ndim || indices->ndim != x->ndim) return MLL_E_SHAPE;
    for (d = 0; d < x->ndim - 1; ++d) {
        if (values->shape[d] != x->shape[d] || indices->shape[d] != x->shape[d]) {
            return MLL_E_SHAPE;
        }
    }
    return MLL_OK;
}

static mll_status sel_topk_check_last_shape(const mll_tensor *values,
                                            const mll_tensor *indices, const mll_tensor *x,
                                            int64_t k) {
    if (values->shape[x->ndim - 1] != k || indices->shape[x->ndim - 1] != k) {
        return MLL_E_SHAPE;
    }
    return MLL_OK;
}

static mll_status sel_topk_exec(const mll_tensor *values, const mll_tensor *indices,
                                const mll_tensor *x, int64_t k) {
    mll_status st;
    uintptr_t vlo = 0u, vhi = 0u, ilo = 0u, ihi = 0u, xlo = 0u, xhi = 0u;
    int64_t rows;
    int64_t out_numel;
    int64_t classes;

    /* 1 */
    st = mll_tensor_check(values);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(indices);
    if (st != MLL_OK) return st;
    st = mll_tensor_check(x);
    if (st != MLL_OK) return st;
    /* 2 */
    if (values->dtype != x->dtype) return MLL_E_DTYPE;
    if (indices->dtype != MLL_I64) return MLL_E_DTYPE;
    /* 3 */
    if (!sel_supported(x->dtype)) return MLL_E_UNSUPPORTED;
    /* 4: shape cơ bản (chưa so chiều cuối với k). */
    st = sel_topk_check_basic_shape(values, indices, x);
    if (st != MLL_OK) return st;
    classes = x->shape[x->ndim - 1];
    /* 5: k là dữ liệu runtime (lớp D), trước khi so chiều cuối với k. */
    if (k < 0 || k > classes) return MLL_E_INDEX;
    /* 6: chiều cuối bằng k, và tràn numel. */
    st = sel_topk_check_last_shape(values, indices, x, k);
    if (st != MLL_OK) return st;
    rows = sel_checked_numel(values); /* bằng numel(indices); x có numel = rows*C khi C>0 */
    if (rows < 0) return MLL_E_SHAPE;
    if (sel_checked_numel(x) < 0 || sel_checked_numel(indices) < 0) return MLL_E_SHAPE;
    /* 7 */
    out_numel = rows;
    if (out_numel == 0) return MLL_OK;
    /* 8 */
    if (values->data == NULL || indices->data == NULL || x->data == NULL) return MLL_E_ARG;
    /* 9 */
    st = mll_tensor_byte_range(values, &vlo, &vhi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(indices, &ilo, &ihi);
    if (st != MLL_OK) return st;
    st = mll_tensor_byte_range(x, &xlo, &xhi);
    if (st != MLL_OK) return st;
    /* 10 */
    if (mll_ranges_overlap(vlo, vhi, xlo, xhi) || mll_ranges_overlap(ilo, ihi, xlo, xhi) ||
        mll_ranges_overlap(vlo, vhi, ilo, ihi)) {
        return MLL_E_ALIAS;
    }
    /* 11 */
    st = sel_check_dst_layout(values);
    if (st != MLL_OK) return st;
    st = sel_check_dst_layout(indices);
    if (st != MLL_OK) return st;
    if (sel_misaligned(values) || sel_misaligned(indices) || sel_misaligned(x)) {
        return MLL_E_LAYOUT;
    }
    /* 12: ghi. Hạng của ứng viên j = số phần tử thắng j theo thứ hạng header
     * (toàn phần, phân biệt theo chỉ số khi hòa) nên mỗi hạng có đúng một j;
     * hạng < k thì ghi vào vị trí hạng đó. Không có đường lỗi trong vòng này. */
    {
        int32_t nd = x->ndim;
        int64_t sx_last = x->stride[nd - 1];
        int64_t sv_last = values->stride[nd - 1];
        int64_t si_last = indices->stride[nd - 1];
        int64_t idx[MLL_MAX_DIMS];
        int64_t off_x = 0, off_v = 0, off_i = 0;
        int32_t d;

        for (d = 0; d < MLL_MAX_DIMS; ++d) idx[d] = 0;
        for (;;) {
            int64_t j;
            for (j = 0; j < classes; ++j) {
                int64_t rank = 0;
                int64_t m;
                for (m = 0; m < classes; ++m) {
                    if (m == j) continue;
                    if (x->dtype == MLL_F64) {
                        double vm = sel_load_f64(x, off_x + m * sx_last);
                        double vj = sel_load_f64(x, off_x + j * sx_last);
                        if (sel_better_f64(vm, m, vj, j)) rank += 1;
                    } else if (x->dtype == MLL_F32 || x->dtype == MLL_BF16 ||
                               x->dtype == MLL_F16) {
                        float vm = sel_load_f32kind(x, off_x + m * sx_last);
                        float vj = sel_load_f32kind(x, off_x + j * sx_last);
                        if (sel_better_f32(vm, m, vj, j)) rank += 1;
                    } else {
                        int64_t vm = sel_load_int(x, off_x + m * sx_last);
                        int64_t vj = sel_load_int(x, off_x + j * sx_last);
                        if (sel_better_i64(vm, m, vj, j)) rank += 1;
                    }
                }
                if (rank < k) {
                    if (x->dtype == MLL_F64) {
                        double v = sel_load_f64(x, off_x + j * sx_last);
                        sel_store_value(x->dtype, values->data, off_v + rank * sv_last, v, 0.0f, 0);
                    } else if (x->dtype == MLL_F32 || x->dtype == MLL_BF16 ||
                               x->dtype == MLL_F16) {
                        float v = sel_load_f32kind(x, off_x + j * sx_last);
                        sel_store_value(x->dtype, values->data, off_v + rank * sv_last, 0.0, v, 0);
                    } else {
                        int64_t v = sel_load_int(x, off_x + j * sx_last);
                        sel_store_value(x->dtype, values->data, off_v + rank * sv_last, 0.0, 0.0f, v);
                    }
                    sel_store_i64(indices->data, off_i + rank * si_last, j);
                }
            }
            d = nd - 2;
            while (d >= 0) {
                if (idx[d] + 1 < x->shape[d]) {
                    idx[d] += 1;
                    off_x += x->stride[d];
                    off_v += values->stride[d];
                    off_i += indices->stride[d];
                    break;
                }
                off_x -= x->stride[d] * idx[d];
                off_v -= values->stride[d] * idx[d];
                off_i -= indices->stride[d] * idx[d];
                idx[d] = 0;
                --d;
            }
            if (d < 0) break;
        }
        return MLL_OK;
    }
}

/* ---- Hàm công khai ---- */

MLL_API size_t mll_argmax_workspace(const mll_tensor *out, const mll_tensor *x) {
    (void)out;
    (void)x;
    return 0;
}

MLL_API mll_status mll_argmax(const mll_tensor *out, const mll_tensor *x, void *ws,
                              size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return sel_argmax_exec(out, x);
}

MLL_API size_t mll_topk_workspace(const mll_tensor *values, const mll_tensor *indices,
                                  const mll_tensor *x, int64_t k) {
    (void)values;
    (void)indices;
    (void)x;
    (void)k;
    return 0;
}

MLL_API mll_status mll_topk(const mll_tensor *values, const mll_tensor *indices,
                            const mll_tensor *x, int64_t k, void *ws, size_t ws_bytes) {
    (void)ws;
    (void)ws_bytes;
    return sel_topk_exec(values, indices, x, k);
}

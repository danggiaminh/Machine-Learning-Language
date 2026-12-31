/*
 * matmul.c: out = a @ b cho tensor 2 chiều qua cblas_sgemm/cblas_dgemm của OpenBLAS;
 * cblas_sgemv/cblas_dgemv khi một lát có M == 1 hoặc N == 1, và mll_matmul_rows tính một khoảng hàng
 * của lời gọi 2D để runtime chia cho hai luồng.
 * Phạm vi, layout, NaN, workspace, thứ tự kiểm và mã lỗi: xem matmul.h.
 * DPS: không cấp phát động, không biến toàn cục ghi được, không giữ con trỏ.
 * Mọi kiểm xong trước byte đầu tiên ghi vào out; sau đó không còn đường trả lỗi.
 * Descriptor: mll_matmul chép *out, *a, *b vào bản chụp cục bộ ngay sau kiểm
 * NULL; mọi bước sau, kể cả sau byte ghi đầu tiên vào ws hay out, chỉ đọc bản chụp.
 */
#include <limits.h>

#include "matmul.h"

/*
 * Prototype cblas tự khai báo; không include cblas.h (máy không có header này).
 * Nguồn hằng: chuẩn CBLAS (BLAS Technical Forum Standard, 2001, Annex B, cblas.h):
 *   enum CBLAS_ORDER     {CblasRowMajor = 101, CblasColMajor = 102};
 *   enum CBLAS_TRANSPOSE {CblasNoTrans = 111, CblasTrans = 112, CblasConjTrans = 113};
 * cblas.h của OpenBLAS 0.3.29 dùng đúng các giá trị này.
 * Thứ tự và kiểu tham số chép từ cblas.h của OpenBLAS:
 *   (Order, TransA, TransB, M, N, K, alpha, A, lda, B, ldb, beta, C, ldc).
 * - Tham số enum khai báo là int: x86-64 SysV truyền enum có giá trị vừa int như số nguyên
 *   32 bit trong thanh ghi, nên cùng ABI.
 * - blasint là int 32 bit với libopenblas.so.0 (giao diện LP64). Bản INTERFACE64 (blasint
 *   64 bit) mang tên thư viện khác (libopenblas64*.so); build.rs chỉ link libopenblas.so.0.
 * - const ở tham số truyền theo giá trị không ảnh hưởng ABI.
 * Phép so kết quả số kiểm luôn ABI này: hằng sai thì OpenBLAS báo lỗi tham số và
 * bỏ qua phép tính (out giữ +0), kiểu int sai thì kết quả sai.
 */
void cblas_sgemm(int order, int trans_a, int trans_b, int m, int n, int k, float alpha,
                 const float *a, int lda, const float *b, int ldb, float beta, float *c,
                 int ldc);
void cblas_dgemm(int order, int trans_a, int trans_b, int m, int n, int k, double alpha,
                 const double *a, int lda, const double *b, int ldb, double beta, double *c,
                 int ldc);
/*
 * gemv: cùng nguồn hằng và cùng lập luận ABI như hai hàm gemm ở trên.
 * Thứ tự tham số chép từ cblas.h của OpenBLAS:
 *   (Order, TransA, M, N, alpha, A, lda, X, incX, beta, Y, incY).
 * M, N là số hàng, số cột của A lưu theo Order; NoTrans: y(M) = A·x(N); Trans: y(N) = Aᵀ·x(M).
 */
void cblas_sgemv(int order, int trans, int m, int n, float alpha, const float *a, int lda,
                 const float *x, int incx, float beta, float *y, int incy);
void cblas_dgemv(int order, int trans, int m, int n, double alpha, const double *a, int lda,
                 const double *x, int incx, double beta, double *y, int incy);

enum {
    MM_CBLAS_ROW_MAJOR = 101, /* CblasRowMajor */
    MM_CBLAS_COL_MAJOR = 102, /* CblasColMajor */
    MM_CBLAS_NO_TRANS = 111,  /* CblasNoTrans */
    MM_CBLAS_TRANS = 112      /* CblasTrans */
};

_Static_assert(sizeof(int) == 4, "blasint of libopenblas.so.0 is a 32-bit int");
_Static_assert(sizeof(double) == 8, "double must be binary64");

/* Loại việc sau khi kiểm shape. */
enum {
    MM_EMPTY = 0, /* M = 0 hoặc N = 0: không chạm gì */
    MM_ZERO = 1,  /* K = 0: out = +0 */
    MM_GEMM = 2   /* M, N, K > 0: gọi cblas */
};

typedef struct mm_plan {
    int32_t dtype;
    int32_t kind;
    int64_t m;
    int64_t n;
    int64_t k;
    /* Ngữ cảnh batch sau chuẩn hoá 1D:
     * batch_ndim là số chiều batch của out đã chuẩn hoá; batch_shape là
     * shape batch đã broadcast; stride_a_batch/stride_b_batch/
     * stride_out_batch là stride hiệu dụng theo phần tử của từng chiều
     * batch (0 cho chiều broadcast hoặc chiều vắng mặt). */
    int32_t batch_ndim;
    int64_t batch_shape[MLL_MAX_DIMS];
    int64_t stride_a_batch[MLL_MAX_DIMS];
    int64_t stride_b_batch[MLL_MAX_DIMS];
    int64_t stride_out_batch[MLL_MAX_DIMS];
    int64_t batch_numel;
    size_t elem;
    int trans_a;    /* của a/b theo cách đọc RowMajor: NO_TRANS hoặc TRANS */
    int trans_b;
    int64_t lda;    /* ld của a/b theo cách đọc RowMajor (f32, f64) */
    int64_t ldb;
    int64_t ldc;    /* khoảng cách theo chiều chính của lát out, theo phần tử:
                     * hàng-chính: stride của chiều M; cột-chính: stride của
                     * chiều N (ld của lát C^T) */
    int out_col_major; /* lát out là cột-chính (hàng-chính của C^T) khi bằng 1 */
    int gemm_order;    /* ROW_MAJOR hoặc COL_MAJOR truyền cblas (f32/f64) */
    int gemm_trans_a;  /* TransA truyền cblas (lật so với trans_a nếu COL_MAJOR) */
    int gemm_trans_b;
    int64_t gemm_m;    /* M, N truyền cblas: giữ nguyên M, N của C ở cả hai thứ tự
                        * (buffer cột-chính của C là buffer hàng-chính của C^T,
                        * nên cblas ColMajor vẫn tính C, không phải C^T) */
    int64_t gemm_n;
    int64_t gemm_lda;  /* ld truyền cblas; bằng lda/ldb ở cả hai thứ tự */
    int64_t gemm_ldb;
    size_t seg_a;   /* bf16/f16: byte đoạn f32 của a trong ws, bội MLL_WS_ALIGN */
    size_t seg_b;   /* bf16/f16: byte đoạn f32 của b trong ws, bội MLL_WS_ALIGN */
    size_t ws_need; /* byte ws cần; 0 với f32, f64 và khi kind khác MM_GEMM */
    int layout_done; /* 1 đã chạy mm_plan_layout. Đánh dấu để đường internal
                      * build-plan một lần rồi exec không plan lại. Đường
                      * công khai để 0; mm_exec_planned chạy layout khi chưa có. */
    int exec_done;   /* 1 đã chạy mm_exec_planned qua đường internal.
                      * mll_matmul_exec_planned_internal từ chối exec lần hai
                      * trên cùng một plan bằng MLL_E_ARG. */
    /* Bản chụp 3 descriptor cho đường internal dùng chung giữa ref/backward
     * (xem mll_matmul_build_plan_internal trong matmul.h): plan tự chứa
     * snapshot để mm_exec_planned chỉ đọc plan, không đọc lại descriptor
     * gốc của bên gọi. 3 x 144 = 432 byte; cho vào đây thay vì
     * giữ snapshot cục bộ ở mll_matmul chỉ là dời vị trí, không đổi kích
     * thước sống tối đa của stack khung. Đường công khai mll_matmul tiếp
     * tục snapshot cục bộ như cũ và chỉ truyền con trỏ vào mm_exec_planned
     * (snapshot trong plan chỉ có nghĩa trên đường internal). */
    mll_tensor out_snap;
    mll_tensor a_snap;
    mll_tensor b_snap;
} mm_plan;


/* Shape của chiều (đếm từ trái) `dim` của tensor có ndim gốc `ndim` và
 * shape gốc `shape`, sau khi đã chuẩn hoá lên `target_ndim` chiều.
 * Chiều vắng mặt (phía trái nhất) coi như 1. */
static int64_t mm_dim_at(const int64_t *shape, int32_t ndim, int32_t target_ndim,
                         int32_t dim) {
    int32_t shift = target_ndim - ndim;
    if (dim < shift) {
        return 1;
    }
    return shape[dim - shift];
}

/* Stride hiệu dụng của chiều `dim` (đếm từ trái) sau chuẩn hoá lên
 * `target_ndim` chiều: chiều vắng mặt hoặc chiều broadcast (shape gốc 1
 * trong khi đích > 1) có stride 0; ngược lại giữ stride gốc. */
static int64_t mm_batch_stride(const mll_tensor *t, int32_t target_ndim, int32_t dim,
                               int64_t target_dim_size) {
    int32_t shift = target_ndim - t->ndim;
    int32_t orig;
    if (dim < shift) {
        return 0;
    }
    orig = dim - shift;
    if (t->shape[orig] == 1 && target_dim_size != 1) {
        return 0;
    }
    return t->stride[orig];
}

static int mm_is_half(int32_t dtype) {
    return dtype == MLL_BF16 || dtype == MLL_F16;
}

/* Byte của ma trận f32 rows x cols, làm tròn lên bội MLL_WS_ALIGN. Trả 0 nếu tràn size_t. */
static int mm_f32_segment(int64_t rows, int64_t cols, size_t *seg) {
    const size_t align = (size_t)MLL_WS_ALIGN;
    size_t r = (size_t)rows;
    size_t c = (size_t)cols;
    size_t bytes;

    if (r != 0u && c > SIZE_MAX / r) {
        return 0;
    }
    bytes = r * c;
    if (bytes > SIZE_MAX / sizeof(float)) {
        return 0;
    }
    bytes *= sizeof(float);
    if (bytes > SIZE_MAX - (align - 1u)) {
        return 0;
    }
    *seg = (bytes + (align - 1u)) & ~(align - 1u);
    return 1;
}

/*
 * Ma trận rows x cols (cả hai >= 1), stride (s_row, s_col): có dạng hàng-chính cho cblas
 * RowMajor không, tức phần tử (r, c) ở r * ld + c với ld >= cols. Chiều dài 1 không ràng
 * buộc stride của nó. Trả 1 và ghi *ld khi được.
 */
static int mm_row_major(int64_t rows, int64_t cols, int64_t s_row, int64_t s_col, int64_t *ld) {
    if (cols > 1 && s_col != 1) {
        return 0;
    }
    if (rows == 1) {
        *ld = cols;
        return 1;
    }
    if (s_row < cols) {
        return 0;
    }
    *ld = s_row;
    return 1;
}

/*
 * a hoặc b cho cblas: hàng-chính (CblasNoTrans), hoặc cột-chính (CblasTrans: phần tử (r, c)
 * ở c * ld + r, tức hàng-chính của ma trận chuyển vị cols x rows, ld >= rows).
 * Ưu tiên hàng-chính khi cả hai đều được.
 */
static int mm_input_layout2(int64_t rows, int64_t cols, int64_t s0, int64_t s1,
                            int *trans, int64_t *ld) {
    if (mm_row_major(rows, cols, s0, s1, ld)) {
        *trans = MM_CBLAS_NO_TRANS;
        return 1;
    }
    if (mm_row_major(cols, rows, s1, s0, ld)) {
        *trans = MM_CBLAS_TRANS;
        return 1;
    }
    return 0;
}

/* Stride hàng/cột của lát 2D đã chuẩn hoá tại một lát batch.
 * - a 1 chiều thành hàng [1,K]: s_row không dùng (hàng duy nhất), s_col là
 *   stride gốc duy nhất.
 * - b 1 chiều thành cột [K,1]: s_col không dùng (cột duy nhất), s_row là
 *   stride gốc duy nhất.
 * - ndim >= 2: hai stride cuối của tensor gốc.
 * Vai trò vector được truyền tường minh để hai hợp đồng trên không bị
 * trộn tại điểm gọi. */
static void mm_slice_strides(const mll_tensor *t, int as_row_vec, int as_col_vec,
                             int64_t *s_row, int64_t *s_col) {
    if (as_row_vec) {
        *s_row = t->stride[0];
        *s_col = t->stride[0];
        return;
    }
    if (as_col_vec) {
        *s_row = t->stride[0];
        *s_col = t->stride[0];
        return;
    }
    *s_row = t->stride[t->ndim - 2];
    *s_col = t->stride[t->ndim - 1];
}

/* Kiểm descriptor, dtype, ndim, shape (bước 1-3 trong matmul.h). Không đọc data. */
static mll_status mm_plan_shape(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                mm_plan *p) {
    mll_status st;

    memset(p, 0, sizeof *p);
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(a);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(b);
    if (st != MLL_OK) {
        return st;
    }
    if (a->dtype != out->dtype || b->dtype != out->dtype) {
        return MLL_E_DTYPE;
    }
    switch (out->dtype) {
    case MLL_F64:
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16:
        break;
    case MLL_I64:
    case MLL_I32:
    case MLL_I8:
    case MLL_BOOL:
        /*
         * cblas không có gemm số nguyên; backend CPU
         * chưa làm matmul kiểu này.
         */
        return MLL_E_UNSUPPORTED;
    default:
        return MLL_E_DTYPE; /* không tới được: mll_tensor_check đã lọc mã dtype */
    }
    if (a->ndim == 0 || b->ndim == 0) {
        return MLL_E_SHAPE; /* không nhận tensor 0 chiều */
    }
    /* Chuẩn hoá 1D: a 1 chiều thành hàng [1,K],
     * b 1 chiều thành cột [K,1]; sau phép nhân bỏ chiều đã thêm. Các chiều
     * còn lại (sau khi chuẩn hoá) là batch, broadcast căn phải. */
    {
        const int32_t a_is_vec = (a->ndim == 1);
        const int32_t b_is_vec = (b->ndim == 1);
        const int32_t a_mat_ndim = a_is_vec ? 2 : a->ndim;
        const int32_t b_mat_ndim = b_is_vec ? 2 : b->ndim;
        const int64_t a_rows = a_is_vec ? 1 : a->shape[a->ndim - 2];
        const int64_t a_cols = a_is_vec ? a->shape[0] : a->shape[a->ndim - 1];
        const int64_t b_rows = b_is_vec ? b->shape[0] : b->shape[b->ndim - 2];
        const int64_t b_cols = b_is_vec ? 1 : b->shape[b->ndim - 1];
        const int32_t a_batch_ndim = a_mat_ndim - 2;
        const int32_t b_batch_ndim = b_mat_ndim - 2;
        const int32_t batch_ndim = a_batch_ndim > b_batch_ndim ? a_batch_ndim : b_batch_ndim;
        int64_t expected_shape[MLL_MAX_DIMS];
        int32_t d;
        int32_t expected_ndim;
        int64_t batch_numel;

        if (a_cols != b_rows) {
            return MLL_E_SHAPE;
        }
        /* batch_ndim <= 6 vì ndim gốc <= 8 và hai chiều cuối là ma trận;
         * giới hạn tổng chiều của out đã chặn ở expected_ndim bên dưới. */
        /* Shape batch đã broadcast, căn phải. */
        batch_numel = 1;
        for (d = 0; d < batch_ndim; ++d) {
            const int64_t da = mm_dim_at(a->shape, a_mat_ndim, batch_ndim + 2, d);
            const int64_t db = mm_dim_at(b->shape, b_mat_ndim, batch_ndim + 2, d);
            int64_t bd;
            if (da == db) {
                bd = da;
            } else if (da == 1) {
                bd = db;
            } else if (db == 1) {
                bd = da;
            } else {
                return MLL_E_SHAPE;
            }
            p->batch_shape[d] = bd;
            if (bd != 0 && batch_numel > INT64_MAX / bd) {
                return MLL_E_SHAPE;
            }
            batch_numel *= bd;
        }
        for (d = 0; d < batch_ndim; ++d) {
            p->stride_a_batch[d] = mm_batch_stride(a, batch_ndim + 2, d, p->batch_shape[d]);
            p->stride_b_batch[d] = mm_batch_stride(b, batch_ndim + 2, d, p->batch_shape[d]);
        }
        /* Shape out kỳ vọng: batch + ([M] nếu a không phải vec) + ([N] nếu
         * b không phải vec), với M/N đã chuẩn hoá. Trường hợp cả hai đều
         * 1 chiều: out [] (batch rỗng). */
        expected_ndim = batch_ndim + (a_is_vec ? 0 : 1) + (b_is_vec ? 0 : 1);
        if (expected_ndim > MLL_MAX_DIMS) {
            return MLL_E_SHAPE;
        }
        for (d = 0; d < batch_ndim; ++d) {
            expected_shape[d] = p->batch_shape[d];
        }
        {
            int32_t e = batch_ndim;
            if (!a_is_vec) {
                expected_shape[e++] = a_rows;
            }
            if (!b_is_vec) {
                expected_shape[e++] = b_cols;
            }
        }
        if (out->ndim != expected_ndim) {
            return MLL_E_SHAPE;
        }
        for (d = 0; d < expected_ndim; ++d) {
            if (out->shape[d] != expected_shape[d]) {
                return MLL_E_SHAPE;
            }
        }
        /* Stride batch của out suy từ descriptor thật của out (không chế). */
        for (d = 0; d < batch_ndim; ++d) {
            p->stride_out_batch[d] = out->stride[d];
        }
        p->batch_ndim = batch_ndim;
        p->batch_numel = batch_numel;
        p->dtype = out->dtype;
        p->elem = mll_dtype_size(out->dtype);
        p->m = a_rows;
        p->k = a_cols;
        p->n = b_cols;
        p->trans_a = MM_CBLAS_NO_TRANS;
        p->trans_b = MM_CBLAS_NO_TRANS;
        if (p->batch_numel == 0 || p->m == 0 || p->n == 0) {
            p->kind = MM_EMPTY;
        } else if (p->k == 0) {
            p->kind = MM_ZERO;
        } else {
            p->kind = MM_GEMM;
        }
        return MLL_OK;
    }
}

/* Kiểm layout, giới hạn int của cblas, tính ws (bước 7 trong matmul.h).
 * Layout được kiểm trên lát 2D đã chuẩn hoá (một lần, vì mọi lát batch
 * dùng chung hai stride cuối và cùng hình dạng M x K / K x N của lát).
 * Không đọc data. */
static mll_status mm_plan_layout(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                 mm_plan *p) {
    size_t seg_c = 0;
    int64_t out_s_row = 0;
    int64_t out_s_col = 0;
    int64_t a_s_row = 0;
    int64_t a_s_col = 0;
    int64_t b_s_row = 0;
    int64_t b_s_col = 0;

    if (p->kind == MM_EMPTY) {
        return MLL_OK;
    }
    /* Stride lát của out suy theo các chiều ma trận CÒN GIỮ sau chuẩn hoá
     * 1D: vị trí của M trong out là batch_ndim (nếu a không phải vec),
     * vị trí của N là batch_ndim + (a không vec ? 1 : 0) (nếu b không
     * phải vec). Chiều đã loại đặt stride bằng chiều còn lại (hoặc 0 khi
     * cả hai vec, lát [1,1]) vì mm_row_major bỏ qua chiều kích thước 1.
     * Lưu ý: khi b là vec và a có batch,
     * out->stride[ndim-2] là stride batch cuối, KHÔNG phải stride của M. */
    {
        const int32_t a_is_vec = (a->ndim == 1);
        const int32_t b_is_vec = (b->ndim == 1);
        if (!a_is_vec && !b_is_vec) {
            out_s_row = out->stride[p->batch_ndim];
            out_s_col = out->stride[p->batch_ndim + 1];
        } else if (!a_is_vec && b_is_vec) {
            out_s_row = out->stride[p->batch_ndim];
            out_s_col = out_s_row;
        } else if (a_is_vec && !b_is_vec) {
            out_s_col = out->stride[p->batch_ndim];
            out_s_row = out_s_col;
        } else {
            out_s_row = 0;
            out_s_col = 0;
        }
    }
    /* out nhận hàng-chính hoặc cột-chính của lát (đối xứng qua chuyển vị):
     * cột-chính của C [M,N] là hàng-chính của C^T [N,M], ld là stride của
     * chiều N. Hàng-chính được ưu tiên khi cả hai cùng thỏa, nhất quán với
     * mm_input_layout2 ở a/b. Cả hai dạng đều loại stride 0 ở chiều dài
     * hơn 1 của lát.
     * Với batch, các chiều batch của out còn phải không tự chồng: kiểm
     * bằng điều kiện reach (theo stride tăng dần, mỗi stride lớn hơn tổng
     * stride * (kích thước - 1) của các chiều trước) trên toàn bộ (batch, M, N)
     * đã chuẩn hoá của out, trừ các chiều đã loại ở lát. Điều kiện này chỉ
     * đọc stride/shape thật nên không phụ thuộc chiều chính của lát. */
    if (mm_row_major(p->m, p->n, out_s_row, out_s_col, &p->ldc)) {
        p->out_col_major = 0;
    } else if (mm_row_major(p->n, p->m, out_s_col, out_s_row, &p->ldc)) {
        p->out_col_major = 1;
    } else {
        return MLL_E_LAYOUT;
    }
    if (p->batch_ndim > 0) {
        int64_t reach = 0;
        int64_t sorted_stride[MLL_MAX_DIMS];
        int64_t sorted_shape[MLL_MAX_DIMS];
        int32_t cnt = 0;
        int32_t d;
        /* Gom (stride, shape) của mọi chiều out có kích thước > 1: chiều
         * batch từ p->stride_out_batch, rồi (M,N) của lát khi > 1. */
        for (d = 0; d < p->batch_ndim; ++d) {
            if (p->batch_shape[d] > 1) {
                if (p->stride_out_batch[d] == 0) {
                    return MLL_E_LAYOUT;
                }
                sorted_stride[cnt] = p->stride_out_batch[d];
                sorted_shape[cnt] = p->batch_shape[d];
                ++cnt;
            }
        }
        if (p->m > 1) {
            sorted_stride[cnt] = out_s_row;
            sorted_shape[cnt] = p->m;
            ++cnt;
        }
        if (p->n > 1) {
            sorted_stride[cnt] = out_s_col;
            sorted_shape[cnt] = p->n;
            ++cnt;
        }
        /* Sắp tăng dần theo stride (cnt <= 8). */
        {
            int32_t i;
            for (i = 1; i < cnt; ++i) {
                int64_t ks = sorted_stride[i];
                int64_t kn = sorted_shape[i];
                int32_t j = i - 1;
                while (j >= 0 && sorted_stride[j] > ks) {
                    sorted_stride[j + 1] = sorted_stride[j];
                    sorted_shape[j + 1] = sorted_shape[j];
                    --j;
                }
                sorted_stride[j + 1] = ks;
                sorted_shape[j + 1] = kn;
            }
        }
        for (d = 0; d < cnt; ++d) {
            if (sorted_stride[d] <= reach) {
                return MLL_E_LAYOUT;
            }
            if (sorted_stride[d] > (INT64_MAX - reach) / (sorted_shape[d] - 1)) {
                /* Không tới được trong mll_matmul (byte-range toàn tensor đã
                 * chặn cùng tổng ở bước 6); giữ cùng mã cho nhất quán và
                 * cho mll_matmul_workspace (mô tả bị từ chối trả 0). */
                return MLL_E_SHAPE;
            }
            reach += sorted_stride[d] * (sorted_shape[d] - 1);
        }
    }
    if (p->kind == MM_ZERO) {
        return MLL_OK;
    }
    mm_slice_strides(a, a->ndim == 1 ? 1 : 0, 0, &a_s_row, &a_s_col);
    mm_slice_strides(b, 0, b->ndim == 1 ? 1 : 0, &b_s_row, &b_s_col);
    if (!mm_input_layout2(p->m, p->k, a_s_row, a_s_col, &p->trans_a, &p->lda) ||
        !mm_input_layout2(p->k, p->n, b_s_row, b_s_col, &p->trans_b, &p->ldb)) {
        return MLL_E_LAYOUT;
    }
    /* Tham số cblas f32/f64 suy ra một lần tại đây. Hàng-chính: như cũ.
     * Cột-chính: buffer của lát C [M,N] cột-chính chính là buffer hàng-chính
     * của C^T, nên gọi CblasColMajor tính thẳng C với (M, N, K,
     * flip(trans_a), flip(trans_b), A, lda, B, ldb, C, ldc) — theo đẳng thức
     * hoán đổi RowMajor/ColMajor chuẩn của cblas, đây đúng là lời gọi
     * RowMajor tính C^T = B^T·A^T với (N, M, flip(trans_b), flip(trans_a),
     * B, ldb, A, lda, C, ldc) trên cùng các buffer. lda/ldb giữ nguyên vì
     * buffer hàng-chính của ma trận chuyển vị cũng là buffer cột-chính với
     * cùng ld; chỉ hai cờ Trans lật và ldc lấy theo lát đã hoán. Mỗi số
     * hạng tích a[i][k]·b[k][j] và chiều co K giữ nguyên; thứ tự cộng của
     * OpenBLAS có thể khác đường RowMajor ở mức tử vi (xem matmul.h). */
    if (p->out_col_major) {
        p->gemm_order = MM_CBLAS_COL_MAJOR;
        p->gemm_trans_a = (p->trans_a == MM_CBLAS_NO_TRANS) ? MM_CBLAS_TRANS : MM_CBLAS_NO_TRANS;
        p->gemm_trans_b = (p->trans_b == MM_CBLAS_NO_TRANS) ? MM_CBLAS_TRANS : MM_CBLAS_NO_TRANS;
    } else {
        p->gemm_order = MM_CBLAS_ROW_MAJOR;
        p->gemm_trans_a = p->trans_a;
        p->gemm_trans_b = p->trans_b;
    }
    p->gemm_m = p->m;
    p->gemm_n = p->n;
    p->gemm_lda = p->lda;
    p->gemm_ldb = p->ldb;
    /* cblas nhận int 32 bit: từ chối thay vì ép kiểu cụt âm thầm. */
    if (p->m > INT_MAX || p->n > INT_MAX || p->k > INT_MAX) {
        return MLL_E_UNSUPPORTED;
    }
    if (mm_is_half(p->dtype)) {
        /* cblas chỉ thấy bộ đệm f32 liền trong ws (ld = K, N, N), không thấy ld của a, b, out. */
        if (!mm_f32_segment(p->m, p->k, &p->seg_a) || !mm_f32_segment(p->k, p->n, &p->seg_b) ||
            !mm_f32_segment(p->m, p->n, &seg_c) || p->seg_b > SIZE_MAX - p->seg_a ||
            seg_c > SIZE_MAX - p->seg_a - p->seg_b) {
            return MLL_E_UNSUPPORTED;
        }
        p->ws_need = p->seg_a + p->seg_b + seg_c;
    } else if (p->lda > INT_MAX || p->ldb > INT_MAX || p->ldc > INT_MAX) {
        return MLL_E_UNSUPPORTED;
    }
    return MLL_OK;
}

static int mm_aligned(const void *ptr, size_t elem) {
    return ((uintptr_t)ptr % (uintptr_t)elem) == 0u;
}

/*
 * Tham số cblas_?gemv thay cho một lời gọi gemm (luật ở matmul.h, mục gemv).
 * Ma trận của gemv lưu theo cùng order với lời gọi gemm.
 */
typedef struct mm_gemv {
    int mat_is_b;  /* 0: ma trận là A, vectơ x là B; 1: ma trận là B, vectơ x là A */
    int trans;     /* MM_CBLAS_NO_TRANS hoặc MM_CBLAS_TRANS truyền cho gemv */
    int64_t rows;  /* số hàng, số cột của ma trận lưu theo order */
    int64_t cols;
    int64_t ld;
    int64_t incx;
    int64_t incy;
} mm_gemv;

/*
 * Lời gọi gemm (order, ta, tb, m, n, k, A lda, B ldb, C ldc), m, n, k >= 1, tính C = op(A)·op(B).
 * Trả 1 và điền *g khi lời gọi có dạng gemv tương đương (n == 1, hoặc m == 1) và mọi tham số qua
 * kiểm của cblas_?gemv; trả 0 khi phải giữ gemm. Không đọc data.
 * - n == 1: y(m) = op(A)·x(k); x là cột 0 của op(B), y là cột 0 của C.
 * - m == 1, n >= 2: y(n) = op(B)ᵀ·a(k); a là hàng 0 của op(A), y là hàng 0 của C.
 * Bước của vectơ suy từ vị trí phần tử: RowMajor (i, j) ở i*ld + j, ColMajor ở i + j*ld.
 * Hỏng nếu sai: xerbla của OpenBLAS in lỗi rồi bỏ qua phép tính, out không được ghi (beta = 0 không
 * zero trước). Phòng: kiểm đúng điều kiện của interface/gemv.c (ld >= max(1, số cột) với RowMajor,
 * >= max(1, số hàng) với ColMajor; inc khác 0, ở đây đòi >= 1) cộng giới hạn int 32 bit; không đạt
 * thì trả 0 để giữ gemm. Chi phí: vài phép so số nguyên mỗi lát.
 */
static int mm_gemv_plan(int order, int ta, int tb, int64_t m, int64_t n, int64_t k, int64_t lda,
                        int64_t ldb, int64_t ldc, mm_gemv *g) {
    const int row_major = (order == MM_CBLAS_ROW_MAJOR);
    int64_t need;

    if (order != MM_CBLAS_ROW_MAJOR && order != MM_CBLAS_COL_MAJOR) {
        return 0;
    }
    if ((ta != MM_CBLAS_NO_TRANS && ta != MM_CBLAS_TRANS) ||
        (tb != MM_CBLAS_NO_TRANS && tb != MM_CBLAS_TRANS) || m < 1 || n < 1 || k < 1) {
        return 0;
    }
    if (n == 1) {
        /* A lưu (m, k) khi ta = NoTrans, (k, m) khi Trans; gemv cùng cờ ta. */
        g->mat_is_b = 0;
        g->trans = ta;
        g->rows = (ta == MM_CBLAS_NO_TRANS) ? m : k;
        g->cols = (ta == MM_CBLAS_NO_TRANS) ? k : m;
        g->ld = lda;
        /* x[kk] = op(B)[kk][0]: tb = NoTrans là B[kk][0], Trans là B[0][kk]. */
        if (tb == MM_CBLAS_NO_TRANS) {
            g->incx = row_major ? ldb : 1;
        } else {
            g->incx = row_major ? 1 : ldb;
        }
        g->incy = row_major ? ldc : 1; /* y[i] = C[i][0] */
    } else if (m == 1) {
        /* B lưu (k, n) khi tb = NoTrans (gemv Trans), (n, k) khi Trans (gemv NoTrans). */
        g->mat_is_b = 1;
        g->trans = (tb == MM_CBLAS_NO_TRANS) ? MM_CBLAS_TRANS : MM_CBLAS_NO_TRANS;
        g->rows = (tb == MM_CBLAS_NO_TRANS) ? k : n;
        g->cols = (tb == MM_CBLAS_NO_TRANS) ? n : k;
        g->ld = ldb;
        /* x[kk] = op(A)[0][kk]: ta = NoTrans là A[0][kk], Trans là A[kk][0]. */
        if (ta == MM_CBLAS_NO_TRANS) {
            g->incx = row_major ? 1 : lda;
        } else {
            g->incx = row_major ? lda : 1;
        }
        g->incy = row_major ? 1 : ldc; /* y[j] = C[0][j] */
    } else {
        return 0;
    }
    need = row_major ? g->cols : g->rows;
    if (need < 1) {
        need = 1;
    }
    if (g->ld < need || g->incx < 1 || g->incy < 1 || g->rows > INT_MAX || g->cols > INT_MAX ||
        g->ld > INT_MAX || g->incx > INT_MAX || g->incy > INT_MAX) {
        return 0;
    }
    return 1;
}

/*
 * Một lời gọi cblas_?gemm (is_f64 chọn d/s), alpha = 1, beta = 0, đúng tham số truyền vào. Bên gọi
 * đã kiểm m, n, k, ld <= INT_MAX (mm_plan_layout). beta = 0 không đọc C (matmul.h).
 */
static void mm_gemm_call(int is_f64, int order, int ta, int tb, int64_t m, int64_t n, int64_t k,
                         const void *a, int64_t lda, const void *b, int64_t ldb, void *c,
                         int64_t ldc) {
    if (is_f64) {
        cblas_dgemm(order, ta, tb, (int)m, (int)n, (int)k, 1.0, (const double *)a, (int)lda,
                    (const double *)b, (int)ldb, 0.0, (double *)c, (int)ldc);
    } else {
        cblas_sgemm(order, ta, tb, (int)m, (int)n, (int)k, 1.0f, (const float *)a, (int)lda,
                    (const float *)b, (int)ldb, 0.0f, (float *)c, (int)ldc);
    }
}

/*
 * Tích của một lát: cblas_?gemv khi mm_gemv_plan nhận (n == 1 hoặc m == 1), ngược lại gemm như cũ.
 * alpha = 1, beta = 0; gemv với beta = 0 không đọc y (đo, xem matmul.h), nên out không cần zero trước.
 */
static void mm_product_call(int is_f64, int order, int ta, int tb, int64_t m, int64_t n, int64_t k,
                            const void *a, int64_t lda, const void *b, int64_t ldb, void *c,
                            int64_t ldc) {
    mm_gemv g;

    if (mm_gemv_plan(order, ta, tb, m, n, k, lda, ldb, ldc, &g)) {
        const void *mat = g.mat_is_b ? b : a;
        const void *vec = g.mat_is_b ? a : b;

        if (is_f64) {
            cblas_dgemv(order, g.trans, (int)g.rows, (int)g.cols, 1.0, (const double *)mat,
                        (int)g.ld, (const double *)vec, (int)g.incx, 0.0, (double *)c,
                        (int)g.incy);
        } else {
            cblas_sgemv(order, g.trans, (int)g.rows, (int)g.cols, 1.0f, (const float *)mat,
                        (int)g.ld, (const float *)vec, (int)g.incx, 0.0f, (float *)c,
                        (int)g.incy);
        }
        return;
    }
    mm_gemm_call(is_f64, order, ta, tb, m, n, k, a, lda, b, ldb, c, ldc);
}

/*
 * Ghi +0 (mọi bit 0) vào ma trận hàng-chính rows x cols, khoảng cách hàng ld phần tử.
 * Gọi sau khi layout và khoảng byte đã kiểm, nên mọi offset nằm trong vùng của tensor.
 */
static void mm_zero_rows(void *base, int64_t rows, int64_t cols, int64_t ld, size_t elem) {
    unsigned char *dst = (unsigned char *)base;
    size_t row_bytes = (size_t)cols * elem;
    int64_t r;

    if (rows == 1 || ld == cols) {
        memset(dst, 0, (size_t)rows * row_bytes);
        return;
    }
    for (r = 0; r < rows; ++r) {
        memset(dst + (size_t)r * (size_t)ld * elem, 0, row_bytes);
    }
}

/*
 * Ghi +0 vào lát out theo chiều chính đã kiểm trong plan: hàng-chính ghi
 * theo hàng của C [M,N]; cột-chính ghi theo hàng của C^T [N,M] (tức theo
 * cột của C), ldc là khoảng cách theo chiều chính của lát. Ngữ nghĩa +0
 * không đổi; chỉ hướng duyệt bộ nhớ khác.
 */
static void mm_zero_out(unsigned char *base, const mm_plan *p) {
    if (p->out_col_major) {
        mm_zero_rows(base, p->n, p->m, p->ldc, p->elem);
    } else {
        mm_zero_rows(base, p->m, p->n, p->ldc, p->elem);
    }
}

/* Đổi lát bf16/f16 đã chuẩn hoá thành f32 hàng-chính liền [rows*cols];
 * chính xác. `base` là con trỏ phần tử đầu của lát (đã cộng offset batch
 * đã kiểm); s0/s1 là stride lát theo phần tử. */
static void mm_widen_slice(const void *base, int64_t rows, int64_t cols, int64_t s0,
                           int64_t s1, int is_bf16, float *dst) {
    const uint16_t *src = (const uint16_t *)base;
    int64_t r;
    int64_t c;

    for (r = 0; r < rows; ++r) {
        const uint16_t *row = src + r * s0;
        float *d = dst + r * cols;
        for (c = 0; c < cols; ++c) {
            uint16_t h = row[c * s1];
            d[c] = is_bf16 ? mll_bf16_to_f32(h) : mll_f16_to_f32(h);
        }
    }
}

/* f32 hàng-chính liền [rows*cols] sang out bf16/f16 hàng-chính (khoảng cách hàng ld); RNE một lần. */
static void mm_narrow(const float *src, int is_bf16, int64_t rows, int64_t cols, int64_t ld,
                      uint16_t *dst) {
    int64_t r;
    int64_t c;

    for (r = 0; r < rows; ++r) {
        const float *s = src + r * cols;
        uint16_t *d = dst + r * ld;
        for (c = 0; c < cols; ++c) {
            d[c] = is_bf16 ? mll_f32_to_bf16(s[c]) : mll_f32_to_f16(s[c]);
        }
    }
}

/* Như mm_narrow nhưng ghi cột-chính: phần tử (r, c) ở c * ld + r. */
static void mm_narrow_col_major(const float *src, int is_bf16, int64_t rows, int64_t cols,
                                int64_t ld, uint16_t *dst) {
    int64_t r;
    int64_t c;

    for (c = 0; c < cols; ++c) {
        uint16_t *d = dst + c * ld;
        for (r = 0; r < rows; ++r) {
            float v = src[r * cols + c];
            d[r] = is_bf16 ? mll_f32_to_bf16(v) : mll_f32_to_f16(v);
        }
    }
}

/*
 * bf16/f16: a, b sang f32 trong ws, cblas_sgemm cộng dồn f32, làm tròn RNE khi ghi out.
 * Hàm đọc b và out sau byte ghi đầu tiên vào ws, nên out, a, b phải là bản chụp của mll_matmul,
 * không bao giờ là con trỏ của bên gọi.
 */
static void mm_gemm_half_slice(const void *a_base, const void *b_base, void *out_base,
                               int64_t a_s0, int64_t a_s1, int64_t b_s0, int64_t b_s1,
                               const mm_plan *p, void *ws) {
    unsigned char *w = (unsigned char *)ws;
    float *fa = (float *)w;
    float *fb = (float *)(w + p->seg_a);
    float *fc = (float *)(w + p->seg_a + p->seg_b);
    int is_bf16 = (p->dtype == MLL_BF16);

    mm_widen_slice(a_base, p->m, p->k, a_s0, a_s1, is_bf16, fa);
    mm_widen_slice(b_base, p->k, p->n, b_s0, b_s1, is_bf16, fb);
    /* Không zero fc: cblas_sgemm với beta = 0 không đọc C trên OpenBLAS 0.3.29 đã ghim, cblas_sgemv
     * với beta = 0 không đọc y (đo, xem matmul.h); kết quả như thể fc đã là +0. N == 1 hoặc
     * M == 1 thì đi gemv (mm_product_call), ngược lại gemm RowMajor NN như cũ. */
    mm_product_call(0, MM_CBLAS_ROW_MAJOR, MM_CBLAS_NO_TRANS, MM_CBLAS_NO_TRANS, p->m, p->n, p->k,
                    fa, p->k, fb, p->n, fc, p->n);
    if (p->out_col_major) {
        mm_narrow_col_major(fc, is_bf16, p->m, p->n, p->ldc, (uint16_t *)out_base);
    } else {
        mm_narrow(fc, is_bf16, p->m, p->n, p->ldc, (uint16_t *)out_base);
    }
}

MLL_API size_t mll_matmul_workspace(const mll_tensor *out, const mll_tensor *a,
                                    const mll_tensor *b) {
    mm_plan p;

    if (mm_plan_shape(out, a, b, &p) != MLL_OK || mm_plan_layout(out, a, b, &p) != MLL_OK) {
        return 0;
    }
    return p.ws_need;
}

/*
 * Bản chụp descriptor: chép cả struct *src (144 byte) vào *dst và trả dst.
 * src NULL thì trả NULL, không chép: mm_plan_shape trả MLL_E_ARG cho descriptor NULL đầu tiên
 * theo thứ tự out, a, b (bước 1 của matmul.h), như khi chưa có bản chụp.
 */
static const mll_tensor *mm_snapshot(const mll_tensor *src, mll_tensor *dst) {
    if (src == NULL) {
        return NULL;
    }
    *dst = *src;
    return dst;
}

/*
 * Thân sau-plan của mll_matmul (planned-exec): mọi bước kiểm nhịp-sau-plan
 * (data NULL, khoảng byte/alias, layout, căn lề, ws) và vòng chạy GEMM, dùng
 * chung cho mll_matmul và đường internal. out/a/b là bản chụp (ở mll_matmul
 * là cục bộ của khung gọi; ở đường internal là snapshot trong mm_plan),
 * không bao giờ là descriptor gốc của bên gọi. Plan *p truyền
 * theo con trỏ non-const vì khi layout_done chưa đặt, mm_plan_layout (bước 7)
 * ghi thêm trường vào plan tại chỗ; sau bước đó plan chỉ được đọc. Trên đường
 * internal, build đã đặt layout_done nên exec không plan lại.
 * Thân tách thành mm_exec_check (bước 4-9, không ghi byte nào) và mm_exec_run (vòng
 * chạy) để mll_matmul_rows dùng đúng chuỗi kiểm này.
 */
static mll_status mm_exec_check(mm_plan *p, const mll_tensor *out, const mll_tensor *a,
                                const mll_tensor *b, void *ws, size_t ws_bytes) {
    mll_status st;
    uintptr_t out_lo = 0;
    uintptr_t out_hi = 0;
    uintptr_t a_lo = 0;
    uintptr_t a_hi = 0;
    uintptr_t b_lo = 0;
    uintptr_t b_hi = 0;
    int reads_inputs;

    if (p->kind == MM_EMPTY) {
        return MLL_OK; /* out có numel = 0 */
    }
    reads_inputs = (p->kind == MM_GEMM); /* K = 0: a, b rỗng, không đọc */

    if (out->data == NULL || (reads_inputs && (a->data == NULL || b->data == NULL))) {
        return MLL_E_ARG;
    }

    /*
     * Alias: khoảng byte bảo thủ; tràn số là MLL_E_SHAPE. Kiểm này cũng bảo đảm mọi offset
     * phần tử dùng bên dưới không tràn int64 và nằm trong không gian địa chỉ.
     */
    st = mll_tensor_byte_range(out, &out_lo, &out_hi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(a, &a_lo, &a_hi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(b, &b_lo, &b_hi);
    if (st != MLL_OK) {
        return st;
    }
    if (mll_ranges_overlap(out_lo, out_hi, a_lo, a_hi) ||
        mll_ranges_overlap(out_lo, out_hi, b_lo, b_hi)) {
        return MLL_E_ALIAS;
    }

    if (!p->layout_done) {
        st = mm_plan_layout(out, a, b, p);
        if (st != MLL_OK) {
            return st;
        }
        p->layout_done = 1;
    }
    if (!mm_aligned(out->data, p->elem) ||
        (reads_inputs && (!mm_aligned(a->data, p->elem) || !mm_aligned(b->data, p->elem)))) {
        return MLL_E_LAYOUT;
    }

    if (p->ws_need > 0u) {
        uintptr_t ws_lo = (uintptr_t)ws;
        uintptr_t ws_hi;

        if (ws == NULL || ws_bytes < p->ws_need || ws_lo % (uintptr_t)MLL_WS_ALIGN != 0u ||
            p->ws_need > UINTPTR_MAX - ws_lo) {
            return MLL_E_WORKSPACE;
        }
        ws_hi = ws_lo + p->ws_need;
        if (mll_ranges_overlap(ws_lo, ws_hi, out_lo, out_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, a_lo, a_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, b_lo, b_hi)) {
            return MLL_E_ALIAS;
        }
    }
    return MLL_OK;
}

/*
 * Vòng chạy của mll_matmul; chỉ gọi sau khi mm_exec_check trả MLL_OK và kind khác MM_EMPTY.
 * Từ đây không còn đường trả lỗi; out chỉ bị ghi trong hàm này.
 * Duyệt mọi lát batch đã broadcast theo thứ tự hàng của out đã chuẩn
 * hoá; mỗi lát đi qua đúng đường 2D (cblas với beta = 0, hoặc
 * widen/gemm/narrow), chỉ khác con trỏ gốc của lát. Lát có N == 1 hoặc
 * M == 1 gọi cblas_?gemv thay gemm (mm_product_call).
 * Offset của mỗi lát nằm trong [0, span) đã kiểm ở các bước trên:
 * tổng offset batch cộng offset trong lát không vượt reach của tensor,
 * và phép cộng các stride batch có kiểm tràn ở mm_plan_shape (tích
 * batch) cùng mll_tensor_byte_range (reach từng tensor).
 */
static void mm_exec_run(const mm_plan *p, const mll_tensor *out, const mll_tensor *a,
                        const mll_tensor *b, void *ws) {
    {
        int64_t batch_index[MLL_MAX_DIMS];
        int64_t a_off = 0;
        int64_t b_off = 0;
        int64_t out_off = 0;
        int64_t flat;
        int32_t d;

        for (d = 0; d < MLL_MAX_DIMS; ++d) {
            batch_index[d] = 0;
        }
        for (flat = 0; flat < p->batch_numel; ++flat) {
            int64_t a_s_row = 0;
            int64_t a_s_col = 0;
            int64_t b_s_row = 0;
            int64_t b_s_col = 0;
            unsigned char *a_base;
            unsigned char *b_base;
            unsigned char *out_base;

            mm_slice_strides(a, a->ndim == 1 ? 1 : 0, 0, &a_s_row, &a_s_col);
            mm_slice_strides(b, 0, b->ndim == 1 ? 1 : 0, &b_s_row, &b_s_col);
            a_base = (unsigned char *)a->data + (size_t)a_off * p->elem;
            b_base = (unsigned char *)b->data + (size_t)b_off * p->elem;
            out_base = (unsigned char *)out->data + (size_t)out_off * p->elem;

            if (p->kind == MM_ZERO) {
                mm_zero_out(out_base, p);
            } else if (mm_is_half(p->dtype)) {
                mm_gemm_half_slice(a_base, b_base, out_base, a_s_row, a_s_col, b_s_row,
                                   b_s_col, p, ws);
            } else {
                /* Không zero out trước: cblas_?gemm với beta = 0 không đọc C trên OpenBLAS 0.3.29
                 * đã ghim, cblas_?gemv với beta = 0 không đọc y (xem matmul.h); kết quả như thể out
                 * đã là +0. N == 1 hoặc M == 1 thì đi gemv (mm_product_call), ngược lại đúng lời gọi
                 * gemm cũ (cùng tham số, cùng ép kiểu int). dtype ở nhánh này là f32 hoặc f64. */
                mm_product_call(p->dtype == MLL_F64, p->gemm_order, p->gemm_trans_a,
                                p->gemm_trans_b, p->gemm_m, p->gemm_n, p->k, a_base, p->gemm_lda,
                                b_base, p->gemm_ldb, out_base, p->ldc);
            }

            /* Tiến chỉ số batch như bộ đếm hỗn hợp, chiều cuối chạy nhanh nhất. */
            d = p->batch_ndim - 1;
            while (d >= 0) {
                if (batch_index[d] + 1 < p->batch_shape[d]) {
                    batch_index[d] += 1;
                    a_off += p->stride_a_batch[d];
                    b_off += p->stride_b_batch[d];
                    out_off += p->stride_out_batch[d];
                    break;
                }
                a_off -= p->stride_a_batch[d] * batch_index[d];
                b_off -= p->stride_b_batch[d] * batch_index[d];
                out_off -= p->stride_out_batch[d] * batch_index[d];
                batch_index[d] = 0;
                --d;
            }
        }
    }
}

/*
 * Thân sau-plan của mll_matmul và của đường internal: mm_exec_check (bước 4-9, chưa ghi byte nào)
 * rồi mm_exec_run. MM_EMPTY trả MLL_OK ngay, không chạm data.
 */
static mll_status mm_exec_planned(mm_plan *p, const mll_tensor *out, const mll_tensor *a,
                                  const mll_tensor *b, void *ws, size_t ws_bytes) {
    mll_status st = mm_exec_check(p, out, a, b, ws, ws_bytes);

    if (st != MLL_OK || p->kind == MM_EMPTY) {
        return st;
    }
    mm_exec_run(p, out, a, b, ws);
    return MLL_OK;
}

MLL_API mll_status mll_matmul(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                              void *ws, size_t ws_bytes) {
    mll_tensor out_snap;
    mll_tensor a_snap;
    mll_tensor b_snap;
    mm_plan p;
    mll_status st;

    /*
     * Từ đây out, a, b trỏ tới bản chụp cục bộ (hoặc NULL), không còn trỏ
     * descriptor của bên gọi; không dòng nào bên dưới đọc descriptor của bên gọi. Descriptor
     * nằm trong vùng kernel ghi (khoảng byte của out, need byte đầu của ws) là vi phạm tiền
     * điều kiện của bên gọi; khi đó lần ghi vào out hay ws chỉ đè descriptor gốc, kernel
     * vẫn dùng giá trị đã chụp, nên kết quả và vùng ghi như khi descriptor nằm ngoài.
     */
    out = mm_snapshot(out, &out_snap);
    a = mm_snapshot(a, &a_snap);
    b = mm_snapshot(b, &b_snap);

    st = mm_plan_shape(out, a, b, &p);
    if (st != MLL_OK) {
        return st;
    }
    /* mm_exec_planned giữ thứ tự kiểm từ bước 4 (rỗng/data/byte-range) như cũ. */
    return mm_exec_planned(&p, out, a, b, ws, ws_bytes);
}

/* Bội bắt buộc của điểm chia hàng của mll_matmul_rows (lý do ở matmul.h, mục mll_matmul_rows). */
enum { MM_ROWS_ALIGN = 12 };

/*
 * mll_matmul_rows (hợp đồng ở matmul.h): các hàng [row_begin, row_end) của out = a @ b.
 * Thứ tự: bản chụp descriptor như mll_matmul, mm_plan_shape (bước 1-3), mm_exec_check
 * (bước 4-9), y hệt mll_matmul và chưa ghi byte nào; rồi lọc vùng chia được (MLL_E_UNSUPPORTED, chưa
 * ghi byte nào); chỉ sau đó mới ghi.
 * - Hỏng nếu sai: offset hàng sai thì ghi đè hàng của luồng kia hoặc ra ngoài tensor; khác M, order,
 *   trans, ld hay khác hàm cblas so với lời gọi nguyên khối thì lệch bit với mll_matmul.
 * - Phòng: chỉ nhận out hàng-chính với M, N >= 2, nên ldc = out->stride[0] >= N và offset hàng là
 *   row_begin * stride[0] cho cả out và a (a hàng-chính: stride[0] = lda; a cột-chính, tức TransA:
 *   stride[0] = 1, dời theo cột của A lưu). row_end <= M và khoảng byte đã kiểm ở bước 6 (không tràn
 *   int64), nên mọi phần tử ghi nằm trong khoảng byte của out và trong các hàng được giao: cblas với
 *   beta = 0 chỉ ghi M' x N phần tử, không chạm phần đệm giữa hai hàng. Luôn gọi gemm (không gemv,
 *   kể cả khi khoảng chỉ có một hàng) với cùng order, trans, N, K, lda, ldb, ldc như lời gọi nguyên khối.
 * - Không phục hồi được: không có; mọi đường lỗi trả trước byte ghi đầu tiên.
 * - Chi phí: như mll_matmul cộng vài phép so số nguyên.
 */
MLL_API mll_status mll_matmul_rows(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                   void *ws, size_t ws_bytes, int64_t row_begin, int64_t row_end) {
    mll_tensor out_snap;
    mll_tensor a_snap;
    mll_tensor b_snap;
    mm_plan p;
    mll_status st;
    int64_t rows;
    unsigned char *out_base;
    const unsigned char *a_base;

    out = mm_snapshot(out, &out_snap);
    a = mm_snapshot(a, &a_snap);
    b = mm_snapshot(b, &b_snap);

    st = mm_plan_shape(out, a, b, &p);
    if (st != MLL_OK) {
        return st;
    }
    st = mm_exec_check(&p, out, a, b, ws, ws_bytes);
    if (st != MLL_OK) {
        return st;
    }
    /* Vùng chia được. M, N >= 2 loại cả ca rỗng lẫn ca gemv; phép so này đứng trước out_col_major
     * nên ca rỗng (MM_EMPTY, layout chưa tính) không đọc trường layout nào. out_col_major == 0 là
     * gemm_order RowMajor khi K > 0, và vẫn có nghĩa khi K = 0 (mm_plan_layout phân loại out trước
     * khi trả về cho MM_ZERO). */
    if (out->ndim != 2 || a->ndim != 2 || b->ndim != 2 ||
        (p.dtype != MLL_F32 && p.dtype != MLL_F64) || p.m < 2 || p.n < 2 || p.out_col_major != 0) {
        return MLL_E_UNSUPPORTED;
    }
    /* row_begin >= 0 được kiểm trước phép %, nên % chỉ gặp số không âm. */
    if (row_begin < 0 || row_begin >= row_end || row_end > p.m || row_begin % MM_ROWS_ALIGN != 0 ||
        (row_end % MM_ROWS_ALIGN != 0 && row_end != p.m)) {
        return MLL_E_UNSUPPORTED;
    }
    rows = row_end - row_begin;
    out_base = (unsigned char *)out->data + (size_t)(row_begin * p.ldc) * p.elem;
    if (p.kind == MM_ZERO) {
        mm_zero_rows(out_base, rows, p.n, p.ldc, p.elem);
        return MLL_OK;
    }
    a_base = (const unsigned char *)a->data + (size_t)(row_begin * a->stride[0]) * p.elem;
    mm_gemm_call(p.dtype == MLL_F64, p.gemm_order, p.gemm_trans_a, p.gemm_trans_b, rows, p.gemm_n,
                 p.k, a_base, p.gemm_lda, b->data, p.gemm_ldb, out_base, p.ldc);
    return MLL_OK;
}

/* Cổng kiểm của làn gpu (hợp đồng ở matmul.h): kiểm như mll_matmul, không ghi byte nào. */
mll_status mll_matmul_check_2d_f32_internal(const mll_tensor *out, const mll_tensor *a,
                                            const mll_tensor *b, int64_t *m, int64_t *n,
                                            int64_t *k) {
    mll_tensor out_snap;
    mll_tensor a_snap;
    mll_tensor b_snap;
    mm_plan p;
    mll_status st;

    if (m == NULL || n == NULL || k == NULL) {
        return MLL_E_ARG;
    }
    out = mm_snapshot(out, &out_snap);
    a = mm_snapshot(a, &a_snap);
    b = mm_snapshot(b, &b_snap);

    st = mm_plan_shape(out, a, b, &p);
    if (st != MLL_OK) {
        return st;
    }
    /* f32 cần 0 byte ws; bf16/f16 bị loại bên dưới nên E_WORKSPACE ở đó cũng là loại. */
    st = mm_exec_check(&p, out, a, b, NULL, 0);
    if (st != MLL_OK) {
        return p.dtype == MLL_F32 ? st : MLL_E_UNSUPPORTED;
    }
    if (p.kind != MM_GEMM || p.dtype != MLL_F32 || out->ndim != 2 || a->ndim != 2 ||
        b->ndim != 2) {
        return MLL_E_UNSUPPORTED;
    }
    *m = p.m;
    *n = p.n;
    *k = p.k;
    return MLL_OK;
}

/*
 * Đường planned-exec nội bộ cho backward (khai báo và tiền điều kiện ở matmul.h,
 * khối INTERNAL): snapshot 3 descriptor vào trong mm_plan, plan shape (+ layout
 * khi kind không rỗng) một lần, báo cáo need qua *need_out. Đây là bản sao của
 * nửa trước của mll_matmul, với cơ chế snapshot bắt buộc như sau:
 * mm_plan_shape mở đầu bằng memset(p, 0, sizeof *p) trên chính plan đích, nên
 * snapshot KHÔNG được chép vào p->*_snap trước khi gọi nó — memset đó sẽ xoá
 * trắng cả 3 snapshot (zero-trước-snapshot không đủ, vì memset nằm trong shape,
 * sau snapshot). Cách đúng: snapshot vào 3 biến cục bộ trên stack của chính hàm
 * build này (mm_snapshot vào cục bộ, như mll_matmul), gọi
 * mm_plan_shape(&out_snap, &a_snap, &b_snap, p) — memset của shape chỉ đụng
 * plan, không đụng biến cục bộ — rồi SAU KHI shape thành công mới chép 3 bản
 * cục bộ vào p->out_snap/p->a_snap/p->b_snap. Từ đó mm_plan_layout chỉ đọc
 * snapshot trong plan và ghi các trường layout suy ra; không hàm nào sau đó ghi
 * đè snapshot trong plan. Các bước kiểm còn lại (data NULL, khoảng byte,
 * căn lề, ws) nằm trong mm_exec_planned, gọi ở exec. Thứ tự mã lỗi tổng thể của
 * cặp build/exec so với mll_matmul: build trả mã bước 1-3 và bước 7 sớm; exec
 * trả mã bước 4-6, 8, 9. Khác biệt đúng một điểm được ghi ở matmul.h (layout
 * của tích con trên đường internal được kiểm trước byte-range của chính tích
 * đó, trong khi parent của backward đã chặn mọi byte-range/alias/layout của 5 tensor
 * ở các bước 6-7 nên không đổi mã quan sát được qua mll_matmul_backward).
 * plan_buf NULL, plan_buf_bytes < mll_matmul_plan_size_internal() hoặc
 * need_out NULL: MLL_E_ARG, kiểm trước mọi thứ khác.
 */
mll_status mll_matmul_build_plan_internal(const mll_tensor *out, const mll_tensor *a,
                                          const mll_tensor *b, void *plan_buf,
                                          size_t plan_buf_bytes, size_t *need_out) {
    mm_plan *p;
    mll_tensor out_snap;
    mll_tensor a_snap;
    mll_tensor b_snap;
    mll_status st;

    if (plan_buf == NULL || need_out == NULL || plan_buf_bytes < sizeof(mm_plan)) {
        return MLL_E_ARG;
    }
    p = (mm_plan *)plan_buf;
    /* Snapshot vào biến CỤC BỘ trên stack trước, như mll_matmul. Endpoint
     * nhận con trỏ cục bộ hoặc NULL (descriptor NULL giữ NULL, như cũ). */
    out = mm_snapshot(out, &out_snap);
    a = mm_snapshot(a, &a_snap);
    b = mm_snapshot(b, &b_snap);
    /* mm_plan_shape tự memset toàn bộ *p ở đầu rồi mới đọc descriptor: snapshot
     * cục bộ sống qua memset đó (nằm ngoài plan), còn snapshot chép sẵn vào
     * p->*_snap thì bị xoá trắng. Sau memset này exec_done của plan mới chắc
     * chắn bằng 0, đúng để exec lần đầu được phép chạy. */
    st = mm_plan_shape(out, a, b, p);
    if (st != MLL_OK) {
        return st;
    }
    /* Chỉ sau khi shape thành công mới đưa snapshot vào trong plan, để exec sau
     * này chỉ đọc plan. Từ đây mm_plan_layout chỉ đọc snapshot và ghi trường
     * layout suy ra; không bước nào ghi đè 3 trường snapshot trong plan. */
    p->out_snap = out_snap;
    p->a_snap = a_snap;
    p->b_snap = b_snap;
    if (p->kind != MM_EMPTY) {
        st = mm_plan_layout(&p->out_snap, &p->a_snap, &p->b_snap, p);
        if (st != MLL_OK) {
            return st;
        }
        p->layout_done = 1;
    }
    *need_out = p->ws_need;
    return MLL_OK;
}

/* Exec một plan đã build: gọi đúng thân sau-plan dùng chung với mll_matmul,
 * trên snapshot nằm trong plan. Plan phải do hàm build ở trên cấp và chưa exec;
 * plan_buf NULL hoặc plan đã tiêu thụ (exec_done) -> MLL_E_ARG. Cờ đặt trước
 * khi chạy để exec lần hai bị từ chối kể cả khi lần đầu trả lỗi giữa chừng. */
mll_status mll_matmul_exec_planned_internal(const void *plan_buf, void *ws,
                                            size_t ws_bytes) {
    mm_plan *p;
    mll_status st;

    if (plan_buf == NULL) {
        return MLL_E_ARG;
    }
    p = (mm_plan *)plan_buf;
    if (p->exec_done) {
        return MLL_E_ARG;
    }
    p->exec_done = 1;
    st = mm_exec_planned(p, &p->out_snap, &p->a_snap, &p->b_snap, ws, ws_bytes);
    return st;
}

size_t mll_matmul_plan_size_internal(void) {
    return sizeof(mm_plan);
}

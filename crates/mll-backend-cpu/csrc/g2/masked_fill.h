/*
 * masked_fill.h: mll_masked_fill (out[i] = mask[i] ? value : x[i]).
 * Thiết kế (thứ tự kiểm, layout, alias, kế hoạch duyệt) lấy từ g1/scale_axpy.h; ở đây chỉ ghi
 * phần khác.
 *
 * Ngữ nghĩa
 * - out.ndim == x.ndim và out.shape[i] == x.shape[i]; sai: MLL_E_SHAPE.
 * - mask broadcast vào x (căn phải): mask.ndim <= x.ndim, mỗi chiều của mask bằng chiều
 *   tương ứng của x hoặc bằng 1; chiều thiếu bên trái là 1; sai: MLL_E_SHAPE. x không broadcast.
 * - Phần tử không bị che được chép nguyên bit từ x (không qua f32, không quiet sNaN): kernel chép
 *   theo kích thước phần tử bằng kiểu số nguyên không dấu. Không có số học trên x.
 * - mask: byte khác 0 là true.
 * - numel(out) = 0: MLL_OK, không đọc, không ghi; data khi đó được là NULL.
 *
 * Dtype: x và out cùng dtype, nhận f64, f32, bf16, f16, i64, i32, i8, bool; lệch: MLL_E_DTYPE.
 *   mask phải là bool; khác: MLL_E_DTYPE.
 *
 * value (double) đổi sang dtype của out đúng một lần, sau mọi bước kiểm, trước vòng lặp:
 * - f64: giữ nguyên. f32: (float)value (RNE).
 * - bf16, f16: mll_f32_to_bf16/f16((float)value): value giữ f32 rồi làm tròn RNE một lần về
 *   dtype đích.
 * - i64, i32, i8: (intN)value. bool: 0 hoặc 1.
 * Bước 4 trả MLL_E_ARG khi:
 * - i64, i32, i8: value NaN, ±inf, không nguyên, hoặc ngoài miền của dtype.
 * - bool: value không thuộc {0, 1} (kể cả NaN, ±inf); -0.0 được nhận như 0.
 * - f32, bf16, f16: value hữu hạn với |value| > FLT_MAX, hoặc value hữu hạn mà giá trị đổi ra
 *   (float hoặc mẫu bit bf16/f16) thành ±inf. NaN, ±inf hợp lệ (đổi ra NaN quiet, ±inf).
 * - f64: mọi value hợp lệ.
 * Bước 4 không so thứ tự trên NaN (thử NaN bằng !=, inf bằng so với DBL_MAX) như scale_axpy.h.
 *
 * Layout (stride theo phần tử): x, mask nhận mọi stride >= 0, kể cả 0 và tự chồng (chỉ
 * đọc). out: chiều dài > 1 có stride 0, hoặc tự chồng (điều kiện lồng nhau như
 * sa_check_dst_layout của scale_axpy.c): MLL_E_LAYOUT. data của out, x, mask căn theo kích thước
 * phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của out giao khoảng của x hoặc của mask (kể cả trùng): MLL_E_ALIAS.
 *   x và mask được giao nhau (đều chỉ đọc).
 *
 * Workspace: mll_masked_fill_workspace luôn trả 0, không đọc trường nào; mll_masked_fill
 *   bỏ qua ws và ws_bytes.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: out, x, mask theo thứ tự tham số → status lỗi.
 * 2. x.dtype != out.dtype → MLL_E_DTYPE; mask.dtype != bool → MLL_E_DTYPE.
 * 3. dtype được hỗ trợ (cả 8 dtype đều hỗ trợ; bước này không chặn gì).
 * 4. value hợp lệ theo mục trên → MLL_E_ARG.
 * 5. shape → MLL_E_SHAPE.
 * 6. numel(out) = 0 → MLL_OK, không đọc data.
 * 7. data NULL của descriptor không rỗng (out, x, mask) → MLL_E_ARG.
 * 8. mll_tensor_byte_range tràn → MLL_E_SHAPE.
 * 9. out giao byte với x hoặc mask → MLL_E_ALIAS.
 * 10. layout của out → MLL_E_LAYOUT.
 * 11. căn lề data của out, x, mask → MLL_E_LAYOUT.
 * 12. lập kế hoạch duyệt (bỏ chiều 1, gộp chiều liền kề với cả ba tensor); kiểm phòng thủ →
 *     MLL_E_INVARIANT, luôn trước byte ghi đầu tiên; rồi đổi value.
 * 13. ghi.
 * Mọi lỗi trả trước bước 13 thì out, x, mask không đổi byte.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không biến toàn cục
 * hay static ghi được; không gọi BLAS hay hàm thư viện toán; -ffp-contract=off (cflags.txt).
 */
#ifndef MLL_G2_MASKED_FILL_H
#define MLL_G2_MASKED_FILL_H

#include "mll_common.h"

MLL_API size_t     mll_masked_fill_workspace(const mll_tensor *out, const mll_tensor *x,
                                             const mll_tensor *mask, double value);
MLL_API mll_status mll_masked_fill(const mll_tensor *out, const mll_tensor *x,
                                   const mll_tensor *mask, double value, void *ws,
                                   size_t ws_bytes);


/* Đường nhanh (mll_masked_fill_avx2, fast/avx2/masked_fill.c): cùng thứ tự
 * kiểm và mã lỗi; chỉ hàng so == sx == sm == 1 dùng blend vec8 trên mẫu bit
 * nguyên. Broadcast và stride khác giữ scalar nguyên văn của ref. */
MLL_API size_t     mll_masked_fill_avx2_workspace(const mll_tensor *out, const mll_tensor *x,
                                                  const mll_tensor *mask, double value);
MLL_API mll_status mll_masked_fill_avx2(const mll_tensor *out, const mll_tensor *x,
                                        const mll_tensor *mask, double value, void *ws,
                                        size_t ws_bytes);

#endif /* MLL_G2_MASKED_FILL_H */

/*
 * masked_fill_bwd.h: mll_masked_fill_backward (gradient của masked_fill
 * theo x).
 *
 * Phạm vi đợt này (khớp ranh giới của forward):
 * - grad_x cùng shape/dtype với x (cùng ndim/shape, không broadcast
 *   thêm); mask broadcast căn phải vào x như forward (mask.ndim <=
 *   x.ndim, mỗi chiều bằng chiều tương ứng của x hoặc 1; chiều thiếu
 *   bên trái là 1); grad_out cùng shape với x.
 * - grad_x[i] = mask_broadcast[i] ? +0 : grad_out[i]. Vị trí bị che ghi
 *   mẫu bit +0 (không phải -0); vị trí không che chép nguyên mẫu bit
 *   của grad_out theo kích thước phần tử như forward (giữ cả sNaN,
 *   không qua f32 đổi dtype).
 * - value là hằng số vô hướng của forward nên không có gradient theo
 *   value ở đợt này: kernel không nhận tham số value (dạng
 *   value là tensor đòi grad nằm ngoài
 *   phạm vi forward của mll vốn chỉ nhận double vô hướng).
 * - Chỉ dtype thực {f64, f32, bf16, f16} cho x/grad_out/grad_x: forward
 *   nguyên/bool cũng có nhưng tham số nguyên không chứa được gradient
 *   thực trong cùng dtype; tổ hợp ngoài tập này là
 *   MLL_E_UNSUPPORTED sau khi đã khớp dtype. mask phải là bool như
 *   forward.
 * - numel(x) = 0: MLL_OK, không đọc, không ghi.
 * - mask: byte khác 0 là true (giá trị hợp lệ chỉ là 0 hoặc 1).
 *
 * Dtype: x, grad_out, grad_x cùng dtype thuộc tập thực; lệch:
 *   MLL_E_DTYPE. mask khác bool: MLL_E_DTYPE.
 *
 * Shape (MLL_E_SHAPE): grad_x/grad_out cùng ndim/shape với x từng
 *   chiều; mask broadcast căn phải vào x như forward.
 *
 * Layout: x, grad_out, mask nhận mọi stride >= 0 (chỉ đọc), kể
 *   cả stride 0 và tự chồng. grad_x bị ghi: chiều kích thước > 1 có
 *   stride 0 hoặc tự chồng -> MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của grad_x không giao khoảng của x,
 *   grad_out hoặc mask: MLL_E_ALIAS. Các đầu vào được giao nhau (đều
 *   chỉ đọc) trừ giao với output.
 *
 * Workspace: mll_masked_fill_backward_workspace luôn trả 0,
 *   không đọc trường nào; kernel bỏ qua ws và ws_bytes như forward.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp; theo khuôn masked_fill forward
 * rút gọn cho backward):
 * 1. mll_tensor_check: grad_x, grad_out, x, mask theo thứ tự tham số.
 * 2. dtype của grad_out, x khác grad_x -> MLL_E_DTYPE;
 *    mask.dtype != BOOL -> MLL_E_DTYPE.
 * 3. dtype của x ngoài tập thực -> MLL_E_UNSUPPORTED.
 * 4. shape: grad_x/grad_out bằng x từng chiều; mask broadcast căn
 *    phải vào x -> MLL_E_SHAPE.
 * 5. numel(grad_x) = 0 -> MLL_OK, không đọc data.
 * 6. data NULL của grad_x, grad_out, x, mask -> MLL_E_ARG.
 * 7. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 8. grad_x giao byte với grad_out, x hoặc mask -> MLL_E_ALIAS.
 * 9. layout ghi của grad_x -> MLL_E_LAYOUT.
 * 10. căn lề data của cả bốn tensor -> MLL_E_LAYOUT.
 * 11. lập kế hoạch duyệt; kiểm phòng thủ -> MLL_E_INVARIANT, trước
 *     byte ghi đầu.
 * 12. ghi.
 * Mọi lỗi trả trước bước 12 thì grad_x không đổi byte.
 *
 * Descriptor: chụp cả bốn descriptor ngay đầu thân
 * kernel, trước bước 1 (NULL giữ NULL để bước 1 trả MLL_E_ARG).
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không
 * VLA, không biến toàn cục hay static ghi được; không BLAS, không hàm
 * libm.
 */
#ifndef MLL_G6_MASKED_FILL_BWD_H
#define MLL_G6_MASKED_FILL_BWD_H

#include "mll_common.h"

MLL_API size_t mll_masked_fill_backward_workspace(const mll_tensor *grad_x,
                                                  const mll_tensor *grad_out,
                                                  const mll_tensor *x,
                                                  const mll_tensor *mask);
MLL_API mll_status mll_masked_fill_backward(const mll_tensor *grad_x,
                                            const mll_tensor *grad_out, const mll_tensor *x,
                                            const mll_tensor *mask, void *ws, size_t ws_bytes);

#endif /* MLL_G6_MASKED_FILL_BWD_H */

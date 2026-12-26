/*
 * rope_bwd.h: mll_rope_backward (gradient của rope half-split theo x).
 *
 * Phạm vi đợt này (khớp ranh giới của forward):
 * - x có ndim >= 1, D = x.shape[-1] chẵn và D >= 2, h = D / 2. grad_x cùng
 *   shape/dtype với x (output ghi-mới); grad_out cùng shape/dtype với x.
 *   cos, sin là bảng chỉ đọc cùng dtype với x, broadcast căn phải vào
 *   x.shape[:-1] + [h] như forward (chiều cuối đúng bằng h; các chiều
 *   còn lại bằng chiều tương ứng của x hoặc 1; thiếu bên trái coi là 1).
 * - Không có gradient theo cos/sin ở đợt này: bảng là đầu vào chỉ đọc
 *   (forward của mll cũng chỉ nhận bảng do bên gọi cấp). Kernel nhận cả
 *   cos và sin như forward để tái dùng đúng bảng đã xoay.
 * - Chỉ dtype thực {f64, f32, bf16, f16} như forward.
 *
 * Công thức cho mỗi hàng và mỗi i trong [0, h), với x1 = x[i],
 * x2 = x[i + h], g1 = grad_out[i], g2 = grad_out[i + h], c = cos[i],
 * s = sin[i] đã broadcast của hàng đó. Mọi phép ở kiểu tính (f64 cho
 * f64; f32 cho f32, bf16, f16), mỗi phép một câu lệnh riêng, làm tròn
 * đúng một lần (không FMA: -ffp-contract=off):
 *     t1 = g1 * c;  t2 = g2 * s;  grad_x[i]     = t1 + t2;
 *     t3 = g2 * c;  t4 = g1 * s;  grad_x[i + h] = t3 - t4;
 * Đây là chuyển vị của khối xoay [[c, -s], [s, c]] trong forward
 * (out1 = x1*c - x2*s; out2 = x2*c + x1*s): grad_x1 = g1*c + g2*s,
 * grad_x2 = -g1*s + g2*c = g2*c - g1*s.
 * - bf16, f16: đổi grad_out, cos, sin sang f32 chính xác, tính f32 như
 *   trên, rồi làm tròn RNE đúng một lần khi ghi.
 * - NaN và ±inf lan truyền theo IEEE (ví dụ grad_out * 0 = NaN khi
 *   cos/sin bằng 0); không chặn, không kẹp.
 * - numel(x) = 0 (một chiều ngoài bằng 0): MLL_OK, không đọc, không ghi.
 *
 * Dtype: x, grad_out, grad_x, cos, sin cùng dtype thuộc tập thực; lệch:
 *   MLL_E_DTYPE.
 *
 * Shape (MLL_E_SHAPE): x.ndim >= 1, D chẵn >= 2; grad_x/grad_out cùng
 *   ndim/shape với x từng chiều; cos, sin broadcast được vào
 *   x.shape[:-1] + [h] như forward.
 *
 * Layout (như forward):
 * - x, grad_out, cos, sin nhận mọi stride >= 0 (chỉ đọc), kể cả stride 0
 *   và tự chồng; chiều broadcast đọc với stride 0. grad_x bị ghi:
 *   chiều kích thước > 1 có stride 0 hoặc tự chồng -> MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của grad_x không giao khoảng của x,
 *   grad_out, cos hoặc sin: MLL_E_ALIAS. Các đầu vào còn lại được giao
 *   nhau (đều chỉ đọc) trừ giao với output.
 *
 * Workspace: mll_rope_backward_workspace luôn trả 0, không đọc
 *   trường nào; kernel bỏ qua ws và ws_bytes.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: grad_x, grad_out, x, cos, sin theo thứ tự tham số.
 * 2. dtype của grad_out, x, cos, sin khác grad_x -> MLL_E_DTYPE.
 * 3. dtype ngoài tập thực -> MLL_E_UNSUPPORTED.
 * 4. shape như mục Shape -> MLL_E_SHAPE.
 * 5. numel(grad_x) = 0 -> MLL_OK, không đọc data.
 * 6. data NULL của mọi tensor không rỗng -> MLL_E_ARG.
 * 7. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 8. grad_x giao byte với grad_out, x, cos hoặc sin -> MLL_E_ALIAS.
 * 9. layout ghi của grad_x -> MLL_E_LAYOUT.
 * 10. căn lề data của cả năm tensor -> MLL_E_LAYOUT.
 * 11. lập kế hoạch duyệt theo hàng; kiểm phòng thủ -> MLL_E_INVARIANT,
 *     luôn trước byte ghi đầu tiên.
 * 12. ghi.
 * Mọi lỗi trả trước bước 12 thì grad_x không đổi byte.
 *
 * Descriptor: chụp cả năm descriptor ngay đầu thân
 * kernel, trước bước 1 (NULL giữ NULL để bước 1 trả MLL_E_ARG).
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không
 * VLA, không biến toàn cục hay static ghi được; không BLAS, không hàm
 * libm (kernel không gọi cos/sin của libm như forward).
 */
#ifndef MLL_G6_ROPE_BWD_H
#define MLL_G6_ROPE_BWD_H

#include "mll_common.h"

MLL_API size_t mll_rope_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                          const mll_tensor *x, const mll_tensor *cos,
                                          const mll_tensor *sin);
MLL_API mll_status mll_rope_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                    const mll_tensor *x, const mll_tensor *cos,
                                    const mll_tensor *sin, void *ws, size_t ws_bytes);

#endif /* MLL_G6_ROPE_BWD_H */

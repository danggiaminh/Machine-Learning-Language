/*
 * reduce_bwd.h: mll_sum_backward, mll_mean_backward, mll_max_backward
 *   (gradient của phép giảm toàn bộ về scalar).
 *
 * Phạm vi đợt này (khớp ranh giới của forward):
 * - x có ndim bất kỳ 0..8; grad_out là tensor 0 chiều cùng dtype với x;
 *   grad_x là output ghi-mới cùng shape/dtype với x (không broadcast,
 *   không dim/keepdim). Không có tham số vô hướng.
 * - sum/mean/max ở đây chỉ nhận dtype thực và i64 theo đúng bảng của
 *   forward (xem mục Dtype). Riêng max trên dtype nguyên/bool của
 *   forward không có đạo hàm tương ứng vì tham số nguyên/bool không chứa
 *   được gradient thực trong cùng dtype theo ngữ nghĩa của đợt này:
 *   các tổ hợp đó là MLL_E_UNSUPPORTED ở bước 3 (không phải mở rộng tự tiện).
 *
 * Công thức cho mỗi phần tử (kiểu tính như forward: f64 cho f64; f32-kind
 * tính ở f32, bf16/f16 nâng chính xác lên f32; i64 chỉ ở sum):
 * - sum:  grad_x_j = grad_out.
 * - mean: grad_x_j = grad_out / numel(x), với phép chia ở kiểu tính
 *         (f64: (double)numel; f32-kind: (float)numel).
 * - max:  đặt m = giá trị lớn nhất theo khuôn forward (NaN thắng, hòa giữ
 *         phần tử đầu). Tập thắng W = {j : x_j thắng cực đại theo thứ hạng
 *         của forward và x_j == m theo so sánh của kiểu tính, kể cả -0/+0
 *         bằng nhau}. Khi đó grad_x_j = grad_out / |W| nếu j thuộc W, còn
 *         lại ghi grad_out * 0 ở kiểu tính. Khác argmax (chọn một
 *         chỉ số): gradient của amax chia đều cho mọi vị trí đạt cực đại
 *         (ba số 3 trong hàng cho 1/3 mỗi vị trí
 *         với grad_out=1; -0/+0 hòa nhau và cùng nhận một nửa).
 *         Áp dụng phép chia cho |W| ở kiểu tính (một phép chia cho mỗi
 *         phần tử thắng); các vị trí ngoài W ghi grad_out * 0 ở kiểu tính
 *         (grad_out NaN/±inf cho NaN ở loser, grad_out âm cho
 *         -0 ở loser).
 * - x có NaN: theo forward, m = NaN. Ở backward, W là tập các phần tử NaN và
 *   được xử lý đúng như hòa: phần tử NaN nhận grad_out / |W|, phần tử khác ghi
 *   grad_out * 0. Ví dụ x = [1, NaN, 3, NaN], grad_out = 1 cho
 *   [0, 0.5, 0, 0.5]. Gradient ở đây vì vậy không mang NaN
 *   khi grad_out hữu hạn; NaN vẫn thấy ở giá trị forward.
 * - Hàng toàn -inf (chỉ dtype thực): m = -inf không phải NaN của forward
 *   ở bước max; W là mọi vị trí (đều -inf bằng nhau),
 *   grad_x = grad_out/|W|
 *   (hàng toàn -inf cho gx hữu hạn chia đều).
 *   Ghi chú: nếu forward của hàng này bị coi là lỗi ở tầng trên thì kernel
 *   vẫn phải tự nhất quán theo công thức trên.
 * - numel(x) = 0:
 *     sum/mean với N=0: grad_x numel 0, không ghi gì; kernel trả MLL_OK
 *       (grad_out vẫn phải có data hợp lệ ở bước 5 vì nó là đầu vào scalar
 *       luôn cần; logits rỗng không có phần tử nào để ghi).
 *     max với N=0: không có vị trí nào để ghi; trả MLL_OK (forward chốt
 *       giá trị nhận dạng cho tensor rỗng, backward không có mức tử nào).
 *
 * Dtype (theo đúng bảng hỗ trợ của forward):
 * - sum: {f64, f32, bf16, f16, i64}; i32/i8/bool -> MLL_E_UNSUPPORTED
 *   (forward nâng đầu ra lên i64, mll không tự nâng dtype).
 * - mean: {f64, f32, bf16, f16}; nguyên/bool -> MLL_E_UNSUPPORTED.
 * - max: {f64, f32, bf16, f16}; i64/i32/i8/bool -> MLL_E_UNSUPPORTED
 *   ở đợt này (xem mục Phạm vi).
 * Trước bước unsupported, dtype của grad_out và grad_x phải bằng dtype
 * của x, nếu không MLL_E_DTYPE.
 *
 * Shape (MLL_E_SHAPE): grad_out.ndim == 0; grad_x.ndim == x.ndim và
 *   grad_x.shape == x.shape từng chiều (không broadcast).
 *
 * Layout (như forward):
 * - x: mọi stride >= 0, kể cả 0 và tự chồng (chỉ đọc). Thứ tự duyệt là thứ
 *   tự hàng của x, không phụ thuộc stride.
 * - grad_x bị ghi: chiều kích thước > 1 có stride 0 hoặc tự chồng
 *   -> MLL_E_LAYOUT. grad_out (0 chiều) chỉ kiểm căn lề data.
 *
 * Alias: khoảng byte của grad_x không giao khoảng của x hoặc
 *   grad_out: MLL_E_ALIAS. x và grad_out được giao nhau (đều chỉ đọc) trừ
 *   giao với output.
 *
 * Workspace: mll_<op>_backward_workspace luôn trả 0, không đọc
 *   trường nào; kernel bỏ qua ws và ws_bytes như forward.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp; chép khuôn reduce forward):
 * 1. mll_tensor_check: grad_x, grad_out, x theo thứ tự tham số.
 * 2. dtype của grad_out, x khác grad_x -> MLL_E_DTYPE.
 * 3. Tổ hợp (op,dtype) ngoài bảng trên -> MLL_E_UNSUPPORTED.
 * 4. grad_out.ndim != 0 hoặc shape grad_x khác x -> MLL_E_SHAPE.
 * 5. data NULL: grad_out luôn; grad_x và x khi numel(x) > 0 -> MLL_E_ARG.
 *    (N=0: chỉ grad_out cần data.)
 * 6. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 7. grad_x giao byte với x hoặc grad_out -> MLL_E_ALIAS.
 * 8. layout ghi của grad_x (trừ khi numel=0) + căn lề mọi tensor được truy
 *    cập -> MLL_E_LAYOUT.
 * 9. ghi: sum/mean ghi từng phần tử; max trước hết xác định tập thắng
 *    trong lượt duyệt thứ nhất rồi ghi ở lượt thứ hai (không lưu trữ phụ).
 *    Mọi lỗi trước bước 9 thì grad_x không đổi byte.
 *
 * Descriptor: chụp cả ba descriptor ngay đầu thân kernel,
 * trước bước 1 (NULL giữ NULL để bước 1 trả MLL_E_ARG).
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA,
 * không biến toàn cục hay static ghi được; không BLAS, không hàm libm.
 */
#ifndef MLL_G6_REDUCE_BWD_H
#define MLL_G6_REDUCE_BWD_H

#include "mll_common.h"

MLL_API size_t mll_sum_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                          const mll_tensor *x);
MLL_API mll_status mll_sum_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                    const mll_tensor *x, void *ws, size_t ws_bytes);
MLL_API size_t mll_mean_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                           const mll_tensor *x);
MLL_API mll_status mll_mean_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                     const mll_tensor *x, void *ws, size_t ws_bytes);
MLL_API size_t mll_max_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                          const mll_tensor *x);
MLL_API mll_status mll_max_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                    const mll_tensor *x, void *ws, size_t ws_bytes);

#endif /* MLL_G6_REDUCE_BWD_H */

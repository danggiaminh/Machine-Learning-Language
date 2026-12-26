/*
 * binary_bwd.h: mll_add_backward, mll_sub_backward, mll_mul_backward,
 *   mll_div_backward, mll_maximum_backward, mll_minimum_backward (gradient của phép hai ngôi có broadcast).
 *
 * Phạm vi đợt này:
 * - y = a op b với op thuộc {add, sub, mul, div, maximum, minimum}, broadcast căn phải như
 *   forward: grad_a cùng shape với a, grad_b cùng shape với b, grad_out
 *   cùng shape với y đã broadcast. Đóng góp vào một phần tử của a/b từ
 *   nhiều vị trí broadcast được cộng dồn theo thứ tự hàng của y.
 * - Chỉ dtype thực {f64, f32, bf16, f16}: kernel integer của Nhóm 6 mẫu
 *   không có đạo hàm;
 *   tổ hợp (op,dtype) ngoài tập này là MLL_E_UNSUPPORTED sau khi đã khớp dtype.
 * - grad_a/grad_b là output ghi-mới (không phải inout cộng dồn): kernel ghi
 *   toàn bộ từng output, cộng dồn nội bộ qua các vị trí broadcast rồi ghi
 *   một lần theo stride của output.
 *
 * Công thức cho mỗi vị trí đã broadcast (a_j, b_j là phần tử đã broadcast
 * ở vị trí đó, g là grad_out):
 *   add: dA += g;          dB += g
 *   sub: dA += g;          dB += -g
 *   mul: dA += g * b_j;    dB += g * a_j
 *   div: dA += g / b_j;    dB += g * ((-a_j / b_j) / b_j)
 *   maximum: dA += g khi a_j > b_j, g / 2 khi bằng nhau, 0 khi a_j < b_j; dB đối
 *            xứng. a_j hay b_j là NaN: cả hai nhận g.
 *   minimum: như maximum với hai phép so sánh đổi chiều.
 * Thứ tự phép ở div cho dB viết đúng như trên (một phép đổi dấu, hai phép
 * chia, một phép nhân). Không tính b_j*b_j: tích đó tràn hoặc tụt
 * về 0 khi thương vẫn biểu diễn được. Ở các op còn lại mỗi đóng góp là đúng
 * một phép.
 * Mỗi đóng góp tính ở kiểu tính; cộng dồn vào accumulator trong workspace theo
 * thứ tự hàng của vị trí đã broadcast. f64: double. f32-kind: toán hạng bị rút
 * gọn (ít phần tử hơn y) cộng bằng double, tổng làm tròn về f32 một lần
 * (cộng f32 tuần tự lệch ~1% khi rút gọn 2^20 phần tử); toán hạng còn lại
 * mỗi ô nhận đúng một đóng góp nên dùng float. Ghi RNE một lần; bf16/f16 đọc
 * lên f32 chính xác.
 * - Chia cho 0, 0/0, NaN, inf: lan truyền theo IEEE (kể cả
 *   dB khi b_j = 0: (-a/0)/0 là ±inf hoặc NaN theo dấu).
 * - numel(y) = 0: grad_a/grad_b đều phải được ghi toàn 0 ở các vị trí của
 *   chúng khi numel của chính nó > 0 (tổng trên tập
 *   vị trí rỗng); nếu numel(y)=0 do một chiều broadcast bằng 0 thì mọi
 *   phần tử của a/b đều không được một vị trí nào chạm tới nên đều 0.
 *   Trường hợp này không phải lỗi và vẫn phải kiểm data/alias/layout của
 *   output sẽ ghi trước khi zero-fill.
 *
 * Dtype: a, b, grad_out, grad_a, grad_b cùng dtype thuộc tập trên;
 *   lệch: MLL_E_DTYPE.
 *
 * Shape (MLL_E_SHAPE): broadcast(a.shape,b.shape) đúng shape của grad_out;
 *   grad_a đúng shape a; grad_b đúng shape b; ndim của grad_out bằng
 *   max(a.ndim,b.ndim) như forward. Không tự suy shape.
 *
 * Layout (như forward): a, b, grad_out nhận mọi stride >= 0 (chỉ đọc),
 *   kể cả stride 0 ở chiều broadcast. grad_a, grad_b bị ghi: chiều kích
 *   thước > 1 có stride 0 hoặc tự chồng: MLL_E_LAYOUT. data căn theo kích
 *   thước phần tử.
 *
 * Alias: khoảng byte của grad_a/grad_b không giao khoảng của bất kỳ
 *   tensor nào khác trong lời gọi (kể cả lẫn nhau): MLL_E_ALIAS. a và b
 *   được giao nhau (đều chỉ đọc) trừ giao với output. Phần ws được dùng
 *   (accumulator) giao bất kỳ tensor nào: MLL_E_ALIAS ở bước kiểm ws.
 *
 * Workspace: mll_<op>_backward_workspace trả tổng byte của hai
 *   accumulator (acc_a theo numel(a), acc_b theo numel(b)): ô double nếu f64
 *   hoặc toán hạng bị rút gọn (numel nhỏ hơn numel(grad_out)), còn lại float;
 *   mỗi đoạn làm tròn lên bội MLL_WS_ALIGN; 0 khi cả hai numel đều 0 hoặc
 *   dtype không cần tính lại (không có trường hợp đó ở đợt này: mọi dtype
 *   đều cần accumulator khi có vị trí broadcast). Hàm thuần kiểm đủ
 *   dtype/shape/layout-ghi trước khi tính need; mô tả bị từ chối trả 0.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp; chép khuôn binary forward):
 * 1. mll_tensor_check: grad_a, grad_b, grad_out, a, b theo thứ tự tham số.
 * 2. dtype của mọi tensor khác grad_a -> MLL_E_DTYPE.
 * 3. Tổ hợp (op,dtype) ngoài tập thực -> MLL_E_UNSUPPORTED.
 * 4. shape/broadcast như mục Shape -> MLL_E_SHAPE.
 * 5. data NULL của tensor sẽ được truy cập: grad_a khi numel(a)>0,
 *    grad_b khi numel(b)>0, grad_out/a/b khi numel(y)>0 -> MLL_E_ARG.
 * 6. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 7. alias mọi cặp output-vs-input và grad_a-vs-grad_b -> MLL_E_ALIAS.
 * 8. layout ghi của grad_a/grad_b + căn lề -> MLL_E_LAYOUT;
 *    ws thiếu/lệch căn -> MLL_E_WORKSPACE; ws giao tensor -> MLL_E_ALIAS.
 * 9. zero accumulator trong ws, duyệt mọi vị trí broadcast cộng dồn,
 *    rồi ghi grad_a/grad_b một lần theo stride của chúng.
 * Mọi lỗi trả trước bước 9 thì không output nào đổi byte.
 *
 * Descriptor: chụp cả năm descriptor ngay đầu thân kernel,
 * trước bước 1 (NULL giữ NULL để bước 1 trả MLL_E_ARG).
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA,
 * không biến toàn cục hay static ghi được; không BLAS, không hàm libm.
 * Workspace duy nhất là hai accumulator được planner cấp.
 */
#ifndef MLL_G6_BINARY_BWD_H
#define MLL_G6_BINARY_BWD_H

#include "mll_common.h"

MLL_API size_t mll_add_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                          const mll_tensor *grad_out, const mll_tensor *a,
                                          const mll_tensor *b);
MLL_API mll_status mll_add_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                    const mll_tensor *grad_out, const mll_tensor *a,
                                    const mll_tensor *b, void *ws, size_t ws_bytes);
MLL_API size_t mll_sub_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                          const mll_tensor *grad_out, const mll_tensor *a,
                                          const mll_tensor *b);
MLL_API mll_status mll_sub_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                    const mll_tensor *grad_out, const mll_tensor *a,
                                    const mll_tensor *b, void *ws, size_t ws_bytes);
MLL_API size_t mll_mul_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                          const mll_tensor *grad_out, const mll_tensor *a,
                                          const mll_tensor *b);
MLL_API mll_status mll_mul_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                    const mll_tensor *grad_out, const mll_tensor *a,
                                    const mll_tensor *b, void *ws, size_t ws_bytes);
MLL_API size_t mll_div_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                          const mll_tensor *grad_out, const mll_tensor *a,
                                          const mll_tensor *b);
MLL_API mll_status mll_div_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                    const mll_tensor *grad_out, const mll_tensor *a,
                                    const mll_tensor *b, void *ws, size_t ws_bytes);
MLL_API size_t mll_maximum_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                              const mll_tensor *grad_out, const mll_tensor *a,
                                              const mll_tensor *b);
MLL_API mll_status mll_maximum_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                        const mll_tensor *grad_out, const mll_tensor *a,
                                        const mll_tensor *b, void *ws, size_t ws_bytes);
MLL_API size_t mll_minimum_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                              const mll_tensor *grad_out, const mll_tensor *a,
                                              const mll_tensor *b);
MLL_API mll_status mll_minimum_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                        const mll_tensor *grad_out, const mll_tensor *a,
                                        const mll_tensor *b, void *ws, size_t ws_bytes);

#endif /* MLL_G6_BINARY_BWD_H */

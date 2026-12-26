/*
 * cross_entropy_backward.h: mll_cross_entropy_backward (gradient của loss trung bình).
 *
 * Phạm vi đợt này (khớp ranh giới của forward):
 * - logits[..., C] có ndim >= 1; target có shape logits.shape[:-1] và dtype i64;
 *   grad_out là tensor 0 chiều cùng dtype với logits (upstream của loss scalar);
 *   grad_logits là output ghi-mới cùng shape/dtype với logits.
 * - Chỉ reduction mean (mặc định của forward). Chưa có reduction/weight/
 *   label_smoothing/ignore_index: không tự thêm vào chữ ký DPS của đợt này.
 *
 * Công thức cho mỗi hàng r với N = numel(target) (đã kiểm N > 0 ở bước ghi):
 *   p_j = softmax(logits_r / 1) đúng khuôn forward (max dừng ở NaN;
 *         exp tính một lần mỗi phần tử rồi tái dùng; tổng tuần tự);
 *   diff_j = p_j - 1[j == target_r];
 *   grad_logits[r,j] = (grad_out * diff_j) * inv_n,
 *     với inv_n = 1/N làm tròn một lần ở kiểu tính trước vòng ghi
 *     (nhân nghịch đảo, không phải phép chia trực tiếp cho N; khác biệt ở
 *     ULP cuối được test khóa theo đúng thứ tự phép này).
 * Phép tính ở kiểu tính (f64 cho f64; f32 cho f32, bf16, f16), mỗi
 * phép một câu lệnh riêng, không FMA. Phép trừ one-hot là phép trừ 1 hoặc 0
 * ở kiểu tính tại đúng vị trí nhãn.
 * - Tối ưu một-lượt exp (không đổi kết quả): mỗi hàng gọi exp/expf một lần cho
 *   mỗi j (trừ đường dự phòng ở cuối gạch này); e_j được giữ lại để dùng cho cả
 *   tổng s lẫn p_j = e_j/s thay vì tính lại ở vòng ghi. Nơi lưu e_j theo dtype:
 *   f64/f32 lưu ngay vào ô grad_logits cùng vị trí, vòng hai đọc lại rồi ghi đè
 *   dx_j lên chính ô đó — an toàn vì bước 7 (grad_logits không giao byte với
 *   logits/target/grad_out) và bước 8 (layout ghi của grad_logits không chồng,
 *   stride chiều cuối > 0 khi C > 1; hàng khác có ô riêng theo bước 8).
 *   bf16/f16 lưu vào tile tĩnh float trên ngăn xếp khi C <= 1024: lưu e_j chưa
 *   chuẩn hóa vào ô đầu ra 2 byte sẽ làm tròn sớm và đổi ULP cuối nên không
 *   dùng ô đầu ra cho half; C > 1024 ở bf16/f16 giữ đường cũ (vòng hai tính lại
 *   expf) vì tile tĩnh phải có cỡ cố định (không VLA) và workspace vẫn
 *   trả 0. Lưu/đọc lại qua bộ nhớ binary64/binary32 là phép đồng nhất nên kết
 *   quả bit-identical: thứ tự cộng s và mọi biểu thức p/diff/scaled/dx giữ
 *   nguyên từng phép.
 * - Hàng có NaN, toàn -inf, hoặc có +inf: p lan truyền NaN như forward nên
 *   grad_logits của hàng là NaN, kể cả khi grad_out = 0
 *   (0 * NaN = NaN, đúng đường scalar).
 * - C = 1 với logit hữu hạn: p = 1, diff = 0 nên grad_logits = 0.
 * - N = 0 (có chiều hàng bằng 0, C > 0): grad_logits numel 0, không ghi gì;
 *   forward ghi loss NaN nhưng backward không có mức tử nào để ghi. Đây là
 *   trường hợp hai-output của kernel tổng hợp: không có output còn lại nào
 *   cần xử lý (grad_logits rỗng theo shape).
 * - C = 0 với N > 0: mọi nhãn đều ngoài [0,0) nên MLL_E_INDEX ngay sau shape,
 *   trước khi đòi data của logits/target (ngoại lệ như forward bước 4b/5b).
 *
 * Dtype: logits, grad_out, grad_logits cùng dtype thuộc {f64, f32, bf16, f16};
 *   lệch (kể cả grad_out không cùng dtype): MLL_E_DTYPE. logits nguyên/bool:
 *   MLL_E_UNSUPPORTED sau khi đã khớp dtype với grad_logits và grad_out.
 *   target khác i64: MLL_E_DTYPE.
 *
 * Shape: logits.ndim >= 1; target.shape == logits.shape[:-1];
 *   grad_logits cùng shape với logits; grad_out.ndim == 0. Sai: MLL_E_SHAPE.
 *   Không broadcast.
 *
 * Index (D-0401): quét TOÀN BỘ target trước byte ghi đầu tiên; nhãn phải có
 *   0 <= y < C, nếu không MLL_E_INDEX và grad_logits không đổi byte. N=0
 *   không có nhãn để quét.
 *
 * Layout: logits, target nhận mọi stride >= 0 (chỉ đọc). grad_logits
 *   bị ghi: chiều kích thước > 1 có stride 0 hoặc tự chồng: MLL_E_LAYOUT.
 *   grad_out (0 chiều) chỉ kiểm căn lề data. data căn theo kích thước phần tử.
 *
 * Alias: khoảng byte của grad_logits không giao khoảng của logits,
 *   target, hay grad_out: MLL_E_ALIAS. logits/target/grad_out được giao nhau
 *   (đều chỉ đọc) trừ giao với output.
 *
 * Workspace: mll_cross_entropy_backward_workspace luôn trả 0;
 *   kernel bỏ qua ws và ws_bytes. Tối ưu một-lượt exp không dùng workspace:
 *   scratch nằm ở ô đầu ra (f64/f32) hoặc tile tĩnh trên ngăn xếp (bf16/f16).
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: grad_logits, grad_out, logits, target theo thứ tự tham số.
 * 2. dtype của grad_out, logits khác grad_logits -> MLL_E_DTYPE;
 *    target.dtype != i64 -> MLL_E_DTYPE.
 * 3. dtype của logits/grad_logits/grad_out không thuộc {f64,f32,bf16,f16}
 *    -> MLL_E_UNSUPPORTED.
 * 4. shape: logits.ndim < 1, target.shape != logits.shape[:-1],
 *    grad_logits shape khác logits, hoặc grad_out.ndim != 0 -> MLL_E_SHAPE.
 * 4b. C = 0 và N > 0 -> MLL_E_INDEX (không nhãn nào hợp lệ; trước data NULL).
 * 5. data NULL: grad_logits khi numel(logits) > 0; grad_out luôn; logits và
 *    target khi N > 0 -> MLL_E_ARG. (N=0: chỉ grad_out cần data.)
 * 6. mll_tensor_byte_range tràn -> MLL_E_SHAPE (kể cả grad_out scalar).
 * 7. grad_logits giao byte với logits/target/grad_out -> MLL_E_ALIAS.
 * 8. layout ghi của grad_logits + căn lề mọi tensor được truy cập
 *    -> MLL_E_LAYOUT.
 * 9. Quét toàn bộ target: nhãn ngoài [0,C) -> MLL_E_INDEX, chưa ghi gì.
 * 10. (Không có lượt lập kế hoạch riêng: vòng duyệt dùng trực tiếp các
 *    offset đã kiểm ở bước 6-9; tương tự cross_entropy forward.)
 * 11. Ghi: với mỗi hàng tính softmax một lượt exp (e_j giữ ở ô đầu ra f64/f32
 *     hoặc tile tĩnh bf16/f16 khi C <= 1024; bf16/f16 quá cỡ tile tính lại
 *     expf như cũ) và ghi grad_logits của hàng.
 *     Không còn đường lỗi sau khi ghi bắt đầu.
 * Mọi lỗi trả trước bước 11 thì grad_logits không đổi byte.
 *
 * Descriptor: chụp cả bốn descriptor ngay đầu thân kernel,
 * trước bước 1 (NULL giữ NULL để bước 1 trả MLL_E_ARG); vòng ghi chỉ đọc bản chụp.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA
 * (tile e_j của bf16/f16 là mảng ngăn xếp cỡ cố định), không biến toàn cục hay
 * static ghi được; không BLAS. Chỉ gọi libm
 * (exp/expf của softmax), link bằng -lm.
 */
#ifndef MLL_G6_CROSS_ENTROPY_BACKWARD_H
#define MLL_G6_CROSS_ENTROPY_BACKWARD_H

#include "mll_common.h"

MLL_API size_t mll_cross_entropy_backward_workspace(const mll_tensor *grad_logits,
                                                    const mll_tensor *grad_out,
                                                    const mll_tensor *logits,
                                                    const mll_tensor *target);
MLL_API mll_status mll_cross_entropy_backward(const mll_tensor *grad_logits,
                                              const mll_tensor *grad_out,
                                              const mll_tensor *logits,
                                              const mll_tensor *target, void *ws,
                                              size_t ws_bytes);

#endif /* MLL_G6_CROSS_ENTROPY_BACKWARD_H */

/*
 * softmax_bwd.h: mll_softmax_backward (gradient của softmax theo chiều cuối).
 *
 * Phạm vi đợt này:
 * - Softmax theo chiều cuối như forward (ref/softmax.h): x có ndim >= 1,
 *   N = x.shape[ndim-1]. grad_out và grad_x cùng shape với x (không broadcast).
 * - Kernel nhận x gốc (không phải y = softmax(x) đã lưu): softmax được tính
 *   lại trong kernel đúng công thức của forward, nên kết quả tất định theo
 *   bit như forward và không cần thêm một tensor đầu vào.
 * - Không có tham số dim, không có dropout mask, không có layernorm.
 *
 * Công thức cho mỗi hàng, đúng khuôn forward:
 *   m = max tuần tự (dừng ở NaN đầu tiên); s = tổng tuần tự exp(x_j - m);
 *   với mỗi j: y_j = e_j / s, e_j = exp(x_j - m);
 *   dot = tổng tuần tự theo j của grad_out_j * y_j;
 *   grad_x_j = y_j * (grad_out_j - dot).
 * Kiểu tính: f64 cho f64; f32 cho f32, bf16, f16 (nâng chính xác, ghi RNE
 * đúng một lần cho grad_x). Mỗi phép một câu lệnh, không FMA.
 * - Cơ chế một lượt exp (f64, f32): e_j tính đúng một lần cho mỗi phần tử,
 *   lưu tạm vào grad_x của hàng (buffer đầu ra làm scratch, như khuôn dùng
 *   out làm scratch của các kernel khác) rồi tái dùng cho s, y_j và dot;
 *   vòng cuối ghi đè e_j bằng grad_x_j. Việc này an
 *   toàn vì bước 8 cấm khoảng byte của grad_x giao x/grad_out và bước 9
 *   cấm grad_x tự chồng, nên scratch không đọc lại x/grad_out đã ghi và
 *   mỗi vị trí scratch đúng một phần tử; không cần workspace (vẫn trả 0).
 *   e_j giữ nguyên bit (f64/f32 lưu đúng kiểu tính) nên s, dot, grad_x
 *   trùng bit với bản tính lại exp; thứ tự cộng s và dot giữ nguyên j tăng.
 * - bf16, f16 giữ cơ chế cũ (tính lại expf ba lần): buffer grad_x chỉ 2
 *   byte/phần tử, lưu e_j (f32) vào đó làm tròn RNE sớm và đổi bit
 *   y_j/dot/grad_x; tile ngăn xếp tĩnh theo chiều cuối lại giới hạn N tùy ý
 *   nên không dùng trong đợt này. Đường cũ cho kết quả trùng bit như trước.
 * - Hàng có NaN, toàn -inf, hoặc có +inf: đúng như forward, y là NaN và
 *   grad_x lan truyền NaN.
 * - N = 1 với x hữu hạn: y = 1, dot = grad_out_0, grad_x = 1*(g-g) = 0.
 * - numel(grad_x) = 0: MLL_OK, không đọc, không ghi (như forward).
 *
 * Dtype: x, grad_out, grad_x cùng dtype thuộc {f64, f32, bf16, f16};
 *   lệch: MLL_E_DTYPE. Nguyên/bool: MLL_E_UNSUPPORTED sau khi đã khớp dtype.
 *
 * Shape (MLL_E_SHAPE): x.ndim >= 1; grad_out và grad_x cùng ndim/shape với x.
 *
 * Layout: x, grad_out nhận mọi stride >= 0 (chỉ đọc), kể cả stride 0
 *   và tự chồng. grad_x bị ghi: chiều kích thước > 1 có stride 0 hoặc tự
 *   chồng: MLL_E_LAYOUT. data căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của grad_x không giao khoảng của x hoặc
 *   grad_out: MLL_E_ALIAS (tính tại chỗ bị cấm vì kernel đọc lại x nhiều lần
 *   trong hàng sau khi đã có thể ghi phần tử đầu).
 *
 * Workspace: mll_softmax_backward_workspace luôn trả 0, không đọc
 *   trường nào; kernel bỏ qua ws và ws_bytes như forward.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp; chép khuôn softmax forward):
 * 1. mll_tensor_check: grad_x, grad_out, x theo thứ tự tham số.
 * 2. dtype của grad_out, x khác grad_x -> MLL_E_DTYPE.
 * 3. dtype không thuộc {f64, f32, bf16, f16} -> MLL_E_UNSUPPORTED.
 * 4. x.ndim < 1 hoặc shape grad_x/grad_out khác x -> MLL_E_SHAPE.
 * 5. numel(grad_x) = 0 -> MLL_OK, không đọc data.
 * 6. data NULL của grad_x, grad_out, x -> MLL_E_ARG.
 * 7. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 8. grad_x giao byte với grad_out hoặc x -> MLL_E_ALIAS.
 * 9. layout ghi của grad_x -> MLL_E_LAYOUT.
 * 10. căn lề data của cả ba tensor -> MLL_E_LAYOUT.
 * 11. lập kế hoạch duyệt theo hàng; kiểm phòng thủ -> MLL_E_INVARIANT.
 * 12. ghi.
 * Mọi lỗi trả trước bước 12 thì grad_x không đổi byte.
 *
 * Descriptor: chụp cả ba descriptor ngay đầu thân kernel,
 * trước bước 1 (descriptor NULL giữ NULL để bước 1 trả MLL_E_ARG); mọi lần
 * đọc sau đó đều qua bản chụp, kể cả sau byte ghi đầu tiên.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA,
 * không biến toàn cục hay static ghi được; không BLAS. Chỉ gọi libm
 * (exp/expf), link bằng -lm.
 */
#ifndef MLL_G6_SOFTMAX_BWD_H
#define MLL_G6_SOFTMAX_BWD_H

#include "mll_common.h"

MLL_API size_t mll_softmax_backward_workspace(const mll_tensor *grad_x,
                                              const mll_tensor *grad_out, const mll_tensor *x);
MLL_API mll_status mll_softmax_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                        const mll_tensor *x, void *ws, size_t ws_bytes);

#endif /* MLL_G6_SOFTMAX_BWD_H */

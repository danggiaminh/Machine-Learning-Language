/*
 * silu_bwd.h: mll_silu_backward, mll_relu_backward (gradient của silu, relu theo từng
 * phần tử).
 *
 * Phạm vi đợt này:
 * - Phần tử độc lập như forward (ref/act.h): không có chiều đặc biệt, không
 *   broadcast. Kernel nhận x gốc (không phải y = silu(x) đã lưu): sigma được
 *   tính lại đúng khuôn forward.
 * - Không có gelu backward, không có tham số vô hướng.
 *
 * Công thức cho mỗi phần tử, đúng khuôn forward:
 *   t = exp(-x) (exp cho f64, expf cho f32-kind);
 *   d = 1 + t;
 *   sigma = 1 / d;              (một phép chia)
 *   one_minus = 1 - sigma;
 *   deriv = sigma * (1 + x * one_minus);   (hai phép nhân, một phép cộng)
 *   grad_x = grad_out * deriv.
 * Mỗi phép là một câu lệnh riêng, không FMA (-ffp-contract=off).
 * Kiểu tính: f64 cho f64; f32 cho f32, bf16, f16 (nâng chính xác, ghi RNE
 * đúng một lần cho grad_x).
 * - Giá trị đặc biệt theo IEEE, không chặn:
 *   x = +inf: t = 0, sigma = 1, deriv = 1*(1+inf*0) = NaN -> grad_x NaN;
 *   x = -inf: t = +inf, sigma = 0, deriv = 0*(1+(-inf)*1)
 *   = NaN -> grad_x NaN; x = NaN -> NaN lan truyền.
 *   x = -100 (f64): t = exp(100) hữu hạn lớn, sigma ~3.7e-44, deriv =
 *   sigma*(1+x*(1-sigma)) ~ -3.7e-42 (âm vì 1+x âm) nên grad_x ~ -3.7e-42
 *   * grad_out; ở f32, expf(100) = +inf nên
 *   sigma = 0 và grad_x = 0 — khác biệt dtype do đường expf của forward, đã
 *   khai ở đây thay vì âm thầm sửa bằng công thức sigmoid ổn định khác.
 *
 * relu: grad_x = x <= 0 ? 0 : grad_out (đạo hàm tại 0 là 0; x NaN chuyển
 * grad_out nguyên vẹn). Mọi mục dưới đây áp dụng cho cả hai hàm.
 *
 * Dtype: x, grad_out, grad_x cùng dtype thuộc {f64, f32, bf16, f16};
 *   lệch: MLL_E_DTYPE. Nguyên/bool: MLL_E_UNSUPPORTED sau khi đã khớp dtype.
 *
 * Shape (MLL_E_SHAPE): grad_out và grad_x cùng ndim/shape với x (không
 *   broadcast, kể cả chiều 0/1).
 *
 * Layout: x, grad_out nhận mọi stride >= 0 (chỉ đọc), kể cả stride 0
 *   và tự chồng. grad_x bị ghi: chiều kích thước > 1 có stride 0 hoặc tự
 *   chồng: MLL_E_LAYOUT. data căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của grad_x không giao khoảng của x hoặc
 *   grad_out: MLL_E_ALIAS.
 *
 * Workspace: mll_silu_backward_workspace, mll_relu_backward_workspace luôn
 *   trả 0, không đọc trường nào; kernel bỏ qua ws và ws_bytes như forward.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp; chép khuôn act forward):
 * 1. mll_tensor_check: grad_x, grad_out, x theo thứ tự tham số.
 * 2. dtype của grad_out, x khác grad_x -> MLL_E_DTYPE.
 * 3. dtype không thuộc {f64, f32, bf16, f16} -> MLL_E_UNSUPPORTED.
 * 4. shape grad_x/grad_out bằng x -> MLL_E_SHAPE.
 * 5. numel(grad_x) = 0 -> MLL_OK, không đọc data.
 * 6. data NULL của grad_x, grad_out, x -> MLL_E_ARG.
 * 7. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 8. grad_x giao byte với grad_out hoặc x -> MLL_E_ALIAS.
 * 9. layout ghi của grad_x -> MLL_E_LAYOUT.
 * 10. căn lề data của cả ba tensor -> MLL_E_LAYOUT.
 * 11. lập kế hoạch duyệt (bỏ chiều 1, gộp chiều liền kề với cả ba tensor);
 *     kiểm phòng thủ -> MLL_E_INVARIANT, luôn trước byte ghi đầu.
 * 12. ghi.
 * Mọi lỗi trả trước bước 12 thì grad_x không đổi byte.
 *
 * Descriptor: chụp cả ba descriptor ngay đầu thân kernel,
 * trước bước 1 (NULL giữ NULL để bước 1 trả MLL_E_ARG); mọi lần đọc sau đó
 * đều qua bản chụp.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA,
 * không biến toàn cục hay static ghi được; không BLAS. Chỉ gọi libm
 * (exp/expf), link bằng -lm.
 */
#ifndef MLL_G6_SILU_BWD_H
#define MLL_G6_SILU_BWD_H

#include "mll_common.h"

MLL_API size_t mll_silu_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                           const mll_tensor *x);
MLL_API mll_status mll_silu_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                     const mll_tensor *x, void *ws, size_t ws_bytes);
MLL_API size_t mll_relu_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                           const mll_tensor *x);
MLL_API mll_status mll_relu_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                     const mll_tensor *x, void *ws, size_t ws_bytes);

#endif /* MLL_G6_SILU_BWD_H */

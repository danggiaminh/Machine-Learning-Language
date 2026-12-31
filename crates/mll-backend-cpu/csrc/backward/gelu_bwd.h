/*
 * gelu_bwd.h: mll_gelu_backward (gradient của gelu exact theo từng phần
 * tử).
 *
 * Phạm vi đợt này:
 * - Phần tử độc lập như forward (ref/act.h): không có chiều đặc biệt,
 *   không broadcast. Kernel nhận x gốc (không phải y = gelu(x) đã lưu).
 * - Không có tham số vô hướng.
 *
 * Công thức cho mỗi phần tử (kiểu tính như forward: f64 cho f64; f32-kind
 * tính ở f32, bf16/f16 nâng chính xác lên f32, ghi RNE một lần):
 *   a = x * K, K = sqrt(1/2); e = erf(a) (erff cho f32-kind);
 *   s = 0.5 * (1.0 + e); term2 = (x * coef) * exp(-a*a);
 *   deriv = s + term2; grad_x = grad_out * deriv.
 * với coef = 1/sqrt(2*pi), mỗi phép một lần làm tròn ở kiểu tính
 * (hai phép nhân riêng cho term2). Đạo hàm của
 * x * 0.5 * (1 + erf(x/sqrt(2))): phần tuyến tính cho
 * 0.5 * (1 + erf(a)) và phần erf cho x * exp(-a*a) / sqrt(2*pi).
 * Thứ tự trên được giữ cố định; ở các
 * dtype f32/bf16/f16 tham chiếu là đường f32 của chính header
 * này.
 * - Giá trị đặc biệt theo IEEE qua libm (không chặn): x = +inf cho
 *   erf(+inf) = 1 và exp(-inf) = 0 nên deriv = 0.5*(1+1) + inf*coef*0
 *   = 1 + NaN = NaN -> grad_x NaN; x = -inf tương tự
 *   NaN. x lớn hữu hạn:
 *   exp(-a*a) dưới tràn về +0 và erf bão hoà ±1 nên deriv -> 1 (x dương
 *   lớn) hoặc 0.5*(1+(-1)) + x*coef*(+0) = +0 (x âm lớn, dấu của số 0
 *   theo phép cộng round-to-nearest).
 * - x = -0: a = -0, erf(-0) = -0, deriv = 0.5*(1+(-0)) + (-0)*coef*1
 *   = 0.5.
 *
 * Dtype: x, grad_out, grad_x cùng dtype thuộc {f64, f32, bf16, f16};
 *   lệch: MLL_E_DTYPE. Nguyên/bool: MLL_E_UNSUPPORTED sau khi đã khớp
 *   dtype.
 *
 * Shape (MLL_E_SHAPE): grad_out và grad_x cùng ndim/shape với x (không
 *   broadcast, kể cả chiều 0/1).
 *
 * Layout: x, grad_out nhận mọi stride >= 0 (chỉ đọc), kể cả
 *   stride 0 và tự chồng. grad_x bị ghi: chiều kích thước > 1 có stride
 *   0 hoặc tự chồng -> MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của grad_x không giao khoảng của x hoặc
 *   grad_out: MLL_E_ALIAS.
 *
 * Workspace: mll_gelu_backward_workspace luôn trả 0, không đọc
 *   trường nào; kernel bỏ qua ws và ws_bytes như forward.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp; chép khuôn silu_bwd/act forward):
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
 * 11. lập kế hoạch duyệt (bỏ chiều 1, gộp chiều liền kề với cả ba
 *     tensor); kiểm phòng thủ -> MLL_E_INVARIANT, luôn trước byte ghi
 *     đầu.
 * 12. ghi.
 * Mọi lỗi trả trước bước 12 thì grad_x không đổi byte.
 *
 * Descriptor: chụp cả ba descriptor ngay đầu thân
 * kernel, trước bước 1 (NULL giữ NULL để bước 1 trả MLL_E_ARG); mọi lần
 * đọc sau đó đều qua bản chụp.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không
 * VLA, không biến toàn cục hay static ghi được; không BLAS. Chỉ gọi
 * libm (exp/expf, erf/erff), link bằng -lm.
 */
#ifndef MLL_G6_GELU_BWD_H
#define MLL_G6_GELU_BWD_H

#include "mll_common.h"

MLL_API size_t mll_gelu_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                           const mll_tensor *x);
MLL_API mll_status mll_gelu_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                    const mll_tensor *x, void *ws, size_t ws_bytes);

#endif /* MLL_G6_GELU_BWD_H */

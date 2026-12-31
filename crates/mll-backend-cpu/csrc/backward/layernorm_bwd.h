/*
 * layernorm_bwd.h: mll_layernorm_backward (gradient của layernorm theo
 * chiều cuối).
 *
 * Phạm vi đợt này (khớp ranh giới của forward):
 * - layernorm theo chiều cuối: x có ndim >= 1, D = x.shape[ndim-1];
 *   weight và bias bắt buộc có shape [D]. eps là tham số vô hướng double.
 * - grad_x là output ghi-mới cùng shape với x; grad_weight và grad_bias
 *   là output ghi-mới shape [D], tổng đóng góp theo từng hàng. Cộng dồn
 *   vào gradient tích lũy của bước trước là việc của autodiff/runtime.
 * - Giới hạn D của forward áp dụng nguyên: f32/bf16/f16 D > MLL_LN_MAX_D_F32
 *   (2^29) và f64 D > MLL_LN_MAX_D_F64 (2^25) -> MLL_E_UNSUPPORTED (bước
 *   4b), kể cả khi numel(x) = 0. Hai macro định nghĩa một lần ở ref/norm.h
 *   (#12); layernorm_bwd.c include header đó, không chép số.
 *
 * Công thức cho mỗi hàng, với mu/var/r đúng bit như forward (ref/norm.h),
 * xn_j = d_j * r (d_j như forward: (x_j - mu) - mu_lo ở f32-kind, x_j - mu ở f64),
 * g_j = grad_out_j:
 *   grad_x_j = r * (g_j * w_j - mean_k(g_k * w_k)
 *                   - xn_j * mean_k(g_k * w_k * xn_k))
 *   grad_weight_j (cộng dồn qua các hàng) += g_j * xn_j
 *   grad_bias_j   (cộng dồn qua các hàng) += g_j
 * Mỗi phép là một câu lệnh riêng, làm tròn đúng một lần, không FMA
 * (-ffp-contract=off).
 * - f64 (không đổi): mu hai lượt (corrected two-pass) như forward; q của
 *   var, c1 = Σ g*w, c2 = Σ g*w*xn cộng dồn tuần tự theo j bằng double;
 *   var/mean = tổng / (double)D.
 * - f32, bf16, f16:
 *   mu, mu_lo như forward: s double, s = s + (double)x_j tuần tự;
 *     md = s / (double)D; mu = (float)md; mu_lo = (float)(md - (double)mu).
 *   var: d_j = (x_j - mu) - mu_lo (f32, như forward); e_j = (double)d_j; q =
 *     acc8(e_j * e_j); var = (float)(q / (double)D); a = var + eps_f;
 *     t = sqrtf(a); r = 1.0f / t. Đúng như forward mới, nên r của
 *     backward trùng bit r của forward.
 *   c1 = acc8((double)g_j * (double)w_j); mean_gw = (float)(c1 / (double)D).
 *   c2 = acc8(((double)g_j * (double)w_j) * (double)xn_j), với xn_j =
 *     d_j * r (f32); mean_gwx = (float)(c2 / (double)D). c1 và c2 cộng
 *     song song trong cùng vòng, hai bộ làn riêng (bit không phụ thuộc
 *     cộng chung hay tách vòng).
 *   Phần theo phần tử giữ ở f32 như cũ: gw_j = g_j * w_j; term = xn_j *
 *     mean_gwx; inner = gw_j - mean_gw; inner2 = inner - term; grad_x_j =
 *     r * inner2; grad_weight/grad_bias cộng dồn f32 tuần tự theo thứ tự
 *     hàng trong workspace.
 *   acc8(term_j), j = 0..D-1: tám làn double a[l] = +0.0; với mỗi khối đủ
 *     8 phần tử, a[l] = a[l] + term_(j+l), l = 0..7; gộp q = ((a0 + a4) +
 *     (a2 + a6)) + ((a1 + a5) + (a3 + a7)); phần đuôi D mod 8 phần tử cộng
 *     tiếp q = q + term_j theo j tăng dần. D < 8: chỉ có đuôi, q bắt đầu
 *     từ +0.0. Thứ tự chỉ phụ thuộc D, không phụ thuộc địa chỉ hay stride.
 *   Lý do (tích lũy chính xác hơn có ghi lý do): tổng f32
 *     tuần tự của các số hạng cùng dấu mất chính xác khi D lớn (đo với
 *     randn x 2, so long double: sai số tương đối của var
 *     4,5e-4 ở D = 2^20 và 2,8e-2 ở D = 2^24; tám làn double cỡ 1e-8).
 *     Số hạng e*e và g*w đúng tuyệt đối (tích hai số 24 bit), c2 làm tròn
 *     một lần; tổng double không tràn với số hạng hữu hạn (|số hạng| <=
 *     FLT_MAX^3, D <= 2^29). Chia (double)D đúng tuyệt đối, thay (float)D
 *     vốn không đúng khi D > 2^24.
 *   Chi phí: làn cộng là mảng cỡ cố định trên stack (3 x 8 double), cỡ
 *     workspace không đổi; số lượt đọc không đổi.
 * Workspace kiểu tính: f64 cho f64, f32 cho f32/bf16/f16 (đọc lên f32
 * chính xác, ghi RNE đúng một lần cho cả ba output).
 * - Hàng hằng với eps = 0: mu đúng tuyệt đối theo chứng minh của
 *   forward nên d_j = 0, var = 0, r = 1/0 = +inf, xn_j = 0*inf = NaN ->
 *   grad_x và đóng góp grad_weight NaN (grad_bias
 *   vẫn bằng Σ g vì bias cộng trực tiếp).
 * - NaN trong x, weight, bias (phần tử được đọc) hoặc grad_out: lan
 *   truyền theo IEEE; bias chỉ ảnh hưởng qua forward ở các
 *   vị trí được đọc vào các tổng — ở backward bias không xuất hiện trong
 *   công thức nên NaN của bias không lan (khớp autograd: grad theo x/w
 *   không phụ thuộc trị của bias).
 * - numel(x) = 0: (a) D = 0: grad_weight/grad_bias shape [0], MLL_OK
 *   không đọc data. (b) Có chiều hàng bằng 0 (numel(x)=0, D>0): grad_x
 *   numel 0 không ghi; grad_weight và grad_bias ghi toàn 0 (tổng trên
 *   tập hàng rỗng).
 *
 * Dtype: x, weight, bias, grad_out, grad_x, grad_weight, grad_bias cùng
 *   một dtype thuộc {f64, f32, bf16, f16}; lệch: MLL_E_DTYPE.
 *   Nguyên/bool: MLL_E_UNSUPPORTED sau khi đã khớp dtype.
 *
 * Tham số eps (MLL_E_ARG): NaN, âm, +inf; với f32, bf16, f16 thêm
 *   eps > FLT_MAX. eps = 0 hợp lệ. Như forward (norm.h bước 4).
 *
 * Shape (MLL_E_SHAPE): x.ndim >= 1; grad_x cùng ndim/shape với x;
 *   weight/bias/grad_weight/grad_bias ndim == 1 và shape[0] == D;
 *   grad_out cùng shape với x (không broadcast).
 *
 * Layout: x, weight, bias, grad_out nhận mọi stride >= 0 (chỉ
 *   đọc), kể cả chiều cuối stride != 1. grad_x, grad_weight, grad_bias
 *   bị ghi: chiều kích thước > 1 có stride 0 hoặc tự chồng ->
 *   MLL_E_LAYOUT. Cộng dồn trong workspace rồi ghi thẳng theo stride
 *   của grad_weight/grad_bias.
 *
 * Alias: khoảng byte của bất kỳ output nào không giao khoảng
 *   của x, weight, bias, grad_out hay của output còn lại:
 *   MLL_E_ALIAS. Phần ws được dùng (accumulator) giao bất kỳ tensor
 *   nào: MLL_E_ALIAS ở bước kiểm ws (sau WORKSPACE).
 *
 * Workspace: mll_layernorm_backward_workspace trả số byte cần
 *   cho hai accumulator grad_weight và grad_bias ở kiểu tính (mỗi đoạn
 *   D phần tử, làm tròn lên bội MLL_WS_ALIGN); 0 khi D = 0. Hàm thuần
 *   kiểm đủ dtype, shape từng phần tử, layout-ghi và miền eps như
 *   kernel; mô tả bị từ chối trả 0. Tràn segment: hàm thuần trả 0,
 *   kernel trả MLL_E_UNSUPPORTED ở bước kiểm ws.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: grad_x, grad_weight, grad_bias, grad_out, x,
 *    weight, bias theo thứ tự tham số.
 * 2. dtype của grad_weight, grad_bias, grad_out, x, weight, bias khác
 *    grad_x -> MLL_E_DTYPE.
 * 3. dtype ngoài {f64, f32, bf16, f16} -> MLL_E_UNSUPPORTED.
 * 4. eps không hợp lệ -> MLL_E_ARG.
 * 4a. shape: x.ndim >= 1, grad_x/grad_out bằng x từng chiều,
 *     weight/bias/grad_weight/grad_bias có shape [D] -> MLL_E_SHAPE.
 * 4b. D vượt giới hạn mu của layernorm (MLL_LN_MAX_D_F32 hoặc
 *     MLL_LN_MAX_D_F64 của ref/norm.h) -> MLL_E_UNSUPPORTED (kể cả
 *     numel(x) = 0).
 * 5. numel(x) = 0: xử lý theo từng output (D = 0 -> MLL_OK không đọc;
 *    không có hàng nào -> grad_x không ghi, grad_weight/grad_bias ghi
 *    toàn 0 sau khi kiểm alias/layout/ws như các bước dưới).
 * 6. data NULL của tensor sẽ được truy cập -> MLL_E_ARG.
 * 7. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 8. alias output-vs-input và output-vs-output -> MLL_E_ALIAS.
 * 9. layout ghi của ba output + căn lề mọi tensor được truy cập ->
 *    MLL_E_LAYOUT; ws thiếu/lệch căn -> MLL_E_WORKSPACE (thắng
 *    ALIAS-ws); ws giao tensor -> MLL_E_ALIAS. Tràn segment ở đây trả
 *    MLL_E_UNSUPPORTED trước WORKSPACE.
 * 10. Ghi: zero hai accumulator; duyệt hàng cộng dồn grad_weight/
 *     grad_bias và ghi grad_x từng hàng; cuối cùng ghi hai accumulator
 *     theo stride của chúng. Mọi lỗi trước bước 10 thì không output
 *     nào đổi byte.
 *
 * Descriptor: chụp cả bảy descriptor ngay đầu thân
 * kernel, trước bước 1 (NULL giữ NULL để bước 1 trả MLL_E_ARG); hàm
 * thuần workspace cũng chụp trước khi kiểm.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không
 * VLA, không biến toàn cục hay static ghi được; không BLAS. Chỉ gọi
 * libm (sqrtf, sqrt), link bằng -lm.
 */
#ifndef MLL_G6_LAYERNORM_BWD_H
#define MLL_G6_LAYERNORM_BWD_H

#include "mll_common.h"

MLL_API size_t mll_layernorm_backward_workspace(const mll_tensor *grad_x,
                                                const mll_tensor *grad_weight,
                                                const mll_tensor *grad_bias,
                                                const mll_tensor *grad_out,
                                                const mll_tensor *x,
                                                const mll_tensor *weight,
                                                const mll_tensor *bias, double eps);
MLL_API mll_status mll_layernorm_backward(const mll_tensor *grad_x,
                                          const mll_tensor *grad_weight,
                                          const mll_tensor *grad_bias,
                                          const mll_tensor *grad_out, const mll_tensor *x,
                                          const mll_tensor *weight, const mll_tensor *bias,
                                          double eps, void *ws, size_t ws_bytes);

#endif /* MLL_G6_LAYERNORM_BWD_H */

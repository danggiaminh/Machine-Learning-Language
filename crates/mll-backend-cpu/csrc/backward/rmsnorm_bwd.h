/*
 * rmsnorm_bwd.h: mll_rmsnorm_backward (gradient của rmsnorm theo chiều cuối).
 *
 * Phạm vi đợt này:
 * - rmsnorm theo chiều cuối như forward (ref/norm.h): x có ndim >= 1, D =
 *   x.shape[ndim-1]; weight bắt buộc có shape [D] (forward của mll luôn bắt
 *   buộc weight; trường hợp không có weight nằm ngoài phạm vi này).
 * - grad_x là output ghi-mới cùng shape với x; grad_weight là output ghi-mới
 *   shape [D], tổng của đóng góp theo từng hàng. Cộng dồn vào gradient tích
 *   lũy của bước trước là việc của autodiff/runtime, không phải kernel này.
 * - eps là tham số vô hướng double của DPS, cùng miền với forward.
 * - Không có layernorm backward, không có bias.
 *
 * Công thức cho mỗi hàng, với r = 1/sqrt(mean(x^2)+eps) đúng bit như forward
 * (t = sqrtf/sqrt một lần, r = 1/t), xn_j = x_j * r, g_j = grad_out_j:
 *   grad_x_j = r * (g_j * w_j - xn_j * mean_k(g_k * w_k * xn_k))
 *   grad_weight_j (cộng dồn qua các hàng) += g_j * xn_j
 * Mỗi phép là một câu lệnh riêng, làm tròn đúng một lần, không FMA
 * (-ffp-contract=off).
 * - f64 (không đổi): s = Σ x_j*x_j và c = Σ g_j*w_j*xn_j cộng dồn tuần tự
 *   theo j bằng double; m = s / (double)D; mean_c = c / (double)D.
 * - f32, bf16, f16, đúng như rmsnorm forward mới
 *   (ref/norm.h):
 *   s = acc8(e_j * e_j), e_j = (double)x_j (đúng tuyệt đối); m =
 *     (float)(s / (double)D); a = m + eps_f; t = sqrtf(a); r = 1.0f / t.
 *   c = acc8(((double)g_j * (double)w_j) * (double)xn_j), với xn_j = x_j * r
 *     (f32); mean_c = (float)(c / (double)D).
 *   Phần theo phần tử giữ ở f32 như cũ: gw = g_j * w_j; inner = gw - xn_j *
 *     mean_c; grad_x_j = r * inner.
 *   acc8 như layernorm_bwd.h: tám làn double +0.0; mỗi khối đủ 8 phần tử
 *     a[l] = a[l] + term_(j+l); gộp ((a0 + a4) + (a2 + a6)) + ((a1 + a5) +
 *     (a3 + a7)); phần đuôi D mod 8 cộng tiếp theo j tăng dần; D < 8 chỉ có
 *     đuôi, bắt đầu từ +0.0. Thứ tự chỉ phụ thuộc D, không phụ thuộc địa chỉ
 *     hay stride.
 *   Lý do (tích lũy chính xác hơn có ghi lý do): Σx² là
 *     tổng các số hạng không âm, cộng f32 tuần tự mất chính xác khi D lớn
 *     cùng cơ chế với var của layernorm (đo: var f32 tuần tự sai
 *     tương đối 4,5e-4 ở D = 2^20, 2,8e-2 ở 2^24; tám làn double cỡ 1e-8).
 *     Tổng double không tràn với số hạng hữu hạn ở mọi D biểu diễn được
 *     (|số hạng| <= FLT_MAX^3 cỡ 3,9e115, D < 2^63). Chia (double)D thay
 *     (float)D vốn không đúng khi D > 2^24.
 *   Chi phí: làn cộng là mảng cỡ cố định trên stack (2 x 8 double), cỡ
 *     workspace không đổi; số lượt đọc không đổi.
 * grad_weight cộng dồn tuần tự theo thứ tự hàng, trong workspace kiểu tính ở
 * f64 cho f64 và f32 cho f32/bf16/f16 (bf16/f16 đọc lên f32 chính xác,
 * ghi RNE đúng một lần cho grad_x và grad_weight).
 * - Hàng toàn 0 với eps > 0: r = 1/sqrt(eps) hữu hạn, xn = 0, grad_x = r*g*w
 *   (ví dụ hàng toàn 0, eps=1e-6, w=1, g=1 cho grad_x = 1000), và đóng
 *   góp grad_weight của hàng là 0.
 * - eps = 0 với hàng toàn 0: r = +inf, xn = 0*inf = NaN -> NaN lan truyền như
 *   forward.
 * - NaN trong hàng x, weight (phần tử được đọc) hoặc grad_out: lan truyền
 *   theo IEEE; một NaN làm cả hàng grad_x NaN và các vị trí
 *   grad_weight được đọc NaN.
 * - numel(x) = 0: (a) D = 0 với ndim >= 1: grad_weight shape [0] numel 0,
 *   MLL_OK không đọc data (như forward D=0 là MLL_E_SHAPE? Không: forward
 *   trả shape cho D=0 qua numel(out)=0 -> OK; backward tương tự xử lý theo
 *   từng output ở mục Thứ tự kiểm). (b) Có chiều hàng bằng 0 (numel(x)=0,
 *   D>0): grad_x numel 0 không ghi; grad_weight phải được ghi toàn 0 (tổng
 *   trên tập hàng rỗng). Đây là khác biệt hai-output
 *   như ở matmul_backward: không được trả OK sớm mà giữ nguyên byte cũ.
 *
 * Dtype: x, weight, grad_out, grad_x, grad_weight cùng một dtype thuộc
 *   {f64, f32, bf16, f16}; lệch: MLL_E_DTYPE. Nguyên/bool: MLL_E_UNSUPPORTED
 *   sau khi đã khớp dtype.
 *
 * Tham số eps (MLL_E_ARG): NaN, âm, +inf; với f32, bf16, f16 thêm
 *   eps > FLT_MAX. eps = 0 hợp lệ. Như forward (norm.h bước 4).
 *
 * Shape (MLL_E_SHAPE): x.ndim >= 1; grad_x.ndim == x.ndim và
 *   grad_x.shape == x.shape (không broadcast); weight.ndim == 1 và
 *   weight.shape[0] == D; grad_out cùng shape với x; grad_weight cùng shape
 *   với weight.
 * Ngoại lệ D = 0: shape vẫn đúng theo các đẳng thức trên (mọi chiều cuối
 * đều 0), kernel xử lý ở nhánh numel=0 của từng output.
 *
 * Layout: x, weight, grad_out nhận mọi stride >= 0 (chỉ đọc), kể cả
 *   chiều cuối stride != 1. grad_x, grad_weight bị ghi: chiều kích thước > 1
 *   có stride 0 hoặc tự chồng: MLL_E_LAYOUT. Riêng grad_weight: khi nghiệm
 *   hàng > 0, cộng dồn trong workspace rồi ghi thẳng theo stride của nó;
 *   stride 0 ở chiều duy nhất (D>1) bị layout chặn như trên.
 *   data căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của grad_x hoặc grad_weight không giao khoảng
 *   của x, weight, grad_out, hay của output còn lại: MLL_E_ALIAS.
 *   Phần ws được dùng (grad_weight accumulator) giao bất kỳ tensor nào của
 *   lời gọi: MLL_E_ALIAS ở bước kiểm ws.
 *
 * Workspace: mll_rmsnorm_backward_workspace trả số byte cần cho
 *   accumulator grad_weight ở kiểu tính (f64: D*8 byte; f32-kind: D*4 byte),
 *   làm tròn lên bội MLL_WS_ALIGN; 0 khi D = 0. Hàm thuần kiểm đủ dtype,
 *   shape từng phần tử, layout ghi và miền eps như kernel; mô tả bị từ
 *   chối trả 0 và kernel trả mã lỗi tương ứng. Kernel kiểm ws ở bước 10
 *   như khuôn matmul.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: grad_x, grad_weight, grad_out, x, weight theo thứ tự
 *    tham số.
 * 2. dtype của grad_weight, grad_out, x, weight khác grad_x -> MLL_E_DTYPE.
 * 3. dtype không thuộc {f64, f32, bf16, f16} -> MLL_E_UNSUPPORTED.
 * 4. eps không hợp lệ -> MLL_E_ARG.
 * 5. shape như mục Shape -> MLL_E_SHAPE.
 * 6. data NULL của tensor sẽ được truy cập: grad_x khi numel(x) > 0;
 *    grad_weight luôn khi D > 0 (kể cả khi không có hàng nào, vì nó phải bị
 *    ghi toàn 0); grad_out, x, weight khi numel(x) > 0 -> MLL_E_ARG.
 *    (D = 0: mọi output numel 0, data được là NULL, trả OK ở bước 7.)
 * 7. numel(x) = 0 và D = 0 -> MLL_OK không đọc data.
 *    numel(x) = 0 và D > 0 -> vẫn đi tiếp để zero-fill grad_weight ở bước 11.
 * 8. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 9. alias output với x, weight, grad_out và giữa hai output -> MLL_E_ALIAS.
 * 10. layout ghi của grad_x, grad_weight, căn lề mọi tensor được truy cập
 *     -> MLL_E_LAYOUT; ws thiếu/lệch căn -> MLL_E_WORKSPACE; ws giao
 *     tensor bất kỳ -> MLL_E_ALIAS.
 * 11. ghi: zero-fill accumulator trong ws, duyệt mọi hàng tính grad_x và
 *     cộng dồn grad_weight, rồi ghi grad_weight một lần theo stride của nó.
 *     Mọi lỗi trước bước 11 thì không tensor nào đổi byte; ws sạch trước
 *     khi dùng không được giả định (kernel tự zero accumulator).
 * Mọi lỗi trả trước bước 11 thì grad_x, grad_weight không đổi byte.
 *
 * Descriptor: chụp cả năm descriptor trước mọi byte ghi;
 * vòng ghi chỉ đọc bản chụp.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA,
 * không biến toàn cục hay static ghi được; không BLAS. Chỉ gọi libm
 * (sqrtf, sqrt), link bằng -lm. Workspace duy nhất là accumulator được
 * planner cấp.
 */
#ifndef MLL_G6_RMSNORM_BWD_H
#define MLL_G6_RMSNORM_BWD_H

#include "mll_common.h"

MLL_API size_t mll_rmsnorm_backward_workspace(const mll_tensor *grad_x,
                                              const mll_tensor *grad_weight,
                                              const mll_tensor *grad_out, const mll_tensor *x,
                                              const mll_tensor *weight, double eps);
MLL_API mll_status mll_rmsnorm_backward(const mll_tensor *grad_x,
                                        const mll_tensor *grad_weight,
                                        const mll_tensor *grad_out, const mll_tensor *x,
                                        const mll_tensor *weight, double eps, void *ws,
                                        size_t ws_bytes);

#endif /* MLL_G6_RMSNORM_BWD_H */

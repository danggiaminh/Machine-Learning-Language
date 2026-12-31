/*
 * matmul_backward.h: mll_matmul_backward (gradient của phép nhân ma trận 2D).
 *
 * Phạm vi đợt này (khớp ranh giới của matmul forward):
 * - Chỉ 2D: a là [M,K], b là [K,N], grad_out là [M,N]; grad_a là [M,K],
 *   grad_b là [K,N]. ndim khác 2 ở bất kỳ tensor nào: MLL_E_SHAPE.
 *   Batch, broadcast và dạng 1D chưa có trong đợt này: mở rộng sau
 *   khi autodiff chốt ngữ nghĩa cộng dồn qua batch. Kernel không tự
 *   suy shape của grad_a/grad_b.
 * - grad_a và grad_b là output ghi mới (không phải inout): chúng được ghi
 *   đè toàn bộ tại mỗi phần tử của chính nó, như out của mll_matmul. Cộng
 *   dồn vào gradient tích lũy của bước trước là việc của autodiff/runtime
 *   không phải của kernel này.
 * - Kernel triển khai bằng hai lời gọi mll_matmul của G1 trên descriptor
 *   chuyển vị dựng cục bộ (stride hoán đổi của b và a đã chụp): không lặp
 *   lại đường cblas/layout/workspace thứ hai. Thứ tự phép tính là thứ tự
 *   của mll_matmul trên từng tích; bf16/f16 qua f32 trong ws của từng lời
 *   gọi, chính xác như forward.
 *
 * Dtype: a, b, grad_out, grad_a, grad_b cùng một dtype thuộc
 *   {f64, f32, bf16, f16}; lệch nhau: MLL_E_DTYPE. i64, i32, i8, bool:
 *   MLL_E_UNSUPPORTED sau khi đã khớp dtype (như matmul forward).
 *
 * Shape: a [M,K], b [K,N], grad_out [M,N], grad_a [M,K], grad_b [K,N].
 *   Sai: MLL_E_SHAPE. Không broadcast.
 *
 * Trường hợp rỗng (khác forward vì có hai output):
 * - M = 0, K,N > 0: grad_a numel 0 không ghi; grad_b [K,N] numel > 0 được
 *   ghi toàn 0 (một tổng rỗng theo chiều M). a, b, grad_out không được đọc
 *   (giá trị 0 độc lập nội dung của chúng, kể cả NaN); data của chúng được
 *   là NULL. Output được ghi vẫn phải qua mọi kiểm data/alias/layout/căn lề.
 * - N = 0, M,K > 0: grad_a [M,K] được ghi toàn 0; grad_b numel 0 không ghi.
 * - K = 0: cả hai output đều numel 0, không ghi gì, không đọc input.
 * - M = N = 0: cả hai output numel 0, không ghi gì.
 *
 * Workspace: mll_matmul_backward_workspace trả tổng của hai mức cần
 *   độc lập của hai lời gọi mll_matmul con (grad_a = grad_out @ b^T cần
 *   ws cho tích [M,N]x[N,K]; grad_b = a^T @ grad_out cần ws cho tích
 *   [K,M]x[M,N]), làm tròn lên bội MLL_WS_ALIGN. Với f32, f64 luôn 0. Hàm
 *   thuần: chỉ đọc dtype/ndim/shape/stride, không đọc data; mô tả bị từ
 *   chối trả 0 như matmul forward. Kernel dùng cùng một ws tuần tự cho hai
 *   lời gọi con và kiểm ws một lần ở bước 8 theo đúng khuôn matmul.
 *
 * Layout (qua các lời gọi mll_matmul con): đầu vào a, b, grad_out
 *   nhận các dạng hàng-chính/cột-chính mà mll_matmul nhận cho vai trò
 *   tương ứng của chúng ở từng tích con (b được đọc dưới dạng đã chuyển
 *   vị ở tích thứ nhất, a dưới dạng đã chuyển vị ở tích thứ hai); grad_a
 *   và grad_b chỉ nhận hàng-chính như out của forward. Layout ngoài các
 *   dạng này: MLL_E_LAYOUT (planner chèn copy trước khi gọi như forward).
 *   Kiểm layout thực hiện trực tiếp ở kernel này trước khi ghi, theo đúng
 *   điều kiện của hai lời gọi con, để mọi lỗi đều trước byte ghi đầu tiên.
 *
 * Alias: khoảng byte của grad_a hoặc grad_b không giao khoảng của
 *   a, b, grad_out, hay của output còn lại: MLL_E_ALIAS. a, b, grad_out
 *   được giao nhau (đều chỉ đọc). Phần ws được dùng giao bất kỳ tensor nào
 *   của lời gọi: MLL_E_ALIAS ở bước kiểm ws.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp; chép khuôn mll_matmul):
 * 1. mll_tensor_check: grad_a, grad_b, grad_out, a, b theo thứ tự tham số.
 * 2. dtype của grad_b, grad_out, a, b khác grad_a -> MLL_E_DTYPE;
 *    dtype nguyên/bool -> MLL_E_UNSUPPORTED.
 * 3. ndim khác 2 ở bất kỳ tensor nào, hoặc shape khác bộ năm ở mục Shape
 *    -> MLL_E_SHAPE. K không khớp cũng ở đây.
 * 4. (Không có đường rỗng sớm: khi M, N hoặc K bằng 0, các bước 5-7 vẫn
 *    kiểm tensor sẽ được truy cập, rồi output còn numel > 0 được zero-fill.)
 * 5. data NULL của tensor sẽ được truy cập: grad_a/grad_b khi numel của
 *    chính nó > 0 (kể cả khi output còn lại rỗng); grad_out, a, b chỉ khi
 *    M, N, K đều > 0 (khi có chiều bằng 0 thì không tích con nào chạy và
 *    chúng không bị đọc) -> MLL_E_ARG.
 * 6. Khoảng byte của tensor sẽ được truy cập tràn số -> MLL_E_SHAPE; alias
 *    giữa output sẽ ghi với a, b, grad_out (kể cả tensor không được đọc, vì
 *    khoảng của chúng vẫn thuộc lời gọi) và giữa hai output -> MLL_E_ALIAS.
 *    Khoảng rỗng [data,data) không giao gì như khuôn dùng chung.
 * 7. Layout của output sẽ ghi (hàng-chính) và, khi M,N,K > 0, của input theo
 *    vai trò ở từng tích con; data căn lề của tensor sẽ được truy cập
 *    -> MLL_E_LAYOUT. Layout không hợp lệ của tensor không được truy cập
 *    (khi có chiều bằng 0) không bị kiểm ở bước này.
 * 7b. M, N hoặc K > INT32_MAX, hoặc ld của output sẽ ghi > INT32_MAX
 *    (kể cả nhánh zero-fill, vì zero-fill dùng ld đó) -> MLL_E_UNSUPPORTED.
 *    ld của input chỉ xét khi M,N,K > 0, khi thực sự gọi GEMM.
 * 8. Khi cần ws (bf16/f16, chỉ khi M,N,K > 0): ws NULL/quá nhỏ/lệch căn
 *    -> MLL_E_WORKSPACE; ws giao tensor bất kỳ -> MLL_E_ALIAS.
 * 9. Ghi: khi M,N,K > 0 gọi mll_matmul cho grad_a trước, rồi grad_b; khi
 *    có chiều bằng 0 thì zero-fill đúng output còn numel > 0 (nếu có).
 *    Từ đây không còn
 *    đường trả lỗi ở kernel này (các lời gọi con đã được bảo đảm hợp lệ
 *    bởi bước 1-8; nếu một lời gọi con vẫn trả lỗi thì đó là vi phạm bất
 *    biến nội bộ và kernel truyền mã đó nguyên vẹn, với grad_a có thể đã
 *    được ghi — không thể tới được khi các kiểm trên đã qua, như khuôn
 *    của các kernel tổng hợp).
 * Mọi lỗi trả ở bước 1-8 thì không tensor nào đổi byte.
 *
 * NaN, inf: như mll_matmul trên từng tích con; kernel không đổi
 * chế độ làm tròn. bf16/f16: tích con của forward làm tròn RNE một lần
 * khi ghi grad.
 *
 * Descriptor: kernel chụp cả năm descriptor vào biến cục
 * bộ ngay sau kiểm NULL và chỉ đọc bản chụp; các descriptor con cho hai
 * lời gọi mll_matmul được dựng từ bản chụp (đổi hai stride cuối của a/b
 * để chuyển vị), không đọc lại descriptor của bên gọi sau khi ghi bắt đầu.
 *
 * Luồng, cấp phát: một luồng cho phần kiểm và ghép nối;
 * phần GEMM tuân theo luồng của mll_matmul/OpenBLAS như forward. Không cấp
 * phát động, không biến toàn cục ghi được, không giữ con trỏ sau khi trả.
 */
#ifndef MLL_G6_MATMUL_BACKWARD_H
#define MLL_G6_MATMUL_BACKWARD_H

#include "mll_common.h"

MLL_API size_t mll_matmul_backward_workspace(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                             const mll_tensor *grad_out, const mll_tensor *a,
                                             const mll_tensor *b);
MLL_API mll_status mll_matmul_backward(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                       const mll_tensor *grad_out, const mll_tensor *a,
                                       const mll_tensor *b, void *ws, size_t ws_bytes);

/*
 * mll_matmul_backward_check: cùng tham số, chạy đúng các
 * bước kiểm 1-8 và bước dựng hai plan con của mll_matmul_backward (cùng thứ
 * tự, cùng mã) rồi trả MLL_OK ngay trước byte ghi đầu tiên. Không ghi byte
 * nào vào tensor hay ws. MLL_OK nghĩa là mll_matmul_backward trên cùng
 * descriptor, cùng ws sẽ tới bước ghi. Runtime dùng nó trước khi chia hai
 * tích con cho hai luồng (grad_a = grad_out·bᵀ trên luồng gọi, grad_b =
 * aᵀ·grad_out trên mll-blas-1, mỗi tích qua mll_matmul với đúng descriptor
 * con mà bước 9 dựng), nên lỗi của chia cặp là lỗi của kernel và không có
 * byte nào bị ghi khi kernel sẽ trả lỗi. Hai tích ghi hai output rời nhau
 * (bước 6 đã chặn grad_a giao grad_b và giao input), cùng đọc input.
 */
MLL_API mll_status mll_matmul_backward_check(const mll_tensor *grad_a, const mll_tensor *grad_b,
                                             const mll_tensor *grad_out, const mll_tensor *a,
                                             const mll_tensor *b, void *ws, size_t ws_bytes);

#endif /* MLL_G6_MATMUL_BACKWARD_H */

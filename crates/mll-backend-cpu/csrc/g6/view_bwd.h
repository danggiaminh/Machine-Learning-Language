/*
 * view_bwd.h: mll_view_backward (gradient của view/transpose/expand).
 *
 * Thiết kế (khớp cách tầng lõi dựng view):
 * - view_y là descriptor của đầu ra của phép biến đổi: cùng bộ đệm với
 *   x, mang (shape, stride) của view. view/reshape do
 *   mll-core/src/view.rs dựng (chỉ đổi hình dạng trên cùng bộ đệm);
 *   transpose đổi cả (shape, stride); expand có stride 0 ở chiều được
 *   nới.
 * - grad_out là tensor vật liệu hoá độc lập cùng shape như view_y và
 *   cùng dtype với x (thường là contiguous; kernel chỉ dùng
 *   shape/stride của nó để đọc giá trị theo chỉ số hàng).
 * - grad_x cùng shape/dtype với x là output ghi-mới. Đạo hàm phân tán
 *   grad_out về đúng ô gốc của x: tại mỗi vị trí (theo thứ tự hàng của
 *   shape view_y), offset_view = sum(idx_d * stride_d của view_y) là
 *   offset vật lý trong bộ đệm của x; giá trị đọc từ grad_out tại cùng
 *   chỉ số hàng; cộng dồn vào accumulator[offset_view] ở kiểu tính
 *   (f64: double; f32-kind: float; ghi RNE một lần). bf16/f16 nâng
 *   chính xác lên f32. Expand làm nhiều vị trí cùng offset_view
 *   nên cộng dồn tự nhiên; view/reshape/transpose là song ánh nên
 *   suy biến thành chép ngược đúng ô.
 * - Chỉ dtype thực {f64, f32, bf16, f16}: tham số nguyên/bool không chứa
 *   được gradient thực trong cùng dtype theo ngữ nghĩa của đợt này;
 *   tổ hợp ngoài
 *   tập này là MLL_E_UNSUPPORTED sau khi đã khớp dtype.
 * - numel(view_y) = 0: không vị trí nào đóng góp; mọi ô của x được ghi
 *   +0 toàn bộ khi numel(x) > 0 (khớp tổng trên tập rỗng của
 *   autograd); khi numel(x) = 0 thì không ghi gì.
 *
 * Dtype: x, view_y, grad_out, grad_x cùng dtype thuộc tập trên; lệch:
 *   MLL_E_DTYPE.
 *
 * Shape (MLL_E_SHAPE): grad_x cùng shape với x từng chiều;
 *   grad_out cùng ndim và cùng shape từng chiều như view_y; tràn numel
 *   int64 ở bất kỳ tensor nào có phần tử: MLL_E_SHAPE.
 *
 * Layout (như forward):
 * - x, view_y và grad_out nhận mọi stride >= 0 (chỉ đọc), kể cả stride 0
 *   và tự chồng (expand nằm ở view_y chứ không ở x). grad_x bị ghi:
 *   chiều kích thước > 1 có stride 0 hoặc tự chồng -> MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của grad_x không giao khoảng của grad_out,
 *   view_y, x hoặc ws: MLL_E_ALIAS. view_y và x dùng chung bộ đệm theo
 *   thiết kế (đều chỉ đọc) và được phép giao nhau trừ giao với
 *   output/ws. Workspace giao bất kỳ tensor nào: MLL_E_ALIAS ở bước
 *   kiểm ws.
 *
 * Workspace: accumulator theo span lưu của x ở kiểu tính, làm
 *   tròn lên bội MLL_WS_ALIGN; 0 khi numel(x)=0. Hàm thuần tính đúng
 *   need này khi descriptor hợp lệ ở các bước dtype/shape/layout-ghi;
 *   mô tả bị từ chối trả 0. Span tràn int64: hàm thuần trả 0, đường
 *   thực thi trả MLL_E_SHAPE ở bước 6 (sau ARG bước 5).
 *
 * Tiền điều kiện tin cậy của view_y: view_y phải là descriptor của
 *   cùng bộ đệm với x do biến đổi view/transpose/expand sinh ra (tầng
 *   lõi/planner chịu trách nhiệm). Kernel vẫn tiền kiểm mọi
 *   offset_view thuộc [0, span(x)) (bước 8.5, sau kiểm ws) và trả
 *   MLL_E_SHAPE nếu vi phạm, nên descriptor quái dị không ghi ra
 *   ngoài accumulator đã cấp; quan hệ hình học sâu hơn (view_y có
 *   thực sự mô tả cùng bộ đệm) không được kiểm.
 *   numel(view_y) < numel(x) được chấp nhận: mọi ô của x không được
 *   view chạm tới nhận +0.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: grad_x, grad_out, view_y, x theo thứ tự tham số.
 * 2. dtype của grad_out, view_y, x khác grad_x -> MLL_E_DTYPE.
 * 3. dtype ngoài tập thực -> MLL_E_UNSUPPORTED.
 * 4. grad_x.shape khác x.shape, hoặc grad_out khác shape view_y từng
 *    chiều/ndim, hoặc tràn numel int64 -> MLL_E_SHAPE.
 * 5. data NULL của tensor sẽ được truy cập: grad_x khi numel(x)>0,
 *    grad_out/view_y/x khi numel(view_y)>0 -> MLL_E_ARG.
 * 6. mll_tensor_byte_range tràn -> MLL_E_SHAPE. Như binary_bwd: khi
 *    numel(view_y)=0 nhưng numel(x)>0 (zero-fill vẫn ghi grad_x),
 *    khoảng byte của input có data vẫn được tính để phát hiện alias
 *    với output.
 * 7. grad_x giao byte với grad_out/view_y/x -> MLL_E_ALIAS.
 * 8. layout ghi của grad_x (khi numel(x)>0) + căn lề mọi tensor được
 *    truy cập -> MLL_E_LAYOUT; ws thiếu/lệch căn -> MLL_E_WORKSPACE;
 *    ws giao tensor -> MLL_E_ALIAS.
 * 8.5. Mọi offset_view của view_y thuộc [0, span(x)) -> MLL_E_SHAPE
 *    (tiền kiểm không ghi; span tràn đã bị chặn ở bước 6).
 * 9. zero accumulator theo span, duyệt mọi vị trí của view_y cộng dồn
 *    về ô gốc, ghi grad_x một lần theo stride của nó. Mọi lỗi trước
 *    bước 9 thì grad_x không đổi byte.
 *
 * Descriptor: chụp cả bốn descriptor ngay đầu thân
 * kernel, trước bước 1 (NULL giữ NULL để bước 1 trả MLL_E_ARG).
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không
 * VLA, không biến toàn cục hay static ghi được; không BLAS, không hàm
 * libm. Workspace duy nhất là accumulator được planner cấp.
 */
#ifndef MLL_G6_VIEW_BWD_H
#define MLL_G6_VIEW_BWD_H

#include "mll_common.h"

MLL_API size_t mll_view_backward_workspace(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                           const mll_tensor *view_y, const mll_tensor *x);
MLL_API mll_status mll_view_backward(const mll_tensor *grad_x, const mll_tensor *grad_out,
                                     const mll_tensor *view_y, const mll_tensor *x, void *ws,
                                     size_t ws_bytes);

#endif /* MLL_G6_VIEW_BWD_H */

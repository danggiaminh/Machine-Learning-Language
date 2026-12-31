/*
 * embedding_bwd.h: mll_embedding_backward (gradient của embedding).
 *
 * Phạm vi đợt này (khớp ranh giới của forward):
 * - weight có đúng 2 chiều [V, D]; idx có ndim bất kỳ 0..8; grad_out có
 *   shape == idx.shape + [D]; grad_weight cùng shape/dtype với weight là
 *   output ghi-mới. Không có tham số padding_idx/max_norm ở đợt này.
 * - grad_weight[v, :] = tổng theo thứ tự hàng của idx của
 *   grad_out[i, :] với mọi i thỏa idx[i] == v, cộng dồn ở kiểu tính
 *   (f64: double; f32-kind: float; ghi RNE một lần). bf16/f16 nâng chính
 *   xác lên f32. Hàng không được chỉ số nào chọn ghi +0.
 * - Chỉ dtype thực {f64, f32, bf16, f16} cho weight/grad_out/grad_weight:
 *   forward nguyên/bool cũng có nhưng tham số nguyên không chứa được
 *   gradient thực trong cùng dtype;
 *   tổ hợp ngoài tập này là MLL_E_UNSUPPORTED sau khi
 *   đã khớp dtype. idx chỉ nhận i64/i32 như forward.
 * - D-0401 như forward: mọi idx phải thỏa 0 <= idx < V; vi phạm (kể cả
 *   idx âm) -> MLL_E_INDEX. Kernel quét TOÀN BỘ idx trong một lượt riêng
 *   TRƯỚC byte ghi đầu tiên (lỗi thì output không đổi byte).
 *   Numel(idx) = 0: grad_weight ghi +0 toàn bộ, không đọc data của idx.
 *
 * Dtype: weight, grad_out, grad_weight cùng dtype thuộc tập thực; lệch:
 *   MLL_E_DTYPE. idx dtype ngoài {i64, i32}: MLL_E_DTYPE.
 *
 * Shape (MLL_E_SHAPE): weight.ndim == 2; grad_weight cùng shape với
 *   weight từng chiều; grad_out.ndim == idx.ndim + 1 và shape của nó
 *   bằng idx.shape nối D vào cuối.
 *
 * Layout (như forward):
 * - idx, grad_out, weight nhận mọi stride >= 0 (chỉ đọc), kể cả stride 0
 *   và tự chồng. grad_weight bị ghi: chiều kích thước > 1 có stride 0
 *   hoặc tự chồng -> MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của grad_weight không giao khoảng của
 *   idx, grad_out, weight hoặc ws: MLL_E_ALIAS. Các đầu vào còn lại
 *   được giao nhau (đều chỉ đọc) trừ giao với output/ws.
 *
 * Workspace: accumulator theo numel(weight) ở kiểu tính, làm
 *   tròn lên bội MLL_WS_ALIGN; 0 khi V = 0. Hàm thuần tính đúng need
 *   này khi descriptor hợp lệ ở các bước dtype/shape/layout-ghi;
 *   mô tả bị từ chối trả 0. Tràn segment: hàm thuần trả 0, kernel trả
 *   MLL_E_UNSUPPORTED ở bước 8.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: grad_weight, grad_out, idx, weight theo thứ tự
 *    tham số.
 * 2. dtype của grad_out, weight khác grad_weight -> MLL_E_DTYPE;
 *    idx.dtype ngoài {i64, i32} -> MLL_E_DTYPE.
 * 3. dtype của weight/grad_weight ngoài tập thực -> MLL_E_UNSUPPORTED.
 * 4. weight.ndim != 2, grad_weight khác shape weight, hoặc grad_out
 *    khác idx.shape + [D] -> MLL_E_SHAPE. Tràn numel int64 ở bất kỳ
 *    tensor nào có phần tử: MLL_E_SHAPE.
 * 5. data NULL của tensor sẽ được truy cập: grad_weight khi V > 0;
 *    idx khi numel(idx) > 0 (bước 9 vẫn đọc idx kể cả D = 0);
 *    grad_out khi numel(idx) > 0 và D > 0 (khi D = 0 vòng trong không
 *    chạy nên grad_out không bị đọc).
 * 6. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 7. grad_weight giao byte với grad_out/idx/weight -> MLL_E_ALIAS.
 * 8. layout ghi của grad_weight (khi V > 0) + căn lề mọi tensor được
 *    truy cập -> MLL_E_LAYOUT; ws thiếu/lệch căn -> MLL_E_WORKSPACE
 *    (thắng ALIAS-ws khi cả hai cùng đúng); ws giao tensor ->
 *    MLL_E_ALIAS.
 * 9. Quét toàn bộ idx: idx < 0 hoặc idx >= V -> MLL_E_INDEX (khi đó
 *    chưa ghi gì vào grad_weight). Bước 8 (workspace) thắng bước 9:
 *    idx xấu kèm ws thiếu trả MLL_E_WORKSPACE như các kernel backward khác.
 * 10. Zero accumulator theo numel(weight); duyệt vị trí của idx theo
 *     thứ tự hàng cộng dồn từng hàng D vào hàng idx tương ứng; ghi
 *     grad_weight một lần theo stride của nó. Mọi lỗi trước bước 10
 *     thì grad_weight không đổi byte.
 *
 * Descriptor: chụp cả bốn descriptor ngay đầu thân
 * kernel, trước bước 1 (NULL giữ NULL để bước 1 trả MLL_E_ARG).
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không
 * VLA, không biến toàn cục hay static ghi được; không BLAS, không hàm
 * libm. Workspace duy nhất là accumulator được planner cấp.
 */
#ifndef MLL_G6_EMBEDDING_BWD_H
#define MLL_G6_EMBEDDING_BWD_H

#include "mll_common.h"

MLL_API size_t mll_embedding_backward_workspace(const mll_tensor *grad_weight,
                                                const mll_tensor *grad_out,
                                                const mll_tensor *idx,
                                                const mll_tensor *weight);
MLL_API mll_status mll_embedding_backward(const mll_tensor *grad_weight,
                                          const mll_tensor *grad_out, const mll_tensor *idx,
                                          const mll_tensor *weight, void *ws, size_t ws_bytes);

#endif /* MLL_G6_EMBEDDING_BWD_H */

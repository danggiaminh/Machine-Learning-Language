/*
 * cross_entropy.h: mll_cross_entropy (loss trung bình).
 *
 * Phạm vi đợt này (khớp ranh giới đã có của nền, chưa có schema riêng trong typeck):
 * - logits có ndim >= 1; C = logits.shape[ndim-1] là số lớp. target có shape đúng
 *   logits.shape[:-1] (không broadcast, không thêm chiều). out là scalar 0 chiều.
 * - Chưa có tham số reduction, trọng số theo lớp, label smoothing hay ignore_index:
 *   các khả năng đó không được tự thêm vào chữ ký DPS của đợt này. Muốn các chế độ
 *   đó phải có quyết định schema/typeck riêng trước.
 * - target chỉ nhận i64: mll không có dtype uint8
 *   trong ABI hiện tại; i32 là lõi của chế độ chỉ số ở embedding nhưng chưa được
 *   tự mở cho op này khi chưa có typeck/schema quyết định.
 *
 * Công thức cho mỗi hàng r có C logit x_0..x_{C-1} và nhãn y_r:
 *   loss_r = log(sum_j exp(x_j)) - x_{y_r}, tính ổn định bằng m = max_j x_j:
 *   loss_r = (m - x_{y_r}) + log(sum_j exp(x_j - m)).
 * Kết quả cuối là trung bình cộng của loss_r theo thứ tự hàng của logits/target:
 * tổng bắt đầu từ +0 ở kiểu tính, cộng tuần tự, rồi chia một lần cho số hàng.
 * Kiểu tính: f64 cho f64. Với f32, bf16, f16 (bf16/f16 nâng lên f32 chính xác):
 * x_j - m và exp ở f32; hai tổng (theo lớp, theo hàng), log, loss_r và phép chia ở
 * f64, để tổng không trôi theo số lớp hay số hàng. Kết quả làm tròn về f32 một lần,
 * bf16/f16 rồi làm tròn tiếp về dtype của out. Tham chiếu của bf16/f16
 * là đường f32 của chính công thức này.
 *
 * Hàng đặc biệt (theo đúng phép số học trên, không chặn):
 * - Hàng có NaN: m = NaN theo khuôn max của softmax/reduce, mọi exp/log sau là NaN,
 *   loss_r = NaN; trung bình cuối là NaN.
 * - Hàng toàn -inf: m = -inf; x_j-m = NaN; loss_r = NaN.
 * - Hàng có +inf: m = +inf; số hạng +inf cho NaN, số hạng hữu hạn cho exp(-inf)=0,
 *   tổng/NaN làm loss_r = NaN.
 * - C = 1, logit hữu hạn: loss_r = (x_0 - x_0) + log(exp(0)) = 0.
 * - Số hàng N = 0 (một chiều của target bằng 0, ngầm cả C có thể dương): kết quả là
 *   NaN cho reduction mean trên 0 vị trí; kernel ghi NaN ở kiểu tính rồi làm tròn
 *   khi ghi (bf16/f16). Out vẫn là scalar có một phần tử nên đây không phải lỗi.
 * - C = 0 với N > 0: không có lớp để nhãn hợp lệ nào tồn tại. Vì mọi nhãn đều
 *   ngoài [0, 0), kernel trả MLL_E_INDEX ngay sau bước shape mà không đòi data của
 *   logits (vốn rỗng) hay target; đây là ngoại lệ tường minh của bước 5 cho C = 0.
 *
 * Dtype: logits và out cùng dtype và thuộc {f64, f32, bf16, f16}; khác nhau:
 *   MLL_E_DTYPE. logits nguyên/bool: MLL_E_UNSUPPORTED sau khi đã khớp dtype với out.
 *   target khác i64: MLL_E_DTYPE.
 *
 * Shape: logits.ndim >= 1; target.shape == logits.shape[:-1]; out.ndim == 0.
 *   Sai: MLL_E_SHAPE. Không broadcast.
 *
 * Index (D-0401): quét TOÀN BỘ target trước byte ghi đầu tiên; mọi nhãn phải có
 *   0 <= y < C, nếu không MLL_E_INDEX và out không đổi byte. Hàng rỗng N=0 không có
 *   nhãn để quét nên đi thẳng tới ghi NaN như trên.
 *
 * Layout: logits và target nhận mọi stride >= 0, kể cả 0 và tự chồng (chỉ
 *   đọc). out chỉ có một phần tử nên không có kiểm stride; data phải căn theo kích
 *   thước phần tử, sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của out giao logits hoặc target: MLL_E_ALIAS. Logits
 *   và target được giao nhau vì đều chỉ đọc.
 *
 * Workspace: mll_cross_entropy_workspace luôn trả 0, không đọc trường nào;
 *   mll_cross_entropy bỏ qua ws và ws_bytes.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: out, logits, target theo thứ tự tham số -> status lỗi.
 * 2. out.dtype != logits.dtype -> MLL_E_DTYPE; target.dtype != i64 -> MLL_E_DTYPE.
 * 3. dtype của logits/out không thuộc {f64, f32, bf16, f16} -> MLL_E_UNSUPPORTED.
 * 4. shape: logits.ndim < 1, out.ndim != 0, hoặc target.shape != logits.shape[:-1]
 *    -> MLL_E_SHAPE.
 * 4b. C = 0 và N > 0 -> MLL_E_INDEX (không nhãn nào thỏa 0 <= y < 0; xem trên).
 * 5. data NULL: out luôn; logits/target khi số hàng N > 0 -> MLL_E_ARG.
 *    (N=0: chỉ out cần data; logits/target có thể NULL. Ngoại lệ C=0: đã trả
 *    MLL_E_INDEX ở bước 4b ngay sau shape, trước khi đòi data của target.)
 * 6. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 7. out giao byte với logits hoặc target -> MLL_E_ALIAS.
 * 8. căn lề data của out, logits, target (khi N > 0) -> MLL_E_LAYOUT.
 * 9. quét toàn bộ target: nhãn ngoài [0, C) -> MLL_E_INDEX, chưa ghi gì.
 * 10. lập kế hoạch duyệt hàng và kiểm phòng thủ -> MLL_E_INVARIANT, trước khi ghi.
 * 11. ghi đúng một phần tử scalar.
 * Mọi lỗi trả trước bước 11 thì out không đổi byte.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không
 * biến toàn cục hay static ghi được; không BLAS. Chỉ gọi libm (expf và log cho f32-kind,
 * exp/log cho f64), link bằng -lm.
 */
#ifndef MLL_G5_CROSS_ENTROPY_H
#define MLL_G5_CROSS_ENTROPY_H

#include "mll_common.h"

MLL_API size_t mll_cross_entropy_workspace(const mll_tensor *out, const mll_tensor *logits,
                                           const mll_tensor *target);
MLL_API mll_status mll_cross_entropy(const mll_tensor *out, const mll_tensor *logits,
                                     const mll_tensor *target, void *ws, size_t ws_bytes);


/* Đường nhanh (mll_cross_entropy_avx2, fast/avx2/cross_entropy.c): cùng thứ
 * tự kiểm (gồm quét toàn bộ nhãn trước khi ghi) và mã lỗi; chỉ hàng f32
 * unit-stride hữu hạn dùng exp8/max vec8, còn lại giữ scalar nguyên văn. */
MLL_API size_t mll_cross_entropy_avx2_workspace(const mll_tensor *out, const mll_tensor *logits,
                                                const mll_tensor *target);
MLL_API mll_status mll_cross_entropy_avx2(const mll_tensor *out, const mll_tensor *logits,
                                          const mll_tensor *target, void *ws, size_t ws_bytes);

#endif /* MLL_G5_CROSS_ENTROPY_H */

/*
 * adamw.h: mll_adamw_step (một bước AdamW tại chỗ).
 *
 * Phạm vi đợt này:
 * - Một tensor param tại một thời điểm (không phải danh sách tensor như schema
 *   aten). grad, exp_avg (m) và exp_avg_sq (v) cùng shape với param. step là
 *   tham số vô hướng nguyên int64_t của DPS: số bước đã thực hiện trước lần
 *   gọi này, phải >= 0. Bước hiệu dụng t = step + 1 (tăng bộ đếm trước
 *   khi tính bias correction). Không có tensor step, không có overload tensor_lr.
 * - param, m, v là các tham số inout: có descriptor riêng, kernel đọc
 *   rồi ghi tại chỗ từng phần tử. grad chỉ đọc. Không có output riêng.
 * - amsgrad (max_exp_avg_sq), maximize, grad_scale và found_inf không có trong
 *   chữ ký đợt này. Muốn chúng phải có quyết định schema riêng trước.
 * - dtype hoạt động: f64, f32, bf16, f16 cho cả bốn tensor (phải bằng nhau).
 *   i64, i32, i8, bool: MLL_E_UNSUPPORTED sau khi đã khớp dtype.
 *
 * Công thức cho mỗi phần tử, với t = step + 1 (đã kiểm t >= 1 ở bước kiểm):
 *   m'  = beta1*m + (1-beta1)*g
 *   v'  = beta2*v + (1-beta2)*g*g
 *   mhat = m' / (1 - beta1^t);  vhat = v' / (1 - beta2^t)
 *   p'  = p - lr*wd*p - lr * mhat / (sqrt(vhat) + eps)
 * Thứ tự phép tính là thứ tự viết trên, mỗi phép một câu lệnh riêng, không FMA
 * (-ffp-contract=off). sqrt đúng một lần cho mỗi phần tử (sqrt/sqrtf đúng làm
 * tròn nên tất định theo bit). Ghi m', v' trước khi tính p' của cùng phần tử
 * là an toàn vì p' chỉ cần m', v' đã tính và p gốc; khi ghi một phần tử xong
 * mới sang phần tử sau nên không có đọc lại phần tử đã ghi của tensor khác.
 * - f64: tính hoàn toàn ở double, tham số double dùng nguyên.
 * - f32: tính ở float, tham số đổi sang float đúng một lần trước vòng lặp.
 * - bf16, f16: đọc lên f32 chính xác, tính ở float, ghi RNE đúng một lần
 *   về dtype lưu cho cả param, m, v.
 * - Hệ số của kiểu tính float (một lần trước vòng lặp): beta1, beta2 trong
 *   công thức là b = (float)beta (moment nhân với beta đã ép kiểu).
 *   f32: (1-beta) và (1-beta^t) tính ở double từ beta double, bằng pow của
 *   libm, rồi ép float một lần (1-beta và bias correction tính ở
 *   double). bf16/f16: (1-beta) = 1.0f-b và (1-beta^t) = 1.0f-powf(b,t)
 *   khi b < 1.0f; khi beta > 1 - 2^-25 thì b = 1.0f và cách tính float cho 0/0, nên dùng
 *   hệ số double như f32. Với 0 <= beta < 1 và t >= 1 cả hai hệ số dương;
 *   kiểm phòng thủ (bước 11) trả MLL_E_INVARIANT nếu libm cho mẫu số <= 0.
 * - pow(beta, t): dùng pow/powf của libm một lần trước vòng lặp (không lặp
 *   phép nhân theo t).
 *
 * Tham số vô hướng (MLL_E_ARG, kiểm trước khi đổi kiểu tính, như norm):
 * - step < 0 -> MLL_E_ARG. step = INT64_MAX -> MLL_E_ARG (t = step+1 không
 *   biểu diễn được; không tự tràn).
 * - lr: NaN, âm, +inf -> MLL_E_ARG. lr = 0 hợp lệ (moment vẫn cập nhật).
 * - beta1, beta2: NaN, âm, >= 1, +inf -> MLL_E_ARG. (Miền hợp lệ:
 *   0 <= beta < 1.)
 * - eps: NaN, âm, +inf -> MLL_E_ARG. Với kiểu tính float thêm eps > FLT_MAX
 *   -> MLL_E_ARG (để (float)eps không thành inf, như norm). eps = 0 hợp lệ.
 * - weight_decay: NaN, âm, +inf -> MLL_E_ARG. Với kiểu tính float thêm
 *   weight_decay > FLT_MAX -> MLL_E_ARG (cùng lý do như eps). wd = 0 hợp lệ.
 * - lr có trị tuyệt đối hữu hạn vượt FLT_MAX với kiểu tính float: đổi sang
 *   float thành +inf theo quy tắc chung (không chặn riêng cho lr);
 *   beta và eps và wd bị chặn chặt hơn ở trên vì chúng có miền ngữ nghĩa.
 * Khác biệt có chủ đích với các cài đặt fused cấp thấp: chúng có thể
 * chấp nhận cả tham số ngoài miền trên khi gọi trực tiếp (bypass optimizer);
 * mll kernel áp miền của optimizer vì đó là mặt ngữ nghĩa người dùng.
 *
 * NaN/inf trong dữ liệu: lan truyền theo IEEE, không báo lỗi
 * (kể cả khi lr = 0: moment vẫn cập nhật thành NaN nếu g là NaN). Mẫu bit
 * của NaN không được cam kết.
 *
 * Shape: param, grad, m, v có ndim và shape bằng nhau từng chiều (không
 * broadcast). Sai: MLL_E_SHAPE. numel = 0: MLL_OK không đọc, không ghi; các
 * tham số vô hướng vẫn được kiểm trước (bước 4 đứng trước numel=0 của bước 7).
 *
 * Layout: cả bốn tensor nhận mọi stride >= 0, kể cả 0 và tự chồng
 * của grad (chỉ đọc). param, m, v bị ghi: chiều kích thước > 1 có stride 0
 * hoặc tự chồng là MLL_E_LAYOUT (ghi nhiều lần vào cùng một phần tử sẽ phụ
 * thuộc thứ tự duyệt). data căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của mỗi tensor ghi (param, m, v) không được giao
 * khoảng của grad hoặc của một tensor ghi khác: MLL_E_ALIAS. Ngoại lệ inout
 * chỉ cho phép một tensor tự giao chính nó (param với chính param), không mở
 * cho m/v/grad dùng chung byte với param. Tự chồng của grad (chỉ đọc) được
 * phép.
 *
 * Workspace: mll_adamw_step_workspace luôn trả 0, không đọc trường
 * nào; mll_adamw_step bỏ qua ws và ws_bytes.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: param, grad, exp_avg, exp_avg_sq theo thứ tự tham số.
 * 2. dtype của grad, exp_avg, exp_avg_sq khác param -> MLL_E_DTYPE.
 * 3. dtype không thuộc {f64, f32, bf16, f16} -> MLL_E_UNSUPPORTED.
 * 4. tham số vô hướng ngoài miền (mục trên) -> MLL_E_ARG.
 * 5. shape của grad, exp_avg, exp_avg_sq khác param -> MLL_E_SHAPE.
 * 6. numel(param) = 0 -> MLL_OK, không đọc data.
 * 7. data NULL của cả bốn tensor -> MLL_E_ARG.
 * 8. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 9. alias giữa các khoảng byte (trừ tự giao của từng inout) -> MLL_E_ALIAS.
 * 10. layout ghi của param, exp_avg, exp_avg_sq và căn lề mọi data -> MLL_E_LAYOUT.
 * 11. lập kế hoạch duyệt theo thứ tự hàng; kiểm phòng thủ -> MLL_E_INVARIANT.
 * 12. ghi.
 * Mọi lỗi trả trước bước 12 thì cả bốn tensor không đổi byte.
 *
 * Rủi ro đã xét (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Ghi một phần rồi mới lỗi: mọi kiểm ở bước 1-11 đều trước ghi; vòng ghi
 *   không còn đường trả lỗi.
 * - pow(beta,t) với t lớn: beta^t dưới tràn về 0 là đúng IEEE của pow; ở
 *   beta = 0 và t >= 1 cho 0, mẫu số bias correction là 1. Không tự lặp nhân.
 * - beta sát 1 (beta > 1 - 2^-25): (float)beta = 1.0f, tính hệ số ở float
 *   cho 1-beta = 0 và mẫu số 0, ra NaN im lặng (lỗi cũ). Phòng: hệ số tính ở
 *   double (mục Hệ số); 1-beta >= 2^-53 nên ép float vẫn dương. Không phục
 *   hồi được (libm cho mẫu số <= 0): MLL_E_INVARIANT trước khi ghi. Chi phí:
 *   hai pow double mỗi lời gọi. Test: beta2 = 0.999999999, f32 và bf16, hai
 *   lane, kết quả hữu hạn.
 * - sqrt của vhat âm (chỉ đạt khi dữ liệu đầu vào tự tạo ra v âm qua m/v ban
 *   đầu do bên gọi cấp): sqrt(âm) = NaN theo IEEE, lan vào param; không chặn.
 * - Bộ đệm thật nhỏ hơn [lo,hi): bên gọi chịu trách nhiệm.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA,
 * không biến toàn cục hay static ghi được; không BLAS. Chỉ gọi libm (sqrt,
 * sqrtf, pow, powf), link bằng -lm.
 */
#ifndef MLL_G5_ADAMW_H
#define MLL_G5_ADAMW_H

#include "mll_common.h"

MLL_API size_t mll_adamw_step_workspace(const mll_tensor *param, const mll_tensor *grad,
                                        const mll_tensor *exp_avg, const mll_tensor *exp_avg_sq,
                                        int64_t step, double lr, double beta1, double beta2,
                                        double weight_decay, double eps);
MLL_API mll_status mll_adamw_step(const mll_tensor *param, const mll_tensor *grad,
                                  const mll_tensor *exp_avg, const mll_tensor *exp_avg_sq,
                                  int64_t step, double lr, double beta1, double beta2,
                                  double weight_decay, double eps, void *ws, size_t ws_bytes);


/* Đường nhanh (mll_adamw_step_avx2, fast/avx2/adamw.c): cùng thứ tự kiểm và
 * mã lỗi; hàng phẳng mà cả bốn tensor đều unit-stride được cập nhật bằng
 * vec8 mul/add/div/sqrt tách riêng (không FMA). Bố cục khác giữ scalar. */
MLL_API size_t mll_adamw_step_avx2_workspace(const mll_tensor *param, const mll_tensor *grad,
                                            const mll_tensor *exp_avg, const mll_tensor *exp_avg_sq,
                                            int64_t step, double lr, double beta1, double beta2,
                                            double weight_decay, double eps);
MLL_API mll_status mll_adamw_step_avx2(const mll_tensor *param, const mll_tensor *grad,
                                      const mll_tensor *exp_avg, const mll_tensor *exp_avg_sq,
                                      int64_t step, double lr, double beta1, double beta2,
                                      double weight_decay, double eps, void *ws, size_t ws_bytes);

#endif /* MLL_G5_ADAMW_H */

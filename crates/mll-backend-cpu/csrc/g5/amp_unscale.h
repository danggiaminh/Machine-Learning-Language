/*
 * amp_unscale.h: mll_amp_unscale_check (bỏ thang grad của mixed precision và bật
 * cờ found_inf, tại chỗ).
 *
 * Phạm vi:
 * - grad là tham số inout: kernel đọc từng phần tử rồi ghi tại chỗ giá trị đã
 *   nhân. found_inf là inout f32 0-D: kernel không đọc giá trị cũ, chỉ ghi 1.0f khi
 *   gặp inf/NaN và không bao giờ ghi 0, nên một cờ dùng chung cho nhiều grad được
 *   bên gọi truyền lần lượt qua từng lời gọi (không gọi song song trên cùng cờ).
 * - dtype của grad: f64, f32, bf16, f16. i64, i32, i8, bool: MLL_E_UNSUPPORTED.
 *   found_inf luôn là f32, không phụ thuộc dtype của grad.
 *
 * Công thức, với inv = (float)inv_scale (đổi một lần trước vòng lặp):
 * - Kiểm hữu hạn trên giá trị TRƯỚC khi nhân (bf16, f16: trên giá trị đã nâng f32,
 *   tương đương giá trị lưu). Gặp inf hoặc NaN thì sau vòng lặp ghi found_inf = 1.0f.
 *   Mọi phần tử vẫn được nhân, kể cả sau phần tử inf/NaN đầu tiên.
 * - f32: x * inv ở float.
 * - bf16, f16: nâng f32 chính xác, x * inv ở float, ghi RNE đúng một lần.
 * - f64: x * (double)inv ở double (inv đã làm tròn về float).
 * - Tích tràn thành inf không bật cờ (kiểm đứng trước phép nhân). Tích
 *   dưới tràn thành subnormal hoặc ±0 theo IEEE.
 * - NaN lan theo IEEE; mẫu bit của NaN không được cam kết.
 * - Khi inv bằng 1.0f không có nhánh riêng: x * 1.0f trùng bit với x trên mọi giá trị
 *   không phải NaN (kể cả -0.0 và subnormal), nên kernel luôn nhân.
 *
 * Tham số vô hướng (MLL_E_ARG, kiểm trên double trước khi đổi kiểu):
 * - inv_scale NaN -> MLL_E_ARG (lọc bằng so sánh lặng trước mọi so sánh thứ tự).
 * - inv_scale ±inf, hoặc |inv_scale| > FLT_MAX -> MLL_E_ARG, với MỌI dtype của grad:
 *   đổi sang float ngoài miền là hành vi không xác định (C11), và
 *   đường f64 cũng đổi qua float. Tập này chứa mọi giá trị mà (float)inv_scale không
 *   hữu hạn. Áp cả cho grad f64, vì không
 *   chặn thì inv thành inf và mọi grad thành inf hoặc NaN mà cờ không bật.
 * - inv_scale bằng 0, âm, -0.0, hay nhỏ tới mức (float)inv_scale thành subnormal
 *   hoặc ±0: hợp lệ (không chặn giá trị quá nhỏ).
 *
 * Shape: found_inf.ndim == 0, sai: MLL_E_SHAPE. grad nhận mọi ndim 0..MLL_MAX_DIMS.
 *   numel(grad) = 0: MLL_OK, không đọc data, không ghi byte nào (found_inf giữ nguyên).
 *
 * Layout: grad bị ghi: chiều có kích thước > 1 mà stride 0, hoặc tự chồng:
 *   MLL_E_LAYOUT (ghi nhiều lần vào một phần tử sẽ nhân nhiều lần). data của grad và
 *   found_inf căn theo kích thước phần tử; sai: MLL_E_LAYOUT. Byte trong khe của grad
 *   có stride không liền không bị đọc hay ghi.
 *
 * Alias: khoảng byte [lo, hi) của grad giao khoảng của found_inf: MLL_E_ALIAS.
 *   Dùng khoảng bao nên found_inf nằm trong khe của grad có stride vẫn là alias. Hai
 *   khoảng nửa mở kề nhau không giao.
 *
 * Workspace: mll_amp_unscale_check_workspace luôn trả 0, không đọc trường
 *   nào; mll_amp_unscale_check bỏ qua ws và ws_bytes.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp, theo khuôn adamw.h):
 * 1. mll_tensor_check: grad, found_inf theo thứ tự tham số (NULL -> MLL_E_ARG).
 * 2. found_inf.dtype khác f32 -> MLL_E_DTYPE.
 * 3. grad.dtype không thuộc {f64, f32, bf16, f16} -> MLL_E_UNSUPPORTED.
 * 4. inv_scale ngoài miền (mục trên) -> MLL_E_ARG.
 * 5. found_inf.ndim khác 0 -> MLL_E_SHAPE.
 * 6. numel(grad) = 0 -> MLL_OK, không đọc data, không ghi.
 * 7. data NULL của grad hoặc found_inf -> MLL_E_ARG.
 * 8. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 9. khoảng byte của grad giao của found_inf -> MLL_E_ALIAS.
 * 10. layout ghi của grad, căn lề data của grad và found_inf -> MLL_E_LAYOUT.
 * 11. chụp descriptor của grad và con trỏ data của found_inf vào biến cục bộ.
 * 12. ghi: nhân từng phần tử của grad; sau vòng lặp ghi found_inf khi đã gặp inf/NaN.
 * Mọi lỗi trả trước bước 12 thì grad và found_inf không đổi byte.
 *
 * Rủi ro đã xét (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Ghi một phần rồi mới lỗi: bước 1-10 đều đứng trước byte ghi đầu tiên, vòng ghi
 *   không có đường trả lỗi nên không có trạng thái nửa chừng cần phục hồi; chi phí
 *   O(ndim); test: chụp byte grad và found_inf ở mọi ca lỗi.
 * - Tràn số học của chỉ số: khoảng byte do mll_tensor_byte_range kiểm tràn từng phép
 *   (MLL_E_SHAPE, không ghi); offset trong vòng lặp không vượt khoảng đó nên không tràn;
 *   chi phí O(ndim); test: numel 0..1000, 0-D tới 3-D, stride không liền.
 * - Chồng byte: grad giao found_inf -> MLL_E_ALIAS (bước 9); grad tự chồng hay stride 0
 *   ở chiều > 1 -> MLL_E_LAYOUT (bước 10); không ghi gì; chi phí O(ndim^2) với ndim <= 8;
 *   test: alias phần tử, alias trong khe, kề nhau, expand, as_strided tự chồng.
 * - Ghi tràn ra ngoài grad: vòng lặp chỉ chạm phần tử logic của grad, nằm trong [lo, hi)
 *   đã kiểm; khe không bị chạm; test: so byte của cả base ở các view có khe.
 * - Descriptor của bên gọi nằm trong vùng data bị ghi: bước 11 chụp trước khi ghi.
 * - Số học suy giảm âm thầm: inv_scale ngoài miền float bị chặn ở bước 4 thay vì thành
 *   inf; làm tròn inv_scale về float và tích tràn không bật cờ là ngữ nghĩa đã chọn,
 *   ghi ở trên; test: S lũy thừa của 2 và không phải, tích tràn, subnormal.
 * - Bộ đệm thật nhỏ hơn [lo, hi): bên gọi chịu trách nhiệm.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không
 * biến toàn cục hay static ghi được; không BLAS; không gọi libm (kiểm hữu hạn bằng mẫu
 * bit).
 */
#ifndef MLL_G5_AMP_UNSCALE_H
#define MLL_G5_AMP_UNSCALE_H

#include "mll_common.h"

MLL_API size_t mll_amp_unscale_check_workspace(const mll_tensor *grad,
                                               const mll_tensor *found_inf, double inv_scale);
MLL_API mll_status mll_amp_unscale_check(const mll_tensor *grad, const mll_tensor *found_inf,
                                         double inv_scale, void *ws, size_t ws_bytes);


/* Đường nhanh (mll_amp_unscale_check_avx2, fast/avx2/amp_unscale.c): cùng thứ tự kiểm
 * và mã lỗi; grad liền theo thứ tự hàng (bỏ qua chiều kích thước 1) được duyệt phẳng
 * theo khối 8 phần tử (f32, bf16, f16) hoặc 4 phần tử (f64), kiểm hữu hạn bằng mẫu bit
 * và nhân tách riêng; bố cục khác giữ vòng scalar của ref. Trùng bit với ref. */
MLL_API size_t mll_amp_unscale_check_avx2_workspace(const mll_tensor *grad,
                                                    const mll_tensor *found_inf,
                                                    double inv_scale);
MLL_API mll_status mll_amp_unscale_check_avx2(const mll_tensor *grad,
                                              const mll_tensor *found_inf, double inv_scale,
                                              void *ws, size_t ws_bytes);

#endif /* MLL_G5_AMP_UNSCALE_H */

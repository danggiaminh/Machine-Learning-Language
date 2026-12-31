/*
 * sample.h: mll_sample (chọn một chỉ số theo logits, có nhiệt độ và top-k).
 *
 * Phạm vi đợt này:
 * - logits[..., C] có ndim >= 1, chiều cuối là số ứng viên. out là tensor i64
 *   có shape logits.shape[:-1] (mỗi hàng một chỉ số đã chọn).
 * - temperature > 0 (double của DPS): xác suất của ứng viên j là
 *   softmax(logits / temperature) trong hàng.
 * - top_k (int64_t của DPS): 0 hoặc 1 nghĩa là không lọc. top_k >= 2 chỉ giữ
 *   top_k ứng viên lớn nhất theo logits (thứ hạng của select.h: NaN thắng,
 *   hòa theo chỉ số nhỏ nhất); còn lại xác suất 0. top_k > C bị kẹp về C
 *   (không phải lỗi) để tham số cấu hình của chương trình không phải biết C.
 *   top_k < 0 là MLL_E_ARG.
 * - seed (uint64_t của DPS): trạng thái khởi tạo của bộ sinh SplitMix64 cho
 *   toàn bộ lời gọi. Kernel không giữ trạng thái toàn cục giữa các lời gọi:
 *   cùng seed và cùng đầu vào cho cùng kết quả, và mỗi hàng lấy đúng một giá
 *   trị 64-bit theo thứ tự hàng của logits. Muốn luồng bền vững qua nhiều lần
 *   gọi, bên gọi tự tăng seed hoặc giữ bộ đếm riêng rồi truyền seed đã cập
 *   nhật; kernel này không tự lưu.
 * - Không có tham số replacement/num_samples: mỗi hàng luôn mẫu đúng một lần
 *   với quay vòng (đúng nhu cầu next_token của decode).
 * - typeck đã có check_sample (đăng ký infer_expr cạnh argmax);
 *   nối schema đầy đủ chưa có.
 *
 * Bộ sinh và phép chọn (tất định, không phụ thuộc nền tảng):
 * - SplitMix64: state = seed; mỗi hàng: state += 0x9E3779B97F4A7C15 (uint64_t
 *   quấn vòng); z = state; z = (z ^ (z>>30)) * 0xBF58476D1CE4E5B9;
 *   z = (z ^ (z>>27)) * 0x94D049BB133111EB; kết quả z ^ (z>>31). Cùng hằng số
 *   với helper kiểm thử của paged.rs trong core.
 * - u = kết quả >> 11 (53 bit) đổi thành double trong [0,1): u = (z>>11) * 2^-53.
 *   Chọn ứng viên đầu tiên theo thứ tự chỉ số tăng dần (trong tập top-k) sao
 *   cho tổng xác suất tích lũy tới ứng viên đó > u * tổng_xác_suất_hàng.
 *   Phép tích lũy ở kiểu tính, theo thứ tự chỉ số tăng dần, không đổi thứ tự.
 *   Vì u < 1 và tổng cuối của vế trái đúng bằng tổng xác suất, luôn có ứng
 *   viên được chọn khi hàng có ít nhất một ứng viên được phép với xác suất
 *   dương và tổng xác suất hữu hạn dương (xem Hàng lỗi).
 * - Nhiệt độ áp dụng trước softmax: logit đã chia cho temperature ở kiểu tính
 *   (f64: double; f32/bf16/f16: float, temperature đổi một lần trước vòng).
 *   Softmax ổn định bằng trừ max (khuôn softmax.h) rồi exp, tổng tuần tự.
 *   bf16/f16 đọc lên f32 chính xác; chỉ số kết quả là i64 nên không có
 *   ghi RNE nào ngoài chính các logit đã đọc.
 *
 * Nhiệt độ rất nhỏ (đường logit thô), theo từng hàng, khi:
 * - temperature đổi sang float không còn là số chuẩn (0 hay dưới chuẩn; chỉ
 *   f32/bf16/f16), hoặc
 * - đường ở trên không mẫu được hàng đó: logit / temperature tràn thành ±inf
 *   làm softmax ra NaN.
 * Đường này xếp hạng top-k trên chính logit (cùng thứ tự), trọng số của ứng
 * viên giữ là exp((logit - max) / temperature) ở double với max là logit giữ lớn
 * nhất (bằng max thì chia đều, thấp hơn max nhiều lần temperature thì về 0),
 * cùng u và phép chọn như trên. Hàng có NaN hay +inf trong tập giữ, hoặc không
 * có logit giữ hữu hạn, vẫn là MLL_E_INDEX.
 *
 * Cài đặt top-k (keep = top_k sau khi kẹp như trên; chỉ lọc khi keep < C):
 * - Khóa thứ tự: giá trị đã chia temperature ở kiểu tính (đúng phép chia của
 *   softmax ở trên) đổi sang số nguyên không dấu đơn điệu, 32 bit cho
 *   f32/bf16/f16 và 64 bit cho f64: mọi NaN cùng một khóa lớn nhất; +0 và -0
 *   cùng khóa (chuẩn hóa về +0); còn lại theo thứ tự số thực (âm: đảo mọi bit;
 *   không âm: bật bit dấu). Thứ tự (khóa giảm dần, chỉ số tăng dần) trùng thứ
 *   hạng của select.h ở mục top_k.
 * - Radix-select từ byte cao xuống, 4 lượt cho khóa 32 bit, 8 lượt cho 64 bit:
 *   mỗi lượt một histogram 256 ô int64_t trên stack, chỉ đếm phần tử có tiền
 *   tố đã chọn. Ra (K, m): K là khóa của phần tử thứ keep theo thứ tự trên, m
 *   là số phần tử khóa K được giữ (số phần tử khóa > K là keep - m).
 * - Tập giữ: khóa > K, hoặc khóa == K và là một trong m phần tử khóa K đầu
 *   tiên theo chỉ số tăng dần (hòa theo chỉ số nhỏ hơn). Mỗi lượt duyệt hàng
 *   theo chỉ số tăng dần giữ một bộ đếm số phần tử khóa K đã giữ. Tập này có
 *   đúng keep phần tử và trùng tập của thứ hạng trên.
 * - keep >= C: không tính khóa, giữ mọi ứng viên.
 * - (K, m) tính một lần mỗi hàng ở bước 11 và một lần ở bước 12. Khi chỉ có
 *   một hàng (numel(out) = 1), bước 12 dùng lại (K, m), max và tổng của bước
 *   11, không tính lại. Max, exp/expf, thứ tự cộng, so acc > ngưỡng và ứng
 *   viên giữ cuối cùng làm mặc định giữ nguyên như mục trên.
 * - Chi phí mỗi hàng O(C) với mọi top_k. Bước 11: khi lọc 4 hoặc 8 lượt đếm,
 *   rồi lượt max và lượt tổng. Bước 12: một hàng thì chỉ lượt chọn (dừng sớm);
 *   nhiều hàng thì làm lại bước 11 cho hàng đó rồi lượt chọn. Stack thêm
 *   2 KiB cho histogram; không dùng workspace. Hàng đi đường logit thô tính
 *   biên, max, tổng và chọn ở cả bước 11 lẫn bước 12.
 *
 * Hàng lỗi (MLL_E_INDEX, dữ liệu lúc chạy thuộc lớp D):
 * - C = 0 với ít nhất một hàng: không có ứng viên nào -> MLL_E_INDEX.
 * - Mọi ứng viên được phép có xác suất 0 (ví dụ mọi logit được giữ đều là
 *   -inf, hoặc nhiệt độ làm mọi exp về 0 trừ max đã bảo đảm có một exp bằng 1
 *   nên thực tế chỉ đạt khi mọi logit trong tập top-k đều -inf) -> MLL_E_INDEX.
 * - Hàng chứa NaN trong tập được giữ: NaN thắng theo thứ hạng top-k và lan
 *   truyền qua softmax (max dừng ở NaN như softmax) làm tổng xác suất là NaN;
 *   kernel trả MLL_E_INDEX cho hàng đó. Phép kiểm chỉ theo hàng, không từ chối
 *   toàn bộ xác suất vì NaN ở bất kỳ đâu: softmax ở đây chỉ nhìn tập top-k,
 *   NaN ngoài tập top-k không ảnh hưởng.
 * - Hàng toàn -inf trong tập được giữ: max = -inf, mọi exp là NaN, tổng NaN
 *   -> MLL_E_INDEX (cùng nhánh với NaN ở trên).
 * Mọi kiểm hàng lỗi đều thực hiện trong lượt tiền kiểm (probs) trước byte ghi
 * đầu tiên của out: kernel không lưu xác suất hay biên top-k vào bộ nhớ phụ mà
 * quét lại hàng trong lượt ghi (trừ khi chỉ có một hàng, xem Cài đặt top-k),
 * sau khi lượt tiền kiểm đã chứng minh mọi hàng đều mẫu được. Lượt tiền kiểm
 * không ghi gì.
 *
 * Dtype: logits thuộc {f64, f32, bf16, f16}; nguyên/bool: MLL_E_UNSUPPORTED
 *   sau khi đã khớp out i64. out khác i64: MLL_E_DTYPE.
 *
 * Shape: logits.ndim >= 1; out.ndim == logits.ndim - 1 và out.shape bằng
 *   logits.shape[:-1] (không broadcast). Sai: MLL_E_SHAPE.
 *
 * Tham số vô hướng (MLL_E_ARG, kiểm trước shape của bước 5 như norm):
 * - temperature: NaN, <= 0 (kể cả +0 và -0), hoặc +inf -> MLL_E_ARG. Với kiểu
 *   tính float thêm temperature hữu hạn > FLT_MAX không bị chặn riêng: đổi
 *   sang float thành +inf sẽ bị (float)temperature kiểm lại ở bước đổi kiểu
 *   thành MLL_E_ARG theo quy tắc đổi một lần. (Khác eps của norm:
 *   ở đây miền đã cấm +inf ở cả double.)
 * - top_k < 0 -> MLL_E_ARG. top_k = 0 hoặc 1 không lọc. Không có cận trên
 *   ngoài kẹp về C ở trên.
 *
 * Layout: logits nhận mọi stride >= 0, kể cả 0 và tự chồng (chỉ đọc).
 *   out bị ghi: chiều kích thước > 1 có stride 0 hoặc tự chồng: MLL_E_LAYOUT.
 *   data căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của out giao logits: MLL_E_ALIAS.
 *
 * Workspace: mll_sample_workspace luôn trả 0, không đọc trường nào;
 *   mll_sample bỏ qua ws và ws_bytes.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: out, logits theo thứ tự tham số.
 * 2. out.dtype != i64 -> MLL_E_DTYPE.
 * 3. logits.dtype không thuộc {f64, f32, bf16, f16} -> MLL_E_UNSUPPORTED.
 * 4. temperature/top_k ngoài miền -> MLL_E_ARG (gồm temperature hữu hạn
 *    > FLT_MAX với kiểu tính float, kiểm ở bước này trước khi đổi kiểu).
 * 5. logits.ndim < 1, out.ndim != logits.ndim-1, hoặc out.shape lệch -> MLL_E_SHAPE.
 * 5b. C = 0 và numel(out) > 0 -> MLL_E_INDEX, ngay sau shape, trước khi đòi
 *    data của logits (vốn rỗng) hay out. Ngoại lệ tường minh của bước 7,
 *    cùng kiểu với bước 4b của cross_entropy.
 * 6. numel(out) = 0 (có chiều hàng bằng 0) -> MLL_OK, không đọc data và không
 *    sinh số ngẫu nhiên nào (không có hàng nào để mẫu).
 * 7. data NULL của out, logits -> MLL_E_ARG.
 * 8. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 9. out giao byte với logits -> MLL_E_ALIAS.
 * 10. layout ghi của out và căn lề data -> MLL_E_LAYOUT.
 * 11. tiền kiểm mọi hàng (xác suất/top-k ở trên): hàng không mẫu được ->
 *     MLL_E_INDEX, chưa ghi gì. Cộng, exp, log không dùng ở bước này ngoài
 *     exp của softmax và phép chia cho temperature.
 * 12. ghi: sinh SplitMix64 theo hàng và chọn chỉ số như trên. Khi logits không
 *     đổi trong lúc gọi, không còn đường lỗi sau khi ghi (mỗi hàng đã chứng
 *     minh mẫu được ở bước 11). Đường lỗi duy nhất còn lại: MLL_E_ALIAS_PHYS
 *     (X-0230) khi hàng tính lại ở bước này không mẫu được hoặc không còn ứng
 *     viên giữ, chỉ đạt khi bên gọi vi phạm điều kiện gọi (alias vật lý với out,
 *     hoặc luồng khác ghi logits); dừng ngay, hàng đó chưa ghi, các hàng trước
 *     đã ghi.
 * Mọi lỗi trả trước bước 12 thì out không đổi byte; logits không bao
 * giờ bị ghi.
 *
 * Rủi ro đã xét (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Ghi một phần rồi mới lỗi: bước 11 tiền kiểm mọi hàng trước ghi; bước 12
 *   chỉ còn chọn theo u đã sinh. Chi phí là tính biên top-k và softmax hai
 *   lần mỗi hàng khi có nhiều hàng, một lần khi chỉ có một hàng.
 * - Radix-select đếm sai hoặc ghi tràn histogram: chỉ số bin là một byte của
 *   khóa (0..255); bộ đếm int64_t không vượt C; bất biến 1 <= need <= số phần
 *   tử khớp tiền tố ở mỗi lượt nên luôn có bin được chọn (bin 0 khi các bin
 *   trên không đủ) và m >= 1. Test: so với mô hình hạng O(C^2) của
 *   bộ kiểm thử (khóa trùng, ±0, NaN, ±inf ở biên,
 *   subnormal, quét ngẫu nhiên) và ca chặn bậc hai (C = 32768, top_k = 50).
 * - Khóa lệch thứ hạng ở ±0 hoặc NaN: chuẩn hóa trước khi đọc bit (v != v ->
 *   khóa lớn nhất, v == 0 -> khóa của +0); mọi số không NaN, kể cả +inf, có
 *   khóa nhỏ hơn khóa NaN.
 * - logits đổi giữa bước 11 và 12 (vi phạm điều kiện gọi): MLL_E_ALIAS_PHYS như
 *   bước 12; mọi lần đọc vẫn nằm trong khoảng byte đã kiểm ở bước 8.
 * - temperature rất nhỏ làm logit/temperature tràn thành ±inf hay temperature
 *   float về 0: hàng đi đường logit thô (Nhiệt độ rất nhỏ) nên logit hữu hạn
 *   vẫn mẫu được. Không bật bẫy FP. Thứ hạng top-k xét trên giá trị đã chia
 *   temperature (đường logit thô: trên logit, cùng thứ tự).
 * - seed trùng giữa các lần gọi: cùng đầu vào và cùng seed cho cùng chỉ số;
 *   đó là ngữ nghĩa tất định đã khai, bên gọi chịu trách nhiệm phân biệt.
 * - Bộ đệm thật nhỏ hơn [lo, hi): bên gọi chịu trách nhiệm.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA,
 * không biến toàn cục hay static ghi được; không BLAS. Chỉ gọi libm
 * (exp/expf của softmax), link bằng -lm; vòng xóa histogram 2 KiB trên stack
 * có thể được trình biên dịch đổi thành memset.
 */
#ifndef MLL_G5_SAMPLE_H
#define MLL_G5_SAMPLE_H

#include "mll_common.h"

MLL_API size_t mll_sample_workspace(const mll_tensor *out, const mll_tensor *logits,
                                    double temperature, int64_t top_k, uint64_t seed);
MLL_API mll_status mll_sample(const mll_tensor *out, const mll_tensor *logits,
                              double temperature, int64_t top_k, uint64_t seed, void *ws,
                              size_t ws_bytes);

#endif /* MLL_G5_SAMPLE_H */

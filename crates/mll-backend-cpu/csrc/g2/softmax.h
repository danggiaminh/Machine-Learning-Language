/*
 * softmax.h: mll_softmax (softmax theo chiều cuối).
 * Khung kiểm (layout, alias, căn lề) lấy từ g2/act.h và g2/masked_fill.h; ở đây chỉ ghi phần khác.
 *
 * Chiều: luôn là CHIỀU CUỐI (x.shape[ndim-1]); không có tham số dim. Muốn softmax theo chiều
 *   khác thì bên gọi truyền view chuyển vị (stride bất kỳ >= 0).
 *
 * Công thức, cho mỗi hàng N phần tử (N = x.shape[ndim-1]). Kiểu tính: f64 cho f64; f32 cho
 * f32, bf16, f16 (bf16, f16 nâng lên f32 chính xác bằng mll_bf16_to_f32/mll_f16_to_f32). Mỗi phép
 * là một câu lệnh riêng, làm tròn đúng một lần (không FMA: -ffp-contract=off).
 * 1. m = x_0; với j = 1..N-1 theo thứ tự: x_j là NaN thì m = NaN và dừng vòng; ngược lại
 *    x_j > m thì m = x_j.
 * 2. s = 0; với j = 0..N-1 theo thứ tự: d_j = x_j - m; e_j = exp(d_j) (expf ở kiểu tính f32);
 *    s = s + e_j.
 * 3. với mỗi j: y_j = e_j / s (e_j lấy từ bước 2, không tính exp lại như mô tả ở Lý do).
 *    (f64: exp thay expf.) bf16, f16: y_j làm tròn RNE đúng một lần khi ghi
 *    (mll_f32_to_bf16/mll_f32_to_f16).
 * Lý do:
 * - Không FMA và thứ tự cộng cố định (j tăng dần) nên kết quả xác định theo bit, chỉ phụ thuộc
 *   libm (expf, exp). Tham chiếu bit là phép tính f32 theo công thức trên.
 * - Một lượt exp cho f32/f64, vẫn workspace 0: vì kiểu out bằng kiểu tính, e_j ở bước 2 ghi
 *   thẳng vào vị trí tương ứng của out và dùng chính out làm scratch tạm; bước 3 đọc e_j từ
 *   cùng vị trí đó, chia e_j/s rồi ghi đè y_j lên chính vị trí ấy. Điều kiện cho phép của cơ
 *   chế này đã có sẵn ở bước 8: byte khoảng của out và x không giao nhau (kể cả trùng hoàn toàn)
 *   nên ghi e_j vào out không làm hỏng x cho phần tử chưa đọc; bước 9 cấm out tự chồng nên
 *   mỗi vị trí tương ứng với đúng một j. e_j ghi xuống rồi đọc lại ở đúng kiểu tính f32/f64 với
 *   FLT_EVAL_METHOD == 0 nên bit không đổi, và e_j ở bước 2 và 3 hiển nhiên trùng nhau vì chỉ có
 *   một lần tính. Với bf16/f16 không dùng được cơ chế này: e_j là f32 mà out chỉ là 16-bit,
 *   lưu e_j vào out sẽ làm tròn RNE một lần sớm; chia e_j/s rồi làm tròn lần nữa khi ghi ở bước 3
 *   có thể khác bit so với làm tròn đúng một lần của y_j ở bước 3 như hợp đồng. Tile ngăn xếp
 *   kích thước cố định lại không chứa trọn hàng có N tùy ý. Vì vậy bf16/f16 giữ nguyên hai lượt,
 *   expf được tính lại ở bước 3 và trùng bit với bước 2 vì expf tất định; đúng đắn được đặt trước
 *   tốc độ ở hai dtype này. Thứ tự cộng s theo j tăng dần giữ nguyên nên tổng từng
 *   hàng trùng bit trên mọi dtype; không nhân nghịch đảo, vẫn chia e_j/s từng phần tử.
 * - Mọi lỗi của bước 1-11 vẫn trả trước byte ghi đầu tiên: bước 12 mới ghi, dòng e_j đầu
 *   tiên cũng nằm trong bước 12 nên hợp đồng không đổi byte khi trả lỗi vẫn giữ nguyên.
 * - Trừ m (max) trước exp để tránh tràn; d_j <= 0 với mọi j hữu hạn.
 * Giá trị đặc biệt (theo IEEE, không chặn):
 * - Hàng có NaN: m = NaN, mọi phép sau là NaN, cả hàng NaN.
 * - Hàng toàn -inf: m = -inf, d_j = -inf - (-inf) = NaN, cả hàng NaN.
 * - Hàng có +inf: m = +inf, d_j = NaN ở j có x_j = +inf nên s = NaN, cả hàng NaN.
 * - N = 1, x_0 hữu hạn: y_0 = expf(0) / 1 = 1.
 * - numel(out) = 0: MLL_OK, không đọc, không ghi; data khi đó được là NULL.
 *
 * Dtype: x và out cùng dtype (lệch: MLL_E_DTYPE); nhận f64, f32, bf16, f16. i64, i32, i8, bool:
 *   MLL_E_UNSUPPORTED (sau bước dtype khớp).
 *
 * Shape: x.ndim >= 1 (0 chiều: MLL_E_SHAPE); out.ndim == x.ndim và out.shape[i] == x.shape[i]
 *   (không broadcast); sai: MLL_E_SHAPE.
 *
 * Layout (stride theo phần tử): x nhận mọi stride >= 0, kể cả chiều cuối có stride != 1,
 *   stride 0 và tự chồng (chỉ đọc). out: chiều dài > 1 có stride 0, hoặc tự chồng: MLL_E_LAYOUT.
 *   data của out, x căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của out giao khoảng của x (kể cả trùng, tức tính tại chỗ): MLL_E_ALIAS.
 *   Tiền điều kiện cấm alias và cấm out tự chồng này cũng là điều kiện cho phép cơ chế một-lượt-exp
 *   lưu e_j vào out ở f32/f64 như mục Lý do; cơ chế không nới lỏng tiền điều kiện này.
 *
 * Workspace: mll_softmax_workspace luôn trả 0, không đọc trường nào; mll_softmax bỏ qua
 *   ws và ws_bytes. Cả f32/f64 một-lượt-exp lẫn bf16/f16 hai-lượt đều không cần bộ nhớ phụ nào
 *   ngoài chính out (f32/f64) hay hai biến vô hướng m, s (mọi dtype).
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: out rồi x → status lỗi.
 * 2. x.dtype != out.dtype → MLL_E_DTYPE.
 * 3. dtype không thuộc {f64, f32, bf16, f16} → MLL_E_UNSUPPORTED.
 * 4. x.ndim < 1 hoặc shape out != shape x → MLL_E_SHAPE.
 * 5. numel(out) = 0 → MLL_OK, không đọc data.
 * 6. data NULL của descriptor không rỗng (out, x) → MLL_E_ARG.
 * 7. mll_tensor_byte_range tràn → MLL_E_SHAPE.
 * 8. out giao byte với x → MLL_E_ALIAS.
 * 9. layout của out → MLL_E_LAYOUT.
 * 10. căn lề data của out, x → MLL_E_LAYOUT.
 * 11. lập kế hoạch duyệt theo HÀNG: chiều cuối là vòng trong (giữ nguyên, không gộp); các chiều
 *     còn lại là chỉ số hàng (bỏ chiều 1, gộp chiều liền kề với cả hai tensor); kiểm phòng thủ →
 *     MLL_E_INVARIANT, luôn trước byte ghi đầu tiên.
 * 12. ghi.
 * Mọi lỗi trả trước bước 12 thì out, x không đổi byte.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không biến toàn cục
 * hay static ghi được; không BLAS. Chỉ gọi libm (expf, exp), link bằng -lm.
 */
#ifndef MLL_G2_SOFTMAX_H
#define MLL_G2_SOFTMAX_H

#include "mll_common.h"

MLL_API size_t     mll_softmax_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API mll_status mll_softmax(const mll_tensor *out, const mll_tensor *x, void *ws,
                               size_t ws_bytes);

/*
 * Đường nhanh: cùng chữ ký DPS với hai symbol trên, cùng thứ tự kiểm và mã lỗi;
 * chỉ bước 12 khác. Khai báo ở header của op; định nghĩa ở fast/avx2/softmax.c.
 *
 * Chọn đường vectơ chỉ cho hàng f32 unit-stride (stride chiều cuối của cả x và out bằng 1)
 * với N >= 8; mọi hàng còn lại (f64, bf16, f16, stride cuối khác 1, N < 8) chạy đúng row
 * scalar một-lượt-exp của ref, khớp bit với ref trên hàng đó. Hàng vectơ: max bằng
 * _mm256_max_ps kèm phát hiện NaN (movemask); hàng chứa NaN hoặc max không hữu hạn quay
 * về row scalar của ref trước mọi lần ghi. exp bằng exp8 kiểu Cephes (Cody-Waite hai đoạn,
 * Horner bậc 5 trên z = r*r bằng FMA tường minh, k = round-to-nearest-even), sai số vài ULP;
 * cộng cây 4 accumulator; nhân 1/s một lần mỗi hàng thay chia từng phần tử (s >= 1 với hàng
 * hữu hạn). out vẫn làm đệm trung gian cho e_j (hợp lệ nhờ tiền điều kiện bước 8 cấm alias
 * với x và bước 9 cấm out tự chồng, như mục Lý do) nên workspace vẫn 0 và hai symbol này cũng
 * trả 0. Kết quả đường nhanh so với ref theo dung sai, không so bit.
 */
MLL_API size_t     mll_softmax_avx2_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API mll_status mll_softmax_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                   size_t ws_bytes);

#endif /* MLL_G2_SOFTMAX_H */

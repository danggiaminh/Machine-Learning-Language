/*
 * binary.h: out = a op b theo từng phần tử, có broadcast; op là add, sub, mul, div.
 *
 * Phạm vi
 * - out, a, b cùng một dtype (không tự đổi); khác nhau: MLL_E_DTYPE.
 *     f64, f32, bf16, f16: add, sub, mul, div.
 *     i64, i32, i8:        add, sub, mul.
 *     bool:                add là OR, mul là AND.
 * - Các tổ hợp sau trả MLL_E_UNSUPPORTED, không ghi out.
 *     div cho i64, i32, i8: thương là số thực, tức dtype khác dtype khai báo;
 *       nhờ vậy kernel không có chia nguyên cho 0 hay INT_MIN / -1.
 *     sub cho bool; div cho bool (thương là số thực).
 * - Không có tham số alpha hay rounding_mode; không có dạng tại chỗ (xem Alias).
 *
 * Broadcast: căn phải; hai chiều hợp lệ khi bằng nhau hoặc một bên bằng 1; input ít
 * chiều hơn coi như có chiều 1 bên trái. out.ndim phải bằng max(a.ndim, b.ndim) và out.shape
 * phải bằng đúng shape broadcast; sai: MLL_E_SHAPE. Kernel không tự suy shape out.
 * Số chiều 0: tensor 0 chiều có đúng 1 phần tử, broadcast như không có chiều nào.
 *   out 0 chiều khi và chỉ khi a và b đều 0 chiều; a 0 chiều với b [3, 4] cho out [3, 4].
 *   out [1] với a, b 0 chiều là MLL_E_SHAPE (kernel không đổi cỡ out).
 * numel(out) = 0: MLL_OK, không đọc, không ghi; data khi đó được là NULL.
 *
 * Số học. Kernel không đổi chế độ làm tròn, không bật flush-to-zero; subnormal được giữ.
 * - f64 tính f64, f32 tính f32: mỗi phần tử đúng một phép IEEE 754, làm tròn một lần.
 * - bf16, f16: đổi chính xác sang f32 (mll_bf16_to_f32, mll_f16_to_f32), tính một phép f32,
 *   làm tròn RNE về dtype lưu đúng một lần khi ghi (mll_f32_to_bf16, mll_f32_to_f16).
 *   Giá trị vượt khoảng của dtype lưu thành ±inf.
 * - i64, i32, i8: đọc, ghi qua kiểu không dấu cùng độ rộng; cộng, trừ, nhân trên uint64_t
 *   (modulo 2^64) rồi cắt về N bit: đúng quấn vòng bù hai, ví dụ i8: 127 + 1 = -128,
 *   -128 * -1 = -128, -128 - 1 = 127. Không có tràn số có dấu (hành vi không xác định).
 * - bool: byte khác 0 là true; kernel chỉ ghi 0 hoặc 1.
 * - binary.c dừng biên dịch (#error) khi có -ffast-math, -ffinite-math-only, FLT_EVAL_METHOD
 *   khác 0 (tính dư độ chính xác), __NO_SIGNED_ZEROS__ hay __ASSOCIATIVE_MATH__, hoặc float,
 *   double không phải IEEE 754 binary32, binary64 (khối #error chung, mẫu scale_axpy.c),
 *   để số học không suy giảm âm thầm.
 *
 * NaN, inf, chia cho 0 (theo IEEE 754, không báo lỗi):
 *   x / +0 và x / -0 với x khác 0, không NaN: ±inf, dấu là dấu x XOR dấu của 0; 0 / 0 = NaN;
 *   inf - inf = NaN; 0 * inf = NaN; NaN ở a hoặc b cho NaN. Dấu của 0 theo IEEE (x - x = +0).
 *   Mẫu bit của NaN (dấu, payload) không được cam kết: nó phụ thuộc phần cứng, thứ tự toán hạng
 *   và hàm đổi kiểu. Khi kiểm thử, so giá trị đặc biệt với rtol = 0, atol = 0 và coi NaN bằng
 *   NaN, hoặc so bit sau khi đã thay mọi NaN bằng cùng một mẫu; không so bit của chính NaN.
 *   Kernel không đổi môi trường dấu phẩy động: nếu bên gọi đã bật bẫy ngoại lệ FP, chia cho 0
 *   có thể sinh SIGFPE; kernel không phục hồi được, đó là trách nhiệm của bên gọi.
 *
 * Layout (stride theo phần tử):
 * - a, b: mọi stride >= 0, kể cả stride 0 (expand) và view tự chồng (chỉ đọc). Chiều kích
 *   thước 1 được broadcast bất kể stride lưu ở chiều đó.
 * - out: chiều kích thước lớn hơn 1 có stride 0: MLL_E_LAYOUT. out không được tự chồng:
 *   sắp các chiều kích thước lớn hơn 1 theo stride tăng dần; mỗi stride phải lớn hơn tổng
 *   stride * (kích thước - 1) của các chiều đứng trước nó; sai: MLL_E_LAYOUT. Mọi hoán vị
 *   (ví dụ chuyển vị) của layout hàng-chính có đệm, tức stride[d] >= stride[d+1] * shape[d+1]
 *   với mọi d và stride cuối >= 1 (dấu bằng ở mọi chỗ là layout liền), đều đạt. Điều kiện
 *   này đủ chứ không cần: vài layout xen kẽ không tự chồng vẫn bị từ chối.
 *   Chiều kích thước 1 không bị kiểm stride.
 * - data của out, a, b phải căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 * - Đường nhanh nội bộ (không đổi kết quả bit nào): khi stride chiều cuối đã gộp == 1 với cả
 *   out, a và b, vòng dùng chỉ số trực tiếp thay cho phép nhân stride; broadcast stride 0
 *   ở chiều cuối không vào đường này.
 *
 * Alias: khoảng byte [lo, hi) của out (mll_tensor_byte_range, bảo thủ) giao khoảng của
 *   a hoặc của b: MLL_E_ALIAS, kể cả out trùng a (kernel không làm tại chỗ).
 *   Hai view xen kẽ của cùng bộ đệm cũng bị coi là alias. a và b được giao nhau, kể cả là
 *   cùng một tensor (x op x).
 *
 * Workspace: mll_<op>_workspace luôn trả 0, không đọc trường nào, gọi được khi
 *   data == NULL (kể cả descriptor NULL). mll_<op> bỏ qua ws và ws_bytes (được là NULL, 0).
 *
 * Ghi out: chỉ sau khi mọi kiểm đã qua; sau đó không còn đường trả lỗi. Kernel ghi
 *   đúng numel(out) phần tử, tại offset tổng chỉ số * stride; byte đệm ngoài view không bị
 *   chạm. Mỗi phần tử tính độc lập, nên kết quả tất định từng bit, không phụ thuộc thứ tự duyệt.
 *
 * Thứ tự kiểm của mll_add, mll_sub, mll_mul, mll_div (trả mã đầu tiên gặp):
 *  1. Từng descriptor theo thứ tự out, a, b (mll_tensor_check): NULL: MLL_E_ARG; ndim ngoài
 *     0..8 hoặc shape âm: MLL_E_SHAPE; stride âm: MLL_E_LAYOUT; mã dtype sai: MLL_E_DTYPE.
 *  2. a.dtype hoặc b.dtype khác out.dtype: MLL_E_DTYPE.
 *  3. Tổ hợp (op, dtype) ngoài phạm vi (chia nguyên; sub, div cho bool): MLL_E_UNSUPPORTED.
 *  4. a, b không broadcast được; out.ndim khác max(a.ndim, b.ndim); out.shape khác shape
 *     broadcast: MLL_E_SHAPE.
 *  5. numel(out) = 0: MLL_OK.
 *  6. data của out, a hoặc b là NULL: MLL_E_ARG.
 *  7. Khoảng byte của out, a, b tràn số (int64 hoặc địa chỉ): MLL_E_SHAPE.
 *  8. out giao a hoặc b: MLL_E_ALIAS.
 *  9. out có stride 0 ở chiều kích thước lớn hơn 1, hoặc out tự chồng: MLL_E_LAYOUT.
 * 10. data của out, a hoặc b không căn theo kích thước phần tử: MLL_E_LAYOUT.
 * 11. Bất biến nội bộ sai: MLL_E_INVARIANT. Đây là kiểm phòng thủ trong bước 9 và lúc lập kế
 *     hoạch duyệt, trước khi ghi; không xảy ra khi các bước trước đã qua.
 * Mọi mã khác MLL_OK: không byte nào của out bị ghi.
 *
 * Rủi ro đã xét (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Ghi một phần out rồi mới thấy lỗi: kiểm 1-11 xong trước khi ghi; trả mã, out nguyên vẹn;
 *   O(ndim) mỗi lời gọi; mọi ca lỗi kiểm out không đổi byte.
 * - Chồng byte out với input (đọc giá trị vừa bị ghi đè): bước 8, kiểm theo khoảng; MLL_E_ALIAS;
 *   O(1); ca out trùng a, ca out giao một phần b, ca a trùng b hợp lệ.
 * - out tự chồng (hai chỉ số ghi cùng một phần tử, kết quả phụ thuộc thứ tự): bước 9;
 *   MLL_E_LAYOUT; sắp tối đa 8 chiều; ca out stride 0, ca out có đệm hợp lệ.
 * - Tràn số offset dẫn đến ghi ngoài vùng: bước 7 chặn tổng stride * (kích thước - 1); mọi
 *   offset trong vòng lặp nằm trong khoảng đã kiểm; gộp chiều so bằng phép chia, không nhân
 *   tràn; MLL_E_SHAPE; O(ndim).
 * - Ghi tràn ra đệm ngoài view: chỉ ghi tại offset của phần tử; ca layout điền NaN sentinel
 *   rồi so bit phần đệm.
 * - Số học suy giảm âm thầm: #error lúc biên dịch như trên; bf16, f16 làm tròn một lần; số
 *   nguyên không có hành vi không xác định; ca số học theo từng dtype, ca giá trị đặc biệt, ca tràn
 *   số nguyên (min, max, -1).
 * - Bộ đệm thật nhỏ hơn [lo, hi) mà descriptor khai: kernel không thấy được; bên gọi chịu
 *   trách nhiệm (descriptor sai thì truy cập ngoài vùng).
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không biến toàn cục
 * hay biến static ghi được; không giữ con trỏ nào sau khi trả về.
 */
#ifndef MLL_G1_BINARY_H
#define MLL_G1_BINARY_H

#include "mll_common.h"

MLL_API size_t mll_add_workspace(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b);
MLL_API size_t mll_sub_workspace(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b);
MLL_API size_t mll_mul_workspace(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b);
MLL_API size_t mll_div_workspace(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b);

MLL_API mll_status mll_add(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                           void *ws, size_t ws_bytes);
MLL_API mll_status mll_sub(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                           void *ws, size_t ws_bytes);
MLL_API mll_status mll_mul(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                           void *ws, size_t ws_bytes);
MLL_API mll_status mll_div(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                           void *ws, size_t ws_bytes);


/* Đường nhanh (mll_add_avx2/sub/mul/div, fast/avx2/binary.c): cùng chữ ký DPS,
 * cùng thứ tự kiểm và mã lỗi; hàng unit-stride f32 dùng vec8 add/sub/mul/div,
 * bf16/f16 widen->tính f32->hẹp RNE một lần như ref ở kiểu tính (bit-identical
 * trừ payload NaN bf16, so bằng mặt nạ). f64/nguyên/bool giữ scalar của ref.
 * Workspace vẫn 0. */
MLL_API size_t mll_add_avx2_workspace(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b);
MLL_API size_t mll_sub_avx2_workspace(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b);
MLL_API size_t mll_mul_avx2_workspace(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b);
MLL_API size_t mll_div_avx2_workspace(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b);
MLL_API mll_status mll_add_avx2(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                void *ws, size_t ws_bytes);
MLL_API mll_status mll_sub_avx2(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                void *ws, size_t ws_bytes);
MLL_API mll_status mll_mul_avx2(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                void *ws, size_t ws_bytes);
MLL_API mll_status mll_div_avx2(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                void *ws, size_t ws_bytes);

#endif /* MLL_G1_BINARY_H */

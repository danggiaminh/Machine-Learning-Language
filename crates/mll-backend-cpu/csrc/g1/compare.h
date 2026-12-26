/*
 * compare.h: minimum/maximum theo phần tử và so sánh ==, <, có broadcast.
 *
 * Phạm vi
 * - minimum/maximum: a.dtype == b.dtype == out.dtype; khác nhau: MLL_E_DTYPE.
 *     Cả 8 dtype đều được làm khi khớp nhau.
 * - eq/lt: a.dtype == b.dtype (dtype nguồn D), out.dtype bắt buộc là bool;
 *   a/b lệch nhau, hoặc out không phải bool: MLL_E_DTYPE. Đây là dtype cố
 *   định theo chữ ký op, khớp type checker hiện tại (đầu ra so sánh luôn
 *   bool).
 * - Không tự nâng dtype khi hai đầu vào khác dtype: mọi lệch dtype ở trên
 *   đều là MLL_E_DTYPE, không có MLL_E_UNSUPPORTED theo dtype cho bốn op này.
 * - Không có dạng tại chỗ (xem Alias).
 *
 * Broadcast: căn phải; hai chiều hợp lệ khi bằng nhau hoặc một bên bằng 1;
 * input ít chiều hơn coi như có chiều 1 bên trái. out.ndim phải bằng
 * max(a.ndim, b.ndim) và out.shape phải bằng đúng shape broadcast; sai:
 * MLL_E_SHAPE. Kernel không tự suy shape out.
 * Số chiều 0: tensor 0 chiều có đúng 1 phần tử, broadcast như không có
 * chiều nào. out 0 chiều khi và chỉ khi a và b đều 0 chiều; a 0 chiều với b
 * [3,4] cho out [3,4]. out [1] với a, b 0 chiều là MLL_E_SHAPE (kernel không
 * tự đổi cỡ out).
 * numel(out) = 0: MLL_OK, không đọc, không ghi; data khi đó được là NULL.
 *
 * Ngữ nghĩa từng phần tử:
 * - minimum/maximum với số thực có NaN ở một trong hai toán hạng: kết quả
 *   NaN (NaN lan truyền, không bỏ qua như một số ngôn ngữ khác).
 * - minimum/maximum chọn toán hạng đầu khi hai giá trị bằng nhau theo thứ
 *   tự IEEE được nới lỏng của phép so: với -0.0 và +0.0,
 *   minimum(-0,+0) = -0, minimum(+0,-0) = +0, maximum(-0,+0) = -0,
 *   maximum(+0,-0) = +0. Mẫu bit NaN của kết quả không được cam kết (như
 *   binary.h): test so NaN bằng mask hoặc coi NaN bằng NaN,
 *   không so bit của chính NaN. Với bf16/f16, giá trị được đổi chính xác
 *   sang f32, chọn ở f32 rồi làm tròn RNE một lần khi ghi.
 * - eq/lt với NaN: mọi so sánh có NaN đều false, kể cả NaN == NaN. -0 == +0
 *   là true; -0 < +0 là false.
 * - Số nguyên: thứ tự có dấu thông thường; i8 đọc qua uint8_t rồi diễn giải
 *   bù hai khi so.
 * - bool: false < true; minimum là AND, maximum là OR trên giá trị đã xét
 *   khác 0 là true (byte nguồn ngoài {0,1} là vi phạm tiền điều kiện của
 *   bên gọi, kernel không kiểm). Đầu ra bool luôn ghi 0 hoặc 1.
 * - Kernel không đổi chế độ làm tròn, không bật flush-to-zero; subnormal
 *   được giữ. compare.c dừng biên dịch khi có -ffast-math,
 *   -ffinite-math-only, FLT_EVAL_METHOD khác 0,
 *   __NO_SIGNED_ZEROS__ hay __ASSOCIATIVE_MATH__, hoặc float/double không
 *   phải IEEE 754 binary32/binary64 (khối #error chung).
 *
 * Layout (stride theo phần tử):
 * - a, b: mọi stride >= 0, kể cả stride 0 (expand) và view tự chồng (chỉ đọc).
 *   Chiều kích thước 1 được broadcast bất kể stride lưu ở chiều đó.
 * - out: chiều kích thước lớn hơn 1 có stride 0: MLL_E_LAYOUT. Out không được
 *   tự chồng theo cùng điều kiện lồng nhau của binary.h (sắp các chiều kích
 *   thước lớn hơn 1 theo stride tăng dần; mỗi stride phải lớn hơn tổng
 *   stride * (kích thước - 1) của các chiều đứng trước); sai: MLL_E_LAYOUT.
 *   Điều kiện này đủ chứ không cần đủ.
 * - data của out, a, b phải căn theo kích thước phần tử của dtype của chính
 *   tensor đó; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte [lo, hi) của out (mll_tensor_byte_range, bảo thủ)
 * giao khoảng của a hoặc của b: MLL_E_ALIAS, kể cả out trùng a. Hai view xen
 * kẽ của cùng bộ đệm cũng bị coi là alias. a và b được giao nhau (cả hai chỉ
 * đọc). Với eq/lt, khoảng của out là bool 1 byte/phần tử.
 *
 * Workspace: mll_<op>_workspace luôn trả 0, không đọc trường nào, gọi
 * được khi data == NULL (kể cả descriptor NULL). mll_<op> bỏ qua ws và
 * ws_bytes (được là NULL, 0).
 *
 * Ghi out: chỉ sau khi mọi kiểm đã qua; sau đó không còn đường trả lỗi.
 * Kernel ghi đúng numel(out) phần tử tại offset tổng chỉ số * stride; byte đệm
 * ngoài view không bị chạm; mỗi phần tử độc lập.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 *  1. Từng descriptor theo thứ tự out, a, b (mll_tensor_check): NULL:
 *     MLL_E_ARG; ndim ngoài 0..8 hoặc shape âm: MLL_E_SHAPE; stride âm:
 *     MLL_E_LAYOUT; mã dtype sai: MLL_E_DTYPE.
 *  2. Dtype: minimum/maximum cần a.dtype == b.dtype == out.dtype; eq/lt cần
 *     a.dtype == b.dtype và out.dtype == bool. Sai: MLL_E_DTYPE.
 *  3. (Không có bước unsupported theo dtype: cả 8 dtype đều được làm khi
 *     thoả bước 2.)
 *  4. a, b không broadcast được; out.ndim khác max(a.ndim, b.ndim);
 *     out.shape khác shape broadcast: MLL_E_SHAPE.
 *  5. numel(out) = 0: MLL_OK.
 *  6. data của out, a hoặc b là NULL: MLL_E_ARG.
 *  7. Khoảng byte của out, a, b tràn số: MLL_E_SHAPE.
 *  8. out giao a hoặc b: MLL_E_ALIAS.
 *  9. out có stride 0 ở chiều kích thước lớn hơn 1, hoặc out tự chồng:
 *     MLL_E_LAYOUT.
 * 10. data của out, a hoặc b không căn theo kích thước phần tử: MLL_E_LAYOUT.
 * 11. Bất biến nội bộ sai: MLL_E_INVARIANT (phòng thủ trong bước 9 và lập
 *     kế hoạch duyệt; không xảy ra khi các bước trước đã qua).
 * Mọi mã khác MLL_OK: không byte nào của out bị ghi.
 *
 * Rủi ro đã xét (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Ghi một phần out rồi mới lỗi: kiểm 1-11 xong trước khi ghi; O(ndim).
 * - Chồng byte out với input: bước 8 so khoảng byte bảo thủ; MLL_E_ALIAS.
 * - Out tự chồng: bước 9 theo điều kiện ở mục Layout; O(ndim log ndim), ndim ≤ 8.
 * - Tràn offset: bước 7 chặn reach; vòng duyệt lùi về 0 trừ đúng phần đã cộng.
 * - Chọn nhầm toán hạng khi bằng nhau (dấu ±0, payload NaN): phép chọn dùng
 *   điều kiện không (p < q) / không (p > q) để toán hạng đầu thắng khi bằng
 *   nhau hoặc khi một bên là NaN đã được xử lý riêng theo mục Ngữ nghĩa.
 * - Bộ đệm thật nhỏ hơn [lo,hi): bên gọi chịu trách nhiệm như mọi kernel.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA,
 * không biến toàn cục hay biến static ghi được; không giữ con trỏ sau khi trả về.
 */
#ifndef MLL_G1_COMPARE_H
#define MLL_G1_COMPARE_H

#include "mll_common.h"

MLL_API size_t mll_minimum_workspace(const mll_tensor *out, const mll_tensor *a,
                                     const mll_tensor *b);
MLL_API size_t mll_maximum_workspace(const mll_tensor *out, const mll_tensor *a,
                                     const mll_tensor *b);
MLL_API size_t mll_eq_workspace(const mll_tensor *out, const mll_tensor *a,
                                const mll_tensor *b);
MLL_API size_t mll_lt_workspace(const mll_tensor *out, const mll_tensor *a,
                                const mll_tensor *b);

MLL_API mll_status mll_minimum(const mll_tensor *out, const mll_tensor *a,
                               const mll_tensor *b, void *ws, size_t ws_bytes);
MLL_API mll_status mll_maximum(const mll_tensor *out, const mll_tensor *a,
                               const mll_tensor *b, void *ws, size_t ws_bytes);
MLL_API mll_status mll_eq(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                          void *ws, size_t ws_bytes);
MLL_API mll_status mll_lt(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                          void *ws, size_t ws_bytes);


/* Đường nhanh (mll_minimum_avx2/maximum/eq/lt, fast/avx2/compare.c): cùng thứ
 * tự kiểm và mã lỗi; hàng unit-stride f32, f64, bf16, f16 dùng vec8 với đúng
 * ngữ nghĩa NaN lan truyền/toán hạng-đầu-thắng của ref. Các dtype và hàng
 * còn lại giữ thân scalar nguyên văn của ref. Workspace vẫn 0. */
MLL_API size_t mll_minimum_avx2_workspace(const mll_tensor *out, const mll_tensor *a,
                                          const mll_tensor *b);
MLL_API size_t mll_maximum_avx2_workspace(const mll_tensor *out, const mll_tensor *a,
                                          const mll_tensor *b);
MLL_API size_t mll_eq_avx2_workspace(const mll_tensor *out, const mll_tensor *a,
                                     const mll_tensor *b);
MLL_API size_t mll_lt_avx2_workspace(const mll_tensor *out, const mll_tensor *a,
                                     const mll_tensor *b);
MLL_API mll_status mll_minimum_avx2(const mll_tensor *out, const mll_tensor *a,
                                    const mll_tensor *b, void *ws, size_t ws_bytes);
MLL_API mll_status mll_maximum_avx2(const mll_tensor *out, const mll_tensor *a,
                                    const mll_tensor *b, void *ws, size_t ws_bytes);
MLL_API mll_status mll_eq_avx2(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                               void *ws, size_t ws_bytes);
MLL_API mll_status mll_lt_avx2(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                               void *ws, size_t ws_bytes);

#endif /* MLL_G1_COMPARE_H */

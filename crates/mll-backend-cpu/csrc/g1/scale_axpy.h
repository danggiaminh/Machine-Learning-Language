/*
 * scale_axpy.h: mll_scale (out = x * alpha) và mll_axpy (y <- y + alpha * x), theo từng phần tử.
 *
 * Quyết định
 * - Quyết định (1): với kiểu tính float (f32, bf16, f16), alpha hữu hạn và |alpha| > FLT_MAX trả
 *   MLL_E_ARG (tham số vô hướng không hợp lệ). Kiểm trước khi đổi double -> float, nên
 *   không có chuyển đổi ngoài miền (hành vi không xác định theo C11 6.3.1.5). ±inf và NaN hợp
 *   lệ và lan truyền. f64: mọi alpha hợp lệ.
 * - Quyết định (2): i64, i32, i8, bool trả MLL_E_UNSUPPORTED cho cả hai op, không ghi byte nào.
 *   Lý do: alpha là double, không có vô hướng nguyên; ép số nguyên nhân số thực sẽ đổi
 *   dtype (cấm). Nhờ vậy kernel không có cast số thực ra số nguyên (ngoài khoảng, NaN) và
 *   không có tràn số nguyên.
 * - Quyết định (3): axpy làm tại chỗ: y là tham số inout, có descriptor riêng, vừa đọc vừa
 *   ghi, là đầu ra duy nhất. scale làm ngoài chỗ: out phải khác x về byte; không có scale tại
 *   chỗ (out trùng x là MLL_E_ALIAS).
 * - Quyết định (4): thứ tự kiểm ở mục "Thứ tự kiểm" dưới đây.
 * - Quyết định (5): ngoài ba #error -ffast-math, -ffinite-math-only, FLT_EVAL_METHOD,
 *   scale_axpy.c dừng biên dịch khi float, double không phải IEEE 754 binary32, binary64, hoặc
 *   khi trình biên dịch định nghĩa __NO_SIGNED_ZEROS__ hay __ASSOCIATIVE_MATH__ (macro của
 *   -fno-signed-zeros, -fassociative-math; trình biên dịch không định nghĩa chúng thì kiểm này
 *   không có tác dụng). Khối đủ năm #error này là khối chung.
 * - Quyết định (6): bước 4 không so thứ tự trên NaN (thử NaN bằng !=, inf bằng so với
 *   DBL_MAX) và alpha chỉ đổi kiểu sau mọi bước kiểm, nên đường lỗi không bật cờ ngoại lệ FP nào
 *   (trừ khi alpha là NaN báo hiệu). Suy từ code, chưa có test.
 *
 * Ngữ nghĩa
 * - scale: out = x * alpha. out.ndim phải bằng x.ndim và out.shape[i] bằng x.shape[i] với mọi i;
 *   sai: MLL_E_SHAPE. Không broadcast, kể cả out [1] với x 0 chiều.
 * - axpy: y <- y + alpha * x. x broadcast vào shape của y; y không bao giờ broadcast.
 *   Điều kiện: broadcast(y.shape, x.shape) == y.shape, tức x.ndim <= y.ndim và mỗi chiều của x
 *   (căn phải) bằng chiều tương ứng của y hoặc bằng 1; sai: MLL_E_SHAPE. Hệ quả: y [3] với
 *   x [1, 3] là MLL_E_SHAPE; y 0 chiều chỉ nhận x 0 chiều; x 0 chiều
 *   broadcast vào mọi y; y [3, 4] với x [4] hoặc [3, 1] đạt.
 * - numel(out) hoặc numel(y) = 0: MLL_OK, không đọc, không ghi; data khi đó được là NULL.
 *
 * Số học. Kernel không đổi chế độ làm tròn, không bật flush-to-zero; subnormal được giữ.
 * - Kiểu tính: f64 -> double; f32 -> float; bf16, f16 -> float (đổi chính xác bằng
 *   mll_bf16_to_f32, mll_f16_to_f32), làm tròn RNE về dtype lưu đúng một lần khi ghi
 *   (mll_f32_to_bf16, mll_f32_to_f16). Giá trị vượt khoảng dtype lưu thành ±inf khi ghi.
 * - alpha đổi sang kiểu tính đúng một lần, sau mọi bước kiểm, trước vòng lặp: f64 dùng nguyên;
 *   f32, bf16, f16 dùng (float)alpha (RNE). alpha cast f32, không làm tròn về bf16/f16.
 *   f16 với |alpha| > 65504 vẫn hợp lệ.
 *   |alpha| nhỏ hơn nửa subnormal f32 nhỏ nhất thành ±0 khi đổi.
 * - Công thức, không fused, không nhánh tắt:
 *     scale: out = x * alpha, một phép nhân, làm tròn một lần trong kiểu tính.
 *     axpy:  t = x * alpha (làm tròn), rồi y = y + t (làm tròn); hai câu lệnh riêng.
 *   Không có nhánh riêng cho alpha = 0, 1 hay -1 (khác BLAS: alpha = 0 vẫn đọc x, nên
 *   0 * inf = NaN đi vào y). Không FMA: -ffp-contract=off (cflags.txt), kernel không gọi fma.
 *   Kernel không gọi BLAS hay hàm thư viện toán.
 * - Dừng biên dịch (#error) khi có -ffast-math, -ffinite-math-only, FLT_EVAL_METHOD khác 0
 *   (tính dư độ chính xác), cùng các kiểm của Quyết định (5).
 *
 * NaN, inf, dấu của 0 (theo IEEE 754, không báo lỗi):
 *   NaN ở x, y hoặc alpha cho NaN; 0 * ±inf = NaN (alpha = 0 với x = ±inf, hoặc alpha = ±inf với
 *   x = 0); axpy: inf + (-inf) = NaN. Dấu của tích là XOR hai dấu; (+0) + (-0) = +0,
 *   (-0) + (-0) = -0, nên axpy với alpha = 0 có thể đổi y = -0 thành +0. Mẫu bit của NaN (dấu,
 *   payload) không được cam kết; test so NaN bằng mask. Kernel không đổi môi trường FP: nếu bên
 *   gọi đã bật bẫy ngoại lệ FP, 0 * inf có thể sinh SIGFPE; kernel không phục hồi được, đó là
 *   trách nhiệm của bên gọi.
 *
 * Layout (stride theo phần tử):
 * - x: mọi stride >= 0, kể cả 0 (expand) và view tự chồng (chỉ đọc). Chiều kích thước 1 được
 *   broadcast bất kể stride lưu ở chiều đó.
 * - out (scale), y (axpy): chiều kích thước lớn hơn 1 có stride 0: MLL_E_LAYOUT. Không được tự
 *   chồng, cùng điều kiện lồng nhau như bin_check_out_layout (binary.h): sắp các chiều kích thước
 *   lớn hơn 1 theo stride tăng dần; mỗi stride phải lớn hơn tổng stride * (kích thước - 1) của
 *   các chiều đứng trước; sai: MLL_E_LAYOUT. Mọi hoán vị (ví dụ chuyển vị) của layout hàng-chính
 *   có đệm đều đạt; điều kiện này đủ chứ không cần, vài layout xen kẽ không tự chồng vẫn bị từ
 *   chối. Chiều kích thước 1 không bị kiểm stride. Với axpy điều này là bắt buộc: y tự chồng sẽ
 *   cộng nhiều lần vào cùng một phần tử, kết quả phụ thuộc thứ tự duyệt.
 * - data của out/y và x phải căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 * - Đường nhanh nội bộ (không đổi kết quả bit nào): khi stride chiều cuối đã gộp == 1 với cả
 *   out/y và x, vòng dùng chỉ số trực tiếp thay cho phép nhân stride; broadcast stride 0
 *   ở chiều cuối không vào đường này. Axpy giữ hai phép làm tròn riêng (t = x * alpha, rồi
 *   y = y + t), không FMA, nên 0 * inf vẫn là NaN như mục Số học.
 *
 * Alias: khoảng byte [lo, hi) (mll_tensor_byte_range, bảo thủ) của out giao khoảng của x
 *   (scale), hoặc của y giao của x (axpy): MLL_E_ALIAS, kể cả trùng nhau (scale tại chỗ, axpy
 *   với x == y). Hai view xen kẽ có khoảng byte giao nhau cũng là alias. Ngoại lệ inout
 *   chỉ cho y với chính nó (đọc rồi ghi cùng phần tử), không mở cho x.
 *
 * Workspace: mll_scale_workspace, mll_axpy_workspace luôn trả 0; không đọc trường nào,
 *   gọi được khi data == NULL (kể cả descriptor NULL). mll_scale, mll_axpy bỏ qua ws và ws_bytes
 *   (được là NULL, 0), như binary.c.
 *
 * Ghi: chỉ sau khi mọi kiểm đã qua; sau đó không còn đường trả lỗi. Kernel ghi đúng numel
 *   phần tử của out/y, tại offset tổng chỉ số * stride; byte đệm ngoài view không bị chạm; x không
 *   bao giờ bị ghi. Mỗi phần tử tính độc lập, nên kết quả tất định từng bit.
 *
 * Thứ tự kiểm (Quyết định (4); trả mã đầu tiên gặp):
 * 1. mll_tensor_check trên mọi descriptor → status lỗi.
 * 2. dtype: x cùng dtype out (scale), x cùng dtype y (axpy) → MLL_E_DTYPE.
 * 3. dtype được hỗ trợ → MLL_E_UNSUPPORTED.
 * 4. alpha hợp lệ theo mục trên → MLL_E_ARG.
 * 5. shape theo ngữ nghĩa ở trên → MLL_E_SHAPE.
 * 6. numel(out) hoặc numel(y) bằng 0 → MLL_OK, không đọc data.
 * 7. data NULL của descriptor không rỗng → MLL_E_ARG.
 * 8. mll_tensor_byte_range cho từng descriptor → MLL_E_SHAPE nếu tràn.
 * 9. alias: scale, out và x giao byte (kể cả trùng) → MLL_E_ALIAS. axpy, x và y giao byte (kể cả trùng) → MLL_E_ALIAS. Hai view chỉ xen kẽ mà byte giao nhau cũng tính là giao.
 * 10. layout của out/y: stride 0 ở chiều dài > 1 → MLL_E_LAYOUT. Điều kiện lồng nhau như `bin_check_out_layout` → MLL_E_LAYOUT.
 * 11. căn lề: data của out/y và x căn theo kích thước phần tử → MLL_E_LAYOUT.
 * 12. lập kế hoạch duyệt (bỏ chiều 1, gộp chiều liền kề) rồi chạy.
 * Mọi lỗi trả về trước bước 12 thì out/y và x không đổi byte.
 *
 * Chi tiết các bước:
 * - 1: theo thứ tự tham số, out rồi x (scale), y rồi x (axpy). Descriptor NULL: MLL_E_ARG; ndim
 *   ngoài 0..8 hoặc shape âm: MLL_E_SHAPE; stride âm: MLL_E_LAYOUT; mã dtype sai: MLL_E_DTYPE.
 * - 3: hỗ trợ f64, f32, bf16, f16; i64, i32, i8, bool theo Quyết định (2).
 * - 4: chỉ kiểu tính float bị kiểm; f64 luôn qua.
 * - 7: sau bước 5, out/y không rỗng kéo theo x không rỗng; kernel kiểm data của cả hai.
 * - 10 và 12: kiểm phòng thủ bất biến nội bộ (không xảy ra khi các bước trước đã qua) trả
 *   MLL_E_INVARIANT, luôn trước byte ghi đầu tiên.
 * - 12: alpha đổi sang kiểu tính ở đây, một lần, ngay trước vòng lặp.
 *
 * Rủi ro đã xét (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Ghi một phần out/y rồi mới thấy lỗi: bước 1-11 và lập kế hoạch xong trước khi ghi; trả mã,
 *   out/y nguyên vẹn; O(ndim) mỗi lời gọi; mọi ca lỗi của test so byte trước và sau.
 * - Chồng byte (scale đọc x đã bị ghi đè; axpy với x giao y cho kết quả phụ thuộc thứ tự duyệt):
 *   bước 9, kiểm theo khoảng, bảo thủ; MLL_E_ALIAS; O(1); ca out == x, x == y, view xen kẽ, và
 *   ca hai nửa liền kề hợp lệ.
 * - out hoặc y tự chồng (một phần tử bị ghi hay cộng nhiều lần): bước 10; MLL_E_LAYOUT; sắp tối
 *   đa 8 chiều; ca stride 0, ca as_strided tự chồng, ca chuyển vị và có đệm hợp lệ.
 * - Tràn số offset dẫn đến ghi ngoài vùng: bước 8 chặn tổng stride * (kích thước - 1) và địa chỉ
 *   cuối; mọi offset trong vòng lặp nằm trong khoảng đã kiểm; gộp chiều so bằng phép chia, không
 *   nhân tràn; MLL_E_SHAPE; O(ndim); ca stride 2^62 chạy trong tiến trình con.
 * - Ghi tràn ra đệm ngoài view: chỉ ghi tại offset của phần tử; ca có đệm điền sentinel rồi so
 *   bit phần đệm.
 * - Đổi alpha ra float ngoài miền: bước 4 trả MLL_E_ARG trước mọi chuyển đổi; ca 1e39, -1e39,
 *   số double ngay trên FLT_MAX là ARG; FLT_MAX, ±inf, NaN là OK.
 * - Số học suy giảm âm thầm (FMA, độ chính xác dư, fast-math, làm tròn alpha về dtype lưu, nhánh
 *   tắt alpha = 0): #error lúc biên dịch, -ffp-contract=off, hai câu lệnh riêng, không nhánh tắt;
 *   test so bit với tham chiếu hai phép toán trong kiểu tính, gồm 0 * inf = NaN.
 * - Cast số thực ra số nguyên, tràn số nguyên: không có (Quyết định (2)); ca int, bool trả
 *   MLL_E_UNSUPPORTED, buffer không đổi.
 * - Bộ đệm thật nhỏ hơn [lo, hi) mà descriptor khai: kernel không thấy được; bên gọi chịu trách
 *   nhiệm (descriptor sai thì truy cập ngoài vùng).
 * - Bẫy ngoại lệ FP do bên gọi bật: không phục hồi được trong kernel (xem mục NaN, inf).
 * Chi phí chạy: scale một phép nhân mỗi phần tử; axpy một nhân, một cộng; bf16, f16 thêm đổi kiểu
 *   bằng thao tác bit. Phần kiểm O(ndim), không đọc data.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không biến toàn cục
 * hay biến static ghi được; không giữ con trỏ nào sau khi trả về.
 */
#ifndef MLL_G1_SCALE_AXPY_H
#define MLL_G1_SCALE_AXPY_H

#include "mll_common.h"

MLL_API size_t     mll_scale_workspace(const mll_tensor *out, const mll_tensor *x, double alpha);
MLL_API mll_status mll_scale(const mll_tensor *out, const mll_tensor *x, double alpha,
                             void *ws, size_t ws_bytes);
MLL_API size_t     mll_axpy_workspace(const mll_tensor *y, const mll_tensor *x, double alpha);
MLL_API mll_status mll_axpy(const mll_tensor *y, const mll_tensor *x, double alpha,
                            void *ws, size_t ws_bytes);


/*
 * Đường nhanh (mll_scale_avx2 / mll_axpy_avx2, fast/avx2/scale_axpy.c): cùng
 * chữ ký DPS, cùng thứ tự kiểm và mã lỗi; chỉ bước 12 khác. Hàng unit-stride
 * f32 dùng _mm256_mul_ps và mul-rồi-add tách riêng cho axpy (không FMA, nên
 * bit-identical với ref trên f32); bf16/f16 widen vec8 -> f32, mul(/add) ở
 * f32, hẹp RNE một lần khi ghi (bf16 payload NaN có thể khác, so bằng mặt
 * nạ). Hàng không unit-stride và f64 chạy thân scalar nguyên văn của ref.
 * Workspace vẫn 0 như ref.
 */
MLL_API size_t     mll_scale_avx2_workspace(const mll_tensor *out, const mll_tensor *x, double alpha);
MLL_API mll_status mll_scale_avx2(const mll_tensor *out, const mll_tensor *x, double alpha,
                                  void *ws, size_t ws_bytes);
MLL_API size_t     mll_axpy_avx2_workspace(const mll_tensor *y, const mll_tensor *x, double alpha);
MLL_API mll_status mll_axpy_avx2(const mll_tensor *y, const mll_tensor *x, double alpha,
                                 void *ws, size_t ws_bytes);

#endif /* MLL_G1_SCALE_AXPY_H */

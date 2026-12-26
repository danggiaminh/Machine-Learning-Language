/*
 * reduce.h: mll_sum, mll_mean, mll_max (giảm toàn bộ tensor về scalar, có thứ tự).
 *
 * Phạm vi (khớp type checker, vốn là nguồn ngữ nghĩa dtype)
 * - out: tensor 0 chiều (scalar) cùng dtype với x; x có ndim bất kỳ 0..8.
 *   Bước 2 chỉ so dtype: out.dtype != x.dtype -> MLL_E_DTYPE. Out không
 *   phải scalar nhưng cùng dtype qua bước 2 và bị bước 4 chặn bằng
 *   MLL_E_SHAPE (out.ndim != 0).
 * - sum: chỉ f64, f32, bf16, f16, i64. i32, i8, bool: MLL_E_UNSUPPORTED,
 *   vì tổng của chúng cần đầu ra i64 để không tràn mà mll
 *   không tự nâng dtype; người dùng cast tường minh trước khi sum.
 * - mean: chỉ f64, f32, bf16, f16. i64, i32, i8, bool:
 *   MLL_E_UNSUPPORTED (trung bình không biểu diễn được ở dtype nguyên/bool).
 * - max: mọi dtype, giữ dtype nguồn. bool: false < true.
 * - Không có tham số dim/keepdim ở đợt này: giảm toàn bộ về scalar,
 *   khớp check_sum/check_mean/check_max của typeck.rs (mỗi op đúng một
 *   đối số, kết quả TensorType::scalar). Việc giảm theo chiều là việc
 *   riêng sau này, không tự thêm vào chữ ký DPS của đợt này.
 *
 * Ngữ nghĩa từng phần tử. Thứ tự duyệt là thứ tự hàng của x
 * (chỉ số phẳng tăng dần theo stride của x), mọi tổng bắt đầu từ +0
 * (kiểu tính) rồi cộng/tích luỹ theo thứ tự đó; không đổi thứ tự cộng.
 * Kiểu tính của tổng là f64 cho mọi dtype thực: cộng ở f32 trôi theo số phần
 * tử (tổng các số 1 dừng ở 2^24).
 * - sum: acc = +0; với mỗi phần tử v theo thứ tự duyệt: acc = acc + v.
 *   - f64, f32, bf16, f16 đổi chính xác lên f64 rồi cộng ở f64. f32 làm tròn
 *     RNE một lần khi ghi out; bf16, f16 làm tròn về f32 rồi về dtype của out.
 *   - i64: cộng trên uint64_t (quấn vòng bù hai; không có tràn
 *     có dấu trong C11 vì tính trên kiểu không dấu).
 * - mean: tính tổng như sum ở kiểu tính, rồi chia một lần cho numel(x)
 *   (mọi dtype chia ở f64 cho (double)numel, chính xác với numel <= 2^53),
 *   sau đó làm tròn như sum.
 * - max: m = phần tử đầu tiên theo thứ tự duyệt; với mỗi phần tử sau:
 *   NaN thì m = NaN và dừng vòng; ngược lại phần tử > m thì m = phần tử.
 *   Như vậy NaN ở bất kỳ vị trí nào làm kết quả NaN,
 *   và khi không có NaN, max giữ phần tử đầu đạt cực đại khi bằng
 *   nhau (kể cả -0/+0: max(-0,+0) giữ -0 nếu -0 đến trước và ngược lại;
 *   phép so > không đổi khi bằng nhau nên dấu của 0 đầu tiên được giữ).
 *   bf16, f16 so ở f32 rồi làm tròn RNE một lần khi ghi; như vậy -0 ở
 *   bf16/f16 giữ dấu qua đổi lên f32 và ghi ngược.
 * - Hàng rỗng (numel(x) = 0): xem bước 5 dưới đây.
 * - Kernel không đổi chế độ làm tròn, không bật flush-to-zero; subnormal
 *   được giữ. reduce.c dừng biên dịch khi có -ffast-math,
 *   -ffinite-math-only, FLT_EVAL_METHOD khác 0,
 *   __NO_SIGNED_ZEROS__ hay __ASSOCIATIVE_MATH__, hoặc float/double không
 *   phải IEEE 754 binary32/binary64 (khối #error chung).
 *
 * Layout:
 * - x: mọi stride >= 0, kể cả 0 và tự chồng (chỉ đọc). Thứ tự duyệt là
 *   thứ tự hàng của x, không phụ thuộc stride.
 * - x contiguous theo layout.rs is_contiguous (bỏ chiều kích thước 1,
 *   tích kỳ vọng tràn thì không contiguous): kernel duyệt tuyến tính
 *   x[i]; đây là đường phẳng cho cùng dãy phần tử theo thứ tự hàng nên
 *   không đổi ngữ nghĩa hay thứ tự cộng ở trên. Không contiguous thì
 *   duyệt đa chiều từng phần tử như cũ.
 * - out (0 chiều): không có chiều nào để kiểm stride; data phải căn
 *   theo kích thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte [lo, hi) của out giao khoảng của x:
 *   MLL_E_ALIAS, kể cả dùng chung descriptor (tính tại chỗ bị cấm vì
 *   kernel đọc x trong lúc ghi out).
 *
 * Workspace: mll_<op>_workspace luôn trả 0, không đọc trường nào,
 * gọi được khi data == NULL kể cả descriptor NULL. mll_<op> bỏ qua ws
 * và ws_bytes (không bao giờ trả MLL_E_WORKSPACE).
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. Từng descriptor theo thứ tự out, x (mll_tensor_check): NULL:
 *    MLL_E_ARG; ndim ngoài 0..8 hoặc shape âm: MLL_E_SHAPE; stride âm:
 *    MLL_E_LAYOUT; mã dtype sai: MLL_E_DTYPE.
 * 2. out.dtype != x.dtype: MLL_E_DTYPE. (out bắt buộc 0 chiều ở bước 4;
 *    dtype của out vẫn phải bằng x trước khi kiểm hình dạng.)
 * 3. Tổ hợp (op, dtype) ngoài phạm vi ở mục Phạm vi:
 *    MLL_E_UNSUPPORTED.
 * 4. out.ndim != 0: MLL_E_SHAPE. (Kernel không tự suy hình dạng out.)
 * 5. numel(x) = 0: sum -> +0 (ở i64 là 0), mean -> NaN ở kiểu tính rồi
 *    làm tròn khi ghi (xem ghi chú dưới), max -> giá trị nhận dạng của
 *    dtype (xem dưới). Không đọc data của x; out vẫn được ghi một
 *    phần tử. Đây là ngoại lệ có chủ ý so với quy tắc numel(out)=0
 *    vì out luôn có đúng 1 phần tử khi hình dạng hợp lệ.
 *    - max trên tensor rỗng: theo từng dtype, giá trị tối thiểu của
 *      dtype: f64/f32/bf16/f16 = -inf, i64/i32/i8 = giá trị âm nhỏ nhất
 *      của độ rộng, bool = false (0).
 *      Việc chốt giá trị nhận dạng ở đây là quyết định của
 *      header này (khớp định nghĩa toán học của max trên tập rỗng trong
 *      không gian mở rộng của dtype).
 *    - mean trên tensor rỗng: tổng +0 chia cho numel 0 cho NaN theo
 *      IEEE (0/0), làm tròn RNE khi ghi với bf16/f16.
 * 6. data NULL của out luôn (out có 1 phần tử); và của x khi numel(x) > 0:
 *    MLL_E_ARG. Khi numel(x) = 0, data của x được là NULL.
 * 7. Khoảng byte của out, x tràn số: MLL_E_SHAPE.
 * 8. out giao x: MLL_E_ALIAS.
 * 9. (Không có bước layout của out vì out 0 chiều; stride của x được
 *    bước 1 chặn âm.)
 * 10. Căn lề: data của out và x (khi numel(x) > 0) căn theo kích thước
 *     phần tử: MLL_E_LAYOUT.
 * 11. Ghi: chỉ sau khi mọi kiểm đã qua; không còn đường trả lỗi.
 * Mọi mã khác MLL_OK: không byte nào của out bị ghi. (Out bị kiểm ở
 * bước 10 kể cả khi numel(x) = 0 vì out luôn có phần tử để ghi.)
 *
 * Rủi ro đã xét (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Ghi một phần rồi mới lỗi: chỉ ghi đúng 1 phần tử sau mọi kiểm.
 * - Tràn offset khi duyệt x có stride lớn: bước 7 chặn reach; vòng duyệt
 *   theo chỉ số phẳng dùng phép chia/chia dư theo stride tích luỹ (giống
 *   binary cho trường hợp đầy đủ), offset luôn trong span đã kiểm.
 * - Tràn tổng i64: tính trên uint64_t nên quấn vòng có định nghĩa;
 *   test ca INTR_MIN/MAX.
 * - Chia cho 0 trong mean rỗng: 0.0f/0.0f = NaN theo IEEE, không bẫy
 *   (kernel không bật bẫy FP; bên gọi bật bẫy ngoại lệ là trách nhiệm
 *   của bên gọi như binary.h).
 * - Bộ đệm thật nhỏ hơn [lo,hi): bên gọi chịu trách nhiệm.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không
 * VLA, không biến toàn cục hay biến static ghi được; không BLAS; chỉ
 * gọi libm khi cần cho phép chia ở kiểu tính? Không: phép chia trên
 * float/double là phép của C, không gọi hàm libm nào.
 */
#ifndef MLL_G5_REDUCE_H
#define MLL_G5_REDUCE_H

#include "mll_common.h"

MLL_API size_t mll_sum_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API size_t mll_mean_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API size_t mll_max_workspace(const mll_tensor *out, const mll_tensor *x);

MLL_API mll_status mll_sum(const mll_tensor *out, const mll_tensor *x, void *ws,
                           size_t ws_bytes);
MLL_API mll_status mll_mean(const mll_tensor *out, const mll_tensor *x, void *ws,
                            size_t ws_bytes);
MLL_API mll_status mll_max(const mll_tensor *out, const mll_tensor *a, void *ws,
                           size_t ws_bytes);


/* Đường nhanh (mll_sum_avx2/mean/max, fast/avx2/reduce.c): cùng thứ tự kiểm
 * và mã lỗi; chỉ đường phẳng contiguous được vectơ hoá với ngữ nghĩa nêu ở
 * đầu file fast. Không contiguous và i8/bool giữ scalar nguyên văn. */
MLL_API size_t mll_sum_avx2_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API size_t mll_mean_avx2_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API size_t mll_max_avx2_workspace(const mll_tensor *out, const mll_tensor *a);
MLL_API mll_status mll_sum_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                size_t ws_bytes);
MLL_API mll_status mll_mean_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                 size_t ws_bytes);
MLL_API mll_status mll_max_avx2(const mll_tensor *out, const mll_tensor *a, void *ws,
                                size_t ws_bytes);

#endif /* MLL_G5_REDUCE_H */

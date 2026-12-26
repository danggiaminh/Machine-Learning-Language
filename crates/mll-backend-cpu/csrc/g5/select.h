/*
 * select.h: mll_argmax, mll_topk (chọn chỉ số).
 *
 * Phạm vi đợt này (khớp ranh giới đã có của nền):
 * - argmax: x có ndim bất kỳ 0..8; out là scalar i64 chứa chỉ số phẳng
 *   (theo thứ tự hàng) của phần tử cực đại. Khớp check_argmax của typeck
 *   (một đối số, kết quả scalar i64).
 * - topk: x có ndim >= 1; C = x.shape[ndim-1]; values.shape == x.shape[:-1]+[k],
 *   indices cùng shape và dtype i64; values cùng dtype với x. Chỉ chiều cuối,
 *   largest=True, sorted=True; không có tham số dim/largest/sorted trong chữ ký.
 *   k là tham số runtime của DPS (kiểu C int64_t): 0 <= k <= C; ngoài miền là
 *   lỗi dữ liệu runtime thuộc lớp D (MLL_E_INDEX, xem dưới), không phải lỗi
 *   biên dịch của kernel. typeck chưa có check_topk.
 * - x nhận mọi dtype trừ bool: f64, f32, bf16, f16, i64, i32, i8. bool:
 *   MLL_E_UNSUPPORTED.
 *   bf16/f16 so sánh ở f32 sau khi nâng chính xác; values ghi lại RNE
 *   đúng một lần (với phần tử đã là bf16/f16 thì ghi ngược là chính xác bit).
 *
 * Thứ hạng và hòa:
 * - NaN được coi là lớn hơn mọi giá trị kể cả +inf ("NaN thắng")
 *   ở cả argmax và topk. Nhiều NaN: theo tie-break.
 * - Khi không có NaN ở vị trí tranh chấp, giá trị bằng nhau (kể cả -0/+0, so
 *   sánh > không phân biệt dấu 0) theo chỉ số tăng dần: phần tử đầu đạt cực
 *   đại thắng ở argmax; topk xuất hiện theo thứ tự chỉ số tăng dần trong cùng
 *   một giá trị. Tie-break này
 *   tất định, không phụ thuộc thứ tự
 *   nội bộ của cài đặt. Test topk so values theo bit (trừ NaN
 *   chỉ đòi NaN) và so tập chỉ số theo giá trị; thứ tự trong cùng giá trị
 *   được kiểm riêng theo tie-break của header.
 * - argmax trên tensor rỗng (numel(x)=0): MLL_E_INDEX (không có phần tử nào
 *   để chọn). Đây là ngoại lệ của argmax vì out là một
 *   chỉ số bắt buộc, khác hàng rỗng của reduce vốn có giá trị nhận dạng.
 * - topk với k=0: OK kể cả C=0, values/indices rỗng đúng shape, không đọc x.
 *   k là dữ liệu runtime: cả k<0 lẫn k>C đều là MLL_E_INDEX thuộc lớp D,
 *  kiểm trước khi so chiều cuối của output với k. Chỉ khi
 *   0<=k<=C mà chiều cuối của values/indices khác k mới là MLL_E_SHAPE.
 *
 * Dtype: argmax out bắt buộc i64 (khác: MLL_E_DTYPE). topk indices bắt buộc
 *   i64 (khác: MLL_E_DTYPE); values cùng dtype với x (lệch: MLL_E_DTYPE).
 *   x bool ở cả hai op: MLL_E_UNSUPPORTED sau khi đã khớp dtype đầu ra.
 *
 * Shape: argmax out.ndim == 0 (khác: MLL_E_SHAPE). topk: x.ndim >= 1;
 *   values.ndim == indices.ndim == x.ndim; mọi chiều trừ cuối bằng chiều
 *   tương ứng của x; chiều cuối của values/indices bằng k (khác: MLL_E_SHAPE).
 *
 * Layout: x nhận mọi stride >= 0, kể cả 0 và tự chồng (chỉ đọc).
 *   Output ghi (argmax scalar; topk values/indices): chiều dài > 1 có stride 0
 *   hoặc tự chồng: MLL_E_LAYOUT. data căn theo kích thước phần tử; sai:
 *   MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của mỗi output giao x: MLL_E_ALIAS. Với topk,
 *   values giao indices cũng bị cấm (cùng một bộ đệm ghi hai kiểu khác nhau
 *   là không xác định): MLL_E_ALIAS. Tự chồng của x (chỉ đọc) được phép.
 *
 * Workspace: mll_argmax_workspace và mll_topk_workspace luôn trả 0.
 *   Topk đợt này không dùng workspace: với mỗi ứng viên j, hạng của j là số
 *   phần tử thắng j theo thứ hạng trên; hạng thuộc [0,k) thì ghi j vào đúng
 *   vị trí đó. Thứ hạng là toàn phần (phân biệt theo chỉ số khi hòa) nên mỗi
 *   hạng xuất hiện đúng một lần. Cách này không cần lưu trữ phụ; chi phí
 *   O(C^2) mỗi hàng được ghi ở mục Rủi ro.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp; phần chung cho cả hai op):
 * 1. mll_tensor_check theo thứ tự tham số (argmax: out, x; topk: values,
 *    indices, x) -> status lỗi.
 * 2. Dtype đầu ra: argmax out != i64 -> MLL_E_DTYPE; topk indices != i64 hoặc
 *    values.dtype != x.dtype -> MLL_E_DTYPE.
 * 3. x.dtype == bool -> MLL_E_UNSUPPORTED.
 * 4. Shape cơ bản: ndim và các chiều hàng (khác MLL_E_SHAPE). Với topk chưa
 *    so chiều cuối với k ở bước này.
 * 5. k (chỉ topk): k < 0 hoặc k > C -> MLL_E_INDEX (lớp D, dữ liệu runtime).
 * 6. Chiều cuối của output bằng k (topk) -> MLL_E_SHAPE; tràn numel -> MLL_E_SHAPE.
 * 7. numel đầu ra = 0 (argmax không bao giờ có output rỗng; topk khi k=0 hoặc
 *    có chiều hàng bằng 0) -> MLL_OK, không đọc data. Ngoại lệ argmax rỗng:
 *    numel(x)=0 -> MLL_E_INDEX ở bước này (trước data NULL, sau shape/dtype).
 * 8. data NULL của descriptor có output không rỗng (argmax: out, x luôn;
 *    topk: values, indices, x) -> MLL_E_ARG.
 * 9. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 10. alias output với x (và values với indices ở topk) -> MLL_E_ALIAS.
 * 11. layout của output và căn lề data -> MLL_E_LAYOUT.
 * 12. ghi. argmax ghi đúng một i64; topk ghi values/indices theo hàng.
 * Mọi lỗi trả trước bước 12 thì mọi output không đổi byte.
 *
 * Rủi ro đã xét (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Ghi một phần rồi mới lỗi: mọi kiểm ở bước 1-11 đều trước ghi; topk không
 *   còn đường lỗi sau khi ghi (mỗi ứng viên có hạng duy nhất nên không có
 *   đường trả lỗi trong vòng ghi).
 * - NaN payload: kernel chỉ kiểm v != v và chép bit khi ghi values (bf16/f16
 *   qua f32 có thể đổi payload của NaN theo helper dùng chung); không
 *   cam kết mẫu bit của NaN trong values.
 * - C lớn: thuật toán đếm hạng là O(C^2) theo hàng, không cấp phát; đúng
 *   với ngữ nghĩa nhưng chậm khi C lớn. Đường nhanh/lựa chọn heap là việc
 *   tối ưu sau, không đổi thứ hạng đã chốt ở đây.
 * - Bộ đệm thật nhỏ hơn [lo,hi): bên gọi chịu trách nhiệm.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA,
 * không biến toàn cục hay static ghi được; không BLAS, không hàm libm.
 */
#ifndef MLL_G5_SELECT_H
#define MLL_G5_SELECT_H

#include "mll_common.h"

MLL_API size_t mll_argmax_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API mll_status mll_argmax(const mll_tensor *out, const mll_tensor *x, void *ws,
                              size_t ws_bytes);

MLL_API size_t mll_topk_workspace(const mll_tensor *values, const mll_tensor *indices,
                                  const mll_tensor *x, int64_t k);
MLL_API mll_status mll_topk(const mll_tensor *values, const mll_tensor *indices,
                            const mll_tensor *x, int64_t k, void *ws, size_t ws_bytes);

/* Đường nhanh AVX2 (fast/avx2/select.c): cùng hợp đồng, thứ tự kiểm và mã lỗi
 * như các hàm ref ở trên; chỉ argmax phẳng contiguous dùng quét khối vec8,
 * topk và bố cục khác giữ thân scalar. Workspace vẫn 0. */
MLL_API size_t mll_argmax_avx2_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API mll_status mll_argmax_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                   size_t ws_bytes);
MLL_API size_t mll_topk_avx2_workspace(const mll_tensor *values, const mll_tensor *indices,
                                       const mll_tensor *x, int64_t k);
MLL_API mll_status mll_topk_avx2(const mll_tensor *values, const mll_tensor *indices,
                                 const mll_tensor *x, int64_t k, void *ws, size_t ws_bytes);

#endif /* MLL_G5_SELECT_H */

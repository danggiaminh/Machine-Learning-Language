/*
 * copy.h: mll_copy, sao chép từng phần tử src -> out khi shape và dtype khớp nhau.
 *
 * Phạm vi và quyết định
 * - Shape: out.ndim == src.ndim và out.shape[i] == src.shape[i] với mọi i; sai:
 *   MLL_E_SHAPE. Không broadcast, kể cả out [1] với src 0 chiều. Kernel không tự
 *   suy shape của out; việc đổi hình dạng khả thi thuộc view/reshape
 *   không sao chép và việc vật liệu hoá thuộc planner.
 * - Dtype: out.dtype == src.dtype; khác: MLL_E_DTYPE. Copy không đổi kiểu
 *   vì mll đã có cast tường minh; đổi dtype qua copy
 *   sẽ làm hai op trùng chức năng và phá nguyên tắc không ép kiểu ngầm.
 *   Cả 8 dtype đều được khi hai bên khớp nhau; không có
 *   MLL_E_UNSUPPORTED theo dtype.
 * - Sao chép: từng phần tử tại offset Σ idx·stride của hai descriptor bằng
 *   memcpy trên mẫu bit (đọc/ghi như số nguyên không dấu cùng độ rộng).
 *   Với dtype khác bool, bit được giữ nguyên kể cả payload NaN báo hiệu, -0 và
 *   subnormal. Bool là ngoại lệ có chủ ý: kernel ghi bool chỉ ghi 0 hoặc 1,
 *   nên byte nguồn khác 0 được chuẩn hoá thành 1, giống Quyết định (5)
 *   của cast. Trên đầu vào bool hợp lệ {0,1}, kết quả là bản chép từng bit;
 *   byte bool ngoài {0,1} ở nguồn là vi phạm tiền điều kiện của bên gọi
 *   và không được cam kết chép thô.
 * - numel(out) = 0: MLL_OK, không đọc, không ghi; data khi đó được là NULL.
 *
 * Layout (stride theo phần tử):
 * - src: mọi stride >= 0, kể cả 0 (expand) và view tự chồng (chỉ đọc). Chiều kích
 *   thước 1 được đọc ở chỉ số 0 bất kể stride lưu ở chiều đó.
 * - out: chiều kích thước lớn hơn 1 có stride 0: MLL_E_LAYOUT. Out không được tự
 *   chồng, cùng điều kiện lồng nhau như bin_check_out_layout (binary.h): sắp các
 *   chiều kích thước lớn hơn 1 theo stride tăng dần; mỗi stride phải lớn hơn tổng
 *   stride * (kích thước - 1) của các chiều đứng trước; sai: MLL_E_LAYOUT.
 *   Mọi hoán vị (ví dụ chuyển vị) của layout hàng-chính có đệm đều đạt. Điều
 *   kiện này đủ chứ không cần: vài layout xen kẽ không tự chồng vẫn bị từ chối.
 * - data của out và src phải căn theo kích thước phần tử; sai:
 *   MLL_E_LAYOUT.
 *
 * Alias: khoảng byte [lo, hi) của out (mll_tensor_byte_range, bảo thủ)
 * giao khoảng của src: MLL_E_ALIAS, kể cả dùng chung descriptor hay hai view
 * xen kẽ. Copy luôn ngoài chỗ (out không được trùng src); không có tham số
 * inout. Alias vật lý là tiền điều kiện của bên gọi, kernel không phát hiện.
 *
 * Workspace: mll_copy_workspace luôn trả 0 cho mọi cặp descriptor; không
 * đọc trường nào, gọi được khi data == NULL kể cả descriptor NULL. mll_copy bỏ
 * qua ws và ws_bytes (mọi giá trị, kể cả NULL/0/lệch căn) và không bao giờ trả
 * MLL_E_WORKSPACE.
 *
 * Ghi: chỉ sau khi mọi kiểm và bước lập kế hoạch duyệt đã qua. Kernel ghi
 * đúng numel phần tử của out, mỗi phần tử đúng kích thước phần tử; byte đệm
 * ngoài view không bị chạm; src không bao giờ bị ghi. Mỗi phần tử độc lập, nên
 * kết quả tất định từng bit theo offset đã kiểm.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check trên out, rồi src -> status của nó (NULL: MLL_E_ARG;
 *    ndim ngoài 0..8 hoặc shape âm: MLL_E_SHAPE; stride âm: MLL_E_LAYOUT;
 *    mã dtype ngoài 1..8: MLL_E_DTYPE).
 * 2. src.dtype khác out.dtype: MLL_E_DTYPE.
 * 3. Shape: ndim khác nhau hoặc một chiều khác nhau: MLL_E_SHAPE.
 * 4. numel(out) = 0: MLL_OK, không đọc, không ghi.
 * 5. data NULL của descriptor không rỗng: MLL_E_ARG.
 * 6. mll_tensor_byte_range cho từng descriptor -> MLL_E_SHAPE nếu tràn.
 * 7. Khoảng byte của out giao src (kể cả trùng): MLL_E_ALIAS.
 * 8. Layout của out như trên: MLL_E_LAYOUT.
 * 9. Căn lề: data của out và src căn theo kích thước phần tử: MLL_E_LAYOUT.
 * 10. Lập kế hoạch duyệt (bỏ chiều 1, gộp chiều liền kề có kiểm phòng thủ);
 *     chạy. Phòng thủ sai trả MLL_E_INVARIANT trước byte ghi đầu tiên.
 * Mọi mã khác MLL_OK: out không đổi byte.
 *
 * Rủi ro đã xét (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Ghi một phần out rồi mới lỗi: bước 1-10 xong trước khi ghi; O(ndim). Mọi ca
 *   lỗi trong test đối chiếu byte trước/sau của out.
 * - Out chồng src làm nguồn bị ghi đè khi duyệt: bước 7 so khoảng byte bảo thủ;
 *   MLL_E_ALIAS; O(1).
 * - Out tự chồng khiến một phần tử bị ghi nhiều lần: bước 8 theo mục Layout;
 *   O(ndim log ndim) với ndim ≤ 8 (sắp tối đa 8 chiều).
 * - Tràn offset gây đọc/ghi ngoài vùng: bước 6 chặn reach nhân kích thước phần
 *   tử và địa chỉ cuối; vòng duyệt lùi về 0 đúng stride*chỉ số, không tràn.
 * - Ghi tràn đệm ngoài view: chỉ ghi đúng kích thước phần tử tại offset của phần
 *   tử; test sentinel trong đệm.
 * - Bool nguồn là byte khác 0/1: chuẩn hoá thành 1 khi ghi, như cast Quyết định
 *   (5); không phát hiện vi phạm tiền điều kiện bool {0,1}.
 * - Bộ đệm thật nhỏ hơn [lo,hi) mà descriptor khai: kernel không thấy được; bên
 *   gọi chịu trách nhiệm.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA,
 * không biến toàn cục hay biến static ghi được; không giữ con trỏ sau khi trả về.
 */
#ifndef MLL_G4_COPY_H
#define MLL_G4_COPY_H

#include "mll_common.h"

MLL_API size_t     mll_copy_workspace(const mll_tensor *out, const mll_tensor *src);
MLL_API mll_status mll_copy(const mll_tensor *out, const mll_tensor *src,
                            void *ws, size_t ws_bytes);

#endif /* MLL_G4_COPY_H */

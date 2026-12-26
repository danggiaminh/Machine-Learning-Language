/*
 * embedding.h: mll_embedding (out[i, :] = weight[idx[i], :]).
 * Không có chỉ số đệm (padding) hay chuẩn hoá max-norm.
 * Khung kiểm (thứ tự, layout, alias) lấy từ g2/masked_fill.h; ở đây chỉ ghi phần khác.
 *
 * Ngữ nghĩa
 * - weight có đúng 2 chiều [V, D]; out.shape == idx.shape + [D] (nối D vào cuối shape idx).
 *   idx được 0 chiều, khi đó out là [D]. Sai: MLL_E_SHAPE.
 * - Với mỗi vị trí i của idx (thứ tự hàng): out[i, :] = weight[idx[i], :]. Chép nguyên bit theo
 *   kích thước phần tử bằng kiểu số nguyên không dấu (không load/store số thực, NaN báo hiệu giữ
 *   nguyên); hàng có stride cuối của out và weight cùng bằng 1 thì chép một memcpy trên mẫu bit,
 *   kết quả từng bit như đường từng phần tử. Không có số học trên dữ liệu.
 * - numel(out) = 0: MLL_OK, không đọc, không ghi; data khi đó được là NULL.
 *
 * Dtype: weight và out cùng dtype, nhận f64, f32, bf16, f16, i64, i32, i8, bool; lệch: MLL_E_DTYPE.
 *   idx chỉ nhận i64 hoặc i32; i8, bool và dtype khác: MLL_E_DTYPE.
 *
 * D-0401 (dữ liệu lúc chạy vượt cận, lớp D): mọi idx phải thỏa 0 <= idx < V; vi phạm (kể cả V = 0
 *   mà idx không rỗng): MLL_E_INDEX. Kernel quét TOÀN BỘ idx trong một bước riêng TRƯỚC byte ghi
 *   đầu tiên: nếu chỉ kiểm từng phần tử lúc ghi, một idx xấu ở cuối sẽ để lại out đã ghi một phần,
 *   vi phạm bảo đảm "lỗi thì out không đổi byte". out không giao idx (bước 7) nên idx không đổi giữa
 *   bước quét và bước ghi. Bước 12 đọc lại idx đúng một lần qua con trỏ volatile và kiểm lại miền
 *   tại điểm dùng (mẫu bước 11/13 của g3/paged_kv_write.c thu nhỏ vào kernel không workspace):
 *   bên gọi vi phạm tiền điều kiện alias (out chung trang vật lý với idx) hay tiền điều kiện luồng
 *   (ghi đồng thời) đổi idx sau bước 10 thì giá trị ngoài miền → MLL_E_ALIAS_PHYS tại điểm đó,
 *   hàng hiện tại chưa ghi byte nào, không đọc ngoài weight; giá trị vẫn trong miền không phát
 *   hiện được (ghi theo giá trị đọc lại, được phép); khi hai tiền điều kiện đó giữ, giá trị đọc
 *   lại bằng giá trị bước 10 nên MLL_E_INDEX ở bước 10 thắng mọi MLL_E_ALIAS_PHYS. Phép nhân x * sw0 kiểm tràn trước khi dùng
 *   (x trong miền thì kết quả nằm trong khoảng byte của weight ở bước 6, không tràn được).
 *
 * Layout (stride theo phần tử): idx, weight nhận mọi stride >= 0, kể cả 0 và tự chồng (chỉ
 *   đọc), không cần liền kề. out: chiều dài > 1 có stride 0, hoặc tự chồng (điều kiện lồng nhau như
 *   mf_check_dst_layout của masked_fill.c): MLL_E_LAYOUT. data của out, idx, weight căn theo kích
 *   thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của out giao khoảng của idx hoặc weight (kể cả trùng): MLL_E_ALIAS.
 *   idx và weight được giao nhau (đều chỉ đọc). Alias vật lý (out chung trang vật lý với idx, ghi
 *   đồng thời) là vi phạm tiền điều kiện alias/luồng: kernel chỉ đối chiếu khoảng địa chỉ ảo ở bước 7; lưới an
 *   toàn ở bước 12 (mục trên) trả MLL_E_ALIAS_PHYS khi giá trị idx đọc lại ngoài miền.
 *
 * Workspace: mll_embedding_workspace luôn trả 0, không đọc trường nào; mll_embedding bỏ qua
 *   ws và ws_bytes.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: out, idx, weight theo thứ tự tham số → status lỗi.
 * 2. out.dtype != weight.dtype → MLL_E_DTYPE; idx.dtype không thuộc {i64, i32} → MLL_E_DTYPE.
 * 3. shape → MLL_E_SHAPE.
 * 4. numel(out) = 0 → MLL_OK, không đọc data.
 * 5. data NULL của descriptor không rỗng (out, idx, weight) → MLL_E_ARG.
 * 6. mll_tensor_byte_range tràn → MLL_E_SHAPE.
 * 7. out giao byte với idx hoặc weight → MLL_E_ALIAS.
 * 8. layout của out → MLL_E_LAYOUT.
 * 9. căn lề data của out, idx, weight → MLL_E_LAYOUT.
 * 10. quét toàn bộ idx: idx < 0 hoặc idx >= V → MLL_E_INDEX (D-0401), chưa ghi gì.
 * 11. lập kế hoạch duyệt; kiểm phòng thủ → MLL_E_INVARIANT, trước byte ghi đầu tiên.
 * 12. ghi; idx đọc lại kiểm miền tại điểm dùng → MLL_E_ALIAS_PHYS (chỉ khi tiền điều kiện
 *   alias/luồng bị phạm sau bước 10; xem mục D-0401).
 * Mọi lỗi trả trước bước 12 thì out, idx, weight không đổi byte. Lỗi MLL_E_ALIAS_PHYS ở
 * bước 12 là ngoại lệ ghi một phần như bước 13 của g3/paged_kv_write (runtime dừng theo X-0230):
 * mọi hàng đứng trước đã ghi đủ D phần tử; hàng lỗi và mọi hàng sau chưa ghi byte nào.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không biến toàn cục
 * hay static ghi được; không gọi BLAS hay hàm thư viện toán; -ffp-contract=off (cflags.txt).
 */
#ifndef MLL_G2_EMBEDDING_H
#define MLL_G2_EMBEDDING_H

#include "mll_common.h"

MLL_API size_t     mll_embedding_workspace(const mll_tensor *out, const mll_tensor *idx,
                                           const mll_tensor *weight);
MLL_API mll_status mll_embedding(const mll_tensor *out, const mll_tensor *idx,
                                 const mll_tensor *weight, void *ws, size_t ws_bytes);


/* Đường nhanh (mll_embedding_avx2, fast/avx2/embedding.c): cùng thứ tự kiểm,
 * gồm quét toàn bộ idx trước khi ghi; chỉ hàng out liên tục với weight
 * stride cuối 2/4 dùng gather/tmp vec8, memcpy liên tục và scalar còn lại
 * giữ nguyên văn của ref. Workspace vẫn 0. */
MLL_API size_t     mll_embedding_avx2_workspace(const mll_tensor *out, const mll_tensor *idx,
                                                const mll_tensor *weight);
MLL_API mll_status mll_embedding_avx2(const mll_tensor *out, const mll_tensor *idx,
                                     const mll_tensor *weight, void *ws, size_t ws_bytes);

#endif /* MLL_G2_EMBEDDING_H */

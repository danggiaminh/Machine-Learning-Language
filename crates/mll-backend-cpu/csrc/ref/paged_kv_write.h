/*
 * paged_kv_write.h: mll_paged_kv_write (ghi K, V của N token vào KV-cache phân trang qua bảng
 * trang).
 * Kernel không có số học.
 * Khung kiểm (thứ tự, layout, alias, căn lề) lấy từ ref/embedding.h; ở đây ghi đủ phần riêng.
 *
 * Tham số (DPS; ws cuối)
 * - kv_cache: inout [P, 2, T, Hkv, D], view một layer của pool; chiều 1: 0 là K, 1 là V. Stride
 *   theo phần tử, >= 0, tùy ý trong giới hạn layout ở dưới.
 * - k_new, v_new: [N, Hkv, D], chỉ đọc.
 * - block_table: i32 [B, M], chỉ đọc; -1 là sentinel chưa gán trang.
 * - tok_seq, tok_pos: i32 [N], chỉ đọc.
 *
 * Ngữ nghĩa: với mỗi token i (0 <= i < N): seq = tok_seq[i], pos = tok_pos[i],
 *   pg = block_table[seq][pos / T], slot = pos % T (pos >= 0, chia lấy phần nguyên);
 *   kv_cache[pg, 0, slot, :, :] = k_new[i, :, :]; kv_cache[pg, 1, slot, :, :] = v_new[i, :, :].
 * - Chép nguyên bit theo kích thước phần tử bằng kiểu số nguyên không dấu: không số học, không
 *   làm tròn, không qua f32; NaN báo hiệu và payload giữ nguyên.
 * - Byte của kv_cache ngoài các (pg, slot) được ghi không đổi.
 * - Miền (-1, ngoài [0, P)) chỉ kiểm ở mục block_table mà token trỏ tới.
 *   Kernel còn đọc mọi mục [B, M] ở bước 12b để bảo đảm mỗi trang được ghi chỉ có một mục; mục
 *   không trỏ vào trang được ghi (kể cả -1 và mục ngoài pool) không bị chối.
 * - numel(k_new) = 0 (N, Hkv hoặc D bằng 0): MLL_OK, không đọc data, không ghi, bỏ qua
 *   ws; chỉ sau khi cấu trúc qua hết bước 1-8 (descriptor, dtype, shape, data NULL, khoảng byte,
 *   alias, layout, căn lề). data NULL chỉ được ở tensor rỗng. Điều kiện là numel(k_new) (miền
 *   lặp), không phải numel(kv_cache). kv_cache rỗng (P = 0 hoặc T = 0) mà k_new không rỗng thì
 *   không có (pg, slot) hợp lệ nào: MLL_E_PAGE, không trả MLL_OK rồi bỏ âm thầm N token.
 *   Điều kiện này kiểm ở đầu bước 11, trước mọi chỉ số (tok_pos / T cần T >= 1), nên thắng
 *   MLL_E_INDEX.
 *
 * Dtype: kv_cache, k_new, v_new cùng dtype; lệch: MLL_E_DTYPE. block_table, tok_seq, tok_pos phải
 *   là i32; khác: MLL_E_DTYPE. dtype chung ngoài
 *   {f64, f32, bf16, f16}: MLL_E_UNSUPPORTED.
 *
 * MLL_E_INDEX (D-0401), với token i bất kỳ: giá trị dữ liệu chỉ số
 * ngoài khoảng.
 * - tok_seq[i] < 0 hoặc tok_seq[i] >= B (kể cả B = 0);
 * - tok_pos[i] < 0, hoặc tok_pos[i] / T >= M (kể cả M = 0).
 * MLL_E_PAGE (X-0240):
 * - kv_cache rỗng (P = 0 hoặc T = 0) mà numel(k_new) > 0, kiểm trước mọi chỉ số;
 * - mục block_table[seq][pos / T] đọc được < 0 (kể cả -1) hoặc >= P;
 * - hai token của cùng lời gọi ghi cùng (pg, slot), kể cả khi hai mục bảng trang khác nhau (cùng
 *   sequence hay khác sequence) trỏ cùng trang;
 * - bước 12b: một trang mà lời gọi này ghi được từ hai mục block_table trở lên
 *   trỏ tới (cùng hay khác sequence, kể cả mục không token nào dùng), hoặc block_table có chiều dài
 *   >= 2 với stride 0. Kiểm trên nội dung bảng lúc gọi: hai vị trí (sequence, khối) chung một trang
 *   thì lời gọi sau đè dữ liệu lời gọi trước. Trang không được ghi được có nhiều mục (ví dụ trang
 *   prefix chỉ đọc); bảng của paged.rs (mục chưa gán là -1) không bao giờ bị chối.
 * Thứ tự giữa hai mã: quét token tăng dần, trong
 * mỗi token theo thứ tự tok_seq, tok_pos, mục bảng trang, bitmap; token lỗi đầu tiên quyết định mã.
 * Khác paged_attention.h (ở đó MLL_E_INDEX luôn thắng vì quét hai lượt): ở đây một lượt đủ để đọc
 * mỗi chỉ số đúng một lần.
 * Mã trả về chỉ nêu lớp lỗi phát hiện trước; không chứng minh lớp kia vắng mặt (ví dụ MLL_E_INDEX
 * không chứng minh block_table đúng).
 * MLL_E_ALIAS_PHYS (X-0230): chỉ ở bước 13, xem mục "Bước 13" dưới.
 *
 * Layout:
 * - kv_cache (khi không rỗng): chiều dài > 1 có stride 0, hoặc tự chồng (điều kiện lồng nhau như
 *   em_check_dst_layout của embedding.c): MLL_E_LAYOUT.
 * - k_new, v_new, block_table, tok_seq, tok_pos: mọi stride >= 0, kể cả 0 và tự chồng (chỉ đọc).
 *   block_table stride 0 ở chiều dài >= 2 qua layout nhưng bị chối ở bước 12b (MLL_E_PAGE).
 * - data của cả 6 tensor căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias:
 * - Khoảng byte của kv_cache giao khoảng của k_new, v_new, block_table, tok_seq hoặc tok_pos (kể
 *   cả trùng): MLL_E_ALIAS (X-0231). Các input được giao nhau (đều chỉ đọc).
 * - need byte đầu của ws giao một trong 6 tensor:
 *   MLL_E_ALIAS. ws được ghi ở pre-pass, nên ws chồng chỉ số sẽ phá chỉ số, chồng k_new, v_new sẽ
 *   đổi input, chồng kv_cache sẽ đổi kv_cache khi trả lỗi.
 * - Alias vật lý: kernel chỉ so khoảng địa chỉ ảo. Pool ánh xạ hai lần qua memfd không hưởng
 *   miễn trừ của cast; runtime so khoảng file-offset trước mỗi lời gọi và báo X-0230.
 *
 * Workspace, khi numel(k_new) > 0: bm = ceil(P * T / 8); uv_off = bm làm tròn lên bội 8;
 *   need = 0 khi P * T = 0, ngược lại need = uv_off + 8 * N byte. [0, bm): bitmap một bit cho mỗi
 *   (pg, slot); bit u = pg * T + slot nằm ở byte u / 8, vị trí u % 8 tính từ bit thấp.
 *   [uv_off, need): mảng int64_t u[N], u[i] = pg * T + slot của token i, do bước 11 ghi; bước 12,
 *   13 chỉ đọc mảng này. Bước 12b dùng lại [0, ceil(P / 8)) (đã sạch sau bước 12) làm bitmap một
 *   bit mỗi trang; need không đổi.
 * - mll_paged_kv_write_workspace chỉ đọc dtype, ndim, shape, stride; không đọc data, gọi được khi
 *   data == NULL. Trả 0 khi: descriptor NULL, bước 1-3 không đạt, numel(k_new) = 0, P * T = 0, hoặc
 *   P * T hay need tràn int64_t (kernel trả MLL_E_UNSUPPORTED ở bước 10; đạt được, ví dụ k_new,
 *   v_new, tok_seq, tok_pos có N = 2^61 với stride 0).
 * - need > 0: ws NULL, ws_bytes < need, ws không căn MLL_WS_ALIGN, hoặc ws + need tràn uintptr_t:
 *   MLL_E_WORKSPACE. need = 0: bỏ qua ws, ws_bytes.
 * - Kernel tự xóa bitmap và ghi u[i] trước khi đọc; nội dung ws trước và sau lời gọi không có nghĩa.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp). Bước 1-12b là pre-pass: mọi đường lỗi nằm ở đây, trước byte
 * ghi đầu tiên vào kv_cache.
 * 1. Theo thứ tự tham số: descriptor NULL → MLL_E_ARG; chép descriptor vào bản chụp cục bộ rồi
 *    mll_tensor_check trên bản chụp → status. Từ đây kernel chỉ đọc bản chụp.
 * 2. kv_cache, k_new, v_new lệch dtype → MLL_E_DTYPE; chỉ số khác i32 → MLL_E_DTYPE; dtype chung
 *    ngoài 4 dtype số thực → MLL_E_UNSUPPORTED.
 * 3. shape → MLL_E_SHAPE.
 * 4. data NULL của tensor không rỗng → MLL_E_ARG, kể cả khi numel(k_new) = 0. Tensor rỗng (ví dụ
 *    kv_cache với P = 0 hoặc T = 0, block_table với B = 0 hoặc M = 0) được có data NULL.
 * 5. mll_tensor_byte_range tràn → MLL_E_SHAPE (6 tensor, theo thứ tự tham số).
 * 6. kv_cache giao byte với input → MLL_E_ALIAS.
 * 7. layout của kv_cache (khi không rỗng) → MLL_E_LAYOUT.
 * 8. căn lề data của 6 tensor → MLL_E_LAYOUT.
 * 9. numel(k_new) = 0 → MLL_OK, không đọc data, không ghi.
 * 10. need tràn → MLL_E_UNSUPPORTED; workspace →
 *     MLL_E_WORKSPACE; ws giao tensor → MLL_E_ALIAS.
 * 11. kv_cache rỗng (P * T = 0) → MLL_E_PAGE, chưa đọc chỉ số nào. Xóa bitmap; quét TOÀN BỘ N token
 *     theo thứ tự: tok_seq, tok_pos → MLL_E_INDEX; mục bảng trang, bitmap → MLL_E_PAGE; dừng ở
 *     token lỗi đầu tiên. Mỗi chỉ số đọc đúng một lần qua con trỏ volatile vào biến cục bộ; chính
 *     biến đó được kiểm rồi dùng để tính u[i].
 * 12. kiểm phòng thủ, trước byte ghi đầu tiên: đọc u[i] một lần, kiểm
 *     u[i] < P * T và bit của nó đang bật rồi xóa → MLL_E_INVARIANT.
 * 12b. chiều dài >= 2 của block_table có stride 0 → MLL_E_PAGE; không thì
 *     đánh dấu trang trong u[], quét mọi mục block_table: một trang được ghi có hai mục →
 *     MLL_E_PAGE. Chạy sau bước 11 nên lỗi theo token (MLL_E_INDEX, MLL_E_PAGE) thắng.
 * 13. ghi theo thứ tự token, chỉ dùng u[i]; không đọc lại chỉ số. Đường lỗi duy nhất:
 *     MLL_E_ALIAS_PHYS (mục dưới).
 * Kiểm phòng thủ ở bước 7, 11, 12, 12b, và đầu bước 13 (không đạt được khi mã kernel đúng và tiền
 * điều kiện luồng giữ) → MLL_E_INVARIANT, trước byte ghi đầu tiên. Mọi lỗi ở bước 1-12b thì 6
 * tensor không đổi byte; ws có thể đã bị ghi.
 *
 * Bước 13, phát hiện alias vật lý: u[i] đọc từ ws đúng một lần vào biến cục bộ; ngoài [0, P * T)
 * thì dừng ngay và trả MLL_E_ALIAS_PHYS (X-0230), không bỏ token rồi trả MLL_OK. Không đạt được
 * khi tiền điều kiện alias và luồng giữ (ws
 * chỉ do kernel ghi, không chung trang vật lý với tensor nào). Bên gọi vi phạm (ws chung trang vật lý
 * với kv_cache nên lần ghi của token trước đè u[i]; tác nhân khác ghi ws) thì: token 0..i-1 đã được
 * ghi, token i..N-1 không được ghi, không byte nào ngoài khoảng [lo, hi) của kv_cache bị ghi. Đây là
 * ngoại lệ ghi một phần mà header này ghi rõ,
 * cùng kiểu bước 10 của cast. u[i] bị đổi thành giá trị khác vẫn trong [0, P * T):
 * không phát hiện, ghi sai slot với MLL_OK, vẫn trong kv_cache.
 * Chỉ số bị đổi sau bước 11 (alias vật lý với kv_cache, ghi đồng thời) không ảnh hưởng offset ghi:
 * kết quả theo giá trị đọc ở bước 11.
 *
 * Phân tích hỏng (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Tràn số khi tính offset (span · elem so với INT64_MAX): offset quấn vòng thì ghi ra ngoài
 *   tensor. Bước 5 kiểm span · elem <= INT64_MAX và base + span · elem <= UINTPTR_MAX; mọi chỉ số
 *   đã kiểm trong shape nên mọi offset và mọi tổng con <= span - 1. MLL_E_SHAPE, chưa ghi; O(ndim);
 *   test: stride 2^62 → MLL_E_SHAPE.
 * - Tràn khi tính need (P * T, uv_off + 8 * N quấn vòng thành số nhỏ, ws thiếu, ghi ngoài ws): kiểm
 *   từng phép trước khi tính, _workspace và bước 10 dùng chung một hàm. MLL_E_UNSUPPORTED
 *   (_workspace trả 0), chưa ghi; O(1); test: N = 2^61, k_new, v_new, tok_seq, tok_pos stride 0.
 * - Ghi tràn do chỉ số xấu: mọi chỉ số đọc một lần (volatile) và kiểm miền trước khi dùng (bước
 *   11); vòng ghi chỉ dùng u[i] đã kiểm và kiểm lại. tok_seq, tok_pos → MLL_E_INDEX; mục bảng trang,
 *   kv_cache rỗng → MLL_E_PAGE; chưa ghi; O(N); test: tok_seq -1, B, INT32_MIN, tok_pos -1, M * T,
 *   INT32_MAX, B = 0, M = 0 → MLL_E_INDEX; mục -1, mục P, P = 0, T = 0 → MLL_E_PAGE.
 * - Ghi một phần rồi mới gặp lỗi: mọi đường lỗi do tham số ở pre-pass (bước 1-12); test: token xấu
 *   đặt cuối, kv_cache không đổi byte. Ngoại lệ duy nhất: MLL_E_ALIAS_PHYS ở bước 13 khi bên gọi vi
 *   phạm tiền điều kiện alias/luồng (mục trên); runtime không phục hồi được kv_cache từ mã này, dừng cả session
 *   (X-0230); chi phí một phép so mỗi token; test: memfd ánh xạ hai lần, ws chung trang
 *   vật lý với kv_cache, lần ghi token 0 đè u[1] → MLL_E_ALIAS_PHYS, slot của token 0 đã ghi, slot
 *   của token 1 không đổi.
 * - Hai token cùng (pg, slot) (ghi đè âm thầm, kết quả phụ thuộc thứ tự): bitmap; MLL_E_PAGE;
 *   O(P * T / 8) xóa + O(N); test: trùng trong một sequence, hai sequence trỏ cùng trang.
 * - Hai vị trí (sequence, khối) cùng một trang (bảng trang trùng): nếu không kiểm, lời gọi sau đè
 *   dữ liệu lời gọi trước, attention đọc sai, không có mã lỗi. Phòng: bước 12b, mỗi trang được
 *   ghi có đúng một mục; MLL_E_PAGE trước byte ghi đầu tiên, kv_cache không đổi; không tự phục hồi
 *   được (kernel không biết mục nào đúng), bên gọi sửa bảng rồi gọi lại. Chi phí O(N + B * M),
 *   không thêm ws.
 *   Test: bt [[0, 0]] ghi khối 0 → MLL_E_PAGE; bt [[0, 1, 0]] ghi khối 1 → MLL_OK; bt [[1], [1]]
 *   (hai sequence) → MLL_E_PAGE; bt stride 0 theo B với B = 2 → MLL_E_PAGE; -1 lặp → MLL_OK.
 * - kv_cache tự chồng (hai (pg, slot) khác nhau chung byte, bitmap không thấy): bước 7;
 *   MLL_E_LAYOUT; O(ndim^2); test: stride của P bằng stride của T.
 * - Chồng byte kv_cache với input, ws với tensor: bước 6, 10, so khoảng địa chỉ ảo, bảo thủ;
 *   MLL_E_ALIAS; O(1); test: k_new, block_table, tok_pos nằm trong khoảng kv_cache; ws trùng
 *   kv_cache, trùng tok_seq.
 * - Chỉ số đổi giữa quét và ghi (alias vật lý, ghi đồng thời): vòng ghi không đọc lại chỉ số nên
 *   offset ghi không đổi; MLL_OK theo giá trị đọc ở bước 11; chi phí 8 * N byte ws; test: memfd ánh
 *   xạ hai lần một trang, tok_pos nằm dưới kv_cache về vật lý: MLL_OK, kv_cache đúng theo chỉ số
 *   chụp trước lời gọi.
 * - ws bị ghi từ ngoài giữa bước 12 và 13 (vi phạm tiền điều kiện alias/luồng): kiểm lại ở bước 13, không ghi
 *   ngoài kv_cache; u[i] ngoài miền → MLL_E_ALIAS_PHYS; u[i] trong miền → có thể sai giá trị với
 *   MLL_OK; một phép so mỗi token.
 * - Descriptor bị đổi trong lúc gọi, hoặc nằm trong vùng kv_cache, ws được ghi: bản chụp ở bước
 *   1, mọi bước sau chỉ đọc bản chụp; 864 byte stack.
 * - numel(k_new) = 0 với descriptor hỏng: bước 1-8 chạy trước bước 9 nên trả mã lỗi, không MLL_OK;
 *   test: N = 0 và kv_cache không rỗng có data NULL → MLL_E_ARG.
 * - Số học suy giảm âm thầm: không có số học; chép bằng uint16_t, uint32_t, uint64_t; test: so bit
 *   cả 4 dtype, có NaN báo hiệu.
 * - Không phát hiện: hai block_table khác nhau (hai lời gọi, ví dụ hai layer chung pool) cùng trỏ
 *   một trang; bảng bị sửa giữa hai lời gọi để trang đang chứa dữ liệu được gán cho vị trí khác (kể
 *   cả gán lại đúng sau release); thuộc kế toán trang của runtime.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không biến toàn cục
 * hay static ghi được; không giữ con trỏ sau khi trả về; không gọi BLAS hay hàm thư viện toán;
 * -ffp-contract=off (cflags.txt).
 */
#ifndef MLL_G3_PAGED_KV_WRITE_H
#define MLL_G3_PAGED_KV_WRITE_H

#include "mll_common.h"

MLL_API size_t     mll_paged_kv_write_workspace(const mll_tensor *kv_cache,
                                                const mll_tensor *k_new,
                                                const mll_tensor *v_new,
                                                const mll_tensor *block_table,
                                                const mll_tensor *tok_seq,
                                                const mll_tensor *tok_pos);
MLL_API mll_status mll_paged_kv_write(const mll_tensor *kv_cache, const mll_tensor *k_new,
                                      const mll_tensor *v_new, const mll_tensor *block_table,
                                      const mll_tensor *tok_seq, const mll_tensor *tok_pos,
                                      void *ws, size_t ws_bytes);

#endif /* MLL_G3_PAGED_KV_WRITE_H */

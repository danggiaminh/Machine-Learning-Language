/*
 * paged_attention.h: mll_paged_attention (attention một truy vấn mỗi token, đọc K, V thẳng qua bảng
 * trang của KV-cache phân trang, có GQA).
 * Khung kiểm (bản chụp descriptor, layout, alias, căn lề, quét chỉ số trước byte ghi đầu tiên) lấy
 * từ ref/paged_kv_write.h; softmax (trừ max trước exp, max dừng ở NaN) lấy từ ref/softmax.h. Ở đây ghi
 * đủ phần riêng.
 * Tham chiếu bit là phép tính theo công thức dưới (bf16, f16 tính ở f32).
 *
 * Tham số (DPS; ws cuối)
 * - out: [N, Hq, D], ghi.
 * - q: [N, Hq, D], chỉ đọc.
 * - kv_cache: [P, 2, T, Hkv, D], chỉ đọc, view một layer của pool; chiều 1: 0 là K, 1 là V (cùng bố
 *   cục với mll_paged_kv_write).
 * - block_table: i32 [B, M], chỉ đọc; -1 là sentinel chưa gán trang.
 * - tok_seq, ctx_len: i32 [N], chỉ đọc.
 * - scale: hệ số của điểm (thường 1/sqrt(D)), dạng double.
 *
 * Ngữ nghĩa, với token i < N và đầu h < Hq: seq = tok_seq[i], L = ctx_len[i], G = Hq / Hkv,
 * g = h / G (chia lấy phần nguyên). Với j < L: pg_j = block_table[seq][j / T], sl_j = j % T,
 * K_j = kv_cache[pg_j, 0, sl_j, g, :], V_j = kv_cache[pg_j, 1, sl_j, g, :];
 * out[i, h, :] = Σ_j softmax_j(scale · <q[i, h, :], K_j>) · V_j. Kernel không tự áp mask nhân quả:
 * L do bên gọi đặt (token ở vị trí p của sequence dùng L = p + 1).
 *
 * Công thức. Kiểu tính: double cho f64; float cho f32, bf16, f16 (bf16, f16 nâng lên f32
 * chính xác bằng mll_bf16_to_f32/mll_f16_to_f32). sc = (float)scale (RNE, giữ f32); f64:
 * sc = scale. Mỗi phép một câu lệnh riêng, làm tròn đúng một lần (không FMA: -ffp-contract=off).
 * Mọi tổng bắt đầu từ +0 và cộng theo chỉ số tăng dần. Với mỗi (i, h):
 * 0. r_d = q[i, h, d], d = 0..D-1.
 * 1. Với j = 0..L-1: t = 0; với d = 0..D-1: p = r_d * K_j[d]; t = t + p. Rồi s_j = sc * t.
 * 2. m = s_0; với j = 1..L-1: s_j là NaN thì m = s_j và dừng vòng; ngược lại s_j > m thì m = s_j.
 * 3. z = 0; với j = 0..L-1: u = s_j - m; e_j = expf(u); z = z + e_j.
 * 4. Với d = 0..D-1: a_d = 0; với j = 0..L-1: w = e_j * V_j[d]; a_d = a_d + w. (Mã chạy j ở vòng
 *    ngoài, d ở vòng trong; mỗi a_d vẫn cộng theo j tăng dần nên bit không đổi.)
 * 5. Với d = 0..D-1: y = a_d / z; out[i, h, d] = y. bf16, f16: làm tròn RNE đúng một lần lúc ghi
 *    (mll_f32_to_bf16/mll_f32_to_f16).
 * (f64: exp thay expf.) Chia cho z một lần ở bước 5, không chuẩn hóa e_j trước.
 * Lý do: thứ tự phép cố định nên kết quả xác định theo bit, chỉ phụ thuộc libm (expf, exp). Trừ m
 * trước exp nên u_j <= 0 và e_j <= 1 khi m hữu hạn. e_j lưu trong ws (bước 3) thay vì tính lại; expf
 * tất định nên bit như cách tính lại của softmax.h.
 * Giá trị đặc biệt (theo IEEE, không chặn):
 * - NaN trong q[i, h, :] hoặc trong K_j làm s_j NaN: m = NaN, cả out[i, h, :] NaN.
 * - Có s_j = +inf (t tràn): m = +inf, u_j = NaN, z = NaN, cả out[i, h, :] NaN. Mọi s_j = -inf:
 *   m = -inf, u_j = NaN, cả out[i, h, :] NaN (như softmax.h).
 * - NaN ở V_j[d]: a_d = NaN (kể cả khi e_j = 0, vì 0 * NaN = NaN); chỉ cột d NaN.
 * - m hữu hạn thì z >= 1 (j đạt max có e_j = expf(0) = 1) và z <= L: không chia cho 0.
 * - L = 1, s_0 hữu hạn: e_0 = 1, z = 1, out[i, h, :] = V_0 (riêng -0 thành +0 vì 0 + (-0) = +0).
 * - Tràn trung gian: t, s_j tràn thành ±inf
 *   theo IEEE; a_d tràn khi Σ_j e_j |V_j[d]| vượt FLT_MAX (f32, bf16) hay DBL_MAX (f64), cho ±inf
 *   hoặc NaN (nếu chuẩn hóa trước khi cộng thì có thể không tràn). mll không scale trước.
 *   Với f16: V_j[d] nâng lên f32 chính xác
 *   (mll_f16_to_f32) nên |V_j[d]| <= 65504, và e_j <= 1 khi m hữu hạn, do đó
 *   |a_d| <= L * 65504 <= (2^31 - 1) * 65504 ≈ 1.4e14 << FLT_MAX (hay DBL_MAX): a_d không tràn
 *   ở bước 4. Nghĩa vụ chứng minh nằm ở ba chỗ: (1) biên |V| <= 65504 chỉ đúng vì V_j[d]
 *   được nâng từ f16 hữu hạn trước khi nhân (phép nhân e_j * V_j[d] chạy trong f32);
 *   (2) e_j <= 1 cần m hữu hạn (m = +inf hay NaN cho u_j NaN, e_j NaN, a_d NaN, không phải
 *   tràn có dấu); (3) L <= M * T <= INT32_MAX là bước 5. f16 vẫn tràn ở các chỗ khác: t và
 *   s_j (bước 1, tích chéo q·K trong f32 đã tràn ±inf theo IEEE), và khi ghi (mll_f32_to_f16
 *   bão hòa thành ±inf khi |y| > 65504), và z là tổng tối đa L phần tử mỗi cái <= 1 nên
 *   z <= L <= INT32_MAX < FLT_MAX, không tràn.
 * - numel(out) = 0 (N, Hq hoặc D bằng 0): MLL_OK, không đọc data, không ghi; data khi đó được là
 *   NULL. Điều kiện là numel(out); chỉ số khi đó
 *   không được kiểm (không đọc gì).
 *
 * Dtype: out, q, kv_cache cùng dtype; lệch: MLL_E_DTYPE. block_table, tok_seq, ctx_len phải là i32;
 *   khác: MLL_E_DTYPE. dtype chung ngoài
 *   {f64, f32, bf16, f16}: MLL_E_UNSUPPORTED.
 *
 * scale (MLL_E_ARG): với f32, bf16, f16, scale hữu
 *   hạn và |scale| > FLT_MAX trả MLL_E_ARG, kiểm trước phép đổi double -> float. NaN, ±inf hợp lệ
 *   (lan theo IEEE; scale NaN cho cả out NaN). f64: mọi scale hợp lệ. |scale| quá nhỏ, thành ±0 hay
 *   subnormal khi đổi sang float: không chặn (như scale_axpy).
 *
 * Shape (MLL_E_SHAPE): ndim lần lượt 3, 3, 5, 2, 1, 1; q.shape == out.shape; kv_cache.shape[1] == 2,
 *   kv_cache.shape[4] == D; Hkv = kv_cache.shape[3] >= 1
 *   (Hkv = 0 là MLL_E_SHAPE, không lấy dư cho 0) và Hq % Hkv == 0; tok_seq.shape[0] ==
 *   ctx_len.shape[0] == N. P, T, B, M >= 0, với M * T (tính bằng int64_t) <= INT32_MAX: ctx_len là
 *   i32 nên L <= INT32_MAX; vượt thì MLL_E_SHAPE, mã g1 dùng khi span · elem tràn, trả trước mọi truy
 *   cập bộ nhớ.
 *
 * MLL_E_INDEX (D-0401), với token i bất kỳ: giá trị dữ liệu chỉ số
 * ngoài khoảng.
 * - tok_seq[i] < 0 hoặc >= B (kể cả B = 0);
 * - ctx_len[i] < 1 hoặc > M * T (kể cả M = 0 hoặc T = 0).
 * MLL_E_PAGE (X-0240), chỉ cho mục bảng trang:
 * - mục block_table[seq][b] với b < ceil(L / T) mà < 0 (kể cả -1) hoặc >= P (kể cả P = 0).
 * Mục có b >= ceil(L / T) không được đọc, không được kiểm: -1 hay giá trị bất kỳ đều hợp lệ.
 * Thứ tự: MLL_E_INDEX thắng MLL_E_PAGE bất kể vị trí
 * token, vì lượt A (tok_seq, ctx_len của cả N token) chạy xong trước lượt B (mục bảng trang), xem
 * bước 13. Không phát hiện: hai mục trỏ cùng trang (cùng hay khác sequence); kernel chỉ đọc nên vẫn an
 * toàn bộ nhớ; thuộc kế toán trang của runtime.
 * Mã trả về chỉ nêu lớp lỗi phát hiện trước; không chứng minh lớp kia vắng mặt (ví dụ MLL_E_INDEX
 * không chứng minh block_table đúng).
 *
 * Layout:
 * - out (khi không rỗng): chiều dài > 1 có stride 0, hoặc tự chồng (điều kiện lồng nhau như
 *   pkw_check_dst_layout của paged_kv_write.c): MLL_E_LAYOUT.
 * - q, kv_cache, block_table, tok_seq, ctx_len: mọi stride >= 0, kể cả 0 và tự chồng (chỉ đọc).
 * - data của cả 6 tensor căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias:
 * - Khoảng byte của out giao khoảng của q, kv_cache, block_table, tok_seq hoặc ctx_len (kể cả trùng):
 *   MLL_E_ALIAS (X-0231). Các input được giao nhau (đều chỉ đọc).
 * - need byte đầu của ws giao một trong 6 tensor:
 *   MLL_E_ALIAS. ws được ghi ở bước 13 (bảng chỉ số) và bước 14 (xen với lần ghi out): chồng input
 *   sẽ đổi input (kể cả chỉ số), chồng out sẽ đổi điểm và chỉ số đang dùng.
 * - Alias vật lý: kernel chỉ so khoảng địa chỉ ảo. Pool ánh xạ hai lần qua memfd không hưởng
 *   miễn trừ của cast; runtime so khoảng file-offset trước mỗi lời gọi và báo X-0230. Lưới an
 *   toàn bộ nhớ trong kernel: bước 13-14 dưới đây.
 *
 * Workspace: need = (M * T + D) * sizeof(acc) + 8 * N + 4 * B + 4 * B * M byte; acc là double
 *   với f64, float với f32, bf16, f16. Theo thứ tự:
 *   - (M * T + D) phần tử acc: [0, M * T) chứa s_j rồi e_j (j < L <= M * T); [M * T, M * T + D) chứa
 *     r_d (bước 0-1) rồi a_d (bước 4-5). M * T là cận trên của L vì _workspace không đọc ctx_len.
 *   - tk: 2 * N phần tử int32_t, tk[2i] = seq, tk[2i + 1] = L của token i (bước 13 ghi).
 *   - nbm: B phần tử int32_t, nbm[s] = max ceil(L / T) trên các token có seq = s (0 nếu không có).
 *   - pc: B * M phần tử int32_t, pc[s * M + b] = trang của mục block_table[s][b], chỉ với b < nbm[s].
 *   Mọi offset là bội 4 nên tk, nbm, pc căn int32_t.
 * - mll_paged_attention_workspace chỉ đọc dtype, ndim, shape, stride; không đọc data, gọi được khi
 *   data == NULL; không nhận scale. Trả 0 khi: descriptor NULL, bước 1-3
 *   hoặc 5 không đạt (kể cả M * T > INT32_MAX), numel(out) = 0, hoặc need tràn int64_t (kernel trả
 *   MLL_E_UNSUPPORTED ở bước 12; đạt được với descriptor qua được bước 8, ví dụ block_table
 *   [2^40, 2^31 - 1] stride [0, 0] với T = 1, vì input được có stride 0).
 * - need > 0 (luôn đúng khi out không rỗng): ws NULL, ws_bytes < need, ws không căn MLL_WS_ALIGN,
 *   hoặc ws + need tràn uintptr_t: MLL_E_WORKSPACE. Byte của ws từ need trở đi không bị chạm.
 * - Kernel ghi ws trước khi đọc; nội dung ws trước và sau lời gọi không có nghĩa.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. Theo thứ tự tham số: descriptor NULL → MLL_E_ARG; chép descriptor vào bản chụp cục bộ rồi
 *    mll_tensor_check trên bản chụp → status. Từ đây kernel chỉ đọc bản chụp.
 * 2. out, q, kv_cache lệch dtype → MLL_E_DTYPE; chỉ số khác i32 → MLL_E_DTYPE.
 * 3. dtype chung ngoài 4 dtype số thực → MLL_E_UNSUPPORTED.
 * 4. scale theo mục trên → MLL_E_ARG.
 * 5. shape, kể cả M * T > INT32_MAX → MLL_E_SHAPE.
 * 6. numel(out) = 0 → MLL_OK, không đọc data.
 * 7. data NULL của tensor không rỗng → MLL_E_ARG. kv_cache rỗng (P = 0 hoặc T = 0) và block_table
 *    rỗng (B = 0 hoặc M = 0) được có data NULL; khi đó bước 13 trả lỗi ở token đầu tiên: T = 0,
 *    B = 0, M = 0 → MLL_E_INDEX (lượt A: M * T = 0 nên mọi ctx_len ngoài miền; B = 0 nên mọi tok_seq
 *    ngoài miền); P = 0 với tok_seq, ctx_len hợp lệ → MLL_E_PAGE (lượt B). Khác paged_kv_write
 *    (T = 0 → MLL_E_PAGE trước mọi chỉ số, vì tok_pos / T cần T >= 1): lượt A ở đây không chia cho T
 *    trước khi kiểm ctx_len; phép (L - 1) / T chỉ chạy khi 1 <= L <= M * T, nên T >= 1.
 * 8. mll_tensor_byte_range tràn → MLL_E_SHAPE (6 tensor, theo thứ tự tham số).
 * 9. out giao byte với input → MLL_E_ALIAS.
 * 10. layout của out → MLL_E_LAYOUT.
 * 11. căn lề data của 6 tensor → MLL_E_LAYOUT.
 * 12. need tràn int64_t → MLL_E_UNSUPPORTED;
 *     workspace → MLL_E_WORKSPACE; ws giao tensor → MLL_E_ALIAS.
 * 13. pre-pass, mỗi chỉ số đọc đúng một lần qua con trỏ volatile vào biến cục bộ, chính biến đó được
 *     kiểm rồi chép vào ws. Lượt A, N token theo thứ tự: tok_seq, rồi ctx_len, ngoài miền →
 *     MLL_E_INDEX ở token lỗi đầu tiên; ghi tk, nbm. Lượt B, hàng s tăng dần: mọi mục b < nbm[s] →
 *     MLL_E_PAGE; ghi pc. Lượt B chỉ chạy khi lượt A qua hết N token, nên khi có cả hai loại lỗi thì
 *     trả MLL_E_INDEX; mục ngoài ctx của mọi token không
 *     được đọc.
 * 14. tính và ghi, token tăng dần, trong mỗi token đầu tăng dần; chỉ đọc tk, pc của ws, không đọc lại
 *     tok_seq, ctx_len, block_table; đường lỗi duy nhất: MLL_E_ALIAS_PHYS (mục Bước 14).
 * Kiểm phòng thủ ở bước 10 và 13 (bước 13 kiểm lại bất biến của bước 2, 3, 5, 6, 12 và số học của
 * nb; không đạt được khi mã kernel đúng) → MLL_E_INVARIANT, luôn trước byte ghi đầu tiên. Mọi lỗi ở
 * bước 1-13 thì 6 tensor không đổi byte; ws có thể đã bị ghi (bước 13). Lỗi ở bước 14
 * (MLL_E_ALIAS_PHYS): ghi một phần, xem mục Bước 14.
 *
 * Bước 14, phát hiện alias vật lý (như bước 13 của
 * paged_kv_write.h): (seq, L) đọc từ tk, trang đọc từ pc, mỗi lần đọc qua con trỏ volatile vào
 * biến cục bộ; giá trị ngoài miền của bước 13 thì dừng ngay và trả MLL_E_ALIAS_PHYS (X-0230), không
 * bỏ token hay (i, h) rồi trả MLL_OK. Không đạt được khi tiền điều kiện alias và luồng giữ (ws chỉ do kernel ghi,
 * không chung trang vật lý với tensor nào). Bên gọi vi phạm (out chung trang vật lý với ws, tác nhân
 * khác ghi ws) thì: mọi (i, h) đứng trước theo thứ tự ghi đã được ghi đủ D phần tử (giá trị không
 * được hứa: lần ghi ws sau đó có thể đổi chúng qua trang vật lý chung); (i, h) đang xét và mọi (i, h)
 * sau không được ghi (trang đọc ở lượt 1 và lượt 4, out chỉ ghi ở lượt 5); không byte nào ngoài
 * khoảng [lo, hi) của out và need byte đầu của ws bị ghi, không byte nào ngoài khoảng của 6 tensor và
 * ws bị đọc. Đây là ngoại lệ ghi một phần được ghi rõ ở header này, cùng kiểu bước 10 của cast.
 * Runtime dừng cả session (X-0230), nên phần đã ghi không đến tay người dùng. Giá trị bị đổi mà vẫn
 * trong miền: không phát hiện, có thể sai giá trị với MLL_OK. Chỉ số bị đổi sau bước 13 (out chung trang vật lý với block_table,
 * tok_seq, ctx_len; ghi đồng thời) không ảnh hưởng: kết quả theo giá trị đọc ở bước 13. Đây không
 * phải miễn trừ kiểu cast: pool không dựa vào nhánh này.
 *
 * Phân tích hỏng (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Tràn số khi tính offset (span · elem so với INT64_MAX): offset quấn vòng thì đọc hay ghi ngoài
 *   tensor. Bước 8 kiểm span · elem <= INT64_MAX và base + span · elem <= UINTPTR_MAX cho 6 tensor;
 *   mọi chỉ số dùng đều đã nằm trong shape nên mọi offset và mọi tổng con <= span - 1. MLL_E_SHAPE,
 *   chưa ghi; O(ndim); test: stride 2^62 ở q với N = 2 → MLL_E_SHAPE.
 * - M * T vượt i32 (L là i32 nên slot từ 2^31 trở đi không bao giờ dùng; ws của s_j phình theo
 *   M * T): bước 5, M * T tính bằng int64_t sau khi kiểm tràn; MLL_E_SHAPE, chưa đọc gì; O(1); test:
 *   block_table [1, 2^62] stride [0, 0] → MLL_E_SHAPE; M * T = 2^31 → MLL_E_SHAPE; M * T = 2^31 - 1
 *   qua bước 5.
 * - Tràn khi tính need (một phép quấn vòng thành số nhỏ, ws thiếu, ghi ngoài ws): kiểm từng phép
 *   trước khi tính, _workspace và bước 12 dùng chung một hàm. MLL_E_UNSUPPORTED (_workspace trả 0),
 *   chưa ghi; O(1); test: block_table [2^40, 2^31 - 1] stride [0, 0], T = 1.
 * - Đọc ngoài tensor do chỉ số xấu: mọi chỉ số đọc một lần (volatile) và kiểm miền trước khi dùng
 *   (bước 13); bước 14 chỉ dùng bản chép trong ws và kiểm lại miền (mục Bước 14). tok_seq, ctx_len
 *   → MLL_E_INDEX; mục bảng trang → MLL_E_PAGE; chưa ghi; O(N + B + Σ nbm); test: tok_seq -1, B,
 *   INT32_MIN, INT32_MAX và
 *   ctx_len 0, -1, M * T + 1, INT32_MIN, INT32_MAX → MLL_E_INDEX; T = 0, B = 0, M = 0 → MLL_E_INDEX;
 *   mục -1, P, INT32_MIN, INT32_MAX trong ctx và P = 0 → MLL_E_PAGE; mục xấu ở token 0 cùng ctx_len xấu
 *   ở token cuối → MLL_E_INDEX.
 * - Đọc mục ngoài ctx (rác hoặc -1 ở b >= nbm[s]): vòng b dừng ở nbm[s] <= M; không đọc; test: mục
 *   ngoài ctx nằm trên trang PROT_NONE, gọi phải trả MLL_OK.
 * - Ghi một phần rồi mới gặp chỉ số xấu: mọi đường lỗi do tham số ở bước 1-13, trước byte ghi đầu
 *   tiên; test: token xấu đặt cuối, out không đổi byte. Ngoại lệ duy nhất: MLL_E_ALIAS_PHYS ở bước 14
 *   khi bên gọi vi phạm tiền điều kiện alias/luồng (mục Bước 14); runtime dừng cả session (X-0230); chi phí một
 *   nhánh kiểm mỗi (i, h); test: memfd ánh xạ hai lần, ws chung trang vật lý với out, lần ghi out của
 *   token 0 đè tk (seq của token 1) hoặc pc (trang của token 1) bằng giá trị ngoài miền →
 *   MLL_E_ALIAS_PHYS, out của token 0 đã ghi, out của token 1 không đổi byte.
 * - Chỉ số đổi giữa quét và dùng (alias vật lý, ghi đồng thời): bước 14 không đọc lại chỉ số nên
 *   không ảnh hưởng; MLL_OK, out theo chỉ số đọc ở bước 13; chi phí 8 * N + 4 * B + 4 * B * M byte
 *   ws; test: memfd ánh xạ hai lần, block_table nằm dưới out về vật lý, lần ghi out đầu đè mục của
 *   token sau: MLL_OK, out của token sau đúng theo bảng trang trước lời gọi.
 * - ws bị ghi từ ngoài giữa bước 13 và 14 (vi phạm tiền điều kiện alias/luồng): kiểm lại ở bước 14, không đọc
 *   ngoài tensor, không ghi ngoài out và ws; giá trị ngoài miền → MLL_E_ALIAS_PHYS; trong miền → có
 *   thể sai giá trị với MLL_OK; một phép kiểm miền mỗi lần đọc tk, pc.
 * - Ghi ws ngoài need byte: j < L <= M * T và d < D; tk chỉ số < 2 * N, nbm < B, pc < B * M; L, seq
 *   kiểm ở bước 14 (nên b < nb <= M), trang kiểm ở bước 14; test: ws_bytes lớn hơn need, byte từ need
 *   trở đi không đổi.
 * - Chồng byte out với input, ws với tensor: bước 9, 12, so khoảng địa chỉ ảo, bảo thủ; MLL_E_ALIAS;
 *   O(1); test: out trùng q, out trong kv_cache, out chồng một phần ctx_len; ws trùng out, kv_cache.
 * - out tự chồng (hai (i, h, d) chung byte): bước 10; MLL_E_LAYOUT; O(ndim^2); test: stride của Hq
 *   bằng 0, stride của Hq bằng stride của D.
 * - Descriptor bị đổi trong lúc gọi, hoặc nằm trong vùng out, ws được ghi: bản chụp ở bước 1, mọi bước
 *   sau chỉ đọc bản chụp; 864 byte stack.
 * - Chia số nguyên cho 0: Hq % Hkv và Hq / Hkv chỉ sau Hkv >= 1 (bước 5); j / T và (L - 1) / T chỉ sau
 *   1 <= L <= M * T (nên T >= 1). Mọi số chia >= 1, số bị chia >= 0: không có INT_MIN / -1.
 * - Số học suy giảm âm thầm: đổi scale ra float ngoài miền bị chặn ở bước 4 (MLL_E_ARG); không FMA,
 *   không excess precision (-ffp-contract=off, mỗi phép một câu lệnh, #error khi fast-math hoặc
 *   FLT_EVAL_METHOD != 0); bf16, f16 làm tròn đúng một lần lúc ghi; thứ tự cộng cố định; ctx_len i32
 *   nâng lên int64_t trước khi so, không có số học i32; tràn a_d gần FLT_MAX theo IEEE như mục Giá
 *   trị đặc biệt. Test: so bit với tham chiếu mll (expf, exp của libm), bf16 và f16 tính ở f32, ca
 *   V = 3e38 cho +inf.
 * - Không phát hiện: hai mục trỏ cùng trang; ws bị ghi từ ngoài mà giá trị vẫn trong miền; K, V hay q bị đổi
 *   giữa chừng (chỉ sai giá trị); thuộc runtime.
 *
 * Đường nhanh (mll_paged_attention_avx2, fast/paged_attention.c): cùng chữ ký, thứ tự kiểm, mã
 *   lỗi và ws (dùng chung mll_paged_attention_workspace). f32 có q, K, V, out liền theo D tính bằng
 *   AVX2/FMA: thứ tự cộng khác và exp là đa thức, nên so với ref theo dung sai, không so bit. Hàng có
 *   max điểm hoặc a_d không hữu hạn (NaN, ±inf) và mọi dtype hay stride khác chạy đúng thân của ref,
 *   nên trùng bit kể cả NaN. e_j có
 *   u_j trong [-103,97; -87,34) lấy bằng exp(-87,34) (khoảng 1.2e-38) thay cho số subnormal.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không biến toàn cục hay
 * static ghi được; không giữ con trỏ sau khi trả về; không BLAS; chỉ gọi libm (expf, exp), link bằng
 * -lm; -ffp-contract=off (cflags.txt).
 */
#ifndef MLL_G3_PAGED_ATTENTION_H
#define MLL_G3_PAGED_ATTENTION_H

#include "mll_common.h"

MLL_API size_t     mll_paged_attention_workspace(const mll_tensor *out, const mll_tensor *q,
                                                 const mll_tensor *kv_cache,
                                                 const mll_tensor *block_table,
                                                 const mll_tensor *tok_seq,
                                                 const mll_tensor *ctx_len);
MLL_API mll_status mll_paged_attention(const mll_tensor *out, const mll_tensor *q,
                                       const mll_tensor *kv_cache, const mll_tensor *block_table,
                                       const mll_tensor *tok_seq, const mll_tensor *ctx_len,
                                       double scale, void *ws, size_t ws_bytes);
MLL_API mll_status mll_paged_attention_avx2(const mll_tensor *out, const mll_tensor *q,
                                            const mll_tensor *kv_cache,
                                            const mll_tensor *block_table,
                                            const mll_tensor *tok_seq, const mll_tensor *ctx_len,
                                            double scale, void *ws, size_t ws_bytes);

#endif /* MLL_G3_PAGED_ATTENTION_H */

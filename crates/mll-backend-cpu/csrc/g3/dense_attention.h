/*
 * dense_attention.h: mll_dense_attention (attention dày đặc có causal mask cho train,
 * forward).
 *
 * Tham số (DPS; ws cuối)
 * - out: shape = batch đã broadcast nối với [L, D] (xem Hình dạng), ghi.
 * - q: [B..., L, D] hoặc [L, D] khi không có chiều batch (xem Hình dạng).
 * - k, v: [B..., S, D] với cùng batch đã broadcast như q (xem Hình dạng).
 * - scale: hệ số nhân điểm, dạng double. Người gọi train truyền
 *   1/sqrt(D); kernel không tự đặt mặc định.
 * - is_causal: 0 = không mask nhân quả; khác 0 = áp mask nhân quả
 *   (vị trí query i chỉ nhìn j <= i và j < S, căn góc trên-trái khi key dài hơn query).
 *
 * Hình dạng
 * - Mọi tensor phải có ndim >= 2; ndim 0/1 -> MLL_E_SHAPE.
 * - Hai chiều cuối của q là [L, D]; của k, v là [S, D]. D phải bằng nhau;
 *   L, S là kích thước hai chiều cuối tương ứng.
 * - Các chiều batch (mọi chiều trừ hai chiều cuối) của q và k/v được
 *   broadcast căn phải: chiều vắng mặt coi như 1, hai chiều hợp
 *   lệ khi bằng nhau hoặc một bên bằng 1. out phải có ndim bằng
 *   max(ndim(q), ndim(k)) và shape bằng đúng batch đã broadcast nối với
 *   [L, D]; sai -> MLL_E_SHAPE. Kernel không tự suy shape out.
 * - k.ndim phải bằng v.ndim và k.shape phải bằng v.shape; sai ->
 *   MLL_E_SHAPE.
 * - numel(out) = 0 (một chiều batch, L hoặc D bằng 0): MLL_OK ở bước
 *   shape-no-data như các kernel g2/g3 khác; nhưng khi chỉ S = 0 mà
 *   numel(out) > 0 thì xem Ngữ nghĩa (hàng không có khóa hợp lệ cho ra 0).
 *
 * Dtype: out, q, k, v cùng một dtype; lệch -> MLL_E_DTYPE. Chỉ nhận
 * f64, f32, bf16, f16; dtype chung ngoài bốn kiểu này ->
 * MLL_E_UNSUPPORTED ngay sau bước khớp dtype.
 *
 * scale (MLL_E_ARG): với f32, bf16, f16, scale hữu hạn và
 * |scale| > FLT_MAX trả MLL_E_ARG, kiểm trước phép đổi double -> float.
 * NaN, ±inf hợp lệ (lan truyền theo IEEE). f64: mọi scale hợp lệ.
 *
 * Ngữ nghĩa, với mỗi lát batch đã broadcast, hàng truy vấn i (0 <= i < L),
 * đầu d (0 <= d < D): khóa j được nhìn khi is_causal == 0, hoặc khi
 * j <= i nếu is_causal != 0 (căn góc trên-trái).
 *   s_j = scale * <q[i,:], k[j,:]>   với mọi khóa được nhìn j
 *   out[i,:] = Σ_j softmax_j(s) * v[j,:]
 *   Mask causal căn góc trên-trái: query i nhìn các khóa j <= i bị giới hạn
 *   bởi S, kể cả khi S > L (query 0 chỉ thấy khóa 0) và khi S < L (mọi
 *   query từ S-1 trở đi thấy toàn bộ khóa).
 * Công thức (như paged_attention.h trừ mask nhân quả và q nhiều
 * token): kiểu tính double cho f64; float cho f32, bf16, f16 (bf16, f16
 * nâng chính xác lên f32). sc = (float)scale (RNE, giữ f32); f64: sc =
 * scale. Mỗi phép một câu lệnh riêng, làm tròn đúng một lần (không FMA).
 * 1. Với mỗi j được nhìn theo thứ tự tăng dần: t = 0; với d tăng dần:
 *    p = q[i,d] * k[j,d]; t = t + p. s_j = sc * t. Chỉ số j bị mask không
 *    được tính điểm (không đọc k/v của chúng, kể cả khi chúng chứa NaN).
 * 2. m = s_j đầu tiên được nhìn; với j tiếp theo: s_j là NaN thì m = NaN
 *    và dừng vòng max; ngược lại s_j > m thì m = s_j.
 * 3. Một vòng duy nhất theo j tăng dần gộp bước z và PV: đặt a_d = 0 (+0)
 *    cho mọi d và z = 0; với mỗi j được nhìn tính lại điểm như bước 1 —
 *    lần tính dot thứ hai và cuối cho cặp (i, j) — rồi e_j = exp(s_j - m)
 *    duy nhất một lần cho cặp đó; z = z + e_j theo thứ tự j tăng; đồng
 *    thời với mọi d: w = e_j * v[j,d]; a_d = a_d + w. Bộ cộng a_d đặt ngay
 *    trong hàng out[i,:] với f32/f64 (out đã cấm alias input ở bước kiểm
 *    và lượt này không có đường lỗi nào). Với bf16/f16, hàng out lưu
 *    2-byte làm tròn khi ghi nên không đặt bộ cộng f32 vào đó: dùng tile
 *    ngăn xếp cố định 64 phần tử theo d (khai báo mảng cố định, không
 *    cấp phát động và không dùng biến mảng thay đổi kích thước lúc chạy),
 *    gộp lượt z vào tile đầu và lặp tile theo d; mỗi
 *    tile tính lại dot/exp một lần cho tile đó (D = 64 một lần như
 *    f32/f64; D > 64 là ceil(D/64) lần ở lượt PV). Mọi cột đều ghi kể cả
 *    khi z là NaN (vòng thống nhất, không bỏ qua PV).
 * 4. Với mỗi d: r_d = a_d / z; ghi out[i,d] = r_d một lượt cuối (f32/f64:
 *    chia ngay trên hàng out). bf16, f16 làm tròn RNE đúng một lần khi
 *    ghi. Thứ tự cộng giữ nguyên như khi d là vòng ngoài nên bit-identical:
 *    dot cộng theo d tăng từ +0, z cộng theo j tăng, mỗi a_d cộng đúng
 *    theo j tăng từ +0.0. NaN ở khóa được nhìn nhiễm mọi a_d qua e_j =
 *    NaN ở đúng j đó rồi lan tiếp; NaN chỉ ở v[j,d0] chỉ nhiễm cột d0.
 * Giá trị đặc biệt:
 * - Hàng không có khóa được nhìn (chỉ xảy ra khi S = 0): out[i,:] = +0
 *   từng phần tử. Đây là hành vi có chủ ý khác hội tụ của softmax trên
 *   hàng rỗng (giống paged_attention: hàng bị che hết ra 0.0).
 * - NaN ở q/k của khóa được nhìn làm s_j NaN kéo theo cả hàng out NaN
 *   cho cột liên quan qua z/a_d như softmax.h/paged_attention.h. NaN chỉ
 *   ở khóa bị mask không ảnh hưởng.
 * - Mọi s_j được nhìn đều -inf: m = -inf, s_j - m = NaN, cả hàng NaN
 *   (như softmax.h hàng toàn -inf).
 * - numel(out) = 0: MLL_OK ở bước shape, không đọc data.
 *
 * Layout:
 * - q, k, v: mọi stride >= 0, kể cả 0 và tự chồng (chỉ đọc). Stride của
 *   chiều batch bằng 1 được broadcast bất kể stride lưu ở chiều đó.
 * - out: chiều dài > 1 có stride 0, hoặc tự chồng theo điều kiện lồng
 *   nhau của binary.h trên toàn bộ (batch..., L, D): MLL_E_LAYOUT.
 * - data của mọi tensor căn theo kích thước phần tử của dtype chung;
 *   sai: MLL_E_LAYOUT.
 *
 * Alias:
 * - Khoảng byte của out giao khoảng của q, k hoặc v (kể cả trùng):
 *   MLL_E_ALIAS. Các input được giao nhau (đều chỉ đọc).
 *   Hai view xen kẽ có khoảng giao nhau cũng là alias (bảo thủ).
 *
 * Workspace: mll_dense_attention_workspace luôn trả 0 cho mọi mô
 * tả; không đọc trường nào, gọi được khi data == NULL kể cả descriptor
 * NULL. mll_dense_attention bỏ qua ws và ws_bytes (không bao giờ trả
 * MLL_E_WORKSPACE). Workspace vẫn 0 vì kernel không lưu điểm/e theo khóa:
 * vòng ở bước 3 tiêu thụ e_j ngay cho mọi d (hay tile hiện tại) nên không
 * cần mảng s_j/e_j; bộ cộng nằm trong hàng out (f32/f64) hoặc tile ngăn
 * xếp cố định 64 phần tử (bf16/f16), không dùng ws.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. Theo thứ tự tham số out, q, k, v: chép descriptor vào bản chụp cục
 *    bộ rồi mll_tensor_check trên bản chụp -> status (NULL ARG; ndim
 *    ngoài 0..8 hoặc shape âm SHAPE; stride âm LAYOUT; mã dtype sai
 *    DTYPE). Từ đây kernel chỉ đọc bản chụp.
 * 2. out, q, k, v lệch dtype -> MLL_E_DTYPE.
 * 3. dtype chung ngoài {f64, f32, bf16, f16} -> MLL_E_UNSUPPORTED.
 * 4. scale theo mục trên -> MLL_E_ARG.
 * 5. ndim < 2 ở bất kỳ tensor nào, k.shape != v.shape, batch không
 *    broadcast được, D lệch nhau, hoặc out.ndim/shape khác kỳ vọng ->
 *    MLL_E_SHAPE.
 * 6. numel(out) = 0 -> MLL_OK, không đọc data.
 * 7. data NULL của tensor được truy cập -> MLL_E_ARG. Ngoại lệ S = 0:
 *    q, k, v đều được NULL vì không khóa nào được nhìn và hàng ghi +0
 *    không đọc chúng; out vẫn bắt buộc có data khi numel(out) > 0.
 *    Với data = 0 của q/k/v khi S = 0, các bước 8-11 nhất quán: khoảng
 *    byte của tensor rỗng là [0,0), không giao alias, và căn lề của
 *    con trỏ 0 là 0 nên không báo LAYOUT.
 * 8. mll_tensor_byte_range tràn -> MLL_E_SHAPE (out, q, k, v theo thứ tự).
 * 9. Khoảng byte của out giao q/k/v -> MLL_E_ALIAS.
 * 10. layout của out -> MLL_E_LAYOUT.
 * 11. căn lề data của out, q, k, v -> MLL_E_LAYOUT.
 * 12. Các kiểm phòng thủ trong bước 5 (lập kế hoạch hình dạng/batch) và
 *     bước 10 (layout của out) trả MLL_E_INVARIANT khi bất biến nội bộ
 *     sai; không có lượt quét duyệt riêng. Mọi kiểm này nằm trước byte
 *     ghi đầu tiên.
 * Mọi lỗi ở bước 1-12: out và các input không đổi byte.
 *
 * Rủi ro đã xét (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Ghi một phần out rồi mới lỗi: mọi kiểm ở bước 1-12 xong trước khi ghi;
 *   test đối chiếu byte trước/sau ở mọi ca lỗi.
 * - Đọc khóa bị mask chứa NaN/poison: bước tính điểm chỉ đọc j được nhìn;
 *   test đặt NaN ở khóa tương lai và poison ngoài view.
 * - Hàng không có khóa được nhìn chia cho z = 0: xử lý riêng ở bước ghi
 *   (out = +0), không chia.
 * - Tràn offset do stride lớn: bước 8 chặn reach * elem và địa chỉ cuối;
 *   vòng duyệt lùi về 0 trừ đúng phần đã cộng, không tạo con trỏ ngoài vùng.
 * - Out tự chồng: bước 10 theo điều kiện ở mục Layout trên toàn bộ chiều của out.
 * - Bộ đệm thật nhỏ hơn [lo,hi): bên gọi chịu trách nhiệm như mọi kernel.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không
 * VLA, không biến toàn cục hay biến static ghi được; chỉ gọi libm
 * (expf, exp), link bằng -lm như softmax.h.
 */
#ifndef MLL_G3_DENSE_ATTENTION_H
#define MLL_G3_DENSE_ATTENTION_H

#include "mll_common.h"

MLL_API size_t     mll_dense_attention_workspace(const mll_tensor *out, const mll_tensor *q,
                                                 const mll_tensor *k, const mll_tensor *v);
MLL_API mll_status mll_dense_attention(const mll_tensor *out, const mll_tensor *q,
                                       const mll_tensor *k, const mll_tensor *v, double scale,
                                       int32_t is_causal, void *ws, size_t ws_bytes);

/*
 * Đường nhanh (mll_dense_attention_avx2, fast/avx2/dense_attention.c)
 * ------------------------------------------------------------------
 * Cùng hợp đồng như phần trên (shape, dtype, scale, layout, alias, thứ tự
 * kiểm bước 1-11 và mã lỗi), cùng ngữ nghĩa toán học: mỗi lát batch, hàng
 * truy vấn i vẫn chỉ nhìn j <= i khi is_causal != 0 và j < S; khóa bị mask
 * không bao giờ được đọc (kể cả khi chứa NaN); hàng không có khóa được
 * nhìn (chỉ khi S = 0) vẫn ghi +0. Khác ref ở thân tính và ở workspace:
 *
 * - Thân blocked + online softmax: theo khối Q Lb hàng x khối KV Sb khóa
 *   (mặc định Lb = 64, Sb = 64 đặt tên hằng số ở đầu file fast; không có
 *   cơ chế chọn khối động). Mỗi hàng giữ m[i], l[i], acc[i][D] trong ws;
 *   mỗi khối: GEMM-1 scores = scale * Q_blk @ K_blk^T qua mll_matmul sẵn
 *   có (descriptor lát dựng trên stack; mll_matmul luôn bắt đầu từ zero
 *   nên scale nhân trong ws sau GEMM), cập nhật m_new/corr (corr = 1 khi
 *   m không đổi thì bỏ nhân acc; m tăng hữu hạn thì acc và l cùng nhân
 *   corr = exp(m cũ - m mới)), exp scores trong ws, l += rowsum;
 *   GEMM-2 tmp = P_blk @ V_blk qua mll_matmul (beta = 0 + zero-fill nội
 *   bộ) rồi cộng tmp vào acc bằng vòng scalar Lb x D. Kết thúc chia
 *   acc/l một lượt cuối (l = 0 khi S = 0 thì ghi +0 như ref). Exp dùng
 *   expf/exp scalar của libm (không vector hoá).
 * - Thứ tự cộng khác ref (GEMM của OpenBLAS cộng theo thứ tự của nó,
 *   rescale online nhân acc theo từng khối) nên kết quả so theo dung sai
 *   thay vì so bit như ref. Các hàng rơi về scalar dự phòng
 *   (dưới) vẫn bit-identical với ref trên hàng đó.
 * - Cắt khối causal: khối khóa thỏa kb + kn <= qb là full; kb >= qb + Lb
 *   thì dừng toàn khối Q (không đọc K/V của khối đó); khối chồng chéo
 *   (gồm khối chéo) không qua GEMM mà cập nhật scalar từng hàng với
 *   khóa bị mask bị loại khỏi khoảng duyệt — tương đương đặt -inf cho ô
 *   bị mask trước rowmax vì mọi phép tính của ô đó bị bỏ qua.
 * - Đường scalar dự phòng dùng đúng thân scalar của ref (chép nguyên văn,
 *   đổi tiền tố) ở mức khối/hàng, không bao giờ đổi mã trạng thái so
 *   với ref: (a) bf16/f16 chạy trọn thân scalar như ref (load
 *   nâng f32 như da_load); (b) khối chồng chéo causal cần mask từng
 *   phần tử và khối mép/qn-kn nhỏ hơn cỡ khối tính điểm scalar từng
 *   hàng như thân scalar của ref; (c) layout lát ngoài tập cblas mà mll_matmul nhận
 *   (stride lát không thuộc hàng-chính/cột-chính, hoặc ld/M/N/K vượt
 *   int 32 bit của cblas) thì toàn lát đi scalar; (d) hàng có score NaN
 *   hay -inf ở khóa được nhìn: online softmax không mô phỏng đúng trường hợp
 *   này nên cả hàng được tính lại trọn bằng thân scalar và ghi đè toàn bộ
 *   hàng out (acc trong ws của hàng bị bỏ; out[row] bị ghi đè trọn bởi
 *   thân scalar kể cả khi phát hiện ở khối KV muộn).
 * - Biên online softmax: m[i] đang -inf (chưa có khóa nào) thì bỏ corr vì
 *   acc/l còn là 0. Khóa có score -inf đưa hàng về thân scalar như (d), để
 *   trọng số 0 nhân V inf hay NaN cho NaN như ref. Hàng mà mọi khóa được nhìn đều -inf (S > 0) vẫn cho ra
 *   NaN cả hàng như ref (acc = 0, l = 0, chia 0/0 ở lượt cuối).
 * - Workspace: mll_dense_attention_avx2_workspace trả
 *     need = align64(Lblk*Sblk*acc + Lblk*D*acc + Lblk*D*acc + 2*Lblk*acc)
 *   với Lblk = min(64, L), Sblk = min(64, S), acc = sizeof kiểu tính của
 *   dtype đích (double với f64, float với f32/bf16/f16); theo thứ tự
 *   đoạn scores [Lblk*Sblk], tmp [Lblk*D], acc [Lblk*D], m [Lblk],
 *   l [Lblk]. Chỉ đọc dtype/shape/stride/ndim của descriptor (qua bước
 *   1-5 như ref với scale = 0), không đọc data, gọi được khi data ==
 *   NULL kể cả descriptor NULL (trả 0). Trả 0 khi mô tả sẽ bị từ chối,
 *   numel(out) = 0, hoặc need tràn (từng phép nhân/cộng kiểm trước khi
 *   tính kiểu pa_need; kernel trả MLL_E_UNSUPPORTED). Ở shape thật
 *   (numel(out) > 0) need > 0 kể cả khi S = 0. Kernel kiểm workspace ở
 *   bước 12 ngay sau bước 11: need tràn -> MLL_E_UNSUPPORTED; ws NULL,
 *   ws_bytes < need, ws không căn MLL_WS_ALIGN (64) hoặc ws + need tràn
 *   uintptr_t -> MLL_E_WORKSPACE; need byte đầu của ws giao khoảng byte
 *   của out/q/k/v -> MLL_E_ALIAS. Byte của ws từ need trở đi không bị
 *   chạm; nội dung ws trước/sau lời gọi không có nghĩa. Ref vẫn trả
 *   workspace 0 cho mọi mô tả như phần trên.
 */
MLL_API size_t     mll_dense_attention_avx2_workspace(const mll_tensor *out, const mll_tensor *q,
                                                    const mll_tensor *k, const mll_tensor *v);
MLL_API mll_status mll_dense_attention_avx2(const mll_tensor *out, const mll_tensor *q,
                                            const mll_tensor *k, const mll_tensor *v,
                                            double scale, int32_t is_causal, void *ws,
                                            size_t ws_bytes);

#endif /* MLL_G3_DENSE_ATTENTION_H */

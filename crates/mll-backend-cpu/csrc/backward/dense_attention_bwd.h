/*
 * dense_attention_bwd.h: mll_dense_attention_backward (gradient của
 * attention dày đặc có causal mask theo q, k, v).
 *
 * Tham số (DPS; ws cuối)
 * - grad_out: cùng shape như đầu ra của forward (batch đã broadcast nối
 *   với [L, D]); chỉ đọc.
 * - grad_q, grad_k, grad_v: output ghi-mới cùng shape/dtype như q, k, v
 *   tương ứng (không broadcast thêm ở phía ghi; đóng góp từ các lát
 *   batch đã broadcast được cộng dồn về đúng ô gốc).
 * - scale và is_causal: cùng ngữ nghĩa như forward (ref/dense_attention.h).
 *
 * Hình dạng (như forward):
 * - Mọi tensor phải có ndim >= 2.
 * - Hai chiều cuối của q là [L, D]; của k, v là [S, D]; D phải bằng nhau.
 * - Các chiều batch của q và k/v được broadcast căn phải. grad_out
 *   phải có ndim bằng max(ndim(q), ndim(k)) và shape bằng batch đã
 *   broadcast nối với [L, D]. k.shape phải bằng v.shape.
 * - numel(grad_out) = 0 (một chiều batch, L hoặc D bằng 0): MLL_OK ở bước
 *   shape-no-data như forward, không ghi gì ngoại trừ zero-fill các
 *   gradient của tham số có phần tử nhưng không được lát nào chạm tới
 *   (xem Ngữ nghĩa). Khi chỉ S = 0 mà numel(grad_out) > 0: mọi gradient
 *   được ghi +0 (không khóa nào được nhìn).
 *
 * Dtype: mọi tensor (grad_out, grad_q, grad_k, grad_v, q, k, v) cùng một
 * dtype; lệch -> MLL_E_DTYPE. Chỉ nhận f64, f32, bf16, f16; ngoài bốn
 * kiểu này -> MLL_E_UNSUPPORTED ngay sau bước khớp dtype.
 *
 * scale (MLL_E_ARG như forward): với f32, bf16, f16, scale hữu hạn và
 * |scale| > FLT_MAX trả MLL_E_ARG. NaN, ±inf hợp lệ. f64: mọi scale hợp lệ.
 *
 * Ngữ nghĩa, với mỗi lát batch đã broadcast, hàng truy vấn i, khóa j
 * được nhìn (causal như forward: is_causal != 0 thì j <= i và j < S):
 *   s_j = scale * <q[i,:], k[j,:]>;  p_j = softmax_j(s)  (m = max, exp/s)
 *   delta_i = Σ_d grad_out[i,d] * out[i,d]              (out dựng lại trong hàng như forward; API không nhận out của forward)
 *   ds_j = p_j * (δ_j - delta_i),  δ_j = Σ_d grad_out[i,d] * v[j,d]
 *   grad_v[j,d] += p_j * grad_out[i,d]
 *   grad_k[j,d] += ds_j * scale * q[i,d]
 *   grad_q[i,d]  = Σ_j ds_j * scale * k[j,d]            (theo thứ tự j tăng dần)
 * Cộng dồn grad_k/grad_v qua các hàng truy vấn i và qua các lát batch
 * broadcast vào đúng ô gốc, ở kiểu tính, theo thứ tự: lát batch theo
 * thứ tự hàng của batch đã broadcast, trong lát theo i tăng dần rồi j
 * tăng dần. Mỗi ô của grad_q nhận đúng một đóng góp mỗi lát chạm tới
 * nó; khi q có chiều batch bằng 1 được broadcast tới nhiều lát của k,
 * đóng góp của các lát đó cộng dồn vào cùng ô gốc của grad_q ở kiểu
 * tính theo cùng thứ tự trên (lát, rồi i, rồi d), không làm tròn giữa
 * các lát: với bf16/f16 qua accumulator f32 (xem Workspace) rồi làm
 * tròn RNE về dtype lưu đúng một lần cho mỗi ô khi ghi.
 * Công thức (như forward): kiểu tính double cho f64; float cho
 * f32, bf16, f16 (bf16/f16 nâng chính xác lên f32). sc = (float)scale
 * (RNE) cho f32-kind; f64: sc = scale. Mỗi phép một câu lệnh riêng, làm
 * tròn đúng một lần (không FMA). Điểm và softmax theo hàng tính một
 * lượt như bản một-vòng của forward: mỗi (i, j) đúng một dot và một
 * exp; s_j/e_j được cache trong workspace theo hàng và p_j/ds_j suy
 * từ cache đó thay vì tính lại dot/exp. Workspace gồm hai accumulator
 * grad_k/grad_v theo offset vật lý, đoạn cache theo hàng, và với
 * bf16/f16 thêm accumulator grad_q (xem Workspace).
 * Giá trị đặc biệt như forward:
 * - Hàng không có khóa được nhìn (S = 0, hoặc causal với i < 0 không xảy
 *   ra): đóng góp của hàng đó bằng 0 ở mọi gradient (grad_out của hàng
 *   không lan đi đâu) (S=0 cho grad_q = 0).
 * - NaN ở q/k của khóa được nhìn làm cả hàng softmax NaN kéo theo
 *   gradient của hàng đó NaN như autograd; NaN chỉ ở khóa bị mask không
 *   ảnh hưởng các hàng không nhìn nó (nhưng các hàng nhìn nó vẫn NaN).
 * - Mọi s_j được nhìn đều -inf: như forward, hàng ra NaN; gradient của
 *   hàng đó NaN theo IEEE qua ds suy từ cache.
 * - numel(grad_out) = 0: không đóng góp nào vào grad_q (grad_q có phần
 *   tử thì ghi +0); grad_k/grad_v ghi +0 toàn bộ khi chúng có phần tử
 *   (tổng trên tập rỗng).
 *
 * Layout:
 * - q, k, v, grad_out: mọi stride >= 0, kể cả 0 và tự chồng (chỉ đọc).
 *   Stride của chiều batch bằng 1 được broadcast bất kể stride lưu.
 * - grad_q, grad_k, grad_v: chiều kích thước > 1 có stride 0, hoặc tự
 *   chồng theo điều kiện lồng nhau trên toàn bộ shape của chúng:
 *   MLL_E_LAYOUT.
 * - data của mọi tensor căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias:
 * - Khoảng byte của bất kỳ gradient nào không giao khoảng của grad_out,
 *   q, k, v hay của gradient còn lại: MLL_E_ALIAS. Phần ws dùng cho
 *   accumulator giao bất kỳ tensor nào: MLL_E_ALIAS ở bước kiểm ws.
 * - Các đầu vào chỉ đọc được giao nhau.
 *
 * Workspace: các đoạn sau, theo đúng thứ tự trong ws, mỗi đoạn
 *   ở kiểu tính và làm tròn lên bội MLL_WS_ALIGN:
 *   1. accumulator grad_k, lập chỉ mục theo offset vật lý trong bộ đệm
 *      của k, cấp theo span lưu của k;
 *   2. accumulator grad_v, như trên theo v;
 *   3. cache theo hàng gồm S phần tử s_j/e_j (điểm đã scale rồi mũ,
 *      đúng một dot và một exp cho mỗi (i, j); ở kiểu tính kể cả với
 *      bf16/f16, không hạ xuống 2 byte);
 *   4. D phần tử bộ cộng a_d dựng lại out[i,:] cho delta (sau đó dùng
 *      lại làm bộ cộng grad_q của hàng);
 *   5. chỉ với bf16/f16: accumulator f32 của grad_q, lập chỉ mục theo
 *      offset vật lý trong bộ đệm của chính grad_q, cấp theo span lưu
 *      của grad_q. Với f32/f64 đoạn này rỗng và need giữ như
 *      cũ: grad_q được zero-fill rồi cộng dồn thẳng trên bộ đệm của nó
 *      (load/store f32/f64 chính xác nên không làm tròn thêm).
 *   Need là tổng các đoạn. Tràn span hay bất kỳ phép nhân/cộng đoạn
 *   nào -> hàm thuần trả 0, kernel trả MLL_E_UNSUPPORTED ở bước kiểm ws.
 *   Hàm thuần tính đúng need này khi mô tả hợp lệ ở các bước
 *   dtype/scale/shape/layout-ghi; mô tả bị từ chối trả 0.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. Chụp cả bảy descriptor rồi mll_tensor_check theo thứ tự tham số
 *    grad_q, grad_k, grad_v, grad_out, q, k, v (NULL: MLL_E_ARG; ndim
 *    ngoài 0..8 hoặc shape âm: MLL_E_SHAPE; stride âm: MLL_E_LAYOUT;
 *    mã dtype sai: MLL_E_DTYPE).
 * 2. Mọi tensor lệch dtype so với grad_q -> MLL_E_DTYPE.
 * 3. dtype chung ngoài {f64, f32, bf16, f16} -> MLL_E_UNSUPPORTED.
 * 4. scale theo mục trên -> MLL_E_ARG.
 * 5. ndim < 2 ở bất kỳ tensor nào, k.shape != v.shape, batch không
 *    broadcast được, D lệch nhau, hoặc grad_out/grad_q/grad_k/grad_v
 *    khác shape kỳ vọng -> MLL_E_SHAPE.
 * 6. numel(grad_out) = 0: vẫn phải zero-fill grad_k/grad_v toàn +0 bằng
 *    accumulator rồi ghi thẳng (và grad_q có phần tử nhưng không lát
 *    nào chạm tới thì cũng +0; với bf16/f16 cũng qua accumulator của
 *    nó) sau khi qua các bước 7-12 tương ứng; không đọc data của
 *    grad_out/q/k/v ở nhánh này.
 * 7. data NULL của tensor được truy cập ở nhánh hiện tại (grad_out/q/k/v
 *    chỉ khi có lát được đọc; ba gradient khi chúng có phần tử và sẽ
 *    được ghi/zero-fill) -> MLL_E_ARG.
 * 8. mll_tensor_byte_range tràn -> MLL_E_SHAPE.
 * 9. alias output-vs-input và output-vs-output -> MLL_E_ALIAS.
 * 10. layout ghi của ba gradient -> MLL_E_LAYOUT.
 * 11. căn lề data của mọi tensor được truy cập -> MLL_E_LAYOUT.
 * 12. ws thiếu/lệch căn -> MLL_E_WORKSPACE (thắng ALIAS-ws); tràn
 *     segment -> MLL_E_UNSUPPORTED trước WORKSPACE; ws giao tensor ->
 *     MLL_E_ALIAS.
 * 13. Ghi: zero hai accumulator grad_k/grad_v; f32/f64 zero grad_q toàn
 *     bộ (khi có phần tử), bf16/f16 thay vào đó zero accumulator grad_q;
 *     duyệt lát/hàng cộng dồn; cuối cùng ghi grad_k/grad_v bằng cách
 *     duyệt chỉ số logic của chúng, đọc accumulator tại offset vật lý
 *     của k/v tương ứng và ghi tại offset của grad_k/grad_v; với
 *     bf16/f16 thêm bước hẹp accumulator grad_q sang grad_q (RNE) đúng
 *     một lần cho mọi ô logic, kể cả ô không lát nào chạm tới (+0).
 *     Mọi lỗi trước bước 13 thì không output nào đổi byte.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không
 * VLA, không biến toàn cục hay static ghi được; chỉ gọi libm (expf,
 * exp), link bằng -lm như forward.
 */
#ifndef MLL_G6_DENSE_ATTENTION_BWD_H
#define MLL_G6_DENSE_ATTENTION_BWD_H

#include "mll_common.h"

MLL_API size_t mll_dense_attention_backward_workspace(const mll_tensor *grad_q,
                                                      const mll_tensor *grad_k,
                                                      const mll_tensor *grad_v,
                                                      const mll_tensor *grad_out,
                                                      const mll_tensor *q,
                                                      const mll_tensor *k,
                                                      const mll_tensor *v);
MLL_API mll_status mll_dense_attention_backward(const mll_tensor *grad_q,
                                                const mll_tensor *grad_k,
                                                const mll_tensor *grad_v,
                                                const mll_tensor *grad_out,
                                                const mll_tensor *q, const mll_tensor *k,
                                                const mll_tensor *v, double scale,
                                                int32_t is_causal, void *ws, size_t ws_bytes);

/*
 * Đường nhanh (mll_dense_attention_backward_avx2,
 * fast/dense_attention_backward.c)
 *
 * - Chữ ký và tham số như ref. Workspace tối thiểu là need của ref (thân
 *   vector dùng bố cục f32 của ref), nhưng _avx2_workspace trả nhiều hơn: với
 *   f32, S >= 1, D >= 1 và mô tả hợp lệ ở bước 1-5 là need + 7 * row, row =
 *   đoạn cache S + đoạn D (mỗi đoạn làm tròn lên bội MLL_WS_ALIGN); ngoài
 *   phạm vi đó, hoặc khi phép cộng tràn, đúng need của ref. Phần sau need chỉ
 *   để gom tới 8 hàng truy vấn (kết quả trùng bit khi gom và không gom); kernel
 *   chỉ ghi vào đó tới trước tensor đầu tiên nằm sau need, nên gặp tensor thì
 *   gom ít hàng hơn, không trả lỗi (mã trạng thái như ref).
 * - Cổng: đường vector chỉ chạy khi bảy bản chụp qua mọi bước kiểm 1-12 của
 *   ref (chép nguyên văn, nên chỉ chặt hơn ref) và thuộc phạm vi: dtype f32,
 *   cả bảy tensor có phần tử, stride chiều cuối của q, k, v, grad_out, grad_q
 *   bằng 1. Mọi trường hợp khác (mô tả lỗi, bf16/f16/f64, tensor rỗng, layout
 *   khác) gọi thẳng mll_dense_attention_backward trên các bản chụp: mã trạng
 *   thái, thứ tự kiểm và byte ghi là của ref (bf16/f16 vẫn tính ở f32).
 * - Thân vector: thuật toán theo hàng của ref (một dot Q·K và một expf mỗi
 *   (i, j), m theo khuôn NaN dừng vòng, dựng lại out để lấy delta, cộng dồn
 *   grad_k/grad_v theo offset vật lý của k/v), dot và axpy theo d bằng
 *   AVX2+FMA. Thứ tự cộng và làm tròn khác ref nên so theo dung sai,
 *   không so bit; NaN/inf lan như ref.
 * - Gradient không hữu hạn: khi grad_q, grad_k hay grad_v có NaN hoặc inf, cả
 *   lời gọi chạy lại bằng ref trong cùng ws (need tối thiểu đã là need của
 *   ref), nên mọi phần tử trùng bit với ref, kể cả dấu và payload của NaN.
 *   Ngoại lệ: đầu vào hữu hạn mà chỉ tổng dở dang của ref bị tràn.
 * - Không gọi BLAS (không cần chốt OpenBLAS), chỉ libm; một luồng; không cấp
 *   phát động.
 * - Hỏng thế nào / phòng: cổng lỏng hơn ref sẽ cho kết quả ở chỗ ref báo
 *   lỗi; phòng bằng chép nguyên văn các bước 1-12 và chỉ thêm điều kiện.
 *   Đọc/ghi ngoài vùng: mọi offset nằm trong byte-range đã kiểm và trong
 *   span của acc_k/acc_v. Ghi đè tensor bằng hàng đệm sau need: chặn bằng
 *   cách cắt phần ws dùng được trước tensor đó. Test: so hai lane (causal, nhiều
 *   head, L khác S, D lẻ, stride, NaN/inf) và so mã trạng thái với ref.
 */
MLL_API size_t mll_dense_attention_backward_avx2_workspace(const mll_tensor *grad_q,
                                                           const mll_tensor *grad_k,
                                                           const mll_tensor *grad_v,
                                                           const mll_tensor *grad_out,
                                                           const mll_tensor *q,
                                                           const mll_tensor *k,
                                                           const mll_tensor *v);
MLL_API mll_status mll_dense_attention_backward_avx2(const mll_tensor *grad_q,
                                                     const mll_tensor *grad_k,
                                                     const mll_tensor *grad_v,
                                                     const mll_tensor *grad_out,
                                                     const mll_tensor *q, const mll_tensor *k,
                                                     const mll_tensor *v, double scale,
                                                     int32_t is_causal, void *ws,
                                                     size_t ws_bytes);

#endif /* MLL_G6_DENSE_ATTENTION_BWD_H */

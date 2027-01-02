/*
 * matmul.h: out = a @ b, gọi cblas của OpenBLAS.
 *
 * Phạm vi
 * - Chuẩn hoá 1D: a 1 chiều [K] thành hàng [1,K], b 1 chiều
 *   [K] thành cột [K,1]; sau phép nhân bỏ chiều đã thêm khỏi out
 *   ([K]@[K] -> [], [K]@[K,N] -> [N], [M,K]@[K] -> [M]).
 * - Với ndim >= 2: hai chiều cuối là ma trận [M,K] @ [K,N]; các chiều còn
 *   lại là batch, broadcast căn phải. out.shape phải bằng đúng
 *   batch đã broadcast cộng các chiều ma trận chưa bị loại ở trên, nếu
 *   không: MLL_E_SHAPE. Kernel không tự suy shape out.
 * - a hoặc b 0 chiều: MLL_E_SHAPE.
 * - Mỗi lát batch đã broadcast đi qua đúng một lời gọi GEMM 2D
 *   với cùng trans/ld của lát; thứ tự cộng trong một lát giữ như đường 2D.
 *   Lát có M == 1 hoặc N == 1 gọi GEMV thay GEMM (mục gemv dưới).
 * - dtype: out, a, b cùng một dtype (không tự đổi); khác nhau: MLL_E_DTYPE.
 *   f32: cblas_sgemm, tính và cộng dồn f32. f64: cblas_dgemm, tính và cộng dồn f64.
 *   bf16, f16: a, b đổi chính xác sang f32 vào ws, cblas_sgemm cộng dồn f32 vào
 *   bộ đệm f32 trong ws, rồi làm tròn RNE về dtype lưu một lần, lúc ghi out.
 *   i64, i32, i8, bool: MLL_E_UNSUPPORTED (cblas không có gemm số nguyên; backend CPU
 *   chưa làm).
 * - batch_numel = 0, hoặc M = 0, hoặc N = 0: MLL_OK, không đọc, không ghi.
 *   K = 0: mọi phần tử out = +0; a, b không được đọc.
 *   Ca K = 0 với batch vẫn ghi +0 cho mọi lát có phần tử.
 *
 * Layout (stride theo phần tử). Kernel không chép sang ws;
 * layout ngoài các dạng dưới trả MLL_E_LAYOUT (planner chèn copy trước khi gọi).
 * Kiểm layout áp trên lát 2D đã chuẩn hoá ở mọi lát batch (hai stride
 * cuối của a/b; với vec thì stride duy nhất cho chiều còn lại). Các chiều
 * batch của out còn phải thỏa điều kiện reach không tự chồng (sắp theo stride
 * tăng dần, mỗi stride lớn hơn tổng stride * (kích thước - 1) của các chiều
 * đứng trước) trên toàn bộ (batch, M, N) đã chuẩn hoá.
 * - a, b (R hàng, C cột, stride (s0, s1)) nhận một trong hai dạng:
 *     hàng-chính: (C == 1 hoặc s1 == 1) và (R == 1 hoặc s0 >= C): CblasNoTrans, ld = s0;
 *     cột-chính:  (R == 1 hoặc s0 == 1) và (C == 1 hoặc s1 >= R): CblasTrans, ld = s1.
 *   Nhờ vậy view chuyển vị đi thẳng vào cblas, không chép.
 *   Stride 0 ở chiều dài hơn 1 (broadcast) không có dạng cblas tương ứng: MLL_E_LAYOUT.
 * - out nhận hàng-chính hoặc cột-chính của lát (đối xứng qua chuyển vị):
 *     hàng-chính: (N == 1 hoặc stride[1] == 1) và (M == 1 hoặc stride[0] >= N);
 *     cột-chính:  (M == 1 hoặc stride[0] == 1) và (N == 1 hoặc stride[1] >= M).
 *   Nhờ vậy view chuyển vị của out đi thẳng vào cblas, không qua
 *   copy ngược của planner. Hàng-chính được ưu tiên khi cả hai cùng thỏa.
 *   Cả hai dạng đều loại stride 0 ở chiều dài hơn 1 của out. Với
 *   f32/f64, lát cột-chính gọi cblas với CblasColMajor tính thẳng C (M, N giữ
 *   nguyên, cả hai cờ Trans lật so với thứ tự RowMajor, lda/ldb giữ nguyên,
 *   ldc là stride của chiều N); theo đẳng thức hoán đổi chuẩn của cblas đây
 *   đúng là lời gọi RowMajor tính C^T = B^T·A^T với (N, M, B, A) trên cùng các
 *   buffer. Với bf16/f16, cblas vẫn tính vào bộ đệm f32 hàng-chính trong ws
 *   rồi narrow thẳng sang out cột-chính khi ghi.
 *   K = 0 ghi +0 tôn trọng layout cột (ghi theo hàng của lát C^T).
 *   Lưu ý thứ tự cộng: trong một lát, mỗi số hạng tích a[i][k]·b[k][j] và chiều
 *   co K giữ nguyên ở cả hai thứ tự, nhưng thứ tự cộng của OpenBLAS có thể
 *   khác giữa đường RowMajor và ColMajor ở mức tử vi BLAS (phân lát, vector
 *   hoá). Sai lệch nằm trong chặn sai số phần tử K·2^-23·(|a||b|) (f32), chặn
 *   này không phụ thuộc thứ tự cộng; không đổi một bit số học nào theo chiều co
 *   K trên giấy.
 * - data của tensor được truy cập phải căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 * - cblas của libopenblas.so.0 dùng int 32 bit: M, N, K, hoặc ld (với f32, f64) lớn hơn
 *   INT32_MAX: MLL_E_UNSUPPORTED (không ép kiểu cụt âm thầm).
 *
 * Alias: byte của out giao byte của a hoặc b (kiểm bảo thủ theo khoảng): MLL_E_ALIAS.
 *   a và b được giao nhau (cả hai chỉ đọc).
 *   Phần ws được dùng giao out, a hoặc b: MLL_E_ALIAS.
 *
 * Workspace. mll_matmul_workspace chỉ đọc dtype, ndim, shape, stride; không đọc data,
 * gọi được khi data == NULL.
 * - f32, f64, hoặc khi M, N, K có số 0: 0 byte; khi đó ws bị bỏ qua (được là NULL).
 * - bf16, f16 với M, N, K > 0: ba đoạn f32 liền [M*K], [K*N], [M*N], mỗi đoạn làm tròn
 *   lên bội MLL_WS_ALIGN byte; tổng là bội của 64.
 * - Mô tả mà kernel sẽ từ chối: trả 0 (mll_matmul trả mã lỗi tương ứng).
 * - ws NULL, ws_bytes nhỏ hơn mức trên, hoặc ws không căn MLL_WS_ALIGN: MLL_E_WORKSPACE.
 *
 * NaN, inf: kernel không đổi chế độ làm tròn, không bật flush-to-zero. Kỳ vọng theo
 * IEEE 754: out[i][j] là NaN khi hàng i của a hoặc cột j của b có NaN, khi
 * có tích inf nhân 0, hoặc khi tổng gặp cả +inf và -inf. Kỳ vọng này dựa vào việc cblas không
 * bỏ qua số hạng bằng 0: Chưa kiểm chứng với OpenBLAS 0.3.29.
 * f16: giá trị f32 vượt quá khoảng f16 thành inf khi làm tròn RNE.
 *
 * Ghi out: chỉ sau khi mọi kiểm đã qua; sau đó không còn đường trả lỗi.
 * Đã kiểm chứng: cblas_sgemm/cblas_dgemm với beta = 0 không đọc C
 * trên đúng bản OpenBLAS đã ghim, nên kernel KHÔNG ghi +0 trước khi gọi cblas với beta = 0.
 * Nhánh K = 0 vẫn ghi +0 thật
 * như trên (đó là ngữ nghĩa của K = 0, không phải zero-fill tiền xử lý).
 * Bằng chứng: chương trình đo tạm (ngoài repo) gọi thẳng cblas_sgemm/cblas_dgemm với prototype như
 * matmul.c:29-35, tiền điền C bằng qNaN (kể cả có payload), +Inf/-Inf, denormal/subnormal, ±0,
 * số hữu hạn lớn nhất và bit ngẫu nhiên (seed cố định, đổi mỗi lần lặp); beta = 0 phải khớp từng bit
 * với beta = 1, C = 0 và allclose chặt với tham chiếu f64/long double. Quét shape đuôi lẻ
 * {1,2,3,5,7,15,16,17,31,63,65,127,129,511,513} cùng 10 tổ hợp lẻ, cả 4 dạng trans, cả RowMajor lẫn
 * ColMajor, thêm lặp 200 lần bit ngẫu nhiên cho 8 shape nhỏ; tổng 33.664 lời gọi beta = 0
 * (16.832 mỗi dtype), 0 phần tử lệch bit, 0 phần tử sai allclose (maxdev f32 9.66e-05 ở pha mẫu,
 * 1.40e-06 ở pha ngẫu nhiên; f64 tương ứng 1.72e-13 và 2.98e-15, đều trong dung sai allclose).
 * Cấu hình đo được (nguyên văn openblas_get_config): "OpenBLAS 0.3.29 DYNAMIC_ARCH NO_AFFINITY
 * USE_LOCKING Haswell SINGLE_THREADED"; corename "Haswell"; thư viện /lib64/libopenblas.so.0
 * (rpm openblas-0.3.29-2.el10), link bằng -l:libopenblas.so.0 như build.rs. Bản này là
 * SINGLE_THREADED (openblas_get_num_threads() = 1 ngay cả sau openblas_set_num_threads(4)), nên
 * pha đa luồng không thực thi được; phép đo trên là đơn luồng. sNaN không đưa vào quét: dựng sNaN
 * trong C là UB và phép toán làm im (quiet) nó trước lời gọi (đo được f32 0x7f800001 -> 0x7fc00001,
 * f64 0x7ff0000000000001 -> 0x7ff8000000000001); việc beta = 0 đọc NaN payload đã được phủ bởi các
 * mẫu qNaN và bit ngẫu nhiên. Điều kiện hiệu lực: chỉ trên đúng build OpenBLAS đã đo; khi đổi build
 * (khác phiên bản/cấu hình/soname, hoặc bản đa luồng) phải đo lại toàn bộ giao thức này trước khi
 * giữ nguyên việc bỏ zero-fill.
 *
 * gemv. Ở mỗi lời gọi tích của một lát (2D, từng lát batch, và đường
 * bf16/f16 sau khi đổi sang f32 trong ws), khi N == 1 hoặc M == 1, kernel gọi cblas_sgemv hoặc
 * cblas_dgemv thay cblas_sgemm hoặc cblas_dgemm, với đúng order, trans, ld mà lời gọi gemm dùng. M, N,
 * K dưới đây là tham số của chính lời gọi gemm đó (kể cả khi order là ColMajor); C = op(A)·op(B).
 * - N == 1 (gồm M == N == 1): y(M) = op(A)·x(K). Ma trận của gemv là A lưu theo order: (M, K) khi
 *   TransA = NoTrans, (K, M) khi Trans; cờ gemv = TransA; lda như gemm. x là cột 0 của op(B), bước:
 *   TransB = NoTrans: ldb (RowMajor), 1 (ColMajor); Trans: 1 (RowMajor), ldb (ColMajor). y là cột 0
 *   của C, bước ldc (RowMajor), 1 (ColMajor).
 * - M == 1, N >= 2: y(N) = op(B)ᵀ·a. TransB = NoTrans: gemv Trans trên B (K hàng, N cột theo order);
 *   Trans: gemv NoTrans trên B (N hàng, K cột); ldb như gemm. a là hàng 0 của op(A), bước: TransA =
 *   NoTrans: 1 (RowMajor), lda (ColMajor); Trans: lda (RowMajor), 1 (ColMajor). y là hàng 0 của C,
 *   bước 1 (RowMajor), ldc (ColMajor).
 * - Luật chọn: gemv chỉ khi mọi tham số qua kiểm của cblas gemv: ld của ma trận >= max(1, số cột)
 *   với RowMajor, >= max(1, số hàng) với ColMajor; incx >= 1, incy >= 1; mọi số vừa int 32 bit. Không
 *   đạt thì giữ gemm như cũ, vì xerbla của OpenBLAS in lỗi rồi bỏ qua phép tính và out không được
 *   ghi. Với mọi layout bước 7 nhận, các điều kiện này đều đạt (Suy luận từ điều kiện layout ở trên);
 *   nhánh giữ gemm là phòng thủ.
 * - beta = 0 không đọc y, nên kernel không ghi +0 trước gemv. Đo (đúng bản
 *   OpenBLAS đã ghim; f32, f64; [1,512]x[512,512] thường và Bᵀ, [512,512]x[512,1], [2048,512]x[512,1]):
 *   out điền NaN trước, gemv với beta = 0 không để lại NaN. Mọi tổ hợp order, trans, dtype: Chưa kiểm
 *   chứng. Điều kiện hiệu lực như đoạn gemm ở trên: đổi build thì đo lại.
 * - Thứ tự cộng của gemv khác gemm: ca M == 1 hoặc N == 1 có thể lệch so với tính bằng gemm ở mức
 *   làm tròn, trong dung sai. Bước (1, 1, 512) của chuỗi khởi động ấm đi đường gemv.
 *
 * Descriptor: mll_matmul
 * chép *out, *a, *b vào bản chụp cục bộ trước mọi kiểm, sau đó chỉ đọc bản chụp. Descriptor
 * nằm trong vùng kernel ghi (khoảng byte của out, hoặc need byte đầu của ws) là vi phạm tiền
 * điều kiện của bên gọi; kernel không kiểm. Khi đó mã trả về, tập byte được ghi và giá
 * trị ghi giống lời gọi có cùng descriptor đặt ngoài vùng ghi; byte của descriptor nằm trong
 * phần bị ghi thì bị đè như mọi byte khác.
 * mll_matmul_workspace không ghi byte nào và đọc descriptor của bên gọi trực tiếp.
 *
 * Thứ tự kiểm của mll_matmul (trả mã đầu tiên gặp):
 *  1. Từng descriptor out, a, b: NULL: MLL_E_ARG; ndim ngoài 0..8 hoặc shape âm: MLL_E_SHAPE;
 *     stride âm: MLL_E_LAYOUT; mã dtype sai: MLL_E_DTYPE.
 *  2. dtype khác nhau: MLL_E_DTYPE; i64, i32, i8, bool: MLL_E_UNSUPPORTED.
 *  3. a hoặc b 0 chiều: MLL_E_SHAPE; chuẩn hoá 1D rồi broadcast batch căn
 *     phải; K không khớp, batch không broadcast được, hoặc out.ndim/shape
 *     khác shape kỳ vọng đã chuẩn hoá: MLL_E_SHAPE.
 *  4. batch_numel = 0, M = 0, hoặc N = 0: MLL_OK.
 *  5. data NULL ở tensor sẽ được truy cập (out; a, b khi K > 0): MLL_E_ARG.
 *  6. Khoảng byte tràn số: MLL_E_SHAPE; out giao a hoặc b: MLL_E_ALIAS.
 *  7. Layout: MLL_E_LAYOUT; vượt int 32 bit của cblas (M/N/K/ld) hoặc kích thước
 *     ws tràn size_t: MLL_E_UNSUPPORTED. Reach của out tràn int64 trả
 *     MLL_E_SHAPE (không tới được trong mll_matmul vì bước 6 đã chặn cùng
 *     tổng; nhánh này giữ nhất quán cho mll_matmul_workspace).
 *  8. data không căn theo kích thước phần tử: MLL_E_LAYOUT.
 *  9. Khi cần ws: MLL_E_WORKSPACE như trên; ws giao out, a hoặc b: MLL_E_ALIAS.
 *
 * mll_matmul_rows(out, a, b, ws, ws_bytes, row_begin, row_end): tính đúng các hàng
 * [row_begin, row_end) của out = a @ b, để runtime chia một lời gọi 2D cho hai luồng.
 *  1. Kiểm y hệt mll_matmul (bước 1-9 ở trên, cùng thứ tự, cùng mã) trước byte ghi đầu tiên: input
 *     không hợp lệ trả đúng mã mll_matmul trả cho cùng input (ví dụ bf16, f16 thiếu ws:
 *     MLL_E_WORKSPACE, không phải MLL_E_UNSUPPORTED).
 *  2. Sau đó, ca ngoài vùng chia được trả MLL_E_UNSUPPORTED, không ghi byte nào. Vùng chia được: out,
 *     a, b đều 2 chiều; dtype f32 hoặc f64; M >= 2 và N >= 2 (lời gọi nguyên khối đi gemm, không
 *     gemv); out hàng-chính (gemm_order RowMajor); 0 <= row_begin < row_end <= M;
 *     row_begin % 12 == 0; row_end % 12 == 0 hoặc row_end == M. Ca rỗng (M = 0 hoặc N = 0) nằm ngoài
 *     vùng nên trả MLL_E_UNSUPPORTED, dù mll_matmul trả MLL_OK.
 *  3. Trong vùng: K = 0 ghi +0 cho các hàng đó. K > 0 gọi đúng cblas_?gemm của lời gọi nguyên khối
 *     (cùng order, trans, N, K, lda, ldb, ldc), chỉ đổi M thành row_end - row_begin và dời con trỏ
 *     A, out tới hàng row_begin, tức offset row_begin * stride[0] (A hàng-chính: row_begin * lda; A
 *     cột-chính, tức TransA: row_begin phần tử, dời theo cột của A lưu). Luôn gemm, kể cả khi khoảng
 *     chỉ có một hàng. Kết quả trùng bit với các hàng tương ứng của mll_matmul.
 *  Lý do bội 12. Đo (đúng bản OpenBLAS đã ghim): chia M của một lời
 *  gọi cblas_?gemm RowMajor có out liền theo hàng thành hai lời gọi ở điểm chia bội 12 cho kết quả
 *  trùng bit với lời gọi nguyên khối (f32, f64, 4 tổ hợp chuyển vị, 9 shape, 0/108 ca lệch); điểm chia
 *  bội 4, 8, 16 lệch ở f32. Cơ chế (Suy luận, chưa đọc mã OpenBLAS): kernel Haswell chia chiều M của
 *  lời gọi RowMajor theo khối 12 rồi tới phần đuôi, nên điểm chia bội 12 giữ nguyên cách chia khối và
 *  thứ tự cộng của mọi hàng. Trùng bit ở shape ngoài tập đã đo: Chưa kiểm chứng.
 *  Một luồng, reentrant, không trạng thái toàn cục, không cấp phát. Hai lời gọi trên hai khoảng hàng
 *  rời nhau của cùng out chạy đồng thời được: mỗi lời gọi chỉ ghi các hàng của mình, cùng đọc a, b.
 *
 * Luồng, cấp phát: kernel không tạo luồng, không cấp phát, không giữ con trỏ
 * sau khi trả về, không có trạng thái. Luồng và bộ đệm đóng gói nội bộ của OpenBLAS:
 * Chưa kiểm chứng.
 * Gọi đồng thời: runtime chỉ cho tối đa hai lời gọi OpenBLAS cùng lúc (luồng gọi
 * dispatch và worker mll-blas-1 của blas_init.rs, dưới chốt OPENBLAS_GATE của kernel_call.rs). Bản đã
 * ghim có USE_LOCKING, cấu hình cho phép gọi bản SINGLE_THREADED từ nhiều luồng; mỗi lời gọi đồng
 * thời giữ một vùng đệm 128 MiB riêng trong bảng đệm chung của tiến trình (Đo).
 */
#ifndef MLL_G1_MATMUL_H
#define MLL_G1_MATMUL_H

#include "mll_common.h"

MLL_API size_t mll_matmul_workspace(const mll_tensor *out, const mll_tensor *a,
                                    const mll_tensor *b);

MLL_API mll_status mll_matmul(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                              void *ws, size_t ws_bytes);

/* Các hàng [row_begin, row_end) của mll_matmul; hợp đồng ở mục mll_matmul_rows trên. */
MLL_API mll_status mll_matmul_rows(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                   void *ws, size_t ws_bytes, int64_t row_begin, int64_t row_end);

/*
 * INTERNAL (planned-exec; KHÔNG phải API công khai cho Rust, không có
 * binding): đường build-plan/exec dùng chung giữa các TU C của backend CPU,
 * hiện chỉ backward/matmul_backward.c gọi. Đặt tên hậu tố _internal và KHÔNG gắn
 * MLL_API ở đây hay ở định nghĩa trong ref/matmul.c. Các TU C của backend CPU
 * được biên dịch với -fvisibility=hidden (cờ trong build.rs và
 * csrc/cflags-fast.txt), nên ba hàm không gắn MLL_API thực chất là hidden
 * trong .so và chỉ dùng qua static archive nội bộ giữa các TU C; chỉ các
 * hàm gắn MLL_API (visibility default qua attribute) mới là API công khai
 * cho Rust. Đây là bức tường visibility thật, không chỉ kỷ luật đặt tên.
 *
 * mll_matmul_build_plan_internal(out, a, b, plan_buf, plan_buf_bytes,
 * need_out): snapshot ba descriptor vào biến cục bộ (NULL giữ NULL, như
 * mll_matmul), chạy đúng thứ tự snapshot -> mm_plan_shape -> chép snapshot
 * cục bộ vào trong plan -> mm_plan_layout (layout bỏ qua khi kind rỗng
 * MM_EMPTY, như mll_matmul_workspace) và ghi mức ws đã plan vào *need_out.
 * Việc chép snapshot vào plan PHẢI đứng sau mm_plan_shape, vì hàm đó mở đầu
 * bằng memset toàn bộ plan. plan_buf NULL, need_out NULL hoặc plan_buf_bytes
 * nhỏ hơn mll_matmul_plan_size_internal(): MLL_E_ARG, kiểm trước mọi thứ. Mã
 * lỗi shape/layout của bước 1-3 và 7 (định danh ở trên) trả nguyên vẹn.
 * mll_matmul_exec_planned_internal(plan_buf, ws, ws_bytes): chạy đúng thân
 * sau-plan dùng chung với mll_matmul trên snapshot trong plan (data NULL,
 * khoảng byte/alias out-input, căn lề, ws NULL/nhỏ/lệch/tràn, ws giao
 * tensor, rồi GEMM); plan_buf NULL: MLL_E_ARG. Build đặt cờ layout_done
 * trong plan nên exec không chạy lại mm_plan_layout; tập mã lỗi của exec
 * bằng đúng tập mã bước 4-6 và 8-9 của mll_matmul.
 * Kích thước/tuổi thọ: gọi mll_matmul_plan_size_internal() một lần để cấp
 * plan_buf; caller giữ plan_buf sống từ build tới exec, một lần dùng lại
 * cho mọi plan (build lại từ đầu trên cùng buffer được phép). Nghiêm cấm:
 * sửa plan_buf ở giữa, truyền con trỏ plan của plan khác. Exec lần hai
 * trên một plan bị từ chối bằng MLL_E_ARG nhờ cờ exec_done trong plan
 * (đặt trước khi chạy thân sau-plan): snapshot có thể đã bị ghi đè bởi lần
 * chạy đầu nếu descriptor gốc nằm trong vùng ghi (vi phạm tiền điều kiện descriptor),
 * và chạy lại sẽ dùng dữ liệu đã biến đổi.
 *
 * Tiền điều kiện BẮT BUỘC của bên gọi backward (đã thỏa ở mb_exec bước 6-8): trước
 * khi build, đã chặn alias out≡input cho cả hai tích con (kiểm bảo thủ theo
 * khoảng trên cả 5 tensor cha) và đã kiểm data/byte-range/layout/căn lề/ws
 * ở mức cha. Snapshot ở build (ngay sau các kiểm cha của backward) tương đương
 * snapshot của mll_matmul con cũ.
 *
 * Đối chiếu mã lỗi đường cũ (mll_matmul con) với đường mới (build+exec),
 * tính trên một tích con duy nhất:
 * - E_ARG: build trả khi plan_buf/need_out/plan_buf_bytes sai (đường cũ
 *   không có nhánh này; không tới được từ backward vì kích thước đã kiểm <= dung
 *   lượng buffer trước build, xem backward). Exec trả E_ARG cho plan_buf NULL
 *   hoặc plan đã tiêu thụ (exec_done đã đặt); cả hai không tới được từ backward
 *   vì mỗi plan chỉ exec đúng một lần ngay sau build.
 * - E_SHAPE/E_DTYPE/E_UNSUPPORTED từ descriptor và dtype: build trả ở
 *   mm_plan_shape, nguyên mã, nguyên vị trí tương đối (trước mọi ghi).
 * - MM_EMPTY (batch/M/N bằng 0): build OK với need 0, exec OK không chạm;
 *   như mll_matmul trả OK sớm. Không tới được từ backward (bước 9 chỉ chạy khi
 *   M,N,K > 0 nên tích con không rỗng).
 * - E_ARG (data NULL bước 5) và E_SHAPE/E_ALIAS của khoảng byte (bước 6):
 *   exec trả nguyên mã như cũ.
 * - E_LAYOUT/E_UNSUPPORTED/E_SHAPE của mm_plan_layout (bước 7): build trả
 *   tại đây, trước các kiểm bước 5-6 của exec. Đây là khác biệt thứ tự duy nhất:
 *   ví dụ tích con vừa có data NULL (E_ARG bước 5) vừa có layout sai
 *   (E_LAYOUT bước 7) thì đường cũ trả E_ARG, đường build+exec trả
 *   E_LAYOUT. Từ backward không quan sát được: cha đã trả E_ARG/E_SHAPE/
 *   E_LAYOUT/E_UNSUPPORTED tương ứng ở bước 5-7b trước khi build, và
 *   khoảng byte của từng tích con là tập con của khoảng 5 tensor cha đã
 *   kiểm ở bước 6, nên cả hai nhánh đều không tới được qua
 *   mll_matmul_backward.
 * - E_LAYOUT căn lề, E_WORKSPACE, E_ALIAS ws (bước 8-9): exec trả nguyên
 *   mã như cũ. need từ build bằng ws_need của plan con; với half và
 *   M,N,K > 0 nó bằng đúng need_a/need_b của mb_workspace_needs, nên
 *   mức ws cha (max) và mức truyền từng tích không đổi.
 */
mll_status mll_matmul_build_plan_internal(const mll_tensor *out, const mll_tensor *a,
                                          const mll_tensor *b, void *plan_buf,
                                          size_t plan_buf_bytes, size_t *need_out);
mll_status mll_matmul_exec_planned_internal(const void *plan_buf, void *ws, size_t ws_bytes);
size_t mll_matmul_plan_size_internal(void);

/*
 * INTERNAL (chỉ gpu/vk_matmul.c gọi, không gắn MLL_API): chạy đúng các bước kiểm của mll_matmul
 * (bản chụp descriptor, shape, dtype, data, khoảng byte, alias, layout, căn lề) mà không ghi byte
 * nào. Ca GPU nhận được (f32, out/a/b đều 2 chiều, M, N, K > 0): MLL_OK và ghi M, N, K. Ca hợp lệ
 * khác (dtype khác f32, có batch hoặc 1 chiều, có chiều bằng 0): MLL_E_UNSUPPORTED. Ca mll_matmul
 * từ chối trả đúng mã của nó; riêng dtype khác f32 trả MLL_E_UNSUPPORTED để bên gọi giao cho CPU.
 */
mll_status mll_matmul_check_2d_f32_internal(const mll_tensor *out, const mll_tensor *a,
                                            const mll_tensor *b, int64_t *m, int64_t *n,
                                            int64_t *k);

/*
 * Đường nhanh mll_matmul_avx2: cùng chữ ký DPS, cùng tập layout nhận và cùng thứ tự
 * kiểm/mã lỗi với mll_matmul ở trên; khai báo ở header của op, định nghĩa ở
 * fast/matmul.c. Không có symbol prepacked (mll_pack_b_avx2 /
 * mll_matmul_prepacked_avx2): lát B đóng gói một lần dùng lại chỉ nằm trong một
 * lời gọi, mọi lời gọi đều tự pack, nên chưa có shape gọi lại nào chứng minh được; thêm
 * symbol chưa dùng sẽ là symbol chết. Chỉ khi planner giữ buffer đóng gói qua lời gọi
 * mới cần, lúc đó khai báo bổ sung tại đây.
 *
 * Tập layout của đường nhanh bằng đúng đường ref ở trên, kể cả out cột-chính của
 * lát: phân loại layout của out thử hàng-chính trước rồi cột-chính đối xứng qua
 * chuyển vị (hàng-chính thắng khi cả hai thỏa, như cách phân loại a/b ở trên);
 * mọi đường ghi của fast (block AVX2 f32/bf16/f16 gồm micro-kernel/đuôi cột và half
 * hẹp một lần, GEMM f64, mode dot, và ghi +0 khi K = 0) ghi theo chiều chính của lát với
 * ldc là khoảng cách theo chiều chính. Nhờ vậy out dạng chuyển vị mà ref nhận
 * cũng đi thẳng xuống fast, không lệch mã trạng thái.
 *
 * Vùng tối ưu của đường nhanh (quyết định chọn symbol thuộc runtime/dispatcher, kernel
 * không từ chối shape ngoài vùng): GEMM tự viết packing + micro-kernel AVX2/FMA chỉ nhắm
 * vùng shape nhỏ hoặc mảnh — min(M,N) <= 64, hoặc M == 1 || N == 1 (matvec), hoặc lát
 * batch nhỏ (M,N <= 128), và bf16/f16 ở min(M,N) <= 256. Vuông lớn/K lớn TUYỆT ĐỐI giữ
 * đường OpenBLAS ở trên. mll_matmul_avx2 nhận đúng mọi input mll_matmul nhận và tính đúng
 * cho mọi shape hợp lệ bằng các đường của chính fast/matmul.c (khối tổng quát cho
 * f32/bf16/f16, GEMM đóng gói cho f64, mode dot cho matvec f32/f64 liền theo K); ngoài vùng
 * chỉ chậm hơn, không trả lỗi.
 *
 * Cấu trúc kernel: A và B đều packing từng panel KC một lần vào ws (panel B KC x NC
 * = 128 x 64; panel A KC x MC bố cục [kk][r]), trừ khi B là f32 không chuyển vị, liên
 * tiếp theo cột và khối hoặc <= 6 hàng (mỗi phần tử B chỉ được dùng một lần nên chép vào
 * panel chỉ thêm một lượt ghi rồi đọc lại), hoặc chỉ có cột đuôi (nc_tile < 8: N < 8,
 * hoặc khối cột cuối khi N mod 64 là 1..7; chỉ đường đuôi đọc B, còn panel 1..7 cột tốn
 * một lời gọi memcpy mỗi hàng kk): khối đó đọc B thẳng từ nguồn. bf16/f16 đổi thành f32
 * ngay trong packing từ bộ nhớ nguồn (bf16: dịch trái 16 bit rồi reinterpret f32; f16:
 * _mm256_cvtph_ps F16C) thay đường widen scalar + pack-hai-lần của đường ref ở trên;
 * micro-kernel đăng ký bằng _mm256_fmadd_ps với A broadcast từ panel A, tile 1..6 hàng x
 * nhiều nhóm 8 cột (kernel rộng nhất còn vừa rồi hẹp dần; 6 x 16, 5 x 16, 4 x 16, 3 x 24,
 * 2 x 32, 1 x 64 cho >= 8 chuỗi FMA độc lập khi đủ cột); đuôi cột lẻ (< 8) tính theo hàng
 * cho cả khối, 8 hàng một vectơ, nhân rồi cộng tách riêng, hàng lẻ (< 8) vòng scalar;
 * batched đi vòng lát như ref với ws tái dùng packing từng lát; matvec f32/f64 liền theo
 * K đi mode dot ở dưới, matvec còn lại (bf16/f16, hoặc toán hạng không liền theo K) đi cùng
 * kernel tổng quát. Cộng dồn theo K tăng dần cố định qua các panel theo thứ tự đó — thứ
 * tự khác OpenBLAS nên so bằng dung sai. bf16/f16 cộng dồn f32 và hẹp đúng một lần lúc ghi
 * out như ref. f64 ngoài dot đi GEMM đóng gói cùng cấu trúc: panel A/B f64
 * trong ws, micro-kernel _mm256_fmadd_pd tile 1..6 hàng x nhóm 4 cột (6 x 8, 5 x 8, 4 x 8,
 * 3 x 12, 2 x 16, 1 x 32), cột đuôi (< 4) theo hàng bằng FMA, hàng lẻ _mm_fmadd_sd, đọc B
 * thẳng cùng điều kiện như f32 (trừ điều kiện dtype).
 * Mode dot (chọn tất định từ dtype, shape và stride lát, sau mọi kiểm): dtype f32
 * hoặc f64, K >= 1, (K <= 1 hoặc K-stride của A và của B đều bằng 1), và (N1) N == 1, hoặc
 * (M1T) M == 1 và N >= 2 (B lưu chuyển vị, liền theo K). Mỗi output là tích vô hướng của K
 * phần tử liền nhau (hàng A ở N1, cột B ở M1T) với vectơ còn lại, đọc thẳng từ nguồn,
 * không dùng ws; bốn hàng dot dùng chung một lần nạp vectơ đó. Thứ tự cộng cố định, chỉ
 * phụ thuộc K (W = 8 với f32, 4 với f64): hai accumulator W lane khởi tạo +0 nhận FMA theo
 * khối 2W, một khối W nếu còn vào accumulator đầu, cộng hai accumulator, cây cộng ngang
 * (nửa cao + nửa thấp tới 1 lane), rồi FMA vô hướng cho K mod W phần tử cuối theo k tăng
 * dần; từng bước ở header của fast/matmul.c. Load không căn lề, không tách phần đầu
 * theo căn lề, nên kết quả không phụ thuộc địa chỉ hay căn lề của con trỏ.
 *
 * NaN, tràn: out[i][j] là NaN khi hàng i của a hoặc cột j của b có NaN,
 * khi có tích inf nhân 0, hoặc khi tổng gặp cả +inf và -inf — hình dạng như ref, kể cả
 * 0*Inf vẫn NaN qua FMA. Độ lệch có chủ đích của đường nhanh: FMA tường minh giữ tích
 * chưa làm tròn, thứ tự cộng theo K tăng dần (mode dot: hai accumulator rồi cây cộng
 * ngang), và dấu, payload của NaN có thể khác ref; dispatcher tính lại bằng mll_matmul khi out
 * có NaN (mll_matmul_avx2_needs_recheck).
 * Thứ tự tính khi tràn của đường nhanh, mode theo luật chọn
 * ở trên: dot theo đúng thứ tự của mode dot; ngoài dot, f32/bf16/f16 theo cột — cột thuộc
 * phần bội 8 của tile NC=64 (vec) tính FMA một lần làm tròn trên acc khởi tạo +0, cộng dồn
 * K kể cả qua panel KC; cột đuôi lẻ (tail) tính nhân tách rồi cộng tách dưới
 * -ffp-contract=off; f64 mọi cột FMA một lần làm tròn trên acc +0, K tăng dần kể cả qua
 * panel KC; bf16/f16 cộng dồn f32 (vec/tail như
 * f32) và hẹp RNE đúng một lần lúc ghi out. Ca neo a=[1e38,1e38], b=[10,-10]: exact=+0,
 * tail=NaN, vec=+inf, dot f32=+inf (K = 2 < W: chỉ FMA vô hướng), f64 (mode f64 hay dot)
 * = RNE(1e38*10) - 1e38*10, tức sai số làm tròn của tích đầu.
 * Test ca tràn so bit theo thứ tự tính của đúng vị trí cột (NaN so mặt nạ). Trên máy thiếu
 * AVX2/FMA/F16C ca vectơ được bỏ qua kèm lý do liệt kê cờ thiếu (không đổi kỳ vọng sang
 * tail), trừ khi MLL_KERNEL_PATH=fast đặt tường minh thì báo lỗi sớm ở cổng CPU.
 *
 * Workspace của đường nhanh (mll_matmul_avx2_workspace chỉ đọc dtype, ndim, shape,
 * stride; không đọc data, gọi được khi data == NULL; mô tả bị từ chối trả 0 như ref):
 * - Khi M, N, K có số 0: 0 byte; khi đó ws bị bỏ qua (được là NULL).
 * - M, N, K > 0, mọi dtype: mỗi luồng tính toán một slot liền gồm panel A
 *   [min(K,128) x min(M,64)] rồi panel B [min(K,128) x min(N,64)] rồi đệm cộng dồn
 *   [min(M,64) x min(N,64)], phần tử 4 byte (f32/bf16/f16) hoặc
 *   8 byte (f64), mỗi đoạn làm tròn lên bội
 *   MLL_WS_ALIGN byte. Số slot bằng số luồng hiệu dụng khi lượt đó đủ ngưỡng chạy đa luồng
 *   theo fa_par_eligible, ngược lại đúng 1 (mặc định 1
 *   luồng thì chạy đơn luồng); tổng là bội của 64 và bị chặn bởi hằng panel nhân số slot, không phình theo
 *   M*N*K. Mode dot không dùng ws nhưng vẫn trả đúng số này: ws chỉ phụ thuộc dtype, shape,
 *   stride và số luồng, không phụ thuộc mode. Công thức có kiểm tràn size_t ở
 *   fa_ws_segment trong fast/matmul.c; tràn trả MLL_E_UNSUPPORTED ở bước 7 như ref.
 * - Bước kiểm ws mới nằm ở bước 9 trong thứ tự kiểm của mll_matmul ở trên: khi need > 0,
 *   ws NULL, ws_bytes < need, ws không căn MLL_WS_ALIGN, hoặc ws + need tràn uintptr_t:
 *   MLL_E_WORKSPACE; phần ws đầu need byte giao out, a hoặc b: MLL_E_ALIAS (kiểm theo
 *   khoảng, đúng tiền lệ paged như ref). need = 0 thì không kiểm, như ref.
 * Snapshot chống descriptor-trong-vùng-ghi và tiền điều kiện out không giao
 * input giữ nguyên như ref. File fast không gọi cblas; cờ chống fast-math nằm ở đầu file.
 *
 * Đa luồng của đường nhanh: mọi trạng thái đa luồng nằm trong
 * fa_executor do CALLER cấp phát và sở hữu, khởi tạo một lần lúc mở session bằng
 * mll_matmul_avx2_executor_init(exec, threads) (n < 1 thành 1, chặn trên 256 ở file .c)
 * và giữ sống suốt vòng đời session; không có trạng thái toàn cục có ghi trong TU fast
 * executor_init chỉ lúc khởi tạo, TRƯỚC mọi lời gọi
 * mll_matmul_avx2_ctx_workspace / mll_matmul_avx2_ctx của nó: đổi số luồng làm đổi
 * ws_need nên không đổi giữa chừng được (mẫu OpenBLAS). Không có bộ đặt luồng toàn cục:
 * số luồng đặt theo ctx qua executor_init / executor_set_threads / executor_threads.
 * Đường KHÔNG ctx (mll_matmul_avx2_workspace / mll_matmul_avx2, chữ ký giữ nguyên)
 * luôn đơn luồng và khớp bit bản cũ — muốn đa luồng phải dùng cặp có ctx
 * (mll_matmul_avx2_ctx_workspace / mll_matmul_avx2_ctx) với cùng ctx đã init.
 * fa_executor là kiểu opaque phía Rust: cấp buffer đúng kích thước bằng
 * mll_matmul_avx2_executor_size() và căn lề bằng mll_matmul_avx2_executor_align()
 * (chọn accessor thay vì struct minh bạch trong header này vì pthread_mutex_t/
 * pthread_cond_t không ổn định giữa các libc; Rust chỉ giữ con trỏ tới buffer đã
 * cấp). Khi đủ việc theo luật fa_par_eligible trong fast/matmul.c (mỗi luồng ít
 * nhất một tile và việc hiệu dụng max(M,4) x max(N,8) x K >= 2^20; đo ở
 * 2 luồng, threads > 2 chưa đo), mỗi lát chia thành lưới tile
 * rời nhau trên output chạy trên pool của ctx; mỗi ô out tính bởi đúng một tile và thứ
 * tự cộng theo K không đổi nên phép cộng/K và kết quả hữu hạn của đa luồng khớp đơn luồng
 * theo thiết kế cho mọi shape; NaN so theo mặt nạ (payload bf16 vectơ/scalar có thể khác). Dưới ngưỡng
 * chạy đúng đường đơn luồng. f64 song song theo cùng lưới tile và cùng luật, mỗi luồng một
 * slot ws f64. Mode dot có luật riêng (fa_dot_par trong fast/matmul.c: threads >= 2,
 * số hàng dot >= 16 x threads và số hàng dot x K >= 2^18), chia các hàng dot (M ở
 * N1, N ở M1T) thành đoạn liền; mỗi hàng do đúng một task tính trọn theo thứ tự cố định
 * nên kết quả không phụ thuộc số luồng hay ranh giới đoạn. Hai lời
 * gọi đồng thời trên CÙNG một ctx: phần song song tuần tự hoá nội bộ quanh pool của
 * ctx đó — không đua, không mã lỗi mới, chỉ mất song song giữa các lời gọi đồng thời;
 * hai ctx khác nhau song song tự do. Hợp đồng mới so với bản đơn luồng: (i) ws của
 * biến thể ctx phụ thuộc số luồng của ctx khi đủ ngưỡng (init trước khi gọi
 * *_workspace), (ii) thêm các symbol executor/ctx ở dưới, (iii) pool của một ctx tạo
 * tối đa threads-1 luồng nền sống tới hết tiến trình (không join) nên ctx đó không
 * bao giờ được giải phóng sau khi đã chạy đa luồng, (iv) đường có ctx với threads >= 2
 * mảng mục worker nằm ngay trong ctx (không cấp phát động ở bất cứ đường nào). mll_matmul_avx2_physical_cores giữ
 * nguyên: thuần đọc topology sysfs (dự phòng sysconf có thể gồm SMT nên không bảo
 * đảm không oversubscribe nếu truyền thẳng); áp dụng bằng cách truyền kết quả vào
 * mll_matmul_avx2_executor_init. Muốn tôn trọng CPU affinity hiện tại của tiến
 * trình (vd taskset) thì dùng mll_matmul_avx2_affinity_cores ở dưới (với buffer
 * mask do caller cấp) thay cho hàm toàn máy. Tiền điều kiện: số luồng của executor chốt theo affinity tại
 * THỜI ĐIỂM executor_init; đổi affinity sau đó (vd gọi lại hàm affinity này hay
 * taskset lại) không được áp dụng cho tới khi init lại ở session/tiến trình
 * mới, vì pool đã tạo không thu hẹp được — kết quả tính toán không đổi, chỉ
 * ảnh hưởng hiệu năng.
 */
MLL_API size_t mll_matmul_avx2_workspace(const mll_tensor *out, const mll_tensor *a,
                                         const mll_tensor *b);

MLL_API mll_status mll_matmul_avx2(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                   void *ws, size_t ws_bytes);

/*
 * 1 khi out có NaN, ngược lại 0. Chỉ gọi với out của một lời gọi mll_matmul_avx2 hoặc
 * mll_matmul_avx2_ctx vừa trả MLL_OK (khoảng byte đã được kiểm ở đó). Dispatcher dùng để biết khi nào
 * phải tính lại bằng mll_matmul cho NaN trùng bit với đường ref; kernel fast không tự gọi mll_matmul
 * vì mọi lời gọi OpenBLAS phải nằm dưới chốt của dispatcher.
 */
MLL_API int mll_matmul_avx2_has_nan(const mll_tensor *out);

/*
 * Cùng giá trị với mll_matmul_avx2_has_nan(out) sau một lời gọi mll_matmul_avx2* trả MLL_OK với a, b
 * đó. Khi a và b cộng lại không quá nửa số phần tử của out (K nhỏ) và dtype họ f32, hàm quét a, b
 * trước: mọi phần tử hữu hạn và K * max|a| * max|b| dưới ngưỡng tràn thì out không thể có NaN, trả 0
 * mà không đọc out. Ngược lại quét out như has_nan.
 */
MLL_API int mll_matmul_avx2_needs_recheck(const mll_tensor *out, const mll_tensor *a,
                                          const mll_tensor *b);

/*
 * Đa luồng đường nhanh theo ctx do caller cấp, định nghĩa ở
 * fast/matmul.c; hợp đồng đầy đủ ở mục "Đa luồng của đường nhanh" phía trên.
 * fa_executor opaque phía Rust: cấp buffer theo executor_size()/executor_align(),
 * init một lần bằng executor_init trước mọi lời gọi có ctx, giữ suốt vòng đời
 * session và không giải phóng sau khi pool đã tạo luồng. executor_set_threads chỉ
 * lúc khởi tạo trước khi pool chạy; executor_threads trả số hiệu dụng (ctx NULL
 * hoặc chưa init trả 1); physical_cores là gợi ý đếm lõi vật lý qua topology sysfs
 * (dự phòng sysconf khi đọc lỗi), truyền kết quả vào executor_init để áp dụng.
 * Đường không ctx ở trên luôn đơn luồng.
 * mll_matmul_avx2_affinity_mask_bytes: kích thước byte khuyến nghị của buffer
 * mask cho affinity_cores (đủ cho số CPU cấu hình thật; 0 không bao giờ xảy ra
 * vì tối thiểu một từ). mll_matmul_avx2_affinity_cores(mask, mask_bytes): số lõi
 * vật lý phân biệt trong affinity mask hiện tại, đọc bằng sched_getaffinity lên
 * buffer mask DO CALLER cấp và đếm không lưu trữ nên không có giới hạn 1024
 * lõi — ưu tiên khi tiến trình bị giới hạn CPU. Hợp đồng buffer: mask ghi
 * được, căn alignof(unsigned long), mask_bytes là bội của
 * sizeof(unsigned long); kích thước lấy từ affinity_mask_bytes(). Giá trị
 * trả >= 1 khi đọc được affinity; duy nhất -1 nghĩa là buffer không dùng
 * được (mask NULL, mask_bytes nhỏ hơn một từ, hoặc kernel từ chối buffer vì
 * ngắn) để caller phóng buffer rồi gọi lại. Fallback đọc affinity khác vẫn
 * trả mll_matmul_avx2_physical_cores (toàn máy); đọc được nhưng đếm 0 lõi
 * (mọi CPU thiếu topology) thì trả số bit set trong mask (vẫn có thể
 * oversubscribe theo SMT nhưng đúng phạm vi). Số luồng chốt theo affinity
 * tại thời điểm executor_init như tiền điều kiện ở trên. physical_cores và hai
 * hàm affinity định nghĩa (chi tiết ở đó) trong common/affinity.c, biên dịch bằng
 * cflags.txt vì làn ref cũng gọi.
 */
typedef struct fa_executor fa_executor;

MLL_API size_t mll_matmul_avx2_executor_size(void);
MLL_API size_t mll_matmul_avx2_executor_align(void);
MLL_API void mll_matmul_avx2_executor_init(fa_executor *exec, int threads);
MLL_API void mll_matmul_avx2_executor_set_threads(fa_executor *exec, int threads);
MLL_API int mll_matmul_avx2_executor_threads(const fa_executor *exec);
MLL_API size_t mll_matmul_avx2_ctx_workspace(const fa_executor *exec, const mll_tensor *out,
                                             const mll_tensor *a, const mll_tensor *b);
MLL_API mll_status mll_matmul_avx2_ctx(fa_executor *exec, const mll_tensor *out,
                                       const mll_tensor *a, const mll_tensor *b, void *ws,
                                       size_t ws_bytes);
MLL_API size_t mll_matmul_avx2_affinity_mask_bytes(void);
MLL_API int mll_matmul_avx2_physical_cores(void);
MLL_API int mll_matmul_avx2_affinity_cores(void *mask, size_t mask_bytes);

#endif /* MLL_G1_MATMUL_H */

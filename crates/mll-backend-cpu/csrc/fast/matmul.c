/*
 * fast/matmul.c: mll_matmul_avx2 — đường nhanh AVX2 tự viết của mll_matmul (ref/matmul.h).
 * Cùng chữ ký DPS, cùng thứ tự kiểm và mã lỗi với đường ref (OpenBLAS); khác ở kích thước ws
 * của đường nhanh và ở bước thực thi sau mọi kiểm. File này không gọi cblas.
 *
 * Phần kiểm (kế hoạch shape/layout, khoảng byte, căn lề, bước ws) chép từ ref/matmul.c của
 * đường ref, đổi tiền tố mm_ thành fa_; thứ tự kiểm và
 * mã lỗi không đổi một bước. Điểm khác duy nhất trong phần kiểm: fa_plan_layout tính ws_need
 * theo công thức đường nhanh ở dưới thay cho ba đoạn f32 của ref, và vẫn giữ các kiểm giới
 * hạn int 32 bit của ref ở bước 7 để hai đường trả cùng mã trạng thái cho cùng input,
 * dù kernel này dùng chỉ số int64 và không chạm cblas.
 *
 * Chọn mode. Mọi quyết định nằm sau mọi kiểm nên không đổi mã trạng
 * thái; mode tất định từ dtype, shape và stride lát (mọi lát batch chung stride lát), không
 * phụ thuộc địa chỉ, căn lề hay số luồng. Các mode:
 * - dot: dtype f32 hoặc f64, K >= 1, (K <= 1 hoặc K-stride của A và của B đều bằng 1), và
 *   (N1) N == 1, hoặc (M1T) M == 1 và N >= 2. K-stride của A là a_s_col (bước theo K trong
 *   một hàng của lát A), của B là b_s_row (bước theo K trong một cột của lát B), đúng biến
 *   của fa_slice_strides; tensor 1 chiều có cả hai bằng stride[0]. N1:
 *   out[i] = dot(A[i, :], B[:, 0]), i < M; M1T (B lưu chuyển vị, liền theo K):
 *   out[j] = dot(B[:, j], A[0, :]), j < N.
 * - f64: dtype f64 ngoài dot. GEMM đóng gói (khối "GEMM f64"), mọi cột: acc = +0, K tăng
 *   dần, acc = RNE(acc + a_k * b_k) với tích chính xác (FMA), qua mọi panel KC.
 * - vec / tail: dtype f32/bf16/f16 ngoài dot (bf16/f16 không bao giờ vào dot), theo cột:
 *   cột có chỉ số trong tile NC = 64 nhỏ hơn vec_cols = (nc_tile / 8) * 8
 *   là vec (FMA), còn lại là tail (nhân rồi cộng tách).
 * K = 0 ghi +0; M = 0 hoặc N = 0 không chạm gì (như trước, không vào mode nào).
 *
 * Mode dot, thứ tự cộng chính xác của mỗi hàng dot (x là K phần tử liền nhau của hàng A ở
 * N1, của cột B ở M1T; y là vectơ còn lại; W = 8 với f32, W = 4 với f64;
 * FMA(c, x, y) = RNE(c + x * y), tích chính xác, một lần làm tròn):
 *   acc0[l] = acc1[l] = +0 (l < W); k = 0
 *   while k + 2W <= K: acc0[l] = FMA(acc0[l], x[k+l], y[k+l]);
 *                      acc1[l] = FMA(acc1[l], x[k+W+l], y[k+W+l]); k += 2W
 *   if k + W <= K:     acc0[l] = FMA(acc0[l], x[k+l], y[k+l]); k += W
 *   v[l] = RNE(acc0[l] + acc1[l])
 *   f32: t[l] = RNE(v[l] + v[l+4]) (l < 4); u[l] = RNE(t[l] + t[l+2]) (l < 2);
 *        s = RNE(u[0] + u[1])
 *   f64: t[l] = RNE(v[l] + v[l+2]) (l < 2); s = RNE(t[0] + t[1])
 *   while k < K: s = FMA(s, x[k], y[k]); k += 1     (_mm_fmadd_ss / _mm_fmadd_sd)
 *   out = s
 * Cây cộng ngang là _mm256_extractf128 cộng _mm256_cast*256_*128, rồi _mm_movehl_ps (f32)
 * hoặc _mm_unpackhi_pd (f64), rồi phần tử 1 cộng phần tử 0. Load không căn lề, không tách
 * phần đầu theo căn lề. Bốn hàng dot liền nhau dùng chung một lần nạp y (2 accumulator mỗi
 * hàng); nhóm 4 hàng, hàng lẻ và mọi cách chia task đều cho mỗi hàng đúng dãy trên. Dot
 * không dùng ws. Song song riêng (fa_dot_par): threads >= 2, số hàng dot >= 16 * threads và
 * số hàng dot * K >= 2^18; task là đoạn hàng dot liền (hằng FA_DOT_PAR_*).
 *
 * Kernel khối f32/bf16/f16 (mode vec/tail; không khung packing tổng quát). A được packing
 * từng panel một lần cho mỗi panel KC (KC = 128) vào ws; B cũng vậy, trừ trường hợp đọc B
 * thẳng ở dưới. bf16/f16 đổi thành f32 ngay trong packing (bf16: dịch trái 16 bit rồi
 * reinterpret f32; f16: _mm256_cvtph_ps của F16C) từ bộ nhớ nguồn thẳng vào panel, thay
 * đường widen scalar rồi packing lần hai của ref. Panel B là KC x NC (NC = 64); panel A
 * là KC x MC với layout [kk][r] (bề ngang lda_p bằng số hàng của khối MC đang chạy lúc
 * dùng). Cộng dồn nằm trong đệm accbuf MC x NC của ws nên bf16/f16 hẹp đúng một lần khi
 * ghi out. Cộng dồn theo K tăng dần cố định qua các panel KC theo đúng thứ tự đó
 * (thứ tự khác OpenBLAS nên so với đường ref bằng dung sai).
 *
 * Phần cột bội 8 của tile NC: micro-kernel đăng ký dùng _mm256_fmadd_ps với A broadcast
 * từ panel A, sinh từ một khuôn macro RROWS hàng x NG nhóm 8 cột (fa_micro_r<R>g<NG>);
 * fa_cols_ladder phủ phần này cho từng tile 1..6 hàng bằng kernel rộng nhất còn vừa rồi
 * hẹp dần tới 8 cột. Lý do: FMA của lõi đích có độ trễ 4 chu kỳ trên 2 cổng nên cần ít
 * nhất 8 chuỗi cộng dồn độc lập, mà tile r hàng x 8 cột chỉ có r chuỗi; tile ít hàng
 * (M = 1..5 là shape decode, và tile đuôi hàng của khối) bù bằng nhiều nhóm cột:
 * 6 x 16 (12 chuỗi), 5 x 16 (10), 4 x 16 (8), 3 x 24 (9), 2 x 32 (8), 1 x 64 (8).
 *
 * Đọc B thẳng: khi B là f32 không chuyển vị, liên tiếp theo cột (b_s1 == 1), hai loại
 * khối bỏ panel B; kernel đọc B từ nguồn với bước b_s0 thay cho bước pnc của panel.
 * - Khối <= 6 hàng (đúng một tile hàng): mỗi phần tử B chỉ được dùng đúng một lần, nên
 *   phép chép chỉ thêm một lượt ghi rồi đọc lại (M = 1, K = N = 512: chép 1 MiB).
 * - Khối chỉ có cột đuôi (nc_tile < 8: N < 8, hoặc khối cột cuối khi N mod 64 là 1..7),
 *   với mọi số hàng: chỉ đường đuôi cột đọc B, còn panel 1..7 cột tốn một lời gọi memcpy
 *   4..28 byte cho mỗi hàng kk. Đo với 1 luồng, ms: [512,512]x[512,1] 0,111 ->
 *   0,095; [2048,512]x[512,1] 0,509 -> 0,433; [512,512]x[512,3] 0,148 -> 0,128;
 *   [512,512]x[512,7] 0,237 -> 0,214.
 * Kernel đọc đúng các giá trị fa_pack_panel sẽ memcpy vào panel, nên kết quả không đổi.
 * Khối nhiều tile hàng có cột bội 8 vẫn đóng gói B một lần và dùng chung panel cho mọi
 * tile hàng.
 *
 * Đuôi cột lẻ (nc_tile % 8 cột cuối của tile NC) tính theo hàng cho cả khối
 * (fa_tail_cols_rows): với mỗi cột đuôi, 8 hàng liền nhau của panel A là một vectơ, tối
 * đa 4 vectơ cùng lúc, nhân rồi cộng tách riêng (không FMA) đúng như vòng scalar cũ (mọi
 * kết quả không NaN và vị trí NaN trùng bit; payload NaN khi cả hai thừa số là NaN xem
 * fa_tail_rows_g<NG>); hàng lẻ (< 8) giữ vòng scalar. Lý do: tính từng hàng thì mỗi ô
 * là một chuỗi cộng nối tiếp theo K, và đuôi chỉ có < 8 cột nên không vectơ hoá được
 * theo cột; tính theo hàng, mỗi kk có tới 4 chuỗi vectơ độc lập (32 ô), đủ để nhân và
 * cộng chạy hết thông lượng (xem fa_tail_rows_g<NG>).
 *
 * Matvec ngoài mode dot (N = 1 hoặc M = 1 mà điều kiện dot không thỏa, và mọi matvec
 * bf16/f16) cùng lát batch đi đường khối tổng quát: M = 1 là tile 1 hàng (kernel tới
 * 1 x 64, đọc B thẳng khi đủ điều kiện), riêng f32 với N > 64 và B liền theo cột đi
 * fa_row_slice (cùng dãy phép, đọc B theo hàng); N = 1 chỉ có cột đuôi nên đi đường đuôi theo hàng
 * (cũng đọc B thẳng khi đủ điều kiện). f64 ngoài dot đi GEMM f64 cùng cấu trúc (kernel tới
 * 1 x 32 double, đuôi cột theo hàng). Mọi shape hợp lệ đều tính đúng; việc giới hạn vùng
 * tối ưu là quyết định chọn symbol của runtime/dispatcher, kernel không từ chối shape chỉ
 * vì nằm ngoài vùng.
 *
 * Chọn đường tính trong file (mọi quyết định đều sau mọi kiểm, không đổi mã trạng thái):
 * - mode dot (f32/f64): fa_dot_slice (fa_dot32_rows / fa_dot64_rows), đọc A và B thẳng
 *   từ nguồn, không dùng ws.
 * - mode f64: fa_gemm_slice_f64, gồm fa64_pack_panel_a + fa64_pack_panel (hoặc đọc B
 *   thẳng) + fa64_cols_ladder (các fa64_micro_r<R>g<NG>) cho phần cột bội 4 và
 *   fa64_tail_cols_rows (các fa64_tail_rows_g<NG> và _mm_fmadd_sd cho hàng lẻ) cho cột lẻ.
 * - mode vec/tail (f32/bf16/f16): fa_gemm_slice dạng khối trên, gồm fa_pack_panel_a +
 *   fa_pack_panel (hoặc đọc B thẳng) + fa_cols_ladder (các fa_micro_r<R>g<NG>) cho phần
 *   cột bội 8 và fa_tail_cols_rows (các fa_tail_rows_g<NG> và vòng scalar cho hàng lẻ)
 *   cho cột lẻ.
 * Vùng đích theo header của op: min(M,N) <= 64, hoặc M == 1 || N == 1, hoặc lát batch
 * M,N <= 128; half thêm điều kiện min(M,N) <= 256. Ngoài vùng, các đường trên vẫn chạy
 * đúng (chậm hơn OpenBLAS ở shape vuông lớn — dispatcher giữ đường lớn ở ref).
 *
 * Workspace (fa_plan_layout): mọi dtype dùng một công thức slot gồm panel A
 * [min(K,FA_KC) x min(M,FA_MC)], panel B [min(K,FA_KC) x min(N,FA_NC)] và đệm cộng dồn
 * [min(M,FA_MC) x min(N,FA_NC)], phần tử 4 byte (f32/bf16/f16) hoặc 8 byte (f64), mỗi
 * đoạn làm tròn lên bội MLL_WS_ALIGN; số slot bằng số luồng khi fa_par_eligible chọn song
 * song, ngược lại 1. Mode dot không dùng ws nhưng ws không đổi theo mode,
 * nên ws chỉ phụ thuộc dtype, shape, stride và số luồng.
 *
 * Độ lệch có chủ đích so với ref, ghi trong header của op: thứ tự cộng (K tăng dần ở mode
 * vec/tail/f64; hai accumulator rồi cây cộng ngang ở mode dot) khác OpenBLAS, FMA tường
 * minh giữ tích chưa làm tròn, hình dạng NaN như ref (0*Inf vẫn NaN) nhưng payload NaN có
 * thể khác; dispatcher tính lại bằng ref khi out có NaN (mll_matmul_avx2_needs_recheck).
 * Ca tràn (inf, NaN) theo thứ tự cộng của từng mode ở trên.
 *
 * Đa luồng: hai đường slice khối (f32/bf16/f16 và f64) chia lát thành lưới tile
 * hàng FA_MC x cột FA_NC trên output rời nhau rồi phát cho pool trong fa_executor do caller cấp
 * (khối "Đa luồng" sau fa_plan có thiết kế đầy đủ). Mỗi ô out thuộc đúng một tile và
 * thứ tự cộng theo K trong tile không đổi nên phép cộng/K và kết quả hữu hạn của
 * đa luồng khớp đơn luồng theo thiết kế cho mọi shape, kể cả out cột-chính; NaN
 * so theo mặt nạ (payload bf16 vectơ/scalar có thể khác). Đường không ctx
 * (mll_matmul_avx2) luôn đơn luồng và giữ cùng hợp đồng trên so với bản cũ; đa
 * luồng chỉ qua biến thể ctx với executor đã init tại khởi tạo session. Luật song song
 * ở fa_par_eligible: mỗi luồng ít nhất một tile và việc hiệu dụng
 * max(M, 4) * max(N, 8) * K >= 2^20 (hằng FA_PAR_*, đo ở 2 luồng;
 * chứng cứ ở khối hằng đa luồng). f64 song song theo cùng lưới tile và cùng luật, mỗi
 * luồng một slot ws f64. Mode dot có luật riêng (fa_dot_par, hằng FA_DOT_PAR_*): chia các
 * hàng dot thành đoạn liền; mỗi hàng do đúng một task tính trọn theo thứ tự cố định nên
 * kết quả không phụ thuộc số luồng. Phần kiểm, mã lỗi và thân kernel f32/bf16/f16 không
 * đổi.
 */
/* _GNU_SOURCE đặt cho khối affinity, khối này nay ở common/affinity.c (biên dịch
 * bằng cflags.txt); giữ define để phần còn lại của TU này không đổi. */
#define _GNU_SOURCE 1
#include "ref/matmul.h"
#include "fast/nan_scan.h"

#include <errno.h>
#include <float.h>
#include <limits.h>
#include <stdint.h>
#include <string.h>
#include <sched.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <dirent.h>

/* Cần cờ đường nhanh (cflags-fast.txt: -mavx2 -mfma -mf16c). Không dùng
 * pragma/attribute target để lách cờ: việc tách cờ thuộc lane build riêng. */
#if !(defined(__AVX2__) && defined(__FMA__) && defined(__F16C__))
#error "fast/matmul.c needs AVX2+FMA+F16C (__AVX2__, __FMA__ and __F16C__): build CSRC/fast/** with cflags-fast.txt (-mavx2 -mfma -mf16c)"
#endif

#include <immintrin.h>

#if defined(__FAST_MATH__)
#error "fast/matmul.c needs IEEE 754 semantics: do not build it with -ffast-math"
#endif
#if defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__
#error "fast/matmul.c needs NaN and inf: do not build it with -ffinite-math-only"
#endif
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0
#error "fast/matmul.c needs FLT_EVAL_METHOD == 0 (no excess precision)"
#endif
/* Khối #error chung; mẫu scale_axpy.c:11-27. Không cấm FMA intrinsic:
 * đường nhanh dùng _mm256_fmadd_ps tường minh theo thiết kế. */
#if defined(__NO_SIGNED_ZEROS__) || defined(__ASSOCIATIVE_MATH__)
#error "fast/matmul.c needs signed zeros and no reassociation of floating point operations"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128 || DBL_MANT_DIG != 53 || \
    DBL_MAX_EXP != 1024
#error "fast/matmul.c needs IEEE 754 binary32 float and binary64 double"
#endif

/*
 * Kích thước khối cố định của đường nhanh. Panel A KC x MC, panel B KC x NC và đệm cộng
 * dồn MC x NC đều nằm trọn trong ws bị chặn bởi hằng này (xem công thức ws trong
 * ref/matmul.h), nên ws không phình theo M*N*K ở shape lớn; hai panel 32 KiB + 32 KiB
 * và đệm 16 KiB nằm trong L2 của lõi đích.
 */
enum { FA_MC = 64, FA_NC = 64, FA_KC = 128, FA_MR = 6, FA_NR = 8 };
/* Số float tối đa của panel A dùng chung cả lượt (M * K <= hằng này, 16 MiB f32). Vượt quá
 * thì mỗi tile tự đóng gói A như cũ: kết quả không đổi, chỉ khác bộ nhớ ws. */
enum { FA_SHARED_A_MAX = 1 << 22 };

/*
 * Hằng đa luồng của đường nhanh (xem khối "Đa luồng" sau fa_plan). Luật ở
 * fa_par_eligible: song song khi số tile lưới hàng x cột >= threads *
 * FA_PAR_MIN_TILES_PER_THREAD và việc hiệu dụng max(M, FA_PAR_EFF_M_FLOOR) *
 * max(N, FA_PAR_EFF_N_FLOOR) * K >= FA_PAR_MIN_EFF_WORK; dưới ngưỡng chạy đúng đường
 * đơn luồng cũ.
 * Chứng cứ: đo trên 2 nhân vật lý (CPU 0 và 1), ctx 2 luồng so với không ctx.
 * Kết quả 2 luồng trùng bit 1 luồng ở mọi biến thể và mọi shape.
 * - Chi phí cố định của một lần chạy song song (đánh thức pool, chờ) khoảng 10–20 µs.
 *   Ngưỡng 2^20 phần tử việc hiệu dụng là khoảng 48 µs ở tốc độ đơn luồng của tile dày
 *   (khoảng 0,047 ns mỗi nhân-cộng), tức khoảng 24 µs mỗi luồng ở 2 luồng.
 * - Sàn M = 4, N = 8 vì shape mảnh tốn nhiều thời gian mỗi nhân-cộng hơn: M = 1..3 đo được
 *   như M ≈ 3,2 vì đọc B là chính; N = 1 đo được như N ≈ 8 vì chuyển vị A là chính.
 * - Lợi đo được: [1,512]x[512,512] ×1,13–1,37; [2,512]x[512,512] ×1,25–1,28;
 *   [512,512]x[512,1] ×1,48–1,53; [128,512]x[512,23] ×1,51; [64,512]x[512,128]
 *   ×1,65–1,80; [128,128]x[128,128] ×1,50; [256,512]x[512,1] ×1,19. Không shape nào
 *   chậm hơn quá nhiễu (tỉ số >= 0,95).
 * - Biến thể bị loại: ngưỡng tổng 2^16–2^17 hoặc 1 tile không sàn chậm tới ×0,47–0,64
 *   ([1,512]x[512,128], [8,128]x[128,128], [128,64]x[64,64]); đòi 2 * threads tile bỏ mất
 *   lợi của các shape 2–3 tile (×1,17–1,80).
 * - Chỉ đo được threads = 2 (máy 2 nhân). Ngưỡng tổng không nhân theo số luồng: lợi của
 *   song song là T1 * (1 - 1/threads) trừ chi phí cố định, nên khi chi phí này gần như
 *   không đổi theo số luồng thì điểm hòa vốn theo tổng việc không tăng khi thêm luồng. Với
 *   threads > 2 đây là suy rộng từ mô hình, chưa đo.
 * Luật cũ (ngưỡng khởi điểm): tile >= 4 * threads và M*N*K >= 2^20; bỏ
 * vì nó để đơn luồng các shape ít tile hoặc mảnh vẫn có lợi ở trên. Luật mới là tập cha
 * của luật cũ ở mọi số luồng (việc hiệu dụng >= M*N*K, threads tile <= 4 * threads tile,
 * cùng ngưỡng 2^20), nên không shape nào đang song song bị chuyển về đơn luồng.
 */
enum {
    FA_THREADS_MAX = 256,                /* chặn trên số luồng của executor */
    FA_PAR_MIN_TILES_PER_THREAD = 1,     /* cần tối thiểu threads * hằng này tile */
    FA_PAR_EFF_M_FLOOR = 4,              /* sàn của M trong việc hiệu dụng */
    FA_PAR_EFF_N_FLOOR = 8,              /* sàn của N trong việc hiệu dụng */
    FA_PAR_MIN_EFF_WORK = 1 << 20        /* việc hiệu dụng tối thiểu, không nhân theo luồng */
};

/*
 * Hằng của mode dot (thứ tự cộng ở header của file, kernel ở khối "Mode dot").
 * - FA_DOT_W32 = 8, FA_DOT_W64 = 4: bề ngang W trong thứ tự cộng của dot (một vectơ __m256
 *   hay __m256d). Đổi giá trị là đổi kết quả, nên kernel chặn bằng _Static_assert.
 * - FA_DOT_GROUP = 4: số hàng dot dùng chung một lần nạp y (8 accumulator ymm, đủ chuỗi FMA
 *   độc lập cho độ trễ 4 chu kỳ trên 2 cổng); chỉ ảnh hưởng tốc độ, không ảnh hưởng bit.
 * - Luật song song riêng của dot (fa_dot_par): threads >= 2, số hàng dot >= threads *
 *   FA_DOT_PAR_MIN_ROWS (mỗi luồng ít nhất 16 hàng) và số hàng dot * K >=
 *   FA_DOT_PAR_MIN_WORK. Task là đoạn hàng liền, tối đa threads *
 *   FA_DOT_PAR_TASKS_PER_THREAD task (luồng gọi lấy tiếp việc trong lúc luồng pool còn đang
 *   thức dậy), mọi task trừ task cuối có ít nhất FA_DOT_PAR_MIN_ROWS hàng. Ranh giới task
 *   không ảnh hưởng bit vì mỗi hàng dot do đúng một task tính trọn.
 *   FA_DOT_PAR_MIN_WORK đo được (i7-6500U, 2 luồng so 1 luồng, bản ép song
 *   song): số hàng * K <= 2^16 chậm đi x0,39..0,82; 2^17 lẫn lộn
 *   (x0,78..1,19); 2^18 nhanh hơn x1,21..1,27 ở cả f32 lẫn f64; 2^20 chỉ còn x1,04..1,18 vì
 *   nghẽn băng thông. Chọn 2^18.
 */
enum {
    FA_DOT_W32 = 8,                  /* float mỗi accumulator của dot f32 */
    FA_DOT_W64 = 4,                  /* double mỗi accumulator của dot f64 */
    FA_DOT_GROUP = 4,                /* hàng dot mỗi nhóm dùng chung lần nạp y */
    FA_DOT_PAR_MIN_ROWS = 16,        /* số hàng dot tối thiểu mỗi luồng, độ dài task tối thiểu */
    FA_DOT_PAR_TASKS_PER_THREAD = 4, /* chặn trên số task dot theo số luồng */
    FA_DOT_PAR_MIN_WORK = 1 << 18    /* số hàng dot * K tối thiểu để chạy song song */
};

/* Mode dot của một lượt (fa_plan.dot_mode), chốt ở fa_plan_layout. */
enum {
    FA_DOT_NONE = 0, /* không phải dot: đường vec/tail (f32/bf16/f16) hoặc f64 */
    FA_DOT_N1 = 1,   /* N == 1: out[i] = dot(A[i, :], B[:, 0]) */
    FA_DOT_M1T = 2   /* M == 1, N >= 2, B liền theo K: out[j] = dot(B[:, j], A[0, :]) */
};

/* Số double của một vectơ __m256d: nhóm cột của micro-kernel f64, nhóm hàng của đuôi f64. */
enum { FA_NR64 = 4 };

/* Hằng cblas chỉ dùng nội bộ để ghi lại cách phân loại layout của ref (hàng-chính =
 * NoTrans, cột-chính = Trans); file này không gọi cblas. */
enum {
    FA_CBLAS_ROW_MAJOR = 101, /* CblasRowMajor */
    FA_CBLAS_NO_TRANS = 111,  /* CblasNoTrans */
    FA_CBLAS_TRANS = 112      /* CblasTrans */
};

_Static_assert(sizeof(int) == 4, "plan layout checks mirror the ref int32 limits");
_Static_assert(sizeof(double) == 8, "double must be binary64");

/* Loại việc sau khi kiểm shape (như đường ref). */
enum {
    FA_EMPTY = 0, /* batch_numel = 0 hoặc M = 0 hoặc N = 0: không chạm gì */
    FA_ZERO = 1,  /* K = 0: out = +0 */
    FA_GEMM = 2   /* M, N, K > 0: tính bằng kernel của file này */
};

typedef struct fa_plan {
    int32_t dtype;
    int32_t kind;
    int64_t m;
    int64_t n;
    int64_t k;
    /* Ngữ cảnh batch sau chuẩn hoá 1D (như mm_plan của ref):
     * batch_ndim là số chiều batch của out đã chuẩn hoá; batch_shape là
     * shape batch đã broadcast; stride_a_batch/stride_b_batch/
     * stride_out_batch là stride hiệu dụng theo phần tử của từng chiều
     * batch (0 cho chiều broadcast hoặc chiều vắng mặt). */
    int32_t batch_ndim;
    int64_t batch_shape[MLL_MAX_DIMS];
    int64_t stride_a_batch[MLL_MAX_DIMS];
    int64_t stride_b_batch[MLL_MAX_DIMS];
    int64_t stride_out_batch[MLL_MAX_DIMS];
    int64_t batch_numel;
    size_t elem;
    int trans_a;    /* phân loại layout của ref: NoTrans hoặc Trans */
    int trans_b;
    int64_t lda;    /* ld theo phân loại của ref (chỉ để giữ cùng mã lỗi bước 7) */
    int64_t ldb;
    int64_t ldc;    /* khoảng cách theo chiều chính của lát out, theo phần tử:
                     * hàng-chính: stride của chiều M; cột-chính: stride của
                     * chiều N (ld của lát C^T) */
    int out_col_major; /* lát out là cột-chính (hàng-chính của C^T) khi bằng 1 */
    int64_t panel_cols; /* min(N, FA_NC): bề ngang panel B và đệm cộng dồn */
    size_t seg_panel_a; /* byte đoạn panel A trong ws, bội MLL_WS_ALIGN */
    size_t seg_panel;   /* byte đoạn panel B trong ws, bội MLL_WS_ALIGN */
    int32_t shared_a;      /* 1 khi panel A cả lượt đóng gói một lần vào đoạn ws dùng chung */
    size_t seg_shared_a;   /* byte đoạn A dùng chung, bội MLL_WS_ALIGN; 0 khi shared_a = 0 */
    size_t shared_a_off;   /* byte offset đoạn A dùng chung trong ws: đặt sau mọi slot */
    int32_t shared_b;      /* 1 khi panel B cả lượt đóng gói một lần vào đoạn ws dùng chung */
    size_t seg_shared_b;   /* byte đoạn B dùng chung, bội MLL_WS_ALIGN; 0 khi shared_b = 0 */
    size_t shared_b_off;   /* byte offset đoạn B dùng chung trong ws: đặt sau đoạn A */
    size_t ws_need;     /* byte ws cần; 0 khi kind khác FA_GEMM; mode dot giữ số này */
    size_t slot_bytes;  /* byte một slot ws của một luồng = seg_panel_a + seg_panel + seg_acc */
    int32_t use_parallel; /* 1 khi lượt này đủ ngưỡng chạy đa luồng */
    int32_t par_threads;  /* luồng hiệu dụng lúc plan (= số slot ws khi song song) */
    int64_t par_tasks;    /* số tile lưới hàng x cột luôn tính: ceil(M/FA_MC)*ceil(N/FA_NC) */
    int32_t dot_mode;     /* FA_DOT_*: mode dot của lượt (chỉ đặt khi kind là FA_GEMM) */
    int32_t dot_parallel; /* 1 khi mode dot chạy đa luồng theo fa_dot_par */
    int64_t dot_rows;     /* số hàng dot: M ở N1, N ở M1T */
    int64_t dot_out_step; /* bước phần tử giữa hai output dot liền nhau trong lát out */
    int64_t dot_tasks;    /* số task dot (1 khi đơn luồng) */
    int64_t dot_chunk;    /* số hàng dot mỗi task (task cuối có thể ít hơn) */
} fa_plan;

/* ---- Đa luồng cho đường nhanh, trạng thái do caller cấp ---- */

/*
 * Mọi trạng thái đa luồng nằm trong fa_executor do CALLER cấp phát và sở hữu (struct
 * minh bạch khai báo trong ref/matmul.h): TU fast không giữ biến toàn cục có ghi nào
 * (thư viện kernel cấm writable data symbol). Runtime khởi tạo executor
 * một lần lúc mở session bằng mll_matmul_avx2_executor_init (tiền lệ Once của tầng
 * trên), truyền ctx vào mll_matmul_avx2_ctx_workspace / mll_matmul_avx2_ctx, và giữ
 * ctx sống suốt vòng đời session; executor init một lần không bao giờ destroy.
 *
 * Chính sách số luồng tường minh: mặc định 1 (executor chưa init hoặc init với 1 thì
 * chạy đơn luồng, kết quả và ws như đường không ctx). Runtime đặt số luồng lúc khởi tạo
 * ctx, TRƯỚC mọi lời gọi *_workspace và matmul có ctx của ctx đó, đúng mẫu OpenBLAS:
 * đổi số luồng làm đổi công thức ws_need nên không đổi giữa chừng được. Kernel cố ý
 * KHÔNG tự suy số luồng từ sysconf(_SC_NPROCESSORS_ONLN) rồi chia đôi theo SMT: số bộ
 * xử lý online đếm cả luồng SMT và không cho biết quan hệ lõi vật lý/luồng; chia đôi
 * mò sẽ mất nửa hiệu năng trên máy không SMT hoặc oversubscribe trên máy SMT dày.
 * Thay vào đó tầng trên quyết định tường minh; mll_matmul_avx2_physical_cores chỉ là
 * hàm GỢI Ý đếm lõi vật lý qua topology sysfs lúc khởi tạo (kèm dự phòng sysconf, xem
 * chú thích của hàm), kết quả muốn dùng phải truyền lại qua executor_init.
 *
 * Cơ chế chạy: pool khởi tạo lười bằng tay trong lần phát
 * việc song song đầu tiên (state chuyển NONE -> INITTING -> READY dưới init_mutex của
 * ctx; không pthread_once toàn cục vì không được giữ toàn cục). Mỗi lần phát việc,
 * luồng gọi tham gia chạy task cùng các luồng pool (slot 0) và chờ bằng condition.
 * Việc giao theo chỉ số tile; mỗi tile tự đủ (panel/acc hoặc vòng scalar riêng) và ghi
 * vùng out rời nhau nên không cần đồng bộ trong tile. Đánh đổi tái nhập: pool của một
 * ctx dùng một job, nên hai lời gọi đồng thời trên CÙNG một ctx được tuần tự hoá ở
 * phần song song bằng serial_lock của ctx (đơn giản và an toàn; mất song song giữa hai
 * lời gọi đồng thời trên cùng ctx). Hai ctx khác nhau song song tự do. Phần kiểm và
 * đường đơn luồng không bị khoá này. Task không gọi lại vào kernel nên không tự khoá
 * chết. Luồng pool sống tới hết tiến trình (process exit thu hồi); caller không bao
 * giờ được giải phóng ctx sau khi executor_init với threads >= 2 đã tạo luồng, vì các
 * luồng nền còn giữ con trỏ ctx.
 *
 * Worker cần con trỏ tới ctx và slot của mình: fa_worker_main nhận đúng một đối số
 * pthread nên mỗi worker có một mục nhỏ NẰM TRONG CHÍNH ctx (mảng worker_args[slot] ở
 * cuối struct fa_executor, kích thước đã tính trong executor_size): không cấp phát
 * động ở đâu cả, đúng kỷ luật không cấp phát cho mọi đường.
 */
typedef void (*fa_task_fn)(void *ctx, int64_t task, int slot);

#define FA_EXEC_MAGIC 0x4d4c4c46455801ULL /* "MLLLEX\1" kiểm ctx đã init, xem fa_executor_init */

/* Trạng thái khởi tạo lười của pool trong một ctx (không once toàn cục). */
enum {
    FA_EXEC_NONE = 0,    /* chưa init hoặc executor_init vừa đặt lại */
    FA_EXEC_INITTING = 1, /* một luồng đang tạo pool dưới init_mutex */
    FA_EXEC_READY = 2    /* init_mutex/init_cond và pool đã sẵn sàng */
};

/* Mục truyền cho một worker pthread; nằm trong mảng cuối ctx nên ổn định suốt
 * vòng đời pool mà không cần cấp phát riêng. */
typedef struct fa_worker_arg {
    fa_executor *exec;
    int slot;
} fa_worker_arg;

/*
 * Định nghĩa đầy đủ của fa_executor (header chỉ khai báo kiểu opaque; đọc ghi mọi
 * trường ở đây). worker_args[FA_THREADS_MAX] là giới hạn vật lý của số luồng pool
 * một ctx tạo được; threads_setting đã chặn ở FA_THREADS_MAX nên mảng không tràn.
 */
struct fa_executor {
    pthread_mutex_t init_mutex; /* khóa chuyển state NONE -> INITTING -> READY */
    pthread_cond_t init_cond;   /* chờ kèm init_mutex khi state đang INITTING */
    int state;                  /* FA_EXEC_*; 0 khi ctx là buffer toàn 0 chưa init. Ghi dưới
                                 * init_mutex; đọc không khóa chỉ ở fa_executor_threads (acquire) */
    int mutex_ready;            /* 1 sau executor_init/ensure đã init init_mutex */
    uint64_t magic;             /* FA_EXEC_MAGIC sau executor_init/ensure */
    int threads_setting;        /* số luồng caller đặt; < 1 coi như 1 */
    pthread_mutex_t mutex;      /* khóa hàng đợi việc của pool; READY mới hợp lệ */
    pthread_cond_t work_cond;   /* đánh thức worker khi có generation mới */
    pthread_cond_t done_cond;   /* báo luồng gọi khi tasks_remaining về 0 */
    pthread_mutex_t serial_lock; /* tuần tự hoá phần song song trên cùng ctx */
    uint64_t generation;        /* tăng mỗi lần phát việc; worker đã thấy đứng ở cũ */
    fa_task_fn task_fn;         /* hàm việc của lần phát hiện tại */
    void *ctx;                  /* ngữ cảnh việc của lần phát hiện tại */
    int64_t num_tasks;
    int64_t next_task;          /* cổng lấy việc: task kế tiếp chưa ai lấy, dưới mutex */
    int64_t tasks_remaining;    /* task chưa xong, dưới mutex */
    int participants;           /* số luồng tham gia gồm luồng gọi; chốt trong ensure */
    fa_worker_arg worker_args[FA_THREADS_MAX]; /* theo slot; slot 0 không dùng */
};

static void *fa_worker_main(void *arg) {
    fa_worker_arg *wa = (fa_worker_arg *)arg;
    fa_executor *e = wa->exec;
    const int slot = wa->slot;
    uint64_t seen = 0;

    pthread_mutex_lock(&e->mutex);
    for (;;) {
        while (seen == e->generation) {
            pthread_cond_wait(&e->work_cond, &e->mutex);
        }
        seen = e->generation;
        for (;;) {
            fa_task_fn fn;
            void *ctx;
            int64_t task;

            if (e->next_task >= e->num_tasks) {
                break;
            }
            task = e->next_task++;
            fn = e->task_fn;
            ctx = e->ctx;
            pthread_mutex_unlock(&e->mutex);
            fn(ctx, task, slot);
            pthread_mutex_lock(&e->mutex);
            if (--e->tasks_remaining == 0) {
                pthread_cond_broadcast(&e->done_cond);
            }
        }
    }
    return NULL; /* không tới được: vòng chờ generation vô hạn chờ */
}

/*
 * Khởi tạo pool của ctx (lười, lần phát việc song song đầu): state NONE -> INITTING
 * dưới init_mutex; các luồng gọi đồng thời chờ trên init_cond tới khi READY. Tạo được
 * bao nhiêu luồng dùng bấy nhiêu làm việc, kể cả 0 (đơn luồng tại chỗ). Chỉ gọi nội bộ
 * từ fa_pool_run khi plan đã chốt song song; caller không gọi trực tiếp.
 */
static void fa_executor_ensure(fa_executor *e) {
    int created = 0;
    int t;

    pthread_mutex_lock(&e->init_mutex);
    if (e->state == FA_EXEC_READY) {
        pthread_mutex_unlock(&e->init_mutex);
        return;
    }
    if (e->state == FA_EXEC_INITTING) {
        while (e->state != FA_EXEC_READY) {
            pthread_cond_wait(&e->init_cond, &e->init_mutex);
        }
        pthread_mutex_unlock(&e->init_mutex);
        return;
    }
    /* NONE: chưa init (kể cả ctx toàn 0 chưa qua executor_init) -> tự init 1 luồng. */
    /* state, threads_setting, magic ghi bằng __atomic vì fa_executor_threads và
     * mll_matmul_avx2_executor_threads đọc chúng không giữ init_mutex. */
    __atomic_store_n(&e->state, FA_EXEC_INITTING, __ATOMIC_RELAXED);
    if (e->threads_setting < 1) {
        __atomic_store_n(&e->threads_setting, 1, __ATOMIC_RELAXED);
    }
    pthread_mutex_init(&e->mutex, NULL);
    pthread_cond_init(&e->work_cond, NULL);
    pthread_cond_init(&e->done_cond, NULL);
    pthread_mutex_init(&e->serial_lock, NULL);
    e->generation = 0;
    e->task_fn = NULL;
    e->ctx = NULL;
    e->num_tasks = 0;
    e->next_task = 0;
    e->tasks_remaining = 0;
    e->participants = 1;
    for (t = 1; t < e->threads_setting; ++t) {
        pthread_t th;

        e->worker_args[t].exec = e;
        e->worker_args[t].slot = t;
        if (pthread_create(&th, NULL, fa_worker_main, &e->worker_args[t]) != 0) {
            break; /* tạo được bao nhiêu dùng bấy nhiêu làm việc, kể cả 0 */
        }
        ++created;
    }
    e->participants = created + 1;
    __atomic_store_n(&e->magic, FA_EXEC_MAGIC, __ATOMIC_RELAXED);
    /* release: ai đọc thấy READY bằng acquire thì thấy participants đã chốt ở trên. */
    __atomic_store_n(&e->state, FA_EXEC_READY, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&e->init_cond);
    pthread_mutex_unlock(&e->init_mutex);
}

/*
 * Số luồng hiệu dụng của ctx này: NULL (đường không ctx) -> 1; ctx chưa READY -> giá
 * trị đã đặt (chưa thấp hơn 1); ctx READY -> max(đã đặt, participants) làm sàn, vì pool
 * đã tạo không thu hẹp được. Nhánh sàn chỉ chạm tới khi executor bị đổi luồng sau khi
 * pool đã chạy — ngoài hợp đồng ở ref/matmul.h — và giữ ws đủ slot cho số luồng pool
 * thật sự dùng thay vì tràn slot.
 * Không giữ khóa: luồng khác có thể đang ở fa_executor_ensure trên cùng ctx. Chỉ đọc
 * participants sau khi acquire thấy READY, từ đó trở đi không ai ghi nó nữa.
 */
static int fa_executor_threads(const fa_executor *e) {
    int t;

    if (e == NULL) {
        return 1;
    }
    t = __atomic_load_n(&e->threads_setting, __ATOMIC_RELAXED);
    if (__atomic_load_n(&e->state, __ATOMIC_ACQUIRE) == FA_EXEC_READY && e->participants > t) {
        t = e->participants;
    }
    return t < 1 ? 1 : t;
}

/*
 * Phát num_tasks task cho pool của ctx và chờ xong. Luồng gọi tự chạy task ở slot 0.
 * Khi pool chỉ có luồng gọi (ctx NULL hoặc tạo luồng thất bại), chạy tuần tự ngay tại
 * chỗ: đúng ngữ nghĩa, chỉ không song song. Chỉ được gọi sau mọi kiểm (thân chạy).
 * Không dùng pthread_once/toàn cục: mọi đồng bộ đều trong ctx của caller.
 */
static void fa_pool_run(fa_executor *e, fa_task_fn fn, void *ctx, int64_t num_tasks) {
    int64_t task;

    if (num_tasks <= 0 || e == NULL) {
        for (task = 0; task < num_tasks; ++task) {
            fn(ctx, task, 0);
        }
        return;
    }
    fa_executor_ensure(e);
    if (e->participants < 2) {
        for (task = 0; task < num_tasks; ++task) {
            fn(ctx, task, 0);
        }
        return;
    }
    pthread_mutex_lock(&e->serial_lock);
    pthread_mutex_lock(&e->mutex);
    e->task_fn = fn;
    e->ctx = ctx;
    e->num_tasks = num_tasks;
    e->next_task = 0;
    e->tasks_remaining = num_tasks;
    e->generation += 1u;
    pthread_cond_broadcast(&e->work_cond);
    pthread_mutex_unlock(&e->mutex);
    for (;;) {
        pthread_mutex_lock(&e->mutex);
        if (e->next_task >= e->num_tasks) {
            pthread_mutex_unlock(&e->mutex);
            break;
        }
        task = e->next_task++;
        pthread_mutex_unlock(&e->mutex);
        fn(ctx, task, 0);
        pthread_mutex_lock(&e->mutex);
        if (--e->tasks_remaining == 0) {
            pthread_cond_broadcast(&e->done_cond);
        }
        pthread_mutex_unlock(&e->mutex);
    }
    pthread_mutex_lock(&e->mutex);
    while (e->tasks_remaining > 0) {
        pthread_cond_wait(&e->done_cond, &e->mutex);
    }
    /* Mọi task đã xong: worker chỉ đọc task_fn/ctx lúc nhận task (dưới mutex, trước khi
     * tasks_remaining về 0), nên xoá ở đây không đua; ctx của caller không còn giữ con trỏ tới
     * ngữ cảnh việc nằm trên stack của lời gọi sắp trả về. */
    e->task_fn = NULL;
    e->ctx = NULL;
    pthread_mutex_unlock(&e->mutex);
    pthread_mutex_unlock(&e->serial_lock);
}

/*
 * Luật song song: luôn tính và ghi p->par_tasks (đường đơn luồng dùng làm số vòng lặp
 * tile), rồi trả 1 khi đủ cả hai điều kiện:
 * - số tile >= threads * FA_PAR_MIN_TILES_PER_THREAD: mỗi luồng có ít nhất một tile;
 * - việc hiệu dụng max(M, FA_PAR_EFF_M_FLOOR) * max(N, FA_PAR_EFF_N_FLOOR) * K >=
 *   FA_PAR_MIN_EFF_WORK: đủ việc để bù chi phí cố định đánh thức pool và chờ; sàn M, N
 *   tính thêm giá mỗi nhân-cộng cao hơn của shape mảnh.
 * Giá trị hằng và chứng cứ đo ở khối hằng đa luồng đầu file. Chỉ gọi khi kind là
 * FA_GEMM (M, N, K > 0) và M, N, K đã bị chặn INT_MAX ở bước 7, nên phép chia làm tròn
 * và tích tile không tràn int64, và không chia cho 0. Việc hiệu dụng tính bằng uint64,
 * kiểm tràn từng phép nhân như cũ: tràn coi như việc rất lớn (đủ ngưỡng); với M, N <=
 * INT_MAX chỉ phép nhân K có thể tràn.
 * f64 dùng cùng hàm này và cùng lưới tile FA_MC x FA_NC, không có hằng riêng (GEMM
 * f64 đóng gói, mỗi luồng một slot ws f64). Ngưỡng chưa được đo lại cho kernel f64 đóng
 * gói. Mode dot không dùng quyết định này để chạy (xem fa_dot_par), nhưng
 * ws vẫn tính theo nó để ws không đổi theo mode.
 */
static int fa_par_eligible(fa_plan *p, int threads) {
    const int64_t row_blocks = (p->m + FA_MC - 1) / FA_MC;
    const int64_t col_blocks = (p->n + FA_NC - 1) / FA_NC;
    const uint64_t m_eff = (uint64_t)(p->m < FA_PAR_EFF_M_FLOOR ? FA_PAR_EFF_M_FLOOR : p->m);
    const uint64_t n_eff = (uint64_t)(p->n < FA_PAR_EFF_N_FLOOR ? FA_PAR_EFF_N_FLOOR : p->n);
    uint64_t eff = m_eff;

    p->par_tasks = row_blocks * col_blocks;
    if (threads < 2 || p->par_tasks < (int64_t)threads * FA_PAR_MIN_TILES_PER_THREAD) {
        return 0;
    }
    if (eff > UINT64_MAX / n_eff) {
        return 1;
    }
    eff *= n_eff;
    if (eff > UINT64_MAX / (uint64_t)p->k) {
        return 1;
    }
    eff *= (uint64_t)p->k;
    return eff >= (uint64_t)FA_PAR_MIN_EFF_WORK;
}

/*
 * Luật song song riêng của mode dot (hằng FA_DOT_PAR_*). Luôn ghi dot_parallel,
 * dot_tasks, dot_chunk; dot_parallel = 1 khi threads >= 2,
 * số hàng dot >= threads * FA_DOT_PAR_MIN_ROWS và số hàng dot * K >= FA_DOT_PAR_MIN_WORK.
 * Chỉ gọi khi dot_mode khác FA_DOT_NONE, tức kind là FA_GEMM: 1 <= dot_rows, K <= INT_MAX
 * (bước 7), nên tích dưới đây không tràn uint64 và mọi mẫu chia >= 1 (tasks >= threads >= 2).
 * Task là đoạn hàng liền dài dot_chunk >= FA_DOT_PAR_MIN_ROWS (task cuối có thể ngắn hơn),
 * làm tròn lên bội FA_DOT_GROUP để mọi task trừ task cuối chỉ gồm nhóm 4 hàng đủ; dot_tasks
 * = ceil(rows / chunk) nằm trong [2, tasks] khi song song. Mỗi hàng dot do đúng một
 * task tính trọn theo thứ tự cố định, nên kết quả không phụ thuộc số task, ranh giới task
 * hay số luồng.
 */
static void fa_dot_par(fa_plan *p, int threads) {
    const int64_t rows = p->dot_rows;
    int64_t tasks;
    int64_t chunk;

    p->dot_parallel = 0;
    p->dot_tasks = 1;
    p->dot_chunk = rows;
    if (threads < 2 || rows / FA_DOT_PAR_MIN_ROWS < (int64_t)threads ||
        (uint64_t)rows * (uint64_t)p->k < (uint64_t)FA_DOT_PAR_MIN_WORK) {
        return;
    }
    tasks = rows / FA_DOT_PAR_MIN_ROWS;
    if (tasks > (int64_t)threads * FA_DOT_PAR_TASKS_PER_THREAD) {
        tasks = (int64_t)threads * FA_DOT_PAR_TASKS_PER_THREAD;
    }
    chunk = (rows + tasks - 1) / tasks;
    chunk = (chunk + FA_DOT_GROUP - 1) / FA_DOT_GROUP * FA_DOT_GROUP;
    p->dot_parallel = 1;
    p->dot_chunk = chunk;
    p->dot_tasks = (rows + chunk - 1) / chunk;
}

/*
 * Khởi tạo executor do caller cấp (một lần lúc mở session, trước mọi lời gọi có ctx
 * của nó): đặt số luồng threads (n < 1 thành 1, vượt FA_THREADS_MAX thì chặn), xóa mọi
 * trường pool về trạng thái chưa chạy và đóng dấu magic kiểm. Không tạo luồng tại đây:
 * pool tạo lười ở lần phát việc song song đầu. Idempotent theo mùa: gọi lại trên ctx
 * đã READY là vi phạm hợp đồng ở ref/matmul.h (pool đã tạo không thu hẹp được); hàm vẫn
 * chỉ đặt lại setting và giữ nguyên pool như cũ để không phá trạng thái nền.
 * ctx toàn 0 chưa qua hàm này vẫn dùng được ở đường đơn luồng (fa_executor_ensure tự
 * init 1 luồng khi cần), nhưng caller phải qua hàm này để đặt threads >= 2.
 */
MLL_API void mll_matmul_avx2_executor_init(fa_executor *exec, int threads) {
    if (exec == NULL) {
        return;
    }
    if (threads < 1) {
        threads = 1;
    }
    if (threads > FA_THREADS_MAX) {
        threads = FA_THREADS_MAX;
    }
    if (exec->state != FA_EXEC_READY) {
        pthread_mutex_init(&exec->init_mutex, NULL);
        pthread_cond_init(&exec->init_cond, NULL);
        exec->mutex_ready = 0;
        exec->generation = 0;
        exec->task_fn = NULL;
        exec->ctx = NULL;
        exec->num_tasks = 0;
        exec->next_task = 0;
        exec->tasks_remaining = 0;
        exec->participants = 1;
        exec->state = FA_EXEC_NONE;
    }
    exec->threads_setting = threads;
    exec->magic = FA_EXEC_MAGIC;
}

/* Đặt lại số luồng của một executor đã init (chỉ lúc khởi tạo, trước khi pool chạy;
 * hợp đồng đầy đủ ở ref/matmul.h). ctx NULL hoặc ctx chưa init (magic chưa đóng hoặc
 * state khác NONE/READY) thì bỏ qua êm: không có nơi hợp cổng để lưu toàn cục. */
MLL_API void mll_matmul_avx2_executor_set_threads(fa_executor *exec, int threads) {
    if (exec == NULL || exec->magic != FA_EXEC_MAGIC) {
        return;
    }
    if (threads < 1) {
        threads = 1;
    }
    if (threads > FA_THREADS_MAX) {
        threads = FA_THREADS_MAX;
    }
    exec->threads_setting = threads;
}

/* Số luồng hiệu dụng của executor hiện tại; ctx NULL hoặc chưa init trả 1. */
MLL_API int mll_matmul_avx2_executor_threads(const fa_executor *exec) {
    if (exec == NULL || __atomic_load_n(&exec->magic, __ATOMIC_RELAXED) != FA_EXEC_MAGIC) {
        return 1;
    }
    return fa_executor_threads(exec);
}

/* Kích thước byte của fa_executor để Rust cấp đúng buffer; xem lý do chọn accessor
 * thay struct minh bạch ở ref/matmul.h (pthread types không ổn định giữa các libc). */
MLL_API size_t mll_matmul_avx2_executor_size(void) {
    return sizeof(fa_executor);
}

/* Căn lề yêu cầu của fa_executor, dùng khi Rust cấp buffer tự quản. */
MLL_API size_t mll_matmul_avx2_executor_align(void) {
    return _Alignof(fa_executor);
}

/* ---- Kiểm shape/layout: chép từ ref/matmul.c (đường ref), đổi tiền tố mm_ thành fa_ ---- */

/* Shape của chiều (đếm từ trái) `dim` của tensor có ndim gốc `ndim` và
 * shape gốc `shape`, sau khi đã chuẩn hoá lên `target_ndim` chiều.
 * Chiều vắng mặt (phía trái nhất) coi như 1. */
static int64_t fa_dim_at(const int64_t *shape, int32_t ndim, int32_t target_ndim,
                         int32_t dim) {
    int32_t shift = target_ndim - ndim;
    if (dim < shift) {
        return 1;
    }
    return shape[dim - shift];
}

/* Stride hiệu dụng của chiều `dim` (đếm từ trái) sau chuẩn hoá lên
 * `target_ndim` chiều: chiều vắng mặt hoặc chiều broadcast (shape gốc 1
 * trong khi đích > 1) có stride 0; ngược lại giữ stride gốc. */
static int64_t fa_batch_stride(const mll_tensor *t, int32_t target_ndim, int32_t dim,
                               int64_t target_dim_size) {
    int32_t shift = target_ndim - t->ndim;
    int32_t orig;
    if (dim < shift) {
        return 0;
    }
    orig = dim - shift;
    if (t->shape[orig] == 1 && target_dim_size != 1) {
        return 0;
    }
    return t->stride[orig];
}

static int fa_is_half(int32_t dtype) {
    return dtype == MLL_BF16 || dtype == MLL_F16;
}

/* Byte của ma trận rows x cols phần tử esz byte (4: f32/bf16/f16 tính ở f32, 8: f64), làm
 * tròn lên bội MLL_WS_ALIGN. Trả 0 nếu tràn size_t. esz luôn là 4 hoặc 8 (khác 0). */
static int fa_ws_segment(int64_t rows, int64_t cols, size_t esz, size_t *seg) {
    const size_t align = (size_t)MLL_WS_ALIGN;
    size_t r = (size_t)rows;
    size_t c = (size_t)cols;
    size_t bytes;

    if (r != 0u && c > SIZE_MAX / r) {
        return 0;
    }
    bytes = r * c;
    if (bytes > SIZE_MAX / esz) {
        return 0;
    }
    bytes *= esz;
    if (bytes > SIZE_MAX - (align - 1u)) {
        return 0;
    }
    *seg = (bytes + (align - 1u)) & ~(align - 1u);
    return 1;
}

/*
 * Ma trận rows x cols (cả hai >= 1), stride (s_row, s_col): có dạng hàng-chính cho cblas
 * RowMajor không, tức phần tử (r, c) ở r * ld + c với ld >= cols. Chiều dài 1 không ràng
 * buộc stride của nó. Trả 1 và ghi *ld khi được.
 */
static int fa_row_major(int64_t rows, int64_t cols, int64_t s_row, int64_t s_col, int64_t *ld) {
    if (cols > 1 && s_col != 1) {
        return 0;
    }
    if (rows == 1) {
        *ld = cols;
        return 1;
    }
    if (s_row < cols) {
        return 0;
    }
    *ld = s_row;
    return 1;
}

/*
 * a hoặc b cho cblas: hàng-chính (CblasNoTrans), hoặc cột-chính (CblasTrans: phần tử (r, c)
 * ở c * ld + r, tức hàng-chính của ma trận chuyển vị cols x rows, ld >= rows).
 * Ưu tiên hàng-chính khi cả hai đều được.
 */
static int fa_input_layout2(int64_t rows, int64_t cols, int64_t s0, int64_t s1,
                            int *trans, int64_t *ld) {
    if (fa_row_major(rows, cols, s0, s1, ld)) {
        *trans = FA_CBLAS_NO_TRANS;
        return 1;
    }
    if (fa_row_major(cols, rows, s1, s0, ld)) {
        *trans = FA_CBLAS_TRANS;
        return 1;
    }
    return 0;
}

/* Stride hàng/cột của lát 2D đã chuẩn hoá tại một lát batch.
 * - a 1 chiều thành hàng [1,K]: s_row không dùng (hàng duy nhất), s_col là
 *   stride gốc duy nhất.
 * - b 1 chiều thành cột [K,1]: s_col không dùng (cột duy nhất), s_row là
 *   stride gốc duy nhất.
 * - ndim >= 2: hai stride cuối của tensor gốc.
 * Vai trò vector được truyền tường minh để hai hợp đồng trên không bị
 * trộn tại điểm gọi. */
static void fa_slice_strides(const mll_tensor *t, int as_row_vec, int as_col_vec,
                             int64_t *s_row, int64_t *s_col) {
    if (as_row_vec) {
        *s_row = t->stride[0];
        *s_col = t->stride[0];
        return;
    }
    if (as_col_vec) {
        *s_row = t->stride[0];
        *s_col = t->stride[0];
        return;
    }
    *s_row = t->stride[t->ndim - 2];
    *s_col = t->stride[t->ndim - 1];
}

/* Kiểm descriptor, dtype, ndim, shape (bước 1-3 trong matmul.h). Không đọc data. */
static mll_status fa_plan_shape(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                fa_plan *p) {
    mll_status st;

    memset(p, 0, sizeof *p);
    st = mll_tensor_check(out);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(a);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_check(b);
    if (st != MLL_OK) {
        return st;
    }
    if (a->dtype != out->dtype || b->dtype != out->dtype) {
        return MLL_E_DTYPE;
    }
    switch (out->dtype) {
    case MLL_F64:
    case MLL_F32:
    case MLL_BF16:
    case MLL_F16:
        break;
    case MLL_I64:
    case MLL_I32:
    case MLL_I8:
    case MLL_BOOL:
        /*
         * cblas không có gemm số nguyên; backend CPU chưa làm matmul kiểu này.
         * Đường nhanh giữ cùng mã này.
         */
        return MLL_E_UNSUPPORTED;
    default:
        return MLL_E_DTYPE; /* không tới được: mll_tensor_check đã lọc mã dtype */
    }
    if (a->ndim == 0 || b->ndim == 0) {
        return MLL_E_SHAPE; /* matmul không nhận tensor 0 chiều */
    }
    /* Chuẩn hoá 1D: a 1 chiều thành hàng [1,K],
     * b 1 chiều thành cột [K,1]; sau phép nhân bỏ chiều đã thêm. Các chiều
     * còn lại (sau khi chuẩn hoá) là batch, broadcast căn phải. */
    {
        const int32_t a_is_vec = (a->ndim == 1);
        const int32_t b_is_vec = (b->ndim == 1);
        const int32_t a_mat_ndim = a_is_vec ? 2 : a->ndim;
        const int32_t b_mat_ndim = b_is_vec ? 2 : b->ndim;
        const int64_t a_rows = a_is_vec ? 1 : a->shape[a->ndim - 2];
        const int64_t a_cols = a_is_vec ? a->shape[0] : a->shape[a->ndim - 1];
        const int64_t b_rows = b_is_vec ? b->shape[0] : b->shape[b->ndim - 2];
        const int64_t b_cols = b_is_vec ? 1 : b->shape[b->ndim - 1];
        const int32_t a_batch_ndim = a_mat_ndim - 2;
        const int32_t b_batch_ndim = b_mat_ndim - 2;
        const int32_t batch_ndim = a_batch_ndim > b_batch_ndim ? a_batch_ndim : b_batch_ndim;
        int64_t expected_shape[MLL_MAX_DIMS];
        int32_t d;
        int32_t expected_ndim;
        int64_t batch_numel;

        if (a_cols != b_rows) {
            return MLL_E_SHAPE;
        }
        /* batch_ndim <= 6 vì ndim gốc <= 8 và hai chiều cuối là ma trận;
         * giới hạn tổng chiều của out đã chặn ở expected_ndim bên dưới. */
        /* Shape batch đã broadcast, căn phải. */
        batch_numel = 1;
        for (d = 0; d < batch_ndim; ++d) {
            const int64_t da = fa_dim_at(a->shape, a_mat_ndim, batch_ndim + 2, d);
            const int64_t db = fa_dim_at(b->shape, b_mat_ndim, batch_ndim + 2, d);
            int64_t bd;
            if (da == db) {
                bd = da;
            } else if (da == 1) {
                bd = db;
            } else if (db == 1) {
                bd = da;
            } else {
                return MLL_E_SHAPE;
            }
            p->batch_shape[d] = bd;
            if (bd != 0 && batch_numel > INT64_MAX / bd) {
                return MLL_E_SHAPE;
            }
            batch_numel *= bd;
        }
        for (d = 0; d < batch_ndim; ++d) {
            p->stride_a_batch[d] = fa_batch_stride(a, batch_ndim + 2, d, p->batch_shape[d]);
            p->stride_b_batch[d] = fa_batch_stride(b, batch_ndim + 2, d, p->batch_shape[d]);
        }
        /* Shape out kỳ vọng: batch + ([M] nếu a không phải vec) + ([N] nếu
         * b không phải vec), với M/N đã chuẩn hoá. Trường hợp cả hai đều
         * 1 chiều: out [] (batch rỗng). */
        expected_ndim = batch_ndim + (a_is_vec ? 0 : 1) + (b_is_vec ? 0 : 1);
        if (expected_ndim > MLL_MAX_DIMS) {
            return MLL_E_SHAPE;
        }
        for (d = 0; d < batch_ndim; ++d) {
            expected_shape[d] = p->batch_shape[d];
        }
        {
            int32_t e = batch_ndim;
            if (!a_is_vec) {
                expected_shape[e++] = a_rows;
            }
            if (!b_is_vec) {
                expected_shape[e++] = b_cols;
            }
        }
        if (out->ndim != expected_ndim) {
            return MLL_E_SHAPE;
        }
        for (d = 0; d < expected_ndim; ++d) {
            if (out->shape[d] != expected_shape[d]) {
                return MLL_E_SHAPE;
            }
        }
        /* Stride batch của out suy từ descriptor thật của out (không chế). */
        for (d = 0; d < batch_ndim; ++d) {
            p->stride_out_batch[d] = out->stride[d];
        }
        p->batch_ndim = batch_ndim;
        p->batch_numel = batch_numel;
        p->dtype = out->dtype;
        p->elem = mll_dtype_size(out->dtype);
        p->m = a_rows;
        p->k = a_cols;
        p->n = b_cols;
        p->trans_a = FA_CBLAS_NO_TRANS;
        p->trans_b = FA_CBLAS_NO_TRANS;
        if (p->batch_numel == 0 || p->m == 0 || p->n == 0) {
            p->kind = FA_EMPTY;
        } else if (p->k == 0) {
            p->kind = FA_ZERO;
        } else {
            p->kind = FA_GEMM;
        }
        return MLL_OK;
    }
}

/*
 * Kiểm layout, giới hạn int của ref, chốt mode dot, luật song song và ws của đường nhanh
 * (bước 7 trong matmul.h). Layout được kiểm trên lát 2D đã chuẩn hoá (một lần, vì mọi lát
 * batch dùng chung hai stride cuối và cùng hình dạng M x K / K x N của lát).
 * Không đọc data. Điểm khác ref duy nhất: đoạn ws tính ở cuối (panel A + panel B +
 * đệm cộng dồn bị chặn bởi hằng FA_KC/FA_NC/FA_MC, phần tử f32 cho f32/bf16/f16 và f64
 * cho f64) thay cho ba đoạn f32 toàn ma trận của ref cho bf16/f16 và 0 cho f32/f64. Mode
 * dot và luật song song không đổi mã trạng thái nào. Kiểm ld vượt INT_MAX giữ nguyên cho
 * f32/f64 như ref để cùng mã trạng thái, dù kernel này không dùng ld làm chỉ số int.
 */
static mll_status fa_plan_layout(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                 fa_plan *p, const fa_executor *exec) {
    int64_t out_s_row = 0;
    int64_t out_s_col = 0;
    int64_t a_s_row = 0;
    int64_t a_s_col = 0;
    int64_t b_s_row = 0;
    int64_t b_s_col = 0;

    if (p->kind == FA_EMPTY) {
        return MLL_OK;
    }
    /* Stride lát của out suy theo các chiều ma trận CÒN GIỮ sau chuẩn hoá
     * 1D: vị trí của M trong out là batch_ndim (nếu a không phải vec),
     * vị trí của N là batch_ndim + (a không vec ? 1 : 0) (nếu b không
     * phải vec). Chiều đã loại đặt stride bằng chiều còn lại (hoặc 0 khi
     * cả hai vec, lát [1,1]) vì fa_row_major bỏ qua chiều kích thước 1.
     * Chú ý: khi b là vec và a có batch,
     * out->stride[ndim-2] là stride batch cuối, KHÔNG phải stride của M. */
    {
        const int32_t a_is_vec = (a->ndim == 1);
        const int32_t b_is_vec = (b->ndim == 1);
        if (!a_is_vec && !b_is_vec) {
            out_s_row = out->stride[p->batch_ndim];
            out_s_col = out->stride[p->batch_ndim + 1];
        } else if (!a_is_vec && b_is_vec) {
            out_s_row = out->stride[p->batch_ndim];
            out_s_col = out_s_row;
        } else if (a_is_vec && !b_is_vec) {
            out_s_col = out->stride[p->batch_ndim];
            out_s_row = out_s_col;
        } else {
            out_s_row = 0;
            out_s_col = 0;
        }
    }
    /* out nhận hàng-chính hoặc cột-chính của lát (đối xứng qua chuyển vị):
     * cột-chính của C [M,N] là hàng-chính của C^T [N,M], ld là stride của
     * chiều N. Hàng-chính được ưu tiên khi cả hai cùng thỏa, nhất quán với
     * fa_input_layout2 ở a/b. Cả hai dạng đều loại stride 0 ở chiều dài
     * hơn 1 của lát.
     * Với batch, các chiều batch của out còn phải không tự chồng: kiểm
     * bằng điều kiện reach (sắp theo stride tăng dần, mỗi stride phải lớn
     * hơn tổng stride * (kích thước - 1) của các chiều đứng trước) trên
     * toàn bộ (batch, M, N) đã chuẩn hoá của out, trừ các chiều đã loại ở
     * lát. Điều kiện này chỉ đọc stride/shape thật nên không phụ thuộc
     * chiều chính của lát. */
    if (fa_row_major(p->m, p->n, out_s_row, out_s_col, &p->ldc)) {
        p->out_col_major = 0;
    } else if (fa_row_major(p->n, p->m, out_s_col, out_s_row, &p->ldc)) {
        p->out_col_major = 1;
    } else {
        return MLL_E_LAYOUT;
    }
    if (p->batch_ndim > 0) {
        int64_t reach = 0;
        int64_t sorted_stride[MLL_MAX_DIMS];
        int64_t sorted_shape[MLL_MAX_DIMS];
        int32_t cnt = 0;
        int32_t d;
        /* Gom (stride, shape) của mọi chiều out có kích thước > 1: chiều
         * batch từ p->stride_out_batch, rồi (M,N) của lát khi > 1. */
        for (d = 0; d < p->batch_ndim; ++d) {
            if (p->batch_shape[d] > 1) {
                if (p->stride_out_batch[d] == 0) {
                    return MLL_E_LAYOUT;
                }
                sorted_stride[cnt] = p->stride_out_batch[d];
                sorted_shape[cnt] = p->batch_shape[d];
                ++cnt;
            }
        }
        if (p->m > 1) {
            sorted_stride[cnt] = out_s_row;
            sorted_shape[cnt] = p->m;
            ++cnt;
        }
        if (p->n > 1) {
            sorted_stride[cnt] = out_s_col;
            sorted_shape[cnt] = p->n;
            ++cnt;
        }
        /* Sắp tăng dần theo stride (cnt <= 8). */
        {
            int32_t i;
            for (i = 1; i < cnt; ++i) {
                int64_t ks = sorted_stride[i];
                int64_t kn = sorted_shape[i];
                int32_t j = i - 1;
                while (j >= 0 && sorted_stride[j] > ks) {
                    sorted_stride[j + 1] = sorted_stride[j];
                    sorted_shape[j + 1] = sorted_shape[j];
                    --j;
                }
                sorted_stride[j + 1] = ks;
                sorted_shape[j + 1] = kn;
            }
        }
        for (d = 0; d < cnt; ++d) {
            if (sorted_stride[d] <= reach) {
                return MLL_E_LAYOUT;
            }
            if (sorted_stride[d] > (INT64_MAX - reach) / (sorted_shape[d] - 1)) {
                /* Không tới được trong mll_matmul_avx2 (byte-range toàn tensor đã
                 * chặn cùng tổng ở bước 6); giữ cùng mã cho nhất quán và
                 * cho mll_matmul_avx2_workspace (mô tả bị từ chối trả 0). */
                return MLL_E_SHAPE;
            }
            reach += sorted_stride[d] * (sorted_shape[d] - 1);
        }
    }
    if (p->kind == FA_ZERO) {
        return MLL_OK;
    }
    fa_slice_strides(a, a->ndim == 1 ? 1 : 0, 0, &a_s_row, &a_s_col);
    fa_slice_strides(b, 0, b->ndim == 1 ? 1 : 0, &b_s_row, &b_s_col);
    if (!fa_input_layout2(p->m, p->k, a_s_row, a_s_col, &p->trans_a, &p->lda) ||
        !fa_input_layout2(p->k, p->n, b_s_row, b_s_col, &p->trans_b, &p->ldb)) {
        return MLL_E_LAYOUT;
    }
    /* Giới hạn int 32 bit như ref: giữ nguyên để hai đường trả cùng mã. */
    if (p->m > INT_MAX || p->n > INT_MAX || p->k > INT_MAX) {
        return MLL_E_UNSUPPORTED;
    }
    if (!fa_is_half(p->dtype) &&
        (p->lda > INT_MAX || p->ldb > INT_MAX || p->ldc > INT_MAX)) {
        return MLL_E_UNSUPPORTED;
    }
    /*
     * Mode dot: chỉ đọc dtype, shape và stride lát, nên *_workspace và thân chạy
     * thấy cùng kết quả và mọi lát batch (chung stride lát) cùng mode. K-stride của A là
     * a_s_col (bước theo K trong một hàng của lát A), của B là b_s_row (bước theo K trong
     * một cột của lát B); tensor 1 chiều có cả hai bằng stride[0] (fa_slice_strides). K >= 1
     * ở đây (K = 0 đã rời hàm ở FA_ZERO); K == 1 chỉ đọc phần tử 0 nên không xét stride.
     * Ra khỏi khối với dot_mode khác FA_DOT_NONE thì dot_rows >= 1 và dot_out_step là bước
     * phần tử giữa hai output dot trong lát out: out[i][j] ở i * ldc + j khi hàng-chính,
     * j * ldc + i khi cột-chính (N1 với M > 1 luôn hàng-chính, ldc >= 1; M1T theo chiều
     * chính đã kiểm). Bỏ qua bf16/f16: hai dtype này giữ đường vec/tail.
     */
    if ((p->dtype == MLL_F32 || p->dtype == MLL_F64) &&
        (p->k <= 1 || (a_s_col == 1 && b_s_row == 1))) {
        if (p->n == 1) {
            p->dot_mode = FA_DOT_N1;
            p->dot_rows = p->m;
            p->dot_out_step = p->out_col_major ? 1 : p->ldc;
        } else if (p->m == 1) {
            p->dot_mode = FA_DOT_M1T;
            p->dot_rows = p->n;
            p->dot_out_step = p->out_col_major ? p->ldc : 1;
        }
    }
    /*
     * Đa luồng: quyết định song song chốt tại plan để ws_need và thân chạy
     * dùng cùng một kết quả, và để *_workspace (chỉ đọc shape/stride/dtype và số
     * luồng đã đặt) tính đúng need. fa_par_eligible luôn ghi par_tasks kể cả khi
     * không song song, và vẫn được gọi cho mode dot vì ws (ở dưới) theo nó; mode dot
     * chạy theo quyết định riêng của fa_dot_par.
     */
    {
        const int threads = fa_executor_threads(exec);

        if (fa_par_eligible(p, threads)) {
            p->use_parallel = 1;
            p->par_threads = threads;
        }
        if (p->dot_mode != FA_DOT_NONE) {
            fa_dot_par(p, threads);
        }
    }
    {
        /* ws đường nhanh: mỗi luồng tính toán một slot liền gồm panel A
         * [min(K,FA_KC) x min(M,FA_MC)] rồi panel B [min(K,FA_KC) x
         * min(N,FA_NC)] rồi đệm cộng dồn [min(M,FA_MC) x min(N,FA_NC)], mỗi
         * đoạn làm tròn lên bội MLL_WS_ALIGN; phần tử là float (f32/bf16/f16)
         * hoặc double (f64). Số slot là số
         * luồng hiệu dụng khi lượt này song song, ngược lại đúng 1 slot.
         * Panel của task chỉ nằm trong slot của luồng chạy
         * task đó nên không chia sẻ giữa các luồng; đổi lại task tự chứa nên cả
         * đường đơn luồng cũng pack lại panel cho từng khối hàng, trừ khi panel A (từ hai
         * tile cột) hoặc panel B (từ hai tile hàng) đóng gói dùng chung cả lượt, đặt sau mọi
         * slot tại shared_a_off và shared_b_off. Mode dot không dùng ws
         * nhưng giữ đúng số này, để ws chỉ phụ thuộc dtype, shape, stride và số
         * luồng, không phụ thuộc mode. Chỉ số đã bị chặn bởi hằng nhỏ ở trên nên
         * tràn size_t không tới được với các hằng hiện tại; vẫn kiểm như ref để
         * đổi hằng/số luồng sau này không vỡ hợp đồng. */
        const size_t esz = p->dtype == MLL_F64 ? sizeof(double) : sizeof(float);
        const int64_t pnc = p->n < FA_NC ? p->n : FA_NC;
        const int64_t kcmax = p->k < FA_KC ? p->k : FA_KC;
        const int64_t mcmax = p->m < FA_MC ? p->m : FA_MC;
        const size_t slots = p->use_parallel ? (size_t)p->par_threads : 1u;
        size_t seg_acc = 0;
        size_t seg_one = 0;

        if (!fa_ws_segment(kcmax, mcmax, esz, &p->seg_panel_a) ||
            !fa_ws_segment(kcmax, pnc, esz, &p->seg_panel) ||
            !fa_ws_segment(mcmax, pnc, esz, &seg_acc) ||
            p->seg_panel_a > SIZE_MAX - p->seg_panel) {
            return MLL_E_UNSUPPORTED;
        }
        seg_one = p->seg_panel_a + p->seg_panel;
        if (seg_one > SIZE_MAX - seg_acc) {
            return MLL_E_UNSUPPORTED;
        }
        seg_one += seg_acc;
        if (seg_one > SIZE_MAX / slots) {
            return MLL_E_UNSUPPORTED;
        }
        p->panel_cols = pnc;
        p->slot_bytes = seg_one;
        p->shared_a = 0;
        p->seg_shared_a = 0;
        p->shared_a_off = slots * seg_one;
        /* Panel A dùng chung: từ hai tile cột trở lên, A được đóng gói lại ở mỗi tile cột
         * (vì nó chuyển vị), nên đóng gói một lần cho cả lượt. F64 đi đường riêng. */
        if (p->dtype != MLL_F64 && p->k >= 1 && (p->n + FA_NC - 1) / FA_NC > 1 &&
            p->m <= FA_SHARED_A_MAX / p->k) {
            if (!fa_ws_segment(p->m, p->k, sizeof(float), &p->seg_shared_a) ||
                p->seg_shared_a > SIZE_MAX - p->shared_a_off) {
                return MLL_E_UNSUPPORTED;
            }
            p->shared_a = 1;
        }
        /* Panel B dùng chung: từ hai tile hàng trở lên, B được đóng gói lại ở mỗi tile hàng.
         * Kích thước là K x N làm tròn theo khối cột (mỗi khối FA_NC cột), cùng giới hạn cỡ. */
        p->shared_b = 0;
        p->seg_shared_b = 0;
        p->shared_b_off = p->shared_a_off + p->seg_shared_a;
        {
            const int64_t n_pad = ((p->n + FA_NC - 1) / FA_NC) * FA_NC;

            if (p->dtype != MLL_F64 && p->k >= 1 && p->m > FA_MC &&
                p->k <= FA_SHARED_A_MAX / n_pad) {
                if (!fa_ws_segment(p->k, n_pad, sizeof(float), &p->seg_shared_b) ||
                    p->seg_shared_b > SIZE_MAX - p->shared_b_off) {
                    return MLL_E_UNSUPPORTED;
                }
                p->shared_b = 1;
            }
        }
        p->ws_need = p->shared_b_off + p->seg_shared_b;
    }
    return MLL_OK;
}

static int fa_aligned(const void *ptr, size_t elem) {
    return ((uintptr_t)ptr % (uintptr_t)elem) == 0u;
}

/*
 * Ghi +0 (mọi bit 0) vào ma trận hàng-chính rows x cols, khoảng cách hàng ld phần tử.
 * Gọi sau khi layout và khoảng byte đã kiểm, nên mọi offset nằm trong vùng của tensor.
 */
static void fa_zero_rows(void *base, int64_t rows, int64_t cols, int64_t ld, size_t elem) {
    unsigned char *dst = (unsigned char *)base;
    size_t row_bytes = (size_t)cols * elem;
    int64_t r;

    if (rows == 1 || ld == cols) {
        memset(dst, 0, (size_t)rows * row_bytes);
        return;
    }
    for (r = 0; r < rows; ++r) {
        memset(dst + (size_t)r * (size_t)ld * elem, 0, row_bytes);
    }
}

/*
 * Ghi +0 vào lát out theo chiều chính đã kiểm trong plan: hàng-chính ghi
 * theo hàng của C [M,N]; cột-chính ghi theo hàng của C^T [N,M] (tức theo
 * cột của C), ldc là khoảng cách theo chiều chính của lát. Ngữ nghĩa +0
 * không đổi; chỉ hướng duyệt bộ nhớ khác.
 */
static void fa_zero_out(unsigned char *base, const fa_plan *p) {
    if (p->out_col_major) {
        fa_zero_rows(base, p->n, p->m, p->ldc, p->elem);
    } else {
        fa_zero_rows(base, p->m, p->n, p->ldc, p->elem);
    }
}

/* ---- Đọc phần tử f32/bf16/f16 thành f32 và chuyển đổi vectơ cho packing ---- */

/*
 * Phần tử (r, c) của lát có stride (s0, s1), theo dtype f32/bf16/f16, nâng lên f32.
 * bf16/f16 đổi chính xác (helper của mll_common). Chỉ dùng cho f32/bf16/f16.
 */
static float fa_elem32(const void *base, int32_t dtype, int64_t s0, int64_t s1, int64_t r,
                       int64_t c) {
    size_t idx = (size_t)(r * s0 + c * s1);

    if (dtype == MLL_F32) {
        return ((const float *)base)[idx];
    }
    if (dtype == MLL_BF16) {
        return mll_bf16_to_f32(((const uint16_t *)base)[idx]);
    }
    return mll_f16_to_f32(((const uint16_t *)base)[idx]);
}

/*
 * Tám nửa liên tiếp thành f32. bf16: dịch trái 16 bit rồi reinterpret (chính xác với
 * mọi giá trị hữu hạn; NaN giữ nguyên payload ở bit cao thay vì ép quiet như helper
 * scalar — độ lệch payload đã ghi trong header của op). f16: chuyển đổi phần cứng
 * chính xác cho giá trị hữu hạn/subnormal; NaN so theo mặt nạ như helper scalar
 * (không khẳng định payload).
 */
static __m256 fa_load8_half(const uint16_t *src, int is_bf16) {
    if (is_bf16) {
        __m256i v = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i *)src));
        return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16));
    }
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)src));
}

/*
 * Packing B lát [k0, k0+kc) x [j0, j0+nc_tile) vào panel f32 có bề ngang pnc (panel
 * của fa_gemm_slice luôn có pnc = min(N, FA_NC) >= nc_tile). Chuyển đổi bf16/f16 nằm
 * ngay trong packing này từ bộ nhớ nguồn. Layout nguồn chỉ gồm hai dạng của ref đã
 * kiểm ở bước 7: hàng-chính (liên tiếp theo cột khi N > 1) hoặc cột-chính (liên tiếp
 * theo hàng khi K > 1); hướng liên tiếp không có dạng vectơ thì đi vòng scalar.
 * Phần tử ngoài [0,kc) x [0,nc_tile) trong panel không bao giờ được đọc.
 */
/* Transpose 8x8 float trong thanh ghi (cùng mạng với fa_store_block):
 * t_j lane i = r_i lane j. Thuần hoán vị, không phép tính FP. */
static inline void fa_transpose8_ps(__m256 r0, __m256 r1, __m256 r2, __m256 r3,
                                    __m256 r4, __m256 r5, __m256 r6, __m256 r7,
                                    __m256 *t0, __m256 *t1, __m256 *t2, __m256 *t3,
                                    __m256 *t4, __m256 *t5, __m256 *t6, __m256 *t7) {
    __m256 u00 = _mm256_unpacklo_ps(r0, r1);
    __m256 u01 = _mm256_unpackhi_ps(r0, r1);
    __m256 u02 = _mm256_unpacklo_ps(r2, r3);
    __m256 u03 = _mm256_unpackhi_ps(r2, r3);
    __m256 u04 = _mm256_unpacklo_ps(r4, r5);
    __m256 u05 = _mm256_unpackhi_ps(r4, r5);
    __m256 u06 = _mm256_unpacklo_ps(r6, r7);
    __m256 u07 = _mm256_unpackhi_ps(r6, r7);
    __m256 w0 = _mm256_shuffle_ps(u00, u02, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 w1 = _mm256_shuffle_ps(u00, u02, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 w2 = _mm256_shuffle_ps(u01, u03, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 w3 = _mm256_shuffle_ps(u01, u03, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 w4 = _mm256_shuffle_ps(u04, u06, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 w5 = _mm256_shuffle_ps(u04, u06, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 w6 = _mm256_shuffle_ps(u05, u07, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 w7 = _mm256_shuffle_ps(u05, u07, _MM_SHUFFLE(3, 2, 3, 2));
    *t0 = _mm256_permute2f128_ps(w0, w4, 0x20);
    *t1 = _mm256_permute2f128_ps(w1, w5, 0x20);
    *t2 = _mm256_permute2f128_ps(w2, w6, 0x20);
    *t3 = _mm256_permute2f128_ps(w3, w7, 0x20);
    *t4 = _mm256_permute2f128_ps(w0, w4, 0x31);
    *t5 = _mm256_permute2f128_ps(w1, w5, 0x31);
    *t6 = _mm256_permute2f128_ps(w2, w6, 0x31);
    *t7 = _mm256_permute2f128_ps(w3, w7, 0x31);
}

static void fa_pack_panel(float *restrict panel, int64_t pnc, const void *b_base,
                          int64_t b_s0, int64_t b_s1, int32_t dtype, int trans_b,
                          int64_t k0, int64_t kc, int64_t j0, int64_t nc_tile) {
    int64_t kk;
    int64_t jj;

    if (trans_b == FA_CBLAS_NO_TRANS) {
        for (kk = 0; kk < kc; ++kk) {
            float *dst = panel + kk * pnc;
            if (b_s1 == 1 && dtype == MLL_F32) {
                const float *src = (const float *)b_base + (k0 + kk) * b_s0 + j0;
                memcpy(dst, src, (size_t)nc_tile * sizeof(float));
                continue;
            }
            if (b_s1 == 1) {
                const uint16_t *src = (const uint16_t *)b_base + (k0 + kk) * b_s0 + j0;
                const int64_t vec = (nc_tile / FA_NR) * FA_NR;
                for (jj = 0; jj < vec; jj += FA_NR) {
                    _mm256_storeu_ps(dst + jj, fa_load8_half(src + jj, dtype == MLL_BF16));
                }
                for (; jj < nc_tile; ++jj) {
                    dst[jj] = dtype == MLL_BF16 ? mll_bf16_to_f32(src[jj])
                                                : mll_f16_to_f32(src[jj]);
                }
                continue;
            }
            for (jj = 0; jj < nc_tile; ++jj) {
                dst[jj] = fa_elem32(b_base, dtype, b_s0, b_s1, k0 + kk, j0 + jj);
            }
        }
        return;
    }
    /* Cột-chính: liên tiếp theo k trong một cột nguồn. Khối 8 cột
     * liên tiếp dùng transpose 8x8 trong thanh ghi (f32); cột lẻ và kc lẻ
     * giữ scatter scalar. */
    if (b_s0 == 1 && dtype == MLL_F32) {
        const int64_t jvec = (nc_tile / FA_NR) * FA_NR;
        const int64_t kvec = (kc / FA_NR) * FA_NR;
        int64_t j0b;
        for (j0b = 0; j0b < jvec; j0b += FA_NR) {
            for (kk = 0; kk < kvec; kk += FA_NR) {
                const float *src0 = (const float *)b_base + (j0 + j0b + 0) * b_s1 + k0 * b_s0 + kk;
                __m256 v0 = _mm256_loadu_ps(src0);
                __m256 v1 = _mm256_loadu_ps(src0 + 1 * b_s1);
                __m256 v2 = _mm256_loadu_ps(src0 + 2 * b_s1);
                __m256 v3 = _mm256_loadu_ps(src0 + 3 * b_s1);
                __m256 v4 = _mm256_loadu_ps(src0 + 4 * b_s1);
                __m256 v5 = _mm256_loadu_ps(src0 + 5 * b_s1);
                __m256 v6 = _mm256_loadu_ps(src0 + 6 * b_s1);
                __m256 v7 = _mm256_loadu_ps(src0 + 7 * b_s1);
                __m256 t0, t1, t2, t3, t4, t5, t6, t7;
                fa_transpose8_ps(v0, v1, v2, v3, v4, v5, v6, v7, &t0, &t1, &t2, &t3, &t4, &t5, &t6, &t7);
                _mm256_storeu_ps(panel + (kk + 0) * pnc + j0b, t0);
                _mm256_storeu_ps(panel + (kk + 1) * pnc + j0b, t1);
                _mm256_storeu_ps(panel + (kk + 2) * pnc + j0b, t2);
                _mm256_storeu_ps(panel + (kk + 3) * pnc + j0b, t3);
                _mm256_storeu_ps(panel + (kk + 4) * pnc + j0b, t4);
                _mm256_storeu_ps(panel + (kk + 5) * pnc + j0b, t5);
                _mm256_storeu_ps(panel + (kk + 6) * pnc + j0b, t6);
                _mm256_storeu_ps(panel + (kk + 7) * pnc + j0b, t7);
            }
            for (kk = kvec; kk < kc; ++kk) {
                int64_t tt;
                for (tt = 0; tt < FA_NR; ++tt) {
                    const float *src = (const float *)b_base + (j0 + j0b + tt) * b_s1 + k0 * b_s0 + kk;
                    panel[kk * pnc + j0b + tt] = *src;
                }
            }
        }
        for (jj = jvec; jj < nc_tile; ++jj) {
            const float *src = (const float *)b_base + (j0 + jj) * b_s1 + k0 * b_s0;
            for (kk = 0; kk < kc; ++kk) panel[kk * pnc + jj] = src[kk];
        }
        return;
    }
    for (jj = 0; jj < nc_tile; ++jj) {
        const int64_t off = (j0 + jj) * b_s1 + k0 * b_s0;
        const int64_t vec = (kc / FA_NR) * FA_NR;
        float tmp[FA_NR];
        int64_t t;

        if (b_s0 == 1) {
            const uint16_t *src = (const uint16_t *)b_base + off;
            for (kk = 0; kk < vec; kk += FA_NR) {
                _mm256_storeu_ps(tmp, fa_load8_half(src + kk, dtype == MLL_BF16));
                for (t = 0; t < FA_NR; ++t) {
                    panel[(kk + t) * pnc + jj] = tmp[t];
                }
            }
            for (; kk < kc; ++kk) {
                panel[kk * pnc + jj] = dtype == MLL_BF16 ? mll_bf16_to_f32(src[kk])
                                                         : mll_f16_to_f32(src[kk]);
            }
            continue;
        }
        for (kk = 0; kk < kc; ++kk) {
            panel[kk * pnc + jj] = fa_elem32(b_base, dtype, b_s0, b_s1, k0 + kk, j0 + jj);
        }
    }
}

/*
 * Packing A lát [i0, i0+mc_blk) x [k0, k0+kc) vào panel_a f32 layout [kk][r] (bề ngang
 * lda_p = mc_blk lúc dùng; dung lượng phân bổ theo kcmax x mcmax). Chỉ ghi kc x
 * mc_blk phần tử hợp lệ; phần tử ngoài không bao giờ được đọc, đúng kỷ luật như
 * panel B. Chuyển đổi bf16/f16 nằm ngay trong packing này từ bộ nhớ nguồn, dùng cùng
 * hai đường chuyển đổi với panel B: vectơ bằng fa_load8_half cho chunk bội 8, scalar
 * bằng helper của mll_common cho phần lẻ và mọi trường hợp stride không liên tiếp.
 * Layout nguồn chỉ gồm hai dạng của ref đã kiểm ở bước 7: hàng-chính (NoTrans, liên
 * tiếp theo k khi K > 1) hoặc cột-chính (Trans, liên tiếp theo hàng khi M > 1); khi
 * chiều liên tiếp có stride 1 thì vectơ hoá theo chiều đó, còn lại đi vòng scalar
 * fa_elem32 đúng semantics cũ. Không đọc A ngoài lát, không giữ con trỏ nguồn.
 */
static void fa_pack_panel_a(float *restrict panel_a, int64_t mc_blk, const void *a_base,
                            int64_t a_s0, int64_t a_s1, int32_t dtype, int trans_a,
                            int64_t i0, int64_t k0, int64_t kc) {
    const int64_t lda_p = mc_blk;
    int64_t kk;
    int64_t rr;

    if (trans_a == FA_CBLAS_NO_TRANS) {
        if (a_s1 == 1 && dtype == MLL_F32) {
            const int64_t rvec = (mc_blk / FA_NR) * FA_NR;
            const int64_t kvec = (kc / FA_NR) * FA_NR;
            int64_t r0;
            for (r0 = 0; r0 < rvec; r0 += FA_NR) {
                for (kk = 0; kk < kvec; kk += FA_NR) {
                    __m256 v0 = _mm256_loadu_ps((const float *)a_base + (i0 + r0 + 0) * a_s0 + k0 + kk);
                    __m256 v1 = _mm256_loadu_ps((const float *)a_base + (i0 + r0 + 1) * a_s0 + k0 + kk);
                    __m256 v2 = _mm256_loadu_ps((const float *)a_base + (i0 + r0 + 2) * a_s0 + k0 + kk);
                    __m256 v3 = _mm256_loadu_ps((const float *)a_base + (i0 + r0 + 3) * a_s0 + k0 + kk);
                    __m256 v4 = _mm256_loadu_ps((const float *)a_base + (i0 + r0 + 4) * a_s0 + k0 + kk);
                    __m256 v5 = _mm256_loadu_ps((const float *)a_base + (i0 + r0 + 5) * a_s0 + k0 + kk);
                    __m256 v6 = _mm256_loadu_ps((const float *)a_base + (i0 + r0 + 6) * a_s0 + k0 + kk);
                    __m256 v7 = _mm256_loadu_ps((const float *)a_base + (i0 + r0 + 7) * a_s0 + k0 + kk);
                    __m256 t0, t1, t2, t3, t4, t5, t6, t7;
                    fa_transpose8_ps(v0, v1, v2, v3, v4, v5, v6, v7, &t0, &t1, &t2, &t3, &t4, &t5, &t6, &t7);
                    _mm256_storeu_ps(panel_a + (kk + 0) * lda_p + r0, t0);
                    _mm256_storeu_ps(panel_a + (kk + 1) * lda_p + r0, t1);
                    _mm256_storeu_ps(panel_a + (kk + 2) * lda_p + r0, t2);
                    _mm256_storeu_ps(panel_a + (kk + 3) * lda_p + r0, t3);
                    _mm256_storeu_ps(panel_a + (kk + 4) * lda_p + r0, t4);
                    _mm256_storeu_ps(panel_a + (kk + 5) * lda_p + r0, t5);
                    _mm256_storeu_ps(panel_a + (kk + 6) * lda_p + r0, t6);
                    _mm256_storeu_ps(panel_a + (kk + 7) * lda_p + r0, t7);
                }
                for (; kk < kc; ++kk) {
                    int64_t tt;
                    for (tt = 0; tt < FA_NR; ++tt) {
                        panel_a[kk * lda_p + r0 + tt] =
                            ((const float *)a_base)[(i0 + r0 + tt) * a_s0 + k0 + kk];
                    }
                }
            }
            for (; r0 < mc_blk; ++r0) {
                const float *src = (const float *)a_base + (i0 + r0) * a_s0 + k0;
                float *dst_col = panel_a + r0;
                for (kk = 0; kk < kvec; kk += FA_NR) {
                    float tmp[FA_NR];
                    int t;
                    _mm256_storeu_ps(tmp, _mm256_loadu_ps(src + kk));
                    for (t = 0; t < FA_NR; ++t) dst_col[(kk + t) * lda_p] = tmp[t];
                }
                for (; kk < kc; ++kk) dst_col[kk * lda_p] = src[kk];
            }
            return;
        }
        /* Liên tiếp theo k khi a_s1 == 1: mỗi hàng nguồn chép/chuyển đúng kc phần tử
         * rồi rải vào cột của panel (nghịch đảo trục của hàng panel). */
        for (rr = 0; rr < mc_blk; ++rr) {
            float *dst_col = panel_a + rr;
            if (a_s1 == 1 && dtype == MLL_F32) {
                const float *src = (const float *)a_base + (i0 + rr) * a_s0 + k0;
                const int64_t vec = (kc / FA_NR) * FA_NR;
                int64_t t;
                for (kk = 0; kk < vec; kk += FA_NR) {
                    float tmp[FA_NR];
                    _mm256_storeu_ps(tmp, _mm256_loadu_ps(src + kk));
                    for (t = 0; t < FA_NR; ++t) {
                        dst_col[(kk + t) * lda_p] = tmp[t];
                    }
                }
                for (; kk < kc; ++kk) {
                    dst_col[kk * lda_p] = src[kk];
                }
                continue;
            }
            if (a_s1 == 1) {
                const uint16_t *src = (const uint16_t *)a_base + (i0 + rr) * a_s0 + k0;
                const int64_t vec = (kc / FA_NR) * FA_NR;
                int64_t t;
                for (kk = 0; kk < vec; kk += FA_NR) {
                    float tmp[FA_NR];
                    _mm256_storeu_ps(tmp, fa_load8_half(src + kk, dtype == MLL_BF16));
                    for (t = 0; t < FA_NR; ++t) {
                        dst_col[(kk + t) * lda_p] = tmp[t];
                    }
                }
                for (; kk < kc; ++kk) {
                    dst_col[kk * lda_p] = dtype == MLL_BF16 ? mll_bf16_to_f32(src[kk])
                                                           : mll_f16_to_f32(src[kk]);
                }
                continue;
            }
            for (kk = 0; kk < kc; ++kk) {
                dst_col[kk * lda_p] =
                    fa_elem32(a_base, dtype, a_s0, a_s1, i0 + rr, k0 + kk);
            }
        }
        return;
    }
    /* Trans: liên tiếp theo hàng khi a_s0 == 1: mỗi kk chép/chuyển đúng mc_blk phần tử
     * vào hàng panel_a[kk*lda_p..]. */
    for (kk = 0; kk < kc; ++kk) {
        float *dst = panel_a + kk * lda_p;
        if (a_s0 == 1 && dtype == MLL_F32) {
            const float *src = (const float *)a_base + i0 + (k0 + kk) * a_s1;
            memcpy(dst, src, (size_t)mc_blk * sizeof(float));
            continue;
        }
        if (a_s0 == 1) {
            const uint16_t *src = (const uint16_t *)a_base + i0 + (k0 + kk) * a_s1;
            const int64_t vec = (mc_blk / FA_NR) * FA_NR;
            for (rr = 0; rr < vec; rr += FA_NR) {
                _mm256_storeu_ps(dst + rr, fa_load8_half(src + rr, dtype == MLL_BF16));
            }
            for (; rr < mc_blk; ++rr) {
                dst[rr] = dtype == MLL_BF16 ? mll_bf16_to_f32(src[rr])
                                           : mll_f16_to_f32(src[rr]);
            }
            continue;
        }
        for (rr = 0; rr < mc_blk; ++rr) {
            dst[rr] = fa_elem32(a_base, dtype, a_s0, a_s1, i0 + rr, k0 + kk);
        }
    }
}

/*
 * Hai hằng hình học mà các kernel ở dưới viết cứng: một vectơ __m256 là FA_NR = 8 float
 * (8 cột ở micro-kernel, 8 hàng ở đuôi cột) và tile hàng có tối đa FA_MR = 6 hàng
 * (fa_cols_ladder có nhánh cho đúng 1..6 hàng). Đổi một trong hai hằng mà không viết
 * lại kernel sẽ bỏ sót ô một cách âm thầm, nên chặn ngay lúc biên dịch.
 */
_Static_assert(FA_NR == 8 && FA_MR == 6,
               "fast matmul kernels assume 8-float vector groups and row tiles of 1..6 rows");

/*
 * Micro-kernel đăng ký RROWS hàng x NG nhóm 8 cột, khuôn duy nhất cho mọi tile hàng
 * (tên fa_micro_r<RROWS>g<NG>): nạp cộng dồn của tile từ đệm, cộng dồn theo K tăng dần
 * bằng _mm256_fmadd_ps với A broadcast từ panel_a (layout [kk][r], stride hàng lda_p),
 * ghi ngược đệm.
 * - Hai cặp con trỏ/bước tách riêng: B đọc qua (bsrc, ldb), đệm qua (acc, pnc). bsrc là
 *   panel B (ldb = pnc) hoặc B nguồn khi khối đọc B thẳng (ldb = b_s0, khác bước đệm;
 *   xem fa_gemm_block32). `acc` trỏ hàng đầu của tile trong đệm, `row0` là hàng cục bộ
 *   đầu tiên của tile trong panel_a, `c0` là cột cục bộ đầu tiên trong tile NC.
 * - Số chuỗi độc lập: FMA của lõi đích có độ trễ 4 chu kỳ trên 2 cổng, nên cần ít nhất
 *   2 x 4 = 8 chuỗi cộng dồn độc lập để FMA sau không phải đợi FMA trước; tile RROWS
 *   hàng x 8 cột chỉ có RROWS chuỗi. Mỗi thể hiện ở dưới chọn NG để RROWS x NG >= 8 khi
 *   đủ cột, trong giới hạn 15 thanh ghi ymm: RROWS x NG accumulator + NG vectơ B + 1
 *   broadcast A. Vòng kk không ghi bộ nhớ nên mỗi vectơ B chỉ nạp một lần mỗi kk rồi
 *   dùng lại cho mọi hàng; khi RROWS = 1, vectơ B chỉ dùng một lần nên được gộp làm
 *   toán hạng bộ nhớ của FMA (1 x 64: 8 accumulator + 1 broadcast).
 * - Trùng bit với kernel 8 cột trước đây: mỗi ô (r, c) nạp acc từ đệm, nhận đúng một
 *   _mm256_fmadd_ps(a, b, acc) cho mỗi cặp (kk, r) theo kk tăng dần, rồi ghi về đúng
 *   chỗ đã nạp. Các ô không phụ thuộc nhau nên việc xen hàng và nhóm cột trong một bước
 *   kk không đổi phép tính của ô nào; K không bị tách ra nhiều accumulator.
 * Tiền điều kiện (fa_cols_ladder bảo đảm): tile có ít nhất RROWS hàng và
 * c0 + NG * FA_NR <= vec_cols, nên mọi lần đọc/ghi nằm trong B (panel hoặc nguồn, đúng
 * các phần tử panel B chứa), panel_a và tile.
 */
#define FA_MICRO(RROWS, NG)                                                                \
    static void fa_micro_r##RROWS##g##NG(const float *restrict bsrc, int64_t ldb,          \
                                         const float *restrict panel_a, int64_t lda_p,     \
                                         int64_t row0, int64_t kc, float *restrict acc,    \
                                         int64_t pnc, int64_t c0) {                        \
        __m256 accv[RROWS][NG];                                                            \
        int64_t r;                                                                         \
        int64_t g;                                                                         \
        int64_t kk;                                                                        \
        for (r = 0; r < RROWS; ++r) {                                                      \
            for (g = 0; g < NG; ++g) {                                                     \
                accv[r][g] = _mm256_loadu_ps(acc + r * pnc + c0 + g * FA_NR);              \
            }                                                                              \
        }                                                                                  \
        for (kk = 0; kk < kc; ++kk) {                                                      \
            const float *bp = bsrc + kk * ldb + c0;                                        \
            const float *ap = panel_a + kk * lda_p + row0;                                 \
            for (r = 0; r < RROWS; ++r) {                                                  \
                const __m256 av = _mm256_broadcast_ss(ap + r);                             \
                for (g = 0; g < NG; ++g) {                                                 \
                    accv[r][g] = _mm256_fmadd_ps(av, _mm256_loadu_ps(bp + g * FA_NR),      \
                                                 accv[r][g]);                              \
                }                                                                          \
            }                                                                              \
        }                                                                                  \
        for (r = 0; r < RROWS; ++r) {                                                      \
            for (g = 0; g < NG; ++g) {                                                     \
                _mm256_storeu_ps(acc + r * pnc + c0 + g * FA_NR, accv[r][g]);              \
            }                                                                              \
        }                                                                                  \
    }

FA_MICRO(1, 8)
FA_MICRO(1, 4)
FA_MICRO(1, 2)
FA_MICRO(1, 1)
FA_MICRO(2, 4)
FA_MICRO(2, 2)
FA_MICRO(2, 1)
FA_MICRO(3, 3)
FA_MICRO(3, 2)
FA_MICRO(3, 1)
FA_MICRO(4, 2)
FA_MICRO(4, 1)
FA_MICRO(5, 2)
FA_MICRO(5, 1)
FA_MICRO(6, 2)
FA_MICRO(6, 1)

#undef FA_MICRO

/*
 * Phủ phần cột bội 8 [0, vec_cols) của một tile mr hàng bằng thang kernel: kernel rộng
 * nhất còn vừa (c0 + NG * FA_NR <= vec_cols) chạy tới khi hết chỗ, rồi hẹp dần tới
 * NG = 1; vec_cols là bội FA_NR nên bậc NG = 1 phủ hết phần còn lại. Mỗi nhóm 8 cột
 * thuộc đúng một lời gọi kernel, nên kết quả không phụ thuộc cách chia nhóm cột.
 * Điểm gọi duy nhất (fa_gemm_block32) truyền 1 <= mr <= FA_MR; nhánh default không tới
 * được và cố ý không gọi kernel nào, để mr sai không bao giờ dẫn tới đọc/ghi ngoài khối.
 */
#define FA_LADDER(RROWS, NG)                                                               \
    do {                                                                                   \
        for (; c0 + (NG) * FA_NR <= vec_cols; c0 += (NG) * FA_NR) {                        \
            fa_micro_r##RROWS##g##NG(bsrc, ldb, panel_a, lda_p, row0, kc, tile, pnc, c0);  \
        }                                                                                  \
    } while (0)

static void fa_cols_ladder(int64_t mr, const float *restrict bsrc, int64_t ldb,
                           const float *restrict panel_a, int64_t lda_p, int64_t row0,
                           int64_t kc, float *restrict tile, int64_t pnc, int64_t vec_cols) {
    int64_t c0 = 0;

    switch (mr) {
    case 1:
        FA_LADDER(1, 8);
        FA_LADDER(1, 4);
        FA_LADDER(1, 2);
        FA_LADDER(1, 1);
        break;
    case 2:
        FA_LADDER(2, 4);
        FA_LADDER(2, 2);
        FA_LADDER(2, 1);
        break;
    case 3:
        FA_LADDER(3, 3);
        FA_LADDER(3, 2);
        FA_LADDER(3, 1);
        break;
    case 4:
        FA_LADDER(4, 2);
        FA_LADDER(4, 1);
        break;
    case 5:
        FA_LADDER(5, 2);
        FA_LADDER(5, 1);
        break;
    case 6:
        FA_LADDER(6, 2);
        FA_LADDER(6, 1);
        break;
    default:
        break; /* không tới được, xem chú thích ở trên */
    }
}

#undef FA_LADDER

/*
 * Đuôi cột lẻ theo hàng, một cột c của NG nhóm 8 hàng liền nhau bắt đầu ở hàng cục bộ
 * r0 của khối (tên fa_tail_rows_g<NG>). Panel A bố cục [kk][r] nên 8 hàng liền nhau là
 * 8 float liền nhau: vectơ A của nhóm g lấy từ panel_a + kk * lda_p + r0 + 8g, mỗi lane
 * là một ô. Mỗi kk: bv là B[kk][c] broadcast, rồi vacc = vacc + (a * bv) bằng
 * _mm256_mul_ps rồi _mm256_add_ps tách riêng (intrinsic không bao giờ gộp thành FMA),
 * đúng phép tính của vòng scalar s = s + a * b: hai lần làm tròn, kk tăng dần, từng lane
 * độc lập, nên mọi kết quả không NaN và vị trí NaN trùng bit với vòng scalar. Giá trị
 * đệm của cột c (bước pnc giữa hai hàng) nạp và ghi qua mảng tmp[FA_NR] trên stack, một
 * lần mỗi nhóm mỗi panel KC. Vectơ A chỉ dùng một lần mỗi kk nên compiler gộp được làm
 * toán hạng bộ nhớ của phép nhân.
 * NG <= 4: nhân và cộng tách riêng là 2 phép FP cho mỗi vectơ ô, lõi đích chạy 2 phép
 * FP mỗi chu kỳ nên trần là 1 vectơ ô mỗi chu kỳ; chuỗi cộng dồn của một nhóm có độ trễ
 * 4 chu kỳ nên 4 nhóm đã đủ đạt trần. NG = 8 đo không nhanh hơn, và gcc khi đó giữ thêm
 * bản sao bộ nhớ của mảng vacc (8 lần ghi stack mỗi kk).
 * Payload NaN: khi cả a lẫn b là NaN, x86 trả NaN của toán hạng nguồn thứ nhất, và vì
 * phép nhân giao hoán nên thứ tự toán hạng máy do compiler chọn, ở cả đây lẫn vòng
 * scalar. Ở đây vectơ A là toán hạng bộ nhớ (chỉ được đứng ở nguồn thứ hai) nên kết quả
 * mang NaN của b; vòng scalar bản trước (gcc) mang NaN của a. NaN chỉ so theo mặt
 * nạ (không cam kết payload); ép thứ tự cần inline asm nên không làm.
 * Tiền điều kiện (fa_tail_cols_rows bảo đảm): r0 + NG * FA_NR <= số hàng của khối
 * (= lda_p) và c thuộc [vec_cols, nc_tile), nên mọi lần đọc/ghi nằm trong panel_a, B
 * (panel hoặc nguồn) và đệm.
 */
#define FA_TAIL_ROWS(NG)                                                                   \
    static void fa_tail_rows_g##NG(const float *restrict bsrc, int64_t ldb,                \
                                   const float *restrict panel_a, int64_t lda_p,           \
                                   int64_t r0, int64_t kc, float *restrict acc,            \
                                   int64_t pnc, int64_t c) {                               \
        __m256 vacc[NG];                                                                   \
        float tmp[FA_NR];                                                                  \
        int64_t g;                                                                         \
        int64_t i;                                                                         \
        int64_t kk;                                                                        \
        for (g = 0; g < NG; ++g) {                                                         \
            for (i = 0; i < FA_NR; ++i) {                                                  \
                tmp[i] = acc[(r0 + g * FA_NR + i) * pnc + c];                              \
            }                                                                              \
            vacc[g] = _mm256_loadu_ps(tmp);                                                \
        }                                                                                  \
        for (kk = 0; kk < kc; ++kk) {                                                      \
            const __m256 bv = _mm256_broadcast_ss(bsrc + kk * ldb + c);                    \
            const float *ap = panel_a + kk * lda_p + r0;                                   \
            for (g = 0; g < NG; ++g) {                                                     \
                const __m256 av = _mm256_loadu_ps(ap + g * FA_NR);                         \
                vacc[g] = _mm256_add_ps(vacc[g], _mm256_mul_ps(av, bv));                   \
            }                                                                              \
        }                                                                                  \
        for (g = 0; g < NG; ++g) {                                                         \
            _mm256_storeu_ps(tmp, vacc[g]);                                                \
            for (i = 0; i < FA_NR; ++i) {                                                  \
                acc[(r0 + g * FA_NR + i) * pnc + c] = tmp[i];                              \
            }                                                                              \
        }                                                                                  \
    }

FA_TAIL_ROWS(4)
FA_TAIL_ROWS(2)
FA_TAIL_ROWS(1)

#undef FA_TAIL_ROWS

/*
 * Đuôi cột lẻ [c_begin, c_end) (< 8 cột cuối của tile NC) cho mọi hàng của khối mc_blk
 * hàng, tính theo hàng; fa_gemm_block32 gọi một lần mỗi panel KC, sau mọi tile hàng
 * của phần cột bội 8. Lý do: tính theo từng hàng thì mỗi ô đuôi là một chuỗi cộng nối
 * tiếp theo K và đuôi có < 8 cột nên không vectơ hoá được theo cột; theo hàng, mỗi kk
 * có tới 4 chuỗi vectơ độc lập (32 ô).
 * Với mỗi cột c: thang 4/2/1 nhóm 8 hàng (fa_tail_rows_g<NG>; khối 64 hàng là hai lần
 * 4 nhóm), rồi hàng lẻ (< 8) giữ vòng scalar cũ s = s + a * b. Nhân và cộng tách riêng
 * ở cả hai đường (phần scalar nhờ
 * -ffp-contract=off của cflags-fast.txt), khác FMA của phần cột bội 8 vài ULP; hình dạng
 * NaN giữ nguyên (0*Inf vẫn NaN qua phép nhân). Mỗi ô đuôi nhận đúng chuỗi phép tính
 * như vòng scalar cũ theo kk tăng dần (payload NaN xem fa_tail_rows_g<NG>); các ô độc
 * lập nên đổi thứ tự duyệt ô không đổi kết quả ô nào.
 */
static void fa_tail_cols_rows(const float *restrict bsrc, int64_t ldb,
                              const float *restrict panel_a, int64_t lda_p, int64_t mc_blk,
                              int64_t kc, float *restrict acc, int64_t pnc, int64_t c_begin,
                              int64_t c_end) {
    int64_t c;

    for (c = c_begin; c < c_end; ++c) {
        int64_t r0 = 0;
        int64_t r;
        int64_t kk;

        for (; r0 + 4 * FA_NR <= mc_blk; r0 += 4 * FA_NR) {
            fa_tail_rows_g4(bsrc, ldb, panel_a, lda_p, r0, kc, acc, pnc, c);
        }
        for (; r0 + 2 * FA_NR <= mc_blk; r0 += 2 * FA_NR) {
            fa_tail_rows_g2(bsrc, ldb, panel_a, lda_p, r0, kc, acc, pnc, c);
        }
        for (; r0 + FA_NR <= mc_blk; r0 += FA_NR) {
            fa_tail_rows_g1(bsrc, ldb, panel_a, lda_p, r0, kc, acc, pnc, c);
        }
        for (r = r0; r < mc_blk; ++r) {
            float s = acc[r * pnc + c];

            for (kk = 0; kk < kc; ++kk) {
                s = s + panel_a[kk * lda_p + r] * bsrc[kk * ldb + c];
            }
            acc[r * pnc + c] = s;
        }
    }
}

/* Ghi đệm cộng dồn của một khối MC hàng xuống out theo chiều chính của lát.
 * Hàng-chính: ghi từng hàng liên tiếp từ acc như cũ (vector ở phần bội 8, scalar
 * ở đuôi cột); micro-kernel và tail đã cộng dồn vào acc nên ở đây chỉ chép.
 * Cột-chính: phần tử (i0 + r, j0 + c) nằm ở (j0 + c) * ldc + i0 + r, nên chép
 * từng phần tử từ acc với chỉ số đã hoán (đọc thẳng đệm cộng dồn, không qua
 * mảng tạm ngăn xếp); thứ tự phép tính và số lần làm tròn không đổi.
 * bf16/f16 hẹp đúng một lần ở đây bằng helper RNE của mll_common ở cả
 * hai chiều chính. */
static void fa_store_block(const float *restrict acc, int64_t mc_blk, int64_t pnc,
                           void *out_base, int64_t i0, int64_t j0, int64_t nc_tile,
                           int64_t ldc, int32_t dtype, int out_col_major) {
    const int64_t vec = (nc_tile / FA_NR) * FA_NR;
    int64_t r;
    int64_t c;

    if (out_col_major) {
        if (dtype == MLL_F32) {
            float *out32 = (float *)out_base;
            /* Khối 8x8 transpose trong thanh ghi cho phần bội 8
             * của cả hai chiều; thuần chuyển vị, không phép tính FP nên
             * bit-exact với vòng scalar (kể cả payload NaN). Mép lẻ giữ
             * vòng scalar, không đọc/ghi ngoài [tile). */
            const int64_t rvec = (mc_blk / FA_NR) * FA_NR;
            const int64_t cvec = (nc_tile / FA_NR) * FA_NR;
            int64_t r0;
            int64_t c0;
            for (r0 = 0; r0 < rvec; r0 += FA_NR) {
                for (c0 = 0; c0 < cvec; c0 += FA_NR) {
                    __m256 v0 = _mm256_loadu_ps(acc + (r0 + 0) * pnc + c0);
                    __m256 v1 = _mm256_loadu_ps(acc + (r0 + 1) * pnc + c0);
                    __m256 v2 = _mm256_loadu_ps(acc + (r0 + 2) * pnc + c0);
                    __m256 v3 = _mm256_loadu_ps(acc + (r0 + 3) * pnc + c0);
                    __m256 v4 = _mm256_loadu_ps(acc + (r0 + 4) * pnc + c0);
                    __m256 v5 = _mm256_loadu_ps(acc + (r0 + 5) * pnc + c0);
                    __m256 v6 = _mm256_loadu_ps(acc + (r0 + 6) * pnc + c0);
                    __m256 v7 = _mm256_loadu_ps(acc + (r0 + 7) * pnc + c0);
                    __m256 u00 = _mm256_unpacklo_ps(v0, v1);
                    __m256 u01 = _mm256_unpackhi_ps(v0, v1);
                    __m256 u02 = _mm256_unpacklo_ps(v2, v3);
                    __m256 u03 = _mm256_unpackhi_ps(v2, v3);
                    __m256 u04 = _mm256_unpacklo_ps(v4, v5);
                    __m256 u05 = _mm256_unpackhi_ps(v4, v5);
                    __m256 u06 = _mm256_unpacklo_ps(v6, v7);
                    __m256 u07 = _mm256_unpackhi_ps(v6, v7);
                    __m256 w0 = _mm256_shuffle_ps(u00, u02, _MM_SHUFFLE(1, 0, 1, 0));
                    __m256 w1 = _mm256_shuffle_ps(u00, u02, _MM_SHUFFLE(3, 2, 3, 2));
                    __m256 w2 = _mm256_shuffle_ps(u01, u03, _MM_SHUFFLE(1, 0, 1, 0));
                    __m256 w3 = _mm256_shuffle_ps(u01, u03, _MM_SHUFFLE(3, 2, 3, 2));
                    __m256 w4 = _mm256_shuffle_ps(u04, u06, _MM_SHUFFLE(1, 0, 1, 0));
                    __m256 w5 = _mm256_shuffle_ps(u04, u06, _MM_SHUFFLE(3, 2, 3, 2));
                    __m256 w6 = _mm256_shuffle_ps(u05, u07, _MM_SHUFFLE(1, 0, 1, 0));
                    __m256 w7 = _mm256_shuffle_ps(u05, u07, _MM_SHUFFLE(3, 2, 3, 2));
                    _mm256_storeu_ps(out32 + (j0 + c0 + 0) * ldc + i0 + r0,
                                     _mm256_permute2f128_ps(w0, w4, 0x20));
                    _mm256_storeu_ps(out32 + (j0 + c0 + 1) * ldc + i0 + r0,
                                     _mm256_permute2f128_ps(w1, w5, 0x20));
                    _mm256_storeu_ps(out32 + (j0 + c0 + 2) * ldc + i0 + r0,
                                     _mm256_permute2f128_ps(w2, w6, 0x20));
                    _mm256_storeu_ps(out32 + (j0 + c0 + 3) * ldc + i0 + r0,
                                     _mm256_permute2f128_ps(w3, w7, 0x20));
                    _mm256_storeu_ps(out32 + (j0 + c0 + 4) * ldc + i0 + r0,
                                     _mm256_permute2f128_ps(w0, w4, 0x31));
                    _mm256_storeu_ps(out32 + (j0 + c0 + 5) * ldc + i0 + r0,
                                     _mm256_permute2f128_ps(w1, w5, 0x31));
                    _mm256_storeu_ps(out32 + (j0 + c0 + 6) * ldc + i0 + r0,
                                     _mm256_permute2f128_ps(w2, w6, 0x31));
                    _mm256_storeu_ps(out32 + (j0 + c0 + 7) * ldc + i0 + r0,
                                     _mm256_permute2f128_ps(w3, w7, 0x31));
                }
            }
            for (r = 0; r < mc_blk; ++r) {
                const float *src = acc + r * pnc;
                const int64_t c_from = (r < rvec) ? cvec : 0;
                for (c = c_from; c < nc_tile; ++c) {
                    out32[(j0 + c) * ldc + i0 + r] = src[c];
                }
            }
            return;
        }
        {
            uint16_t *out16 = (uint16_t *)out_base;
            const int is_bf16 = (dtype == MLL_BF16);
            for (r = 0; r < mc_blk; ++r) {
                const float *src = acc + r * pnc;
                for (c = 0; c < nc_tile; ++c) {
                    out16[(j0 + c) * ldc + i0 + r] =
                        is_bf16 ? mll_f32_to_bf16(src[c]) : mll_f32_to_f16(src[c]);
                }
            }
        }
        return;
    }
    if (dtype == MLL_F32) {
        float *out32 = (float *)out_base;
        for (r = 0; r < mc_blk; ++r) {
            float *dst = out32 + (i0 + r) * ldc + j0;
            const float *src = acc + r * pnc;
            int64_t c0;
            for (c0 = 0; c0 < vec; c0 += FA_NR) {
                _mm256_storeu_ps(dst + c0, _mm256_loadu_ps(src + c0));
            }
            for (c = vec; c < nc_tile; ++c) {
                dst[c] = src[c];
            }
        }
        return;
    }
    {
        uint16_t *out16 = (uint16_t *)out_base;
        const int is_bf16 = (dtype == MLL_BF16);
        for (r = 0; r < mc_blk; ++r) {
            uint16_t *dst = out16 + (i0 + r) * ldc + j0;
            const float *src = acc + r * pnc;
            for (c = 0; c < nc_tile; ++c) {
                dst[c] = is_bf16 ? mll_f32_to_bf16(src[c]) : mll_f32_to_f16(src[c]);
            }
        }
    }
}

/*
 * Một lát GEMM f32/bf16/f16 bằng khối: mọi lát batch, matvec và đuôi lẻ đi cùng đường
 * này. Việc chia thành lưới tile khối hàng FA_MC x dải cột FA_NC trên output rời
 * nhau: task = jb * row_blocks + ib là khối hàng i0 = ib * FA_MC của dải cột
 * j0 = jb * FA_NC (đúng thứ tự vòng cột ngoài/hàng trong của bản đơn luồng cũ, nên
 * đường đơn luồng chạy cùng dãy task, cùng slot 0). Mỗi task tự đủ: xóa acc của
 * slot, loop K theo FA_KC. Panel A và B đóng gói tại chỗ trong slot, hoặc đọc từ đoạn dùng chung cả lượt khi lượt có (fa_pack_shared_a/b, xem fa_plan_layout); khối đọc B thẳng bỏ panel
 * B, xem fa_gemm_block32) rồi cộng dồn, ghi out theo chiều chính của lát. Vì mỗi ô
 * out thuộc đúng một task và thứ tự cộng theo K trong từng ô không đổi (đúng thân
 * vòng cũ), phép cộng/K và kết quả hữu hạn của đa luồng khớp đơn luồng theo thiết
 * kế cho mọi shape; NaN so theo mặt nạ
 * (payload bf16 vectơ/scalar có thể khác); không có cộng dồn chéo task. `ws` trỏ slot 0; slot s ở ws + s * p->slot_bytes,
 * mỗi slot gồm panel A ở đầu, tiếp theo là panel B và đệm cộng dồn sau cả hai đoạn
 * panel (acc = slot + p->seg_panel_a + p->seg_panel); tiền điều
 * kiện (đã kiểm ở bước 9) là ws không giao out/a/b, nên restrict trên panel/acc, và
 * trên B nguồn khi đọc thẳng (chỉ đọc), là đúng. Chiều chính của out (hàng/cột) chỉ
 * đổi chỗ ghi trong fa_store_block, không đổi phép tính nên hợp đồng trên giữ cho cả
 * hai dạng (hữu hạn khớp theo thiết kế; NaN so theo mặt nạ).
 */
typedef struct fa_task32_ctx {
    fa_executor *exec;
    const void *a_base;
    const void *b_base;
    void *out_base;
    int64_t a_s0;
    int64_t a_s1;
    int64_t b_s0;
    int64_t b_s1;
    const fa_plan *p;
    void *ws;
    int64_t row_blocks; /* ceil(M / FA_MC) */
    float *shared_a;    /* panel A dùng chung cả lượt (ws), NULL khi đóng gói tại chỗ */
    float *shared_b;    /* panel B dùng chung cả lượt (ws), NULL khi đóng gói tại chỗ */
} fa_task32_ctx;

static void fa_gemm_block32(const fa_task32_ctx *c, int64_t i0, int64_t j0, int slot) {
    const fa_plan *p = c->p;
    unsigned char *slot_ptr = (unsigned char *)c->ws + (size_t)slot * p->slot_bytes;
    float *panel_a = (float *)slot_ptr;
    float *panel = (float *)(slot_ptr + p->seg_panel_a);
    float *acc = (float *)(slot_ptr + p->seg_panel_a + p->seg_panel);
    const int64_t pnc = p->panel_cols;
    const int64_t nc_tile = p->n - j0 < FA_NC ? p->n - j0 : FA_NC;
    const int64_t vec_cols = (nc_tile / FA_NR) * FA_NR;
    const int64_t mc_blk = p->m - i0 < FA_MC ? p->m - i0 : FA_MC;
    const int64_t lda_p = mc_blk;
    /* Đọc B thẳng từ nguồn với bước b_s0, bỏ chép vào panel rồi đọc lại, khi B là f32
     * không chuyển vị, liên tiếp theo cột (b_s1 == 1) và khối thuộc một trong hai ca:
     * - chỉ có một tile hàng (mc_blk <= FA_MR): mỗi phần tử B được dùng đúng một lần;
     * - chỉ có cột đuôi (vec_cols == 0, tức nc_tile < 8: N < 8, hoặc khối cột cuối khi
     *   N mod 64 là 1..7), mọi mc_blk: fa_cols_ladder không gọi kernel nào, chỉ
     *   fa_tail_cols_rows đọc B, tại bsrc[kk * ldb + c] với kk < kc và c < nc_tile, nên chỉ
     *   chạm phần tử thật của B như khi đọc panel; panel 1..7 cột tốn một lời gọi memcpy
     *   4..28 byte cho mỗi hàng kk.
     * Cả hai ca chỉ đọc các phần tử [k0, k0 + kc) x [j0, j0 + nc_tile) của lát B, đúng các
     * giá trị mà fa_pack_panel memcpy vào panel trong cùng điều kiện, và phép tính của mỗi
     * ô chỉ khác địa chỉ đọc B, nên kết quả và vùng đọc không đổi. restrict vẫn đúng: B
     * nguồn chỉ được đọc và không giao ws (bước 9). */
    const int b_direct = (mc_blk <= FA_MR || vec_cols == 0) && p->dtype == MLL_F32 &&
                         p->trans_b == FA_CBLAS_NO_TRANS && c->b_s1 == 1;
    int64_t k0;
    int64_t r0;

    memset(acc, 0, (size_t)(mc_blk * pnc) * sizeof(float));
    for (k0 = 0; k0 < p->k; k0 += FA_KC) {
        const int64_t kc = p->k - k0 < FA_KC ? p->k - k0 : FA_KC;
        const float *bsrc = panel;
        int64_t ldb = pnc;
        /* Panel A của khối hàng này. Khi lượt đã đóng gói A một lần vào ws dùng chung
         * (c->shared_a, xem fa_pack_shared_a), đọc thẳng từ đó: cùng bố cục (lda_p = mc_blk)
         * và cùng giá trị với panel đóng gói tại chỗ, nên phép tính không đổi. */
        const float *pa = c->shared_a ? c->shared_a + i0 * p->k + mc_blk * k0 : panel_a;

        if (!c->shared_a) {
            fa_pack_panel_a(panel_a, mc_blk, c->a_base, c->a_s0, c->a_s1, p->dtype,
                            p->trans_a, i0, k0, kc);
        }
        if (b_direct) {
            bsrc = (const float *)c->b_base + k0 * c->b_s0 + j0;
            ldb = c->b_s0;
        } else if (c->shared_b) {
            /* Panel B đã đóng gói một lần cho cả lượt (fa_pack_shared_b): cùng bố cục, ld = pnc,
             * cùng giá trị với fa_pack_panel tại chỗ. */
            bsrc = c->shared_b + j0 * p->k + k0 * pnc;
            ldb = pnc;
        } else {
            fa_pack_panel(panel, pnc, c->b_base, c->b_s0, c->b_s1, p->dtype, p->trans_b,
                          k0, kc, j0, nc_tile);
        }
        /* Phần cột bội 8: từng tile FA_MR hàng (tile cuối của khối có thể 1..5 hàng)
         * đi thang kernel của fa_cols_ladder. */
        for (r0 = 0; r0 < mc_blk; r0 += FA_MR) {
            const int64_t mr = mc_blk - r0 < FA_MR ? mc_blk - r0 : FA_MR;

            fa_cols_ladder(mr, bsrc, ldb, pa, lda_p, r0, kc, acc + r0 * pnc, pnc,
                           vec_cols);
        }
        /* Cột đuôi [vec_cols, nc_tile): một lời gọi cho mọi hàng của khối, sau mọi tile
         * hàng của panel KC này. Ô đuôi rời ô cột bội 8, và mỗi ô đuôi vẫn cộng dồn theo
         * kk tăng dần trong panel, panel KC tăng dần, nên dời chỗ gọi ra khỏi vòng tile
         * không đổi phép tính của ô nào. */
        if (vec_cols < nc_tile) {
            fa_tail_cols_rows(bsrc, ldb, pa, lda_p, mc_blk, kc, acc, pnc, vec_cols,
                              nc_tile);
        }
    }
    fa_store_block(acc, mc_blk, pnc, c->out_base, i0, j0, nc_tile, p->ldc,
                   p->dtype, p->out_col_major);
}

static void fa_task32(void *vctx, int64_t task, int slot) {
    const fa_task32_ctx *c = (const fa_task32_ctx *)vctx;
    const int64_t ib = task % c->row_blocks;
    const int64_t jb = task / c->row_blocks;

    fa_gemm_block32(c, ib * FA_MC, jb * FA_NC, slot);
}

/*
 * ---- Một hàng: M == 1, f32, B liền theo cột ----
 *
 * Shape của mỗi bước decode. Lưới tile đi từng dải 64 cột qua mọi hàng B nên mỗi hàng B chỉ
 * được đọc 256 byte rồi nhảy sang trang khác; ở đây mỗi nhóm FA_ROW_GROUP hàng B được đọc
 * trọn bề ngang rồi mới sang nhóm sau. Mỗi ô out vẫn là đúng dãy phép của mode vec/tail:
 * +0, rồi theo k tăng dần FMA(acc, a_k, b_kj) ở cột bội 8, nhân rồi cộng tách ở cột đuôi,
 * nên trùng bit với lưới tile (NaN so theo mặt nạ). Cộng dồn thẳng vào out (đã kiểm không
 * giao a, b), không dùng ws. Đa luồng chia cột thành đoạn liền rời nhau. Lưới tile với một
 * hàng chỉ có một chuỗi FMA phụ thuộc nhau cho mỗi 8 cột (nghẽn ở độ trễ), nên N = FA_NC cũng
 * đi đường này, cộng cả 64 cột một lượt bằng 8 thanh ghi độc lập: B được đọc liền mạch. N lớn
 * hơn giữ cách gom hàng: đi dọc K theo dải 64 cột sẽ nhảy quãng và chậm hơn (đã đo ở N = 256).
 */
enum {
    FA_ROW_GROUP = 8,
    FA_ROW_CHUNK = 16,
    /* N * K tối thiểu để chia luồng. Đo ở 2 luồng (i7-6500U), 1 luồng so 2 luồng, µs:
     * 512x512 22,3 so 24,6; 1024x256 23,3 so 26,6; 512x2048 147 so 127. */
    FA_ROW_PAR_MIN_WORK = 1 << 20
};

typedef struct fa_row_ctx {
    const float *a;
    const float *b;
    float *out;
    int64_t a_step; /* bước theo K của hàng A */
    int64_t ldb;    /* bước theo K của B */
    int64_t k;
    int64_t n;
    int64_t chunk;  /* số cột mỗi task, bội FA_ROW_CHUNK */
} fa_row_ctx;

static int fa_row_eligible(const fa_plan *p, int64_t b_s1) {
    return p->m == 1 && p->n >= FA_NC && p->dtype == MLL_F32 &&
           p->trans_b == FA_CBLAS_NO_TRANS && b_s1 == 1 &&
           (!p->out_col_major || p->ldc == 1);
}

/* Cột [c0, c1); c0 là bội 8. */
/* N = 64: mỗi ô là +0 rồi FMA theo k tăng dần, 8 thanh ghi cộng dồn độc lập. */
static void fa_row_wide(const fa_row_ctx *c) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    __m256 s4 = _mm256_setzero_ps(), s5 = _mm256_setzero_ps();
    __m256 s6 = _mm256_setzero_ps(), s7 = _mm256_setzero_ps();
    float *out = c->out;
    int64_t k;

    for (k = 0; k < c->k; ++k) {
        const float *b = c->b + k * c->ldb;
        const __m256 av = _mm256_broadcast_ss(c->a + k * c->a_step);

        s0 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b), s0);
        s1 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 8), s1);
        s2 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 16), s2);
        s3 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 24), s3);
        s4 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 32), s4);
        s5 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 40), s5);
        s6 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 48), s6);
        s7 = _mm256_fmadd_ps(av, _mm256_loadu_ps(b + 56), s7);
    }
    _mm256_storeu_ps(out, s0);
    _mm256_storeu_ps(out + 8, s1);
    _mm256_storeu_ps(out + 16, s2);
    _mm256_storeu_ps(out + 24, s3);
    _mm256_storeu_ps(out + 32, s4);
    _mm256_storeu_ps(out + 40, s5);
    _mm256_storeu_ps(out + 48, s6);
    _mm256_storeu_ps(out + 56, s7);
}

static void fa_row_range(const fa_row_ctx *c, int64_t c0, int64_t c1) {
    if (c->n == FA_NC && c0 == 0 && c1 == FA_NC) {
        fa_row_wide(c);
        return;
    }
    const int64_t vec_end = c0 + ((c1 - c0) / FA_NR) * FA_NR;
    float *restrict out = c->out;
    int64_t k = 0;
    int64_t j;

    memset(out + c0, 0, (size_t)(c1 - c0) * sizeof(float));
    for (; k + FA_ROW_GROUP <= c->k; k += FA_ROW_GROUP) {
        const float *b = c->b + k * c->ldb;
        const int64_t ld = c->ldb;
        float av[FA_ROW_GROUP];
        __m256 v0, v1, v2, v3, v4, v5, v6, v7;

        for (j = 0; j < FA_ROW_GROUP; ++j) {
            av[j] = c->a[(k + j) * c->a_step];
        }
        v0 = _mm256_broadcast_ss(av + 0);
        v1 = _mm256_broadcast_ss(av + 1);
        v2 = _mm256_broadcast_ss(av + 2);
        v3 = _mm256_broadcast_ss(av + 3);
        v4 = _mm256_broadcast_ss(av + 4);
        v5 = _mm256_broadcast_ss(av + 5);
        v6 = _mm256_broadcast_ss(av + 6);
        v7 = _mm256_broadcast_ss(av + 7);
        for (j = c0; j < vec_end; j += FA_NR) {
            const float *q = b + j;
            __m256 acc = _mm256_loadu_ps(out + j);

            acc = _mm256_fmadd_ps(v0, _mm256_loadu_ps(q), acc);
            acc = _mm256_fmadd_ps(v1, _mm256_loadu_ps(q + ld), acc);
            acc = _mm256_fmadd_ps(v2, _mm256_loadu_ps(q + 2 * ld), acc);
            acc = _mm256_fmadd_ps(v3, _mm256_loadu_ps(q + 3 * ld), acc);
            acc = _mm256_fmadd_ps(v4, _mm256_loadu_ps(q + 4 * ld), acc);
            acc = _mm256_fmadd_ps(v5, _mm256_loadu_ps(q + 5 * ld), acc);
            acc = _mm256_fmadd_ps(v6, _mm256_loadu_ps(q + 6 * ld), acc);
            acc = _mm256_fmadd_ps(v7, _mm256_loadu_ps(q + 7 * ld), acc);
            _mm256_storeu_ps(out + j, acc);
        }
    }
    for (; k < c->k; ++k) {
        const float *b = c->b + k * c->ldb;
        const __m256 av = _mm256_broadcast_ss(c->a + k * c->a_step);

        for (j = c0; j < vec_end; j += FA_NR) {
            _mm256_storeu_ps(out + j, _mm256_fmadd_ps(av, _mm256_loadu_ps(b + j),
                                                      _mm256_loadu_ps(out + j)));
        }
    }
    for (j = vec_end; j < c1; ++j) {
        float acc = 0.0f;

        for (k = 0; k < c->k; ++k) {
            const float prod = c->a[k * c->a_step] * c->b[k * c->ldb + j];
            acc = acc + prod;
        }
        out[j] = acc;
    }
}

static void fa_row_task(void *vctx, int64_t task, int slot) {
    const fa_row_ctx *c = (const fa_row_ctx *)vctx;
    const int64_t c0 = task * c->chunk;

    (void)slot;
    fa_row_range(c, c0, c->n - c0 < c->chunk ? c->n : c0 + c->chunk);
}

static void fa_row_slice(const fa_executor *exec, const void *a_base, const void *b_base,
                         void *out_base, int64_t a_s1, int64_t b_s0, const fa_plan *p) {
    fa_row_ctx c;

    c.a = (const float *)a_base;
    c.b = (const float *)b_base;
    c.out = (float *)out_base;
    c.a_step = a_s1;
    c.ldb = b_s0;
    c.k = p->k;
    c.n = p->n;
    c.chunk = p->n;
    if (p->use_parallel && p->n * p->k >= FA_ROW_PAR_MIN_WORK) {
        c.chunk = (p->n + p->par_threads - 1) / p->par_threads;
        c.chunk = (c.chunk + FA_ROW_CHUNK - 1) / FA_ROW_CHUNK * FA_ROW_CHUNK;
        fa_pool_run((fa_executor *)exec, fa_row_task, &c, (p->n + c.chunk - 1) / c.chunk);
    } else {
        fa_row_range(&c, 0, p->n);
    }
}

/*
 * Đóng gói A dùng chung cho cả lượt. Panel A của khối hàng ib và panel k0 nằm ở
 * shared_a + i0 * K + mc_blk * k0 (i0 = ib * FA_MC), đúng bố cục mà fa_gemm_block32 đọc.
 * Mỗi task đóng gói một panel bằng chính fa_pack_panel_a; các panel không giao nhau và
 * pool chạy xong hết trước khi tile nào đọc, nên chia luồng không đổi giá trị.
 */
typedef struct fa_packa_ctx {
    const fa_plan *p;
    const void *a_base;
    int64_t a_s0;
    int64_t a_s1;
    float *shared_a;
    int64_t k_panels;
} fa_packa_ctx;

static void fa_packa_task(void *vctx, int64_t task, int slot) {
    const fa_packa_ctx *c = (const fa_packa_ctx *)vctx;
    const fa_plan *p = c->p;
    const int64_t ib = task / c->k_panels;
    const int64_t k0 = (task % c->k_panels) * FA_KC;
    const int64_t i0 = ib * FA_MC;
    const int64_t mc_blk = p->m - i0 < FA_MC ? p->m - i0 : FA_MC;
    const int64_t kc = p->k - k0 < FA_KC ? p->k - k0 : FA_KC;

    (void)slot;
    fa_pack_panel_a(c->shared_a + i0 * p->k + mc_blk * k0, mc_blk, c->a_base, c->a_s0,
                    c->a_s1, p->dtype, p->trans_a, i0, k0, kc);
}

static void fa_pack_shared_a(const fa_executor *exec, const void *a_base, int64_t a_s0,
                             int64_t a_s1, const fa_plan *p, float *shared_a) {
    fa_packa_ctx c;
    const int64_t row_blocks = (p->m + FA_MC - 1) / FA_MC;
    int64_t task;

    c.p = p;
    c.a_base = a_base;
    c.a_s0 = a_s0;
    c.a_s1 = a_s1;
    c.shared_a = shared_a;
    c.k_panels = (p->k + FA_KC - 1) / FA_KC;
    if (p->use_parallel) {
        fa_pool_run((fa_executor *)exec, fa_packa_task, &c, row_blocks * c.k_panels);
    } else {
        for (task = 0; task < row_blocks * c.k_panels; ++task) {
            fa_packa_task(&c, task, 0);
        }
    }
}

/*
 * Đóng gói B dùng chung cho cả lượt, đối xứng với A. Khối cột jb (j0 = jb * FA_NC) chiếm
 * K * FA_NC float từ shared_b + j0 * K; panel k0 nằm ở đầu offset k0 * pnc trong khối đó
 * (ld = pnc), đúng bố cục mà fa_gemm_block32 đọc. Mỗi task đóng gói một panel bằng chính
 * fa_pack_panel; các panel không giao nhau và pool chạy xong trước khi tile nào đọc.
 */
typedef struct fa_packb_ctx {
    const fa_plan *p;
    const void *b_base;
    int64_t b_s0;
    int64_t b_s1;
    float *shared_b;
    int64_t k_panels;
} fa_packb_ctx;

static void fa_packb_task(void *vctx, int64_t task, int slot) {
    const fa_packb_ctx *c = (const fa_packb_ctx *)vctx;
    const fa_plan *p = c->p;
    const int64_t jb = task / c->k_panels;
    const int64_t k0 = (task % c->k_panels) * FA_KC;
    const int64_t j0 = jb * FA_NC;
    const int64_t nc_tile = p->n - j0 < FA_NC ? p->n - j0 : FA_NC;
    const int64_t kc = p->k - k0 < FA_KC ? p->k - k0 : FA_KC;
    const int64_t pnc = p->panel_cols;

    (void)slot;
    fa_pack_panel(c->shared_b + j0 * p->k + k0 * pnc, pnc, c->b_base, c->b_s0, c->b_s1,
                  p->dtype, p->trans_b, k0, kc, j0, nc_tile);
}

static void fa_pack_shared_b(const fa_executor *exec, const void *b_base, int64_t b_s0,
                             int64_t b_s1, const fa_plan *p, float *shared_b) {
    fa_packb_ctx c;
    const int64_t col_blocks = (p->n + FA_NC - 1) / FA_NC;
    int64_t task;

    c.p = p;
    c.b_base = b_base;
    c.b_s0 = b_s0;
    c.b_s1 = b_s1;
    c.shared_b = shared_b;
    c.k_panels = (p->k + FA_KC - 1) / FA_KC;
    if (p->use_parallel) {
        fa_pool_run((fa_executor *)exec, fa_packb_task, &c, col_blocks * c.k_panels);
    } else {
        for (task = 0; task < col_blocks * c.k_panels; ++task) {
            fa_packb_task(&c, task, 0);
        }
    }
}

static void fa_gemm_slice(const fa_executor *exec, const void *a_base, const void *b_base,
                          void *out_base, int64_t a_s0, int64_t a_s1, int64_t b_s0,
                          int64_t b_s1, const fa_plan *p, void *ws) {
    fa_task32_ctx c;
    int64_t task;

    if (fa_row_eligible(p, b_s1)) {
        fa_row_slice(exec, a_base, b_base, out_base, a_s1, b_s0, p);
        return;
    }
    c.exec = (fa_executor *)exec;
    c.a_base = a_base;
    c.b_base = b_base;
    c.out_base = out_base;
    c.a_s0 = a_s0;
    c.a_s1 = a_s1;
    c.b_s0 = b_s0;
    c.b_s1 = b_s1;
    c.p = p;
    c.ws = ws;
    c.row_blocks = (p->m + FA_MC - 1) / FA_MC;
    c.shared_a = NULL;
    if (p->shared_a) {
        c.shared_a = (float *)((unsigned char *)ws + p->shared_a_off);
        fa_pack_shared_a(exec, a_base, a_s0, a_s1, p, c.shared_a);
    }
    c.shared_b = NULL;
    if (p->shared_b) {
        c.shared_b = (float *)((unsigned char *)ws + p->shared_b_off);
        fa_pack_shared_b(exec, b_base, b_s0, b_s1, p, c.shared_b);
    }
    if (p->use_parallel) {
        fa_pool_run(c.exec, fa_task32, &c, p->par_tasks);
    } else {
        for (task = 0; task < p->par_tasks; ++task) {
            fa_task32(&c, task, 0);
        }
    }
}

/*
 * ---- Mode dot: N == 1, hoặc M == 1 với B liền theo K ----
 *
 * Luật chọn ở fa_plan_layout; thứ tự cộng chính xác ở header của file (mục "Mode dot").
 * Hàng dot t (0 <= t < dot_rows) là dãy x_t gồm K phần tử liền nhau: hàng t của A ở N1
 * (x_t = A + t * a_s_row), cột t của B ở M1T (x_t = B + t * b_s_col); y là vectơ dùng
 * chung, cũng liền nhau (B[:, 0] ở N1, A[0, :] ở M1T). Khi K = 1 chỉ phần tử 0 được đọc
 * nên K-stride không có nghĩa. Output của hàng t ở out + t * dot_out_step. Không dùng ws.
 * Các hàm dưới đây cài đúng thứ tự đó cho mỗi hàng: hai accumulator vectơ +0, bước 2W, một
 * bước W nếu còn, cộng hai accumulator, cây cộng ngang, đuôi FMA vô hướng k tăng dần. FMA
 * viết bằng intrinsic tường minh; cflags-fast.txt có -ffp-contract=off và file cấm
 * -ffast-math/-fassociative-math (các #error đầu file), nên compiler không gộp hay đổi
 * thứ tự phép cộng. NaN và inf theo IEEE qua FMA và phép cộng (0 * Inf là NaN, +inf + -inf
 * là NaN); payload NaN không hứa.
 */
_Static_assert(FA_DOT_W32 == 8 && FA_DOT_W64 == 4 && FA_DOT_GROUP == 4,
               "dot kernels hard-code one __m256/__m256d per accumulator and 4-row groups");

/* v = acc0 + acc1 rồi cây cộng ngang f32 của mode dot: t = v[0..3] + v[4..7],
 * u = t[0..1] + t[2..3], s = u[0] + u[1]; s ở phần tử 0. */
static inline __m128 fa_dot32_reduce(__m256 acc0, __m256 acc1) {
    const __m256 v = _mm256_add_ps(acc0, acc1);
    const __m128 t = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 u = _mm_add_ps(t, _mm_movehl_ps(t, t));

    return _mm_add_ss(u, _mm_shuffle_ps(u, u, _MM_SHUFFLE(1, 1, 1, 1)));
}

/* Rút gọn hai accumulator rồi đuôi FMA vô hướng k = kk..K-1 của một hàng dot f32. */
static inline float fa_dot32_finish(__m256 acc0, __m256 acc1, const float *x, const float *y,
                                    int64_t kk, int64_t k) {
    __m128 s = fa_dot32_reduce(acc0, acc1);

    for (; kk < k; ++kk) {
        s = _mm_fmadd_ss(_mm_load_ss(x + kk), _mm_load_ss(y + kk), s);
    }
    return _mm_cvtss_f32(s);
}

/* Một hàng dot f32 (hàng lẻ ngoài nhóm 4): hai accumulator, đúng thứ tự của mode dot. */
static float fa_dot32_one(const float *x, const float *y, int64_t k) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int64_t kk = 0;

    for (; kk + 2 * FA_DOT_W32 <= k; kk += 2 * FA_DOT_W32) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + kk), _mm256_loadu_ps(y + kk), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + kk + FA_DOT_W32),
                               _mm256_loadu_ps(y + kk + FA_DOT_W32), acc1);
    }
    if (kk + FA_DOT_W32 <= k) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + kk), _mm256_loadu_ps(y + kk), acc0);
        kk += FA_DOT_W32;
    }
    return fa_dot32_finish(acc0, acc1, x, y, kk, k);
}

/*
 * Hàng dot [r0, r1) f32: nhóm FA_DOT_GROUP = 4 hàng dùng chung một lần nạp y (8 chuỗi FMA
 * độc lập), rồi hàng lẻ bằng fa_dot32_one. Mỗi hàng nhận đúng dãy phép tính của mode dot;
 * các hàng không phụ thuộc nhau nên xen bốn hàng trong một bước k không đổi phép tính.
 * Tiền điều kiện (fa_plan_layout và bước 5..8 bảo đảm): 0 <= r0 <= r1 <= dot_rows; mọi
 * x_t (t < dot_rows) và y có K phần tử liền nhau trong tensor nguồn; out + t * out_step nằm
 * trong lát out; out không giao A, B (MLL_E_ALIAS ở bước 6) nên restrict đúng (x và y chỉ
 * được đọc, được phép chồng nhau).
 */
static void fa_dot32_rows(const float *restrict x, int64_t x_rs, const float *restrict y,
                          int64_t k, float *restrict out, int64_t out_step, int64_t r0,
                          int64_t r1) {
    int64_t r = r0;

    for (; r + FA_DOT_GROUP <= r1; r += FA_DOT_GROUP) {
        const float *x0 = x + r * x_rs;
        const float *x1 = x0 + x_rs;
        const float *x2 = x1 + x_rs;
        const float *x3 = x2 + x_rs;
        __m256 c00 = _mm256_setzero_ps();
        __m256 c01 = _mm256_setzero_ps();
        __m256 c10 = _mm256_setzero_ps();
        __m256 c11 = _mm256_setzero_ps();
        __m256 c20 = _mm256_setzero_ps();
        __m256 c21 = _mm256_setzero_ps();
        __m256 c30 = _mm256_setzero_ps();
        __m256 c31 = _mm256_setzero_ps();
        int64_t kk = 0;

        for (; kk + 2 * FA_DOT_W32 <= k; kk += 2 * FA_DOT_W32) {
            const __m256 ya = _mm256_loadu_ps(y + kk);
            const __m256 yb = _mm256_loadu_ps(y + kk + FA_DOT_W32);

            c00 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + kk), ya, c00);
            c01 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + kk + FA_DOT_W32), yb, c01);
            c10 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + kk), ya, c10);
            c11 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + kk + FA_DOT_W32), yb, c11);
            c20 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + kk), ya, c20);
            c21 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + kk + FA_DOT_W32), yb, c21);
            c30 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + kk), ya, c30);
            c31 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + kk + FA_DOT_W32), yb, c31);
        }
        if (kk + FA_DOT_W32 <= k) {
            const __m256 ya = _mm256_loadu_ps(y + kk);

            c00 = _mm256_fmadd_ps(_mm256_loadu_ps(x0 + kk), ya, c00);
            c10 = _mm256_fmadd_ps(_mm256_loadu_ps(x1 + kk), ya, c10);
            c20 = _mm256_fmadd_ps(_mm256_loadu_ps(x2 + kk), ya, c20);
            c30 = _mm256_fmadd_ps(_mm256_loadu_ps(x3 + kk), ya, c30);
            kk += FA_DOT_W32;
        }
        out[r * out_step] = fa_dot32_finish(c00, c01, x0, y, kk, k);
        out[(r + 1) * out_step] = fa_dot32_finish(c10, c11, x1, y, kk, k);
        out[(r + 2) * out_step] = fa_dot32_finish(c20, c21, x2, y, kk, k);
        out[(r + 3) * out_step] = fa_dot32_finish(c30, c31, x3, y, kk, k);
    }
    for (; r < r1; ++r) {
        out[r * out_step] = fa_dot32_one(x + r * x_rs, y, k);
    }
}

/* v = acc0 + acc1 rồi cây cộng ngang f64 của mode dot: t = v[0..1] + v[2..3],
 * s = t[0] + t[1]; s ở phần tử 0. */
static inline __m128d fa_dot64_reduce(__m256d acc0, __m256d acc1) {
    const __m256d v = _mm256_add_pd(acc0, acc1);
    const __m128d t = _mm_add_pd(_mm256_castpd256_pd128(v), _mm256_extractf128_pd(v, 1));

    return _mm_add_sd(t, _mm_unpackhi_pd(t, t));
}

/* Rút gọn hai accumulator rồi đuôi FMA vô hướng k = kk..K-1 của một hàng dot f64. */
static inline double fa_dot64_finish(__m256d acc0, __m256d acc1, const double *x,
                                     const double *y, int64_t kk, int64_t k) {
    __m128d s = fa_dot64_reduce(acc0, acc1);

    for (; kk < k; ++kk) {
        s = _mm_fmadd_sd(_mm_load_sd(x + kk), _mm_load_sd(y + kk), s);
    }
    return _mm_cvtsd_f64(s);
}

/* Một hàng dot f64 (hàng lẻ ngoài nhóm 4): hai accumulator, đúng thứ tự của mode dot. */
static double fa_dot64_one(const double *x, const double *y, int64_t k) {
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();
    int64_t kk = 0;

    for (; kk + 2 * FA_DOT_W64 <= k; kk += 2 * FA_DOT_W64) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + kk), _mm256_loadu_pd(y + kk), acc0);
        acc1 = _mm256_fmadd_pd(_mm256_loadu_pd(x + kk + FA_DOT_W64),
                               _mm256_loadu_pd(y + kk + FA_DOT_W64), acc1);
    }
    if (kk + FA_DOT_W64 <= k) {
        acc0 = _mm256_fmadd_pd(_mm256_loadu_pd(x + kk), _mm256_loadu_pd(y + kk), acc0);
        kk += FA_DOT_W64;
    }
    return fa_dot64_finish(acc0, acc1, x, y, kk, k);
}

/* Hàng dot [r0, r1) f64: như fa_dot32_rows với W = 4 (cùng tiền điều kiện). */
static void fa_dot64_rows(const double *restrict x, int64_t x_rs, const double *restrict y,
                          int64_t k, double *restrict out, int64_t out_step, int64_t r0,
                          int64_t r1) {
    int64_t r = r0;

    for (; r + FA_DOT_GROUP <= r1; r += FA_DOT_GROUP) {
        const double *x0 = x + r * x_rs;
        const double *x1 = x0 + x_rs;
        const double *x2 = x1 + x_rs;
        const double *x3 = x2 + x_rs;
        __m256d c00 = _mm256_setzero_pd();
        __m256d c01 = _mm256_setzero_pd();
        __m256d c10 = _mm256_setzero_pd();
        __m256d c11 = _mm256_setzero_pd();
        __m256d c20 = _mm256_setzero_pd();
        __m256d c21 = _mm256_setzero_pd();
        __m256d c30 = _mm256_setzero_pd();
        __m256d c31 = _mm256_setzero_pd();
        int64_t kk = 0;

        for (; kk + 2 * FA_DOT_W64 <= k; kk += 2 * FA_DOT_W64) {
            const __m256d ya = _mm256_loadu_pd(y + kk);
            const __m256d yb = _mm256_loadu_pd(y + kk + FA_DOT_W64);

            c00 = _mm256_fmadd_pd(_mm256_loadu_pd(x0 + kk), ya, c00);
            c01 = _mm256_fmadd_pd(_mm256_loadu_pd(x0 + kk + FA_DOT_W64), yb, c01);
            c10 = _mm256_fmadd_pd(_mm256_loadu_pd(x1 + kk), ya, c10);
            c11 = _mm256_fmadd_pd(_mm256_loadu_pd(x1 + kk + FA_DOT_W64), yb, c11);
            c20 = _mm256_fmadd_pd(_mm256_loadu_pd(x2 + kk), ya, c20);
            c21 = _mm256_fmadd_pd(_mm256_loadu_pd(x2 + kk + FA_DOT_W64), yb, c21);
            c30 = _mm256_fmadd_pd(_mm256_loadu_pd(x3 + kk), ya, c30);
            c31 = _mm256_fmadd_pd(_mm256_loadu_pd(x3 + kk + FA_DOT_W64), yb, c31);
        }
        if (kk + FA_DOT_W64 <= k) {
            const __m256d ya = _mm256_loadu_pd(y + kk);

            c00 = _mm256_fmadd_pd(_mm256_loadu_pd(x0 + kk), ya, c00);
            c10 = _mm256_fmadd_pd(_mm256_loadu_pd(x1 + kk), ya, c10);
            c20 = _mm256_fmadd_pd(_mm256_loadu_pd(x2 + kk), ya, c20);
            c30 = _mm256_fmadd_pd(_mm256_loadu_pd(x3 + kk), ya, c30);
            kk += FA_DOT_W64;
        }
        out[r * out_step] = fa_dot64_finish(c00, c01, x0, y, kk, k);
        out[(r + 1) * out_step] = fa_dot64_finish(c10, c11, x1, y, kk, k);
        out[(r + 2) * out_step] = fa_dot64_finish(c20, c21, x2, y, kk, k);
        out[(r + 3) * out_step] = fa_dot64_finish(c30, c31, x3, y, kk, k);
    }
    for (; r < r1; ++r) {
        out[r * out_step] = fa_dot64_one(x + r * x_rs, y, k);
    }
}

/* Ngữ cảnh một lát dot cho task của pool; chỉ sống trong lời gọi fa_dot_slice (fa_pool_run
 * chờ mọi task xong trước khi trả về), không giữ con trỏ sau khi trả về. */
typedef struct fa_dot_ctx {
    const void *x;    /* hàng dot 0: A ở N1, B ở M1T */
    const void *y;    /* vectơ dùng chung: B[:, 0] ở N1, A[0, :] ở M1T */
    void *out;        /* output của hàng dot 0 trong lát out */
    int64_t x_rs;     /* bước phần tử giữa hai hàng dot liền nhau */
    int64_t out_step; /* bước phần tử giữa hai output dot liền nhau */
    int64_t k;
    int64_t rows;     /* dot_rows */
    int64_t chunk;    /* số hàng dot mỗi task */
    int32_t dtype;
} fa_dot_ctx;

static void fa_dot_range(const fa_dot_ctx *c, int64_t r0, int64_t r1) {
    if (c->dtype == MLL_F64) {
        fa_dot64_rows((const double *)c->x, c->x_rs, (const double *)c->y, c->k,
                      (double *)c->out, c->out_step, r0, r1);
    } else {
        fa_dot32_rows((const float *)c->x, c->x_rs, (const float *)c->y, c->k,
                      (float *)c->out, c->out_step, r0, r1);
    }
}

/* Task t của pool: đoạn hàng dot [t * chunk, min(rows, (t + 1) * chunk)). t < dot_tasks =
 * ceil(rows / chunk) nên t * chunk < rows, không tràn. Slot không dùng (dot không dùng ws). */
static void fa_dot_task(void *vctx, int64_t task, int slot) {
    const fa_dot_ctx *c = (const fa_dot_ctx *)vctx;
    const int64_t r0 = task * c->chunk;
    const int64_t r1 = c->rows - r0 < c->chunk ? c->rows : r0 + c->chunk;

    (void)slot;
    fa_dot_range(c, r0, r1);
}

/*
 * Một lát mode dot. a_s_row là bước hàng của lát A (bước hàng dot ở N1), b_s_col là bước
 * cột của lát B (bước hàng dot ở M1T). Đơn luồng: một lần cho mọi hàng dot; song song:
 * dot_tasks đoạn liền qua pool của ctx (fa_dot_par chỉ bật khi ctx có >= 2 luồng).
 */
static void fa_dot_slice(const fa_executor *exec, const void *a_base, const void *b_base,
                         void *out_base, int64_t a_s_row, int64_t b_s_col, const fa_plan *p) {
    fa_dot_ctx c;

    if (p->dot_mode == FA_DOT_N1) {
        c.x = a_base;
        c.x_rs = a_s_row;
        c.y = b_base;
    } else {
        c.x = b_base;
        c.x_rs = b_s_col;
        c.y = a_base;
    }
    c.out = out_base;
    c.out_step = p->dot_out_step;
    c.k = p->k;
    c.rows = p->dot_rows;
    c.chunk = p->dot_chunk;
    c.dtype = p->dtype;
    if (p->dot_parallel) {
        fa_pool_run((fa_executor *)exec, fa_dot_task, &c, p->dot_tasks);
    } else {
        fa_dot_range(&c, 0, c.rows);
    }
}

/*
 * ---- GEMM f64: đóng gói như đường f32, FMA một lần làm tròn ----
 *
 * Thay vòng scalar và tile 2 x 4 nhân rồi cộng tách của bản trước. Cùng lưới tile FA_MC x
 * FA_NC, cùng FA_KC, cùng thứ tự task (task = jb * row_blocks + ib) và cùng luật
 * fa_par_eligible như đường f32, không có hằng riêng cho f64. Mỗi task tự đủ trong slot ws
 * f64 của luồng chạy nó: panel A bố cục [kk][r] (lda_p = mc_blk), panel B [kk][c] (bề
 * ngang pnc = min(N, FA_NC)) và đệm cộng dồn mc_blk x pnc, đều double; công thức ws ở
 * fa_plan_layout. Giữ FA_MC/FA_NC/FA_KC của f32: hai panel 64 KiB và đệm 32 KiB vẫn nằm
 * trong L2 của lõi đích, lát B của một micro-kernel (kc x 8 double = 8 KiB) và lát A
 * (kc x 6 double) nằm trong L1. Giá trị KC không ảnh
 * hưởng bit vì đệm giữ acc chính xác giữa các panel.
 * - Phần cột bội 4 (vec_cols = (nc_tile / 4) * 4): micro-kernel fa64_micro_r<R>g<NG>,
 *   R hàng x NG nhóm 4 cột, A broadcast từ panel A, _mm256_fmadd_pd. Thang theo số hàng
 *   tile (fa64_cols_ladder), cùng lý do cần 8 chuỗi FMA độc lập như f32: 6 x 8 (12 chuỗi),
 *   5 x 8 (10), 4 x 8 (8), 3 x 12 (9), 2 x 16 (8), 1 x 32 (8), rồi hẹp dần tới 4 cột; mỗi
 *   kernel dùng <= 15 thanh ghi ymm (R x NG accumulator + NG vectơ B + 1 broadcast A).
 * - Cột đuôi (nc_tile mod 4 cột cuối của tile), theo hàng như đuôi f32
 *   (fa64_tail_cols_rows): 4 hàng liền nhau của panel A là một vectơ, tối đa 8 vectơ cùng
 *   lúc (8 chuỗi FMA), hàng lẻ (< 4) dùng _mm_fmadd_sd vô hướng.
 * - Đọc B thẳng (bỏ panel B) trong đúng hai ca như f32: B không chuyển vị, liền theo cột
 *   (b_s1 == 1), và khối <= FA_MR hàng hoặc chỉ có cột đuôi.
 * Luật làm tròn (mode "f64", mọi cột và mọi vị trí trong tile): acc = +0 (memset
 * đệm), K tăng dần, acc = RNE(acc + a_k * b_k) với tích chính xác (FMA), qua mọi panel KC;
 * đệm giữ nguyên bit double giữa các panel; out ghi đúng một lần ở fa64_store_block (thuần
 * chép, không phép FP). Micro-kernel, đuôi vectơ và đuôi vô hướng tính cùng một hàm cho
 * mỗi ô, nên kết quả không phụ thuộc MC/NC/KC, vị trí cột, cách đọc B, ranh giới task hay
 * số luồng. Không còn chỗ nào nhân rồi cộng tách trong f64. f64 ở mode dot đi khối "Mode
 * dot" ở trên, không qua đây.
 */
_Static_assert(FA_NR64 == 4 && FA_MR == 6,
               "f64 kernels assume 4-double vector groups and row tiles of 1..6 rows");

/* Transpose 4x4 double trong thanh ghi: t_j lane i = r_i lane j. Thuần hoán vị, không
 * phép tính FP nên mẫu bit giữ nguyên. */
static inline void fa_transpose4_pd(__m256d r0, __m256d r1, __m256d r2, __m256d r3,
                                    __m256d *t0, __m256d *t1, __m256d *t2, __m256d *t3) {
    const __m256d u0 = _mm256_unpacklo_pd(r0, r1);
    const __m256d u1 = _mm256_unpackhi_pd(r0, r1);
    const __m256d u2 = _mm256_unpacklo_pd(r2, r3);
    const __m256d u3 = _mm256_unpackhi_pd(r2, r3);

    *t0 = _mm256_permute2f128_pd(u0, u2, 0x20);
    *t1 = _mm256_permute2f128_pd(u1, u3, 0x20);
    *t2 = _mm256_permute2f128_pd(u0, u2, 0x31);
    *t3 = _mm256_permute2f128_pd(u1, u3, 0x31);
}

/* Bốn double cách nhau `stride` phần tử thành một vectơ (lane i = src[i * stride]) và
 * ngược lại; thuần chép, dùng cho đệm cộng dồn của cột đuôi (bước pnc giữa hai hàng). Viết
 * thẳng không vòng lặp để compiler giữ mảng accumulator của fa64_tail_rows_g<NG> trong
 * thanh ghi. */
static inline __m256d fa64_gather4(const double *src, int64_t stride) {
    return _mm256_set_pd(src[3 * stride], src[2 * stride], src[stride], src[0]);
}

static inline void fa64_scatter4(double *dst, int64_t stride, __m256d v) {
    const __m128d lo = _mm256_castpd256_pd128(v);
    const __m128d hi = _mm256_extractf128_pd(v, 1);

    _mm_store_sd(dst, lo);
    _mm_storeh_pd(dst + stride, lo);
    _mm_store_sd(dst + 2 * stride, hi);
    _mm_storeh_pd(dst + 3 * stride, hi);
}

/*
 * Packing A f64 lát [i0, i0 + mc_blk) x [k0, k0 + kc) vào panel_a bố cục [kk][r] (lda_p =
 * mc_blk), như fa_pack_panel_a của f32 nhưng không đổi kiểu. Hàng-chính liền theo k
 * (a_s1 == 1): khối 4 hàng x 4 k qua fa_transpose4_pd, phần lẻ chép vô hướng; cột-chính
 * liền theo hàng (a_s0 == 1): memcpy mc_blk double mỗi kk; dạng khác (chỉ khi K == 1 hoặc
 * M == 1) chép vô hướng theo stride. Chỉ ghi kc x mc_blk phần tử hợp lệ, chỉ đọc A trong
 * lát; mọi đường là chép thuần nên mẫu bit giữ nguyên.
 */
static void fa64_pack_panel_a(double *restrict panel_a, int64_t mc_blk,
                              const double *restrict a, int64_t a_s0, int64_t a_s1,
                              int trans_a, int64_t i0, int64_t k0, int64_t kc) {
    const int64_t lda_p = mc_blk;
    int64_t kk;
    int64_t rr;

    if (trans_a == FA_CBLAS_NO_TRANS && a_s1 == 1) {
        const int64_t rvec = (mc_blk / FA_NR64) * FA_NR64;
        const int64_t kvec = (kc / FA_NR64) * FA_NR64;

        for (rr = 0; rr < rvec; rr += FA_NR64) {
            const double *src = a + (i0 + rr) * a_s0 + k0;

            for (kk = 0; kk < kvec; kk += FA_NR64) {
                __m256d t0;
                __m256d t1;
                __m256d t2;
                __m256d t3;

                fa_transpose4_pd(_mm256_loadu_pd(src + kk), _mm256_loadu_pd(src + a_s0 + kk),
                                 _mm256_loadu_pd(src + 2 * a_s0 + kk),
                                 _mm256_loadu_pd(src + 3 * a_s0 + kk), &t0, &t1, &t2, &t3);
                _mm256_storeu_pd(panel_a + (kk + 0) * lda_p + rr, t0);
                _mm256_storeu_pd(panel_a + (kk + 1) * lda_p + rr, t1);
                _mm256_storeu_pd(panel_a + (kk + 2) * lda_p + rr, t2);
                _mm256_storeu_pd(panel_a + (kk + 3) * lda_p + rr, t3);
            }
            for (; kk < kc; ++kk) {
                panel_a[kk * lda_p + rr + 0] = src[kk];
                panel_a[kk * lda_p + rr + 1] = src[a_s0 + kk];
                panel_a[kk * lda_p + rr + 2] = src[2 * a_s0 + kk];
                panel_a[kk * lda_p + rr + 3] = src[3 * a_s0 + kk];
            }
        }
        for (; rr < mc_blk; ++rr) {
            const double *src = a + (i0 + rr) * a_s0 + k0;

            for (kk = 0; kk < kc; ++kk) {
                panel_a[kk * lda_p + rr] = src[kk];
            }
        }
        return;
    }
    if (trans_a == FA_CBLAS_TRANS && a_s0 == 1) {
        for (kk = 0; kk < kc; ++kk) {
            memcpy(panel_a + kk * lda_p, a + i0 + (k0 + kk) * a_s1,
                   (size_t)mc_blk * sizeof(double));
        }
        return;
    }
    for (kk = 0; kk < kc; ++kk) {
        for (rr = 0; rr < mc_blk; ++rr) {
            panel_a[kk * lda_p + rr] = a[(i0 + rr) * a_s0 + (k0 + kk) * a_s1];
        }
    }
}

/*
 * Packing B f64 lát [k0, k0 + kc) x [j0, j0 + nc_tile) vào panel bố cục [kk][c] bề ngang
 * pnc (>= nc_tile), như fa_pack_panel của f32 nhưng không đổi kiểu. Hàng-chính liền theo
 * cột (b_s1 == 1): memcpy nc_tile double mỗi kk; cột-chính liền theo k (b_s0 == 1): khối
 * 4 cột x 4 k qua fa_transpose4_pd, phần lẻ chép vô hướng; dạng khác (chỉ khi K == 1 hoặc
 * N == 1) chép vô hướng theo stride. Phần tử ngoài [0, kc) x [0, nc_tile) của panel không
 * bao giờ được đọc; mọi đường là chép thuần.
 */
static void fa64_pack_panel(double *restrict panel, int64_t pnc, const double *restrict b,
                            int64_t b_s0, int64_t b_s1, int trans_b, int64_t k0, int64_t kc,
                            int64_t j0, int64_t nc_tile) {
    int64_t kk;
    int64_t jj;

    if (trans_b == FA_CBLAS_NO_TRANS && b_s1 == 1) {
        for (kk = 0; kk < kc; ++kk) {
            memcpy(panel + kk * pnc, b + (k0 + kk) * b_s0 + j0,
                   (size_t)nc_tile * sizeof(double));
        }
        return;
    }
    if (trans_b == FA_CBLAS_TRANS && b_s0 == 1) {
        const int64_t jvec = (nc_tile / FA_NR64) * FA_NR64;
        const int64_t kvec = (kc / FA_NR64) * FA_NR64;

        for (jj = 0; jj < jvec; jj += FA_NR64) {
            const double *src = b + (j0 + jj) * b_s1 + k0;

            for (kk = 0; kk < kvec; kk += FA_NR64) {
                __m256d t0;
                __m256d t1;
                __m256d t2;
                __m256d t3;

                fa_transpose4_pd(_mm256_loadu_pd(src + kk), _mm256_loadu_pd(src + b_s1 + kk),
                                 _mm256_loadu_pd(src + 2 * b_s1 + kk),
                                 _mm256_loadu_pd(src + 3 * b_s1 + kk), &t0, &t1, &t2, &t3);
                _mm256_storeu_pd(panel + (kk + 0) * pnc + jj, t0);
                _mm256_storeu_pd(panel + (kk + 1) * pnc + jj, t1);
                _mm256_storeu_pd(panel + (kk + 2) * pnc + jj, t2);
                _mm256_storeu_pd(panel + (kk + 3) * pnc + jj, t3);
            }
            for (; kk < kc; ++kk) {
                panel[kk * pnc + jj + 0] = src[kk];
                panel[kk * pnc + jj + 1] = src[b_s1 + kk];
                panel[kk * pnc + jj + 2] = src[2 * b_s1 + kk];
                panel[kk * pnc + jj + 3] = src[3 * b_s1 + kk];
            }
        }
        for (; jj < nc_tile; ++jj) {
            const double *src = b + (j0 + jj) * b_s1 + k0;

            for (kk = 0; kk < kc; ++kk) {
                panel[kk * pnc + jj] = src[kk];
            }
        }
        return;
    }
    for (kk = 0; kk < kc; ++kk) {
        for (jj = 0; jj < nc_tile; ++jj) {
            panel[kk * pnc + jj] = b[(k0 + kk) * b_s0 + (j0 + jj) * b_s1];
        }
    }
}

/*
 * Micro-kernel f64 RROWS hàng x NG nhóm 4 cột (tên fa64_micro_r<RROWS>g<NG>), cùng khuôn
 * với FA_MICRO của f32: nạp acc của tile từ đệm, mỗi kk một _mm256_fmadd_pd cho mỗi cặp
 * (hàng, nhóm) với A broadcast từ panel_a (layout [kk][r]), ghi ngược đệm. B đọc qua
 * (bsrc, ldb): panel B (ldb = pnc) hoặc B nguồn khi đọc thẳng (ldb = b_s0). Mỗi ô nhận
 * đúng một FMA mỗi kk theo kk tăng dần; các ô độc lập nên xen hàng và nhóm không đổi phép
 * tính của ô nào. Tiền điều kiện (fa64_cols_ladder bảo đảm): tile có ít nhất RROWS hàng và
 * c0 + NG * FA_NR64 <= vec_cols, nên mọi lần đọc/ghi nằm trong B, panel_a và tile.
 */
#define FA64_MICRO(RROWS, NG)                                                              \
    static void fa64_micro_r##RROWS##g##NG(const double *restrict bsrc, int64_t ldb,       \
                                           const double *restrict panel_a, int64_t lda_p,  \
                                           int64_t row0, int64_t kc, double *restrict acc, \
                                           int64_t pnc, int64_t c0) {                      \
        __m256d accv[RROWS][NG];                                                           \
        int64_t r;                                                                         \
        int64_t g;                                                                         \
        int64_t kk;                                                                        \
        for (r = 0; r < RROWS; ++r) {                                                      \
            for (g = 0; g < NG; ++g) {                                                     \
                accv[r][g] = _mm256_loadu_pd(acc + r * pnc + c0 + g * FA_NR64);            \
            }                                                                              \
        }                                                                                  \
        for (kk = 0; kk < kc; ++kk) {                                                      \
            const double *bp = bsrc + kk * ldb + c0;                                       \
            const double *ap = panel_a + kk * lda_p + row0;                                \
            for (r = 0; r < RROWS; ++r) {                                                  \
                const __m256d av = _mm256_broadcast_sd(ap + r);                            \
                for (g = 0; g < NG; ++g) {                                                 \
                    accv[r][g] = _mm256_fmadd_pd(av, _mm256_loadu_pd(bp + g * FA_NR64),    \
                                                 accv[r][g]);                              \
                }                                                                          \
            }                                                                              \
        }                                                                                  \
        for (r = 0; r < RROWS; ++r) {                                                      \
            for (g = 0; g < NG; ++g) {                                                     \
                _mm256_storeu_pd(acc + r * pnc + c0 + g * FA_NR64, accv[r][g]);            \
            }                                                                              \
        }                                                                                  \
    }

FA64_MICRO(1, 8)
FA64_MICRO(1, 4)
FA64_MICRO(1, 2)
FA64_MICRO(1, 1)
FA64_MICRO(2, 4)
FA64_MICRO(2, 2)
FA64_MICRO(2, 1)
FA64_MICRO(3, 3)
FA64_MICRO(3, 2)
FA64_MICRO(3, 1)
FA64_MICRO(4, 2)
FA64_MICRO(4, 1)
FA64_MICRO(5, 2)
FA64_MICRO(5, 1)
FA64_MICRO(6, 2)
FA64_MICRO(6, 1)

#undef FA64_MICRO

/*
 * Phủ phần cột bội 4 [0, vec_cols) của một tile mr hàng f64 bằng thang kernel, như
 * fa_cols_ladder của f32: kernel rộng nhất còn vừa chạy tới khi hết chỗ rồi hẹp dần tới
 * NG = 1; vec_cols là bội FA_NR64 nên bậc NG = 1 phủ hết. Mỗi nhóm 4 cột thuộc đúng một
 * lời gọi kernel. Điểm gọi duy nhất (fa64_gemm_block) truyền 1 <= mr <= FA_MR; nhánh
 * default không tới được và cố ý không gọi kernel nào.
 */
#define FA64_LADDER(RROWS, NG)                                                             \
    do {                                                                                   \
        for (; c0 + (NG) * FA_NR64 <= vec_cols; c0 += (NG) * FA_NR64) {                    \
            fa64_micro_r##RROWS##g##NG(bsrc, ldb, panel_a, lda_p, row0, kc, tile, pnc,     \
                                       c0);                                                \
        }                                                                                  \
    } while (0)

static void fa64_cols_ladder(int64_t mr, const double *restrict bsrc, int64_t ldb,
                             const double *restrict panel_a, int64_t lda_p, int64_t row0,
                             int64_t kc, double *restrict tile, int64_t pnc,
                             int64_t vec_cols) {
    int64_t c0 = 0;

    switch (mr) {
    case 1:
        FA64_LADDER(1, 8);
        FA64_LADDER(1, 4);
        FA64_LADDER(1, 2);
        FA64_LADDER(1, 1);
        break;
    case 2:
        FA64_LADDER(2, 4);
        FA64_LADDER(2, 2);
        FA64_LADDER(2, 1);
        break;
    case 3:
        FA64_LADDER(3, 3);
        FA64_LADDER(3, 2);
        FA64_LADDER(3, 1);
        break;
    case 4:
        FA64_LADDER(4, 2);
        FA64_LADDER(4, 1);
        break;
    case 5:
        FA64_LADDER(5, 2);
        FA64_LADDER(5, 1);
        break;
    case 6:
        FA64_LADDER(6, 2);
        FA64_LADDER(6, 1);
        break;
    default:
        break; /* không tới được, xem chú thích ở trên */
    }
}

#undef FA64_LADDER

/*
 * Đuôi cột f64 theo hàng, một cột c của NG nhóm 4 hàng liền nhau bắt đầu ở hàng cục bộ r0
 * (tên fa64_tail_rows_g<NG>): vectơ A của nhóm g lấy từ panel_a + kk * lda_p + r0 + 4g,
 * mỗi lane là một ô; mỗi kk vacc = FMA(a, B[kk][c] broadcast, vacc), kk tăng dần. Đệm của
 * cột c (bước pnc giữa hai hàng) nạp và ghi qua fa64_gather4/fa64_scatter4 một lần mỗi
 * nhóm mỗi panel KC. NG = 8 cho 8 chuỗi FMA độc lập (độ trễ 4 trên 2 cổng); 8 accumulator
 * + 1 broadcast, vectơ A là toán hạng bộ nhớ.
 * Tiền điều kiện (fa64_tail_cols_rows bảo đảm): r0 + NG * FA_NR64 <= số hàng của khối và
 * c thuộc [vec_cols, nc_tile), nên mọi lần đọc/ghi nằm trong panel_a, B và đệm.
 */
#define FA64_TAIL_ROWS(NG)                                                                 \
    static void fa64_tail_rows_g##NG(const double *restrict bsrc, int64_t ldb,             \
                                     const double *restrict panel_a, int64_t lda_p,        \
                                     int64_t r0, int64_t kc, double *restrict acc,         \
                                     int64_t pnc, int64_t c) {                             \
        __m256d vacc[NG];                                                                  \
        int64_t g;                                                                         \
        int64_t kk;                                                                        \
        for (g = 0; g < NG; ++g) {                                                         \
            vacc[g] = fa64_gather4(acc + (r0 + g * FA_NR64) * pnc + c, pnc);               \
        }                                                                                  \
        for (kk = 0; kk < kc; ++kk) {                                                      \
            const __m256d bv = _mm256_broadcast_sd(bsrc + kk * ldb + c);                   \
            const double *ap = panel_a + kk * lda_p + r0;                                  \
            for (g = 0; g < NG; ++g) {                                                     \
                vacc[g] = _mm256_fmadd_pd(_mm256_loadu_pd(ap + g * FA_NR64), bv, vacc[g]); \
            }                                                                              \
        }                                                                                  \
        for (g = 0; g < NG; ++g) {                                                         \
            fa64_scatter4(acc + (r0 + g * FA_NR64) * pnc + c, pnc, vacc[g]);               \
        }                                                                                  \
    }

FA64_TAIL_ROWS(8)
FA64_TAIL_ROWS(4)
FA64_TAIL_ROWS(2)
FA64_TAIL_ROWS(1)

#undef FA64_TAIL_ROWS

/*
 * Cột đuôi f64 [c_begin, c_end) (< 4 cột cuối của tile NC) cho mọi hàng của khối, gọi
 * một lần mỗi panel KC sau mọi tile hàng của phần cột bội 4. Với mỗi cột: thang 8/4/2/1
 * nhóm 4 hàng (fa64_tail_rows_g<NG>), rồi hàng lẻ (< 4) bằng _mm_fmadd_sd vô hướng. Mọi
 * nhánh tính acc = RNE(acc + a * b) theo kk tăng dần như micro-kernel; ô đuôi rời ô cột
 * bội 4 nên thứ tự duyệt ô không đổi kết quả ô nào.
 */
static void fa64_tail_cols_rows(const double *restrict bsrc, int64_t ldb,
                                const double *restrict panel_a, int64_t lda_p,
                                int64_t mc_blk, int64_t kc, double *restrict acc,
                                int64_t pnc, int64_t c_begin, int64_t c_end) {
    int64_t c;

    for (c = c_begin; c < c_end; ++c) {
        int64_t r0 = 0;
        int64_t r;

        for (; r0 + 8 * FA_NR64 <= mc_blk; r0 += 8 * FA_NR64) {
            fa64_tail_rows_g8(bsrc, ldb, panel_a, lda_p, r0, kc, acc, pnc, c);
        }
        for (; r0 + 4 * FA_NR64 <= mc_blk; r0 += 4 * FA_NR64) {
            fa64_tail_rows_g4(bsrc, ldb, panel_a, lda_p, r0, kc, acc, pnc, c);
        }
        for (; r0 + 2 * FA_NR64 <= mc_blk; r0 += 2 * FA_NR64) {
            fa64_tail_rows_g2(bsrc, ldb, panel_a, lda_p, r0, kc, acc, pnc, c);
        }
        for (; r0 + FA_NR64 <= mc_blk; r0 += FA_NR64) {
            fa64_tail_rows_g1(bsrc, ldb, panel_a, lda_p, r0, kc, acc, pnc, c);
        }
        for (r = r0; r < mc_blk; ++r) {
            __m128d s = _mm_load_sd(acc + r * pnc + c);
            int64_t kk;

            for (kk = 0; kk < kc; ++kk) {
                s = _mm_fmadd_sd(_mm_load_sd(panel_a + kk * lda_p + r),
                                 _mm_load_sd(bsrc + kk * ldb + c), s);
            }
            _mm_store_sd(acc + r * pnc + c, s);
        }
    }
}

/* Ghi đệm cộng dồn f64 của một khối xuống out theo chiều chính của lát, đúng một lần mỗi
 * ô: hàng-chính chép từng hàng liền (memcpy), cột-chính chép từng phần tử với chỉ số đã
 * hoán ((j0 + c) * ldc + i0 + r). Thuần chép, không phép tính FP. */
static void fa64_store_block(const double *restrict acc, int64_t mc_blk, int64_t pnc,
                             double *restrict out, int64_t i0, int64_t j0, int64_t nc_tile,
                             int64_t ldc, int out_col_major) {
    int64_t r;
    int64_t c;

    if (out_col_major) {
        for (c = 0; c < nc_tile; ++c) {
            double *dst = out + (j0 + c) * ldc + i0;

            for (r = 0; r < mc_blk; ++r) {
                dst[r] = acc[r * pnc + c];
            }
        }
        return;
    }
    for (r = 0; r < mc_blk; ++r) {
        memcpy(out + (i0 + r) * ldc + j0, acc + r * pnc, (size_t)nc_tile * sizeof(double));
    }
}

/* Ngữ cảnh một lát GEMM f64 cho task của pool; chỉ sống trong lời gọi fa_gemm_slice_f64. */
typedef struct fa_task64_ctx {
    fa_executor *exec;
    const void *a_base;
    const void *b_base;
    void *out_base;
    int64_t a_s0;
    int64_t a_s1;
    int64_t b_s0;
    int64_t b_s1;
    const fa_plan *p;
    void *ws;
    int64_t row_blocks; /* ceil(M / FA_MC) */
} fa_task64_ctx;

/*
 * Một task f64: khối hàng [i0, i0 + mc_blk) x dải cột [j0, j0 + nc_tile), trong slot `slot`
 * của ws (slot s ở ws + s * slot_bytes: panel A, rồi panel B, rồi đệm, như f32). Xoá đệm,
 * lặp K theo FA_KC: pack panel A, pack panel B (hoặc đọc B thẳng), thang micro-kernel cho
 * từng tile FA_MR hàng, cột đuôi cho cả khối; cuối cùng ghi out một lần. Tiền điều kiện
 * (bước 9) là ws không giao out/a/b nên restrict trên panel/đệm, và trên B nguồn khi đọc
 * thẳng (chỉ đọc), là đúng; mọi đoạn ghi nằm trong slot vì mc_blk <= min(M, FA_MC),
 * kc <= min(K, FA_KC) và nc_tile <= pnc.
 */
static void fa64_gemm_block(const fa_task64_ctx *c, int64_t i0, int64_t j0, int slot) {
    const fa_plan *p = c->p;
    unsigned char *slot_ptr = (unsigned char *)c->ws + (size_t)slot * p->slot_bytes;
    double *panel_a = (double *)slot_ptr;
    double *panel = (double *)(slot_ptr + p->seg_panel_a);
    double *acc = (double *)(slot_ptr + p->seg_panel_a + p->seg_panel);
    const double *a = (const double *)c->a_base;
    const double *b = (const double *)c->b_base;
    const int64_t pnc = p->panel_cols;
    const int64_t nc_tile = p->n - j0 < FA_NC ? p->n - j0 : FA_NC;
    const int64_t vec_cols = (nc_tile / FA_NR64) * FA_NR64;
    const int64_t mc_blk = p->m - i0 < FA_MC ? p->m - i0 : FA_MC;
    const int64_t lda_p = mc_blk;
    /* Đọc B thẳng như fa_gemm_block32: chỉ các phần tử [k0, k0 + kc) x [j0, j0 + nc_tile)
     * của lát B, đúng các giá trị fa64_pack_panel sẽ chép, nên kết quả không đổi. */
    const int b_direct = (mc_blk <= FA_MR || vec_cols == 0) &&
                         p->trans_b == FA_CBLAS_NO_TRANS && c->b_s1 == 1;
    int64_t k0;
    int64_t r0;

    memset(acc, 0, (size_t)(mc_blk * pnc) * sizeof(double));
    for (k0 = 0; k0 < p->k; k0 += FA_KC) {
        const int64_t kc = p->k - k0 < FA_KC ? p->k - k0 : FA_KC;
        const double *bsrc = panel;
        int64_t ldb = pnc;

        fa64_pack_panel_a(panel_a, mc_blk, a, c->a_s0, c->a_s1, p->trans_a, i0, k0, kc);
        if (b_direct) {
            bsrc = b + k0 * c->b_s0 + j0;
            ldb = c->b_s0;
        } else {
            fa64_pack_panel(panel, pnc, b, c->b_s0, c->b_s1, p->trans_b, k0, kc, j0,
                            nc_tile);
        }
        for (r0 = 0; r0 < mc_blk; r0 += FA_MR) {
            const int64_t mr = mc_blk - r0 < FA_MR ? mc_blk - r0 : FA_MR;

            fa64_cols_ladder(mr, bsrc, ldb, panel_a, lda_p, r0, kc, acc + r0 * pnc, pnc,
                             vec_cols);
        }
        if (vec_cols < nc_tile) {
            fa64_tail_cols_rows(bsrc, ldb, panel_a, lda_p, mc_blk, kc, acc, pnc, vec_cols,
                                nc_tile);
        }
    }
    fa64_store_block(acc, mc_blk, pnc, (double *)c->out_base, i0, j0, nc_tile, p->ldc,
                     p->out_col_major);
}

/* Task f64 của lưới tile: task = jb * row_blocks + ib như fa_task32; slot là chỉ số slot ws
 * của luồng chạy task (0 ở đường đơn luồng), < số slot của ws theo bất biến của fa_pool_run
 * và fa_executor_threads. */
static void fa_task64(void *vctx, int64_t task, int slot) {
    const fa_task64_ctx *c = (const fa_task64_ctx *)vctx;
    const int64_t ib = task % c->row_blocks;
    const int64_t jb = task / c->row_blocks;

    fa64_gemm_block(c, ib * FA_MC, jb * FA_NC, slot);
}

/* Một lát GEMM f64 (mode f64): như fa_gemm_slice của f32, cùng lưới tile, cùng luật song song
 * (p->use_parallel của fa_par_eligible), `ws` trỏ slot 0 của ws f64 đã kiểm ở bước 9. */
static void fa_gemm_slice_f64(const fa_executor *exec, const void *a_base, const void *b_base,
                              void *out_base, int64_t a_s0, int64_t a_s1, int64_t b_s0,
                              int64_t b_s1, const fa_plan *p, void *ws) {
    fa_task64_ctx c;
    int64_t task;

    c.exec = (fa_executor *)exec;
    c.a_base = a_base;
    c.b_base = b_base;
    c.out_base = out_base;
    c.a_s0 = a_s0;
    c.a_s1 = a_s1;
    c.b_s0 = b_s0;
    c.b_s1 = b_s1;
    c.p = p;
    c.ws = ws;
    c.row_blocks = (p->m + FA_MC - 1) / FA_MC;
    if (p->use_parallel) {
        fa_pool_run(c.exec, fa_task64, &c, p->par_tasks);
    } else {
        for (task = 0; task < p->par_tasks; ++task) {
            fa_task64(&c, task, 0);
        }
    }
}

/*
 * Bản chụp descriptor: chép cả struct *src (144 byte) vào *dst và trả dst.
 * src NULL thì trả NULL, không chép: fa_plan_shape trả MLL_E_ARG cho descriptor NULL đầu tiên
 * theo thứ tự out, a, b (bước 1 của matmul.h), như khi chưa có bản chụp.
 */
static const mll_tensor *fa_snapshot(const mll_tensor *src, mll_tensor *dst) {
    if (src == NULL) {
        return NULL;
    }
    *dst = *src;
    return dst;
}

/* ---- Hàm công khai ---- */

/*
 * Thân dùng chung của hai biến thể workspace (không ctx = đơn luồng như lịch sử;
 * có ctx = theo số luồng của ctx). ctx NULL ở biến thể ctx được coi như không ctx.
 */
static size_t fa_workspace_impl(const fa_executor *exec, const mll_tensor *out,
                                const mll_tensor *a, const mll_tensor *b) {
    fa_plan p;

    if (fa_plan_shape(out, a, b, &p) != MLL_OK ||
        fa_plan_layout(out, a, b, &p, exec) != MLL_OK) {
        return 0;
    }
    return p.ws_need;
}

MLL_API size_t mll_matmul_avx2_workspace(const mll_tensor *out, const mll_tensor *a,
                                         const mll_tensor *b) {
    return fa_workspace_impl(NULL, out, a, b);
}

MLL_API size_t mll_matmul_avx2_ctx_workspace(const fa_executor *exec, const mll_tensor *out,
                                             const mll_tensor *a, const mll_tensor *b) {
    return fa_workspace_impl(exec, out, a, b);
}

static mll_status fa_matmul_impl(const fa_executor *exec, const mll_tensor *out,
                                 const mll_tensor *a, const mll_tensor *b, void *ws,
                                 size_t ws_bytes) {
    mll_tensor out_snap;
    mll_tensor a_snap;
    mll_tensor b_snap;
    fa_plan p;
    mll_status st;
    uintptr_t out_lo = 0;
    uintptr_t out_hi = 0;
    uintptr_t a_lo = 0;
    uintptr_t a_hi = 0;
    uintptr_t b_lo = 0;
    uintptr_t b_hi = 0;
    int reads_inputs;

    /*
     * Từ đây out, a, b trỏ tới bản chụp cục bộ (hoặc NULL), không còn trỏ
     * descriptor của bên gọi; không dòng nào bên dưới đọc descriptor của bên gọi. Descriptor
     * nằm trong vùng kernel ghi (khoảng byte của out, need byte đầu của ws) là vi phạm tiền
     * điều kiện alias của bên gọi; khi đó lần ghi vào out hay ws chỉ đè descriptor gốc, kernel
     * vẫn dùng giá trị đã chụp, nên kết quả và vùng ghi như khi descriptor nằm ngoài.
     */
    out = fa_snapshot(out, &out_snap);
    a = fa_snapshot(a, &a_snap);
    b = fa_snapshot(b, &b_snap);

    st = fa_plan_shape(out, a, b, &p);
    if (st != MLL_OK) {
        return st;
    }
    if (p.kind == FA_EMPTY) {
        return MLL_OK; /* out có numel = 0 */
    }
    reads_inputs = (p.kind == FA_GEMM); /* K = 0: a, b rỗng, không đọc */

    if (out->data == NULL || (reads_inputs && (a->data == NULL || b->data == NULL))) {
        return MLL_E_ARG;
    }

    /*
     * Khoảng byte bảo thủ; tràn số là MLL_E_SHAPE. Kiểm này cũng bảo đảm mọi offset
     * phần tử dùng bên dưới không tràn int64 và nằm trong không gian địa chỉ.
     */
    st = mll_tensor_byte_range(out, &out_lo, &out_hi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(a, &a_lo, &a_hi);
    if (st != MLL_OK) {
        return st;
    }
    st = mll_tensor_byte_range(b, &b_lo, &b_hi);
    if (st != MLL_OK) {
        return st;
    }
    if (mll_ranges_overlap(out_lo, out_hi, a_lo, a_hi) ||
        mll_ranges_overlap(out_lo, out_hi, b_lo, b_hi)) {
        return MLL_E_ALIAS;
    }

    st = fa_plan_layout(out, a, b, &p, exec);
    if (st != MLL_OK) {
        return st;
    }
    if (!fa_aligned(out->data, p.elem) ||
        (reads_inputs && (!fa_aligned(a->data, p.elem) || !fa_aligned(b->data, p.elem)))) {
        return MLL_E_LAYOUT;
    }

    /*
     * Bước 9 của matmul.h, giữ đúng vị trí sau căn lề (bước 8): khi đường nhanh cần ws
     * (mọi dtype ở kind GEMM, kể cả mode dot vì ws không đổi theo mode), ws NULL, thiếu
     * byte, không căn MLL_WS_ALIGN hoặc tràn địa chỉ trả MLL_E_WORKSPACE; phần ws đầu need
     * byte giao out/a/b trả MLL_E_ALIAS. need = 0 (FA_ZERO) thì không kiểm như ref.
     */
    if (p.ws_need > 0u) {
        uintptr_t ws_lo = (uintptr_t)ws;
        uintptr_t ws_hi;

        if (ws == NULL || ws_bytes < p.ws_need || ws_lo % (uintptr_t)MLL_WS_ALIGN != 0u ||
            p.ws_need > UINTPTR_MAX - ws_lo) {
            return MLL_E_WORKSPACE;
        }
        ws_hi = ws_lo + p.ws_need;
        if (mll_ranges_overlap(ws_lo, ws_hi, out_lo, out_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, a_lo, a_hi) ||
            mll_ranges_overlap(ws_lo, ws_hi, b_lo, b_hi)) {
            return MLL_E_ALIAS;
        }
    }

    /* Từ đây không còn đường trả lỗi; out chỉ bị ghi sau dòng này.
     * Duyệt mọi lát batch đã broadcast theo thứ tự hàng của out đã chuẩn
     * hoá; mỗi lát đi qua đúng một đường tính của file này (ghi +0 cho K = 0,
     * mode dot, khối AVX2 f32/bf16/f16 hoặc GEMM f64; mode chốt một lần ở plan nên
     * mọi lát cùng mode), chỉ khác con trỏ gốc của lát.
     * Offset của mỗi lát nằm trong [0, span) đã kiểm ở các bước trên:
     * tổng offset batch cộng offset trong lát không vượt reach của tensor,
     * và phép cộng các stride batch có kiểm tràn ở fa_plan_shape (tích
     * batch) cùng mll_tensor_byte_range (reach từng tensor). */
    {
        int64_t batch_index[MLL_MAX_DIMS];
        int64_t a_off = 0;
        int64_t b_off = 0;
        int64_t out_off = 0;
        int64_t flat;
        int32_t d;

        for (d = 0; d < MLL_MAX_DIMS; ++d) {
            batch_index[d] = 0;
        }
        for (flat = 0; flat < p.batch_numel; ++flat) {
            int64_t a_s_row = 0;
            int64_t a_s_col = 0;
            int64_t b_s_row = 0;
            int64_t b_s_col = 0;
            unsigned char *a_base;
            unsigned char *b_base;
            unsigned char *out_base;

            fa_slice_strides(a, a->ndim == 1 ? 1 : 0, 0, &a_s_row, &a_s_col);
            fa_slice_strides(b, 0, b->ndim == 1 ? 1 : 0, &b_s_row, &b_s_col);
            a_base = (unsigned char *)a->data + (size_t)a_off * p.elem;
            b_base = (unsigned char *)b->data + (size_t)b_off * p.elem;
            out_base = (unsigned char *)out->data + (size_t)out_off * p.elem;

            if (p.kind == FA_ZERO) {
                fa_zero_out(out_base, &p);
            } else if (p.dot_mode != FA_DOT_NONE) {
                fa_dot_slice(exec, a_base, b_base, out_base, a_s_row, b_s_col, &p);
            } else if (p.dtype == MLL_F64) {
                fa_gemm_slice_f64(exec, a_base, b_base, out_base, a_s_row, a_s_col,
                                  b_s_row, b_s_col, &p, ws);
            } else {
                fa_gemm_slice(exec, a_base, b_base, out_base, a_s_row, a_s_col, b_s_row,
                              b_s_col, &p, ws);
            }

            /* Tiến chỉ số batch như bộ đếm hỗn hợp, chiều cuối chạy nhanh nhất. */
            d = p.batch_ndim - 1;
            while (d >= 0) {
                if (batch_index[d] + 1 < p.batch_shape[d]) {
                    batch_index[d] += 1;
                    a_off += p.stride_a_batch[d];
                    b_off += p.stride_b_batch[d];
                    out_off += p.stride_out_batch[d];
                    break;
                }
                a_off -= p.stride_a_batch[d] * batch_index[d];
                b_off -= p.stride_b_batch[d] * batch_index[d];
                out_off -= p.stride_out_batch[d] * batch_index[d];
                batch_index[d] = 0;
                --d;
            }
        }
    }
    return MLL_OK;
}

MLL_API mll_status mll_matmul_avx2(const mll_tensor *out, const mll_tensor *a, const mll_tensor *b,
                                   void *ws, size_t ws_bytes) {
    return fa_matmul_impl(NULL, out, a, b, ws, ws_bytes);
}

MLL_API mll_status mll_matmul_avx2_ctx(fa_executor *exec, const mll_tensor *out,
                                       const mll_tensor *a, const mll_tensor *b, void *ws,
                                       size_t ws_bytes) {
    return fa_matmul_impl(exec, out, a, b, ws, ws_bytes);
}

MLL_API int mll_matmul_avx2_has_nan(const mll_tensor *out) {
    int64_t index[MLL_MAX_DIMS] = {0};
    int32_t outer[MLL_MAX_DIMS];
    int32_t outer_n = 0;
    int64_t n = 1; /* đoạn trong cùng: n phần tử cách nhau s, gộp các chiều liền nhau */
    int64_t s = 1;
    int64_t off = 0;
    size_t elem;
    int32_t d;

    for (d = out->ndim - 1; d >= 0; --d) {
        const int64_t len = out->shape[d];

        if (len == 0) {
            return 0;
        }
        if (len == 1) {
            continue;
        }
        if (n == 1) {
            n = len;
            s = out->stride[d];
        } else if (outer_n == 0 && out->stride[d] == n * s) {
            n *= len;
        } else {
            outer[outer_n++] = d;
        }
    }
    elem = out->dtype == MLL_F64 ? 8u : out->dtype == MLL_F32 ? 4u : 2u;
    for (;;) {
        if (mll_row_has_nan(out->dtype, (const unsigned char *)out->data + (size_t)off * elem, n, s)) {
            return 1;
        }
        for (d = 0; d < outer_n; ++d) {
            const int32_t dim = outer[d];

            off += out->stride[dim];
            if (++index[d] < out->shape[dim]) {
                break;
            }
            off -= out->stride[dim] * out->shape[dim];
            index[d] = 0;
        }
        if (d == outer_n) {
            return 0;
        }
    }
}

/* Trị tuyệt đối lớn nhất (mẫu bit) của các phần tử một tensor f32, bf16 hoặc f16. NaN lớn hơn inf
 * theo mẫu bit, nên giá trị >= mẫu của inf nghĩa là có NaN hay inf. Tensor rỗng trả 0. */
static uint32_t fa_max_abs_bits(const mll_tensor *t) {
    int64_t index[MLL_MAX_DIMS] = {0};
    const int64_t n = t->ndim > 0 ? t->shape[t->ndim - 1] : 1;
    const int64_t s = t->ndim > 0 ? t->stride[t->ndim - 1] : 1;
    int64_t off = 0;
    uint32_t top = 0u;
    int32_t d;

    for (d = 0; d < t->ndim; ++d) {
        if (t->shape[d] == 0) {
            return 0u;
        }
    }
    for (;;) {
        int64_t i = 0;
        if (t->dtype == MLL_F32) {
            const uint32_t *v = (const uint32_t *)t->data + off;
            if (s == 1) {
                const __m256i mask = _mm256_set1_epi32(0x7FFFFFFF);
                __m256i m = _mm256_setzero_si256();
                __m128i h;
                for (; i + 8 <= n; i += 8) {
                    __m256i x = _mm256_loadu_si256((const __m256i *)(const void *)(v + i));
                    m = _mm256_max_epu32(m, _mm256_and_si256(x, mask));
                }
                h = _mm_max_epu32(_mm256_castsi256_si128(m), _mm256_extracti128_si256(m, 1));
                h = _mm_max_epu32(h, _mm_shuffle_epi32(h, 0x4E));
                h = _mm_max_epu32(h, _mm_shuffle_epi32(h, 0xB1));
                if ((uint32_t)_mm_cvtsi128_si32(h) > top) {
                    top = (uint32_t)_mm_cvtsi128_si32(h);
                }
            }
            for (; i < n; ++i) {
                const uint32_t x = v[i * s] & 0x7FFFFFFFu;
                top = x > top ? x : top;
            }
        } else {
            const uint16_t *v = (const uint16_t *)t->data + off;
            for (; i < n; ++i) {
                const uint32_t x = (uint32_t)v[i * s] & 0x7FFFu;
                top = x > top ? x : top;
            }
        }
        for (d = t->ndim - 2; d >= 0; --d) {
            if (index[d] + 1 < t->shape[d]) {
                index[d] += 1;
                off += t->stride[d];
                break;
            }
            off -= t->stride[d] * index[d];
            index[d] = 0;
        }
        if (d < 0) {
            return top;
        }
    }
}

/* Giá trị của mẫu bit trị tuyệt đối hữu hạn. */
static double fa_abs_value(int32_t dtype, uint32_t bits) {
    float f;

    if (dtype == MLL_F16) {
        return (double)_cvtsh_ss((unsigned short)bits);
    }
    if (dtype == MLL_BF16) {
        bits <<= 16;
    }
    memcpy(&f, &bits, sizeof f);
    return (double)f;
}

/* Số phần tử, chặn trên ở INT64_MAX / 4 để người gọi cộng hai giá trị không tràn. */
static int64_t fa_numel_capped(const mll_tensor *t) {
    int64_t n = 1;
    int32_t d;

    for (d = 0; d < t->ndim; ++d) {
        if (__builtin_mul_overflow(n, t->shape[d], &n) || n > INT64_MAX / 4) {
            return INT64_MAX / 4;
        }
    }
    return n;
}

MLL_API int mll_matmul_avx2_needs_recheck(const mll_tensor *out, const mll_tensor *a,
                                          const mll_tensor *b) {
    if (a->dtype != MLL_F64 && fa_numel_capped(a) + fa_numel_capped(b) <= fa_numel_capped(out) / 2) {
        const uint32_t inf = a->dtype == MLL_F32 ? 0x7F800000u : a->dtype == MLL_BF16 ? 0x7F80u : 0x7C00u;
        const uint32_t ta = fa_max_abs_bits(a);
        const uint32_t tb = fa_max_abs_bits(b);

        if (ta < inf && tb < inf) {
            /* Mọi tổng riêng của K tích không vượt K * max|a| * max|b| * (1 + 2^-24)^K; dưới 1e38
             * thì không phép nhân hay cộng f32 nào tràn, nên không sinh inf - inf. */
            const double bound = (double)a->shape[a->ndim - 1] * fa_abs_value(a->dtype, ta) *
                                 fa_abs_value(b->dtype, tb);
            if (bound < 1e38) {
                return 0;
            }
        }
    }
    return mll_matmul_avx2_has_nan(out);
}

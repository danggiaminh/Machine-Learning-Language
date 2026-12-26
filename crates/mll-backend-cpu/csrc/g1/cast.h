/*
 * cast.h: mll_cast, đổi dtype từng phần tử: out[i] = in[i] đổi sang dtype của out.
 *
 * Quyết định riêng của cast
 * - Quyết định (1), làm tròn: một routine tổng quát nhận giá trị chính xác (dấu, significand số
 *   nguyên không dấu 64 bit, lũy thừa nhị phân) rồi làm tròn RNE đúng một lần về (p, emin, emax)
 *   của đích. Không đi qua trung gian f32 đã làm tròn, không dùng round-to-odd. Mọi giá trị hữu
 *   hạn khác 0 có đích số thực khác dtype nguồn đi qua routine này; ±0, ±inf, NaN được mã hóa
 *   thẳng; cùng dtype là sao chép bit. Chi tiết ở mục "Làm tròn".
 * - Quyết định (2), không dùng chuyển đổi C: kernel không có phép toán số thực và không có
 *   chuyển đổi số thực nào của C (không (float)double, (double)int64_t, (int32_t)double, ...).
 *   Phần tử 2, 4, 8 byte được đọc và ghi bằng memcpy, phần tử 1 byte qua unsigned char, đều dưới
 *   dạng mẫu bit số nguyên; mọi bước đổi kiểu là số học trên uint64_t. Hệ quả: kết quả từng bit
 *   không phụ thuộc chế độ làm tròn hiện hành, FTZ hay DAZ do bên gọi đặt; kernel không bật cờ
 *   ngoại lệ FP nào nên không thể gây bẫy FP; không chạm hành vi không xác định của C11 6.3.1.4,
 *   6.3.1.5 (đổi số thực ngoài miền) hay kết quả do cài đặt định nghĩa của 6.3.1.3 (đổi sang số
 *   nguyên có dấu hẹp hơn). Vì không dựa vào Annex F, cast.c không có #error cho __STDC_IEC_559__;
 *   các #error chép từ scale_axpy.c vẫn giữ.
 * - Quyết định (3), lỗi số thực sang số nguyên: MLL_E_INDEX (mã D-0401); lý do ở mục
 *   "Số thực sang số nguyên".
 * - Quyết định (4), NaN khác dtype: giữ bit dấu; trường định trị đích lấy các bit cao nhất của
 *   trường nguồn (thu hẹp) hoặc trường nguồn dời trái (mở rộng); luôn bật bit quiet (bit cao nhất
 *   của trường định trị đích). Vì vậy NaN chỉ có payload ở bit thấp vẫn ra NaN, không ra inf. Với
 *   f32 <-> f64, mẫu bit trùng lệnh SSE cvtss2sd, cvtsd2ss. Mẫu bit NaN khác dtype không được cam
 *   kết ngoài điều trên; test chỉ so NaN bằng mask.
 * - Quyết định (5), bool: byte đọc vào khác 0 là true. bool -> bool ghi (byte != 0): với mọi đầu
 *   vào hợp lệ (0, 1) đây đúng là sao chép bit; byte khác vẫn chỉ cho 0 hoặc 1, vì mọi kernel
 *   ghi bool chỉ được ghi 0 hoặc 1.
 * - Quyết định (6), bước 9 quét bằng đúng kế hoạch duyệt của bước 10 (cùng hàm lập kế hoạch,
 *   thuần, gọi lại cho cùng kết quả), nên tập offset của in được quét trùng tập offset được đổi khi
 *   ghi. in expand (stride 0) được quét lặp: tối đa numel(out) lần đọc, dừng ở phần tử xấu đầu
 *   tiên.
 * - Quyết định (7), NHÁNH BẤT BIẾN NỘI BỘ ở bước 10: bộ đổi số thực sang số nguyên vẫn kiểm từng
 *   phần tử khi ghi; gặp phần tử xấu thì ghi 0 cho phần tử đó, đổi tiếp phần còn lại, rồi trả
 *   MLL_E_ALIAS_PHYS (mã X-0230).
 *   - Không thể đạt được khi bên gọi giữ tiền điều kiện alias và luồng: kernel chạy một luồng,
 *     không bao giờ ghi vào in, khoảng địa chỉ ảo của out không giao của in (bước 6), và
 *     bước 10 đọc đúng các byte bước 9 đã quét theo cùng kế hoạch duyệt (Quyết định (6)). Nhánh tới
 *     được khi byte của in đổi giữa bước 9 và bước 10, tức bên gọi vi phạm tiền điều kiện: alias
 *     vật lý (out và in chung byte vật lý qua hai địa chỉ ảo, ví dụ memfd_create rồi ánh xạ
 *     hai lần; chính lần ghi out ở bước 10 đổi in, trong một luồng, tái hiện tất định) hoặc luồng,
 *     tiến trình khác hay signal handler ghi vào in.
 *   - Trong nhánh này out CÓ THỂ ĐÃ BỊ GHI (mọi phần tử đã đổi, phần tử xấu thành 0); bảo đảm
 *     "không ghi gì vào out khi trả mã lỗi" KHÔNG được hứa ở đây. Đây là ngoại lệ duy nhất: mọi
 *     mã lỗi khác đều trả trước byte ghi đầu tiên.
 *   - Lý do giữ nhánh: lỗi không bị nuốt thành giá trị sai âm thầm; không có hành vi không xác định
 *     vì không có chuyển đổi C (Quyết định (2)); chi phí một phép so mỗi phần tử; test được qua API
 *     bằng alias vật lý (memfd, một luồng), không cần chạy đua luồng.
 * - Quyết định (8), ngoài các #error của scale_axpy.c, cast.c dừng biên dịch khi trình biên dịch báo
 *   thứ tự byte của số thực khác của số nguyên (__FLOAT_WORD_ORDER__ khác __BYTE_ORDER__), vì
 *   f64, f32 được đọc như số nguyên cùng độ rộng. Trình biên dịch không định nghĩa hai macro này
 *   thì kiểm không có tác dụng.
 * - Quyết định (9), mll_cast_workspace không đọc trường nào (gọi được cả khi descriptor NULL);
 *   mll_cast bỏ qua ws, ws_bytes (mọi giá trị, kể cả NULL, 0), như scale_axpy.c.
 * - Thứ tự kiểm 1-10: mục "Thứ tự kiểm".
 *
 * Ngữ nghĩa (mọi 64 cặp dtype, 8 x 8, kể cả cùng dtype)
 * - Shape: out.ndim == in.ndim và out.shape[i] == in.shape[i] với mọi i; sai: MLL_E_SHAPE. Không
 *   broadcast, kể cả out [1] với in 0 chiều.
 * - numel(out) = 0: MLL_OK, không đọc, không ghi; data khi đó được là NULL.
 * - Cùng dtype (trừ bool, Quyết định (5)): sao chép từng bit; giữ payload NaN (kể cả NaN báo hiệu),
 *   -0, subnormal.
 * - Số thực sang số thực:
 *   - mở rộng (f16, bf16 -> f32, f64; f32 -> f64): chính xác; subnormal nguồn thành số thường hoặc
 *     subnormal đích cùng giá trị.
 *   - thu hẹp (f64 -> f32, bf16, f16; f32 -> bf16, f16) và f16 <-> bf16 (cả hai chiều đều có thể
 *     làm tròn: bf16 thiếu bit định trị, f16 thiếu mũ): RNE một lần từ giá trị chính xác; giữ kết
 *     quả subnormal (không flush-to-zero); vượt ngưỡng tràn ra ±inf; |x| nhỏ hơn nửa subnormal nhỏ
 *     nhất của đích (hoặc bằng, hòa về chẵn) ra 0 cùng dấu (f64 âm rất nhỏ -> f32 cho -0.0).
 * - Số nguyên sang số thực (i64, i32, i8 -> f64, f32, bf16, f16): RNE một lần, ví dụ i64 2^63 - 1
 *   -> f64 2^63, 2^53 + 1 -> f64 2^53, 2^24 + 1 -> f32 2^24. Số nguyên 0 cho +0. Vượt ngưỡng tràn
 *   ra ±inf (chỉ xảy ra với đích f16, khi |v| >= 65520).
 * - Số nguyên sang số nguyên: quấn vòng bù hai (giữ N bit thấp rồi diễn giải có dấu); i8, i32 ->
 *   i64 và i8 -> i32 mở rộng dấu. Tính trên uint64_t, ghi N bit thấp; không có phép đổi sang số
 *   nguyên có dấu hẹp hơn.
 * - bool sang kiểu số: 0 hoặc 1 (+0.0 hoặc 1.0 với số thực). Mọi kiểu sang bool: x != 0 (NaN -> 1,
 *   ±inf -> 1, subnormal -> 1, -0.0 -> 0, +0.0 -> 0).
 * - Số thực sang số nguyên: mục "Số thực sang số nguyên".
 *
 * Làm tròn (Quyết định (1))
 * - Giá trị chính xác x = (-1)^s * sig * 2^ex, sig là số nguyên không dấu 64 bit: đủ chứa mọi giá
 *   trị nguồn (significand 53 bit của f64, |i64| <= 2^63). e là mũ của bit cao nhất:
 *   2^e <= |x| < 2^(e+1). ulp của đích tại |x| là 2^q với q = max(e, emin) - (p - 1).
 * - m = RNE(|x| / 2^q): dời trái khi chính xác (mở rộng), hoặc dời phải rồi so phần dư với nửa ulp
 *   (lớn hơn thì cộng 1; bằng thì cộng 1 khi m lẻ). Phép dời 64 bit trở lên được xử lý riêng
 *   (phần dư so với nửa bằng số học, không dời quá độ rộng).
 * - Mẫu bit = ((q - qmin) << (p - 1)) + m với qmin = emin - (p - 1). Công thức đúng cho cả
 *   subnormal (q = qmin, m < 2^(p-1), trường mũ 0) và số thường; m = 2^p (nhớ khi làm tròn lên) tự
 *   tăng trường mũ, nên các ca nhớ đều tự nhiên: significand sang mũ (f64 1.9999999999999998 ->
 *   f32 2.0), subnormal lớn nhất sang số thường nhỏ nhất, max finite sang inf.
 * - (p, emin, emax): f64 (53, -1022, 1023); f32 (24, -126, 127); bf16 (8, -126, 127);
 *   f16 (11, -14, 15).
 * - Không bao giờ có hai lần làm tròn: f64 -> bf16, f16 và i64, i32 -> f32, bf16, f16 đi thẳng từ
 *   giá trị chính xác tới đích.
 *
 * Ngưỡng tràn (RNE, hòa về chẵn, nên điểm giữa của max finite và 2^(emax+1) ra inf)
 * - f32: |x| >= 2^128 - 2^103 -> ±inf (FLT_MAX = 2^128 - 2^104, nửa ulp 2^103).
 * - bf16: |x| >= 2^128 - 2^119 -> ±inf (max 2^128 - 2^120, nửa ulp 2^119).
 * - f16: |x| >= 65520 -> ±inf (max 65504, nửa ulp 16).
 * - f64: chỉ nhận nguồn hẹp hơn hoặc số nguyên, không bao giờ tràn.
 * - Cài đặt: e > emax trả ±inf ngay (|x| >= 2^(emax+1)); còn lại, mẫu bit sau làm tròn lớn hơn
 *   hoặc bằng mẫu bit của inf thì trả ±inf. Không so sánh trên số thực, không dựa vào chuyển đổi C
 *   (C11 6.3.1.5 không định nghĩa kết quả khi tràn).
 *
 * Số thực sang số nguyên (f64, f32, bf16, f16 -> i64, i32, i8)
 * - Cắt về 0, tính bằng dời bit trên significand. Hợp lệ khi trunc(x) thuộc [-2^(N-1), 2^(N-1) - 1],
 *   tức theo giá trị số thực:
 *     i64: -2^63 <= x < 2^63 (giữa -2^63 - 1 và -2^63 không có giá trị nguồn nào);
 *     i32: -2147483649.0 < x < 2147483648.0;
 *     i8:  -129.0 < x < 128.0.
 *   ±0 -> 0; -0.5 -> 0; -1.9 -> -1.
 * - NaN, ±inf, hoặc trunc(x) ngoài khoảng: MLL_E_INDEX ở bước 9, không ghi byte nào, kể cả khi
 *   phần tử xấu nằm cuối cùng trong thứ tự duyệt.
 * - Lý do chọn MLL_E_INDEX (Quyết định (3)): mã này nghĩa là "giá trị chỉ số trong dữ liệu
 *   ngoài khoảng (token id, nhãn)". Giá trị được cast không phải chỉ số, nhưng cùng bản chất: một
 *   giá trị trong dữ liệu nằm ngoài khoảng mà op nhận được; MLL_E_INDEX thuộc tiền tố D (lỗi
 *   dữ liệu), đúng nguyên nhân. MLL_E_UNSUPPORTED (tổ hợp hợp lệ mà backend chưa làm) thuộc tiền
 *   tố N hoặc X, tức đổ lỗi dữ liệu cho backend, nên không chọn.
 *
 * Layout (stride theo phần tử):
 * - in: mọi stride >= 0, kể cả 0 (expand) và view tự chồng (chỉ đọc). Chiều kích thước 1 không bị
 *   kiểm stride.
 * - out: chiều kích thước lớn hơn 1 có stride 0: MLL_E_LAYOUT. Không được tự chồng, cùng điều kiện
 *   lồng nhau như bin_check_out_layout (binary.h): sắp các chiều kích thước lớn hơn 1 theo stride
 *   tăng dần; mỗi stride phải lớn hơn tổng stride * (kích thước - 1) của các chiều đứng trước; sai:
 *   MLL_E_LAYOUT. Mọi hoán vị (ví dụ chuyển vị) của layout hàng-chính có đệm đều đạt; điều kiện này
 *   đủ chứ không cần, vài layout xen kẽ không tự chồng vẫn bị từ chối.
 * - data của out và in phải căn theo kích thước phần tử của dtype mình; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte [lo, hi) (mll_tensor_byte_range, bảo thủ) của out giao khoảng của in:
 *   MLL_E_ALIAS, kể cả trùng nhau (cùng dtype hay khác dtype) và hai view xen kẽ. cast luôn ngoài
 *   chỗ; không có tham số inout. Kiểm so địa chỉ ảo; alias vật lý (ví dụ memfd map hai lần) là
 *   tiền điều kiện của bên gọi, kernel không phát hiện.
 *
 * Workspace: mll_cast_workspace luôn trả 0 cho mọi cặp dtype; không đọc trường nào, gọi
 *   được khi data == NULL (Quyết định (9)).
 *
 * Ghi: chỉ sau khi mọi kiểm và bước quét đã qua. Kernel ghi đúng numel phần tử của out, tại
 *   offset tổng chỉ số * stride; byte đệm ngoài view không bị chạm; in không bao giờ bị ghi. Mỗi
 *   phần tử tính độc lập, nên kết quả tất định từng bit. Ngoại lệ duy nhất của "out không đổi khi
 *   lỗi" là nhánh bất biến nội bộ của Quyết định (7), chỉ đạt được khi bên gọi vi phạm tiền điều kiện
 *   (alias vật lý hoặc ghi đồng thời).
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check trên out, rồi in → status lỗi.
 * 2. Shape: out.ndim == in.ndim và từng chiều bằng nhau → MLL_E_SHAPE.
 * 3. numel(out) = 0 → MLL_OK, không đọc, không ghi.
 * 4. data NULL của descriptor không rỗng → MLL_E_ARG.
 * 5. mll_tensor_byte_range cho từng descriptor → MLL_E_SHAPE nếu tràn.
 * 6. Alias: khoảng byte của out giao của in (kể cả trùng) → MLL_E_ALIAS.
 * 7. Layout của out: stride 0 ở chiều dài > 1 → MLL_E_LAYOUT; điều kiện lồng nhau như `bin_check_out_layout` → MLL_E_LAYOUT. Input: stride ≥ 0, cho phép 0 và view tự chồng (chỉ đọc).
 * 8. Căn lề: data của out và in căn theo kích thước phần tử → MLL_E_LAYOUT.
 * 9. Quét float → int (xem trên) → MLL_E_INDEX, out không đổi.
 * 10. Lập kế hoạch duyệt (bỏ chiều 1, gộp chiều liền kề; phòng thủ trả MLL_E_INVARIANT trước khi ghi), rồi chạy.
 * Mọi lỗi trả về trước bước 10 thì out và in không đổi byte.
 *
 * Chi tiết các bước:
 * - 1: descriptor NULL: MLL_E_ARG; ndim ngoài 0..8 hoặc shape âm: MLL_E_SHAPE; stride âm:
 *   MLL_E_LAYOUT; mã dtype sai: MLL_E_DTYPE. Mọi mã dtype hợp lệ đều được hỗ trợ (không có
 *   MLL_E_DTYPE hay MLL_E_UNSUPPORTED do cặp dtype).
 * - 4: sau bước 2, out không rỗng kéo theo in không rỗng; kernel kiểm data của cả hai.
 * - 7: stride >= 0 của in đã kiểm ở bước 1; in không có kiểm layout nào khác.
 * - 9: Trước khi quét, với mọi cặp dtype, cv_make_conv lặp lại kiểm mã dtype của bước 1
 *   (MLL_E_INVARIANT, không xảy ra khi bước 1 đã qua). Quét chỉ chạy khi in là số thực và out là
 *   số nguyên; đọc mọi phần tử của in tại offset theo stride của in (Quyết định (6)), dừng ở phần tử
 *   xấu đầu tiên; không ghi gì. Bước này lập kế hoạch duyệt bằng cùng hàm của bước 10, nên kiểm
 *   phòng thủ của hàm đó (MLL_E_INVARIANT, không xảy ra khi các bước trước đã qua) cũng có thể trả
 *   ở đây, trước khi quét.
 * - 10: kiểm phòng thủ của bước lập kế hoạch trả MLL_E_INVARIANT, luôn trước byte ghi đầu tiên (out
 *   không đổi). Sau khi bắt đầu ghi chỉ còn một đường lỗi: MLL_E_ALIAS_PHYS của nhánh alias vật lý,
 *   Quyết định (7), chỉ đạt được khi bên gọi vi phạm tiền điều kiện (alias vật lý hoặc ghi đồng
 *   thời); ở đường đó out có thể đã bị ghi và bảo đảm "không ghi khi lỗi" không được hứa.
 *
 * Rủi ro đã xét (hỏng; phòng; khi không phục hồi được; chi phí; test):
 * - Ghi một phần out rồi mới thấy lỗi (kể cả phần tử xấu cuối cùng): bước 1-9 xong trước khi ghi;
 *   bước 9 quét toàn bộ in; trả mã, out nguyên vẹn; quét thêm một lượt đọc O(numel) chỉ cho cặp
 *   số thực sang số nguyên, phần kiểm khác O(ndim); test so byte trước và sau ở mọi ca lỗi, ca phần
 *   tử xấu duy nhất ở vị trí cuối của in không liền.
 * - in bị đổi giữa quét và ghi (bên gọi vi phạm tiền điều kiện alias: out và in chung byte vật lý
 *   qua hai địa chỉ ảo, chính lần ghi out đổi in; hoặc vi phạm tiền điều kiện luồng: luồng, tiến
 *   trình khác hay signal handler ghi vào in): không phòng được trong kernel, bước 6 chỉ so khoảng
 *   địa chỉ ảo; nhánh bất biến nội bộ Quyết định (7) (ghi 0 cho phần tử xấu, trả MLL_E_ALIAS_PHYS,
 *   out có thể đã bị ghi, không hứa "không ghi khi lỗi"); phần tử bị đổi mà vẫn hợp lệ, và mọi cặp
 *   dtype khác, có thể ra giá trị sai với MLL_OK; một phép so mỗi phần tử; test tất định trong một
 *   luồng bằng memfd map hai lần.
 * - Chồng byte (đọc in đã bị ghi đè): bước 6, kiểm theo khoảng, bảo thủ; MLL_E_ALIAS; O(1); ca out
 *   == in, giao một phần, view xen kẽ, khác dtype cùng vùng nhớ; ca hai nửa liền kề hợp lệ.
 * - out tự chồng (một phần tử bị ghi nhiều lần): bước 7; MLL_E_LAYOUT; sắp tối đa 8 chiều; ca
 *   stride 0, as_strided tự chồng, chuyển vị và có đệm hợp lệ.
 * - Tràn số offset dẫn tới ghi hay đọc ngoài vùng: bước 5 chặn tổng stride * (kích thước - 1) nhân
 *   kích thước phần tử và địa chỉ cuối; mọi offset byte trong vòng lặp <= (span - 1) * kích thước
 *   phần tử, đã kiểm; gộp chiều so bằng phép chia, không nhân tràn; MLL_E_SHAPE; O(ndim); ca
 *   stride 2^62 (cho out và cho in) chạy trong tiến trình con.
 * - Ghi tràn ra đệm ngoài view: chỉ ghi tại offset của phần tử, đúng kích thước phần tử của out; ca
 *   có đệm điền sentinel rồi so bit phần đệm.
 * - Làm tròn hai lần (sai ở ca hòa): không có trung gian; routine đi từ giá trị chính xác; test so
 *   bit với tham chiếu chính xác ở điểm giữa, ±1 ulp f64 quanh điểm giữa, số nguyên lớn.
 * - Tràn số nguyên trong routine làm tròn: dời trái chỉ khi kết quả có bit cao nhất ở vị trí <= p - 1;
 *   dời phải 64 bit trở lên tách nhánh; e > emax thoát sớm nên mẫu bit không vượt mẫu của inf; mọi
 *   mũ và hiệu mũ là int32_t có trị tuyệt đối dưới 2^12; test ca nhớ, max finite, ngưỡng tràn,
 *   subnormal nhỏ nhất.
 * - Số học suy giảm âm thầm (flush-to-zero, đổi chế độ làm tròn, fast-math, độ chính xác dư): không
 *   có phép toán số thực (Quyết định (2)); #error như scale_axpy.c; test so bit với tham chiếu chính
 *   xác, gồm subnormal của mọi dtype.
 * - NaN thành inf khi payload chỉ ở bit thấp: luôn bật bit quiet (Quyết định (4)); test NaN payload
 *   bit thấp của f64, f32, bf16, f16 sang mọi dtype số thực hẹp hơn.
 * - Cast số thực sang số nguyên ngoài khoảng hoặc NaN: bước 9 trả MLL_E_INDEX; không có chuyển đổi
 *   C nên không có hành vi không xác định kể cả nếu bước 10 gặp phần tử xấu (Quyết định (7)); test
 *   biên của i8, i32, i64, NaN, ±inf.
 * - Số nguyên sang số nguyên: quấn vòng bù hai, tính trên uint64_t (không tràn có dấu, không
 *   chuyển đổi do cài đặt định nghĩa); test so với số học số nguyên chính xác.
 * - Bộ đệm thật nhỏ hơn [lo, hi) mà descriptor khai: kernel không thấy được; bên gọi chịu trách
 *   nhiệm (descriptor sai thì truy cập ngoài vùng).
 * Chi phí chạy: mỗi phần tử một lần đọc, giải mã, làm tròn hoặc cắt, một lần ghi, toàn lệnh số
 *   nguyên (vài chục lệnh, nhánh theo dtype cố định trong một lời gọi); cùng dtype là sao chép bit;
 *   số thực sang số nguyên thêm một lượt đọc để quét; chưa vector hóa. Phần kiểm O(ndim), không đọc
 *   data.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không biến toàn cục
 * hay biến static ghi được; không giữ con trỏ nào sau khi trả về.
 */
#ifndef MLL_G1_CAST_H
#define MLL_G1_CAST_H

#include "mll_common.h"

MLL_API size_t     mll_cast_workspace(const mll_tensor *out, const mll_tensor *in);
MLL_API mll_status mll_cast(const mll_tensor *out, const mll_tensor *in, void *ws, size_t ws_bytes);


/* Đường nhanh (mll_cast_avx2, fast/avx2/cast.c): cùng thứ tự kiểm và mã lỗi;
 * chỉ cv_row thêm đường vec8 cho các cặp float->float unit-stride trùng
 * ngữ nghĩa RNE một lần của ref (xem chú thích đầu file fast). Mọi cặp còn
 * lại giữ scalar nguyên văn. Workspace vẫn 0. */
MLL_API size_t     mll_cast_avx2_workspace(const mll_tensor *out, const mll_tensor *in);
MLL_API mll_status mll_cast_avx2(const mll_tensor *out, const mll_tensor *in, void *ws,
                                 size_t ws_bytes);

#endif /* MLL_G1_CAST_H */

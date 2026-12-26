/*
 * rope.h: mll_rope (rotary position embedding, dạng half-split kiểu NeoX/HF Llama).
 * Khung kiểm (layout, alias, kế hoạch duyệt) lấy từ g2/act.h và g2/masked_fill.h; ở đây chỉ ghi
 * phần khác.
 *
 * Công thức. D = x.shape[-1], h = D / 2. Với mỗi hàng (một chỉ số của x.shape[:-1]) và mỗi
 * i trong [0, h): x1 = x[i], x2 = x[i + h], c = cos[i], s = sin[i] (cos, sin đọc theo chỉ số đã
 * broadcast của hàng đó). Mọi phép ở kiểu tính (f64 cho f64; f32 cho f32, bf16, f16), mỗi phép
 * là một câu lệnh riêng, làm tròn đúng một lần (không FMA: -ffp-contract=off):
 *     t1 = x1 * c;  t2 = x2 * s;  out[i]     = t1 - t2;
 *     t3 = x2 * c;  t4 = x1 * s;  out[i + h] = t3 + t4;
 * - bf16, f16: đổi x, cos, sin sang f32 chính xác (mll_bf16_to_f32/mll_f16_to_f32), tính f32 như
 *   trên, rồi làm tròn RNE đúng một lần khi ghi (mll_f32_to_bf16/mll_f32_to_f16). Tham chiếu bit
 *   là phép tính f32 theo công thức trên.
 * - NaN và ±inf lan truyền theo IEEE (ví dụ inf * 0 = NaN); không chặn, không kẹp.
 * - numel(out) = 0: MLL_OK, không đọc, không ghi; data khi đó được là NULL.
 *
 * Lý do half-split: cặp quay là (x[i], x[i + h]), khớp rotate_half của NeoX/HF Llama, nên trọng
 * số đã huấn luyện theo quy ước đó dùng trực tiếp được. Hai nửa liền khối nên đọc, ghi theo stride
 * của chiều cuối, không cần xáo phần tử.
 * Tối ưu nội bộ (không đổi kết quả theo bit): khi cả bốn stride chiều cuối của out, x, cos, sin
 * đều bằng 1, vòng trong duyệt bằng con trỏ tăng dần thay các phép nhân stride; còn lại dùng
 * đường theo stride như cũ (kể cả broadcast stride 0). Xem rope.c.
 * Không có đường interleaved (cặp (x[2i], x[2i + 1]), kiểu GPT-J/Meta gốc): ngoài phạm vi kernel
 * này.
 * Mô hình dùng quy ước đó phải hoán vị trọng số Q, K khi nạp, hoặc chờ kernel riêng.
 * Lý do cos, sin là input: kernel không gọi cos/sin của libm, nên kết quả chỉ phụ thuộc bảng do
 * bên gọi cung cấp (cách tính tần số, theta, NTK/YaRN scaling, vị trí bắt đầu đều thuộc bên gọi);
 * bảng tính một lần và dùng lại cho mọi lớp, mọi head; không có hàm siêu việt trong kernel thì
 * kết quả xác định theo bit trên mọi libm.
 *
 * Dtype: out, cos, sin cùng dtype với x (lệch: MLL_E_DTYPE); nhận f64, f32, bf16, f16. i64, i32,
 *   i8, bool: MLL_E_UNSUPPORTED (sau bước dtype khớp).
 *
 * Shape:
 * - x.ndim >= 1; D = x.shape[-1] chẵn và D >= 2 (D lẻ, D = 0, x 0 chiều: MLL_E_SHAPE).
 * - out.ndim == x.ndim và out.shape[i] == x.shape[i]; sai: MLL_E_SHAPE.
 * - cos, sin: ndim >= 1, ndim <= x.ndim, chiều cuối đúng bằng h; các chiều còn lại broadcast căn
 *   phải vào x.shape[:-1]: mỗi chiều bằng chiều tương ứng của x hoặc bằng 1; chiều thiếu
 *   bên trái coi là 1. Sai: MLL_E_SHAPE. Ví dụ: x [B, T, H, D] với cos [T, 1, h];
 *   x [B, H, T, D] với cos [T, h].
 *
 * Layout (stride theo phần tử): x, cos, sin nhận mọi stride >= 0, kể cả 0 (expand) và tự
 *   chồng (chỉ đọc). Chiều broadcast (thiếu hoặc kích thước 1) đọc với stride 0. out: chiều dài
 *   > 1 có stride 0, hoặc tự chồng: MLL_E_LAYOUT. data của out, x, cos, sin căn theo kích thước
 *   phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của out giao khoảng của x, cos hoặc sin (kể cả trùng, tức tính tại
 *   chỗ): MLL_E_ALIAS. x, cos, sin được giao nhau.
 *
 * Workspace: mll_rope_workspace luôn trả 0, không đọc trường nào; mll_rope bỏ qua ws và
 *   ws_bytes.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: out, x, cos, sin theo thứ tự tham số → status lỗi.
 * 2. out, cos hoặc sin có dtype khác x → MLL_E_DTYPE.
 * 3. dtype không thuộc {f64, f32, bf16, f16} → MLL_E_UNSUPPORTED.
 * 4. shape → MLL_E_SHAPE.
 * 5. numel(out) = 0 → MLL_OK, không đọc data.
 * 6. data NULL của descriptor không rỗng (out, x, cos, sin) → MLL_E_ARG.
 * 7. mll_tensor_byte_range tràn → MLL_E_SHAPE.
 * 8. out giao byte với x, cos hoặc sin → MLL_E_ALIAS.
 * 9. layout của out → MLL_E_LAYOUT.
 * 10. căn lề data của out, x, cos, sin → MLL_E_LAYOUT.
 * 11. lập kế hoạch duyệt theo hàng (chiều ngoài là x.shape[:-1]: bỏ chiều 1, gộp chiều liền kề
 *     với cả bốn tensor; chiều cuối duyệt theo cặp i, i + h); kiểm phòng thủ → MLL_E_INVARIANT,
 *     luôn trước byte ghi đầu tiên.
 * 12. ghi.
 * Mọi lỗi trả trước bước 12 thì out, x, cos, sin không đổi byte.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không biến toàn cục
 * hay static ghi được; không BLAS; không gọi libm.
 */
#ifndef MLL_G2_ROPE_H
#define MLL_G2_ROPE_H

#include "mll_common.h"

MLL_API size_t     mll_rope_workspace(const mll_tensor *out, const mll_tensor *x,
                                      const mll_tensor *cos, const mll_tensor *sin);
MLL_API mll_status mll_rope(const mll_tensor *out, const mll_tensor *x, const mll_tensor *cos,
                            const mll_tensor *sin, void *ws, size_t ws_bytes);


/* Đường nhanh (mll_rope_avx2, fast/avx2/rope.c): cùng thứ tự kiểm và mã lỗi;
 * hàng unit-stride dùng vec8 theo cặp nửa-đầu với mul/sub/add tách riêng
 * (không FMA, bit-identical với ref). Hàng strided giữ scalar nguyên văn. */
MLL_API size_t     mll_rope_avx2_workspace(const mll_tensor *out, const mll_tensor *x,
                                           const mll_tensor *cos, const mll_tensor *sin);
MLL_API mll_status mll_rope_avx2(const mll_tensor *out, const mll_tensor *x, const mll_tensor *cos,
                                 const mll_tensor *sin, void *ws, size_t ws_bytes);

#endif /* MLL_G2_ROPE_H */

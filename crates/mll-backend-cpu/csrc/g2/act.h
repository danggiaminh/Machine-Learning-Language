/*
 * act.h: mll_silu, mll_gelu, mll_relu (hàm kích hoạt từng phần tử).
 * Khung kiểm (layout, alias, kế hoạch duyệt) lấy từ g2/masked_fill.h và g1/scale_axpy.h; ở đây
 * chỉ ghi phần khác.
 *
 * Công thức. Mọi phép ở kiểu tính: f64 cho f64; f32 cho f32, bf16, f16. Mỗi phép là một câu
 * lệnh riêng có biến trung gian, làm tròn đúng một lần (không FMA: -ffp-contract=off).
 * - silu: t = expf(-x); d = 1.0f + t; y = x / d.        (f64: exp, 1.0 + t, x / d)
 * - gelu (dạng erf, không dùng tanh): K = (float)M_SQRT1_2; a = x * K; e = erff(a);
 *   h = x * 0.5f; g = 1.0f + e; y = h * g.               (f64: K = M_SQRT1_2, erf)
 * - relu: y = x < 0 ? 0 : x. NaN giữ NaN, -0 giữ -0. Không gọi libm;
 *   chỉ có một bản, không có đường AVX2 riêng.
 * - bf16, f16: đổi sang f32 chính xác (mll_bf16_to_f32/mll_f16_to_f32), tính f32 như trên, rồi
 *   làm tròn RNE đúng một lần khi ghi (mll_f32_to_bf16/mll_f32_to_f16).
 * Lý do: kết quả xác định theo bit, chỉ phụ thuộc libm (expf, erff, exp, erf) và thứ tự phép đã
 * cố định ở trên. Tham chiếu bit là phép tính f32 theo đúng công thức này.
 * - NaN lan truyền. silu(-inf) = -inf / inf = NaN theo IEEE; silu(+inf) = +inf; không chặn.
 * - numel(out) = 0: MLL_OK, không đọc, không ghi; data khi đó được là NULL.
 *
 * Dtype: x và out cùng dtype (lệch: MLL_E_DTYPE); nhận f64, f32, bf16, f16. i64, i32, i8, bool:
 *   MLL_E_UNSUPPORTED (sau bước dtype khớp). Không có tham số vô hướng, không có MLL_E_ARG từ value.
 *
 * Shape: out.ndim == x.ndim và out.shape[i] == x.shape[i] (không broadcast); sai: MLL_E_SHAPE.
 *
 * Layout (stride theo phần tử): x nhận mọi stride >= 0, kể cả 0 và tự chồng (chỉ đọc).
 *   out: chiều dài > 1 có stride 0, hoặc tự chồng: MLL_E_LAYOUT. data của out, x căn theo kích
 *   thước phần tử; sai: MLL_E_LAYOUT.
 *   Đường nhanh nội bộ (không đổi kết quả bit nào): khi stride chiều cuối đã gộp == 1 với cả
 *   out và x, vòng dùng chỉ số trực tiếp thay cho phép nhân stride; stride 0 không vào đường này.
 *
 * Alias: khoảng byte của out giao khoảng của x (kể cả trùng, tức tính tại chỗ): MLL_E_ALIAS.
 *
 * Workspace: mll_silu_workspace, mll_gelu_workspace, mll_relu_workspace luôn trả 0, không đọc
 *   trường nào; mll_silu, mll_gelu, mll_relu bỏ qua ws và ws_bytes.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: out rồi x → status lỗi.
 * 2. x.dtype != out.dtype → MLL_E_DTYPE.
 * 3. dtype không thuộc {f64, f32, bf16, f16} → MLL_E_UNSUPPORTED.
 * 4. shape → MLL_E_SHAPE.
 * 5. numel(out) = 0 → MLL_OK, không đọc data.
 * 6. data NULL của descriptor không rỗng (out, x) → MLL_E_ARG.
 * 7. mll_tensor_byte_range tràn → MLL_E_SHAPE.
 * 8. out giao byte với x → MLL_E_ALIAS.
 * 9. layout của out → MLL_E_LAYOUT.
 * 10. căn lề data của out, x → MLL_E_LAYOUT.
 * 11. lập kế hoạch duyệt (bỏ chiều 1, gộp chiều liền kề với cả hai tensor); kiểm phòng thủ →
 *     MLL_E_INVARIANT, luôn trước byte ghi đầu tiên.
 * 12. ghi.
 * Mọi lỗi trả trước bước 12 thì out, x không đổi byte.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không biến toàn cục
 * hay static ghi được; không BLAS. Chỉ gọi libm (expf, erff, exp, erf), link bằng -lm.
 */
#ifndef MLL_G2_ACT_H
#define MLL_G2_ACT_H

#include "mll_common.h"

MLL_API size_t     mll_silu_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API mll_status mll_silu(const mll_tensor *out, const mll_tensor *x, void *ws,
                            size_t ws_bytes);
MLL_API size_t     mll_gelu_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API mll_status mll_gelu(const mll_tensor *out, const mll_tensor *x, void *ws,
                            size_t ws_bytes);
MLL_API size_t     mll_relu_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API mll_status mll_relu(const mll_tensor *out, const mll_tensor *x, void *ws,
                            size_t ws_bytes);


/* Đường nhanh (mll_silu_avx2 / mll_gelu_avx2, fast/avx2/act.c): cùng thứ tự
 * kiểm và mã lỗi; hàng unit-stride gom 8 phần tử quanh phép scalar
 * expf/erff của libm rồi store/narrow vec8 (kết quả trùng bit với phép scalar libm).
 * f64/strided giữ scalar nguyên văn. Workspace vẫn 0. */
MLL_API size_t     mll_silu_avx2_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API mll_status mll_silu_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                 size_t ws_bytes);
MLL_API size_t     mll_gelu_avx2_workspace(const mll_tensor *out, const mll_tensor *x);
MLL_API mll_status mll_gelu_avx2(const mll_tensor *out, const mll_tensor *x, void *ws,
                                 size_t ws_bytes);

#endif /* MLL_G2_ACT_H */

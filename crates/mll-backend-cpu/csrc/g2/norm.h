/*
 * norm.h: mll_rmsnorm, mll_layernorm (chuẩn hóa theo chiều cuối).
 * Khung kiểm (layout, alias, kế hoạch duyệt) lấy từ g2/act.h và g2/masked_fill.h; ở đây chỉ ghi
 * phần khác.
 *
 * Chuẩn hóa theo chiều CUỐI: D = x.shape[x.ndim - 1]; mỗi "hàng" là D phần tử liên tiếp theo chiều
 * cuối (stride bất kỳ >= 0). Không có tham số dim hay normalized_shape. weight (và bias với
 * layernorm) bắt buộc, shape [D].
 *
 * Công thức. Kiểu tính: f64 cho f64; f32 cho f32, bf16, f16. eps_f = (float)eps cho f32,
 * bf16, f16; f64 dùng eps nguyên. Mỗi phép là một câu lệnh riêng, làm tròn đúng một lần
 * (không FMA: -ffp-contract=off). Không Kahan.
 * - acc8(term) (họ f32): a[0..7] = +0.0 (double); với khối 8 đầy j..j+7: a[l] = a[l] +
 *   term(j + l); q = ((a[0] + a[4]) + (a[2] + a[6])) + ((a[1] + a[5]) + (a[3] + a[7])); đuôi
 *   cộng tăng dần q = q + term(j). Thứ tự chỉ phụ thuộc D, không phụ thuộc địa chỉ hay stride;
 *   D < 8 chỉ có đuôi, q bắt đầu từ +0.0.
 * - rmsnorm (họ f32): e = (double)x_j; term = e * e (đúng tuyệt đối); s = acc8(term).
 *   m = (float)(s / (double)D); a = m + eps_f; t = sqrtf(a); r = 1.0f / t;
 *   với j: u = x_j * r; y_j = u * w_j.
 * - layernorm (họ f32): s kiểu double, s = 0; với j tuần tự: s = s + (double)x_j.
 *   md = s / (double)D; mu = (float)md; mu_lo = (float)(md - (double)mu). Với j:
 *   d = (x_j - mu) - mu_lo (f32, hai phép trừ); e = (double)d; term = e * e (đúng
 *   tuyệt đối); q = acc8(term). var = (float)(q / (double)D); a = var + eps_f;
 *   t = sqrtf(a); r = 1.0f / t; với j: d như trên; u = d * r; v = u * w_j; y_j = v + b_j.
 * - Tổng bình phương bằng acc8 kiểu double (tích lũy chính xác hơn có lý do):
 *   tổng f32 tuần tự lệch tương đối 4,5e-4 ở D = 2^20 và 2,8e-2 ở D = 2^24 (đo randn x 2 so
 *   tham chiếu long double); acc8 double còn khoảng 1e-8, và lượt thống kê ref nhanh hơn.
 * - f64: cùng công thức với double, cộng dồn tuần tự j = 0..D-1 (không acc8), sqrt() thay sqrtf();
 *   s, q tuần tự, m = s / D, var = q / D; riêng mu của
 *   layernorm hai lượt: mu1 = s / D; cs = 0; với j: e = x_j - mu1; cs = cs + e; g = cs / D;
 *   mu = mu1 + g.
 * - mu của layernorm (tích lũy chính xác hơn có lý do): hàng hằng x_j = c cho mu = c đúng
 *   tuyệt đối (f32, bf16, f16: D <= 2^29; f64: D <= 2^25), nên mu_lo = 0, d_j = 0, var = 0.
 *   Chứng minh ở norm.c. D lớn hơn giới hạn: layernorm trả MLL_E_UNSUPPORTED (bước 5a).
 * - bf16, f16: x, w, b đổi sang f32 chính xác (mll_bf16_to_f32/mll_f16_to_f32), tính f32 như trên,
 *   làm tròn RNE đúng một lần khi ghi (mll_f32_to_bf16/mll_f32_to_f16).
 * - Đường chuyên biệt (cùng công thức, thứ tự cộng và số lượt đọc; chỉ gỡ switch dtype và nhân
 *   stride trong vòng): khi stride cuối của out, x, weight đều bằng 1 (thêm bias với layernorm),
 *   vòng trong đi bằng con trỏ tăng dần. f32 thuần khi dtype là f32; bf16/f16 dùng hàm chuyển đổi
 *   riêng theo dtype. Không cache x dạng f32 (workspace luôn 0).
 * Lý do: sqrtf/sqrt và phép chia IEEE 754 đều làm tròn đúng (correctly rounded), nên kết quả xác
 * định theo bit và không phụ thuộc libm hay phần cứng. Không dùng rsqrt xấp xỉ (rsqrtss, ước lượng
 * Newton) vì sai số không cố định giữa các máy.
 * - NaN lan truyền (một NaN trong hàng làm cả hàng NaN). eps = 0: rmsnorm với hàng toàn 0 cho
 *   0 * (1/0) = 0 * inf = NaN; layernorm với hàng hằng bất kỳ (d_j = 0) cũng NaN; đúng IEEE.
 * - numel(out) = 0: MLL_OK, không đọc, không ghi; data khi đó được là NULL.
 *
 * Dtype: out, x, weight, bias cùng dtype với x (lệch: MLL_E_DTYPE); nhận f64, f32, bf16, f16.
 *   i64, i32, i8, bool: MLL_E_UNSUPPORTED (sau bước dtype khớp).
 *
 * Tham số eps (MLL_E_ARG): NaN, âm, +inf; với f32, bf16, f16 thêm eps > FLT_MAX (để (float)eps
 *   không thành inf). eps = 0 hợp lệ.
 *
 * Shape (MLL_E_SHAPE): x.ndim >= 1; out.ndim == x.ndim và out.shape == x.shape (không broadcast);
 *   weight.ndim == 1 và weight.shape[0] == D; bias như weight.
 *
 * Layout (stride theo phần tử): x, weight, bias nhận mọi stride >= 0 (chỉ đọc), kể cả chiều
 *   cuối của x có stride != 1. out: chiều dài > 1 có stride 0, hoặc tự chồng: MLL_E_LAYOUT. data
 *   của out, x, weight, bias căn theo kích thước phần tử; sai: MLL_E_LAYOUT.
 *
 * Alias: khoảng byte của out giao khoảng của x, weight hoặc bias (kể cả trùng): MLL_E_ALIAS.
 *   x, weight, bias được giao nhau (đều chỉ đọc).
 *
 * Workspace: mll_rmsnorm_workspace, mll_layernorm_workspace luôn trả 0, không đọc trường
 *   nào; mll_rmsnorm, mll_layernorm bỏ qua ws và ws_bytes.
 *
 * Thứ tự kiểm (trả mã đầu tiên gặp):
 * 1. mll_tensor_check: out, x, weight (và bias) theo thứ tự tham số → status lỗi.
 * 2. dtype của out, weight, bias khác x → MLL_E_DTYPE.
 * 3. dtype không thuộc {f64, f32, bf16, f16} → MLL_E_UNSUPPORTED.
 * 4. eps không hợp lệ → MLL_E_ARG.
 * 5. shape: x.ndim >= 1, out == x, weight [D], bias [D] → MLL_E_SHAPE.
 * 5a. chỉ layernorm: D vượt giới hạn mu (f32, bf16, f16: D > 2^29; f64: D > 2^25)
 *     → MLL_E_UNSUPPORTED, kể cả khi numel(out) = 0. rmsnorm không có giới hạn này.
 *     Giới hạn lấy từ chứng minh trong norm.c; đã đo gần ngưỡng ở các
 *     điểm biên đo được và khớp chứng minh. Hằng: MLL_LN_MAX_D_F64,
 *     MLL_LN_MAX_D_F32 bên dưới.
 * 6. numel(out) = 0 → MLL_OK, không đọc data.
 * 7. data NULL của descriptor không rỗng (out, x, weight, bias) → MLL_E_ARG.
 * 8. mll_tensor_byte_range tràn → MLL_E_SHAPE.
 * 9. out giao byte với x, weight hoặc bias → MLL_E_ALIAS.
 * 10. layout của out → MLL_E_LAYOUT.
 * 11. căn lề data của out, x, weight, bias → MLL_E_LAYOUT.
 * 12. lập kế hoạch duyệt theo HÀNG (chiều cuối là vòng trong; các chiều ngoài bỏ chiều 1 và gộp
 *     chiều liền kề với cả out và x); kiểm phòng thủ → MLL_E_INVARIANT, luôn trước byte ghi đầu.
 * 13. ghi.
 * Mọi lỗi trả trước bước 13 thì out, x, weight, bias không đổi byte.
 *
 * Luồng, cấp phát: một luồng; không cấp phát động, không VLA, không biến toàn cục
 * hay static ghi được; không BLAS. Chỉ gọi libm (sqrtf, sqrt), link bằng -lm.
 */
#ifndef MLL_G2_NORM_H
#define MLL_G2_NORM_H

#include <stdint.h>

#include "mll_common.h"

/*
 * Bước 5a: D lớn nhất của layernorm mà mu còn được bảo đảm (chứng minh ở norm.c). _F64 cho f64;
 * _F32 cho f32, bf16, f16. Nguồn phía Rust là mll_core::plan::LAYERNORM_MAX_D_F64 /
 * LAYERNORM_MAX_D_F32; hai bên phải khớp. Dùng chung ở g2/norm.c, fast/avx2/norm.c và
 * g6/layernorm_bwd.c.
 */
#define MLL_LN_MAX_D_F64 (INT64_C(1) << 25)
#define MLL_LN_MAX_D_F32 (INT64_C(1) << 29)

MLL_API size_t     mll_rmsnorm_workspace(const mll_tensor *out, const mll_tensor *x,
                                         const mll_tensor *weight, double eps);
MLL_API mll_status mll_rmsnorm(const mll_tensor *out, const mll_tensor *x,
                               const mll_tensor *weight, double eps, void *ws, size_t ws_bytes);
MLL_API size_t     mll_layernorm_workspace(const mll_tensor *out, const mll_tensor *x,
                                           const mll_tensor *weight, const mll_tensor *bias,
                                           double eps);
MLL_API mll_status mll_layernorm(const mll_tensor *out, const mll_tensor *x,
                                 const mll_tensor *weight, const mll_tensor *bias, double eps,
                                 void *ws, size_t ws_bytes);


/* Đường nhanh (mll_rmsnorm_avx2 / mll_layernorm_avx2, fast/avx2/norm.c): cùng
 * thứ tự kiểm và mã lỗi; kết quả trùng bit lane ref ở mọi D, mọi stride.
 * mu của layernorm giữ tổng double tuần tự của ref. Tổng bình phương họ f32:
 * khối 8 đầy dùng hai __m256d (làn 0..3, 4..7), cvtps_pd,
 * mul_pd, add_pd tách riêng (không FMA), gộp đúng thứ tự acc8, đuôi scalar
 * tăng dần. Vòng áp chuẩn hóa cuối bằng vec8 mul/add tách riêng +
 * widen/narrow half. f64 và strided giữ scalar (strided dùng acc8 như ref).
 * Workspace vẫn 0. */
MLL_API size_t     mll_rmsnorm_avx2_workspace(const mll_tensor *out, const mll_tensor *x,
                                             const mll_tensor *weight, double eps);
MLL_API mll_status mll_rmsnorm_avx2(const mll_tensor *out, const mll_tensor *x,
                                    const mll_tensor *weight, double eps, void *ws,
                                    size_t ws_bytes);
MLL_API size_t     mll_layernorm_avx2_workspace(const mll_tensor *out, const mll_tensor *x,
                                               const mll_tensor *weight, const mll_tensor *bias,
                                               double eps);
MLL_API mll_status mll_layernorm_avx2(const mll_tensor *out, const mll_tensor *x,
                                     const mll_tensor *weight, const mll_tensor *bias,
                                     double eps, void *ws, size_t ws_bytes);

#endif /* MLL_G2_NORM_H */

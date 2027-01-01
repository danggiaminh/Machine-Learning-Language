/*
 * common/fp_mode.h: chế độ số thực của tiến trình `mll`.
 *
 * mll_fp_set_ftz_daz bật FTZ (kết quả dưới chuẩn thành 0) và DAZ (toán hạng dưới chuẩn đọc là 0)
 * trong MXCSR của luồng gọi; dấu của số 0 giữ theo số bị thay. Luồng tạo SAU lời gọi thừa hưởng
 * MXCSR, nên driver gọi hàm này trên luồng chính trước khi tạo luồng nào. Không đổi chế độ làm
 * tròn hay mặt nạ ngoại lệ.
 *
 * Kernel không tự gọi và không đổi MXCSR: chương trình gọi kernel trực tiếp (test) vẫn giữ số dưới
 * chuẩn như hợp đồng của từng kernel. Hàm viết bằng C vì Rust không cho đổi MXCSR.
 */
#ifndef MLL_COMMON_FP_MODE_H
#define MLL_COMMON_FP_MODE_H

void mll_fp_set_ftz_daz(void);

/* 1 khi luồng gọi đang bật DAZ, ngược lại (và ngoài x86_64) 0. Làn gpu hỏi để chọn shader. */
int mll_fp_daz_enabled(void);

#endif /* MLL_COMMON_FP_MODE_H */

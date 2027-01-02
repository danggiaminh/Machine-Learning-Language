/*
 * vk_matmul.h: matmul f32 2 chiều qua Vulkan compute (làn gpu).
 *
 * Trạng thái Vulkan nằm trong bộ nhớ do bên gọi sở hữu (mll_vk_ctx_size byte, căn 8, đã về 0),
 * vì kernel không có biến toàn cục ghi được và không tự cấp phát. Một ctx dùng từ nhiều luồng phải
 * được bên gọi khóa: mỗi lúc một lời gọi.
 *
 * mll_vk_ctx_init: tạo instance, chọn GPU thật (rời, tích hợp, ảo; không nhận thiết bị loại CPU
 * như llvmpipe), tạo device, queue, pipeline. Hỏng: MLL_E_INTERNAL, err ghi giai đoạn và
 * VkResult, ctx không dùng được và mọi thứ đã tạo được hủy. Thiết bị có
 * VK_KHR_shader_float_controls và shaderDenormPreserveFloat32 thì shader giữ số dưới chuẩn như
 * CPU; không thì driver có thể đưa chúng về 0.
 *
 * mll_vk_matmul: out = a @ b. Kiểm tham số đúng như mll_matmul (mll_matmul_check_2d_f32_internal),
 * trả đúng mã lỗi của nó, không ghi out trên đường lỗi. MLL_E_UNSUPPORTED (err->stage = 0): ca
 * GPU không nhận (không phải f32 2 chiều, chiều 0, hay vượt giới hạn thiết bị); bên gọi chạy CPU.
 * Giới hạn gồm maxStorageBufferRange cho từng ma trận, và maxBufferSize, maxMemoryAllocationSize,
 * cỡ heap cho buffer chung của cả ba; vượt thì chưa byte nào được chép sang buffer.
 * Đầu vào được chép sang buffer host-visible (trên GPU tích hợp đó cũng là bộ nhớ thiết bị), shader
 * chạy, kết quả chép về out; GPU không đọc, ghi arena. Một lần submit không quá max_work phép
 * nhân-cộng (chia theo K rồi theo hàng, ít nhất 12 hàng x 32 phần tử K), để driver không coi là
 * treo.
 * Lỗi Vulkan: MLL_E_INTERNAL, err ghi giai đoạn; out giữ nguyên. Sau lỗi submit/wait ctx bị đánh
 * dấu hỏng, lời gọi sau trả MLL_VK_STAGE_BROKEN.
 */
#ifndef MLL_VK_MATMUL_H
#define MLL_VK_MATMUL_H

#include "mll_common.h"

/* Giai đoạn lỗi trong mll_vk_error.stage (chép ở src/gpu.rs). */
enum {
    MLL_VK_STAGE_NONE = 0,
    MLL_VK_STAGE_INSTANCE = 1,
    MLL_VK_STAGE_ENUMERATE = 2,
    MLL_VK_STAGE_NO_GPU = 3,
    MLL_VK_STAGE_DEVICE = 4,
    MLL_VK_STAGE_PIPELINE = 5,
    MLL_VK_STAGE_MEMORY = 6,
    MLL_VK_STAGE_SUBMIT = 7,
    MLL_VK_STAGE_WAIT = 8,
    MLL_VK_STAGE_BROKEN = 9
};

typedef struct mll_vk_error {
    int32_t stage;
    int32_t vk_result;
    uint64_t bytes; /* MLL_VK_STAGE_MEMORY: số byte xin */
} mll_vk_error;

/* mll_vk_info.denorm_preserve_f32: thiết bị khai gì về shaderDenormPreserveFloat32. */
enum {
    MLL_VK_DENORM_UNKNOWN = 0, /* không hỏi được */
    MLL_VK_DENORM_PRESERVE = 1,
    MLL_VK_DENORM_NOT_DECLARED = 2
};

typedef struct mll_vk_info {
    uint32_t api_version;
    uint32_t driver_version;
    uint32_t vendor_id;
    uint32_t device_id;
    char device_name[256];
    /* Trần byte của buffer chung: min(maxBufferSize, maxMemoryAllocationSize); UINT64_MAX khi driver
     * không cho biết. */
    uint64_t max_buffer_bytes;
    /* MLL_VK_DENORM_*: chỉ là lời khai của thiết bị, không tính DAZ của CPU. Chỉ để test đọc. */
    int32_t denorm_preserve_f32;
} mll_vk_info;

MLL_API size_t mll_vk_ctx_size(void);
MLL_API mll_status mll_vk_ctx_init(void *ctx, size_t ctx_bytes, mll_vk_info *info,
                                   mll_vk_error *err);
MLL_API mll_status mll_vk_matmul(void *ctx, const mll_tensor *out, const mll_tensor *a,
                                 const mll_tensor *b, uint64_t max_work, mll_vk_error *err);

#endif /* MLL_VK_MATMUL_H */

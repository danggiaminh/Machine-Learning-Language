//! Khai báo FFI thô cho ABI C của backend CPU.
//! Không có wrapper an toàn; mọi lời gọi `raw::*` cần `unsafe`.

use core::ffi::c_void;

/// Số chiều tối đa của một tensor.
pub const MLL_MAX_DIMS: usize = 8;
/// Căn lề workspace, tính bằng byte.
pub const MLL_WS_ALIGN: usize = 64;

/// Mã trạng thái trả về từ kernel C.
pub type MllStatus = i32;

pub const MLL_OK: MllStatus = 0;
pub const MLL_E_DTYPE: MllStatus = 1;
pub const MLL_E_SHAPE: MllStatus = 2;
pub const MLL_E_LAYOUT: MllStatus = 3;
pub const MLL_E_ALIAS: MllStatus = 4;
pub const MLL_E_WORKSPACE: MllStatus = 5;
pub const MLL_E_INDEX: MllStatus = 6;
pub const MLL_E_PAGE: MllStatus = 7;
pub const MLL_E_ARG: MllStatus = 8;
pub const MLL_E_UNSUPPORTED: MllStatus = 9;
pub const MLL_E_INTERNAL: MllStatus = 10;
// Alias vật lý (X-0230).
pub const MLL_E_ALIAS_PHYS: MllStatus = 11;
// Bất biến nội bộ kernel tự kiểm thất bại (nhãn X).
pub const MLL_E_INVARIANT: MllStatus = 12;
/// Số mã trạng thái, không phải `MllStatus` hợp lệ; khớp enumerator canh `MLL_STATUS_COUNT` của
/// `mll_common.h`. Liên kết thật với C là ca `k2_status_count`.
pub const MLL_STATUS_COUNT: i32 = 13;

const _: () = assert!(MLL_E_INVARIANT + 1 == MLL_STATUS_COUNT);

/// Mô tả tensor, khớp bố cục `mll_tensor` trong C.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MllTensor {
    pub data: *mut c_void,
    pub dtype: i32,
    pub ndim: i32,
    pub shape: [i64; MLL_MAX_DIMS],
    pub stride: [i64; MLL_MAX_DIMS],
}

const _: () = assert!(core::mem::size_of::<MllTensor>() == 144);
const _: () = assert!(core::mem::offset_of!(MllTensor, data) == 0);
const _: () = assert!(core::mem::offset_of!(MllTensor, dtype) == 8);
const _: () = assert!(core::mem::offset_of!(MllTensor, ndim) == 12);
const _: () = assert!(core::mem::offset_of!(MllTensor, shape) == 16);
const _: () = assert!(core::mem::offset_of!(MllTensor, stride) == 80);

/// Khai báo thô các hàm trong `csrc/common/mll_abi.c`.
pub mod raw {
    // SAFETY: chữ ký chép theo `csrc/common/mll_abi.c`.
    unsafe extern "C" {
        pub fn mll_abi_version() -> i32;
        pub fn mll_abi_tensor_layout(out: *mut i64);
        pub fn mll_abi_dtype_size(dtype: i32) -> i64;
        pub fn mll_abi_f32_to_f16(x: f32) -> u16;
        pub fn mll_abi_f16_to_f32(h: u16) -> f32;
        pub fn mll_abi_f32_to_bf16(x: f32) -> u16;
        pub fn mll_abi_bf16_to_f32(b: u16) -> f32;
    }
}

/// Lỗi Vulkan của `csrc/gpu/vk_matmul.h`: giai đoạn (`MLL_VK_STAGE_*`), `VkResult`, byte xin.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct MllVkError {
    pub stage: i32,
    pub vk_result: i32,
    pub bytes: u64,
}

/// Thiết bị Vulkan đã chọn (`mll_vk_info` của `csrc/gpu/vk_matmul.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct MllVkInfo {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    /// Chuỗi C kết thúc bằng 0.
    pub device_name: [u8; 256],
    /// Trần byte của buffer chung; `u64::MAX` khi driver không cho biết.
    pub max_buffer_bytes: u64,
    /// `MLL_VK_DENORM_*`: lời khai `shaderDenormPreserveFloat32`.
    pub denorm_preserve_f32: i32,
}

//! Làn `gpu` (`MLL_KERNEL_PATH=gpu`): matmul f32 2 chiều qua Vulkan compute
//! (`csrc/gpu/vk_matmul.c`).
//!
//! [`init`] tạo một ctx Vulkan cho cả tiến trình, trong bộ nhớ Rust sở hữu; mọi lời gọi qua ctx
//! đi qua khóa của nó (cùng kiểu với `OPENBLAS_GATE` của `kernel_call`). Chưa init thì dispatcher
//! chạy matmul trên CPU như cũ. Gọi [`init`] SAU `blas_init::init`: driver Vulkan sinh luồng, còn
//! init OpenBLAS đòi tiến trình một luồng.
//!
//! Build không tìm thấy `libvulkan.so.1` (cfg `mll_vulkan` tắt): [`init`] trả
//! [`GpuError::NotBuilt`].

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use mll_core::codes::{Code, consts};

use crate::ffi::MllTensor;

/// Tổng việc m·n·k tối thiểu để một matmul đi lên GPU; dưới ngưỡng chạy CPU. Đặt theo số đo trên
/// Intel HD Graphics 520 (Mesa 26.1.1) so với OpenBLAS một luồng.
pub const GPU_MIN_WORK: i64 = 1 << 26;

/// M, K, N nhỏ hơn mức này thì chạy CPU dù đủ việc: trên cùng máy đo, matmul mỏng (vector, vài hàng)
/// chậm hơn CPU nhiều lần (32x65536x32: hơn 10 lần).
pub const GPU_MIN_DIM: i64 = 128;

/// Trần số phép nhân-cộng của một lần submit (hơn 10 ms trên HD 520), để phép nhân
/// lớn không bị driver coi là treo.
pub const DEFAULT_MAX_WORK: u64 = 1 << 30;

/// Thiết bị đã chọn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuDevice {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub api_version: u32,
    pub driver_version: u32,
    /// Trần byte của buffer chứa cả ba ma trận: min của `maxBufferSize` và
    /// `maxMemoryAllocationSize`, `u64::MAX` khi driver không cho biết. Matmul cần hơn mức này
    /// chạy trên CPU.
    pub max_buffer_bytes: u64,
    /// Thiết bị có khai `shaderDenormPreserveFloat32` không; `None` khi không hỏi được. Chỉ để
    /// đọc, không đổi cách tính.
    pub denorm_preserve_f32: Option<bool>,
}

impl GpuDevice {
    /// `driverVersion` giải theo cách đóng gói phiên bản của Vulkan (Mesa dùng đúng cách này;
    /// một số hãng đóng gói khác).
    pub fn driver(&self) -> String {
        let v = self.driver_version;
        format!("{}.{}.{}", v >> 22, (v >> 12) & 0x3ff, v & 0xfff)
    }
}

/// Giai đoạn lỗi `MLL_VK_STAGE_*` của `vk_matmul.h`.
const STAGE_INSTANCE: i32 = 1;
const STAGE_NO_GPU: i32 = 3;
const STAGE_MEMORY: i32 = 6;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GpuError {
    /// Build không có lane gpu.
    NotBuilt,
    /// Một lời gọi Vulkan hỏng.
    Vulkan {
        stage: i32,
        vk_result: i32,
        bytes: u64,
    },
}

impl GpuError {
    /// Máy không có gì để chạy (build không có Vulkan, không driver, không GPU), khác với lane gpu
    /// hỏng trên máy có GPU.
    pub fn is_absent(&self) -> bool {
        matches!(
            self,
            GpuError::NotBuilt
                | GpuError::Vulkan {
                    stage: STAGE_NO_GPU,
                    ..
                }
                | GpuError::Vulkan {
                    stage: STAGE_INSTANCE,
                    // VK_ERROR_INCOMPATIBLE_DRIVER: loader không thấy driver nào.
                    vk_result: -9,
                    ..
                }
        )
    }

    /// R-0111 khi thiếu bộ nhớ thiết bị, còn lại N-0044.
    pub fn code(&self) -> Code {
        match self {
            // VK_ERROR_OUT_OF_HOST_MEMORY = -1, VK_ERROR_OUT_OF_DEVICE_MEMORY = -2.
            GpuError::Vulkan {
                stage: STAGE_MEMORY,
                vk_result: -2 | -1,
                ..
            } => consts::R_0111,
            _ => consts::N_0044,
        }
    }
}

impl std::fmt::Display for GpuError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        const HINT: &str = "run on the CPU with MLL_KERNEL_PATH=ref or fast";
        match *self {
            GpuError::NotBuilt => write!(
                f,
                "this mll was built without Vulkan (libvulkan.so.1 not found at build time; set \
                 MLL_VULKAN_DIR and rebuild); {HINT}"
            ),
            GpuError::Vulkan {
                stage: STAGE_NO_GPU,
                ..
            } => write!(
                f,
                "no Vulkan compute GPU found (software devices such as llvmpipe are not used; \
                 check `vulkaninfo --summary`); {HINT}"
            ),
            GpuError::Vulkan {
                stage,
                vk_result,
                bytes,
            } => {
                let what = match stage {
                    1 => "vkCreateInstance failed (no Vulkan driver installed or visible)",
                    2 => "listing Vulkan devices failed",
                    4 => "creating the Vulkan device failed",
                    5 => "building the compute pipeline failed",
                    STAGE_MEMORY => "allocating GPU memory failed",
                    7 => "submitting to the GPU failed",
                    8 => "waiting for the GPU failed (device lost or timed out)",
                    9 => "the GPU context is unusable after an earlier failure",
                    _ => "Vulkan failed",
                };
                write!(f, "{what} (VkResult {vk_result}")?;
                if stage == STAGE_MEMORY {
                    write!(f, ", {bytes} bytes")?;
                }
                write!(f, "); {HINT}")
            }
        }
    }
}

impl std::error::Error for GpuError {}

#[cfg(mll_vulkan)]
mod vulkan {
    use std::sync::{Mutex, PoisonError};

    use super::{GpuDevice, GpuError};
    use crate::ffi::{MLL_OK, MllTensor, MllVkError, MllVkInfo};
    use crate::kernels;

    /// Ctx C (bộ nhớ `u64` để căn 8) cùng khóa của nó.
    pub(super) struct Gpu {
        pub device: GpuDevice,
        ctx: Mutex<Box<[u64]>>,
    }

    pub(super) fn create() -> Result<Gpu, GpuError> {
        // SAFETY: hàm thuần, không đọc bộ nhớ.
        let bytes = unsafe { kernels::mll_vk_ctx_size() };
        let mut ctx = vec![0u64; bytes.div_ceil(8)].into_boxed_slice();
        let mut info = MllVkInfo {
            api_version: 0,
            driver_version: 0,
            vendor_id: 0,
            device_id: 0,
            device_name: [0; 256],
            max_buffer_bytes: 0,
            denorm_preserve_f32: 0,
        };
        let mut err = MllVkError::default();
        // SAFETY: ctx có ít nhất `bytes` byte, căn 8; info, err là biến cục bộ ghi được.
        let status = unsafe {
            kernels::mll_vk_ctx_init(ctx.as_mut_ptr().cast(), ctx.len() * 8, &mut info, &mut err)
        };
        if status != MLL_OK {
            return Err(GpuError::Vulkan {
                stage: err.stage,
                vk_result: err.vk_result,
                bytes: err.bytes,
            });
        }
        let end = info.device_name.iter().position(|&c| c == 0);
        let name = &info.device_name[..end.unwrap_or(info.device_name.len())];
        Ok(Gpu {
            device: GpuDevice {
                name: String::from_utf8_lossy(name).into_owned(),
                vendor_id: info.vendor_id,
                device_id: info.device_id,
                api_version: info.api_version,
                driver_version: info.driver_version,
                max_buffer_bytes: info.max_buffer_bytes,
                // MLL_VK_DENORM_* của vk_matmul.h.
                denorm_preserve_f32: match info.denorm_preserve_f32 {
                    1 => Some(true),
                    2 => Some(false),
                    _ => None,
                },
            },
            ctx: Mutex::new(ctx),
        })
    }

    impl Gpu {
        /// # Safety
        /// Như [`super::matmul`].
        pub(super) unsafe fn matmul(
            &self,
            out: &MllTensor,
            a: &MllTensor,
            b: &MllTensor,
            max_work: u64,
        ) -> (i32, Option<GpuError>) {
            // Poison bỏ qua: ctx chỉ đổi bên trong C, không có bất biến phía Rust.
            let mut ctx = self.ctx.lock().unwrap_or_else(PoisonError::into_inner);
            let mut err = MllVkError::default();
            // SAFETY: ctx đã init thành công và đang giữ khóa; descriptor theo tiền điều kiện
            // của hàm này.
            let status = unsafe {
                kernels::mll_vk_matmul(ctx.as_mut_ptr().cast(), out, a, b, max_work, &mut err)
            };
            let failure = (err.stage != 0).then_some(GpuError::Vulkan {
                stage: err.stage,
                vk_result: err.vk_result,
                bytes: err.bytes,
            });
            (status, failure)
        }
    }
}

#[cfg(not(mll_vulkan))]
mod vulkan {
    use super::{GpuDevice, GpuError};
    use crate::ffi::MllTensor;

    /// Không bao giờ được dựng.
    pub(super) struct Gpu {
        pub device: GpuDevice,
    }

    pub(super) fn create() -> Result<Gpu, GpuError> {
        Err(GpuError::NotBuilt)
    }

    impl Gpu {
        /// # Safety
        /// Như bản có Vulkan; bản này không bao giờ được gọi.
        pub(super) unsafe fn matmul(
            &self,
            _out: &MllTensor,
            _a: &MllTensor,
            _b: &MllTensor,
            _max_work: u64,
        ) -> (i32, Option<GpuError>) {
            unreachable!("no GPU context without Vulkan")
        }
    }
}

static GPU: OnceLock<Result<vulkan::Gpu, GpuError>> = OnceLock::new();
static MATMUL_CALLS: AtomicU64 = AtomicU64::new(0);

/// Khởi tạo lane gpu (một lần cho tiến trình; lần sau trả lại kết quả lần đầu).
pub fn init() -> Result<&'static GpuDevice, GpuError> {
    match GPU.get_or_init(vulkan::create) {
        Ok(gpu) => Ok(&gpu.device),
        Err(e) => Err(e.clone()),
    }
}

/// Thiết bị đang dùng; `None` khi chưa [`init`] hoặc init hỏng.
pub fn device() -> Option<&'static GpuDevice> {
    GPU.get()
        .and_then(|r| r.as_ref().ok())
        .map(|gpu| &gpu.device)
}

/// Số matmul GPU đã chạy xong trong tiến trình.
pub fn matmul_calls() -> u64 {
    MATMUL_CALLS.load(Ordering::Relaxed)
}

/// Matmul M×K @ K×N có đủ việc để đi lên GPU không.
pub fn offloads(m: i64, n: i64, k: i64) -> bool {
    m.min(n).min(k) >= GPU_MIN_DIM && m.saturating_mul(n).saturating_mul(k) >= GPU_MIN_WORK
}

/// Byte bộ nhớ thiết bị một matmul f32 M×K @ K×N chiếm (làm tròn như `vk_matmul.c`): phần tính
/// vào ngân sách mở session.
pub fn matmul_device_bytes(m: u64, k: u64, n: u64) -> u64 {
    let segment =
        |r: u64, c: u64| r.saturating_mul(c).saturating_mul(4).saturating_add(255) / 256 * 256;
    // A đệm hàng lên bội 12 và K lên bội 4; B đệm N lên bội 32 (tấm của `vk_matmul.c`).
    let pad = |v: u64, to: u64| v.saturating_add(to - 1) / to * to;
    let need = segment(pad(m, 12), pad(k, 4))
        .saturating_add(segment(k, pad(n, 32)))
        .saturating_add(segment(m, n));
    need.saturating_add((1 << 20) - 1) / (1 << 20) * (1 << 20)
}

/// Chạy `out = a @ b` trên GPU. `None`: lane gpu chưa bật. Ngược lại trả mã kernel và lỗi
/// Vulkan (nếu có); `MLL_E_UNSUPPORTED` không kèm lỗi là ca GPU không nhận, chưa ghi gì.
///
/// # Safety
/// Như `dispatch::dispatch_matmul_checked`: descriptor và khoảng byte của chúng hợp lệ suốt lời
/// gọi, không tác nhân khác ghi vào chúng.
pub(crate) unsafe fn matmul(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    max_work: u64,
) -> Option<(i32, Option<GpuError>)> {
    let gpu = GPU.get()?.as_ref().ok()?;
    // SAFETY: tiền điều kiện của hàm này.
    let result = unsafe { gpu.matmul(out, a, b, max_work) };
    if result.0 == crate::ffi::MLL_OK {
        MATMUL_CALLS.fetch_add(1, Ordering::Relaxed);
    }
    Some(result)
}

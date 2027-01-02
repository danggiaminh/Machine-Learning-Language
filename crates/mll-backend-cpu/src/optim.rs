//! Lời gọi an toàn cho bước cập nhật tham số: AdamW và unscale grad của mixed precision.
//!
//! Toán hạng là [`TensorView`], nên mỗi buffer đã được kiểm khoảng byte và căn lề trên arena của
//! riêng nó (param ở arena step, grad và hai moment ở vùng khác); workspace và làn nằm trong
//! [`CallEnv`]. Dtype, shape giữa các tensor và chồng lấn do kernel C kiểm trước lần ghi đầu tiên,
//! nên hai view chồng nhau là lỗi `MLL_E_ALIAS` của kernel, không phải lỗi lúc dựng view.
#![forbid(unsafe_code)]

use mll_core::dtype::DType;

use crate::codegen::{self, CodegenMode};
use crate::dispatch::DispatchError;
use crate::region::{ArenaMut, CallEnv, TensorView};

/// Bốn tensor của một tham số: cùng dtype và shape, đôi một rời nhau. `param`, `exp_avg` và
/// `exp_avg_sq` bị ghi; `grad` chỉ đọc.
#[derive(Debug, Clone, Copy)]
pub struct AdamwTensors<'v> {
    pub param: TensorView<'v>,
    pub grad: TensorView<'v>,
    pub exp_avg: TensorView<'v>,
    pub exp_avg_sq: TensorView<'v>,
}

/// Số bước và hệ số của một bước AdamW; miền giá trị ở `csrc/ref/adamw.h`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdamwParams {
    /// Số bước đã cập nhật trước bước này.
    pub step: i64,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub weight_decay: f64,
    pub eps: f64,
}

/// Một bước AdamW tại chỗ. Thử mã sinh ra của chế độ `codegen` trước (chỉ làn fast); không áp
/// dụng được thì gọi kernel C, nên mọi lỗi là lỗi của kernel C. Hai đường trùng bit (trừ bit của
/// NaN).
///
/// Khi trả `Err`, chưa byte nào bị ghi.
pub fn adamw_step(
    env: &mut CallEnv<'_>,
    codegen: CodegenMode,
    tensors: &AdamwTensors<'_>,
    params: &AdamwParams,
) -> Result<(), DispatchError> {
    if codegen::adamw::try_step(codegen, env.path(), tensors, params, env.forbidden()) {
        return Ok(());
    }
    env.adamw_step(tensors, params)
}

/// Ô f32 của cờ `found_inf`, căn đủ cho một view f32.
#[repr(align(4))]
struct Flag([u8; 4]);

/// Nhân `grad` với `inv_scale` tại chỗ. Trả `true` khi `grad` có inf hay NaN trước khi nhân; mọi
/// phần tử vẫn được nhân.
pub fn unscale_check(
    env: &mut CallEnv<'_>,
    grad: &TensorView<'_>,
    inv_scale: f64,
) -> Result<bool, DispatchError> {
    let mut flag = Flag(0.0f32.to_ne_bytes());
    {
        let cell = ArenaMut::new(&mut flag.0);
        let found_inf = cell.view("found_inf", 0, 4, DType::F32.code(), &[], &[])?;
        env.amp_unscale_check(grad, &found_inf, inv_scale)?;
    }
    Ok(f32::from_ne_bytes(flag.0) != 0.0)
}

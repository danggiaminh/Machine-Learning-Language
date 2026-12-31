//! Một bước AdamW f32 trong một lượt mã sinh ra, cùng công thức, thứ tự phép
//! và hệ số như `csrc/ref/adamw.c` (không FMA) nên trùng bit với kernel C.
//!
//! Grad không được ghi 0: backward ghi đè grad ở đóng góp đầu của mỗi bước nên
//! không bước nào cần grad đã xoá, và báo cáo sau bước cuối còn in grad.

use std::sync::OnceLock;
use std::sync::atomic::Ordering;

use mll_core::dtype::DType;
use mll_core::plan::KernelPath;

use super::{ADAMW_STEPS, CodegenMode, MIN_NUMEL, Node, Program, compile};
use crate::dispatch::{binary_flat_contiguous, descriptor_outside_arena};
use crate::ffi::{MLL_MAX_DIMS, MllTensor};
use crate::paged_pool::tensor_byte_range;

/// Chạy một bước AdamW của một param bằng mã sinh ra. Trả `false` khi không áp
/// dụng (chế độ tắt, không phải làn fast, đầu vào không đạt điều kiện, hoặc
/// không dịch được); khi đó chưa byte nào bị ghi và caller gọi
/// [`crate::dispatch::dispatch_adamw_step_checked`], nên mọi lỗi là đúng lỗi
/// của đường đó.
///
/// # Safety
/// Như [`crate::dispatch::dispatch_adamw_step_checked`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn try_adamw_step(
    mode: CodegenMode,
    path: KernelPath,
    param: &MllTensor,
    grad: &MllTensor,
    exp_avg: &MllTensor,
    exp_avg_sq: &MllTensor,
    step: i64,
    lr: f64,
    beta1: f64,
    beta2: f64,
    weight_decay: f64,
    eps: f64,
    forbidden: &[(usize, usize)],
) -> bool {
    if mode == CodegenMode::Off || path != KernelPath::Fast {
        return false;
    }
    let Some(scalars) = coefficients(step, lr, beta1, beta2, weight_decay, eps) else {
        return false;
    };
    let Some((bufs, numel)) = buffers([param, grad, exp_avg, exp_avg_sq], forbidden) else {
        return false;
    };
    let Some(kernel) = compile(mode, program()) else {
        return false;
    };
    // SAFETY: `program` có 4 buffer và 9 scalar; `buffers` đã kiểm mỗi buffer đủ
    // `numel` phần tử f32 căn 4 và bốn khoảng byte đôi một rời nhau; data hợp
    // lệ, không ai khác ghi theo `# Safety` của hàm.
    unsafe { kernel(bufs.as_ptr(), scalars.as_ptr(), numel) };
    ADAMW_STEPS.fetch_add(1, Ordering::Relaxed);
    true
}

/// `[b1, c1, b2, c2, bc1, bc2, eps, lr, lrwd]` đúng như kernel C tính cho f32;
/// `None` khi kernel C sẽ từ chối (hoặc wrapper dispatcher chối trước).
fn coefficients(
    step: i64,
    lr: f64,
    beta1: f64,
    beta2: f64,
    weight_decay: f64,
    eps: f64,
) -> Option<[f32; 9]> {
    let non_negative = |v: f64| v.is_finite() && v >= 0.0;
    let is_beta = |b: f64| (0.0..1.0).contains(&b);
    let fits_f32 = |v: f64| v <= f64::from(f32::MAX);
    if !(0..i64::MAX).contains(&step)
        || !non_negative(lr)
        || !is_beta(beta1)
        || !is_beta(beta2)
        || !(non_negative(eps) && fits_f32(eps))
        || !(non_negative(weight_decay) && fits_f32(weight_decay))
    {
        return None;
    }
    let t = (step + 1) as f64;
    let bc1 = (1.0 - beta1.powf(t)) as f32;
    let bc2 = (1.0 - beta2.powf(t)) as f32;
    if !(bc1 > 0.0 && bc2 > 0.0) {
        return None;
    }
    let lr = lr as f32;
    Some([
        beta1 as f32,
        (1.0 - beta1) as f32,
        beta2 as f32,
        (1.0 - beta2) as f32,
        bc1,
        bc2,
        eps as f32,
        lr,
        lr * weight_decay as f32,
    ])
}

/// Con trỏ `[param, grad, exp_avg, exp_avg_sq]` và số phần tử khi cả bốn là f32
/// liền mạch cùng shape, đủ lớn, ngoài vùng cấm và đôi một rời nhau.
fn buffers(
    tensors: [&MllTensor; 4],
    forbidden: &[(usize, usize)],
) -> Option<([*mut f32; 4], usize)> {
    let [param, ..] = tensors;
    let ndim = usize::try_from(param.ndim).ok()?;
    if ndim == 0 || ndim > MLL_MAX_DIMS {
        return None;
    }
    let mut numel: usize = 1;
    for &dim in &param.shape[..ndim] {
        numel = numel.checked_mul(usize::try_from(dim).ok()?)?;
    }
    if numel < MIN_NUMEL {
        return None;
    }
    let mut ranges = [(0usize, 0usize); 4];
    for (t, range) in tensors.iter().zip(&mut ranges) {
        descriptor_outside_arena(t, forbidden).ok()?;
        if t.dtype != DType::F32 as i32
            || t.ndim != param.ndim
            || t.shape[..ndim] != param.shape[..ndim]
            || !binary_flat_contiguous(t, ndim)
            || t.data.is_null()
            || !t.data.addr().is_multiple_of(size_of::<f32>())
        {
            return None;
        }
        *range = tensor_byte_range(t).ok()?;
    }
    for (i, a) in ranges.iter().enumerate() {
        if ranges[i + 1..].iter().any(|b| a.0 < b.1 && b.0 < a.1) {
            return None;
        }
    }
    Some((tensors.map(|t| t.data.cast::<f32>()), numel))
}

/// Buffer 0 param, 1 grad, 2 exp_avg, 3 exp_avg_sq; scalar theo thứ tự của
/// [`coefficients`].
fn program() -> &'static Program {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    PROGRAM.get_or_init(|| {
        let mut p = Program {
            buffers: 4,
            scalars: 9,
            ..Program::default()
        };
        let [w, g, m, v] = [0, 1, 2, 3].map(|b| p.push(Node::Load(b)));
        let [b1, c1, b2, c2, bc1, bc2, eps, lr, lrwd]: [usize; 9] =
            std::array::from_fn(|s| p.push(Node::Scalar(s)));
        // m' = b1*m + c1*g
        let decayed_m = p.push(Node::Mul(b1, m));
        let fresh_m = p.push(Node::Mul(c1, g));
        let m2 = p.push(Node::Add(decayed_m, fresh_m));
        // v' = b2*v + (c2*g)*g
        let decayed_v = p.push(Node::Mul(b2, v));
        let scaled_g = p.push(Node::Mul(c2, g));
        let fresh_v = p.push(Node::Mul(scaled_g, g));
        let v2 = p.push(Node::Add(decayed_v, fresh_v));
        let mhat = p.push(Node::Div(m2, bc1));
        let vhat = p.push(Node::Div(v2, bc2));
        let root = p.push(Node::Sqrt(vhat));
        let denom = p.push(Node::Add(root, eps));
        let stepv = p.push(Node::Mul(lr, mhat));
        // p' = (p - lrwd*p) - stepv/denom
        let shrink = p.push(Node::Mul(lrwd, w));
        let decayed = p.push(Node::Sub(w, shrink));
        let update = p.push(Node::Div(stepv, denom));
        let w2 = p.push(Node::Sub(decayed, update));
        p.stores = vec![(2, m2), (3, v2), (0, w2)];
        p
    })
}

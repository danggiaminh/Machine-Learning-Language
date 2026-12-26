//! Transpose hai chiều trên (shape, stride) tĩnh.
//!
//! Đợt này chỉ có `transpose(dim0, dim1)`: đổi chỗ hai
//! chiều trong cả shape lẫn stride, không chép dữ liệu. Chỉ số âm được
//! chuẩn hóa trong khoảng `[-ndim, ndim)`. Hai chỉ số bằng nhau
//! sau chuẩn hóa là no-op hợp lệ. `permute` tổng quát chưa có trong đợt
//! này.

use crate::layout::{LayoutError, LayoutErrorKind, LayoutResult, validate_shape_stride};
use crate::lexer::Span;

fn shape_err(span: Span, message: impl Into<String>) -> LayoutError {
    LayoutError::new(
        LayoutErrorKind::InvalidDescriptor {
            message: message.into(),
        },
        span,
    )
}

/// Chuẩn hóa một chỉ số chiều có thể âm về vị trí không âm.
fn normalize_dim(span: Span, ndim: usize, dim: i64, op: &str) -> LayoutResult<usize> {
    if ndim == 0 {
        return Err(shape_err(
            span,
            format!("{op} on a 0-dimensional tensor has no dimension to transpose"),
        ));
    }
    let nd = ndim as i64;
    let normalized = if dim < 0 {
        dim.checked_add(nd)
    } else {
        Some(dim)
    };
    match normalized {
        Some(v) if (0..nd).contains(&v) => Ok(v as usize),
        _ => Err(shape_err(
            span,
            format!("{op} dimension {dim} is out of range for ndim {ndim}"),
        )),
    }
}

/// Trả về shape mới sau `transpose(dim0, dim1)`.
pub fn transpose_shape(span: Span, shape: &[i64], dim0: i64, dim1: i64) -> LayoutResult<Vec<i64>> {
    crate::layout::validate_shape(span, shape)?;
    let a = normalize_dim(span, shape.len(), dim0, "transpose")?;
    let b = normalize_dim(span, shape.len(), dim1, "transpose")?;
    let mut out = shape.to_vec();
    out.swap(a, b);
    Ok(out)
}

/// Trả về stride mới sau `transpose(dim0, dim1)`, giữ nguyên stride lưu
/// của mọi chiều kể cả chiều kích thước 1.
pub fn transpose_strides(
    span: Span,
    shape: &[i64],
    stride: &[i64],
    dim0: i64,
    dim1: i64,
) -> LayoutResult<Vec<i64>> {
    validate_shape_stride(span, shape, stride)?;
    let a = normalize_dim(span, shape.len(), dim0, "transpose")?;
    let b = normalize_dim(span, shape.len(), dim1, "transpose")?;
    let mut out = stride.to_vec();
    out.swap(a, b);
    Ok(out)
}

/// Trả về đồng thời shape và stride mới. Đây là đường dùng chính cho
/// tầng trên, để hai kết quả không bao giờ lệch nhau về phép hoán vị.
pub fn transpose(
    span: Span,
    shape: &[i64],
    stride: &[i64],
    dim0: i64,
    dim1: i64,
) -> LayoutResult<(Vec<i64>, Vec<i64>)> {
    validate_shape_stride(span, shape, stride)?;
    let a = normalize_dim(span, shape.len(), dim0, "transpose")?;
    let b = normalize_dim(span, shape.len(), dim1, "transpose")?;
    let mut new_shape = shape.to_vec();
    let mut new_stride = stride.to_vec();
    new_shape.swap(a, b);
    new_stride.swap(a, b);
    Ok((new_shape, new_stride))
}

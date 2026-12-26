//! Luật layout thuần hình học cho tensor tĩnh.
//!
//! Module này không đọc dữ liệu và không biết dtype. Shape/stride dùng
//! `i64` theo phần tử, cùng biểu diễn với descriptor ABI : ndim tối
//! đa 8, shape không âm, stride không âm. Mọi phép nhân/cộng đều có kiểm
//! tràn; không cắt số âm thầm.
//!
//! Kiểm output không tự chồng chép đúng điều kiện đủ của đã cài trong
//! các kernel đóng: bỏ chiều có kích thước ≤ 1, sắp các chiều còn lại theo
//! stride tăng dần và yêu cầu mỗi stride lớn hơn tổng reach của các chiều
//! đứng trước. Điều kiện này đủ chứ không cần; không nới thành kiểm chính
//! xác để giữ bất biến mà planner/kernel hiện tại dựa vào.

use crate::codes;
use crate::diag::{Diagnostic, Phase, Prefix, Responsibility};
use crate::lexer::Span;

/// Số chiều tối đa của descriptor ABI .
pub const MAX_DIMS: usize = 8;

/// Mã hình học duy nhất cho lỗi layout/view/transpose ở tầng core.
///
/// U-0203 đã đăng ký là “shape mismatch or incompatible broadcast” trong
/// `codes::REGISTERED`; không tự cấp thêm số mới.
pub const LAYOUT_SHAPE_NUMBER: u16 = codes::consts::U_0203.number();

/// Lỗi hình học thuần của layout/view/transpose.
///
/// `span` cho phép tầng gọi gắn vị trí nguồn khi có; các hàm thuần
/// không có vị trí nguồn truyền một `Span` tổng hợp do caller chọn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayoutError {
    pub kind: LayoutErrorKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayoutErrorKind {
    /// ndim vượt `MLL_MAX_DIMS`, shape/stride có độ dài lệch nhau, hoặc
    /// shape/stride âm.
    InvalidDescriptor { message: String },
    /// Tích numel hoặc tích stride tràn `i64`.
    Overflow { message: String },
    /// Output có stride 0 ở chiều kích thước > 1 hoặc tự chồng theo
    OutputOverlapping { message: String },
}

impl LayoutError {
    pub fn new(kind: LayoutErrorKind, span: Span) -> Self {
        LayoutError { kind, span }
    }

    pub fn invalid(span: Span, message: impl Into<String>) -> Self {
        LayoutError {
            kind: LayoutErrorKind::InvalidDescriptor {
                message: message.into(),
            },
            span,
        }
    }

    pub fn overflow(span: Span, message: impl Into<String>) -> Self {
        LayoutError {
            kind: LayoutErrorKind::Overflow {
                message: message.into(),
            },
            span,
        }
    }

    pub fn overlapping(span: Span, message: impl Into<String>) -> Self {
        LayoutError {
            kind: LayoutErrorKind::OutputOverlapping {
                message: message.into(),
            },
            span,
        }
    }

    pub fn headline(&self) -> String {
        match &self.kind {
            LayoutErrorKind::InvalidDescriptor { message } => {
                format!("invalid tensor layout: {message}")
            }
            LayoutErrorKind::Overflow { message } => {
                format!("tensor layout overflow: {message}")
            }
            LayoutErrorKind::OutputOverlapping { message } => {
                format!("output layout overlaps itself: {message}")
            }
        }
    }

    pub fn diagnostic(&self) -> Diagnostic {
        let code = crate::diag::Code::new(Prefix::U, LAYOUT_SHAPE_NUMBER)
            .expect("layout error number is the registered U-0203 code");
        Diagnostic::new(code, Responsibility::User, Phase::Compile, self.headline())
            .with_field("span", format!("{}:{}", self.span.line, self.span.col))
    }
}

pub type LayoutResult<T> = Result<T, LayoutError>;

fn invalid<T>(span: Span, message: impl Into<String>) -> LayoutResult<T> {
    Err(LayoutError::invalid(span, message))
}

/// Kiểm biên descriptor: ndim ≤ 8, không âm, và nếu có stride thì độ dài
/// phải khớp shape.
pub fn validate_shape(span: Span, shape: &[i64]) -> LayoutResult<()> {
    if shape.len() > MAX_DIMS {
        return invalid(
            span,
            format!("ndim {} exceeds maximum {MAX_DIMS}", shape.len()),
        );
    }
    if shape.iter().any(|&n| n < 0) {
        return invalid(span, "shape entries must be non-negative");
    }
    Ok(())
}

/// Kiểm biên đầy đủ shape/stride.
pub fn validate_shape_stride(span: Span, shape: &[i64], stride: &[i64]) -> LayoutResult<()> {
    validate_shape(span, shape)?;
    if stride.len() != shape.len() {
        return invalid(
            span,
            format!("stride length {} != ndim {}", stride.len(), shape.len()),
        );
    }
    if stride.iter().any(|&s| s < 0) {
        return invalid(span, "stride entries must be non-negative");
    }
    Ok(())
}

/// Số phần tử của tensor, có kiểm tràn. Tensor 0 chiều có đúng 1 phần tử.
pub fn numel(span: Span, shape: &[i64]) -> LayoutResult<i64> {
    validate_shape(span, shape)?;
    let mut total: i64 = 1;
    for &n in shape {
        total = total
            .checked_mul(n)
            .ok_or_else(|| LayoutError::overflow(span, "numel overflow"))?;
    }
    Ok(total)
}

/// Stride hàng-chính liền cho `shape`.
///
/// Công thức từ phải sang trái: stride cuối = 1, mỗi stride trước bằng
/// stride sau nhân kích thước chiều sau. Phép nhân có kiểm tràn `i64`.
/// Với shape rỗng kết quả rỗng; chiều 0 vẫn cho stride xác định theo công
/// thức này. Việc stride của chiều 0 có khớp quy ước stride của một hệ
/// tensor cụ thể hay không không ảnh hưởng truy cập vì numel = 0.
pub fn contiguous_strides(span: Span, shape: &[i64]) -> LayoutResult<Vec<i64>> {
    validate_shape(span, shape)?;
    let mut strides = vec![0; shape.len()];
    let mut next: i64 = 1;
    for i in (0..shape.len()).rev() {
        strides[i] = next;
        if i > 0 {
            next = next
                .checked_mul(shape[i])
                .ok_or_else(|| LayoutError::overflow(span, "contiguous stride overflow"))?;
        }
    }
    Ok(strides)
}

/// Tensor có phải hàng-chính liền hay không theo nghĩa bỏ qua chiều kích
/// thước 1.
///
/// Duyệt từ phải sang trái: với chiều kích thước > 1, stride lưu phải bằng
/// tích kỳ vọng hiện tại; sau đó kỳ vọng nhân với kích thước chiều. Chiều
/// kích thước 1 không kiểm stride lưu. Tensor rỗng (có chiều 0) coi là
/// contiguous vì không có phần tử nào có thể lệch thứ tự.
///
/// Nếu tích kỳ vọng tràn, tensor không thể là contiguous đúng trong miền
/// `i64` nên trả `false` thay vì cắt số.
pub fn is_contiguous(span: Span, shape: &[i64], stride: &[i64]) -> LayoutResult<bool> {
    validate_shape_stride(span, shape, stride)?;
    if shape.contains(&0) {
        return Ok(true);
    }
    let mut expected: i64 = 1;
    for i in (0..shape.len()).rev() {
        let n = shape[i];
        if n == 1 {
            continue;
        }
        if stride[i] != expected {
            return Ok(false);
        }
        match expected.checked_mul(n) {
            Some(v) => expected = v,
            None => return Ok(false),
        }
    }
    Ok(true)
}

/// Kiểm output không tự chồng theo đúng bất đẳng thức đủ của
///
/// Chỉ các chiều kích thước > 1 tham gia. Stride 0 ở chiều như vậy bị từ
/// chối. Sau khi sắp tăng dần theo stride, mỗi stride phải lớn hơn tổng
/// `stride[j] * (shape[j] - 1)` của các chiều đứng trước.
pub fn validate_output_layout(span: Span, shape: &[i64], stride: &[i64]) -> LayoutResult<()> {
    validate_shape_stride(span, shape, stride)?;

    let mut dims: Vec<(i64, i64)> = Vec::new();
    for (&n, &s) in shape.iter().zip(stride.iter()) {
        if n > 1 {
            if s == 0 {
                return Err(LayoutError::overlapping(
                    span,
                    "stride 0 in an output dimension larger than 1",
                ));
            }
            dims.push((s, n));
        }
    }
    dims.sort_by_key(|&(s, _)| s);

    let mut reach: i64 = 0;
    for (s, n) in dims {
        if s <= reach {
            return Err(LayoutError::overlapping(
                span,
                "output strides do not satisfy the non-overlap reach condition",
            ));
        }
        let extra = (n - 1)
            .checked_mul(s)
            .ok_or_else(|| LayoutError::overflow(span, "output layout reach overflow"))?;
        reach = reach
            .checked_add(extra)
            .ok_or_else(|| LayoutError::overflow(span, "output layout reach overflow"))?;
    }
    Ok(())
}

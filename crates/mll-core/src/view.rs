//! View/reshape không sao chép trên (shape, stride) tĩnh.
//!
//! Đợt này `view` và `reshape` cùng một ngữ nghĩa: chỉ chấp nhận khi đích
//! biểu diễn được bằng cách mô tả lại đúng bộ đệm, không tự copy. Nếu
//! không thể là view, hàm từ chối bằng lỗi hình học U-0203; planner có thể
//! chèn copy tường minh rồi áp view trên tensor đã vật liệu hoá.
//!
//! Thuật toán dựng stride đích bằng đoạn từ phải sang trái:
//! - Các chiều kích thước 1 ở hai phía được bỏ qua khi dựng đoạn, nhưng
//!   stride đích của chúng vẫn được điền theo quy ước tất định bên dưới.
//! - Trong một đoạn cần tách/gộp, từ trong ra ngoài stride input phải thỏa
//!   `stride[outer] == stride[inner] * shape[inner]`; chiều ngoài cùng của
//!   đoạn giữ stride gốc.
//! - Chiều input có stride 0 và kích thước > 1 chỉ tách được thành các
//!   chiều vẫn có stride 0; không gộp chung với bước nhảy khác 0.
//! - Không tạo stride 0 ở chiều đích kích thước > 1 khi input không có
//!   stride 0 tương ứng; đó là expand, không phải view.
//! - `-1` chưa nhận ở đợt này: shape đích là kích thước cụ thể, không suy
//!   diễn chiều ẩn. Cú pháp/typeck mang `-1` là quyết định riêng sau này.

use crate::layout::{
    LayoutError, LayoutErrorKind, LayoutResult, contiguous_strides, numel, validate_shape_stride,
};
use crate::lexer::Span;

/// Một đoạn gồm các chiều input liên tiếp được ánh xạ sang các chiều đích
/// liên tiếp có cùng tích kích thước (đã bỏ chiều 1 khỏi phép tính).
struct Segment {
    src_lo: usize, // chỉ số đầu trong danh sách đã bỏ chiều 1
    src_hi: usize, // chỉ số cuối, bao gồm
    dst_lo: usize,
    dst_hi: usize,
}

fn shape_err(span: Span, message: impl Into<String>) -> LayoutError {
    LayoutError::new(
        LayoutErrorKind::InvalidDescriptor {
            message: message.into(),
        },
        span,
    )
}

/// Dựng stride đích cho một view từ `shape`/`stride` sang `target_shape`.
///
/// Trả `Err(U-0203)` khi numel lệch, một chiều đích là số âm, hoặc đích
/// không biểu diễn được như view không sao chép của input.
pub fn view_strides(
    span: Span,
    shape: &[i64],
    stride: &[i64],
    target_shape: &[i64],
) -> LayoutResult<Vec<i64>> {
    validate_shape_stride(span, shape, stride)?;
    crate::layout::validate_shape(span, target_shape)?;

    let src_numel = numel(span, shape)?;
    let dst_numel = numel(span, target_shape)?;
    if src_numel != dst_numel {
        return Err(shape_err(
            span,
            format!("view numel mismatch: source {src_numel}, target {dst_numel}"),
        ));
    }

    // Tensor rỗng: không có truy cập, stride đích theo quy ước contiguous.
    if src_numel == 0 {
        return contiguous_strides(span, target_shape);
    }

    // Thu gọn hai phía còn các chiều kích thước > 1 cho phép tính đoạn.
    // Chiều 1 không mang thông tin vị trí; stride đích của chúng được điền
    // sau theo quy ước tất định, giống stride kỳ vọng của contiguous tại
    // vị trí đó càng tốt trừ khi đoạn chứa nó buộc stride khác.
    let src_dims = significant_dims(shape);
    let dst_dims = significant_dims(target_shape);
    if src_dims.is_empty() && dst_dims.is_empty() {
        // Mọi chiều đều là 1 trên cả hai phía (hoặc đều 0 chiều).
        return contiguous_strides(span, target_shape);
    }
    if src_dims.is_empty() || dst_dims.is_empty() {
        // numel đã bằng nhau và > 0 nên một phía rỗng-sau-thu-gọn buộc phía
        // còn lại cũng rỗng; giữ lại như một chặn phòng thủ.
        return Err(shape_err(
            span,
            "view cannot map between scalar and non-scalar shapes",
        ));
    }

    let src_part = significant_dims_with_index(shape);
    let dst_part = significant_dims_with_index(target_shape);

    // Dựng đoạn từ phải sang trái: tích hai phía luôn bằng nhau trong đoạn.
    let segments = build_segments(span, &src_part, &dst_part)?;
    for seg in &segments {
        segment_is_viewable(span, stride, &src_part, seg)?;
    }

    // Điền stride đích cho các chiều đích có kích thước > 1.
    let mut target_stride = vec![0i64; target_shape.len()];
    for seg in &segments {
        // Chiều trong cùng của đoạn đích nhận stride thật của chiều trong
        // cùng của đoạn input; các chiều ngoài hơn nhân tích lũy theo
        // kích thước của chiều trong kề bên trong đoạn đích.
        let inner_src = seg.src_hi;
        let (inner_idx, _) = src_part[inner_src];
        let mut cur_stride = stride[inner_idx];
        let mut inner_dst_shape: Option<i64> = None;
        for k in (seg.dst_lo..=seg.dst_hi).rev() {
            if let Some(inner_shape) = inner_dst_shape {
                cur_stride = cur_stride
                    .checked_mul(inner_shape)
                    .ok_or_else(|| LayoutError::overflow(span, "view stride overflow"))?;
            }
            target_stride[dst_part[k].0] = cur_stride;
            inner_dst_shape = Some(dst_part[k].1);
        }
    }

    // Điền stride cho các chiều đích kích thước == 1 theo stride contiguous
    // của đích tại vị trí đó. Với target không contiguous (ví dụ đích giữ
    // nguyên một transpose), các chiều > 1 đã có stride riêng ở trên; các
    // chiều 1 dùng quy ước này chỉ để tất định, kernel bỏ qua stride của
    // chúng khi broadcast/đọc ở chỉ số 0.
    let contig = contiguous_strides(span, target_shape)?;
    for i in 0..target_shape.len() {
        if target_shape[i] == 1 {
            target_stride[i] = contig[i];
        }
    }

    Ok(target_stride)
}

/// `reshape` ở đợt này có cùng điều kiện view không sao chép như `view`.
///
/// Hàm riêng được giữ để tầng gọi thể hiện đúng op của người dùng; khi
/// một ngày reshape tự copy được chốt, đây là điểm thay ngữ nghĩa mà
/// không đổi những người gọi đã phân biệt hai tên.
pub fn reshape_strides(
    span: Span,
    shape: &[i64],
    stride: &[i64],
    target_shape: &[i64],
) -> LayoutResult<Vec<i64>> {
    view_strides(span, shape, stride, target_shape)
}

/// Các chỉ số chiều có kích thước khác 1 (kể cả 0, nhưng nhánh gọi đã loại
/// numel = 0 trước khi dùng đoạn).
fn significant_dims(shape: &[i64]) -> Vec<usize> {
    shape
        .iter()
        .enumerate()
        .filter(|&(_, &n)| n != 1)
        .map(|(i, _)| i)
        .collect()
}

fn significant_dims_with_index(shape: &[i64]) -> Vec<(usize, i64)> {
    shape
        .iter()
        .enumerate()
        .filter(|&(_, &n)| n != 1)
        .map(|(i, &n)| (i, n))
        .collect()
}

fn build_segments(
    span: Span,
    src: &[(usize, i64)],
    dst: &[(usize, i64)],
) -> LayoutResult<Vec<Segment>> {
    // src/dst ở đây chỉ chứa chiều kích thước > 1; stride tương ứng được
    // lấy qua chỉ số gốc khi kiểm đoạn.
    let mut segments: Vec<Segment> = Vec::new();
    let mut s = src.len() as isize - 1;
    let mut d = dst.len() as isize - 1;
    while s >= 0 && d >= 0 {
        let seg_src_hi = s as usize;
        let seg_dst_hi = d as usize;
        let mut seg_src_lo = seg_src_hi;
        let mut seg_dst_lo = seg_dst_hi;
        // Tích bắt đầu bằng chiều trong cùng của đoạn ở mỗi phía; nếu cả
        // hai tích đã bằng nhau thì đoạn gồm đúng hai chiều trong cùng đó.
        let mut prod_src: i64 = src[seg_src_hi].1;
        let mut prod_dst: i64 = dst[seg_dst_hi].1;
        s -= 1;
        d -= 1;
        // Mở rộng đoạn sang trái cho tới khi tích bằng nhau. Mỗi chiều
        // được nhân vào tích đều thuộc đoạn; chiều ngoài cùng hiện tại là
        // chiều đã nhân cuối cùng ở mỗi phía.
        while prod_src != prod_dst {
            if prod_src < prod_dst {
                if s < 0 {
                    break;
                }
                prod_src = prod_src
                    .checked_mul(src[s as usize].1)
                    .ok_or_else(|| LayoutError::overflow(span, "view segment overflow"))?;
                seg_src_lo = s as usize;
                s -= 1;
            } else {
                if d < 0 {
                    break;
                }
                prod_dst = prod_dst
                    .checked_mul(dst[d as usize].1)
                    .ok_or_else(|| LayoutError::overflow(span, "view segment overflow"))?;
                seg_dst_lo = d as usize;
                d -= 1;
            }
        }
        if prod_src != prod_dst {
            return Err(shape_err(
                span,
                "view cannot partition shapes into matching segments",
            ));
        }
        segments.push(Segment {
            src_lo: seg_src_lo,
            src_hi: seg_src_hi,
            dst_lo: seg_dst_lo,
            dst_hi: seg_dst_hi,
        });
        s = seg_src_lo as isize - 1;
        d = seg_dst_lo as isize - 1;
    }
    if s >= 0 || d >= 0 {
        return Err(shape_err(
            span,
            "view cannot partition shapes into matching segments",
        ));
    }
    segments.reverse();
    Ok(segments)
}

/// Kiểm đoạn input là dày đặc tương đối từ trong ra ngoài:
/// `stride[outer] == stride[inner] * shape[inner]` với mọi kề liên tiếp
/// trong đoạn input (chiều ngoài cùng của đoạn không bị ràng buộc).
fn segment_is_viewable(
    span: Span,
    stride: &[i64],
    src_part: &[(usize, i64)],
    seg: &Segment,
) -> LayoutResult<()> {
    let mut expected: Option<i64> = None;
    for k in (seg.src_lo..=seg.src_hi).rev() {
        let (idx, n) = src_part[k];
        let s = stride[idx];
        if let Some(exp) = expected
            && s != exp
        {
            return Err(shape_err(
                span,
                "input is not dense enough inside a view segment",
            ));
        }
        expected = Some(match s.checked_mul(n) {
            Some(v) => v,
            None => return Err(LayoutError::overflow(span, "view segment overflow")),
        });
    }
    Ok(())
}

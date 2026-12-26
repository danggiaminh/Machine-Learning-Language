//! Kiểm thử layout tĩnh: stride liên tục, contiguous và bất đẳng
//! thức output không tự chồng. Kỳ vọng viết tay từ công thức.

use mll_core::layout::{contiguous_strides, is_contiguous, numel, validate_output_layout};
use mll_core::lexer::Span;

fn span() -> Span {
    Span {
        start: 0,
        end: 0,
        line: 1,
        col: 1,
    }
}

#[test]
fn contiguous_strides_row_major_cases() {
    assert_eq!(contiguous_strides(span(), &[3, 4]).unwrap(), vec![4, 1]);
    assert_eq!(contiguous_strides(span(), &[]).unwrap(), Vec::<i64>::new());
    assert_eq!(contiguous_strides(span(), &[5]).unwrap(), vec![1]);
    assert_eq!(
        contiguous_strides(span(), &[2, 3, 4]).unwrap(),
        vec![12, 4, 1]
    );
    assert_eq!(contiguous_strides(span(), &[3, 0]).unwrap(), vec![0, 1]);
    assert_eq!(contiguous_strides(span(), &[0, 3]).unwrap(), vec![3, 1]);
}

#[test]
fn contiguous_strides_rejects_overflow_and_rank_over_8() {
    assert!(contiguous_strides(span(), &[2, i64::MAX, 2]).is_err());
    assert!(contiguous_strides(span(), &[1, 1, 1, 1, 1, 1, 1, 1, 1]).is_err());
    assert!(contiguous_strides(span(), &[-1, 2]).is_err());
}

#[test]
fn numel_is_checked_and_scalar_is_one() {
    assert_eq!(numel(span(), &[]).unwrap(), 1);
    assert_eq!(numel(span(), &[3, 0, 4]).unwrap(), 0);
    assert_eq!(numel(span(), &[2, 3, 4]).unwrap(), 24);
    assert!(numel(span(), &[i64::MAX, 2]).is_err());
}

#[test]
fn is_contiguous_ignores_size_one_stride_but_not_order() {
    assert!(is_contiguous(span(), &[3, 4], &[4, 1]).unwrap());
    assert!(!is_contiguous(span(), &[3, 4], &[1, 3]).unwrap());
    assert!(is_contiguous(span(), &[1, 4], &[999, 1]).unwrap());
    assert!(is_contiguous(span(), &[3, 0], &[123, 456]).unwrap());
    assert!(!is_contiguous(span(), &[3, 4], &[5, 1]).unwrap());
    assert!(is_contiguous(span(), &[], &[]).unwrap());
    assert!(
        !is_contiguous(span(), &[], &[1])
            .unwrap_err()
            .headline()
            .is_empty()
    );
}

#[test]
fn output_layout_accepts_row_major_permutations_and_padding() {
    assert!(validate_output_layout(span(), &[3, 4], &[4, 1]).is_ok());
    assert!(validate_output_layout(span(), &[3, 4], &[1, 3]).is_ok());
    assert!(validate_output_layout(span(), &[3, 4], &[5, 1]).is_ok());
    assert!(validate_output_layout(span(), &[3, 1, 4], &[4, 0, 1]).is_ok());
    assert!(validate_output_layout(span(), &[3, 4, 5], &[20, 5, 1]).is_ok());
}

#[test]
fn output_layout_rejects_overlap_zero_stride_and_bad_strides() {
    // [3,4] stride [2,1]: nhỏ nhất 1, reach sau chiều 4 là 3, mà 2 <= 3.
    assert!(validate_output_layout(span(), &[3, 4], &[2, 1]).is_err());
    assert!(validate_output_layout(span(), &[3, 4], &[0, 1]).is_err());
    // Hai chiều >1 cùng stride luôn bị reach chặn ở chiều thứ hai.
    assert!(validate_output_layout(span(), &[2, 2], &[1, 1]).is_err());
    assert!(validate_output_layout(span(), &[3, 4], &[4, -1]).is_err());
    assert!(validate_output_layout(span(), &[3, 4], &[4]).is_err());
    assert!(validate_output_layout(span(), &[-3, 4], &[4, 1]).is_err());
}

#[test]
fn layout_error_diagnostic_uses_registered_u0203() {
    let err = validate_output_layout(span(), &[3, 4], &[2, 1]).unwrap_err();
    let diag = err.diagnostic();
    assert_eq!(diag.code().to_string(), "U-0203");
    assert!(diag.render().contains("responsibility: USER"));
    assert!(diag.render().contains("phase: compile"));
}

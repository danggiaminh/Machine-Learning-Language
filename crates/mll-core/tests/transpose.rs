//! Kiểm thử transpose hai chiều. Kỳ vọng viết tay, kể cả chỉ số âm
//! đã chuẩn hóa và no-op khi hai chiều trùng nhau.

use mll_core::lexer::Span;
use mll_core::transpose::{transpose, transpose_shape, transpose_strides};

fn span() -> Span {
    Span {
        start: 0,
        end: 0,
        line: 1,
        col: 1,
    }
}

#[test]
fn transpose_swaps_shape_and_stride() {
    assert_eq!(transpose_shape(span(), &[3, 4], 0, 1).unwrap(), vec![4, 3]);
    assert_eq!(
        transpose_strides(span(), &[3, 4], &[4, 1], 0, 1).unwrap(),
        vec![1, 4]
    );
    assert_eq!(
        transpose(span(), &[2, 3, 4], &[12, 4, 1], 0, 2).unwrap(),
        (vec![4, 3, 2], vec![1, 4, 12])
    );
}

#[test]
fn transpose_accepts_negative_indices_and_same_dim() {
    assert_eq!(
        transpose(span(), &[3, 4], &[4, 1], -1, 0).unwrap(),
        (vec![4, 3], vec![1, 4])
    );
    assert_eq!(
        transpose(span(), &[3, 4], &[4, 1], 1, 1).unwrap(),
        (vec![3, 4], vec![4, 1])
    );
    assert_eq!(
        transpose(span(), &[3, 4], &[4, 1], -2, -1).unwrap(),
        (vec![4, 3], vec![1, 4])
    );
}

#[test]
fn transpose_rejects_out_of_range_and_scalar() {
    assert!(transpose(span(), &[3, 4], &[4, 1], 0, 2).is_err());
    assert!(transpose(span(), &[3, 4], &[4, 1], -3, 0).is_err());
    assert!(transpose(span(), &[], &[], 0, 0).is_err());
    assert!(transpose(span(), &[3, 4], &[4], 0, 1).is_err());
    assert!(transpose(span(), &[3, -4], &[4, 1], 0, 1).is_err());
}

#[test]
fn transpose_keeps_stored_stride_of_size_one_dim() {
    assert_eq!(
        transpose(span(), &[1, 4], &[1, 1], 0, 1).unwrap(),
        (vec![4, 1], vec![1, 1])
    );
}

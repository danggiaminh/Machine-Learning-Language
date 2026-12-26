//! Kiểm thử view/reshape không sao chép.
//!
//! Kỳ vọng stride viết tay theo thuật toán đoạn của `mll_core::view`.
//! `reshape` đợt này từ chối mọi đích không dựng được như view; không có
//! trường hợp tự copy âm thầm.

use mll_core::lexer::Span;
use mll_core::view::{reshape_strides, view_strides};

fn span() -> Span {
    Span {
        start: 0,
        end: 0,
        line: 1,
        col: 1,
    }
}

#[test]
fn view_contiguous_split_and_merge() {
    assert_eq!(
        view_strides(span(), &[3, 4], &[4, 1], &[12]).unwrap(),
        vec![1]
    );
    assert_eq!(
        view_strides(span(), &[3, 4], &[4, 1], &[3, 2, 2]).unwrap(),
        vec![4, 2, 1]
    );
    assert_eq!(
        view_strides(span(), &[3, 4], &[4, 1], &[3, 4]).unwrap(),
        vec![4, 1]
    );
    assert_eq!(
        view_strides(span(), &[3, 4], &[4, 1], &[1, 3, 4]).unwrap(),
        vec![12, 4, 1]
    );
}

#[test]
fn view_keeps_transposed_layout_when_last_dim_stays() {
    // Đã transpose [3,4]/[1,3]: view cùng shape giữ nguyên stride.
    assert_eq!(
        view_strides(span(), &[3, 4], &[1, 3], &[3, 4]).unwrap(),
        vec![1, 3]
    );
    // Flatten một transpose cần copy.
    assert!(view_strides(span(), &[3, 4], &[1, 3], &[12]).is_err());
    assert!(reshape_strides(span(), &[3, 4], &[1, 3], &[12]).is_err());
}

#[test]
fn view_rejects_strided_merge_and_padding_flatten() {
    // Tách một chiều có stride 2 thành hai chiều vẫn là view không sao
    // chép: offset = (i0*2 + i1) * 2, nên stride đích là [4, 2]. Ca cấm
    // là gộp hai chiều có bước nhảy 2 thành một chiều liền ở dưới.
    assert_eq!(
        view_strides(span(), &[4], &[2], &[2, 2]).unwrap(),
        vec![4, 2]
    );
    // Gộp hai chiều chỉ là view khi stride ngoài đúng bằng stride trong
    // nhân kích thước trong (4 == 2*2 ở đây). Với đệm hàng stride 5 thì
    // không gộp được và phải từ chối.
    assert_eq!(
        view_strides(span(), &[2, 2], &[4, 2], &[4]).unwrap(),
        vec![2]
    );
    assert!(view_strides(span(), &[2, 2], &[5, 2], &[4]).is_err());
    assert_eq!(view_strides(span(), &[4], &[2], &[4]).unwrap(), vec![2]);
    assert_eq!(
        view_strides(span(), &[6, 4], &[8, 1], &[6, 2, 2]).unwrap(),
        vec![8, 2, 1]
    );
    assert!(view_strides(span(), &[6, 4], &[8, 1], &[24]).is_err());
}

#[test]
fn view_size_one_and_scalar_cases() {
    assert_eq!(
        view_strides(span(), &[3, 1, 4], &[4, 4, 1], &[3, 4]).unwrap(),
        vec![4, 1]
    );
    assert_eq!(
        view_strides(span(), &[], &[], &[]).unwrap(),
        Vec::<i64>::new()
    );
    assert_eq!(view_strides(span(), &[], &[], &[1]).unwrap(), vec![1]);
    assert_eq!(
        view_strides(span(), &[1], &[1], &[]).unwrap(),
        Vec::<i64>::new()
    );
    assert!(view_strides(span(), &[], &[], &[2]).is_err());
}

#[test]
fn view_empty_tensor_uses_contiguous_target_strides() {
    assert_eq!(
        view_strides(span(), &[0, 3], &[3, 1], &[0]).unwrap(),
        vec![1]
    );
    assert_eq!(
        view_strides(span(), &[0, 3], &[3, 1], &[0, 3]).unwrap(),
        vec![3, 1]
    );
    assert!(view_strides(span(), &[0, 3], &[3, 1], &[3]).is_err());
}

#[test]
fn view_rejects_numel_mismatch_bad_rank_and_expand() {
    assert!(view_strides(span(), &[3, 4], &[4, 1], &[5, 4]).is_err());
    assert!(view_strides(span(), &[3, 4], &[4, 1], &[1, 1, 1, 1, 1, 1, 1, 1, 12]).is_err());
    // Expand chiều 1 thành 3 không phải view.
    assert!(view_strides(span(), &[1, 4], &[0, 1], &[3, 4]).is_err());
}

#[test]
fn view_zero_stride_split_only_not_merge() {
    assert_eq!(
        view_strides(span(), &[3, 4], &[0, 1], &[3, 2, 2]).unwrap(),
        vec![0, 2, 1]
    );
    assert!(view_strides(span(), &[3, 4], &[0, 1], &[12]).is_err());
}

#[test]
fn reshape_matches_view_in_scope() {
    assert_eq!(
        reshape_strides(span(), &[3, 4], &[4, 1], &[12]).unwrap(),
        vec![1]
    );
    assert_eq!(
        reshape_strides(span(), &[3, 4], &[4, 1], &[2, 6]).unwrap(),
        vec![6, 1]
    );
}

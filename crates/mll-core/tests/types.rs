//! Kiểm thử API công khai của `mll_core::types`.
//! Kỳ vọng lấy từ đặc tả (chữ ký và doc công khai), không từ cài đặt.
//! Mọi so sánh là đúng bằng (==), không dùng sai số.

use std::collections::HashSet;
use std::mem;

use mll_core::types::{ByteOffset, ByteSize, DType, PageId};

// (a) Kích thước và căn lề bằng kiểu nguyên thủy tương ứng.

#[test]
fn size_of_pageid_equals_u32() {
    assert_eq!(mem::size_of::<PageId>(), mem::size_of::<u32>());
}

#[test]
fn size_of_byteoffset_and_bytesize_equal_usize() {
    assert_eq!(mem::size_of::<ByteOffset>(), mem::size_of::<usize>());
    assert_eq!(mem::size_of::<ByteSize>(), mem::size_of::<usize>());
}

#[test]
fn align_of_newtypes_equal_underlying_primitives() {
    assert_eq!(mem::align_of::<PageId>(), mem::align_of::<u32>());
    assert_eq!(mem::align_of::<ByteOffset>(), mem::align_of::<usize>());
    assert_eq!(mem::align_of::<ByteSize>(), mem::align_of::<usize>());
}

// (b) PageId: trường công khai, thứ tự (Ord) và Hash.

#[test]
fn pageid_public_field_holds_value() {
    assert_eq!(PageId(7).0, 7);
}

#[test]
fn pageid_ordering_follows_value() {
    assert!(PageId(1) < PageId(2));
}

#[test]
fn pageid_hashset_deduplicates() {
    let set: HashSet<PageId> = HashSet::from([PageId(1), PageId(1), PageId(2)]);
    assert_eq!(set.len(), 2);
}

// (c) ByteSize: hằng ZERO và checked_add.

#[test]
fn bytesize_zero_constant_is_zero() {
    assert_eq!(ByteSize::ZERO.0, 0);
}

#[test]
fn bytesize_checked_add_small_values() {
    assert_eq!(ByteSize(1).checked_add(ByteSize(2)), Some(ByteSize(3)));
}

#[test]
fn bytesize_checked_add_overflow_returns_none() {
    assert_eq!(ByteSize(usize::MAX).checked_add(ByteSize(1)), None);
}

#[test]
fn bytesize_checked_add_zero_at_max_returns_some_max() {
    let max = ByteSize(usize::MAX);
    assert_eq!(max.checked_add(ByteSize::ZERO), Some(ByteSize(usize::MAX)));
}

// (d) ByteSize::checked_sum nhận IntoIterator; truyền mảng ByteSize trực tiếp.

#[test]
fn checked_sum_empty_is_some_zero() {
    let empty: [ByteSize; 0] = [];
    assert_eq!(ByteSize::checked_sum(empty), Some(ByteSize::ZERO));
}

#[test]
fn checked_sum_small_values() {
    let sizes = [ByteSize(1), ByteSize(2), ByteSize(3)];
    assert_eq!(ByteSize::checked_sum(sizes), Some(ByteSize(6)));
}

#[test]
fn checked_sum_max_plus_one_returns_none() {
    let sizes = [ByteSize(usize::MAX), ByteSize(1)];
    assert_eq!(ByteSize::checked_sum(sizes), None);
}

#[test]
fn checked_sum_overflow_at_last_element_returns_none() {
    let sizes = [
        ByteSize(usize::MAX / 2),
        ByteSize(usize::MAX / 2),
        ByteSize(2),
    ];
    assert_eq!(ByteSize::checked_sum(sizes), None);
}

#[test]
fn checked_sum_exact_max_returns_some_max() {
    let sizes = [
        ByteSize(usize::MAX / 2),
        ByteSize(usize::MAX / 2),
        ByteSize(1),
    ];
    assert_eq!(ByteSize::checked_sum(sizes), Some(ByteSize(usize::MAX)));
}

// (e) ByteOffset::checked_add_size.

#[test]
fn byteoffset_checked_add_size_small_values() {
    assert_eq!(
        ByteOffset(10).checked_add_size(ByteSize(5)),
        Some(ByteOffset(15))
    );
}

#[test]
fn byteoffset_checked_add_size_overflow_returns_none() {
    assert_eq!(ByteOffset(usize::MAX).checked_add_size(ByteSize(1)), None);
}

#[test]
fn byteoffset_checked_add_zero_size_is_identity() {
    assert_eq!(
        ByteOffset(0).checked_add_size(ByteSize::ZERO),
        Some(ByteOffset(0))
    );
}

// (f) DType được tái xuất từ mll_core::types.

#[test]
fn dtype_reexport_f32_code_is_two() {
    assert_eq!(DType::F32.code(), 2);
}

#[test]
fn dtype_all_has_eight_entries() {
    assert_eq!(DType::ALL.len(), 8);
}

// (g) PageId derive Ord: sắp xếp tăng dần.

#[test]
fn pageid_vec_sorts_ascending() {
    let mut ids = vec![PageId(3), PageId(1), PageId(2)];
    ids.sort();
    assert_eq!(ids, vec![PageId(1), PageId(2), PageId(3)]);
}

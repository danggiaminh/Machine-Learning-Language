//! Kiểm thử vùng nhớ căn lề của driver (`crates/mll-cli/src/arena.rs`,:
//! căn lề hiệu dụng của kế hoạch phải là căn lề thật của vùng).
//!
//! mll-cli là crate nhị phân nên module được nạp bằng `#[path]`.

#[path = "../src/arena.rs"]
mod arena;

use arena::AlignedArena;

/// Địa chỉ đầu đúng căn lề, độ dài đúng, nội dung toàn 0; cả cỡ nhỏ (heap)
/// lẫn cỡ lớn (vùng ánh xạ riêng của glibc, bắt đầu ở 16 mod 4096).
#[test]
fn base_is_aligned_and_zeroed() {
    for align in [1u64, 16, 64, 128, 4096, 1 << 21] {
        for len in [0usize, 1, 64, 1000, 262_144, 5_000_000] {
            let a = AlignedArena::zeroed(len, align).expect("cấp được");
            assert_eq!(a.as_ptr() as usize % align as usize, 0, "{len} {align}");
            assert_eq!(a.len(), len);
            assert!(a.iter().all(|&b| b == 0));
        }
    }
}

/// Ghi hết vùng rồi đọc lại; chuyển chủ không đổi địa chỉ.
#[test]
fn whole_range_is_writable_and_stable_across_moves() {
    let mut a = AlignedArena::zeroed(1000, 4096).expect("cấp được");
    a.fill(7);
    let at = a.as_ptr();
    let b = a;
    assert_eq!(b.as_ptr(), at);
    assert!(b.iter().all(|&x| x == 7));
}

/// Căn lề không phải lũy thừa của 2, hoặc cỡ cộng căn lề tràn: None.
#[test]
fn invalid_requests_are_refused() {
    assert!(AlignedArena::zeroed(8, 0).is_none());
    assert!(AlignedArena::zeroed(8, 48).is_none());
    assert!(AlignedArena::zeroed(usize::MAX, 64).is_none());
}

/// Hệ thống không cấp được (quá không gian địa chỉ 47 bit): None, không abort.
#[test]
fn refused_allocation_is_none() {
    assert!(AlignedArena::zeroed(1 << 60, 64).is_none());
}

//! Bảng ca đơn vị cho `errno_code` của pool memfd: mỗi errno trong bảng → mã công khai `PoolCode`.
//!
//! Quy tắc, hai hàng "(pool, memfd)": syscall của pool lỗi EINVAL, EBADF,
//! EFAULT → X-0215, errno khác → R-0111. X-0240 không dùng cho memfd, mmap, ftruncate.
//! Chỉ dùng API công khai: `mll_backend_cpu::paged_pool::{PoolCode, errno_code}`. Test mặc định (không `harness = false`).
//! Số errno: Linux x86_64 (asm-generic/errno-base.h, asm-generic/errno.h).
//!
//! `errno_p9_trio_maps_to_x0215` đứng riêng: EINVAL (22), EBADF (9), EFAULT (14) → X-0215 (số mới, chờ
//! bước 10) hàng "(pool, memfd)" thứ hai: backend tự truyền tham số sai cho syscall, không phải thiếu
//! tài nguyên. Ca FAIL nếu `errno_code` trả mã khác X0215 cho một trong ba errno này.

use mll_backend_cpu::paged_pool::{PoolCode, errno_code};

/// (tên, số errno). Mọi hàng kỳ vọng R0111 hàng "(pool, memfd)" thứ nhất (errno khác EINVAL, EBADF,
/// EFAULT). ENOTDIR không nằm trong danh sách đã nêu: là một errno hợp lệ khác, cũng kỳ vọng R0111.
const ERRNO_TABLE: &[(&str, i32)] = &[
    ("EPERM", 1),
    ("EINTR", 4),
    ("EIO", 5),
    ("EAGAIN", 11),
    ("ENOMEM", 12),
    ("EACCES", 13),
    ("ENOTDIR", 20),
    ("ENFILE", 23),
    ("EMFILE", 24),
    ("EFBIG", 27),
    ("ENOSPC", 28),
    ("ENOSYS", 38),
    ("EOPNOTSUPP", 95),
];

/// Bộ ba kỳ vọng X0215 hàng "(pool, memfd)" thứ hai (xem đầu file).
const P9_TRIO: &[(&str, i32)] = &[("EINVAL", 22), ("EBADF", 9), ("EFAULT", 14)];

/// Gom mọi hàng có mã khác `want` vào một danh sách để báo một lần.
fn mismatches(table: &[(&str, i32)], want: PoolCode) -> Vec<String> {
    let mut bad = Vec::new();
    for &(name, errno) in table {
        let got = errno_code(errno);
        if got != want {
            bad.push(format!("{name} ({errno}): {got:?}, mong {want:?}"));
        }
    }
    bad
}

#[test]
fn errno_table_maps_listed_errnos_to_r0111() {
    let mut bad = mismatches(ERRNO_TABLE, PoolCode::R0111);
    if PoolCode::R0111.as_str() != "R-0111" {
        bad.push(format!(
            "R0111.as_str() = {:?}, mong \"R-0111\"",
            PoolCode::R0111.as_str()
        ));
    }
    assert!(bad.is_empty(), "{}", bad.join("; "));
}

#[test]
fn errno_p9_trio_maps_to_x0215() {
    let bad = mismatches(P9_TRIO, PoolCode::X0215);
    assert!(
        bad.is_empty(),
        "EINVAL, EBADF, EFAULT cần X0215 (contract): {}",
        bad.join("; ")
    );
}

//! Vùng nhớ căn lề của driver: arena step và arena grad.
//!
//! `Vec<u8>` chỉ bảo đảm căn 1 byte, trong khi kế hoạch xếp offset theo căn
//! lề hiệu dụng . Vùng này xin thêm tối đa `align - 1` byte rồi bắt
//! đầu ở địa chỉ căn đầu tiên. Vùng xin với căn 1 vì khi đó hệ điều hành cấp
//! trang 0 khi chạm tới; `alloc_zeroed` với căn lề lớn thì ghi 0 cả vùng. Hết bộ
//! nhớ (kể cả giới hạn `ulimit -v`) trả `None`, không abort như `vec![0; n]`.
//!
//! Module chỉ dùng std và không tham chiếu `crate::`, vì test nạp nó bằng
//! `#[path = "../src/arena.rs"] mod arena;`.

use std::ops::{Deref, DerefMut};

/// Vùng byte khởi tạo 0, địa chỉ đầu là bội của căn lề đã xin.
pub(crate) struct AlignedArena {
    buf: Vec<u8>,
    start: usize,
    len: usize,
}

impl AlignedArena {
    /// `None` khi `align` không phải lũy thừa của 2, cỡ vượt miền cấp phát, hay hệ
    /// thống không cấp được.
    pub(crate) fn zeroed(len: usize, align: u64) -> Option<AlignedArena> {
        let align = usize::try_from(align).ok()?;
        if !align.is_power_of_two() {
            return None;
        }
        let total = len.checked_add(align - 1)?;
        let layout = std::alloc::Layout::array::<u8>(total).ok()?;
        let buf = if total == 0 {
            Vec::new()
        } else {
            // SAFETY: layout có cỡ khác 0. Con trỏ khác null trỏ `total` byte 0 vừa cấp
            // bằng bộ cấp phát toàn cục với đúng layout của `Vec<u8>` sức chứa `total`.
            unsafe {
                let ptr = std::alloc::alloc_zeroed(layout);
                if ptr.is_null() {
                    return None;
                }
                Vec::from_raw_parts(ptr, total, total)
            }
        };
        let start = (buf.as_ptr() as usize).wrapping_neg() & (align - 1);
        Some(AlignedArena { buf, start, len })
    }
}

impl Deref for AlignedArena {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.buf[self.start..self.start + self.len]
    }
}

impl DerefMut for AlignedArena {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.buf[self.start..self.start + self.len]
    }
}

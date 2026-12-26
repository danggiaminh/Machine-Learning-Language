//! Kiểu meta (Q-3): không phải dtype. Newtype `#[repr(transparent)]` cho trang và byte.
pub use crate::dtype::DType;

/// Định danh trang.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PageId(pub u32);

/// Vị trí tính bằng byte.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ByteOffset(pub usize);

/// Kích thước tính bằng byte.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ByteSize(pub usize);

impl ByteSize {
    /// Kích thước 0 byte.
    pub const ZERO: ByteSize = ByteSize(0);

    /// Cộng có kiểm tràn; tràn thì None.
    pub fn checked_add(self, rhs: ByteSize) -> Option<ByteSize> {
        self.0.checked_add(rhs.0).map(ByteSize)
    }

    /// Cộng dồn các phần tử bằng checked_add; rỗng thì Some(ZERO); tràn ở bất kỳ bước nào thì None.
    pub fn checked_sum<I: IntoIterator<Item = ByteSize>>(iter: I) -> Option<ByteSize> {
        iter.into_iter()
            .try_fold(ByteSize::ZERO, |acc, x| acc.checked_add(x))
    }
}

impl ByteOffset {
    /// offset + size, có kiểm tràn; tràn thì None.
    pub fn checked_add_size(self, size: ByteSize) -> Option<ByteOffset> {
        self.0.checked_add(size.0).map(ByteOffset)
    }
}

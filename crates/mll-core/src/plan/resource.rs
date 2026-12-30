//! Kiểm tài nguyên thật lúc mở session.
//!
//! Phát các mã R-0110/R-0111/R-0112/N-0040. Kiểm này là
//! việc riêng với budget lúc biên dịch: chỉ chạy khi mở session, sau
//! init backend. Trait `MemoryQuery` do backend cài đặt;
//! core chỉ định nghĩa hợp đồng và luật so sánh tại đây.
//!
//! Luật đã chốt được thực thi ở đây:
//!
//! - `query_memory()` được gọi đúng một lần khi tổng kế hoạch hợp lệ; lỗi
//!   tổng/cấu hình trả trước khi chạm backend.
//! - Backend không có phân mảnh mức thiết bị báo khối liền lớn nhất là
//!   `None`; core coi bằng tổng bộ nhớ trống.
//! - Tổng đem so là mọi khối của kế hoạch cộng `fixed_overhead_bytes`; pool
//!   memfd đã nằm trong `RegionBlocks` nên không cộng lại lần hai ở đây.
//! - Đọc số liệu hết tài nguyên tiến trình (EMFILE/ENFILE/ENOMEM) là R-0111;
//!   mọi lỗi đọc số liệu khác là N-0040.

use crate::plan::budget::{BudgetError, RegionBlocks};
use std::fmt;

/// 131072 KiB cộng thẳng khi backend CPU dùng OpenBLAS.
pub const CPU_FIXED_OVERHEAD_BYTES: u64 = 131_072 * 1024;

/// Số liệu bộ nhớ trống do backend báo.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceMemory {
    pub free_bytes: u64,
    /// Khối liền lớn nhất; `None` nghĩa là backend không có phân mảnh mức
    /// thiết bị, core coi bằng `free_bytes`.
    pub largest_contiguous_bytes: Option<u64>,
}

impl DeviceMemory {
    pub fn largest_contiguous(&self) -> u64 {
        self.largest_contiguous_bytes.unwrap_or(self.free_bytes)
    }
}

/// Lỗi đọc số liệu của backend, trước khi biết đủ/thiếu bộ nhớ.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueryError {
    /// Hết tài nguyên tiến trình (EMFILE/ENFILE/ENOMEM) -> R-0111.
    OutOfProcessResources { detail: String },
    /// Không kiểm được bộ nhớ trống -> N-0040.
    Unavailable { detail: String },
}

impl fmt::Display for QueryError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            QueryError::OutOfProcessResources { detail } => {
                write!(f, "out of process resources reading memory stats: {detail}")
            }
            QueryError::Unavailable { detail } => {
                write!(f, "free memory cannot be determined: {detail}")
            }
        }
    }
}

impl std::error::Error for QueryError {}

/// Hợp đồng backend báo bộ nhớ trống và khối liền lớn nhất.
pub trait MemoryQuery {
    fn query_memory(&self) -> Result<DeviceMemory, QueryError>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResourceErrorKind {
    /// Thiếu tổng bộ nhớ trống (R-0111).
    InsufficientTotal { needed_bytes: u64, free_bytes: u64 },
    /// Đủ tổng nhưng không có khối liền đủ lớn (R-0112).
    InsufficientContiguous {
        needed_block_bytes: u64,
        largest_contiguous_bytes: u64,
    },
    /// Lỗi đọc số liệu (đã tách R-0111/N-0040 ở `QueryError`).
    Query(QueryError),
    /// Cấu hình/tổng kế hoạch không hợp lệ trước khi chạm backend (R-0110 theo
    /// `BudgetError::code_number`).
    Budget(BudgetError),
    /// Cộng overhead tràn số (R-0110, cùng nhánh tổng tràn).
    TotalOverflow { field: &'static str },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceError {
    pub kind: ResourceErrorKind,
}

impl ResourceError {
    /// `Budget` giao mã cho `BudgetError::code_number` (vượt/tràn tổng là
    /// R-0110, cấu hình/alignment là None); `TotalOverflow` của phần cộng
    /// overhead cũng là tràn tổng nên mang R-0110.
    pub fn code_number(&self) -> Option<u16> {
        match &self.kind {
            ResourceErrorKind::InsufficientTotal { .. } => {
                Some(crate::codes::consts::R_0111.number())
            }
            ResourceErrorKind::InsufficientContiguous { .. } => {
                Some(crate::codes::consts::R_0112.number())
            }
            ResourceErrorKind::Query(QueryError::OutOfProcessResources { .. }) => {
                Some(crate::codes::consts::R_0111.number())
            }
            ResourceErrorKind::Query(QueryError::Unavailable { .. }) => {
                Some(crate::codes::consts::N_0040.number())
            }
            ResourceErrorKind::Budget(e) => e.code_number(),
            ResourceErrorKind::TotalOverflow { .. } => Some(crate::codes::consts::R_0110.number()),
        }
    }

    pub fn headline(&self) -> String {
        match &self.kind {
            ResourceErrorKind::InsufficientTotal {
                needed_bytes,
                free_bytes,
            } => format!(
                "not enough free memory at session start: needs {needed_bytes} bytes, free is {free_bytes} bytes"
            ),
            ResourceErrorKind::InsufficientContiguous {
                needed_block_bytes,
                largest_contiguous_bytes,
            } => format!(
                "no contiguous block large enough: needs {needed_block_bytes} bytes, largest contiguous is {largest_contiguous_bytes} bytes"
            ),
            ResourceErrorKind::Query(e) => e.to_string(),
            ResourceErrorKind::Budget(e) => e.to_string(),
            ResourceErrorKind::TotalOverflow { field } => {
                format!("resource total overflows computing {field}")
            }
        }
    }

    pub fn diagnostic(
        &self,
        blocks: &RegionBlocks,
        at_label: &str,
    ) -> Option<crate::diag::Diagnostic> {
        let number = self.code_number()?;
        let (responsibility, phase) = match &self.kind {
            ResourceErrorKind::Query(QueryError::Unavailable { .. }) => (
                crate::diag::Responsibility::Unsupported,
                crate::diag::Phase::Runtime,
            ),
            _ => (
                crate::diag::Responsibility::Hardware,
                crate::diag::Phase::Runtime,
            ),
        };
        let prefix = match &self.kind {
            ResourceErrorKind::Query(QueryError::Unavailable { .. }) => crate::diag::Prefix::N,
            _ => crate::diag::Prefix::R,
        };
        let code = crate::codes::Code::new(prefix, number)?;
        Some(
            crate::diag::Diagnostic::new(code, responsibility, phase, self.headline())
                .with_field("origin", blocks.origin_summary())
                .with_field("at", at_label),
        )
    }
}

impl fmt::Display for ResourceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.headline())
    }
}

impl std::error::Error for ResourceError {}

impl From<QueryError> for ResourceError {
    fn from(error: QueryError) -> Self {
        ResourceError {
            kind: ResourceErrorKind::Query(error),
        }
    }
}

impl From<BudgetError> for ResourceError {
    fn from(error: BudgetError) -> Self {
        ResourceError {
            kind: ResourceErrorKind::Budget(error),
        }
    }
}

fn largest_block(blocks: &RegionBlocks) -> u64 {
    [
        blocks.weights_bytes,
        blocks.grads_bytes,
        blocks.optimizer_state_bytes,
        blocks.staging_bytes,
        blocks.step_bytes,
        blocks.scratch_bytes,
        blocks.paged_metadata_bytes,
        blocks.paged_pool_bytes,
    ]
    .into_iter()
    .max()
    .unwrap_or(0)
}

/// Kiểm tài nguyên thật một lần: kiểm tổng kế hoạch trước khi chạm backend,
/// rồi query đúng một lần khi tổng hợp lệ, so tổng rồi so khối liền.
pub fn check_resources(
    backend: &dyn MemoryQuery,
    blocks: &RegionBlocks,
    fixed_overhead_bytes: u64,
) -> Result<(), ResourceError> {
    let planned_total = blocks.total().map_err(ResourceError::from)?;
    let memory = backend.query_memory()?;
    let needed_total = planned_total
        .checked_add(fixed_overhead_bytes)
        .ok_or(ResourceError {
            kind: ResourceErrorKind::TotalOverflow {
                field: "fixed overhead",
            },
        })?;
    if needed_total > memory.free_bytes {
        return Err(ResourceError {
            kind: ResourceErrorKind::InsufficientTotal {
                needed_bytes: needed_total,
                free_bytes: memory.free_bytes,
            },
        });
    }
    // Overhead là phần cộng thẳng vào tổng (M-8), không phải một khối giữ chỗ
    // riêng nên không so riêng với khối liền; cần khối liền lớn nhất trong kế hoạch.
    let needed = largest_block(blocks);
    if needed > memory.largest_contiguous() {
        return Err(ResourceError {
            kind: ResourceErrorKind::InsufficientContiguous {
                needed_block_bytes: needed,
                largest_contiguous_bytes: memory.largest_contiguous(),
            },
        });
    }
    Ok(())
}

/// Tiện ích với overhead mặc định của backend CPU/OpenBLAS (M-8).
pub fn check_resources_cpu(
    backend: &dyn MemoryQuery,
    blocks: &RegionBlocks,
) -> Result<(), ResourceError> {
    check_resources(backend, blocks, CPU_FIXED_OVERHEAD_BYTES)
}

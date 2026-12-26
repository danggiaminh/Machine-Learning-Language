//! Budget checker lúc biên dịch.
//!
//! Áp bảng ngân sách toàn bộ và phát chẩn đoán R-0110.
//! Kiểm này độc lập với planner: chỉ cộng các khối đã khai báo của
//! một `SessionPlan` rồi so với `budget` trong `PlanConfig`. Tổng kế hoạch
//! gồm sáu khối giữ chỗ lúc bắt đầu session (weights, grads, optimizer state,
//! staging, step, scratch) cộng metadata của pool trang
//! (metadata tính vào ngân sách, kiểm trước khi resize).
//!
//! Kiểm tài nguyên thật lúc mở session (R-0111/R-0112, `MemoryQuery`) thuộc
//! `resource.rs`, không làm ở đây.

use crate::dtype::DType;
use crate::plan::planner::StepPlan;
use crate::plan::types::{AlignmentError, PlanConfig};
use std::fmt;

/// Kích thước từng khối của kế hoạch một session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RegionBlocks {
    pub weights_bytes: u64,
    pub grads_bytes: u64,
    pub optimizer_state_bytes: u64,
    pub staging_bytes: u64,
    /// Đỉnh vùng step do planner tính (`S_step`), đã làm tròn căn lề.
    pub step_bytes: u64,
    pub scratch_bytes: u64,
    /// Metadata pool trang (tag/free list/bảng trang…), tính vào ngân sách.
    pub paged_metadata_bytes: u64,
    /// Dữ liệu pool trang của infer (ví dụ 536,870,912 B); tách khỏi
    /// metadata để không cộng đôi/thiếu.
    pub paged_pool_bytes: u64,
}

impl RegionBlocks {
    /// Dựng từ một `StepPlan` cộng các khối session còn lại do caller khai trong
    /// chính cấu trúc này (khối step được lấy từ planner, không cộng copies rời).
    pub fn from_step_plan(step: &StepPlan, mut blocks: RegionBlocks) -> Self {
        blocks.step_bytes = step.s_step_bytes;
        blocks
    }

    /// Tổng kế hoạch, cộng checked; tràn thì lỗi cấu trúc, không wrap.
    pub fn total(&self) -> Result<u64, BudgetError> {
        let fields: [(u64, &str); 8] = [
            (self.weights_bytes, "weights"),
            (self.grads_bytes, "grads"),
            (self.optimizer_state_bytes, "optimizer state"),
            (self.staging_bytes, "staging"),
            (self.step_bytes, "step"),
            (self.scratch_bytes, "scratch"),
            (self.paged_metadata_bytes, "paged metadata"),
            (self.paged_pool_bytes, "paged pool"),
        ];
        let mut total = 0u64;
        for (value, name) in fields {
            total = total.checked_add(value).ok_or(BudgetError {
                kind: BudgetErrorKind::TotalOverflow { field: name },
            })?;
        }
        Ok(total)
    }

    /// Chuỗi origin theo mẫu (`origin: memory planner of core; ...`).
    /// Mẫu chỉ in năm khối của ngữ cảnh đó; các khối scratch/metadata/
    /// pool được thêm vào khi chúng khác 0, để vừa khớp mẫu ở train rỗng vừa
    /// không làm mất thông tin infer.
    pub fn origin_summary(&self) -> String {
        let mut out = format!(
            "memory planner of core; weights {}, grads {}, state {}, staging {}, step {}",
            group_thousands(self.weights_bytes),
            group_thousands(self.grads_bytes),
            group_thousands(self.optimizer_state_bytes),
            group_thousands(self.staging_bytes),
            group_thousands(self.step_bytes)
        );
        if self.scratch_bytes != 0 {
            out.push_str(&format!(
                ", scratch {}",
                group_thousands(self.scratch_bytes)
            ));
        }
        if self.paged_metadata_bytes != 0 {
            out.push_str(&format!(
                ", paged metadata {}",
                group_thousands(self.paged_metadata_bytes)
            ));
        }
        if self.paged_pool_bytes != 0 {
            out.push_str(&format!(
                ", paged pool {}",
                group_thousands(self.paged_pool_bytes)
            ));
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BudgetErrorKind {
    /// Tổng kế hoạch vượt budget khai báo (R-0110).
    ExceedsBudget {
        needed_bytes: u64,
        budget_bytes: u64,
    },
    /// Pool KV hay metadata của nó vượt `paged_budget` khai báo (R-0110).
    ExceedsPagedBudget {
        what: &'static str,
        needed_bytes: u64,
        budget_bytes: u64,
    },
    InvalidConfig {
        detail: String,
    },
    TotalOverflow {
        field: &'static str,
    },
    Alignment(AlignmentError),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetError {
    pub kind: BudgetErrorKind,
}

impl BudgetError {
    fn invalid(detail: impl Into<String>) -> Self {
        BudgetError {
            kind: BudgetErrorKind::InvalidConfig {
                detail: detail.into(),
            },
        }
    }
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            BudgetErrorKind::ExceedsBudget { .. } => {
                write!(f, "memory plan exceeds declared budget")
            }
            BudgetErrorKind::ExceedsPagedBudget {
                what,
                needed_bytes,
                budget_bytes,
            } => write!(
                f,
                "{what} needs {needed_bytes} bytes, paged_budget is {budget_bytes} bytes"
            ),
            BudgetErrorKind::InvalidConfig { detail } => write!(f, "invalid plan config: {detail}"),
            BudgetErrorKind::TotalOverflow { field } => {
                write!(f, "memory plan total overflows computing {field}")
            }
            BudgetErrorKind::Alignment(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for BudgetError {}

impl From<AlignmentError> for BudgetError {
    fn from(error: AlignmentError) -> Self {
        BudgetError {
            kind: BudgetErrorKind::Alignment(error),
        }
    }
}

impl From<&'static str> for BudgetError {
    fn from(detail: &'static str) -> Self {
        BudgetError::invalid(detail)
    }
}

/// Kiểm tổ hợp vô nghĩa của `PlanConfig` trước khi so ngân sách.
pub fn validate_plan_config(config: &PlanConfig) -> Result<(), BudgetError> {
    if config.memory_type_name.trim().is_empty() {
        return Err(BudgetError::invalid("memory_type_name must not be empty"));
    }
    if config.budget_bytes == 0 {
        return Err(BudgetError::invalid("budget must be greater than zero"));
    }
    if config.page_tokens == 0 {
        return Err(BudgetError::invalid(
            "page_tokens must be greater than zero",
        ));
    }
    if let Some(dtype) = config.autocast
        && !matches!(dtype, DType::BF16 | DType::F16)
    {
        return Err(BudgetError::invalid(format!(
            "autocast dtype {} is not supported; expected bf16 or f16",
            dtype.name()
        )));
    }
    if let Some(scale) = config.loss_scale
        && (!scale.is_finite() || scale <= 0.0)
    {
        return Err(BudgetError::invalid(format!(
            "loss_scale must be finite and greater than zero (found {scale})"
        )));
    }
    if let Some(max_sequences) = config.max_sequences {
        if max_sequences == 0 {
            return Err(BudgetError::invalid(
                "max_sequences must be greater than zero",
            ));
        }
        if config.paged_budget_bytes.is_none() {
            return Err(BudgetError::invalid("max_sequences requires paged_budget"));
        }
    }
    if let Some(paged) = config.paged_budget_bytes {
        if paged == 0 {
            return Err(BudgetError::invalid(
                "paged_budget must be greater than zero",
            ));
        }
        if paged > config.budget_bytes {
            return Err(BudgetError::invalid("paged_budget exceeds budget"));
        }
        if config.max_sequences.is_none() {
            return Err(BudgetError::invalid("paged budget requires max_sequences"));
        }
    }
    config.effective_alignment()?;
    Ok(())
}

/// Kiểm tổng kế hoạch so với budget đã khai báo.
pub fn check_budget(config: &PlanConfig, blocks: &RegionBlocks) -> Result<u64, BudgetError> {
    validate_plan_config(config)?;
    check_paged_pool_subbudget(config, blocks)?;
    let total = blocks.total()?;
    if total > config.budget_bytes {
        return Err(BudgetError {
            kind: BudgetErrorKind::ExceedsBudget {
                needed_bytes: total,
                budget_bytes: config.budget_bytes,
            },
        });
    }
    Ok(total)
}

fn check_paged_pool_subbudget(
    config: &PlanConfig,
    blocks: &RegionBlocks,
) -> Result<(), BudgetError> {
    if let Some(paged_budget) = config.paged_budget_bytes {
        if blocks.paged_pool_bytes > paged_budget {
            return Err(BudgetError {
                kind: BudgetErrorKind::ExceedsPagedBudget {
                    what: "the KV page pool",
                    needed_bytes: blocks.paged_pool_bytes,
                    budget_bytes: paged_budget,
                },
            });
        }
        if blocks.paged_metadata_bytes > paged_budget {
            return Err(BudgetError {
                kind: BudgetErrorKind::ExceedsPagedBudget {
                    what: "KV page metadata",
                    needed_bytes: blocks.paged_metadata_bytes,
                    budget_bytes: paged_budget,
                },
            });
        }
    }
    Ok(())
}

/// Kiểm tiện ích: validate config + cộng khối + so budget trong một lần gọi.
pub fn check_session_budget(
    config: &PlanConfig,
    blocks: &RegionBlocks,
) -> Result<u64, BudgetError> {
    check_budget(config, blocks)
}

impl BudgetError {
    /// Vượt ngân sách (kể cả tổng tràn u64) là R-0110. Cấu hình sai do tầng gọi
    /// đặt mã nên trả None.
    pub fn code_number(&self) -> Option<u16> {
        match &self.kind {
            BudgetErrorKind::ExceedsBudget { .. }
            | BudgetErrorKind::ExceedsPagedBudget { .. }
            | BudgetErrorKind::TotalOverflow { .. } => Some(crate::codes::consts::R_0110.number()),
            BudgetErrorKind::InvalidConfig { .. } | BudgetErrorKind::Alignment(_) => None,
        }
    }

    /// Chẩn đoán R-0110 kèm bảng chi tiết, chỉ cho `ExceedsBudget`: các kind khác
    /// không có đủ số byte cần và ngân sách của cả plan nên trả `None`.
    pub fn diagnostic(
        &self,
        config: &PlanConfig,
        blocks: &RegionBlocks,
        at_label: &str,
    ) -> Option<crate::diag::Diagnostic> {
        let (needed_bytes, budget_bytes) = match &self.kind {
            BudgetErrorKind::ExceedsBudget {
                needed_bytes,
                budget_bytes,
            } => (*needed_bytes, *budget_bytes),
            _ => return None,
        };
        Some(
            crate::diag::Diagnostic::new(
                crate::codes::consts::R_0110,
                crate::diag::Responsibility::Hardware,
                crate::diag::Phase::Compile,
                self.to_string(),
            )
            .with_field(
                "detail",
                format!(
                    "plan needs {} bytes ({}), budget is {} bytes ({}), over by {} bytes",
                    group_thousands(needed_bytes),
                    format_gib(needed_bytes),
                    group_thousands(budget_bytes),
                    format_gib(budget_bytes),
                    group_thousands(needed_bytes - budget_bytes)
                ),
            )
            .with_field("origin", blocks.origin_summary())
            .with_field("at", at_label)
            .with_field(
                "policy",
                format!(
                    "on_over_budget = fail (default of {})",
                    config.memory_type_name
                ),
            )
            .with_field(
                "action",
                format!(
                    "raise budget to at least {}",
                    format_gib_at_least(needed_bytes)
                ),
            ),
        )
    }
}

fn group_thousands(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Định dạng GiB ngắn cho diagnostic (mẫu in hai số thập phân).
pub fn format_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// Như [`format_gib`], nhưng làm tròn lên bậc 0,01 GiB để mức in ra luôn
/// không nhỏ hơn số byte thật (khớp `raise budget to at least`).
fn format_gib_at_least(bytes: u64) -> String {
    // ceil(bytes * 100 / 2^30) bằng số nguyên, không qua f64.
    let numerator = (bytes as u128).saturating_mul(100);
    let centi = numerator.div_ceil(1u128 << 30) as u64;
    format!("{}.{:02} GiB", centi / 100, centi % 100)
}

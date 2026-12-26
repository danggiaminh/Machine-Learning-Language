//! Kiểu hợp đồng cho planner/verifier/budget.
//!
//! Căn lề thực của planner là `max(alignment khai báo, backend_alignment)`,
//! cả hai phải là lũy thừa của 2; `alignment` bằng 0 hoặc
//! không phải lũy thừa của 2 là lỗi U. Mã lỗi alignment chưa được cấp
//! số riêng ngoài họ U-03xx của vùng, nên đợt này trả lỗi cấu trúc
//! `AlignmentError` (planner/verifier sau này ánh xạ sang Diagnostic).

use crate::dtype::DType;
use crate::lexer::Span;
use std::fmt;
use std::ops::Range;

pub const CPU_BACKEND_ALIGNMENT: u64 = 64;
pub const DEFAULT_DECLARED_ALIGNMENT: u64 = 256;
pub const WS_SLICE_ALIGNMENT: u64 = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlignmentError {
    pub declared: u64,
    pub backend: u64,
    pub span: Option<Span>,
}

impl fmt::Display for AlignmentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invalid alignment: declared={}, backend={} (both must be non-zero powers of two)",
            self.declared, self.backend
        )
    }
}

impl std::error::Error for AlignmentError {}

pub fn is_power_of_two_nonzero(value: u64) -> bool {
    value != 0 && value.is_power_of_two()
}

pub fn validate_alignment(declared: u64, backend: u64) -> Result<u64, AlignmentError> {
    if is_power_of_two_nonzero(declared) && is_power_of_two_nonzero(backend) {
        Ok(declared.max(backend))
    } else {
        Err(AlignmentError {
            declared,
            backend,
            span: None,
        })
    }
}

/// Đường kernel đã chốt lúc khởi động tiến trình, trước biên dịch .
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum KernelPath {
    Ref,
    Fast,
}

/// Chính sách vượt ngân sách : enum một giá trị, giữ chỗ cho hành vi sau.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OverBudgetPolicy {
    Fail,
}

/// Chính sách hết trang : enum một giá trị.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PagedFullPolicy {
    FailSequence,
}

/// Cách cấp trang cho sequence ; dùng lại nghĩa của `paged::Admission`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AdmissionPolicy {
    ReserveMax,
    OnDemand,
}

/// Đường kernel của một matmul đã chốt một lần lúc lập kế hoạch (R01-C).
/// `Blas` là đường tham chiếu/cổng `Ref`; `Own`/`OwnBatched` chỉ suy khi
/// `KernelPath::Fast` được cấu hình (planner áp cổng ở `plan_step_calls`).
/// `OwnBatched` hiện dự phòng: planner chưa có tín hiệu số lát trong
/// `MatmulCallSpec` 2D nên chưa bao giờ chọn nó (xem `matmul_route`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatmulRoute {
    Blas,
    Own,
    OwnBatched,
}

/// Cấu hình bộ nhớ đã chốt theo (trường bắt buộc + mặc định tường minh).
/// Không còn `Eq` vì `loss_scale` mang `f64` (NaN không tự bằng nhau).
#[derive(Debug, Clone, PartialEq)]
pub struct PlanConfig {
    /// Tên kiểu cấu hình có hiệu lực, dùng trong chẩn đoán (ví dụ
    /// `TrainMemory`/`InferMemory` theo).
    pub memory_type_name: &'static str,
    pub budget_bytes: u64,
    pub paged_budget_bytes: Option<u64>,
    pub max_sequences: Option<u32>,
    pub page_tokens: u32,
    pub declared_alignment: u64,
    pub backend_alignment: u64,
    pub alignment_span: Option<Span>,
    pub debug_poison: bool,
    pub admission: AdmissionPolicy,
    pub on_paged_full: PagedFullPolicy,
    pub on_over_budget: OverBudgetPolicy,
    /// Chính sách autocast/mixed precision: `None` là tắt (mặc
    /// định ở mọi constructor); `Some(BF16)`/`Some(F16)` bật việc planner
    /// chèn cast quanh matmul về dtype đích đó. Giá trị khác bị
    /// `validate_plan_config` từ chối.
    pub autocast: Option<DType>,
    /// Phạm vi `op_index` mà `autocast` áp dụng: `None` (mặc định ở mọi
    /// constructor) là mọi matmul của plan; `Some(r)` chỉ matmul có
    /// `op_index` thuộc `r`, vì một plan gộp nhiều khối còn
    /// `memory.autocast` thuộc một khối . Phạm vi rỗng thì không
    /// matmul nào được cast. Không có hiệu lực khi `autocast` là `None`.
    pub autocast_ops: Option<Range<u32>>,
    /// Thang loss cho mixed precision: `None` là
    /// tắt (mặc định ở mọi constructor); `Some(v)` hợp lệ iff `v` hữu hạn
    /// và `v > 0` (`validate_plan_config` từ chối NaN/±∞/0/âm). Giá trị
    /// này không thuộc `StepPlan`: planner không mang nó, driver runtime
    /// dùng nó làm seed của chuỗi backward (nhân thang loss, xem CLI).
    pub loss_scale: Option<f64>,
    /// Giữ sống bản copy đầu vào của matmul (`BeforeMatmul`, tên
    /// `{call}:copy:a|b`, kể cả bản dùng chung giữa nhiều call) tới
    /// op_index lớn nhất của step, để kernel backward của matmul đọc lại
    /// chúng sau forward. `false` (mặc định ở mọi constructor): bản copy
    /// sống từ op_index nhỏ nhất tới op_index lớn nhất của các call đọc nó,
    /// và cờ không đổi byte nào của bố trí.
    pub retain_matmul_copies: bool,
}

impl PlanConfig {
    pub fn train(budget_bytes: u64) -> Self {
        PlanConfig {
            memory_type_name: "TrainMemory",
            budget_bytes,
            paged_budget_bytes: None,
            max_sequences: None,
            page_tokens: 16,
            declared_alignment: DEFAULT_DECLARED_ALIGNMENT,
            backend_alignment: CPU_BACKEND_ALIGNMENT,
            alignment_span: None,
            debug_poison: false,
            admission: AdmissionPolicy::ReserveMax,
            on_paged_full: PagedFullPolicy::FailSequence,
            on_over_budget: OverBudgetPolicy::Fail,
            autocast: None,
            autocast_ops: None,
            loss_scale: None,
            retain_matmul_copies: false,
        }
    }

    pub fn infer(budget_bytes: u64, paged_budget_bytes: u64, max_sequences: u32) -> Self {
        PlanConfig {
            memory_type_name: "InferMemory",
            budget_bytes,
            paged_budget_bytes: Some(paged_budget_bytes),
            max_sequences: Some(max_sequences),
            page_tokens: 16,
            declared_alignment: DEFAULT_DECLARED_ALIGNMENT,
            backend_alignment: CPU_BACKEND_ALIGNMENT,
            alignment_span: None,
            debug_poison: false,
            admission: AdmissionPolicy::ReserveMax,
            on_paged_full: PagedFullPolicy::FailSequence,
            on_over_budget: OverBudgetPolicy::Fail,
            autocast: None,
            autocast_ops: None,
            loss_scale: None,
            retain_matmul_copies: false,
        }
    }

    pub fn effective_alignment(&self) -> Result<u64, AlignmentError> {
        validate_alignment(self.declared_alignment, self.backend_alignment).map_err(|mut e| {
            e.span = self.alignment_span;
            e
        })
    }
}

/// Một lát workspace của `scratch` dành cho một luồng ( điều kiện 1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadWsSlice {
    pub thread_index: u32,
    pub offset_bytes: u64,
    pub size_bytes: u64,
}

/// Vùng trọng số đã đóng gói cho GEMM đường fast, thuộc vùng `session`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PackedWeightsRegion {
    pub offset_bytes: u64,
    pub size_bytes: u64,
}

/// Đầu vào đã chốt của một lần lập kế hoạch: cấu hình là đầu vào, không đọc
/// biến môi trường trong planner .
#[derive(Debug, Clone, PartialEq)]
pub struct SessionPlanInput {
    pub config: PlanConfig,
    pub kernel_path: KernelPath,
    pub thread_count: u32,
}

impl SessionPlanInput {
    pub fn ws_slice_count(&self) -> u32 {
        self.thread_count.max(1)
    }

    pub fn packed_weights_enabled(&self) -> bool {
        matches!(self.kernel_path, KernelPath::Fast)
    }
}

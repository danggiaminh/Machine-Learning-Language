//! Hợp đồng kế hoạch bộ nhớ.
//!
//! Gồm cấu hình bộ nhớ và cấu hình thực thi chốt trước biên
//! dịch (lát ws theo luồng; vùng trọng số đã đóng gói).
//! Module này chỉ định nghĩa kiểu và hàm
//! thuần; thuật toán planner thuộc `planner`, verifier thuộc `verifier`, budget
//! thuộc `budget` — không tính offset ở đây.

pub mod budget;
pub mod planner;
pub mod resource;
pub mod types;
pub mod verifier;

pub use budget::{
    BudgetError, BudgetErrorKind, RegionBlocks, check_budget, check_session_budget, format_gib,
    validate_plan_config,
};
pub use planner::{
    ArgmaxCallSpec, ArgmaxOperandSpec, BinaryCallSpec, BinaryOpKind, BinaryOperandSpec,
    CastCallSpec, CastOperandSpec, CompareCallSpec, CompareOpKind, CompareOperandSpec,
    CopyCallSpec, CopyDestLayout, CopyInsertion, CopyOperand, CopyOperandSpec, CopyTiming,
    CrossEntropyCallSpec, CrossEntropyOperandSpec, DenseAttnCallSpec, DenseAttnOperandSpec,
    EffectiveArgmax, EffectiveBinary, EffectiveCast, EffectiveCompare, EffectiveCopyCall,
    EffectiveCrossEntropy, EffectiveDenseAttn, EffectiveEmbedding, EffectiveMaskedFill,
    EffectiveMatmul, EffectiveNorm, EffectivePagedAttn, EffectivePagedKvWrite, EffectiveReduce,
    EffectiveRope, EffectiveSample, EffectiveScaleAxpy, EffectiveSoftmax, EffectiveTopk,
    EffectiveUnary, EmbeddingCallSpec, EmbeddingOperandSpec, MaskedFillCallSpec,
    MaskedFillOperandSpec, MatmulCallSpec, MatmulOperandSpec, NormCallSpec, NormKind,
    NormOperandSpec, PagedAttnCallSpec, PagedKvWriteCallSpec, PagedOperandSpec, PlanCalls,
    PlannedTensor, PlannerError, ReduceCallSpec, ReduceKind, ReduceOperandSpec, RopeCallSpec,
    RopeOperandSpec, SampleCallSpec, SampleOperandSpec, ScalarOperandSpec, ScaleAxpyCallSpec,
    ScaleAxpyKind, SoftmaxCallSpec, SoftmaxOperandSpec, StepPlan, TensorSpec, TopkCallSpec,
    TopkOperandSpec, UnaryCallSpec, UnaryOpKind, UnaryOperandSpec, build_backward_for_step,
    build_backward_for_step_typed, plan_step, plan_step_calls,
};
pub use planner::{LAYERNORM_MAX_D_F32, LAYERNORM_MAX_D_F64};
pub use resource::{
    CPU_FIXED_OVERHEAD_BYTES, DeviceMemory, MemoryQuery, QueryError, ResourceError,
    ResourceErrorKind, check_resources, check_resources_cpu,
};
pub use types::{
    AdmissionPolicy, AlignmentError, KernelPath, OverBudgetPolicy, PackedWeightsRegion,
    PagedFullPolicy, PlanConfig, SessionPlanInput, ThreadWsSlice, validate_alignment,
};
pub use verifier::{VerifyError, VerifyErrorKind, verify_or_err, verify_step};

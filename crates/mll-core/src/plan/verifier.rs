//! Verifier độc lập cho kế hoạch bước.
//!
//! Code riêng, không dùng chung thuật toán hay helper xếp đặt với planner.
//! Kiểm đúng pseudocode sau:
//!
//! - với mỗi chỉ số op `i`, lấy các tensor sống tại `i` (`def <= i <= last`),
//!   sắp theo offset, kiểm từng cặp kề: `offset(a) + size(a) > offset(b)` là
//!   ICE-0501;
//! - với mỗi tensor, kiểm `offset + size <= S_step` và offset chia hết cho
//!   căn lề thực của kế hoạch.
//!
//! Ngoài ba kiểm của pseudocode, verifier còn từ chối kế hoạch không tự
//! nhất quán mà planner không bao giờ sinh ra nhưng bản kế hoạch sửa tay có
//! thể có: trùng tên tensor, khoảng sống ngược, size đã làm tròn không khớp
//! `S_step`/căn lề, và tràn số khi cộng offset+size. Tensor 0-byte là hợp lệ
//! ở offset 0 (không chiếm byte) và không tạo chồng byte.

use crate::diag::{Diagnostic, Phase, Responsibility};
use crate::plan::planner::{
    CopyOperand, CopyTiming, EffectiveMatmul, PlannedTensor, ScaleAxpyKind, StepPlan,
};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerifyErrorKind {
    /// Hai tensor cùng sống chồng byte (kèm chỉ số op phát hiện).
    OverlappingLiveTensors {
        a: String,
        b: String,
        op_index: u32,
    },
    OffsetNotAligned {
        tensor: String,
        offset_bytes: u64,
        alignment_bytes: u64,
    },
    ExceedsStep {
        tensor: String,
        end_bytes: u64,
        s_step_bytes: u64,
    },
    SizeOverflow {
        tensor: String,
    },
    SizeNotRounded {
        tensor: String,
        size_bytes: u64,
        alignment_bytes: u64,
    },
    StepSizeMismatch {
        declared: u64,
        computed: u64,
    },
    InvalidLiveRange {
        tensor: String,
        def: u32,
        last: u32,
    },
    DuplicateTensor {
        name: String,
    },
    InvalidAlignment {
        alignment_bytes: u64,
    },
    /// Hai matmul cùng `call_id`.
    DuplicateMatmulCall {
        call_id: String,
    },
    /// Toán hạng hiệu dụng a, b hoặc out của matmul không có trong `plan.tensors`.
    UnknownMatmulTensor {
        call_id: String,
        tensor: String,
    },
    /// Toán hạng hiệu dụng của matmul không sống tại `op_index`.
    MatmulLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    /// `out` chồng byte với đầu vào `input` (a hoặc b), kể cả cùng tensor.
    MatmulOperandOverlap {
        call_id: String,
        input: String,
        out: String,
        op_index: u32,
    },
    /// Copy trong `plan.copies` trỏ tới `call_id` không có trong `plan.matmuls`.
    OrphanMatmulCopy {
        call_id: String,
        dest: String,
    },
    /// `source` hoặc `dest` của copy quanh matmul không có trong `plan.tensors`.
    UnknownMatmulCopyTensor {
        call_id: String,
        tensor: String,
    },
    /// `source` hoặc `dest` của copy không sống tại `op_index` của call sở hữu.
    MatmulCopyLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    /// `source` chồng byte `dest` của copy, kể cả cùng tensor.
    MatmulCopyOverlap {
        call_id: String,
        source: String,
        dest: String,
        op_index: u32,
    },
    /// Vai trò, thời điểm hoặc tên của copy không khớp toán hạng hiệu dụng
    /// của call sở hữu.
    MatmulCopyMismatch {
        call_id: String,
        operand: CopyOperand,
        timing: CopyTiming,
        source: String,
        dest: String,
    },
    /// Copy `BeforeMatmul` chạy cùng call `call_id`, nhưng matmul `reader`
    /// đọc `dest` trước đó theo thứ tự chạy.
    MatmulCopyOwnerNotEarliest {
        call_id: String,
        op_index: u32,
        dest: String,
        reader: String,
        reader_op_index: u32,
    },
    UnknownBinaryTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateBinaryCall {
        call_id: String,
    },
    BinaryOperandOverlap {
        call_id: String,
        a: String,
        b: String,
        op_index: u32,
    },
    BinaryLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownUnaryTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateUnaryCall {
        call_id: String,
    },
    UnaryOperandOverlap {
        call_id: String,
        x: String,
        out: String,
        op_index: u32,
    },
    UnaryLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownCompareTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateCompareCall {
        call_id: String,
    },
    CompareOperandOverlap {
        call_id: String,
        a: String,
        b: String,
        op_index: u32,
    },
    CompareLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownCastTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateCastCall {
        call_id: String,
    },
    CastOperandOverlap {
        call_id: String,
        x: String,
        out: String,
        op_index: u32,
    },
    CastLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownScaleAxpyTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateScaleAxpyCall {
        call_id: String,
    },
    ScaleAxpyOperandOverlap {
        call_id: String,
        x: String,
        out: String,
        kind: ScaleAxpyKind,
        op_index: u32,
    },
    ScaleAxpyLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownSoftmaxTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateSoftmaxCall {
        call_id: String,
    },
    SoftmaxOperandOverlap {
        call_id: String,
        x: String,
        out: String,
        op_index: u32,
    },
    SoftmaxLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownNormTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateNormCall {
        call_id: String,
    },
    NormOperandOverlap {
        call_id: String,
        input: String,
        out: String,
        op_index: u32,
    },
    NormLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownReduceTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateReduceCall {
        call_id: String,
    },
    ReduceOperandOverlap {
        call_id: String,
        x: String,
        out: String,
        op_index: u32,
    },
    ReduceLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownEmbeddingTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateEmbeddingCall {
        call_id: String,
    },
    EmbeddingOperandOverlap {
        call_id: String,
        input: String,
        out: String,
        op_index: u32,
    },
    EmbeddingLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownCrossEntropyTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateCrossEntropyCall {
        call_id: String,
    },
    CrossEntropyOperandOverlap {
        call_id: String,
        input: String,
        out: String,
        op_index: u32,
    },
    CrossEntropyLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownMaskedFillTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateMaskedFillCall {
        call_id: String,
    },
    MaskedFillOperandOverlap {
        call_id: String,
        input: String,
        out: String,
        op_index: u32,
    },
    MaskedFillLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownRopeTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateRopeCall {
        call_id: String,
    },
    RopeOperandOverlap {
        call_id: String,
        input: String,
        out: String,
        op_index: u32,
    },
    RopeLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownArgmaxTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateArgmaxCall {
        call_id: String,
    },
    ArgmaxOperandOverlap {
        call_id: String,
        x: String,
        out: String,
        op_index: u32,
    },
    ArgmaxLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownDenseAttnTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateDenseAttnCall {
        call_id: String,
    },
    DenseAttnOperandOverlap {
        call_id: String,
        input: String,
        out: String,
        op_index: u32,
    },
    DenseAttnLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownSampleTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateSampleCall {
        call_id: String,
    },
    SampleOperandOverlap {
        call_id: String,
        logits: String,
        out: String,
        op_index: u32,
    },
    SampleLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownCopyTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateCopyCall {
        call_id: String,
    },
    CopyOperandOverlap {
        call_id: String,
        src: String,
        out: String,
        op_index: u32,
    },
    CopyLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownTopkTensor {
        call_id: String,
        tensor: String,
    },
    DuplicateTopkCall {
        call_id: String,
    },
    TopkOperandOverlap {
        call_id: String,
        a: String,
        b: String,
        op_index: u32,
    },
    TopkLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownPagedAttnTensor {
        call_id: String,
        tensor: String,
    },
    DuplicatePagedAttnCall {
        call_id: String,
    },
    PagedAttnOperandOverlap {
        call_id: String,
        input: String,
        out: String,
        op_index: u32,
    },
    PagedAttnLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
    UnknownPagedKvWriteTensor {
        call_id: String,
        tensor: String,
    },
    DuplicatePagedKvWriteCall {
        call_id: String,
    },
    // Không có PagedKvWriteOperandOverlap: mọi operand arena của
    // paged_kv_write đều chỉ-đọc, và alias bị cấm duy nhất của kernel là
    // kv_cache (pool, không phải tensor arena trong StepPlan) giao với
    // input — xem `check_paged_kv_write_ops`.
    PagedKvWriteLiveRange {
        call_id: String,
        tensor: String,
        op_index: u32,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifyError {
    pub kind: VerifyErrorKind,
}

impl VerifyError {
    pub fn code_number(&self) -> u16 {
        crate::codes::consts::ICE_0501.number()
    }

    /// Thông điệp một dòng của lỗi. `match` ở đây liệt kê đủ biến thể và chỉ chọn
    /// nhóm; chuỗi nằm ở hàm của nhóm. Biến thể mới phải thêm ở cả hai nơi: trình
    /// biên dịch chỉ bắt được chỗ thiếu ở đây.
    pub fn headline(&self) -> String {
        match &self.kind {
            VerifyErrorKind::OverlappingLiveTensors { .. }
            | VerifyErrorKind::OffsetNotAligned { .. }
            | VerifyErrorKind::ExceedsStep { .. }
            | VerifyErrorKind::SizeOverflow { .. }
            | VerifyErrorKind::SizeNotRounded { .. }
            | VerifyErrorKind::StepSizeMismatch { .. }
            | VerifyErrorKind::InvalidLiveRange { .. }
            | VerifyErrorKind::DuplicateTensor { .. }
            | VerifyErrorKind::InvalidAlignment { .. } => self.headline_layout(),
            VerifyErrorKind::DuplicateMatmulCall { .. }
            | VerifyErrorKind::UnknownMatmulTensor { .. }
            | VerifyErrorKind::MatmulLiveRange { .. }
            | VerifyErrorKind::MatmulOperandOverlap { .. }
            | VerifyErrorKind::OrphanMatmulCopy { .. }
            | VerifyErrorKind::UnknownMatmulCopyTensor { .. }
            | VerifyErrorKind::MatmulCopyLiveRange { .. }
            | VerifyErrorKind::MatmulCopyOverlap { .. }
            | VerifyErrorKind::MatmulCopyMismatch { .. }
            | VerifyErrorKind::MatmulCopyOwnerNotEarliest { .. }
            | VerifyErrorKind::UnknownEmbeddingTensor { .. }
            | VerifyErrorKind::DuplicateEmbeddingCall { .. }
            | VerifyErrorKind::EmbeddingOperandOverlap { .. }
            | VerifyErrorKind::EmbeddingLiveRange { .. }
            | VerifyErrorKind::UnknownDenseAttnTensor { .. }
            | VerifyErrorKind::DuplicateDenseAttnCall { .. }
            | VerifyErrorKind::DenseAttnOperandOverlap { .. }
            | VerifyErrorKind::DenseAttnLiveRange { .. } => self.headline_matrix_ops(),
            VerifyErrorKind::UnknownBinaryTensor { .. }
            | VerifyErrorKind::DuplicateBinaryCall { .. }
            | VerifyErrorKind::BinaryOperandOverlap { .. }
            | VerifyErrorKind::BinaryLiveRange { .. }
            | VerifyErrorKind::UnknownUnaryTensor { .. }
            | VerifyErrorKind::DuplicateUnaryCall { .. }
            | VerifyErrorKind::UnaryOperandOverlap { .. }
            | VerifyErrorKind::UnaryLiveRange { .. }
            | VerifyErrorKind::UnknownCompareTensor { .. }
            | VerifyErrorKind::DuplicateCompareCall { .. }
            | VerifyErrorKind::CompareOperandOverlap { .. }
            | VerifyErrorKind::CompareLiveRange { .. }
            | VerifyErrorKind::UnknownCastTensor { .. }
            | VerifyErrorKind::DuplicateCastCall { .. }
            | VerifyErrorKind::CastOperandOverlap { .. }
            | VerifyErrorKind::CastLiveRange { .. } => self.headline_elementwise(),
            VerifyErrorKind::UnknownScaleAxpyTensor { .. }
            | VerifyErrorKind::DuplicateScaleAxpyCall { .. }
            | VerifyErrorKind::ScaleAxpyOperandOverlap { .. }
            | VerifyErrorKind::ScaleAxpyLiveRange { .. }
            | VerifyErrorKind::UnknownMaskedFillTensor { .. }
            | VerifyErrorKind::DuplicateMaskedFillCall { .. }
            | VerifyErrorKind::MaskedFillOperandOverlap { .. }
            | VerifyErrorKind::MaskedFillLiveRange { .. }
            | VerifyErrorKind::UnknownCopyTensor { .. }
            | VerifyErrorKind::DuplicateCopyCall { .. }
            | VerifyErrorKind::CopyOperandOverlap { .. }
            | VerifyErrorKind::CopyLiveRange { .. } => self.headline_constant_ops(),
            VerifyErrorKind::UnknownSoftmaxTensor { .. }
            | VerifyErrorKind::DuplicateSoftmaxCall { .. }
            | VerifyErrorKind::SoftmaxOperandOverlap { .. }
            | VerifyErrorKind::SoftmaxLiveRange { .. }
            | VerifyErrorKind::UnknownNormTensor { .. }
            | VerifyErrorKind::DuplicateNormCall { .. }
            | VerifyErrorKind::NormOperandOverlap { .. }
            | VerifyErrorKind::NormLiveRange { .. }
            | VerifyErrorKind::UnknownRopeTensor { .. }
            | VerifyErrorKind::DuplicateRopeCall { .. }
            | VerifyErrorKind::RopeOperandOverlap { .. }
            | VerifyErrorKind::RopeLiveRange { .. }
            | VerifyErrorKind::UnknownTopkTensor { .. }
            | VerifyErrorKind::DuplicateTopkCall { .. }
            | VerifyErrorKind::TopkOperandOverlap { .. }
            | VerifyErrorKind::TopkLiveRange { .. } => self.headline_last_dim(),
            VerifyErrorKind::UnknownReduceTensor { .. }
            | VerifyErrorKind::DuplicateReduceCall { .. }
            | VerifyErrorKind::ReduceOperandOverlap { .. }
            | VerifyErrorKind::ReduceLiveRange { .. }
            | VerifyErrorKind::UnknownCrossEntropyTensor { .. }
            | VerifyErrorKind::DuplicateCrossEntropyCall { .. }
            | VerifyErrorKind::CrossEntropyOperandOverlap { .. }
            | VerifyErrorKind::CrossEntropyLiveRange { .. }
            | VerifyErrorKind::UnknownArgmaxTensor { .. }
            | VerifyErrorKind::DuplicateArgmaxCall { .. }
            | VerifyErrorKind::ArgmaxOperandOverlap { .. }
            | VerifyErrorKind::ArgmaxLiveRange { .. }
            | VerifyErrorKind::UnknownSampleTensor { .. }
            | VerifyErrorKind::DuplicateSampleCall { .. }
            | VerifyErrorKind::SampleOperandOverlap { .. }
            | VerifyErrorKind::SampleLiveRange { .. } => self.headline_reduction(),
            VerifyErrorKind::UnknownPagedAttnTensor { .. }
            | VerifyErrorKind::DuplicatePagedAttnCall { .. }
            | VerifyErrorKind::PagedAttnOperandOverlap { .. }
            | VerifyErrorKind::PagedAttnLiveRange { .. }
            | VerifyErrorKind::UnknownPagedKvWriteTensor { .. }
            | VerifyErrorKind::DuplicatePagedKvWriteCall { .. }
            | VerifyErrorKind::PagedKvWriteLiveRange { .. } => self.headline_paged(),
        }
    }

    /// Xếp chỗ tensor trong bước: chồng byte, căn lề, size, khoảng sống và S_step.
    fn headline_layout(&self) -> String {
        match &self.kind {
            VerifyErrorKind::OverlappingLiveTensors { a, b, op_index } => {
                format!("tensors {a} and {b} overlap at op {op_index}")
            }
            VerifyErrorKind::OffsetNotAligned {
                tensor,
                offset_bytes,
                alignment_bytes,
            } => format!(
                "tensor {tensor} offset {offset_bytes} is not a multiple of alignment {alignment_bytes}"
            ),
            VerifyErrorKind::ExceedsStep {
                tensor,
                end_bytes,
                s_step_bytes,
            } => format!("tensor {tensor} ends at {end_bytes} beyond S_step {s_step_bytes}"),
            VerifyErrorKind::SizeOverflow { tensor } => {
                format!("tensor {tensor} size overflow")
            }
            VerifyErrorKind::SizeNotRounded {
                tensor,
                size_bytes,
                alignment_bytes,
            } => format!(
                "tensor {tensor} size {size_bytes} is not a multiple of alignment {alignment_bytes}"
            ),
            VerifyErrorKind::StepSizeMismatch { declared, computed } => {
                format!("declared S_step {declared} does not match computed {computed}")
            }
            VerifyErrorKind::InvalidLiveRange { tensor, def, last } => {
                format!("tensor {tensor} has invalid live range [{def}, {last}]")
            }
            VerifyErrorKind::DuplicateTensor { name } => {
                format!("duplicate tensor {name}")
            }
            VerifyErrorKind::InvalidAlignment { alignment_bytes } => {
                format!("invalid alignment {alignment_bytes}")
            }
            _ => unreachable!("kind outside this group: {:?}", self.kind),
        }
    }

    /// Matmul (kèm copy planner chèn quanh nó), embedding và dense attention.
    fn headline_matrix_ops(&self) -> String {
        match &self.kind {
            VerifyErrorKind::DuplicateMatmulCall { call_id } => {
                format!("duplicate matmul call {call_id}")
            }
            VerifyErrorKind::UnknownMatmulTensor { call_id, tensor } => {
                format!("matmul {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::MatmulLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("matmul {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::MatmulOperandOverlap {
                call_id,
                input,
                out,
                op_index,
            } => format!("matmul {call_id} operands {input} and {out} overlap at op {op_index}"),
            VerifyErrorKind::OrphanMatmulCopy { call_id, dest } => {
                format!("matmul copy into {dest} refers to unknown matmul call {call_id}")
            }
            VerifyErrorKind::UnknownMatmulCopyTensor { call_id, tensor } => {
                format!("matmul {call_id} copy refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::MatmulCopyLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("matmul {call_id} copy operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::MatmulCopyOverlap {
                call_id,
                source,
                dest,
                op_index,
            } => format!("matmul {call_id} copy {source} and {dest} overlap at op {op_index}"),
            VerifyErrorKind::MatmulCopyMismatch {
                call_id,
                operand,
                timing,
                source,
                dest,
            } => format!(
                "matmul {call_id} has mismatched copy {operand:?}/{timing:?} {source} -> {dest}"
            ),
            VerifyErrorKind::MatmulCopyOwnerNotEarliest {
                call_id,
                op_index: op,
                dest,
                reader,
                reader_op_index: reader_op,
            } => format!(
                "matmul {call_id} (op {op}) owns copy {dest}; {reader} reads it at op {reader_op}"
            ),
            VerifyErrorKind::UnknownEmbeddingTensor { call_id, tensor } => {
                format!("embedding {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateEmbeddingCall { call_id } => {
                format!("duplicate embedding call {call_id}")
            }
            VerifyErrorKind::EmbeddingOperandOverlap {
                call_id,
                input,
                out,
                op_index,
            } => format!("embedding {call_id} operands {input} and {out} overlap at op {op_index}"),
            VerifyErrorKind::EmbeddingLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("embedding {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownDenseAttnTensor { call_id, tensor } => {
                format!("dense_attention {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateDenseAttnCall { call_id } => {
                format!("duplicate dense_attention call {call_id}")
            }
            VerifyErrorKind::DenseAttnOperandOverlap {
                call_id,
                input,
                out,
                op_index,
            } => format!(
                "dense_attention {call_id} operands {input} and {out} overlap at op {op_index}"
            ),
            VerifyErrorKind::DenseAttnLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("dense_attention {call_id} operand {tensor} is not live at op {op_index}"),
            _ => unreachable!("kind outside this group: {:?}", self.kind),
        }
    }

    /// Binary, unary, so sánh và cast.
    fn headline_elementwise(&self) -> String {
        match &self.kind {
            VerifyErrorKind::UnknownBinaryTensor { call_id, tensor } => {
                format!("binary {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateBinaryCall { call_id } => {
                format!("duplicate binary call {call_id}")
            }
            VerifyErrorKind::BinaryOperandOverlap {
                call_id,
                a,
                b,
                op_index,
            } => format!("binary {call_id} operands {a} and {b} overlap at op {op_index}"),
            VerifyErrorKind::BinaryLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("binary {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownUnaryTensor { call_id, tensor } => {
                format!("unary {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateUnaryCall { call_id } => {
                format!("duplicate unary call {call_id}")
            }
            VerifyErrorKind::UnaryOperandOverlap {
                call_id,
                x,
                out,
                op_index,
            } => format!("unary {call_id} operands {x} and {out} overlap at op {op_index}"),
            VerifyErrorKind::UnaryLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("unary {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownCompareTensor { call_id, tensor } => {
                format!("compare {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateCompareCall { call_id } => {
                format!("duplicate compare call {call_id}")
            }
            VerifyErrorKind::CompareOperandOverlap {
                call_id,
                a,
                b,
                op_index,
            } => format!("compare {call_id} operands {a} and {b} overlap at op {op_index}"),
            VerifyErrorKind::CompareLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("compare {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownCastTensor { call_id, tensor } => {
                format!("cast {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateCastCall { call_id } => {
                format!("duplicate cast call {call_id}")
            }
            VerifyErrorKind::CastOperandOverlap {
                call_id,
                x,
                out,
                op_index,
            } => format!("cast {call_id} operands {x} and {out} overlap at op {op_index}"),
            VerifyErrorKind::CastLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("cast {call_id} operand {tensor} is not live at op {op_index}"),
            _ => unreachable!("kind outside this group: {:?}", self.kind),
        }
    }

    /// scale/axpy, masked_fill và copy.
    fn headline_constant_ops(&self) -> String {
        match &self.kind {
            VerifyErrorKind::UnknownScaleAxpyTensor { call_id, tensor } => {
                format!("scale/axpy {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateScaleAxpyCall { call_id } => {
                format!("duplicate scale/axpy call {call_id}")
            }
            VerifyErrorKind::ScaleAxpyOperandOverlap {
                call_id,
                x,
                out,
                kind,
                op_index,
            } => format!(
                "scale/axpy {:?} {call_id} operands {x} and {out} overlap at op {op_index}",
                kind
            ),
            VerifyErrorKind::ScaleAxpyLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("scale/axpy {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownMaskedFillTensor { call_id, tensor } => {
                format!("masked_fill {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateMaskedFillCall { call_id } => {
                format!("duplicate masked_fill call {call_id}")
            }
            VerifyErrorKind::MaskedFillOperandOverlap {
                call_id,
                input,
                out,
                op_index,
            } => {
                format!("masked_fill {call_id} operands {input} and {out} overlap at op {op_index}")
            }
            VerifyErrorKind::MaskedFillLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("masked_fill {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownCopyTensor { call_id, tensor } => {
                format!("copy {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateCopyCall { call_id } => {
                format!("duplicate copy call {call_id}")
            }
            VerifyErrorKind::CopyOperandOverlap {
                call_id,
                src,
                out,
                op_index,
            } => format!("copy {call_id} operands {src} and {out} overlap at op {op_index}"),
            VerifyErrorKind::CopyLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("copy {call_id} operand {tensor} is not live at op {op_index}"),
            _ => unreachable!("kind outside this group: {:?}", self.kind),
        }
    }

    /// Softmax, norm, rope và topk.
    fn headline_last_dim(&self) -> String {
        match &self.kind {
            VerifyErrorKind::UnknownSoftmaxTensor { call_id, tensor } => {
                format!("softmax {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateSoftmaxCall { call_id } => {
                format!("duplicate softmax call {call_id}")
            }
            VerifyErrorKind::SoftmaxOperandOverlap {
                call_id,
                x,
                out,
                op_index,
            } => format!("softmax {call_id} operands {x} and {out} overlap at op {op_index}"),
            VerifyErrorKind::SoftmaxLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("softmax {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownNormTensor { call_id, tensor } => {
                format!("norm {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateNormCall { call_id } => {
                format!("duplicate norm call {call_id}")
            }
            VerifyErrorKind::NormOperandOverlap {
                call_id,
                input,
                out,
                op_index,
            } => format!("norm {call_id} operands {input} and {out} overlap at op {op_index}"),
            VerifyErrorKind::NormLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("norm {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownRopeTensor { call_id, tensor } => {
                format!("rope {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateRopeCall { call_id } => {
                format!("duplicate rope call {call_id}")
            }
            VerifyErrorKind::RopeOperandOverlap {
                call_id,
                input,
                out,
                op_index,
            } => format!("rope {call_id} operands {input} and {out} overlap at op {op_index}"),
            VerifyErrorKind::RopeLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("rope {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownTopkTensor { call_id, tensor } => {
                format!("topk {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateTopkCall { call_id } => {
                format!("duplicate topk call {call_id}")
            }
            VerifyErrorKind::TopkOperandOverlap {
                call_id,
                a,
                b,
                op_index,
            } => format!("topk {call_id} operands {a} and {b} overlap at op {op_index}"),
            VerifyErrorKind::TopkLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("topk {call_id} operand {tensor} is not live at op {op_index}"),
            _ => unreachable!("kind outside this group: {:?}", self.kind),
        }
    }

    /// Reduce, cross entropy, argmax và sample.
    fn headline_reduction(&self) -> String {
        match &self.kind {
            VerifyErrorKind::UnknownReduceTensor { call_id, tensor } => {
                format!("reduce {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateReduceCall { call_id } => {
                format!("duplicate reduce call {call_id}")
            }
            VerifyErrorKind::ReduceOperandOverlap {
                call_id,
                x,
                out,
                op_index,
            } => format!("reduce {call_id} operands {x} and {out} overlap at op {op_index}"),
            VerifyErrorKind::ReduceLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("reduce {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownCrossEntropyTensor { call_id, tensor } => {
                format!("cross_entropy {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateCrossEntropyCall { call_id } => {
                format!("duplicate cross_entropy call {call_id}")
            }
            VerifyErrorKind::CrossEntropyOperandOverlap {
                call_id,
                input,
                out,
                op_index,
            } => format!(
                "cross_entropy {call_id} operands {input} and {out} overlap at op {op_index}"
            ),
            VerifyErrorKind::CrossEntropyLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("cross_entropy {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownArgmaxTensor { call_id, tensor } => {
                format!("argmax {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateArgmaxCall { call_id } => {
                format!("duplicate argmax call {call_id}")
            }
            VerifyErrorKind::ArgmaxOperandOverlap {
                call_id,
                x,
                out,
                op_index,
            } => format!("argmax {call_id} operands {x} and {out} overlap at op {op_index}"),
            VerifyErrorKind::ArgmaxLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("argmax {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownSampleTensor { call_id, tensor } => {
                format!("sample {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicateSampleCall { call_id } => {
                format!("duplicate sample call {call_id}")
            }
            VerifyErrorKind::SampleOperandOverlap {
                call_id,
                logits,
                out,
                op_index,
            } => format!("sample {call_id} operands {logits} and {out} overlap at op {op_index}"),
            VerifyErrorKind::SampleLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("sample {call_id} operand {tensor} is not live at op {op_index}"),
            _ => unreachable!("kind outside this group: {:?}", self.kind),
        }
    }

    /// Paged attention và paged KV write.
    fn headline_paged(&self) -> String {
        match &self.kind {
            VerifyErrorKind::UnknownPagedAttnTensor { call_id, tensor } => {
                format!("paged_attention {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicatePagedAttnCall { call_id } => {
                format!("duplicate paged_attention call {call_id}")
            }
            VerifyErrorKind::PagedAttnOperandOverlap {
                call_id,
                input,
                out,
                op_index,
            } => format!(
                "paged_attention {call_id} operands {input} and {out} overlap at op {op_index}"
            ),
            VerifyErrorKind::PagedAttnLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("paged_attention {call_id} operand {tensor} is not live at op {op_index}"),
            VerifyErrorKind::UnknownPagedKvWriteTensor { call_id, tensor } => {
                format!("paged_kv_write {call_id} refers to unknown tensor {tensor}")
            }
            VerifyErrorKind::DuplicatePagedKvWriteCall { call_id } => {
                format!("duplicate paged_kv_write call {call_id}")
            }
            VerifyErrorKind::PagedKvWriteLiveRange {
                call_id,
                tensor,
                op_index,
            } => format!("paged_kv_write {call_id} operand {tensor} is not live at op {op_index}"),
            _ => unreachable!("kind outside this group: {:?}", self.kind),
        }
    }

    pub fn diagnostic(&self) -> Diagnostic {
        let code = crate::codes::consts::ICE_0501;
        Diagnostic::new(
            code,
            Responsibility::Compiler,
            Phase::Compile,
            self.headline(),
        )
    }
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.headline())
    }
}

impl std::error::Error for VerifyError {}

fn checked_end(tensor: &PlannedTensor) -> Result<u64, VerifyError> {
    tensor
        .offset_bytes
        .checked_add(tensor.size_bytes)
        .ok_or_else(|| VerifyError {
            kind: VerifyErrorKind::SizeOverflow {
                tensor: tensor.name.clone(),
            },
        })
}

/// Thứ tự toàn phần của tập sống khi kiểm chồng byte.
///
/// Ba khoá đầu là khoá `sort_by` của bản lọc-theo-op cũ (offset tăng, size
/// giảm, tên tăng). Khoá cuối là chỉ số gốc tăng: bản cũ đưa vào sort ổn
/// định theo chỉ số tăng, nên các phần tử trùng ba khoá (chỉ xảy ra khi trùng
/// tên) giữ đúng thứ tự này.
fn live_order(tensors: &[PlannedTensor], i: usize, j: usize) -> Ordering {
    let (a, b) = (&tensors[i], &tensors[j]);
    a.offset_bytes
        .cmp(&b.offset_bytes)
        .then_with(|| b.size_bytes.cmp(&a.size_bytes))
        .then_with(|| a.name.cmp(&b.name))
        .then_with(|| i.cmp(&j))
}

/// Kiểm cặp kề của tập sống `live` (đã sắp theo `live_order`) tại `op`.
///
/// Trả `true` khi có đẩy lỗi. Thân vòng là nguyên văn bản lọc-theo-op cũ:
/// cùng `windows(2)`, cùng nhánh bỏ qua khi `checked_end` tràn, cùng thứ tự
/// đẩy lỗi.
fn push_live_overlaps(
    tensors: &[PlannedTensor],
    live: &[usize],
    op: u32,
    errors: &mut Vec<VerifyError>,
) -> bool {
    let before = errors.len();
    for pair in live.windows(2) {
        let (a, b) = (&tensors[pair[0]], &tensors[pair[1]]);
        let Ok(end) = checked_end(a) else { continue };
        if end > b.offset_bytes {
            errors.push(VerifyError {
                kind: VerifyErrorKind::OverlappingLiveTensors {
                    a: a.name.clone(),
                    b: b.name.clone(),
                    op_index: op,
                },
            });
        }
    }
    errors.len() != before
}

/// Kiểm từng tensor: trùng tên, khoảng sống ngược, offset và size theo căn lề,
/// `offset + size` không tràn và không vượt `s_step_bytes`. Căn lề 0 đã bị
/// `verify_step` loại trước khi gọi.
fn check_tensors(plan: &StepPlan, errors: &mut Vec<VerifyError>) {
    let alignment = plan.alignment_bytes;
    let mut seen: HashSet<&str> = HashSet::new();
    for tensor in &plan.tensors {
        if !seen.insert(tensor.name.as_str()) {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateTensor {
                    name: tensor.name.clone(),
                },
            });
        }
        if tensor.def > tensor.last {
            errors.push(VerifyError {
                kind: VerifyErrorKind::InvalidLiveRange {
                    tensor: tensor.name.clone(),
                    def: tensor.def,
                    last: tensor.last,
                },
            });
        }
        if tensor.offset_bytes % alignment != 0 {
            errors.push(VerifyError {
                kind: VerifyErrorKind::OffsetNotAligned {
                    tensor: tensor.name.clone(),
                    offset_bytes: tensor.offset_bytes,
                    alignment_bytes: alignment,
                },
            });
        }
        if tensor.size_bytes % alignment != 0 {
            errors.push(VerifyError {
                kind: VerifyErrorKind::SizeNotRounded {
                    tensor: tensor.name.clone(),
                    size_bytes: tensor.size_bytes,
                    alignment_bytes: alignment,
                },
            });
        }
        match checked_end(tensor) {
            Ok(end) => {
                if end > plan.s_step_bytes {
                    errors.push(VerifyError {
                        kind: VerifyErrorKind::ExceedsStep {
                            tensor: tensor.name.clone(),
                            end_bytes: end,
                            s_step_bytes: plan.s_step_bytes,
                        },
                    });
                }
            }
            Err(e) => errors.push(e),
        }
    }
}

/// S_step khai báo phải bằng đỉnh đã tính lại độc lập.
fn check_step_size(plan: &StepPlan, errors: &mut Vec<VerifyError>) {
    let mut computed_step = 0u64;
    for tensor in &plan.tensors {
        if let Ok(end) = checked_end(tensor) {
            computed_step = computed_step.max(end);
        }
    }
    if computed_step != plan.s_step_bytes {
        errors.push(VerifyError {
            kind: VerifyErrorKind::StepSizeMismatch {
                declared: plan.s_step_bytes,
                computed: computed_step,
            },
        });
    }
}

/// Kiểm chồng byte giữa các tensor cùng sống tại từng op (ICE-0501).
fn check_live_overlaps(plan: &StepPlan, errors: &mut Vec<VerifyError>) {
    if plan.tensors.is_empty() {
        return;
    }
    let tensors = plan.tensors.as_slice();
    let max_last = tensors.iter().map(|t| t.last).max().unwrap_or(0);
    // Quét sự kiện thay cho lọc toàn bộ `plan.tensors` ở từng op trong
    // 0..=max_last. Bản cũ, ở mỗi op: lọc theo chỉ số tăng các tensor
    // có def <= op <= last, bỏ size 0, `sort_by` ổn định theo (offset
    // tăng, size giảm, tên tăng), rồi kiểm cặp kề. Lập luận tương đương:
    // (1) Chỉ tensor có size > 0 và def <= last từng vào tập đó (tensor
    //     0-byte không chiếm byte; def > last thì không op nào sống);
    //     `starts`/`ends` là đúng các tensor ấy, sắp theo def/last.
    // (2) Tập sống chỉ đổi ở op == def (thêm) và op == last + 1 (bớt;
    //     tính bằng u64 vì last có thể là u32::MAX). Giữa hai vị trí sự
    //     kiện liên tiếp mọi op có cùng tập; op ngoài mọi đoạn có tập
    //     rỗng nên bản cũ không đẩy lỗi ở đó.
    // (3) `live` luôn sắp theo `live_order` (ba khoá trên rồi chỉ số gốc
    //     tăng); đó là đúng dãy sort ổn định của bản cũ trả về, kể cả khi
    //     trùng khoá, vì thứ tự này toàn phần.
    // (4) `push_live_overlaps` là nguyên văn phần kiểm cũ và chỉ phụ thuộc
    //     dãy `live` (op chỉ là giá trị ghi vào lỗi). Trong một đoạn cùng
    //     tập: op đầu không đẩy lỗi thì mọi op sau cũng không, nên bỏ qua
    //     phần còn lại; op đầu có lỗi thì kiểm lại từng op như bản cũ.
    // (5) Thứ tự lỗi: op tăng, trong một op theo cặp kề, như bản cũ.
    let mut starts: Vec<usize> = (0..tensors.len())
        .filter(|&i| tensors[i].size_bytes > 0 && tensors[i].def <= tensors[i].last)
        .collect();
    let mut ends = starts.clone();
    starts.sort_unstable_by_key(|&i| tensors[i].def);
    ends.sort_unstable_by_key(|&i| tensors[i].last);
    // Vị trí sự kiện thêm/bớt của tensor i, theo u64 (last + 1 không tràn).
    let add_at = |i: usize| u64::from(tensors[i].def);
    let drop_at = |i: usize| u64::from(tensors[i].last) + 1;
    let next_event = |si: usize, ei: usize| {
        let next_add = starts.get(si).map(|&i| add_at(i));
        let next_drop = ends.get(ei).map(|&i| drop_at(i));
        next_add.into_iter().chain(next_drop).min()
    };
    let op_end = u64::from(max_last) + 1;
    let mut live: Vec<usize> = Vec::new();
    let (mut si, mut ei) = (0usize, 0usize);
    while let Some(pos) = next_event(si, ei) {
        if pos >= op_end {
            break;
        }
        let first_drop = ei;
        while ends.get(ei).is_some_and(|&i| drop_at(i) == pos) {
            ei += 1;
        }
        if ei != first_drop {
            // Bớt đúng các tensor có last + 1 == pos: tensor có
            // last + 1 < pos đã bị bớt ở vị trí sự kiện trước.
            live.retain(|&i| drop_at(i) > pos);
        }
        while let Some(&i) = starts.get(si).filter(|&&i| add_at(i) == pos) {
            let (Ok(at) | Err(at)) = live.binary_search_by(|&j| live_order(tensors, j, i));
            live.insert(at, i);
            si += 1;
        }
        // Đoạn [pos, segment_end) có cùng tập sống; segment_end <= op_end
        // nên mọi op trong đoạn <= max_last, `try_from` luôn đạt.
        let segment_end = next_event(si, ei).unwrap_or(op_end).min(op_end);
        for op in pos..segment_end {
            let Ok(op_index) = u32::try_from(op) else {
                break;
            };
            if !push_live_overlaps(tensors, &live, op_index, errors) {
                break;
            }
        }
    }
}

/// Matmul (v1, 2-D): loại op đầu tiên, mọi hàm kiểm sau đối chiếu id với
/// `plan.matmuls`. id duy nhất giữa các matmul. a/b/out hiệu
/// dụng (tên sau khi planner chèn copy) phải tồn tại. cả ba sống tại
/// op_index: toán hạng đã hết sống có thể đã bị tensor khác dùng lại byte
/// mà kiểm chồng toàn cục không thấy. khoảng byte của out không được
/// chồng lên a hay b khi cả hai phía có size > 0; out cùng tensor với a
/// hoặc b tính là chồng (`matmul.h`: out giao a hoặc b là
/// MLL_E_ALIAS). Size 0 không chồng, khớp kernel: M = 0 hoặc N = 0 cho out
/// rỗng và kernel trả OK ở bước 4 trước kiểm alias bước 6; K = 0 cho a/b
/// rỗng và `mll_ranges_overlap` coi khoảng rỗng không giao gì. a∩b được
/// phép, kể cả a == b (`x @ x`), vì cả hai chỉ đọc. Workspace nằm ở vùng
/// scratch, ngoài StepPlan; kiểm ws giao out/a/b do kernel đảm nhận.
fn check_matmuls(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let mut matmul_ids: HashSet<&str> = HashSet::new();
    for mm in &plan.matmuls {
        if !matmul_ids.insert(mm.call_id.as_str()) {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateMatmulCall {
                    call_id: mm.call_id.clone(),
                },
            });
        }
        let mut ta: Option<&PlannedTensor> = None;
        let mut tb: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        for (name, slot) in [(&mm.a, &mut ta), (&mm.b, &mut tb), (&mm.out, &mut tout)] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= mm.op_index && mm.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::MatmulLiveRange {
                                call_id: mm.call_id.clone(),
                                tensor: name.clone(),
                                op_index: mm.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownMatmulTensor {
                        call_id: mm.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        let Some(out_t) = tout else { continue };
        for (input_name, input_t) in [(&mm.a, ta), (&mm.b, tb)] {
            let Some(input_t) = input_t else { continue };
            if input_t.size_bytes == 0 || out_t.size_bytes == 0 {
                continue;
            }
            let same_tensor = input_name == &mm.out;
            let overlaps = match (checked_end(input_t), checked_end(out_t)) {
                (Ok(ein), Ok(eout)) => input_t.offset_bytes < eout && out_t.offset_bytes < ein,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::MatmulOperandOverlap {
                        call_id: mm.call_id.clone(),
                        input: input_name.clone(),
                        out: mm.out.clone(),
                        op_index: mm.op_index,
                    },
                });
            }
        }
    }
}

/// Copy do planner chèn quanh matmul (`plan.copies`; khác user op copy ở
/// `plan.copy_ops`). Runner chạy mỗi bản qua kernel cast cùng call sở hữu:
/// `BeforeMatmul` ngay trước, `AfterMatmul` ngay sau matmul đó; copy mồ
/// côi không bao giờ chạy. `call_id` phải trỏ tới một matmul có
/// thật. source/dest phải tồn tại và sống tại op_index của call đó.
/// khoảng byte của dest không được chồng source khi cả hai phía có
/// size > 0; source == dest cùng tensor tính là chồng (`cast.h`:
/// out giao in, kể cả trùng, là MLL_E_ALIAS; numel(out) = 0 trả OK ở bước
/// 3 trước kiểm alias bước 6 nên size 0 không chồng). vai trò khớp
/// toán hạng hiệu dụng: A/B đi với BeforeMatmul và dest là a/b của call,
/// Out đi với AfterMatmul và source là out của call. bản
/// BeforeMatmul phải chạy trước mọi matmul đọc dest (làm a hoặc b): call
/// sở hữu phải đứng đầu theo (op_index, vị trí trong `plan.matmuls`),
/// đúng thứ tự runner sắp ổn định theo op_index. Vì vậy bản dùng chung
/// phải thuộc call có op_index nhỏ nhất. Verifier không có
/// shape/dtype nên không kiểm lại kích thước copy (autocast đổi elem đích).
fn check_matmul_copies(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    // call_id -> (vị trí, matmul); trùng id giữ lần đầu (đã báo ở trên).
    let mut owners: HashMap<&str, (usize, &EffectiveMatmul)> = HashMap::new();
    // Tên tensor -> matmul đọc nó (làm a hoặc b) chạy đầu tiên:
    // (op_index, vị trí, call_id) nhỏ nhất. `pos` tăng dần nên khi hòa
    // op_index, call đứng trước được giữ.
    let mut first_reader: HashMap<&str, (u32, usize, &str)> = HashMap::new();
    for (pos, mm) in plan.matmuls.iter().enumerate() {
        owners.entry(mm.call_id.as_str()).or_insert((pos, mm));
        for name in [mm.a.as_str(), mm.b.as_str()] {
            let first = first_reader
                .entry(name)
                .or_insert((mm.op_index, pos, mm.call_id.as_str()));
            if mm.op_index < first.0 {
                *first = (mm.op_index, pos, mm.call_id.as_str());
            }
        }
    }
    for copy in &plan.copies {
        let owner = owners.get(copy.call_id.as_str()).copied();
        if owner.is_none() {
            errors.push(VerifyError {
                kind: VerifyErrorKind::OrphanMatmulCopy {
                    call_id: copy.call_id.clone(),
                    dest: copy.dest.clone(),
                },
            });
        }
        let mut tsrc: Option<&PlannedTensor> = None;
        let mut tdest: Option<&PlannedTensor> = None;
        for (name, slot) in [(&copy.source, &mut tsrc), (&copy.dest, &mut tdest)] {
            *slot = by_name.get(name.as_str()).copied();
            if slot.is_none() {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownMatmulCopyTensor {
                        call_id: copy.call_id.clone(),
                        tensor: name.clone(),
                    },
                });
            }
        }
        // Copy mồ côi: không có op_index để kiểm tiếp; runner không chạy nó.
        let Some((owner_pos, call)) = owner else {
            continue;
        };
        for (name, t) in [(&copy.source, tsrc), (&copy.dest, tdest)] {
            let Some(t) = t else { continue };
            if !(t.def <= call.op_index && call.op_index <= t.last) {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::MatmulCopyLiveRange {
                        call_id: copy.call_id.clone(),
                        tensor: name.clone(),
                        op_index: call.op_index,
                    },
                });
            }
        }
        if let (Some(src_t), Some(dest_t)) = (tsrc, tdest) {
            let sized = src_t.size_bytes > 0 && dest_t.size_bytes > 0;
            let same_tensor = copy.source == copy.dest;
            let overlaps = match (checked_end(src_t), checked_end(dest_t)) {
                (Ok(esrc), Ok(edest)) => src_t.offset_bytes < edest && dest_t.offset_bytes < esrc,
                _ => false,
            };
            if sized && (same_tensor || overlaps) {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::MatmulCopyOverlap {
                        call_id: copy.call_id.clone(),
                        source: copy.source.clone(),
                        dest: copy.dest.clone(),
                        op_index: call.op_index,
                    },
                });
            }
        }
        let role_ok = match (copy.operand, copy.timing) {
            (CopyOperand::A, CopyTiming::BeforeMatmul) => copy.dest == call.a,
            (CopyOperand::B, CopyTiming::BeforeMatmul) => copy.dest == call.b,
            (CopyOperand::Out, CopyTiming::AfterMatmul) => copy.source == call.out,
            _ => false,
        };
        if !role_ok {
            errors.push(VerifyError {
                kind: VerifyErrorKind::MatmulCopyMismatch {
                    call_id: copy.call_id.clone(),
                    operand: copy.operand,
                    timing: copy.timing,
                    source: copy.source.clone(),
                    dest: copy.dest.clone(),
                },
            });
        }
        // Chỉ bản BeforeMatmul ghi dest trước khi các call đọc nó.
        let earliest = first_reader.get(copy.dest.as_str()).copied();
        if let Some((reader_op, reader_pos, reader)) = earliest {
            let reader_first = (reader_op, reader_pos) < (call.op_index, owner_pos);
            if copy.timing == CopyTiming::BeforeMatmul && reader_first {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::MatmulCopyOwnerNotEarliest {
                        call_id: copy.call_id.clone(),
                        op_index: call.op_index,
                        dest: copy.dest.clone(),
                        reader: reader.to_string(),
                        reader_op_index: reader_op,
                    },
                });
            }
        }
    }
}

/// Binary elementwise (v1): id duy nhất và không va chạm matmul; cả ba
/// toán hạng phải tồn tại, cùng sống tại op_index, và các khoảng byte
/// [offset, offset+size) không chồng nhau (size 0 không chồng) — alias
/// out=a bị cấm vì kernel cấm ghi đè đầu vào đang đọc.
fn check_binary_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let mut matmul_ids: HashSet<&str> = HashSet::new();
    for m in &plan.matmuls {
        matmul_ids.insert(m.call_id.as_str());
    }
    let mut binary_ids: HashSet<&str> = HashSet::new();
    for bin in &plan.binary_ops {
        if !binary_ids.insert(bin.call_id.as_str()) || matmul_ids.contains(bin.call_id.as_str()) {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateBinaryCall {
                    call_id: bin.call_id.clone(),
                },
            });
        }
        let mut resolved: Vec<(&String, &PlannedTensor)> = Vec::new();
        for name in [&bin.a, &bin.b, &bin.out] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    resolved.push((name, t));
                    if !(t.def <= bin.op_index && bin.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::BinaryLiveRange {
                                call_id: bin.call_id.clone(),
                                tensor: name.clone(),
                                op_index: bin.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownBinaryTensor {
                        call_id: bin.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        for i in 0..resolved.len() {
            for j in (i + 1)..resolved.len() {
                let (na, ta) = resolved[i];
                let (nb, tb) = resolved[j];
                // a==b (cùng tensor, vd `c = a + a`) là hợp lệ theo kernel
                // binary.h: hai đầu vào được phép trùng nhau; chỉ out
                // chồng lên đầu vào mới bị cấm. Bỏ qua cặp (a,b) khi cùng
                // tên.
                if i == 0 && j == 1 && na == nb {
                    continue;
                }
                if ta.size_bytes == 0 || tb.size_bytes == 0 {
                    continue;
                }
                let (Ok(ea), Ok(eb)) = (checked_end(ta), checked_end(tb)) else {
                    continue;
                };
                if ta.offset_bytes < eb && tb.offset_bytes < ea {
                    errors.push(VerifyError {
                        kind: VerifyErrorKind::BinaryOperandOverlap {
                            call_id: bin.call_id.clone(),
                            a: na.clone(),
                            b: nb.clone(),
                            op_index: bin.op_index,
                        },
                    });
                }
            }
        }
    }
}

/// Unary elementwise (v1): id duy nhất và không va chạm matmul/binary;
/// cả x/out phải tồn tại, cùng sống tại op_index, và khoảng byte
/// [offset, offset+size) không chồng nhau khi cả hai size > 0 (size 0
/// không chồng; x==out cùng tensor tính là chồng vì kernel cấm ghi đè
/// đầu vào đang đọc).
fn check_unary_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let mut matmul_ids: HashSet<&str> = HashSet::new();
    for m in &plan.matmuls {
        matmul_ids.insert(m.call_id.as_str());
    }
    let mut binary_ids: HashSet<&str> = HashSet::new();
    for b in &plan.binary_ops {
        binary_ids.insert(b.call_id.as_str());
    }
    let mut unary_ids: HashSet<&str> = HashSet::new();
    for un in &plan.unary_ops {
        if !unary_ids.insert(un.call_id.as_str())
            || matmul_ids.contains(un.call_id.as_str())
            || binary_ids.contains(un.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateUnaryCall {
                    call_id: un.call_id.clone(),
                },
            });
        }
        let mut tx: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        for (name, slot) in [(&un.x, &mut tx), (&un.out, &mut tout)] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= un.op_index && un.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::UnaryLiveRange {
                                call_id: un.call_id.clone(),
                                tensor: name.clone(),
                                op_index: un.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownUnaryTensor {
                        call_id: un.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        if let (Some(x_t), Some(out_t)) = (tx, tout)
            && x_t.size_bytes > 0
            && out_t.size_bytes > 0
        {
            let same_tensor = un.x == un.out;
            let overlaps = match (checked_end(x_t), checked_end(out_t)) {
                (Ok(ex), Ok(eout)) => x_t.offset_bytes < eout && out_t.offset_bytes < ex,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::UnaryOperandOverlap {
                        call_id: un.call_id.clone(),
                        x: un.x.clone(),
                        out: un.out.clone(),
                        op_index: un.op_index,
                    },
                });
            }
        }
    }
}

/// Compare elementwise (v1): id duy nhất và không va chạm với mọi loại
/// call trước (matmul/binary/unary); a/b/out phải tồn tại và cùng sống
/// tại op_index; khoảng byte của out không được chồng lên a hay b khi
/// cả hai phía có size > 0 (a∩b được phép, kể cả a==b cùng tensor, vì
/// đầu vào chỉ đọc; out cùng tensor với đầu vào tính là chồng vì kernel
/// cấm ghi đè đầu vào đang đọc). Verifier không có dữ liệu shape nên
/// không kiểm lại broadcast/shape — kiểm tra shape là việc của planner.
fn check_compare_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let matmul_ids: HashSet<&str> = plan.matmuls.iter().map(|m| m.call_id.as_str()).collect();
    let binary_ids: HashSet<&str> = plan.binary_ops.iter().map(|b| b.call_id.as_str()).collect();
    let unary_ids: HashSet<&str> = plan.unary_ops.iter().map(|u| u.call_id.as_str()).collect();
    let mut compare_ids: HashSet<&str> = HashSet::new();
    for cmp in &plan.compare_ops {
        if !compare_ids.insert(cmp.call_id.as_str())
            || matmul_ids.contains(cmp.call_id.as_str())
            || binary_ids.contains(cmp.call_id.as_str())
            || unary_ids.contains(cmp.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateCompareCall {
                    call_id: cmp.call_id.clone(),
                },
            });
        }
        let mut ta: Option<&PlannedTensor> = None;
        let mut tb: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        for (name, slot) in [(&cmp.a, &mut ta), (&cmp.b, &mut tb), (&cmp.out, &mut tout)] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= cmp.op_index && cmp.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::CompareLiveRange {
                                call_id: cmp.call_id.clone(),
                                tensor: name.clone(),
                                op_index: cmp.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownCompareTensor {
                        call_id: cmp.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        for (input_name, input_t) in [(&cmp.a, ta), (&cmp.b, tb)] {
            let Some(input_t) = input_t else { continue };
            let Some(out_t) = tout else { continue };
            if input_t.size_bytes == 0 || out_t.size_bytes == 0 {
                continue;
            }
            let same_tensor = input_name == &cmp.out;
            let overlaps = match (checked_end(input_t), checked_end(out_t)) {
                (Ok(ein), Ok(eout)) => input_t.offset_bytes < eout && out_t.offset_bytes < ein,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::CompareOperandOverlap {
                        call_id: cmp.call_id.clone(),
                        a: input_name.clone(),
                        b: cmp.out.clone(),
                        op_index: cmp.op_index,
                    },
                });
            }
        }
    }
}

/// Cast elementwise (v1): id duy nhất và không va chạm với mọi loại
/// call trước (matmul/binary/unary/compare); cả x/out phải tồn tại,
/// cùng sống tại op_index, và khoảng byte [offset, offset+size) không
/// chồng nhau khi cả hai size > 0 (size 0 không chồng; x==out cùng
/// tensor tính là chồng vì kernel cấm ghi đè đầu vào đang đọc).
fn check_cast_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let matmul_ids: HashSet<&str> = plan.matmuls.iter().map(|m| m.call_id.as_str()).collect();
    let binary_ids: HashSet<&str> = plan.binary_ops.iter().map(|b| b.call_id.as_str()).collect();
    let unary_ids: HashSet<&str> = plan.unary_ops.iter().map(|u| u.call_id.as_str()).collect();
    let compare_ids: HashSet<&str> = plan
        .compare_ops
        .iter()
        .map(|c| c.call_id.as_str())
        .collect();
    let mut cast_ids: HashSet<&str> = HashSet::new();
    for cast in &plan.cast_ops {
        if !cast_ids.insert(cast.call_id.as_str())
            || matmul_ids.contains(cast.call_id.as_str())
            || binary_ids.contains(cast.call_id.as_str())
            || unary_ids.contains(cast.call_id.as_str())
            || compare_ids.contains(cast.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateCastCall {
                    call_id: cast.call_id.clone(),
                },
            });
        }
        let mut tx: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        for (name, slot) in [(&cast.x, &mut tx), (&cast.out, &mut tout)] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= cast.op_index && cast.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::CastLiveRange {
                                call_id: cast.call_id.clone(),
                                tensor: name.clone(),
                                op_index: cast.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownCastTensor {
                        call_id: cast.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        if let (Some(x_t), Some(out_t)) = (tx, tout)
            && x_t.size_bytes > 0
            && out_t.size_bytes > 0
        {
            let same_tensor = cast.x == cast.out;
            let overlaps = match (checked_end(x_t), checked_end(out_t)) {
                (Ok(ex), Ok(eout)) => x_t.offset_bytes < eout && out_t.offset_bytes < ex,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::CastOperandOverlap {
                        call_id: cast.call_id.clone(),
                        x: cast.x.clone(),
                        out: cast.out.clone(),
                        op_index: cast.op_index,
                    },
                });
            }
        }
    }
}

/// Scale/axpy scalar (v1): id duy nhất và không va chạm với mọi loại
/// call trước (matmul/binary/unary/compare/cast); cả x và y/out phải
/// tồn tại, cùng sống tại op_index, và khoảng byte
/// [offset, offset+size) không được chồng nhau khi cả hai size > 0
/// (size 0 không chồng). Với Scale, x∩out bị cấm vì kernel cấm ghi đè
/// đầu vào đang đọc; với Axpy, x∩y bị cấm (gồm cả x==y cùng tensor)
/// vì kernel forbids x∩y — y vs chính nó là inout hợp lệ nên cặp cần
/// kiểm duy nhất là (x, out) ở cả hai kind.
fn check_scale_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let matmul_ids: HashSet<&str> = plan.matmuls.iter().map(|m| m.call_id.as_str()).collect();
    let binary_ids: HashSet<&str> = plan.binary_ops.iter().map(|b| b.call_id.as_str()).collect();
    let unary_ids: HashSet<&str> = plan.unary_ops.iter().map(|u| u.call_id.as_str()).collect();
    let compare_ids: HashSet<&str> = plan
        .compare_ops
        .iter()
        .map(|c| c.call_id.as_str())
        .collect();
    let cast_ids: HashSet<&str> = plan.cast_ops.iter().map(|c| c.call_id.as_str()).collect();
    let mut scale_axpy_ids: HashSet<&str> = HashSet::new();
    for scalar in &plan.scale_ops {
        if !scale_axpy_ids.insert(scalar.call_id.as_str())
            || matmul_ids.contains(scalar.call_id.as_str())
            || binary_ids.contains(scalar.call_id.as_str())
            || unary_ids.contains(scalar.call_id.as_str())
            || compare_ids.contains(scalar.call_id.as_str())
            || cast_ids.contains(scalar.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateScaleAxpyCall {
                    call_id: scalar.call_id.clone(),
                },
            });
        }
        let mut tx: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        for (name, slot) in [(&scalar.x, &mut tx), (&scalar.out, &mut tout)] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= scalar.op_index && scalar.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::ScaleAxpyLiveRange {
                                call_id: scalar.call_id.clone(),
                                tensor: name.clone(),
                                op_index: scalar.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownScaleAxpyTensor {
                        call_id: scalar.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        if let (Some(x_t), Some(out_t)) = (tx, tout)
            && x_t.size_bytes > 0
            && out_t.size_bytes > 0
        {
            let same_tensor = scalar.x == scalar.out;
            let overlaps = match (checked_end(x_t), checked_end(out_t)) {
                (Ok(ex), Ok(eout)) => x_t.offset_bytes < eout && out_t.offset_bytes < ex,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::ScaleAxpyOperandOverlap {
                        call_id: scalar.call_id.clone(),
                        x: scalar.x.clone(),
                        out: scalar.out.clone(),
                        kind: scalar.kind,
                        op_index: scalar.op_index,
                    },
                });
            }
        }
    }
}

/// Softmax last-dim (v1): id duy nhất và không va chạm với mọi loại
/// call trước (matmul/binary/unary/compare/cast/scale); cả x/out phải
/// tồn tại, cùng sống tại op_index, và khoảng byte
/// [offset, offset+size) không được chồng nhau khi cả hai size > 0
/// (size 0 không chồng; x∩out bị cấm gồm cả x==out cùng tensor vì
/// kernel cấm alias đầu vào/đầu ra).
fn check_softmax_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let matmul_ids: HashSet<&str> = plan.matmuls.iter().map(|m| m.call_id.as_str()).collect();
    let binary_ids: HashSet<&str> = plan.binary_ops.iter().map(|b| b.call_id.as_str()).collect();
    let unary_ids: HashSet<&str> = plan.unary_ops.iter().map(|u| u.call_id.as_str()).collect();
    let compare_ids: HashSet<&str> = plan
        .compare_ops
        .iter()
        .map(|c| c.call_id.as_str())
        .collect();
    let cast_ids: HashSet<&str> = plan.cast_ops.iter().map(|c| c.call_id.as_str()).collect();
    let scale_ids: HashSet<&str> = plan.scale_ops.iter().map(|s| s.call_id.as_str()).collect();
    let mut softmax_ids: HashSet<&str> = HashSet::new();
    for softmax in &plan.softmax_ops {
        if !softmax_ids.insert(softmax.call_id.as_str())
            || matmul_ids.contains(softmax.call_id.as_str())
            || binary_ids.contains(softmax.call_id.as_str())
            || unary_ids.contains(softmax.call_id.as_str())
            || compare_ids.contains(softmax.call_id.as_str())
            || cast_ids.contains(softmax.call_id.as_str())
            || scale_ids.contains(softmax.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateSoftmaxCall {
                    call_id: softmax.call_id.clone(),
                },
            });
        }
        let mut tx: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        for (name, slot) in [(&softmax.x, &mut tx), (&softmax.out, &mut tout)] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= softmax.op_index && softmax.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::SoftmaxLiveRange {
                                call_id: softmax.call_id.clone(),
                                tensor: name.clone(),
                                op_index: softmax.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownSoftmaxTensor {
                        call_id: softmax.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        if let (Some(x_t), Some(out_t)) = (tx, tout)
            && x_t.size_bytes > 0
            && out_t.size_bytes > 0
        {
            let same_tensor = softmax.x == softmax.out;
            let overlaps = match (checked_end(x_t), checked_end(out_t)) {
                (Ok(ex), Ok(eout)) => x_t.offset_bytes < eout && out_t.offset_bytes < ex,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::SoftmaxOperandOverlap {
                        call_id: softmax.call_id.clone(),
                        x: softmax.x.clone(),
                        out: softmax.out.clone(),
                        op_index: softmax.op_index,
                    },
                });
            }
        }
    }
}

/// Norm (rmsnorm/layernorm) (v1): id duy nhất và không va chạm với mọi
/// loại call trước (matmul/binary/unary/compare/cast/scale/softmax);
/// cả x/weight/bias/out phải tồn tại, cùng sống tại op_index, và khoảng
/// byte của out không được chồng lên x, weight hay bias khi cả hai phía
/// có size > 0 (size 0 không chồng; out∩input bị cấm gồm cả cùng tensor
/// vì kernel cấm ghi đè đầu vào đang đọc). Các đầu vào chồng nhau lẫn
/// nhau (kể cả cùng một tensor) được phép vì chỉ đọc.
fn check_norm_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .collect();
    let mut norm_ids: HashSet<&str> = HashSet::new();
    for norm in &plan.norm_ops {
        if !norm_ids.insert(norm.call_id.as_str()) || prior_ids.contains(norm.call_id.as_str()) {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateNormCall {
                    call_id: norm.call_id.clone(),
                },
            });
        }
        let mut operands: Vec<(&String, Option<&PlannedTensor>)> =
            vec![(&norm.x, None), (&norm.weight, None)];
        if let Some(bias) = &norm.bias {
            operands.push((bias, None));
        }
        // out là toán hạng cuối cùng trong vec này.
        operands.push((&norm.out, None));
        for (name, slot) in operands.iter_mut() {
            let name: &String = name;
            let slot: &mut Option<&PlannedTensor> = slot;
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= norm.op_index && norm.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::NormLiveRange {
                                call_id: norm.call_id.clone(),
                                tensor: name.clone(),
                                op_index: norm.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownNormTensor {
                        call_id: norm.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        let Some(out_t) = operands.last().and_then(|(_, t)| *t) else {
            continue;
        };
        for (input_name, input_t) in operands[..operands.len() - 1].iter() {
            let Some(input_t) = input_t else { continue };
            if input_t.size_bytes == 0 || out_t.size_bytes == 0 {
                continue;
            }
            let same_tensor = *input_name == &norm.out;
            let overlaps = match (checked_end(input_t), checked_end(out_t)) {
                (Ok(ein), Ok(eout)) => input_t.offset_bytes < eout && out_t.offset_bytes < ein,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::NormOperandOverlap {
                        call_id: norm.call_id.clone(),
                        input: input_name.to_string(),
                        out: norm.out.clone(),
                        op_index: norm.op_index,
                    },
                });
            }
        }
    }
}

/// Reduce (sum/mean/max về scalar) (v1): id duy nhất và không va chạm
/// với mọi loại call trước (matmul/binary/unary/compare/cast/scale/
/// softmax/norm); cả x/out phải tồn tại, cùng sống tại op_index, và
/// khoảng byte [offset, offset+size) không được chồng nhau khi cả hai
/// phía có size > 0 (size 0 không chồng; x==out cùng tensor tính là
/// chồng vì kernel cấm ghi đè đầu vào đang đọc — scalar out luôn có
/// size 1 phần tử > 0 nên rule chỉ miễn trừ khi x size 0).
fn check_reduce_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .collect();
    let mut reduce_ids: HashSet<&str> = HashSet::new();
    for reduce in &plan.reduce_ops {
        if !reduce_ids.insert(reduce.call_id.as_str())
            || prior_ids.contains(reduce.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateReduceCall {
                    call_id: reduce.call_id.clone(),
                },
            });
        }
        let mut tx: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        for (name, slot) in [(&reduce.x, &mut tx), (&reduce.out, &mut tout)] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= reduce.op_index && reduce.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::ReduceLiveRange {
                                call_id: reduce.call_id.clone(),
                                tensor: name.clone(),
                                op_index: reduce.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownReduceTensor {
                        call_id: reduce.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        if let (Some(x_t), Some(out_t)) = (tx, tout)
            && x_t.size_bytes > 0
            && out_t.size_bytes > 0
        {
            let same_tensor = reduce.x == reduce.out;
            let overlaps = match (checked_end(x_t), checked_end(out_t)) {
                (Ok(ex), Ok(eout)) => x_t.offset_bytes < eout && out_t.offset_bytes < ex,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::ReduceOperandOverlap {
                        call_id: reduce.call_id.clone(),
                        x: reduce.x.clone(),
                        out: reduce.out.clone(),
                        op_index: reduce.op_index,
                    },
                });
            }
        }
    }
}

/// Embedding (v1): id duy nhất và không va chạm với mọi loại call
/// trước (matmul/binary/unary/compare/cast/scale/softmax/norm/reduce);
/// cả idx/weight/out phải tồn tại, cùng sống tại op_index, và khoảng
/// byte của out không được chồng lên idx hay weight khi cả hai phía có
/// size > 0 (size 0 không chồng; out∩input bị cấm gồm cả cùng tensor
/// vì kernel cấm ghi đè đầu vào đang đọc). idx∩weight được phép (kể cả
/// cùng một tensor) vì cả hai chỉ đọc: kernel đọc idx để tra bảng
/// weight, không ghi vào đầu nào.
fn check_embedding_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .chain(plan.reduce_ops.iter().map(|r| r.call_id.as_str()))
        .collect();
    let mut embedding_ids: HashSet<&str> = HashSet::new();
    for embedding in &plan.embedding_ops {
        if !embedding_ids.insert(embedding.call_id.as_str())
            || prior_ids.contains(embedding.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateEmbeddingCall {
                    call_id: embedding.call_id.clone(),
                },
            });
        }
        // out là toán hạng cuối cùng trong vec này.
        let mut operands: Vec<(&String, Option<&PlannedTensor>)> = vec![
            (&embedding.idx, None),
            (&embedding.weight, None),
            (&embedding.out, None),
        ];
        for (name, slot) in operands.iter_mut() {
            let name: &String = name;
            let slot: &mut Option<&PlannedTensor> = slot;
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= embedding.op_index && embedding.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::EmbeddingLiveRange {
                                call_id: embedding.call_id.clone(),
                                tensor: name.clone(),
                                op_index: embedding.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownEmbeddingTensor {
                        call_id: embedding.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        let Some(out_t) = operands.last().and_then(|(_, t)| *t) else {
            continue;
        };
        for (input_name, input_t) in operands[..operands.len() - 1].iter() {
            let Some(input_t) = input_t else { continue };
            if input_t.size_bytes == 0 || out_t.size_bytes == 0 {
                continue;
            }
            let same_tensor = *input_name == &embedding.out;
            let overlaps = match (checked_end(input_t), checked_end(out_t)) {
                (Ok(ein), Ok(eout)) => input_t.offset_bytes < eout && out_t.offset_bytes < ein,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::EmbeddingOperandOverlap {
                        call_id: embedding.call_id.clone(),
                        input: input_name.to_string(),
                        out: embedding.out.clone(),
                        op_index: embedding.op_index,
                    },
                });
            }
        }
    }
}

/// MaskedFill (v1): id duy nhất và không va chạm với mọi loại call
/// trước (matmul/binary/unary/compare/cast/scale/softmax/norm/reduce/
/// embedding); cả x/mask/out phải tồn tại, cùng sống tại op_index, và
/// khoảng byte của out không được chồng lên x hay mask khi cả hai phía
/// có size > 0 (size 0 không chồng; out∩input bị cấm gồm cả cùng tensor
/// vì kernel cấm ghi đè đầu vào đang đọc). x∩mask được phép (kể cả
/// cùng một tensor) vì cả hai chỉ đọc.
fn check_masked_fill_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .chain(plan.reduce_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.embedding_ops.iter().map(|e| e.call_id.as_str()))
        .collect();
    let mut masked_fill_ids: HashSet<&str> = HashSet::new();
    for masked_fill in &plan.masked_fill_ops {
        if !masked_fill_ids.insert(masked_fill.call_id.as_str())
            || prior_ids.contains(masked_fill.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateMaskedFillCall {
                    call_id: masked_fill.call_id.clone(),
                },
            });
        }
        // out là toán hạng cuối cùng trong vec này.
        let mut operands: Vec<(&String, Option<&PlannedTensor>)> = vec![
            (&masked_fill.x, None),
            (&masked_fill.mask, None),
            (&masked_fill.out, None),
        ];
        for (name, slot) in operands.iter_mut() {
            let name: &String = name;
            let slot: &mut Option<&PlannedTensor> = slot;
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= masked_fill.op_index && masked_fill.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::MaskedFillLiveRange {
                                call_id: masked_fill.call_id.clone(),
                                tensor: name.clone(),
                                op_index: masked_fill.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownMaskedFillTensor {
                        call_id: masked_fill.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        let Some(out_t) = operands.last().and_then(|(_, t)| *t) else {
            continue;
        };
        for (input_name, input_t) in operands[..operands.len() - 1].iter() {
            let Some(input_t) = input_t else { continue };
            if input_t.size_bytes == 0 || out_t.size_bytes == 0 {
                continue;
            }
            let same_tensor = *input_name == &masked_fill.out;
            let overlaps = match (checked_end(input_t), checked_end(out_t)) {
                (Ok(ein), Ok(eout)) => input_t.offset_bytes < eout && out_t.offset_bytes < ein,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::MaskedFillOperandOverlap {
                        call_id: masked_fill.call_id.clone(),
                        input: input_name.to_string(),
                        out: masked_fill.out.clone(),
                        op_index: masked_fill.op_index,
                    },
                });
            }
        }
    }
}

/// Rope (v1): id duy nhất và không va chạm với mọi loại call trước
/// (matmul/binary/unary/compare/cast/scale/softmax/norm/reduce/
/// embedding/masked_fill); cả x/cos/sin/out phải tồn tại, cùng sống
/// tại op_index, và khoảng byte của out không được chồng lên x, cos
/// hay sin khi cả hai phía có size > 0 (size 0 không chồng; out∩input
/// bị cấm gồm cả cùng tensor vì kernel cấm ghi đè đầu vào đang đọc).
/// Các đầu vào chồng nhau lẫn nhau (kể cả cùng một tensor) được phép
/// vì cả ba chỉ đọc.
fn check_rope_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .chain(plan.reduce_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.embedding_ops.iter().map(|e| e.call_id.as_str()))
        .chain(plan.masked_fill_ops.iter().map(|m| m.call_id.as_str()))
        .collect();
    let mut rope_ids: HashSet<&str> = HashSet::new();
    for rope in &plan.rope_ops {
        if !rope_ids.insert(rope.call_id.as_str()) || prior_ids.contains(rope.call_id.as_str()) {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateRopeCall {
                    call_id: rope.call_id.clone(),
                },
            });
        }
        // out là toán hạng cuối cùng trong vec này.
        let mut operands: Vec<(&String, Option<&PlannedTensor>)> = vec![
            (&rope.x, None),
            (&rope.cos, None),
            (&rope.sin, None),
            (&rope.out, None),
        ];
        for (name, slot) in operands.iter_mut() {
            let name: &String = name;
            let slot: &mut Option<&PlannedTensor> = slot;
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= rope.op_index && rope.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::RopeLiveRange {
                                call_id: rope.call_id.clone(),
                                tensor: name.clone(),
                                op_index: rope.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownRopeTensor {
                        call_id: rope.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        let Some(out_t) = operands.last().and_then(|(_, t)| *t) else {
            continue;
        };
        for (input_name, input_t) in operands[..operands.len() - 1].iter() {
            let Some(input_t) = input_t else { continue };
            if input_t.size_bytes == 0 || out_t.size_bytes == 0 {
                continue;
            }
            let same_tensor = *input_name == &rope.out;
            let overlaps = match (checked_end(input_t), checked_end(out_t)) {
                (Ok(ein), Ok(eout)) => input_t.offset_bytes < eout && out_t.offset_bytes < ein,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::RopeOperandOverlap {
                        call_id: rope.call_id.clone(),
                        input: input_name.to_string(),
                        out: rope.out.clone(),
                        op_index: rope.op_index,
                    },
                });
            }
        }
    }
}

/// Argmax (v1): id duy nhất và không va chạm với mọi loại call trước
/// (matmul/binary/unary/compare/cast/scale/softmax/norm/reduce/
/// embedding/masked_fill/rope); cả x/out phải tồn tại, cùng sống tại
/// op_index, và khoảng byte [offset, offset+size) không được chồng
/// nhau khi cả hai phía có size > 0 (size 0 không chồng; x==out cùng
/// tensor tính là chồng vì kernel cấm ghi đè đầu vào đang đọc —
/// scalar out luôn có size 1 phần tử > 0 nên rule chỉ miễn trừ khi x
/// size 0, khớp kernel trả E_INDEX cho x rỗng trước alias).
fn check_argmax_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .chain(plan.reduce_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.embedding_ops.iter().map(|e| e.call_id.as_str()))
        .chain(plan.masked_fill_ops.iter().map(|m| m.call_id.as_str()))
        .chain(plan.rope_ops.iter().map(|r| r.call_id.as_str()))
        .collect();
    let mut argmax_ids: HashSet<&str> = HashSet::new();
    for argmax in &plan.argmax_ops {
        if !argmax_ids.insert(argmax.call_id.as_str())
            || prior_ids.contains(argmax.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateArgmaxCall {
                    call_id: argmax.call_id.clone(),
                },
            });
        }
        let mut tx: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        for (name, slot) in [(&argmax.x, &mut tx), (&argmax.out, &mut tout)] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= argmax.op_index && argmax.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::ArgmaxLiveRange {
                                call_id: argmax.call_id.clone(),
                                tensor: name.clone(),
                                op_index: argmax.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownArgmaxTensor {
                        call_id: argmax.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        if let (Some(x_t), Some(out_t)) = (tx, tout)
            && x_t.size_bytes > 0
            && out_t.size_bytes > 0
        {
            let same_tensor = argmax.x == argmax.out;
            let overlaps = match (checked_end(x_t), checked_end(out_t)) {
                (Ok(ex), Ok(eout)) => x_t.offset_bytes < eout && out_t.offset_bytes < ex,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::ArgmaxOperandOverlap {
                        call_id: argmax.call_id.clone(),
                        x: argmax.x.clone(),
                        out: argmax.out.clone(),
                        op_index: argmax.op_index,
                    },
                });
            }
        }
    }
}

/// DenseAttention (v1, 2-D không batch): id duy nhất và không
/// va chạm với mọi loại call trước (matmul/binary/unary/compare/cast/
/// scale/softmax/norm/reduce/embedding/masked_fill/rope/argmax); cả
/// q/k/v/out phải tồn tại, cùng sống tại op_index, và khoảng byte của
/// out không được chồng lên q, k hay v khi cả hai phía có size > 0
/// (size 0 không chồng — gồm S==0 thì k/v size 0 không flag; out∩input
/// bị cấm gồm cả cùng tensor vì kernel cấm ghi đè đầu vào đang đọc).
/// Các đầu vào chồng nhau lẫn nhau (kể cả cùng một tensor) được phép
/// vì chỉ đọc. `scale` không được kiểm lại ở đây: verifier không biết
/// elem của lời gọi (`EffectiveDenseAttn` chỉ mang scale f64,
/// `PlannedTensor` chỉ mang size đã làm tròn) nên không phân biệt được
/// miễn trừ elem 8 — miền scale là việc của planner (mẫu scalar slice:
/// planner chặn alpha bằng ScaleAxpyShape, verifier không lặp).
fn check_dense_attn_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .chain(plan.reduce_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.embedding_ops.iter().map(|e| e.call_id.as_str()))
        .chain(plan.masked_fill_ops.iter().map(|m| m.call_id.as_str()))
        .chain(plan.rope_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.argmax_ops.iter().map(|a| a.call_id.as_str()))
        .collect();
    let mut dense_attn_ids: HashSet<&str> = HashSet::new();
    for dense_attn in &plan.dense_attn_ops {
        if !dense_attn_ids.insert(dense_attn.call_id.as_str())
            || prior_ids.contains(dense_attn.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateDenseAttnCall {
                    call_id: dense_attn.call_id.clone(),
                },
            });
        }
        // out là toán hạng cuối cùng trong vec này.
        let mut operands: Vec<(&String, Option<&PlannedTensor>)> = vec![
            (&dense_attn.q, None),
            (&dense_attn.k, None),
            (&dense_attn.v, None),
            (&dense_attn.out, None),
        ];
        for (name, slot) in operands.iter_mut() {
            let name: &String = name;
            let slot: &mut Option<&PlannedTensor> = slot;
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= dense_attn.op_index && dense_attn.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::DenseAttnLiveRange {
                                call_id: dense_attn.call_id.clone(),
                                tensor: name.clone(),
                                op_index: dense_attn.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownDenseAttnTensor {
                        call_id: dense_attn.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        let Some(out_t) = operands.last().and_then(|(_, t)| *t) else {
            continue;
        };
        for (input_name, input_t) in operands[..operands.len() - 1].iter() {
            let Some(input_t) = input_t else { continue };
            if input_t.size_bytes == 0 || out_t.size_bytes == 0 {
                continue;
            }
            let same_tensor = *input_name == &dense_attn.out;
            let overlaps = match (checked_end(input_t), checked_end(out_t)) {
                (Ok(ein), Ok(eout)) => input_t.offset_bytes < eout && out_t.offset_bytes < ein,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::DenseAttnOperandOverlap {
                        call_id: dense_attn.call_id.clone(),
                        input: input_name.to_string(),
                        out: dense_attn.out.clone(),
                        op_index: dense_attn.op_index,
                    },
                });
            }
        }
    }
}

/// Sample (v1, 2-D `[R,C] -> [R,1]`): id duy nhất và không va
/// chạm với mọi loại call trước (matmul/binary/unary/compare/cast/
/// scale/softmax/norm/reduce/embedding/masked_fill/rope/argmax/
/// dense_attn — đủ 15 loại tính cả sample-sample); cả logits/out phải
/// tồn tại, cùng sống tại op_index, và khoảng byte của out không được
/// chồng lên logits khi cả hai phía có size > 0 (size 0 không chồng —
/// gồm C==0 với R>0 thì logits size 0 không flag, khớp thứ tự kernel
/// E_INDEX bước 5b trước kiểm alias bước 9; out∩logits bị cấm gồm cả
/// cùng tensor vì kernel cấm ghi đè đầu vào đang đọc). Miền
/// temperature/top_k không được kiểm lại ở đây: verifier không có
/// thông tin elem của logits (`EffectiveSample` mang temperature/top_k
/// nhưng không mang elem, `PlannedTensor` chỉ mang size đã làm tròn)
/// nên không phân biệt được trần f32::MAX với miễn trừ elem 8 — miền
/// tham số là việc của planner (mẫu dense scale ở `check_dense_attn_ops`:
/// planner chặn scale bằng DenseAttnShape, verifier không lặp).
fn check_sample_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .chain(plan.reduce_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.embedding_ops.iter().map(|e| e.call_id.as_str()))
        .chain(plan.masked_fill_ops.iter().map(|m| m.call_id.as_str()))
        .chain(plan.rope_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.argmax_ops.iter().map(|a| a.call_id.as_str()))
        .chain(plan.dense_attn_ops.iter().map(|d| d.call_id.as_str()))
        .collect();
    let mut sample_ids: HashSet<&str> = HashSet::new();
    for sample in &plan.sample_ops {
        if !sample_ids.insert(sample.call_id.as_str())
            || prior_ids.contains(sample.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateSampleCall {
                    call_id: sample.call_id.clone(),
                },
            });
        }
        let mut tlogits: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        for (name, slot) in [(&sample.logits, &mut tlogits), (&sample.out, &mut tout)] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= sample.op_index && sample.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::SampleLiveRange {
                                call_id: sample.call_id.clone(),
                                tensor: name.clone(),
                                op_index: sample.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownSampleTensor {
                        call_id: sample.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        if let (Some(logits_t), Some(out_t)) = (tlogits, tout)
            && logits_t.size_bytes > 0
            && out_t.size_bytes > 0
        {
            let same_tensor = sample.logits == sample.out;
            let overlaps = match (checked_end(logits_t), checked_end(out_t)) {
                (Ok(elogits), Ok(eout)) => {
                    logits_t.offset_bytes < eout && out_t.offset_bytes < elogits
                }
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::SampleOperandOverlap {
                        call_id: sample.call_id.clone(),
                        logits: sample.logits.clone(),
                        out: sample.out.clone(),
                        op_index: sample.op_index,
                    },
                });
            }
        }
    }
}

/// Copy tường minh của user op (v1, 2-D `[R,C] -> [R,C]`): id duy
/// nhất và không va chạm với mọi loại call trước (matmul/binary/unary/
/// compare/cast/scale/softmax/norm/reduce/embedding/masked_fill/rope/
/// argmax/dense_attn/sample — đủ 16 loại tính cả copy-copy); cả src/out
/// phải tồn tại, cùng sống tại op_index, và khoảng byte của out không
/// được chồng lên src khi cả hai phía có size > 0 (size 0 không chồng —
/// kernel numel=0 trả OK trước kiểm alias, `copy.h` bước 4 trước bước
/// 7; out∩src bị cấm tuyệt đối gồm cả cùng tensor vì copy luôn ngoài
/// chỗ). Đây là user op `out = copy(src)`, khác hẳn các copy planner
/// chèn quanh matmul trong `plan.copies`.
fn check_copy_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .chain(plan.reduce_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.embedding_ops.iter().map(|e| e.call_id.as_str()))
        .chain(plan.masked_fill_ops.iter().map(|m| m.call_id.as_str()))
        .chain(plan.rope_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.argmax_ops.iter().map(|a| a.call_id.as_str()))
        .chain(plan.dense_attn_ops.iter().map(|d| d.call_id.as_str()))
        .chain(plan.sample_ops.iter().map(|s| s.call_id.as_str()))
        .collect();
    let mut copy_ids: HashSet<&str> = HashSet::new();
    for copy in &plan.copy_ops {
        if !copy_ids.insert(copy.call_id.as_str()) || prior_ids.contains(copy.call_id.as_str()) {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateCopyCall {
                    call_id: copy.call_id.clone(),
                },
            });
        }
        let mut tsrc: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        for (name, slot) in [(&copy.src, &mut tsrc), (&copy.out, &mut tout)] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= copy.op_index && copy.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::CopyLiveRange {
                                call_id: copy.call_id.clone(),
                                tensor: name.clone(),
                                op_index: copy.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownCopyTensor {
                        call_id: copy.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        if let (Some(src_t), Some(out_t)) = (tsrc, tout)
            && src_t.size_bytes > 0
            && out_t.size_bytes > 0
        {
            let same_tensor = copy.src == copy.out;
            let overlaps = match (checked_end(src_t), checked_end(out_t)) {
                (Ok(esrc), Ok(eout)) => src_t.offset_bytes < eout && out_t.offset_bytes < esrc,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::CopyOperandOverlap {
                        call_id: copy.call_id.clone(),
                        src: copy.src.clone(),
                        out: copy.out.clone(),
                        op_index: copy.op_index,
                    },
                });
            }
        }
    }
}

/// Topk (v1, 2-D `[R,C] -> [R,k]`): id duy nhất và không va chạm
/// với mọi loại call trước (matmul/binary/unary/compare/cast/scale/
/// softmax/norm/reduce/embedding/masked_fill/rope/argmax/dense_attn/
/// sample/copy — đủ 17 loại tính cả topk-topk); cả x/values/indices
/// phải tồn tại, cùng sống tại op_index, và ba cặp cấm
/// values∩x, values∩indices, indices∩x không được chồng byte khi cả
/// hai phía có size > 0 (tính theo `size_bytes` đã làm tròn như các lát
/// trước: k==0 cho values/indices size 0, R==0/C==0 cho x size 0 thì
/// không flag — khớp kernel trả OK trước kiểm alias khi output rỗng,
/// `select.h` bước 7 trước bước 10). Miền k không được kiểm lại ở đây:
/// verifier không có cols/elem (`EffectiveTopk` mang k nhưng không mang
/// hình dạng) nên miền tham số là việc của planner (mẫu dense scale:
/// planner chặn bằng DenseAttnShape, verifier không lặp); kernel vẫn
/// tự kiểm E_INDEX runtime khi không qua planner.
fn check_topk_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .chain(plan.reduce_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.embedding_ops.iter().map(|e| e.call_id.as_str()))
        .chain(plan.masked_fill_ops.iter().map(|m| m.call_id.as_str()))
        .chain(plan.rope_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.argmax_ops.iter().map(|a| a.call_id.as_str()))
        .chain(plan.dense_attn_ops.iter().map(|d| d.call_id.as_str()))
        .chain(plan.sample_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.copy_ops.iter().map(|c| c.call_id.as_str()))
        .collect();
    let mut topk_ids: HashSet<&str> = HashSet::new();
    for topk in &plan.topk_ops {
        if !topk_ids.insert(topk.call_id.as_str()) || prior_ids.contains(topk.call_id.as_str()) {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateTopkCall {
                    call_id: topk.call_id.clone(),
                },
            });
        }
        let mut tx: Option<&PlannedTensor> = None;
        let mut tvalues: Option<&PlannedTensor> = None;
        let mut tindices: Option<&PlannedTensor> = None;
        for (name, slot) in [
            (&topk.x, &mut tx),
            (&topk.values, &mut tvalues),
            (&topk.indices, &mut tindices),
        ] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= topk.op_index && topk.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::TopkLiveRange {
                                call_id: topk.call_id.clone(),
                                tensor: name.clone(),
                                op_index: topk.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownTopkTensor {
                        call_id: topk.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        // Ba cặp cấm theo thứ tự values∩x, values∩indices, indices∩x;
        // `a`/`b` là hai tên của cặp (mẫu binary). Cùng tensor vẫn flag
        // khi cả hai phía size > 0 vì kernel cấm output ghi đè x và hai
        // output dùng chung một bộ đệm ghi hai kiểu khác nhau.
        for (a_name, a_t, b_name, b_t) in [
            (&topk.values, tvalues, &topk.x, tx),
            (&topk.values, tvalues, &topk.indices, tindices),
            (&topk.indices, tindices, &topk.x, tx),
        ] {
            if let (Some(at), Some(bt)) = (a_t, b_t)
                && at.size_bytes > 0
                && bt.size_bytes > 0
            {
                let same_tensor = a_name == b_name;
                let overlaps = match (checked_end(at), checked_end(bt)) {
                    (Ok(ea), Ok(eb)) => at.offset_bytes < eb && bt.offset_bytes < ea,
                    _ => false,
                };
                if same_tensor || overlaps {
                    errors.push(VerifyError {
                        kind: VerifyErrorKind::TopkOperandOverlap {
                            call_id: topk.call_id.clone(),
                            a: a_name.clone(),
                            b: b_name.clone(),
                            op_index: topk.op_index,
                        },
                    });
                }
            }
        }
    }
}

/// PagedAttention (v1, 2-D `[N*Hq,D]`): id duy nhất và không va
/// chạm với mọi loại call trước (17 loại: matmul/binary/unary/compare/
/// cast/scale/softmax/norm/reduce/embedding/masked_fill/rope/argmax/
/// dense_attn/sample/copy/topk) cộng paged_kv_write (va chạm chéo
/// attn↔kv_write kiểm cả hai chiều ở verifier: hàm này đối chiếu
/// kvwrite ids và `check_paged_kv_write_ops` đối chiếu attn ids — đủ 19 loại tính
/// cả attn-attn); cả q/out/block_table/tok_seq/ctx_len phải tồn tại
/// và cùng sống tại op_index. Overlap theo đúng alias của kernel
/// (`paged_attention.h:105-107`): khoảng byte của `out` giao khoảng
/// của q, kv_cache, block_table, tok_seq hoặc ctx_len đều bị cấm
/// (kể cả trùng), còn các input được giao nhau (đều chỉ đọc: header
/// `:16-20` q/kv_cache/block_table/tok_seq/ctx_len chỉ đọc, out ghi).
/// `kv_cache` không phải tensor arena trong StepPlan (descriptor do
/// runner dựng từ pool) nên ở verifier chỉ còn bốn cặp arena
/// out∩q, out∩block_table, out∩tok_seq, out∩ctx_len; input-input tự
/// do. Cả hai phía size > 0 mới flag — khớp thứ tự kernel: numel(out)
/// == 0 trả OK ở bước 6 trước kiểm alias bước 9
/// (`paged_attention.h:139,147`). Verifier không kiểm lại
/// scale/h_q/h_kv/page_tokens/elem/shape: `EffectivePagedAttn` mang
/// tham số nhưng không mang elem/dims của operand, miền tham số là
/// việc của planner (mẫu dense scale).
fn check_paged_attn_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .chain(plan.reduce_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.embedding_ops.iter().map(|e| e.call_id.as_str()))
        .chain(plan.masked_fill_ops.iter().map(|m| m.call_id.as_str()))
        .chain(plan.rope_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.argmax_ops.iter().map(|a| a.call_id.as_str()))
        .chain(plan.dense_attn_ops.iter().map(|d| d.call_id.as_str()))
        .chain(plan.sample_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.copy_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.topk_ops.iter().map(|t| t.call_id.as_str()))
        .chain(plan.paged_kv_write_ops.iter().map(|k| k.call_id.as_str()))
        .collect();
    let mut paged_attn_ids: HashSet<&str> = HashSet::new();
    for attn in &plan.paged_attn_ops {
        if !paged_attn_ids.insert(attn.call_id.as_str())
            || prior_ids.contains(attn.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicatePagedAttnCall {
                    call_id: attn.call_id.clone(),
                },
            });
        }
        let mut tq: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        let mut tblock_table: Option<&PlannedTensor> = None;
        let mut ttok_seq: Option<&PlannedTensor> = None;
        let mut tctx_len: Option<&PlannedTensor> = None;
        for (name, slot) in [
            (&attn.q, &mut tq),
            (&attn.out, &mut tout),
            (&attn.block_table, &mut tblock_table),
            (&attn.tok_seq, &mut ttok_seq),
            (&attn.ctx_len, &mut tctx_len),
        ] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= attn.op_index && attn.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::PagedAttnLiveRange {
                                call_id: attn.call_id.clone(),
                                tensor: name.clone(),
                                op_index: attn.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownPagedAttnTensor {
                        call_id: attn.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        // Bốn cặp cấm duy nhất ở arena: out∩từng input (xem ghi chú
        // đầu hàm). Input-input không kiểm.
        let Some(out_t) = tout else { continue };
        for (input_name, input_t) in [
            (&attn.q, tq),
            (&attn.block_table, tblock_table),
            (&attn.tok_seq, ttok_seq),
            (&attn.ctx_len, tctx_len),
        ] {
            let Some(input_t) = input_t else { continue };
            if input_t.size_bytes == 0 || out_t.size_bytes == 0 {
                continue;
            }
            let same_tensor = input_name == &attn.out;
            let overlaps = match (checked_end(input_t), checked_end(out_t)) {
                (Ok(ein), Ok(eout)) => input_t.offset_bytes < eout && out_t.offset_bytes < ein,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::PagedAttnOperandOverlap {
                        call_id: attn.call_id.clone(),
                        input: input_name.clone(),
                        out: attn.out.clone(),
                        op_index: attn.op_index,
                    },
                });
            }
        }
    }
}

/// PagedKvWrite (v1, 2-D `[Ntok,D]`): id duy nhất và không va
/// chạm với mọi loại call trước (17 loại trước cộng paged_attention —
/// đủ 19 loại tính cả kvwrite-kvwrite; va chạm chéo với attn kiểm cả
/// hai chiều, xem `check_paged_attn_ops`); cả
/// k_new/v_new/block_table/tok_seq/tok_pos phải tồn tại và cùng sống
/// tại op_index. KHÔNG có kiểm overlap cho kvwrite, cố ý theo header:
/// `paged_kv_write.h:14-18` ghi kv_cache là inout còn
/// k_new/v_new/block_table/tok_seq/tok_pos đều chỉ đọc;
/// `paged_kv_write.h:60` cho mọi stride kể cả tự chồng ở các input
/// này (chỉ đọc); `paged_kv_write.h:63-65` chỉ cấm khoảng byte của
/// kv_cache giao với từng input và nói rõ "Các input được giao nhau
/// (đều chỉ đọc)". Trong StepPlan, kv_cache không phải tensor arena
/// (descriptor do runner dựng từ pool, alias vật lý với pool thuộc
/// `PoolMemory::check_call` X-0230 ở wrapper) nên không còn cặp
/// arena-arena nào bị cấm — vì vậy không tạo kind overlap cho
/// kvwrite và không chế thêm cấm chéo ngoài header. (Khác
/// paged_attention có arena out ghi nên out∩input bị cấm.) KvWrite
/// cũng không có liveness out vì không có arena out.
fn check_paged_kv_write_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let prior_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .chain(plan.reduce_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.embedding_ops.iter().map(|e| e.call_id.as_str()))
        .chain(plan.masked_fill_ops.iter().map(|m| m.call_id.as_str()))
        .chain(plan.rope_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.argmax_ops.iter().map(|a| a.call_id.as_str()))
        .chain(plan.dense_attn_ops.iter().map(|d| d.call_id.as_str()))
        .chain(plan.sample_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.copy_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.topk_ops.iter().map(|t| t.call_id.as_str()))
        .chain(plan.paged_attn_ops.iter().map(|a| a.call_id.as_str()))
        .collect();
    let mut paged_kv_write_ids: HashSet<&str> = HashSet::new();
    for kv_write in &plan.paged_kv_write_ops {
        if !paged_kv_write_ids.insert(kv_write.call_id.as_str())
            || prior_ids.contains(kv_write.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicatePagedKvWriteCall {
                    call_id: kv_write.call_id.clone(),
                },
            });
        }
        for name in [
            &kv_write.k_new,
            &kv_write.v_new,
            &kv_write.block_table,
            &kv_write.tok_seq,
            &kv_write.tok_pos,
        ] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    if !(t.def <= kv_write.op_index && kv_write.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::PagedKvWriteLiveRange {
                                call_id: kv_write.call_id.clone(),
                                tensor: name.clone(),
                                op_index: kv_write.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownPagedKvWriteTensor {
                        call_id: kv_write.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        // Không kiểm overlap: xem ghi chú đầu hàm (mọi operand
        // arena chỉ-đọc; cấm duy nhất là kv_cache∩input ở pool).
    }
}

/// CrossEntropy: id duy nhất và không va chạm với mọi loại call
/// khác (hàm chạy cuối nên đối chiếu đủ 19 loại kia: matmul/binary/unary/
/// compare/cast/scale/softmax/norm/reduce/embedding/masked_fill/rope/
/// argmax/dense_attn/sample/copy/topk/paged_attn/paged_kv_write); cả
/// logits/target/out phải tồn tại và cùng sống tại op_index. Overlap theo
/// đúng alias của kernel (`cross_entropy.h`, bước 7): khoảng byte của out
/// giao logits hoặc target bị cấm (kể cả cùng tensor) khi cả hai phía có
/// size > 0; logits∩target được phép vì cả hai chỉ đọc.
fn check_cross_entropy_ops(
    plan: &StepPlan,
    by_name: &HashMap<&str, &PlannedTensor>,
    errors: &mut Vec<VerifyError>,
) {
    let other_ids: HashSet<&str> = plan
        .matmuls
        .iter()
        .map(|m| m.call_id.as_str())
        .chain(plan.binary_ops.iter().map(|b| b.call_id.as_str()))
        .chain(plan.unary_ops.iter().map(|u| u.call_id.as_str()))
        .chain(plan.compare_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.cast_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.scale_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.softmax_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.norm_ops.iter().map(|n| n.call_id.as_str()))
        .chain(plan.reduce_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.embedding_ops.iter().map(|e| e.call_id.as_str()))
        .chain(plan.masked_fill_ops.iter().map(|m| m.call_id.as_str()))
        .chain(plan.rope_ops.iter().map(|r| r.call_id.as_str()))
        .chain(plan.argmax_ops.iter().map(|a| a.call_id.as_str()))
        .chain(plan.dense_attn_ops.iter().map(|d| d.call_id.as_str()))
        .chain(plan.sample_ops.iter().map(|s| s.call_id.as_str()))
        .chain(plan.copy_ops.iter().map(|c| c.call_id.as_str()))
        .chain(plan.topk_ops.iter().map(|t| t.call_id.as_str()))
        .chain(plan.paged_attn_ops.iter().map(|a| a.call_id.as_str()))
        .chain(plan.paged_kv_write_ops.iter().map(|k| k.call_id.as_str()))
        .collect();
    let mut cross_entropy_ids: HashSet<&str> = HashSet::new();
    for ce in &plan.cross_entropy_ops {
        if !cross_entropy_ids.insert(ce.call_id.as_str()) || other_ids.contains(ce.call_id.as_str())
        {
            errors.push(VerifyError {
                kind: VerifyErrorKind::DuplicateCrossEntropyCall {
                    call_id: ce.call_id.clone(),
                },
            });
        }
        let mut tlogits: Option<&PlannedTensor> = None;
        let mut ttarget: Option<&PlannedTensor> = None;
        let mut tout: Option<&PlannedTensor> = None;
        for (name, slot) in [
            (&ce.logits, &mut tlogits),
            (&ce.target, &mut ttarget),
            (&ce.out, &mut tout),
        ] {
            match by_name.get(name.as_str()) {
                Some(t) => {
                    *slot = Some(t);
                    if !(t.def <= ce.op_index && ce.op_index <= t.last) {
                        errors.push(VerifyError {
                            kind: VerifyErrorKind::CrossEntropyLiveRange {
                                call_id: ce.call_id.clone(),
                                tensor: name.clone(),
                                op_index: ce.op_index,
                            },
                        });
                    }
                }
                None => errors.push(VerifyError {
                    kind: VerifyErrorKind::UnknownCrossEntropyTensor {
                        call_id: ce.call_id.clone(),
                        tensor: name.clone(),
                    },
                }),
            }
        }
        // Hai cặp cấm: out∩logits, out∩target (xem ghi chú đầu hàm).
        let Some(out_t) = tout else { continue };
        for (input_name, input_t) in [(&ce.logits, tlogits), (&ce.target, ttarget)] {
            let Some(input_t) = input_t else { continue };
            if input_t.size_bytes == 0 || out_t.size_bytes == 0 {
                continue;
            }
            let same_tensor = input_name == &ce.out;
            let overlaps = match (checked_end(input_t), checked_end(out_t)) {
                (Ok(ein), Ok(eout)) => input_t.offset_bytes < eout && out_t.offset_bytes < ein,
                _ => false,
            };
            if same_tensor || overlaps {
                errors.push(VerifyError {
                    kind: VerifyErrorKind::CrossEntropyOperandOverlap {
                        call_id: ce.call_id.clone(),
                        input: input_name.clone(),
                        out: ce.out.clone(),
                        op_index: ce.op_index,
                    },
                });
            }
        }
    }
}

/// Kiểm độc lập một `StepPlan`; trả mọi lỗi phát hiện (rỗng = đạt).
///
/// Hợp đồng đọc trường: `PlannedTensor.size_bytes` là size đã làm tròn lên
/// bội căn lề (planner ghi vậy); size thô nằm ở `raw_size_bytes` và verifier
/// không đọc trường đó. `s_step_bytes` phải bằng đỉnh đã tính lại, không có
/// slack — điểm gọi khi biên dịch không cộng slack trước khi verify.
pub fn verify_step(plan: &StepPlan) -> Vec<VerifyError> {
    let mut errors = Vec::new();
    let alignment = plan.alignment_bytes;
    if alignment == 0 || !alignment.is_power_of_two() {
        errors.push(VerifyError {
            kind: VerifyErrorKind::InvalidAlignment {
                alignment_bytes: alignment,
            },
        });
        return errors;
    }

    // Thứ tự gọi các hàm kiểm chính là thứ tự lỗi trong Vec trả về; không đổi
    // chỗ khi thêm nhóm kiểm mới.
    check_tensors(plan, &mut errors);
    check_step_size(plan, &mut errors);
    check_live_overlaps(plan, &mut errors);

    // Map tên dùng chung cho mọi hàm kiểm lời gọi bên dưới: trước đây
    // mỗi khối dựng lại đúng map này từ `plan.tensors`, vốn không đổi trong
    // hàm. `collect` giữ phần tử sau cùng khi trùng tên, như từng bản dựng
    // riêng; các hàm kiểm chỉ tra `get`, không duyệt map.
    let by_name: HashMap<&str, &PlannedTensor> =
        plan.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    check_matmuls(plan, &by_name, &mut errors);
    check_matmul_copies(plan, &by_name, &mut errors);
    check_binary_ops(plan, &by_name, &mut errors);
    check_unary_ops(plan, &by_name, &mut errors);
    check_compare_ops(plan, &by_name, &mut errors);
    check_cast_ops(plan, &by_name, &mut errors);
    check_scale_ops(plan, &by_name, &mut errors);
    check_softmax_ops(plan, &by_name, &mut errors);
    check_norm_ops(plan, &by_name, &mut errors);
    check_reduce_ops(plan, &by_name, &mut errors);
    check_embedding_ops(plan, &by_name, &mut errors);
    check_masked_fill_ops(plan, &by_name, &mut errors);
    check_rope_ops(plan, &by_name, &mut errors);
    check_argmax_ops(plan, &by_name, &mut errors);
    check_dense_attn_ops(plan, &by_name, &mut errors);
    check_sample_ops(plan, &by_name, &mut errors);
    check_copy_ops(plan, &by_name, &mut errors);
    check_topk_ops(plan, &by_name, &mut errors);
    check_paged_attn_ops(plan, &by_name, &mut errors);
    check_paged_kv_write_ops(plan, &by_name, &mut errors);
    check_cross_entropy_ops(plan, &by_name, &mut errors);

    errors
}

/// Kiểm một kế hoạch; tiện ích gọi ở điểm biên dịch.
pub fn verify_or_err(plan: &StepPlan) -> Result<(), Vec<VerifyError>> {
    let errors = verify_step(plan);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors)
    }
}

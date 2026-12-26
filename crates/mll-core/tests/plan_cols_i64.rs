//! Planner với cols > i64::MAX (từ 2^63 trở lên) trên tensor zero-size
//! (rows = 0, size 0).
//!
//! Covers: mỗi op trong {binary, unary, compare, cast, scale_axpy, softmax,
//! norm, reduce, embedding, masked_fill, rope} bị từ chối bằng biến thể
//! `*Shape` của chính op (không wrap thành stride giả); masked_fill với mask
//! hàng broadcast [1, 2^63]; embedding có out dẫn xuất vượt i64 (stride âm
//! sau wrap); ca biên cols = i64::MAX vẫn được chấp nhận. Không chạy kernel
//! hay backend.

use mll_core::plan::{
    BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, CastCallSpec, CastOperandSpec,
    CompareCallSpec, CompareOpKind, CompareOperandSpec, EmbeddingCallSpec, EmbeddingOperandSpec,
    KernelPath, MaskedFillCallSpec, MaskedFillOperandSpec, NormCallSpec, NormKind, NormOperandSpec,
    PlanCalls, PlanConfig, PlannerError, ReduceCallSpec, ReduceKind, ReduceOperandSpec,
    RopeCallSpec, RopeOperandSpec, ScalarOperandSpec, ScaleAxpyCallSpec, ScaleAxpyKind,
    SessionPlanInput, SoftmaxCallSpec, SoftmaxOperandSpec, StepPlan, TensorSpec, UnaryCallSpec,
    UnaryOpKind, UnaryOperandSpec, plan_step_calls,
};

/// 2^63: cols vượt i64::MAX đúng một đơn vị lớn hơn.
const BEYOND: u64 = 1 << 63;

/// `cols as i64` với cols = 2^63 wrap thành i64::MIN (stride giả).
const BEYOND_STRIDE: i64 = i64::MIN;

fn input() -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    }
}

fn plan_with(tensors: &[TensorSpec], calls: PlanCalls<'_>) -> Result<StepPlan, PlannerError> {
    plan_step_calls(&input(), tensors, &calls)
}

/// Sinh hàm dựng toán hạng 2 chiều; mọi kiểu spec cùng bộ field.
macro_rules! operand_fn {
    ($name:ident, $ty:ident) => {
        fn $name(tensor: &str, rows: u64, cols: u64, stride0: i64, elem: u64) -> $ty {
            $ty {
                tensor: tensor.to_string(),
                rows,
                cols,
                stride0,
                stride1: 1,
                element_size_bytes: elem,
            }
        }
    };
}

operand_fn!(binary_operand, BinaryOperandSpec);
operand_fn!(unary_operand, UnaryOperandSpec);
operand_fn!(compare_operand, CompareOperandSpec);
operand_fn!(cast_operand, CastOperandSpec);
operand_fn!(scalar_operand, ScalarOperandSpec);
operand_fn!(softmax_operand, SoftmaxOperandSpec);
operand_fn!(norm_operand, NormOperandSpec);
operand_fn!(reduce_operand, ReduceOperandSpec);
operand_fn!(embedding_operand, EmbeddingOperandSpec);
operand_fn!(masked_fill_operand, MaskedFillOperandSpec);
operand_fn!(rope_operand, RopeOperandSpec);

#[test]
fn binary_cols_beyond_i64_is_rejected_not_wrapped() {
    let tensors = vec![
        TensorSpec::new("a", 0, 0, 1),
        TensorSpec::new("b", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let calls = [BinaryCallSpec {
        id: "b1".to_string(),
        op_index: 1,
        op: BinaryOpKind::Add,
        a: binary_operand("a", 0, BEYOND, BEYOND_STRIDE, 4),
        b: binary_operand("b", 0, BEYOND, BEYOND_STRIDE, 4),
        out: binary_operand("out", 0, BEYOND, BEYOND_STRIDE, 4),
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            binaries: &calls,
            ..Default::default()
        },
    )
    .expect_err("binary cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::BinaryShape { call_id, .. } if call_id == "b1"),
        "phải là BinaryShape(b1), được: {err:?}"
    );
}

#[test]
fn unary_cols_beyond_i64_is_rejected_not_wrapped() {
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let calls = [UnaryCallSpec {
        id: "u1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: unary_operand("x", 0, BEYOND, BEYOND_STRIDE, 4),
        out: unary_operand("out", 0, BEYOND, BEYOND_STRIDE, 4),
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            unaries: &calls,
            ..Default::default()
        },
    )
    .expect_err("unary cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::UnaryShape { call_id, .. } if call_id == "u1"),
        "phải là UnaryShape(u1), được: {err:?}"
    );
}

#[test]
fn compare_cols_beyond_i64_is_rejected_not_wrapped() {
    let tensors = vec![
        TensorSpec::new("a", 0, 0, 1),
        TensorSpec::new("b", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let calls = [CompareCallSpec {
        id: "c1".to_string(),
        op_index: 1,
        op: CompareOpKind::Minimum,
        a: compare_operand("a", 0, BEYOND, BEYOND_STRIDE, 4),
        b: compare_operand("b", 0, BEYOND, BEYOND_STRIDE, 4),
        out: compare_operand("out", 0, BEYOND, BEYOND_STRIDE, 4),
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            compares: &calls,
            ..Default::default()
        },
    )
    .expect_err("compare cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::CompareShape { call_id, .. } if call_id == "c1"),
        "phải là CompareShape(c1), được: {err:?}"
    );
}

#[test]
fn cast_cols_beyond_i64_is_rejected_not_wrapped() {
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    // f32 -> bf16: elem x 4, out 2 (cast cho phép elem khác nhau).
    let calls = [CastCallSpec {
        id: "k1".to_string(),
        op_index: 1,
        x: cast_operand("x", 0, BEYOND, BEYOND_STRIDE, 4),
        out: cast_operand("out", 0, BEYOND, BEYOND_STRIDE, 2),
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            casts: &calls,
            ..Default::default()
        },
    )
    .expect_err("cast cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::CastShape { call_id, .. } if call_id == "k1"),
        "phải là CastShape(k1), được: {err:?}"
    );
}

#[test]
fn scale_axpy_cols_beyond_i64_is_rejected_not_wrapped() {
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let calls = [ScaleAxpyCallSpec {
        id: "s1".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.0,
        x: scalar_operand("x", 0, BEYOND, BEYOND_STRIDE, 4),
        y_or_out: scalar_operand("out", 0, BEYOND, BEYOND_STRIDE, 4),
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            scalars: &calls,
            ..Default::default()
        },
    )
    .expect_err("scale cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::ScaleAxpyShape { call_id, .. } if call_id == "s1"),
        "phải là ScaleAxpyShape(s1), được: {err:?}"
    );
}

#[test]
fn softmax_cols_beyond_i64_is_rejected_not_wrapped() {
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let calls = [SoftmaxCallSpec {
        id: "sm1".to_string(),
        op_index: 1,
        x: softmax_operand("x", 0, BEYOND, BEYOND_STRIDE, 4),
        out: softmax_operand("out", 0, BEYOND, BEYOND_STRIDE, 4),
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            softmaxes: &calls,
            ..Default::default()
        },
    )
    .expect_err("softmax cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::SoftmaxShape { call_id, .. } if call_id == "sm1"),
        "phải là SoftmaxShape(sm1), được: {err:?}"
    );
}

#[test]
fn norm_cols_beyond_i64_is_rejected_not_wrapped() {
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("weight", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    // weight là [1, D] với D == x.cols (quy ước trọng số của norm).
    let calls = [NormCallSpec {
        id: "n1".to_string(),
        op_index: 1,
        kind: NormKind::RmsNorm,
        eps: 1e-5,
        x: norm_operand("x", 0, BEYOND, BEYOND_STRIDE, 4),
        weight: norm_operand("weight", 1, BEYOND, BEYOND_STRIDE, 4),
        out: norm_operand("out", 0, BEYOND, BEYOND_STRIDE, 4),
        bias: None,
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            norms: &calls,
            ..Default::default()
        },
    )
    .expect_err("norm cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, .. } if call_id == "n1"),
        "phải là NormShape(n1), được: {err:?}"
    );
}

#[test]
fn reduce_cols_beyond_i64_is_rejected_not_wrapped() {
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    // out là scalar [1, 1] stride (1, 1), elem 4 như x.
    let calls = [ReduceCallSpec {
        id: "r1".to_string(),
        op_index: 1,
        kind: ReduceKind::Sum,
        x: reduce_operand("x", 0, BEYOND, BEYOND_STRIDE, 4),
        out: reduce_operand("out", 1, 1, 1, 4),
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            reduces: &calls,
            ..Default::default()
        },
    )
    .expect_err("reduce cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::ReduceShape { call_id, .. } if call_id == "r1"),
        "phải là ReduceShape(r1), được: {err:?}"
    );
}

#[test]
fn embedding_cols_beyond_i64_is_rejected_not_wrapped() {
    let tensors = vec![
        TensorSpec::new("idx", 0, 0, 1),
        TensorSpec::new("weight", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    // idx i64 [0, 1] làm out = [0, 1 * 2^63]; weight và out đều cols = 2^63.
    let calls = [EmbeddingCallSpec {
        id: "e1".to_string(),
        op_index: 1,
        idx: embedding_operand("idx", 0, 1, 1, 8),
        weight: embedding_operand("weight", 0, BEYOND, BEYOND_STRIDE, 4),
        out: embedding_operand("out", 0, BEYOND, BEYOND_STRIDE, 4),
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            embeddings: &calls,
            ..Default::default()
        },
    )
    .expect_err("embedding cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::EmbeddingShape { call_id, .. } if call_id == "e1"),
        "phải là EmbeddingShape(e1), được: {err:?}"
    );
}

#[test]
fn masked_fill_cols_beyond_i64_is_rejected_not_wrapped() {
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("mask", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let calls = [MaskedFillCallSpec {
        id: "m1".to_string(),
        op_index: 1,
        value: 0.0,
        x: masked_fill_operand("x", 0, BEYOND, BEYOND_STRIDE, 4),
        mask: masked_fill_operand("mask", 0, BEYOND, BEYOND_STRIDE, 1),
        out: masked_fill_operand("out", 0, BEYOND, BEYOND_STRIDE, 4),
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            masked_fills: &calls,
            ..Default::default()
        },
    )
    .expect_err("masked_fill cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::MaskedFillShape { call_id, .. } if call_id == "m1"),
        "phải là MaskedFillShape(m1), được: {err:?}"
    );
}

#[test]
fn rope_cols_beyond_i64_is_rejected_not_wrapped() {
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("cos", 0, 0, 1),
        TensorSpec::new("sin", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    // cos/sin có cols = x.cols / 2 = 2^62 và rows = 1 (broadcast theo hàng).
    let half = BEYOND / 2;
    let calls = [RopeCallSpec {
        id: "p1".to_string(),
        op_index: 1,
        x: rope_operand("x", 0, BEYOND, BEYOND_STRIDE, 4),
        cos: rope_operand("cos", 1, half, half as i64, 4),
        sin: rope_operand("sin", 1, half, half as i64, 4),
        out: rope_operand("out", 0, BEYOND, BEYOND_STRIDE, 4),
        heads: 1,
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            ropes: &calls,
            ..Default::default()
        },
    )
    .expect_err("rope cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::RopeShape { call_id, .. } if call_id == "p1"),
        "phải là RopeShape(p1), được: {err:?}"
    );
}

#[test]
fn masked_fill_row_mask_cols_beyond_i64_is_rejected() {
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("mask", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    // mask [1, 2^63] broadcast theo hàng (stride0 = 0) vào x [0, 2^63].
    let calls = [MaskedFillCallSpec {
        id: "m2".to_string(),
        op_index: 1,
        value: 0.0,
        x: masked_fill_operand("x", 0, BEYOND, BEYOND_STRIDE, 4),
        mask: masked_fill_operand("mask", 1, BEYOND, 0, 1),
        out: masked_fill_operand("out", 0, BEYOND, BEYOND_STRIDE, 4),
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            masked_fills: &calls,
            ..Default::default()
        },
    )
    .expect_err("masked_fill mask hàng với cols = 2^63 phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::MaskedFillShape { call_id, .. } if call_id == "m2"),
        "phải là MaskedFillShape(m2), được: {err:?}"
    );
}

#[test]
fn embedding_derived_out_cols_beyond_i64_is_rejected() {
    // weight [0, d] với d = 2^62 + 1; out = [0, 2 * d] = [0, 2^63 + 2].
    let d: u64 = (1u64 << 62) + 1;
    let out_cols: u64 = 2 * d;
    let tensors = vec![
        TensorSpec::new("idx", 0, 0, 1),
        TensorSpec::new("weight", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let calls = [EmbeddingCallSpec {
        id: "e2".to_string(),
        op_index: 1,
        idx: embedding_operand("idx", 0, 2, 2, 8),
        weight: embedding_operand("weight", 0, d, d as i64, 4),
        // stride0 của out dẫn xuất wrap thành số âm sau `as i64`.
        out: embedding_operand("out", 0, out_cols, out_cols as i64, 4),
    }];
    let err = plan_with(
        &tensors,
        PlanCalls {
            embeddings: &calls,
            ..Default::default()
        },
    )
    .expect_err("embedding out dẫn xuất cols > i64::MAX phải bị từ chối");
    assert!(
        matches!(&err, PlannerError::EmbeddingShape { call_id, .. } if call_id == "e2"),
        "phải là EmbeddingShape(e2), được: {err:?}"
    );
}

#[test]
fn unary_cols_i64_max_still_accepted() {
    // Ca biên: cols = 2^63 - 1 = i64::MAX, stride0 = i64::MAX hợp lệ, rows = 0.
    let max = i64::MAX as u64;
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let calls = [UnaryCallSpec {
        id: "u2".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: unary_operand("x", 0, max, i64::MAX, 4),
        out: unary_operand("out", 0, max, i64::MAX, 4),
    }];
    let plan = plan_with(
        &tensors,
        PlanCalls {
            unaries: &calls,
            ..Default::default()
        },
    )
    .expect("unary cols = i64::MAX phải Ok, không được bị từ chối");
    assert_eq!(plan.unary_ops.len(), 1, "phải có đúng một unary op");
}

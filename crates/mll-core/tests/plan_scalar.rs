//! Planner/verifier scale/axpy scalar ops v1.
//!
//! Covers: valid scale, valid axpy same-shape, valid axpy broadcast
//! (x 1x3 into y 2x3), alpha inf rejected, alpha 1e39 rejected at
//! elem 4 but accepted at elem 8, scale shape mismatch, axpy
//! incompatible shapes, non-contiguous y/out, element-size mismatch,
//! duplicate id, collisions vs matmul/binary/unary/compare/cast ids,
//! unknown tensor, not-live operand, verifier hand-plan overlaps
//! (scale x==out, axpy x==y), and `plan_step_calls` guard
//! (`scale_ops` empty). No kernel/backend is run.

use mll_core::plan::{
    BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, CastCallSpec, CastOperandSpec,
    CompareCallSpec, CompareOpKind, CompareOperandSpec, CopyOperand, EffectiveScaleAxpy,
    KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig, PlannedTensor,
    PlannerError, ScalarOperandSpec, ScaleAxpyCallSpec, ScaleAxpyKind, SessionPlanInput, StepPlan,
    TensorSpec, UnaryCallSpec, UnaryOpKind, UnaryOperandSpec, VerifyErrorKind, plan_step_calls,
    verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> ScalarOperandSpec {
    ScalarOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `out = scale(x, alpha)` on a 2x3 shape at elem 4 (24 bytes each).
fn scale_call(id: &str, op_index: u32, alpha: f64) -> ScaleAxpyCallSpec {
    ScaleAxpyCallSpec {
        id: id.to_string(),
        op_index,
        kind: ScaleAxpyKind::Scale,
        alpha,
        x: operand("x", 2, 3, 4),
        y_or_out: operand("out", 2, 3, 4),
    }
}

/// `y = axpy(y, x, alpha)` with x/y on a 2x3 shape at elem 4.
fn axpy_call(id: &str, op_index: u32, alpha: f64) -> ScaleAxpyCallSpec {
    ScaleAxpyCallSpec {
        id: id.to_string(),
        op_index,
        kind: ScaleAxpyKind::Axpy,
        alpha,
        x: operand("x", 2, 3, 4),
        y_or_out: operand("y", 2, 3, 4),
    }
}

fn tensors_x_out() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ]
}

fn tensors_x_y() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("y", 24, 1, 1),
    ]
}

fn binary_operand(tensor: &str, rows: u64, cols: u64) -> BinaryOperandSpec {
    BinaryOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

fn unary_operand(tensor: &str, rows: u64, cols: u64) -> UnaryOperandSpec {
    UnaryOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

fn compare_operand(tensor: &str, rows: u64, cols: u64) -> CompareOperandSpec {
    CompareOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

fn cast_operand(tensor: &str, rows: u64, cols: u64) -> CastOperandSpec {
    CastOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

fn matmul_operand(tensor: &str, rows: u64, cols: u64) -> MatmulOperandSpec {
    MatmulOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

#[test]
fn valid_scale_is_ok() {
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors_x_out(),
        &PlanCalls {
            scalars: &[scale_call("sa1", 1, 2.5)],
            ..Default::default()
        },
    )
    .expect("valid scale phải Ok");
    assert_eq!(plan.scale_ops.len(), 1);
    let eff = &plan.scale_ops[0];
    assert_eq!(eff.call_id, "sa1");
    assert_eq!(eff.op_index, 1);
    assert_eq!(eff.kind, ScaleAxpyKind::Scale);
    assert_eq!(eff.alpha, 2.5);
    assert_eq!((eff.x.as_str(), eff.out.as_str()), ("x", "out"));
    assert!(plan.cast_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan scale hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_axpy_same_shape_is_ok() {
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_y(),
        &PlanCalls {
            scalars: &[axpy_call("sa1", 1, 0.5)],
            ..Default::default()
        },
    )
    .expect("valid axpy cùng shape phải Ok");
    assert_eq!(plan.scale_ops.len(), 1);
    let eff = &plan.scale_ops[0];
    assert_eq!(eff.kind, ScaleAxpyKind::Axpy);
    assert_eq!(eff.alpha, 0.5);
    assert_eq!((eff.x.as_str(), eff.out.as_str()), ("x", "y"));
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan axpy hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_axpy_broadcast_x_1x3_into_y_2x3_is_ok() {
    // x is 1x3 (12 bytes at elem 4) broadcast into y 2x3 (24 bytes);
    // x uses the compare-style broadcast stride (0, 1) for its size-1 row.
    let mut call = axpy_call("sa1", 1, -1.5);
    call.x = ScalarOperandSpec {
        tensor: "x".to_string(),
        rows: 1,
        cols: 3,
        stride0: 0,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = vec![
        TensorSpec::new("x", 12, 0, 1),
        TensorSpec::new("y", 24, 1, 1),
    ];
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect("axpy broadcast x 1x3 -> y 2x3 phải Ok");
    assert_eq!(plan.scale_ops.len(), 1);
    assert_eq!(plan.scale_ops[0].alpha, -1.5);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan axpy broadcast phải qua verifier: {errors:?}"
    );
}

#[test]
fn alpha_inf_is_rejected() {
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out(),
        &PlanCalls {
            scalars: &[scale_call("sa1", 1, f64::INFINITY)],
            ..Default::default()
        },
    )
    .expect_err("alpha inf phải Err");
    assert!(
        matches!(&err, PlannerError::ScaleAxpyShape { call_id, detail } if call_id == "sa1" && detail.contains("alpha")),
        "phải là ScaleAxpyShape(alpha), được: {err:?}"
    );
}

#[test]
fn alpha_1e39_elem4_is_rejected() {
    // 1e39 is finite as f64 but exceeds f32::MAX for elem-4 operands.
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out(),
        &PlanCalls {
            scalars: &[scale_call("sa1", 1, 1e39)],
            ..Default::default()
        },
    )
    .expect_err("alpha 1e39 ở elem 4 phải Err");
    assert!(
        matches!(&err, PlannerError::ScaleAxpyShape { call_id, detail } if call_id == "sa1" && detail.contains("alpha")),
        "phải là ScaleAxpyShape(alpha), được: {err:?}"
    );
}

#[test]
fn alpha_1e39_elem8_is_accepted() {
    let mut call = scale_call("sa1", 1, 1e39);
    call.x.element_size_bytes = 8;
    call.y_or_out.element_size_bytes = 8;
    let tensors = vec![
        TensorSpec::new("x", 48, 0, 1),
        TensorSpec::new("out", 48, 1, 1),
    ];
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect("alpha 1e39 ở elem 8 (f64) phải Ok");
    assert_eq!(plan.scale_ops[0].alpha, 1e39);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan elem 8 phải qua verifier: {errors:?}"
    );
}

#[test]
fn scale_shape_mismatch_is_rejected() {
    let mut call = scale_call("sa1", 1, 2.0);
    call.y_or_out = operand("out", 3, 3, 4);
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 36, 1, 1),
    ];
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect_err("scale x 2x3 vs out 3x3 phải Err");
    assert!(
        matches!(&err, PlannerError::ScaleAxpyShape { call_id, .. } if call_id == "sa1"),
        "phải là ScaleAxpyShape(sa1), được: {err:?}"
    );
}

#[test]
fn axpy_incompatible_shape_is_rejected() {
    // x 3x3 cannot broadcast into y 2x3 (rows 3 != 2 and != 1).
    let mut call = axpy_call("sa1", 1, 0.5);
    call.x = operand("x", 3, 3, 4);
    let tensors = vec![
        TensorSpec::new("x", 36, 0, 1),
        TensorSpec::new("y", 24, 1, 1),
    ];
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect_err("axpy x 3x3 vào y 2x3 phải Err");
    assert!(
        matches!(&err, PlannerError::ScaleAxpyShape { call_id, .. } if call_id == "sa1"),
        "phải là ScaleAxpyShape(sa1), được: {err:?}"
    );
}

#[test]
fn non_contiguous_y_is_rejected() {
    let mut call = axpy_call("sa1", 1, 0.5);
    call.y_or_out.stride0 = 99;
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_y(),
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect_err("y stride0=99 phải Err");
    assert!(
        matches!(&err, PlannerError::ScaleAxpyShape { call_id, .. } if call_id == "sa1"),
        "phải là ScaleAxpyShape(sa1), được: {err:?}"
    );
}

#[test]
fn element_size_mismatch_is_rejected() {
    let mut call = scale_call("sa1", 1, 2.0);
    call.y_or_out.element_size_bytes = 2;
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 12, 1, 1),
    ];
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect_err("elem x=4 vs out=2 phải Err");
    assert!(
        matches!(&err, PlannerError::ScaleAxpyShape { call_id, .. } if call_id == "sa1"),
        "phải là ScaleAxpyShape(sa1), được: {err:?}"
    );
}

#[test]
fn duplicate_scalar_id_is_typed_error() {
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out(),
        &PlanCalls {
            scalars: &[scale_call("dup", 1, 2.0), scale_call("dup", 1, 2.0)],
            ..Default::default()
        },
    )
    .expect_err("trùng id scalar phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateScaleAxpyCall { id } if id == "dup"),
        "phải là DuplicateScaleAxpyCall(dup), được: {err:?}"
    );
}

#[test]
fn scalar_id_colliding_with_matmul_id_is_rejected() {
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("x", 2, 3),
        b: matmul_operand("out", 3, 2),
        out: matmul_operand("out", 2, 2),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out(),
        &PlanCalls {
            matmuls: std::slice::from_ref(&matmul),
            scalars: &[scale_call("shared1", 1, 2.0)],
            ..Default::default()
        },
    )
    .expect_err("scalar id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateScaleAxpyCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateScaleAxpyCall(shared1), được: {err:?}"
    );
}

#[test]
fn scalar_id_colliding_with_binary_id_is_rejected() {
    let binary = BinaryCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        op: BinaryOpKind::Add,
        a: binary_operand("x", 2, 3),
        b: binary_operand("x", 2, 3),
        out: binary_operand("out", 2, 3),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out(),
        &PlanCalls {
            binaries: std::slice::from_ref(&binary),
            scalars: &[scale_call("shared1", 1, 2.0)],
            ..Default::default()
        },
    )
    .expect_err("scalar id == binary id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateScaleAxpyCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateScaleAxpyCall(shared1), được: {err:?}"
    );
}

#[test]
fn scalar_id_colliding_with_unary_id_is_rejected() {
    let unary = UnaryCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: unary_operand("x", 2, 3),
        out: unary_operand("out", 2, 3),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out(),
        &PlanCalls {
            unaries: std::slice::from_ref(&unary),
            scalars: &[scale_call("shared1", 1, 2.0)],
            ..Default::default()
        },
    )
    .expect_err("scalar id == unary id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateScaleAxpyCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateScaleAxpyCall(shared1), được: {err:?}"
    );
}

#[test]
fn scalar_id_colliding_with_compare_id_is_rejected() {
    let compare = CompareCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        op: CompareOpKind::Minimum,
        a: compare_operand("x", 2, 3),
        b: compare_operand("x", 2, 3),
        out: compare_operand("out", 2, 3),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out(),
        &PlanCalls {
            compares: std::slice::from_ref(&compare),
            scalars: &[scale_call("shared1", 1, 2.0)],
            ..Default::default()
        },
    )
    .expect_err("scalar id == compare id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateScaleAxpyCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateScaleAxpyCall(shared1), được: {err:?}"
    );
}

#[test]
fn scalar_id_colliding_with_cast_id_is_rejected() {
    let cast = CastCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        x: cast_operand("x", 2, 3),
        out: cast_operand("out", 2, 3),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out(),
        &PlanCalls {
            casts: std::slice::from_ref(&cast),
            scalars: &[scale_call("shared1", 1, 2.0)],
            ..Default::default()
        },
    )
    .expect_err("scalar id == cast id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateScaleAxpyCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateScaleAxpyCall(shared1), được: {err:?}"
    );
}

#[test]
fn unknown_scalar_x_tensor_is_typed_error() {
    let mut call = scale_call("sa1", 1, 2.0);
    call.x.tensor = "missing".to_string();
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out(),
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect_err("tensor x không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownScaleAxpyTensor { ref call_id, operand: CopyOperand::A, ref name }
            if call_id == "sa1" && name == "missing"
        ),
        "phải là UnknownScaleAxpyTensor(sa1,A,missing), được: {err:?}"
    );
}

#[test]
fn unknown_scalar_out_tensor_is_typed_error() {
    let mut call = scale_call("sa1", 1, 2.0);
    call.y_or_out.tensor = "missing".to_string();
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out(),
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect_err("tensor out không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownScaleAxpyTensor { ref call_id, operand: CopyOperand::Out, ref name }
            if call_id == "sa1" && name == "missing"
        ),
        "phải là UnknownScaleAxpyTensor(sa1,Out,missing), được: {err:?}"
    );
}

#[test]
fn not_live_operand_is_rejected() {
    // x dies before op 1 (last=0) but the scale runs at op_index=1.
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 0),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            scalars: &[scale_call("sa1", 1, 2.0)],
            ..Default::default()
        },
    )
    .expect_err("x không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::ScaleAxpyShape { call_id, .. } if call_id == "sa1"),
        "phải là ScaleAxpyShape(sa1), được: {err:?}"
    );
}

fn planned(name: &str, offset: u64, size: u64, def: u32, last: u32) -> PlannedTensor {
    PlannedTensor {
        name: name.to_string(),
        offset_bytes: offset,
        size_bytes: size,
        raw_size_bytes: size,
        def,
        last,
        placement_index: 0,
    }
}

fn hand_plan(tensors: Vec<PlannedTensor>, scale_ops: Vec<EffectiveScaleAxpy>) -> StepPlan {
    let s_step = tensors
        .iter()
        .map(|t| t.offset_bytes + t.size_bytes)
        .max()
        .unwrap_or(0);
    StepPlan {
        alignment_bytes: 64,
        tensors,
        s_step_bytes: s_step,
        lower_bound_bytes: 0,
        separate_bytes: 0,
        copies: Vec::new(),
        matmuls: Vec::new(),
        binary_ops: Vec::new(),
        unary_ops: Vec::new(),
        compare_ops: Vec::new(),
        cast_ops: Vec::new(),
        scale_ops,
        softmax_ops: Vec::new(),
        norm_ops: Vec::new(),
        reduce_ops: Vec::new(),
        embedding_ops: Vec::new(),
        cross_entropy_ops: Vec::new(),
        masked_fill_ops: Vec::new(),
        rope_ops: Vec::new(),
        argmax_ops: Vec::new(),
        dense_attn_ops: Vec::new(),
        sample_ops: Vec::new(),
        copy_ops: Vec::new(),
        topk_ops: Vec::new(),
        paged_attn_ops: Vec::new(),
        paged_kv_write_ops: Vec::new(),
        autocast_dtype: None,
        kernel_path: KernelPath::Ref,
    }
}

fn eff_scale(x: &str, out: &str) -> EffectiveScaleAxpy {
    EffectiveScaleAxpy {
        call_id: "sa1".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.0,
        x: x.to_string(),
        out: out.to_string(),
    }
}

fn eff_axpy(x: &str, y: &str) -> EffectiveScaleAxpy {
    EffectiveScaleAxpy {
        call_id: "sa1".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Axpy,
        alpha: 0.5,
        x: x.to_string(),
        out: y.to_string(),
    }
}

#[test]
fn verifier_flags_scale_x_eq_out_overlap() {
    // out shares x's byte range (offset 0, size 64) at op 1: forbidden
    // for scale because the kernel must not overwrite its input.
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1), planned("out", 0, 64, 1, 1)],
        vec![eff_scale("x", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::ScaleAxpyOperandOverlap { call_id, x, out, kind, op_index }
            if call_id == "sa1" && x == "x" && out == "out"
                && *kind == ScaleAxpyKind::Scale && *op_index == 1
        )),
        "phải có ScaleAxpyOperandOverlap(sa1,x,out,Scale,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_axpy_x_eq_y_overlap() {
    // x == y (same tensor): the kernel forbids x∩y for axpy, so the
    // same-tensor case must be flagged even though y is inout w.r.t.
    // itself — the forbidden pair is (x, y).
    let plan = hand_plan(vec![planned("y", 0, 64, 0, 1)], vec![eff_axpy("y", "y")]);
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::ScaleAxpyOperandOverlap { call_id, x, out, kind, op_index }
            if call_id == "sa1" && x == "y" && out == "y"
                && *kind == ScaleAxpyKind::Axpy && *op_index == 1
        )),
        "phải có ScaleAxpyOperandOverlap(sa1,y,y,Axpy,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn calls_without_scale_leave_scale_ops_empty() {
    let cast = CastCallSpec {
        id: "cast1".to_string(),
        op_index: 1,
        x: cast_operand("x", 2, 3),
        out: cast_operand("out", 2, 3),
    };
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors_x_out(),
        &PlanCalls {
            casts: &[cast],
            ..Default::default()
        },
    )
    .expect("đường plan_step_calls phải Ok");
    assert_eq!(plan.cast_ops.len(), 1);
    assert!(
        plan.scale_ops.is_empty(),
        "guard: plan_step_calls không có scale_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_cast phải qua verifier: {errors:?}"
    );
}

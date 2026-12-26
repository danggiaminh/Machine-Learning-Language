//! Planner/verifier cast elementwise v1.
//!
//! Covers: valid cast with different element sizes (f32->bf16-size,
//! elem 4->2), valid same-size cast, shape mismatch, unknown tensor,
//! duplicate cast id, collisions vs matmul/binary/unary/compare ids,
//! non-contiguous stride, not-live operand, verifier hand-plan
//! x/out overlap -> CastOperandOverlap, verifier missing tensor ->
//! UnknownCastTensor, and `plan_step_calls` still works with
//! `cast_ops` empty. No kernel/backend is run.

use mll_core::plan::{
    BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, CastCallSpec, CastOperandSpec,
    CompareCallSpec, CompareOpKind, CompareOperandSpec, CopyOperand, EffectiveCast, KernelPath,
    MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig, PlannedTensor, PlannerError,
    SessionPlanInput, StepPlan, TensorSpec, UnaryCallSpec, UnaryOpKind, UnaryOperandSpec,
    VerifyErrorKind, plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> CastOperandSpec {
    CastOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `out = cast(x)` on a 2x3 shape with the given element sizes.
fn cast_call(id: &str, op_index: u32, x_elem: u64, out_elem: u64) -> CastCallSpec {
    CastCallSpec {
        id: id.to_string(),
        op_index,
        x: operand("x", 2, 3, x_elem),
        out: operand("out", 2, 3, out_elem),
    }
}

/// x at elem 4 (2*3*4 = 24 bytes), out at elem 2 (2*3*2 = 12 bytes);
/// both live at op 1.
fn tensors_x_out_f32_bf16() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 12, 1, 1),
    ]
}

/// Same-size tensors (x/out both elem 4, 24 bytes): used by cross-kind
/// collision tests so the earlier binary/unary/compare validators pass
/// their size checks and the cast collision is what fires.
fn tensors_x_out_same_size() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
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
fn valid_cast_f32_to_bf16_size_is_ok() {
    // x elem 4 (24 bytes) -> out elem 2 (12 bytes): different element
    // sizes are the whole point of cast and must be accepted.
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors_x_out_f32_bf16(),
        &PlanCalls {
            casts: &[cast_call("cast1", 1, 4, 2)],
            ..Default::default()
        },
    )
    .expect("valid cast f32->bf16 phải Ok");
    assert_eq!(plan.cast_ops.len(), 1);
    let eff = &plan.cast_ops[0];
    assert_eq!(eff.call_id, "cast1");
    assert_eq!(eff.op_index, 1);
    assert_eq!((eff.x.as_str(), eff.out.as_str()), ("x", "out"));
    assert_eq!(plan.kernel_path, KernelPath::Fast);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan cast hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_same_size_cast_is_ok() {
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            casts: &[cast_call("cast1", 1, 4, 4)],
            ..Default::default()
        },
    )
    .expect("valid same-size cast phải Ok");
    assert_eq!(plan.cast_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan cast cùng cỡ hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn shape_mismatch_is_rejected() {
    let mut call = cast_call("cast1", 1, 4, 2);
    call.out = operand("out", 3, 3, 2);
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 18, 1, 1),
    ];
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            casts: &[call],
            ..Default::default()
        },
    )
    .expect_err("x 2x3 vs out 3x3 phải Err");
    assert!(
        matches!(&err, PlannerError::CastShape { call_id, .. } if call_id == "cast1"),
        "phải là CastShape(cast1), được: {err:?}"
    );
}

#[test]
fn unknown_cast_tensor_is_typed_error() {
    let mut call = cast_call("cast1", 1, 4, 2);
    call.x.tensor = "missing".to_string();
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out_f32_bf16(),
        &PlanCalls {
            casts: &[call],
            ..Default::default()
        },
    )
    .expect_err("tensor x không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownCastTensor { ref call_id, operand: CopyOperand::A, ref name }
            if call_id == "cast1" && name == "missing"
        ),
        "phải là UnknownCastTensor(cast1,A,missing), được: {err:?}"
    );
}

#[test]
fn unknown_cast_out_tensor_is_typed_error() {
    let mut call = cast_call("cast1", 1, 4, 2);
    call.out.tensor = "missing".to_string();
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out_f32_bf16(),
        &PlanCalls {
            casts: &[call],
            ..Default::default()
        },
    )
    .expect_err("tensor out không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownCastTensor { ref call_id, operand: CopyOperand::Out, ref name }
            if call_id == "cast1" && name == "missing"
        ),
        "phải là UnknownCastTensor(cast1,Out,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_cast_id_is_typed_error() {
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out_f32_bf16(),
        &PlanCalls {
            casts: &[cast_call("dup", 1, 4, 2), cast_call("dup", 1, 4, 2)],
            ..Default::default()
        },
    )
    .expect_err("trùng id cast phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCastCall { id } if id == "dup"),
        "phải là DuplicateCastCall(dup), được: {err:?}"
    );
}

#[test]
fn cast_id_colliding_with_matmul_id_is_rejected() {
    let matmul = MatmulCallSpec {
        id: "mm1".to_string(),
        op_index: 1,
        a: matmul_operand("x", 2, 3),
        b: matmul_operand("out", 3, 2),
        out: matmul_operand("out", 2, 2),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out_f32_bf16(),
        &PlanCalls {
            matmuls: std::slice::from_ref(&matmul),
            casts: &[cast_call("mm1", 1, 4, 2)],
            ..Default::default()
        },
    )
    .expect_err("cast id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCastCall { id } if id == "mm1"),
        "va chạm chéo phải là DuplicateCastCall(mm1), được: {err:?}"
    );
}

#[test]
fn cast_id_colliding_with_binary_id_is_rejected() {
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
        &tensors_x_out_same_size(),
        &PlanCalls {
            binaries: std::slice::from_ref(&binary),
            casts: &[cast_call("shared1", 1, 4, 2)],
            ..Default::default()
        },
    )
    .expect_err("cast id == binary id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCastCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateCastCall(shared1), được: {err:?}"
    );
}

#[test]
fn cast_id_colliding_with_unary_id_is_rejected() {
    let unary = UnaryCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: unary_operand("x", 2, 3),
        out: unary_operand("out", 2, 3),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out_same_size(),
        &PlanCalls {
            unaries: std::slice::from_ref(&unary),
            casts: &[cast_call("shared1", 1, 4, 2)],
            ..Default::default()
        },
    )
    .expect_err("cast id == unary id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCastCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateCastCall(shared1), được: {err:?}"
    );
}

#[test]
fn cast_id_colliding_with_compare_id_is_rejected() {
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
        &tensors_x_out_same_size(),
        &PlanCalls {
            compares: std::slice::from_ref(&compare),
            casts: &[cast_call("shared1", 1, 4, 2)],
            ..Default::default()
        },
    )
    .expect_err("cast id == compare id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCastCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateCastCall(shared1), được: {err:?}"
    );
}

#[test]
fn non_contiguous_stride_is_rejected() {
    let mut call = cast_call("cast1", 1, 4, 2);
    call.x.stride0 = 99;
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out_f32_bf16(),
        &PlanCalls {
            casts: &[call],
            ..Default::default()
        },
    )
    .expect_err("x stride0=99 phải Err");
    assert!(
        matches!(&err, PlannerError::CastShape { call_id, .. } if call_id == "cast1"),
        "phải là CastShape(cast1), được: {err:?}"
    );
}

#[test]
fn not_live_operand_is_rejected() {
    // x dies before op 1 (last=0) but the cast runs at op_index=1.
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 0),
        TensorSpec::new("out", 12, 1, 1),
    ];
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            casts: &[cast_call("cast1", 1, 4, 2)],
            ..Default::default()
        },
    )
    .expect_err("x không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::CastShape { call_id, .. } if call_id == "cast1"),
        "phải là CastShape(cast1), được: {err:?}"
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

fn hand_plan(tensors: Vec<PlannedTensor>, cast_ops: Vec<EffectiveCast>) -> StepPlan {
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
        cast_ops,
        scale_ops: Vec::new(),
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

fn eff_cast(x: &str, out: &str) -> EffectiveCast {
    EffectiveCast {
        call_id: "cast1".to_string(),
        op_index: 1,
        x: x.to_string(),
        out: out.to_string(),
    }
}

#[test]
fn verifier_flags_x_out_overlap() {
    // out shares x's byte range (offset 0, size 64) at op 1: forbidden.
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1), planned("out", 0, 64, 1, 1)],
        vec![eff_cast("x", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::CastOperandOverlap { call_id, x, out, op_index }
            if call_id == "cast1" && x == "x" && out == "out" && *op_index == 1
        )),
        "phải có CastOperandOverlap(cast1,x,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_missing_tensor() {
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1)],
        vec![eff_cast("x", "missing")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownCastTensor { call_id, tensor }
            if call_id == "cast1" && tensor == "missing"
        )),
        "phải có UnknownCastTensor(cast1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn cast_element_size_outside_abi_set_is_rejected() {
    // elem 99 có thể khớp TensorSpec về số byte nhưng không ứng
    // được với dtype ABI nào ({1,2,4,8}); planner phải từ chối CastShape.
    let tensors = vec![
        TensorSpec::new("x", 2 * 3 * 99, 0, 1),
        TensorSpec::new("out", 12, 1, 1),
    ];
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            casts: &[cast_call("cast99", 1, 99, 2)],
            ..Default::default()
        },
    )
    .expect_err("elem 99 phải Err");
    assert!(
        matches!(&err, PlannerError::CastShape { call_id, .. } if call_id == "cast99"),
        "phải là CastShape(cast99), được: {err:?}"
    );
}

#[test]
fn calls_without_cast_leave_cast_ops_empty() {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let compare = CompareCallSpec {
        id: "min1".to_string(),
        op_index: 1,
        op: CompareOpKind::Minimum,
        a: compare_operand("a", 2, 3),
        b: compare_operand("b", 2, 3),
        out: compare_operand("out", 2, 3),
    };
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors,
        &PlanCalls {
            compares: &[compare],
            ..Default::default()
        },
    )
    .expect("đường plan_step_calls phải Ok");
    assert_eq!(plan.compare_ops.len(), 1);
    assert!(
        plan.cast_ops.is_empty(),
        "guard: plan_step_calls không có cast"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan full phải qua verifier: {errors:?}"
    );
}

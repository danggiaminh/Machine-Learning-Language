//! Planner/verifier softmax last-dim v1.
//!
//! Covers: valid softmax plan, shape mismatch, elem1 rejected, elem
//! mismatch x!=out rejected, elem 3 rejected, unknown tensors, duplicate
//! id, collisions vs matmul/scalar ids, non-contiguous strides, not-live
//! operand, zero-size accepted, verifier hand-plan overlap (x==out),
//! verifier unknown tensor, verifier duplicate/collision, live-range
//! flag, and `plan_step_calls` guard (`softmax_ops` empty).
//! No kernel/backend is run.

use mll_core::plan::{
    CopyOperand, EffectiveSoftmax, KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanCalls,
    PlanConfig, PlannedTensor, PlannerError, ScalarOperandSpec, ScaleAxpyCallSpec, ScaleAxpyKind,
    SessionPlanInput, SoftmaxCallSpec, SoftmaxOperandSpec, StepPlan, TensorSpec, VerifyErrorKind,
    plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> SoftmaxOperandSpec {
    SoftmaxOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `out = softmax(x)` on a 2x3 shape at elem 4 (24 bytes each).
fn softmax_call(id: &str, op_index: u32) -> SoftmaxCallSpec {
    SoftmaxCallSpec {
        id: id.to_string(),
        op_index,
        x: operand("x", 2, 3, 4),
        out: operand("out", 2, 3, 4),
    }
}

fn tensors_x_out() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            matmuls,
            scalars,
            softmaxes,
            ..Default::default()
        },
    )
}

#[test]
fn valid_softmax_is_ok() {
    let plan =
        plan(&tensors_x_out(), &[], &[], &[softmax_call("sm1", 1)]).expect("valid softmax phải Ok");
    assert_eq!(plan.softmax_ops.len(), 1);
    let eff = &plan.softmax_ops[0];
    assert_eq!(eff.call_id, "sm1");
    assert_eq!(eff.op_index, 1);
    assert_eq!((eff.x.as_str(), eff.out.as_str()), ("x", "out"));
    assert!(plan.scale_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan softmax hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_softmax_elem8_and_cols1_are_ok() {
    // elem 8 (f64) is in the accepted set; cols==1 normalizes stride0 to 1.
    let mut call = softmax_call("sm1", 1);
    call.x = operand("x", 2, 1, 8);
    call.out = operand("out", 2, 1, 8);
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[call]).expect("softmax elem8 cols1 phải Ok");
    assert_eq!(plan.softmax_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan elem8 cols1 phải qua verifier: {errors:?}"
    );
}

#[test]
fn shape_mismatch_is_rejected() {
    let mut call = softmax_call("sm1", 1);
    call.out = operand("out", 3, 3, 4);
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 36, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call]).expect_err("x 2x3 vs out 3x3 phải Err");
    assert!(
        matches!(&err, PlannerError::SoftmaxShape { call_id, .. } if call_id == "sm1"),
        "phải là SoftmaxShape(sm1), được: {err:?}"
    );
}

#[test]
fn elem1_is_rejected() {
    // elem 1 (int/bool) is kernel E_UNSUPPORTED for softmax: planner
    // rejects it explicitly even when both sides agree.
    let mut call = softmax_call("sm1", 1);
    call.x.element_size_bytes = 1;
    call.out.element_size_bytes = 1;
    let tensors = vec![
        TensorSpec::new("x", 6, 0, 1),
        TensorSpec::new("out", 6, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call]).expect_err("softmax elem1 phải Err");
    assert!(
        matches!(&err, PlannerError::SoftmaxShape { call_id, .. } if call_id == "sm1"),
        "phải là SoftmaxShape(sm1), được: {err:?}"
    );
}

#[test]
fn elem_mismatch_x_ne_out_is_rejected() {
    let mut call = softmax_call("sm1", 1);
    call.out.element_size_bytes = 2;
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 12, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call]).expect_err("elem x=4 vs out=2 phải Err");
    assert!(
        matches!(&err, PlannerError::SoftmaxShape { call_id, .. } if call_id == "sm1"),
        "phải là SoftmaxShape(sm1), được: {err:?}"
    );
}

#[test]
fn elem3_is_rejected() {
    let mut call = softmax_call("sm1", 1);
    call.x.element_size_bytes = 3;
    call.out.element_size_bytes = 3;
    let tensors = vec![
        TensorSpec::new("x", 18, 0, 1),
        TensorSpec::new("out", 18, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call]).expect_err("softmax elem3 phải Err");
    assert!(
        matches!(&err, PlannerError::SoftmaxShape { call_id, .. } if call_id == "sm1"),
        "phải là SoftmaxShape(sm1), được: {err:?}"
    );
}

#[test]
fn unknown_x_tensor_is_typed_error() {
    let mut call = softmax_call("sm1", 1);
    call.x.tensor = "missing".to_string();
    let err =
        plan(&tensors_x_out(), &[], &[], &[call]).expect_err("tensor x không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownSoftmaxTensor { ref call_id, operand: CopyOperand::A, ref name }
            if call_id == "sm1" && name == "missing"
        ),
        "phải là UnknownSoftmaxTensor(sm1,A,missing), được: {err:?}"
    );
}

#[test]
fn unknown_out_tensor_is_typed_error() {
    let mut call = softmax_call("sm1", 1);
    call.out.tensor = "missing".to_string();
    let err =
        plan(&tensors_x_out(), &[], &[], &[call]).expect_err("tensor out không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownSoftmaxTensor { ref call_id, operand: CopyOperand::Out, ref name }
            if call_id == "sm1" && name == "missing"
        ),
        "phải là UnknownSoftmaxTensor(sm1,Out,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_softmax_id_is_typed_error() {
    let err = plan(
        &tensors_x_out(),
        &[],
        &[],
        &[softmax_call("dup", 1), softmax_call("dup", 1)],
    )
    .expect_err("trùng id softmax phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateSoftmaxCall { id } if id == "dup"),
        "phải là DuplicateSoftmaxCall(dup), được: {err:?}"
    );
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
fn softmax_id_colliding_with_matmul_id_is_rejected() {
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("x", 2, 3),
        b: matmul_operand("out", 3, 2),
        out: matmul_operand("out", 2, 2),
    };
    let err = plan(
        &tensors_x_out(),
        std::slice::from_ref(&matmul),
        &[],
        &[softmax_call("shared1", 1)],
    )
    .expect_err("softmax id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateSoftmaxCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateSoftmaxCall(shared1), được: {err:?}"
    );
}

#[test]
fn softmax_id_colliding_with_scalar_id_is_rejected() {
    let scalar = ScaleAxpyCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.0,
        x: ScalarOperandSpec {
            tensor: "x".to_string(),
            rows: 2,
            cols: 3,
            stride0: 3,
            stride1: 1,
            element_size_bytes: 4,
        },
        y_or_out: ScalarOperandSpec {
            tensor: "out".to_string(),
            rows: 2,
            cols: 3,
            stride0: 3,
            stride1: 1,
            element_size_bytes: 4,
        },
    };
    let err = plan(
        &tensors_x_out(),
        &[],
        std::slice::from_ref(&scalar),
        &[softmax_call("shared1", 1)],
    )
    .expect_err("softmax id == scalar id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateSoftmaxCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateSoftmaxCall(shared1), được: {err:?}"
    );
}

#[test]
fn non_contiguous_x_is_rejected() {
    let mut call = softmax_call("sm1", 1);
    call.x.stride0 = 99;
    let err = plan(&tensors_x_out(), &[], &[], &[call]).expect_err("x stride0=99 phải Err");
    assert!(
        matches!(&err, PlannerError::SoftmaxShape { call_id, .. } if call_id == "sm1"),
        "phải là SoftmaxShape(sm1), được: {err:?}"
    );
}

#[test]
fn non_contiguous_out_is_rejected() {
    let mut call = softmax_call("sm1", 1);
    call.out.stride1 = 2;
    let err = plan(&tensors_x_out(), &[], &[], &[call]).expect_err("out stride1=2 phải Err");
    assert!(
        matches!(&err, PlannerError::SoftmaxShape { call_id, .. } if call_id == "sm1"),
        "phải là SoftmaxShape(sm1), được: {err:?}"
    );
}

#[test]
fn not_live_operand_is_rejected() {
    // x dies before op 1 (last=0) but the softmax runs at op_index=1.
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 0),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[softmax_call("sm1", 1)])
        .expect_err("x không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::SoftmaxShape { call_id, .. } if call_id == "sm1"),
        "phải là SoftmaxShape(sm1), được: {err:?}"
    );
}

#[test]
fn zero_size_is_accepted() {
    // rows=2, cols=0 -> numel 0, both tensors 0 bytes; strides (0,1).
    let mut call = softmax_call("sm1", 1);
    call.x = operand("x", 2, 0, 4);
    call.out = operand("out", 2, 0, 4);
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[call]).expect("softmax zero-size phải Ok");
    assert_eq!(plan.softmax_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan zero-size phải qua verifier: {errors:?}"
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

fn hand_plan(tensors: Vec<PlannedTensor>, softmax_ops: Vec<EffectiveSoftmax>) -> StepPlan {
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
        scale_ops: Vec::new(),
        softmax_ops,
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

fn eff_softmax(id: &str, x: &str, out: &str) -> EffectiveSoftmax {
    EffectiveSoftmax {
        call_id: id.to_string(),
        op_index: 1,
        x: x.to_string(),
        out: out.to_string(),
    }
}

#[test]
fn verifier_flags_softmax_x_eq_out_same_tensor() {
    // x==out (same tensor): kernel forbids out∩x alias, so the
    // same-tensor case must be flagged even though sizes are equal.
    let plan = hand_plan(
        vec![planned("t", 0, 64, 0, 1)],
        vec![eff_softmax("sm1", "t", "t")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::SoftmaxOperandOverlap { call_id, x, out, op_index }
            if call_id == "sm1" && x == "t" && out == "t" && *op_index == 1
        )),
        "phải có SoftmaxOperandOverlap(sm1,t,t,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_softmax_unknown_tensor() {
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1)],
        vec![eff_softmax("sm1", "x", "missing")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownSoftmaxTensor { call_id, tensor }
            if call_id == "sm1" && tensor == "missing"
        )),
        "phải có UnknownSoftmaxTensor(sm1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_softmax_duplicate_and_not_live() {
    // Duplicate id + x dead before op 1 (last=0) -> both kinds flagged.
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 0), planned("out", 64, 64, 1, 1)],
        vec![
            eff_softmax("sm1", "x", "out"),
            eff_softmax("sm1", "x", "out"),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateSoftmaxCall { call_id } if call_id == "sm1"
        )),
        "phải có DuplicateSoftmaxCall(sm1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::SoftmaxLiveRange { call_id, tensor, op_index }
            if call_id == "sm1" && tensor == "x" && *op_index == 1
        )),
        "phải có SoftmaxLiveRange(sm1,x,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn calls_without_softmax_leave_softmax_ops_empty() {
    let scalar = ScaleAxpyCallSpec {
        id: "sa1".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.0,
        x: ScalarOperandSpec {
            tensor: "x".to_string(),
            rows: 2,
            cols: 3,
            stride0: 3,
            stride1: 1,
            element_size_bytes: 4,
        },
        y_or_out: ScalarOperandSpec {
            tensor: "out".to_string(),
            rows: 2,
            cols: 3,
            stride0: 3,
            stride1: 1,
            element_size_bytes: 4,
        },
    };
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors_x_out(),
        &PlanCalls {
            scalars: &[scalar],
            ..Default::default()
        },
    )
    .expect("đường plan_step_calls phải Ok");
    assert_eq!(plan.scale_ops.len(), 1);
    assert!(
        plan.softmax_ops.is_empty(),
        "guard: plan_step_calls không có softmax_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_scalar phải qua verifier: {errors:?}"
    );
}

//! Planner/verifier reduce (sum/mean/max về scalar) v1.
//!
//! Covers: valid sum/mean/max plans; elem rules (sum elem1 rejected,
//! mean elem1 rejected, max elem1 accepted, elem mismatch rejected,
//! elem3 rejected); scalar-out rule (out 2x2 spec rejected, out stride
//! wrong rejected); x non-contiguous rejected; unknown x; duplicate id;
//! cross-kind collisions (matmul + norm); not-live operand; zero-size x
//! accepted; verifier x==out overlap and unknown tensor; and the
//! `plan_step_calls` guard (`reduce_ops` empty). No
//! kernel/backend is run.

use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{
    CopyOperand, EffectiveMatmul, EffectiveNorm, EffectiveReduce, KernelPath, MatmulCallSpec,
    MatmulOperandSpec, NormCallSpec, NormKind, NormOperandSpec, PlanCalls, PlanConfig,
    PlannedTensor, PlannerError, ReduceCallSpec, ReduceKind, ReduceOperandSpec, SessionPlanInput,
    StepPlan, TensorSpec, VerifyErrorKind, plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> ReduceOperandSpec {
    ReduceOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// Scalar-out spec: `[1,1]` with strides `(1,1)` (kernel binding is ndim 0,
/// the planner encodes the scalar as 1x1 with numel 1).
fn scalar_out(tensor: &str, elem: u64) -> ReduceOperandSpec {
    ReduceOperandSpec {
        tensor: tensor.to_string(),
        rows: 1,
        cols: 1,
        stride0: 1,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `out = sum(x)` on a 2x3 shape at elem 4: x is 24 bytes, out is 4 bytes.
fn call(id: &str, op_index: u32, kind: ReduceKind) -> ReduceCallSpec {
    ReduceCallSpec {
        id: id.to_string(),
        op_index,
        kind,
        x: operand("x", 2, 3, 4),
        out: scalar_out("out", 4),
    }
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            matmuls,
            norms,
            reduces,
            ..Default::default()
        },
    )
}

#[test]
fn valid_sum_is_ok() {
    let plan =
        plan(&tensors(), &[], &[], &[call("rd1", 1, ReduceKind::Sum)]).expect("valid sum phải Ok");
    assert_eq!(plan.reduce_ops.len(), 1);
    let eff = &plan.reduce_ops[0];
    assert_eq!(eff.call_id, "rd1");
    assert_eq!(eff.op_index, 1);
    assert_eq!(eff.kind, ReduceKind::Sum);
    assert_eq!((eff.x.as_str(), eff.out.as_str()), ("x", "out"));
    assert!(plan.norm_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan sum hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_mean_is_ok() {
    let plan = plan(&tensors(), &[], &[], &[call("rd1", 1, ReduceKind::Mean)])
        .expect("valid mean phải Ok");
    assert_eq!(plan.reduce_ops.len(), 1);
    assert_eq!(plan.reduce_ops[0].kind, ReduceKind::Mean);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan mean hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_max_is_ok() {
    let plan =
        plan(&tensors(), &[], &[], &[call("rd1", 1, ReduceKind::Max)]).expect("valid max phải Ok");
    assert_eq!(plan.reduce_ops.len(), 1);
    assert_eq!(plan.reduce_ops[0].kind, ReduceKind::Max);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan max hợp lệ phải qua verifier: {errors:?}"
    );
}

fn elem_call(kind: ReduceKind, elem: u64) -> (ReduceCallSpec, Vec<TensorSpec>) {
    // x is 2x3 => 6*elem bytes; out is scalar => 1*elem bytes.
    let c = ReduceCallSpec {
        id: "rd1".to_string(),
        op_index: 1,
        kind,
        x: operand("x", 2, 3, elem),
        out: scalar_out("out", elem),
    };
    let tensors = vec![
        TensorSpec::new("x", 6 * elem, 0, 1),
        TensorSpec::new("out", elem, 1, 1),
    ];
    (c, tensors)
}

#[test]
fn sum_elem1_is_rejected() {
    let (c, tensors) = elem_call(ReduceKind::Sum, 1);
    let err = plan(&tensors, &[], &[], &[c]).expect_err("sum elem1 phải Err");
    assert!(
        matches!(&err, PlannerError::ReduceShape { call_id, .. } if call_id == "rd1"),
        "phải là ReduceShape(rd1), được: {err:?}"
    );
}

#[test]
fn mean_elem1_is_rejected() {
    let (c, tensors) = elem_call(ReduceKind::Mean, 1);
    let err = plan(&tensors, &[], &[], &[c]).expect_err("mean elem1 phải Err");
    assert!(
        matches!(&err, PlannerError::ReduceShape { call_id, .. } if call_id == "rd1"),
        "phải là ReduceShape(rd1), được: {err:?}"
    );
}

#[test]
fn max_elem1_is_accepted() {
    let (c, tensors) = elem_call(ReduceKind::Max, 1);
    let plan = plan(&tensors, &[], &[], &[c]).expect("max elem1 phải Ok");
    assert_eq!(plan.reduce_ops.len(), 1);
    assert_eq!(plan.reduce_ops[0].kind, ReduceKind::Max);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan max elem1 phải qua verifier: {errors:?}"
    );
}

#[test]
fn elem_mismatch_is_rejected() {
    let mut c = call("rd1", 1, ReduceKind::Sum);
    c.out = scalar_out("out", 2);
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 2, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("elem x=4 vs out=2 phải Err");
    assert!(
        matches!(&err, PlannerError::ReduceShape { call_id, .. } if call_id == "rd1"),
        "phải là ReduceShape(rd1), được: {err:?}"
    );
}

#[test]
fn elem3_is_rejected() {
    // elem 3 is outside every kind's set (sum/mean: {2,4,8}, max: {1,2,4,8}).
    for kind in [ReduceKind::Sum, ReduceKind::Mean, ReduceKind::Max] {
        let (c, tensors) = elem_call(kind, 3);
        let err = plan(&tensors, &[], &[], &[c]).expect_err("elem3 phải Err cho mọi kind");
        assert!(
            matches!(&err, PlannerError::ReduceShape { call_id, .. } if call_id == "rd1"),
            "kind {kind:?}: phải là ReduceShape(rd1), được: {err:?}"
        );
    }
}

#[test]
fn out_2x2_spec_is_rejected() {
    // Scalar-out rule: out spec must be rows==1 && cols==1; a 2x2 out spec
    // is rejected even though the TensorSpec size matches the 2x2 shape.
    let mut c = call("rd1", 1, ReduceKind::Sum);
    c.out = operand("out", 2, 2, 4);
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("out 2x2 spec phải Err");
    assert!(
        matches!(&err, PlannerError::ReduceShape { call_id, detail } if call_id == "rd1" && detail.contains("scalar")),
        "phải là ReduceShape(rd1, scalar...), được: {err:?}"
    );
}

#[test]
fn out_stride_wrong_is_rejected() {
    // Scalar-out rule: stride must be exactly (1,1); (2,1) is rejected.
    let mut c = call("rd1", 1, ReduceKind::Sum);
    c.out.stride0 = 2;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("out stride (2,1) phải Err");
    assert!(
        matches!(&err, PlannerError::ReduceShape { call_id, detail } if call_id == "rd1" && detail.contains("scalar")),
        "phải là ReduceShape(rd1, scalar...), được: {err:?}"
    );
}

#[test]
fn x_non_contiguous_is_rejected() {
    let mut c = call("rd1", 1, ReduceKind::Sum);
    c.x.stride0 = 6; // padded row stride; v1 requires stride0==cols && stride1==1
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("x stride0=6 != cols=3 phải Err");
    assert!(
        matches!(&err, PlannerError::ReduceShape { call_id, .. } if call_id == "rd1"),
        "phải là ReduceShape(rd1), được: {err:?}"
    );
}

#[test]
fn unknown_x_tensor_is_typed_error() {
    let mut c = call("rd1", 1, ReduceKind::Sum);
    c.x.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor x không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownReduceTensor { ref call_id, operand: CopyOperand::A, ref name }
            if call_id == "rd1" && name == "missing"
        ),
        "phải là UnknownReduceTensor(rd1,A,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_reduce_id_is_typed_error() {
    let err = plan(
        &tensors(),
        &[],
        &[],
        &[
            call("dup", 1, ReduceKind::Sum),
            call("dup", 1, ReduceKind::Mean),
        ],
    )
    .expect_err("trùng id reduce phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateReduceCall { id } if id == "dup"),
        "phải là DuplicateReduceCall(dup), được: {err:?}"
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
fn reduce_id_colliding_with_matmul_id_is_rejected() {
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("x", 2, 3),
        b: matmul_operand("x", 3, 2),
        out: matmul_operand("x", 2, 2),
    };
    let err = plan(
        &tensors(),
        std::slice::from_ref(&matmul),
        &[],
        &[call("shared1", 1, ReduceKind::Sum)],
    )
    .expect_err("reduce id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateReduceCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateReduceCall(shared1), được: {err:?}"
    );
}

fn norm_operand(tensor: &str, rows: u64, cols: u64) -> NormOperandSpec {
    NormOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

#[test]
fn reduce_id_colliding_with_norm_id_is_rejected() {
    // weight is a distinct [1,3] tensor (12 bytes) so norm validation
    // itself passes and the reduce/norm id collision is what fires.
    let norm = NormCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        kind: NormKind::RmsNorm,
        eps: 1e-5,
        x: norm_operand("x", 2, 3),
        weight: norm_operand("weight", 1, 3),
        out: norm_operand("x", 2, 3),
        bias: None,
    };
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("weight", 12, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let err = plan(
        &tensors,
        &[],
        std::slice::from_ref(&norm),
        &[call("shared1", 1, ReduceKind::Sum)],
    )
    .expect_err("reduce id == norm id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateReduceCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateReduceCall(shared1), được: {err:?}"
    );
}

#[test]
fn not_live_operand_is_rejected() {
    // x dies before op 1 (last=0) but the reduce runs at op_index=1.
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 0),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call("rd1", 1, ReduceKind::Sum)])
        .expect_err("x không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::ReduceShape { call_id, .. } if call_id == "rd1"),
        "phải là ReduceShape(rd1), được: {err:?}"
    );
}

#[test]
fn zero_size_x_is_accepted() {
    // numel 0 x: stride0==cols still required by the planner (false-reject
    // at the empty edge is accepted in v1). TensorSpec sizes: x 0, out 1*elem.
    let mut c = call("rd1", 1, ReduceKind::Sum);
    c.x = operand("x", 2, 0, 4);
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("reduce zero-size x phải Ok");
    assert_eq!(plan.reduce_ops.len(), 1);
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

fn hand_plan(tensors: Vec<PlannedTensor>, reduce_ops: Vec<EffectiveReduce>) -> StepPlan {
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
        softmax_ops: Vec::new(),
        norm_ops: Vec::new(),
        reduce_ops,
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

fn eff_reduce(id: &str, x: &str, out: &str) -> EffectiveReduce {
    EffectiveReduce {
        call_id: id.to_string(),
        op_index: 1,
        kind: ReduceKind::Sum,
        x: x.to_string(),
        out: out.to_string(),
    }
}

fn eff_matmul(id: &str) -> EffectiveMatmul {
    EffectiveMatmul {
        call_id: id.to_string(),
        op_index: 1,
        a: "x".to_string(),
        b: "x".to_string(),
        out: "x".to_string(),
        route: MatmulRoute::Blas,
    }
}

#[test]
fn verifier_flags_reduce_x_eq_out_same_tensor() {
    // x==out (same tensor): kernel forbids x∩out alias, so the same-tensor
    // case must be flagged even though the ranges coincide trivially.
    let plan = hand_plan(
        vec![planned("t", 0, 64, 0, 1)],
        vec![eff_reduce("rd1", "t", "t")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::ReduceOperandOverlap { call_id, x, out, op_index }
            if call_id == "rd1" && x == "t" && out == "t" && *op_index == 1
        )),
        "phải có ReduceOperandOverlap(rd1,t,t,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_reduce_unknown_tensor() {
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1), planned("out", 64, 64, 1, 1)],
        vec![
            eff_reduce("rd1", "missing", "out"),
            eff_reduce("rd2", "x", "ghost"),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownReduceTensor { call_id, tensor }
            if call_id == "rd1" && tensor == "missing"
        )),
        "phải có UnknownReduceTensor(rd1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownReduceTensor { call_id, tensor }
            if call_id == "rd2" && tensor == "ghost"
        )),
        "phải có UnknownReduceTensor(rd2,ghost), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_reduce_duplicate_and_not_live() {
    // Duplicate id + x dead before op 1 (last=0).
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 0), planned("out", 64, 64, 1, 1)],
        vec![eff_reduce("rd1", "x", "out"), eff_reduce("rd1", "x", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateReduceCall { call_id } if call_id == "rd1"
        )),
        "phải có DuplicateReduceCall(rd1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::ReduceLiveRange { call_id, tensor, op_index }
            if call_id == "rd1" && tensor == "x" && *op_index == 1
        )),
        "phải có ReduceLiveRange(rd1,x,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_reduce_id_colliding_with_matmul() {
    let mut plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1), planned("out", 64, 64, 1, 1)],
        vec![eff_reduce("shared1", "x", "out")],
    );
    plan.matmuls = vec![eff_matmul("shared1")];
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateReduceCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicateReduceCall(shared1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_flags_reduce_id_colliding_with_norm() {
    let mut plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1), planned("out", 64, 64, 1, 1)],
        vec![eff_reduce("shared1", "x", "out")],
    );
    plan.norm_ops = vec![EffectiveNorm {
        call_id: "shared1".to_string(),
        op_index: 1,
        kind: NormKind::RmsNorm,
        eps: 1e-5,
        x: "x".to_string(),
        weight: "x".to_string(),
        bias: None,
        out: "x".to_string(),
    }];
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateReduceCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicateReduceCall(shared1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn calls_without_reduce_leave_reduce_ops_empty() {
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let plan = plan_step_calls(&input(KernelPath::Fast), &tensors, &PlanCalls::default())
        .expect("đường plan_step_calls phải Ok");
    assert!(
        plan.norm_ops.is_empty(),
        "guard: plan_step_calls không có norm_ops"
    );
    assert!(
        plan.reduce_ops.is_empty(),
        "guard: plan_step_calls không có reduce_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_norm phải qua verifier: {errors:?}"
    );
}

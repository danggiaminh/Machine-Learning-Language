//! Planner/verifier argmax (`out = argmax(x)`, chỉ số phẳng về scalar
//! i64) v1.
//!
//! Covers: valid [2,2] and [2,4]; out elem != 8 rejected; x elem outside
//! {1,2,4,8} rejected (elem 1 accepted at planner level — the planner is
//! elem-size based, so a bool x passes here and the kernel rejects it at
//! run time as unsupported, same layering as cast); wrong x stride
//! rejected; unknown x/out typed errors; duplicate argmax id;
//! cross-kind collisions executed (matmul + rope); not-live x and out;
//! zero-rows and zero-cols x accepted (kernel returns E_INDEX at the
//! runner); verifier out∩x same-tensor flagged ICE-0501; verifier
//! out∩x with zero-size x not flagged; and the
//! `plan_step_calls` guard (`argmax_ops` empty). No
//! kernel/backend is run.

use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{
    ArgmaxCallSpec, ArgmaxOperandSpec, CopyOperand, EffectiveArgmax, EffectiveMatmul,
    EffectiveRope, KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig,
    PlannedTensor, PlannerError, RopeCallSpec, RopeOperandSpec, SessionPlanInput, StepPlan,
    TensorSpec, VerifyErrorKind, plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> ArgmaxOperandSpec {
    ArgmaxOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// Scalar-out spec: `[1,1]` with strides `(1,1)` and i64 elem 8 (kernel
/// binding is ndim 0, the planner encodes the scalar as 1x1 numel 1).
fn scalar_out(tensor: &str) -> ArgmaxOperandSpec {
    ArgmaxOperandSpec {
        tensor: tensor.to_string(),
        rows: 1,
        cols: 1,
        stride0: 1,
        stride1: 1,
        element_size_bytes: 8,
    }
}

/// `out = argmax(x)` with x 2x2 elem4 (16 bytes) and out scalar i64
/// (8 bytes).
fn call(id: &str, op_index: u32) -> ArgmaxCallSpec {
    ArgmaxCallSpec {
        id: id.to_string(),
        op_index,
        x: operand("x", 2, 2, 4),
        out: scalar_out("out"),
    }
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
    ropes: &[RopeCallSpec],
    argmaxes: &[ArgmaxCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            matmuls,
            ropes,
            argmaxes,
            ..Default::default()
        },
    )
}

#[test]
fn valid_argmax_2x2_is_ok() {
    let plan = plan(&tensors(), &[], &[], &[call("am1", 1)]).expect("argmax hợp lệ [2,2] phải Ok");
    assert_eq!(plan.argmax_ops.len(), 1);
    let eff = &plan.argmax_ops[0];
    assert_eq!(eff.call_id, "am1");
    assert_eq!(eff.op_index, 1);
    assert_eq!((eff.x.as_str(), eff.out.as_str()), ("x", "out"));
    assert!(plan.rope_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan argmax hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_argmax_2x4_is_ok() {
    // x [2,4] elem4 = 32 bytes.
    let mut c = call("am1", 1);
    c.x = operand("x", 2, 4, 4);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("argmax hợp lệ [2,4] phải Ok");
    assert_eq!(plan.argmax_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan argmax [2,4] hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_x_elem_each_in_set_is_accepted() {
    // Planner is elem-size based: x elem in {1,2,4,8} all pass. Elem 1
    // passing here includes bool — the kernel rejects bool at run time
    // as unsupported (E_UNSUPPORTED), not the planner.
    for elem in [1u64, 2, 4, 8] {
        let mut c = call("am1", 1);
        c.x = operand("x", 2, 2, elem);
        let tensors = vec![
            TensorSpec::new("x", 4 * elem, 0, 1),
            TensorSpec::new("out", 8, 1, 1),
        ];
        let plan = plan(&tensors, &[], &[], &[c])
            .unwrap_or_else(|e| panic!("x elem {elem} phải Ok, được: {e:?}"));
        assert_eq!(plan.argmax_ops.len(), 1, "x elem {elem}");
        let errors = verify_step(&plan);
        assert!(
            errors.is_empty(),
            "x elem {elem}: plan phải qua verifier: {errors:?}"
        );
    }
}

#[test]
fn out_elem_not_8_is_rejected() {
    // out elem 4 (f32-sized) instead of i64 8: tensor size follows 1*4=4
    // byte so only the elem rule fires.
    let mut c = call("am1", 1);
    c.out.element_size_bytes = 4;
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("out elem!=8 phải Err");
    assert!(
        matches!(&err, PlannerError::ArgmaxShape { call_id, detail } if call_id == "am1" && detail.contains("element size 8")),
        "phải là ArgmaxShape(am1, element size 8...), được: {err:?}"
    );
}

#[test]
fn x_elem_outside_set_is_rejected() {
    // elem 3 is outside {1,2,4,8} even though all sizes are consistent.
    let mut c = call("am1", 1);
    c.x = operand("x", 2, 2, 3);
    let tensors = vec![
        TensorSpec::new("x", 12, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("x elem3 phải Err");
    assert!(
        matches!(&err, PlannerError::ArgmaxShape { call_id, detail } if call_id == "am1" && detail.contains("{1,2,4,8}")),
        "phải là ArgmaxShape(am1, {{1,2,4,8}}...), được: {err:?}"
    );
}

#[test]
fn out_2x2_spec_is_rejected() {
    // Scalar-out rule: out spec must be rows==1 && cols==1; a 2x2 out
    // spec is rejected even though the TensorSpec size matches.
    let mut c = call("am1", 1);
    c.out = operand("out", 2, 2, 8);
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("out 2x2 spec phải Err");
    assert!(
        matches!(&err, PlannerError::ArgmaxShape { call_id, detail } if call_id == "am1" && detail.contains("scalar")),
        "phải là ArgmaxShape(am1, scalar...), được: {err:?}"
    );
}

#[test]
fn out_stride_wrong_is_rejected() {
    // Scalar-out rule: stride must be exactly (1,1); (2,1) is rejected.
    let mut c = call("am1", 1);
    c.out.stride0 = 2;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("out stride (2,1) phải Err");
    assert!(
        matches!(&err, PlannerError::ArgmaxShape { call_id, detail } if call_id == "am1" && detail.contains("scalar")),
        "phải là ArgmaxShape(am1, scalar...), được: {err:?}"
    );
}

#[test]
fn x_stride_wrong_is_rejected() {
    // Padded row stride (stride0=3 != cols=2); v1 requires
    // stride0==cols && stride1==1 for x.
    let mut c = call("am1", 1);
    c.x.stride0 = 3;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("x stride0=3 != cols=2 phải Err");
    assert!(
        matches!(&err, PlannerError::ArgmaxShape { call_id, detail } if call_id == "am1" && detail.contains("non-contiguous")),
        "phải là ArgmaxShape(am1, non-contiguous...), được: {err:?}"
    );
}

#[test]
fn unknown_x_tensor_is_typed_error() {
    let mut c = call("am1", 1);
    c.x.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor x không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownArgmaxTensor { ref call_id, operand: CopyOperand::A, ref name }
            if call_id == "am1" && name == "missing"
        ),
        "phải là UnknownArgmaxTensor(am1,A,missing), được: {err:?}"
    );
}

#[test]
fn unknown_out_tensor_is_typed_error() {
    let mut c = call("am1", 1);
    c.out.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor out không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownArgmaxTensor { ref call_id, operand: CopyOperand::Out, ref name }
            if call_id == "am1" && name == "missing"
        ),
        "phải là UnknownArgmaxTensor(am1,Out,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_argmax_id_is_typed_error() {
    let err = plan(&tensors(), &[], &[], &[call("dup", 1), call("dup", 1)])
        .expect_err("trùng id argmax phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateArgmaxCall { id } if id == "dup"),
        "phải là DuplicateArgmaxCall(dup), được: {err:?}"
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
fn argmax_id_colliding_with_matmul_id_is_rejected() {
    // The argmax duplicate check runs in validate_argmax_calls before
    // matmul expansion, so the collision error fires first.
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("x", 2, 2),
        b: matmul_operand("x", 2, 2),
        out: matmul_operand("x", 2, 2),
    };
    let err = plan(
        &tensors(),
        std::slice::from_ref(&matmul),
        &[],
        &[call("shared1", 1)],
    )
    .expect_err("argmax id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateArgmaxCall { id } if id == "shared1"),
        "va chạm matmul phải là DuplicateArgmaxCall(shared1), được: {err:?}"
    );
}

fn rope_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> RopeOperandSpec {
    RopeOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

#[test]
fn argmax_id_colliding_with_rope_id_is_rejected() {
    // Rope validates fully (x/out [2,2] elem4 on "x", cos/sin [1,1] elem4
    // = 4 bytes each), then the argmax/rope id collision fires in
    // validate_argmax_calls.
    let rope = RopeCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        x: rope_operand("x", 2, 2, 4),
        cos: rope_operand("cos", 1, 1, 4),
        sin: rope_operand("sin", 1, 1, 4),
        out: rope_operand("x", 2, 2, 4),
        heads: 1,
    };
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
        TensorSpec::new("cos", 4, 0, 1),
        TensorSpec::new("sin", 4, 0, 1),
    ];
    let err = plan(
        &tensors,
        &[],
        std::slice::from_ref(&rope),
        &[call("shared1", 1)],
    )
    .expect_err("argmax id == rope id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateArgmaxCall { id } if id == "shared1"),
        "va chạm rope phải là DuplicateArgmaxCall(shared1), được: {err:?}"
    );
}

#[test]
fn not_live_x_is_rejected() {
    // x dies before op 1 (last=0) but the argmax runs at op_index=1.
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 0),
        TensorSpec::new("out", 8, 1, 1),
    ];
    let err =
        plan(&tensors, &[], &[], &[call("am1", 1)]).expect_err("x không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::ArgmaxShape { call_id, .. } if call_id == "am1"),
        "phải là ArgmaxShape(am1), được: {err:?}"
    );
}

#[test]
fn not_live_out_is_rejected() {
    // out dies before op 1 (last=0) but the argmax runs at op_index=1.
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 8, 0, 0),
    ];
    let err =
        plan(&tensors, &[], &[], &[call("am1", 1)]).expect_err("out không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::ArgmaxShape { call_id, .. } if call_id == "am1"),
        "phải là ArgmaxShape(am1), được: {err:?}"
    );
}

#[test]
fn zero_rows_x_is_accepted() {
    // rows=0: numel 0 passes planner/verifier (stride0==cols still
    // required); the kernel returns E_INDEX at the runner.
    let mut c = call("am1", 1);
    c.x = operand("x", 0, 2, 4);
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("argmax rows=0 phải Ok");
    assert_eq!(plan.argmax_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan zero-rows phải qua verifier: {errors:?}"
    );
}

#[test]
fn zero_cols_x_is_accepted() {
    // cols=0 with strides (0,1): numel 0 passes planner/verifier; the
    // kernel returns E_INDEX at the runner.
    let mut c = call("am1", 1);
    c.x = operand("x", 2, 0, 4);
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("argmax cols=0 phải Ok");
    assert_eq!(plan.argmax_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan zero-cols phải qua verifier: {errors:?}"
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

fn hand_plan(tensors: Vec<PlannedTensor>, argmax_ops: Vec<EffectiveArgmax>) -> StepPlan {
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
        reduce_ops: Vec::new(),
        embedding_ops: Vec::new(),
        cross_entropy_ops: Vec::new(),
        masked_fill_ops: Vec::new(),
        rope_ops: Vec::new(),
        argmax_ops,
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

fn eff_argmax(id: &str, x: &str, out: &str) -> EffectiveArgmax {
    EffectiveArgmax {
        call_id: id.to_string(),
        op_index: 1,
        x: x.to_string(),
        out: out.to_string(),
    }
}

#[test]
fn verifier_flags_argmax_out_x_same_tensor() {
    // out==x (same tensor, size > 0): the kernel forbids out∩x alias, so
    // the same-tensor case must be flagged even though the ranges
    // coincide trivially.
    let plan = hand_plan(
        vec![planned("t", 0, 64, 0, 1)],
        vec![eff_argmax("am1", "t", "t")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::ArgmaxOperandOverlap { call_id, x, out, op_index }
            if call_id == "am1" && x == "t" && out == "t" && *op_index == 1
        )),
        "phải có ArgmaxOperandOverlap(am1,t,t,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_argmax_out_x_byte_overlap() {
    // out overlaps x's byte range (both size > 0): x at [0,64), out at
    // [32,96).
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1), planned("out", 32, 64, 1, 1)],
        vec![eff_argmax("am1", "x", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::ArgmaxOperandOverlap { call_id, x, out, op_index }
            if call_id == "am1" && x == "x" && out == "out" && *op_index == 1
        )),
        "phải có ArgmaxOperandOverlap(am1,x,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_does_not_flag_argmax_out_x_zero_size_x() {
    // Zero-size x (size 0 at offset 0, out also at offset 0): no byte
    // overlap is flagged — the kernel returns E_INDEX for empty x before
    // the alias check, so verifier must not flag ArgmaxOperandOverlap.
    let plan = hand_plan(
        vec![planned("x", 0, 0, 0, 1), planned("out", 0, 64, 1, 1)],
        vec![eff_argmax("am1", "x", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::ArgmaxOperandOverlap { .. })),
        "x size 0 không được tạo lỗi overlap, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.is_empty(),
        "plan x rỗng phải sạch lỗi verifier, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_flags_argmax_duplicate_unknown_and_not_live() {
    // Duplicate id + out unknown in the second call + x dead before
    // op 1 (last=0) in the first call.
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 0), planned("out", 64, 64, 1, 1)],
        vec![
            eff_argmax("am1", "x", "out"),
            eff_argmax("am1", "x", "missing"),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateArgmaxCall { call_id } if call_id == "am1"
        )),
        "phải có DuplicateArgmaxCall(am1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownArgmaxTensor { call_id, tensor }
            if call_id == "am1" && tensor == "missing"
        )),
        "phải có UnknownArgmaxTensor(am1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::ArgmaxLiveRange { call_id, tensor, op_index }
            if call_id == "am1" && tensor == "x" && *op_index == 1
        )),
        "phải có ArgmaxLiveRange(am1,x,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_argmax_id_colliding_with_matmul_and_rope() {
    let mut plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1), planned("out", 64, 64, 1, 1)],
        vec![
            eff_argmax("shared1", "x", "out"),
            eff_argmax("shared2", "x", "out"),
        ],
    );
    plan.matmuls = vec![EffectiveMatmul {
        call_id: "shared1".to_string(),
        op_index: 1,
        a: "x".to_string(),
        b: "x".to_string(),
        out: "x".to_string(),
        route: MatmulRoute::Blas,
    }];
    plan.rope_ops = vec![EffectiveRope {
        call_id: "shared2".to_string(),
        op_index: 1,
        x: "x".to_string(),
        cos: "x".to_string(),
        sin: "x".to_string(),
        out: "out".to_string(),
        heads: 1,
    }];
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateArgmaxCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicateArgmaxCall(shared1) vs matmul, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateArgmaxCall { call_id } if call_id == "shared2"
        )),
        "phải có DuplicateArgmaxCall(shared2) vs rope, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn calls_without_argmax_leave_argmax_ops_empty() {
    let plan = plan_step_calls(&input(KernelPath::Fast), &tensors(), &PlanCalls::default())
        .expect("đường plan_step_calls phải Ok");
    assert!(
        plan.rope_ops.is_empty(),
        "guard: plan_step_calls không có rope_ops"
    );
    assert!(
        plan.argmax_ops.is_empty(),
        "guard: plan_step_calls không có argmax_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_rope phải qua verifier: {errors:?}"
    );
}

#[test]
fn argmax_cols_beyond_i64_is_rejected_not_wrapped() {
    // Regression: cols=2^63 trên tensor zero-size từng làm
    // `cols as i64` wrap thành i64::MIN, khớp stride0 giả và PLAN_OK.
    // Planner phải trả ArgmaxShape thay vì wrap.
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
    ];
    let mut x = operand("x", 0, 1u64 << 63, 4);
    x.stride0 = i64::MIN;
    let call = ArgmaxCallSpec {
        id: "am1".to_string(),
        op_index: 1,
        x,
        out: scalar_out("out"),
    };
    let err = plan(&tensors, &[], &[], &[call]).expect_err("cols>=2^63 phải bị chối");
    assert!(
        matches!(&err, PlannerError::ArgmaxShape { call_id, detail } if call_id == "am1" && detail.contains("exceeds i64")),
        "phải là ArgmaxShape(am1, exceeds i64...), được: {err:?}"
    );
}

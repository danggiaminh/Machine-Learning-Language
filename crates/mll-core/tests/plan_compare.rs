//! Planner/verifier compare elementwise v1.
//!
//! Covers: valid minimum contiguous, valid eq with bool-size out + broadcast
//! (a 1x3, b 2x3 -> out 2x3), broadcast out stride0=0 rejected, non-contiguous
//! input stride rejected, min/max elem mismatch, eq out elem != 1, duplicate
//! compare id, collisions vs matmul/binary/unary ids, unknown tensor, shape
//! incompatible dims (2x3 vs 4x3), not-live operand, verifier out-overlaps-a
//! -> CompareOperandOverlap, verifier a==b passes overlap, and that
//! `plan_step_calls` still works with `compare_ops` empty.
//! No kernel/backend is run.

use mll_core::plan::{
    BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, CompareCallSpec, CompareOpKind,
    CompareOperandSpec, CopyOperand, EffectiveCompare, KernelPath, MatmulCallSpec,
    MatmulOperandSpec, PlanCalls, PlanConfig, PlannedTensor, PlannerError, SessionPlanInput,
    StepPlan, TensorSpec, UnaryCallSpec, UnaryOpKind, UnaryOperandSpec, VerifyErrorKind,
    plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> CompareOperandSpec {
    CompareOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// Broadcast-stride operand: stride0 = 0 on the size-1 rows dimension.
fn operand_bcast_rows(tensor: &str, rows: u64, cols: u64, elem: u64) -> CompareOperandSpec {
    let mut spec = operand(tensor, rows, cols, elem);
    spec.stride0 = 0;
    spec
}

fn minimum_call(id: &str, op_index: u32, rows: u64, cols: u64) -> CompareCallSpec {
    CompareCallSpec {
        id: id.to_string(),
        op_index,
        op: CompareOpKind::Minimum,
        a: operand("a", rows, cols, 4),
        b: operand("b", rows, cols, 4),
        out: operand("out", rows, cols, 4),
    }
}

fn tensors_ab_out_2x3() -> Vec<TensorSpec> {
    // 2*3*4 = 24 bytes raw each; all live at op 1.
    vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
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
fn valid_minimum_contiguous_plan_is_ok() {
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors_ab_out_2x3(),
        &PlanCalls {
            compares: &[minimum_call("min1", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect("valid minimum phải Ok");
    assert_eq!(plan.compare_ops.len(), 1);
    let eff = &plan.compare_ops[0];
    assert_eq!(eff.call_id, "min1");
    assert_eq!(eff.op_index, 1);
    assert_eq!(eff.op, CompareOpKind::Minimum);
    assert_eq!(
        (eff.a.as_str(), eff.b.as_str(), eff.out.as_str()),
        ("a", "b", "out")
    );
    assert_eq!(plan.kernel_path, KernelPath::Fast);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan minimum hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_eq_broadcast_bool_out_is_ok() {
    // a 1x3 (1*3*4=12 bytes, broadcast stride0=0), b 2x3 (24 bytes),
    // out 2x3 bool (2*3*1=6 bytes).
    let tensors = vec![
        TensorSpec::new("a", 12, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 6, 1, 1),
    ];
    let eq = CompareCallSpec {
        id: "eq1".to_string(),
        op_index: 1,
        op: CompareOpKind::Eq,
        a: operand_bcast_rows("a", 1, 3, 4),
        b: operand("b", 2, 3, 4),
        out: operand("out", 2, 3, 1),
    };
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            compares: &[eq],
            ..Default::default()
        },
    )
    .expect("valid eq broadcast phải Ok");
    assert_eq!(plan.compare_ops.len(), 1);
    assert_eq!(plan.compare_ops[0].op, CompareOpKind::Eq);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan eq broadcast hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn broadcast_out_stride0_zero_is_rejected() {
    let mut call = minimum_call("min1", 1, 2, 3);
    call.out.stride0 = 0;
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_ab_out_2x3(),
        &PlanCalls {
            compares: &[call],
            ..Default::default()
        },
    )
    .expect_err("out stride0=0 phải Err (out phải liền)");
    assert!(
        matches!(&err, PlannerError::CompareShape { call_id, .. } if call_id == "min1"),
        "phải là CompareShape(min1), được: {err:?}"
    );
}

#[test]
fn non_contiguous_input_stride_is_rejected() {
    let mut call = minimum_call("min1", 1, 2, 3);
    call.a.stride0 = 99;
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_ab_out_2x3(),
        &PlanCalls {
            compares: &[call],
            ..Default::default()
        },
    )
    .expect_err("a stride0=99 phải Err");
    assert!(
        matches!(&err, PlannerError::CompareShape { call_id, .. } if call_id == "min1"),
        "phải là CompareShape(min1), được: {err:?}"
    );
}

#[test]
fn min_max_elem_size_mismatch_is_rejected() {
    let mut call = minimum_call("min1", 1, 2, 3);
    call.out.element_size_bytes = 2;
    // Keep TensorSpec consistent with the declared out shape (2*3*2=12) so
    // the element-size rule — not the size check — is what fires.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 12, 1, 1),
    ];
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            compares: &[call],
            ..Default::default()
        },
    )
    .expect_err("min elem mismatch phải Err");
    assert!(
        matches!(&err, PlannerError::CompareShape { call_id, .. } if call_id == "min1"),
        "phải là CompareShape(min1), được: {err:?}"
    );
}

#[test]
fn eq_out_elem_not_one_is_rejected() {
    let mut call = CompareCallSpec {
        id: "eq1".to_string(),
        op_index: 1,
        op: CompareOpKind::Eq,
        a: operand("a", 2, 3, 4),
        b: operand("b", 2, 3, 4),
        out: operand("out", 2, 3, 4),
    };
    call.out.element_size_bytes = 4; // consistent size below, wrong for eq
    let tensors = tensors_ab_out_2x3();
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            compares: &[call],
            ..Default::default()
        },
    )
    .expect_err("eq out elem=4 phải Err");
    assert!(
        matches!(&err, PlannerError::CompareShape { call_id, .. } if call_id == "eq1"),
        "phải là CompareShape(eq1), được: {err:?}"
    );
}

#[test]
fn duplicate_compare_id_is_typed_error() {
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_ab_out_2x3(),
        &PlanCalls {
            compares: &[minimum_call("dup", 1, 2, 3), minimum_call("dup", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect_err("trùng id compare phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCompareCall { id } if id == "dup"),
        "phải là DuplicateCompareCall(dup), được: {err:?}"
    );
}

#[test]
fn compare_id_colliding_with_matmul_id_is_rejected() {
    let matmul = MatmulCallSpec {
        id: "mm1".to_string(),
        op_index: 1,
        a: matmul_operand("a", 2, 3),
        b: matmul_operand("b", 3, 2),
        out: matmul_operand("out", 2, 2),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_ab_out_2x3(),
        &PlanCalls {
            matmuls: std::slice::from_ref(&matmul),
            compares: &[minimum_call("mm1", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect_err("compare id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCompareCall { id } if id == "mm1"),
        "va chạm chéo phải là DuplicateCompareCall(mm1), được: {err:?}"
    );
}

#[test]
fn compare_id_colliding_with_binary_id_is_rejected() {
    let binary = BinaryCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        op: BinaryOpKind::Add,
        a: binary_operand("a", 2, 3),
        b: binary_operand("b", 2, 3),
        out: binary_operand("out", 2, 3),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_ab_out_2x3(),
        &PlanCalls {
            binaries: std::slice::from_ref(&binary),
            compares: &[minimum_call("shared1", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect_err("compare id == binary id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCompareCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateCompareCall(shared1), được: {err:?}"
    );
}

#[test]
fn compare_id_colliding_with_unary_id_is_rejected() {
    let unary = UnaryCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: unary_operand("a", 2, 3),
        out: unary_operand("out", 2, 3),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_ab_out_2x3(),
        &PlanCalls {
            unaries: std::slice::from_ref(&unary),
            compares: &[minimum_call("shared1", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect_err("compare id == unary id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCompareCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateCompareCall(shared1), được: {err:?}"
    );
}

#[test]
fn unknown_compare_tensor_is_typed_error() {
    let mut call = minimum_call("min1", 1, 2, 3);
    call.b.tensor = "missing".to_string();
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_ab_out_2x3(),
        &PlanCalls {
            compares: &[call],
            ..Default::default()
        },
    )
    .expect_err("tensor b không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownCompareTensor { ref call_id, operand: CopyOperand::B, ref name }
            if call_id == "min1" && name == "missing"
        ),
        "phải là UnknownCompareTensor(min1,B,missing), được: {err:?}"
    );
}

#[test]
fn shape_incompatible_dims_is_rejected() {
    // a 2x3 vs b 4x3: rows 2 vs 4 neither equal nor 1.
    let mut call = minimum_call("min1", 1, 2, 3);
    call.b = operand("b", 4, 3, 4);
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            compares: &[call],
            ..Default::default()
        },
    )
    .expect_err("2x3 vs 4x3 phải Err");
    assert!(
        matches!(&err, PlannerError::CompareShape { call_id, .. } if call_id == "min1"),
        "phải là CompareShape(min1), được: {err:?}"
    );
}

#[test]
fn not_live_operand_is_rejected() {
    // a dies before op 1 (last=0) but the compare runs at op_index=1.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 0),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            compares: &[minimum_call("min1", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect_err("a không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::CompareShape { call_id, .. } if call_id == "min1"),
        "phải là CompareShape(min1), được: {err:?}"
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

fn hand_plan(tensors: Vec<PlannedTensor>, compare_ops: Vec<EffectiveCompare>) -> StepPlan {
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
        compare_ops,
        cast_ops: Vec::new(),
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

fn eff_compare(a: &str, b: &str, out: &str) -> EffectiveCompare {
    EffectiveCompare {
        call_id: "min1".to_string(),
        op_index: 1,
        op: CompareOpKind::Minimum,
        a: a.to_string(),
        b: b.to_string(),
        out: out.to_string(),
    }
}

#[test]
fn verifier_flags_out_overlapping_a() {
    // out shares a's byte range (offset 0, size 64) at op 1: forbidden.
    // b sits clear at offset 64 so only the out-vs-a overlap fires.
    let plan = hand_plan(
        vec![
            planned("a", 0, 64, 0, 1),
            planned("b", 64, 64, 0, 1),
            planned("out", 0, 64, 1, 1),
        ],
        vec![eff_compare("a", "b", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::CompareOperandOverlap { call_id, a, b, op_index }
            if call_id == "min1" && a == "a" && b == "out" && *op_index == 1
        )),
        "phải có CompareOperandOverlap(min1,a,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_allows_a_eq_b_same_tensor() {
    // a==b is legal (inputs are read-only): only out-vs-input is forbidden.
    let plan = hand_plan(
        vec![planned("a", 0, 64, 0, 1), planned("out", 64, 64, 1, 1)],
        vec![eff_compare("a", "a", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors
            .iter()
            .all(|e| !matches!(e.kind, VerifyErrorKind::CompareOperandOverlap { .. })),
        "a==b không được báo CompareOperandOverlap, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn calls_without_compare_leave_compare_ops_empty() {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let unary = UnaryCallSpec {
        id: "silu1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: unary_operand("a", 2, 3),
        out: unary_operand("out", 2, 3),
    };
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors,
        &PlanCalls {
            unaries: &[unary],
            ..Default::default()
        },
    )
    .expect("đường plan_step_calls phải Ok");
    assert_eq!(plan.unary_ops.len(), 1);
    assert!(
        plan.compare_ops.is_empty(),
        "guard: plan_step_calls không có compare"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan unary phải qua verifier: {errors:?}"
    );
}

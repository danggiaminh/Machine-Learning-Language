//! Planner/verifier unary elementwise v1.
//!
//! Covers: valid silu/gelu placement + `unary_ops`/kernel_path preservation,
//! shape mismatch x!=out, unknown tensor, duplicate unary id, unary/matmul
//! and unary/binary id collisions, non-contiguous stride, not-live operand,
//! verifier overlap (hand-built), verifier unknown tensor, and guards that
//! `plan_step_calls`/`plan_step` still work with `unary_ops` empty.
//! No kernel/backend is run.

use mll_core::plan::{
    BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, CopyOperand, EffectiveBinary, EffectiveUnary,
    KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig, PlannedTensor,
    PlannerError, SessionPlanInput, StepPlan, TensorSpec, UnaryCallSpec, UnaryOpKind,
    UnaryOperandSpec, VerifyErrorKind, plan_step, plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64) -> UnaryOperandSpec {
    UnaryOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

fn silu_call(id: &str, op_index: u32, rows: u64, cols: u64) -> UnaryCallSpec {
    UnaryCallSpec {
        id: id.to_string(),
        op_index,
        op: UnaryOpKind::Silu,
        x: operand("x", rows, cols),
        out: operand("out", rows, cols),
    }
}

fn tensors_x_out_2x3() -> Vec<TensorSpec> {
    // 2*3*4 = 24 bytes raw each; both live at op 1.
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
fn valid_silu_plan_places_tensors_and_preserves_kernel_path() {
    for path in [KernelPath::Ref, KernelPath::Fast] {
        let plan = plan_step_calls(
            &input(path),
            &tensors_x_out_2x3(),
            &PlanCalls {
                unaries: &[silu_call("silu1", 1, 2, 3)],
                ..Default::default()
            },
        )
        .expect("valid silu phải Ok");
        assert_eq!(plan.unary_ops.len(), 1);
        let eff = &plan.unary_ops[0];
        assert_eq!(eff.call_id, "silu1");
        assert_eq!(eff.op_index, 1);
        assert_eq!(eff.op, UnaryOpKind::Silu);
        assert_eq!((eff.x.as_str(), eff.out.as_str()), ("x", "out"));
        assert_eq!(plan.kernel_path, path);
        assert!(plan.binary_ops.is_empty());
        // Cả hai cùng sống tại op 1 nên offset phải khác nhau.
        let off = |n: &str| {
            plan.tensors
                .iter()
                .find(|t| t.name == n)
                .unwrap_or_else(|| panic!("thiếu {n}"))
                .offset_bytes
        };
        assert_ne!(off("x"), off("out"));
        let errors = verify_step(&plan);
        assert!(
            errors.is_empty(),
            "plan unary hợp lệ phải qua verifier: {errors:?}"
        );
    }
}

#[test]
fn valid_gelu_plan_is_ok() {
    let mut call = silu_call("gelu1", 1, 2, 3);
    call.op = UnaryOpKind::Gelu;
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors_x_out_2x3(),
        &PlanCalls {
            unaries: &[call],
            ..Default::default()
        },
    )
    .expect("valid gelu phải Ok");
    assert_eq!(plan.unary_ops.len(), 1);
    assert_eq!(plan.unary_ops[0].op, UnaryOpKind::Gelu);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan gelu hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn shape_mismatch_x_vs_out_is_unary_shape_error() {
    let mut call = silu_call("silu1", 1, 2, 3);
    call.out = operand("out", 2, 2);
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out_2x3(),
        &PlanCalls {
            unaries: &[call],
            ..Default::default()
        },
    )
    .expect_err("x 2x3 vs out 2x2 phải Err");
    assert!(
        matches!(&err, PlannerError::UnaryShape { call_id, .. } if call_id == "silu1"),
        "phải là UnaryShape silu1, được: {err:?}"
    );
}

#[test]
fn unknown_unary_tensor_is_typed_error() {
    let mut call = silu_call("silu1", 1, 2, 3);
    call.x.tensor = "missing".to_string();
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out_2x3(),
        &PlanCalls {
            unaries: &[call],
            ..Default::default()
        },
    )
    .expect_err("tensor x không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownUnaryTensor { ref call_id, operand: CopyOperand::A, ref name }
            if call_id == "silu1" && name == "missing"
        ),
        "phải là UnknownUnaryTensor(silu1,A,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_unary_id_is_typed_error() {
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out_2x3(),
        &PlanCalls {
            unaries: &[silu_call("dup", 1, 2, 3), silu_call("dup", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect_err("trùng id unary phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateUnaryCall { id } if id == "dup"),
        "phải là DuplicateUnaryCall(dup), được: {err:?}"
    );
}

#[test]
fn unary_id_colliding_with_matmul_id_is_rejected() {
    let matmul = MatmulCallSpec {
        id: "mm1".to_string(),
        op_index: 1,
        a: matmul_operand("x", 2, 3),
        b: matmul_operand("x", 3, 2),
        out: matmul_operand("out", 2, 2),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out_2x3(),
        &PlanCalls {
            matmuls: std::slice::from_ref(&matmul),
            unaries: &[silu_call("mm1", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect_err("unary id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateUnaryCall { id } if id == "mm1"),
        "va chạm chéo phải là DuplicateUnaryCall(mm1), được: {err:?}"
    );
}

#[test]
fn unary_id_colliding_with_binary_id_is_rejected() {
    // x serve as both unary input and binary operand; out shared too — the
    // id collision check fires before shape checks.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let binary = BinaryCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        op: BinaryOpKind::Add,
        a: binary_operand("a", 2, 3),
        b: binary_operand("x", 2, 3),
        out: binary_operand("out", 2, 3),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            binaries: std::slice::from_ref(&binary),
            unaries: &[silu_call("shared1", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect_err("unary id == binary id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateUnaryCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateUnaryCall(shared1), được: {err:?}"
    );
}

#[test]
fn non_contiguous_stride_is_unary_shape_error() {
    let mut call = silu_call("silu1", 1, 2, 3);
    call.x.stride0 = 6; // padded row, không còn hàng-chính liền
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_x_out_2x3(),
        &PlanCalls {
            unaries: &[call],
            ..Default::default()
        },
    )
    .expect_err("stride không liền phải Err ở v1");
    assert!(
        matches!(&err, PlannerError::UnaryShape { call_id, .. } if call_id == "silu1"),
        "phải là UnaryShape(silu1), được: {err:?}"
    );
}

#[test]
fn not_live_operand_is_unary_shape_error() {
    // x chết trước op 1 (last=0) nhưng unary chạy tại op_index=1.
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 0),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            unaries: &[silu_call("silu1", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect_err("x không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::UnaryShape { call_id, .. } if call_id == "silu1"),
        "phải là UnaryShape(silu1), được: {err:?}"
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

fn hand_plan(
    tensors: Vec<PlannedTensor>,
    binary_ops: Vec<EffectiveBinary>,
    unary_ops: Vec<EffectiveUnary>,
) -> StepPlan {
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
        binary_ops,
        unary_ops,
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

fn eff_unary(x: &str, out: &str) -> EffectiveUnary {
    EffectiveUnary {
        call_id: "silu1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: x.to_string(),
        out: out.to_string(),
    }
}

#[test]
fn verifier_flags_overlapping_x_and_out_at_op_index() {
    // x và out cùng offset 0 cùng sống tại op 1: chồng byte.
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1), planned("out", 0, 64, 1, 1)],
        Vec::new(),
        vec![eff_unary("x", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnaryOperandOverlap { call_id, x, out, op_index }
            if call_id == "silu1" && x == "x" && out == "out" && *op_index == 1
        )),
        "phải có UnaryOperandOverlap(silu1,x,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_unary_referencing_missing_tensor() {
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1)],
        Vec::new(),
        vec![eff_unary("x", "ghost")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownUnaryTensor { call_id, tensor }
            if call_id == "silu1" && tensor == "ghost"
        )),
        "phải có UnknownUnaryTensor(silu1,ghost), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn calls_without_unary_leave_unary_ops_empty() {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let add = BinaryCallSpec {
        id: "add1".to_string(),
        op_index: 1,
        op: BinaryOpKind::Add,
        a: binary_operand("a", 2, 3),
        b: binary_operand("b", 2, 3),
        out: binary_operand("out", 2, 3),
    };
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors,
        &PlanCalls {
            binaries: &[add],
            ..Default::default()
        },
    )
    .expect("đường plan_step_calls phải Ok");
    assert_eq!(plan.binary_ops.len(), 1);
    assert!(
        plan.unary_ops.is_empty(),
        "guard: plan_step_calls không có unary"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan binary phải qua verifier: {errors:?}"
    );
}

#[test]
fn plan_step_still_works_and_unary_ops_empty() {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let plan =
        plan_step(&input(KernelPath::Fast), &tensors, &[]).expect("đường plan_step cũ phải Ok");
    assert!(plan.unary_ops.is_empty(), "guard: plan_step không có unary");
    assert!(
        plan.binary_ops.is_empty(),
        "guard: plan_step không có binary"
    );
    assert_eq!(plan.kernel_path, KernelPath::Fast);
    assert_eq!(plan.tensors.len(), 3);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan cũ phải qua verifier: {errors:?}"
    );
}

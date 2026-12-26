//! Planner/verifier binary elementwise v1.
//!
//! Covers: valid add placement + `binary_ops`/kernel_path preservation,
//! shape mismatch, unknown tensor, duplicate binary id, binary/matmul id
//! collision, non-contiguous stride, verifier overlap (incl. alias
//! out=a), verifier unknown tensor, and the `plan_step` guard (still
//! works, `binary_ops` empty). No kernel/backend is run.

use mll_core::plan::{
    BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, EffectiveBinary, KernelPath, MatmulCallSpec,
    MatmulOperandSpec, PlanCalls, PlanConfig, PlannedTensor, PlannerError, SessionPlanInput,
    StepPlan, TensorSpec, VerifyErrorKind, plan_step, plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64) -> BinaryOperandSpec {
    BinaryOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

fn add_call(id: &str, op_index: u32, rows: u64, cols: u64) -> BinaryCallSpec {
    BinaryCallSpec {
        id: id.to_string(),
        op_index,
        op: BinaryOpKind::Add,
        a: operand("a", rows, cols),
        b: operand("b", rows, cols),
        out: operand("out", rows, cols),
    }
}

fn tensors_2x3() -> Vec<TensorSpec> {
    // 2*3*4 = 24 bytes raw each; all three live at op 1.
    vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ]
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
fn valid_add_plan_places_tensors_and_preserves_kernel_path() {
    for path in [KernelPath::Ref, KernelPath::Fast] {
        let plan = plan_step_calls(
            &input(path),
            &tensors_2x3(),
            &PlanCalls {
                binaries: &[add_call("add1", 1, 2, 3)],
                ..Default::default()
            },
        )
        .expect("valid add phải Ok");
        assert_eq!(plan.binary_ops.len(), 1);
        let eff = &plan.binary_ops[0];
        assert_eq!(eff.call_id, "add1");
        assert_eq!(eff.op_index, 1);
        assert_eq!(eff.op, BinaryOpKind::Add);
        assert_eq!(
            (eff.a.as_str(), eff.b.as_str(), eff.out.as_str()),
            ("a", "b", "out")
        );
        assert_eq!(plan.kernel_path, path);
        // Alignment mặc định train: 256/64 -> 256; 24 byte làm tròn lên 256,
        // cả ba cùng sống tại op 1 nên offset phải khác nhau từng đôi.
        let off = |n: &str| {
            plan.tensors
                .iter()
                .find(|t| t.name == n)
                .unwrap_or_else(|| panic!("thiếu {n}"))
                .offset_bytes
        };
        assert_ne!(off("a"), off("b"));
        assert_ne!(off("a"), off("out"));
        assert_ne!(off("b"), off("out"));
        let errors = verify_step(&plan);
        assert!(
            errors.is_empty(),
            "plan binary hợp lệ phải qua verifier: {errors:?}"
        );
    }
}

#[test]
fn shape_mismatch_a_vs_out_is_binary_shape_error() {
    let mut call = add_call("add1", 1, 2, 3);
    call.out = operand("out", 2, 2);
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_2x3(),
        &PlanCalls {
            binaries: &[call],
            ..Default::default()
        },
    )
    .expect_err("a 2x3 vs out 2x2 phải Err");
    assert!(
        matches!(&err, PlannerError::BinaryShape { call_id, .. } if call_id == "add1"),
        "phải là BinaryShape add1, được: {err:?}"
    );
}

#[test]
fn unknown_binary_tensor_is_typed_error() {
    let mut call = add_call("add1", 1, 2, 3);
    call.b.tensor = "missing".to_string();
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_2x3(),
        &PlanCalls {
            binaries: &[call],
            ..Default::default()
        },
    )
    .expect_err("tensor b không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownBinaryTensor { ref call_id, operand: mll_core::plan::CopyOperand::B, ref name }
            if call_id == "add1" && name == "missing"
        ),
        "phải là UnknownBinaryTensor(add1,B,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_binary_id_is_typed_error() {
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_2x3(),
        &PlanCalls {
            binaries: &[add_call("dup", 1, 2, 3), add_call("dup", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect_err("trùng id binary phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateBinaryCall { id } if id == "dup"),
        "phải là DuplicateBinaryCall(dup), được: {err:?}"
    );
}

#[test]
fn binary_id_colliding_with_matmul_id_is_rejected() {
    let matmul = MatmulCallSpec {
        id: "mm1".to_string(),
        op_index: 1,
        a: matmul_operand("a", 2, 3),
        b: matmul_operand("b", 3, 2),
        out: matmul_operand("out", 2, 2),
    };
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_2x3(),
        &PlanCalls {
            matmuls: std::slice::from_ref(&matmul),
            binaries: &[add_call("mm1", 1, 2, 3)],
            ..Default::default()
        },
    )
    .expect_err("binary id == matmul id phải Err");
    // Cross-collision dùng DuplicateBinaryCall cho nhất quán với verifier:
    // cùng một fault id-trùng không được báo hai kind khác nhau.
    assert!(
        matches!(&err, PlannerError::DuplicateBinaryCall { id } if id == "mm1"),
        "va chạm chéo phải là DuplicateBinaryCall(mm1), được: {err:?}"
    );
}

#[test]
fn non_contiguous_stride_is_binary_shape_error() {
    let mut call = add_call("add1", 1, 2, 3);
    call.a.stride0 = 6; // padded row, không còn hàng-chính liền
    let err = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors_2x3(),
        &PlanCalls {
            binaries: &[call],
            ..Default::default()
        },
    )
    .expect_err("stride không liền phải Err ở v1");
    assert!(
        matches!(&err, PlannerError::BinaryShape { call_id, .. } if call_id == "add1"),
        "phải là BinaryShape(add1), được: {err:?}"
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

fn hand_plan(tensors: Vec<PlannedTensor>, binary_ops: Vec<EffectiveBinary>) -> StepPlan {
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

fn eff_binary(a: &str, b: &str, out: &str) -> EffectiveBinary {
    EffectiveBinary {
        call_id: "add1".to_string(),
        op_index: 1,
        op: BinaryOpKind::Add,
        a: a.to_string(),
        b: b.to_string(),
        out: out.to_string(),
    }
}

#[test]
fn verifier_flags_overlapping_a_and_out_at_op_index() {
    // a và out cùng offset 0 cùng sống tại op 1: chồng byte. (Verifier cũng
    // báo OverlappingLiveTensors chung, nhưng lỗi binary phải có mặt riêng.)
    let plan = hand_plan(
        vec![
            planned("a", 0, 64, 0, 1),
            planned("b", 64, 64, 0, 1),
            planned("out", 0, 64, 1, 1),
        ],
        vec![eff_binary("a", "b", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::BinaryOperandOverlap { call_id, a, b, op_index }
            if call_id == "add1" && a == "a" && b == "out" && *op_index == 1
        )),
        "phải có BinaryOperandOverlap(add1,a,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_alias_out_equals_a() {
    // out trỏ cùng tensor a: interval của nó chồng chính nó -> phải bị flag.
    let plan = hand_plan(
        vec![planned("a", 0, 64, 0, 1), planned("b", 64, 64, 0, 1)],
        vec![eff_binary("a", "b", "a")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::BinaryOperandOverlap { call_id, .. } if call_id == "add1"
        )),
        "alias out=a phải bị BinaryOperandOverlap, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_flags_binary_referencing_missing_tensor() {
    let plan = hand_plan(
        vec![planned("a", 0, 64, 0, 1), planned("out", 64, 64, 1, 1)],
        vec![eff_binary("a", "ghost", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownBinaryTensor { call_id, tensor }
            if call_id == "add1" && tensor == "ghost"
        )),
        "phải có UnknownBinaryTensor(add1,ghost), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_flags_binary_operand_not_live_at_op() {
    // b chết trước op 1 (last=0) nhưng binary chạy tại op_index=1.
    let plan = hand_plan(
        vec![
            planned("a", 0, 64, 0, 1),
            planned("b", 64, 64, 0, 0),
            planned("out", 128, 64, 1, 1),
        ],
        vec![eff_binary("a", "b", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::BinaryLiveRange { call_id, tensor, op_index }
            if call_id == "add1" && tensor == "b" && *op_index == 1
        )),
        "phải có BinaryLiveRange(add1,b,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn plan_step_still_works_and_binary_ops_empty() {
    let plan = plan_step(&input(KernelPath::Fast), &tensors_2x3(), &[])
        .expect("đường plan_step cũ phải Ok");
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

#[test]
fn broadcast_shapes_are_accepted() {
    let mut call = add_call("add1", 1, 2, 3);
    call.b = operand("b", 1, 3);
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 12, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            binaries: &[call],
            ..Default::default()
        },
    )
    .expect("a 2x3 + b 1x3 là broadcast hợp lệ");
    assert!(verify_step(&plan).is_empty());
}

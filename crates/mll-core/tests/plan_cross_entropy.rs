//! Planner/verifier/builder của `cross_entropy(logits, target)`.
//!
//! Phủ: plan hợp lệ (logits f32 [2,3], target i64 [2], out f32 0-D); sai dtype
//! (logits f64, target i32); sai shape (hàng target không khớp logits, out không
//! phải 0-D); tensor lạ; khoảng sống; trùng id; verifier chối plan bị sửa tay (out
//! chồng logits, tên target lạ, khoảng sống cụt, out chồng logits theo byte); builder
//! `build_backward_for_step_typed` cho `CrossEntropyMean` với target không nhận grad;
//! chuỗi embedding -> matmul -> cross_entropy qua planner rồi builder. Không chạy
//! kernel hay backend.
//!
//! Quy ước byte: logits [2,3] f32 = 24 byte; target i64 [2] biểu diễn [2,1] elem 8
//! = 16 byte; out 0-D f32 biểu diễn [1,1] elem 4 = 4 byte. Tensor đầu vào ghi trước
//! có def = 0; op ở op_index k có đầu ra def = k; last = op_index lớn nhất dùng tensor.
//! Tên `cross_entropies`, `cross_entropy_ops`, `EffectiveCrossEntropy`,
//! `CrossEntropyOperandSpec`, `PlannerError::CrossEntropyShape` và các biến thể
//! liên quan theo khuôn họ embedding (đặc tả không ghi tên).

use mll_core::autodiff::{ForwardOp, GradRole, TensorId, verify_backward_order};
use mll_core::plan::{
    CrossEntropyCallSpec, CrossEntropyOperandSpec, EmbeddingCallSpec, EmbeddingOperandSpec,
    KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig, PlannerError,
    SessionPlanInput, StepPlan, TensorSpec, build_backward_for_step, build_backward_for_step_typed,
    plan_step_calls, verify_step,
};

fn input() -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    }
}

fn ce_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> CrossEntropyOperandSpec {
    CrossEntropyOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `out = cross_entropy(logits, target)`: logits [2,3] f32, target [2,1] i64 (tensor
/// 1-D [2] biểu diễn [n,1]), out 0-D f32 biểu diễn [1,1].
fn call(id: &str, op_index: u32) -> CrossEntropyCallSpec {
    CrossEntropyCallSpec {
        id: id.to_string(),
        op_index,
        logits: ce_operand("logits", 2, 3, 4),
        target: ce_operand("target", 2, 1, 8),
        out: ce_operand("out", 1, 1, 4),
    }
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("logits", 24, 0, 1),
        TensorSpec::new("target", 16, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ]
}

fn plan_ce(
    tensors: &[TensorSpec],
    calls: &[CrossEntropyCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(),
        tensors,
        &PlanCalls {
            cross_entropies: calls,
            ..Default::default()
        },
    )
}

fn valid_plan() -> StepPlan {
    plan_ce(&tensors(), &[call("ce1", 1)]).expect("plan cross_entropy hợp lệ phải Ok")
}

#[test]
fn valid_cross_entropy_plan_is_ok() {
    let plan = valid_plan();
    assert_eq!(plan.cross_entropy_ops.len(), 1);
    let eff = &plan.cross_entropy_ops[0];
    assert_eq!(eff.call_id, "ce1");
    assert_eq!(eff.op_index, 1);
    assert_eq!(
        (eff.logits.as_str(), eff.target.as_str(), eff.out.as_str()),
        ("logits", "target", "out")
    );
    assert!(plan.embedding_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan cross_entropy hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn logits_f64_is_rejected() {
    // logits phải f32 (elem 4); f64 (elem 8) với đúng 2*3*8 = 48 byte vẫn bị từ chối.
    let mut c = call("ce1", 1);
    c.logits = ce_operand("logits", 2, 3, 8);
    let tensors = vec![
        TensorSpec::new("logits", 48, 0, 1),
        TensorSpec::new("target", 16, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let err = plan_ce(&tensors, &[c]).expect_err("logits f64 phải Err");
    assert!(
        matches!(&err, PlannerError::CrossEntropyShape { call_id, .. } if call_id == "ce1"),
        "phải là CrossEntropyShape(ce1), được: {err:?}"
    );
}

#[test]
fn target_i32_is_rejected() {
    // target phải i64 (elem 8); i32 (elem 4) với đúng 2*1*4 = 8 byte bị từ chối.
    let mut c = call("ce1", 1);
    c.target = ce_operand("target", 2, 1, 4);
    let tensors = vec![
        TensorSpec::new("logits", 24, 0, 1),
        TensorSpec::new("target", 8, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let err = plan_ce(&tensors, &[c]).expect_err("target i32 phải Err");
    assert!(
        matches!(&err, PlannerError::CrossEntropyShape { call_id, .. } if call_id == "ce1"),
        "phải là CrossEntropyShape(ce1), được: {err:?}"
    );
}

#[test]
fn target_rows_mismatch_is_rejected() {
    // logits [2,3] cần target [2]; target [3] (3*1*8 = 24 byte) lệch số hàng: bị từ chối.
    let mut c = call("ce1", 1);
    c.target = ce_operand("target", 3, 1, 8);
    let tensors = vec![
        TensorSpec::new("logits", 24, 0, 1),
        TensorSpec::new("target", 24, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let err = plan_ce(&tensors, &[c]).expect_err("target lệch số hàng logits phải Err");
    assert!(
        matches!(&err, PlannerError::CrossEntropyShape { call_id, .. } if call_id == "ce1"),
        "phải là CrossEntropyShape(ce1), được: {err:?}"
    );
}

#[test]
fn out_not_scalar_is_rejected() {
    // out phải 0-D (biểu diễn [1,1]); out [1,2] f32 (1*2*4 = 8 byte) bị từ chối.
    let mut c = call("ce1", 1);
    c.out = ce_operand("out", 1, 2, 4);
    let tensors = vec![
        TensorSpec::new("logits", 24, 0, 1),
        TensorSpec::new("target", 16, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
    ];
    let err = plan_ce(&tensors, &[c]).expect_err("out không phải 0-D phải Err");
    assert!(
        matches!(&err, PlannerError::CrossEntropyShape { call_id, .. } if call_id == "ce1"),
        "phải là CrossEntropyShape(ce1), được: {err:?}"
    );
}

#[test]
fn unknown_target_tensor_is_typed_error() {
    let mut c = call("ce1", 1);
    c.target.tensor = "missing".to_string();
    let err = plan_ce(&tensors(), &[c]).expect_err("tensor target không tồn tại phải Err");
    assert!(
        matches!(
            &err,
            PlannerError::UnknownCrossEntropyTensor { call_id, name, .. }
            if call_id == "ce1" && name == "missing"
        ),
        "phải là UnknownCrossEntropyTensor(ce1, missing), được: {err:?}"
    );
}

#[test]
fn not_live_target_is_rejected() {
    // target chết trước op 1 (last = 0) nhưng cross_entropy chạy ở op_index 1.
    let tensors = vec![
        TensorSpec::new("logits", 24, 0, 1),
        TensorSpec::new("target", 16, 0, 0),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let err =
        plan_ce(&tensors, &[call("ce1", 1)]).expect_err("target không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::CrossEntropyShape { call_id, .. } if call_id == "ce1"),
        "phải là CrossEntropyShape(ce1), được: {err:?}"
    );
}

#[test]
fn duplicate_cross_entropy_id_is_typed_error() {
    let err = plan_ce(&tensors(), &[call("dup", 1), call("dup", 1)])
        .expect_err("trùng id cross_entropy phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCrossEntropyCall { id } if id == "dup"),
        "phải là DuplicateCrossEntropyCall(dup), được: {err:?}"
    );
}

#[test]
fn verifier_flags_out_aliasing_logits() {
    // Sửa tay: out của eff trỏ vào tensor logits; kernel cấm out chồng input.
    let mut plan = valid_plan();
    plan.cross_entropy_ops[0].out = "logits".to_string();
    let errors = verify_step(&plan);
    assert!(!errors.is_empty(), "out chồng logits phải bị verifier chối");
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501: {errors:?}"
    );
}

#[test]
fn verifier_flags_unknown_target_name() {
    // Sửa tay: target của eff trỏ vào tensor không có trong plan.
    let mut plan = valid_plan();
    plan.cross_entropy_ops[0].target = "missing".to_string();
    let errors = verify_step(&plan);
    assert!(!errors.is_empty(), "tên target lạ phải bị verifier chối");
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501: {errors:?}"
    );
}

#[test]
fn verifier_flags_target_dead_before_cross_entropy() {
    // Sửa tay: khoảng sống của target bị cụt về 0 trong khi cross_entropy chạy ở op 1.
    let mut plan = valid_plan();
    for t in plan.tensors.iter_mut().filter(|t| t.name == "target") {
        t.last = 0;
    }
    let errors = verify_step(&plan);
    assert!(
        !errors.is_empty(),
        "target không sống tại op 1 phải bị verifier chối"
    );
}

#[test]
fn verifier_flags_out_overlapping_logits_bytes() {
    // Sửa tay: out được dời về đúng offset của logits, hai vùng byte chồng nhau.
    let mut plan = valid_plan();
    let logits_off = plan
        .tensors
        .iter()
        .find(|t| t.name == "logits")
        .expect("thiếu logits")
        .offset_bytes;
    for t in plan.tensors.iter_mut().filter(|t| t.name == "out") {
        t.offset_bytes = logits_off;
    }
    let errors = verify_step(&plan);
    assert!(
        !errors.is_empty(),
        "out chồng byte logits phải bị verifier chối"
    );
}

fn id_of(names: &[String], name: &str) -> TensorId {
    names
        .iter()
        .position(|n| n.as_str() == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name} trong forward_names: {names:?}"))
        as TensorId
}

#[test]
fn cross_entropy_builds_with_target_as_non_grad_operand() {
    // target không phải số thực: không nhận grad, không là lá, không có đóng góp.
    let plan = valid_plan();
    let target_not_float = |name: &str| name != "target";
    let (graph, backward, names) = build_backward_for_step_typed(&plan, "out", &target_not_float)
        .expect("builder cross_entropy phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let logits = id_of(&names, "logits");
    let target = id_of(&names, "target");
    let out = id_of(&names, "out");
    let ops = graph.ops();
    assert_eq!(ops.len(), 1, "chỉ cross_entropy là op: {ops:?}");
    let (out_id, op) = ops[0];
    assert_eq!(out_id, out);
    let ForwardOp::CrossEntropyMean {
        logits: lg,
        target: tg,
    } = op
    else {
        panic!("phải là CrossEntropyMean, được: {op:?}");
    };
    assert_eq!((lg, tg), (logits, target));
    assert_eq!(backward.steps.len(), 1);
    let step = &backward.steps[0];
    assert_eq!(step.out, out);
    assert_eq!(step.kernel(), "mll_cross_entropy_backward");
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((logits, GradRole::Primary))
    );
    assert!(step.contributions[1].is_none());
    assert!(step.contributions[2].is_none());
    assert_eq!(backward.leaves_in_order, vec![logits]);
    assert!(!backward.leaves_in_order.contains(&target));
    assert!(backward.contributions.iter().all(|c| c.target != target));
}

fn emb_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> EmbeddingOperandSpec {
    EmbeddingOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

fn mm_operand(tensor: &str, rows: u64, cols: u64) -> MatmulOperandSpec {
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
fn embedding_matmul_cross_entropy_chain_plans_and_builds() {
    // idx i64 [3] (biểu diễn [3,1] elem 8 = 24 byte); weight f32 [3,2] (24 byte);
    // e = embedding(idx, weight) f32 [3,2] (24 byte, op 1); h = e @ m với m f32 [2,3]
    // (24 byte, op 2) ra h f32 [3,3] (36 byte); l = cross_entropy(h, target) ra 0-D
    // (4 byte, op 3). idx và target là đầu vào nguyên, không có grad.
    let tensors = vec![
        TensorSpec::new("idx", 24, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("e", 24, 1, 2),
        TensorSpec::new("m", 24, 0, 2),
        TensorSpec::new("h", 36, 2, 3),
        TensorSpec::new("target", 24, 0, 3),
        TensorSpec::new("l", 4, 3, 3),
    ];
    let emb = EmbeddingCallSpec {
        id: "emb1".to_string(),
        op_index: 1,
        idx: emb_operand("idx", 3, 1, 8),
        weight: emb_operand("weight", 3, 2, 4),
        out: emb_operand("e", 3, 2, 4),
    };
    let mm = MatmulCallSpec {
        id: "mm1".to_string(),
        op_index: 2,
        a: mm_operand("e", 3, 2),
        b: mm_operand("m", 2, 3),
        out: mm_operand("h", 3, 3),
    };
    let ce = CrossEntropyCallSpec {
        id: "ce1".to_string(),
        op_index: 3,
        logits: ce_operand("h", 3, 3, 4),
        target: ce_operand("target", 3, 1, 8),
        out: ce_operand("l", 1, 1, 4),
    };
    let plan = plan_step_calls(
        &input(),
        &tensors,
        &PlanCalls {
            embeddings: &[emb],
            matmuls: &[mm],
            cross_entropies: &[ce],
            ..Default::default()
        },
    )
    .expect("plan embedding -> matmul -> cross_entropy phải Ok");
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan chuỗi phải qua verifier: {errors:?}"
    );

    let (graph, backward, names) =
        build_backward_for_step(&plan, "l").expect("builder chuỗi phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 3);
    assert_eq!(backward.steps[0].kernel(), "mll_cross_entropy_backward");
    assert_eq!(backward.steps[0].out, id_of(&names, "l"));
    assert_eq!(backward.steps[2].kernel(), "mll_embedding_backward");
    assert_eq!(backward.steps[2].out, id_of(&names, "e"));
    let mut leaves = backward.leaves_in_order.clone();
    leaves.sort_unstable();
    let mut want = vec![id_of(&names, "weight"), id_of(&names, "m")];
    want.sort_unstable();
    assert_eq!(leaves, want, "lá phải là weight và m");
    assert!(!backward.leaves_in_order.contains(&id_of(&names, "idx")));
    assert!(!backward.leaves_in_order.contains(&id_of(&names, "target")));
}

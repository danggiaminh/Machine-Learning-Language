//! Planner/verifier embedding (`out = embedding(idx, weight)`) v1.
//!
//! Covers: a valid plan (idx 2x2 elem4, weight 3x2 elem4, out 2x4); the
//! out-shape rule (wrong out cols rejected); idx elem rules (elem1 and
//! elem2 rejected); weight!=out elem rejected; unknown weight typed
//! error; duplicate id; cross-kind collisions (matmul + reduce);
//! non-contiguous weight rejected; not-live idx rejected; zero-size idx
//! accepted (rows 0); verifier out∩idx and out∩weight overlap flagged
//! (ICE-0501); verifier idx∩weight sharing one tensor allowed (both are
//! read-only inputs); and the `plan_step_calls` guard
//! (`embedding_ops` empty). No kernel/backend is run.

use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{
    CopyOperand, EffectiveEmbedding, EffectiveMatmul, EffectiveReduce, EmbeddingCallSpec,
    EmbeddingOperandSpec, KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig,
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

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> EmbeddingOperandSpec {
    EmbeddingOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `out = embedding(idx, weight)` with idx 2x2 elem4 (16 bytes), weight
/// 3x2 elem4 (24 bytes), out 2x4 elem4 (32 bytes): out.rows == idx.rows
/// (2) and out.cols == idx.cols * weight.cols (2 * 2 = 4).
fn call(id: &str, op_index: u32) -> EmbeddingCallSpec {
    EmbeddingCallSpec {
        id: id.to_string(),
        op_index,
        idx: operand("idx", 2, 2, 4),
        weight: operand("weight", 3, 2, 4),
        out: operand("out", 2, 4, 4),
    }
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("idx", 16, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
    reduces: &[ReduceCallSpec],
    embeddings: &[EmbeddingCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            matmuls,
            reduces,
            embeddings,
            ..Default::default()
        },
    )
}

#[test]
fn valid_embedding_is_ok() {
    let plan = plan(&tensors(), &[], &[], &[call("emb1", 1)]).expect("embedding hợp lệ phải Ok");
    assert_eq!(plan.embedding_ops.len(), 1);
    let eff = &plan.embedding_ops[0];
    assert_eq!(eff.call_id, "emb1");
    assert_eq!(eff.op_index, 1);
    assert_eq!(
        (eff.idx.as_str(), eff.weight.as_str(), eff.out.as_str()),
        ("idx", "weight", "out")
    );
    assert!(plan.reduce_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan embedding hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn out_shape_wrong_is_rejected() {
    // out.cols must be idx.cols * weight.cols = 2*2 = 4; a 2x3 out spec
    // (24 bytes) is rejected even though the TensorSpec size matches.
    let mut c = call("emb1", 1);
    c.out = operand("out", 2, 3, 4);
    let tensors = vec![
        TensorSpec::new("idx", 16, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("out shape sai phải Err");
    assert!(
        matches!(&err, PlannerError::EmbeddingShape { call_id, .. } if call_id == "emb1"),
        "phải là EmbeddingShape(emb1), được: {err:?}"
    );
}

#[test]
fn idx_elem1_is_rejected() {
    // idx elem must be in {4,8} (i32/i64 by size); elem 1 is rejected.
    // idx tensor size follows the 2x2 * 1 = 4 bytes so only the elem
    // rule can fire.
    let mut c = call("emb1", 1);
    c.idx.element_size_bytes = 1;
    let tensors = vec![
        TensorSpec::new("idx", 4, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("idx elem1 phải Err");
    assert!(
        matches!(&err, PlannerError::EmbeddingShape { call_id, .. } if call_id == "emb1"),
        "phải là EmbeddingShape(emb1), được: {err:?}"
    );
}

#[test]
fn idx_elem2_is_rejected() {
    // elem 2 (i16/f16-sized) is also outside {4,8} for idx.
    let mut c = call("emb1", 1);
    c.idx.element_size_bytes = 2;
    let tensors = vec![
        TensorSpec::new("idx", 8, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("idx elem2 phải Err");
    assert!(
        matches!(&err, PlannerError::EmbeddingShape { call_id, .. } if call_id == "emb1"),
        "phải là EmbeddingShape(emb1), được: {err:?}"
    );
}

#[test]
fn weight_out_elem_mismatch_is_rejected() {
    // weight elem 4 vs out elem 2: the two must be equal. The out tensor
    // size follows 2x4 * 2 = 16 bytes so only the elem rule can fire.
    let mut c = call("emb1", 1);
    c.out.element_size_bytes = 2;
    let tensors = vec![
        TensorSpec::new("idx", 16, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("weight elem4 vs out elem2 phải Err");
    assert!(
        matches!(&err, PlannerError::EmbeddingShape { call_id, .. } if call_id == "emb1"),
        "phải là EmbeddingShape(emb1), được: {err:?}"
    );
}

#[test]
fn unknown_weight_tensor_is_typed_error() {
    let mut c = call("emb1", 1);
    c.weight.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor weight không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownEmbeddingTensor { ref call_id, operand: CopyOperand::B, ref name }
            if call_id == "emb1" && name == "missing"
        ),
        "phải là UnknownEmbeddingTensor(emb1,B,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_embedding_id_is_typed_error() {
    let err = plan(&tensors(), &[], &[], &[call("dup", 1), call("dup", 1)])
        .expect_err("trùng id embedding phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateEmbeddingCall { id } if id == "dup"),
        "phải là DuplicateEmbeddingCall(dup), được: {err:?}"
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
fn embedding_id_colliding_with_matmul_id_is_rejected() {
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("idx", 2, 2),
        b: matmul_operand("weight", 2, 2),
        out: matmul_operand("out", 2, 4),
    };
    let err = plan(
        &tensors(),
        std::slice::from_ref(&matmul),
        &[],
        &[call("shared1", 1)],
    )
    .expect_err("embedding id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateEmbeddingCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateEmbeddingCall(shared1), được: {err:?}"
    );
}

fn reduce_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> ReduceOperandSpec {
    ReduceOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

#[test]
fn embedding_id_colliding_with_reduce_id_is_rejected() {
    // out is a distinct [1,1] scalar tensor (4 bytes) so reduce
    // validation itself passes and the embedding/reduce id collision is
    // what fires.
    let reduce = ReduceCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        kind: ReduceKind::Sum,
        x: reduce_operand("idx", 2, 2, 4),
        out: ReduceOperandSpec {
            tensor: "redout".to_string(),
            rows: 1,
            cols: 1,
            stride0: 1,
            stride1: 1,
            element_size_bytes: 4,
        },
    };
    let tensors = vec![
        TensorSpec::new("idx", 16, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
        TensorSpec::new("redout", 4, 1, 1),
    ];
    let err = plan(
        &tensors,
        &[],
        std::slice::from_ref(&reduce),
        &[call("shared1", 1)],
    )
    .expect_err("embedding id == reduce id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateEmbeddingCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateEmbeddingCall(shared1), được: {err:?}"
    );
}

#[test]
fn non_contiguous_weight_is_rejected() {
    // Padded row stride (stride0=4 != cols=2); v1 requires stride0==cols
    // && stride1==1 for every operand even though the kernel allows
    // arbitrary strides (documented false-reject).
    let mut c = call("emb1", 1);
    c.weight.stride0 = 4;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("weight stride0=4 != cols=2 phải Err");
    assert!(
        matches!(&err, PlannerError::EmbeddingShape { call_id, .. } if call_id == "emb1"),
        "phải là EmbeddingShape(emb1), được: {err:?}"
    );
}

#[test]
fn not_live_idx_is_rejected() {
    // idx dies before op 1 (last=0) but the embedding runs at op_index=1.
    let tensors = vec![
        TensorSpec::new("idx", 16, 0, 0),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let err =
        plan(&tensors, &[], &[], &[call("emb1", 1)]).expect_err("idx không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::EmbeddingShape { call_id, .. } if call_id == "emb1"),
        "phải là EmbeddingShape(emb1), được: {err:?}"
    );
}

#[test]
fn zero_size_idx_is_accepted() {
    // numel 0 idx (rows 0): out is also numel 0 (rows 0, cols 2*2=4).
    // stride0==cols still required by the planner at the empty edge.
    let mut c = call("emb1", 1);
    c.idx = operand("idx", 0, 2, 4);
    c.out = operand("out", 0, 4, 4);
    let tensors = vec![
        TensorSpec::new("idx", 0, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("embedding zero-size idx phải Ok");
    assert_eq!(plan.embedding_ops.len(), 1);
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

fn hand_plan(tensors: Vec<PlannedTensor>, embedding_ops: Vec<EffectiveEmbedding>) -> StepPlan {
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
        embedding_ops,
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

fn eff_embedding(id: &str, idx: &str, weight: &str, out: &str) -> EffectiveEmbedding {
    EffectiveEmbedding {
        call_id: id.to_string(),
        op_index: 1,
        idx: idx.to_string(),
        weight: weight.to_string(),
        out: out.to_string(),
    }
}

#[test]
fn verifier_flags_embedding_out_idx_overlap() {
    // out overlaps idx's byte range (both size > 0): the kernel forbids
    // out∩idx alias. idx at [0,64), out at [32,96), weight disjoint.
    let plan = hand_plan(
        vec![
            planned("idx", 0, 64, 0, 1),
            planned("weight", 64, 64, 0, 1),
            planned("out", 32, 64, 1, 1),
        ],
        vec![eff_embedding("emb1", "idx", "weight", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::EmbeddingOperandOverlap { call_id, input, out, op_index }
            if call_id == "emb1" && input == "idx" && out == "out" && *op_index == 1
        )),
        "phải có EmbeddingOperandOverlap(emb1,idx,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_embedding_out_weight_overlap() {
    // out overlaps weight's byte range: the kernel forbids out∩weight
    // alias. weight at [0,64), out at [32,96), idx disjoint.
    let plan = hand_plan(
        vec![
            planned("idx", 64, 64, 0, 1),
            planned("weight", 0, 64, 0, 1),
            planned("out", 32, 64, 1, 1),
        ],
        vec![eff_embedding("emb1", "idx", "weight", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::EmbeddingOperandOverlap { call_id, input, out, op_index }
            if call_id == "emb1" && input == "weight" && out == "out" && *op_index == 1
        )),
        "phải có EmbeddingOperandOverlap(emb1,weight,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_allows_embedding_idx_weight_same_tensor() {
    // idx∩weight allowed: both are read-only inputs, so sharing one
    // tensor between them must produce no EmbeddingOperandOverlap.
    // out is disjoint from the shared input tensor.
    let plan = hand_plan(
        vec![planned("shared", 0, 64, 0, 1), planned("out", 64, 64, 1, 1)],
        vec![eff_embedding("emb1", "shared", "shared", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::EmbeddingOperandOverlap { .. })),
        "idx==weight (cùng tensor, chỉ đọc) không được tạo lỗi overlap, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_embedding_out_eq_input_same_tensor() {
    // out==idx (same tensor) counts as overlap: the kernel forbids
    // writing over an input that is still being read.
    let plan = hand_plan(
        vec![planned("t", 0, 64, 0, 1), planned("weight", 64, 64, 0, 1)],
        vec![eff_embedding("emb1", "t", "weight", "t")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::EmbeddingOperandOverlap { call_id, input, out, op_index }
            if call_id == "emb1" && input == "t" && out == "t" && *op_index == 1
        )),
        "phải có EmbeddingOperandOverlap(emb1,t,t,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_flags_embedding_duplicate_unknown_and_not_live() {
    // Duplicate id + idx unknown in the second call + weight dead before
    // op 1 (last=0) in the first call.
    let plan = hand_plan(
        vec![
            planned("idx", 0, 64, 0, 1),
            planned("weight", 64, 64, 0, 0),
            planned("out", 128, 64, 1, 1),
        ],
        vec![
            eff_embedding("emb1", "idx", "weight", "out"),
            eff_embedding("emb1", "missing", "weight", "out"),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateEmbeddingCall { call_id } if call_id == "emb1"
        )),
        "phải có DuplicateEmbeddingCall(emb1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownEmbeddingTensor { call_id, tensor }
            if call_id == "emb1" && tensor == "missing"
        )),
        "phải có UnknownEmbeddingTensor(emb1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::EmbeddingLiveRange { call_id, tensor, op_index }
            if call_id == "emb1" && tensor == "weight" && *op_index == 1
        )),
        "phải có EmbeddingLiveRange(emb1,weight,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_embedding_id_colliding_with_matmul_and_reduce() {
    let mut plan = hand_plan(
        vec![
            planned("idx", 0, 64, 0, 1),
            planned("weight", 64, 64, 0, 1),
            planned("out", 128, 64, 1, 1),
        ],
        vec![
            eff_embedding("shared1", "idx", "weight", "out"),
            eff_embedding("shared2", "idx", "weight", "out"),
        ],
    );
    plan.matmuls = vec![EffectiveMatmul {
        call_id: "shared1".to_string(),
        op_index: 1,
        a: "idx".to_string(),
        b: "idx".to_string(),
        out: "idx".to_string(),
        route: MatmulRoute::Blas,
    }];
    plan.reduce_ops = vec![EffectiveReduce {
        call_id: "shared2".to_string(),
        op_index: 1,
        kind: ReduceKind::Sum,
        x: "idx".to_string(),
        out: "idx".to_string(),
    }];
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateEmbeddingCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicateEmbeddingCall(shared1) vs matmul, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateEmbeddingCall { call_id } if call_id == "shared2"
        )),
        "phải có DuplicateEmbeddingCall(shared2) vs reduce, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn calls_without_embedding_leave_embedding_ops_empty() {
    let plan = plan_step_calls(&input(KernelPath::Fast), &tensors(), &PlanCalls::default())
        .expect("đường plan_step_calls phải Ok");
    assert!(
        plan.reduce_ops.is_empty(),
        "guard: plan_step_calls không có reduce_ops"
    );
    assert!(
        plan.embedding_ops.is_empty(),
        "guard: plan_step_calls không có embedding_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_reduce phải qua verifier: {errors:?}"
    );
}

//! Planner/verifier masked_fill (`out = masked_fill(x, mask, value)`) v1.
//!
//! Covers: a valid equal-shape plan (2x3 elem4 x/out, 2x3 elem1 mask); a
//! valid broadcast mask 1x3 into 2x3 (API level, stride0 pattern); mask
//! elem!=1 rejected; x/out elem mismatch rejected; value 1e39 with elem4
//! rejected, value inf with elem4 rejected, value inf with elem8
//! accepted; mask shape incompatible (3x3 into 2x2) rejected;
//! non-contiguous out rejected; unknown mask typed error; duplicate id;
//! cross-kind collisions (matmul + embedding); not-live rejected;
//! zero-size x accepted; verifier out∩mask and out∩x overlaps flagged
//! (ICE-0501); verifier x∩mask sharing one tensor allowed; and the
//! `plan_step_calls` guard (`masked_fill_ops` empty). No
//! kernel/backend is run.

use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{
    CopyOperand, EffectiveEmbedding, EffectiveMaskedFill, EffectiveMatmul, KernelPath,
    MaskedFillCallSpec, MaskedFillOperandSpec, MatmulCallSpec, MatmulOperandSpec, PlanCalls,
    PlanConfig, PlannedTensor, PlannerError, SessionPlanInput, StepPlan, TensorSpec,
    VerifyErrorKind, plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> MaskedFillOperandSpec {
    MaskedFillOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `out = masked_fill(x, mask, -1.5)` with x/out 2x3 elem4 (24 bytes
/// each) and mask 2x3 elem1 (6 bytes).
fn call(id: &str, op_index: u32) -> MaskedFillCallSpec {
    MaskedFillCallSpec {
        id: id.to_string(),
        op_index,
        value: -1.5,
        x: operand("x", 2, 3, 4),
        mask: operand("mask", 2, 3, 1),
        out: operand("out", 2, 3, 4),
    }
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("mask", 6, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
    embeddings: &[mll_core::plan::EmbeddingCallSpec],
    fills: &[MaskedFillCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            matmuls,
            embeddings,
            masked_fills: fills,
            ..Default::default()
        },
    )
}

#[test]
fn valid_masked_fill_equal_shape_is_ok() {
    let plan = plan(&tensors(), &[], &[], &[call("mf1", 1)]).expect("masked_fill hợp lệ phải Ok");
    assert_eq!(plan.masked_fill_ops.len(), 1);
    let eff = &plan.masked_fill_ops[0];
    assert_eq!(eff.call_id, "mf1");
    assert_eq!(eff.op_index, 1);
    assert_eq!(eff.value, -1.5);
    assert_eq!(
        (eff.x.as_str(), eff.mask.as_str(), eff.out.as_str()),
        ("x", "mask", "out")
    );
    assert!(plan.embedding_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan masked_fill hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_broadcast_mask_1x3_into_2x3_is_ok() {
    // API-level broadcast: mask is 1x3 (3 bytes) and strides follow the
    // normalized broadcast pattern (stride0 == 0 because mask.rows == 1).
    let mut c = call("mf1", 1);
    c.mask = MaskedFillOperandSpec {
        stride0: 0,
        ..operand("mask", 1, 3, 1)
    };
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("mask", 3, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("broadcast mask hợp lệ phải Ok");
    assert_eq!(plan.masked_fill_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan broadcast phải qua verifier: {errors:?}"
    );
}

#[test]
fn mask_elem_not_1_is_rejected() {
    // mask elem must be 1 (bool by size); elem 4 is rejected. The mask
    // tensor size follows 2x3 * 4 = 24 bytes so only the elem rule fires.
    let mut c = call("mf1", 1);
    c.mask.element_size_bytes = 4;
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("mask", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("mask elem4 phải Err");
    assert!(
        matches!(&err, PlannerError::MaskedFillShape { call_id, .. } if call_id == "mf1"),
        "phải là MaskedFillShape(mf1), được: {err:?}"
    );
}

#[test]
fn x_out_elem_mismatch_is_rejected() {
    // x elem 4 vs out elem 2: the two must be equal. The out tensor size
    // follows 2x3 * 2 = 12 bytes so only the elem rule can fire.
    let mut c = call("mf1", 1);
    c.out.element_size_bytes = 2;
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("mask", 6, 0, 1),
        TensorSpec::new("out", 12, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("x elem4 vs out elem2 phải Err");
    assert!(
        matches!(&err, PlannerError::MaskedFillShape { call_id, .. } if call_id == "mf1"),
        "phải là MaskedFillShape(mf1), được: {err:?}"
    );
}

#[test]
fn value_too_large_elem4_is_rejected() {
    // 1e39 > f32::MAX (~3.40e38): rejected for a non-f64 element size.
    let mut c = call("mf1", 1);
    c.value = 1e39;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("value 1e39 elem4 phải Err");
    assert!(
        matches!(&err, PlannerError::MaskedFillShape { call_id, .. } if call_id == "mf1"),
        "phải là MaskedFillShape(mf1), được: {err:?}"
    );
}

#[test]
fn value_inf_elem4_is_rejected() {
    let mut c = call("mf1", 1);
    c.value = f64::INFINITY;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("value inf elem4 phải Err");
    assert!(
        matches!(&err, PlannerError::MaskedFillShape { call_id, .. } if call_id == "mf1"),
        "phải là MaskedFillShape(mf1), được: {err:?}"
    );
}

#[test]
fn value_inf_elem8_is_accepted() {
    // elem 8 is treated as f64: the kernel accepts any f64 value,
    // including inf, so the planner accepts it.
    let mut c = call("mf1", 1);
    c.value = f64::INFINITY;
    c.x = operand("x", 2, 3, 8);
    c.out = operand("out", 2, 3, 8);
    let tensors = vec![
        TensorSpec::new("x", 48, 0, 1),
        TensorSpec::new("mask", 6, 0, 1),
        TensorSpec::new("out", 48, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("value inf elem8 phải Ok");
    assert_eq!(plan.masked_fill_ops.len(), 1);
    assert_eq!(plan.masked_fill_ops[0].value, f64::INFINITY);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan value inf elem8 phải qua verifier: {errors:?}"
    );
}

#[test]
fn mask_shape_incompatible_is_rejected() {
    // 3x3 mask does not broadcast into 2x2 x (3 != 2 and 3 != 1 per dim).
    let mut c = call("mf1", 1);
    c.x = operand("x", 2, 2, 4);
    c.out = operand("out", 2, 2, 4);
    c.mask = operand("mask", 3, 3, 1);
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("mask", 9, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("mask 3x3 vào x 2x2 phải Err");
    assert!(
        matches!(&err, PlannerError::MaskedFillShape { call_id, .. } if call_id == "mf1"),
        "phải là MaskedFillShape(mf1), được: {err:?}"
    );
}

#[test]
fn non_contiguous_out_is_rejected() {
    // Padded row stride (stride0=5 != cols=3); v1 requires
    // stride0==cols && stride1==1 for x/out.
    let mut c = call("mf1", 1);
    c.out.stride0 = 5;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("out stride0=5 != cols=3 phải Err");
    assert!(
        matches!(&err, PlannerError::MaskedFillShape { call_id, .. } if call_id == "mf1"),
        "phải là MaskedFillShape(mf1), được: {err:?}"
    );
}

#[test]
fn unknown_mask_tensor_is_typed_error() {
    let mut c = call("mf1", 1);
    c.mask.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor mask không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownMaskedFillTensor { ref call_id, operand: CopyOperand::B, ref name }
            if call_id == "mf1" && name == "missing"
        ),
        "phải là UnknownMaskedFillTensor(mf1,B,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_masked_fill_id_is_typed_error() {
    let err = plan(&tensors(), &[], &[], &[call("dup", 1), call("dup", 1)])
        .expect_err("trùng id masked_fill phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateMaskedFillCall { id } if id == "dup"),
        "phải là DuplicateMaskedFillCall(dup), được: {err:?}"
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
fn masked_fill_id_colliding_with_matmul_id_is_rejected() {
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("x", 2, 3),
        b: matmul_operand("mask", 3, 3),
        out: matmul_operand("out", 2, 3),
    };
    let err = plan(
        &tensors(),
        std::slice::from_ref(&matmul),
        &[],
        &[call("shared1", 1)],
    )
    .expect_err("masked_fill id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateMaskedFillCall { id } if id == "shared1"),
        "va chạm matmul phải là DuplicateMaskedFillCall(shared1), được: {err:?}"
    );
}

fn emb_operand(
    tensor: &str,
    rows: u64,
    cols: u64,
    elem: u64,
) -> mll_core::plan::EmbeddingOperandSpec {
    mll_core::plan::EmbeddingOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

#[test]
fn masked_fill_id_colliding_with_embedding_id_is_rejected() {
    // x doubles as the embedding idx tensor (2x3 elem8 = 48 bytes) so
    // embedding validation passes and the id collision is what fires.
    let embedding = mll_core::plan::EmbeddingCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        idx: emb_operand("x", 2, 3, 8),
        weight: emb_operand("weight", 2, 2, 8),
        out: emb_operand("embout", 2, 6, 8),
    };
    let tensors = vec![
        TensorSpec::new("x", 48, 0, 1),
        TensorSpec::new("mask", 6, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
        TensorSpec::new("weight", 32, 0, 1),
        TensorSpec::new("embout", 96, 1, 1),
    ];
    let err = plan(
        &tensors,
        &[],
        std::slice::from_ref(&embedding),
        &[call("shared1", 1)],
    )
    .expect_err("masked_fill id == embedding id phải Err");
    // x in the masked_fill spec is elem4 (24 bytes) while the tensor is
    // 48 bytes, so the size check would also fail — but the duplicate-id
    // check runs first in validate_masked_fill_calls.
    assert!(
        matches!(&err, PlannerError::DuplicateMaskedFillCall { id } if id == "shared1"),
        "va chạm embedding phải là DuplicateMaskedFillCall(shared1), được: {err:?}"
    );
}

#[test]
fn not_live_mask_is_rejected() {
    // mask dies before op 1 (last=0) but the masked_fill runs at
    // op_index=1.
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("mask", 6, 0, 0),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err =
        plan(&tensors, &[], &[], &[call("mf1", 1)]).expect_err("mask không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::MaskedFillShape { call_id, .. } if call_id == "mf1"),
        "phải là MaskedFillShape(mf1), được: {err:?}"
    );
}

#[test]
fn zero_size_x_is_accepted() {
    // numel 0 x (rows 0): out is also numel 0 (rows 0, same cols); mask
    // rows 0 broadcasts (0-dim? rows==0 must equal x.rows==0, satisfied).
    let mut c = call("mf1", 1);
    c.x = operand("x", 0, 3, 4);
    c.out = operand("out", 0, 3, 4);
    c.mask = operand("mask", 0, 3, 1);
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("mask", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("masked_fill zero-size x phải Ok");
    assert_eq!(plan.masked_fill_ops.len(), 1);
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

fn hand_plan(tensors: Vec<PlannedTensor>, masked_fill_ops: Vec<EffectiveMaskedFill>) -> StepPlan {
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
        masked_fill_ops,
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

fn eff_fill(id: &str, x: &str, mask: &str, out: &str) -> EffectiveMaskedFill {
    EffectiveMaskedFill {
        call_id: id.to_string(),
        op_index: 1,
        value: -1.5,
        x: x.to_string(),
        mask: mask.to_string(),
        out: out.to_string(),
    }
}

#[test]
fn verifier_flags_masked_fill_out_mask_overlap() {
    // out overlaps mask's byte range (both size > 0): the kernel forbids
    // out∩mask alias. mask at [0,64), out at [32,96), x disjoint.
    let plan = hand_plan(
        vec![
            planned("x", 64, 64, 0, 1),
            planned("mask", 0, 64, 0, 1),
            planned("out", 32, 64, 1, 1),
        ],
        vec![eff_fill("mf1", "x", "mask", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::MaskedFillOperandOverlap { call_id, input, out, op_index }
            if call_id == "mf1" && input == "mask" && out == "out" && *op_index == 1
        )),
        "phải có MaskedFillOperandOverlap(mf1,mask,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_masked_fill_out_x_overlap() {
    // out overlaps x's byte range: the kernel forbids out∩x alias. x at
    // [0,64), out at [32,96), mask disjoint.
    let plan = hand_plan(
        vec![
            planned("x", 0, 64, 0, 1),
            planned("mask", 64, 64, 0, 1),
            planned("out", 32, 64, 1, 1),
        ],
        vec![eff_fill("mf1", "x", "mask", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::MaskedFillOperandOverlap { call_id, input, out, op_index }
            if call_id == "mf1" && input == "x" && out == "out" && *op_index == 1
        )),
        "phải có MaskedFillOperandOverlap(mf1,x,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_allows_masked_fill_x_mask_same_tensor() {
    // x∩mask allowed: both are read-only inputs, so sharing one tensor
    // between them must produce no MaskedFillOperandOverlap. out is
    // disjoint from the shared input tensor.
    let plan = hand_plan(
        vec![planned("shared", 0, 64, 0, 1), planned("out", 64, 64, 1, 1)],
        vec![eff_fill("mf1", "shared", "shared", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::MaskedFillOperandOverlap { .. })),
        "x==mask (cùng tensor, chỉ đọc) không được tạo lỗi overlap, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_masked_fill_out_eq_x_same_tensor() {
    // out==x (same tensor) counts as overlap: the kernel forbids writing
    // over an input that is still being read.
    let plan = hand_plan(
        vec![planned("t", 0, 64, 0, 1), planned("mask", 64, 64, 0, 1)],
        vec![eff_fill("mf1", "t", "mask", "t")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::MaskedFillOperandOverlap { call_id, input, out, op_index }
            if call_id == "mf1" && input == "t" && out == "t" && *op_index == 1
        )),
        "phải có MaskedFillOperandOverlap(mf1,t,t,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_flags_masked_fill_duplicate_unknown_and_not_live() {
    // Duplicate id + mask unknown in the second call + x dead before
    // op 1 (last=0) in the first call.
    let plan = hand_plan(
        vec![
            planned("x", 0, 64, 0, 0),
            planned("mask", 64, 64, 0, 1),
            planned("out", 128, 64, 1, 1),
        ],
        vec![
            eff_fill("mf1", "x", "mask", "out"),
            eff_fill("mf1", "x", "missing", "out"),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateMaskedFillCall { call_id } if call_id == "mf1"
        )),
        "phải có DuplicateMaskedFillCall(mf1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownMaskedFillTensor { call_id, tensor }
            if call_id == "mf1" && tensor == "missing"
        )),
        "phải có UnknownMaskedFillTensor(mf1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::MaskedFillLiveRange { call_id, tensor, op_index }
            if call_id == "mf1" && tensor == "x" && *op_index == 1
        )),
        "phải có MaskedFillLiveRange(mf1,x,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_masked_fill_id_colliding_with_matmul_and_embedding() {
    let mut plan = hand_plan(
        vec![
            planned("x", 0, 64, 0, 1),
            planned("mask", 64, 64, 0, 1),
            planned("out", 128, 64, 1, 1),
        ],
        vec![
            eff_fill("shared1", "x", "mask", "out"),
            eff_fill("shared2", "x", "mask", "out"),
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
    plan.embedding_ops = vec![EffectiveEmbedding {
        call_id: "shared2".to_string(),
        op_index: 1,
        idx: "x".to_string(),
        weight: "x".to_string(),
        out: "x".to_string(),
    }];
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateMaskedFillCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicateMaskedFillCall(shared1) vs matmul, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateMaskedFillCall { call_id } if call_id == "shared2"
        )),
        "phải có DuplicateMaskedFillCall(shared2) vs embedding, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn calls_without_masked_fill_leave_masked_fill_ops_empty() {
    let plan = plan_step_calls(&input(KernelPath::Fast), &tensors(), &PlanCalls::default())
        .expect("đường plan_step_calls phải Ok");
    assert!(
        plan.embedding_ops.is_empty(),
        "guard: plan_step_calls không có embedding_ops"
    );
    assert!(
        plan.masked_fill_ops.is_empty(),
        "guard: plan_step_calls không có masked_fill_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_embedding phải qua verifier: {errors:?}"
    );
}

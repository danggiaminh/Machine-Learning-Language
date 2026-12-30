//! Planner/verifier copy tường minh của user op (`out = copy(src)`,
//! 2-D `[R, C]` -> `[R, C]`) v1. Đây là user op, khác hẳn
//! `CopyInsertion` do planner chèn quanh matmul.
//!
//! Covers: valid [2,2] and [2,4]; elem src!=out rejected; elem outside
//! {1,2,4,8} rejected (0 and 16); elem 1 accepted at planner level
//! (planner is elem-size based: bool/i8 share elem 1 and are not
//! distinguished here — the kernel handles the real dtype at the runner,
//! normalising non-zero bool bytes to 1 per `copy.h`); shape mismatch
//! rejected; wrong src stride and wrong out stride rejected;
//! cols>=2^63 (rows=0) rejected via try_from (regression pattern);
//! unknown src/out typed errors (src->A, out->Out); duplicate id;
//! collisions executed (matmul + sample + copy-copy); not-live src and
//! out; zero rows accepted; zero cols accepted (kernel numel=0 returns
//! OK at the runner per `copy.h`); verifier out∩src same-tensor flagged
//! ICE-0501; verifier out∩src zero-size same-tensor not flagged; and the
//! `plan_step_calls` guard (`copy_ops` empty). No
//! kernel/backend is run.

use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{
    CopyCallSpec, CopyOperand, CopyOperandSpec, CopyTiming, EffectiveCopyCall, EffectiveMatmul,
    EffectiveSample, KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig,
    PlannedTensor, PlannerError, SampleCallSpec, SampleOperandSpec, SessionPlanInput, StepPlan,
    TensorSpec, VerifyErrorKind, plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> CopyOperandSpec {
    CopyOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `out = copy(src)` with src/out [2,2] elem4 (16 bytes each).
fn call(id: &str, op_index: u32) -> CopyCallSpec {
    CopyCallSpec {
        id: id.to_string(),
        op_index,
        src: operand("src", 2, 2, 4),
        out: operand("out", 2, 2, 4),
    }
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("src", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
    samples: &[SampleCallSpec],
    copies: &[CopyCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            matmuls,
            samples,
            copies,
            ..Default::default()
        },
    )
}

#[test]
fn valid_copy_2x2_is_ok() {
    let plan = plan(&tensors(), &[], &[], &[call("cp1", 1)]).expect("copy hợp lệ [2,2] phải Ok");
    assert_eq!(plan.copy_ops.len(), 1);
    let eff = &plan.copy_ops[0];
    assert_eq!(eff.call_id, "cp1");
    assert_eq!(eff.op_index, 1);
    assert_eq!((eff.src.as_str(), eff.out.as_str()), ("src", "out"));
    assert!(plan.sample_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan copy hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_copy_2x4_is_ok() {
    // src/out [2,4] elem4 = 32 bytes each.
    let mut c = call("cp1", 1);
    c.src = operand("src", 2, 4, 4);
    c.out = operand("out", 2, 4, 4);
    let tensors = vec![
        TensorSpec::new("src", 32, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("copy hợp lệ [2,4] phải Ok");
    assert_eq!(plan.copy_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan copy [2,4] hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_elem_each_in_set_is_accepted() {
    // Planner is elem-size based: src==out elem in {1,2,4,8} all pass.
    // Elem 1 passing here includes bool and i8 indistinguishably — the
    // planner knows only the element size in bytes, not the real dtype;
    // the kernel handles the real dtype at the runner (bool non-zero
    // bytes normalised to 1 per copy.h).
    for elem in [1u64, 2, 4, 8] {
        let mut c = call("cp1", 1);
        c.src = operand("src", 2, 2, elem);
        c.out = operand("out", 2, 2, elem);
        let tensors = vec![
            TensorSpec::new("src", 4 * elem, 0, 1),
            TensorSpec::new("out", 4 * elem, 1, 1),
        ];
        let plan = plan(&tensors, &[], &[], &[c])
            .unwrap_or_else(|e| panic!("elem {elem} phải Ok, được: {e:?}"));
        assert_eq!(plan.copy_ops.len(), 1, "elem {elem}");
        let errors = verify_step(&plan);
        assert!(
            errors.is_empty(),
            "elem {elem}: plan phải qua verifier: {errors:?}"
        );
    }
}

#[test]
fn elem_mismatch_is_rejected() {
    // src elem 4 vs out elem 2: sizes follow each spec (16 vs 8 bytes) so
    // only the equal-elem rule fires.
    let mut c = call("cp1", 1);
    c.out = operand("out", 2, 2, 2);
    let tensors = vec![
        TensorSpec::new("src", 16, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("elem src!=out phải Err");
    assert!(
        matches!(&err, PlannerError::CopyShape { call_id, detail } if call_id == "cp1" && detail.contains("equal src/out")),
        "phải là CopyShape(cp1, equal src/out...), được: {err:?}"
    );
}

#[test]
fn elem_outside_set_is_rejected() {
    // elem 0 and 16 are outside {1,2,4,8} even though src==out and all
    // sizes are consistent.
    for elem in [0u64, 16] {
        let mut c = call("cp1", 1);
        c.src = operand("src", 2, 2, elem);
        c.out = operand("out", 2, 2, elem);
        let tensors = vec![
            TensorSpec::new("src", 4 * elem, 0, 1),
            TensorSpec::new("out", 4 * elem, 1, 1),
        ];
        let msg = format!("elem {elem} phải Err");
        let err = plan(&tensors, &[], &[], &[c]).expect_err(&msg);
        assert!(
            matches!(&err, PlannerError::CopyShape { call_id, detail } if call_id == "cp1" && detail.contains("{1,2,4,8}")),
            "elem {elem}: phải là CopyShape(cp1, {{1,2,4,8}}...), được: {err:?}"
        );
    }
}

#[test]
fn shape_mismatch_is_rejected() {
    // out [3,2] vs src [2,2]: tensor size follows 3*2*4=24 bytes so only
    // the equal-dims rule fires.
    let mut c = call("cp1", 1);
    c.out = operand("out", 3, 2, 4);
    let tensors = vec![
        TensorSpec::new("src", 16, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("out shape lệch phải Err");
    assert!(
        matches!(&err, PlannerError::CopyShape { call_id, detail } if call_id == "cp1" && detail.contains("out shape must equal src shape")),
        "phải là CopyShape(cp1, out shape...), được: {err:?}"
    );
}

#[test]
fn src_stride_wrong_is_rejected() {
    // Padded row stride (stride0=3 != cols=2); v1 requires
    // stride0==cols && stride1==1 for src.
    let mut c = call("cp1", 1);
    c.src.stride0 = 3;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("src stride0=3 != cols=2 phải Err");
    assert!(
        matches!(&err, PlannerError::CopyShape { call_id, detail } if call_id == "cp1" && detail.contains("non-contiguous")),
        "phải là CopyShape(cp1, non-contiguous...), được: {err:?}"
    );
}

#[test]
fn out_stride_wrong_is_rejected() {
    let mut c = call("cp1", 1);
    c.out.stride0 = 3;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("out stride0=3 != cols=2 phải Err");
    assert!(
        matches!(&err, PlannerError::CopyShape { call_id, detail } if call_id == "cp1" && detail.contains("non-contiguous")),
        "phải là CopyShape(cp1, non-contiguous...), được: {err:?}"
    );
}

#[test]
fn cols_beyond_i64_is_rejected_not_wrapped() {
    // Regression: cols=2^63 on zero-size tensors (rows=0) must not
    // wrap through a bare `cols as i64`; the planner must return
    // CopyShape via i64::try_from.
    let huge = 1u64 << 63;
    let c = CopyCallSpec {
        id: "cp1".to_string(),
        op_index: 1,
        src: CopyOperandSpec {
            tensor: "src".to_string(),
            rows: 0,
            cols: huge,
            stride0: i64::MIN,
            stride1: 1,
            element_size_bytes: 4,
        },
        out: CopyOperandSpec {
            tensor: "out".to_string(),
            rows: 0,
            cols: huge,
            stride0: i64::MIN,
            stride1: 1,
            element_size_bytes: 4,
        },
    };
    let tensors = vec![
        TensorSpec::new("src", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("cols>=2^63 phải bị chối");
    assert!(
        matches!(&err, PlannerError::CopyShape { call_id, detail } if call_id == "cp1" && detail.contains("exceeds i64")),
        "phải là CopyShape(cp1, exceeds i64...), được: {err:?}"
    );
}

#[test]
fn unknown_src_tensor_is_typed_error() {
    let mut c = call("cp1", 1);
    c.src.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor src không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownCopyTensor { ref call_id, operand: CopyOperand::A, ref name }
            if call_id == "cp1" && name == "missing"
        ),
        "phải là UnknownCopyTensor(cp1,A,missing), được: {err:?}"
    );
}

#[test]
fn unknown_out_tensor_is_typed_error() {
    let mut c = call("cp1", 1);
    c.out.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor out không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownCopyTensor { ref call_id, operand: CopyOperand::Out, ref name }
            if call_id == "cp1" && name == "missing"
        ),
        "phải là UnknownCopyTensor(cp1,Out,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_copy_id_is_typed_error() {
    // Copy-copy collision executed.
    let err = plan(&tensors(), &[], &[], &[call("dup", 1), call("dup", 1)])
        .expect_err("trùng id copy phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCopyCall { id } if id == "dup"),
        "phải là DuplicateCopyCall(dup), được: {err:?}"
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
fn copy_id_colliding_with_matmul_id_is_rejected() {
    // The copy duplicate check runs in validate_copy_calls before matmul
    // expansion, so the collision error fires first.
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("src", 2, 2),
        b: matmul_operand("src", 2, 2),
        out: matmul_operand("src", 2, 2),
    };
    let err = plan(
        &tensors(),
        std::slice::from_ref(&matmul),
        &[],
        &[call("shared1", 1)],
    )
    .expect_err("copy id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCopyCall { id } if id == "shared1"),
        "va chạm matmul phải là DuplicateCopyCall(shared1), được: {err:?}"
    );
}

fn sample_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> SampleOperandSpec {
    SampleOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

#[test]
fn copy_id_colliding_with_sample_id_is_rejected() {
    // Sample validates fully (logits "src" [2,2] elem4 = 16 bytes, out
    // "out" [2,1] elem8 = 16 bytes — both match tensors()), then the
    // copy/sample id collision fires in validate_copy_calls.
    let sample = SampleCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        logits: sample_operand("src", 2, 2, 4),
        out: SampleOperandSpec {
            tensor: "out".to_string(),
            rows: 2,
            cols: 1,
            stride0: 1,
            stride1: 1,
            element_size_bytes: 8,
        },
        temperature: 1.0,
        top_k: 0,
        seed: 42,
    };
    let err = plan(
        &tensors(),
        &[],
        std::slice::from_ref(&sample),
        &[call("shared1", 1)],
    )
    .expect_err("copy id == sample id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateCopyCall { id } if id == "shared1"),
        "va chạm sample phải là DuplicateCopyCall(shared1), được: {err:?}"
    );
}

#[test]
fn not_live_src_is_rejected() {
    // src dies before op 1 (last=0) but the copy runs at op 1.
    let tensors = vec![
        TensorSpec::new("src", 16, 0, 0),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let err =
        plan(&tensors, &[], &[], &[call("cp1", 1)]).expect_err("src không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::CopyShape { call_id, detail } if call_id == "cp1" && detail.contains("live range")),
        "phải là CopyShape(cp1, live range...), được: {err:?}"
    );
}

#[test]
fn not_live_out_is_rejected() {
    // out dies before op 1 (last=0) but the copy runs at op 1.
    let tensors = vec![
        TensorSpec::new("src", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 0),
    ];
    let err =
        plan(&tensors, &[], &[], &[call("cp1", 1)]).expect_err("out không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::CopyShape { call_id, detail } if call_id == "cp1" && detail.contains("live range")),
        "phải là CopyShape(cp1, live range...), được: {err:?}"
    );
}

#[test]
fn zero_rows_is_accepted() {
    // rows=0: src/out [0,2] are both size 0 and pass planner/verifier;
    // the kernel returns OK with numel=0 at the runner (copy.h step 4).
    let mut c = call("cp1", 1);
    c.src = operand("src", 0, 2, 4);
    c.out = operand("out", 0, 2, 4);
    let tensors = vec![
        TensorSpec::new("src", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("copy rows=0 phải Ok");
    assert_eq!(plan.copy_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan zero-rows phải qua verifier: {errors:?}"
    );
}

#[test]
fn zero_cols_is_accepted() {
    // cols=0 with strides (0,1): src/out [2,0] are both size 0 and pass
    // planner/verifier; the kernel returns OK with numel=0 at the runner.
    let mut c = call("cp1", 1);
    c.src = operand("src", 2, 0, 4);
    c.out = operand("out", 2, 0, 4);
    let tensors = vec![
        TensorSpec::new("src", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("copy cols=0 phải Ok");
    assert_eq!(plan.copy_ops.len(), 1);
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

fn hand_plan(tensors: Vec<PlannedTensor>, copy_ops: Vec<EffectiveCopyCall>) -> StepPlan {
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
        argmax_ops: Vec::new(),
        dense_attn_ops: Vec::new(),
        sample_ops: Vec::new(),
        copy_ops,
        topk_ops: Vec::new(),
        paged_attn_ops: Vec::new(),
        paged_kv_write_ops: Vec::new(),
        autocast_dtype: None,
        kernel_path: KernelPath::Ref,
    }
}

fn eff_copy(id: &str, src: &str, out: &str) -> EffectiveCopyCall {
    EffectiveCopyCall {
        call_id: id.to_string(),
        op_index: 1,
        src: src.to_string(),
        out: out.to_string(),
    }
}

#[test]
fn verifier_flags_copy_out_src_same_tensor() {
    // out==src (same tensor, size > 0): the kernel forbids out∩src alias
    // absolutely (copy is always out-of-place), so the same-tensor case
    // must be flagged even though the ranges coincide trivially.
    let plan = hand_plan(
        vec![planned("t", 0, 64, 0, 1)],
        vec![eff_copy("cp1", "t", "t")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::CopyOperandOverlap { call_id, src, out, op_index }
            if call_id == "cp1" && src == "t" && out == "t" && *op_index == 1
        )),
        "phải có CopyOperandOverlap(cp1,t,t,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_copy_out_src_byte_overlap() {
    // out overlaps src's byte range (both size > 0): src at [0,128), out
    // at [64,192).
    let plan = hand_plan(
        vec![planned("src", 0, 128, 0, 1), planned("out", 64, 128, 1, 1)],
        vec![eff_copy("cp1", "src", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::CopyOperandOverlap { call_id, src, out, op_index }
            if call_id == "cp1" && src == "src" && out == "out" && *op_index == 1
        )),
        "phải có CopyOperandOverlap(cp1,src,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_does_not_flag_copy_out_src_zero_size_same_tensor() {
    // Zero-size same tensor (rows=0 or cols=0 in planner terms): no
    // CopyOperandOverlap. The kernel returns OK for numel=0 (copy.h step
    // 4) before the alias check (step 7), so the verifier must not flag
    // even the same-tensor case at size 0.
    let plan = hand_plan(
        vec![planned("t", 0, 0, 0, 1)],
        vec![eff_copy("cp1", "t", "t")],
    );
    let errors = verify_step(&plan);
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::CopyOperandOverlap { .. })),
        "size 0 cùng tensor không được tạo lỗi overlap, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.is_empty(),
        "plan zero-size phải sạch lỗi verifier, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_flags_copy_duplicate_unknown_and_not_live() {
    // Duplicate id (copy-copy) + out unknown in the second call + src
    // dead before op 1 (last=0) in the first call.
    let plan = hand_plan(
        vec![planned("src", 0, 64, 0, 0), planned("out", 64, 64, 1, 1)],
        vec![
            eff_copy("cp1", "src", "out"),
            eff_copy("cp1", "src", "missing"),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateCopyCall { call_id } if call_id == "cp1"
        )),
        "phải có DuplicateCopyCall(cp1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownCopyTensor { call_id, tensor }
            if call_id == "cp1" && tensor == "missing"
        )),
        "phải có UnknownCopyTensor(cp1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::CopyLiveRange { call_id, tensor, op_index }
            if call_id == "cp1" && tensor == "src" && *op_index == 1
        )),
        "phải có CopyLiveRange(cp1,src,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_copy_id_colliding_with_matmul_and_sample() {
    let mut plan = hand_plan(
        vec![planned("src", 0, 64, 0, 1), planned("out", 64, 64, 1, 1)],
        vec![
            eff_copy("shared1", "src", "out"),
            eff_copy("shared2", "src", "out"),
        ],
    );
    plan.matmuls = vec![EffectiveMatmul {
        call_id: "shared1".to_string(),
        op_index: 1,
        a: "src".to_string(),
        b: "src".to_string(),
        out: "src".to_string(),
        route: MatmulRoute::Blas,
    }];
    plan.sample_ops = vec![EffectiveSample {
        call_id: "shared2".to_string(),
        op_index: 1,
        logits: "src".to_string(),
        out: "out".to_string(),
        temperature: 1.0,
        top_k: 0,
        seed: 42,
    }];
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateCopyCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicateCopyCall(shared1) vs matmul, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateCopyCall { call_id } if call_id == "shared2"
        )),
        "phải có DuplicateCopyCall(shared2) vs sample, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn calls_without_copy_leave_copy_ops_empty() {
    // `plan_step_calls` với `copies` rỗng: its
    // sample_ops are preserved and copy_ops stays empty.
    let sample = SampleCallSpec {
        id: "s1".to_string(),
        op_index: 1,
        logits: sample_operand("src", 2, 2, 4),
        out: SampleOperandSpec {
            tensor: "out".to_string(),
            rows: 2,
            cols: 1,
            stride0: 1,
            stride1: 1,
            element_size_bytes: 8,
        },
        temperature: 1.0,
        top_k: 0,
        seed: 42,
    };
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors(),
        &PlanCalls {
            samples: &[sample],
            ..Default::default()
        },
    )
    .expect("đường plan_step_calls phải Ok");
    assert_eq!(
        plan.sample_ops.len(),
        1,
        "guard: sample_ops giữ nguyên qua with_sample"
    );
    assert!(
        plan.copy_ops.is_empty(),
        "guard: plan_step_calls không có copy_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_sample phải qua verifier: {errors:?}"
    );
}

fn row_major_matmul(id: &str, op_index: u32) -> MatmulCallSpec {
    MatmulCallSpec {
        id: id.to_string(),
        op_index,
        a: matmul_operand("a", 2, 3),
        b: matmul_operand("b", 3, 4),
        out: matmul_operand("out", 2, 4),
    }
}

fn matmul_tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ]
}

#[test]
fn valid_matmul_plan_is_ok() {
    let plan = plan(&matmul_tensors(), &[row_major_matmul("mm1", 1)], &[], &[])
        .expect("matmul hợp lệ phải Ok");
    assert_eq!(plan.matmuls.len(), 1);
    assert!(plan.copies.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan matmul hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn matmul_not_live_a_is_rejected_by_planner() {
    // a chết trước op 1 (last=0) nhưng matmul chạy ở op_index=1.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 0),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let err = plan(&tensors, &[row_major_matmul("mm1", 1)], &[], &[])
        .expect_err("a không sống tại op 1 phải Err ở planner");
    assert!(
        matches!(
            &err,
            PlannerError::MatmulShape { call_id, detail }
                if call_id == "mm1"
                    && detail.contains("operand A tensor a live range [0, 0] does not cover op_index 1")
        ),
        "phải là MatmulShape(mm1, live range...), được: {err:?}"
    );
}

#[test]
fn matmul_not_live_out_with_output_copy_layout_is_rejected_by_planner() {
    // out cột-chính (layout phải chèn copy đầu ra) nhưng chết trước op 1.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 0, 0),
    ];
    let mut mm = row_major_matmul("mm1", 1);
    mm.out.stride0 = 1;
    mm.out.stride1 = 2;
    let err =
        plan(&tensors, &[mm], &[], &[]).expect_err("out không sống tại op 1 phải Err ở planner");
    assert!(
        matches!(
            &err,
            PlannerError::MatmulShape { call_id, detail }
                if call_id == "mm1"
                    && detail.contains("operand Out tensor out live range [0, 0] does not cover op_index 1")
        ),
        "phải là MatmulShape(mm1, live range...), được: {err:?}"
    );
}

#[test]
fn matmul_generated_input_copy_is_live_and_verifies() {
    // a broadcast cần copy đầu vào; nguồn sống tại op 1 nên plan phải Ok và
    // bản copy tổng hợp phải qua verifier.
    let mut mm = row_major_matmul("mm1", 1);
    mm.a.stride0 = 0;
    let plan = plan(&matmul_tensors(), &[mm], &[], &[]).expect("matmul kèm input copy phải Ok");
    assert!(
        plan.copies
            .iter()
            .any(|c| c.operand == CopyOperand::A && c.timing == CopyTiming::BeforeMatmul),
        "phải chèn copy đầu vào A: {:?}",
        plan.copies
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan matmul kèm input copy phải qua verifier: {errors:?}"
    );
}

#[test]
fn matmul_dead_copy_source_is_rejected_by_planner() {
    // Cùng layout broadcast nhưng nguồn a chết trước op 1: planner phải từ
    // chối trước khi sinh copy (thay vì để verifier báo MatmulCopyLiveRange).
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 0),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let mut mm = row_major_matmul("mm1", 1);
    mm.a.stride0 = 0;
    let err =
        plan(&tensors, &[mm], &[], &[]).expect_err("nguồn copy a chết tại op 1 phải Err ở planner");
    assert!(
        matches!(
            &err,
            PlannerError::MatmulShape { call_id, detail }
                if call_id == "mm1"
                    && detail.contains("operand A tensor a live range [0, 0] does not cover op_index 1")
        ),
        "phải là MatmulShape(mm1, live range...), được: {err:?}"
    );
}

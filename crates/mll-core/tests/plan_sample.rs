//! Planner/verifier sample (`out = sample(logits, temperature, top_k,
//! seed)`, 2-D `[R, C]` -> `[R, 1]`) v1.
//!
//! Covers: valid [2,4] temperature 1.0 top_k 0 seed 42; valid elem 8
//! temperature 1e300; valid top_k i64::MAX; temperature 0/negative/NaN/+inf
//! rejected; temperature finite 1e40 rejected at elem 4 but accepted at
//! elem 8; top_k -1 rejected; logits elem 1 and 16 rejected; out elem 4
//! rejected; out rows mismatch rejected; out cols=2 rejected; out wrong
//! stride rejected; logits stride0=0 (rows>0) rejected; logits
//! cols>=2^63 (rows=0) rejected via try_from (regression pattern);
//! unknown logits/out typed errors (logits->A, out->Out); duplicate id;
//! collisions executed (matmul + dense_attn + sample-sample); not-live
//! logits and out; zero rows accepted; zero cols accepted (kernel
//! E_INDEX at the runner); verifier out∩logits same-tensor flagged;
//! verifier out∩logits zero-cols not flagged; and the
//! `plan_step_calls` guard (`sample_ops` empty). No
//! kernel/backend is run; the kernel RNG is outside.

use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{
    CopyOperand, DenseAttnCallSpec, DenseAttnOperandSpec, EffectiveDenseAttn, EffectiveMatmul,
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

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> SampleOperandSpec {
    SampleOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `[R, 1]` i64 out spec: cols 1, strides (1,1), elem 8.
fn out_operand(tensor: &str, rows: u64) -> SampleOperandSpec {
    SampleOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols: 1,
        stride0: 1,
        stride1: 1,
        element_size_bytes: 8,
    }
}

/// `out = sample(logits, 1.0, 0, 42)` with logits [2,4] elem4 (32 bytes)
/// and out [2,1] elem8 (16 bytes).
fn call(id: &str, op_index: u32) -> SampleCallSpec {
    SampleCallSpec {
        id: id.to_string(),
        op_index,
        logits: operand("logits", 2, 4, 4),
        out: out_operand("out", 2),
        temperature: 1.0,
        top_k: 0,
        seed: 42,
    }
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("logits", 32, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
    dense_attns: &[DenseAttnCallSpec],
    samples: &[SampleCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            matmuls,
            dense_attns,
            samples,
            ..Default::default()
        },
    )
}

#[test]
fn valid_sample_2x4_is_ok() {
    let plan = plan(&tensors(), &[], &[], &[call("s1", 1)]).expect("sample hợp lệ [2,4] phải Ok");
    assert_eq!(plan.sample_ops.len(), 1);
    let eff = &plan.sample_ops[0];
    assert_eq!(eff.call_id, "s1");
    assert_eq!(eff.op_index, 1);
    assert_eq!((eff.logits.as_str(), eff.out.as_str()), ("logits", "out"));
    assert_eq!(eff.temperature, 1.0);
    assert_eq!(eff.top_k, 0);
    assert_eq!(eff.seed, 42);
    assert!(plan.dense_attn_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan sample hợp lệ phải qua verifier: {errors:?}"
    );
}

fn temp_case_tensors(elem: u64) -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("logits", 8 * elem, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ]
}

fn temp_case_call(elem: u64, temperature: f64) -> SampleCallSpec {
    SampleCallSpec {
        id: "s1".to_string(),
        op_index: 1,
        logits: operand("logits", 2, 4, elem),
        out: out_operand("out", 2),
        temperature,
        top_k: 0,
        seed: 42,
    }
}

#[test]
fn valid_elem8_temperature_1e300_is_ok() {
    // elem 8 (f64 compute): the kernel accepts every finite positive
    // temperature, including 1e300.
    let plan = plan(&temp_case_tensors(8), &[], &[], &[temp_case_call(8, 1e300)])
        .expect("sample elem8 temperature 1e300 phải Ok");
    assert_eq!(plan.sample_ops.len(), 1);
    assert_eq!(plan.sample_ops[0].temperature, 1e300);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan elem8 1e300 phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_top_k_i64_max_is_ok() {
    // top_k has no upper bound at the planner/kernel (values > C are
    // clamped to C by the kernel), so i64::MAX is accepted.
    let mut c = call("s1", 1);
    c.top_k = i64::MAX;
    let plan = plan(&tensors(), &[], &[], &[c]).expect("sample top_k i64::MAX phải Ok");
    assert_eq!(plan.sample_ops.len(), 1);
    assert_eq!(plan.sample_ops[0].top_k, i64::MAX);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan top_k lớn phải qua verifier: {errors:?}"
    );
}

#[test]
fn temperature_zero_is_rejected() {
    let mut c = call("s1", 1);
    c.temperature = 0.0;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("temperature 0 phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("temperature")),
        "phải là SampleShape(s1, temperature...), được: {err:?}"
    );
}

#[test]
fn temperature_negative_is_rejected() {
    let mut c = call("s1", 1);
    c.temperature = -1.0;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("temperature âm phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("temperature")),
        "phải là SampleShape(s1, temperature...), được: {err:?}"
    );
}

#[test]
fn temperature_nan_is_rejected() {
    let mut c = call("s1", 1);
    c.temperature = f64::NAN;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("temperature NaN phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("temperature")),
        "phải là SampleShape(s1, temperature...), được: {err:?}"
    );
}

#[test]
fn temperature_positive_infinity_is_rejected() {
    let mut c = call("s1", 1);
    c.temperature = f64::INFINITY;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("temperature +inf phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("temperature")),
        "phải là SampleShape(s1, temperature...), được: {err:?}"
    );
}

#[test]
fn temperature_finite_over_f32_max_depends_on_elem() {
    // 1e40 is finite and > f32::MAX: with float compute (elem in {2,4})
    // the kernel step-4 check rejects it; with elem 8 (f64 compute) it is
    // accepted.
    let err = plan(&temp_case_tensors(4), &[], &[], &[temp_case_call(4, 1e40)])
        .expect_err("temperature elem4 hữu hạn 1e40 phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("f32::MAX")),
        "phải là SampleShape(s1, f32::MAX...), được: {err:?}"
    );
    let plan = plan(&temp_case_tensors(8), &[], &[], &[temp_case_call(8, 1e40)])
        .expect("temperature elem8 1e40 phải Ok");
    assert_eq!(plan.sample_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan elem8 1e40 phải qua verifier: {errors:?}"
    );
}

#[test]
fn top_k_negative_is_rejected() {
    let mut c = call("s1", 1);
    c.top_k = -1;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("top_k -1 phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("top_k")),
        "phải là SampleShape(s1, top_k...), được: {err:?}"
    );
}

#[test]
fn logits_elem_outside_set_is_rejected() {
    // elem 1 and 16 are outside {2,4,8} even though sizes are consistent.
    for elem in [1u64, 16] {
        let mut c = call("s1", 1);
        c.logits = operand("logits", 2, 4, elem);
        let tensors = vec![
            TensorSpec::new("logits", 8 * elem, 0, 1),
            TensorSpec::new("out", 16, 1, 1),
        ];
        let msg = format!("logits elem {elem} phải Err");
        let err = plan(&tensors, &[], &[], &[c]).expect_err(&msg);
        assert!(
            matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("{2,4,8}")),
            "elem {elem}: phải là SampleShape(s1, {{2,4,8}}...), được: {err:?}"
        );
    }
}

#[test]
fn out_elem_not_8_is_rejected() {
    // out elem 4 instead of i64 8: tensor size follows 2*1*4=8 bytes so
    // only the elem rule fires.
    let mut c = call("s1", 1);
    c.out.element_size_bytes = 4;
    let tensors = vec![
        TensorSpec::new("logits", 32, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("out elem!=8 phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("element size 8")),
        "phải là SampleShape(s1, element size 8...), được: {err:?}"
    );
}

#[test]
fn out_rows_mismatch_is_rejected() {
    // out rows 3 vs logits rows 2: only the rows rule fires.
    let mut c = call("s1", 1);
    c.out = out_operand("out", 3);
    let tensors = vec![
        TensorSpec::new("logits", 32, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("out rows lệch phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("rows")),
        "phải là SampleShape(s1, rows...), được: {err:?}"
    );
}

#[test]
fn out_cols_2_is_rejected() {
    // out must be [R,1]; a [2,2] spec with strides (1,1) isolates the
    // cols rule (tensor size follows 2*2*8=32 bytes).
    let mut c = call("s1", 1);
    c.out = SampleOperandSpec {
        tensor: "out".to_string(),
        rows: 2,
        cols: 2,
        stride0: 1,
        stride1: 1,
        element_size_bytes: 8,
    };
    let tensors = vec![
        TensorSpec::new("logits", 32, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("out cols=2 phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("cols must be 1")),
        "phải là SampleShape(s1, cols must be 1...), được: {err:?}"
    );
}

#[test]
fn out_stride_wrong_is_rejected() {
    let mut c = call("s1", 1);
    c.out.stride0 = 2;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("out stride (2,1) phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("strides (1,1)")),
        "phải là SampleShape(s1, strides (1,1)...), được: {err:?}"
    );
}

#[test]
fn logits_stride0_zero_is_rejected() {
    // stride0=0 with rows>0 and cols=4: v1 requires stride0==cols.
    let mut c = call("s1", 1);
    c.logits.stride0 = 0;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("logits stride0=0 (rows>0) phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("non-contiguous")),
        "phải là SampleShape(s1, non-contiguous...), được: {err:?}"
    );
}

#[test]
fn cols_beyond_i64_is_rejected_not_wrapped() {
    // Regression: cols=2^63 on zero-size tensors must not wrap
    // through a bare `cols as i64`; the planner must return SampleShape
    // via i64::try_from.
    let huge = 1u64 << 63;
    let c = SampleCallSpec {
        id: "s1".to_string(),
        op_index: 1,
        logits: SampleOperandSpec {
            tensor: "logits".to_string(),
            rows: 0,
            cols: huge,
            stride0: i64::MIN,
            stride1: 1,
            element_size_bytes: 4,
        },
        out: out_operand("out", 0),
        temperature: 1.0,
        top_k: 0,
        seed: 42,
    };
    let tensors = vec![
        TensorSpec::new("logits", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("cols>=2^63 phải bị chối");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("exceeds i64")),
        "phải là SampleShape(s1, exceeds i64...), được: {err:?}"
    );
}

#[test]
fn unknown_logits_tensor_is_typed_error() {
    let mut c = call("s1", 1);
    c.logits.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor logits không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownSampleTensor { ref call_id, operand: CopyOperand::A, ref name }
            if call_id == "s1" && name == "missing"
        ),
        "phải là UnknownSampleTensor(s1,A,missing), được: {err:?}"
    );
}

#[test]
fn unknown_out_tensor_is_typed_error() {
    let mut c = call("s1", 1);
    c.out.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor out không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownSampleTensor { ref call_id, operand: CopyOperand::Out, ref name }
            if call_id == "s1" && name == "missing"
        ),
        "phải là UnknownSampleTensor(s1,Out,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_sample_id_is_typed_error() {
    let err = plan(&tensors(), &[], &[], &[call("dup", 1), call("dup", 1)])
        .expect_err("trùng id sample phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateSampleCall { id } if id == "dup"),
        "phải là DuplicateSampleCall(dup), được: {err:?}"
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
fn sample_id_colliding_with_matmul_id_is_rejected() {
    // The sample duplicate check runs in validate_sample_calls before
    // matmul expansion, so the collision error fires first.
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("logits", 2, 4),
        b: matmul_operand("logits", 2, 4),
        out: matmul_operand("logits", 2, 4),
    };
    let err = plan(
        &tensors(),
        std::slice::from_ref(&matmul),
        &[],
        &[call("shared1", 1)],
    )
    .expect_err("sample id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateSampleCall { id } if id == "shared1"),
        "va chạm matmul phải là DuplicateSampleCall(shared1), được: {err:?}"
    );
}

fn dense_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> DenseAttnOperandSpec {
    DenseAttnOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

#[test]
fn sample_id_colliding_with_dense_attn_id_is_rejected() {
    // Dense validates fully (all operands on "logits" [2,4] elem4 = 32
    // bytes), then the sample/dense id collision fires in
    // validate_sample_calls.
    let dense = DenseAttnCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        q: dense_operand("logits", 2, 4, 4),
        k: dense_operand("logits", 2, 4, 4),
        v: dense_operand("logits", 2, 4, 4),
        out: dense_operand("logits", 2, 4, 4),
        scale: 0.5,
        is_causal: false,
    };
    let err = plan(
        &tensors(),
        &[],
        std::slice::from_ref(&dense),
        &[call("shared1", 1)],
    )
    .expect_err("sample id == dense_attn id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateSampleCall { id } if id == "shared1"),
        "va chạm dense_attn phải là DuplicateSampleCall(shared1), được: {err:?}"
    );
}

#[test]
fn not_live_logits_is_rejected() {
    // logits dies before op 1 (last=0) but the sample runs at op 1.
    let tensors = vec![
        TensorSpec::new("logits", 32, 0, 0),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call("s1", 1)])
        .expect_err("logits không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("live range")),
        "phải là SampleShape(s1, live range...), được: {err:?}"
    );
}

#[test]
fn not_live_out_is_rejected() {
    // out dies before op 1 (last=0) but the sample runs at op 1.
    let tensors = vec![
        TensorSpec::new("logits", 32, 0, 1),
        TensorSpec::new("out", 16, 1, 0),
    ];
    let err =
        plan(&tensors, &[], &[], &[call("s1", 1)]).expect_err("out không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::SampleShape { call_id, detail } if call_id == "s1" && detail.contains("live range")),
        "phải là SampleShape(s1, live range...), được: {err:?}"
    );
}

#[test]
fn zero_rows_is_accepted() {
    // R=0: logits [0,4] and out [0,1] are both size 0; the kernel returns
    // OK without generating numbers at the runner.
    let mut c = call("s1", 1);
    c.logits = operand("logits", 0, 4, 4);
    c.out = out_operand("out", 0);
    let tensors = vec![
        TensorSpec::new("logits", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("sample R=0 phải Ok");
    assert_eq!(plan.sample_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan zero-rows phải qua verifier: {errors:?}"
    );
}

#[test]
fn zero_cols_is_accepted() {
    // C=0 with R>0: logits [2,0] stride (0,1) is size 0 and passes the
    // planner; the kernel returns E_INDEX (step 5b) at the runner.
    let mut c = call("s1", 1);
    c.logits = operand("logits", 2, 0, 4);
    let tensors = vec![
        TensorSpec::new("logits", 0, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("sample C=0 phải Ok");
    assert_eq!(plan.sample_ops.len(), 1);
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

fn hand_plan(tensors: Vec<PlannedTensor>, sample_ops: Vec<EffectiveSample>) -> StepPlan {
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
        sample_ops,
        copy_ops: Vec::new(),
        topk_ops: Vec::new(),
        paged_attn_ops: Vec::new(),
        paged_kv_write_ops: Vec::new(),
        autocast_dtype: None,
        kernel_path: KernelPath::Ref,
    }
}

fn eff_sample(id: &str, logits: &str, out: &str) -> EffectiveSample {
    EffectiveSample {
        call_id: id.to_string(),
        op_index: 1,
        logits: logits.to_string(),
        out: out.to_string(),
        temperature: 1.0,
        top_k: 0,
        seed: 42,
    }
}

#[test]
fn verifier_flags_sample_out_logits_same_tensor() {
    // out==logits (same tensor, size > 0): the kernel forbids
    // out∩logits alias, so the same-tensor case must be flagged even
    // though the ranges coincide trivially.
    let plan = hand_plan(
        vec![planned("t", 0, 64, 0, 1)],
        vec![eff_sample("s1", "t", "t")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::SampleOperandOverlap { call_id, logits, out, op_index }
            if call_id == "s1" && logits == "t" && out == "t" && *op_index == 1
        )),
        "phải có SampleOperandOverlap(s1,t,t,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_sample_out_logits_byte_overlap() {
    // out overlaps logits' byte range (both size > 0): logits at
    // [0,128), out at [64,192).
    let plan = hand_plan(
        vec![
            planned("logits", 0, 128, 0, 1),
            planned("out", 64, 128, 1, 1),
        ],
        vec![eff_sample("s1", "logits", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::SampleOperandOverlap { call_id, logits, out, op_index }
            if call_id == "s1" && logits == "logits" && out == "out" && *op_index == 1
        )),
        "phải có SampleOperandOverlap(s1,logits,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_does_not_flag_sample_out_logits_zero_cols() {
    // Zero-cols case: logits size 0 (C=0 with R>0 in planner terms) at
    // offset 0, out size > 0 also at offset 0 — no SampleOperandOverlap.
    // The kernel returns E_INDEX (step 5b) before the alias check, so
    // the verifier must not flag the overlap.
    let plan = hand_plan(
        vec![planned("logits", 0, 0, 0, 1), planned("out", 0, 64, 1, 1)],
        vec![eff_sample("s1", "logits", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::SampleOperandOverlap { .. })),
        "logits size 0 (C=0) không được tạo lỗi overlap, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.is_empty(),
        "plan C=0 phải sạch lỗi verifier, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_flags_sample_duplicate_unknown_and_not_live() {
    // Duplicate id (sample-sample) + out unknown in the second call +
    // logits dead before op 1 (last=0) in the first call.
    let plan = hand_plan(
        vec![planned("logits", 0, 64, 0, 0), planned("out", 64, 64, 1, 1)],
        vec![
            eff_sample("s1", "logits", "out"),
            eff_sample("s1", "logits", "missing"),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateSampleCall { call_id } if call_id == "s1"
        )),
        "phải có DuplicateSampleCall(s1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownSampleTensor { call_id, tensor }
            if call_id == "s1" && tensor == "missing"
        )),
        "phải có UnknownSampleTensor(s1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::SampleLiveRange { call_id, tensor, op_index }
            if call_id == "s1" && tensor == "logits" && *op_index == 1
        )),
        "phải có SampleLiveRange(s1,logits,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_sample_id_colliding_with_matmul_and_dense_attn() {
    let mut plan = hand_plan(
        vec![planned("logits", 0, 64, 0, 1), planned("out", 64, 64, 1, 1)],
        vec![
            eff_sample("shared1", "logits", "out"),
            eff_sample("shared2", "logits", "out"),
        ],
    );
    plan.matmuls = vec![EffectiveMatmul {
        call_id: "shared1".to_string(),
        op_index: 1,
        a: "logits".to_string(),
        b: "logits".to_string(),
        out: "logits".to_string(),
        route: MatmulRoute::Blas,
    }];
    plan.dense_attn_ops = vec![EffectiveDenseAttn {
        call_id: "shared2".to_string(),
        op_index: 1,
        q: "logits".to_string(),
        k: "logits".to_string(),
        v: "logits".to_string(),
        out: "out".to_string(),
        scale: 0.5,
        is_causal: false,
    }];
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateSampleCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicateSampleCall(shared1) vs matmul, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateSampleCall { call_id } if call_id == "shared2"
        )),
        "phải có DuplicateSampleCall(shared2) vs dense_attn, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn calls_without_sample_leave_sample_ops_empty() {
    // `plan_step_calls` với `samples` rỗng: its
    // dense_attn_ops are preserved and sample_ops stays empty.
    let dense = DenseAttnCallSpec {
        id: "da1".to_string(),
        op_index: 1,
        q: dense_operand("q", 2, 4, 4),
        k: dense_operand("k", 2, 4, 4),
        v: dense_operand("v", 2, 4, 4),
        out: dense_operand("dout", 2, 4, 4),
        scale: 0.5,
        is_causal: false,
    };
    let mut tensors = tensors();
    tensors.extend([
        TensorSpec::new("q", 32, 0, 1),
        TensorSpec::new("k", 32, 0, 1),
        TensorSpec::new("v", 32, 0, 1),
        TensorSpec::new("dout", 32, 1, 1),
    ]);
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors,
        &PlanCalls {
            dense_attns: &[dense],
            ..Default::default()
        },
    )
    .expect("đường plan_step_calls phải Ok");
    assert_eq!(
        plan.dense_attn_ops.len(),
        1,
        "guard: dense_attn_ops giữ nguyên qua with_dense_attn"
    );
    assert!(
        plan.sample_ops.is_empty(),
        "guard: plan_step_calls không có sample_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_dense_attn phải qua verifier: {errors:?}"
    );
}

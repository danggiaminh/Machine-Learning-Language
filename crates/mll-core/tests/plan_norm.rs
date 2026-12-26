//! Planner/verifier rmsnorm/layernorm v1.
//!
//! Covers: valid rms/ln plans, eps negative/inf rejected, eps 1e39 rejected
//! at elem 4 but accepted at elem 8, weight cols mismatch, weight rows=2
//! rejected, LN bias None rejected, RMS bias Some rejected, elem mismatch,
//! elem1 rejected, duplicate/colliding ids (matmul + scalar), unknown
//! weight, not-live operand, LN D-limit (elem4 cols 2^29+1, spec-only),
//! verifier out∩weight / out∩bias / x==out overlaps, and the
//! `plan_step_calls` guard (`norm_ops` empty). No
//! kernel/backend is run.

use mll_core::plan::{
    CopyOperand, EffectiveNorm, KernelPath, MatmulCallSpec, MatmulOperandSpec, NormCallSpec,
    NormKind, NormOperandSpec, PlanCalls, PlanConfig, PlannedTensor, PlannerError,
    ScalarOperandSpec, ScaleAxpyCallSpec, ScaleAxpyKind, SessionPlanInput, StepPlan, TensorSpec,
    VerifyErrorKind, plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> NormOperandSpec {
    NormOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `out = rmsnorm(x, weight, 1e-5)` on a 2x3 shape at elem 4: x/out are
/// 24 bytes each, weight is [1,3] = 12 bytes.
fn rms_call(id: &str, op_index: u32) -> NormCallSpec {
    NormCallSpec {
        id: id.to_string(),
        op_index,
        kind: NormKind::RmsNorm,
        eps: 1e-5,
        x: operand("x", 2, 3, 4),
        weight: operand("weight", 1, 3, 4),
        out: operand("out", 2, 3, 4),
        bias: None,
    }
}

/// `out = layernorm(x, weight, bias, 1e-5)` on a 2x3 shape at elem 4:
/// weight/bias are [1,3] = 12 bytes each.
fn ln_call(id: &str, op_index: u32) -> NormCallSpec {
    NormCallSpec {
        id: id.to_string(),
        op_index,
        kind: NormKind::LayerNorm,
        eps: 1e-5,
        x: operand("x", 2, 3, 4),
        weight: operand("weight", 1, 3, 4),
        out: operand("out", 2, 3, 4),
        bias: Some(operand("bias", 1, 3, 4)),
    }
}

fn tensors_rms() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("weight", 12, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ]
}

fn tensors_ln() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("weight", 12, 0, 1),
        TensorSpec::new("bias", 12, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    norms: &[NormCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            matmuls,
            scalars,
            norms,
            ..Default::default()
        },
    )
}

#[test]
fn valid_rmsnorm_is_ok() {
    let plan =
        plan(&tensors_rms(), &[], &[], &[rms_call("rn1", 1)]).expect("valid rmsnorm phải Ok");
    assert_eq!(plan.norm_ops.len(), 1);
    let eff = &plan.norm_ops[0];
    assert_eq!(eff.call_id, "rn1");
    assert_eq!(eff.op_index, 1);
    assert_eq!(eff.kind, NormKind::RmsNorm);
    assert_eq!(eff.eps, 1e-5);
    assert_eq!(
        (eff.x.as_str(), eff.weight.as_str(), eff.out.as_str()),
        ("x", "weight", "out")
    );
    assert_eq!(eff.bias, None);
    assert!(plan.softmax_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan rmsnorm hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_layernorm_is_ok() {
    let plan =
        plan(&tensors_ln(), &[], &[], &[ln_call("ln1", 1)]).expect("valid layernorm phải Ok");
    assert_eq!(plan.norm_ops.len(), 1);
    let eff = &plan.norm_ops[0];
    assert_eq!(eff.call_id, "ln1");
    assert_eq!(eff.kind, NormKind::LayerNorm);
    assert_eq!(eff.bias.as_deref(), Some("bias"));
    assert_eq!(eff.eps, 1e-5);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan layernorm hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn eps_negative_is_rejected() {
    let mut call = rms_call("rn1", 1);
    call.eps = -1.0;
    let err = plan(&tensors_rms(), &[], &[], &[call]).expect_err("eps âm phải Err");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, detail } if call_id == "rn1" && detail.contains("eps")),
        "phải là NormShape(rn1, eps...), được: {err:?}"
    );
}

#[test]
fn eps_inf_is_rejected() {
    let mut call = rms_call("rn1", 1);
    call.eps = f64::INFINITY;
    let err = plan(&tensors_rms(), &[], &[], &[call]).expect_err("eps inf phải Err");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, detail } if call_id == "rn1" && detail.contains("eps")),
        "phải là NormShape(rn1, eps...), được: {err:?}"
    );
}

#[test]
fn eps_huge_rejected_at_elem4_but_accepted_at_elem8() {
    // 1e39 > f32::MAX (~3.4e38): elem 4 (f32) must reject, elem 8 (f64)
    // accepts any finite eps >= 0.
    let mut call4 = rms_call("rn1", 1);
    call4.eps = 1e39;
    let err = plan(&tensors_rms(), &[], &[], &[call4]).expect_err("eps 1e39 ở elem4 phải Err");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, detail } if call_id == "rn1" && detail.contains("eps")),
        "phải là NormShape(rn1, eps...), được: {err:?}"
    );

    let mut call8 = rms_call("rn1", 1);
    call8.eps = 1e39;
    call8.x = operand("x", 2, 3, 8);
    call8.weight = operand("weight", 1, 3, 8);
    call8.out = operand("out", 2, 3, 8);
    let tensors8 = vec![
        TensorSpec::new("x", 48, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 48, 1, 1),
    ];
    let plan = plan(&tensors8, &[], &[], &[call8]).expect("eps 1e39 ở elem8 phải Ok");
    assert_eq!(plan.norm_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan elem8 eps lớn phải qua verifier: {errors:?}"
    );
}

#[test]
fn weight_cols_mismatch_is_rejected() {
    let mut call = rms_call("rn1", 1);
    call.weight = operand("weight", 1, 2, 4);
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("weight", 8, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call]).expect_err("weight cols=2 != D=3 phải Err");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, .. } if call_id == "rn1"),
        "phải là NormShape(rn1), được: {err:?}"
    );
}

#[test]
fn weight_rows_two_is_rejected() {
    let mut call = rms_call("rn1", 1);
    call.weight = operand("weight", 2, 3, 4);
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call]).expect_err("weight rows=2 phải Err");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, .. } if call_id == "rn1"),
        "phải là NormShape(rn1), được: {err:?}"
    );
}

#[test]
fn layernorm_without_bias_is_rejected() {
    let mut call = ln_call("ln1", 1);
    call.bias = None;
    let err = plan(&tensors_ln(), &[], &[], &[call]).expect_err("layernorm thiếu bias phải Err");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, detail } if call_id == "ln1" && detail.contains("bias")),
        "phải là NormShape(ln1, bias...), được: {err:?}"
    );
}

#[test]
fn rmsnorm_with_bias_is_rejected() {
    let mut call = rms_call("rn1", 1);
    call.bias = Some(operand("bias", 1, 3, 4));
    let err = plan(&tensors_ln(), &[], &[], &[call]).expect_err("rmsnorm có bias phải Err");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, detail } if call_id == "rn1" && detail.contains("bias")),
        "phải là NormShape(rn1, bias...), được: {err:?}"
    );
}

#[test]
fn elem_mismatch_is_rejected() {
    let mut call = rms_call("rn1", 1);
    call.weight.element_size_bytes = 2;
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("weight", 6, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call]).expect_err("elem weight=2 vs x=4 phải Err");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, .. } if call_id == "rn1"),
        "phải là NormShape(rn1), được: {err:?}"
    );
}

#[test]
fn elem1_is_rejected() {
    let mut call = rms_call("rn1", 1);
    call.x.element_size_bytes = 1;
    call.weight.element_size_bytes = 1;
    call.out.element_size_bytes = 1;
    let tensors = vec![
        TensorSpec::new("x", 6, 0, 1),
        TensorSpec::new("weight", 3, 0, 1),
        TensorSpec::new("out", 6, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call]).expect_err("norm elem1 phải Err");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, .. } if call_id == "rn1"),
        "phải là NormShape(rn1), được: {err:?}"
    );
}

#[test]
fn duplicate_norm_id_is_typed_error() {
    let err = plan(
        &tensors_rms(),
        &[],
        &[],
        &[rms_call("dup", 1), rms_call("dup", 1)],
    )
    .expect_err("trùng id norm phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateNormCall { id } if id == "dup"),
        "phải là DuplicateNormCall(dup), được: {err:?}"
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
fn norm_id_colliding_with_matmul_id_is_rejected() {
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("x", 2, 3),
        b: matmul_operand("out", 3, 2),
        out: matmul_operand("out", 2, 2),
    };
    let err = plan(
        &tensors_rms(),
        std::slice::from_ref(&matmul),
        &[],
        &[rms_call("shared1", 1)],
    )
    .expect_err("norm id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateNormCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateNormCall(shared1), được: {err:?}"
    );
}

#[test]
fn norm_id_colliding_with_scalar_id_is_rejected() {
    let scalar = ScaleAxpyCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.0,
        x: ScalarOperandSpec {
            tensor: "x".to_string(),
            rows: 2,
            cols: 3,
            stride0: 3,
            stride1: 1,
            element_size_bytes: 4,
        },
        y_or_out: ScalarOperandSpec {
            tensor: "out".to_string(),
            rows: 2,
            cols: 3,
            stride0: 3,
            stride1: 1,
            element_size_bytes: 4,
        },
    };
    let err = plan(
        &tensors_rms(),
        &[],
        std::slice::from_ref(&scalar),
        &[rms_call("shared1", 1)],
    )
    .expect_err("norm id == scalar id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateNormCall { id } if id == "shared1"),
        "va chạm chéo phải là DuplicateNormCall(shared1), được: {err:?}"
    );
}

#[test]
fn unknown_weight_tensor_is_typed_error() {
    let mut call = rms_call("rn1", 1);
    call.weight.tensor = "missing".to_string();
    let err =
        plan(&tensors_rms(), &[], &[], &[call]).expect_err("tensor weight không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownNormTensor { ref call_id, operand: CopyOperand::B, ref name }
            if call_id == "rn1" && name == "missing"
        ),
        "phải là UnknownNormTensor(rn1,B,missing), được: {err:?}"
    );
}

#[test]
fn not_live_operand_is_rejected() {
    // weight dies before op 1 (last=0) but the norm runs at op_index=1.
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("weight", 12, 0, 0),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[rms_call("rn1", 1)])
        .expect_err("weight không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, .. } if call_id == "rn1"),
        "phải là NormShape(rn1), được: {err:?}"
    );
}

#[test]
fn layernorm_d_limit_elem4_is_rejected_spec_only() {
    // Spec-only: D = 2^29 + 1 at elem 4 exceeds the kernel layernorm
    // limit; no tensor allocation of that size happens (the planner
    // rejects from the operand spec before any placement).
    let d = mll_core::plan::LAYERNORM_MAX_D_F32 + 1;
    let mut x = operand("x", 1, d, 4);
    x.stride0 = d as i64;
    let mut weight = operand("weight", 1, d, 4);
    weight.stride0 = d as i64;
    let mut bias = operand("bias", 1, d, 4);
    bias.stride0 = d as i64;
    let mut out = operand("out", 1, d, 4);
    out.stride0 = d as i64;
    let call = NormCallSpec {
        id: "lnbig".to_string(),
        op_index: 1,
        kind: NormKind::LayerNorm,
        eps: 1e-5,
        x,
        weight,
        out,
        bias: Some(bias),
    };
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("weight", 0, 0, 1),
        TensorSpec::new("bias", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let err =
        plan(&tensors, &[], &[], &[call]).expect_err("LN D > LAYERNORM_MAX_D_F32 ở elem4 phải Err");
    assert!(
        matches!(&err, PlannerError::NormShape { call_id, detail } if call_id == "lnbig" && detail.contains("D limit")),
        "phải là NormShape(lnbig, D limit...), được: {err:?}"
    );
}

/// LN với D cột, rows = 1, mọi tensor size 0 (như ca spec-only trên): giới hạn D được kiểm từ toán
/// hạng trước khi đặt tensor, nên không cấp phát theo kích thước D.
fn ln_limit_plan(elem: u64, d: u64) -> Result<StepPlan, PlannerError> {
    let mut call = ln_call("lnlim", 1);
    call.x = operand("x", 1, d, elem);
    call.weight = operand("weight", 1, d, elem);
    call.out = operand("out", 1, d, elem);
    call.bias = Some(operand("bias", 1, d, elem));
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("weight", 0, 0, 1),
        TensorSpec::new("bias", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    plan(&tensors, &[], &[], &[call])
}

#[test]
fn layernorm_d_limit_uses_public_const() {
    // Ranh giới D lấy từ hằng công khai, f32 (elem 4) và f64 (elem 8). Ở D = hằng, ca này chỉ
    // khẳng định không bị từ chối vì giới hạn D (lỗi khác, nếu có, không thuộc ca này). Ở D = hằng
    // + 1, planner phải từ chối NormShape với "D limit".
    let cases = [
        (4u64, mll_core::plan::LAYERNORM_MAX_D_F32),
        (8u64, mll_core::plan::LAYERNORM_MAX_D_F64),
    ];
    for (elem, limit) in cases {
        match ln_limit_plan(elem, limit) {
            Ok(plan) => {
                assert_eq!(
                    plan.norm_ops.len(),
                    1,
                    "elem {elem}: D = hằng phải có 1 norm op"
                );
            }
            Err(PlannerError::NormShape { detail, .. }) => assert!(
                !detail.contains("D limit"),
                "elem {elem}: D = hằng không được bị từ chối vì giới hạn D: {detail}"
            ),
            // D = hằng là hợp lệ: lỗi không phải NormShape thì là lỗi thật, không bỏ qua.
            Err(other) => panic!("elem {elem}: D = hằng phải qua planner, lỗi khác: {other:?}"),
        }
        let err = ln_limit_plan(elem, limit + 1).expect_err("LN D = hằng + 1 phải Err");
        assert!(
            matches!(&err, PlannerError::NormShape { call_id, detail } if call_id == "lnlim" && detail.contains("D limit")),
            "elem {elem}: phải là NormShape(lnlim, D limit...), được: {err:?}"
        );
    }
}

#[test]
fn zero_size_is_accepted() {
    // cols=0 -> D=0, numel 0 for every operand; the LN D-limit is not
    // triggered because D=0 is below every limit, and strides are (0,1)
    // for x/out, (0,1) also accepted degenerate for weight/bias.
    let mut call = ln_call("ln1", 1);
    call.x = operand("x", 2, 0, 4);
    call.weight = operand("weight", 1, 0, 4);
    call.bias = Some(operand("bias", 1, 0, 4));
    call.out = operand("out", 2, 0, 4);
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("weight", 0, 0, 1),
        TensorSpec::new("bias", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[call]).expect("norm zero-size phải Ok");
    assert_eq!(plan.norm_ops.len(), 1);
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

fn hand_plan(tensors: Vec<PlannedTensor>, norm_ops: Vec<EffectiveNorm>) -> StepPlan {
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
        norm_ops,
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

fn eff_norm(id: &str, x: &str, weight: &str, bias: Option<&str>, out: &str) -> EffectiveNorm {
    EffectiveNorm {
        call_id: id.to_string(),
        op_index: 1,
        kind: if bias.is_some() {
            NormKind::LayerNorm
        } else {
            NormKind::RmsNorm
        },
        eps: 1e-5,
        x: x.to_string(),
        weight: weight.to_string(),
        bias: bias.map(str::to_string),
        out: out.to_string(),
    }
}

#[test]
fn verifier_flags_norm_out_overlapping_weight() {
    // out byte range overlaps weight's: kernel forbids out∩weight.
    let plan = hand_plan(
        vec![
            planned("x", 0, 64, 0, 1),
            planned("weight", 64, 64, 0, 1),
            planned("out", 96, 64, 1, 1),
        ],
        vec![eff_norm("rn1", "x", "weight", None, "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::NormOperandOverlap { call_id, input, out, op_index }
            if call_id == "rn1" && input == "weight" && out == "out" && *op_index == 1
        )),
        "phải có NormOperandOverlap(rn1,weight,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_norm_out_overlapping_bias() {
    // out byte range overlaps bias's: kernel forbids out∩bias.
    let plan = hand_plan(
        vec![
            planned("x", 0, 64, 0, 1),
            planned("weight", 64, 64, 0, 1),
            planned("bias", 128, 64, 0, 1),
            planned("out", 160, 64, 1, 1),
        ],
        vec![eff_norm("ln1", "x", "weight", Some("bias"), "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::NormOperandOverlap { call_id, input, out, op_index }
            if call_id == "ln1" && input == "bias" && out == "out" && *op_index == 1
        )),
        "phải có NormOperandOverlap(ln1,bias,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_norm_x_eq_out_same_tensor() {
    // x==out (same tensor): kernel forbids out∩x alias, so the
    // same-tensor case must be flagged even though sizes are equal.
    let plan = hand_plan(
        vec![planned("t", 0, 64, 0, 1), planned("weight", 64, 64, 0, 1)],
        vec![eff_norm("rn1", "t", "weight", None, "t")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::NormOperandOverlap { call_id, input, out, op_index }
            if call_id == "rn1" && input == "t" && out == "t" && *op_index == 1
        )),
        "phải có NormOperandOverlap(rn1,t,t,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_norm_unknown_and_duplicate_and_not_live() {
    // Duplicate id + weight dead before op 1 (last=0) + unknown out.
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1), planned("weight", 64, 64, 0, 0)],
        vec![
            eff_norm("rn1", "x", "weight", None, "missing"),
            eff_norm("rn1", "x", "weight", None, "missing"),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownNormTensor { call_id, tensor }
            if call_id == "rn1" && tensor == "missing"
        )),
        "phải có UnknownNormTensor(rn1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateNormCall { call_id } if call_id == "rn1"
        )),
        "phải có DuplicateNormCall(rn1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::NormLiveRange { call_id, tensor, op_index }
            if call_id == "rn1" && tensor == "weight" && *op_index == 1
        )),
        "phải có NormLiveRange(rn1,weight,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn calls_without_norm_leave_norm_ops_empty() {
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let plan = plan_step_calls(&input(KernelPath::Fast), &tensors, &PlanCalls::default())
        .expect("đường plan_step_calls phải Ok");
    assert!(
        plan.softmax_ops.is_empty(),
        "guard: plan_step_calls không có softmax_ops"
    );
    assert!(
        plan.norm_ops.is_empty(),
        "guard: plan_step_calls không có norm_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_softmax phải qua verifier: {errors:?}"
    );
}

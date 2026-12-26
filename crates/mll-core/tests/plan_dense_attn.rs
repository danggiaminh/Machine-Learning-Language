//! Planner/verifier dense_attention (`out = dense_attention(q, k, v,
//! scale, is_causal)`, 2-D không batch) v1.
//!
//! Covers: valid non-causal/causal [2,2] q/k/v scale 0.5; valid S!=L
//! ([3,2] q, [5,2] k/v); D mismatch rejected; k!=v shape rejected;
//! out!=q shape rejected; elem mismatch rejected; elem 1 rejected;
//! wrong stride rejected for q and out; cols>=2^63 rejected (regression
//! pattern, rows=0); scale: elem4 finite 1e40 rejected,
//! elem4 NaN/±inf accepted, elem8 1e300 accepted, elem8 NaN accepted;
//! unknown q/v typed errors (q->A, v->Out); duplicate id; collisions
//! executed (matmul + argmax + dense-dense); not-live k and out;
//! zero L accepted; zero S accepted; verifier out∩k same-tensor
//! flagged; verifier out∩v distinct-tensor byte overlap flagged;
//! verifier input-input (q∩k same tensor, out separate) not flagged;
//! and the `plan_step_calls` guard (`dense_attn_ops` empty,
//! `argmax_ops` preserved). No kernel/backend is run.

use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{
    ArgmaxCallSpec, ArgmaxOperandSpec, CopyOperand, DenseAttnCallSpec, DenseAttnOperandSpec,
    EffectiveArgmax, EffectiveDenseAttn, EffectiveMatmul, KernelPath, MatmulCallSpec,
    MatmulOperandSpec, PlanCalls, PlanConfig, PlannedTensor, PlannerError, SessionPlanInput,
    StepPlan, TensorSpec, VerifyErrorKind, plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> DenseAttnOperandSpec {
    DenseAttnOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `out = dense_attention(q, k, v, scale, is_causal)` with q/k/v/out
/// all 2x2 elem4 (16 bytes each).
fn call(id: &str, op_index: u32, scale: f64, is_causal: bool) -> DenseAttnCallSpec {
    DenseAttnCallSpec {
        id: id.to_string(),
        op_index,
        q: operand("q", 2, 2, 4),
        k: operand("k", 2, 2, 4),
        v: operand("v", 2, 2, 4),
        out: operand("out", 2, 2, 4),
        scale,
        is_causal,
    }
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 16, 0, 1),
        TensorSpec::new("v", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
    argmaxes: &[ArgmaxCallSpec],
    dense_attns: &[DenseAttnCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            matmuls,
            argmaxes,
            dense_attns,
            ..Default::default()
        },
    )
}

#[test]
fn valid_dense_attn_causal_and_non_causal_are_ok() {
    for is_causal in [false, true] {
        let plan = plan(&tensors(), &[], &[], &[call("da1", 1, 0.5, is_causal)])
            .expect("dense_attention hợp lệ [2,2] scale 0.5 phải Ok");
        assert_eq!(plan.dense_attn_ops.len(), 1);
        let eff = &plan.dense_attn_ops[0];
        assert_eq!(eff.call_id, "da1");
        assert_eq!(eff.op_index, 1);
        assert_eq!(
            (
                eff.q.as_str(),
                eff.k.as_str(),
                eff.v.as_str(),
                eff.out.as_str()
            ),
            ("q", "k", "v", "out")
        );
        assert_eq!(eff.scale, 0.5);
        assert_eq!(eff.is_causal, is_causal);
        assert!(plan.argmax_ops.is_empty());
        let errors = verify_step(&plan);
        assert!(
            errors.is_empty(),
            "plan dense_attention hợp lệ phải qua verifier: {errors:?}"
        );
    }
}

#[test]
fn valid_dense_attn_s_not_equal_l_is_ok() {
    // q/out [3,2] = 24 bytes, k/v [5,2] = 40 bytes (S=5 != L=3).
    let mut c = call("da1", 1, 0.5, true);
    c.q = operand("q", 3, 2, 4);
    c.out = operand("out", 3, 2, 4);
    c.k = operand("k", 5, 2, 4);
    c.v = operand("v", 5, 2, 4);
    let tensors = vec![
        TensorSpec::new("q", 24, 0, 1),
        TensorSpec::new("k", 40, 0, 1),
        TensorSpec::new("v", 40, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("dense_attention S!=L phải Ok");
    assert_eq!(plan.dense_attn_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan dense_attention S!=L phải qua verifier: {errors:?}"
    );
}

#[test]
fn d_mismatch_is_rejected() {
    // q/out cols 2, k/v cols 3: only the common-D rule fires.
    let mut c = call("da1", 1, 0.5, false);
    c.k = operand("k", 2, 3, 4);
    c.v = operand("v", 2, 3, 4);
    let tensors = vec![
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 24, 0, 1),
        TensorSpec::new("v", 24, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("D lệch phải Err");
    assert!(
        matches!(&err, PlannerError::DenseAttnShape { call_id, .. } if call_id == "da1"),
        "phải là DenseAttnShape(da1), được: {err:?}"
    );
}

#[test]
fn k_not_equal_v_shape_is_rejected() {
    // k [2,2] vs v [3,2]: only the k==v rule fires.
    let mut c = call("da1", 1, 0.5, false);
    c.v = operand("v", 3, 2, 4);
    let tensors = vec![
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 16, 0, 1),
        TensorSpec::new("v", 24, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("k!=v shape phải Err");
    assert!(
        matches!(&err, PlannerError::DenseAttnShape { call_id, .. } if call_id == "da1"),
        "phải là DenseAttnShape(da1), được: {err:?}"
    );
}

#[test]
fn out_not_equal_q_shape_is_rejected() {
    // out [3,2] vs q [2,2]: only the out==q rule fires.
    let mut c = call("da1", 1, 0.5, false);
    c.out = operand("out", 3, 2, 4);
    let tensors = vec![
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 16, 0, 1),
        TensorSpec::new("v", 16, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("out!=q shape phải Err");
    assert!(
        matches!(&err, PlannerError::DenseAttnShape { call_id, .. } if call_id == "da1"),
        "phải là DenseAttnShape(da1), được: {err:?}"
    );
}

#[test]
fn elem_mismatch_is_rejected() {
    // v elem 2 vs q elem 4 (tensor size follows 2x2*2=8 bytes so only
    // the elem rule fires).
    let mut c = call("da1", 1, 0.5, false);
    c.v = operand("v", 2, 2, 2);
    let tensors = vec![
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 16, 0, 1),
        TensorSpec::new("v", 8, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("elem lệch phải Err");
    assert!(
        matches!(&err, PlannerError::DenseAttnShape { call_id, .. } if call_id == "da1"),
        "phải là DenseAttnShape(da1), được: {err:?}"
    );
}

#[test]
fn elem_one_is_rejected() {
    // elem 1 is outside {2,4,8} even when all four operands agree on it.
    let mut c = call("da1", 1, 0.5, false);
    c.q = operand("q", 2, 2, 1);
    c.k = operand("k", 2, 2, 1);
    c.v = operand("v", 2, 2, 1);
    c.out = operand("out", 2, 2, 1);
    let tensors = vec![
        TensorSpec::new("q", 4, 0, 1),
        TensorSpec::new("k", 4, 0, 1),
        TensorSpec::new("v", 4, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("elem1 cả bốn phải Err");
    assert!(
        matches!(&err, PlannerError::DenseAttnShape { call_id, .. } if call_id == "da1"),
        "phải là DenseAttnShape(da1), được: {err:?}"
    );
}

#[test]
fn q_stride_wrong_is_rejected() {
    // Padded row stride (stride0=3 != cols=2); v1 requires stride0==cols.
    let mut c = call("da1", 1, 0.5, false);
    c.q.stride0 = 3;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("q stride0=3 != cols=2 phải Err");
    assert!(
        matches!(&err, PlannerError::DenseAttnShape { call_id, .. } if call_id == "da1"),
        "phải là DenseAttnShape(da1), được: {err:?}"
    );
}

#[test]
fn out_stride_wrong_is_rejected() {
    let mut c = call("da1", 1, 0.5, false);
    c.out.stride0 = 3;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("out stride0=3 != cols=2 phải Err");
    assert!(
        matches!(&err, PlannerError::DenseAttnShape { call_id, .. } if call_id == "da1"),
        "phải là DenseAttnShape(da1), được: {err:?}"
    );
}

#[test]
fn cols_beyond_i64_is_rejected_not_wrapped() {
    // Regression: cols=2^63 trên các tensor zero-size từng làm
    // `cols as i64` wrap thành i64::MIN, khớp stride0 giả và PLAN_OK.
    // Planner phải trả DenseAttnShape thay vì wrap.
    let huge = 1u64 << 63;
    let spec = |name: &str| DenseAttnOperandSpec {
        tensor: name.to_string(),
        rows: 0,
        cols: huge,
        stride0: i64::MIN,
        stride1: 1,
        element_size_bytes: 4,
    };
    let c = DenseAttnCallSpec {
        id: "da1".to_string(),
        op_index: 1,
        q: spec("q"),
        k: spec("k"),
        v: spec("v"),
        out: spec("out"),
        scale: 0.5,
        is_causal: false,
    };
    let tensors = vec![
        TensorSpec::new("q", 0, 0, 1),
        TensorSpec::new("k", 0, 0, 1),
        TensorSpec::new("v", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("cols>=2^63 phải bị chối");
    assert!(
        matches!(&err, PlannerError::DenseAttnShape { call_id, detail } if call_id == "da1" && detail.contains("exceeds i64")),
        "phải là DenseAttnShape(da1, exceeds i64...), được: {err:?}"
    );
}

fn scale_case_tensors(elem: u64) -> Vec<TensorSpec> {
    let size = 4 * elem;
    vec![
        TensorSpec::new("q", size, 0, 1),
        TensorSpec::new("k", size, 0, 1),
        TensorSpec::new("v", size, 0, 1),
        TensorSpec::new("out", size, 1, 1),
    ]
}

fn scale_case_call(elem: u64, scale: f64) -> DenseAttnCallSpec {
    DenseAttnCallSpec {
        id: "da1".to_string(),
        op_index: 1,
        q: operand("q", 2, 2, elem),
        k: operand("k", 2, 2, elem),
        v: operand("v", 2, 2, elem),
        out: operand("out", 2, 2, elem),
        scale,
        is_causal: false,
    }
}

#[test]
fn scale_elem4_finite_over_f32_max_is_rejected() {
    // 1e40 is finite and |scale| > f32::MAX: kernel step 4 (E_ARG) and
    // wrapper check_float_scalar both reject this domain.
    let err = plan(
        &scale_case_tensors(4),
        &[],
        &[],
        &[scale_case_call(4, 1e40)],
    )
    .expect_err("scale elem4 hữu hạn 1e40 phải Err");
    assert!(
        matches!(&err, PlannerError::DenseAttnShape { call_id, detail } if call_id == "da1" && detail.contains("scale")),
        "phải là DenseAttnShape(da1, scale...), được: {err:?}"
    );
}

#[test]
fn scale_elem4_nan_and_infinities_are_accepted() {
    // NaN/±inf propagate per IEEE: only finite |scale| > f32::MAX is
    // rejected for elem in {2,4}, so all three pass at elem 4.
    for scale in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let plan = plan(
            &scale_case_tensors(4),
            &[],
            &[],
            &[scale_case_call(4, scale)],
        )
        .unwrap_or_else(|e| panic!("scale elem4 {scale} phải Ok, được: {e:?}"));
        assert_eq!(plan.dense_attn_ops.len(), 1, "scale elem4 {scale}");
        let errors = verify_step(&plan);
        assert!(
            errors.is_empty(),
            "scale elem4 {scale}: plan phải qua verifier: {errors:?}"
        );
    }
}

#[test]
fn scale_elem8_large_finite_and_nan_are_accepted() {
    // elem 8 (f64 compute): every scale is accepted by the kernel.
    for scale in [1e300, f64::NAN] {
        let plan = plan(
            &scale_case_tensors(8),
            &[],
            &[],
            &[scale_case_call(8, scale)],
        )
        .unwrap_or_else(|e| panic!("scale elem8 {scale} phải Ok, được: {e:?}"));
        assert_eq!(plan.dense_attn_ops.len(), 1, "scale elem8 {scale}");
        let errors = verify_step(&plan);
        assert!(
            errors.is_empty(),
            "scale elem8 {scale}: plan phải qua verifier: {errors:?}"
        );
    }
}

#[test]
fn unknown_q_tensor_is_typed_error() {
    let mut c = call("da1", 1, 0.5, false);
    c.q.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor q không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownDenseAttnTensor { ref call_id, operand: CopyOperand::A, ref name }
            if call_id == "da1" && name == "missing"
        ),
        "phải là UnknownDenseAttnTensor(da1,A,missing), được: {err:?}"
    );
}

#[test]
fn unknown_v_tensor_is_typed_error() {
    // Mapping v->Out (out cũng dùng Out; trường `name` phân biệt).
    let mut c = call("da1", 1, 0.5, false);
    c.v.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor v không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownDenseAttnTensor { ref call_id, operand: CopyOperand::Out, ref name }
            if call_id == "da1" && name == "missing"
        ),
        "phải là UnknownDenseAttnTensor(da1,Out,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_dense_attn_id_is_typed_error() {
    let err = plan(
        &tensors(),
        &[],
        &[],
        &[call("dup", 1, 0.5, false), call("dup", 1, 0.5, true)],
    )
    .expect_err("trùng id dense_attention phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateDenseAttnCall { id } if id == "dup"),
        "phải là DuplicateDenseAttnCall(dup), được: {err:?}"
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
fn dense_attn_id_colliding_with_matmul_id_is_rejected() {
    // The dense duplicate check runs in validate_dense_attn_calls before
    // matmul expansion, so the collision error fires first.
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("q", 2, 2),
        b: matmul_operand("q", 2, 2),
        out: matmul_operand("q", 2, 2),
    };
    let err = plan(
        &tensors(),
        std::slice::from_ref(&matmul),
        &[],
        &[call("shared1", 1, 0.5, false)],
    )
    .expect_err("dense id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateDenseAttnCall { id } if id == "shared1"),
        "va chạm matmul phải là DuplicateDenseAttnCall(shared1), được: {err:?}"
    );
}

fn argmax_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> ArgmaxOperandSpec {
    ArgmaxOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

#[test]
fn dense_attn_id_colliding_with_argmax_id_is_rejected() {
    // Argmax validates fully (x="q" [2,2] elem4, scalar out "aout"),
    // then the dense/argmax id collision fires in
    // validate_dense_attn_calls.
    let argmax = ArgmaxCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        x: argmax_operand("q", 2, 2, 4),
        out: ArgmaxOperandSpec {
            tensor: "aout".to_string(),
            rows: 1,
            cols: 1,
            stride0: 1,
            stride1: 1,
            element_size_bytes: 8,
        },
    };
    let mut tensors = tensors();
    tensors.push(TensorSpec::new("aout", 8, 1, 1));
    let err = plan(
        &tensors,
        &[],
        std::slice::from_ref(&argmax),
        &[call("shared1", 1, 0.5, false)],
    )
    .expect_err("dense id == argmax id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateDenseAttnCall { id } if id == "shared1"),
        "va chạm argmax phải là DuplicateDenseAttnCall(shared1), được: {err:?}"
    );
}

#[test]
fn not_live_k_is_rejected() {
    // k dies before op 1 (last=0) but the dense_attention runs at op 1.
    let tensors = vec![
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 16, 0, 0),
        TensorSpec::new("v", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call("da1", 1, 0.5, false)])
        .expect_err("k không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::DenseAttnShape { call_id, .. } if call_id == "da1"),
        "phải là DenseAttnShape(da1), được: {err:?}"
    );
}

#[test]
fn not_live_out_is_rejected() {
    // out dies before op 1 (last=0) but the dense_attention runs at op 1.
    let tensors = vec![
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 16, 0, 1),
        TensorSpec::new("v", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 0),
    ];
    let err = plan(&tensors, &[], &[], &[call("da1", 1, 0.5, false)])
        .expect_err("out không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::DenseAttnShape { call_id, .. } if call_id == "da1"),
        "phải là DenseAttnShape(da1), được: {err:?}"
    );
}

#[test]
fn zero_l_is_accepted() {
    // L=0: q/out numel 0; k/v keep [2,2].
    let mut c = call("da1", 1, 0.5, false);
    c.q = operand("q", 0, 2, 4);
    c.out = operand("out", 0, 2, 4);
    let tensors = vec![
        TensorSpec::new("q", 0, 0, 1),
        TensorSpec::new("k", 16, 0, 1),
        TensorSpec::new("v", 16, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("dense_attention L=0 phải Ok");
    assert_eq!(plan.dense_attn_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan zero-L phải qua verifier: {errors:?}"
    );
}

#[test]
fn zero_s_is_accepted() {
    // S=0 with L,D>0: kernel writes +0 without reading k/v.
    let mut c = call("da1", 1, 0.5, true);
    c.k = operand("k", 0, 2, 4);
    c.v = operand("v", 0, 2, 4);
    let tensors = vec![
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 0, 0, 1),
        TensorSpec::new("v", 0, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("dense_attention S=0 phải Ok");
    assert_eq!(plan.dense_attn_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan zero-S phải qua verifier: {errors:?}"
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

fn hand_plan(tensors: Vec<PlannedTensor>, dense_attn_ops: Vec<EffectiveDenseAttn>) -> StepPlan {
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
        dense_attn_ops,
        sample_ops: Vec::new(),
        copy_ops: Vec::new(),
        topk_ops: Vec::new(),
        paged_attn_ops: Vec::new(),
        paged_kv_write_ops: Vec::new(),
        autocast_dtype: None,
        kernel_path: KernelPath::Ref,
    }
}

fn eff_dense(id: &str, q: &str, k: &str, v: &str, out: &str) -> EffectiveDenseAttn {
    EffectiveDenseAttn {
        call_id: id.to_string(),
        op_index: 1,
        q: q.to_string(),
        k: k.to_string(),
        v: v.to_string(),
        out: out.to_string(),
        scale: 0.5,
        is_causal: false,
    }
}

#[test]
fn verifier_flags_dense_attn_out_k_same_tensor() {
    // out==k (same tensor, size > 0): the kernel forbids out∩k alias.
    let plan = hand_plan(
        vec![
            planned("q", 0, 64, 0, 1),
            planned("shared", 64, 64, 0, 1),
            planned("v", 128, 64, 0, 1),
        ],
        vec![eff_dense("da1", "q", "shared", "v", "shared")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DenseAttnOperandOverlap { call_id, input, out, op_index }
            if call_id == "da1" && input == "shared" && out == "shared" && *op_index == 1
        )),
        "phải có DenseAttnOperandOverlap(da1,shared,shared,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_dense_attn_out_v_byte_overlap() {
    // out overlaps v's byte range (distinct tensors, both size > 0):
    // v at [128,192), out at [160,224).
    let plan = hand_plan(
        vec![
            planned("q", 0, 64, 0, 1),
            planned("k", 64, 64, 0, 1),
            planned("v", 128, 64, 0, 1),
            planned("out", 160, 64, 1, 1),
        ],
        vec![eff_dense("da1", "q", "k", "v", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DenseAttnOperandOverlap { call_id, input, out, op_index }
            if call_id == "da1" && input == "v" && out == "out" && *op_index == 1
        )),
        "phải có DenseAttnOperandOverlap(da1,v,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_allows_dense_attn_q_k_same_tensor() {
    // q∩k allowed: all inputs are read-only, so sharing one tensor
    // between q and k must produce no DenseAttnOperandOverlap. out is
    // disjoint from every input.
    let plan = hand_plan(
        vec![
            planned("shared", 0, 64, 0, 1),
            planned("v", 64, 64, 0, 1),
            planned("out", 128, 64, 1, 1),
        ],
        vec![eff_dense("da1", "shared", "shared", "v", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::DenseAttnOperandOverlap { .. })),
        "q==k (cùng tensor, chỉ đọc) không được tạo lỗi overlap, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.is_empty(),
        "plan q==k phải sạch lỗi verifier, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_flags_dense_attn_duplicate_unknown_and_not_live() {
    // Duplicate id + v unknown in the second call + k dead before
    // op 1 (last=0) in the first call.
    let plan = hand_plan(
        vec![
            planned("q", 0, 64, 0, 1),
            planned("k", 64, 64, 0, 0),
            planned("v", 128, 64, 0, 1),
            planned("out", 192, 64, 1, 1),
        ],
        vec![
            eff_dense("da1", "q", "k", "v", "out"),
            eff_dense("da1", "q", "k", "missing", "out"),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateDenseAttnCall { call_id } if call_id == "da1"
        )),
        "phải có DuplicateDenseAttnCall(da1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownDenseAttnTensor { call_id, tensor }
            if call_id == "da1" && tensor == "missing"
        )),
        "phải có UnknownDenseAttnTensor(da1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DenseAttnLiveRange { call_id, tensor, op_index }
            if call_id == "da1" && tensor == "k" && *op_index == 1
        )),
        "phải có DenseAttnLiveRange(da1,k,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_dense_attn_id_colliding_with_matmul_and_argmax() {
    let mut plan = hand_plan(
        vec![
            planned("q", 0, 64, 0, 1),
            planned("k", 64, 64, 0, 1),
            planned("v", 128, 64, 0, 1),
            planned("out", 192, 64, 1, 1),
        ],
        vec![
            eff_dense("shared1", "q", "k", "v", "out"),
            eff_dense("shared2", "q", "k", "v", "out"),
        ],
    );
    plan.matmuls = vec![EffectiveMatmul {
        call_id: "shared1".to_string(),
        op_index: 1,
        a: "q".to_string(),
        b: "q".to_string(),
        out: "q".to_string(),
        route: MatmulRoute::Blas,
    }];
    plan.argmax_ops = vec![EffectiveArgmax {
        call_id: "shared2".to_string(),
        op_index: 1,
        x: "q".to_string(),
        out: "out".to_string(),
    }];
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateDenseAttnCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicateDenseAttnCall(shared1) vs matmul, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateDenseAttnCall { call_id } if call_id == "shared2"
        )),
        "phải có DuplicateDenseAttnCall(shared2) vs argmax, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn calls_without_dense_attn_leave_dense_attn_ops_empty() {
    // `plan_step_calls` với `dense_attns` rỗng: its
    // argmax_ops are preserved and dense_attn_ops stays empty.
    let argmax = ArgmaxCallSpec {
        id: "am1".to_string(),
        op_index: 1,
        x: argmax_operand("q", 2, 2, 4),
        out: ArgmaxOperandSpec {
            tensor: "aout".to_string(),
            rows: 1,
            cols: 1,
            stride0: 1,
            stride1: 1,
            element_size_bytes: 8,
        },
    };
    let mut tensors = tensors();
    tensors.push(TensorSpec::new("aout", 8, 1, 1));
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors,
        &PlanCalls {
            argmaxes: &[argmax],
            ..Default::default()
        },
    )
    .expect("đường plan_step_calls phải Ok");
    assert_eq!(
        plan.argmax_ops.len(),
        1,
        "guard: argmax_ops giữ nguyên qua with_argmax"
    );
    assert!(
        plan.dense_attn_ops.is_empty(),
        "guard: plan_step_calls không có dense_attn_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_argmax phải qua verifier: {errors:?}"
    );
}

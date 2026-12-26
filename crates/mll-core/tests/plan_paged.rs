//! Planner/verifier paged_attention + paged_kv_write as steps
//! (2-D: q/out `[N*Hq, D]`, block_table `[B, M]`,
//! tok_seq/ctx_len/tok_pos `[N, 1]`, k_new/v_new `[Ntok, D]`).
//!
//! `kv_cache` is NOT an arena tensor: it has no spec in the plan; the
//! runner builds its descriptor from the pool. No kernel/backend is run.
//!
//! Covers: attn valid (N=2, Hq=2, Hkv=1, T=2, D=4: q/out rows=4);
//! h_q%h_kv!=0, h_q/h_kv/page_tokens zero, q.rows%h_q!=0 rejected;
//! out dims mismatch, q/out elem mismatch, elem outside {2,4,8},
//! block_table elem!=4, tok_seq rows!=N, ctx_len cols!=1 rejected;
//! scale 1e40 elem4 rejected / NaN accepted / 1e300 elem8 accepted;
//! wrong q/block_table strides rejected; unknown q and ctx_len;
//! duplicate attn; collisions attn/topk and attn/kv_write (same id);
//! not-live q and out; zero q rows (N=0) accepted;
//! verifier out∩q same-tensor flagged, out∩block_table
//! different-tensor byte overlap flagged, input-input not flagged;
//! kv_write valid, k_new/v_new dims mismatch and tok_pos rows mismatch
//! rejected, kv_write duplicate, kv_write not-live k_new, verifier
//! kv_write shared read-only input not flagged (no overlap kind by
//! design), verifier attn↔kv_write duplicate both directions;
//! guards: plan_step_calls leaves kv_write empty and
//! plan_step_calls leaves both paged lists empty.

use mll_core::plan::{
    CopyOperand, EffectivePagedAttn, EffectivePagedKvWrite, KernelPath, PagedAttnCallSpec,
    PagedKvWriteCallSpec, PagedOperandSpec, PlanCalls, PlanConfig, PlannedTensor, PlannerError,
    SessionPlanInput, StepPlan, TensorSpec, TopkCallSpec, TopkOperandSpec, VerifyErrorKind,
    plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> PagedOperandSpec {
    PagedOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// Attn valid: N=2, Hq=2, Hkv=1, T=2, D=4 — q/out rows = N*Hq = 4.
fn attn_call(id: &str, op_index: u32) -> PagedAttnCallSpec {
    PagedAttnCallSpec {
        id: id.to_string(),
        op_index,
        q: operand("q", 4, 4, 4),
        out: operand("out", 4, 4, 4),
        block_table: operand("block_table", 2, 3, 4),
        tok_seq: operand("tok_seq", 2, 1, 4),
        ctx_len: operand("ctx_len", 2, 1, 4),
        scale: 0.5,
        h_q: 2,
        h_kv: 1,
        page_tokens: 2,
    }
}

fn attn_tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("q", 64, 0, 1),
        TensorSpec::new("out", 64, 1, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan_attn(
    tensors: &[TensorSpec],
    topks: &[TopkCallSpec],
    attns: &[PagedAttnCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            topks,
            attns,
            ..Default::default()
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_paged(
    tensors: &[TensorSpec],
    attns: &[PagedAttnCallSpec],
    kv_writes: &[PagedKvWriteCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            attns,
            kv_writes,
            ..Default::default()
        },
    )
}

/// KvWrite valid: Ntok=2, D=4, Hkv=1, T=2.
fn kv_call(id: &str, op_index: u32) -> PagedKvWriteCallSpec {
    PagedKvWriteCallSpec {
        id: id.to_string(),
        op_index,
        k_new: operand("k_new", 2, 4, 4),
        v_new: operand("v_new", 2, 4, 4),
        block_table: operand("block_table", 2, 3, 4),
        tok_seq: operand("tok_seq", 2, 1, 4),
        tok_pos: operand("tok_pos", 2, 1, 4),
        h_kv: 1,
        page_tokens: 2,
    }
}

fn kv_tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("k_new", 32, 0, 1),
        TensorSpec::new("v_new", 32, 0, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("tok_pos", 8, 0, 1),
    ]
}

fn topk_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> TopkOperandSpec {
    TopkOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

fn topk_call(id: &str, op_index: u32) -> TopkCallSpec {
    TopkCallSpec {
        id: id.to_string(),
        op_index,
        x: topk_operand("x", 2, 4, 4),
        values: topk_operand("values", 2, 2, 4),
        indices: topk_operand("indices", 2, 2, 8),
        k: 2,
    }
}

fn assert_paged_attn_shape(err: &PlannerError, needle: &str) {
    assert!(
        matches!(err, PlannerError::PagedAttnShape { call_id, detail } if call_id == "pa1" && detail.contains(needle)),
        "phải là PagedAttnShape(pa1, ...{needle}...), được: {err:?}"
    );
}

#[test]
fn valid_paged_attn_is_ok() {
    let plan = plan_attn(&attn_tensors(), &[], &[attn_call("pa1", 1)])
        .expect("paged_attention hợp lệ N=2,Hq=2,Hkv=1,T=2,D=4 phải Ok");
    assert_eq!(plan.paged_attn_ops.len(), 1);
    let eff = &plan.paged_attn_ops[0];
    assert_eq!(eff.call_id, "pa1");
    assert_eq!(eff.op_index, 1);
    assert_eq!(
        (
            eff.q.as_str(),
            eff.out.as_str(),
            eff.block_table.as_str(),
            eff.tok_seq.as_str(),
            eff.ctx_len.as_str()
        ),
        ("q", "out", "block_table", "tok_seq", "ctx_len")
    );
    assert_eq!(eff.scale, 0.5);
    assert_eq!((eff.h_q, eff.h_kv, eff.page_tokens), (2, 1, 2));
    assert!(plan.paged_kv_write_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan paged_attention hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn h_q_not_multiple_of_h_kv_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.h_q = 3;
    c.h_kv = 2;
    let err = plan_attn(&attn_tensors(), &[], &[c]).expect_err("h_q%h_kv!=0 phải Err");
    assert_paged_attn_shape(&err, "h_q % h_kv == 0");
}

#[test]
fn h_q_zero_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.h_q = 0;
    let err = plan_attn(&attn_tensors(), &[], &[c]).expect_err("h_q=0 phải Err");
    assert_paged_attn_shape(&err, "h_q>=1");
}

#[test]
fn h_kv_zero_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.h_kv = 0;
    let err = plan_attn(&attn_tensors(), &[], &[c]).expect_err("h_kv=0 phải Err");
    assert_paged_attn_shape(&err, "h_kv>=1");
}

#[test]
fn page_tokens_zero_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.page_tokens = 0;
    let err = plan_attn(&attn_tensors(), &[], &[c]).expect_err("page_tokens=0 phải Err");
    assert_paged_attn_shape(&err, "page_tokens>=1");
}

#[test]
fn q_rows_not_divisible_by_h_q_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.q = operand("q", 3, 4, 4);
    c.out = operand("out", 3, 4, 4);
    let tensors = vec![
        TensorSpec::new("q", 48, 0, 1),
        TensorSpec::new("out", 48, 1, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
    ];
    let err = plan_attn(&tensors, &[], &[c]).expect_err("q.rows%h_q!=0 phải Err");
    assert_paged_attn_shape(&err, "q.rows % h_q == 0");
}

#[test]
fn out_dims_mismatch_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.out = operand("out", 3, 4, 4);
    let tensors = vec![
        TensorSpec::new("q", 64, 0, 1),
        TensorSpec::new("out", 48, 1, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
    ];
    let err = plan_attn(&tensors, &[], &[c]).expect_err("out dims lệch phải Err");
    assert_paged_attn_shape(&err, "out shape must equal q shape");
}

#[test]
fn q_out_elem_mismatch_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.out = operand("out", 4, 4, 2);
    let tensors = vec![
        TensorSpec::new("q", 64, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
    ];
    let err = plan_attn(&tensors, &[], &[c]).expect_err("elem q/out lệch phải Err");
    assert_paged_attn_shape(&err, "equal q/out");
}

#[test]
fn elem_outside_set_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.q = operand("q", 4, 4, 16);
    c.out = operand("out", 4, 4, 16);
    let tensors = vec![
        TensorSpec::new("q", 256, 0, 1),
        TensorSpec::new("out", 256, 1, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
    ];
    let err = plan_attn(&tensors, &[], &[c]).expect_err("elem ngoài {{2,4,8}} phải Err");
    assert_paged_attn_shape(&err, "{2,4,8}");
}

#[test]
fn block_table_elem_not_4_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.block_table = operand("block_table", 2, 3, 8);
    let tensors = vec![
        TensorSpec::new("q", 64, 0, 1),
        TensorSpec::new("out", 64, 1, 1),
        TensorSpec::new("block_table", 48, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
    ];
    let err = plan_attn(&tensors, &[], &[c]).expect_err("block_table elem!=4 phải Err");
    assert_paged_attn_shape(&err, "block_table requires element size 4");
}

#[test]
fn tok_seq_rows_not_equal_n_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.tok_seq = operand("tok_seq", 3, 1, 4);
    let tensors = vec![
        TensorSpec::new("q", 64, 0, 1),
        TensorSpec::new("out", 64, 1, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 12, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
    ];
    let err = plan_attn(&tensors, &[], &[c]).expect_err("tok_seq.rows!=N phải Err");
    assert_paged_attn_shape(&err, "tok_seq rows must equal N");
}

#[test]
fn ctx_len_cols_not_1_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.ctx_len = operand("ctx_len", 2, 2, 4);
    let tensors = vec![
        TensorSpec::new("q", 64, 0, 1),
        TensorSpec::new("out", 64, 1, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 16, 0, 1),
    ];
    let err = plan_attn(&tensors, &[], &[c]).expect_err("ctx_len.cols!=1 phải Err");
    assert_paged_attn_shape(&err, "ctx_len cols must be 1");
}

#[test]
fn scale_beyond_f32_with_elem4_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.scale = 1e40;
    let err = plan_attn(&attn_tensors(), &[], &[c]).expect_err("scale 1e40 elem4 phải Err");
    assert_paged_attn_shape(&err, "exceeds f32::MAX");
}

#[test]
fn scale_nan_with_elem4_is_accepted() {
    let mut c = attn_call("pa1", 1);
    c.scale = f64::NAN;
    let plan = plan_attn(&attn_tensors(), &[], &[c]).expect("scale NaN elem4 phải Ok");
    assert!(plan.paged_attn_ops[0].scale.is_nan());
    assert!(verify_step(&plan).is_empty());
}

#[test]
fn scale_1e300_with_elem8_is_accepted() {
    let mut c = attn_call("pa1", 1);
    c.q = operand("q", 4, 4, 8);
    c.out = operand("out", 4, 4, 8);
    c.scale = 1e300;
    let tensors = vec![
        TensorSpec::new("q", 128, 0, 1),
        TensorSpec::new("out", 128, 1, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
    ];
    let plan = plan_attn(&tensors, &[], &[c]).expect("scale 1e300 elem8 phải Ok");
    assert_eq!(plan.paged_attn_ops[0].scale, 1e300);
    assert!(verify_step(&plan).is_empty());
}

#[test]
fn q_stride_wrong_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.q.stride0 = 5;
    let err = plan_attn(&attn_tensors(), &[], &[c]).expect_err("stride q sai phải Err");
    assert_paged_attn_shape(&err, "non-contiguous");
}

#[test]
fn block_table_stride_wrong_is_rejected() {
    let mut c = attn_call("pa1", 1);
    c.block_table.stride0 = 4;
    let err = plan_attn(&attn_tensors(), &[], &[c]).expect_err("stride block_table sai phải Err");
    assert_paged_attn_shape(&err, "non-contiguous");
}

#[test]
fn unknown_q_tensor_is_typed_error() {
    let mut c = attn_call("pa1", 1);
    c.q.tensor = "missing".to_string();
    let err = plan_attn(&attn_tensors(), &[], &[c]).expect_err("q không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownPagedAttnTensor { ref call_id, operand: CopyOperand::A, ref name }
            if call_id == "pa1" && name == "missing"
        ),
        "phải là UnknownPagedAttnTensor(pa1,A,missing), được: {err:?}"
    );
}

#[test]
fn unknown_ctx_len_tensor_is_typed_error() {
    let mut c = attn_call("pa1", 1);
    c.ctx_len.tensor = "missing".to_string();
    let err = plan_attn(&attn_tensors(), &[], &[c]).expect_err("ctx_len không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownPagedAttnTensor { ref call_id, operand: CopyOperand::Out, ref name }
            if call_id == "pa1" && name == "missing"
        ),
        "phải là UnknownPagedAttnTensor(pa1,Out,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_attn_id_is_typed_error() {
    let err = plan_attn(
        &attn_tensors(),
        &[],
        &[attn_call("dup", 1), attn_call("dup", 1)],
    )
    .expect_err("trùng id attn phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicatePagedAttnCall { id } if id == "dup"),
        "phải là DuplicatePagedAttnCall(dup), được: {err:?}"
    );
}

#[test]
fn attn_id_colliding_with_topk_id_is_rejected() {
    let mut tensors = attn_tensors();
    tensors.push(TensorSpec::new("x", 32, 0, 1));
    tensors.push(TensorSpec::new("values", 16, 1, 1));
    tensors.push(TensorSpec::new("indices", 32, 1, 1));
    let err = plan_attn(
        &tensors,
        &[topk_call("shared1", 1)],
        &[attn_call("shared1", 1)],
    )
    .expect_err("attn id == topk id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicatePagedAttnCall { id } if id == "shared1"),
        "va chạm topk phải là DuplicatePagedAttnCall(shared1), được: {err:?}"
    );
}

#[test]
fn attn_id_colliding_with_kv_write_id_is_rejected() {
    let tensors = vec![
        TensorSpec::new("q", 64, 0, 1),
        TensorSpec::new("out", 64, 1, 1),
        TensorSpec::new("k_new", 32, 0, 1),
        TensorSpec::new("v_new", 32, 0, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
        TensorSpec::new("tok_pos", 8, 0, 1),
    ];
    let err = plan_paged(
        &tensors,
        &[attn_call("shared1", 1)],
        &[kv_call("shared1", 1)],
    )
    .expect_err("attn id == kv_write id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicatePagedKvWriteCall { id } if id == "shared1"),
        "va chạm kv_write phải là DuplicatePagedKvWriteCall(shared1), được: {err:?}"
    );
}

#[test]
fn not_live_q_is_rejected() {
    let tensors = vec![
        TensorSpec::new("q", 64, 0, 0),
        TensorSpec::new("out", 64, 1, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
    ];
    let err = plan_attn(&tensors, &[], &[attn_call("pa1", 1)])
        .expect_err("q không sống tại op 1 phải Err");
    assert_paged_attn_shape(&err, "live range");
}

#[test]
fn not_live_out_is_rejected() {
    let tensors = vec![
        TensorSpec::new("q", 64, 0, 1),
        TensorSpec::new("out", 64, 0, 0),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
    ];
    let err = plan_attn(&tensors, &[], &[attn_call("pa1", 1)])
        .expect_err("out không sống tại op 1 phải Err");
    assert_paged_attn_shape(&err, "live range");
}

#[test]
fn zero_q_rows_is_accepted() {
    // q.rows=0 => N=0: q/out/tok_seq/ctx_len size 0, block_table giữ [2,3].
    let mut c = attn_call("pa1", 1);
    c.q = operand("q", 0, 4, 4);
    c.out = operand("out", 0, 4, 4);
    c.tok_seq = operand("tok_seq", 0, 1, 4);
    c.ctx_len = operand("ctx_len", 0, 1, 4);
    let tensors = vec![
        TensorSpec::new("q", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 0, 0, 1),
        TensorSpec::new("ctx_len", 0, 0, 1),
    ];
    let plan = plan_attn(&tensors, &[], &[c]).expect("q rows=0 (N=0) phải Ok");
    assert_eq!(plan.paged_attn_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan zero-rows phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_paged_kv_write_is_ok() {
    let plan = plan_paged(&kv_tensors(), &[], &[kv_call("kw1", 1)])
        .expect("paged_kv_write hợp lệ phải Ok");
    assert_eq!(plan.paged_kv_write_ops.len(), 1);
    let eff = &plan.paged_kv_write_ops[0];
    assert_eq!(eff.call_id, "kw1");
    assert_eq!(eff.op_index, 1);
    assert_eq!(
        (
            eff.k_new.as_str(),
            eff.v_new.as_str(),
            eff.block_table.as_str(),
            eff.tok_seq.as_str(),
            eff.tok_pos.as_str()
        ),
        ("k_new", "v_new", "block_table", "tok_seq", "tok_pos")
    );
    assert_eq!((eff.h_kv, eff.page_tokens), (1, 2));
    assert!(plan.paged_attn_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan paged_kv_write hợp lệ phải qua verifier: {errors:?}"
    );
}

fn assert_paged_kv_write_shape(err: &PlannerError, needle: &str) {
    assert!(
        matches!(err, PlannerError::PagedKvWriteShape { call_id, detail } if call_id == "kw1" && detail.contains(needle)),
        "phải là PagedKvWriteShape(kw1, ...{needle}...), được: {err:?}"
    );
}

#[test]
fn kv_write_k_v_dims_mismatch_is_rejected() {
    let mut c = kv_call("kw1", 1);
    c.v_new = operand("v_new", 2, 3, 4);
    let tensors = vec![
        TensorSpec::new("k_new", 32, 0, 1),
        TensorSpec::new("v_new", 24, 0, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("tok_pos", 8, 0, 1),
    ];
    let err = plan_paged(&tensors, &[], &[c]).expect_err("k_new/v_new dims lệch phải Err");
    assert_paged_kv_write_shape(&err, "k_new/v_new shape must be equal");
}

#[test]
fn kv_write_tok_pos_rows_mismatch_is_rejected() {
    let mut c = kv_call("kw1", 1);
    c.tok_pos = operand("tok_pos", 3, 1, 4);
    let tensors = vec![
        TensorSpec::new("k_new", 32, 0, 1),
        TensorSpec::new("v_new", 32, 0, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("tok_pos", 12, 0, 1),
    ];
    let err = plan_paged(&tensors, &[], &[c]).expect_err("tok_pos.rows lệch phải Err");
    assert_paged_kv_write_shape(&err, "tok_pos rows must equal Ntok");
}

#[test]
fn kv_write_duplicate_id_is_typed_error() {
    let err = plan_paged(&kv_tensors(), &[], &[kv_call("dup", 1), kv_call("dup", 1)])
        .expect_err("trùng id kv_write phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicatePagedKvWriteCall { id } if id == "dup"),
        "phải là DuplicatePagedKvWriteCall(dup), được: {err:?}"
    );
}

#[test]
fn kv_write_not_live_k_new_is_rejected() {
    let tensors = vec![
        TensorSpec::new("k_new", 32, 0, 0),
        TensorSpec::new("v_new", 32, 0, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("tok_pos", 8, 0, 1),
    ];
    let err = plan_paged(&tensors, &[], &[kv_call("kw1", 1)])
        .expect_err("k_new không sống tại op 1 phải Err");
    assert_paged_kv_write_shape(&err, "live range");
}

#[test]
fn guard_with_paged_attn_kv_write_ops_empty() {
    let plan = plan_attn(&attn_tensors(), &[], &[attn_call("pa1", 1)])
        .expect("đường plan_step_calls phải Ok");
    assert_eq!(
        plan.paged_attn_ops.len(),
        1,
        "guard: attn giữ nguyên qua with_paged_attn"
    );
    assert!(
        plan.paged_kv_write_ops.is_empty(),
        "guard: plan_step_calls không có kv_write_ops"
    );
    assert!(verify_step(&plan).is_empty());
}

#[test]
fn guard_with_topk_both_paged_lists_empty() {
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 16, 1, 1),
        TensorSpec::new("indices", 32, 1, 1),
    ];
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            topks: &[topk_call("tk1", 1)],
            ..Default::default()
        },
    )
    .expect("đường plan_step_calls phải Ok");
    assert_eq!(
        plan.topk_ops.len(),
        1,
        "guard: topk giữ nguyên qua with_topk"
    );
    assert!(
        plan.paged_attn_ops.is_empty(),
        "guard: plan_step_calls không có paged_attn_ops"
    );
    assert!(
        plan.paged_kv_write_ops.is_empty(),
        "guard: plan_step_calls không có paged_kv_write_ops"
    );
    assert!(verify_step(&plan).is_empty());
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
    paged_attn_ops: Vec<EffectivePagedAttn>,
    paged_kv_write_ops: Vec<EffectivePagedKvWrite>,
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
        copy_ops: Vec::new(),
        topk_ops: Vec::new(),
        paged_attn_ops,
        paged_kv_write_ops,
        autocast_dtype: None,
        kernel_path: KernelPath::Ref,
    }
}

fn eff_attn(
    id: &str,
    q: &str,
    out: &str,
    block_table: &str,
    tok_seq: &str,
    ctx_len: &str,
) -> EffectivePagedAttn {
    EffectivePagedAttn {
        call_id: id.to_string(),
        op_index: 1,
        q: q.to_string(),
        out: out.to_string(),
        block_table: block_table.to_string(),
        tok_seq: tok_seq.to_string(),
        ctx_len: ctx_len.to_string(),
        scale: 0.5,
        h_q: 2,
        h_kv: 1,
        page_tokens: 2,
    }
}

fn eff_kv(
    id: &str,
    k_new: &str,
    v_new: &str,
    block_table: &str,
    tok_seq: &str,
    tok_pos: &str,
) -> EffectivePagedKvWrite {
    EffectivePagedKvWrite {
        call_id: id.to_string(),
        op_index: 1,
        k_new: k_new.to_string(),
        v_new: v_new.to_string(),
        block_table: block_table.to_string(),
        tok_seq: tok_seq.to_string(),
        tok_pos: tok_pos.to_string(),
        h_kv: 1,
        page_tokens: 2,
    }
}

fn assert_paged_attn_overlap(errors: &[mll_core::plan::VerifyError], input: &str, out: &str) {
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::PagedAttnOperandOverlap { call_id, input: oi, out: oo, op_index }
            if call_id == "pa1" && oi == input && oo == out && *op_index == 1
        )),
        "phải có PagedAttnOperandOverlap(pa1,{input},{out},1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_paged_attn_out_q_same_tensor() {
    // out==q cùng tensor "q" (size > 0): kernel cấm out∩q gồm cả trùng
    // (`paged_attention.h:105-107`).
    let plan = hand_plan(
        vec![
            planned("q", 0, 64, 0, 1),
            planned("block_table", 64, 64, 0, 1),
            planned("tok_seq", 128, 64, 0, 1),
            planned("ctx_len", 192, 64, 0, 1),
        ],
        vec![eff_attn(
            "pa1",
            "q",
            "q",
            "block_table",
            "tok_seq",
            "ctx_len",
        )],
        Vec::new(),
    );
    let errors = verify_step(&plan);
    assert_paged_attn_overlap(&errors, "q", "q");
}

#[test]
fn verifier_flags_paged_attn_out_block_table_byte_overlap() {
    // out khác tensor với block_table nhưng khoảng byte chồng nhau:
    // block_table [0,128), out [64,128) nằm trong block_table.
    let plan = hand_plan(
        vec![
            planned("q", 192, 64, 0, 1),
            planned("block_table", 0, 128, 0, 1),
            planned("out", 64, 64, 0, 1),
            planned("tok_seq", 256, 64, 0, 1),
            planned("ctx_len", 320, 64, 0, 1),
        ],
        vec![eff_attn(
            "pa1",
            "q",
            "out",
            "block_table",
            "tok_seq",
            "ctx_len",
        )],
        Vec::new(),
    );
    let errors = verify_step(&plan);
    assert_paged_attn_overlap(&errors, "block_table", "out");
}

#[test]
fn verifier_does_not_flag_paged_attn_input_input_overlap() {
    // q∩block_table cùng tensor "t" (đều chỉ đọc) với out tách riêng:
    // header cho các input giao nhau (`paged_attention.h:107`).
    let plan = hand_plan(
        vec![
            planned("t", 0, 64, 0, 1),
            planned("out", 64, 64, 0, 1),
            planned("tok_seq", 128, 64, 0, 1),
            planned("ctx_len", 192, 64, 0, 1),
        ],
        vec![eff_attn("pa1", "t", "out", "t", "tok_seq", "ctx_len")],
        Vec::new(),
    );
    let errors = verify_step(&plan);
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::PagedAttnOperandOverlap { .. })),
        "input-input chồng nhau không được flag, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.is_empty(),
        "plan input-input overlap phải sạch lỗi verifier, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_does_not_flag_kv_write_shared_read_only_input() {
    // k_new==v_new cùng tensor "t": mọi operand arena của kv_write đều
    // chỉ-đọc và header cho input giao nhau (`paged_kv_write.h:63-65`);
    // alias bị cấm duy nhất là với kv_cache (pool, ngoài arena) nên
    // verifier không có kind overlap cho kv_write.
    let plan = hand_plan(
        vec![
            planned("t", 0, 64, 0, 1),
            planned("block_table", 64, 64, 0, 1),
            planned("tok_seq", 128, 64, 0, 1),
            planned("tok_pos", 192, 64, 0, 1),
        ],
        Vec::new(),
        vec![eff_kv("kw1", "t", "t", "block_table", "tok_seq", "tok_pos")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "kv_write dùng chung input chỉ-đọc không được flag, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_flags_paged_attn_kv_write_cross_duplicate_both_directions() {
    // Cùng id "shared1" ở attn và kv_write trong plan sửa tay: cả hai
    // chiều đều flag (DuplicatePagedAttnCall + DuplicatePagedKvWriteCall).
    let plan = hand_plan(
        vec![
            planned("q", 0, 64, 0, 1),
            planned("out", 64, 64, 0, 1),
            planned("block_table", 128, 64, 0, 1),
            planned("tok_seq", 192, 64, 0, 1),
            planned("ctx_len", 256, 64, 0, 1),
            planned("k_new", 320, 64, 0, 1),
            planned("v_new", 384, 64, 0, 1),
            planned("tok_pos", 448, 64, 0, 1),
        ],
        vec![eff_attn(
            "shared1",
            "q",
            "out",
            "block_table",
            "tok_seq",
            "ctx_len",
        )],
        vec![eff_kv(
            "shared1",
            "k_new",
            "v_new",
            "block_table",
            "tok_seq",
            "tok_pos",
        )],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicatePagedAttnCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicatePagedAttnCall(shared1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicatePagedKvWriteCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicatePagedKvWriteCall(shared1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn kv_write_flattened_rows_semantics_hkv_gt_1() {
    // Regression lệch planner/runner: k_new phẳng hoá là
    // [Ntok*Hkv, D] như q của attn — Hkv=2, Ntok=2 → rows=4 là hợp lệ,
    // tok_seq/tok_pos rows vẫn là Ntok=2.
    let tensors = vec![
        TensorSpec::new("k_new", 64, 0, 1),
        TensorSpec::new("v_new", 64, 0, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("tok_pos", 8, 0, 1),
    ];
    let mut call = kv_call("kv1", 1);
    call.h_kv = 2;
    call.k_new = operand("k_new", 4, 4, 4);
    call.v_new = operand("v_new", 4, 4, 4);
    let plan = plan_paged(&tensors, &[], &[call]).expect("Hkv=2 rows=Ntok*Hkv=4 phải Ok");
    assert_eq!(plan.paged_kv_write_ops.len(), 1);
}

#[test]
fn kv_write_rows_not_divisible_by_hkv_is_rejected() {
    let tensors = vec![
        TensorSpec::new("k_new", 48, 0, 1),
        TensorSpec::new("v_new", 48, 0, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("tok_pos", 8, 0, 1),
    ];
    let mut call = kv_call("kw1", 1);
    call.h_kv = 2;
    call.k_new = operand("k_new", 3, 4, 4);
    call.v_new = operand("v_new", 3, 4, 4);
    let err = plan_paged(&tensors, &[], &[call]).expect_err("rows không chia hết h_kv phải chối");
    assert_paged_kv_write_shape(&err, "must be divisible by h_kv");
}

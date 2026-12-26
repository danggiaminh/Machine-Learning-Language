//! Planner/verifier topk-as-step (`(values, indices) = topk(x, k)`,
//! 2-D `[R, C]` -> `[R, k]`) v1.
//!
//! Covers: valid [2,4] k=2, k=0 and k=C; k>C and k<0 rejected (planner
//! blocks the k domain typed with `TopkShape` — the kernel checks the
//! same domain at runtime with `E_INDEX` before the last-dim `E_SHAPE`
//! when not going through the planner, `select.h` steps 5-6, so the
//! planner checks the k domain before the output cols); values elem != x
//! elem rejected; indices elem != 8 rejected; x elem outside {1,2,4,8}
//! rejected; x elem 1 accepted at planner level (planner is elem-size
//! based: bool/i8 share elem 1 and are not distinguished here — the
//! kernel rejects bool with `MLL_E_UNSUPPORTED` and accepts i8 at the
//! runner); values/indices rows mismatch rejected; values/indices cols
//! != k rejected; wrong x/values/indices strides rejected;
//! cols>=2^63 (rows=0) rejected via try_from (regression pattern);
//! unknown x/values/indices typed errors (x->A, values->B, indices->Out);
//! duplicate id; collisions executed (matmul + copy + topk-topk);
//! not-live x/values/indices; zero rows accepted; zero C with k=0
//! accepted; verifier values∩indices same-tensor flagged,
//! values∩x different-tensor flagged, indices∩x flagged (ICE-0501);
//! verifier k=0 (size 0) same-tensor values/indices not flagged; and the
//! `plan_step_calls` guard (`topk_ops` empty). No
//! kernel/backend is run.

use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{
    CopyCallSpec, CopyOperand, CopyOperandSpec, EffectiveCopyCall, EffectiveMatmul, EffectiveTopk,
    KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig, PlannedTensor,
    PlannerError, SessionPlanInput, StepPlan, TensorSpec, TopkCallSpec, TopkOperandSpec,
    VerifyErrorKind, plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> TopkOperandSpec {
    TopkOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `(values, indices) = topk(x, 2)` with x [2,4] elem4 (32 bytes),
/// values [2,2] elem4 (16 bytes), indices [2,2] elem8 (32 bytes).
fn call(id: &str, op_index: u32) -> TopkCallSpec {
    TopkCallSpec {
        id: id.to_string(),
        op_index,
        x: operand("x", 2, 4, 4),
        values: operand("values", 2, 2, 4),
        indices: operand("indices", 2, 2, 8),
        k: 2,
    }
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 16, 1, 1),
        TensorSpec::new("indices", 32, 1, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
    copies: &[CopyCallSpec],
    topks: &[TopkCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            matmuls,
            copies,
            topks,
            ..Default::default()
        },
    )
}

#[test]
fn valid_topk_2x4_k2_is_ok() {
    let plan =
        plan(&tensors(), &[], &[], &[call("tk1", 1)]).expect("topk hợp lệ [2,4] k=2 phải Ok");
    assert_eq!(plan.topk_ops.len(), 1);
    let eff = &plan.topk_ops[0];
    assert_eq!(eff.call_id, "tk1");
    assert_eq!(eff.op_index, 1);
    assert_eq!(
        (eff.x.as_str(), eff.values.as_str(), eff.indices.as_str()),
        ("x", "values", "indices")
    );
    assert_eq!(eff.k, 2);
    assert!(plan.copy_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan topk hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_k0_is_ok() {
    // k=0: values/indices [2,0] size 0 hợp lệ (kernel OK, `select.h`).
    let mut c = call("tk1", 1);
    c.k = 0;
    c.values = operand("values", 2, 0, 4);
    c.indices = operand("indices", 2, 0, 8);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 0, 1, 1),
        TensorSpec::new("indices", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("topk k=0 phải Ok");
    assert_eq!(plan.topk_ops.len(), 1);
    assert_eq!(plan.topk_ops[0].k, 0);
    let errors = verify_step(&plan);
    assert!(errors.is_empty(), "plan k=0 phải qua verifier: {errors:?}");
}

#[test]
fn valid_k_equals_cols_is_ok() {
    // k=C=4: values [2,4] elem4 = 32 bytes, indices [2,4] elem8 = 64 bytes.
    let mut c = call("tk1", 1);
    c.k = 4;
    c.values = operand("values", 2, 4, 4);
    c.indices = operand("indices", 2, 4, 8);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 32, 1, 1),
        TensorSpec::new("indices", 64, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("topk k=C phải Ok");
    assert_eq!(plan.topk_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(errors.is_empty(), "plan k=C phải qua verifier: {errors:?}");
}

#[test]
fn k_greater_than_cols_is_rejected() {
    // k=5 > C=4: planner chặn miền k typed bằng TopkShape (kernel sẽ là
    // E_INDEX runtime). values/indices cols=5, sizes theo spec (40/80)
    // để chỉ miền k vi phạm.
    let mut c = call("tk1", 1);
    c.k = 5;
    c.values = operand("values", 2, 5, 4);
    c.indices = operand("indices", 2, 5, 8);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 40, 1, 1),
        TensorSpec::new("indices", 80, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("k>C phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("0 <= k <= cols")),
        "phải là TopkShape(tk1, 0 <= k <= cols...), được: {err:?}"
    );
}

#[test]
fn k_negative_is_rejected() {
    let mut c = call("tk1", 1);
    c.k = -1;
    c.values = operand("values", 2, 0, 4);
    c.indices = operand("indices", 2, 0, 8);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 0, 1, 1),
        TensorSpec::new("indices", 0, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("k<0 phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("0 <= k <= cols")),
        "phải là TopkShape(tk1, 0 <= k <= cols...), được: {err:?}"
    );
}

#[test]
fn values_elem_mismatch_is_rejected() {
    // x elem 4 vs values elem 2: sizes follow each spec (32 vs 8 bytes) so
    // only the equal-elem rule fires.
    let mut c = call("tk1", 1);
    c.values = operand("values", 2, 2, 2);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 8, 1, 1),
        TensorSpec::new("indices", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("elem x!=values phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("equal x/values")),
        "phải là TopkShape(tk1, equal x/values...), được: {err:?}"
    );
}

#[test]
fn indices_elem_not_8_is_rejected() {
    // indices elem 4 (size 16 theo spec) thay vì 8 (i64).
    let mut c = call("tk1", 1);
    c.indices = operand("indices", 2, 2, 4);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 16, 1, 1),
        TensorSpec::new("indices", 16, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("indices elem!=8 phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("indices requires element size 8")),
        "phải là TopkShape(tk1, indices requires element size 8...), được: {err:?}"
    );
}

#[test]
fn x_elem_outside_set_is_rejected() {
    // x==values elem 16 ngoài {1,2,4,8} dù sizes khớp spec (128/64 bytes).
    let mut c = call("tk1", 1);
    c.x = operand("x", 2, 4, 16);
    c.values = operand("values", 2, 2, 16);
    let tensors = vec![
        TensorSpec::new("x", 128, 0, 1),
        TensorSpec::new("values", 64, 1, 1),
        TensorSpec::new("indices", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("x elem ngoài tập phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("{1,2,4,8}")),
        "phải là TopkShape(tk1, {{1,2,4,8}}...), được: {err:?}"
    );
}

#[test]
fn x_elem1_is_accepted_at_planner() {
    // Planner is elem-size based: x==values elem 1 passes here. Elem 1
    // includes bool and i8 indistinguishably — the planner knows only the
    // element size in bytes, not the real dtype; the kernel handles the
    // real dtype at the runner (bool: MLL_E_UNSUPPORTED; i8: accepted).
    let mut c = call("tk1", 1);
    c.x = operand("x", 2, 4, 1);
    c.values = operand("values", 2, 2, 1);
    let tensors = vec![
        TensorSpec::new("x", 8, 0, 1),
        TensorSpec::new("values", 4, 1, 1),
        TensorSpec::new("indices", 32, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("x elem 1 phải Ok ở planner");
    assert_eq!(plan.topk_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "elem 1: plan phải qua verifier: {errors:?}"
    );
}

#[test]
fn values_rows_mismatch_is_rejected() {
    let mut c = call("tk1", 1);
    c.values = operand("values", 1, 2, 4);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 8, 1, 1),
        TensorSpec::new("indices", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("values.rows lệch phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("values rows must equal x rows")),
        "phải là TopkShape(tk1, values rows...), được: {err:?}"
    );
}

#[test]
fn indices_rows_mismatch_is_rejected() {
    let mut c = call("tk1", 1);
    c.indices = operand("indices", 1, 2, 8);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 16, 1, 1),
        TensorSpec::new("indices", 16, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("indices.rows lệch phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("indices rows must equal x rows")),
        "phải là TopkShape(tk1, indices rows...), được: {err:?}"
    );
}

#[test]
fn values_cols_not_equal_k_is_rejected() {
    // values [2,1] (8 bytes) trong khi k=2.
    let mut c = call("tk1", 1);
    c.values = operand("values", 2, 1, 4);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 8, 1, 1),
        TensorSpec::new("indices", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("values.cols != k phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("values cols must equal k")),
        "phải là TopkShape(tk1, values cols...), được: {err:?}"
    );
}

#[test]
fn indices_cols_not_equal_k_is_rejected() {
    let mut c = call("tk1", 1);
    c.indices = operand("indices", 2, 1, 8);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 16, 1, 1),
        TensorSpec::new("indices", 16, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("indices.cols != k phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("indices cols must equal k")),
        "phải là TopkShape(tk1, indices cols...), được: {err:?}"
    );
}

#[test]
fn x_stride_wrong_is_rejected() {
    let mut c = call("tk1", 1);
    c.x.stride0 = 5;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("x stride0=5 != cols=4 phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("non-contiguous")),
        "phải là TopkShape(tk1, non-contiguous...), được: {err:?}"
    );
}

#[test]
fn values_stride_wrong_is_rejected() {
    let mut c = call("tk1", 1);
    c.values.stride0 = 3;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("values stride0=3 != cols=2 phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("non-contiguous")),
        "phải là TopkShape(tk1, non-contiguous...), được: {err:?}"
    );
}

#[test]
fn indices_stride_wrong_is_rejected() {
    let mut c = call("tk1", 1);
    c.indices.stride0 = 3;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("indices stride0=3 != cols=2 phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("non-contiguous")),
        "phải là TopkShape(tk1, non-contiguous...), được: {err:?}"
    );
}

#[test]
fn cols_beyond_i64_is_rejected_not_wrapped() {
    // Regression: cols=2^63 on zero-size x (rows=0) must not wrap
    // through a bare `cols as i64`; the planner must return TopkShape via
    // i64::try_from. k=0 <= C nên chỉ stride0 của x vi phạm; x là operand
    // đầu tiên trong vòng kiểm nên lỗi bắn ở x.
    let huge = 1u64 << 63;
    let c = TopkCallSpec {
        id: "tk1".to_string(),
        op_index: 1,
        x: TopkOperandSpec {
            tensor: "x".to_string(),
            rows: 0,
            cols: huge,
            stride0: i64::MIN,
            stride1: 1,
            element_size_bytes: 4,
        },
        values: operand("values", 0, 0, 4),
        indices: operand("indices", 0, 0, 8),
        k: 0,
    };
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("values", 0, 1, 1),
        TensorSpec::new("indices", 0, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("cols>=2^63 phải bị chối");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("exceeds i64")),
        "phải là TopkShape(tk1, exceeds i64...), được: {err:?}"
    );
}

#[test]
fn unknown_x_tensor_is_typed_error() {
    let mut c = call("tk1", 1);
    c.x.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor x không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownTopkTensor { ref call_id, operand: CopyOperand::A, ref name }
            if call_id == "tk1" && name == "missing"
        ),
        "phải là UnknownTopkTensor(tk1,A,missing), được: {err:?}"
    );
}

#[test]
fn unknown_values_tensor_is_typed_error() {
    let mut c = call("tk1", 1);
    c.values.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor values không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownTopkTensor { ref call_id, operand: CopyOperand::B, ref name }
            if call_id == "tk1" && name == "missing"
        ),
        "phải là UnknownTopkTensor(tk1,B,missing), được: {err:?}"
    );
}

#[test]
fn unknown_indices_tensor_is_typed_error() {
    let mut c = call("tk1", 1);
    c.indices.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor indices không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownTopkTensor { ref call_id, operand: CopyOperand::Out, ref name }
            if call_id == "tk1" && name == "missing"
        ),
        "phải là UnknownTopkTensor(tk1,Out,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_topk_id_is_typed_error() {
    // Topk-topk collision executed.
    let err = plan(&tensors(), &[], &[], &[call("dup", 1), call("dup", 1)])
        .expect_err("trùng id topk phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateTopkCall { id } if id == "dup"),
        "phải là DuplicateTopkCall(dup), được: {err:?}"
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
fn topk_id_colliding_with_matmul_id_is_rejected() {
    // The topk duplicate check runs in validate_topk_calls before matmul
    // expansion, so the collision error fires first.
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("x", 2, 4),
        b: matmul_operand("x", 2, 4),
        out: matmul_operand("x", 2, 4),
    };
    let err = plan(
        &tensors(),
        std::slice::from_ref(&matmul),
        &[],
        &[call("shared1", 1)],
    )
    .expect_err("topk id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateTopkCall { id } if id == "shared1"),
        "va chạm matmul phải là DuplicateTopkCall(shared1), được: {err:?}"
    );
}

fn copy_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> CopyOperandSpec {
    CopyOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

#[test]
fn topk_id_colliding_with_copy_id_is_rejected() {
    // Copy validates fully first (src/out both "x" [2,4] elem4 = 32 bytes,
    // matching tensors()), then the topk/copy id collision fires in
    // validate_topk_calls.
    let copy = CopyCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        src: copy_operand("x", 2, 4, 4),
        out: copy_operand("x", 2, 4, 4),
    };
    let err = plan(
        &tensors(),
        &[],
        std::slice::from_ref(&copy),
        &[call("shared1", 1)],
    )
    .expect_err("topk id == copy id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateTopkCall { id } if id == "shared1"),
        "va chạm copy phải là DuplicateTopkCall(shared1), được: {err:?}"
    );
}

#[test]
fn not_live_x_is_rejected() {
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 0),
        TensorSpec::new("values", 16, 1, 1),
        TensorSpec::new("indices", 32, 1, 1),
    ];
    let err =
        plan(&tensors, &[], &[], &[call("tk1", 1)]).expect_err("x không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("live range")),
        "phải là TopkShape(tk1, live range...), được: {err:?}"
    );
}

#[test]
fn not_live_values_is_rejected() {
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 16, 1, 0),
        TensorSpec::new("indices", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[call("tk1", 1)])
        .expect_err("values không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("live range")),
        "phải là TopkShape(tk1, live range...), được: {err:?}"
    );
}

#[test]
fn not_live_indices_is_rejected() {
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 16, 1, 1),
        TensorSpec::new("indices", 32, 1, 0),
    ];
    let err = plan(&tensors, &[], &[], &[call("tk1", 1)])
        .expect_err("indices không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::TopkShape { call_id, detail } if call_id == "tk1" && detail.contains("live range")),
        "phải là TopkShape(tk1, live range...), được: {err:?}"
    );
}

#[test]
fn zero_rows_is_accepted() {
    // rows=0: x [0,4], values/indices [0,2] đều size 0 và qua planner +
    // verifier (kernel numel output = 0 trả OK ở runner).
    let mut c = call("tk1", 1);
    c.x = operand("x", 0, 4, 4);
    c.values = operand("values", 0, 2, 4);
    c.indices = operand("indices", 0, 2, 8);
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("values", 0, 1, 1),
        TensorSpec::new("indices", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("topk rows=0 phải Ok");
    assert_eq!(plan.topk_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan zero-rows phải qua verifier: {errors:?}"
    );
}

#[test]
fn zero_cols_with_k0_is_accepted() {
    // C=0 với k=0: x [2,0], values/indices [2,0] đều size 0 (kernel OK kể
    // cả C=0 khi k=0, `select.h`).
    let mut c = call("tk1", 1);
    c.k = 0;
    c.x = operand("x", 2, 0, 4);
    c.values = operand("values", 2, 0, 4);
    c.indices = operand("indices", 2, 0, 8);
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("values", 0, 1, 1),
        TensorSpec::new("indices", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("topk C=0 k=0 phải Ok");
    assert_eq!(plan.topk_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan zero-C phải qua verifier: {errors:?}"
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

fn hand_plan(tensors: Vec<PlannedTensor>, topk_ops: Vec<EffectiveTopk>) -> StepPlan {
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
        topk_ops,
        paged_attn_ops: Vec::new(),
        paged_kv_write_ops: Vec::new(),
        autocast_dtype: None,
        kernel_path: KernelPath::Ref,
    }
}

fn eff_topk(id: &str, x: &str, values: &str, indices: &str, k: i64) -> EffectiveTopk {
    EffectiveTopk {
        call_id: id.to_string(),
        op_index: 1,
        x: x.to_string(),
        values: values.to_string(),
        indices: indices.to_string(),
        k,
    }
}

fn assert_topk_overlap(errors: &[mll_core::plan::VerifyError], a: &str, b: &str) {
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::TopkOperandOverlap { call_id, a: oa, b: ob, op_index }
            if call_id == "tk1" && oa == a && ob == b && *op_index == 1
        )),
        "phải có TopkOperandOverlap(tk1,{a},{b},1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_topk_values_indices_same_tensor() {
    // values==indices (cùng tensor "t", size > 0): kernel cấm
    // values∩indices vì cùng một bộ đệm ghi hai kiểu khác nhau là không
    // xác định (`select.h` alias). x tách riêng ở [0,64), t ở [128,192).
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1), planned("t", 128, 64, 0, 1)],
        vec![eff_topk("tk1", "x", "t", "t", 2)],
    );
    let errors = verify_step(&plan);
    assert_topk_overlap(&errors, "t", "t");
}

#[test]
fn verifier_flags_topk_values_x_byte_overlap() {
    // values khác tensor với x nhưng khoảng byte chồng nhau (cả hai size
    // > 0): x [0,128), values [64,128) — values nằm trong x.
    let plan = hand_plan(
        vec![
            planned("x", 0, 128, 0, 1),
            planned("values", 64, 64, 0, 1),
            planned("indices", 192, 64, 0, 1),
        ],
        vec![eff_topk("tk1", "x", "values", "indices", 2)],
    );
    let errors = verify_step(&plan);
    assert_topk_overlap(&errors, "values", "x");
}

#[test]
fn verifier_flags_topk_indices_x_byte_overlap() {
    let plan = hand_plan(
        vec![
            planned("x", 0, 128, 0, 1),
            planned("values", 192, 64, 0, 1),
            planned("indices", 64, 64, 0, 1),
        ],
        vec![eff_topk("tk1", "x", "values", "indices", 2)],
    );
    let errors = verify_step(&plan);
    assert_topk_overlap(&errors, "indices", "x");
}

#[test]
fn verifier_does_not_flag_topk_k0_same_tensor_values_indices() {
    // k=0 ⇒ values/indices size 0: cùng tensor "t" size 0 không tạo lỗi
    // overlap cho cả ba cặp (verifier tính theo size_bytes; size 0 của
    // values/indices triệt cả values∩x, values∩indices, indices∩x).
    // Kernel trả OK khi output rỗng trước kiểm alias (`select.h` bước 7
    // trước bước 10).
    let plan = hand_plan(
        vec![planned("x", 0, 64, 0, 1), planned("t", 0, 0, 0, 1)],
        vec![eff_topk("tk1", "x", "t", "t", 0)],
    );
    let errors = verify_step(&plan);
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::TopkOperandOverlap { .. })),
        "size 0 cùng tensor không được tạo lỗi overlap, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.is_empty(),
        "plan k=0 size-0 phải sạch lỗi verifier, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn verifier_flags_topk_duplicate_unknown_and_not_live() {
    // Duplicate id (topk-topk) + indices unknown in the second call + x
    // dead before op 1 (last=0) in the first call.
    let plan = hand_plan(
        vec![
            planned("x", 0, 64, 0, 0),
            planned("values", 64, 64, 0, 1),
            planned("indices", 128, 64, 0, 1),
        ],
        vec![
            eff_topk("tk1", "x", "values", "indices", 2),
            eff_topk("tk1", "x", "values", "missing", 2),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateTopkCall { call_id } if call_id == "tk1"
        )),
        "phải có DuplicateTopkCall(tk1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownTopkTensor { call_id, tensor }
            if call_id == "tk1" && tensor == "missing"
        )),
        "phải có UnknownTopkTensor(tk1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::TopkLiveRange { call_id, tensor, op_index }
            if call_id == "tk1" && tensor == "x" && *op_index == 1
        )),
        "phải có TopkLiveRange(tk1,x,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_topk_id_colliding_with_matmul_and_copy() {
    let mut plan = hand_plan(
        vec![
            planned("x", 0, 64, 0, 1),
            planned("values", 64, 64, 0, 1),
            planned("indices", 128, 64, 0, 1),
        ],
        vec![
            eff_topk("shared1", "x", "values", "indices", 2),
            eff_topk("shared2", "x", "values", "indices", 2),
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
    plan.copy_ops = vec![EffectiveCopyCall {
        call_id: "shared2".to_string(),
        op_index: 1,
        src: "x".to_string(),
        out: "values".to_string(),
    }];
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateTopkCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicateTopkCall(shared1) vs matmul, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateTopkCall { call_id } if call_id == "shared2"
        )),
        "phải có DuplicateTopkCall(shared2) vs copy, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn calls_without_topk_leave_topk_ops_empty() {
    // `plan_step_calls` với `topks` rỗng: its copy_ops
    // are preserved and topk_ops stays empty.
    let copy = CopyCallSpec {
        id: "cp1".to_string(),
        op_index: 1,
        src: copy_operand("src", 2, 4, 4),
        out: copy_operand("out", 2, 4, 4),
    };
    let tensors = vec![
        TensorSpec::new("src", 32, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let plan = plan_step_calls(
        &input(KernelPath::Fast),
        &tensors,
        &PlanCalls {
            copies: &[copy],
            ..Default::default()
        },
    )
    .expect("đường plan_step_calls phải Ok");
    assert_eq!(
        plan.copy_ops.len(),
        1,
        "guard: copy_ops giữ nguyên qua with_copy"
    );
    assert!(
        plan.topk_ops.is_empty(),
        "guard: plan_step_calls không có topk_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_copy phải qua verifier: {errors:?}"
    );
}

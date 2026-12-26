//! Planner/verifier rope (`out = rope(x, cos, sin)`, half-split) v1.
//!
//! Covers: valid [2,4] x with [1,2] broadcast cos/sin; valid [2,4] x
//! with [2,2] cos/sin; odd x cols rejected; x cols=0 rejected; cos cols
//! wrong rejected; cos rows=3 into x rows=2 rejected; elem mismatch
//! rejected; elem1 rejected; unknown sin typed error (operand Out);
//! duplicate id; cross-kind collisions (matmul + masked_fill);
//! non-contiguous out rejected; not-live cos rejected; zero-rows x
//! accepted (cols>=2 even); verifier out∩cos overlap flagged ICE-0501;
//! verifier out∩x same-tensor flagged; verifier x∩cos same tensor
//! allowed; and the `plan_step_calls` guard
//! (`rope_ops` empty). No kernel/backend is run.

use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{
    CopyOperand, EffectiveMaskedFill, EffectiveMatmul, EffectiveRope, KernelPath,
    MaskedFillCallSpec, MaskedFillOperandSpec, MatmulCallSpec, MatmulOperandSpec, PlanCalls,
    PlanConfig, PlannedTensor, PlannerError, RopeCallSpec, RopeOperandSpec, SessionPlanInput,
    StepPlan, TensorSpec, VerifyErrorKind, plan_step_calls, verify_step,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> RopeOperandSpec {
    RopeOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// `out = rope(x, cos, sin)` with x/out 2x4 elem4 (32 bytes each) and
/// cos/sin 1x2 elem4 (8 bytes each) — the broadcast form.
fn call(id: &str, op_index: u32) -> RopeCallSpec {
    RopeCallSpec {
        id: id.to_string(),
        op_index,
        x: operand("x", 2, 4, 4),
        cos: operand("cos", 1, 2, 4),
        sin: operand("sin", 1, 2, 4),
        out: operand("out", 2, 4, 4),
        heads: 1,
    }
}

fn tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("cos", 8, 0, 1),
        TensorSpec::new("sin", 8, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ]
}

#[allow(clippy::too_many_arguments)]
fn plan(
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
    fills: &[MaskedFillCallSpec],
    ropes: &[RopeCallSpec],
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        &input(KernelPath::Ref),
        tensors,
        &PlanCalls {
            matmuls,
            masked_fills: fills,
            ropes,
            ..Default::default()
        },
    )
}

#[test]
fn valid_rope_broadcast_cos_sin_is_ok() {
    let plan =
        plan(&tensors(), &[], &[], &[call("rp1", 1)]).expect("rope hợp lệ [2,4]x[1,2] phải Ok");
    assert_eq!(plan.rope_ops.len(), 1);
    let eff = &plan.rope_ops[0];
    assert_eq!(eff.call_id, "rp1");
    assert_eq!(eff.op_index, 1);
    assert_eq!(
        (
            eff.x.as_str(),
            eff.cos.as_str(),
            eff.sin.as_str(),
            eff.out.as_str()
        ),
        ("x", "cos", "sin", "out")
    );
    assert!(plan.masked_fill_ops.is_empty());
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan rope hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn valid_rope_equal_row_cos_sin_is_ok() {
    // cos/sin [2,2] (16 bytes each) — the equal-row form.
    let mut c = call("rp1", 1);
    c.cos = operand("cos", 2, 2, 4);
    c.sin = operand("sin", 2, 2, 4);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("cos", 16, 0, 1),
        TensorSpec::new("sin", 16, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("rope hợp lệ [2,4]x[2,2] phải Ok");
    assert_eq!(plan.rope_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan rope [2,2] hợp lệ phải qua verifier: {errors:?}"
    );
}

#[test]
fn odd_x_cols_is_rejected() {
    // D=3 is odd: rejected even though all sizes are consistent.
    let mut c = call("rp1", 1);
    c.x = operand("x", 2, 3, 4);
    c.out = operand("out", 2, 3, 4);
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("cos", 8, 0, 1),
        TensorSpec::new("sin", 8, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("x cols lẻ phải Err");
    assert!(
        matches!(&err, PlannerError::RopeShape { call_id, .. } if call_id == "rp1"),
        "phải là RopeShape(rp1), được: {err:?}"
    );
}

#[test]
fn zero_x_cols_is_rejected() {
    // D=0: the kernel checks D before numel, so cols=0 is rejected even
    // though every operand is size 0.
    let mut c = call("rp1", 1);
    c.x = operand("x", 2, 0, 4);
    c.out = operand("out", 2, 0, 4);
    c.cos = operand("cos", 1, 0, 4);
    c.sin = operand("sin", 1, 0, 4);
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("cos", 0, 0, 1),
        TensorSpec::new("sin", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("x cols=0 phải Err");
    assert!(
        matches!(&err, PlannerError::RopeShape { call_id, .. } if call_id == "rp1"),
        "phải là RopeShape(rp1), được: {err:?}"
    );
}

#[test]
fn heads_split_x_cols_and_share_the_tables() {
    // x 2x4 with 2 heads: each head is 2 wide, so cos/sin have 1 column.
    let mut tensors = tensors();
    for t in &mut tensors[1..3] {
        *t = TensorSpec::new(t.name.clone(), 4, 0, 1);
    }
    let with_heads = |heads: u64| {
        let mut c = call("rp1", 1);
        c.cos = operand("cos", 1, 1, 4);
        c.sin = operand("sin", 1, 1, 4);
        c.heads = heads;
        plan(&tensors, &[], &[], &[c])
    };
    assert_eq!(with_heads(2).expect("2 head").rope_ops[0].heads, 2);
    for heads in [0, 1, 3, 4] {
        let err = with_heads(heads).expect_err("heads không khớp phải Err");
        assert!(
            matches!(&err, PlannerError::RopeShape { .. }),
            "heads {heads}: {err:?}"
        );
    }
}

#[test]
fn cos_cols_wrong_is_rejected() {
    // cos cols 3 != x.cols/2 = 2 (tensor size follows 1x3*4=12 bytes so
    // only the cols rule fires).
    let mut c = call("rp1", 1);
    c.cos = operand("cos", 1, 3, 4);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("cos", 12, 0, 1),
        TensorSpec::new("sin", 8, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("cos cols=3 != 2 phải Err");
    assert!(
        matches!(&err, PlannerError::RopeShape { call_id, .. } if call_id == "rp1"),
        "phải là RopeShape(rp1), được: {err:?}"
    );
}

#[test]
fn cos_rows_three_into_x_rows_two_is_rejected() {
    // cos rows 3 is neither 1 nor x.rows=2 (tensor size follows
    // 3x2*4=24 bytes so only the rows rule fires).
    let mut c = call("rp1", 1);
    c.cos = operand("cos", 3, 2, 4);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("cos", 24, 0, 1),
        TensorSpec::new("sin", 8, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("cos rows=3 vào x rows=2 phải Err");
    assert!(
        matches!(&err, PlannerError::RopeShape { call_id, .. } if call_id == "rp1"),
        "phải là RopeShape(rp1), được: {err:?}"
    );
}

#[test]
fn elem_mismatch_is_rejected() {
    // cos elem 2 vs x elem 4: all four operands must share one elem in
    // {2,4,8}. The cos tensor size follows 1x2*2=4 bytes so only the
    // elem rule fires.
    let mut c = call("rp1", 1);
    c.cos = operand("cos", 1, 2, 2);
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("cos", 4, 0, 1),
        TensorSpec::new("sin", 8, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("cos elem2 vs x elem4 phải Err");
    assert!(
        matches!(&err, PlannerError::RopeShape { call_id, .. } if call_id == "rp1"),
        "phải là RopeShape(rp1), được: {err:?}"
    );
}

#[test]
fn elem_one_is_rejected() {
    // elem 1 is outside {2,4,8} even when all four operands agree on it.
    let mut c = call("rp1", 1);
    c.x = operand("x", 2, 4, 1);
    c.cos = operand("cos", 1, 2, 1);
    c.sin = operand("sin", 1, 2, 1);
    c.out = operand("out", 2, 4, 1);
    let tensors = vec![
        TensorSpec::new("x", 8, 0, 1),
        TensorSpec::new("cos", 2, 0, 1),
        TensorSpec::new("sin", 2, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
    ];
    let err = plan(&tensors, &[], &[], &[c]).expect_err("elem1 cả bốn phải Err");
    assert!(
        matches!(&err, PlannerError::RopeShape { call_id, .. } if call_id == "rp1"),
        "phải là RopeShape(rp1), được: {err:?}"
    );
}

#[test]
fn unknown_sin_tensor_is_typed_error() {
    let mut c = call("rp1", 1);
    c.sin.tensor = "missing".to_string();
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("tensor sin không tồn tại phải Err");
    assert!(
        matches!(
            err,
            PlannerError::UnknownRopeTensor { ref call_id, operand: CopyOperand::Out, ref name }
            if call_id == "rp1" && name == "missing"
        ),
        "phải là UnknownRopeTensor(rp1,Out,missing), được: {err:?}"
    );
}

#[test]
fn duplicate_rope_id_is_typed_error() {
    let err = plan(&tensors(), &[], &[], &[call("dup", 1), call("dup", 1)])
        .expect_err("trùng id rope phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateRopeCall { id } if id == "dup"),
        "phải là DuplicateRopeCall(dup), được: {err:?}"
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
fn rope_id_colliding_with_matmul_id_is_rejected() {
    // a=[2,4] (x), b=[4,4] needs a 64-byte tensor; "cos" is 8 bytes, so
    // matmul size validation would also fail — but the rope duplicate
    // check runs first in validate_rope_calls.
    let matmul = MatmulCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        a: matmul_operand("x", 2, 4),
        b: matmul_operand("cos", 4, 4),
        out: matmul_operand("out", 2, 4),
    };
    let err = plan(
        &tensors(),
        std::slice::from_ref(&matmul),
        &[],
        &[call("shared1", 1)],
    )
    .expect_err("rope id == matmul id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateRopeCall { id } if id == "shared1"),
        "va chạm matmul phải là DuplicateRopeCall(shared1), được: {err:?}"
    );
}

fn mf_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> MaskedFillOperandSpec {
    MaskedFillOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

#[test]
fn rope_id_colliding_with_masked_fill_id_is_rejected() {
    // The masked_fill validates first (x/out 2x4 elem4, mask "sin" as
    // 1x2 elem1 would need a 2-byte tensor), so give "sin" 2 bytes and a
    // matching rope sin spec (1x2 elem1)? No — then rope elem rules
    // fail later than the dup check, and the dup check runs first in
    // validate_rope_calls. To keep masked_fill validation fully valid,
    // use a separate mask tensor of 2 bytes.
    let fill = MaskedFillCallSpec {
        id: "shared1".to_string(),
        op_index: 1,
        value: 0.0,
        x: mf_operand("x", 2, 4, 4),
        mask: mf_operand("mask", 2, 4, 1),
        out: mf_operand("out", 2, 4, 4),
    };
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("cos", 8, 0, 1),
        TensorSpec::new("sin", 8, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
        TensorSpec::new("mask", 8, 0, 1),
    ];
    let err = plan(
        &tensors,
        &[],
        std::slice::from_ref(&fill),
        &[call("shared1", 1)],
    )
    .expect_err("rope id == masked_fill id phải Err");
    assert!(
        matches!(&err, PlannerError::DuplicateRopeCall { id } if id == "shared1"),
        "va chạm masked_fill phải là DuplicateRopeCall(shared1), được: {err:?}"
    );
}

#[test]
fn non_contiguous_out_is_rejected() {
    // Padded row stride (stride0=5 != cols=4); v1 requires
    // stride0==cols && stride1==1 for x/out.
    let mut c = call("rp1", 1);
    c.out.stride0 = 5;
    let err = plan(&tensors(), &[], &[], &[c]).expect_err("out stride0=5 != cols=4 phải Err");
    assert!(
        matches!(&err, PlannerError::RopeShape { call_id, .. } if call_id == "rp1"),
        "phải là RopeShape(rp1), được: {err:?}"
    );
}

#[test]
fn not_live_cos_is_rejected() {
    // cos dies before op 1 (last=0) but the rope runs at op_index=1.
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("cos", 8, 0, 0),
        TensorSpec::new("sin", 8, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let err =
        plan(&tensors, &[], &[], &[call("rp1", 1)]).expect_err("cos không sống tại op 1 phải Err");
    assert!(
        matches!(&err, PlannerError::RopeShape { call_id, .. } if call_id == "rp1"),
        "phải là RopeShape(rp1), được: {err:?}"
    );
}

#[test]
fn zero_rows_is_accepted() {
    // rows=0 with cols=4 (even, >=2): numel 0 is fine; cos/sin rows 0
    // equals x.rows (or use 1 — both accepted).
    let mut c = call("rp1", 1);
    c.x = operand("x", 0, 4, 4);
    c.out = operand("out", 0, 4, 4);
    c.cos = operand("cos", 1, 2, 4);
    c.sin = operand("sin", 1, 2, 4);
    let tensors = vec![
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("cos", 8, 0, 1),
        TensorSpec::new("sin", 8, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let plan = plan(&tensors, &[], &[], &[c]).expect("rope rows=0 phải Ok");
    assert_eq!(plan.rope_ops.len(), 1);
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "plan zero-rows phải qua verifier: {errors:?}"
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

fn hand_plan(tensors: Vec<PlannedTensor>, rope_ops: Vec<EffectiveRope>) -> StepPlan {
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
        rope_ops,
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

fn eff_rope(id: &str, x: &str, cos: &str, sin: &str, out: &str) -> EffectiveRope {
    EffectiveRope {
        call_id: id.to_string(),
        op_index: 1,
        x: x.to_string(),
        cos: cos.to_string(),
        sin: sin.to_string(),
        out: out.to_string(),
        heads: 1,
    }
}

#[test]
fn verifier_flags_rope_out_cos_overlap() {
    // out overlaps cos's byte range (both size > 0): the kernel forbids
    // out∩cos alias. cos at [0,64), out at [32,96), x/sin disjoint.
    let plan = hand_plan(
        vec![
            planned("x", 128, 64, 0, 1),
            planned("cos", 0, 64, 0, 1),
            planned("sin", 192, 64, 0, 1),
            planned("out", 32, 64, 1, 1),
        ],
        vec![eff_rope("rp1", "x", "cos", "sin", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::RopeOperandOverlap { call_id, input, out, op_index }
            if call_id == "rp1" && input == "cos" && out == "out" && *op_index == 1
        )),
        "phải có RopeOperandOverlap(rp1,cos,out,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_rope_out_x_same_tensor() {
    // out==x (same tensor) counts as overlap: the kernel forbids writing
    // over an input that is still being read.
    let plan = hand_plan(
        vec![
            planned("t", 0, 64, 0, 1),
            planned("cos", 64, 64, 0, 1),
            planned("sin", 128, 64, 0, 1),
        ],
        vec![eff_rope("rp1", "t", "cos", "sin", "t")],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::RopeOperandOverlap { call_id, input, out, op_index }
            if call_id == "rp1" && input == "t" && out == "t" && *op_index == 1
        )),
        "phải có RopeOperandOverlap(rp1,t,t,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_allows_rope_x_cos_same_tensor() {
    // x∩cos allowed: all inputs are read-only, so sharing one tensor
    // between x and cos must produce no RopeOperandOverlap. out is
    // disjoint from every input.
    let plan = hand_plan(
        vec![
            planned("shared", 0, 64, 0, 1),
            planned("sin", 64, 64, 0, 1),
            planned("out", 128, 64, 1, 1),
        ],
        vec![eff_rope("rp1", "shared", "shared", "sin", "out")],
    );
    let errors = verify_step(&plan);
    assert!(
        !errors
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::RopeOperandOverlap { .. })),
        "x==cos (cùng tensor, chỉ đọc) không được tạo lỗi overlap, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_rope_duplicate_unknown_and_not_live() {
    // Duplicate id + sin unknown in the second call + cos dead before
    // op 1 (last=0) in the first call.
    let plan = hand_plan(
        vec![
            planned("x", 0, 64, 0, 1),
            planned("cos", 64, 64, 0, 0),
            planned("sin", 128, 64, 0, 1),
            planned("out", 192, 64, 1, 1),
        ],
        vec![
            eff_rope("rp1", "x", "cos", "sin", "out"),
            eff_rope("rp1", "x", "cos", "missing", "out"),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateRopeCall { call_id } if call_id == "rp1"
        )),
        "phải có DuplicateRopeCall(rp1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::UnknownRopeTensor { call_id, tensor }
            if call_id == "rp1" && tensor == "missing"
        )),
        "phải có UnknownRopeTensor(rp1,missing), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::RopeLiveRange { call_id, tensor, op_index }
            if call_id == "rp1" && tensor == "cos" && *op_index == 1
        )),
        "phải có RopeLiveRange(rp1,cos,1), được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().all(|e| e.code_number() == 501),
        "mọi lỗi verifier giữ mã ICE-0501"
    );
}

#[test]
fn verifier_flags_rope_id_colliding_with_matmul_and_masked_fill() {
    let mut plan = hand_plan(
        vec![
            planned("x", 0, 64, 0, 1),
            planned("cos", 64, 64, 0, 1),
            planned("sin", 128, 64, 0, 1),
            planned("out", 192, 64, 1, 1),
        ],
        vec![
            eff_rope("shared1", "x", "cos", "sin", "out"),
            eff_rope("shared2", "x", "cos", "sin", "out"),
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
    plan.masked_fill_ops = vec![EffectiveMaskedFill {
        call_id: "shared2".to_string(),
        op_index: 1,
        value: 0.0,
        x: "x".to_string(),
        mask: "x".to_string(),
        out: "x".to_string(),
    }];
    let errors = verify_step(&plan);
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateRopeCall { call_id } if call_id == "shared1"
        )),
        "phải có DuplicateRopeCall(shared1) vs matmul, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
    assert!(
        errors.iter().any(|e| matches!(
            &e.kind,
            VerifyErrorKind::DuplicateRopeCall { call_id } if call_id == "shared2"
        )),
        "phải có DuplicateRopeCall(shared2) vs masked_fill, được: {:?}",
        errors.iter().map(|e| &e.kind).collect::<Vec<_>>()
    );
}

#[test]
fn calls_without_rope_leave_rope_ops_empty() {
    let plan = plan_step_calls(&input(KernelPath::Fast), &tensors(), &PlanCalls::default())
        .expect("đường plan_step_calls phải Ok");
    assert!(
        plan.masked_fill_ops.is_empty(),
        "guard: plan_step_calls không có masked_fill_ops"
    );
    assert!(
        plan.rope_ops.is_empty(),
        "guard: plan_step_calls không có rope_ops"
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "guard: plan with_masked_fill phải qua verifier: {errors:?}"
    );
}

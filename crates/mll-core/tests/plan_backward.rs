//! Builder StepPlan -> autodiff Graph (`build_backward_for_step`).
//!
//! Phủ mọi dòng của bảng backward: op có backward (gelu, layernorm,
//! reduce, embedding, masked_fill, rope, dense_attn, copy, scale), cast theo
//! `is_float`, op không khả vi là lá hằng, `Opaque` chặn trên đường tới loss và
//! bỏ qua ngoài đường, axpy luôn bị chối, matmul copy/autocast vào graph khi giữ
//! sống (retain), chối `matmul_copy_not_retained` khi không giữ sống trên đường tới
//! loss. Plan dựng bằng planner công khai; không chạy kernel hay backend.
//!
//! Quy ước: tensor đầu vào ghi trước khi chạy có def = 0; op ở op_index k có
//! đầu ra def = k; kích thước tensor = rows * cols * elem.

use mll_core::autodiff::{
    BinaryKind, ForwardOp, GradRole, ReduceGradKind, TensorId, verify_backward_order,
};
use mll_core::dtype::DType;
use mll_core::plan::{
    ArgmaxCallSpec, ArgmaxOperandSpec, BinaryCallSpec, BinaryOpKind, BinaryOperandSpec,
    CastCallSpec, CastOperandSpec, CompareCallSpec, CompareOpKind, CompareOperandSpec,
    CopyCallSpec, CopyOperandSpec, DenseAttnCallSpec, DenseAttnOperandSpec, EmbeddingCallSpec,
    EmbeddingOperandSpec, KernelPath, MaskedFillCallSpec, MaskedFillOperandSpec, MatmulCallSpec,
    MatmulOperandSpec, NormCallSpec, NormKind, NormOperandSpec, PagedAttnCallSpec,
    PagedKvWriteCallSpec, PagedOperandSpec, PlanCalls, PlanConfig, PlannerError, ReduceCallSpec,
    ReduceKind, ReduceOperandSpec, RopeCallSpec, RopeOperandSpec, SampleCallSpec,
    SampleOperandSpec, ScalarOperandSpec, ScaleAxpyCallSpec, ScaleAxpyKind, SessionPlanInput,
    SoftmaxCallSpec, SoftmaxOperandSpec, StepPlan, TensorSpec, TopkCallSpec, TopkOperandSpec,
    UnaryCallSpec, UnaryOpKind, UnaryOperandSpec, build_backward_for_step,
    build_backward_for_step_typed, plan_step, plan_step_calls,
};

fn input(path: KernelPath) -> SessionPlanInput {
    SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: path,
        thread_count: 1,
    }
}

fn copy_input() -> SessionPlanInput {
    let mut config = PlanConfig::train(4 << 30);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    }
}

fn autocast_input() -> SessionPlanInput {
    let mut config = PlanConfig::train(4 << 30);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    config.autocast = Some(DType::BF16);
    SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    }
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

fn softmax_operand(tensor: &str, rows: u64, cols: u64) -> SoftmaxOperandSpec {
    SoftmaxOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

fn norm_operand(tensor: &str, rows: u64, cols: u64) -> NormOperandSpec {
    NormOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

fn binary_operand(tensor: &str, rows: u64, cols: u64) -> BinaryOperandSpec {
    BinaryOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

fn unary_operand(tensor: &str, rows: u64, cols: u64) -> UnaryOperandSpec {
    UnaryOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

fn layout_operand(tensor: &str, rows: u64, cols: u64, s0: i64, s1: i64) -> MatmulOperandSpec {
    MatmulOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: s0,
        stride1: s1,
        element_size_bytes: 4,
    }
}

fn cast_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> CastOperandSpec {
    CastOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

fn compare_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> CompareOperandSpec {
    CompareOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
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

fn embedding_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> EmbeddingOperandSpec {
    EmbeddingOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

fn masked_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> MaskedFillOperandSpec {
    MaskedFillOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

fn rope_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> RopeOperandSpec {
    RopeOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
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

fn scalar_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> ScalarOperandSpec {
    ScalarOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

fn paged_operand(tensor: &str, rows: u64, cols: u64, elem: u64) -> PagedOperandSpec {
    PagedOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    }
}

/// So sánh `CompareOpKind` trên `a`, `b` (2x3 elem 4) với `out` cho trước.
fn compare_call(
    id: &str,
    op_index: u32,
    op: CompareOpKind,
    out: &str,
    out_elem: u64,
) -> CompareCallSpec {
    CompareCallSpec {
        id: id.to_string(),
        op_index,
        op,
        a: compare_operand("a", 2, 3, 4),
        b: compare_operand("b", 2, 3, 4),
        out: compare_operand(out, 2, 3, out_elem),
    }
}

/// `out = masked_fill(x, mask, -1.5)`: x/out 2x3 elem 4, mask 2x3 elem 1.
fn masked_call(id: &str, op_index: u32, x: &str, mask: &str, out: &str) -> MaskedFillCallSpec {
    MaskedFillCallSpec {
        id: id.to_string(),
        op_index,
        value: -1.5,
        x: masked_operand(x, 2, 3, 4),
        mask: masked_operand(mask, 2, 3, 1),
        out: masked_operand(out, 2, 3, 4),
    }
}

/// Mọi danh sách lời gọi, cùng thứ tự trường với `PlanCalls`.
/// Mặc định rỗng: mỗi ca chỉ điền slot nó cần.
#[derive(Default)]
struct Calls<'a> {
    matmuls: &'a [MatmulCallSpec],
    binaries: &'a [BinaryCallSpec],
    unaries: &'a [UnaryCallSpec],
    compares: &'a [CompareCallSpec],
    casts: &'a [CastCallSpec],
    scales: &'a [ScaleAxpyCallSpec],
    softmaxes: &'a [SoftmaxCallSpec],
    norms: &'a [NormCallSpec],
    reduces: &'a [ReduceCallSpec],
    embeddings: &'a [EmbeddingCallSpec],
    masked_fills: &'a [MaskedFillCallSpec],
    ropes: &'a [RopeCallSpec],
    argmaxes: &'a [ArgmaxCallSpec],
    dense_attns: &'a [DenseAttnCallSpec],
    samples: &'a [SampleCallSpec],
    copies: &'a [CopyCallSpec],
    topks: &'a [TopkCallSpec],
    paged_attns: &'a [PagedAttnCallSpec],
    paged_kv_writes: &'a [PagedKvWriteCallSpec],
}

fn plan_with(
    inp: &SessionPlanInput,
    tensors: &[TensorSpec],
    c: Calls<'_>,
) -> Result<StepPlan, PlannerError> {
    plan_step_calls(
        inp,
        tensors,
        &PlanCalls {
            matmuls: c.matmuls,
            binaries: c.binaries,
            unaries: c.unaries,
            compares: c.compares,
            casts: c.casts,
            scalars: c.scales,
            softmaxes: c.softmaxes,
            norms: c.norms,
            reduces: c.reduces,
            embeddings: c.embeddings,
            cross_entropies: &[],
            masked_fills: c.masked_fills,
            ropes: c.ropes,
            argmaxes: c.argmaxes,
            dense_attns: c.dense_attns,
            samples: c.samples,
            copies: c.copies,
            topks: c.topks,
            attns: c.paged_attns,
            kv_writes: c.paged_kv_writes,
        },
    )
}

fn matmul_call() -> MatmulCallSpec {
    MatmulCallSpec {
        id: "mm1".to_string(),
        op_index: 0,
        a: matmul_operand("x", 2, 3),
        b: matmul_operand("w", 3, 2),
        out: matmul_operand("h", 2, 2),
    }
}

fn matmul_tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 24, 0, 0),
        TensorSpec::new("w", 24, 0, 0),
        TensorSpec::new("h", 16, 0, 0),
    ]
}

/// `y = softmax(h)` with h/y [2,2] at op_index 1.
fn softmax_call() -> SoftmaxCallSpec {
    SoftmaxCallSpec {
        id: "sm1".to_string(),
        op_index: 1,
        x: softmax_operand("h", 2, 2),
        out: softmax_operand("y", 2, 2),
    }
}

fn plan_matmul_softmax() -> StepPlan {
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 0),
        TensorSpec::new("w", 24, 0, 0),
        TensorSpec::new("h", 16, 0, 1),
        TensorSpec::new("y", 16, 1, 1),
    ];
    plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            matmuls: &[matmul_call()],
            softmaxes: &[softmax_call()],
            ..Default::default()
        },
    )
    .expect("plan matmul->softmax phải Ok")
}

fn plan_matmul_only() -> StepPlan {
    plan_step(&input(KernelPath::Ref), &matmul_tensors(), &[matmul_call()])
        .expect("plan matmul-only phải Ok")
}

#[test]
fn matmul_softmax_builds_backward_in_reverse_order() {
    let plan = plan_matmul_softmax();
    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "y").expect("builder matmul->softmax phải Ok");

    // First-encounter order in the merged (op_index) schedule:
    // x, w are leaves of the matmul; h is its out; y is softmax out.
    assert_eq!(forward_names, vec!["x", "w", "h", "y"]);
    assert_eq!(
        graph.ops(),
        vec![
            (2, ForwardOp::Matmul2D { a: 0, b: 1 }),
            (3, ForwardOp::SoftmaxLast { x: 2 }),
        ]
    );

    verify_backward_order(&graph, &backward).expect("backward order phải sạch");

    assert_eq!(backward.steps.len(), 2);
    // Reverse order: softmax step first, then matmul.
    assert_eq!(backward.steps[0].op, ForwardOp::SoftmaxLast { x: 2 });
    assert_eq!(backward.steps[0].out, 3);
    assert_eq!(backward.steps[1].op, ForwardOp::Matmul2D { a: 0, b: 1 });
    assert_eq!(backward.steps[1].out, 2);
    assert_eq!(backward.leaves_in_order, vec![0, 1]);
}

#[test]
fn matmul_only_loss_is_matmul_out_ok() {
    let plan = plan_matmul_only();
    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "h").expect("builder matmul-only phải Ok");

    assert_eq!(forward_names, vec!["x", "w", "h"]);
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].op, ForwardOp::Matmul2D { a: 0, b: 1 });
    assert_eq!(backward.steps[0].out, 2);
    assert_eq!(backward.leaves_in_order, vec![0, 1]);
}

#[test]
fn binary_mul_same_operand_builds_backward() {
    // out = x * x (a và b cùng một tensor): builder cấp cùng TensorId
    // cho cả hai vị trí; trước đây là UnsupportedBackwardOp.
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let mul = BinaryCallSpec {
        id: "mul1".to_string(),
        op_index: 1,
        op: BinaryOpKind::Mul,
        a: binary_operand("x", 2, 2),
        b: binary_operand("x", 2, 2),
        out: binary_operand("out", 2, 2),
    };
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            binaries: &[mul],
            ..Default::default()
        },
    )
    .expect("plan binary mul phải Ok");

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder binary mul phải Ok");
    assert_eq!(forward_names, vec!["x", "out"]);
    assert_eq!(
        graph.ops(),
        vec![(
            1,
            ForwardOp::Binary {
                kind: BinaryKind::Mul,
                a: 0,
                b: 0,
            }
        )]
    );
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].kernel(), "mll_mul_backward");
    assert_eq!(
        backward.steps[0].contributions[0].map(|c| (c.target, c.role)),
        Some((0, GradRole::Primary))
    );
    assert_eq!(
        backward.steps[0].contributions[1].map(|c| (c.target, c.role)),
        Some((0, GradRole::Secondary))
    );
    assert_eq!(backward.leaves_in_order, vec![0]);
}

#[test]
fn binary_div_builds_backward() {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let div = BinaryCallSpec {
        id: "div1".to_string(),
        op_index: 1,
        op: BinaryOpKind::Div,
        a: binary_operand("a", 2, 3),
        b: binary_operand("b", 2, 3),
        out: binary_operand("out", 2, 3),
    };
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            binaries: &[div],
            ..Default::default()
        },
    )
    .expect("plan binary div phải Ok");

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder binary div phải Ok");
    assert_eq!(forward_names, vec!["a", "b", "out"]);
    assert_eq!(
        graph.ops(),
        vec![(
            2,
            ForwardOp::Binary {
                kind: BinaryKind::Div,
                a: 0,
                b: 1,
            }
        )]
    );
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].kernel(), "mll_div_backward");
    assert_eq!(backward.leaves_in_order, vec![0, 1]);
}

#[test]
fn gelu_unary_builds_ok() {
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let gelu = UnaryCallSpec {
        id: "gelu1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Gelu,
        x: unary_operand("x", 2, 3),
        out: unary_operand("out", 2, 3),
    };
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            unaries: &[gelu],
            ..Default::default()
        },
    )
    .expect("plan gelu phải Ok");

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder gelu phải Ok");
    assert_eq!(forward_names, vec!["x", "out"]);
    assert_eq!(graph.ops(), vec![(1, ForwardOp::Gelu { x: 0 })]);
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].op, ForwardOp::Gelu { x: 0 });
    assert_eq!(backward.steps[0].kernel(), "mll_gelu_backward");
    assert_eq!(backward.leaves_in_order, vec![0]);
}

#[test]
fn silu_unary_builds_ok() {
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let silu = UnaryCallSpec {
        id: "silu1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: unary_operand("x", 2, 3),
        out: unary_operand("out", 2, 3),
    };
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            unaries: &[silu],
            ..Default::default()
        },
    )
    .expect("plan silu phải Ok");

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder silu phải Ok");
    assert_eq!(forward_names, vec!["x", "out"]);
    assert_eq!(graph.ops(), vec![(1, ForwardOp::Silu { x: 0 })]);
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].op, ForwardOp::Silu { x: 0 });
}

#[test]
fn unknown_loss_tensor_is_typed_error() {
    let plan = plan_matmul_only();
    let err = build_backward_for_step(&plan, "missing")
        .expect_err("loss không có trong plan.tensors phải Err");
    assert!(
        matches!(&err, PlannerError::UnknownLossTensor { name } if name == "missing"),
        "phải là UnknownLossTensor(missing), được: {err:?}"
    );
}

#[test]
fn rmsnorm_uses_eps_bits_from_effective_norm() {
    let eps = 2.5e-6_f64;
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("weight", 12, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let rms = NormCallSpec {
        id: "rn1".to_string(),
        op_index: 1,
        kind: NormKind::RmsNorm,
        eps,
        x: norm_operand("x", 2, 3),
        weight: norm_operand("weight", 1, 3),
        out: norm_operand("out", 2, 3),
        bias: None,
    };
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            norms: &[rms],
            ..Default::default()
        },
    )
    .expect("plan rmsnorm phải Ok");
    assert_eq!(plan.norm_ops[0].eps, eps);

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder rmsnorm phải Ok");
    assert_eq!(forward_names, vec!["x", "weight", "out"]);
    assert_eq!(
        graph.ops(),
        vec![(
            2,
            ForwardOp::RmsNorm {
                x: 0,
                weight: 1,
                eps_bits: eps.to_bits(),
            },
        )]
    );
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(
        backward.steps[0].op,
        ForwardOp::RmsNorm {
            x: 0,
            weight: 1,
            eps_bits: plan.norm_ops[0].eps.to_bits(),
        }
    );
}

#[test]
fn layernorm_builds_three_contributions() {
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("weight", 12, 0, 1),
        TensorSpec::new("bias", 12, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let ln = NormCallSpec {
        id: "ln1".to_string(),
        op_index: 1,
        kind: NormKind::LayerNorm,
        eps: 1e-5,
        x: norm_operand("x", 2, 3),
        weight: norm_operand("weight", 1, 3),
        out: norm_operand("out", 2, 3),
        bias: Some(norm_operand("bias", 1, 3)),
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            norms: &[ln],
            ..Default::default()
        },
    )
    .expect("plan layernorm phải Ok");

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder layernorm phải Ok");
    assert_eq!(forward_names.len(), 4);
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let ops = graph.ops();
    assert_eq!(ops.len(), 1);
    let (out_id, op) = ops[0];
    let ForwardOp::LayerNorm {
        x,
        weight,
        bias,
        eps_bits,
    } = op
    else {
        panic!("phải là LayerNorm, được: {op:?}");
    };
    assert_eq!(eps_bits, 1e-5_f64.to_bits());
    assert_eq!(backward.steps.len(), 1);
    let step = &backward.steps[0];
    assert_eq!(step.out, out_id);
    assert_eq!(step.kernel(), "mll_layernorm_backward");
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((x, GradRole::Primary))
    );
    assert_eq!(
        step.contributions[1].map(|c| (c.target, c.role)),
        Some((weight, GradRole::Secondary))
    );
    assert_eq!(
        step.contributions[2].map(|c| (c.target, c.role)),
        Some((bias, GradRole::Tertiary))
    );
    assert_eq!(backward.leaves_in_order, vec![x, weight, bias]);
}

#[test]
fn reduce_kinds_build_ok() {
    let cases = [
        (ReduceKind::Sum, ReduceGradKind::Sum, "mll_sum_backward"),
        (ReduceKind::Mean, ReduceGradKind::Mean, "mll_mean_backward"),
        (ReduceKind::Max, ReduceGradKind::Max, "mll_max_backward"),
    ];
    for (kind, grad_kind, kernel) in cases {
        let tensors = vec![
            TensorSpec::new("x", 24, 0, 1),
            TensorSpec::new("out", 4, 1, 1),
        ];
        let call = ReduceCallSpec {
            id: "rd1".to_string(),
            op_index: 1,
            kind,
            x: reduce_operand("x", 2, 3, 4),
            out: reduce_operand("out", 1, 1, 4),
        };
        let plan = plan_with(
            &input(KernelPath::Ref),
            &tensors,
            Calls {
                reduces: &[call],
                ..Default::default()
            },
        )
        .expect("plan reduce phải Ok");
        let (graph, backward, forward_names) =
            build_backward_for_step(&plan, "out").expect("builder reduce phải Ok");
        assert_eq!(forward_names, vec!["x", "out"]);
        let want = ForwardOp::Reduce {
            kind: grad_kind,
            x: 0,
        };
        assert_eq!(graph.ops(), vec![(1, want)]);
        assert_eq!(backward.steps.len(), 1);
        assert_eq!(backward.steps[0].op, want);
        assert_eq!(backward.steps[0].kernel(), kernel);
        assert_eq!(backward.leaves_in_order, vec![0]);
    }
}

#[test]
fn embedding_builds_with_idx_as_aux_operand() {
    let tensors = vec![
        TensorSpec::new("idx", 16, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let emb = EmbeddingCallSpec {
        id: "emb1".to_string(),
        op_index: 1,
        idx: embedding_operand("idx", 2, 2, 4),
        weight: embedding_operand("weight", 3, 2, 4),
        out: embedding_operand("out", 2, 4, 4),
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            embeddings: &[emb],
            ..Default::default()
        },
    )
    .expect("plan embedding phải Ok");

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder embedding phải Ok");
    assert_eq!(forward_names.len(), 3);
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let ops = graph.ops();
    assert_eq!(ops.len(), 1);
    let (out_id, op) = ops[0];
    let ForwardOp::Embedding { idx, weight } = op else {
        panic!("phải là Embedding, được: {op:?}");
    };
    assert_eq!(backward.steps.len(), 1);
    let step = &backward.steps[0];
    assert_eq!(step.out, out_id);
    assert_eq!(step.kernel(), "mll_embedding_backward");
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((weight, GradRole::Primary))
    );
    assert!(step.contributions[1].is_none());
    assert!(step.contributions[2].is_none());
    assert_eq!(backward.leaves_in_order, vec![weight]);
    assert!(!backward.leaves_in_order.contains(&idx));
}

#[test]
fn masked_fill_builds_with_mask_as_aux_operand() {
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("mask", 6, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            masked_fills: &[masked_call("mf1", 1, "x", "mask", "out")],
            ..Default::default()
        },
    )
    .expect("plan masked_fill phải Ok");

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder masked_fill phải Ok");
    assert_eq!(forward_names.len(), 3);
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let ops = graph.ops();
    assert_eq!(ops.len(), 1);
    let (out_id, op) = ops[0];
    let ForwardOp::MaskedFill { x, mask } = op else {
        panic!("phải là MaskedFill, được: {op:?}");
    };
    assert_eq!(backward.steps.len(), 1);
    let step = &backward.steps[0];
    assert_eq!(step.out, out_id);
    assert_eq!(step.kernel(), "mll_masked_fill_backward");
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((x, GradRole::Primary))
    );
    assert!(step.contributions[1].is_none());
    assert!(step.contributions[2].is_none());
    assert_eq!(backward.leaves_in_order, vec![x]);
    assert!(!backward.leaves_in_order.contains(&mask));
}

#[test]
fn rope_builds_with_cos_sin_as_aux_operands() {
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("cos", 8, 0, 1),
        TensorSpec::new("sin", 8, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let rope = RopeCallSpec {
        id: "rp1".to_string(),
        op_index: 1,
        x: rope_operand("x", 2, 4, 4),
        cos: rope_operand("cos", 1, 2, 4),
        sin: rope_operand("sin", 1, 2, 4),
        out: rope_operand("out", 2, 4, 4),
        heads: 1,
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            ropes: &[rope],
            ..Default::default()
        },
    )
    .expect("plan rope phải Ok");

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder rope phải Ok");
    assert_eq!(forward_names.len(), 4);
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let ops = graph.ops();
    assert_eq!(ops.len(), 1);
    let (out_id, op) = ops[0];
    let ForwardOp::Rope {
        x,
        cos,
        sin,
        heads: 1,
    } = op
    else {
        panic!("phải là Rope, được: {op:?}");
    };
    assert_eq!(backward.steps.len(), 1);
    let step = &backward.steps[0];
    assert_eq!(step.out, out_id);
    assert_eq!(step.kernel(), "mll_rope_backward");
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((x, GradRole::Primary))
    );
    assert!(step.contributions[1].is_none());
    assert!(step.contributions[2].is_none());
    assert_eq!(backward.leaves_in_order, vec![x]);
    assert!(!backward.leaves_in_order.contains(&cos));
    assert!(!backward.leaves_in_order.contains(&sin));
}

#[test]
fn dense_attn_builds_three_contributions() {
    let tensors = vec![
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 16, 0, 1),
        TensorSpec::new("v", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let da = DenseAttnCallSpec {
        id: "da1".to_string(),
        op_index: 1,
        q: dense_operand("q", 2, 2, 4),
        k: dense_operand("k", 2, 2, 4),
        v: dense_operand("v", 2, 2, 4),
        out: dense_operand("out", 2, 2, 4),
        scale: 0.5,
        is_causal: true,
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            dense_attns: &[da],
            ..Default::default()
        },
    )
    .expect("plan dense_attention phải Ok");

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder dense_attention phải Ok");
    assert_eq!(forward_names.len(), 4);
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let ops = graph.ops();
    assert_eq!(ops.len(), 1);
    let (out_id, op) = ops[0];
    let ForwardOp::DenseAttn {
        q,
        k,
        v,
        scale_bits,
        is_causal,
    } = op
    else {
        panic!("phải là DenseAttn, được: {op:?}");
    };
    assert_eq!(scale_bits, 0.5_f64.to_bits());
    assert!(is_causal);
    assert_eq!(backward.steps.len(), 1);
    let step = &backward.steps[0];
    assert_eq!(step.out, out_id);
    assert_eq!(step.kernel(), "mll_dense_attention_backward");
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((q, GradRole::Primary))
    );
    assert_eq!(
        step.contributions[1].map(|c| (c.target, c.role)),
        Some((k, GradRole::Secondary))
    );
    assert_eq!(
        step.contributions[2].map(|c| (c.target, c.role)),
        Some((v, GradRole::Tertiary))
    );
    assert_eq!(backward.leaves_in_order, vec![q, k, v]);
}

#[test]
fn copy_op_builds_identity() {
    let tensors = vec![
        TensorSpec::new("src", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let cp = CopyCallSpec {
        id: "cp1".to_string(),
        op_index: 1,
        src: copy_operand("src", 2, 2, 4),
        out: copy_operand("out", 2, 2, 4),
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            copies: &[cp],
            ..Default::default()
        },
    )
    .expect("plan copy phải Ok");

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder copy phải Ok");
    assert_eq!(forward_names, vec!["src", "out"]);
    assert_eq!(graph.ops(), vec![(1, ForwardOp::Identity { x: 0 })]);
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].op, ForwardOp::Identity { x: 0 });
    assert_eq!(backward.steps[0].kernel(), "mll_copy");
    assert_eq!(
        backward.steps[0].contributions[0].map(|c| (c.target, c.role)),
        Some((0, GradRole::Primary))
    );
    assert_eq!(backward.leaves_in_order, vec![0]);
}

#[test]
fn scale_op_builds_scale() {
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let sc = ScaleAxpyCallSpec {
        id: "sa1".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.5,
        x: scalar_operand("x", 2, 3, 4),
        y_or_out: scalar_operand("out", 2, 3, 4),
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            scales: &[sc],
            ..Default::default()
        },
    )
    .expect("plan scale phải Ok");

    let (graph, backward, forward_names) =
        build_backward_for_step(&plan, "out").expect("builder scale phải Ok");
    assert_eq!(forward_names, vec!["x", "out"]);
    let want = ForwardOp::Scale {
        x: 0,
        alpha_bits: 2.5_f64.to_bits(),
    };
    assert_eq!(graph.ops(), vec![(1, want)]);
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].op, want);
    assert_eq!(backward.steps[0].kernel(), "mll_scale");
    assert_eq!(backward.leaves_in_order, vec![0]);
}

fn cast_plan() -> StepPlan {
    let tensors = vec![
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let cast = CastCallSpec {
        id: "cast1".to_string(),
        op_index: 1,
        x: cast_operand("x", 2, 3, 4),
        out: cast_operand("out", 2, 3, 4),
    };
    plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            casts: &[cast],
            ..Default::default()
        },
    )
    .expect("plan cast phải Ok")
}

#[test]
fn cast_float_to_float_builds_cast() {
    let plan = cast_plan();
    let all_float = |_: &str| true;
    let (graph, backward, forward_names) = build_backward_for_step_typed(&plan, "out", &all_float)
        .expect("cast số thực -> số thực phải Ok");
    assert_eq!(forward_names, vec!["x", "out"]);
    assert_eq!(graph.ops(), vec![(1, ForwardOp::Cast { x: 0 })]);
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].op, ForwardOp::Cast { x: 0 });
    assert_eq!(backward.steps[0].kernel(), "mll_cast");
    assert_eq!(backward.leaves_in_order, vec![0]);
}

#[test]
fn cast_dst_not_float_is_non_differentiable_loss() {
    let plan = cast_plan();
    let dst_not_float = |name: &str| name != "out";
    let err = build_backward_for_step_typed(&plan, "out", &dst_not_float)
        .expect_err("đích không phải số thực làm loss hằng phải Err");
    assert!(
        matches!(&err, PlannerError::UnsupportedBackwardOp { op_kind, .. } if *op_kind == "non_differentiable_loss"),
        "phải là UnsupportedBackwardOp(non_differentiable_loss), được: {err:?}"
    );
}

#[test]
fn cast_src_not_float_is_non_differentiable_loss() {
    let plan = cast_plan();
    let src_not_float = |name: &str| name != "x";
    let err = build_backward_for_step_typed(&plan, "out", &src_not_float)
        .expect_err("nguồn không phải số thực làm loss hằng phải Err");
    assert!(
        matches!(&err, PlannerError::UnsupportedBackwardOp { op_kind, .. } if *op_kind == "non_differentiable_loss"),
        "phải là UnsupportedBackwardOp(non_differentiable_loss), được: {err:?}"
    );
}

#[test]
fn compare_eq_loss_is_non_differentiable() {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 6, 1, 1),
    ];
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            compares: &[compare_call("eq1", 1, CompareOpKind::Eq, "out", 1)],
            ..Default::default()
        },
    )
    .expect("plan eq phải Ok");
    let err = build_backward_for_step(&plan, "out").expect_err("loss là eq phải Err");
    assert!(
        matches!(&err, PlannerError::UnsupportedBackwardOp { op_kind, .. } if *op_kind == "non_differentiable_loss"),
        "phải là UnsupportedBackwardOp(non_differentiable_loss), được: {err:?}"
    );
}

/// `mask = cmp(a, b)` ở op 0 (mask elem 1), rồi `out = masked_fill(x, mask)` ở op 1.
fn compare_consumed_as_mask(kind: CompareOpKind) -> Result<StepPlan, PlannerError> {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 0),
        TensorSpec::new("b", 24, 0, 0),
        TensorSpec::new("mask", 6, 0, 1),
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            compares: &[compare_call("cmp1", 0, kind, "mask", 1)],
            masked_fills: &[masked_call("mf1", 1, "x", "mask", "out")],
            ..Default::default()
        },
    )
}

/// Đầu ra không khả vi được tiêu thụ như mask: nó là lá hằng, không có bước backward riêng.
fn assert_mask_is_constant_leaf(plan: &StepPlan) {
    let (graph, backward, _names) =
        build_backward_for_step(plan, "out").expect("loss khả vi tiêu thụ lá hằng phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let ops = graph.ops();
    assert_eq!(
        ops.len(),
        1,
        "chỉ masked_fill là op, mask không có op: {ops:?}"
    );
    let ForwardOp::MaskedFill { x, mask } = ops[0].1 else {
        panic!("phải là MaskedFill, được: {:?}", ops[0].1);
    };
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.leaves_in_order, vec![x]);
    assert!(!backward.leaves_in_order.contains(&mask));
    assert!(ops.iter().all(|(id, _)| *id != mask));
    assert!(backward.contributions.iter().all(|c| c.target != mask));
}

#[test]
fn compare_eq_consumed_as_mask_is_constant_leaf() {
    let plan = compare_consumed_as_mask(CompareOpKind::Eq).expect("plan eq->masked_fill phải Ok");
    assert_mask_is_constant_leaf(&plan);
}

#[test]
fn compare_lt_consumed_as_mask_is_constant_leaf() {
    let plan = compare_consumed_as_mask(CompareOpKind::Lt).expect("plan lt->masked_fill phải Ok");
    assert_mask_is_constant_leaf(&plan);
}

#[test]
fn argmax_loss_is_non_differentiable() {
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 0),
        TensorSpec::new("am", 8, 0, 0),
    ];
    let am = ArgmaxCallSpec {
        id: "am1".to_string(),
        op_index: 0,
        x: argmax_operand("x", 2, 2, 4),
        out: argmax_operand("am", 1, 1, 8),
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            argmaxes: &[am],
            ..Default::default()
        },
    )
    .expect("plan argmax phải Ok");
    let err = build_backward_for_step(&plan, "am").expect_err("loss là argmax phải Err");
    assert!(
        matches!(&err, PlannerError::UnsupportedBackwardOp { op_kind, .. } if *op_kind == "non_differentiable_loss"),
        "phải là UnsupportedBackwardOp(non_differentiable_loss), được: {err:?}"
    );
}

#[test]
fn argmax_off_loss_path_does_not_block() {
    // argmax (không khả vi) nằm ngoài đường tới loss: không được chối.
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 0),
        TensorSpec::new("am", 8, 0, 0),
        TensorSpec::new("s_in", 16, 0, 1),
        TensorSpec::new("s_out", 16, 1, 1),
    ];
    let am = ArgmaxCallSpec {
        id: "am1".to_string(),
        op_index: 0,
        x: argmax_operand("x", 2, 2, 4),
        out: argmax_operand("am", 1, 1, 8),
    };
    let silu = UnaryCallSpec {
        id: "silu1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: unary_operand("s_in", 2, 2),
        out: unary_operand("s_out", 2, 2),
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            argmaxes: &[am],
            unaries: &[silu],
            ..Default::default()
        },
    )
    .expect("plan argmax + silu phải Ok");

    let (graph, backward, _names) =
        build_backward_for_step(&plan, "s_out").expect("argmax ngoài đường tới loss phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert!(matches!(backward.steps[0].op, ForwardOp::Silu { .. }));
}

#[test]
fn sample_consumed_as_embedding_idx_is_constant_leaf() {
    // ids = sample(logits) ở op 0 (i64 [2,1]), emb = embedding(ids, w) ở op 1.
    let tensors = vec![
        TensorSpec::new("logits", 32, 0, 0),
        TensorSpec::new("ids", 16, 0, 1),
        TensorSpec::new("w", 24, 0, 1),
        TensorSpec::new("emb", 16, 1, 1),
    ];
    let sample = SampleCallSpec {
        id: "s1".to_string(),
        op_index: 0,
        logits: sample_operand("logits", 2, 4, 4),
        out: sample_operand("ids", 2, 1, 8),
        temperature: 1.0,
        top_k: 0,
        seed: 42,
    };
    let emb = EmbeddingCallSpec {
        id: "emb1".to_string(),
        op_index: 1,
        idx: embedding_operand("ids", 2, 1, 8),
        weight: embedding_operand("w", 3, 2, 4),
        out: embedding_operand("emb", 2, 2, 4),
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            samples: &[sample],
            embeddings: &[emb],
            ..Default::default()
        },
    )
    .expect("plan sample->embedding phải Ok");

    let (graph, backward, _names) =
        build_backward_for_step(&plan, "emb").expect("loss embedding phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let ops = graph.ops();
    assert_eq!(ops.len(), 1, "sample không có op backward: {ops:?}");
    let ForwardOp::Embedding { idx, weight } = ops[0].1 else {
        panic!("phải là Embedding, được: {:?}", ops[0].1);
    };
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.leaves_in_order, vec![weight]);
    assert!(!backward.leaves_in_order.contains(&idx));
    assert!(ops.iter().all(|(id, _)| *id != idx));
}

#[test]
fn topk_indices_consumed_as_embedding_idx_is_constant_leaf() {
    // (values, indices) = topk(x, 2) ở op 0, emb = embedding(indices, w) ở op 1.
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 0),
        TensorSpec::new("values", 16, 0, 0),
        TensorSpec::new("ids", 32, 0, 1),
        TensorSpec::new("w", 24, 0, 1),
        TensorSpec::new("emb", 32, 1, 1),
    ];
    let tk = TopkCallSpec {
        id: "tk1".to_string(),
        op_index: 0,
        x: topk_operand("x", 2, 4, 4),
        values: topk_operand("values", 2, 2, 4),
        indices: topk_operand("ids", 2, 2, 8),
        k: 2,
    };
    let emb = EmbeddingCallSpec {
        id: "emb1".to_string(),
        op_index: 1,
        idx: embedding_operand("ids", 2, 2, 8),
        weight: embedding_operand("w", 3, 2, 4),
        out: embedding_operand("emb", 2, 4, 4),
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            topks: &[tk],
            embeddings: &[emb],
            ..Default::default()
        },
    )
    .expect("plan topk->embedding phải Ok");

    let (graph, backward, _names) =
        build_backward_for_step(&plan, "emb").expect("loss embedding phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let ops = graph.ops();
    assert_eq!(ops.len(), 1, "topk indices không có op backward: {ops:?}");
    let ForwardOp::Embedding { idx, weight } = ops[0].1 else {
        panic!("phải là Embedding, được: {:?}", ops[0].1);
    };
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.leaves_in_order, vec![weight]);
    assert!(!backward.leaves_in_order.contains(&idx));
    assert!(ops.iter().all(|(id, _)| *id != idx));
}

#[test]
fn minimum_on_loss_path_has_a_backward_step() {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            compares: &[compare_call("min1", 1, CompareOpKind::Minimum, "out", 4)],
            ..Default::default()
        },
    )
    .expect("plan minimum phải Ok");
    let (_, backward, _) = build_backward_for_step(&plan, "out").expect("minimum có đạo hàm");
    let kernels: Vec<_> = backward.steps.iter().map(|s| s.kernel()).collect();
    assert_eq!(kernels, ["mll_minimum_backward"]);
}

#[test]
fn maximum_on_loss_path_has_a_backward_step() {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            compares: &[compare_call("max1", 1, CompareOpKind::Maximum, "out", 4)],
            ..Default::default()
        },
    )
    .expect("plan maximum phải Ok");
    let (_, backward, _) = build_backward_for_step(&plan, "out").expect("maximum có đạo hàm");
    let kernels: Vec<_> = backward.steps.iter().map(|s| s.kernel()).collect();
    assert_eq!(kernels, ["mll_maximum_backward"]);
}

#[test]
fn minimum_off_loss_path_builds_ok() {
    // mn = minimum(a, b) ở op 0 không nằm trên đường tới s; s = silu(x) ở op 1.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 0),
        TensorSpec::new("b", 24, 0, 0),
        TensorSpec::new("mn", 24, 0, 0),
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("s", 24, 1, 1),
    ];
    let silu = UnaryCallSpec {
        id: "silu1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: unary_operand("x", 2, 3),
        out: unary_operand("s", 2, 3),
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            compares: &[compare_call("min1", 0, CompareOpKind::Minimum, "mn", 4)],
            unaries: &[silu],
            ..Default::default()
        },
    )
    .expect("plan minimum + silu phải Ok");
    let (graph, backward, _names) =
        build_backward_for_step(&plan, "s").expect("minimum ngoài đường tới loss phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert!(matches!(backward.steps[0].op, ForwardOp::Silu { .. }));
}

#[test]
fn topk_values_on_loss_path_is_unsupported() {
    let tensors = vec![
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 16, 1, 1),
        TensorSpec::new("indices", 32, 1, 1),
    ];
    let tk = TopkCallSpec {
        id: "tk1".to_string(),
        op_index: 1,
        x: topk_operand("x", 2, 4, 4),
        values: topk_operand("values", 2, 2, 4),
        indices: topk_operand("indices", 2, 2, 8),
        k: 2,
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            topks: &[tk],
            ..Default::default()
        },
    )
    .expect("plan topk phải Ok");
    let err = build_backward_for_step(&plan, "values")
        .expect_err("topk values trên đường tới loss phải Err");
    assert!(
        matches!(&err, PlannerError::UnsupportedBackwardOp { call_id, op_kind } if call_id == "tk1" && *op_kind == "topk_values"),
        "phải là UnsupportedBackwardOp(tk1, topk_values), được: {err:?}"
    );
}

#[test]
fn paged_attn_on_loss_path_is_unsupported() {
    let tensors = vec![
        TensorSpec::new("q", 64, 0, 1),
        TensorSpec::new("out", 64, 1, 1),
        TensorSpec::new("block_table", 24, 0, 1),
        TensorSpec::new("tok_seq", 8, 0, 1),
        TensorSpec::new("ctx_len", 8, 0, 1),
    ];
    let attn = PagedAttnCallSpec {
        id: "pa1".to_string(),
        op_index: 1,
        q: paged_operand("q", 4, 4, 4),
        out: paged_operand("out", 4, 4, 4),
        block_table: paged_operand("block_table", 2, 3, 4),
        tok_seq: paged_operand("tok_seq", 2, 1, 4),
        ctx_len: paged_operand("ctx_len", 2, 1, 4),
        scale: 0.5,
        h_q: 2,
        h_kv: 1,
        page_tokens: 2,
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            paged_attns: &[attn],
            ..Default::default()
        },
    )
    .expect("plan paged_attn phải Ok");
    let err =
        build_backward_for_step(&plan, "out").expect_err("paged_attn trên đường tới loss phải Err");
    assert!(
        matches!(&err, PlannerError::UnsupportedBackwardOp { call_id, op_kind } if call_id == "pa1" && *op_kind == "paged_attn"),
        "phải là UnsupportedBackwardOp(pa1, paged_attn), được: {err:?}"
    );
}

#[test]
fn paged_kv_write_is_ignored_by_backward() {
    // kv_write không có đầu ra trong arena: không được chối, loss là silu độc lập.
    let tensors = vec![
        TensorSpec::new("k_new", 32, 0, 0),
        TensorSpec::new("v_new", 32, 0, 0),
        TensorSpec::new("block_table", 24, 0, 0),
        TensorSpec::new("tok_seq", 8, 0, 0),
        TensorSpec::new("tok_pos", 8, 0, 0),
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("s", 16, 1, 1),
    ];
    let kv = PagedKvWriteCallSpec {
        id: "kv1".to_string(),
        op_index: 0,
        k_new: paged_operand("k_new", 2, 4, 4),
        v_new: paged_operand("v_new", 2, 4, 4),
        block_table: paged_operand("block_table", 2, 3, 4),
        tok_seq: paged_operand("tok_seq", 2, 1, 4),
        tok_pos: paged_operand("tok_pos", 2, 1, 4),
        h_kv: 1,
        page_tokens: 2,
    };
    let silu = UnaryCallSpec {
        id: "silu1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: unary_operand("x", 2, 2),
        out: unary_operand("s", 2, 2),
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            unaries: &[silu],
            paged_kv_writes: &[kv],
            ..Default::default()
        },
    )
    .expect("plan kv_write + silu phải Ok");
    let (graph, backward, _names) =
        build_backward_for_step(&plan, "s").expect("kv_write bị bỏ qua, loss silu phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert!(matches!(backward.steps[0].op, ForwardOp::Silu { .. }));
}

#[test]
fn axpy_is_unsupported_even_off_loss_path() {
    // axpy ghi đè tại chỗ nên luôn bị chối, kể cả khi loss là silu độc lập.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 0),
        TensorSpec::new("s", 24, 0, 0),
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("y", 24, 1, 1),
    ];
    let silu = UnaryCallSpec {
        id: "silu1".to_string(),
        op_index: 0,
        op: UnaryOpKind::Silu,
        x: unary_operand("a", 2, 3),
        out: unary_operand("s", 2, 3),
    };
    let axpy = ScaleAxpyCallSpec {
        id: "ax1".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Axpy,
        alpha: 0.5,
        x: scalar_operand("x", 2, 3, 4),
        y_or_out: scalar_operand("y", 2, 3, 4),
    };
    let plan = plan_with(
        &input(KernelPath::Ref),
        &tensors,
        Calls {
            unaries: &[silu],
            scales: &[axpy],
            ..Default::default()
        },
    )
    .expect("plan axpy phải Ok");
    let err = build_backward_for_step(&plan, "s").expect_err("axpy luôn bị chối");
    assert!(
        matches!(&err, PlannerError::UnsupportedBackwardOp { op_kind, .. } if *op_kind == "axpy_inplace"),
        "phải là UnsupportedBackwardOp(axpy_inplace), được: {err:?}"
    );
}

#[test]
fn typed_builder_with_all_float_matches_untyped() {
    let plan = plan_matmul_softmax();
    let (g1, b1, n1) = build_backward_for_step(&plan, "y").expect("builder untyped phải Ok");
    let all_float = |_: &str| true;
    let (g2, b2, n2) =
        build_backward_for_step_typed(&plan, "y", &all_float).expect("builder typed phải Ok");
    assert_eq!(n1, n2);
    assert_eq!(g1.ops(), g2.ops());
    assert_eq!(b1.steps.len(), b2.steps.len());
    for (s1, s2) in b1.steps.iter().zip(b2.steps.iter()) {
        assert_eq!(s1.op, s2.op);
        assert_eq!(s1.out, s2.out);
        assert_eq!(s1.kernel(), s2.kernel());
    }
    assert_eq!(b1.leaves_in_order, b2.leaves_in_order);
}

// Đợt 3b, Phần A.2: copy của matmul vào graph khi giữ sống (retain bật), hoặc chối typed khi
// không giữ sống và nằm trên đường tới loss. Kỳ vọng tính tay ghi trên từng ca.

/// Phiên plan cho matmul có copy: `autocast` tùy chọn, `retain` đặt `retain_matmul_copies`.
fn copy_session(autocast: Option<DType>, retain: bool) -> SessionPlanInput {
    let mut config = PlanConfig::train(4 << 30);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    config.autocast = autocast;
    config.retain_matmul_copies = retain;
    SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    }
}

/// Id của tensor `name` theo `forward_names` (id là chỉ số trong danh sách).
fn id_of(names: &[String], name: &str) -> TensorId {
    names
        .iter()
        .position(|n| n.as_str() == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name} trong forward_names: {names:?}"))
        as TensorId
}

/// Đúng một op của đồ thị có đầu ra `out`; trả về op đó.
fn op_producing(ops: &[(TensorId, ForwardOp)], out: TensorId) -> ForwardOp {
    let found: Vec<ForwardOp> = ops
        .iter()
        .filter(|(id, _)| *id == out)
        .map(|(_, op)| *op)
        .collect();
    assert_eq!(
        found.len(),
        1,
        "tensor {out} phải có đúng một op sinh ra: {ops:?}"
    );
    found[0]
}

#[test]
fn matmul_layout_copy_a_builds_identity_then_matmul() {
    // a broadcast (stride0 = 0) ở fp32, không autocast: copy có raw size bằng a nên là Identity.
    // Kỳ vọng: graph [Identity{a} -> mmA:copy:a, Matmul2D{copy, b} -> out], leaves [a, b].
    let tensors = vec![
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mmA".to_string(),
        op_index: 1,
        a: layout_operand("a", 2, 2, 0, 1),
        b: layout_operand("b", 2, 2, 2, 1),
        out: layout_operand("out", 2, 2, 2, 1),
    };
    let plan = plan_step(&copy_session(None, true), &tensors, &[call])
        .expect("plan matmul có copy layout phải Ok");
    let copy_a = plan.matmuls[0].a.clone();
    assert_eq!(copy_a, "mmA:copy:a");
    let (graph, backward, names) =
        build_backward_for_step(&plan, "out").expect("builder layout copy phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let a = id_of(&names, "a");
    let b = id_of(&names, "b");
    let ca = id_of(&names, &copy_a);
    let out = id_of(&names, "out");
    assert_eq!(
        graph.ops(),
        vec![
            (ca, ForwardOp::Identity { x: a }),
            (out, ForwardOp::Matmul2D { a: ca, b }),
        ]
    );
    // Lượt ngược chạm b (bước matmul) trước a (bước Identity).
    assert_eq!(backward.leaves_in_order, vec![b, a]);
    assert_eq!(backward.steps.len(), 2);
    assert_eq!(backward.steps[0].op, ForwardOp::Matmul2D { a: ca, b });
    assert_eq!(backward.steps[0].out, out);
    assert_eq!(backward.steps[1].op, ForwardOp::Identity { x: a });
    assert_eq!(backward.steps[1].kernel(), "mll_copy");
}

#[test]
fn matmul_out_copy_builds_matmul_then_identity_to_original_out() {
    // out stride (0,1) ngoài tập layout đầu ra: copy AfterMatmul. Matmul ghi vào out hiệu dụng,
    // Identity chép ra out gốc; loss là out gốc. Kỳ vọng: [Matmul2D -> eff, Identity{eff} -> out].
    let tensors = vec![
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mmO".to_string(),
        op_index: 1,
        a: layout_operand("a", 2, 2, 2, 1),
        b: layout_operand("b", 2, 2, 2, 1),
        out: layout_operand("out", 2, 2, 0, 1),
    };
    let plan = plan_step(&copy_session(None, true), &tensors, &[call])
        .expect("plan matmul có copy out phải Ok");
    let eff_out = plan.matmuls[0].out.clone();
    assert_ne!(
        eff_out, "out",
        "out stride (0,1) phải có bản copy hiệu dụng"
    );
    let (graph, backward, names) =
        build_backward_for_step(&plan, "out").expect("builder copy out phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let a = id_of(&names, "a");
    let b = id_of(&names, "b");
    let eff = id_of(&names, &eff_out);
    let out = id_of(&names, "out");
    assert_eq!(
        graph.ops(),
        vec![
            (eff, ForwardOp::Matmul2D { a, b }),
            (out, ForwardOp::Identity { x: eff }),
        ]
    );
    assert_eq!(backward.leaves_in_order, vec![a, b]);
    assert_eq!(backward.steps.len(), 2);
    assert_eq!(backward.steps[0].op, ForwardOp::Identity { x: eff });
    assert_eq!(backward.steps[0].out, out);
    assert_eq!(backward.steps[1].op, ForwardOp::Matmul2D { a, b });
    assert_eq!(backward.steps[1].out, eff);
}

/// Matmul "mmN" op 1 có copy của a (broadcast) và silu op 2 ngoài đường tới loss `out`.
/// Op lớn nhất của step là 2, nên copy a (last gốc = 1) giữ sống chỉ khi bật retain.
fn copy_then_silu_plan(retain: bool) -> StepPlan {
    let tensors = vec![
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
        TensorSpec::new("x", 16, 0, 2),
        TensorSpec::new("s", 16, 2, 2),
    ];
    let call = MatmulCallSpec {
        id: "mmN".to_string(),
        op_index: 1,
        a: layout_operand("a", 2, 2, 0, 1),
        b: layout_operand("b", 2, 2, 2, 1),
        out: layout_operand("out", 2, 2, 2, 1),
    };
    let silu = UnaryCallSpec {
        id: "silu1".to_string(),
        op_index: 2,
        op: UnaryOpKind::Silu,
        x: unary_operand("x", 2, 2),
        out: unary_operand("s", 2, 2),
    };
    plan_with(
        &copy_session(None, retain),
        &tensors,
        Calls {
            matmuls: &[call],
            unaries: &[silu],
            ..Default::default()
        },
    )
    .expect("plan matmul có copy + silu phải Ok")
}

#[test]
fn matmul_copy_not_retained_on_loss_path_is_typed_error() {
    // Cờ tắt: copy a có last 1 < op lớn nhất 2 nên không giữ sống. Loss là out của matmul
    // nằm trên đường tới loss, builder phải chối typed với matmul_copy_not_retained.
    let plan = copy_then_silu_plan(false);
    let copy = plan
        .tensors
        .iter()
        .find(|t| t.name == "mmN:copy:a")
        .expect("thiếu copy a của mmN");
    assert!(
        copy.last < 2,
        "tiền đề: copy không giữ sống nên last ({}) nhỏ hơn op lớn nhất 2",
        copy.last
    );
    let err = build_backward_for_step(&plan, "out")
        .expect_err("copy không giữ sống trên đường tới loss phải Err");
    assert!(
        matches!(&err, PlannerError::UnsupportedBackwardOp { call_id, op_kind } if call_id == "mmN" && *op_kind == "matmul_copy_not_retained"),
        "phải là UnsupportedBackwardOp(mmN, matmul_copy_not_retained), được: {err:?}"
    );
}

#[test]
fn matmul_copy_retained_with_later_op_builds_identity() {
    // Cùng plan với cờ bật: copy được giữ sống tới op 2 nên builder vào graph bình thường:
    // [Identity{a} -> mmN:copy:a, Matmul2D{copy, b} -> out], silu ngoài đường vào graph sau cùng.
    let plan = copy_then_silu_plan(true);
    let copy_a = plan.matmuls[0].a.clone();
    let (graph, backward, names) =
        build_backward_for_step(&plan, "out").expect("copy giữ sống trên đường tới loss phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let a = id_of(&names, "a");
    let b = id_of(&names, "b");
    let ca = id_of(&names, &copy_a);
    let out = id_of(&names, "out");
    let forward = graph.ops();
    assert_eq!(forward.len(), 3);
    assert!(matches!(forward[2].1, ForwardOp::Silu { x } if x == id_of(&names, "x")));
    assert_eq!(
        forward[..2],
        [
            (ca, ForwardOp::Identity { x: a }),
            (out, ForwardOp::Matmul2D { a: ca, b }),
        ]
    );
    // Lượt ngược chạm b (bước matmul) trước a (bước Identity).
    assert_eq!(backward.leaves_in_order, vec![b, a]);
    // silu ngoài đường tới loss có trong graph nhưng không sinh bước backward.
    assert_eq!(backward.steps.len(), 2);
}

#[test]
fn matmul_copy_off_loss_path_builds_ok() {
    // Copy của matmul nằm ngoài đường tới loss s = silu(x): builder phải Ok.
    let tensors = vec![
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
        TensorSpec::new("x", 16, 0, 2),
        TensorSpec::new("s", 16, 2, 2),
    ];
    let call = MatmulCallSpec {
        id: "mmA".to_string(),
        op_index: 1,
        a: layout_operand("a", 2, 2, 0, 1),
        b: layout_operand("b", 2, 2, 2, 1),
        out: layout_operand("out", 2, 2, 2, 1),
    };
    let silu = UnaryCallSpec {
        id: "silu1".to_string(),
        op_index: 2,
        op: UnaryOpKind::Silu,
        x: unary_operand("x", 2, 2),
        out: unary_operand("s", 2, 2),
    };
    let plan = plan_with(
        &copy_input(),
        &tensors,
        Calls {
            matmuls: &[call],
            unaries: &[silu],
            ..Default::default()
        },
    )
    .expect("plan matmul có copy + silu phải Ok");
    let (graph, backward, _names) =
        build_backward_for_step(&plan, "s").expect("matmul copy ngoài đường tới loss phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert!(matches!(backward.steps[0].op, ForwardOp::Silu { .. }));
}

/// Matmul f32 (a [2,3], b [3,4], out [2,4], đều hàng-chính) ở op 1 để autocast chèn cast.
fn autocast_matmul() -> (Vec<TensorSpec>, MatmulCallSpec) {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: layout_operand("a", 2, 3, 3, 1),
        b: layout_operand("b", 3, 4, 4, 1),
        out: layout_operand("out", 2, 4, 4, 1),
    };
    (tensors, call)
}

#[test]
fn matmul_autocast_bf16_on_loss_path_builds_cast_cast_matmul() {
    // Autocast bf16, copy giữ sống: graph là Cast(a), Cast(b), Matmul2D trên hai bản bf16.
    // Lá là a, b gốc. Copy bf16 của a [2,3]: 6 phần tử x 2 byte = 12 byte.
    let (tensors, mm) = autocast_matmul();
    let plan = plan_with(
        &copy_session(Some(DType::BF16), true),
        &tensors,
        Calls {
            matmuls: &[mm],
            ..Default::default()
        },
    )
    .expect("plan matmul autocast bf16 phải Ok");
    let copy_a = plan.matmuls[0].a.clone();
    let copy_b = plan.matmuls[0].b.clone();
    assert_eq!(copy_a, "mm:copy:a");
    assert_eq!(copy_b, "mm:copy:b");
    let raw_a = plan
        .tensors
        .iter()
        .find(|t| t.name == copy_a)
        .expect("thiếu copy a")
        .raw_size_bytes;
    assert_eq!(raw_a, 2 * 3 * 2, "copy bf16 của a: 6 phần tử x 2 byte");
    let (graph, backward, names) =
        build_backward_for_step(&plan, "out").expect("builder autocast bf16 phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let a = id_of(&names, "a");
    let b = id_of(&names, "b");
    let ca = id_of(&names, &copy_a);
    let cb = id_of(&names, &copy_b);
    let out = id_of(&names, "out");
    let ops = graph.ops();
    assert_eq!(ops.len(), 3, "graph là Cast, Cast, Matmul2D: {ops:?}");
    assert!(
        matches!(ops[0].1, ForwardOp::Cast { .. }) && matches!(ops[1].1, ForwardOp::Cast { .. }),
        "hai op đầu phải là Cast: {ops:?}"
    );
    assert_eq!(ops[2], (out, ForwardOp::Matmul2D { a: ca, b: cb }));
    assert_eq!(op_producing(&ops, ca), ForwardOp::Cast { x: a });
    assert_eq!(op_producing(&ops, cb), ForwardOp::Cast { x: b });
    assert_eq!(backward.leaves_in_order, vec![a, b]);
    assert_eq!(backward.steps.len(), 3);
    assert_eq!(backward.steps[0].op, ForwardOp::Matmul2D { a: ca, b: cb });
    assert_eq!(backward.steps[0].out, out);
    let cast_steps: Vec<ForwardOp> = backward.steps[1..].iter().map(|s| s.op).collect();
    assert!(
        cast_steps.contains(&ForwardOp::Cast { x: a })
            && cast_steps.contains(&ForwardOp::Cast { x: b }),
        "hai bước backward sau matmul phải là Cast của a và b: {cast_steps:?}"
    );
    for step in &backward.steps[1..] {
        assert_eq!(step.kernel(), "mll_cast");
    }
}

#[test]
fn matmul_autocast_shared_copy_has_one_cast() {
    // Hai call early (op 1) và late (op 2) cùng đọc a broadcast: bản copy dùng chung của a chỉ
    // vào graph một lần, thành đúng một Cast từ a; mọi Matmul2D đọc cùng id bản copy.
    // Loss là sum = out1 + out2 nên cả hai matmul nằm trên đường tới loss.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 2),
        TensorSpec::new("b1", 48, 0, 1),
        TensorSpec::new("b2", 48, 0, 2),
        TensorSpec::new("out1", 32, 1, 3),
        TensorSpec::new("out2", 32, 2, 3),
        TensorSpec::new("sum", 32, 3, 3),
    ];
    let early = MatmulCallSpec {
        id: "early".to_string(),
        op_index: 1,
        a: layout_operand("a", 2, 3, 0, 1),
        b: layout_operand("b1", 3, 4, 4, 1),
        out: layout_operand("out1", 2, 4, 4, 1),
    };
    let late = MatmulCallSpec {
        id: "late".to_string(),
        op_index: 2,
        a: layout_operand("a", 2, 3, 0, 1),
        b: layout_operand("b2", 3, 4, 4, 1),
        out: layout_operand("out2", 2, 4, 4, 1),
    };
    let add = BinaryCallSpec {
        id: "sum".to_string(),
        op_index: 3,
        op: BinaryOpKind::Add,
        a: binary_operand("out1", 2, 4),
        b: binary_operand("out2", 2, 4),
        out: binary_operand("sum", 2, 4),
    };
    let plan = plan_with(
        &copy_session(Some(DType::BF16), true),
        &tensors,
        Calls {
            matmuls: &[early, late],
            binaries: &[add],
            ..Default::default()
        },
    )
    .expect("plan hai matmul dùng chung a phải Ok");
    let shared = plan
        .matmuls
        .iter()
        .find(|m| m.call_id == "early")
        .expect("thiếu matmul early")
        .a
        .clone();
    let late_a = plan
        .matmuls
        .iter()
        .find(|m| m.call_id == "late")
        .expect("thiếu matmul late")
        .a
        .clone();
    assert_ne!(shared, "a", "a broadcast phải được copy");
    assert_eq!(shared, late_a, "hai call phải đọc cùng bản copy");
    let (graph, backward, names) =
        build_backward_for_step(&plan, "sum").expect("builder hai matmul dùng chung phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let a = id_of(&names, "a");
    let b1 = id_of(&names, "b1");
    let b2 = id_of(&names, "b2");
    let sh = id_of(&names, &shared);
    let ops = graph.ops();
    let casts_of_a = ops
        .iter()
        .filter(|(_, op)| *op == ForwardOp::Cast { x: a })
        .count();
    assert_eq!(casts_of_a, 1, "bản dùng chung chỉ một Cast từ a: {ops:?}");
    assert_eq!(op_producing(&ops, sh), ForwardOp::Cast { x: a });
    let matmul_ops: Vec<ForwardOp> = ops
        .iter()
        .map(|(_, op)| *op)
        .filter(|op| matches!(op, ForwardOp::Matmul2D { .. }))
        .collect();
    assert_eq!(
        matmul_ops.len(),
        2,
        "hai Matmul2D trên đường tới loss: {ops:?}"
    );
    for op in &matmul_ops {
        assert!(
            matches!(op, ForwardOp::Matmul2D { a: x, .. } if *x == sh),
            "mọi call đọc cùng id bản copy: {op:?}"
        );
    }
    let leaves = &backward.leaves_in_order;
    assert_eq!(leaves.len(), 3, "lá là a, b1, b2: {leaves:?}");
    assert!(leaves.contains(&a) && leaves.contains(&b1) && leaves.contains(&b2));
}

#[test]
fn matmul_autocast_x_at_x_casts_both_operands_from_x() {
    // x @ x với autocast bf16: cả hai toán hạng hiệu dụng đều là Cast của cùng tensor x,
    // và lá duy nhất của đồ thị là x.
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "xx".to_string(),
        op_index: 1,
        a: layout_operand("x", 2, 2, 2, 1),
        b: layout_operand("x", 2, 2, 2, 1),
        out: layout_operand("out", 2, 2, 2, 1),
    };
    let plan = plan_with(
        &copy_session(Some(DType::BF16), true),
        &tensors,
        Calls {
            matmuls: &[call],
            ..Default::default()
        },
    )
    .expect("plan x @ x autocast phải Ok");
    let ca = plan.matmuls[0].a.clone();
    let cb = plan.matmuls[0].b.clone();
    let (graph, backward, names) =
        build_backward_for_step(&plan, "out").expect("builder x @ x autocast phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    let x = id_of(&names, "x");
    let out = id_of(&names, "out");
    let ia = id_of(&names, &ca);
    let ib = id_of(&names, &cb);
    let ops = graph.ops();
    assert_eq!(op_producing(&ops, ia), ForwardOp::Cast { x });
    assert_eq!(op_producing(&ops, ib), ForwardOp::Cast { x });
    assert_eq!(
        op_producing(&ops, out),
        ForwardOp::Matmul2D { a: ia, b: ib }
    );
    assert_eq!(backward.leaves_in_order, vec![x]);
}

#[test]
fn matmul_autocast_off_loss_path_builds_ok() {
    let (mut tensors, mm) = autocast_matmul();
    tensors.push(TensorSpec::new("x", 24, 0, 2));
    tensors.push(TensorSpec::new("s", 24, 2, 2));
    let silu = UnaryCallSpec {
        id: "silu1".to_string(),
        op_index: 2,
        op: UnaryOpKind::Silu,
        x: unary_operand("x", 2, 3),
        out: unary_operand("s", 2, 3),
    };
    let plan = plan_with(
        &autocast_input(),
        &tensors,
        Calls {
            matmuls: &[mm],
            unaries: &[silu],
            ..Default::default()
        },
    )
    .expect("plan matmul autocast + silu phải Ok");
    let (graph, backward, _names) =
        build_backward_for_step(&plan, "s").expect("matmul autocast ngoài đường tới loss phải Ok");
    verify_backward_order(&graph, &backward).expect("backward order phải sạch");
    assert_eq!(backward.steps.len(), 1);
    assert!(matches!(backward.steps[0].op, ForwardOp::Silu { .. }));
}

/// Loss là đầu vào (không op nào sinh ra) thì builder chối bằng LossNotComputed,
/// không dựng graph rỗng. Plan: `l` là đầu vào, `y = l * l`.
#[test]
fn loss_that_is_an_input_is_loss_not_computed() {
    let tensors = vec![TensorSpec::new("l", 4, 0, 1), TensorSpec::new("y", 4, 1, 1)];
    let mul = BinaryCallSpec {
        id: "mul1".to_string(),
        op_index: 1,
        op: BinaryOpKind::Mul,
        a: binary_operand("l", 1, 1),
        b: binary_operand("l", 1, 1),
        out: binary_operand("y", 1, 1),
    };
    let plan = plan_step_calls(
        &input(KernelPath::Ref),
        &tensors,
        &PlanCalls {
            binaries: &[mul],
            ..Default::default()
        },
    )
    .expect("plan binary mul phải Ok");
    match build_backward_for_step(&plan, "l") {
        Err(PlannerError::LossNotComputed { name }) => assert_eq!(name, "l"),
        other => panic!("phải LossNotComputed, nhận {:?}", other.map(|_| ())),
    }
}

//! Test đơn vị cho API backward theo biến thể:
//! `inputs()`, `aux_inputs()`, `backward_kernel()`, đóng góp Primary/Secondary/
//! Tertiary, toán hạng phụ không nhận grad, và `Opaque` trên/ngoài đường tới loss.
//! Chỉ dùng API công khai của `mll_core::autodiff`.

use mll_core::autodiff::{
    AutodiffError, BinaryKind, ForwardOp, GradRole, Graph, ReduceGradKind, build_backward,
    contributions_by_target, verify_backward_order,
};

fn assert_copy_eq_hash<T: Copy + Eq + std::hash::Hash>() {}

fn assert_reduce_kind_traits<T>()
where
    T: std::fmt::Debug + Clone + Copy + PartialEq + Eq + std::hash::Hash,
{
}

#[test]
fn public_types_keep_the_traits_from_the_contract() {
    assert_copy_eq_hash::<ForwardOp>();
    assert_reduce_kind_traits::<ReduceGradKind>();
}

#[test]
fn inputs_aux_inputs_and_kernel_for_every_variant() {
    let mut g = Graph::new();
    let x = g.leaf();
    let w = g.leaf();
    let b = g.leaf();
    let t = g.leaf();
    let s = g.leaf();
    let cases: Vec<(ForwardOp, Vec<_>, Vec<_>, &str)> = vec![
        (
            ForwardOp::Matmul2D { a: x, b: w },
            vec![x, w],
            vec![],
            "mll_matmul_backward",
        ),
        (ForwardOp::Silu { x }, vec![x], vec![], "mll_silu_backward"),
        (
            ForwardOp::Binary {
                kind: BinaryKind::Add,
                a: x,
                b: w,
            },
            vec![x, w],
            vec![],
            "mll_add_backward",
        ),
        (
            ForwardOp::Binary {
                kind: BinaryKind::Sub,
                a: x,
                b: w,
            },
            vec![x, w],
            vec![],
            "mll_sub_backward",
        ),
        (
            ForwardOp::Binary {
                kind: BinaryKind::Mul,
                a: x,
                b: w,
            },
            vec![x, w],
            vec![],
            "mll_mul_backward",
        ),
        (
            ForwardOp::Binary {
                kind: BinaryKind::Div,
                a: x,
                b: w,
            },
            vec![x, w],
            vec![],
            "mll_div_backward",
        ),
        (
            ForwardOp::Binary {
                kind: BinaryKind::Max,
                a: x,
                b: w,
            },
            vec![x, w],
            vec![],
            "mll_maximum_backward",
        ),
        (
            ForwardOp::Binary {
                kind: BinaryKind::Min,
                a: x,
                b: w,
            },
            vec![x, w],
            vec![],
            "mll_minimum_backward",
        ),
        (ForwardOp::Relu { x }, vec![x], vec![], "mll_relu_backward"),
        (
            ForwardOp::CrossEntropyMean {
                logits: x,
                target: t,
            },
            vec![x],
            vec![t],
            "mll_cross_entropy_backward",
        ),
        (ForwardOp::Gelu { x }, vec![x], vec![], "mll_gelu_backward"),
        (
            ForwardOp::LayerNorm {
                x,
                weight: w,
                bias: b,
                eps_bits: 0,
            },
            vec![x, w, b],
            vec![],
            "mll_layernorm_backward",
        ),
        (
            ForwardOp::Reduce {
                kind: ReduceGradKind::Sum,
                x,
            },
            vec![x],
            vec![],
            "mll_sum_backward",
        ),
        (
            ForwardOp::Reduce {
                kind: ReduceGradKind::Mean,
                x,
            },
            vec![x],
            vec![],
            "mll_mean_backward",
        ),
        (
            ForwardOp::Reduce {
                kind: ReduceGradKind::Max,
                x,
            },
            vec![x],
            vec![],
            "mll_max_backward",
        ),
        (
            ForwardOp::Embedding { idx: t, weight: w },
            vec![w],
            vec![t],
            "mll_embedding_backward",
        ),
        (
            ForwardOp::MaskedFill { x, mask: t },
            vec![x],
            vec![t],
            "mll_masked_fill_backward",
        ),
        (
            ForwardOp::Rope {
                x,
                cos: t,
                sin: s,
                heads: 1,
            },
            vec![x],
            vec![t, s],
            "mll_rope_backward",
        ),
        (
            ForwardOp::DenseAttn {
                q: x,
                k: w,
                v: b,
                scale_bits: 0,
                is_causal: false,
            },
            vec![x, w, b],
            vec![],
            "mll_dense_attention_backward",
        ),
        (ForwardOp::Identity { x }, vec![x], vec![], "mll_copy"),
        (ForwardOp::Cast { x }, vec![x], vec![], "mll_cast"),
        (
            ForwardOp::Scale { x, alpha_bits: 0 },
            vec![x],
            vec![],
            "mll_scale",
        ),
        (
            ForwardOp::Opaque {
                kind: "topk_values",
                inputs: [Some(x), None, Some(b)],
            },
            vec![x, b],
            vec![],
            "opaque",
        ),
        (
            ForwardOp::Opaque {
                kind: "paged_attn",
                inputs: [None, None, None],
            },
            vec![],
            vec![],
            "opaque",
        ),
    ];
    for (op, want_in, want_aux, want_kernel) in cases {
        assert_eq!(op.inputs(), want_in, "inputs của {op:?}");
        assert_eq!(op.aux_inputs(), want_aux, "aux_inputs của {op:?}");
        assert_eq!(op.backward_kernel(), want_kernel, "kernel của {op:?}");
    }
}

#[test]
fn softmax_and_rmsnorm_inputs_and_kernel_match_their_backward_step() {
    let mut g = Graph::new();
    let x = g.leaf();
    let w = g.leaf();

    let sm_op = ForwardOp::SoftmaxLast { x };
    assert_eq!(sm_op.inputs(), vec![x]);
    assert!(sm_op.aux_inputs().is_empty());
    let sm = g.push(sm_op);
    let sm_back = build_backward(&g, sm).expect("backward graph");
    assert_eq!(sm_back.steps[0].kernel(), sm_op.backward_kernel());
    assert!(sm_back.steps[0].kernel().starts_with("mll_"));

    let rn_op = ForwardOp::RmsNorm {
        x,
        weight: w,
        eps_bits: 1e-5_f64.to_bits(),
    };
    assert_eq!(rn_op.inputs(), vec![x, w]);
    assert!(rn_op.aux_inputs().is_empty());
    let rn = g.push(rn_op);
    let rn_back = build_backward(&g, rn).expect("backward graph");
    assert_eq!(rn_back.steps[0].kernel(), rn_op.backward_kernel());
    assert!(rn_back.steps[0].kernel().starts_with("mll_"));
}

#[test]
fn single_input_ops_have_one_primary_contribution() {
    let mut g = Graph::new();
    let x = g.leaf();
    let cases = [
        (ForwardOp::Gelu { x }, "mll_gelu_backward"),
        (ForwardOp::Identity { x }, "mll_copy"),
        (ForwardOp::Cast { x }, "mll_cast"),
        (
            ForwardOp::Scale {
                x,
                alpha_bits: 2.0_f64.to_bits(),
            },
            "mll_scale",
        ),
        (
            ForwardOp::Reduce {
                kind: ReduceGradKind::Sum,
                x,
            },
            "mll_sum_backward",
        ),
        (
            ForwardOp::Reduce {
                kind: ReduceGradKind::Mean,
                x,
            },
            "mll_mean_backward",
        ),
        (
            ForwardOp::Reduce {
                kind: ReduceGradKind::Max,
                x,
            },
            "mll_max_backward",
        ),
    ];
    for (op, kernel) in cases {
        let out = g.push(op);
        let backward = build_backward(&g, out).expect("backward graph");
        verify_backward_order(&g, &backward).expect("order");
        assert_eq!(backward.steps.len(), 1, "{op:?}");
        let step = &backward.steps[0];
        assert_eq!(step.kernel(), kernel, "{op:?}");
        assert_eq!(
            step.contributions[0].map(|c| (c.target, c.role)),
            Some((x, GradRole::Primary)),
            "{op:?}"
        );
        assert!(
            step.contributions[1].is_none() && step.contributions[2].is_none(),
            "{op:?}"
        );
        assert_eq!(backward.leaves_in_order, vec![x], "{op:?}");
    }
}

#[test]
fn layernorm_has_primary_secondary_tertiary_contributions() {
    let mut g = Graph::new();
    let x = g.leaf();
    let w = g.leaf();
    let b = g.leaf();
    let out = g.push(ForwardOp::LayerNorm {
        x,
        weight: w,
        bias: b,
        eps_bits: 1e-5_f64.to_bits(),
    });
    let backward = build_backward(&g, out).expect("backward graph");
    verify_backward_order(&g, &backward).expect("order");
    assert_eq!(backward.steps.len(), 1);
    let step = &backward.steps[0];
    assert_eq!(step.kernel(), "mll_layernorm_backward");
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((x, GradRole::Primary))
    );
    assert_eq!(
        step.contributions[1].map(|c| (c.target, c.role)),
        Some((w, GradRole::Secondary))
    );
    assert_eq!(
        step.contributions[2].map(|c| (c.target, c.role)),
        Some((b, GradRole::Tertiary))
    );
    assert_eq!(backward.contributions.len(), 3);
    assert_eq!(backward.leaves_in_order, vec![x, w, b]);
}

#[test]
fn dense_attn_has_primary_secondary_tertiary_contributions() {
    let mut g = Graph::new();
    let q = g.leaf();
    let k = g.leaf();
    let v = g.leaf();
    let out = g.push(ForwardOp::DenseAttn {
        q,
        k,
        v,
        scale_bits: 0.5_f64.to_bits(),
        is_causal: true,
    });
    let backward = build_backward(&g, out).expect("backward graph");
    verify_backward_order(&g, &backward).expect("order");
    assert_eq!(backward.steps.len(), 1);
    let step = &backward.steps[0];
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
fn dense_attn_with_q_k_v_same_tensor_accumulates_three_roles() {
    let mut g = Graph::new();
    let x = g.leaf();
    let out = g.push(ForwardOp::DenseAttn {
        q: x,
        k: x,
        v: x,
        scale_bits: 0.5_f64.to_bits(),
        is_causal: false,
    });
    let backward = build_backward(&g, out).expect("backward graph");
    verify_backward_order(&g, &backward).expect("order");
    let step = &backward.steps[0];
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((x, GradRole::Primary))
    );
    assert_eq!(
        step.contributions[1].map(|c| (c.target, c.role)),
        Some((x, GradRole::Secondary))
    );
    assert_eq!(
        step.contributions[2].map(|c| (c.target, c.role)),
        Some((x, GradRole::Tertiary))
    );
    let by_target = contributions_by_target(&backward);
    assert_eq!(by_target.len(), 1);
    assert_eq!(by_target[0].0, x);
    assert_eq!(by_target[0].1.len(), 3);
    assert_eq!(backward.leaves_in_order, vec![x]);
}

#[test]
fn embedding_contributes_weight_only_and_idx_is_no_leaf() {
    let mut g = Graph::new();
    let idx = g.leaf();
    let w = g.leaf();
    let out = g.push(ForwardOp::Embedding { idx, weight: w });
    let backward = build_backward(&g, out).expect("backward graph");
    verify_backward_order(&g, &backward).expect("order");
    let step = &backward.steps[0];
    assert_eq!(step.kernel(), "mll_embedding_backward");
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((w, GradRole::Primary))
    );
    assert!(step.contributions[1].is_none() && step.contributions[2].is_none());
    assert_eq!(backward.contributions.len(), 1);
    assert_eq!(backward.leaves_in_order, vec![w]);
}

#[test]
fn masked_fill_contributes_x_only_and_mask_is_no_leaf() {
    let mut g = Graph::new();
    let x = g.leaf();
    let mask = g.leaf();
    let out = g.push(ForwardOp::MaskedFill { x, mask });
    let backward = build_backward(&g, out).expect("backward graph");
    verify_backward_order(&g, &backward).expect("order");
    let step = &backward.steps[0];
    assert_eq!(step.kernel(), "mll_masked_fill_backward");
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((x, GradRole::Primary))
    );
    assert!(step.contributions[1].is_none() && step.contributions[2].is_none());
    assert_eq!(backward.contributions.len(), 1);
    assert_eq!(backward.leaves_in_order, vec![x]);
}

#[test]
fn rope_contributes_x_only_and_cos_sin_are_no_leaves() {
    let mut g = Graph::new();
    let x = g.leaf();
    let cos = g.leaf();
    let sin = g.leaf();
    let out = g.push(ForwardOp::Rope {
        x,
        cos,
        sin,
        heads: 1,
    });
    let backward = build_backward(&g, out).expect("backward graph");
    verify_backward_order(&g, &backward).expect("order");
    let step = &backward.steps[0];
    assert_eq!(step.kernel(), "mll_rope_backward");
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((x, GradRole::Primary))
    );
    assert!(step.contributions[1].is_none() && step.contributions[2].is_none());
    assert_eq!(backward.contributions.len(), 1);
    assert_eq!(backward.leaves_in_order, vec![x]);
}

#[test]
fn cross_entropy_contributes_logits_only_and_target_is_no_leaf() {
    let mut g = Graph::new();
    let logits = g.leaf();
    let target = g.leaf();
    let out = g.push(ForwardOp::CrossEntropyMean { logits, target });
    let backward = build_backward(&g, out).expect("backward graph");
    verify_backward_order(&g, &backward).expect("order");
    let step = &backward.steps[0];
    assert_eq!(step.kernel(), "mll_cross_entropy_backward");
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((logits, GradRole::Primary))
    );
    assert!(step.contributions[1].is_none() && step.contributions[2].is_none());
    assert_eq!(backward.contributions.len(), 1);
    assert_eq!(backward.leaves_in_order, vec![logits]);
}

#[test]
fn aux_operand_produced_by_other_op_does_not_join_backward() {
    let mut g = Graph::new();
    let z = g.leaf();
    let idx = g.push(ForwardOp::Silu { x: z });
    let w = g.leaf();
    let out = g.push(ForwardOp::Embedding { idx, weight: w });
    let backward = build_backward(&g, out).expect("backward graph");
    verify_backward_order(&g, &backward).expect("order");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].out, out);
    assert_eq!(backward.leaves_in_order, vec![w]);
    assert!(backward.contributions.iter().all(|c| c.target == w));
}

#[test]
fn aux_operand_from_opaque_op_does_not_join_backward() {
    let mut g = Graph::new();
    let x = g.leaf();
    let mask = g.push(ForwardOp::Opaque {
        kind: "paged_attn",
        inputs: [Some(x), None, None],
    });
    let w = g.leaf();
    let out = g.push(ForwardOp::MaskedFill { x: w, mask });
    let backward = build_backward(&g, out)
        .expect("toán hạng phụ do Opaque sinh ra không được kéo op đó vào backward");
    verify_backward_order(&g, &backward).expect("order");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].out, out);
    assert_eq!(backward.leaves_in_order, vec![w]);
}

#[test]
fn opaque_off_loss_path_is_ignored() {
    let mut g = Graph::new();
    let x = g.leaf();
    let _side = g.push(ForwardOp::Opaque {
        kind: "topk_values",
        inputs: [Some(x), None, None],
    });
    let y = g.push(ForwardOp::Silu { x });
    let backward = build_backward(&g, y).expect("Opaque ngoài đường tới loss phải Ok");
    verify_backward_order(&g, &backward).expect("order");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].out, y);
    assert_eq!(backward.leaves_in_order, vec![x]);
}

#[test]
fn opaque_on_loss_path_reports_its_forward_index() {
    // Không có lá: vị trí op và id đầu ra trùng nhau, nên chỉ số 1 là đúng
    // theo mọi cách đánh số. Op 0 ngoài đường tới loss, op 1 là Opaque trên đường.
    let mut g = Graph::new();
    let _side = g.push(ForwardOp::Opaque {
        kind: "paged_attn",
        inputs: [None, None, None],
    });
    let on = g.push(ForwardOp::Opaque {
        kind: "topk_values",
        inputs: [None, None, None],
    });
    let loss = g.push(ForwardOp::Gelu { x: on });
    let err = build_backward(&g, loss).expect_err("Opaque trên đường tới loss phải lỗi");
    assert!(
        matches!(
            &err,
            AutodiffError::UnsupportedForwardForBackward { forward_index: 1 }
        ),
        "phải là UnsupportedForwardForBackward chỉ số 1, được: {err:?}"
    );
}

#[test]
fn missing_aux_operand_is_unknown_tensor() {
    let mut g = Graph::new();
    let w = g.leaf();
    let out = g.push(ForwardOp::Embedding { idx: 99, weight: w });
    let err = build_backward(&g, out).expect_err("toán hạng phụ thiếu phải lỗi");
    assert!(
        matches!(&err, AutodiffError::UnknownTensor(99)),
        "phải là UnknownTensor(99), được: {err:?}"
    );
}

#[test]
fn aux_operand_after_op_fails_like_a_regular_input() {
    // id 2 là lá tạo sau op 1. Toán hạng phụ và đầu vào thường phải báo cùng lỗi.
    let aux_err = {
        let mut g = Graph::new();
        let w = g.leaf();
        let out = g.push(ForwardOp::Embedding { idx: 2, weight: w });
        let _later = g.leaf();
        build_backward(&g, out).err()
    };
    let regular_err = {
        let mut g = Graph::new();
        let _idx = g.leaf();
        let out = g.push(ForwardOp::Embedding { idx: 0, weight: 2 });
        let _later = g.leaf();
        build_backward(&g, out).err()
    };
    assert!(aux_err.is_some(), "toán hạng phụ đứng sau op phải lỗi");
    assert!(regular_err.is_some(), "đầu vào thường đứng sau op phải lỗi");
    assert_eq!(format!("{aux_err:?}"), format!("{regular_err:?}"));
}

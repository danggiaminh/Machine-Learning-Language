//! Test đơn vị cho autodiff: sinh đồ thị backward và cộng dồn.

use mll_core::autodiff::{
    AutodiffError, BinaryKind, ForwardOp, GradRole, Graph, build_backward, check_backward_write,
    contributions_by_target, verify_backward_order,
};
use mll_core::regions::CellKind;

#[test]
fn backward_steps_are_reverse_order() {
    let mut g = Graph::new();
    let x = g.leaf();
    let w = g.leaf();
    let h = g.push(ForwardOp::Matmul2D { a: x, b: w });
    let y = g.push(ForwardOp::SoftmaxLast { x: h });
    let loss = g.push(ForwardOp::Silu { x: y });

    let backward = build_backward(&g, loss).expect("backward graph");
    verify_backward_order(&g, &backward).expect("order");
    assert_eq!(backward.steps.len(), 3);
    assert_eq!(backward.steps[0].out, loss);
    assert_eq!(backward.steps[1].out, y);
    assert_eq!(backward.steps[2].out, h);
    assert_eq!(backward.steps[0].kernel(), "mll_silu_backward");
    assert_eq!(backward.steps[2].kernel(), "mll_matmul_backward");
}

#[test]
fn fanout_leaf_accumulates_in_backward_order() {
    // x dùng hai lần: loss = silu(matmul(x,w) + ... ) qua hai đường về x.
    // Đồ thị tuyến tính SSA: h1 = silu(x), h2 = softmax(x), loss = matmul(h1,h2)
    // đóng góp về x phải gồm cả hai đường, theo thứ tự bước backward.
    let mut g = Graph::new();
    let x = g.leaf();
    let h1 = g.push(ForwardOp::Silu { x });
    let h2 = g.push(ForwardOp::SoftmaxLast { x });
    let loss = g.push(ForwardOp::Matmul2D { a: h1, b: h2 });

    let backward = build_backward(&g, loss).expect("backward graph");
    let by_target = contributions_by_target(&backward);
    let x_contribs = by_target
        .iter()
        .find(|(t, _)| *t == x)
        .map(|(_, v)| v.clone())
        .expect("x contributions");
    assert_eq!(x_contribs.len(), 2);
    // Bước 0 của backward là matmul (đóng góp h1/h2); bước 1 là softmax(h2)
    // đóng góp vào x trước, bước 2 là silu(h1) đóng góp vào x sau. Thứ tự
    // cộng dồn vào x là [step1, step2] tăng dần theo thứ tự bước.
    assert_eq!(x_contribs[0].step_index, 1);
    assert_eq!(x_contribs[1].step_index, 2);
    assert_eq!(backward.leaves_in_order, vec![x]);
}

#[test]
fn unrelated_op_is_skipped() {
    let mut g = Graph::new();
    let x = g.leaf();
    let unrelated = g.push(ForwardOp::Silu { x });
    let _ = unrelated;
    let y = g.push(ForwardOp::SoftmaxLast { x });
    let backward = build_backward(&g, y).expect("backward graph");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].out, y);
    assert!(backward.contributions.iter().all(|c| c.target == x));
}

#[test]
fn matmul_roles_primary_and_secondary() {
    let mut g = Graph::new();
    let a = g.leaf();
    let b = g.leaf();
    let out = g.push(ForwardOp::Matmul2D { a, b });
    let backward = build_backward(&g, out).expect("backward graph");
    assert_eq!(backward.steps.len(), 1);
    let step = &backward.steps[0];
    assert_eq!(
        step.contributions[0].map(|c| (c.target, c.role)),
        Some((a, GradRole::Primary))
    );
    assert_eq!(
        step.contributions[1].map(|c| (c.target, c.role)),
        Some((b, GradRole::Secondary))
    );
    assert!(step.contributions[2].is_none());
    assert_eq!(backward.leaves_in_order, vec![a, b]);
}

#[test]
fn cross_entropy_has_single_contribution() {
    let mut g = Graph::new();
    let logits = g.leaf();
    let target = g.leaf();
    let loss = g.push(ForwardOp::CrossEntropyMean { logits, target });
    let backward = build_backward(&g, loss).expect("backward graph");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].kernel(), "mll_cross_entropy_backward");
    assert_eq!(backward.contributions.len(), 1);
    assert_eq!(backward.contributions[0].target, logits);
    assert_eq!(backward.leaves_in_order, vec![logits]);
}

#[test]
fn unknown_loss_is_error() {
    let g = Graph::new();
    match build_backward(&g, 0) {
        Err(AutodiffError::UnknownLoss) => {}
        other => panic!("expected UnknownLoss, got {:?}", other.map(|_| "Ok")),
    }
}

#[test]
fn backward_write_rejects_weight_cells() {
    assert!(check_backward_write(CellKind::Grads).is_ok());
    assert!(check_backward_write(CellKind::Step).is_ok());
    assert!(check_backward_write(CellKind::Scratch).is_ok());
    assert!(matches!(
        check_backward_write(CellKind::Weights),
        Err(AutodiffError::InternalInvariant { .. })
    ));
    assert!(matches!(
        check_backward_write(CellKind::OptimizerState),
        Err(AutodiffError::InternalInvariant { .. })
    ));
    assert_eq!(
        check_backward_write(CellKind::Weights)
            .unwrap_err()
            .diagnostic()
            .code(),
        mll_core::codes::consts::ICE_0501
    );
}

#[test]
fn binary_mul_same_leaf_twice_gives_two_contributions() {
    // loss = x * x (cùng lá hai lần). Theo binary_bwd.h (mul):
    // ga += gy * b và gb += gy * a; với a == b == x mỗi phần tử nhận
    // hai đóng góp gy*x_j cộng dồn vào x (Primary trước, Secondary sau,
    // theo thứ tự vai trò của kernel). Autodiff chỉ sinh cấu trúc đóng
    // góp; phép nhân/cộng số học nằm trong kernel backward.
    let mut g = Graph::new();
    let x = g.leaf();
    let loss = g.push(ForwardOp::Binary {
        kind: BinaryKind::Mul,
        a: x,
        b: x,
    });
    let backward = build_backward(&g, loss).expect("backward graph");
    verify_backward_order(&g, &backward).expect("order");
    assert_eq!(backward.steps.len(), 1);
    assert_eq!(backward.steps[0].kernel(), "mll_mul_backward");
    assert_eq!(backward.steps[0].out, loss);
    assert_eq!(
        backward.steps[0].contributions[0].map(|c| (c.target, c.role)),
        Some((x, GradRole::Primary))
    );
    assert_eq!(
        backward.steps[0].contributions[1].map(|c| (c.target, c.role)),
        Some((x, GradRole::Secondary))
    );
    let by_target = contributions_by_target(&backward);
    assert_eq!(by_target.len(), 1);
    assert_eq!(by_target[0].0, x);
    assert_eq!(by_target[0].1.len(), 2);
    assert_eq!(backward.leaves_in_order, vec![x]);
}

#[test]
fn binary_kind_kernels_and_div_roles() {
    // Mỗi kind ánh xạ đúng kernel riêng trong binary_bwd.h; Div:
    // ga += gy / b (Primary -> a), gb += gy * (-a / (b*b)) (Secondary
    // -> b, dấu âm nằm trong công thức kernel, autodiff chỉ ghi cấu
    // trúc Primary/Secondary như Matmul2D).
    let kernels = [
        (BinaryKind::Add, "mll_add_backward"),
        (BinaryKind::Sub, "mll_sub_backward"),
        (BinaryKind::Mul, "mll_mul_backward"),
        (BinaryKind::Div, "mll_div_backward"),
    ];
    for (kind, kernel) in kernels {
        let mut g = Graph::new();
        let a = g.leaf();
        let b = g.leaf();
        let out = g.push(ForwardOp::Binary { kind, a, b });
        let backward = build_backward(&g, out).expect("backward graph");
        assert_eq!(backward.steps.len(), 1, "kind {kind:?}");
        assert_eq!(backward.steps[0].kernel(), kernel, "kind {kind:?}");
        assert_eq!(
            backward.steps[0].contributions[0].map(|c| (c.target, c.role)),
            Some((a, GradRole::Primary)),
            "kind {kind:?}"
        );
        assert_eq!(
            backward.steps[0].contributions[1].map(|c| (c.target, c.role)),
            Some((b, GradRole::Secondary)),
            "kind {kind:?}"
        );
        assert_eq!(backward.leaves_in_order, vec![a, b], "kind {kind:?}");
        assert!(
            backward.steps[0].contributions[2].is_none(),
            "kind {kind:?}"
        );
    }
}

#[test]
fn unknown_tensor_and_forward_reference_are_errors() {
    // Id ngoài đồ thị: build_backward trả UnknownTensor kể cả release.
    let mut g = Graph::new();
    let x = g.leaf();
    let _ = x;
    let bad = g.push(ForwardOp::Silu { x: 99 });
    match build_backward(&g, bad) {
        Err(AutodiffError::UnknownTensor(99)) => {}
        other => panic!("expected UnknownTensor(99), got {other:?}"),
    }
}

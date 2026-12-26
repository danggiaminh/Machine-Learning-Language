//! Bản copy đầu vào của planner khi autocast bf16.
//!
//! Một bản copy cho mỗi phiên bản nguồn: sau khi một matmul ghi lại tensor `x`, lần đọc `x`
//! tiếp theo cần bản copy mới. Nguồn không đổi (`w`) thì mọi lần đọc dùng chung một bản copy.
//!
//! Mẫu API: `tests/plan_mixed_precision.rs`. Mọi toán hạng là ma trận 2×2 hàng-chính f32
//! (stride (2, 1)), mọi tensor 16 byte. Chỉ dùng API công khai của `mll_core::plan`.

use mll_core::dtype::DType;
use mll_core::plan::{
    CopyTiming, KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanConfig, SessionPlanInput,
    StepPlan, TensorSpec, plan_step, verify_step,
};

fn input(retain: bool) -> SessionPlanInput {
    let mut config = PlanConfig::train(4 << 30);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    config.autocast = Some(DType::BF16);
    config.retain_matmul_copies = retain;
    SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    }
}

/// Toán hạng 2×2 hàng-chính f32 trên tensor `tensor`.
fn operand(tensor: &str) -> MatmulOperandSpec {
    MatmulOperandSpec {
        tensor: tensor.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    }
}

/// Lời gọi `id`: `out = a @ b` tại op thứ `op_index`.
fn call(id: &str, op_index: u32, a: &str, b: &str, out: &str) -> MatmulCallSpec {
    MatmulCallSpec {
        id: id.to_string(),
        op_index,
        a: operand(a),
        b: operand(b),
        out: operand(out),
    }
}

/// Tensor 16 byte sống từ op `def` tới op `last`.
fn tensor(name: &str, def: u32, last: u32) -> TensorSpec {
    TensorSpec::new(name, 16, def, last)
}

/// Các copy đầu vào (lọc `BeforeMatmul`) của plan, dạng (call_id, source, dest), đã sắp xếp.
fn before_copies(plan: &StepPlan) -> Vec<(String, String, String)> {
    let mut out: Vec<(String, String, String)> = plan
        .copies
        .iter()
        .filter(|c| matches!(c.timing, CopyTiming::BeforeMatmul))
        .map(|c| (c.call_id.clone(), c.source.clone(), c.dest.clone()))
        .collect();
    out.sort();
    out
}

/// Đáp án dạng (call_id, source, dest), đã sắp xếp cùng thứ tự với `before_copies`.
fn expected_copies(items: &[(&str, &str, &str)]) -> Vec<(String, String, String)> {
    let mut out: Vec<(String, String, String)> = items
        .iter()
        .map(|&(c, s, d)| (c.to_string(), s.to_string(), d.to_string()))
        .collect();
    out.sort();
    out
}

/// Toán hạng hiệu dụng `[a, b, out]` của lời gọi `call_id`.
fn effective(plan: &StepPlan, call_id: &str) -> [String; 3] {
    let m = plan
        .matmuls
        .iter()
        .find(|m| m.call_id == call_id)
        .unwrap_or_else(|| panic!("thiếu matmul {call_id}"));
    [m.a.clone(), m.b.clone(), m.out.clone()]
}

/// `verify_step` phải rỗng; khi hỏng in từng `headline()`.
fn assert_verified(plan: &StepPlan) {
    let heads: Vec<String> = verify_step(plan).iter().map(|e| e.headline()).collect();
    assert!(heads.is_empty(), "verify_step báo lỗi: {heads:?}");
}

/// Chuỗi in-place: mm0 ghi `x`, mm1 đọc rồi ghi lại `x`, mm2 đọc `x` và `w`, ghi `y`.
fn inplace_chain() -> (Vec<TensorSpec>, Vec<MatmulCallSpec>) {
    let tensors = vec![
        tensor("a", 0, 1),
        tensor("w", 0, 3),
        tensor("x", 1, 3),
        tensor("y", 3, 3),
    ];
    let calls = vec![
        call("mm0", 1, "a", "w", "x"),
        call("mm1", 2, "x", "w", "x"),
        call("mm2", 3, "x", "w", "y"),
    ];
    (tensors, calls)
}

fn check_inplace_chain(plan: &StepPlan) {
    assert_eq!(
        before_copies(plan),
        expected_copies(&[
            ("mm0", "a", "mm0:copy:a"),
            ("mm0", "w", "mm0:copy:b"),
            ("mm1", "x", "mm1:copy:a"),
            ("mm2", "x", "mm2:copy:a"),
        ]),
        "đúng một bản copy cho mỗi phiên bản nguồn"
    );
    assert_eq!(effective(plan, "mm0"), ["mm0:copy:a", "mm0:copy:b", "x"]);
    assert_eq!(effective(plan, "mm1"), ["mm1:copy:a", "mm0:copy:b", "x"]);
    assert_eq!(effective(plan, "mm2"), ["mm2:copy:a", "mm0:copy:b", "y"]);
    assert_verified(plan);
}

#[test]
fn inplace_chain_gets_one_copy_per_source_version() {
    let (tensors, calls) = inplace_chain();
    let plan =
        plan_step(&input(false), &tensors, &calls).expect("chuỗi in-place phải lập kế hoạch Ok");
    check_inplace_chain(&plan);
}

#[test]
fn inplace_chain_with_retained_copies() {
    let (tensors, calls) = inplace_chain();
    let plan = plan_step(&input(true), &tensors, &calls)
        .expect("chuỗi in-place (retain) phải lập kế hoạch Ok");
    check_inplace_chain(&plan);
}

#[test]
fn ssa_reads_still_share_one_copy() {
    let tensors = vec![
        tensor("a", 0, 1),
        tensor("b", 0, 2),
        tensor("w", 0, 2),
        tensor("c", 1, 1),
        tensor("d", 2, 2),
    ];
    let mm0 = call("mm0", 1, "a", "w", "c");
    let mm1 = call("mm1", 2, "b", "w", "d");
    let plan = plan_step(&input(false), &tensors, &[mm0, mm1]).expect("SSA phải lập kế hoạch Ok");
    assert_eq!(
        before_copies(&plan),
        expected_copies(&[
            ("mm0", "a", "mm0:copy:a"),
            ("mm0", "w", "mm0:copy:b"),
            ("mm1", "b", "mm1:copy:a"),
        ]),
        "ba bản copy: w dùng chung giữa mm0 và mm1"
    );
    assert_eq!(effective(&plan, "mm0")[1], "mm0:copy:b");
    assert_eq!(effective(&plan, "mm1")[1], "mm0:copy:b");
    assert_verified(&plan);
}

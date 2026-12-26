//! Trường `PlanConfig::autocast_ops`: phạm vi op của autocast.
//! `None` nghĩa là autocast áp cho mọi matmul; `Some(r)` chỉ áp cho matmul có `op_index`
//! thuộc `r`; trường không có hiệu lực khi `autocast` là `None`.
//! Các hàm phụ `input`, `operand`, `raw_size_of` chép từ `plan_mixed_precision.rs`.
//! Chỉ dùng API công khai của `mll_core::plan`; không chạy kernel.

use mll_core::dtype::DType;
use mll_core::plan::{
    EffectiveMatmul, KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanConfig, SessionPlanInput,
    StepPlan, TensorSpec, plan_step, verify_step,
};

fn input(autocast: Option<DType>, autocast_ops: Option<std::ops::Range<u32>>) -> SessionPlanInput {
    let mut config = PlanConfig::train(4 << 30);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    config.autocast = autocast;
    config.autocast_ops = autocast_ops;
    SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    }
}

fn operand(name: &str, rows: u64, cols: u64, s0: i64, s1: i64, elem: u64) -> MatmulOperandSpec {
    MatmulOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: s0,
        stride1: s1,
        element_size_bytes: elem,
    }
}

/// Lời gọi matmul [2,3]·[3,4] -> [2,4] ở `op_index`, toán hạng f32; a hàng-chính, b cột-chính (1,3).
fn matmul_call(id: &str, op_index: u32, a: &str, b: &str, out: &str) -> MatmulCallSpec {
    MatmulCallSpec {
        id: id.to_string(),
        op_index,
        a: operand(a, 2, 3, 3, 1, 4),
        b: operand(b, 3, 4, 1, 3, 4),
        out: operand(out, 2, 4, 4, 1, 4),
    }
}

/// Tensor cho hai matmul cùng đọc `a` (24 byte) và `b` (48 byte); `out0` sống tại op 0,
/// `out1` sống tại op 1.
fn two_call_tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out0", 32, 0, 0),
        TensorSpec::new("out1", 32, 1, 1),
    ]
}

/// Hai lời gọi: `mm0` ở op 0 và `mm1` ở op 1, cùng đọc `a` và `b`.
fn two_calls() -> Vec<MatmulCallSpec> {
    vec![
        matmul_call("mm0", 0, "a", "b", "out0"),
        matmul_call("mm1", 1, "a", "b", "out1"),
    ]
}

fn raw_size_of(plan: &StepPlan, name: &str) -> u64 {
    plan.tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name}"))
        .raw_size_bytes
}

/// Toán hạng hiệu dụng của lời gọi `call_id`.
fn eff_matmul<'a>(plan: &'a StepPlan, call_id: &str) -> &'a EffectiveMatmul {
    plan.matmuls
        .iter()
        .find(|m| m.call_id == call_id)
        .unwrap_or_else(|| panic!("thiếu lời gọi matmul {call_id}"))
}

#[test]
fn autocast_ops_defaults_to_none() {
    assert_eq!(PlanConfig::train(1 << 20).autocast_ops, None);
    assert_eq!(PlanConfig::infer(1 << 20, 1 << 19, 2).autocast_ops, None);
}

#[test]
fn none_casts_every_matmul() {
    // `None` là mọi matmul: mm0 (op 0) và mm1 (op 1) đọc cùng view của a, b nên dùng CHUNG
    // một bản cast đặt ở mm0 (lời gọi đầu tiên); mm1 không có bản copy riêng.
    let tensors = two_call_tensors();
    let calls = two_calls();
    let plan = plan_step(&input(Some(DType::BF16), None), &tensors, &calls)
        .expect("bf16 autocast với phạm vi None phải lập kế hoạch Ok");
    let eff0 = eff_matmul(&plan, "mm0");
    let eff1 = eff_matmul(&plan, "mm1");
    assert_eq!(eff0.a, "mm0:copy:a", "mm0 phải đọc bản cast của a");
    assert_eq!(eff0.b, "mm0:copy:b", "mm0 phải đọc bản cast của b");
    assert_eq!(
        eff1.a, "mm0:copy:a",
        "mm1 phải dùng chung bản cast của a ở mm0"
    );
    assert_eq!(
        eff1.b, "mm0:copy:b",
        "mm1 phải dùng chung bản cast của b ở mm0"
    );
    assert_eq!(
        raw_size_of(&plan, "mm0:copy:a"),
        2 * 3 * 2,
        "bản cast của a nửa cỡ nguồn"
    );
    assert_eq!(
        raw_size_of(&plan, "mm0:copy:b"),
        3 * 4 * 2,
        "bản cast của b nửa cỡ nguồn"
    );
    assert_eq!(
        plan.copies.len(),
        2,
        "chỉ có hai bản copy chung: {:?}",
        plan.copies
    );
    assert!(
        plan.copies.iter().all(|c| c.call_id == "mm0"),
        "mọi bản copy đều thuộc lời gọi mm0: {:?}",
        plan.copies
    );
    assert!(
        verify_step(&plan).is_empty(),
        "plan kèm cast phải qua verifier: {:?}",
        verify_step(&plan)
    );
}

#[test]
fn range_limits_cast_to_matmuls_inside_it() {
    // `Some(0..1)`: op 0 có hai bản cast nửa cỡ; op 1 không có copy và đọc a, b gốc.
    let tensors = two_call_tensors();
    let calls = two_calls();
    let plan = plan_step(&input(Some(DType::BF16), Some(0..1)), &tensors, &calls)
        .expect("bf16 autocast với phạm vi 0..1 phải lập kế hoạch Ok");
    let eff0 = eff_matmul(&plan, "mm0");
    assert_eq!(eff0.a, "mm0:copy:a");
    assert_eq!(eff0.b, "mm0:copy:b");
    assert_eq!(raw_size_of(&plan, "mm0:copy:a"), 2 * 3 * 2);
    assert_eq!(raw_size_of(&plan, "mm0:copy:b"), 3 * 4 * 2);
    assert_eq!(
        plan.copies.iter().filter(|c| c.call_id == "mm0").count(),
        2,
        "op 0 trong phạm vi phải có đúng hai bản cast: {:?}",
        plan.copies
    );
    let eff1 = eff_matmul(&plan, "mm1");
    assert_eq!(eff1.a, "a", "op 1 ngoài phạm vi phải đọc a gốc");
    assert_eq!(eff1.b, "b", "op 1 ngoài phạm vi phải đọc b gốc");
    assert!(
        plan.copies.iter().all(|c| c.call_id != "mm1"),
        "op 1 ngoài phạm vi không được có CopyInsertion: {:?}",
        plan.copies
    );
    assert_eq!(plan.copies.len(), 2, "{:?}", plan.copies);
    assert_eq!(plan.autocast_dtype, Some(DType::BF16));
}

#[test]
fn shared_source_inside_and_outside_range_is_not_shared() {
    // Cùng a, b: mm0 trong phạm vi dùng bản cast; mm1 ngoài phạm vi đọc a, b gốc, không đọc
    // bản cast của mm0.
    let tensors = two_call_tensors();
    let calls = two_calls();
    let plan = plan_step(&input(Some(DType::BF16), Some(0..1)), &tensors, &calls)
        .expect("bf16 autocast với phạm vi 0..1 phải lập kế hoạch Ok");
    let eff0 = eff_matmul(&plan, "mm0");
    let eff1 = eff_matmul(&plan, "mm1");
    assert_eq!(eff0.a, "mm0:copy:a");
    assert_eq!(
        eff1.a, "a",
        "mm1 phải đọc a gốc, không đọc bản cast của mm0"
    );
    assert_eq!(
        eff1.b, "b",
        "mm1 phải đọc b gốc, không đọc bản cast của mm0"
    );
    assert_ne!(
        eff1.a, eff0.a,
        "hai lời gọi không được chung bản copy của a"
    );
    assert!(
        plan.copies.iter().all(|c| c.call_id != "mm1"),
        "mm1 ngoài phạm vi không được có CopyInsertion: {:?}",
        plan.copies
    );
}

#[test]
fn broadcast_view_outside_range_gets_full_size_copy() {
    // a là view broadcast (stride0 = 0 ở chiều > 1) nên cần copy layout ở cả hai lời gọi.
    // op 0 trong phạm vi: một bản vừa đổi layout vừa cast, nửa cỡ nguồn. op 1 ngoài phạm vi:
    // bản chỉ đổi layout, nguyên cỡ nguồn. Hai bản khác tên.
    let tensors = two_call_tensors();
    let mut calls = two_calls();
    for call in &mut calls {
        call.a.stride0 = 0;
    }
    let plan = plan_step(&input(Some(DType::BF16), Some(0..1)), &tensors, &calls)
        .expect("layout broadcast với autocast trong phạm vi phải lập kế hoạch Ok");
    assert_eq!(raw_size_of(&plan, "a"), 24, "nguồn a phải 24 byte");
    let eff0 = eff_matmul(&plan, "mm0");
    let eff1 = eff_matmul(&plan, "mm1");
    assert_eq!(eff0.a, "mm0:copy:a");
    assert_eq!(eff1.a, "mm1:copy:a");
    assert_ne!(eff0.a, eff1.a, "hai bản copy của a phải khác tên");
    assert_eq!(
        raw_size_of(&plan, &eff0.a),
        raw_size_of(&plan, "a") / 2,
        "bản của op 0 (trong phạm vi) phải nửa cỡ nguồn"
    );
    assert_eq!(
        raw_size_of(&plan, &eff1.a),
        raw_size_of(&plan, "a"),
        "bản của op 1 (ngoài phạm vi) phải nguyên cỡ nguồn"
    );
    assert!(
        verify_step(&plan).is_empty(),
        "plan kèm copy layout phải qua verifier: {:?}",
        verify_step(&plan)
    );
}

#[test]
fn range_without_autocast_changes_nothing() {
    // `autocast: None` với phạm vi `Some(0..1)`: plan trùng plan có `autocast_ops: None`.
    let tensors = two_call_tensors();
    let calls = two_calls();
    let plan_none = plan_step(&input(None, None), &tensors, &calls)
        .expect("plan không autocast với phạm vi None phải Ok");
    let plan_range = plan_step(&input(None, Some(0..1)), &tensors, &calls)
        .expect("plan không autocast với phạm vi 0..1 phải Ok");
    assert!(plan_range.copies.is_empty(), "{:?}", plan_range.copies);
    assert_eq!(plan_range.copies, plan_none.copies, "copies phải trùng");
    assert_eq!(plan_range.tensors, plan_none.tensors, "tensors phải trùng");
    assert_eq!(plan_range.matmuls, plan_none.matmuls, "matmuls phải trùng");
}

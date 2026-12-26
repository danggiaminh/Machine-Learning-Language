//! Mixed precision/autocast: cấu hình `PlanConfig`
//! và chính sách planner chèn cast quanh matmul.
//!
//! Bảng phép cast của planner (đối chiếu cast kernel hiện hành ở
//! `mll-backend-cpu/csrc/g1/cast.h` và đường fast scalar fallback ở
//! `mll-backend-cpu/csrc/fast/avx2/cast.c`): đích thuộc {bf16, f16} từ
//! nguồn rộng hơn (elem 4 = f32, elem 8 = f64 trong miền matmul kernel
//! nhận) làm tròn RNE một lần từ giá trị chính xác — kể cả f64->f16,
//! không đi qua trung gian f32 hai lần. Nguồn nửa (elem 2, gồm cả nửa
//! còn lại bf16<->f16) không cast lại; nguồn nguyên/bool (elem 1) không
//! bị ép cast. Planner không mang `DType` (chỉ `element_size_bytes`) nên
//! bảng này khóa theo kích thước phần tử.
//!
//! Kế hoạch không mang dtype đích trong `CopyInsertion`: đích nửa được
//! biểu diễn bằng tensor tổng hợp có `raw_size_bytes` theo elem đích
//! (2 byte), như cách `tests/planner.rs` assert kích thước bản copy.
//! Runner thuộc bước sau cấp descriptor đích theo cấu hình autocast.

use mll_core::dtype::DType;
use mll_core::plan::{
    BudgetErrorKind, CopyDestLayout, CopyOperand, CopyTiming, EffectiveMatmul, KernelPath,
    MatmulCallSpec, MatmulOperandSpec, PlanConfig, SessionPlanInput, TensorSpec, plan_step,
    validate_plan_config, verify_step,
};

fn input(autocast: Option<DType>) -> SessionPlanInput {
    let mut config = PlanConfig::train(4 << 30);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    config.autocast = autocast;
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

/// a [2,3] hàng-chính, b [3,4] cột-chính (s=(1,3)), out [2,4] hàng-chính:
/// mọi layout đều được kernel nhận, nên không copy layout — chỉ autocast
/// mới có thể chèn copy. Kích thước tử thuộc tham số `elem`.
fn f32_matmul(elem_a: u64, elem_b: u64, elem_out: u64) -> (Vec<TensorSpec>, MatmulCallSpec) {
    let tensors = vec![
        TensorSpec::new("a", 2 * 3 * elem_a, 0, 1),
        TensorSpec::new("b", 3 * 4 * elem_b, 0, 1),
        TensorSpec::new("out", 2 * 4 * elem_out, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 3, 1, elem_a),
        b: operand("b", 3, 4, 1, 3, elem_b),
        out: operand("out", 2, 4, 4, 1, elem_out),
    };
    (tensors, call)
}

fn raw_size_of(plan: &mll_core::plan::StepPlan, name: &str) -> u64 {
    plan.tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name}"))
        .raw_size_bytes
}

#[test]
fn config_defaults_autocast_off_in_every_constructor() {
    assert_eq!(PlanConfig::train(1 << 20).autocast, None);
    assert_eq!(PlanConfig::infer(1 << 20, 1 << 19, 2).autocast, None);
    assert!(validate_plan_config(&PlanConfig::train(1 << 20)).is_ok());
}

#[test]
fn validate_rejects_non_half_autocast_with_invalid_config() {
    for dtype in [
        DType::F64,
        DType::F32,
        DType::I64,
        DType::I32,
        DType::I8,
        DType::Bool,
    ] {
        let mut config = PlanConfig::train(1 << 20);
        config.autocast = Some(dtype);
        let err =
            validate_plan_config(&config).expect_err("autocast ngoài {bf16,f16} phải bị từ chối");
        assert!(
            matches!(&err.kind, BudgetErrorKind::InvalidConfig { .. }),
            "dtype {} phải là InvalidConfig, được: {:?}",
            dtype.name(),
            err.kind
        );
    }
    for dtype in [DType::BF16, DType::F16] {
        let mut config = PlanConfig::train(1 << 20);
        config.autocast = Some(dtype);
        assert!(
            validate_plan_config(&config).is_ok(),
            "autocast {} phải hợp lệ",
            dtype.name()
        );
    }
}

#[test]
fn autocast_bf16_casts_f32_inputs_to_half_sized_dests() {
    let (tensors, call) = f32_matmul(4, 4, 4);
    let plan = plan_step(&input(Some(DType::BF16)), &tensors, &[call])
        .expect("bf16 autocast trên matmul f32 phải lập kế hoạch Ok");
    assert_eq!(
        plan.copies.len(),
        2,
        "phải chèn cast copy cho cả a và b: {:?}",
        plan.copies
    );
    for (op, dest, numel) in [
        (CopyOperand::A, "mm:copy:a", 2 * 3),
        (CopyOperand::B, "mm:copy:b", 3 * 4),
    ] {
        let copy = plan
            .copies
            .iter()
            .find(|c| c.operand == op)
            .expect("phải có cast copy");
        assert_eq!(copy.call_id, "mm");
        assert_eq!(copy.dest, dest);
        assert_eq!(copy.timing, CopyTiming::BeforeMatmul);
        assert_eq!(copy.dest_layout, CopyDestLayout::RowMajor);
        assert_eq!(
            raw_size_of(&plan, dest),
            numel * 2,
            "đích {dest} phải mang elem đích nửa (2 byte)"
        );
    }
    assert_eq!(plan.matmuls[0].a, "mm:copy:a");
    assert_eq!(plan.matmuls[0].b, "mm:copy:b");
    assert_eq!(plan.matmuls[0].out, "out");
    assert!(
        verify_step(&plan).is_empty(),
        "plan kèm cast copy phải qua verifier: {:?}",
        verify_step(&plan)
    );
}

#[test]
fn autocast_f16_casts_f32_and_f64_inputs() {
    // f64 (elem 8) -> f16 và f32 (elem 4) -> f16: cùng một lần RNE theo
    // bảng cast (f64->f16 giữ scalar ở đường fast, không qua f32).
    let (tensors, call) = f32_matmul(8, 4, 4);
    let plan = plan_step(&input(Some(DType::F16)), &tensors, &[call])
        .expect("f16 autocast phải lập kế hoạch Ok");
    assert_eq!(plan.copies.len(), 2, "{:?}", plan.copies);
    assert_eq!(raw_size_of(&plan, "mm:copy:a"), 2 * 3 * 2);
    assert_eq!(raw_size_of(&plan, "mm:copy:b"), 3 * 4 * 2);
    assert_eq!(plan.matmuls[0].a, "mm:copy:a");
    assert_eq!(plan.matmuls[0].b, "mm:copy:b");
}

#[test]
fn autocast_does_not_recast_half_inputs() {
    // Nguồn đã nửa (elem 2 — gồm cả bf16 lẫn f16, planner không phân
    // biệt được và chính sách cấm cast nửa->nửa): không chèn thừa.
    let (tensors, call) = f32_matmul(2, 2, 2);
    let plan = plan_step(&input(Some(DType::BF16)), &tensors, &[call])
        .expect("autocast trên nguồn nửa phải Ok không copy");
    assert!(
        plan.copies.is_empty(),
        "nguồn nửa không được chèn thừa: {:?}",
        plan.copies
    );
    assert_eq!(plan.matmuls[0].a, "a");
    assert_eq!(plan.matmuls[0].b, "b");
}

#[test]
fn autocast_does_not_force_integer_or_bool_inputs() {
    // Elem 1 là cỡ của i8/bool (nguyên/bool kernel matmul không nhận):
    // autocast không ép cast các nguồn này.
    let (tensors, call) = f32_matmul(1, 1, 1);
    let plan = plan_step(&input(Some(DType::BF16)), &tensors, &[call])
        .expect("autocast trên nguồn nguyên phải Ok không cast");
    assert!(
        plan.copies.is_empty(),
        "nguồn nguyên/bool không được ép cast: {:?}",
        plan.copies
    );
    assert_eq!(plan.matmuls[0].a, "a");
    assert_eq!(plan.matmuls[0].b, "b");
}

#[test]
fn autocast_off_inserts_nothing_and_matches_default_plan() {
    let (tensors, call) = f32_matmul(4, 4, 4);
    let default = SessionPlanInput {
        config: PlanConfig::train(4 << 30),
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let mut default_config = default.config.clone();
    default_config.declared_alignment = 64;
    default_config.backend_alignment = 64;
    let default = SessionPlanInput {
        config: default_config,
        ..default
    };
    let plan_default = plan_step(&default, &tensors, std::slice::from_ref(&call))
        .expect("mặc định (tắt) phải lập kế hoạch Ok");
    let plan_off = plan_step(&input(None), &tensors, &[call])
        .expect("autocast tắt tường minh phải lập kế hoạch Ok");
    assert!(plan_off.copies.is_empty(), "{:?}", plan_off.copies);
    assert_eq!(
        plan_off.matmuls[0],
        EffectiveMatmul {
            call_id: "mm".to_string(),
            op_index: 1,
            a: "a".to_string(),
            b: "b".to_string(),
            out: "out".to_string(),
            route: mll_core::plan::types::MatmulRoute::Blas,
        },
        "tắt thì toán hạng hiệu dụng giữ nguyên như plan cũ"
    );
    // Từng byte: plan tắt tường minh trùng plan mặc định trên cùng input.
    assert_eq!(plan_off, plan_default);
}

#[test]
fn autocast_copy_also_materializes_layout_in_one_copy() {
    // a f32 layout broadcast (stride0=0 ở chiều >1) + autocast bf16:
    // đúng một bản copy cho a, vừa hàng-chính vừa đổi elem đích.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 0, 1, 4),
        b: operand("b", 3, 4, 4, 1, 4),
        out: operand("out", 2, 4, 4, 1, 4),
    };
    let plan = plan_step(&input(Some(DType::BF16)), &tensors, &[call])
        .expect("layout+autocast phải lập kế hoạch Ok");
    let a_copies: Vec<_> = plan
        .copies
        .iter()
        .filter(|c| c.operand == CopyOperand::A)
        .collect();
    assert_eq!(
        a_copies.len(),
        1,
        "một copy duy nhất cho a: {:?}",
        plan.copies
    );
    assert_eq!(raw_size_of(&plan, "mm:copy:a"), 2 * 3 * 2);
    assert_eq!(plan.matmuls[0].a, "mm:copy:a");
}

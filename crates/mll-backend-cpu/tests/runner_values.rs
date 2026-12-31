//! Giá trị thật của 23 ca `step_plan_runner_*`, chạy qua
//! runner `run_step`.
//!
//! Dữ liệu vào, giá trị kỳ vọng và dung sai giữ nguyên từ ca bản cũ trong
//! tests/dispatch.rs. Các assert chỉ kiểm việc từ chối của bản cũ không được
//! chép sang; mọi assert giá trị, callback và lỗi typed khác vẫn có.
//!
//! `harness = false` (Cargo.toml): libtest chạy ca trên nhiều luồng, mà
//! `blas_init::init` chỉ nhận tiến trình đúng 1 luồng. File này dùng `main`
//! riêng: init BLAS trên luồng chính trước mọi việc khác, rồi chạy tuần tự các
//! ca qua `catch_unwind`. Init hỏng thì in FAIL và thoát mã 2; ca hỏng thì in
//! `FAIL tên: lý do`, thoát mã 1 cuối lượt.

use mll_backend_cpu::blas_init::{WarmupBuffer, init as blas_init};
use mll_backend_cpu::dispatch::{
    DispatchError, StepRunOptions, TensorBinding, require_blas_ready, run_step,
    run_step_scratch_bytes,
};
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Đọc `n` số f32 theo thứ tự byte của máy, bắt đầu ở byte `base` của arena.
fn read_f32(arena: &[u8], base: usize, n: usize) -> Vec<f32> {
    arena[base..base + 4 * n]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect()
}

/// Đọc `n` số i32 theo thứ tự byte của máy, bắt đầu ở byte `base` của arena.
fn read_i32(arena: &[u8], base: usize, n: usize) -> Vec<i32> {
    arena[base..base + 4 * n]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_ne_bytes(c))
        .collect()
}

/// Đọc `n` số i64 theo thứ tự byte của máy, bắt đầu ở byte `base` của arena.
fn read_i64(arena: &[u8], base: usize, n: usize) -> Vec<i64> {
    arena[base..base + 8 * n]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|&c| i64::from_ne_bytes(c))
        .collect()
}

/// Ca 1: plan matmul 2x3 nhân 3x4 theo offset của planner; runner chạy matmul.
fn step_plan_runner_executes_matmul_by_offset_when_blas_ready() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanConfig, SessionPlanInput, TensorSpec,
        plan_step,
    };
    use std::ffi::c_void;
    let obj = |name: &str, rows: u64, cols: u64, s0: i64, s1: i64| MatmulOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: s0,
        stride1: s1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: obj("a", 2, 3, 3, 1),
        b: obj("b", 3, 4, 4, 1),
        out: obj("out", 2, 4, 4, 1),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step(&input, &tensors, &[call]).expect("plan Ok");
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    for t in &plan.tensors {
        let base = t.offset_bytes as usize;
        let vals: &[f32] = match t.name.as_str() {
            "a" => &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "b" => &[
                7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0,
            ],
            _ => &[],
        };
        for (i, v) in vals.iter().enumerate() {
            arena[base + i * 4..base + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
    }
    let bindings = [
        TensorBinding {
            name: "a".into(),
            dtype_code: 2,
            shape: vec![2, 3],
            stride: vec![3, 1],
        },
        TensorBinding {
            name: "b".into(),
            dtype_code: 2,
            shape: vec![3, 4],
            stride: vec![4, 1],
        },
        TensorBinding {
            name: "out".into(),
            dtype_code: 2,
            shape: vec![2, 4],
            stride: vec![4, 1],
        },
    ];
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result.expect("runner phải chạy matmul theo offset khi BLAS sẵn sàng");
    let out_t = plan.tensors.iter().find(|t| t.name == "out").unwrap();
    let got = read_f32(&arena, out_t.offset_bytes as usize, 8);
    // out = a @ b, a = [[1,2,3],[4,5,6]], b = [[7,8,9,10],[11,12,13,14],[15,16,17,18]]:
    // hàng 0 = [1*7+2*11+3*15, ...] = [74, 80, 86, 92]; hàng 1 = [173, 188, 203, 218].
    assert_eq!(got, [74.0, 80.0, 86.0, 92.0, 173.0, 188.0, 203.0, 218.0]);
}

/// Ca 2: plan có một Add f32 2x2; `run_step` chạy binary theo offset của planner.
fn step_plan_runner_with_binary_add_executes_by_offset() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, KernelPath, PlanCalls, PlanConfig,
        SessionPlanInput, TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let opnd = |name: &str| BinaryOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = BinaryCallSpec {
        id: "add0".to_string(),
        op_index: 1,
        op: BinaryOpKind::Add,
        a: opnd("a"),
        b: opnd("b"),
        out: opnd("out"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            binaries: &[call],
            ..Default::default()
        },
    )
    .expect("plan có binary phải Ok");
    assert_eq!(plan.binary_ops.len(), 1);
    assert!(matches!(plan.kernel_path, KernelPath::Ref));
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    let write_f32 = |arena: &mut [u8], off: usize, i: usize, v: f32| {
        arena[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    };
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("a"), i, *v);
    }
    for (i, v) in [10.0f32, 20.0, 30.0, 40.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("b"), i, *v);
    }
    let binding = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![2, 2],
        stride: vec![2, 1],
    };
    let bindings = [binding("a"), binding("b"), binding("out")];
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result.expect("runner hợp nhất phải chạy Add theo offset khi BLAS sẵn sàng");
    let got = read_f32(&arena, offset_of("out"), 4);
    assert_eq!(got, [11.0, 22.0, 33.0, 44.0]);
}

/// Ca 3: binary ở op_index 0 ghi t = a + b, matmul ở op_index 1 đọc t; kiểm cả t
/// lẫn out.
fn step_plan_runner_mixed_binary_feeds_matmul_by_op_index() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, KernelPath, MatmulCallSpec,
        MatmulOperandSpec, PlanCalls, PlanConfig, SessionPlanInput, TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let bopnd = |name: &str| BinaryOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let mopnd = |name: &str| MatmulOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    // w là đầu vào ghi trước khi chạy nên phải sống từ op 0, không chung chỗ với a, b.
    let tensors = [
        TensorSpec::new("a", 16, 0, 0),
        TensorSpec::new("b", 16, 0, 0),
        TensorSpec::new("t", 16, 0, 1),
        TensorSpec::new("w", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let add = BinaryCallSpec {
        id: "add0".to_string(),
        op_index: 0,
        op: BinaryOpKind::Add,
        a: bopnd("a"),
        b: bopnd("b"),
        out: bopnd("t"),
    };
    let mm = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: mopnd("t"),
        b: mopnd("w"),
        out: mopnd("out"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            matmuls: &[mm],
            binaries: &[add],
            ..Default::default()
        },
    )
    .expect("plan mixed phải Ok");
    assert_eq!(plan.binary_ops.len(), 1);
    assert_eq!(plan.matmuls.len(), 1);
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    let write_f32 = |arena: &mut [u8], off: usize, i: usize, v: f32| {
        arena[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    };
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("a"), i, *v);
    }
    for (i, v) in [10.0f32, 20.0, 30.0, 40.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("b"), i, *v);
    }
    // w = [[2,0],[1,1]] hàng-chính.
    for (i, v) in [2.0f32, 0.0, 1.0, 1.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("w"), i, *v);
    }
    let binding = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![2, 2],
        stride: vec![2, 1],
    };
    let bindings = [
        binding("a"),
        binding("b"),
        binding("t"),
        binding("w"),
        binding("out"),
    ];
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result.expect("runner hợp nhất phải chạy mixed theo op_index");
    let t_got = read_f32(&arena, offset_of("t"), 4);
    assert_eq!(t_got, [11.0, 22.0, 33.0, 44.0], "binary ghi t");
    // out = t @ w = [[11*2+22*1, 22], [33*2+44*1, 44]].
    let out_got = read_f32(&arena, offset_of("out"), 4);
    assert_eq!(
        out_got,
        [44.0, 22.0, 110.0, 44.0],
        "matmul phải đọc t do binary ghi trước đó"
    );
}

/// Ca 4: plan có một Silu f32 2x2; `run_step` chạy unary theo offset của planner.
fn step_plan_runner_full_silu_executes_by_offset_and_refused_typed() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        KernelPath, PlanConfig, SessionPlanInput, TensorSpec,
        planner::{PlanCalls, UnaryCallSpec, UnaryOpKind, UnaryOperandSpec, plan_step_calls},
    };
    use std::ffi::c_void;
    let opnd = |name: &str| UnaryOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = UnaryCallSpec {
        id: "silu0".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: opnd("x"),
        out: opnd("out"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            unaries: &[call],
            ..Default::default()
        },
    )
    .expect("plan có unary phải Ok");
    assert_eq!(plan.unary_ops.len(), 1);
    assert!(plan.binary_ops.is_empty() && plan.matmuls.is_empty());
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    let write_f32 = |arena: &mut [u8], off: usize, i: usize, v: f32| {
        arena[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    };
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in [0.0f32, 1.0, -1.0, 2.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("x"), i, *v);
    }
    let binding = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![2, 2],
        stride: vec![2, 1],
    };
    let bindings = [binding("x"), binding("out")];
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result.expect("run_step phải chạy Silu theo offset khi BLAS sẵn sàng");
    // silu(v) = v / (1 + exp(-v)): 0 -> 0, 1 -> 0.7310586, -1 -> -0.2689414,
    // 2 -> 1.7615942 (chấp nhận sai số float một vài ulp quanh giá trị thật).
    let expected = [0.0f32, 0.731_058_6, -0.268_941_4, 1.761_594_2];
    let got = read_f32(&arena, offset_of("out"), 4);
    for (i, (g, e)) in got.iter().zip(expected).enumerate() {
        assert!((g - e).abs() <= 1e-6, "silu out[{i}]={g}, expected {e}");
    }
}

/// Ca 5: chuỗi gelu ở op_index 0 ghi t = gelu(x), Add ở op_index 1 đọc t; kiểm cả
/// t (unary đã ghi) lẫn out (binary đọc đúng t đó).
fn step_plan_runner_full_unary_feeds_binary_by_op_index() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, KernelPath, PlanConfig, SessionPlanInput,
        TensorSpec,
        planner::{PlanCalls, UnaryCallSpec, UnaryOpKind, UnaryOperandSpec, plan_step_calls},
    };
    use std::ffi::c_void;
    let uopnd = |name: &str| UnaryOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let bopnd = |name: &str| BinaryOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 0),
        TensorSpec::new("t", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let gelu = UnaryCallSpec {
        id: "gelu0".to_string(),
        op_index: 0,
        op: UnaryOpKind::Gelu,
        x: uopnd("x"),
        out: uopnd("t"),
    };
    let add = BinaryCallSpec {
        id: "add0".to_string(),
        op_index: 1,
        op: BinaryOpKind::Add,
        a: bopnd("t"),
        b: bopnd("b"),
        out: bopnd("out"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            binaries: &[add],
            unaries: &[gelu],
            ..Default::default()
        },
    )
    .expect("plan unary->binary phải Ok");
    assert_eq!(plan.unary_ops.len(), 1);
    assert_eq!(plan.binary_ops.len(), 1);
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    let write_f32 = |arena: &mut [u8], off: usize, i: usize, v: f32| {
        arena[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    };
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in [0.0f32, 1.0, -1.0, 2.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("x"), i, *v);
    }
    for (i, v) in [10.0f32, 20.0, 30.0, 40.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("b"), i, *v);
    }
    let binding = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![2, 2],
        stride: vec![2, 1],
    };
    let bindings = [binding("x"), binding("t"), binding("b"), binding("out")];
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result.expect("run_step phải chạy unary->binary theo op_index");
    // gelu(v) = v * 0.5 * (1 + erf(v/sqrt(2))): 0 -> 0, 1 -> 0.8413447,
    // -1 -> -0.1586553, 2 -> 1.9544997.
    let gelu_expected = [0.0f32, 0.841_344_7, -0.158_655_3, 1.954_499_7];
    let b_vals = [10.0f32, 20.0, 30.0, 40.0];
    let out_expected: Vec<f32> = gelu_expected
        .iter()
        .zip(b_vals)
        .map(|(g, b)| g + b)
        .collect();
    let t_got = read_f32(&arena, offset_of("t"), 4);
    for (i, (g, e)) in t_got.iter().zip(gelu_expected).enumerate() {
        assert!((g - e).abs() <= 1e-5, "gelu t[{i}]={g}, expected {e}");
    }
    let out_got = read_f32(&arena, offset_of("out"), 4);
    for (i, (g, e)) in out_got.iter().zip(out_expected).enumerate() {
        assert!(
            (g - e).abs() <= 1e-5,
            "add out[{i}]={g}, expected {e} (binary phải đọc t do unary ghi)"
        );
    }
}

/// Ca 6: plan có một Eq f32 2x2 -> out bool; `run_step` chạy compare theo offset.
fn step_plan_runner_all_compare_eq_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        CompareCallSpec, CompareOpKind, CompareOperandSpec, KernelPath, PlanCalls, PlanConfig,
        SessionPlanInput, TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let opnd_in = |name: &str| CompareOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let opnd_out = |name: &str| CompareOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 1,
    };
    let tensors = [
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let call = CompareCallSpec {
        id: "eq0".to_string(),
        op_index: 1,
        op: CompareOpKind::Eq,
        a: opnd_in("a"),
        b: opnd_in("b"),
        out: opnd_out("out"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            compares: &[call],
            ..Default::default()
        },
    )
    .expect("plan có compare phải Ok");
    assert_eq!(plan.compare_ops.len(), 1);
    assert!(plan.binary_ops.is_empty() && plan.unary_ops.is_empty() && plan.matmuls.is_empty());
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    let write_f32 = |arena: &mut [u8], off: usize, i: usize, v: f32| {
        arena[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    };
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("a"), i, *v);
    }
    for (i, v) in [1.0f32, 0.0, 3.0, 9.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("b"), i, *v);
    }
    let binding_f32 = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![2, 2],
        stride: vec![2, 1],
    };
    let bindings = [
        binding_f32("a"),
        binding_f32("b"),
        TensorBinding {
            name: "out".into(),
            dtype_code: 8,
            shape: vec![2, 2],
            stride: vec![2, 1],
        },
    ];
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result.expect("run_step phải chạy Eq theo offset khi BLAS sẵn sàng");
    // a == b từng phần tử: [1==1, 2==0, 3==3, 4==9] -> [1, 0, 1, 0].
    let off = offset_of("out");
    assert_eq!(&arena[off..off + 4], &[1u8, 0, 1, 0], "eq out");
}

/// Ca 7: plan có một cast f32 2x2 -> i32; `run_step` chạy cast theo offset, kiểm
/// callback ở lần chạy có callback và kết quả ở cả hai lần chạy.
fn step_plan_runner_all_cast_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        CastCallSpec, CastOperandSpec, KernelPath, PlanCalls, PlanConfig, SessionPlanInput,
        TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let opnd = |name: &str, elem: u64| CastOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: elem,
    };
    let tensors = [
        TensorSpec::new("src", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = CastCallSpec {
        id: "cast0".to_string(),
        op_index: 1,
        x: opnd("src", 4),
        out: opnd("out", 4),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            casts: &[call],
            ..Default::default()
        },
    )
    .expect("plan có cast phải Ok");
    assert_eq!(plan.cast_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    // Giá trị phân biệt cho cast f32 -> i32 (cắt phần lẻ theo hướng 0):
    // [1.9 -> 1, -2.7 -> -2, 3.0 -> 3, 0.5 -> 0].
    for (i, v) in [1.9f32, -2.7, 3.0, 0.5].iter().enumerate() {
        let off = offset_of("src") + i * 4;
        arena[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    let binding = |name: &str, dtype_code: i32| TensorBinding {
        name: name.into(),
        dtype_code,
        shape: vec![2, 2],
        stride: vec![2, 1],
    };
    // dtype_code theo mll_common.h: f32 = 2, i32 = 6.
    let bindings = [binding("src", 2), binding("out", 6)];
    let expected = [1i32, -2, 3, 0];
    // Lần chạy có callback: báo hook đúng một lần cho đích cast.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy cast theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    assert_eq!(read_i32(&arena, offset_of("out"), 4), expected);
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    for (i, v) in [1.9f32, -2.7, 3.0, 0.5].iter().enumerate() {
        let off = offset_of("src") + i * 4;
        arena2[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy cast theo offset khi BLAS sẵn sàng");
    assert_eq!(read_i32(&arena2, offset_of("out"), 4), expected);
}

/// Ca 8: plan có một scale f32 2x2 nhân 2.5; `run_step` chạy scale theo offset, kiểm
/// callback ở lần chạy có callback và kết quả ở cả hai lần chạy.
fn step_plan_runner_all_scalar_scale_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        KernelPath, PlanCalls, PlanConfig, ScalarOperandSpec, ScaleAxpyCallSpec, ScaleAxpyKind,
        SessionPlanInput, TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let opnd = |name: &str| ScalarOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = ScaleAxpyCallSpec {
        id: "sa0".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.5,
        x: opnd("x"),
        y_or_out: opnd("out"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect("plan có scale phải Ok");
    assert_eq!(plan.scale_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in [1.0f32, -2.0, 4.0, 0.5].iter().enumerate() {
        let off = offset_of("x") + i * 4;
        arena[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    let binding = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![2, 2],
        stride: vec![2, 1],
    };
    let bindings = [binding("x"), binding("out")];
    // scale 2.5: [1 -> 2.5, -2 -> -5, 4 -> 10, 0.5 -> 1.25].
    let expected = [2.5f32, -5.0, 10.0, 1.25];
    // Lần chạy có callback: báo hook đúng một lần cho đích scale.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy scale theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    assert_eq!(read_f32(&arena, offset_of("out"), 4), expected);
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    for (i, v) in [1.0f32, -2.0, 4.0, 0.5].iter().enumerate() {
        let off = offset_of("x") + i * 4;
        arena2[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy scale theo offset khi BLAS sẵn sàng");
    assert_eq!(read_f32(&arena2, offset_of("out"), 4), expected);
}

/// Ca 9: plan có một axpy f32 2x2, y += 0.5 * x tại chỗ trên y; `run_step` tích lũy
/// tại chỗ đúng và hook báo đúng một lần với đích là y.
fn step_plan_runner_all_scalar_axpy_accumulates_in_place() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        KernelPath, PlanCalls, PlanConfig, ScalarOperandSpec, ScaleAxpyCallSpec, ScaleAxpyKind,
        SessionPlanInput, TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let opnd = |name: &str| ScalarOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("y", 16, 0, 1),
    ];
    let call = ScaleAxpyCallSpec {
        id: "sa0".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Axpy,
        alpha: 0.5,
        x: opnd("x"),
        y_or_out: opnd("y"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect("plan có axpy phải Ok");
    assert_eq!(plan.scale_ops.len(), 1);
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in [2.0f32, 4.0, -2.0, 1.0].iter().enumerate() {
        let off = offset_of("x") + i * 4;
        arena[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    for (i, v) in [10.0f32, 20.0, 30.0, 40.0].iter().enumerate() {
        let off = offset_of("y") + i * 4;
        arena[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    let binding = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![2, 2],
        stride: vec![2, 1],
    };
    let bindings = [binding("x"), binding("y")];
    // y += 0.5 * x: [10+1, 20+2, 30-1, 40+0.5].
    let expected = [11.0f32, 22.0, 29.0, 40.5];
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy axpy tích lũy tại chỗ khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "y".to_string())]);
    assert_eq!(read_f32(&arena, offset_of("y"), 4), expected);
}

/// Ca 10: plan có một softmax f32 2x3; `run_step` chạy softmax theo offset, kiểm
/// callback ở lần chạy có callback và kết quả ở cả hai lần chạy.
fn step_plan_runner_all_softmax_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        KernelPath, PlanCalls, PlanConfig, SessionPlanInput, SoftmaxCallSpec, SoftmaxOperandSpec,
        TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let opnd = |name: &str| SoftmaxOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 3,
        stride0: 3,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let call = SoftmaxCallSpec {
        id: "sm0".to_string(),
        op_index: 1,
        x: opnd("x"),
        out: opnd("out"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            softmaxes: &[call],
            ..Default::default()
        },
    )
    .expect("plan có softmax phải Ok");
    assert_eq!(plan.softmax_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.scale_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    let x_vals = [1.0f32, 2.0, 3.0, 1.0, 1.0, 1.0];
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in x_vals.iter().enumerate() {
        let off = offset_of("x") + i * 4;
        arena[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    let binding = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![2, 3],
        stride: vec![3, 1],
    };
    let bindings = [binding("x"), binding("out")];
    // Lần chạy có callback: báo hook đúng một lần cho đích softmax.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy softmax theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    let out_vals = read_f32(&arena, offset_of("out"), 6);
    // Hàng 1: softmax([1,2,3]) ≈ [0.0900, 0.2447, 0.6652]; hàng 2:
    // softmax([1,1,1]) = [1/3, 1/3, 1/3]. Mỗi hàng cộng lại ≈ 1.
    let want = [
        0.09003057f32,
        0.24472846,
        0.66524095,
        1.0 / 3.0,
        1.0 / 3.0,
        1.0 / 3.0,
    ];
    for (i, (g, w)) in out_vals.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-5, "softmax out[{i}] = {g}, want {w}");
    }
    assert!(
        (out_vals[0..3].iter().sum::<f32>() - 1.0).abs() < 1e-6,
        "row 0 sums to 1"
    );
    assert!(
        (out_vals[3..6].iter().sum::<f32>() - 1.0).abs() < 1e-6,
        "row 1 sums to 1"
    );
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    for (i, v) in x_vals.iter().enumerate() {
        let off = offset_of("x") + i * 4;
        arena2[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy softmax theo offset khi BLAS sẵn sàng");
    assert_eq!(read_f32(&arena2, offset_of("out"), 6), out_vals);
}

/// Ca 11: plan có một rmsnorm f32 x 2x2, weight [1,2]; `run_step` chạy rmsnorm theo
/// offset, kiểm callback ở lần chạy có callback và kết quả ở cả hai lần chạy.
fn step_plan_runner_all_norm_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        KernelPath, NormCallSpec, NormKind, NormOperandSpec, PlanCalls, PlanConfig,
        SessionPlanInput, TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let opnd = |name: &str, rows: u64, cols: u64, stride0: i64| NormOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("w", 8, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = NormCallSpec {
        id: "rn0".to_string(),
        op_index: 1,
        kind: NormKind::RmsNorm,
        eps: 0.001,
        x: opnd("x", 2, 2, 2),
        weight: opnd("w", 1, 2, 2),
        out: opnd("out", 2, 2, 2),
        bias: None,
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            norms: &[call],
            ..Default::default()
        },
    )
    .expect("plan có rmsnorm phải Ok");
    assert_eq!(plan.norm_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.scale_ops.is_empty()
            && plan.softmax_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    let x_vals = [1.0f32, 2.0, 3.0, 4.0];
    let w_vals = [1.0f32, 2.0];
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in x_vals.iter().enumerate() {
        let off = offset_of("x") + i * 4;
        arena[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    for (i, v) in w_vals.iter().enumerate() {
        let off = offset_of("w") + i * 4;
        arena[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    let binding = |name: &str, shape: Vec<i64>, stride: Vec<i64>| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape,
        stride,
    };
    let bindings = [
        binding("x", vec![2, 2], vec![2, 1]),
        // Binding giữ shape khai báo [1,2]: kernel norm đòi ndim==1 nhưng
        // runner tự chuyển descriptor weight thành 1-D tại điểm gọi norm
        // — binding toàn cục không đổi theo vai trò.
        binding("w", vec![1, 2], vec![2, 1]),
        binding("out", vec![2, 2], vec![2, 1]),
    ];
    // Lần chạy có callback: báo hook đúng một lần cho đích norm.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy rmsnorm theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    let out_vals = read_f32(&arena, offset_of("out"), 4);
    // RMSNorm eps=0.001, x=[[1,2],[3,4]], w=[1,2]:
    // hàng 0: sqrt((1+4)/2+0.001) = sqrt(2.501) = 1.5814550, [1, 4]/1.5814550
    //   = [0.6323291, 2.529316];
    // hàng 1: sqrt((9+16)/2+0.001) = sqrt(12.501) = 3.5356753, [3, 8]/3.5356753
    //   = [0.8484942, 2.262651].
    let want = [0.6323291f32, 2.529316, 0.8484942, 2.262651];
    for (i, (g, w)) in out_vals.iter().zip(want).enumerate() {
        assert!((g - w).abs() < 1e-5, "rmsnorm out[{i}] = {g}, want {w}");
    }
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    for (i, v) in x_vals.iter().enumerate() {
        let off = offset_of("x") + i * 4;
        arena2[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    for (i, v) in w_vals.iter().enumerate() {
        let off = offset_of("w") + i * 4;
        arena2[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy rmsnorm theo offset khi BLAS sẵn sàng");
    assert_eq!(read_f32(&arena2, offset_of("out"), 4), out_vals);
}

/// Ca 12: plan có một sum f32 2x2 về scalar (đích 0-D ở binding, spec [1,1] ở
/// planner); `run_step` chạy sum theo offset, kiểm callback ở lần chạy có callback
/// và kết quả ở cả hai lần chạy.
fn step_plan_runner_all_reduce_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        KernelPath, PlanCalls, PlanConfig, ReduceCallSpec, ReduceKind, ReduceOperandSpec,
        SessionPlanInput, TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let opnd = |name: &str, rows: u64, cols: u64, stride0: i64| ReduceOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let call = ReduceCallSpec {
        id: "rd0".to_string(),
        op_index: 1,
        kind: ReduceKind::Sum,
        x: opnd("x", 2, 2, 2),
        out: opnd("out", 1, 1, 1),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            reduces: &[call],
            ..Default::default()
        },
    )
    .expect("plan có sum phải Ok");
    assert_eq!(plan.reduce_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.scale_ops.is_empty()
            && plan.softmax_ops.is_empty()
            && plan.norm_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    let x_vals = [1.0f32, 2.0, 3.0, 4.0];
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in x_vals.iter().enumerate() {
        let off = offset_of("x") + i * 4;
        arena[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    let binding = |name: &str, shape: Vec<i64>, stride: Vec<i64>| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape,
        stride,
    };
    let bindings = [
        binding("x", vec![2, 2], vec![2, 1]),
        // Binding của đích reduce là scalar 0-D (shape/stride rỗng)
        // đúng như kernel sum yêu cầu; planner mã hoá scalar là [1,1]
        // chỉ ở mức spec.
        binding("out", vec![], vec![]),
    ];
    // Lần chạy có callback: báo hook đúng một lần cho đích reduce.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy sum theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    // sum [[1,2],[3,4]] = 10.0 đúng từng bit (cộng số nguyên nhỏ chính
    // xác trong f32).
    assert_eq!(read_f32(&arena, offset_of("out"), 1), [10.0]);
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    for (i, v) in x_vals.iter().enumerate() {
        let off = offset_of("x") + i * 4;
        arena2[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy sum theo offset khi BLAS sẵn sàng");
    assert_eq!(read_f32(&arena2, offset_of("out"), 1), [10.0]);
}

/// Ca 13: bốn kind compare, mỗi kind một plan riêng có một op; `run_step` chạy từng
/// plan. Minimum và maximum cho f32 -> f32, eq và lt cho f32 -> bool.
/// Chuỗi compare -> binary không kiểm ở đây: đích bool của eq/lt không nuôi được
/// toán hạng binary f32 trong cùng plan (dtype_code theo binding sẽ lệch kích thước
/// phần tử), nên chỉ kiểm bốn lần chạy đơn lẻ.
fn step_plan_runner_all_compare_kinds_execute_by_offset() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        CompareCallSpec, CompareOpKind, CompareOperandSpec, KernelPath, PlanCalls, PlanConfig,
        SessionPlanInput, TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let a_vals = [3.0f32, 1.0, 4.0, 2.0];
    let b_vals = [2.0f32, 5.0, 4.0, 0.0];
    for (kind, out_elem, out_dtype) in [
        (CompareOpKind::Minimum, 4u64, 2i32),
        (CompareOpKind::Maximum, 4u64, 2i32),
        (CompareOpKind::Eq, 1u64, 8i32),
        (CompareOpKind::Lt, 1u64, 8i32),
    ] {
        let opnd = |name: &str, elem: u64| CompareOperandSpec {
            tensor: name.to_string(),
            rows: 2,
            cols: 2,
            stride0: 2,
            stride1: 1,
            element_size_bytes: elem,
        };
        let out_size = 4 * out_elem;
        let tensors = [
            TensorSpec::new("a", 16, 0, 1),
            TensorSpec::new("b", 16, 0, 1),
            TensorSpec::new("out", out_size, 1, 1),
        ];
        let call = CompareCallSpec {
            id: "cmp0".to_string(),
            op_index: 1,
            op: kind,
            a: opnd("a", 4),
            b: opnd("b", 4),
            out: opnd("out", out_elem),
        };
        let mut config = PlanConfig::train(1 << 20);
        config.declared_alignment = 64;
        config.backend_alignment = 64;
        let input = SessionPlanInput {
            config,
            kernel_path: KernelPath::Ref,
            thread_count: 1,
        };
        let plan = plan_step_calls(
            &input,
            &tensors,
            &PlanCalls {
                compares: &[call],
                ..Default::default()
            },
        )
        .unwrap_or_else(|e| panic!("plan {kind:?} phải Ok: {e:?}"));
        assert_eq!(plan.compare_ops.len(), 1);
        let mut arena = vec![0u8; plan.s_step_bytes as usize];
        let offset_of = |name: &str| {
            plan.tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap()
                .offset_bytes as usize
        };
        let off_a = offset_of("a");
        for (i, v) in a_vals.iter().enumerate() {
            arena[off_a + i * 4..off_a + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        let off_b = offset_of("b");
        for (i, v) in b_vals.iter().enumerate() {
            arena[off_b + i * 4..off_b + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
        let binding = |name: &str, dtype_code: i32| TensorBinding {
            name: name.into(),
            dtype_code,
            shape: vec![2, 2],
            stride: vec![2, 1],
        };
        let bindings = [binding("a", 2), binding("b", 2), binding("out", out_dtype)];
        // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
        // runner tự cấp scratch.
        let result = unsafe {
            run_step(
                &plan,
                &bindings,
                arena.as_mut_ptr() as *mut c_void,
                &[],
                std::ptr::null_mut(),
                0,
                StepRunOptions::default(),
            )
        };
        result.unwrap_or_else(|e| panic!("run_step phải chạy {kind:?}: {e:?}"));
        let out_off = offset_of("out");
        match kind {
            CompareOpKind::Minimum => {
                assert_eq!(
                    read_f32(&arena, out_off, 4),
                    [2.0, 1.0, 4.0, 0.0],
                    "minimum out"
                );
            }
            CompareOpKind::Maximum => {
                assert_eq!(
                    read_f32(&arena, out_off, 4),
                    [3.0, 5.0, 4.0, 2.0],
                    "maximum out"
                );
            }
            CompareOpKind::Eq => {
                // a == b: [3==2, 1==5, 4==4, 2==0] -> [0, 0, 1, 0].
                assert_eq!(&arena[out_off..out_off + 4], &[0u8, 0, 1, 0], "eq out");
            }
            CompareOpKind::Lt => {
                // a < b: [3<2, 1<5, 4<4, 2<0] -> [0, 1, 0, 0].
                assert_eq!(&arena[out_off..out_off + 4], &[0u8, 1, 0, 0], "lt out");
            }
        }
    }
}

/// Ca 14: toán hạng a quảng bá (stride (0,1)) buộc planner chèn copy trước matmul;
/// `run_step` phải điền tensor copy đúng rồi matmul đúng.
fn step_plan_runner_materializes_broadcast_operand_copy() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        CopyTiming, KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanConfig, SessionPlanInput,
        TensorSpec, plan_step,
    };
    use std::ffi::c_void;
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let tensors = [
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        // a quảng bá: stride0 = 0 nên cả hai hàng logic đọc cùng [1,2,3].
        a: MatmulOperandSpec {
            tensor: "a".into(),
            rows: 2,
            cols: 3,
            stride0: 0,
            stride1: 1,
            element_size_bytes: 4,
        },
        b: MatmulOperandSpec {
            tensor: "b".into(),
            rows: 3,
            cols: 4,
            stride0: 4,
            stride1: 1,
            element_size_bytes: 4,
        },
        out: MatmulOperandSpec {
            tensor: "out".into(),
            rows: 2,
            cols: 4,
            stride0: 4,
            stride1: 1,
            element_size_bytes: 4,
        },
    };
    let plan = plan_step(&input, &tensors, &[call]).expect("plan Ok");
    let eff_a = plan.matmuls[0].a.clone();
    assert!(
        plan.copies.iter().any(|c| {
            c.timing == CopyTiming::BeforeMatmul && c.source == "a" && c.dest == eff_a
        }),
        "{:?}",
        plan.copies
    );
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    let write_f32 = |arena: &mut [u8], off: usize, i: usize, v: f32| {
        arena[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    };
    // a quảng bá: bộ nhớ là [1,2,3,4,5,6], stride0 = 0 nên chỉ [1,2,3] được đọc; [4,5,6]
    // không được đọc.
    let a_off = offset_of("a");
    for (i, v) in [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0].iter().enumerate() {
        write_f32(&mut arena, a_off, i, *v);
    }
    // b hàng-chính 3x4.
    let b_off = offset_of("b");
    let logical_b = [
        [7.0f32, 8.0, 9.0, 10.0],
        [11.0, 12.0, 13.0, 14.0],
        [15.0, 16.0, 17.0, 18.0],
    ];
    for (r, row) in logical_b.iter().enumerate() {
        for (c, v) in row.iter().enumerate() {
            write_f32(&mut arena, b_off, r * 4 + c, *v);
        }
    }
    let binding = |name: &str, dtype_code: i32, shape: Vec<i64>, stride: Vec<i64>| TensorBinding {
        name: name.into(),
        dtype_code,
        shape,
        stride,
    };
    let bindings = [
        binding("a", 2, vec![2, 3], vec![0, 1]),
        binding("b", 2, vec![3, 4], vec![4, 1]),
        binding("out", 2, vec![2, 4], vec![4, 1]),
        binding(eff_a.as_str(), 2, vec![2, 3], vec![3, 1]),
    ];
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result.expect("run_step phải cast a rồi matmul");
    // Tensor copy phải chứa a quảng bá dạng hàng-chính: cả hai hàng đều là [1,2,3].
    let copy_off = offset_of(eff_a.as_str());
    assert_eq!(
        read_f32(&arena, copy_off, 6),
        [1.0, 2.0, 3.0, 1.0, 2.0, 3.0],
        "copy a"
    );
    // out = a @ b với a = [[1,2,3],[1,2,3]]: hàng 0 = [1*7+2*11+3*15, 1*8+2*12+3*16,
    // 1*9+2*13+3*17, 1*10+2*14+3*18] = [74, 80, 86, 92]; hàng 1 bằng hàng 0.
    let out_off = offset_of("out");
    assert_eq!(
        read_f32(&arena, out_off, 8),
        [74.0, 80.0, 86.0, 92.0, 74.0, 80.0, 86.0, 92.0],
        "out = a @ b"
    );
}

/// Ca 15: plan có một embedding (out = embedding(idx, weight)) với idx i32 [[0,1],[2,0]]
/// và weight f32 [[1,2],[3,4],[5,6]]; `run_step` chạy embedding theo offset, kiểm
/// callback ở lần chạy có callback và kết quả ở cả hai lần chạy.
fn step_plan_runner_all_embedding_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::planner::{
        EmbeddingCallSpec, EmbeddingOperandSpec, PlanCalls, plan_step_calls,
    };
    use mll_core::plan::{KernelPath, PlanConfig, SessionPlanInput, TensorSpec};
    use std::ffi::c_void;
    let opnd = |name: &str, rows: u64, cols: u64, stride0: i64, elem: u64| EmbeddingOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0,
        stride1: 1,
        element_size_bytes: elem,
    };
    // TensorSpec::new(name, size_bytes, def, last) — idx i32 2x2 = 16B,
    // weight f32 3x2 = 24B, out f32 2x(2*2)=2x4 = 32B; cả ba sống tại
    // op_index 1 (def 0, last 1).
    let tensors = [
        TensorSpec::new("idx", 16, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 32, 0, 1),
    ];
    let call = EmbeddingCallSpec {
        id: "emb0".to_string(),
        op_index: 1,
        idx: opnd("idx", 2, 2, 2, 4),
        weight: opnd("weight", 3, 2, 2, 4),
        out: opnd("out", 2, 4, 4, 4),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            embeddings: &[call],
            ..Default::default()
        },
    )
    .expect("plan có embedding phải Ok");
    assert_eq!(plan.embedding_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.scale_ops.is_empty()
            && plan.softmax_ops.is_empty()
            && plan.norm_ops.is_empty()
            && plan.reduce_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    let idx_vals = [0i32, 1, 2, 0];
    let weight_vals = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let fill_arena = |buf: &mut [u8]| {
        for (i, v) in idx_vals.iter().enumerate() {
            let off = offset_of("idx") + i * 4;
            buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        }
        for (i, v) in weight_vals.iter().enumerate() {
            let off = offset_of("weight") + i * 4;
            buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        }
    };
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&mut arena);
    let binding = |name: &str, dtype_code: i32, shape: Vec<i64>, stride: Vec<i64>| TensorBinding {
        name: name.into(),
        dtype_code,
        shape,
        stride,
    };
    let bindings = [
        // idx i32: dtype_code 6 (theo mẫu binding helper dtype_code
        // trong file này); shape [2,2], stride liền hàng-chính [2,1].
        binding("idx", 6, vec![2, 2], vec![2, 1]),
        binding("weight", 2, vec![3, 2], vec![2, 1]),
        binding("out", 2, vec![2, 4], vec![4, 1]),
    ];
    // Lần chạy có callback: báo hook đúng một lần.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy embedding theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    // out = [[w[0], w[1]], [w[2], w[0]]] theo hàng: hàng 0 của out là
    // [1,2, 3,4] (idx[0]=[0,1]), hàng 1 là [5,6, 1,2] (idx[1]=[2,0]).
    let expected = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 2.0];
    assert_eq!(read_f32(&arena, offset_of("out"), 8), expected);
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&mut arena2);
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy embedding theo offset khi BLAS sẵn sàng");
    assert_eq!(read_f32(&arena2, offset_of("out"), 8), expected);
}

/// Ca 16: plan có một masked_fill (out = masked_fill(x, mask, -1.5)) với x f32
/// [[1,2],[3,4]] và mask bool [[1,0],[0,1]]; `run_step` chạy masked_fill theo offset,
/// kiểm callback ở lần chạy có callback và kết quả ở cả hai lần chạy.
fn step_plan_runner_all_masked_fill_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::planner::{
        MaskedFillCallSpec, MaskedFillOperandSpec, PlanCalls, plan_step_calls,
    };
    use mll_core::plan::{KernelPath, PlanConfig, SessionPlanInput, TensorSpec};
    use std::ffi::c_void;
    let opnd = |name: &str, rows: u64, cols: u64, stride0: i64, elem: u64| MaskedFillOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0,
        stride1: 1,
        element_size_bytes: elem,
    };
    // TensorSpec::new(name, size_bytes, def, last) — x f32 2x2 = 16B,
    // mask bool 2x2 = 4B, out f32 2x2 = 16B; cả ba sống tại op_index 1
    // (def 0, last 1).
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("mask", 4, 0, 1),
        TensorSpec::new("out", 16, 0, 1),
    ];
    let call = MaskedFillCallSpec {
        id: "mf0".to_string(),
        op_index: 1,
        value: -1.5,
        x: opnd("x", 2, 2, 2, 4),
        mask: opnd("mask", 2, 2, 2, 1),
        out: opnd("out", 2, 2, 2, 4),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            masked_fills: &[call],
            ..Default::default()
        },
    )
    .expect("plan có masked_fill phải Ok");
    assert_eq!(plan.masked_fill_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.scale_ops.is_empty()
            && plan.softmax_ops.is_empty()
            && plan.norm_ops.is_empty()
            && plan.reduce_ops.is_empty()
            && plan.embedding_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    let x_vals = [1.0f32, 2.0, 3.0, 4.0];
    let mask_vals = [1u8, 0, 0, 1];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let fill_arena = |buf: &mut [u8]| {
        for (i, v) in x_vals.iter().enumerate() {
            let off = offset_of("x") + i * 4;
            buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        }
        let off_mask = offset_of("mask");
        buf[off_mask..off_mask + 4].copy_from_slice(&mask_vals);
    };
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&mut arena);
    let binding = |name: &str, dtype_code: i32, shape: Vec<i64>, stride: Vec<i64>| TensorBinding {
        name: name.into(),
        dtype_code,
        shape,
        stride,
    };
    let bindings = [
        binding("x", 2, vec![2, 2], vec![2, 1]),
        // mask bool: dtype_code 8, shape [2,2], stride [2,1].
        binding("mask", 8, vec![2, 2], vec![2, 1]),
        binding("out", 2, vec![2, 2], vec![2, 1]),
    ];
    // Lần chạy có callback: báo hook đúng một lần.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy masked_fill theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    // out = [[-1.5, 2.0], [3.0, -1.5]] theo hàng: mask [[1,0],[0,1]]
    // chọn value tại (0,0),(1,1), giữ x ở hai vị còn lại.
    let expected = [-1.5f32, 2.0, 3.0, -1.5];
    assert_eq!(read_f32(&arena, offset_of("out"), 4), expected);
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&mut arena2);
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy masked_fill theo offset khi BLAS sẵn sàng");
    assert_eq!(read_f32(&arena2, offset_of("out"), 4), expected);
}

/// Ca 17: plan có một rope (out = rope(x, cos, sin), half-split) với x f32
/// [[1,2],[3,4]] và cos, sin f32 [[1]]; `run_step` chạy rope theo offset, kiểm
/// callback ở lần chạy có callback và kết quả ở cả hai lần chạy.
fn step_plan_runner_all_rope_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::planner::{PlanCalls, RopeCallSpec, RopeOperandSpec, plan_step_calls};
    use mll_core::plan::{KernelPath, PlanConfig, SessionPlanInput, TensorSpec};
    use std::ffi::c_void;
    let opnd = |name: &str, rows: u64, cols: u64, stride0: i64, elem: u64| RopeOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0,
        stride1: 1,
        element_size_bytes: elem,
    };
    // TensorSpec::new(name, size_bytes, def, last) — x f32 2x2 = 16B,
    // cos/sin f32 1x1 = 4B (broadcast theo hàng), out f32 2x2 = 16B;
    // cả bốn sống tại op_index 1 (def 0, last 1).
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("cos", 4, 0, 1),
        TensorSpec::new("sin", 4, 0, 1),
        TensorSpec::new("out", 16, 0, 1),
    ];
    let call = RopeCallSpec {
        id: "rp0".to_string(),
        op_index: 1,
        x: opnd("x", 2, 2, 2, 4),
        cos: opnd("cos", 1, 1, 1, 4),
        sin: opnd("sin", 1, 1, 1, 4),
        out: opnd("out", 2, 2, 2, 4),
        heads: 1,
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            ropes: &[call],
            ..Default::default()
        },
    )
    .expect("plan có rope phải Ok");
    assert_eq!(plan.rope_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.scale_ops.is_empty()
            && plan.softmax_ops.is_empty()
            && plan.norm_ops.is_empty()
            && plan.reduce_ops.is_empty()
            && plan.embedding_ops.is_empty()
            && plan.masked_fill_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    let x_vals = [1.0f32, 2.0, 3.0, 4.0];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let fill_arena = |buf: &mut [u8]| {
        for (i, v) in x_vals.iter().enumerate() {
            let off = offset_of("x") + i * 4;
            buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        }
        // cos = sin = [[1.0]] (một phần tử broadcast cho cả hai hàng).
        buf[offset_of("cos")..offset_of("cos") + 4].copy_from_slice(&1.0f32.to_ne_bytes());
        buf[offset_of("sin")..offset_of("sin") + 4].copy_from_slice(&1.0f32.to_ne_bytes());
    };
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&mut arena);
    let binding = |name: &str, dtype_code: i32, shape: Vec<i64>, stride: Vec<i64>| TensorBinding {
        name: name.into(),
        dtype_code,
        shape,
        stride,
    };
    let bindings = [
        binding("x", 2, vec![2, 2], vec![2, 1]),
        // cos/sin [1,1]: stride [1,1]; kernel coi chiều size 1 là
        // broadcast stride 0 bất kể stride đã lưu.
        binding("cos", 2, vec![1, 1], vec![1, 1]),
        binding("sin", 2, vec![1, 1], vec![1, 1]),
        binding("out", 2, vec![2, 2], vec![2, 1]),
    ];
    // Lần chạy có callback: báo hook đúng một lần.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy rope theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    // Half-split với h = 1, cos = sin = 1: nửa đầu out = x1*cos - x2*sin,
    // nửa sau out = x2*cos + x1*sin. Hàng 0: [1-2, 2+1] = [-1, 3];
    // hàng 1: [3-4, 4+3] = [-1, 7].
    let expected = [-1.0f32, 3.0, -1.0, 7.0];
    assert_eq!(read_f32(&arena, offset_of("out"), 4), expected);
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&mut arena2);
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy rope theo offset khi BLAS sẵn sàng");
    assert_eq!(read_f32(&arena2, offset_of("out"), 4), expected);
}

/// Ca 18: plan có một argmax (out = argmax(x), chỉ số phẳng của phần tử cực đại) với
/// x f32 [[1,2],[3,4]]; `run_step` chạy argmax theo offset, kiểm callback ở lần chạy có
/// callback, kết quả ở cả hai lần chạy và lỗi typed của x rỗng.
fn step_plan_runner_all_argmax_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{DispatchError, StepRunOptions, TensorBinding, run_step};
    use mll_backend_cpu::ffi::MLL_E_INDEX;
    use mll_core::plan::{
        ArgmaxCallSpec, ArgmaxOperandSpec, KernelPath, PlanCalls, PlanConfig, SessionPlanInput,
        TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let x_opnd = |name: &str, rows: u64, cols: u64, stride0: i64| ArgmaxOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0,
        stride1: 1,
        element_size_bytes: 4,
    };
    let out_opnd = |name: &str| ArgmaxOperandSpec {
        tensor: name.to_string(),
        rows: 1,
        cols: 1,
        stride0: 1,
        stride1: 1,
        element_size_bytes: 8,
    };
    // TensorSpec::new(name, size_bytes, def, last) — x f32 2x2 = 16B,
    // out i64 scalar = 8B; cả hai sống tại op_index 1 (def 0, last 1).
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 8, 0, 1),
    ];
    let call = ArgmaxCallSpec {
        id: "am0".to_string(),
        op_index: 1,
        x: x_opnd("x", 2, 2, 2),
        out: out_opnd("out"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            argmaxes: &[call],
            ..Default::default()
        },
    )
    .expect("plan có argmax phải Ok");
    assert_eq!(plan.argmax_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.scale_ops.is_empty()
            && plan.softmax_ops.is_empty()
            && plan.norm_ops.is_empty()
            && plan.reduce_ops.is_empty()
            && plan.embedding_ops.is_empty()
            && plan.masked_fill_ops.is_empty()
            && plan.rope_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    let x_vals = [1.0f32, 2.0, 3.0, 4.0];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let fill_arena = |buf: &mut [u8]| {
        for (i, v) in x_vals.iter().enumerate() {
            let off = offset_of("x") + i * 4;
            buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        }
    };
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&mut arena);
    let bindings = [
        TensorBinding {
            name: "x".into(),
            dtype_code: 2,
            shape: vec![2, 2],
            stride: vec![2, 1],
        },
        // Đích scalar i64 0-D: dtype_code 5 (MLL_I64), shape/stride rỗng.
        TensorBinding {
            name: "out".into(),
            dtype_code: 5,
            shape: vec![],
            stride: vec![],
        },
    ];
    // Lần chạy có callback: báo hook đúng một lần với đúng tên đích.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy argmax theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    // x = [[1,2],[3,4]] phẳng: phần tử cực đại 4.0 ở chỉ số phẳng 3.
    assert_eq!(read_i64(&arena, offset_of("out"), 1), [3]);
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&mut arena2);
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy argmax theo offset khi BLAS sẵn sàng");
    assert_eq!(read_i64(&arena2, offset_of("out"), 1), [3]);
    // Case x rỗng ([0,2]): planner chấp nhận; kernel trả MLL_E_INDEX dưới dạng lỗi typed
    // KernelStatus với chẩn đoán D-0401, không panic.
    let tensors_e = [
        TensorSpec::new("x", 0, 0, 1),
        TensorSpec::new("out", 8, 0, 1),
    ];
    let call_e = ArgmaxCallSpec {
        id: "am_empty".to_string(),
        op_index: 1,
        x: x_opnd("x", 0, 2, 2),
        out: out_opnd("out"),
    };
    let plan_e = plan_step_calls(
        &input,
        &tensors_e,
        &PlanCalls {
            argmaxes: &[call_e],
            ..Default::default()
        },
    )
    .expect("plan argmax x rỗng phải Ok ở planner");
    assert_eq!(plan_e.argmax_ops.len(), 1);
    let mut arena_e = vec![0xFFu8; plan_e.s_step_bytes as usize];
    let bindings_e = [
        TensorBinding {
            name: "x".into(),
            dtype_code: 2,
            shape: vec![0, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "out".into(),
            dtype_code: 5,
            shape: vec![],
            stride: vec![],
        },
    ];
    // SAFETY: plan_e, bindings_e và arena_e sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let err_e = unsafe {
        run_step(
            &plan_e,
            &bindings_e,
            arena_e.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    }
    .expect_err("argmax trên x rỗng phải trả lỗi typed từ kernel, không panic");
    match err_e {
        DispatchError::KernelStatus {
            status, diagnostic, ..
        } => {
            assert_eq!(status, MLL_E_INDEX, "kernel E_INDEX qua map_status");
            assert_eq!(diagnostic.code().to_string(), "D-0401");
        }
        other => panic!("x rỗng phải trả KernelStatus{{MLL_E_INDEX}}, được {other:?}"),
    }
    // Kernel trả lỗi trước khi ghi: 8 byte đích vẫn nguyên sentinel.
    let out_e_off = plan_e
        .tensors
        .iter()
        .find(|t| t.name == "out")
        .unwrap()
        .offset_bytes as usize;
    assert_eq!(
        &arena_e[out_e_off..out_e_off + 8],
        &[0xFFu8; 8],
        "kernel chưa ghi khi E_INDEX"
    );
}

/// Ca 19: plan có một dense_attention (out = dense_attention(q, k, v, scale = 1.0,
/// causal = true)) với q, k, v, out f32 2x2; `run_step` chạy dense_attention theo
/// offset, kiểm callback ở lần chạy có callback, kết quả ở cả hai lần chạy và kết quả
/// khi S = 0.
fn step_plan_runner_all_dense_attn_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        DenseAttnCallSpec, DenseAttnOperandSpec, KernelPath, PlanCalls, PlanConfig,
        SessionPlanInput, TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let opnd = |name: &str, rows: u64, cols: u64, stride0: i64| DenseAttnOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0,
        stride1: 1,
        element_size_bytes: 4,
    };
    // TensorSpec::new(name, size_bytes, def, last) — q/k/v/out f32 2x2
    // = 16B; q/k/v sống tới op_index 1 (def 0, last 1), out sinh tại
    // op_index 1 (def 1, last 1) như mẫu plan_dense_attn của planner.
    let tensors = [
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 16, 0, 1),
        TensorSpec::new("v", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = DenseAttnCallSpec {
        id: "da0".to_string(),
        op_index: 1,
        q: opnd("q", 2, 2, 2),
        k: opnd("k", 2, 2, 2),
        v: opnd("v", 2, 2, 2),
        out: opnd("out", 2, 2, 2),
        scale: 1.0,
        is_causal: true,
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            dense_attns: &[call],
            ..Default::default()
        },
    )
    .expect("plan có dense_attention phải Ok");
    assert_eq!(plan.dense_attn_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.scale_ops.is_empty()
            && plan.softmax_ops.is_empty()
            && plan.norm_ops.is_empty()
            && plan.reduce_ops.is_empty()
            && plan.embedding_ops.is_empty()
            && plan.masked_fill_ops.is_empty()
            && plan.rope_ops.is_empty()
            && plan.argmax_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    // q = [[1,0],[0,1]], k = [[1,1],[1,1]], v = [[2,0],[0,2]] (phẳng theo hàng).
    let q_vals = [1.0f32, 0.0, 0.0, 1.0];
    let k_vals = [1.0f32, 1.0, 1.0, 1.0];
    let v_vals = [2.0f32, 0.0, 0.0, 2.0];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let fill_arena = |buf: &mut [u8]| {
        for (name, vals) in [("q", &q_vals[..]), ("k", &k_vals[..]), ("v", &v_vals[..])] {
            for (i, v) in vals.iter().enumerate() {
                let off = offset_of(name) + i * 4;
                buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
            }
        }
    };
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&mut arena);
    let binding = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![2, 2],
        stride: vec![2, 1],
    };
    let bindings = [binding("q"), binding("k"), binding("v"), binding("out")];
    // Giá trị kỳ vọng tính tay (scale=1.0, causal: khóa j > i bị mask):
    // hàng 0 chỉ thấy khóa 0 -> softmax([q0·k0]) = [1] -> out[0] = v[0]
    // = [2,0]. Hàng 1 thấy cả hai khóa: q1·k0 = 1, q1·k1 = 1 ->
    // softmax đều [0.5,0.5] -> out[1] = 0.5*v[0] + 0.5*v[1] = [1,1].
    let want = [2.0f32, 0.0, 1.0, 1.0];
    let assert_out = |buf: &[u8]| {
        for (i, (g, w)) in read_f32(buf, offset_of("out"), 4)
            .into_iter()
            .zip(want)
            .enumerate()
        {
            assert!(
                (g - w).abs() < 1e-6,
                "out[{i}] = {g}, muốn {w} (dung sai 1e-6)"
            );
        }
    };
    // Lần chạy có callback: báo hook đúng một lần với đúng tên đích.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy dense_attention theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    assert_out(&arena);
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&mut arena2);
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy dense_attention theo offset khi BLAS sẵn sàng");
    assert_out(&arena2);
    // Case S = 0 (k, v có 0 hàng; out 2x2): planner chấp nhận; kernel ghi +0 cho mọi
    // hàng khi không có khóa và không đọc k, v.
    let tensors_e = [
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 0, 0, 1),
        TensorSpec::new("v", 0, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call_e = DenseAttnCallSpec {
        id: "da_empty".to_string(),
        op_index: 1,
        q: opnd("q", 2, 2, 2),
        k: opnd("k", 0, 2, 2),
        v: opnd("v", 0, 2, 2),
        out: opnd("out", 2, 2, 2),
        scale: 1.0,
        is_causal: true,
    };
    let plan_e = plan_step_calls(
        &input,
        &tensors_e,
        &PlanCalls {
            dense_attns: &[call_e],
            ..Default::default()
        },
    )
    .expect("plan dense_attention S=0 phải Ok ở planner");
    assert_eq!(plan_e.dense_attn_ops.len(), 1);
    let mut arena_e = vec![0xFFu8; plan_e.s_step_bytes as usize];
    let out_e_off = plan_e
        .tensors
        .iter()
        .find(|t| t.name == "out")
        .unwrap()
        .offset_bytes as usize;
    let q_e_off = plan_e
        .tensors
        .iter()
        .find(|t| t.name == "q")
        .unwrap()
        .offset_bytes as usize;
    for (i, v) in q_vals.iter().enumerate() {
        let off = q_e_off + i * 4;
        arena_e[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    let bindings_e = [
        TensorBinding {
            name: "q".into(),
            dtype_code: 2,
            shape: vec![2, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "k".into(),
            dtype_code: 2,
            shape: vec![0, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "v".into(),
            dtype_code: 2,
            shape: vec![0, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "out".into(),
            dtype_code: 2,
            shape: vec![2, 2],
            stride: vec![2, 1],
        },
    ];
    // SAFETY: plan_e, bindings_e và arena_e sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result_e = unsafe {
        run_step(
            &plan_e,
            &bindings_e,
            arena_e.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result_e.expect("run_step phải ghi +0 khi S=0 theo offset khi BLAS sẵn sàng");
    // Out toàn +0: cả 4 phần tử f32 đều là +0.0 (bit 0x0000_0000).
    let out_bits: Vec<u32> = arena_e[out_e_off..out_e_off + 16]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_ne_bytes(c))
        .collect();
    assert_eq!(out_bits, [0u32; 4], "S=0: out phải là +0.0");
}

/// Ca 20: plan có một sample (out = sample(logits, 1.0, top_k, 42)) với logits f32 [2,4]
/// và out i64 [2,1]; `run_step` chạy sample theo offset, kiểm callback ở lần chạy có
/// callback, kết quả với top_k 0 và 2, lỗi typed khi C = 0 và kết quả Ok khi R = 0.
fn step_plan_runner_all_sample_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{DispatchError, StepRunOptions, TensorBinding, run_step};
    use mll_backend_cpu::ffi::MLL_E_INDEX;
    use mll_core::plan::{
        KernelPath, PlanCalls, PlanConfig, SampleCallSpec, SampleOperandSpec, SessionPlanInput,
        TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    // Kỳ vọng độc lập (tự triển khai lại SplitMix64 của ref/sample.h:28-36
    // bằng script nháp ngoài repo, rồi softmax tay; KHÔNG suy từ đầu ra
    // kernel): seed 42 cho hai hàng liên tiếp
    //   z1 = 0xbdd732262feb6e95 -> u1 = (z1 >> 11) * 2^-53 = 0.7415648787718233
    //   z2 = 0x28efe333b266f103 -> u2 = (z2 >> 11) * 2^-53 = 0.1599103928769201
    // Mỗi hàng của logits [[1,2,3,4],[5,6,7,8]] ở temperature 1.0 có
    // exp tương đối [0.04978707, 0.13533528, 0.36787944, 1.0], tổng
    // 1.55300179 (cùng mẫu cho cả hai hàng vì hiệu số không đổi).
    // - top_k=0: ngưỡng u*tổng = [1.15165159, 0.24834113]; tổng tích lũy
    //   [0.04978707, 0.18512235, 0.55300179, 1.55300179] vượt ngưỡng lần
    //   đầu tại chỉ số 3 (hàng 0) và 2 (hàng 1) -> [3, 2].
    // - top_k=2: tập giữ là {2, 3} ở cả hai hàng, exp còn
    //   [0, 0, 0.36787944, 1.0], tổng 1.36787944; ngưỡng
    //   [1.01437135, 0.21873814] -> vẫn [3, 2].
    // Biên quyết định rộng (không sát ngưỡng) nên tính float32 của
    // kernel cho cùng kết quả như tính float64 ở trên.
    let logits_opnd = |name: &str, rows: u64, cols: u64| SampleOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    };
    let out_opnd = |name: &str, rows: u64| SampleOperandSpec {
        tensor: name.to_string(),
        rows,
        cols: 1,
        stride0: 1,
        stride1: 1,
        element_size_bytes: 8,
    };
    let make_plan = |top_k: i64| {
        // logits [2,4] elem4 = 32B (def 0, last 1); out [2,1] elem8 = 16B
        // (def 1, last 1) như mẫu plan_sample của planner.
        let tensors = [
            TensorSpec::new("logits", 32, 0, 1),
            TensorSpec::new("out", 16, 1, 1),
        ];
        let call = SampleCallSpec {
            id: "s0".to_string(),
            op_index: 1,
            logits: logits_opnd("logits", 2, 4),
            out: out_opnd("out", 2),
            temperature: 1.0,
            top_k,
            seed: 42,
        };
        let mut config = PlanConfig::train(1 << 20);
        config.declared_alignment = 64;
        config.backend_alignment = 64;
        let input = SessionPlanInput {
            config,
            kernel_path: KernelPath::Ref,
            thread_count: 1,
        };
        plan_step_calls(
            &input,
            &tensors,
            &PlanCalls {
                samples: &[call],
                ..Default::default()
            },
        )
        .expect("plan có sample phải Ok")
    };
    let plan = make_plan(0);
    assert_eq!(plan.sample_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.scale_ops.is_empty()
            && plan.softmax_ops.is_empty()
            && plan.norm_ops.is_empty()
            && plan.reduce_ops.is_empty()
            && plan.embedding_ops.is_empty()
            && plan.masked_fill_ops.is_empty()
            && plan.rope_ops.is_empty()
            && plan.argmax_ops.is_empty()
            && plan.dense_attn_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    // logits = [[1,2,3,4],[5,6,7,8]] phẳng.
    let logits_vals = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let off_of = |p: &mll_core::plan::StepPlan, name: &str| -> usize {
        p.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let fill_arena = |p: &mll_core::plan::StepPlan, buf: &mut [u8]| {
        for (i, v) in logits_vals.iter().enumerate() {
            let off = off_of(p, "logits") + i * 4;
            buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        }
    };
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&plan, &mut arena);
    let bindings = [
        TensorBinding {
            name: "logits".into(),
            dtype_code: 2,
            shape: vec![2, 4],
            stride: vec![4, 1],
        },
        TensorBinding {
            name: "out".into(),
            dtype_code: 5,
            shape: vec![2, 1],
            stride: vec![1, 1],
        },
    ];
    let read_out = |p: &mll_core::plan::StepPlan, buf: &[u8]| read_i64(buf, off_of(p, "out"), 2);
    // Lần chạy có callback: báo hook đúng một lần với đúng tên đích; out i64 phải bằng
    // phép tính độc lập ở đầu test.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy sample theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    assert_eq!(read_out(&plan, &arena), [3, 2]);
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&plan, &mut arena2);
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy sample theo offset khi BLAS sẵn sàng");
    assert_eq!(read_out(&plan, &arena2), [3, 2]);
    // Plan thứ hai top_k = 2, seed 42: cùng kỳ vọng [3, 2] (tập giữ {2, 3} ở cả hai hàng).
    let plan_fk = make_plan(2);
    assert_eq!(plan_fk.sample_ops.len(), 1);
    assert_eq!(plan_fk.sample_ops[0].top_k, 2);
    let mut arena_fk = vec![0xFFu8; plan_fk.s_step_bytes as usize];
    fill_arena(&plan_fk, &mut arena_fk);
    // SAFETY: plan_fk, bindings và arena_fk sống suốt lời gọi; ws null với 0 byte.
    let result_fk = unsafe {
        run_step(
            &plan_fk,
            &bindings,
            arena_fk.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result_fk.expect("run_step phải chạy sample top_k = 2 khi BLAS sẵn sàng");
    assert_eq!(read_out(&plan_fk, &arena_fk), [3, 2]);
    // Case C = 0 (logits [2,0], out [2,1]): planner chấp nhận; kernel trả lỗi typed
    // KernelStatus với MLL_E_INDEX và chẩn đoán D-0401, không panic.
    let tensors_e = [
        TensorSpec::new("logits", 0, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call_e = SampleCallSpec {
        id: "s_empty".to_string(),
        op_index: 1,
        logits: logits_opnd("logits", 2, 0),
        out: out_opnd("out", 2),
        temperature: 1.0,
        top_k: 0,
        seed: 42,
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan_e = plan_step_calls(
        &input,
        &tensors_e,
        &PlanCalls {
            samples: &[call_e],
            ..Default::default()
        },
    )
    .expect("plan sample C=0 phải Ok ở planner");
    assert_eq!(plan_e.sample_ops.len(), 1);
    let mut arena_e = vec![0xFFu8; plan_e.s_step_bytes as usize];
    let bindings_e = [
        TensorBinding {
            name: "logits".into(),
            dtype_code: 2,
            shape: vec![2, 0],
            stride: vec![0, 1],
        },
        TensorBinding {
            name: "out".into(),
            dtype_code: 5,
            shape: vec![2, 1],
            stride: vec![1, 1],
        },
    ];
    // SAFETY: plan_e, bindings_e và arena_e sống suốt lời gọi; ws null với 0 byte.
    let err_e = unsafe {
        run_step(
            &plan_e,
            &bindings_e,
            arena_e.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    }
    .expect_err("sample trên logits C=0 phải trả lỗi typed từ kernel, không panic");
    match err_e {
        DispatchError::KernelStatus {
            status, diagnostic, ..
        } => {
            assert_eq!(status, MLL_E_INDEX, "kernel E_INDEX qua map_status");
            assert_eq!(diagnostic.code().to_string(), "D-0401");
        }
        other => panic!("logits C=0 phải trả KernelStatus{{MLL_E_INDEX}}, được {other:?}"),
    }
    // Kernel trả lỗi trước khi ghi: 16 byte đích vẫn nguyên sentinel.
    let out_e_off = off_of(&plan_e, "out");
    assert_eq!(
        &arena_e[out_e_off..out_e_off + 16],
        &[0xFFu8; 16],
        "kernel chưa ghi khi E_INDEX"
    );
    // Case R = 0 (logits [0,4], out [0,1]): planner chấp nhận; kernel trả Ok vì không có
    // phần tử đầu ra nào cần ghi.
    let tensors_z = [
        TensorSpec::new("logits", 0, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let call_z = SampleCallSpec {
        id: "s_zero_rows".to_string(),
        op_index: 1,
        logits: logits_opnd("logits", 0, 4),
        out: out_opnd("out", 0),
        temperature: 1.0,
        top_k: 0,
        seed: 42,
    };
    let plan_z = plan_step_calls(
        &input,
        &tensors_z,
        &PlanCalls {
            samples: &[call_z],
            ..Default::default()
        },
    )
    .expect("plan sample R=0 phải Ok ở planner");
    assert_eq!(plan_z.sample_ops.len(), 1);
    let mut arena_z = vec![0xFFu8; plan_z.s_step_bytes as usize];
    let bindings_z = [
        TensorBinding {
            name: "logits".into(),
            dtype_code: 2,
            shape: vec![0, 4],
            stride: vec![4, 1],
        },
        TensorBinding {
            name: "out".into(),
            dtype_code: 5,
            shape: vec![0, 1],
            stride: vec![1, 1],
        },
    ];
    // SAFETY: plan_z, bindings_z và arena_z sống suốt lời gọi; ws null với 0 byte.
    let result_z = unsafe {
        run_step(
            &plan_z,
            &bindings_z,
            arena_z.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result_z.expect("run_step phải trả Ok khi R=0 theo offset khi BLAS sẵn sàng");
}

/// Ca 21: plan có một copy tường minh của user op (out = copy(src)) với src và out f32
/// 2x2; `run_step` chạy copy theo offset, kiểm callback và kết quả khớp src từng bit ở cả
/// hai lần chạy, và kết quả Ok khi kích thước 0.
fn step_plan_runner_all_copy_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        CopyCallSpec, CopyOperandSpec, KernelPath, PlanCalls, PlanConfig, SessionPlanInput,
        TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let operand = |name: &str, rows: u64, cols: u64| CopyOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    };
    let make_plan = |rows: u64, cols: u64| {
        // src/out [rows, cols] elem4 (def 0/1, last 1) như mẫu plan_copy của planner.
        let size = rows * cols * 4;
        let tensors = [
            TensorSpec::new("src", size, 0, 1),
            TensorSpec::new("out", size, 1, 1),
        ];
        let call = CopyCallSpec {
            id: "c0".to_string(),
            op_index: 1,
            src: operand("src", rows, cols),
            out: operand("out", rows, cols),
        };
        let mut config = PlanConfig::train(1 << 20);
        config.declared_alignment = 64;
        config.backend_alignment = 64;
        let input = SessionPlanInput {
            config,
            kernel_path: KernelPath::Ref,
            thread_count: 1,
        };
        plan_step_calls(
            &input,
            &tensors,
            &PlanCalls {
                copies: &[call],
                ..Default::default()
            },
        )
        .expect("plan có copy phải Ok")
    };
    let plan = make_plan(2, 2);
    assert_eq!(plan.copy_ops.len(), 1);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.scale_ops.is_empty()
            && plan.softmax_ops.is_empty()
            && plan.norm_ops.is_empty()
            && plan.reduce_ops.is_empty()
            && plan.embedding_ops.is_empty()
            && plan.masked_fill_ops.is_empty()
            && plan.rope_ops.is_empty()
            && plan.argmax_ops.is_empty()
            && plan.dense_attn_ops.is_empty()
            && plan.sample_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    let off_of = |p: &mll_core::plan::StepPlan, name: &str| -> usize {
        p.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    // src = [[1, 2], [3, 4]] phẳng; out giữ sentinel 0xFF.
    let src_vals = [1.0f32, 2.0, 3.0, 4.0];
    let fill_arena = |p: &mll_core::plan::StepPlan, buf: &mut [u8]| {
        for (i, v) in src_vals.iter().enumerate() {
            let off = off_of(p, "src") + i * 4;
            buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        }
        let out_off = off_of(p, "out");
        buf[out_off..out_off + 16].fill(0xFF);
    };
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&plan, &mut arena);
    let bindings = [
        TensorBinding {
            name: "src".into(),
            dtype_code: 2,
            shape: vec![2, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "out".into(),
            dtype_code: 2,
            shape: vec![2, 2],
            stride: vec![2, 1],
        },
    ];
    // Lần chạy có callback: báo hook đúng một lần với đúng tên đích; out phải khớp src
    // từng phần tử và từng bit.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy copy theo offset khi BLAS sẵn sàng");
    assert_eq!(seen, [(1u32, "out".to_string())]);
    assert_eq!(
        read_f32(&arena, off_of(&plan, "out"), 4),
        [1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        &arena[off_of(&plan, "out")..off_of(&plan, "out") + 16],
        &arena[off_of(&plan, "src")..off_of(&plan, "src") + 16],
        "out phải khớp src từng bit"
    );
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&plan, &mut arena2);
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy copy theo offset khi BLAS sẵn sàng");
    assert_eq!(
        read_f32(&arena2, off_of(&plan, "out"), 4),
        [1.0, 2.0, 3.0, 4.0]
    );
    assert_eq!(
        &arena2[off_of(&plan, "out")..off_of(&plan, "out") + 16],
        &arena2[off_of(&plan, "src")..off_of(&plan, "src") + 16],
        "out phải khớp src từng bit (không snapshot)"
    );
    // Case zero-size src/out [0, 2]: planner chấp nhận; kernel trả Ok vì numel(out) == 0,
    // không đọc và không ghi phần tử nào.
    let plan_z = make_plan(0, 2);
    assert_eq!(plan_z.copy_ops.len(), 1);
    let mut arena_z = vec![0xFFu8; plan_z.s_step_bytes as usize];
    let bindings_z = [
        TensorBinding {
            name: "src".into(),
            dtype_code: 2,
            shape: vec![0, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "out".into(),
            dtype_code: 2,
            shape: vec![0, 2],
            stride: vec![2, 1],
        },
    ];
    // SAFETY: plan_z, bindings_z và arena_z sống suốt lời gọi; ws null với 0 byte.
    let result_z = unsafe {
        run_step(
            &plan_z,
            &bindings_z,
            arena_z.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result_z.expect("run_step phải trả Ok khi zero-size theo offset khi BLAS sẵn sàng");
}

/// Ca 22: plan có một topk pair-dest `(values, indices) = topk(x, 2)` với x f32 [2, 4],
/// values f32 [2, 2] và indices i64 [2, 2]; `run_step` chạy topk theo offset, kiểm hook
/// hai lần với cùng op_index, kết quả ở KernelPath::Ref và KernelPath::Fast, và kết quả
/// Ok khi k = 0.
fn step_plan_runner_all_topk_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, run_step};
    use mll_core::plan::{
        KernelPath, PlanCalls, PlanConfig, SessionPlanInput, TensorSpec, TopkCallSpec,
        TopkOperandSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    let operand = |name: &str, rows: u64, cols: u64, elem: u64| TopkOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    };
    let make_plan = |path: KernelPath, k: i64| {
        // x [2, 4] elem4 (32B, def 0 last 1); values [2, k] elem4 và indices [2, k] elem8
        // (def 1 last 1) như mẫu plan_topk của planner; k = 0 cho size 0 hợp lệ.
        let tensors = [
            TensorSpec::new("x", 32, 0, 1),
            TensorSpec::new("values", 2 * (k as u64) * 4, 1, 1),
            TensorSpec::new("indices", 2 * (k as u64) * 8, 1, 1),
        ];
        let call = TopkCallSpec {
            id: "tk0".to_string(),
            op_index: 1,
            x: operand("x", 2, 4, 4),
            values: operand("values", 2, k as u64, 4),
            indices: operand("indices", 2, k as u64, 8),
            k,
        };
        let mut config = PlanConfig::train(1 << 20);
        config.declared_alignment = 64;
        config.backend_alignment = 64;
        let input = SessionPlanInput {
            config,
            kernel_path: path,
            thread_count: 1,
        };
        plan_step_calls(
            &input,
            &tensors,
            &PlanCalls {
                topks: &[call],
                ..Default::default()
            },
        )
        .expect("plan có topk phải Ok")
    };
    let plan = make_plan(KernelPath::Ref, 2);
    assert_eq!(plan.topk_ops.len(), 1);
    assert_eq!(plan.topk_ops[0].k, 2);
    assert!(
        plan.binary_ops.is_empty()
            && plan.unary_ops.is_empty()
            && plan.compare_ops.is_empty()
            && plan.cast_ops.is_empty()
            && plan.scale_ops.is_empty()
            && plan.softmax_ops.is_empty()
            && plan.norm_ops.is_empty()
            && plan.reduce_ops.is_empty()
            && plan.embedding_ops.is_empty()
            && plan.masked_fill_ops.is_empty()
            && plan.rope_ops.is_empty()
            && plan.argmax_ops.is_empty()
            && plan.dense_attn_ops.is_empty()
            && plan.sample_ops.is_empty()
            && plan.copy_ops.is_empty()
            && plan.matmuls.is_empty()
    );
    let off_of = |p: &mll_core::plan::StepPlan, name: &str| -> usize {
        p.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    // x = [[1, 2, 3, 4], [5, 6, 7, 8]] phẳng; values và indices giữ sentinel 0xFF (16B và 32B).
    let x_vals = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let fill_arena = |p: &mll_core::plan::StepPlan, buf: &mut [u8]| {
        for (i, v) in x_vals.iter().enumerate() {
            let off = off_of(p, "x") + i * 4;
            buf[off..off + 4].copy_from_slice(&v.to_ne_bytes());
        }
        let values_off = off_of(p, "values");
        buf[values_off..values_off + 16].fill(0xFF);
        let indices_off = off_of(p, "indices");
        buf[indices_off..indices_off + 32].fill(0xFF);
    };
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&plan, &mut arena);
    let bindings = [
        TensorBinding {
            name: "x".into(),
            dtype_code: 2,
            shape: vec![2, 4],
            stride: vec![4, 1],
        },
        TensorBinding {
            name: "values".into(),
            dtype_code: 2,
            shape: vec![2, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "indices".into(),
            dtype_code: 5,
            shape: vec![2, 2],
            stride: vec![2, 1],
        },
    ];
    // Lần chạy có callback: hook báo HAI lần với cùng op_index, lần lượt tên values rồi
    // indices (thứ tự pair-dest). Hàng tăng dần [1,2,3,4] / [5,6,7,8] với k = 2: values
    // [[4,3],[8,7]], indices [[3,2],[3,2]].
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: None,
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte để
    // runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy topk theo offset khi BLAS sẵn sàng");
    assert_eq!(
        seen,
        [(1u32, "values".to_string()), (1u32, "indices".to_string())]
    );
    assert_eq!(
        read_f32(&arena, off_of(&plan, "values"), 4),
        [4.0, 3.0, 8.0, 7.0]
    );
    assert_eq!(read_i64(&arena, off_of(&plan, "indices"), 4), [3, 2, 3, 2]);
    // Lần chạy không callback: chạy lại trên arena mới phải cho cùng kết quả (Ref).
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&plan, &mut arena2);
    // SAFETY: như lần chạy trên; arena2 và bindings sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result2.expect("run_step phải chạy topk theo offset khi BLAS sẵn sàng");
    assert_eq!(
        read_f32(&arena2, off_of(&plan, "values"), 4),
        [4.0, 3.0, 8.0, 7.0]
    );
    assert_eq!(read_i64(&arena2, off_of(&plan, "indices"), 4), [3, 2, 3, 2]);
    // Lượt thứ hai với plan KernelPath::Fast, cùng kỳ vọng.
    let plan_fast = make_plan(KernelPath::Fast, 2);
    let mut arena_fast = vec![0xFFu8; plan_fast.s_step_bytes as usize];
    fill_arena(&plan_fast, &mut arena_fast);
    // SAFETY: plan_fast, bindings và arena_fast sống suốt lời gọi; ws null với 0 byte.
    let result_fast = unsafe {
        run_step(
            &plan_fast,
            &bindings,
            arena_fast.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result_fast.expect("run_step phải chạy topk (Fast) khi BLAS sẵn sàng");
    assert_eq!(
        read_f32(&arena_fast, off_of(&plan_fast, "values"), 4),
        [4.0, 3.0, 8.0, 7.0]
    );
    assert_eq!(
        read_i64(&arena_fast, off_of(&plan_fast, "indices"), 4),
        [3, 2, 3, 2]
    );
    // Case k = 0: values và indices [2, 0] có size 0; planner chấp nhận và kernel trả Ok.
    let plan_z = make_plan(KernelPath::Ref, 0);
    assert_eq!(plan_z.topk_ops.len(), 1);
    assert_eq!(plan_z.topk_ops[0].k, 0);
    let mut arena_z = vec![0xFFu8; plan_z.s_step_bytes as usize];
    let bindings_z = [
        TensorBinding {
            name: "x".into(),
            dtype_code: 2,
            shape: vec![2, 4],
            stride: vec![4, 1],
        },
        TensorBinding {
            name: "values".into(),
            dtype_code: 2,
            shape: vec![2, 0],
            stride: vec![0, 1],
        },
        TensorBinding {
            name: "indices".into(),
            dtype_code: 5,
            shape: vec![2, 0],
            stride: vec![0, 1],
        },
    ];
    // SAFETY: plan_z, bindings_z và arena_z sống suốt lời gọi; ws null với 0 byte.
    let result_z = unsafe {
        run_step(
            &plan_z,
            &bindings_z,
            arena_z.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result_z.expect("run_step phải trả Ok khi k = 0 theo offset khi BLAS sẵn sàng");
}

/// Ca 23: plan có paged_kv_write (op_index 1) rồi paged_attention (op_index 2); `run_step`
/// ghi K, V vào pool thật qua kv_write, chạy attention theo offset, kiểm hook với tên tổng
/// hợp kv_cache và out, kết quả out == V đã ghi, và lỗi typed P = 0 khi page_tokens bị
/// phóng to.
fn step_plan_runner_all_paged_executes_and_refused_typed_elsewhere() {
    use mll_backend_cpu::dispatch::{DispatchError, StepRunOptions, TensorBinding, run_step};
    use mll_backend_cpu::paged_pool::PoolMemory;
    use mll_core::plan::{
        KernelPath, PagedAttnCallSpec, PagedKvWriteCallSpec, PagedOperandSpec, PlanCalls,
        PlanConfig, SessionPlanInput, TensorSpec, plan_step_calls,
    };
    use std::ffi::c_void;
    // Kv_write: k_new = [[1,2]], v_new = [[3,4]] (f32 [1,2], Ntok=1, Hkv=1), block_table i32
    // [1,2] = [[0,-1]] (trang 0; mục -1 ở vị trí 1 không được đọc vì tok_pos=0/ctx_len=1 chỉ
    // chạm slot đầu), tok_seq = [0], tok_pos = [0]. Attn: q = [[1,0]] f32 [1,2] (N=1, Hq=1,
    // D=2), out [1,2], cùng binding block_table/tok_seq arena (planner cho phép: cả hai tensor
    // sống ở cả op_index 1 và 2 — def=0, last=2), ctx_len = [1], scale = 1.0, Hq=Hkv=1, T=2.
    let paged_operand = |name: &str, rows: u64, cols: u64, elem: u64| PagedOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    };
    let kv_write_call = || PagedKvWriteCallSpec {
        id: "pkw0".to_string(),
        op_index: 1,
        k_new: paged_operand("k_new", 1, 2, 4),
        v_new: paged_operand("v_new", 1, 2, 4),
        block_table: paged_operand("block_table", 1, 2, 4),
        tok_seq: paged_operand("tok_seq", 1, 1, 4),
        tok_pos: paged_operand("tok_pos", 1, 1, 4),
        h_kv: 1,
        page_tokens: 2,
    };
    let attn_call = || PagedAttnCallSpec {
        id: "pa0".to_string(),
        op_index: 2,
        q: paged_operand("q", 1, 2, 4),
        out: paged_operand("out", 1, 2, 4),
        block_table: paged_operand("block_table", 1, 2, 4),
        tok_seq: paged_operand("tok_seq", 1, 1, 4),
        ctx_len: paged_operand("ctx_len", 1, 1, 4),
        scale: 1.0,
        h_q: 1,
        h_kv: 1,
        page_tokens: 2,
    };
    let make_plan = |with_attn: bool| {
        let shared_last = if with_attn { 2 } else { 1 };
        let mut tensors = vec![
            TensorSpec::new("k_new", 8, 0, 1),
            TensorSpec::new("v_new", 8, 0, 1),
            TensorSpec::new("block_table", 8, 0, shared_last),
            TensorSpec::new("tok_seq", 4, 0, shared_last),
            TensorSpec::new("tok_pos", 4, 0, 1),
        ];
        if with_attn {
            tensors.push(TensorSpec::new("q", 8, 0, 2));
            tensors.push(TensorSpec::new("out", 8, 2, 2));
            tensors.push(TensorSpec::new("ctx_len", 4, 0, 2));
        }
        let mut config = PlanConfig::train(1 << 20);
        config.declared_alignment = 64;
        config.backend_alignment = 64;
        let input = SessionPlanInput {
            config,
            kernel_path: KernelPath::Ref,
            thread_count: 1,
        };
        let attns = if with_attn {
            vec![attn_call()]
        } else {
            Vec::new()
        };
        plan_step_calls(
            &input,
            &tensors,
            &PlanCalls {
                attns: &attns,
                kv_writes: &[kv_write_call()],
                ..Default::default()
            },
        )
        .expect("plan paged phải Ok")
    };
    let plan = make_plan(true);
    assert_eq!(plan.paged_attn_ops.len(), 1);
    assert_eq!(plan.paged_kv_write_ops.len(), 1);
    assert_eq!(plan.paged_kv_write_ops[0].op_index, 1);
    assert_eq!(plan.paged_attn_ops[0].op_index, 2);
    // Plan chỉ có kv_write (không attn): planner vẫn cho đúng một paged_kv_write.
    let plan_kv_only = make_plan(false);
    assert!(plan_kv_only.paged_attn_ops.is_empty());
    assert_eq!(plan_kv_only.paged_kv_write_ops.len(), 1);
    let offset_of = |plan: &mll_core::plan::StepPlan, name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let fill_arena = |plan: &mll_core::plan::StepPlan, buf: &mut [u8]| {
        let write_f32 = |buf: &mut [u8], name: &str, vals: &[f32]| {
            let off = offset_of(plan, name);
            for (i, v) in vals.iter().enumerate() {
                buf[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
        };
        let write_i32 = |buf: &mut [u8], name: &str, vals: &[i32]| {
            let off = offset_of(plan, name);
            for (i, v) in vals.iter().enumerate() {
                buf[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
            }
        };
        write_f32(buf, "k_new", &[1.0, 2.0]);
        write_f32(buf, "v_new", &[3.0, 4.0]);
        write_i32(buf, "block_table", &[0, -1]);
        write_i32(buf, "tok_seq", &[0]);
        write_i32(buf, "tok_pos", &[0]);
        if plan.tensors.iter().any(|t| t.name == "q") {
            write_f32(buf, "q", &[1.0, 0.0]);
            write_i32(buf, "ctx_len", &[1]);
        }
        // out không được điền ở đây: nó là đích của attn ở op_index 2 (offset có thể dùng
        // chung với tensor chết trước đó); arena khởi tạo bằng 0xFF nên out bắt đầu ở sentinel.
    };
    let bindings = [
        TensorBinding {
            name: "k_new".into(),
            dtype_code: 2,
            shape: vec![1, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "v_new".into(),
            dtype_code: 2,
            shape: vec![1, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "q".into(),
            dtype_code: 2,
            shape: vec![1, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "out".into(),
            dtype_code: 2,
            shape: vec![1, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "block_table".into(),
            dtype_code: 6,
            shape: vec![1, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "tok_seq".into(),
            dtype_code: 6,
            shape: vec![1, 1],
            stride: vec![1, 1],
        },
        TensorBinding {
            name: "tok_pos".into(),
            dtype_code: 6,
            shape: vec![1, 1],
            stride: vec![1, 1],
        },
        TensorBinding {
            name: "ctx_len".into(),
            dtype_code: 6,
            shape: vec![1, 1],
            stride: vec![1, 1],
        },
    ];
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&plan, &mut arena);
    let out_off = offset_of(&plan, "out");
    // Pool thật cho phần chạy: PoolMemory::create(4096) — view 0 phủ cả file (4096 byte, bội
    // trang tối thiểu). Với T = 2, Hkv = 1, D = 2, elem = 4 một trang vật lý = 2*T*Hkv*D*elem
    // = 32 byte nên P = 4096/32 = 128 trang (>= 2 như yêu cầu ca này).
    let pool = PoolMemory::create(4096).expect("PoolMemory::create(4096) phải Ok");
    let (pool_base, pool_len) = {
        let view0 = &pool.views()[0];
        (view0.vaddr, view0.len)
    };
    assert_eq!(pool_len, 4096, "view 0 mặc định phủ cả file pool");
    // Forbidden gồm CẢ arena lẫn khoảng pool: kv_cache dựng trên stack của runner không được
    // bị từ chối oan chỉ vì dữ liệu của nó nằm trong pool; chạy thành công dưới đây là bằng
    // chứng đó.
    let forbidden = [
        (arena.as_ptr() as usize, arena.len()),
        (pool_base, pool_len),
    ];
    // Lần chạy có callback: hook báo đúng hai lần, một lần cho kv_write với tên tổng hợp
    // kv_cache và một lần cho attn với tên out.
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let opts = StepRunOptions {
        pool: Some(&pool),
        thread_pool: None,
        on_op_done: Some(&mut record as &mut dyn FnMut(u32, &str)),
    };
    // SAFETY: plan, bindings, arena và pool sống suốt lời gọi; forbidden mô tả đúng hai vùng
    // đang sống; ws null với 0 byte để runner tự cấp scratch.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &forbidden,
            std::ptr::null_mut(),
            0,
            opts,
        )
    };
    result.expect("run_step phải chạy kv_write + attn khi BLAS sẵn sàng");
    assert_eq!(
        seen,
        [(1u32, "kv_cache".to_string()), (2u32, "out".to_string())],
        "snapshot: kv_write một lần với tên tổng hợp kv_cache, attn một lần với tên out"
    );
    // ctx_len = 1: softmax một phần tử nên out == V của token đã ghi.
    assert_eq!(read_f32(&arena, out_off, 2), [3.0, 4.0]);
    // Kv_write ghi thẳng vào pool thật: trang 0, K slot 0 ở byte 0.. (phần tử 0, 1), V slot 0
    // ở phần tử T*D = 4 (byte 16..20).
    let pool_ptr = pool
        .view_ptr(&pool.views()[0])
        .expect("view 0 của pool còn sống") as *const f32;
    // SAFETY: pool còn sống suốt hàm và view 0 dài 4096 byte, đủ cho các phần tử 0..6 đọc ở
    // đây.
    let pool_f32 = |elem: usize| unsafe { pool_ptr.add(elem).read() };
    assert_eq!(
        [pool_f32(0), pool_f32(1)],
        [1.0, 2.0],
        "K đã ghi vào pool trang 0 slot 0"
    );
    assert_eq!(
        [pool_f32(4), pool_f32(5)],
        [3.0, 4.0],
        "V đã ghi vào pool trang 0 slot 0"
    );
    // Runner không dùng callback: arena mới, cùng kỳ vọng.
    let mut arena2 = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&plan, &mut arena2);
    let forbidden2 = [
        (arena2.as_ptr() as usize, arena2.len()),
        (pool_base, pool_len),
    ];
    let opts2 = StepRunOptions {
        pool: Some(&pool),
        ..StepRunOptions::default()
    };
    // SAFETY: như lần chạy trên; arena2, bindings và pool sống suốt lời gọi.
    let result2 = unsafe {
        run_step(
            &plan,
            &bindings,
            arena2.as_mut_ptr() as *mut c_void,
            &forbidden2,
            std::ptr::null_mut(),
            0,
            opts2,
        )
    };
    result2.expect("run_step phải chạy kv_write + attn khi BLAS sẵn sàng");
    assert_eq!(read_f32(&arena2, out_off, 2), [3.0, 4.0]);
    // Case pool quá nhỏ theo cách tính P: page_tokens bị phóng lên 1_000_000 trên bản sao plan
    // (mọi thứ khác giữ nguyên) nên một trang cần 2*1000000*1*2*4 = 16_000_000 byte > view
    // 4096 byte và P tính được = 0. Runner phải trả typed error (không panic) và kernel không
    // chạy (byte tại offset out giữ nguyên bản chụp trước lần chạy).
    let mut plan_big = plan.clone();
    plan_big.paged_attn_ops[0].page_tokens = 1_000_000;
    plan_big.paged_kv_write_ops[0].page_tokens = 1_000_000;
    let mut arena_big = vec![0xFFu8; plan.s_step_bytes as usize];
    fill_arena(&plan_big, &mut arena_big);
    let arena_big_before = arena_big.clone();
    let opts_big = StepRunOptions {
        pool: Some(&pool),
        ..StepRunOptions::default()
    };
    // SAFETY: plan_big, bindings, arena_big và pool sống suốt lời gọi; forbidden rỗng; ws
    // null với 0 byte để runner tự cấp scratch.
    let err_big = unsafe {
        run_step(
            &plan_big,
            &bindings,
            arena_big.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            opts_big,
        )
    }
    .expect_err("P = 0 phải là typed error, không panic");
    assert!(
        matches!(
            &err_big,
            DispatchError::DescriptorInsideArena { detail } if detail.contains("P=0")
        ),
        "{err_big:?}"
    );
    assert_eq!(
        arena_big[out_off..out_off + 8],
        arena_big_before[out_off..out_off + 8],
        "kernel không chạy khi P = 0 (byte tại offset out giữ nguyên bản chụp trước lần chạy)"
    );
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic không rõ thông điệp".to_string()
    }
}

/// Descriptor C-contiguous cho `dispatch_*_checked`: dtype `code`, hạng = len(shape).
fn ce_desc(
    ptr: *mut std::ffi::c_void,
    code: i32,
    shape: &[i64],
) -> mll_backend_cpu::ffi::MllTensor {
    let mut dims = [0i64; 8];
    let mut strides = [0i64; 8];
    let mut acc = 1i64;
    for (i, &d) in shape.iter().enumerate().rev() {
        dims[i] = d;
        strides[i] = acc;
        acc *= d;
    }
    mll_backend_cpu::ffi::MllTensor {
        data: ptr,
        dtype: code,
        ndim: shape.len() as i32,
        shape: dims,
        stride: strides,
    }
}

/// Plan một `cross_entropy` (logits f32 [2,3], target i64 [2] -> loss f32 0-D) trên đường kernel
/// `fast` (true: Fast, false: Ref). Byte: logits 24, target 16 (biểu diễn [2,1] elem 8), loss 4.
fn ce_runner_plan(fast: bool) -> mll_core::plan::StepPlan {
    use mll_core::plan::planner::{
        CrossEntropyCallSpec, CrossEntropyOperandSpec, PlanCalls, plan_step_calls,
    };
    use mll_core::plan::{KernelPath, PlanConfig, SessionPlanInput, TensorSpec};
    let opnd = |name: &str, rows: u64, cols: u64, elem: u64| CrossEntropyOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    };
    let call = CrossEntropyCallSpec {
        id: "ce1".to_string(),
        op_index: 1,
        logits: opnd("logits", 2, 3, 4),
        target: opnd("target", 2, 1, 8),
        out: opnd("loss", 1, 1, 4),
    };
    let tensors = [
        TensorSpec::new("logits", 24, 0, 1),
        TensorSpec::new("target", 16, 0, 1),
        TensorSpec::new("loss", 4, 1, 1),
    ];
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: if fast {
            KernelPath::Fast
        } else {
            KernelPath::Ref
        },
        thread_count: 1,
    };
    plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            cross_entropies: &[call],
            ..Default::default()
        },
    )
    .expect("plan cross_entropy phải Ok")
}

/// Bindings của ca cross_entropy: logits f32 [2,3], target i64 [2] (mã 5), loss f32 0-D.
fn ce_runner_bindings() -> Vec<mll_backend_cpu::dispatch::TensorBinding> {
    use mll_backend_cpu::dispatch::TensorBinding;
    vec![
        TensorBinding {
            name: "logits".into(),
            dtype_code: 2,
            shape: vec![2, 3],
            stride: vec![3, 1],
        },
        TensorBinding {
            name: "target".into(),
            dtype_code: 5,
            shape: vec![2],
            stride: vec![1],
        },
        TensorBinding {
            name: "loss".into(),
            dtype_code: 2,
            shape: vec![],
            stride: vec![],
        },
    ]
}

/// Ghi logits f32 và target i64 vào arena theo offset của plan; loss giữ sentinel.
fn ce_runner_fill(
    plan: &mll_core::plan::StepPlan,
    arena: &mut [u8],
    logits: &[f32],
    target: &[i64],
) {
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .expect("thiếu tensor")
            .offset_bytes as usize
    };
    for (i, v) in logits.iter().enumerate() {
        let off = offset_of("logits") + i * 4;
        arena[off..off + 4].copy_from_slice(&v.to_ne_bytes());
    }
    for (i, v) in target.iter().enumerate() {
        let off = offset_of("target") + i * 8;
        arena[off..off + 8].copy_from_slice(&v.to_ne_bytes());
    }
}

fn ce_runner_loss_bytes(plan: &mll_core::plan::StepPlan, arena: &[u8]) -> Vec<u8> {
    let off = plan
        .tensors
        .iter()
        .find(|t| t.name == "loss")
        .expect("thiếu loss")
        .offset_bytes as usize;
    arena[off..off + 4].to_vec()
}

/// Đợt 6a: `run_step` chạy `cross_entropy` trùng bit với `dispatch_cross_entropy_checked` trên
/// cùng đường kernel (ref và fast). Logits [[1,0,-1],[2,0.5,0.25]], target [2,0]. Không dung
/// sai vì cùng kernel và cùng đầu vào: so byte.
fn step_plan_runner_cross_entropy_matches_dispatch_bitwise() {
    use mll_backend_cpu::dispatch::{StepRunOptions, dispatch_cross_entropy_checked, run_step};
    use mll_core::plan::KernelPath;
    use std::ffi::c_void;
    let logits = [1.0f32, 0.0, -1.0, 2.0, 0.5, 0.25];
    let target = [2i64, 0];
    for fast in [false, true] {
        let lane = if fast { "fast" } else { "ref" };
        let plan = ce_runner_plan(fast);
        assert_eq!(
            plan.cross_entropy_ops.len(),
            1,
            "[{lane}] plan phải có một cross_entropy"
        );
        let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
        ce_runner_fill(&plan, &mut arena, &logits, &target);
        let bindings = ce_runner_bindings();
        // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte (cross_entropy
        // không cần workspace).
        unsafe {
            run_step(
                &plan,
                &bindings,
                arena.as_mut_ptr() as *mut c_void,
                &[],
                std::ptr::null_mut(),
                0,
                StepRunOptions::default(),
            )
        }
        .unwrap_or_else(|e| panic!("[{lane}] run_step cross_entropy phải Ok: {e:?}"));
        let via_runner = ce_runner_loss_bytes(&plan, &arena);

        // Tham chiếu: dispatch trực tiếp trên buffer riêng, cùng đường kernel.
        let mut lg = logits.to_vec();
        let mut tg = target.to_vec();
        let mut loss = [0f32; 1];
        let kernel = if fast {
            KernelPath::Fast
        } else {
            KernelPath::Ref
        };
        let d_out = ce_desc(loss.as_mut_ptr() as *mut c_void, 2, &[]);
        let d_lg = ce_desc(lg.as_mut_ptr() as *mut c_void, 2, &[2, 3]);
        let d_tg = ce_desc(tg.as_mut_ptr() as *mut c_void, 5, &[2]);
        // SAFETY: ba buffer sống suốt lời gọi và rời nhau; ws null với 0 byte.
        unsafe {
            dispatch_cross_entropy_checked(
                &d_out,
                &d_lg,
                &d_tg,
                kernel,
                &[],
                std::ptr::null_mut(),
                0,
            )
        }
        .unwrap_or_else(|e| panic!("[{lane}] dispatch_cross_entropy_checked phải Ok: {e:?}"));
        assert_eq!(
            via_runner,
            loss[0].to_ne_bytes().to_vec(),
            "[{lane}] run_step phải trùng bit với dispatch_cross_entropy_checked"
        );
    }
}

/// Đợt 6a: nhãn ngoài [0, C) với C = 3 là lỗi INDEX: `run_step` trả KernelStatus{MLL_E_INDEX}
/// với chẩn đoán D-0401 và không ghi loss (sentinel 0xFF còn nguyên). Thử nhãn = C và nhãn = -1.
fn step_plan_runner_cross_entropy_out_of_domain_label_is_index() {
    use mll_backend_cpu::dispatch::{DispatchError, StepRunOptions, run_step};
    use mll_backend_cpu::ffi::MLL_E_INDEX;
    use std::ffi::c_void;
    let logits = [1.0f32, 0.0, -1.0, 2.0, 0.5, 0.25];
    let plan = ce_runner_plan(false);
    for bad in [[3i64, 0], [-1i64, 1]] {
        let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
        ce_runner_fill(&plan, &mut arena, &logits, &bad);
        let bindings = ce_runner_bindings();
        // SAFETY: plan, bindings và arena sống suốt lời gọi; ws null với 0 byte.
        let err = unsafe {
            run_step(
                &plan,
                &bindings,
                arena.as_mut_ptr() as *mut c_void,
                &[],
                std::ptr::null_mut(),
                0,
                StepRunOptions::default(),
            )
        }
        .expect_err("nhãn ngoài miền phải trả lỗi typed, không panic");
        match err {
            DispatchError::KernelStatus {
                status, diagnostic, ..
            } => {
                assert_eq!(
                    status, MLL_E_INDEX,
                    "nhãn {bad:?}: kernel E_INDEX qua map_status"
                );
                assert_eq!(diagnostic.code().to_string(), "D-0401");
            }
            other => panic!("nhãn {bad:?} phải trả KernelStatus{{MLL_E_INDEX}}, được {other:?}"),
        }
        assert_eq!(
            ce_runner_loss_bytes(&plan, &arena),
            vec![0xFFu8; 4],
            "kernel chưa ghi loss khi E_INDEX"
        );
    }
}

/// Số token của ca paged (lớn để scratch floor đáng kể).
const C2_TOKENS: u64 = 140_000;

/// Plan của ca paged: một `paged_kv_write` (1 token) rồi một `paged_attention` (`n` token), D = 4.
fn c2_plan(n: u64) -> mll_core::plan::StepPlan {
    use mll_core::plan::{
        KernelPath, PagedAttnCallSpec, PagedKvWriteCallSpec, PagedOperandSpec, PlanCalls,
        PlanConfig, SessionPlanInput, TensorSpec, plan_step_calls,
    };

    const D: u64 = 4;
    let spec = |name: &str, rows: u64, cols: u64| PagedOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    };
    let kv_write = PagedKvWriteCallSpec {
        id: "pkw0".to_string(),
        op_index: 1,
        k_new: spec("k_new", 1, D),
        v_new: spec("v_new", 1, D),
        block_table: spec("block_table", 1, 2),
        tok_seq: spec("tok_seq_w", 1, 1),
        tok_pos: spec("tok_pos", 1, 1),
        h_kv: 1,
        page_tokens: 2,
    };
    let attn = PagedAttnCallSpec {
        id: "pa0".to_string(),
        op_index: 2,
        q: spec("q", n, D),
        out: spec("out", n, D),
        block_table: spec("block_table", 1, 2),
        tok_seq: spec("tok_seq", n, 1),
        ctx_len: spec("ctx_len", n, 1),
        scale: 1.0,
        h_q: 1,
        h_kv: 1,
        page_tokens: 2,
    };
    let tensors = vec![
        TensorSpec::new("k_new", 4 * D, 0, 1),
        TensorSpec::new("v_new", 4 * D, 0, 1),
        TensorSpec::new("block_table", 8, 0, 2),
        TensorSpec::new("tok_seq_w", 4, 0, 1),
        TensorSpec::new("tok_pos", 4, 0, 1),
        TensorSpec::new("q", 4 * n * D, 0, 2),
        TensorSpec::new("out", 4 * n * D, 2, 2),
        TensorSpec::new("tok_seq", 4 * n, 0, 2),
        TensorSpec::new("ctx_len", 4 * n, 0, 2),
    ];
    let mut config = PlanConfig::train(1 << 26);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            attns: &[attn],
            kv_writes: &[kv_write],
            ..Default::default()
        },
    )
    .expect("plan paged phải Ok")
}

/// Một lần chạy paged (kv_write rồi attn) với `C2_TOKENS` token. `dup` thêm một
/// binding thứ hai tên `tok_seq` [1,1]: None không thêm, Some(false) đặt SAU bản đúng [N,1],
/// Some(true) đặt TRƯỚC. Trả (scratch floor, kết quả run_step, arena, offset của out).
fn c2_paged_run(dup: Option<bool>) -> (usize, Result<(), DispatchError>, Vec<u8>, usize) {
    use mll_backend_cpu::paged_pool::PoolMemory;
    use std::ffi::c_void;

    let n = C2_TOKENS;
    let plan = c2_plan(n);
    let offset_of = |name: &str| -> usize {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .expect("tensor có trong plan")
            .offset_bytes as usize
    };
    let put_f32 = |buf: &mut [u8], off: usize, vals: &[f32]| {
        for (i, v) in vals.iter().enumerate() {
            buf[off + 4 * i..off + 4 * i + 4].copy_from_slice(&v.to_ne_bytes());
        }
    };
    let put_i32 = |buf: &mut [u8], off: usize, vals: &[i32]| {
        for (i, v) in vals.iter().enumerate() {
            buf[off + 4 * i..off + 4 * i + 4].copy_from_slice(&v.to_ne_bytes());
        }
    };
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    put_f32(&mut arena, offset_of("k_new"), &[1.0, 2.0, 3.0, 4.0]);
    put_f32(&mut arena, offset_of("v_new"), &[5.0, 6.0, 7.0, 8.0]);
    put_i32(&mut arena, offset_of("block_table"), &[0, -1]);
    put_i32(&mut arena, offset_of("tok_seq_w"), &[0]);
    put_i32(&mut arena, offset_of("tok_pos"), &[0]);
    let q_vals: Vec<f32> = (0..n).flat_map(|_| [1.0f32, 0.0, 0.0, 0.0]).collect();
    put_f32(&mut arena, offset_of("q"), &q_vals);
    put_i32(&mut arena, offset_of("tok_seq"), &vec![0i32; n as usize]);
    put_i32(&mut arena, offset_of("ctx_len"), &vec![1i32; n as usize]);
    let out_off = offset_of("out");

    // Pool thật: view 0 phủ cả file pool 4096 byte, như các ca paged khác của file này.
    let pool = PoolMemory::create(4096).expect("PoolMemory::create(4096) phải Ok");
    let (pool_base, pool_len) = {
        let view0 = &pool.views()[0];
        (view0.vaddr, view0.len)
    };
    let forbidden = [
        (arena.as_ptr() as usize, arena.len()),
        (pool_base, pool_len),
    ];
    let bind = |name: &str, dtype_code: i32, shape: Vec<i64>, stride: Vec<i64>| TensorBinding {
        name: name.into(),
        dtype_code,
        shape,
        stride,
    };
    let ni = n as i64;
    let mut bindings = vec![
        bind("k_new", 2, vec![1, 4], vec![4, 1]),
        bind("v_new", 2, vec![1, 4], vec![4, 1]),
        bind("block_table", 6, vec![1, 2], vec![2, 1]),
        bind("tok_seq_w", 6, vec![1, 1], vec![1, 1]),
        bind("tok_pos", 6, vec![1, 1], vec![1, 1]),
        bind("q", 2, vec![ni, 4], vec![4, 1]),
        bind("out", 2, vec![ni, 4], vec![4, 1]),
        bind("tok_seq", 6, vec![ni, 1], vec![1, 1]),
        bind("ctx_len", 6, vec![ni, 1], vec![1, 1]),
    ];
    match dup {
        Some(false) => bindings.push(bind("tok_seq", 6, vec![1, 1], vec![1, 1])),
        Some(true) => bindings.insert(0, bind("tok_seq", 6, vec![1, 1], vec![1, 1])),
        None => {}
    }
    let step_base = arena.as_mut_ptr() as *mut c_void;
    // SAFETY: arena dài s_step_bytes và sống tới hết hàm; pool sống suốt lời gọi.
    let floor = unsafe { run_step_scratch_bytes(&plan, &bindings, step_base, Some(&pool)) };
    // SAFETY: như trên; ws null để runner tự cấp đúng sàn của nó.
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            step_base,
            &forbidden,
            std::ptr::null_mut(),
            0,
            StepRunOptions {
                pool: Some(&pool),
                ..Default::default()
            },
        )
    };
    (floor, result, arena, out_off)
}

/// Hai binding cùng tên `tok_seq`. Bản trùng đặt SAU bản đúng không được làm
/// scratch floor và run_step lệch nhau: floor bằng khi không có bản trùng, run Ok với ws null, và
/// out bằng V của token 0 ở mọi hàng. Bản trùng đặt TRƯỚC thì được lấy trước (first-wins), binding
/// 1 phần tử không phủ được plan, nên run_step từ chối DescriptorInsideArena như cũ.
fn step_plan_runner_duplicate_tok_seq_binding_first_wins() {
    let (floor_plain, plain, arena_plain, out_off) = c2_paged_run(None);
    plain.expect("không có bản trùng: run_step phải Ok");
    let (floor_after, after, arena_after, _) = c2_paged_run(Some(false));
    assert_eq!(
        floor_after, floor_plain,
        "scratch floor với bản trùng sau bản đúng phải bằng khi không có bản trùng"
    );
    after.expect("bản trùng sau bản đúng: run_step phải Ok với ws null");
    let want = [5.0f32, 6.0, 7.0, 8.0];
    for (label, arena) in [
        ("không có bản trùng", &arena_plain),
        ("bản trùng sau bản đúng", &arena_after),
    ] {
        for r in 0..C2_TOKENS as usize {
            for (c, w) in want.iter().enumerate() {
                let o = out_off + (r * 4 + c) * 4;
                let v = f32::from_ne_bytes(arena[o..o + 4].try_into().expect("4 byte"));
                assert_eq!(v, *w, "{label}: out[{r}][{c}] phải bằng V của token 0");
            }
        }
    }
    let (_, before, _, _) = c2_paged_run(Some(true));
    assert!(
        matches!(&before, Err(DispatchError::DescriptorInsideArena { .. })),
        "bản trùng trước bản đúng phải bị DescriptorInsideArena, được {before:?}"
    );
}

fn main() {
    // Init BLAS trên luồng chính của tiến trình đúng 1 luồng, trước mọi việc khác.
    let mut warm = WarmupBuffer::new();
    match blas_init(&mut warm) {
        Ok(outcome) => println!("INIT blas_init Ok ({outcome:?})"),
        Err(e) => {
            println!("FAIL init_blas: init OpenBLAS lỗi: {e:?} (không skip lặng)");
            std::process::exit(2);
        }
    }
    if let Err(e) = require_blas_ready() {
        println!("FAIL init_blas: require_blas_ready sau init lỗi: {e:?}");
        std::process::exit(2);
    }

    let cases: [(&str, fn()); 26] = [
        (
            "step_plan_runner_executes_matmul_by_offset_when_blas_ready",
            step_plan_runner_executes_matmul_by_offset_when_blas_ready,
        ),
        (
            "step_plan_runner_with_binary_add_executes_by_offset",
            step_plan_runner_with_binary_add_executes_by_offset,
        ),
        (
            "step_plan_runner_mixed_binary_feeds_matmul_by_op_index",
            step_plan_runner_mixed_binary_feeds_matmul_by_op_index,
        ),
        (
            "step_plan_runner_full_silu_executes_by_offset_and_refused_typed",
            step_plan_runner_full_silu_executes_by_offset_and_refused_typed,
        ),
        (
            "step_plan_runner_full_unary_feeds_binary_by_op_index",
            step_plan_runner_full_unary_feeds_binary_by_op_index,
        ),
        (
            "step_plan_runner_all_compare_eq_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_compare_eq_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_cast_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_cast_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_scalar_scale_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_scalar_scale_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_scalar_axpy_accumulates_in_place",
            step_plan_runner_all_scalar_axpy_accumulates_in_place,
        ),
        (
            "step_plan_runner_all_softmax_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_softmax_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_norm_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_norm_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_reduce_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_reduce_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_compare_kinds_execute_by_offset",
            step_plan_runner_all_compare_kinds_execute_by_offset,
        ),
        (
            "step_plan_runner_materializes_broadcast_operand_copy",
            step_plan_runner_materializes_broadcast_operand_copy,
        ),
        (
            "step_plan_runner_all_embedding_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_embedding_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_cross_entropy_matches_dispatch_bitwise",
            step_plan_runner_cross_entropy_matches_dispatch_bitwise,
        ),
        (
            "step_plan_runner_cross_entropy_out_of_domain_label_is_index",
            step_plan_runner_cross_entropy_out_of_domain_label_is_index,
        ),
        (
            "step_plan_runner_all_masked_fill_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_masked_fill_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_rope_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_rope_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_argmax_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_argmax_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_dense_attn_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_dense_attn_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_sample_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_sample_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_copy_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_copy_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_topk_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_topk_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_all_paged_executes_and_refused_typed_elsewhere",
            step_plan_runner_all_paged_executes_and_refused_typed_elsewhere,
        ),
        (
            "step_plan_runner_duplicate_tok_seq_binding_first_wins",
            step_plan_runner_duplicate_tok_seq_binding_first_wins,
        ),
    ];
    let mut n_pass = 0usize;
    let mut n_fail = 0usize;
    for (name, case) in cases {
        match catch_unwind(AssertUnwindSafe(case)) {
            Ok(()) => {
                println!("PASS {name}");
                n_pass += 1;
            }
            Err(payload) => {
                println!(
                    "FAIL {name}: {}",
                    panic_message(payload.as_ref()).replace('\n', " ")
                );
                n_fail += 1;
            }
        }
    }
    println!("KẾT QUẢ runner_values: {n_pass} PASS");
    if n_fail > 0 {
        std::process::exit(1);
    }
}

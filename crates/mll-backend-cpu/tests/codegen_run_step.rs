//! Gộp phép qua `PreparedStep`: kết quả trùng bit với kernel C làn fast (NaN
//! coi bằng NaN), đủ callback đúng thứ tự, lỗi y như đường cũ.
//!
//! `harness = false` như `run_step_api.rs`: init BLAS trên luồng chính trước
//! mọi việc. Bản build không có backend sinh mã thì không có gì để kiểm.

use std::ffi::c_void;
use std::ptr;

use mll_backend_cpu::blas_init::{WarmupBuffer, init as blas_init};
use mll_backend_cpu::codegen::{CodegenMode, stats};
use mll_backend_cpu::dispatch::{PreparedStep, StepRunOptions, TensorBinding};
use mll_backend_cpu::thread_pool::ThreadPool;
use mll_core::plan::planner::{UnaryCallSpec, UnaryOpKind, UnaryOperandSpec};
use mll_core::plan::{
    BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, CastCallSpec, CastOperandSpec, KernelPath,
    PlanCalls, PlanConfig, ReduceCallSpec, ReduceKind, ReduceOperandSpec, ScalarOperandSpec,
    ScaleAxpyCallSpec, ScaleAxpyKind, SessionPlanInput, StepPlan, TensorSpec, plan_step_calls,
};

const F32: i32 = 2;
/// Số op của chuỗi gộp (op 0..8); op 8 là reduce, không gộp.
const CHAIN: u64 = 8;

struct Case {
    plan: StepPlan,
    bindings: Vec<TensorBinding>,
}

/// `t7 = ((y + 0.25 * scale(relu(a + b) * c)) - a) / c`, `s = sum(t7)`.
/// `tight`: khoảng sống đúng như op dùng (planner dùng lại vùng), không thì
/// mọi tensor sống tới op cuối.
fn chain(rows: u64, cols: u64, alpha: f64, tight: bool) -> Case {
    let bytes = rows * cols * 4;
    let life = |def: u32, last: u32| if tight { (def, last) } else { (0, 8) };
    let spec = |name: &str, def, last| {
        let (def, last) = life(def, last);
        TensorSpec::new(name, bytes, def, last)
    };
    let mut tensors = vec![
        spec("a", 0, 6),
        spec("b", 0, 0),
        spec("c", 0, 7),
        spec("y", 0, 5),
        spec("t1", 0, 1),
        spec("t2", 1, 2),
        spec("t3", 2, 3),
        spec("t4", 3, 4),
        spec("t5", 5, 6),
        spec("t6", 6, 7),
        spec("t7", 7, 8),
    ];
    tensors.push(TensorSpec::new("s", 4, 8, 8));
    macro_rules! operand {
        ($ty:ident, $name:expr) => {
            $ty {
                tensor: $name.to_string(),
                rows,
                cols,
                stride0: cols as i64,
                stride1: 1,
                element_size_bytes: 4,
            }
        };
    }
    let binary = |op_index, op, a: &str, b: &str, out: &str| BinaryCallSpec {
        id: format!("b{op_index}"),
        op_index,
        op,
        a: operand!(BinaryOperandSpec, a),
        b: operand!(BinaryOperandSpec, b),
        out: operand!(BinaryOperandSpec, out),
    };
    let binaries = [
        binary(0, BinaryOpKind::Add, "a", "b", "t1"),
        binary(2, BinaryOpKind::Mul, "t2", "c", "t3"),
        binary(6, BinaryOpKind::Sub, "t5", "a", "t6"),
        binary(7, BinaryOpKind::Div, "t6", "c", "t7"),
    ];
    let unaries = [UnaryCallSpec {
        id: "u".to_string(),
        op_index: 1,
        op: UnaryOpKind::Relu,
        x: operand!(UnaryOperandSpec, "t1"),
        out: operand!(UnaryOperandSpec, "t2"),
    }];
    let scalar = |op_index, kind, alpha, x: &str, out: &str| ScaleAxpyCallSpec {
        id: format!("s{op_index}"),
        op_index,
        kind,
        alpha,
        x: operand!(ScalarOperandSpec, x),
        y_or_out: operand!(ScalarOperandSpec, out),
    };
    let scalars = [
        scalar(3, ScaleAxpyKind::Scale, alpha, "t3", "t4"),
        scalar(4, ScaleAxpyKind::Axpy, 0.25, "t4", "y"),
    ];
    let casts = [CastCallSpec {
        id: "c".to_string(),
        op_index: 5,
        x: operand!(CastOperandSpec, "y"),
        out: operand!(CastOperandSpec, "t5"),
    }];
    let one = ReduceOperandSpec {
        tensor: "s".to_string(),
        rows: 1,
        cols: 1,
        stride0: 1,
        stride1: 1,
        element_size_bytes: 4,
    };
    let reduces = [ReduceCallSpec {
        id: "r".to_string(),
        op_index: 8,
        kind: ReduceKind::Sum,
        x: operand!(ReduceOperandSpec, "t7"),
        out: one,
    }];
    let mut config = PlanConfig::train(1 << 26);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Fast,
        thread_count: 1,
    };
    let calls = PlanCalls {
        binaries: &binaries,
        unaries: &unaries,
        scalars: &scalars,
        casts: &casts,
        reduces: &reduces,
        ..Default::default()
    };
    let plan = plan_step_calls(&input, &tensors, &calls).expect("plan chuỗi");
    let bindings = tensors
        .iter()
        .map(|t| {
            // `sum` đòi đầu ra 0 chiều.
            let (shape, stride) = if t.name == "s" {
                (vec![], vec![])
            } else {
                (vec![rows as i64, cols as i64], vec![cols as i64, 1])
            };
            TensorBinding {
                name: t.name.clone(),
                dtype_code: F32,
                shape,
                stride,
            }
        })
        .collect();
    Case { plan, bindings }
}

impl Case {
    fn offset(&self, name: &str) -> usize {
        let t = self.plan.tensors.iter().find(|t| t.name == name);
        t.expect("tensor trong plan").offset_bytes as usize / 4
    }

    fn numel(&self, name: &str) -> usize {
        let b = self.bindings.iter().find(|b| b.name == name);
        b.expect("binding").shape.iter().product::<i64>() as usize
    }

    fn values<'a>(&self, arena: &'a [f32], name: &str) -> &'a [f32] {
        &arena[self.offset(name)..][..self.numel(name)]
    }

    /// Arena với input giả ngẫu nhiên lẫn NaN, inf, -0.0.
    fn arena(&self) -> Vec<f32> {
        let mut arena = vec![f32::from_bits(0x7f80_1234); self.plan.s_step_bytes as usize / 4];
        for (k, name) in ["a", "b", "c", "y"].iter().enumerate() {
            let (at, n) = (self.offset(name), self.numel(name));
            for (i, x) in arena[at..at + n].iter_mut().enumerate() {
                let h = (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15 ^ k as u64) >> 20;
                *x = match h % 97 {
                    0 => f32::NAN,
                    1 => f32::INFINITY,
                    2 => -0.0,
                    3 => 0.0,
                    _ => (h % 8001) as f32 / 1000.0 - 4.0,
                };
            }
        }
        arena
    }

    /// Chạy một lượt; trả kết quả (lỗi dạng chuỗi) và dãy callback.
    fn run(
        &self,
        arena: &mut [f32],
        mode: CodegenMode,
        discard: bool,
        pool: Option<&ThreadPool>,
    ) -> (Result<(), String>, Vec<(u32, String)>) {
        let mut log = Vec::new();
        let mut on_op_done = |i: u32, name: &str| log.push((i, name.to_string()));
        let forbidden = [(arena.as_ptr() as usize, size_of_val(arena))];
        // SAFETY: arena đủ `s_step_bytes`, sống suốt lượt chạy, căn 4.
        let step = unsafe {
            PreparedStep::new(
                &self.plan,
                &self.bindings,
                arena.as_mut_ptr() as *mut c_void,
            )
        };
        step.set_codegen(mode);
        step.set_discard_unobserved(discard);
        let opts = StepRunOptions {
            pool: None,
            thread_pool: pool,
            on_op_done: Some(&mut on_op_done),
        };
        // SAFETY: như trên; không ai khác truy cập arena.
        let result = unsafe { step.run(&forbidden, ptr::null_mut(), 0, opts) };
        (result.map_err(|e| format!("{e:?}")), log)
    }
}

fn same(case: &Case, name: &str, want: &[f32], got: &[f32], who: &str) {
    let (w, g) = (case.values(want, name), case.values(got, name));
    let bad = w
        .iter()
        .zip(g)
        .position(|(x, y)| x.to_bits() != y.to_bits() && !(x.is_nan() && y.is_nan()));
    if let Some(i) = bad {
        panic!("{who}: {name}[{i}] = {}, kernel C = {}", g[i], w[i]);
    }
}

fn main() {
    let modes: Vec<CodegenMode> = [CodegenMode::Cranelift, CodegenMode::Llvm]
        .into_iter()
        .filter(|m| m.available())
        .collect();
    if modes.is_empty() {
        println!("SKIP codegen_run_step: build không có backend sinh mã");
        return;
    }
    let mut warm = WarmupBuffer::new();
    if let Err(e) = blas_init(&mut warm) {
        println!("FAIL init_blas: {e:?}");
        std::process::exit(2);
    }
    let pool = ThreadPool::new(4);
    let mut checked = 0;
    for &mode in &modes {
        // Nhỏ đúng ngưỡng, lẻ (phần dư vô hướng), đủ lớn để chia luồng.
        for (rows, cols) in [(64, 64), (1, 4099), (512, 257)] {
            let who = format!("{mode:?} {rows}x{cols}");
            // Mọi tensor còn sống: so toàn bộ.
            let case = chain(rows, cols, -1.5, false);
            let mut want = case.arena();
            let (want_result, want_log) = case.run(&mut want, CodegenMode::Off, false, Some(&pool));
            assert_eq!(want_result, Ok(()), "{who}: kernel C");
            let before = stats();
            let mut got = case.arena();
            let (result, log) = case.run(&mut got, mode, false, Some(&pool));
            assert_eq!((result, &log), (want_result, &want_log), "{who}");
            for name in ["t1", "t2", "t3", "t4", "y", "t5", "t6", "t7", "s"] {
                same(&case, name, &want, &got, &who);
            }
            let after = stats();
            assert_eq!(
                (
                    after.fused_groups - before.fused_groups,
                    after.fused_ops - before.fused_ops
                ),
                (1, CHAIN),
                "{who}: chuỗi phải chạy gộp"
            );
            // Khoảng sống hẹp: planner dùng chung vùng; chỉ đích cuối còn
            // nghĩa. Có người đọc đích (discard = false) hay không đều đúng.
            for discard in [false, true] {
                let case = chain(rows, cols, -1.5, true);
                let mut want = case.arena();
                let (r0, l0) = case.run(&mut want, CodegenMode::Off, false, None);
                assert_eq!(r0, Ok(()), "{who}: kernel C (tight)");
                let before = stats();
                let mut got = case.arena();
                let (r1, l1) = case.run(&mut got, mode, discard, None);
                assert_eq!((r1, l1), (r0, l0), "{who} tight discard={discard}");
                for name in ["t7", "s"] {
                    same(&case, name, &want, &got, &who);
                }
                let ran = stats().fused_ops - before.fused_ops;
                if discard {
                    assert_eq!(ran, CHAIN, "{who}: chuỗi phải chạy gộp khi bỏ ghi");
                } else {
                    // Planner dùng lại vùng: chuỗi tách thành đoạn nhỏ hơn.
                    assert!(ran >= 4, "{who}: chỉ {ran} op chạy gộp khi có người đọc");
                }
            }
            // Alpha ngoài khoảng f32 (planner chặn, nên sửa trên plan đã lập):
            // gộp lùi về từng kernel, lỗi và trạng thái arena y như cũ.
            let mut case = chain(rows, cols, -1.5, false);
            for op in &mut case.plan.scale_ops {
                if op.kind == ScaleAxpyKind::Scale {
                    op.alpha = 1.0e39;
                }
            }
            let mut want = case.arena();
            let (r0, l0) = case.run(&mut want, CodegenMode::Off, false, None);
            let mut got = case.arena();
            let (r1, l1) = case.run(&mut got, mode, false, None);
            assert!(r0.is_err(), "{who}: alpha 1e39 phải lỗi");
            assert_eq!((r1, l1), (r0, l0), "{who} alpha lỗi");
            for name in ["t1", "t2", "t3", "y"] {
                same(&case, name, &want, &got, &who);
            }
            checked += 1;
        }
    }
    println!("PASS codegen_run_step: {checked} cấu hình, backend {modes:?}");
}

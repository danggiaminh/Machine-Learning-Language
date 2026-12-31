//! Hàm sinh ra so với tính từng phần tử bằng Rust, AdamW so với kernel C làn
//! fast (trùng bit, NaN coi bằng NaN), và cách chia nhóm gộp của plan.

use mll_core::plan::planner::{UnaryCallSpec, UnaryOpKind, UnaryOperandSpec};
use mll_core::plan::{
    BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, KernelPath, PlanCalls, PlanConfig,
    ReduceCallSpec, ReduceKind, ReduceOperandSpec, SessionPlanInput, TensorSpec, plan_step_calls,
};

use super::fuse::FusionPlan;
use crate::dispatch::TensorBinding;

#[cfg(any(feature = "jit-cranelift", feature = "jit-llvm"))]
mod backends {
    use std::ffi::c_void;
    use std::ptr;

    use super::super::adamw::try_adamw_step;
    use super::super::{CodegenMode, Node, Program, compile, run_kernel};
    use crate::dispatch::dispatch_adamw_step_checked;
    use crate::ffi::{MLL_MAX_DIMS, MllTensor};
    use crate::thread_pool::ThreadPool;
    use mll_core::plan::KernelPath;

    fn modes() -> Vec<CodegenMode> {
        [CodegenMode::Cranelift, CodegenMode::Llvm]
            .into_iter()
            .filter(|m| m.available())
            .collect()
    }

    /// Dãy giả ngẫu nhiên xác định, lẫn giá trị đặc biệt.
    fn values(n: usize, seed: u64) -> Vec<f32> {
        let special = [
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE / 8.0,
            -f32::MIN_POSITIVE / 8.0,
            f32::MAX,
            1.0e-30,
        ];
        let mut state = seed | 1;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                if state % 11 == 0 {
                    special[(state >> 8) as usize % special.len()]
                } else {
                    ((state >> 16) % 20_001) as f32 / 1000.0 - 10.0
                }
            })
            .collect()
    }

    fn same_bits(a: &[f32], b: &[f32]) -> Option<usize> {
        a.iter()
            .zip(b)
            .position(|(x, y)| x.to_bits() != y.to_bits() && !(x.is_nan() && y.is_nan()))
    }

    /// Chuẩn: tính đúng thứ tự của `program` cho từng phần tử.
    fn reference(program: &Program, bufs: &mut [Vec<f32>], at: &[usize], scalars: &[f32]) {
        let n = bufs[0].len();
        for i in 0..n {
            let mut v: Vec<f32> = Vec::with_capacity(program.nodes.len());
            for node in &program.nodes {
                let x = match *node {
                    Node::Load(b) => bufs[at[b]][i],
                    Node::Scalar(k) => scalars[k],
                    Node::Add(a, b) => v[a] + v[b],
                    Node::Sub(a, b) => v[a] - v[b],
                    Node::Mul(a, b) => v[a] * v[b],
                    Node::Div(a, b) => v[a] / v[b],
                    Node::Sqrt(a) => v[a].sqrt(),
                    Node::Relu(a) => {
                        if v[a] < 0.0 {
                            0.0
                        } else {
                            v[a]
                        }
                    }
                };
                v.push(x);
            }
            for &(b, node) in &program.stores {
                bufs[at[b]][i] = v[node];
            }
        }
    }

    /// Mọi loại nút, hai lần ghi, buffer 2 là vừa đọc vừa ghi.
    fn chain_program() -> Program {
        let mut p = Program {
            buffers: 4,
            scalars: 2,
            ..Program::default()
        };
        let a = p.push(Node::Load(0));
        let b = p.push(Node::Load(1));
        let y = p.push(Node::Load(2));
        let k0 = p.push(Node::Scalar(0));
        let k1 = p.push(Node::Scalar(1));
        let sum = p.push(Node::Add(a, b));
        let relu = p.push(Node::Relu(sum));
        let scaled = p.push(Node::Mul(relu, k0));
        let diff = p.push(Node::Sub(scaled, b));
        let quot = p.push(Node::Div(diff, k1));
        let root = p.push(Node::Sqrt(quot));
        let relu_a = p.push(Node::Relu(a));
        let prod = p.push(Node::Mul(relu_a, root));
        let step = p.push(Node::Mul(prod, k0));
        let acc = p.push(Node::Add(y, step));
        p.stores = vec![(3, diff), (2, acc)];
        p
    }

    /// Chạy `program` với buffer `k` của hàm trỏ vào `data[at[k]]`, qua pool nếu có.
    fn run(
        mode: CodegenMode,
        program: &Program,
        data: &mut [Vec<f32>],
        at: &[usize],
        scalars: &[f32],
        pool: Option<&ThreadPool>,
    ) {
        let kernel = compile(mode, program).expect("backend phải dịch được");
        let ptrs: Vec<*mut f32> = data.iter_mut().map(|v| v.as_mut_ptr()).collect();
        let bufs: Vec<*mut f32> = at.iter().map(|&k| ptrs[k]).collect();
        let n = data[0].len();
        // SAFETY: mỗi buffer đủ `n` phần tử; hai chỉ số trùng trỏ đúng một vector.
        unsafe { run_kernel(kernel, &bufs, scalars, n, pool) };
    }

    #[test]
    fn generated_kernels_match_reference_bit_for_bit() {
        let program = chain_program();
        let scalars = [-0.75f32, 3.5];
        let pool = ThreadPool::new(3);
        let lengths = [1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 4101, (1 << 17) + 13];
        for mode in modes() {
            for n in lengths {
                // `at[3]`: buffer đích riêng, hoặc trùng đúng buffer đọc `b`.
                for at in [[0, 1, 2, 3], [0, 1, 2, 1]] {
                    let mut expected: Vec<Vec<f32>> =
                        (0..4).map(|k| values(n, 0x9E37 + k)).collect();
                    let mut got = expected.clone();
                    reference(&program, &mut expected, &at, &scalars);
                    run(mode, &program, &mut got, &at, &scalars, Some(&pool));
                    for k in 0..4 {
                        let bad = same_bits(&expected[k], &got[k]);
                        assert_eq!(bad, None, "{mode:?} n={n} at={at:?} buffer {k}");
                    }
                }
            }
        }
    }

    fn descriptor(data: &mut [f32]) -> MllTensor {
        let mut shape = [0i64; MLL_MAX_DIMS];
        let mut stride = [0i64; MLL_MAX_DIMS];
        shape[0] = data.len() as i64;
        stride[0] = 1;
        MllTensor {
            data: data.as_mut_ptr().cast::<c_void>(),
            dtype: 2,
            ndim: 1,
            shape,
            stride,
        }
    }

    #[test]
    fn adamw_matches_fast_kernel_bit_for_bit() {
        if crate::cpu_features::check_fast_cpu().is_err() {
            return;
        }
        let n = 4096 + 7;
        let (lr, beta1, beta2, decay, eps) = (3.0e-4, 0.9, 0.999, 0.01, 1.0e-8);
        for mode in modes() {
            let mut p = values(n, 1);
            let mut m = values(n, 3);
            let mut v: Vec<f32> = values(n, 4).iter().map(|x| x.abs()).collect();
            let (mut p2, mut m2, mut v2) = (p.clone(), m.clone(), v.clone());
            for step in [0i64, 1, 2, 100, 100_000] {
                let mut g = values(n, 10 + step as u64);
                let (mut dp, mut dg) = (descriptor(&mut p), descriptor(&mut g));
                let (mut dm, mut dv) = (descriptor(&mut m), descriptor(&mut v));
                // SAFETY: bốn vector rời nhau, sống suốt lời gọi.
                unsafe {
                    dispatch_adamw_step_checked(
                        &dp,
                        &dg,
                        &dm,
                        &dv,
                        step,
                        lr,
                        beta1,
                        beta2,
                        decay,
                        eps,
                        KernelPath::Fast,
                        &[],
                        ptr::null_mut(),
                        0,
                    )
                    .expect("kernel C");
                }
                (dp, dg) = (descriptor(&mut p2), descriptor(&mut g));
                (dm, dv) = (descriptor(&mut m2), descriptor(&mut v2));
                // SAFETY: như trên.
                let ran = unsafe {
                    try_adamw_step(
                        mode,
                        KernelPath::Fast,
                        &dp,
                        &dg,
                        &dm,
                        &dv,
                        step,
                        lr,
                        beta1,
                        beta2,
                        decay,
                        eps,
                        &[],
                    )
                };
                assert!(ran, "{mode:?} bước {step}");
                assert_eq!(same_bits(&p, &p2), None, "{mode:?} param bước {step}");
                assert_eq!(same_bits(&m, &m2), None, "{mode:?} m bước {step}");
                assert_eq!(same_bits(&v, &v2), None, "{mode:?} v bước {step}");
            }
            // Điều kiện không đạt thì trả false và không ghi byte nào.
            let mut g = values(n, 5);
            let (dp, dg) = (descriptor(&mut p2), descriptor(&mut g));
            let (dm, dv) = (descriptor(&mut m2), descriptor(&mut v2));
            let before = p2.clone();
            for (mode, path, grad, step, beta) in [
                (CodegenMode::Off, KernelPath::Fast, &dg, 1, beta1),
                (mode, KernelPath::Ref, &dg, 1, beta1),
                (mode, KernelPath::Fast, &dm, 1, beta1),
                (mode, KernelPath::Fast, &dg, -1, beta1),
                (mode, KernelPath::Fast, &dg, 1, 1.0),
            ] {
                // SAFETY: như trên.
                let ran = unsafe {
                    try_adamw_step(
                        mode,
                        path,
                        &dp,
                        grad,
                        &dm,
                        &dv,
                        step,
                        lr,
                        beta,
                        beta2,
                        decay,
                        eps,
                        &[],
                    )
                };
                assert!(!ran);
            }
            assert_eq!(same_bits(&before, &p2), None);
        }
    }
}

#[test]
fn fusion_groups_and_dead_stores() {
    let (rows, cols) = (64u64, 64u64);
    let bytes = rows * cols * 4;
    let operand = |tensor: &str| BinaryOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    };
    let unary = |tensor: &str| UnaryOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    };
    let binary = |op_index, op, a: &str, b: &str, out: &str| BinaryCallSpec {
        id: format!("b{op_index}"),
        op_index,
        op,
        a: operand(a),
        b: operand(b),
        out: operand(out),
    };
    let binaries = [
        binary(0, BinaryOpKind::Add, "a", "b", "t1"),
        binary(2, BinaryOpKind::Mul, "t2", "a", "t3"),
        binary(3, BinaryOpKind::Sub, "t3", "t1", "t4"),
    ];
    let unaries = [UnaryCallSpec {
        id: "u1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Relu,
        x: unary("t1"),
        out: unary("t2"),
    }];
    let scalar_out = ReduceOperandSpec {
        tensor: "s".to_string(),
        rows: 1,
        cols: 1,
        stride0: 1,
        stride1: 1,
        element_size_bytes: 4,
    };
    let reduces = [ReduceCallSpec {
        id: "r".to_string(),
        op_index: 4,
        kind: ReduceKind::Sum,
        x: ReduceOperandSpec {
            tensor: "t4".to_string(),
            rows,
            cols,
            stride0: cols as i64,
            stride1: 1,
            element_size_bytes: 4,
        },
        out: scalar_out,
    }];
    let tensors = [
        TensorSpec::new("a", bytes, 0, 2),
        TensorSpec::new("b", bytes, 0, 0),
        TensorSpec::new("t1", bytes, 0, 3),
        TensorSpec::new("t2", bytes, 1, 2),
        TensorSpec::new("t3", bytes, 2, 3),
        TensorSpec::new("t4", bytes, 3, 4),
        TensorSpec::new("s", 4, 4, 4),
    ];
    let mut config = PlanConfig::train(1 << 24);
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
        reduces: &reduces,
        ..Default::default()
    };
    let plan = plan_step_calls(&input, &tensors, &calls).expect("plan");
    let binding = |name: &str, shape: [i64; 2]| TensorBinding {
        name: name.to_string(),
        dtype_code: 2,
        shape: shape.to_vec(),
        stride: vec![shape[1], 1],
    };
    let mut bindings: Vec<TensorBinding> = ["a", "b", "t1", "t2", "t3", "t4"]
        .iter()
        .map(|n| binding(n, [64, 64]))
        .collect();
    bindings.push(binding("s", [1, 1]));
    let by_name = |name: &str| bindings.iter().find(|b| b.name == name);
    // Không ai đọc đích: một nhóm, t1..t3 chết trong nhóm; t4 còn được reduce đọc.
    let summary = FusionPlan::new(&plan, by_name, true).summary();
    let (first, ops, mut skipped) = summary[0].clone();
    skipped.sort();
    let dead = ["t1", "t2", "t3"].map(String::from).to_vec();
    assert_eq!((summary.len(), first, ops, skipped), (1, 0, 4, dead));
    // Có người đọc đích: trong một nhóm không hai đích chung một vùng.
    let slot = |index: usize| {
        let name = ["t1", "t2", "t3", "t4"][index];
        let tensor = plan
            .tensors
            .iter()
            .find(|t| t.name == name)
            .expect("tensor");
        (tensor.offset_bytes, tensor.size_bytes)
    };
    for (first, ops, _) in FusionPlan::new(&plan, by_name, false).summary() {
        let slots: Vec<_> = (first as usize..first as usize + ops).map(slot).collect();
        for (i, s) in slots.iter().enumerate() {
            assert!(
                !slots[i + 1..].contains(s),
                "nhóm {first}: hai đích chung vùng"
            );
        }
    }
    // `b` nhỏ hơn thì op 0 không gộp được; nhóm còn op 1..3.
    bindings[1].shape = vec![16, 16];
    bindings[1].stride = vec![16, 1];
    let by_name = |name: &str| bindings.iter().find(|b| b.name == name);
    let groups = FusionPlan::new(&plan, by_name, true).summary();
    assert_eq!(groups.len(), 1);
    assert_eq!((groups[0].0, groups[0].1), (1, 3));
}

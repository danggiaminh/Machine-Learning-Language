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
    use std::ptr;

    use super::super::adamw::try_step;
    use super::super::call::{CheckedBuffers, Kernel, run_kernel};
    use super::super::{CodegenMode, Node, Program};
    use crate::optim::{AdamwParams, AdamwTensors, adamw_step};
    use crate::region::{AlignedArena, ArenaMut, CallEnv};
    use crate::thread_pool::ThreadPool;
    use mll_core::dtype::DType;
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
        let kernel = Kernel::compile(mode, program).expect("backend phải dịch được");
        let n = data[0].len();
        // Mỗi vector một lát của arena, căn 64 byte.
        let slot = (n * 4).next_multiple_of(64);
        let mut memory = AlignedArena::zeroed(slot * data.len(), 64).expect("cấp được");
        for (lane, values) in memory.chunks_exact_mut(slot).zip(data.iter()) {
            for (b, v) in lane.as_chunks_mut().0.iter_mut().zip(values) {
                *b = v.to_ne_bytes();
            }
        }
        {
            let arena = ArenaMut::new(&mut memory);
            let views: Vec<_> = at
                .iter()
                .map(|&k| {
                    let (offset, size) = ((k * slot) as u64, (n * 4) as u64);
                    arena
                        .view("t", offset, size, DType::F32.code(), &[n as i64], &[1])
                        .expect("view hợp lệ")
                })
                .collect();
            let bufs = CheckedBuffers::new(&views).expect("rời nhau hoặc trùng đúng");
            assert!(run_kernel(&kernel, &bufs, scalars, pool));
        }
        for (lane, values) in memory.chunks_exact(slot).zip(data.iter_mut()) {
            for (&b, v) in lane.as_chunks().0.iter().zip(values) {
                *v = f32::from_ne_bytes(b);
            }
        }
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

    fn write_f32(lane: &mut [u8], values: &[f32]) {
        for (b, v) in lane.as_chunks_mut().0.iter_mut().zip(values) {
            *b = v.to_ne_bytes();
        }
    }

    fn read_f32(lane: &[u8]) -> Vec<f32> {
        lane.as_chunks()
            .0
            .iter()
            .map(|&b| f32::from_ne_bytes(b))
            .collect()
    }

    /// Bốn view `[n]` f32 liền ở các ô `at` (param, grad, m, v), mỗi ô dài `slot` byte.
    fn adamw_views<'v>(
        arena: &'v ArenaMut<'_>,
        n: usize,
        slot: usize,
        at: [usize; 4],
    ) -> AdamwTensors<'v> {
        let [param, grad, exp_avg, exp_avg_sq] = at.map(|k| {
            let (offset, size) = ((k * slot) as u64, (n * 4) as u64);
            arena
                .view("t", offset, size, DType::F32.code(), &[n as i64], &[1])
                .expect("view hợp lệ")
        });
        AdamwTensors {
            param,
            grad,
            exp_avg,
            exp_avg_sq,
        }
    }

    #[test]
    fn adamw_matches_fast_kernel_bit_for_bit() {
        if crate::cpu_features::check_fast_cpu().is_err() {
            return;
        }
        let n = 4096usize + 7;
        let bytes = n * 4;
        let slot = bytes.next_multiple_of(64);
        let params = |step, beta1| AdamwParams {
            step,
            lr: 3.0e-4,
            beta1,
            beta2: 0.999,
            weight_decay: 0.01,
            eps: 1.0e-8,
        };
        for mode in modes() {
            // Ô 0 là grad chung; 1..=3 là param, m, v của kernel C, 4..=6 của mã sinh ra.
            let mut memory = AlignedArena::zeroed(7 * slot, 64).expect("cấp được");
            let positive: Vec<f32> = values(n, 4).iter().map(|x| x.abs()).collect();
            for (k, init) in [values(n, 1), values(n, 3), positive].iter().enumerate() {
                write_f32(&mut memory[(k + 1) * slot..], init);
                write_f32(&mut memory[(k + 4) * slot..], init);
            }
            for step in [0i64, 1, 2, 100, 100_000] {
                write_f32(&mut memory, &values(n, 10 + step as u64));
                {
                    let arena = ArenaMut::new(&mut memory);
                    let mut env = CallEnv::new(KernelPath::Fast, &[], &mut []).expect("đủ cờ CPU");
                    let tensors = adamw_views(&arena, n, slot, [1, 0, 2, 3]);
                    adamw_step(&mut env, CodegenMode::Off, &tensors, &params(step, 0.9))
                        .expect("kernel C");
                    let tensors = adamw_views(&arena, n, slot, [4, 0, 5, 6]);
                    let ran = try_step(mode, KernelPath::Fast, &tensors, &params(step, 0.9), &[]);
                    assert!(ran, "{mode:?} bước {step}");
                }
                for (k, what) in [(1, "param"), (2, "m"), (3, "v")] {
                    let want = read_f32(&memory[k * slot..][..bytes]);
                    let got = read_f32(&memory[(k + 3) * slot..][..bytes]);
                    assert_eq!(same_bits(&want, &got), None, "{mode:?} {what} bước {step}");
                }
            }
            // Điều kiện không đạt thì trả false và không ghi byte nào.
            write_f32(&mut memory, &values(n, 5));
            let before = memory.to_vec();
            for (mode, path, grad, step, beta1) in [
                (CodegenMode::Off, KernelPath::Fast, 0, 1, 0.9),
                (mode, KernelPath::Ref, 0, 1, 0.9),
                (mode, KernelPath::Fast, 5, 1, 0.9),
                (mode, KernelPath::Fast, 0, -1, 0.9),
                (mode, KernelPath::Fast, 0, 1, 1.0),
            ] {
                let arena = ArenaMut::new(&mut memory);
                let tensors = adamw_views(&arena, n, slot, [4, grad, 5, 6]);
                assert!(!try_step(mode, path, &tensors, &params(step, beta1), &[]));
            }
            assert!(memory[..] == before[..], "{mode:?}");
        }
    }

    /// Đường gộp chỉ nhận bốn view f32 liền, cùng shape, đủ lớn, đôi một rời nhau.
    #[test]
    fn adamw_runs_only_on_equal_dense_disjoint_views() {
        if crate::cpu_features::check_fast_cpu().is_err() {
            return;
        }
        let params = AdamwParams {
            step: 3,
            lr: 1.0e-3,
            beta1: 0.9,
            beta2: 0.999,
            weight_decay: 0.01,
            eps: 1.0e-8,
        };
        let n = 4096i64;
        let bytes = 4 * n as u64;
        for mode in modes() {
            let run = |grad: (u64, DType, &[i64], &[i64]), n: i64| {
                let mut memory = AlignedArena::zeroed(5 * bytes as usize, 64).expect("cấp được");
                memory.as_chunks_mut().0.fill(1.5f32.to_ne_bytes());
                let before = memory.to_vec();
                let ran = {
                    let arena = ArenaMut::new(&mut memory);
                    let view = |offset, dtype: DType, shape: &[i64], stride: &[i64]| {
                        let size = 5 * bytes - offset;
                        arena
                            .view("t", offset, size, dtype.code(), shape, stride)
                            .expect("view hợp lệ")
                    };
                    let flat = |offset| view(offset, DType::F32, &[n], &[1]);
                    let tensors = AdamwTensors {
                        param: flat(0),
                        grad: view(grad.0, grad.1, grad.2, grad.3),
                        exp_avg: flat(bytes),
                        exp_avg_sq: flat(2 * bytes),
                    };
                    try_step(mode, KernelPath::Fast, &tensors, &params, &[])
                };
                (ran, memory[..] != before[..])
            };
            let (f32, free) = (DType::F32, 3 * bytes);
            assert_eq!(run((free, f32, &[n], &[1]), n), (true, true), "{mode:?}");
            for (what, grad, n) in [
                ("trùng m", (bytes, f32, &[n][..], &[1][..]), n),
                ("chồng một phần", (bytes - 4, f32, &[n], &[1]), n),
                ("khác dtype", (free, DType::I32, &[n], &[1]), n),
                ("khác shape", (free, f32, &[64, n / 64], &[n / 64, 1]), n),
                ("ngắn", (free, f32, &[n - 1], &[1]), n),
                ("stride hở", (free, f32, &[n], &[2]), n),
                ("quá nhỏ", (free, f32, &[n - 1], &[1]), n - 1),
            ] {
                assert_eq!(run(grad, n), (false, false), "{mode:?} {what}");
            }
        }
    }

    /// Toán hạng hỏng bị chối ngay lúc dựng view, nên không tới được mã sinh ra; descriptor nằm
    /// trong vùng cấm thì mã sinh ra từ chối. Cả hai trước khi chạm byte nào.
    #[test]
    fn adamw_refuses_malformed_operands_and_descriptors_in_forbidden_memory() {
        if crate::cpu_features::check_fast_cpu().is_err() {
            return;
        }
        let n = 4096usize;
        let slot = n * 4;
        let params = AdamwParams {
            step: 1,
            lr: 1.0e-3,
            beta1: 0.9,
            beta2: 0.999,
            weight_decay: 0.01,
            eps: 1.0e-8,
        };
        let mut memory = AlignedArena::zeroed(5 * slot, 64).expect("cấp được");
        for k in 0..5 {
            write_f32(&mut memory[k * slot..], &values(n, 1 + k as u64));
        }
        let before = memory.to_vec();
        {
            let arena = ArenaMut::new(&mut memory);
            let (start, rest, f32) = (3 * slot as u64, 2 * slot as u64, DType::F32.code());
            let len = [n as i64];
            for (what, offset, dtype, shape, stride) in [
                ("lệch căn", start + 2, f32, &len[..], &[1i64][..]),
                ("stride thiếu hạng", start, f32, &len, &[]),
                ("hạng quá lớn", start, f32, &[1; 99], &[1; 99]),
                ("shape âm", start, f32, &[-1], &[1]),
                ("dtype lạ", start, 99, &len, &[1]),
                ("vượt arena", 4 * slot as u64 + 4, f32, &len, &[1]),
            ] {
                let size = rest.min(5 * slot as u64 - offset);
                let view = arena.view("t", offset, size, dtype, shape, stride);
                assert!(view.is_err(), "{what}");
            }
            for mode in modes() {
                let tensors = adamw_views(&arena, n, slot, [0, 3, 1, 2]);
                let cell = [(ptr::from_ref(tensors.grad.desc()).addr(), 1)];
                let ran = try_step(mode, KernelPath::Fast, &tensors, &params, &cell);
                assert!(!ran, "{mode:?}");
            }
        }
        assert!(memory[..] == before[..]);
        // Cùng toán hạng, không có vùng cấm thì chạy.
        for mode in modes() {
            let arena = ArenaMut::new(&mut memory);
            let tensors = adamw_views(&arena, n, slot, [0, 3, 1, 2]);
            assert!(try_step(mode, KernelPath::Fast, &tensors, &params, &[]));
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

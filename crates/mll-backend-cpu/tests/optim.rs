//! `optim::adamw_step` và `optim::unscale_check`: trùng bit với lời gọi kernel trên descriptor
//! thô, và buffer ngắn, lệch căn, khác dtype, khác shape hay chồng nhau bị chối mà không ghi byte
//! nào. Bản build có trình sinh mã thì chạy thêm đường gộp AdamW (NaN coi bằng NaN).

use std::ffi::c_void;

use mll_backend_cpu::codegen::CodegenMode;
use mll_backend_cpu::cpu_features::{check_fast_cpu, f32_to_bf16, f32_to_f16};
use mll_backend_cpu::dispatch::{
    DispatchError, dispatch_adamw_step_checked, dispatch_amp_unscale_check_checked,
};
use mll_backend_cpu::ffi::{
    MLL_E_ALIAS, MLL_E_DTYPE, MLL_E_LAYOUT, MLL_E_SHAPE, MLL_MAX_DIMS, MllStatus, MllTensor,
};
use mll_backend_cpu::optim::{AdamwParams, AdamwTensors, adamw_step, unscale_check};
use mll_backend_cpu::region::{AlignedArena, ArenaMut, CallEnv, TensorView};
use mll_core::dtype::DType;
use mll_core::plan::KernelPath;

const HYPER: AdamwParams = AdamwParams {
    step: 0,
    lr: 0.003,
    beta1: 0.9,
    beta2: 0.999,
    weight_decay: 0.01,
    eps: 1e-8,
};

fn paths() -> Vec<KernelPath> {
    let mut paths = vec![KernelPath::Ref];
    if check_fast_cpu().is_ok() {
        paths.push(KernelPath::Fast);
    }
    paths
}

fn modes() -> impl Iterator<Item = CodegenMode> {
    [CodegenMode::Off, CodegenMode::Cranelift, CodegenMode::Llvm]
        .into_iter()
        .filter(|mode| mode.available())
}

/// Giá trị thường xen NaN, ±inf, -0.0, số dưới chuẩn và số rất lớn.
fn values(n: usize, seed: u32, spread: f32) -> Vec<f32> {
    let special = [
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        -0.0,
        1.0e-42,
        -1.0e-45,
        -3.0e38,
    ];
    let mut state = seed;
    (0..n)
        .map(|i| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if i % 9 == seed as usize % 9 {
                special[(i / 9) % special.len()]
            } else {
                ((state >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * spread
            }
        })
        .collect()
}

fn encode(dtype: DType, values: &[f32]) -> Vec<u8> {
    let one = |&x: &f32| match dtype {
        DType::F64 => f64::from(x).to_ne_bytes().to_vec(),
        DType::F32 => x.to_ne_bytes().to_vec(),
        DType::BF16 => f32_to_bf16(x).to_ne_bytes().to_vec(),
        DType::F16 => f32_to_f16(x).to_ne_bytes().to_vec(),
        other => panic!("dtype {other:?} không dùng ở đây"),
    };
    values.iter().flat_map(one).collect()
}

fn aligned(bytes: &[u8]) -> AlignedArena {
    let mut arena = AlignedArena::zeroed(bytes.len(), 64).expect("cấp được");
    arena.copy_from_slice(bytes);
    arena
}

/// Descriptor thô 1-D liền của cả vùng.
fn raw(memory: &mut [u8], dtype: DType) -> MllTensor {
    let (mut shape, mut stride) = ([0i64; MLL_MAX_DIMS], [0i64; MLL_MAX_DIMS]);
    shape[0] = (memory.len() / dtype.size_bytes()) as i64;
    stride[0] = 1;
    MllTensor {
        data: memory.as_mut_ptr().cast::<c_void>(),
        dtype: dtype.code(),
        ndim: 1,
        shape,
        stride,
    }
}

/// View f32 1-D liền, `n` phần tử từ byte `offset`.
fn floats<'v>(arena: &'v ArenaMut<'_>, offset: usize, n: usize) -> TensorView<'v> {
    let (offset, size) = (offset as u64, n as u64 * 4);
    arena
        .view("t", offset, size, DType::F32.code(), &[n as i64], &[1])
        .expect("view hợp lệ")
}

fn status(result: Result<(), DispatchError>) -> MllStatus {
    match result {
        Err(DispatchError::KernelStatus { status, .. }) => status,
        other => panic!("phải là mã của kernel: {other:?}"),
    }
}

fn same(a: &[u8], b: &[u8], nan_payload_free: bool) -> bool {
    if !nan_payload_free {
        return a == b;
    }
    let (a, b) = (a.as_chunks::<4>().0, b.as_chunks::<4>().0);
    a.len() == b.len()
        && a.iter().zip(b).all(|(&x, &y)| {
            x == y || (f32::from_ne_bytes(x).is_nan() && f32::from_ne_bytes(y).is_nan())
        })
}

#[test]
fn adamw_matches_the_raw_call_bit_for_bit() {
    // 4099: đủ lớn cho đường gộp, có phần dư sau khối 8.
    for (dtype, n) in [
        (DType::F32, 4099),
        (DType::F32, 7),
        (DType::F64, 29),
        (DType::BF16, 61),
        (DType::F16, 61),
    ] {
        let start = [(1, 1.5), (2, 0.3), (3, 0.1), (4, 0.01)].map(|(seed, spread)| {
            let mut x = values(n, seed, spread);
            if seed == 4 {
                x.iter_mut().for_each(|x| *x = x.abs());
            }
            encode(dtype, &x)
        });
        let bytes = start[0].len();
        // grad, m, v trong một vùng, mỗi ô bắt đầu ở bội của 64 như vùng session.
        let slot = bytes.next_multiple_of(64);
        for path in paths() {
            let mut want = start.each_ref().map(|x| aligned(x));
            let descs = want.each_mut().map(|x| raw(x, dtype));
            let mut states = Vec::new();
            for step in [0, 1, 50_000] {
                let h = HYPER;
                // SAFETY: bốn vùng rời nhau, đủ cỡ theo descriptor, sống qua lời gọi.
                unsafe {
                    dispatch_adamw_step_checked(
                        &descs[0],
                        &descs[1],
                        &descs[2],
                        &descs[3],
                        step,
                        h.lr,
                        h.beta1,
                        h.beta2,
                        h.weight_decay,
                        h.eps,
                        path,
                        &[],
                        std::ptr::null_mut(),
                        0,
                    )
                }
                .expect("kernel C");
                states.push(want.each_ref().map(|x| x.to_vec()));
            }
            for mode in modes() {
                let mut step_arena = aligned(&start[0]);
                let mut session = AlignedArena::zeroed(3 * slot, 64).expect("cấp được");
                for (k, x) in start[1..].iter().enumerate() {
                    session[k * slot..][..bytes].copy_from_slice(x);
                }
                for (step, want) in [0, 1, 50_000].into_iter().zip(&states) {
                    {
                        let (params, rest) =
                            (ArenaMut::new(&mut step_arena), ArenaMut::new(&mut session));
                        let forbidden = [params.addr_range(), rest.addr_range()];
                        let at = |k: usize| {
                            let (offset, size) = ((k * slot) as u64, bytes as u64);
                            rest.view("t", offset, size, dtype.code(), &[n as i64], &[1])
                                .expect("view hợp lệ")
                        };
                        let tensors = AdamwTensors {
                            param: params
                                .view("p", 0, bytes as u64, dtype.code(), &[n as i64], &[1])
                                .expect("view hợp lệ"),
                            grad: at(0),
                            exp_avg: at(1),
                            exp_avg_sq: at(2),
                        };
                        let mut env = CallEnv::new(path, &forbidden, &mut []).expect("làn chạy");
                        adamw_step(&mut env, mode, &tensors, &AdamwParams { step, ..HYPER })
                            .expect("AdamW");
                    }
                    let free = mode != CodegenMode::Off;
                    let what = format!("{dtype:?} {n} {path:?} {mode:?} bước {step}");
                    assert!(same(&step_arena, &want[0], free), "{what}: param");
                    for (k, want) in want[1..].iter().enumerate() {
                        let got = &session[k * slot..][..bytes];
                        assert!(same(got, want, free), "{what}: ô {k} của session");
                    }
                }
            }
        }
    }
}

/// Mọi cặp chồng nhau, kể cả moment trỏ vào grad và chồng một phần, tới kernel và bị chối bằng
/// `MLL_E_ALIAS` trước khi ghi; cả khi đường gộp đang bật.
#[test]
fn overlapping_adamw_tensors_are_alias_errors_and_write_nothing() {
    let n = 4100;
    let bytes = n * 4;
    let fill: Vec<u8> = encode(DType::F32, &values(5 * n, 5, 1.0));
    for path in paths() {
        for mode in modes() {
            for offsets in [
                // m trỏ vào grad.
                [0, bytes, bytes, 3 * bytes],
                [0, 0, 2 * bytes, 3 * bytes],
                [0, bytes, 2 * bytes, 2 * bytes],
                [0, bytes, 2 * bytes, 0],
                // Chồng đúng một phần tử.
                [0, bytes - 4, 2 * bytes, 3 * bytes],
                [0, bytes, 2 * bytes, 3 * bytes - 4],
            ] {
                let mut memory = aligned(&fill);
                let got = {
                    let arena = ArenaMut::new(&mut memory);
                    let [param, grad, exp_avg, exp_avg_sq] =
                        offsets.map(|offset| floats(&arena, offset, n));
                    let tensors = AdamwTensors {
                        param,
                        grad,
                        exp_avg,
                        exp_avg_sq,
                    };
                    let mut env = CallEnv::new(path, &[], &mut []).expect("làn chạy");
                    adamw_step(&mut env, mode, &tensors, &HYPER)
                };
                assert_eq!(status(got), MLL_E_ALIAS, "{path:?} {mode:?} {offsets:?}");
                assert!(memory[..] == fill[..], "{path:?} {mode:?} {offsets:?}");
            }
        }
    }
}

/// Một toán hạng sai ở từng vị trí: dtype, shape, hay stride 0 ở tensor bị ghi.
#[test]
fn each_adamw_tensor_is_checked() {
    let n = 4096usize;
    let bytes = n * 4;
    let fill = encode(DType::F32, &values(4 * n, 6, 1.0));
    let dense = (DType::F32, [n as i64, 1], [1, 1]);
    for (bad, want, positions) in [
        ((DType::I32, dense.1, dense.2), MLL_E_DTYPE, 0..4),
        ((DType::F32, [n as i64 - 1, 1], [1, 1]), MLL_E_SHAPE, 0..4),
        ((DType::F32, dense.1, [0, 1]), MLL_E_LAYOUT, 2..4),
    ] {
        for (path, mode) in paths()
            .into_iter()
            .flat_map(|path| modes().map(move |mode| (path, mode)))
        {
            for at in positions.clone() {
                let mut memory = aligned(&fill);
                let got = {
                    let arena = ArenaMut::new(&mut memory);
                    let [param, grad, exp_avg, exp_avg_sq] = std::array::from_fn(|k| {
                        let (dtype, shape, stride) = if k == at { bad } else { dense };
                        let (offset, size) = ((k * bytes) as u64, bytes as u64);
                        arena
                            .view("t", offset, size, dtype.code(), &shape, &stride)
                            .expect("view hợp lệ")
                    });
                    let tensors = AdamwTensors {
                        param,
                        grad,
                        exp_avg,
                        exp_avg_sq,
                    };
                    let mut env = CallEnv::new(path, &[], &mut []).expect("làn chạy");
                    adamw_step(&mut env, mode, &tensors, &HYPER)
                };
                assert_eq!(status(got), want, "{path:?} {mode:?} tensor {at}");
                assert!(memory[..] == fill[..], "{path:?} {mode:?} tensor {at}");
            }
        }
    }
}

/// Buffer ngắn hay lệch căn không thành view được, nên không tới được kernel.
#[test]
fn short_and_misaligned_buffers_never_become_operands() {
    let mut memory = AlignedArena::zeroed(64, 64).expect("cấp được");
    let arena = ArenaMut::new(&mut memory);
    for (offset, size, n, want) in [
        (0, 68, 17, "exceeds the 64 byte step arena"),
        (32, 64, 16, "exceeds the 64 byte step arena"),
        (0, 32, 16, "view spans 64 bytes, planned slice holds 32"),
        (2, 32, 8, "not aligned to its 4 byte element"),
    ] {
        match arena.view("grad", offset, size, DType::F32.code(), &[n], &[1]) {
            Err(DispatchError::DescriptorInsideArena { detail }) => {
                assert!(detail.contains(want), "{detail}");
            }
            other => panic!("{offset} + {size}: {other:?}"),
        }
    }
}

#[test]
fn unscale_matches_the_raw_call_and_reports_non_finite_input() {
    let plain: Vec<f32> = (0..37).map(|i| i as f32 * 0.37 - 5.0).collect();
    let with = |at: usize, x: f32| {
        let mut out = plain.clone();
        out[at] = x;
        out
    };
    for (what, input, inv, want) in [
        ("hữu hạn", plain.clone(), 1.0 / 1024.0, false),
        ("dưới chuẩn", with(3, 1.0e-42), 0.5, false),
        // Tích tràn không bật cờ: kiểm đứng trước phép nhân.
        ("tích tràn", with(3, 3.0e38), 1.0e30, false),
        ("NaN ở phần dư", with(36, f32::NAN), 0.5, true),
        ("inf", with(0, f32::INFINITY), 0.5, true),
        ("-inf", with(9, f32::NEG_INFINITY), 0.5, true),
        ("nhiều giá trị", values(37, 2, 1.0), 0.25, true),
    ] {
        for dtype in [DType::F32, DType::F64, DType::BF16, DType::F16] {
            // 3e38 thành inf khi đổi sang f16.
            let want = want || (dtype == DType::F16 && what == "tích tràn");
            for path in paths() {
                let bytes = encode(dtype, &input);
                let mut raw_grad = aligned(&bytes);
                let mut flag = [0.0f32];
                let desc = raw(&mut raw_grad, dtype);
                let found = MllTensor {
                    data: flag.as_mut_ptr().cast(),
                    dtype: DType::F32.code(),
                    ndim: 0,
                    shape: [0; MLL_MAX_DIMS],
                    stride: [0; MLL_MAX_DIMS],
                };
                // SAFETY: grad và cờ rời nhau, đủ cỡ, sống qua lời gọi.
                unsafe {
                    let ws = std::ptr::null_mut();
                    dispatch_amp_unscale_check_checked(&desc, &found, inv, path, &[], ws, 0)
                }
                .expect("kernel C");

                let mut memory = aligned(&bytes);
                let got = {
                    let arena = ArenaMut::new(&mut memory);
                    let shape = [input.len() as i64];
                    let size = bytes.len() as u64;
                    let grad = arena
                        .view("grad", 0, size, dtype.code(), &shape, &[1])
                        .expect("view hợp lệ");
                    let mut env = CallEnv::new(path, &[], &mut []).expect("làn chạy");
                    unscale_check(&mut env, &grad, inv).expect("unscale")
                };
                assert_eq!(got, want, "{what} {dtype:?} {path:?}");
                assert_eq!(flag[0] != 0.0, want, "{what} {dtype:?} {path:?}");
                assert!(memory[..] == raw_grad[..], "{what} {dtype:?} {path:?}");
            }
        }
    }
}

#[test]
fn unscale_rejects_bad_scale_and_empty_grad_is_finite() {
    let mut memory = aligned(&encode(DType::F32, &[1.0, 2.0, 3.0, 4.0]));
    let before = memory.to_vec();
    for path in paths() {
        {
            let arena = ArenaMut::new(&mut memory);
            let mut env = CallEnv::new(path, &[], &mut []).expect("làn chạy");
            for inv in [f64::NAN, f64::INFINITY, 1.0e39] {
                let got = unscale_check(&mut env, &floats(&arena, 0, 4), inv);
                assert!(
                    matches!(got, Err(DispatchError::ScalarOutOfRange { .. })),
                    "{got:?}"
                );
            }
            assert_eq!(
                unscale_check(&mut env, &floats(&arena, 16, 0), 0.5),
                Ok(false)
            );
        }
        assert_eq!(memory[..], before[..]);
    }
}

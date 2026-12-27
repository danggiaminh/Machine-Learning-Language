//! Backward attention làn nhanh gom nhiều hàng khi workspace đủ rộng. Kết quả
//! phải trùng từng bit với đường một hàng (workspace đúng mức tối thiểu).

use mll_backend_cpu::cpu_features::check_fast_cpu;
use mll_backend_cpu::ffi::{MLL_MAX_DIMS, MllTensor};
use mll_backend_cpu::kernels::{
    mll_dense_attention_backward_avx2, mll_dense_attention_backward_avx2_workspace,
    mll_dense_attention_backward_workspace,
};
use mll_core::dtype::DType;
use std::ffi::c_void;

fn desc(data: &mut [f32], shape: &[usize]) -> MllTensor {
    let mut out_shape = [0i64; MLL_MAX_DIMS];
    let mut stride = [0i64; MLL_MAX_DIMS];
    let mut step = 1i64;
    for (axis, extent) in shape.iter().enumerate().rev() {
        out_shape[axis] = *extent as i64;
        stride[axis] = step;
        step *= *extent as i64;
    }
    MllTensor {
        data: data.as_mut_ptr().cast::<c_void>(),
        dtype: DType::F32.code(),
        ndim: shape.len() as i32,
        shape: out_shape,
        stride,
    }
}

fn values(seed: u32, n: usize, spread: f32) -> Vec<f32> {
    let mut state = seed;
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 8) as f32 / (1u32 << 23) as f32 - 1.0) * spread
        })
        .collect()
}

struct Case {
    /// Chiều batch của q/grad và của k/v (1: broadcast).
    heads: usize,
    kv_heads: usize,
    l: usize,
    s: usize,
    d: usize,
    causal: i32,
    /// (tensor q=0, k=1, v=2, grad_out=3; vị trí; giá trị).
    poke: &'static [(usize, usize, f32)],
}

const CASES: &[Case] = &[
    Case {
        heads: 1,
        kv_heads: 1,
        l: 37,
        s: 37,
        d: 19,
        causal: 1,
        poke: &[],
    },
    Case {
        heads: 1,
        kv_heads: 1,
        l: 24,
        s: 41,
        d: 64,
        causal: 0,
        poke: &[],
    },
    Case {
        heads: 1,
        kv_heads: 1,
        l: 41,
        s: 12,
        d: 8,
        causal: 1,
        poke: &[],
    },
    Case {
        heads: 3,
        kv_heads: 3,
        l: 17,
        s: 17,
        d: 40,
        causal: 1,
        poke: &[],
    },
    Case {
        heads: 3,
        kv_heads: 1,
        l: 11,
        s: 23,
        d: 33,
        causal: 0,
        poke: &[],
    },
    Case {
        heads: 1,
        kv_heads: 1,
        l: 1,
        s: 1,
        d: 1,
        causal: 1,
        poke: &[],
    },
    Case {
        heads: 1,
        kv_heads: 1,
        l: 9,
        s: 9,
        d: 16,
        causal: 1,
        poke: &[(1, 3 * 16, f32::NAN)],
    },
    Case {
        heads: 2,
        kv_heads: 2,
        l: 20,
        s: 20,
        d: 24,
        causal: 0,
        poke: &[
            (1, 5, f32::INFINITY),
            (0, 100, f32::NEG_INFINITY),
            (3, 7, -0.0),
            (2, 9, 1.0e-42),
        ],
    },
];

/// grad_q, grad_k, grad_v nối liền, theo byte workspace được cấp.
fn run(case: &Case, extra_workspace: bool) -> Vec<u32> {
    let (l, s, d) = (case.l, case.s, case.d);
    let (nq, nk) = (case.heads * l * d, case.kv_heads * s * d);
    let mut inputs = [
        values(1, nq, 1.3),
        values(2, nk, 0.7),
        values(3, nk, 2.0),
        values(4, nq, 1.0),
    ];
    for &(tensor, at, value) in case.poke {
        inputs[tensor][at] = value;
    }
    let mut gq = vec![7.0f32; nq];
    let mut gk = vec![7.0f32; nk];
    let mut gv = vec![7.0f32; nk];
    let q_shape = [case.heads, l, d];
    let k_shape = [case.kv_heads, s, d];
    let [q, k, v, go] = &mut inputs;
    let t = [
        desc(&mut gq, &q_shape),
        desc(&mut gk, &k_shape),
        desc(&mut gv, &k_shape),
        desc(go, &q_shape),
        desc(q, &q_shape),
        desc(k, &k_shape),
        desc(v, &k_shape),
    ];
    // SAFETY: descriptor hợp lệ; hàm workspace chỉ đọc descriptor.
    let (base, wide) = unsafe {
        (
            mll_dense_attention_backward_workspace(&t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6]),
            mll_dense_attention_backward_avx2_workspace(
                &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6],
            ),
        )
    };
    assert!(base > 0 && wide >= base, "workspace: {base} {wide}");
    let bytes = if extra_workspace { wide } else { base };
    let mut ws = vec![0u8; bytes + 64];
    let at = ws.as_mut_ptr().align_offset(64);
    // SAFETY: bảy buffer và ws rời nhau, đủ cỡ; ws căn 64, dài `bytes`.
    let status = unsafe {
        mll_dense_attention_backward_avx2(
            &t[0],
            &t[1],
            &t[2],
            &t[3],
            &t[4],
            &t[5],
            &t[6],
            0.25,
            case.causal,
            ws.as_mut_ptr().add(at).cast::<c_void>(),
            bytes,
        )
    };
    assert_eq!(status, 0, "kernel phải trả MLL_OK");
    gq.iter()
        .chain(&gk)
        .chain(&gv)
        .map(|x| x.to_bits())
        .collect()
}

#[test]
fn blocked_backward_matches_single_row_bit_for_bit() {
    if check_fast_cpu().is_err() {
        return;
    }
    for (i, case) in CASES.iter().enumerate() {
        let (single, blocked) = (run(case, false), run(case, true));
        let hash = blocked.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, w| {
            (h ^ u64::from(*w)).wrapping_mul(0x0100_0000_01b3)
        });
        println!("ca {i}: {hash:016x}");
        assert!(single == blocked, "ca {i}: lệch bit");
    }
}

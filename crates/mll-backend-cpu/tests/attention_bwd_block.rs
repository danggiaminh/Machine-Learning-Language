//! Backward attention làn nhanh gom nhiều hàng khi workspace đủ rộng. Kết quả
//! phải trùng từng bit với đường một hàng (workspace đúng mức tối thiểu).

use mll_backend_cpu::cpu_features::check_fast_cpu;
use mll_backend_cpu::ffi::{MLL_E_ALIAS, MLL_MAX_DIMS, MLL_OK, MllTensor};
use mll_backend_cpu::kernels::{
    mll_dense_attention_backward, mll_dense_attention_backward_avx2,
    mll_dense_attention_backward_avx2_workspace, mll_dense_attention_backward_workspace,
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

// ---------------------------------------------------------------------------
// Tensor đặt trong vùng ws sau `need` (M-1): gom hàng không được ghi đè tensor.
// L = S = D = 8, một đầu, causal, scale 0.35. Grad khởi tạo 0 như harness.
// ---------------------------------------------------------------------------

const BLK: usize = 8;
const BLK_N: usize = BLK * BLK;
const BLK_ARENA: usize = 4096;
const BLK_SCALE: f64 = 0.35;
const BLK_CAUSAL: i32 = 1;
/// Thứ tự tensor: grad_q, grad_k, grad_v, grad_out, q, k, v.
const IDX_V: usize = 6;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Lane {
    Ref,
    Fast,
}

/// p[i] = c * (((i*7919) % 101) - 50) / 50, cùng công thức với harness.
fn block_pattern(c: f32) -> Vec<f32> {
    (0..BLK_N)
        .map(|i| c * (((i * 7919) % 101) as f32 - 50.0) / 50.0)
        .collect()
}

/// Grad bằng 0; grad_out 1.0, q 0.5, k 0.25, v 0.75.
fn block_initial() -> [Vec<f32>; 7] {
    [
        vec![0.0; BLK_N],
        vec![0.0; BLK_N],
        vec![0.0; BLK_N],
        block_pattern(1.0),
        block_pattern(0.5),
        block_pattern(0.25),
        block_pattern(0.75),
    ]
}

fn desc_raw(data: *mut c_void, shape: &[usize]) -> MllTensor {
    let mut out_shape = [0i64; MLL_MAX_DIMS];
    let mut stride = [0i64; MLL_MAX_DIMS];
    let mut step = 1i64;
    for (axis, extent) in shape.iter().enumerate().rev() {
        out_shape[axis] = *extent as i64;
        stride[axis] = step;
        step *= *extent as i64;
    }
    MllTensor {
        data,
        dtype: DType::F32.code(),
        ndim: shape.len() as i32,
        shape: out_shape,
        stride,
    }
}

fn block_descs(p: &[*mut f32; 7]) -> [MllTensor; 7] {
    let shape = [1, BLK, BLK];
    std::array::from_fn(|i| desc_raw(p[i].cast::<c_void>(), &shape))
}

/// Kết quả một lần gọi: status, 7 tensor sau gọi, bộ đệm ws đầy đủ và vị trí căn 64.
struct BlockRun {
    status: i32,
    tensors: [Vec<f32>; 7],
    arena: Vec<u8>,
    at: usize,
    need: usize,
    wide: usize,
}

fn read_f32(bytes: &[u8]) -> Vec<f32> {
    let (chunks, rest) = bytes.as_chunks::<4>();
    assert!(rest.is_empty(), "độ dài byte không chia hết cho 4");
    chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Gọi một làn với các tensor rời ws, trừ `placed` = (chỉ số, offset byte so với
/// ws + need) được đặt trong ws. `ws_fill` điền sẵn ws; `ws_bytes` mặc định là `wide`.
fn block_run(
    lane: Lane,
    placed: Option<(usize, isize)>,
    ws_fill: u8,
    ws_bytes: Option<usize>,
) -> BlockRun {
    let mut sep = block_initial();
    let sep_ptrs: [*mut f32; 7] = std::array::from_fn(|i| sep[i].as_mut_ptr());
    let (need, wide) = {
        let t = block_descs(&sep_ptrs);
        // SAFETY: descriptor hợp lệ; hàm workspace chỉ đọc descriptor.
        unsafe {
            (
                mll_dense_attention_backward_workspace(
                    &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6],
                ),
                mll_dense_attention_backward_avx2_workspace(
                    &t[0], &t[1], &t[2], &t[3], &t[4], &t[5], &t[6],
                ),
            )
        }
    };
    let mut arena = vec![ws_fill; BLK_ARENA];
    let base = arena.as_mut_ptr();
    let at = base.align_offset(64);
    // SAFETY: at < 64 nằm trong arena dài BLK_ARENA.
    let ws = unsafe { base.add(at) };
    let mut ptrs = sep_ptrs;
    if let Some((idx, off)) = placed {
        let byte = (need as isize + off) as usize;
        let bytes: Vec<u8> = sep[idx].iter().flat_map(|x| x.to_le_bytes()).collect();
        // SAFETY: byte + 4*BLK_N nằm trong arena; ghi trước khi kernel chạy.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), ws.add(byte), bytes.len());
            ptrs[idx] = ws.add(byte).cast::<f32>();
        }
    }
    let t = block_descs(&ptrs);
    let bytes = ws_bytes.unwrap_or(wide);
    // SAFETY: descriptor trỏ vào bộ nhớ sống; ws có `bytes` byte căn 64 trong arena.
    let status = unsafe {
        match lane {
            Lane::Ref => mll_dense_attention_backward(
                &t[0],
                &t[1],
                &t[2],
                &t[3],
                &t[4],
                &t[5],
                &t[6],
                BLK_SCALE,
                BLK_CAUSAL,
                ws.cast::<c_void>(),
                bytes,
            ),
            Lane::Fast => mll_dense_attention_backward_avx2(
                &t[0],
                &t[1],
                &t[2],
                &t[3],
                &t[4],
                &t[5],
                &t[6],
                BLK_SCALE,
                BLK_CAUSAL,
                ws.cast::<c_void>(),
                bytes,
            ),
        }
    };
    let tensors: [Vec<f32>; 7] = std::array::from_fn(|i| match placed {
        Some((idx, off)) if idx == i => {
            let byte = at + (need as isize + off) as usize;
            read_f32(&arena[byte..byte + 4 * BLK_N])
        }
        _ => sep[i].clone(),
    });
    BlockRun {
        status,
        tensors,
        arena,
        at,
        need,
        wide,
    }
}

/// Độ dài (tính từ need) của phần ws bị ghi, bỏ qua vùng của tensor v đặt trong ws.
fn written_extent(r: &BlockRun, v_off: Option<usize>, fill: u8) -> usize {
    let region = &r.arena[r.at + r.need..];
    let in_v = |i: usize| v_off.is_some_and(|v| (v..v + 4 * BLK_N).contains(&i));
    region
        .iter()
        .enumerate()
        .rev()
        .find(|&(i, &b)| b != fill && !in_v(i))
        .map_or(0, |(i, _)| i + 1)
}

fn assert_grads_match(got: &BlockRun, want: &BlockRun, what: &str) {
    for (i, (g, w)) in got.tensors.iter().zip(&want.tensors).take(3).enumerate() {
        assert_eq!(bits(g), bits(w), "{what}: grad {i} lệch bit");
    }
}

#[test]
fn v_placed_after_need_inside_ws_is_not_overwritten() {
    if check_fast_cpu().is_err() {
        return;
    }
    let separate = block_run(Lane::Fast, None, 0, None);
    assert_eq!(separate.status, MLL_OK);
    assert!(
        separate.need + 4 * BLK_N <= separate.wide,
        "bố cục: v phải nằm trong wide sau need"
    );
    let placed = block_run(Lane::Fast, Some((IDX_V, separate.need as isize)), 0, None);
    assert_eq!(placed.status, MLL_OK);
    assert_eq!(
        bits(&placed.tensors[IDX_V]),
        bits(&block_pattern(0.75)),
        "v đổi khi đặt tại ws+need"
    );
    assert_eq!(placed.tensors[0][0], 0.0, "grad_q[0]");
    assert!(
        (placed.tensors[1][0] - 0.0477021).abs() <= 1e-6,
        "grad_k[0] = {}",
        placed.tensors[1][0]
    );
    assert!(
        (placed.tensors[2][0] + 0.938103).abs() <= 1e-6,
        "grad_v[0] = {}",
        placed.tensors[2][0]
    );
    assert_grads_match(&placed, &separate, "v tại ws+need");
}

#[test]
fn every_tensor_placed_after_need_keeps_status_inputs_and_grads() {
    if check_fast_cpu().is_err() {
        return;
    }
    let separate = block_run(Lane::Fast, None, 0, None);
    let row = ((separate.wide - separate.need) / 7) as isize;
    let offs = [
        0,
        4,
        row - 4,
        row,
        row + 4,
        3 * row,
        7 * row - 4,
        7 * row,
        7 * row + 64,
    ];
    let initial = block_initial();
    for idx in 0..7 {
        for off in offs {
            let r = block_run(Lane::Fast, Some((idx, off)), 0, None);
            assert_eq!(r.status, MLL_OK, "tensor {idx} tại ws+need{off:+}");
            for i in 3..7 {
                assert_eq!(
                    bits(&r.tensors[i]),
                    bits(&initial[i]),
                    "tensor {idx} tại ws+need{off:+}: đầu vào {i} đổi"
                );
            }
            assert_grads_match(&r, &separate, &format!("tensor {idx} tại ws+need{off:+}"));
        }
    }
}

#[test]
fn v_overlapping_workspace_start_is_mll_e_alias_on_both_lanes() {
    if check_fast_cpu().is_err() {
        return;
    }
    for lane in [Lane::Ref, Lane::Fast] {
        for off in [-4isize, -640] {
            let r = block_run(lane, Some((IDX_V, off)), 0, None);
            assert_eq!(
                r.status,
                MLL_E_ALIAS,
                "{}: v tại ws+need{off:+}",
                if lane == Lane::Ref { "ref" } else { "fast" }
            );
        }
    }
}

#[test]
fn gather_rows_keep_writing_past_need_and_stop_before_v() {
    if check_fast_cpu().is_err() {
        return;
    }
    let separate = block_run(Lane::Fast, None, 0xA5, None);
    assert_eq!(separate.status, MLL_OK);
    assert!(
        written_extent(&separate, None, 0xA5) > 0,
        "gom hàng phải ghi sau need khi tensor rời ws"
    );
    let row = (separate.wide - separate.need) / 7;
    for off in [0, row, 2 * row, 5 * row, 7 * row] {
        let r = block_run(Lane::Fast, Some((IDX_V, off as isize)), 0xA5, None);
        assert_eq!(r.status, MLL_OK, "v tại need+{off}");
        assert_eq!(
            bits(&r.tensors[IDX_V]),
            bits(&block_pattern(0.75)),
            "v bị chạm tại need+{off}"
        );
        assert_grads_match(&r, &separate, &format!("v tại need+{off}"));
        if off >= row {
            assert!(
                written_extent(&r, Some(off), 0xA5) > 0,
                "v tại need+{off}: gom hàng phải vẫn ghi sau need"
            );
        }
    }
}

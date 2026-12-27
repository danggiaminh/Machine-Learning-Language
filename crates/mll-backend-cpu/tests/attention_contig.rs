//! Attention làn ref: tensor liền khối và tensor xếp cách quãng theo chiều D
//! (stride 2) phải cho đúng từng bit. Hai cách xếp đi hai đường tính khác nhau
//! trong kernel, nên đây là kiểm tra chéo giữa hai đường.

use mll_backend_cpu::dispatch::{
    dispatch_dense_attention_backward_checked, dispatch_dense_attention_checked,
};
use mll_backend_cpu::ffi::{MLL_MAX_DIMS, MllTensor};
use mll_core::dtype::DType;
use mll_core::plan::KernelPath;
use std::ffi::c_void;

/// Ma trận `rows` x `cols` f32 với stride cột `step` (1: liền khối).
struct Mat {
    rows: usize,
    cols: usize,
    step: usize,
    data: Vec<f32>,
}

impl Mat {
    fn new(rows: usize, cols: usize, step: usize, values: &[f32]) -> Self {
        let mut data = vec![0.0; rows * cols * step];
        for (i, v) in values.iter().enumerate() {
            data[i * step] = *v;
        }
        Mat {
            rows,
            cols,
            step,
            data,
        }
    }

    fn desc(&mut self) -> MllTensor {
        let mut shape = [0i64; MLL_MAX_DIMS];
        let mut stride = [0i64; MLL_MAX_DIMS];
        (shape[0], shape[1]) = (self.rows as i64, self.cols as i64);
        (stride[0], stride[1]) = ((self.cols * self.step) as i64, self.step as i64);
        MllTensor {
            data: self.data.as_mut_ptr().cast::<c_void>(),
            dtype: DType::F32.code(),
            ndim: 2,
            shape,
            stride,
        }
    }

    /// Bit của các phần tử logic, theo hàng rồi cột.
    fn bits(&self) -> Vec<u32> {
        self.data
            .iter()
            .step_by(self.step)
            .map(|x| x.to_bits())
            .collect()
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
    l: usize,
    s: usize,
    d: usize,
    causal: i32,
    /// Giá trị đặc biệt ghi vào (tensor q=0, k=1, v=2, grad_out=3; vị trí).
    poke: &'static [(usize, usize, f32)],
}

/// out, grad_q, grad_k, grad_v của một ca, xếp theo stride cột `step`.
fn run(case: &Case, step: usize) -> [Vec<u32>; 4] {
    let (l, s, d) = (case.l, case.s, case.d);
    let mut inputs = [
        values(1, l * d, 1.3),
        values(2, s * d, 0.7),
        values(3, s * d, 2.0),
        values(4, l * d, 1.0),
    ];
    for &(tensor, at, value) in case.poke {
        inputs[tensor][at] = value;
    }
    let mut q = Mat::new(l, d, step, &inputs[0]);
    let mut k = Mat::new(s, d, step, &inputs[1]);
    let mut v = Mat::new(s, d, step, &inputs[2]);
    let mut go = Mat::new(l, d, step, &inputs[3]);
    let zero_l = vec![0.0; l * d];
    let zero_s = vec![0.0; s * d];
    let mut out = Mat::new(l, d, step, &zero_l);
    let mut gq = Mat::new(l, d, step, &zero_l);
    let mut gk = Mat::new(s, d, step, &zero_s);
    let mut gv = Mat::new(s, d, step, &zero_s);
    let mut ws = vec![0u64; (s + d) * d + 4096];
    let ws_bytes = ws.len() * 8;
    let ws_ptr = {
        let raw = ws.as_mut_ptr().cast::<u8>();
        raw.wrapping_add(raw.align_offset(64)).cast::<c_void>()
    };
    let ws_len = ws_bytes - 64;
    let (qd, kd, vd, god) = (q.desc(), k.desc(), v.desc(), go.desc());
    let (od, gqd, gkd, gvd) = (out.desc(), gq.desc(), gk.desc(), gv.desc());
    // SAFETY: mọi buffer rời nhau, đủ cỡ theo shape/stride và sống suốt hai lời
    // gọi; ws căn 64, đủ dài.
    unsafe {
        dispatch_dense_attention_checked(
            &od,
            &qd,
            &kd,
            &vd,
            0.25,
            case.causal,
            KernelPath::Ref,
            &[],
            ws_ptr,
            ws_len,
        )
        .expect("forward phải Ok");
        dispatch_dense_attention_backward_checked(
            &gqd,
            &gkd,
            &gvd,
            &god,
            &qd,
            &kd,
            &vd,
            0.25,
            case.causal,
            &[],
            ws_ptr,
            ws_len,
        )
        .expect("backward phải Ok");
    }
    [out.bits(), gq.bits(), gk.bits(), gv.bits()]
}

#[test]
fn contiguous_attention_matches_strided_bit_for_bit() {
    let cases = [
        Case {
            l: 9,
            s: 9,
            d: 7,
            causal: 1,
            poke: &[],
        },
        Case {
            l: 6,
            s: 11,
            d: 16,
            causal: 0,
            poke: &[],
        },
        Case {
            l: 13,
            s: 13,
            d: 3,
            causal: 1,
            poke: &[],
        },
        Case {
            l: 5,
            s: 5,
            d: 1,
            causal: 1,
            poke: &[],
        },
        // k có vô cùng và NaN giữa hàng: nhánh dừng max ở NaN đầu tiên.
        Case {
            l: 10,
            s: 10,
            d: 8,
            causal: 0,
            poke: &[(1, 6 * 8 + 3, f32::NAN)],
        },
        Case {
            l: 10,
            s: 10,
            d: 8,
            causal: 1,
            poke: &[(1, 2 * 8, f32::INFINITY), (0, 3 * 8 + 1, f32::NEG_INFINITY)],
        },
        // NaN ngay hàng k đầu tiên.
        Case {
            l: 7,
            s: 7,
            d: 5,
            causal: 0,
            poke: &[(1, 2, f32::NAN)],
        },
        Case {
            l: 8,
            s: 8,
            d: 12,
            causal: 1,
            poke: &[(3, 17, f32::NAN), (2, 40, -0.0)],
        },
    ];
    for (i, case) in cases.iter().enumerate() {
        let (contiguous, strided) = (run(case, 1), run(case, 2));
        for (name, (a, b)) in ["out", "grad_q", "grad_k", "grad_v"]
            .iter()
            .zip(contiguous.iter().zip(&strided))
        {
            assert!(a == b, "ca {i}: {name} lệch bit giữa hai cách xếp");
        }
    }
}

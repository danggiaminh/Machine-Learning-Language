//! `rmsnorm`, `layernorm`, `rope`, `max`, `dense_attention` và backward của nó, `paged_attention`: làn
//! `fast` trùng bit với `ref` cả khi đầu vào có NaN khác dấu và payload, ở mọi dtype số thực, chiều cuối liền khối lẫn theo
//! stride.
//!
//! Khi hai toán hạng cùng là NaN, bit của kết quả phụ thuộc thứ tự toán hạng mà trình dịch chọn, nên
//! chỉ so hai làn với nhau, không ghi sẵn mẫu bit.
//!
//! `matmul` so hai làn ở `matmul_runtime_shapes.rs`, vì cần init OpenBLAS; ở đây chỉ kiểm hàm quét NaN.

use std::ffi::c_void;
use std::ptr::null_mut;

use mll_backend_cpu::cpu_features::check_fast_cpu;
use mll_backend_cpu::ffi::{MLL_OK, MllTensor};
use mll_backend_cpu::kernels::*;

/// Một dtype số thực: mã, số byte, hai NaN khác dấu và payload, `inf`, và cách mã hoá số nhỏ.
#[derive(Clone, Copy, Debug)]
struct Real {
    dtype: i32,
    bytes: usize,
    nans: [u64; 2],
    inf: u64,
    /// Mẫu bit của 1, 2, 3, 0.5, -1.5.
    values: [u64; 5],
}

const REALS: [Real; 4] = [
    Real {
        dtype: 1,
        bytes: 8,
        nans: [0x7ff8_0000_0000_0001, 0xfff8_0000_0000_0002],
        inf: 0x7ff0_0000_0000_0000,
        values: [
            0x3ff0_0000_0000_0000,
            0x4000_0000_0000_0000,
            0x4008_0000_0000_0000,
            0x3fe0_0000_0000_0000,
            0xbff8_0000_0000_0000,
        ],
    },
    Real {
        dtype: 2,
        bytes: 4,
        nans: [0x7fc0_0001, 0xffc0_0002],
        inf: 0x7f80_0000,
        values: [
            0x3f80_0000,
            0x4000_0000,
            0x4040_0000,
            0x3f00_0000,
            0xbfc0_0000,
        ],
    },
    Real {
        dtype: 3,
        bytes: 2,
        nans: [0x7fc1, 0xffc2],
        inf: 0x7f80,
        values: [0x3f80, 0x4000, 0x4040, 0x3f00, 0xbfc0],
    },
    Real {
        dtype: 4,
        bytes: 2,
        nans: [0x7e01, 0xfe02],
        inf: 0x7c00,
        values: [0x3c00, 0x4000, 0x4200, 0x3800, 0xbe00],
    },
];

/// Buffer `rows` x `cols`, chiều cuối cách nhau `step` phần tử, căn 8.
struct Buf {
    data: Vec<u64>,
    desc: MllTensor,
}

fn buf(real: Real, shape: &[usize], step: usize, at: impl Fn(usize) -> u64) -> Buf {
    let numel: usize = shape.iter().product();
    let mut data = vec![0u64; (numel * step * real.bytes).div_ceil(8) + 1];
    let base = data.as_mut_ptr().cast::<u8>();
    for i in 0..numel {
        let bits = at(i).to_le_bytes();
        // SAFETY: i * step * bytes + bytes nằm trong buffer vừa cấp.
        unsafe {
            std::ptr::copy_nonoverlapping(
                bits.as_ptr(),
                base.add(i * step * real.bytes),
                real.bytes,
            );
        }
    }
    let mut desc = MllTensor {
        data: base.cast::<c_void>(),
        dtype: real.dtype,
        ndim: i32::try_from(shape.len()).unwrap(),
        shape: [0; 8],
        stride: [0; 8],
    };
    let mut stride = step as i64;
    for (d, &n) in shape.iter().enumerate().rev() {
        desc.shape[d] = n as i64;
        desc.stride[d] = stride;
        stride *= n as i64;
    }
    Buf { data, desc }
}

/// Số thường, có NaN thứ nhất ở các chỉ số của `first`, NaN thứ hai ở `second`.
fn filled(real: Real, first: Vec<usize>, second: Vec<usize>) -> impl Fn(usize) -> u64 {
    move |i| {
        if first.contains(&i) {
            real.nans[0]
        } else if second.contains(&i) {
            real.nans[1]
        } else {
            real.values[i % real.values.len()]
        }
    }
}

/// Chạy hai làn vào hai buffer giống nhau rồi so từng byte, kể cả khe giữa các phần tử. Trả bản
/// của `ref`.
fn same_bits(
    what: &str,
    real: Real,
    shape: &[usize],
    step: usize,
    run: impl Fn(bool, &MllTensor) -> i32,
) -> Vec<u64> {
    let [want, got] = [false, true].map(|fast| {
        let out = buf(real, shape, step, |_| 0);
        assert_eq!(run(fast, &out.desc), MLL_OK, "{what} fast={fast}");
        out.data
    });
    assert!(want == got, "{what}: ref={want:x?} fast={got:x?}");
    want
}

/// Vị trí NaN trong hai hàng `d` phần tử: đầu, khối 8, đuôi, hai NaN cạnh nhau, và không có NaN.
fn placements(d: usize) -> Vec<(Vec<usize>, Vec<usize>)> {
    vec![
        (vec![], vec![]),
        (vec![0], vec![1]),
        (vec![1], vec![0]),
        (vec![d - 1], vec![d / 2]),
        (vec![d + 1, 2 * d - 1], vec![d, d + d / 2]),
        (vec![0, d], vec![d / 2, d + 1]),
    ]
}

const DIMS: [usize; 5] = [2, 8, 16, 34, 70];

#[test]
fn norms_match_ref_bits_with_nan() {
    if check_fast_cpu().is_err() {
        return;
    }
    for real in REALS {
        for d in DIMS {
            for step in [1, 3] {
                for (p, n) in placements(d) {
                    // NaN trong weight, bias gặp NaN của x ở cùng phần tử.
                    for (wp, wn) in [(vec![], vec![]), (vec![d - 1], vec![0])] {
                        let what = format!("{real:?} d={d} step={step} x={p:?}/{n:?} w={wp:?}");
                        let x = buf(real, &[2, d], step, filled(real, p.clone(), n.clone()));
                        let w = buf(real, &[d], step, filled(real, wp.clone(), wn.clone()));
                        let b = buf(real, &[d], step, filled(real, wn, wp));
                        same_bits(
                            &format!("rmsnorm {what}"),
                            real,
                            &[2, d],
                            step,
                            |fast, o| {
                                let f = if fast { mll_rmsnorm_avx2 } else { mll_rmsnorm };
                                // SAFETY: descriptor trỏ buffer còn sống, out tách rời đầu vào.
                                unsafe { f(o, &x.desc, &w.desc, 1e-5, null_mut(), 0) }
                            },
                        );
                        same_bits(
                            &format!("layernorm {what}"),
                            real,
                            &[2, d],
                            step,
                            |fast, o| {
                                let f = if fast {
                                    mll_layernorm_avx2
                                } else {
                                    mll_layernorm
                                };
                                // SAFETY: như trên.
                                unsafe { f(o, &x.desc, &w.desc, &b.desc, 1e-5, null_mut(), 0) }
                            },
                        );
                    }
                }
            }
        }
    }
}

/// NaN sinh ra từ inf và từ hàng toàn 0 với eps = 0, không phải từ NaN của đầu vào.
#[test]
fn norms_match_ref_bits_when_nan_is_generated() {
    if check_fast_cpu().is_err() {
        return;
    }
    for real in REALS {
        let d = 34;
        let one = buf(real, &[d], 1, |_| real.values[0]);
        let with_inf = buf(real, &[2, d], 1, |i| {
            if i == 5 { real.inf } else { real.values[i % 5] }
        });
        let zeros = buf(real, &[2, d], 1, |_| 0);
        for (name, x) in [("inf", &with_inf), ("zero", &zeros)] {
            same_bits(&format!("{name} {real:?}"), real, &[2, d], 1, |fast, o| {
                let f = if fast { mll_rmsnorm_avx2 } else { mll_rmsnorm };
                // SAFETY: descriptor trỏ buffer còn sống, out tách rời đầu vào.
                unsafe { f(o, &x.desc, &one.desc, 0.0, null_mut(), 0) }
            });
        }
    }
}

/// `rmsnorm` f32 liền khối chỉ quét NaN ở hàng có `x` không hữu hạn hoặc hệ số chuẩn hoá bằng inf:
/// NaN và inf trong `weight`, hàng toàn 0, hàng inf xen giữa hàng thường vẫn phải trùng bit.
#[test]
fn rmsnorm_rows_with_and_without_the_scan_match_ref_bits() {
    if check_fast_cpu().is_err() {
        return;
    }
    let real = REALS[1];
    let d = 34;
    // Hàng 0 thường, hàng 1 toàn 0, hàng 2 có inf, hàng 3 có hai NaN, hàng 4 thường.
    let x = buf(real, &[5, d], 1, |i| match (i / d, i % d) {
        (1, _) => 0,
        (2, 5) => real.inf,
        (3, 2) => real.nans[0],
        (3, 33) => real.nans[1],
        (_, 7) => 0,
        _ => real.values[i % 5],
    });
    for special in [None, Some(real.nans[1]), Some(real.inf)] {
        let w = buf(real, &[d], 1, |i| match special {
            Some(v) if i == 2 || i == 7 || i == 33 => v,
            _ => real.values[i % 5],
        });
        for eps in [0.0, 1e-5] {
            let what = format!("rmsnorm weight={special:x?} eps={eps}");
            same_bits(&what, real, &[5, d], 1, |fast, o| {
                let f = if fast { mll_rmsnorm_avx2 } else { mll_rmsnorm };
                // SAFETY: descriptor trỏ buffer còn sống, out tách rời đầu vào.
                unsafe { f(o, &x.desc, &w.desc, eps, null_mut(), 0) }
            });
        }
    }
}

/// `rmsnorm`, `layernorm` f32 liền khối tính 4 hàng một lần, hàng lẻ tính riêng: 1 tới 9 hàng, hàng
/// đặc biệt (NaN, inf, toàn 0) ở từng vị trí, NaN và inf trong `weight`, `bias`.
#[test]
fn norm_blocks_of_rows_match_ref_bits() {
    if check_fast_cpu().is_err() {
        return;
    }
    let real = REALS[1];
    let d = 21;
    for rows in 1..=9 {
        for at in 0..rows {
            for kind in 0..3 {
                let x = buf(real, &[rows, d], 1, |i| match (i / d == at, kind, i % d) {
                    (true, 0, 3) => real.nans[0],
                    (true, 0, 20) => real.nans[1],
                    (true, 1, 9) => real.inf,
                    (true, 2, _) => 0,
                    _ => real.values[(i + i / d) % 5],
                });
                for special in [None, Some(real.nans[1]), Some(real.inf)] {
                    for (in_w, in_b) in [(true, false), (false, true), (true, true)] {
                        // `bias` nhận NaN khác `weight` để thấy được thứ tự toán hạng.
                        let pick = |on: bool, shift: usize| {
                            let special = match special {
                                Some(v) if shift == 1 && v == real.nans[1] => Some(real.nans[0]),
                                other => other,
                            };
                            buf(real, &[d], 1, move |i| match special {
                                Some(v) if on && (i == 3 || i == 20) => v,
                                _ => real.values[(i + shift) % 5],
                            })
                        };
                        let w = pick(in_w, 0);
                        let b = pick(in_b, 1);
                        for eps in [0.0, 1e-5] {
                            let what = format!(
                                "rows={rows} at={at} kind={kind} special={special:x?} \
                                 w={in_w} b={in_b} eps={eps}"
                            );
                            let shape = [rows, d];
                            same_bits(&format!("rmsnorm {what}"), real, &shape, 1, |fast, o| {
                                let f = if fast { mll_rmsnorm_avx2 } else { mll_rmsnorm };
                                // SAFETY: descriptor trỏ buffer còn sống, out tách rời đầu vào.
                                unsafe { f(o, &x.desc, &w.desc, eps, null_mut(), 0) }
                            });
                            same_bits(&format!("layernorm {what}"), real, &shape, 1, |fast, o| {
                                let f = if fast {
                                    mll_layernorm_avx2
                                } else {
                                    mll_layernorm
                                };
                                // SAFETY: như trên.
                                unsafe { f(o, &x.desc, &w.desc, &b.desc, eps, null_mut(), 0) }
                            });
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn rope_matches_ref_bits_with_nan() {
    if check_fast_cpu().is_err() {
        return;
    }
    for real in REALS {
        for d in DIMS {
            let h = d / 2;
            for step in [1, 3] {
                for (p, n) in placements(d) {
                    for (cp, sp) in [(vec![], vec![]), (vec![0, h], vec![h - 1])] {
                        let what = format!("rope {real:?} d={d} step={step} {p:?}/{n:?} c={cp:?}");
                        let x = buf(real, &[2, d], step, filled(real, p.clone(), n.clone()));
                        let c = buf(real, &[2, h], step, filled(real, cp.clone(), sp.clone()));
                        let s = buf(real, &[2, h], step, filled(real, sp, cp));
                        same_bits(&what, real, &[2, d], step, |fast, o| {
                            let f = if fast { mll_rope_avx2 } else { mll_rope };
                            // SAFETY: descriptor trỏ buffer còn sống, out tách rời đầu vào.
                            unsafe { f(o, &x.desc, &c.desc, &s.desc, null_mut(), 0) }
                        });
                    }
                }
            }
        }
    }
}

#[test]
fn max_matches_ref_bits_with_nan() {
    if check_fast_cpu().is_err() {
        return;
    }
    for real in REALS {
        for d in DIMS {
            for step in [1, 3] {
                let mut cases = placements(d);
                // Phần tử đầu là NaN duy nhất.
                cases.push((vec![0], vec![]));
                for (p, n) in cases {
                    let what = format!("max {real:?} d={d} step={step} {p:?}/{n:?}");
                    let has_nan = !(p.is_empty() && n.is_empty());
                    let x = buf(real, &[2, d], step, filled(real, p, n));
                    let out = same_bits(&what, real, &[], 1, |fast, o| {
                        let f = if fast { mll_max_avx2 } else { mll_max };
                        // SAFETY: descriptor trỏ buffer còn sống, out tách rời đầu vào.
                        unsafe { f(o, &x.desc, null_mut(), 0) }
                    });
                    assert_eq!(real.nans.contains(&out[0]), has_nan, "{what}: {out:x?}");
                }
            }
        }
    }
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u8; 64]);

/// Chạy hai làn; mọi hàng có NaN hay inf ở `ref` phải trùng từng bit ở `fast`. Hàng hữu hạn được lệch
/// làm tròn nên không so. Trả số hàng đã so.
fn attention_rows_match(
    what: &str,
    real: Real,
    (l, d, step): (usize, usize, usize),
    [q, k, v]: [&Buf; 3],
    scale: f64,
    causal: i32,
) -> usize {
    let [want, got] = [false, true].map(|fast| {
        let out = buf(real, &[l, d], step, |_| 0);
        // SAFETY: descriptor trỏ buffer còn sống, out và ws tách rời đầu vào; ws đủ `need` byte, căn 64.
        let status = unsafe {
            let (o, q, k, v) = (&out.desc, &q.desc, &k.desc, &v.desc);
            if fast {
                let need = mll_dense_attention_avx2_workspace(o, q, k, v);
                let mut ws = vec![Line([0; 64]); need.div_ceil(64)];
                mll_dense_attention_avx2(o, q, k, v, scale, causal, ws.as_mut_ptr().cast(), need)
            } else {
                mll_dense_attention(o, q, k, v, scale, causal, null_mut(), 0)
            }
        };
        assert_eq!(status, MLL_OK, "{what} fast={fast}");
        let bytes: Vec<u8> = out.data.iter().flat_map(|w| w.to_le_bytes()).collect();
        (0..l * d)
            .map(|i| {
                let mut word = [0u8; 8];
                let at = i * step * real.bytes;
                word[..real.bytes].copy_from_slice(&bytes[at..at + real.bytes]);
                u64::from_le_bytes(word)
            })
            .collect::<Vec<u64>>()
    });
    let mut rows = 0;
    for (i, (w, g)) in want.chunks(d).zip(got.chunks(d)).enumerate() {
        if w.iter().any(|bits| bits & real.inf == real.inf) {
            assert!(w == g, "{what} hàng {i}: ref={w:x?} fast={g:x?}");
            rows += 1;
        }
    }
    rows
}

/// Shape nhỏ đi đường từng hàng; từ 64 x 64 có khối GEMM khi liền khối (`step` 1).
#[test]
fn dense_attention_matches_ref_bits_with_nan() {
    if check_fast_cpu().is_err() {
        return;
    }
    for real in REALS {
        for (l, s, d) in [(3, 6, 7), (12, 12, 16), (70, 130, 17)] {
            for step in [1, 3] {
                for causal in [0, 1] {
                    let mut rows = 0;
                    let (last_q, last_k) = ((l - 1) * d, (s - 1) * d);
                    // q và k cùng cột; điểm NaN và V là NaN; chỉ V, nhiều NaN cùng cột.
                    let cases: [[(Vec<usize>, Vec<usize>); 3]; 4] = [
                        [
                            (vec![1, last_q], vec![d + 2]),
                            (vec![2], vec![1, d + 1]),
                            (vec![], vec![]),
                        ],
                        [
                            (vec![], vec![]),
                            (vec![0, last_k + 1], vec![d]),
                            (vec![d + 1], vec![0, d - 1]),
                        ],
                        [
                            (vec![], vec![]),
                            (vec![], vec![]),
                            (vec![0, 2 * d], vec![d, last_k, d - 1]),
                        ],
                        [
                            (vec![last_q + d - 1], vec![0]),
                            (vec![d + 3], vec![3]),
                            (vec![4], vec![d + 4]),
                        ],
                    ];
                    for [q, k, v] in cases {
                        let what = format!(
                            "{real:?} {l}x{s}x{d} step={step} causal={causal} q={q:?} k={k:?} v={v:?}"
                        );
                        let q = buf(real, &[l, d], step, filled(real, q.0, q.1));
                        let k = buf(real, &[s, d], step, filled(real, k.0, k.1));
                        let v = buf(real, &[s, d], step, filled(real, v.0, v.1));
                        rows += attention_rows_match(
                            &what,
                            real,
                            (l, d, step),
                            [&q, &k, &v],
                            0.5,
                            causal,
                        );
                    }
                    assert!(rows > l, "{real:?} {l}x{s}x{d}: chỉ {rows} hàng có NaN");
                }
            }
        }
    }
}

/// Điểm tăng dần nên trọng số của khóa 0 về 0: `ref` cho 0 * inf = NaN. Làn `fast` nhân dần từng
/// phần của trọng số, tích của inf với chúng vẫn là inf.
#[test]
fn dense_attention_matches_ref_when_the_weight_of_an_inf_value_vanishes() {
    if check_fast_cpu().is_err() {
        return;
    }
    for real in REALS {
        let (s, d) = (3, 2);
        // k = 1, 2, 3 theo khóa: điểm cách nhau 90 (f64: 700), exp của mỗi bước còn dương, của hai
        // bước thì bằng 0.
        let scale = if real.bytes == 8 { 350.0 } else { 45.0 };
        let q = buf(real, &[1, d], 1, |_| real.values[0]);
        let k = buf(real, &[s, d], 1, |i| real.values[i / d]);
        let v = buf(real, &[s, d], 1, |i| {
            if i == 0 { real.inf } else { real.values[0] }
        });
        let what = format!("inf {real:?}");
        let rows = attention_rows_match(&what, real, (1, d, 1), [&q, &k, &v], scale, 0);
        assert_eq!(rows, 1, "{what}");
    }
}

/// Chạy backward ở hai làn, `fast` với workspace tối thiểu (need của `ref`) và workspace rộng; cả ba
/// gradient phải trùng từng byte. Chỉ gọi với đầu vào làm gradient có phần tử không hữu hạn: gradient
/// hữu hạn được lệch làm tròn. `inputs` theo thứ tự q, k, v, grad_out.
fn attention_backward_matches(what: &str, real: Real, step: usize, inputs: [&Buf; 4], causal: i32) {
    let [q, k, v, go] = inputs.map(|b| &b.desc);
    let shape_of = |t: &MllTensor| -> Vec<usize> {
        t.shape[..t.ndim as usize]
            .iter()
            .map(|&n| usize::try_from(n).unwrap())
            .collect()
    };
    let run = |fast: bool, wide: bool| {
        let grads = [q, k, v].map(|t| buf(real, &shape_of(t), step, |_| 0));
        let [gq, gk, gv] = [0, 1, 2].map(|i| &grads[i].desc);
        // SAFETY: descriptor trỏ buffer còn sống, ba gradient và ws tách rời mọi tensor khác; ws đủ
        // `need` byte, căn 64.
        let status = unsafe {
            let size = if wide {
                mll_dense_attention_backward_avx2_workspace
            } else {
                mll_dense_attention_backward_workspace
            };
            let need = size(gq, gk, gv, go, q, k, v);
            let mut ws = vec![Line([0; 64]); need.div_ceil(64)];
            let f = if fast {
                mll_dense_attention_backward_avx2
            } else {
                mll_dense_attention_backward
            };
            let ws = ws.as_mut_ptr().cast();
            f(gq, gk, gv, go, q, k, v, 0.5, causal, ws, need)
        };
        assert_eq!(status, MLL_OK, "{what} fast={fast} wide={wide}");
        grads.map(|g| g.data)
    };
    let want = run(false, false);
    for wide in [false, true] {
        let got = run(true, wide);
        for (name, (w, g)) in ["grad_q", "grad_k", "grad_v"]
            .iter()
            .zip(want.iter().zip(&got))
        {
            assert!(w == g, "{what} wide={wide} {name}: ref={w:x?} fast={g:x?}");
        }
    }
}

/// Hai NaN gặp nhau trong điểm, trong `grad_out * v`, và qua hai hàng truy vấn ở cùng ô grad_k, grad_v.
#[test]
fn dense_attention_backward_matches_ref_bits_with_nan() {
    if check_fast_cpu().is_err() {
        return;
    }
    for real in REALS {
        for (l, s, d) in [(3, 6, 7), (12, 12, 16), (9, 9, 19), (37, 41, 33)] {
            // NaN thứ nhất, NaN thứ hai của q, k, v, grad_out; hàng l - 1 thấy mọi khóa dùng ở đây.
            let row = |i: usize, c: usize| vec![i * d + c];
            let none = || (vec![], vec![]);
            let cases: [[(Vec<usize>, Vec<usize>); 4]; 6] = [
                [
                    (row(l - 1, d - 1), vec![]),
                    (vec![], row(1, d - 1)),
                    none(),
                    none(),
                ],
                [(row(l - 1, 0), row(l - 1, d - 1)), none(), none(), none()],
                [(row(l - 2, 0), row(l - 1, 0)), none(), none(), none()],
                [none(), none(), (row(0, 0), row(1, 0)), none()],
                [none(), none(), none(), (row(l - 2, 0), row(l - 1, 0))],
                [
                    (row(0, 1), row(l - 1, 2)),
                    (row(1, 1), row(0, 2)),
                    (row(1, d - 1), row(0, 0)),
                    (row(l - 1, d - 1), row(1, 1)),
                ],
            ];
            for case in cases {
                for step in [1, 3] {
                    let [q, k, v, go] = [l, s, s, l].map(|n| [n, d]);
                    let [q, k, v, go] = [(q, 0), (k, 1), (v, 2), (go, 3)].map(|(shape, i)| {
                        let (first, second) = case[i].clone();
                        buf(real, &shape, step, filled(real, first, second))
                    });
                    for causal in [0, 1] {
                        let what = format!("{real:?} {l}x{s}x{d} {step} causal={causal} {case:?}");
                        attention_backward_matches(&what, real, step, [&q, &k, &v, &go], causal);
                    }
                }
            }
        }
    }
}

/// Batch của q hoặc của k, v được broadcast (gradient cộng dồn qua các lát), NaN và inf ở một lát.
#[test]
fn dense_attention_backward_matches_ref_bits_across_broadcast_batches() {
    if check_fast_cpu().is_err() {
        return;
    }
    let (l, s, d) = (9, 11, 19);
    for real in REALS {
        for (bq, bk) in [(3, 1), (1, 3), (3, 3)] {
            let last = (3 * l - 1) * d;
            for (first, second, inf) in [
                (vec![last], vec![2 * d], usize::MAX),
                (vec![], vec![], last + d - 1),
                (vec![d], vec![last + 1], last - d),
            ] {
                let what = format!("{real:?} batch {bq}/{bk} {first:?}/{second:?} inf={inf}");
                let plain = |shape: [usize; 3]| buf(real, &shape, 1, filled(real, vec![], vec![]));
                let (q, k, v) = (plain([bq, l, d]), plain([bk, s, d]), plain([bk, s, d]));
                let at = filled(real, first, second);
                let go = buf(
                    real,
                    &[3, l, d],
                    1,
                    |i| if i == inf { real.inf } else { at(i) },
                );
                for causal in [0, 1] {
                    attention_backward_matches(&what, real, 1, [&q, &k, &v, &go], causal);
                }
            }
        }
    }
}

/// Chạy `paged_attention` ở hai làn: một token, `heads` đầu, `table` trỏ trang của từng khối `slots`
/// khóa, ngữ cảnh `len` khóa. So mọi đầu có phần tử không hữu hạn ở `ref`; trả số đầu đã so.
fn paged_rows_match(
    what: &str,
    real: Real,
    step: usize,
    (q, kv): (&Buf, &Buf),
    (table, len): (&[i32], i32),
    scale: f64,
) -> usize {
    let (heads, d) = (q.desc.shape[1] as usize, q.desc.shape[2] as usize);
    let index = |shape: &[i64], data: &[i32]| {
        let mut t = MllTensor {
            data: data.as_ptr().cast_mut().cast(),
            dtype: 6,
            ndim: shape.len() as i32,
            shape: [0; 8],
            stride: [1; 8],
        };
        t.shape[..shape.len()].copy_from_slice(shape);
        t
    };
    let (seq, lens) = ([0], [len]);
    let pages = table.len() as i64;
    let mut bt = index(&[1, pages], table);
    bt.stride[0] = pages;
    let (ts, cl) = (index(&[1], &seq), index(&[1], &lens));
    let [want, got] = [false, true].map(|fast| {
        let out = buf(real, &[1, heads, d], step, |_| 0);
        // SAFETY: descriptor trỏ buffer còn sống, out và ws tách rời đầu vào; ws đủ `need` byte, căn 64.
        let status = unsafe {
            let (o, q, kv) = (&out.desc, &q.desc, &kv.desc);
            let need = mll_paged_attention_workspace(o, q, kv, &bt, &ts, &cl);
            let mut ws = vec![Line([0; 64]); need.div_ceil(64)];
            let f = if fast {
                mll_paged_attention_avx2
            } else {
                mll_paged_attention
            };
            let ws = ws.as_mut_ptr().cast();
            f(o, q, kv, &bt, &ts, &cl, scale, ws, need)
        };
        assert_eq!(status, MLL_OK, "{what} fast={fast}");
        let bytes: Vec<u8> = out.data.iter().flat_map(|w| w.to_le_bytes()).collect();
        (0..heads * d)
            .map(|i| {
                let mut word = [0u8; 8];
                let at = i * step * real.bytes;
                word[..real.bytes].copy_from_slice(&bytes[at..at + real.bytes]);
                u64::from_le_bytes(word)
            })
            .collect::<Vec<u64>>()
    });
    let mut rows = 0;
    for (h, (w, g)) in want.chunks(d).zip(got.chunks(d)).enumerate() {
        if w.iter().any(|bits| bits & real.inf == real.inf) {
            assert!(w == g, "{what} đầu {h}: ref={w:x?} fast={g:x?}");
            rows += 1;
        }
    }
    rows
}

/// 8 khóa trong một trang, và trong nhiều trang không theo thứ tự. NaN của V ở hai khóa cùng cột là ca
/// hai làn từng lệch: `fast` cộng mỗi trang theo bốn tổng riêng.
#[test]
fn paged_attention_matches_ref_bits_with_nan() {
    if check_fast_cpu().is_err() {
        return;
    }
    let (heads, len) = (2, 8);
    for real in REALS {
        for d in [1, 7, 16, 64, 70] {
            for (slots, table) in [(8, &[0][..]), (5, &[1, 0]), (3, &[2, 0, 1])] {
                // Chỉ số trong kv_cache [trang, 2, slots, heads, d]; part 0 là K, 1 là V.
                let at = |part: usize, key: usize, h: usize, c: usize| {
                    let page = table[key / slots] as usize;
                    (((page * 2 + part) * slots + key % slots) * heads + h) * d + c
                };
                let (c, last) = (d / 2, d - 1);
                // NaN thứ nhất, NaN thứ hai của q, rồi của kv_cache.
                let none = || (vec![], vec![]);
                let cases: [[(Vec<usize>, Vec<usize>); 2]; 5] = [
                    [(vec![last], vec![]), (vec![], vec![at(0, 3, 0, last)])],
                    [none(), (vec![at(0, 1, 1, c)], vec![at(1, 6, 1, c)])],
                    [
                        none(),
                        (
                            vec![at(1, 1, 0, c), at(1, 2, 1, last)],
                            vec![at(1, 2, 0, c), at(1, 0, 1, last)],
                        ),
                    ],
                    [none(), (vec![at(1, 7, 0, 0)], vec![at(1, 1, 0, 0)])],
                    [
                        none(),
                        (
                            vec![at(1, 0, 1, c), at(1, 5, 1, c)],
                            vec![at(1, 3, 1, c), at(1, 6, 1, c)],
                        ),
                    ],
                ];
                for [q, kv] in cases {
                    for step in [1, 3] {
                        let what =
                            format!("{real:?} d={d} {table:?} step={step} q={q:?} kv={kv:?}");
                        let q = buf(real, &[1, heads, d], step, {
                            let (first, second) = q.clone();
                            filled(real, first, second)
                        });
                        let kv = buf(real, &[table.len(), 2, slots, heads, d], step, {
                            let (first, second) = kv.clone();
                            filled(real, first, second)
                        });
                        let rows =
                            paged_rows_match(&what, real, step, (&q, &kv), (table, len), 0.25);
                        assert!(rows > 0, "{what}: không đầu nào có NaN");
                    }
                }
            }
        }
    }
}

/// Điểm của khóa 0 kém max đúng 103,972084: `expf` cho 0 nên `ref` ra 0 * inf = NaN, còn exp đa thức của
/// `fast` vẫn dương.
#[test]
fn paged_attention_matches_ref_when_the_weight_of_an_inf_value_vanishes() {
    if check_fast_cpu().is_err() {
        return;
    }
    let real = REALS[1];
    for d in [1, 10, 64] {
        let q = buf(
            real,
            &[1, 1, d],
            1,
            |i| {
                if i == 0 { real.values[0] } else { 0 }
            },
        );
        let kv = buf(real, &[1, 2, 2, 1, d], 1, |i| {
            if i == 0 {
                u64::from((-103.972_084_f32).to_bits())
            } else if i == 2 * d {
                real.inf
            } else {
                0
            }
        });
        let rows = paged_rows_match(&format!("inf d={d}"), real, 1, (&q, &kv), (&[0], 2), 1.0);
        assert_eq!(rows, 1, "d={d}");
    }
}

/// NaN duy nhất ở từng vị trí của out đều bị thấy; NaN ở khe giữa các phần tử thì không.
#[test]
fn matmul_nan_scan_sees_every_element_and_no_gap() {
    if check_fast_cpu().is_err() {
        return;
    }
    let scan = |t: &MllTensor| {
        // SAFETY: descriptor trỏ buffer còn sống.
        unsafe { mll_matmul_avx2_has_nan(t) }
    };
    for real in REALS {
        for shape in [
            &[][..],
            &[1],
            &[37],
            &[21, 1],
            &[1, 21],
            &[3, 19],
            &[2, 3, 18],
        ] {
            let numel: usize = shape.iter().product();
            for step in [1, 3] {
                for at in 0..numel {
                    for nan in real.nans {
                        let b = buf(real, shape, step, |i| if i == at { nan } else { real.inf });
                        assert_eq!(scan(&b.desc), 1, "{real:?} {shape:?} step={step} at={at}");
                    }
                }
                assert_eq!(scan(&buf(real, shape, step, |_| real.inf).desc), 0);
            }
            // Cột cuối toàn NaN nằm ngoài view; view đảo thứ tự hai chiều cuối vẫn thấy đủ.
            if let [rows, cols] = *shape
                && cols > 1
            {
                let mut b = buf(real, shape, 1, |i| {
                    if i % cols == cols - 1 {
                        real.nans[0]
                    } else {
                        real.values[0]
                    }
                });
                b.desc.shape[1] = cols as i64 - 1;
                assert_eq!(scan(&b.desc), 0, "{real:?} {shape:?}: khe");
                b.desc.shape[..2].swap(0, 1);
                b.desc.stride[..2].swap(0, 1);
                assert_eq!(scan(&b.desc), 0, "{real:?} {shape:?}: khe, cột-chính");
                b.desc.shape[0] = cols as i64;
                assert_eq!(scan(&b.desc), 1, "{real:?} {rows}x{cols}: cột-chính");
            }
        }
        let mut empty = buf(real, &[4], 1, |_| real.nans[0]);
        empty.desc.shape[0] = 0;
        assert_eq!(scan(&empty.desc), 0);
    }
}

/// `mll_matmul_avx2_needs_recheck` bỏ quét `out` khi A, B đủ nhỏ để `out` không thể có NaN: kết
/// quả phải luôn bằng `has_nan(out)`. Ca: K nhỏ (đường quét đầu vào) và K lớn, NaN và inf ở từng
/// đầu, cuối, giữa A, B; NaN sinh từ tràn (inf - inf) và từ 0 * inf khi đầu vào gốc hữu hạn hay inf.
#[test]
fn matmul_recheck_agrees_with_the_output_scan() {
    if check_fast_cpu().is_err() {
        return;
    }
    for real in REALS {
        let (big, small) = match real.dtype {
            1 => (0x7fe0_0000_0000_0000u64, 0x3ff0_0000_0000_0000u64),
            2 => (0x7f00_0000, 0x3f80_0000),
            3 => (0x7f00, 0x3f80),
            _ => (0x7bff, 0x3c00),
        };
        let sign = 1u64 << (real.bytes * 8 - 1);
        for [m, k, n] in [
            [40, 1, 37],
            [33, 2, 48],
            [64, 8, 64],
            [1, 2, 40],
            [5, 40, 6],
        ] {
            // Hàng-chính và cột-chính: đường quét đầu vào đi cả stride 1 lẫn khác 1.
            for transposed in [false, true] {
                // Đảo mô tả của buffer [cols, rows] thành view [rows, cols] cột-chính.
                let view = |rows: usize, cols: usize, at: &dyn Fn(usize) -> u64| {
                    if transposed {
                        let mut t = buf(real, &[cols, rows], 1, at);
                        t.desc.shape[..2].swap(0, 1);
                        t.desc.stride[..2].swap(0, 1);
                        t
                    } else {
                        buf(real, &[rows, cols], 1, at)
                    }
                };
                for value in [real.nans[0], real.inf, big, big | sign, 0] {
                    for at in [0, 1, k - 1, m * k - 1] {
                        for in_a in [true, false] {
                            let len = if in_a { m * k } else { k * n };
                            let at = at % len;
                            let a = view(m, k, &|i| if in_a && i == at { value } else { small });
                            // Với big, hàng thứ hai của B đổi dấu.
                            let b = view(k, n, &|i| {
                                let v = if !in_a && i == at { value } else { small };
                                if value == big && i / n == 1 {
                                    v | sign
                                } else {
                                    v
                                }
                            });
                            let out = buf(real, &[m, n], 1, |_| 0);
                            // SAFETY: descriptor trỏ buffer còn sống, chỉ đọc mô tả.
                            let need =
                                unsafe { mll_matmul_avx2_workspace(&out.desc, &a.desc, &b.desc) };
                            let mut ws = vec![0u64; need.div_ceil(8) + 16];
                            let skew = ws.as_ptr().align_offset(64);
                            let what = format!(
                                "{real:?} {m}x{k}x{n} t={transposed} {value:x} at={at} {in_a}"
                            );
                            // SAFETY: descriptor trỏ buffer còn sống, out tách rời, ws đủ lớn.
                            unsafe {
                                let status = mll_matmul_avx2(
                                    &out.desc,
                                    &a.desc,
                                    &b.desc,
                                    ws.as_mut_ptr().add(skew).cast(),
                                    (ws.len() - skew) * 8,
                                );
                                assert_eq!(status, MLL_OK, "{what}");
                                assert_eq!(
                                    mll_matmul_avx2_needs_recheck(&out.desc, &a.desc, &b.desc),
                                    mll_matmul_avx2_has_nan(&out.desc),
                                    "{what}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Quyết định bỏ quét `out`: chỉ khi A, B không thể làm tích hay tổng tràn. `out` đặt sẵn NaN để
/// thấy hàm có đọc nó hay không.
#[test]
fn matmul_recheck_reads_out_only_when_inputs_can_overflow() {
    if check_fast_cpu().is_err() {
        return;
    }
    let real = REALS[1];
    let (m, k, n) = (40, 2, 48);
    let out = buf(real, &[m, n], 1, |_| real.nans[0]);
    for (magnitude, reads_out) in [(3.0e38f32, 1), (-2.0e19, 1), (1.0e18, 0), (-1.0, 0)] {
        let a = buf(real, &[m, k], 1, |_| u64::from(magnitude.to_bits()));
        let b = buf(real, &[k, n], 1, |_| u64::from(magnitude.to_bits()));
        // SAFETY: descriptor trỏ buffer còn sống.
        let got = unsafe { mll_matmul_avx2_needs_recheck(&out.desc, &a.desc, &b.desc) };
        assert_eq!(got, reads_out, "{magnitude:e}");
    }
    // K lớn so với out: đầu vào không rẻ hơn out nên luôn quét out.
    let a = buf(real, &[4, 64], 1, |_| real.values[0]);
    let b = buf(real, &[64, 4], 1, |_| real.values[0]);
    let small_out = buf(real, &[4, 4], 1, |_| real.nans[0]);
    // SAFETY: như trên.
    let got = unsafe { mll_matmul_avx2_needs_recheck(&small_out.desc, &a.desc, &b.desc) };
    assert_eq!(got, 1);
}

/// bf16, f16 liền khối: mọi hàng, kể cả hàng hữu hạn, trùng bit với `ref`, ở D, S đủ kiểu đuôi (kể
/// cả D quá một tile) và cả số dưới chuẩn của nửa độ chính xác.
#[test]
fn dense_attention_half_rows_match_ref_bits() {
    if check_fast_cpu().is_err() {
        return;
    }
    for real in [REALS[2], REALS[3]] {
        for (l, s, d) in [
            (1, 1, 1),
            (3, 5, 3),
            (2, 4, 4),
            (4, 7, 9),
            (3, 9, 16),
            (2, 6, 21),
            (2, 3, 64),
            (1, 5, 1033),
        ] {
            for causal in [0, 1] {
                // Giá trị nhỏ và vừa, thêm số dưới chuẩn (mẫu 1, 2) và 0.
                let mix = |shift: usize| {
                    move |i: usize| match (i * 7 + shift) % 11 {
                        0 => 0,
                        1 => 1,
                        2 => 2,
                        n => real.values[n % 5],
                    }
                };
                let q = buf(real, &[l, d], 1, mix(0));
                let k = buf(real, &[s, d], 1, mix(3));
                let v = buf(real, &[s, d], 1, mix(5));
                let what = format!("{real:?} {l}x{s}x{d} causal={causal}");
                let [want, got] = [false, true].map(|fast| {
                    let out = buf(real, &[l, d], 1, |_| 0);
                    // SAFETY: descriptor trỏ buffer còn sống, out và ws tách rời đầu vào; ws đủ
                    // `need` byte, căn 64.
                    let status = unsafe {
                        let (o, q, k, v) = (&out.desc, &q.desc, &k.desc, &v.desc);
                        if fast {
                            let need = mll_dense_attention_avx2_workspace(o, q, k, v);
                            let mut ws = vec![Line([0; 64]); need.div_ceil(64)];
                            let ws = ws.as_mut_ptr().cast();
                            mll_dense_attention_avx2(o, q, k, v, 0.25, causal, ws, need)
                        } else {
                            mll_dense_attention(o, q, k, v, 0.25, causal, null_mut(), 0)
                        }
                    };
                    assert_eq!(status, MLL_OK, "{what} fast={fast}");
                    out.data
                });
                assert!(want == got, "{what}");
            }
        }
    }
}

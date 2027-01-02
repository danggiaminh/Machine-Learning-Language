//! Backward của gelu trên làn fast (`mll_gelu_backward_avx2`, fast/gelu_bwd.c) phải
//! trùng từng byte và cùng mã lỗi với làn ref (`mll_gelu_backward`). Phủ mọi miền của
//! erff, biên |x| = sqrt(2 * 88) của expf theo lô, ±0, số dưới chuẩn, số lớn, vô cùng và
//! NaN nhiều payload; mọi độ dài 1..=130; dữ liệu lệch 32 byte; FTZ/DAZ tắt và bật;
//! layout và dtype mà làn fast giao cho ref. Không có AVX2/FMA/F16C thì test bỏ qua,
//! như gelu_avx2_bits.rs.

use mll_backend_cpu::cpu_features::{check_fast_cpu, set_ftz_daz};
use mll_backend_cpu::dispatch::dispatch_gelu_backward_lane_checked;
use mll_backend_cpu::ffi::{
    MLL_E_ALIAS, MLL_E_ARG, MLL_E_DTYPE, MLL_E_LAYOUT, MLL_E_SHAPE, MLL_E_UNSUPPORTED,
    MLL_MAX_DIMS, MLL_OK, MllStatus, MllTensor,
};
use mll_backend_cpu::kernels;
use mll_core::dtype::DType;
use mll_core::plan::KernelPath;
use std::ffi::c_void;
use std::ptr::{null, null_mut};

/// Bộ sinh số LCG cố định: mọi lần chạy cùng dữ liệu.
struct Lcg(u32);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 ^ (self.0 >> 15)
    }

    fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// Biên theo |a| = |x|/√2 của các miền erff, và của `-a*a = -88` trong expf theo lô.
const EDGES: [f32; 6] = [
    1.0 / 268_435_456.0,
    0.84375,
    1.25,
    1.0 / 0.35,
    6.0,
    9.380_832,
];

/// Giá trị hữu hạn đặc biệt (mẫu bit): ±0, dưới chuẩn, biên số chuẩn, lớn nhất,
/// và 2^63 · √2 (a*a tràn).
const FINITE: [u32; 11] = [
    0,
    0x8000_0000,
    1,
    0x8000_0001,
    0x007f_ffff,
    0x807f_ffff,
    0x0080_0000,
    0x8080_0000,
    0x7f7f_ffff,
    0xff7f_ffff,
    0x5f35_04f3,
];

/// Vô cùng và NaN (yên lặng, báo hiệu, hai dấu, nhiều payload).
const NON_FINITE: [u32; 9] = [
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0xffc0_0000,
    0x7f80_0001,
    0xff80_0001,
    0x7fc1_2345,
    0xffd5_4321,
    0x7fff_ffff,
];

/// `n` giá trị hữu hạn: log-đều trong [2^-32, 2^6], bit ngẫu nhiên, biên và đặc biệt.
fn finite_values(n: usize, seed: u32) -> Vec<f32> {
    let mut rng = Lcg(seed);
    (0..n)
        .map(|_| {
            let sign = rng.next_u32() & 0x8000_0000;
            let bits = match rng.next_u32() % 16 {
                0..=10 => (38.0 * rng.unit() - 32.0).exp2().to_bits(),
                11 | 12 => {
                    let b = rng.next_u32() & 0x7fff_ffff;
                    if b >= 0x7f80_0000 { b - 0x4000_0000 } else { b }
                }
                13 | 14 => {
                    let edge = EDGES[rng.next_u32() as usize % EDGES.len()];
                    (edge * std::f32::consts::SQRT_2).to_bits() + rng.next_u32() % 5 - 2
                }
                _ => FINITE[rng.next_u32() as usize % FINITE.len()],
            };
            f32::from_bits(bits ^ sign)
        })
        .collect()
}

/// Rải vô cùng và NaN vào `v`, trung bình mỗi `every` ô một giá trị.
fn sprinkle(v: &mut [f32], every: u32, seed: u32) {
    let mut rng = Lcg(seed);
    for x in v.iter_mut() {
        if rng.next_u32().is_multiple_of(every) {
            *x = f32::from_bits(NON_FINITE[rng.next_u32() as usize % NON_FINITE.len()]);
        }
    }
}

fn tensor(data: *mut c_void, dtype: DType, shape: &[usize], stride: &[usize]) -> MllTensor {
    let mut t = MllTensor {
        data,
        dtype: dtype.code(),
        ndim: shape.len() as i32,
        shape: [0; MLL_MAX_DIMS],
        stride: [0; MLL_MAX_DIMS],
    };
    for (d, (len, step)) in shape.iter().zip(stride).enumerate() {
        t.shape[d] = *len as i64;
        t.stride[d] = *step as i64;
    }
    t
}

fn status(
    path: KernelPath,
    gx: *const MllTensor,
    go: *const MllTensor,
    x: *const MllTensor,
) -> MllStatus {
    // SAFETY: mỗi con trỏ là NULL hoặc trỏ descriptor sống qua lời gọi; descriptor trỏ
    // buffer đủ dài, hoặc sai theo cách mà kernel phải chối trước khi đọc dữ liệu.
    // Workspace của cả hai làn là 0. Test đã hỏi `check_fast_cpu` trước khi vào đây.
    unsafe {
        match path {
            KernelPath::Ref => kernels::mll_gelu_backward(gx, go, x, null_mut(), 0),
            KernelPath::Fast => kernels::mll_gelu_backward_avx2(gx, go, x, null_mut(), 0),
        }
    }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Ô lấp chỗ của buffer đích: lộ ra ô không được ghi và ô bị ghi ngoài tensor.
const FILL: f32 = 1234.5;

/// Hai làn trên cùng `x`, `go` 1 chiều liền khối; dữ liệu bắt đầu ở ô `skip` của buffer.
fn check_flat(what: &str, x: &[f32], go: &[f32], skip: usize) {
    let n = x.len();
    let pad = |v: &[f32]| [vec![FILL; skip], v.to_vec()].concat();
    let (mut xb, mut gb) = (pad(x), pad(go));
    let run = |path, xb: &mut [f32], gb: &mut [f32]| {
        let mut out = vec![FILL; skip + n + 9];
        let at = |v: &mut [f32]| tensor(v[skip..].as_mut_ptr().cast(), DType::F32, &[n], &[1]);
        assert_eq!(status(path, &at(&mut out), &at(gb), &at(xb)), MLL_OK);
        bits(&out)
    };
    let want = run(KernelPath::Ref, &mut xb, &mut gb);
    let got = run(KernelPath::Fast, &mut xb, &mut gb);
    for (i, (w, g)) in want.iter().zip(&got).enumerate() {
        assert_eq!(
            w, g,
            "{what}, n {n}, lệch {skip}: ô {i} ref {w:08x} fast {g:08x}"
        );
    }
    let outside = |i: usize| i < skip || i >= skip + n;
    assert!((0..got.len()).all(|i| !outside(i) || got[i] == FILL.to_bits()));
}

/// Chạy `body` với FTZ/DAZ tắt rồi bật. Luồng riêng vì MXCSR thuộc từng luồng.
fn both_fp_modes(body: fn(&str)) {
    if check_fast_cpu().is_err() {
        return;
    }
    body("FTZ/DAZ tắt");
    std::thread::spawn(move || {
        set_ftz_daz();
        body("FTZ/DAZ bật");
    })
    .join()
    .expect("luồng FTZ/DAZ");
}

#[test]
fn finite_values_match_ref_bits() {
    both_fp_modes(|mode| {
        // Lẻ 5 ô để có đuôi; đầu ra hữu hạn nên thân vector quyết định mọi bit.
        let n = 200_005;
        check_flat(
            mode,
            &finite_values(n, 0x5eed),
            &finite_values(n, 0xbeef),
            0,
        );
        // grad_out = 1 để lộ nguyên bit của đạo hàm.
        check_flat(mode, &finite_values(n, 0xfeed), &vec![1.0; n], 3);
    });
}

#[test]
fn every_length_up_to_130_matches_ref_bits() {
    both_fp_modes(|mode| {
        for n in 1..=130usize {
            let seed = 0x1000 + n as u32;
            let (mut x, mut go) = (finite_values(n, seed), finite_values(n, seed ^ 0xffff));
            check_flat(&format!("{mode}, hữu hạn"), &x, &go, n % 9);
            sprinkle(&mut x, 16, seed);
            check_flat(&format!("{mode}, x có NaN/inf"), &x, &go, n % 7);
            sprinkle(&mut go, 4, seed + 1);
            check_flat(&format!("{mode}, cả hai có NaN/inf"), &x, &go, n % 5);
        }
    });
}

/// Một NaN hay vô cùng ở từng vị trí, kể cả phần đuôi, làm cả lời gọi trùng bit với ref.
#[test]
fn one_non_finite_value_at_each_position_matches_ref_bits() {
    both_fp_modes(|mode| {
        let n = 45;
        for at in 0..n {
            for special in NON_FINITE.map(f32::from_bits) {
                let (mut x, mut go) = (finite_values(n, 7), finite_values(n, 8));
                go[at] = special;
                check_flat(&format!("{mode}, go[{at}]"), &x, &go, 0);
                x[at] = f32::from_bits(0xffc5_5aa5);
                check_flat(&format!("{mode}, x[{at}] và go[{at}]"), &x, &go, 0);
                go[at] = 1.0;
                x[at] = special;
                check_flat(&format!("{mode}, x[{at}]"), &x, &go, 0);
            }
        }
    });
}

/// Layout không liền khối và kiểu khác f32: làn fast cho đúng byte của ref, không ghi
/// ô ngoài tensor.
#[test]
fn other_layouts_and_dtypes_match_ref_bytes() {
    both_fp_modes(|mode| {
        // (shape, stride grad_x, stride grad_out, stride x)
        type Case<'a> = (&'a [usize], &'a [usize], &'a [usize], &'a [usize]);
        let cases: [Case<'_>; 8] = [
            (&[8, 9], &[9, 1], &[9, 1], &[9, 1]),
            (&[2, 1, 40], &[40, 7, 1], &[40, 0, 1], &[40, 40, 1]),
            (&[8, 9], &[1, 8], &[9, 1], &[9, 1]),
            (&[8, 9], &[9, 1], &[1, 8], &[9, 1]),
            (&[8, 9], &[9, 1], &[9, 1], &[1, 8]),
            (&[8, 9], &[10, 1], &[9, 1], &[9, 1]),
            (&[8, 9], &[9, 1], &[0, 1], &[0, 1]),
            (&[50], &[2], &[1], &[3]),
        ];
        for dtype in [DType::F32, DType::F64, DType::BF16, DType::F16] {
            for (k, (shape, sgx, sgo, sx)) in cases.iter().enumerate() {
                // Mọi mẫu bit đều là một giá trị hợp lệ của cả bốn kiểu; f64 dùng cặp ô.
                let (mut x, mut go) = (finite_values(400, 21), finite_values(400, 22));
                let mut run = |path| {
                    let mut out = vec![u64::from(FILL.to_bits()); 200];
                    let gx = tensor(out.as_mut_ptr().cast(), dtype, shape, sgx);
                    // f64 cần căn 8 byte: chép sang buffer u64.
                    let wide = |v: &mut [f32]| -> Vec<u64> {
                        v.chunks(2)
                            .map(|p| u64::from(p[0].to_bits()) | u64::from(p[1].to_bits()) << 32)
                            .collect()
                    };
                    let (mut xw, mut gw) = (wide(&mut x), wide(&mut go));
                    let go = tensor(gw.as_mut_ptr().cast(), dtype, shape, sgo);
                    let x = tensor(xw.as_mut_ptr().cast(), dtype, shape, sx);
                    assert_eq!(status(path, &gx, &go, &x), MLL_OK, "{mode}, ca {k}");
                    out
                };
                assert_eq!(
                    run(KernelPath::Ref),
                    run(KernelPath::Fast),
                    "{mode}, ca {k}, {dtype:?}"
                );
            }
        }
    });
}

/// Mọi mô tả sai cho cùng mã lỗi trên hai làn và không đổi byte nào.
#[test]
fn rejected_calls_return_the_ref_status_and_write_nothing() {
    if check_fast_cpu().is_err() {
        return;
    }
    const N: usize = 64;
    let mut buf = finite_values(4 * N, 99);
    let before = bits(&buf);
    let base = buf.as_mut_ptr();
    let at = |cell: usize| tensor(base.wrapping_add(cell).cast(), DType::F32, &[N], &[1]);
    let (gx, go, x) = (at(0), at(N), at(2 * N));
    let edit = |t: &MllTensor, f: &dyn Fn(&mut MllTensor)| {
        let mut t = *t;
        f(&mut t);
        t
    };
    let byte_off =
        |t: &MllTensor| edit(t, &|t| t.data = t.data.cast::<u8>().wrapping_add(1).cast());
    let int = |t: &MllTensor| edit(t, &|t| t.dtype = DType::I32.code());
    let wide = |t: &MllTensor| edit(t, &|t| t.dtype = DType::F64.code());
    let short = |t: &MllTensor| edit(t, &|t| t.shape[0] -= 1);
    let no_data = |t: &MllTensor| edit(t, &|t| t.data = null_mut());
    let square = |t: &MllTensor, s: [i64; 2]| {
        edit(t, &|t| {
            t.ndim = 2;
            t.shape[..2].copy_from_slice(&[8, 8]);
            t.stride[..2].copy_from_slice(&s);
        })
    };
    let flat_4x16 = |t: &MllTensor| {
        edit(t, &|t| {
            t.ndim = 2;
            t.shape[..2].copy_from_slice(&[4, 16]);
            t.stride[..2].copy_from_slice(&[16, 1]);
        })
    };
    let cases: [(&str, [MllTensor; 3], MllStatus); 16] = [
        ("đích trùng x", [x, go, x], MLL_E_ALIAS),
        ("đích trùng grad_out", [go, go, x], MLL_E_ALIAS),
        ("đích chồng cuối x", [at(3 * N - 1), go, x], MLL_E_ALIAS),
        ("đích chồng đầu grad_out", [at(1), go, x], MLL_E_ALIAS),
        ("grad_out f64", [gx, wide(&go), x], MLL_E_DTYPE),
        ("x f64", [gx, go, wide(&x)], MLL_E_DTYPE),
        (
            "cả ba i32",
            [int(&gx), int(&go), int(&x)],
            MLL_E_UNSUPPORTED,
        ),
        ("grad_out ngắn", [gx, short(&go), x], MLL_E_SHAPE),
        ("x ngắn", [gx, go, short(&x)], MLL_E_SHAPE),
        (
            "grad_out cùng số phần tử, khác shape",
            [square(&gx, [8, 1]), flat_4x16(&go), square(&x, [8, 1])],
            MLL_E_SHAPE,
        ),
        ("x khác số chiều", [gx, go, square(&x, [8, 1])], MLL_E_SHAPE),
        ("grad_x NULL data", [no_data(&gx), go, x], MLL_E_ARG),
        ("x NULL data", [gx, go, no_data(&x)], MLL_E_ARG),
        (
            "grad_x lệch byte",
            [byte_off(&gx), at(2 * N), at(3 * N)],
            MLL_E_LAYOUT,
        ),
        ("x lệch byte", [gx, go, byte_off(&x)], MLL_E_LAYOUT),
        (
            "đích tự chồng",
            [square(&gx, [1, 1]), square(&go, [8, 1]), square(&x, [8, 1])],
            MLL_E_LAYOUT,
        ),
    ];
    for (what, [gx, go, x], want) in &cases {
        for path in [KernelPath::Ref, KernelPath::Fast] {
            assert_eq!(status(path, gx, go, x), *want, "{what}, {path:?}");
        }
    }
    for path in [KernelPath::Ref, KernelPath::Fast] {
        assert_eq!(status(path, null(), &go, &x), MLL_E_ARG);
        assert_eq!(status(path, &gx, null(), &x), MLL_E_ARG);
        assert_eq!(status(path, &gx, &go, null()), MLL_E_ARG);
    }
    assert_eq!(bits(&buf), before, "lời gọi bị chối đã ghi dữ liệu");
}

#[test]
fn both_dispatch_lanes_agree_and_honour_forbidden_ranges() {
    if check_fast_cpu().is_err() {
        return;
    }
    let n = 77;
    let (mut x, mut go) = (finite_values(n, 31), finite_values(n, 32));
    let xd = tensor(x.as_mut_ptr().cast(), DType::F32, &[n], &[1]);
    let god = tensor(go.as_mut_ptr().cast(), DType::F32, &[n], &[1]);
    let outs = [KernelPath::Ref, KernelPath::Fast].map(|path| {
        let mut out = vec![FILL; n];
        let gxd = tensor(out.as_mut_ptr().cast(), DType::F32, &[n], &[1]);
        // SAFETY: ba buffer `n` phần tử f32 rời nhau, sống qua lời gọi; workspace là 0;
        // CPU có lệnh của làn fast (đã hỏi ở trên).
        unsafe { dispatch_gelu_backward_lane_checked(&gxd, &god, &xd, path, &[], null_mut(), 0) }
            .expect("gelu backward");
        // Descriptor nằm trong khoảng cấm bị từ chối trước kernel.
        let desc = std::ptr::from_ref(&gxd) as usize;
        let inside = [(desc, desc + std::mem::size_of::<MllTensor>())];
        // SAFETY: như trên.
        let refused = unsafe {
            dispatch_gelu_backward_lane_checked(&gxd, &god, &xd, path, &inside, null_mut(), 0)
        };
        assert!(refused.is_err());
        bits(&out)
    });
    assert_eq!(outs[0], outs[1]);
    assert!(outs[0].iter().all(|b| *b != FILL.to_bits()));
}

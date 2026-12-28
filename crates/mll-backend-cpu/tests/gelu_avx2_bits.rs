//! GELU của làn fast (`mll_gelu_avx2`, fast/avx2/act.c) phải trùng từng byte với
//! làn ref (`mll_gelu`) trên mọi miền của erff: a = x/√2 dưới 2^-28, dưới 0.84375,
//! dưới 1.25, dưới 1/0.35, dưới 6 và từ 6 trở lên. Giá trị đặc biệt (±0, subnormal,
//! ±vô cùng, NaN) nằm trong cùng lô 8 với giá trị hữu hạn; hàng dài 1..20; stride
//! khác 1; cho f32, bf16 và f16. Gọi FFI qua `mll_backend_cpu::kernels`. Không có
//! AVX2/FMA thì test bỏ qua, như expf_batched.rs.

use mll_backend_cpu::cpu_features::check_fast_cpu;
use mll_backend_cpu::ffi::{MLL_MAX_DIMS, MLL_OK, MllStatus, MllTensor};
use mll_backend_cpu::kernels;
use mll_core::dtype::DType;
use std::ffi::c_void;

/// Bộ sinh số LCG cố định: mọi lần chạy cùng dữ liệu.
struct Lcg(u32);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0
    }

    /// Số trong [0, 1).
    fn unit(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
}

/// Biên các miền erff theo a = x/√2: 2^-28, 0.84375, 1.25, 1/0.35, 6.
const ERFF_EDGES: [f32; 5] = [1.0 / 268_435_456.0, 0.84375, 1.25, 1.0 / 0.35, 6.0];

const F32_FILL: f32 = 1234.5;
const BF16_FILL: u16 = 0x04d2;
const F16_FILL: u16 = 0x04d2;

/// Giá trị đặc biệt dạng f32: ±0, subnormal, ±vô cùng, NaN (hai dấu).
const F32_SPECIALS: [f32; 10] = [
    0.0,
    -0.0,
    f32::from_bits(1),
    -f32::from_bits(1),
    f32::from_bits(0x007f_ffff),
    f32::from_bits(0x807f_ffff),
    f32::INFINITY,
    f32::NEG_INFINITY,
    f32::NAN,
    f32::from_bits(0xffc0_0000),
];

/// Giá trị đặc biệt dạng bf16 (bit thô): ±0, subnormal, ±vô cùng, NaN.
const BF16_SPECIALS: [u16; 10] = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x007f, 0x807f, 0x7f80, 0xff80, 0x7fc0, 0xffc1,
];

/// Giá trị đặc biệt dạng f16 (bit thô): ±0, subnormal, ±vô cùng, NaN.
const F16_SPECIALS: [u16; 10] = [
    0x0000, 0x8000, 0x0001, 0x8001, 0x03ff, 0x83ff, 0x7c00, 0xfc00, 0x7e00, 0xfe01,
];

/// Giá trị f32 của lô thử: một phần tư là bit ngẫu nhiên (có NaN, vô cùng,
/// subnormal), còn lại độ lớn log-đều trong [2^-30, 2^5] với dấu ngẫu nhiên, rồi
/// ghi biên các miền erff (hai dấu, cộng vài ulp quanh biên).
fn f32_stream(n: usize, seed: u32) -> Vec<f32> {
    let mut rng = Lcg(seed);
    let mut out: Vec<f32> = (0..n)
        .map(|i| {
            if i % 4 == 0 {
                f32::from_bits(rng.next_u32())
            } else {
                let mag = (-30.0 + 35.0 * rng.unit()).exp2();
                if rng.next_u32() & 1 == 0 { mag } else { -mag }
            }
        })
        .collect();
    let mut slot = 0usize;
    for edge in ERFF_EDGES {
        let x = edge * std::f32::consts::SQRT_2;
        let bits = x.to_bits();
        for v in [
            x,
            -x,
            f32::from_bits(bits + 1),
            -f32::from_bits(bits + 1),
            f32::from_bits(bits - 1),
            -f32::from_bits(bits - 1),
        ] {
            out[(slot * 7919 + 3) % n] = v;
            slot += 1;
        }
    }
    out
}

/// f32 → bf16 bằng cắt bớt: đủ để sinh đầu vào hợp lệ (mọi bit đều là một bf16).
fn bf16_trunc(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

/// f32 → f16 bằng cắt bớt, có tràn vô cùng và subnormal: đủ để sinh đầu vào hợp lệ.
fn f16_trunc(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let mant = b & 0x007f_ffff;
    if exp == 0xff {
        return sign | if mant == 0 { 0x7c00 } else { 0x7e00 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        let shift = 1 - e;
        if shift > 10 {
            return sign;
        }
        return sign | ((mant | 0x0080_0000) >> (13 + shift)) as u16;
    }
    sign | ((e as u16) << 10) | (mant >> 13) as u16
}

/// Đặt giá trị đặc biệt vào `v`: một cụm liền nhau tại `cluster` (chung lô 8 với giá
/// trị hữu hạn hai bên) và một chỗ rải riêng cho từng giá trị.
fn place<T: Copy>(v: &mut [T], specials: &[T], cluster: usize) {
    let n = v.len();
    for (k, s) in specials.iter().enumerate() {
        v[(cluster + k) % n] = *s;
        v[(k * 104_729 + 17) % n] = *s;
    }
}

/// Lô `n` phần tử kiểu `T` từ dòng f32 `seed`, đổi bằng `conv`, rồi đặt đặc biệt.
fn stream<T: Copy>(n: usize, seed: u32, conv: fn(f32) -> T, specials: &[T]) -> Vec<T> {
    let mut v: Vec<T> = f32_stream(n, seed).into_iter().map(conv).collect();
    place(&mut v, specials, n / 3);
    v
}

fn id_f32(v: f32) -> f32 {
    v
}

/// Byte của một mảng f32 hoặc u16 (không có padding).
fn as_bytes<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: vùng nhớ của `v` gồm đúng size_of_val(v) byte liền nhau, và mượn
    // cùng thời gian sống với `v`. Chỉ dùng với f32 và u16.
    unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v)) }
}

/// Descriptor của tensor `shape` với bước `last_step` ở chiều cuối; stride tính theo phần tử.
fn desc<T>(data: &mut [T], dtype: DType, shape: &[usize], last_step: usize) -> MllTensor {
    let mut out_shape = [0i64; MLL_MAX_DIMS];
    let mut stride = [0i64; MLL_MAX_DIMS];
    let mut step = last_step as i64;
    for (axis, extent) in shape.iter().enumerate().rev() {
        out_shape[axis] = *extent as i64;
        stride[axis] = step;
        step *= *extent as i64;
    }
    MllTensor {
        data: data.as_mut_ptr().cast::<c_void>(),
        dtype: dtype.code(),
        ndim: shape.len() as i32,
        shape: out_shape,
        stride,
    }
}

/// Làn ref: `mll_gelu`. Workspace của gelu là 0 byte, nhưng vẫn hỏi để không giả định.
fn gelu_ref(out: *const MllTensor, x: *const MllTensor) -> MllStatus {
    // SAFETY: out và x là descriptor hợp lệ của hai buffer sống qua lời gọi; ws lấy
    // đúng theo workspace kernel báo.
    unsafe {
        let bytes = kernels::mll_gelu_workspace(out, x);
        let mut ws = vec![0u8; bytes];
        kernels::mll_gelu(out, x, ws.as_mut_ptr().cast::<c_void>(), bytes)
    }
}

/// Làn fast: `mll_gelu_avx2`. Chỉ gọi khi `check_fast_cpu` đã báo có AVX2/FMA.
fn gelu_avx2(out: *const MllTensor, x: *const MllTensor) -> MllStatus {
    // SAFETY: như gelu_ref; CPU đã được kiểm trước khi vào đây.
    unsafe {
        let bytes = kernels::mll_gelu_avx2_workspace(out, x);
        let mut ws = vec![0u8; bytes];
        kernels::mll_gelu_avx2(out, x, ws.as_mut_ptr().cast::<c_void>(), bytes)
    }
}

/// Chạy `gelu` trên `x` (hình `shape`, bước `x_step` ở chiều cuối) ghi vào out (bước
/// `out_step`), ô out ban đầu là `fill`. Trả về cả buffer out.
fn run_gelu<T: Copy>(
    gelu: fn(*const MllTensor, *const MllTensor) -> MllStatus,
    dtype: DType,
    shape: &[usize],
    mut x: Vec<T>,
    x_step: usize,
    out_step: usize,
    fill: T,
) -> Vec<T> {
    let total: usize = shape.iter().product();
    let mut out = vec![fill; out_step * total];
    let od = desc(&mut out, dtype, shape, out_step);
    let xd = desc(&mut x, dtype, shape, x_step);
    assert_eq!(gelu(&od, &xd), MLL_OK, "kernel trả lỗi");
    out
}

/// Hai làn phải trùng từng byte; các ô ngoài bước `out_step` không được chạm.
fn check_gelu<T: Copy>(
    label: &str,
    dtype: DType,
    shape: &[usize],
    x: Vec<T>,
    x_step: usize,
    out_step: usize,
    fill: T,
) {
    let reference = run_gelu(gelu_ref, dtype, shape, x.clone(), x_step, out_step, fill);
    let fast = run_gelu(gelu_avx2, dtype, shape, x, x_step, out_step, fill);
    assert_same(label, &reference, &fast);
    assert_gaps_kept(&format!("{label} ref"), &reference, out_step, fill);
    assert_gaps_kept(&format!("{label} avx2"), &fast, out_step, fill);
}

fn assert_same<T: Copy>(label: &str, want: &[T], got: &[T]) {
    assert_eq!(want.len(), got.len(), "{label}: độ dài buffer");
    let width = std::mem::size_of::<T>();
    let (a, b) = (as_bytes(want), as_bytes(got));
    if let Some(i) = (0..a.len()).find(|&i| a[i] != b[i]) {
        let e = i / width;
        panic!(
            "{label}: ô {e} lệch ở byte {}: ref {:02x?} avx2 {:02x?}",
            i % width,
            as_bytes(&want[e..=e]),
            as_bytes(&got[e..=e]),
        );
    }
}

/// Các ô ngoài bước `step` (chỗ không thuộc tensor) vẫn bằng `fill`.
fn assert_gaps_kept<T: Copy>(label: &str, out: &[T], step: usize, fill: T) {
    let fill_bytes = as_bytes(std::slice::from_ref(&fill));
    for (e, v) in out.iter().enumerate() {
        if e % step != 0 {
            assert_eq!(
                as_bytes(std::slice::from_ref(v)),
                fill_bytes,
                "{label}: ô {e} ngoài bước {step} bị ghi"
            );
        }
    }
}

#[test]
fn gelu_avx2_large_arrays_match_ref_bit_for_bit() {
    if check_fast_cpu().is_err() {
        return;
    }
    // 300.004 phần tử; độ dài hàng 75.001 không chia hết cho 8 nên có đuôi vô hướng.
    let (rows, len) = (4usize, 75_001usize);
    let n = rows * len;
    check_gelu(
        "f32 4x75001",
        DType::F32,
        &[rows, len],
        stream(n, 0x5eed, id_f32, &F32_SPECIALS[..]),
        1,
        1,
        F32_FILL,
    );
    check_gelu(
        "bf16 4x75001",
        DType::BF16,
        &[rows, len],
        stream(n, 0x5eed, bf16_trunc, &BF16_SPECIALS[..]),
        1,
        1,
        BF16_FILL,
    );
    check_gelu(
        "f16 4x75001",
        DType::F16,
        &[rows, len],
        stream(n, 0x5eed, f16_trunc, &F16_SPECIALS[..]),
        1,
        1,
        F16_FILL,
    );
    // Một hàng 300.003 phần tử (lẻ).
    let m = 300_003usize;
    check_gelu(
        "f32 1x300003",
        DType::F32,
        &[1, m],
        stream(m, 0xbeef, id_f32, &F32_SPECIALS[..]),
        1,
        1,
        F32_FILL,
    );
    check_gelu(
        "bf16 1x300003",
        DType::BF16,
        &[1, m],
        stream(m, 0xbeef, bf16_trunc, &BF16_SPECIALS[..]),
        1,
        1,
        BF16_FILL,
    );
    check_gelu(
        "f16 1x300003",
        DType::F16,
        &[1, m],
        stream(m, 0xbeef, f16_trunc, &F16_SPECIALS[..]),
        1,
        1,
        F16_FILL,
    );
}

#[test]
fn gelu_avx2_rows_len_1_to_20_match_ref_bit_for_bit() {
    if check_fast_cpu().is_err() {
        return;
    }
    for len in 1..=20usize {
        let rows = 5usize;
        let n = rows * len;
        let seed = 0x1000 + len as u32;
        let shape = [rows, len];
        check_gelu(
            &format!("f32 len {len}"),
            DType::F32,
            &shape,
            stream(n, seed, id_f32, &F32_SPECIALS[..]),
            1,
            1,
            F32_FILL,
        );
        check_gelu(
            &format!("bf16 len {len}"),
            DType::BF16,
            &shape,
            stream(n, seed, bf16_trunc, &BF16_SPECIALS[..]),
            1,
            1,
            BF16_FILL,
        );
        check_gelu(
            &format!("f16 len {len}"),
            DType::F16,
            &shape,
            stream(n, seed, f16_trunc, &F16_SPECIALS[..]),
            1,
            1,
            F16_FILL,
        );
    }
}

#[test]
fn gelu_avx2_strided_rows_match_ref_and_keep_gaps() {
    if check_fast_cpu().is_err() {
        return;
    }
    for len in 1..=20usize {
        let rows = 3usize;
        let total = rows * len;
        let shape = [rows, len];
        for (x_step, out_step) in [(2usize, 1usize), (1, 2), (2, 3)] {
            let seed = 0x2000 + (len * 16 + x_step * 4 + out_step) as u32;
            let tag = format!("len {len} xstep {x_step} outstep {out_step}");
            check_gelu(
                &format!("f32 {tag}"),
                DType::F32,
                &shape,
                stream(x_step * total, seed, id_f32, &F32_SPECIALS[..]),
                x_step,
                out_step,
                F32_FILL,
            );
            check_gelu(
                &format!("bf16 {tag}"),
                DType::BF16,
                &shape,
                stream(x_step * total, seed, bf16_trunc, &BF16_SPECIALS[..]),
                x_step,
                out_step,
                BF16_FILL,
            );
            check_gelu(
                &format!("f16 {tag}"),
                DType::F16,
                &shape,
                stream(x_step * total, seed, f16_trunc, &F16_SPECIALS[..]),
                x_step,
                out_step,
                F16_FILL,
            );
        }
    }
}

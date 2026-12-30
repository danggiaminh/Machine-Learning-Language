//! Cast f32 -> bf16 qua kernel FFI `mll_cast` (lane Ref) và `mll_cast_avx2` (lane Fast).
//!
//! Kỳ vọng từng mẫu bit `b` của f32:
//! - NaN (`b & 0x7FFF_FFFF > 0x7F80_0000`): `((b >> 16) | 0x40) as u16`;
//! - còn lại: `((b + 0x7FFF + ((b >> 16) & 1)) >> 16) as u16`, cộng quấn.
//!
//! Tensor 1 chiều liên tục, không chia hết cho 8 để phần đuôi vô hướng cũng chạy.
//! Máy không có AVX2 hoặc F16C thì bỏ qua ca và in một dòng.

#![cfg(target_arch = "x86_64")]

use std::ffi::c_void;

use mll_backend_cpu::ffi::{MLL_OK, MllTensor};
use mll_backend_cpu::kernels::{
    mll_cast, mll_cast_avx2, mll_cast_avx2_workspace, mll_cast_workspace,
};

/// Mã dtype trong mll-core/src/dtype.rs: F32 = 2, BF16 = 3.
const DTYPE_F32: i32 = 2;
const DTYPE_BF16: i32 = 3;

/// Dấu của f32 (bit 31) và mantissa cần kiểm.
const SIGNS: [u32; 2] = [0, 0x8000_0000];
const MANTISSAS: [u32; 10] = [
    0, 1, 0x7FFF, 0x8000, 0x8001, 0x17FFF, 0x18000, 0x7F_7FFF, 0x7F_8000, 0x7F_FFFF,
];

fn tensor(data: *mut c_void, dtype: i32, n: i64) -> MllTensor {
    MllTensor {
        data,
        dtype,
        ndim: 1,
        shape: [n, 0, 0, 0, 0, 0, 0, 0],
        stride: [1, 0, 0, 0, 0, 0, 0, 0],
    }
}

/// Kỳ vọng bf16 của một mẫu bit f32.
fn expected_bf16(b: u32) -> u16 {
    if b & 0x7FFF_FFFF > 0x7F80_0000 {
        ((b >> 16) | 0x40) as u16
    } else {
        (b.wrapping_add(0x7FFF).wrapping_add((b >> 16) & 1) >> 16) as u16
    }
}

/// Kiểm từng phần tử; dừng ở phần tử lệch đầu tiên và in mẫu bit vào, ra, kỳ vọng.
fn check_bf16(label: &str, input: &[u32], out: &[u16]) {
    for (i, (&b, &got)) in input.iter().zip(out.iter()).enumerate() {
        let want = expected_bf16(b);
        assert!(
            got == want,
            "{label}, phần tử {i}: vào 0x{b:08x}, ra 0x{got:04x}, kỳ vọng 0x{want:04x}"
        );
    }
}

/// Gọi một lane cast f32 -> bf16 trên tensor 1 chiều liên tục; trả trạng thái FFI.
fn cast_lane(fast: bool, input: &mut [u32], out: &mut [u16]) -> i32 {
    let n = input.len() as i64;
    let in_t = tensor(input.as_mut_ptr().cast::<c_void>(), DTYPE_F32, n);
    let out_t = tensor(out.as_mut_ptr().cast::<c_void>(), DTYPE_BF16, n);
    unsafe {
        if fast {
            let need = mll_cast_avx2_workspace(&out_t, &in_t);
            let mut ws = vec![0u8; need.max(8)];
            mll_cast_avx2(&out_t, &in_t, ws.as_mut_ptr().cast::<c_void>(), ws.len())
        } else {
            let need = mll_cast_workspace(&out_t, &in_t);
            let mut ws = vec![0u8; need.max(8)];
            mll_cast(&out_t, &in_t, ws.as_mut_ptr().cast::<c_void>(), ws.len())
        }
    }
}

/// Đệm để độ dài không chia hết cho 8, rồi chạy cả hai lane và kiểm kỳ vọng.
fn run_cast_lanes(name: &str, mut bits: Vec<u32>) {
    if bits.len().is_multiple_of(8) {
        bits.push(0x3F80_0000);
    }
    assert!(
        !bits.len().is_multiple_of(8),
        "{name}: độ dài phải không chia hết cho 8"
    );
    for (lane, fast) in [("Ref mll_cast", false), ("Fast mll_cast_avx2", true)] {
        let mut input = bits.clone();
        let mut out = vec![0xDEADu16; input.len()];
        let st = cast_lane(fast, &mut input, &mut out);
        assert_eq!(st, MLL_OK, "{name}, {lane}: trạng thái FFI {st}");
        check_bf16(&format!("{name}, {lane}"), &bits, &out);
    }
}

/// Bỏ qua khi máy không có AVX2 và F16C.
fn have_avx2_f16c() -> bool {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("f16c") {
        true
    } else {
        eprintln!("bỏ qua máy không có AVX2+F16C");
        false
    }
}

// Mọi mẫu 0x7FFF_0000 + k (65536 mẫu), đều là NaN.
#[test]
fn h6_bf16_cast_block_0x7fff_all_65536_samples() {
    if !have_avx2_f16c() {
        return;
    }
    let bits: Vec<u32> = (0..65536u32).map(|k| 0x7FFF_0000 + k).collect();
    run_cast_lanes("khối 0x7FFF_0000 + k", bits);
}

// Mọi mẫu 0xFFFF_0000 + k (65536 mẫu), đều là NaN.
#[test]
fn h6_bf16_cast_block_0xffff_all_65536_samples() {
    if !have_avx2_f16c() {
        return;
    }
    let bits: Vec<u32> = (0..65536u32).map(|k| 0xFFFF_0000 + k).collect();
    run_cast_lanes("khối 0xFFFF_0000 + k", bits);
}

// NaN thưa: payload 1..=0x7F_FFFF, bước 97, cả hai dấu.
#[test]
fn h6_bf16_cast_sparse_nan_payloads_both_signs() {
    if !have_avx2_f16c() {
        return;
    }
    let mut bits = Vec::new();
    for sign in SIGNS {
        for payload in (1..=0x7F_FFFFu32).step_by(97) {
            bits.push(sign | 0x7F80_0000 | payload);
        }
    }
    run_cast_lanes("NaN thưa, bước 97", bits);
}

// Không phải NaN: mọi số mũ 0..=254 với các mantissa đã chọn, cùng vô cực, cả hai dấu.
#[test]
fn h6_bf16_cast_non_nan_exponents_and_mantissas_both_signs() {
    if !have_avx2_f16c() {
        return;
    }
    let mut bits = Vec::new();
    for sign in SIGNS {
        for e in 0..=254u32 {
            for m in MANTISSAS {
                bits.push(sign | (e << 23) | m);
            }
        }
        // Số mũ 255 với mantissa 0: vô cực.
        bits.push(sign | 0x7F80_0000);
    }
    run_cast_lanes("không phải NaN, mọi số mũ", bits);
}

// Tensor ngắn 1..=15 phần tử: phần đuôi vô hướng chạy đủ, trộn NaN và không NaN.
#[test]
fn h6_bf16_cast_short_tensors_cover_scalar_tail() {
    if !have_avx2_f16c() {
        return;
    }
    const MIX: [u32; 12] = [
        0x3F80_0000,
        0x7FC0_0000,
        0x7F80_0001,
        0xFF80_0000,
        0x0000_0001,
        0x7F7F_FFFF,
        0x8000_8000,
        0x7FFF_0000,
        0xFFC0_1234,
        0x3F80_8000,
        0xC2F6_E979,
        0x7F80_0000,
    ];
    for len in 1..=15usize {
        let bits: Vec<u32> = (0..len).map(|k| MIX[k % MIX.len()]).collect();
        run_cast_lanes(&format!("đuôi, độ dài {len}"), bits);
    }
}

// ---------------------------------------------------------------------------
// Cast bf16 -> f32 (L-1) và f16 -> f32 qua cả hai làn.
// ---------------------------------------------------------------------------

/// Mã dtype trong mll-core/src/dtype.rs: F16 = 4.
const DTYPE_F16: i32 = 4;

/// Cast một tensor 1 chiều nguồn `dtype_in` (bf16 hoặc f16) sang f32; trả trạng thái FFI.
fn cast_up_lane(fast: bool, input: &mut [u16], dtype_in: i32, out: &mut [u32]) -> i32 {
    let n = input.len() as i64;
    let in_t = tensor(input.as_mut_ptr().cast::<c_void>(), dtype_in, n);
    let out_t = tensor(out.as_mut_ptr().cast::<c_void>(), DTYPE_F32, n);
    unsafe {
        if fast {
            let need = mll_cast_avx2_workspace(&out_t, &in_t);
            let mut ws = vec![0u8; need.max(8)];
            mll_cast_avx2(&out_t, &in_t, ws.as_mut_ptr().cast::<c_void>(), ws.len())
        } else {
            let need = mll_cast_workspace(&out_t, &in_t);
            let mut ws = vec![0u8; need.max(8)];
            mll_cast(&out_t, &in_t, ws.as_mut_ptr().cast::<c_void>(), ws.len())
        }
    }
}

/// Kỳ vọng f32 của một mẫu bf16: NaN được làm câm (đặt bit 0x40), còn lại dịch 16 bit.
fn expected_f32_from_bf16(b: u16) -> u32 {
    if b & 0x7FFF > 0x7F80 {
        u32::from(b | 0x40) << 16
    } else {
        u32::from(b) << 16
    }
}

const LANE_NAMES: [(&str, bool); 2] = [("Ref mll_cast", false), ("Fast mll_cast_avx2", true)];

// Đúng 11 phần tử (8 làn vector + 3 đuôi), cả hai làn phải ra đúng từng bit.
#[test]
fn h6_bf16_to_f32_signaling_nan_is_quieted_on_both_lanes() {
    if !have_avx2_f16c() {
        return;
    }
    let input: Vec<u16> = vec![
        0x7F81, 0xFF81, 0x7FBF, 0x7FC0, 0x7FC1, 0x7F80, 0xFF80, 0x3F80, 0x7F81, 0xFF81, 0x7FBF,
    ];
    let want: [u32; 11] = [
        0x7FC1_0000,
        0xFFC1_0000,
        0x7FFF_0000,
        0x7FC0_0000,
        0x7FC1_0000,
        0x7F80_0000,
        0xFF80_0000,
        0x3F80_0000,
        0x7FC1_0000,
        0xFFC1_0000,
        0x7FFF_0000,
    ];
    for (lane, fast) in LANE_NAMES {
        let mut bits_in = input.clone();
        let mut out = vec![0xDEAD_BEEFu32; input.len()];
        let st = cast_up_lane(fast, &mut bits_in, DTYPE_BF16, &mut out);
        assert_eq!(st, MLL_OK, "{lane}: trạng thái FFI");
        assert_eq!(out, want, "{lane}");
    }
}

// Đủ 65536 mẫu bf16: mỗi làn khớp kỳ vọng, và fast trùng bit ref.
#[test]
fn h6_bf16_to_f32_all_65536_samples_match_expected_and_ref() {
    if !have_avx2_f16c() {
        return;
    }
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let mut results: Vec<Vec<u32>> = Vec::new();
    for (lane, fast) in LANE_NAMES {
        let mut input = all.clone();
        let mut out = vec![0u32; all.len()];
        let st = cast_up_lane(fast, &mut input, DTYPE_BF16, &mut out);
        assert_eq!(st, MLL_OK, "{lane}: trạng thái FFI");
        for (i, (&b, &got)) in all.iter().zip(&out).enumerate() {
            let want = expected_f32_from_bf16(b);
            assert!(
                got == want,
                "{lane}, mẫu {i}: vào 0x{b:04x}, ra 0x{got:08x}, kỳ vọng 0x{want:08x}"
            );
        }
        results.push(out);
    }
    assert!(results[0] == results[1], "fast phải trùng bit ref");
}

// Đủ 65536 mẫu f16: fast trùng bit ref.
#[test]
fn h6_f16_to_f32_all_65536_samples_fast_matches_ref() {
    if !have_avx2_f16c() {
        return;
    }
    let all: Vec<u16> = (0..=u16::MAX).collect();
    let mut results: Vec<Vec<u32>> = Vec::new();
    for (lane, fast) in LANE_NAMES {
        let mut input = all.clone();
        let mut out = vec![0u32; all.len()];
        let st = cast_up_lane(fast, &mut input, DTYPE_F16, &mut out);
        assert_eq!(st, MLL_OK, "{lane}: trạng thái FFI");
        results.push(out);
    }
    if let Some(i) = results[0].iter().zip(&results[1]).position(|(a, b)| a != b) {
        panic!(
            "f16 mẫu 0x{:04x}: ref 0x{:08x}, fast 0x{:08x}",
            all[i], results[0][i], results[1][i]
        );
    }
}

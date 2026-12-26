//! Kiểm ABI C của backend CPU: dtype, bố cục MllTensor, mã trạng thái (kiểm bố cục lúc chạy).
//! Mọi so sánh là bit hoặc số nguyên, tolerance = 0. Không skip, không crate ngoài.
//! Chỉ dùng API công khai: mll_backend_cpu::ffi (MllTensor, hằng, raw) và mll_core::dtype::DType.
//! Riêng k2 khai báo trực tiếp hai hàm mll_abi_status_* trong file này, không qua ffi::raw.
//! Ca a–k và k2 là ca bắt buộc. Ca x1–x5 là bổ sung suy ra từ hợp đồng, tách riêng để lỗi không bị gán nhầm cho ca bắt buộc.

use mll_backend_cpu::ffi::{self, MllTensor, raw};
use mll_core::dtype::DType;

// ---------- Hàm bọc: mọi lời gọi raw::* nằm trong unsafe ----------

fn c_f32_to_f16(x: f32) -> u16 {
    // SAFETY: hàm C thuần, không đọc con trỏ, không có tiền điều kiện.
    unsafe { raw::mll_abi_f32_to_f16(x) }
}

fn c_f16_to_f32(h: u16) -> f32 {
    // SAFETY: hàm C thuần, không đọc con trỏ, không có tiền điều kiện.
    unsafe { raw::mll_abi_f16_to_f32(h) }
}

fn c_f32_to_bf16(x: f32) -> u16 {
    // SAFETY: hàm C thuần, không đọc con trỏ, không có tiền điều kiện.
    unsafe { raw::mll_abi_f32_to_bf16(x) }
}

fn c_bf16_to_f32(b: u16) -> f32 {
    // SAFETY: hàm C thuần, không đọc con trỏ, không có tiền điều kiện.
    unsafe { raw::mll_abi_bf16_to_f32(b) }
}

fn c_dtype_size(code: i32) -> i64 {
    // SAFETY: hàm C thuần, chỉ đọc số nguyên.
    unsafe { raw::mll_abi_dtype_size(code) }
}

// ---------- Vị từ NaN theo bit (không dùng so sánh float) ----------

/// NaN f16: mũ 11111, mantissa khác 0.
fn is_nan_f16(h: u16) -> bool {
    (h & 0x7C00) == 0x7C00 && (h & 0x03FF) != 0
}

/// NaN bf16: mũ 11111111, mantissa khác 0.
fn is_nan_bf16(b: u16) -> bool {
    (b & 0x7F80) == 0x7F80 && (b & 0x007F) != 0
}

/// Gom mọi dòng lệch: nếu có thì panic một lần, kèm tổng số và tối đa 10 dòng đầu.
fn fail_if_any(name: &str, mismatches: &[String]) {
    if mismatches.is_empty() {
        return;
    }
    let head: Vec<&str> = mismatches.iter().take(10).map(String::as_str).collect();
    panic!(
        "{name}: {} dòng lệch (in tối đa 10 dòng đầu):\n{}",
        mismatches.len(),
        head.join("\n")
    );
}

// ======================= CA BẮT BUỘC a–k =======================

// ---------- a) Phiên bản ABI ----------

#[test]
fn a_abi_version_is_1() {
    // SAFETY: hàm C thuần, không có tham số.
    let v = unsafe { raw::mll_abi_version() };
    assert_eq!(v, 1);
}

// ---------- b) Bố cục MllTensor ----------

#[test]
fn b_tensor_layout_matches_contract() {
    // Điền sẵn -999 để một mảng không được ghi sẽ lộ ra ngay.
    let mut layout = [-999i64; 6];
    // SAFETY: con trỏ trỏ tới mảng 6 phần tử i64 còn sống; C ghi đúng 6 giá trị.
    unsafe { raw::mll_abi_tensor_layout(layout.as_mut_ptr()) };
    assert_eq!(layout, [144, 0, 8, 12, 16, 80]);

    assert_eq!(std::mem::size_of::<MllTensor>(), 144);
    assert_eq!(core::mem::offset_of!(MllTensor, data), 0);
    assert_eq!(core::mem::offset_of!(MllTensor, dtype), 8);
    assert_eq!(core::mem::offset_of!(MllTensor, ndim), 12);
    assert_eq!(core::mem::offset_of!(MllTensor, shape), 16);
    assert_eq!(core::mem::offset_of!(MllTensor, stride), 80);

    // Cùng các số đó với mảng C ghi ra (kiểu i64).
    assert_eq!(std::mem::size_of::<MllTensor>() as i64, layout[0]);
    assert_eq!(core::mem::offset_of!(MllTensor, data) as i64, layout[1]);
    assert_eq!(core::mem::offset_of!(MllTensor, dtype) as i64, layout[2]);
    assert_eq!(core::mem::offset_of!(MllTensor, ndim) as i64, layout[3]);
    assert_eq!(core::mem::offset_of!(MllTensor, shape) as i64, layout[4]);
    assert_eq!(core::mem::offset_of!(MllTensor, stride) as i64, layout[5]);
}

// ---------- c) Kích thước dtype ----------

#[test]
fn c_dtype_size_codes_match_contract() {
    let mut bad = Vec::new();

    // Mã 1..=8 -> số byte.
    let expected: [i64; 8] = [8, 4, 2, 2, 8, 4, 1, 1];
    for (i, want) in expected.iter().enumerate() {
        let code = i as i32 + 1;
        let got = c_dtype_size(code);
        if got != *want {
            bad.push(format!("mã {code}: got {got}, want {want}"));
        }
    }

    // Mã ngoài 1..=8 phải trả -1.
    for code in [0i32, 9, -1, 100] {
        let got = c_dtype_size(code);
        if got != -1 {
            bad.push(format!("mã {code} không hợp lệ: got {got}, want -1"));
        }
    }

    // Với mọi phần tử DType::ALL: mll_abi_dtype_size(d.code()) == d.size_bytes().
    for d in DType::ALL {
        let code = d.code();
        let got = c_dtype_size(code);
        let want = d.size_bytes() as i64;
        if got != want {
            bad.push(format!(
                "DType mã {code}: mll_abi_dtype_size = {got}, size_bytes = {want}"
            ));
        }
    }

    fail_if_any("c", &bad);
}

// ---------- d) f32 -> f16, RNE, bit-exact ----------

#[test]
fn d_f32_to_f16_bit_exact() {
    // (bit f32 đầu vào, mã f16 kỳ vọng, nhãn). Đầu vào là mẫu bit để không phụ thuộc literal float.
    let cases: &[(u32, u16, &str)] = &[
        (0x3F80_0000, 0x3C00, "1.0"),
        (0xC000_0000, 0xC000, "-2.0"),
        (0x477F_E000, 0x7BFF, "65504.0"),
        (0x477F_F000, 0x7C00, "65520.0 (hòa, làm tròn lên thành inf)"),
        (0xC77F_F000, 0xFC00, "-65520.0"),
        (0x3380_0000, 0x0001, "2^-24"),
        (0x3300_0000, 0x0000, "2^-25 (hòa về 0)"),
        (0x3340_0000, 0x0001, "1.5*2^-25"),
        (0x3280_0000, 0x0000, "2^-26"),
        (0x3800_0000, 0x0200, "2^-15"),
        (0x3880_0000, 0x0400, "2^-14"),
        (0x8000_0000, 0x8000, "-0.0"),
        (0x7F80_0000, 0x7C00, "+inf"),
        (0xFF80_0000, 0xFC00, "-inf"),
        (0x3F80_1000, 0x3C00, "1+2^-11 (hòa về chẵn)"),
        (0x3F80_3000, 0x3C02, "1+3*2^-11 (hòa về chẵn)"),
    ];
    let mut bad = Vec::new();
    for &(bits, want, label) in cases {
        let got = c_f32_to_f16(f32::from_bits(bits));
        if got != want {
            bad.push(format!(
                "{label} [0x{bits:08X}]: got 0x{got:04X}, want 0x{want:04X}"
            ));
        }
    }
    fail_if_any("d", &bad);
}

// ---------- e) f32::NAN -> f16 là NaN quiet ----------

#[test]
fn e_f32_nan_to_f16_is_quiet_nan() {
    let h = c_f32_to_f16(f32::NAN);
    assert!(
        (h & 0x7C00) == 0x7C00 && (h & 0x03FF) != 0 && (h & 0x0200) != 0,
        "f32::NAN -> f16 0x{h:04X} không phải NaN quiet"
    );
}

// ---------- f) f16 -> f32, so bit ----------

#[test]
fn f_f16_to_f32_bit_exact() {
    // (mã f16, bit f32 kỳ vọng)
    let cases: &[(u16, u32)] = &[
        (0x3C00, 0x3F80_0000), // 1.0
        (0x0001, 0x3380_0000), // 2^-24
        (0x7BFF, 0x477F_E000), // 65504.0
        (0x7C00, 0x7F80_0000), // +inf
        (0xFC00, 0xFF80_0000), // -inf
        (0x8000, 0x8000_0000), // -0.0
    ];
    let mut bad = Vec::new();
    for &(h, want) in cases {
        let got = c_f16_to_f32(h).to_bits();
        if got != want {
            bad.push(format!(
                "f16 0x{h:04X}: got f32 bits 0x{got:08X}, want 0x{want:08X}"
            ));
        }
    }
    // NaN: chỉ kiểm là NaN.
    let nan = c_f16_to_f32(0x7E00);
    if !nan.is_nan() {
        bad.push(format!(
            "f16 0x7E00: không phải NaN (f32 bits 0x{:08X})",
            nan.to_bits()
        ));
    }
    fail_if_any("f", &bad);
}

// ---------- g) Đảo chiều f16 trên mọi mã không NaN ----------

#[test]
fn g_f16_round_trip_all_non_nan_codes() {
    let mut total = 0usize;
    let mut nan_seen = 0usize;
    let mut tested = 0usize;
    let mut bad = Vec::new();
    for h in 0..=u16::MAX {
        total += 1;
        if is_nan_f16(h) {
            nan_seen += 1;
            continue;
        }
        tested += 1;
        let f = c_f16_to_f32(h);
        let back = c_f32_to_f16(f);
        if back != h {
            let fb = f.to_bits();
            bad.push(format!(
                "f16 0x{h:04X} -> f32 0x{fb:08X} -> f16 0x{back:04X}"
            ));
        }
    }
    // 65536 mã; NaN f16 = 2 dấu x 1023 mantissa = 2046; còn 63490 mã phải được kiểm.
    assert_eq!(total, 65536, "số mẫu lặp");
    assert_eq!(nan_seen, 2046, "số mã NaN f16");
    assert_eq!(tested, 63490, "số mã không NaN được kiểm");
    fail_if_any("g", &bad);
}

// ---------- h) f32 -> bf16, RNE, và NaN ----------

#[test]
fn h_f32_to_bf16_rne_and_nan() {
    // (bit f32, mã bf16 kỳ vọng, nhãn)
    let cases: &[(u32, u16, &str)] = &[
        (0x3F80_0000, 0x3F80, "1.0"),
        (0x3F80_8000, 0x3F80, "hòa, mantissa chẵn giữ nguyên"),
        (0x3F81_8000, 0x3F82, "hòa, mantissa lẻ làm tròn lên chẵn"),
    ];
    let mut bad = Vec::new();
    for &(bits, want, label) in cases {
        let got = c_f32_to_bf16(f32::from_bits(bits));
        if got != want {
            bad.push(format!(
                "{label} [0x{bits:08X}]: got 0x{got:04X}, want 0x{want:04X}"
            ));
        }
    }
    let nan = c_f32_to_bf16(f32::from_bits(0x7FC0_0001));
    if !is_nan_bf16(nan) {
        bad.push(format!("f32 0x7FC00001 -> bf16 0x{nan:04X} không phải NaN"));
    }
    fail_if_any("h", &bad);
}

// ---------- i) bf16 -> f32, so bit ----------

#[test]
fn i_bf16_to_f32_bit_exact() {
    // (mã bf16, bit f32 kỳ vọng)
    let cases: &[(u16, u32)] = &[
        (0x3F80, 0x3F80_0000), // 1.0
        (0x0001, 0x0001_0000), // subnormal được giữ
        (0xC000, 0xC000_0000), // -2.0
    ];
    let mut bad = Vec::new();
    for &(b, want) in cases {
        let got = c_bf16_to_f32(b).to_bits();
        if got != want {
            bad.push(format!(
                "bf16 0x{b:04X}: got f32 bits 0x{got:08X}, want 0x{want:08X}"
            ));
        }
    }
    fail_if_any("i", &bad);
}

// ---------- j) Đảo chiều bf16 trên mọi mã không NaN ----------

#[test]
fn j_bf16_round_trip_all_non_nan_codes() {
    let mut total = 0usize;
    let mut nan_seen = 0usize;
    let mut tested = 0usize;
    let mut bad = Vec::new();
    for b in 0..=u16::MAX {
        total += 1;
        if is_nan_bf16(b) {
            nan_seen += 1;
            continue;
        }
        tested += 1;
        let f = c_bf16_to_f32(b);
        let back = c_f32_to_bf16(f);
        if back != b {
            let fb = f.to_bits();
            bad.push(format!(
                "bf16 0x{b:04X} -> f32 0x{fb:08X} -> bf16 0x{back:04X}"
            ));
        }
    }
    // 65536 mã; NaN bf16 = 2 dấu x 127 mantissa = 254; còn 65282 mã phải được kiểm.
    assert_eq!(total, 65536, "số mẫu lặp");
    assert_eq!(nan_seen, 254, "số mã NaN bf16");
    assert_eq!(tested, 65282, "số mã không NaN được kiểm");
    fail_if_any("j", &bad);
}

// ---------- k) Mã trạng thái ----------

#[test]
fn k_status_constants_match_contract() {
    let rows: &[(&str, i64, i64)] = &[
        ("MLL_OK", ffi::MLL_OK as i64, 0),
        ("MLL_E_DTYPE", ffi::MLL_E_DTYPE as i64, 1),
        ("MLL_E_SHAPE", ffi::MLL_E_SHAPE as i64, 2),
        ("MLL_E_LAYOUT", ffi::MLL_E_LAYOUT as i64, 3),
        ("MLL_E_ALIAS", ffi::MLL_E_ALIAS as i64, 4),
        ("MLL_E_WORKSPACE", ffi::MLL_E_WORKSPACE as i64, 5),
        ("MLL_E_INDEX", ffi::MLL_E_INDEX as i64, 6),
        ("MLL_E_PAGE", ffi::MLL_E_PAGE as i64, 7),
        ("MLL_E_ARG", ffi::MLL_E_ARG as i64, 8),
        ("MLL_E_UNSUPPORTED", ffi::MLL_E_UNSUPPORTED as i64, 9),
        ("MLL_E_INTERNAL", ffi::MLL_E_INTERNAL as i64, 10),
        ("MLL_E_ALIAS_PHYS", ffi::MLL_E_ALIAS_PHYS as i64, 11),
        ("MLL_E_INVARIANT", ffi::MLL_E_INVARIANT as i64, 12),
    ];
    let mut bad = Vec::new();
    for &(name, got, want) in rows {
        if got != want {
            bad.push(format!("{name}: got {got}, want {want}"));
        }
    }
    fail_if_any("k", &bad);
}

// ---------- k2) Mã trạng thái phía C ----------

// Khai báo trực tiếp hai hàm C mã trạng thái, không qua ffi::raw.
unsafe extern "C" {
    fn mll_abi_status_count() -> i32;
    fn mll_abi_status_value(idx: i32) -> i32;
}

fn c_status_count() -> i32 {
    // SAFETY: hàm C thuần, không có tham số, không đọc con trỏ.
    unsafe { mll_abi_status_count() }
}

fn c_status_value(idx: i32) -> i32 {
    // SAFETY: hàm C thuần, chỉ đọc số nguyên idx.
    unsafe { mll_abi_status_value(idx) }
}

/// Bảng R: (tên, hằng trong ffi.rs, giá trị theo hợp đồng), theo thứ tự idx 0..=12.
fn k2_rows() -> [(&'static str, i32, i32); 13] {
    [
        ("MLL_OK", ffi::MLL_OK, 0),
        ("MLL_E_DTYPE", ffi::MLL_E_DTYPE, 1),
        ("MLL_E_SHAPE", ffi::MLL_E_SHAPE, 2),
        ("MLL_E_LAYOUT", ffi::MLL_E_LAYOUT, 3),
        ("MLL_E_ALIAS", ffi::MLL_E_ALIAS, 4),
        ("MLL_E_WORKSPACE", ffi::MLL_E_WORKSPACE, 5),
        ("MLL_E_INDEX", ffi::MLL_E_INDEX, 6),
        ("MLL_E_PAGE", ffi::MLL_E_PAGE, 7),
        ("MLL_E_ARG", ffi::MLL_E_ARG, 8),
        ("MLL_E_UNSUPPORTED", ffi::MLL_E_UNSUPPORTED, 9),
        ("MLL_E_INTERNAL", ffi::MLL_E_INTERNAL, 10),
        ("MLL_E_ALIAS_PHYS", ffi::MLL_E_ALIAS_PHYS, 11),
        ("MLL_E_INVARIANT", ffi::MLL_E_INVARIANT, 12),
    ]
}

/// Số mã trạng thái phía C là 13 và bằng độ dài bảng R.
#[test]
fn k2_status_count() {
    let rows = k2_rows();
    assert_eq!(c_status_count(), 13, "c_status_count() phải là 13 ");
    assert_eq!(
        c_status_count(),
        rows.len() as i32,
        "c_status_count() phải bằng R.len()"
    );
    assert_eq!(
        c_status_count(),
        ffi::MLL_STATUS_COUNT,
        "c_status_count() phải bằng ffi::MLL_STATUS_COUNT"
    );
}

/// Với mỗi idx trong 0..=12, mã C khớp hằng ffi.rs và giá trị trong bảng R (tolerance = 0).
#[test]
fn k2_status_values_match_ffi_and_contract() {
    let rows = k2_rows();
    let mut bad = Vec::new();
    for (idx, &(name, ffi_value, contract_value)) in rows.iter().enumerate() {
        let got = c_status_value(idx as i32);
        if got != ffi_value || got != contract_value {
            bad.push(format!(
                "{name} (idx {idx}): C {got}, ffi.rs {ffi_value}, {contract_value}"
            ));
        }
    }
    fail_if_any("k2", &bad);
}

/// idx ngoài 0..=12, kể cả biên âm, i32::MIN và i32::MAX, phải trả -1.
#[test]
fn k2_status_value_out_of_range() {
    for idx in [-1i32, 13, 14, 100, i32::MIN, i32::MAX] {
        assert_eq!(
            c_status_value(idx),
            -1,
            "idx {idx} ngoài 0..=12 phải trả -1"
        );
    }
}

/// Mọi giá trị không âm và 13 giá trị đôi một khác nhau.
#[test]
fn k2_status_values_distinct() {
    let values: Vec<i32> = (0..13).map(c_status_value).collect();
    for (idx, &v) in values.iter().enumerate() {
        assert!(v >= 0, "idx {idx}: giá trị {v} âm");
    }
    let distinct: std::collections::HashSet<i32> = values.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        13,
        "13 giá trị phải đôi một khác nhau: {values:?}"
    );
}

/// Hàm thuần; lần gọi thứ hai cho kết quả giống hệt lần một với i ∈ -1..=13.
#[test]
fn k2_status_pure() {
    let first_count = c_status_count();
    let first: Vec<i32> = (-1..=13).map(c_status_value).collect();
    let second_count = c_status_count();
    let second: Vec<i32> = (-1..=13).map(c_status_value).collect();
    assert_eq!(second_count, first_count, "c_status_count() không thuần");
    assert_eq!(
        second, first,
        "c_status_value(i) không thuần với i ∈ -1..=13"
    );
}

// ======================= CA BỔ SUNG x1–x5 (suy ra từ hợp đồng) =======================

/// x1: "NaN vẫn là NaN (quiet)" cho mọi NaN đầu vào, gồm sNaN và NaN âm toàn bit 1.
/// Tách hai lỗi: không phải NaN, và NaN nhưng không quiet.
#[test]
fn x1_nan_inputs_stay_nan_and_quiet() {
    let mut bad = Vec::new();

    for x in [
        f32::NAN,
        f32::from_bits(0x7F80_0001),
        f32::from_bits(0xFFFF_FFFF),
    ] {
        let h = c_f32_to_f16(x);
        let fb = x.to_bits();
        if !is_nan_f16(h) {
            bad.push(format!("f16: f32 0x{fb:08X} -> 0x{h:04X} không phải NaN"));
        }
        if (h & 0x0200) == 0 {
            bad.push(format!("f16: f32 0x{fb:08X} -> 0x{h:04X} không quiet"));
        }
    }

    for bits in [0x7FC0_0001u32, 0x7F80_0001, 0xFFFF_FFFF, 0x7FC0_0000] {
        let b = c_f32_to_bf16(f32::from_bits(bits));
        if !is_nan_bf16(b) {
            bad.push(format!(
                "bf16: f32 0x{bits:08X} -> 0x{b:04X} không phải NaN"
            ));
        }
        if (b & 0x0040) == 0 {
            bad.push(format!("bf16: f32 0x{bits:08X} -> 0x{b:04X} không quiet"));
        }
    }

    fail_if_any("x1", &bad);
}

/// x2: hàng RNE bổ sung. f32 -> f16 trên nửa; f32 -> bf16 dưới nửa và trên nửa.
#[test]
fn x2_rne_extra_rows() {
    let f16_cases: &[(u32, u16, &str)] = &[(
        0x3F80_1001,
        0x3C01,
        "1+2^-11+2^-23 (trên nửa, làm tròn lên)",
    )];
    let bf16_cases: &[(u32, u16, &str)] = &[
        (0x3F80_7FFF, 0x3F80, "dưới nửa, làm tròn xuống"),
        (0x3F80_8001, 0x3F81, "trên nửa, làm tròn lên"),
    ];
    let mut bad = Vec::new();
    for &(bits, want, label) in f16_cases {
        let got = c_f32_to_f16(f32::from_bits(bits));
        if got != want {
            bad.push(format!(
                "f16 {label} [0x{bits:08X}]: got 0x{got:04X}, want 0x{want:04X}"
            ));
        }
    }
    for &(bits, want, label) in bf16_cases {
        let got = c_f32_to_bf16(f32::from_bits(bits));
        if got != want {
            bad.push(format!(
                "bf16 {label} [0x{bits:08X}]: got 0x{got:04X}, want 0x{want:04X}"
            ));
        }
    }
    fail_if_any("x2", &bad);
}

/// x3: bf16 -> f32 giữ +inf và -0.0 (inf và subnormal được giữ).
#[test]
fn x3_bf16_inf_and_negative_zero() {
    let cases: &[(u16, u32)] = &[(0x7F80, 0x7F80_0000), (0x8000, 0x8000_0000)];
    let mut bad = Vec::new();
    for &(b, want) in cases {
        let got = c_bf16_to_f32(b).to_bits();
        if got != want {
            bad.push(format!(
                "bf16 0x{b:04X}: got f32 bits 0x{got:08X}, want 0x{want:08X}"
            ));
        }
    }
    fail_if_any("x3", &bad);
}

/// x4: kiểu trường của MllTensor và hằng MLL_MAX_DIMS = 8, MLL_WS_ALIGN = 64.
#[test]
fn x4_descriptor_field_types_and_limits() {
    let t = MllTensor {
        data: std::ptr::null_mut(),
        dtype: 0,
        ndim: 0,
        shape: [0; 8],
        stride: [0; 8],
    };
    assert_eq!(t.shape.len(), ffi::MLL_MAX_DIMS);
    assert_eq!(t.stride.len(), ffi::MLL_MAX_DIMS);
    assert_eq!(ffi::MLL_MAX_DIMS, 8);
    assert_eq!(ffi::MLL_WS_ALIGN, 64);
}

/// x5: DType::ALL đúng 8 phần tử, mã phủ đủ 1..=8 và không trùng (8 kiểu chốt).
#[test]
fn x5_dtype_all_covers_codes_1_to_8() {
    let mut bad = Vec::new();
    let mut seen = [false; 9];
    let mut count = 0usize;
    for d in DType::ALL {
        count += 1;
        let code = d.code();
        if !(1..=8).contains(&code) {
            bad.push(format!("DType mã {code} ngoài 1..=8"));
            continue;
        }
        if seen[code as usize] {
            bad.push(format!("DType mã {code} bị trùng"));
        }
        seen[code as usize] = true;
    }
    if count != 8 {
        bad.push(format!("DType::ALL có {count} phần tử, phải là 8"));
    }
    if !seen[1..].iter().all(|&s| s) {
        bad.push("DType::ALL không phủ đủ mã 1..=8".to_string());
    }
    fail_if_any("x5", &bad);
}

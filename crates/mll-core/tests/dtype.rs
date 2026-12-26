//! Kiểm hợp đồng dtype (mã ABI, số byte, tên).
//!
//! Chỉ dùng API công khai của `mll_core::dtype::DType`: `ALL`, `code()`,
//! `from_code()`, `size_bytes()`, `name()`. Kỳ vọng là hằng số lấy từ bảng dưới
//! và thứ tự của nó, không suy từ cài đặt. Không dùng sai số: mọi so sánh
//! là enum, số nguyên, `usize` hoặc `&str`.

use std::collections::HashSet;

use mll_core::dtype::DType;

/// Bảng dtype: (kiểu, mã ABI, số byte, tên viết thường).
const CONTRACT_TABLE: [(DType, i32, usize, &str); 8] = [
    (DType::F64, 1, 8, "f64"),
    (DType::F32, 2, 4, "f32"),
    (DType::BF16, 3, 2, "bf16"),
    (DType::F16, 4, 2, "f16"),
    (DType::I64, 5, 8, "i64"),
    (DType::I32, 6, 4, "i32"),
    (DType::I8, 7, 1, "i8"),
    (DType::Bool, 8, 1, "bool"),
];

// Ca a: ALL có 8 phần tử khác nhau theo đúng thứ tự; code() của phần tử thứ i (từ 0) là i + 1.
#[test]
fn a_all_has_eight_distinct_elements_in_contract_order() {
    let expected = [
        DType::F64,
        DType::F32,
        DType::BF16,
        DType::F16,
        DType::I64,
        DType::I32,
        DType::I8,
        DType::Bool,
    ];
    assert_eq!(
        DType::ALL,
        expected,
        "ALL phải theo thứ tự [F64, F32, BF16, F16, I64, I32, I8, Bool]"
    );

    for (i, a) in DType::ALL.iter().enumerate() {
        for (j, b) in DType::ALL.iter().enumerate().skip(i + 1) {
            assert_ne!(a, b, "ALL[{i}] và ALL[{j}] trùng nhau");
        }
    }

    for (i, d) in DType::ALL.iter().enumerate() {
        let want = i as i32 + 1;
        assert_eq!(d.code(), want, "code() của ALL[{i}] ({d:?}) phải là {want}");
    }
}

// Ca b: mã ABI theo bảng (F64=1, F32=2, BF16=3, F16=4, I64=5, I32=6, I8=7, Bool=8).
#[test]
fn b_codes_match_contract_table() {
    for &(d, code, _, name) in &CONTRACT_TABLE {
        assert_eq!(d.code(), code, "code() của {name} phải là {code} theo");
    }
}

// Ca c (phần 1): from_code(d.code()) == Some(d) với mọi d trong ALL.
#[test]
fn c_from_code_round_trips_every_dtype() {
    for d in DType::ALL.iter().copied() {
        assert_eq!(
            DType::from_code(d.code()),
            Some(d),
            "from_code(code({d:?})) phải trả lại {d:?}"
        );
    }
}

// Ca c (phần 2): mã 0, 9, -1, i32::MIN, i32::MAX đều không có kiểu tương ứng.
#[test]
fn c_from_code_returns_none_for_invalid_codes() {
    for code in [0, 9, -1, i32::MIN, i32::MAX].iter().copied() {
        assert_eq!(
            DType::from_code(code),
            None,
            "from_code({code}) phải là None"
        );
    }
}

// Ca d: size_bytes theo thứ tự ALL là [8, 4, 2, 2, 8, 4, 1, 1]; kèm kiểm từng kiểu với cột Byte.
#[test]
fn d_size_bytes_in_all_order() {
    let sizes: [usize; 8] = DType::ALL.map(|d| d.size_bytes());
    assert_eq!(
        sizes,
        [8, 4, 2, 2, 8, 4, 1, 1],
        "size_bytes theo thứ tự ALL"
    );

    for &(d, _, size, _) in &CONTRACT_TABLE {
        assert_eq!(
            d.size_bytes(),
            size,
            "size_bytes của {d:?} phải là {size} theo"
        );
    }
}

// Ca e: name theo thứ tự ALL là ["f64", "f32", "bf16", "f16", "i64", "i32", "i8", "bool"].
#[test]
fn e_name_in_all_order() {
    let names: [&str; 8] = DType::ALL.map(|d| d.name());
    assert_eq!(
        names,
        ["f64", "f32", "bf16", "f16", "i64", "i32", "i8", "bool"],
        "name theo thứ tự ALL"
    );

    for &(d, _, _, name) in &CONTRACT_TABLE {
        assert_eq!(d.name(), name, "name của {d:?} phải là {name}");
    }
}

// Ca f: HashSet của ALL có đúng 8 phần tử.
#[test]
fn f_all_hashset_has_exactly_eight_elements() {
    let set: HashSet<DType> = DType::ALL.iter().copied().collect();
    assert_eq!(set.len(), 8, "HashSet của ALL phải có đúng 8 phần tử");
    for &d in DType::ALL.iter() {
        assert!(set.contains(&d), "{d:?} thiếu trong HashSet của ALL");
    }
}

// Ca bổ sung (ngoài 6 ca bắt buộc): chiều from_code() với mã viết tay 1..=8.
// Ca b chỉ kiểm chiều code(); ca này kiểm chiều ngược lại.
#[test]
fn extra_from_code_maps_literal_codes_1_to_8() {
    let expected = [
        (1, DType::F64),
        (2, DType::F32),
        (3, DType::BF16),
        (4, DType::F16),
        (5, DType::I64),
        (6, DType::I32),
        (7, DType::I8),
        (8, DType::Bool),
    ];
    for &(code, d) in &expected {
        assert_eq!(
            DType::from_code(code),
            Some(d),
            "from_code({code}) phải là {d:?}"
        );
    }
}

// Ca bổ sung: mọi mã trong -16..=16 ngoài 1..=8 đều không có kiểu tương ứng.
#[test]
fn extra_from_code_is_none_outside_1_to_8() {
    for code in -16..=16_i32 {
        let got = DType::from_code(code);
        if (1..=8).contains(&code) {
            assert!(got.is_some(), "from_code({code}) phải có kiểu tương ứng");
        } else {
            assert_eq!(got, None, "from_code({code}) phải là None");
        }
    }
}

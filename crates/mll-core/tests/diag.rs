//! Kiểm khung chẩn đoán (trục trách nhiệm,
//! trục thời điểm, tiền tố mã lỗi), khối
//! R-0110 và khối U-0301.
//!
//! Chỉ dùng API công khai của `mll_core::diag`. Kỳ vọng là hằng số lấy từ đặc tả, không suy
//! từ cài đặt. Mọi so sánh là chuỗi, enum, số nguyên hoặc `Option`; không sai số, không skip.
//!
//! Biến thể Rust của tiền tố ICE là `Prefix::Ice`; `as_str()` và mã hiển thị là "ICE".

use std::collections::HashSet;

use mll_core::diag::{Code, Diagnostic, Phase, Prefix, REGISTERED, Responsibility, codes, lookup};

/// Khối R-0110 mẫu, chép nguyên văn; không có '\n' cuối.
const R0110_BLOCK: [&str; 8] = [
    "R-0110: memory plan exceeds declared budget",
    "  responsibility: HARDWARE",
    "  phase: compile",
    "  detail: plan needs 3,341,033,472 bytes (3.11 GiB), budget is 3,221,225,472 bytes (3.00 GiB), over by 119,808,000 bytes",
    "  origin: memory planner of core; weights 166,234,112, grads 166,234,112, state 332,468,224, staging 131,072, step 2,675,965,952",
    r#"  at: train "TinyLM" on "Corpus", field memory"#,
    "  policy: on_over_budget = fail (default of TrainMemory)",
    "  action: raise budget to at least 3.12 GiB, or lower batch from 8 to 4 (plan 2,002,984,960 bytes, 1.87 GiB)",
];

/// Khối U-0301 mẫu, chép nguyên văn; không có '\n' cuối.
const U0301_BLOCK: [&str; 6] = [
    "U-0301: value from a shorter-lived region stored without keep",
    "  responsibility: USER",
    "  phase: compile",
    r#"  detail: "step.logits" lives in region step (rank 1), "last_logits" lives in region session (rank 3)"#,
    r#"  at: train "TinyLM" on "Corpus", block after update, assignment to "last_logits""#,
    r#"  action: write "last_logits = keep step.logits" to copy 524,288,000 bytes after every step, or remove the assignment"#,
];

/// Dựng chẩn đoán R-0110 theo khối đặc tả: Diagnostic::new rồi with_field lần lượt.
fn build_r0110() -> Diagnostic {
    Diagnostic::new(
        Code::new(Prefix::R, 110).unwrap(),
        Responsibility::Hardware,
        Phase::Compile,
        "memory plan exceeds declared budget",
    )
    .with_field(
        "detail",
        "plan needs 3,341,033,472 bytes (3.11 GiB), budget is 3,221,225,472 bytes (3.00 GiB), over by 119,808,000 bytes",
    )
    .with_field(
        "origin",
        "memory planner of core; weights 166,234,112, grads 166,234,112, state 332,468,224, staging 131,072, step 2,675,965,952",
    )
    .with_field("at", r#"train "TinyLM" on "Corpus", field memory"#)
    .with_field("policy", "on_over_budget = fail (default of TrainMemory)")
    .with_field(
        "action",
        "raise budget to at least 3.12 GiB, or lower batch from 8 to 4 (plan 2,002,984,960 bytes, 1.87 GiB)",
    )
}

/// Dựng chẩn đoán U-0301 theo khối đặc tả: Diagnostic::new rồi with_field lần lượt.
fn build_u0301() -> Diagnostic {
    Diagnostic::new(
        Code::new(Prefix::U, 301).unwrap(),
        Responsibility::User,
        Phase::Compile,
        "value from a shorter-lived region stored without keep",
    )
    .with_field(
        "detail",
        r#""step.logits" lives in region step (rank 1), "last_logits" lives in region session (rank 3)"#,
    )
    .with_field(
        "at",
        r#"train "TinyLM" on "Corpus", block after update, assignment to "last_logits""#,
    )
    .with_field(
        "action",
        r#"write "last_logits = keep step.logits" to copy 524,288,000 bytes after every step, or remove the assignment"#,
    )
}

// Ca a: Prefix::ALL có 7 phần tử khác nhau; as_str tạo đúng tập {U, D, H, R, N, X, ICE}.
#[test]
fn a_prefix_all_has_seven_distinct_values_with_expected_tags() {
    assert_eq!(Prefix::ALL.len(), 7);
    let distinct: HashSet<Prefix> = Prefix::ALL.iter().copied().collect();
    assert_eq!(distinct.len(), 7, "Prefix::ALL phải có 7 giá trị khác nhau");

    let mut tags: Vec<&str> = Prefix::ALL.iter().copied().map(|p| p.as_str()).collect();
    tags.sort_unstable();
    let mut expected = vec!["U", "D", "H", "R", "N", "X", "ICE"];
    expected.sort_unstable();
    assert_eq!(tags, expected);
}

// Ca b: Responsibility::ALL có 5 phần tử khác nhau; as_str theo thứ tự
// USER, DATA, HARDWARE, COMPILER, UNSUPPORTED.
#[test]
fn b_responsibility_all_has_five_distinct_values_in_order() {
    assert_eq!(Responsibility::ALL.len(), 5);
    let distinct: HashSet<Responsibility> = Responsibility::ALL.iter().copied().collect();
    assert_eq!(
        distinct.len(),
        5,
        "Responsibility::ALL phải có 5 giá trị khác nhau"
    );

    let tags: Vec<&str> = Responsibility::ALL
        .iter()
        .copied()
        .map(|r| r.as_str())
        .collect();
    assert_eq!(
        tags,
        vec!["USER", "DATA", "HARDWARE", "COMPILER", "UNSUPPORTED"]
    );
}

// Ca c: Phase::ALL có 2 phần tử khác nhau; as_str theo thứ tự "compile", "runtime".
#[test]
fn c_phase_all_has_two_values_in_order() {
    assert_eq!(Phase::ALL.len(), 2);
    let distinct: HashSet<Phase> = Phase::ALL.iter().copied().collect();
    assert_eq!(distinct.len(), 2, "Phase::ALL phải có 2 giá trị khác nhau");

    let tags: Vec<&str> = Phase::ALL.iter().copied().map(|p| p.as_str()).collect();
    assert_eq!(tags, vec!["compile", "runtime"]);
}

// Ca d (trong khoảng): Code::new cho chuỗi hiển thị đúng; prefix() và number() trả đúng
// giá trị đã đưa vào.
#[test]
fn d_code_new_renders_expected_text_and_keeps_prefix_and_number() {
    let cases: [(Prefix, u16, &str); 5] = [
        (Prefix::U, 301, "U-0301"),
        (Prefix::Ice, 501, "ICE-0501"),
        (Prefix::R, 110, "R-0110"),
        (Prefix::D, 0, "D-0000"), // Mã mẫu, chỉ có trong test, chưa đăng ký
        (Prefix::X, 9999, "X-9999"), // Mã mẫu, chỉ có trong test, chưa đăng ký
    ];
    for &(prefix, number, text) in &cases {
        let code = Code::new(prefix, number).expect("số trong 0..=9999 phải hợp lệ");
        assert_eq!(code.to_string(), text);
        assert_eq!(code.prefix(), prefix);
        assert_eq!(code.number(), number);
    }
}

// Ca d (ngoài khoảng): số ngoài 0..=9999 trả None, theo doc comment của Code::new.
#[test]
fn d_code_new_returns_none_outside_zero_to_9999() {
    assert_eq!(Code::new(Prefix::N, 10000), None);
    assert_eq!(Code::new(Prefix::U, u16::MAX), None);
}

// Ca e: render khớp từng byte khối R-0110 mẫu, không '\n' cuối.
#[test]
fn e_render_matches_r0110_block_byte_for_byte() {
    assert_eq!(build_r0110().render(), R0110_BLOCK.join("\n"));
}

// Ca f: render khớp từng byte khối U-0301 mẫu, không '\n' cuối.
#[test]
fn f_render_matches_u0301_block_byte_for_byte() {
    assert_eq!(build_u0301().render(), U0301_BLOCK.join("\n"));
}

// Ca g: không có trường nào thì render đúng 3 dòng "CODE: tiêu đề", "  responsibility: X",
// "  phase: y", không '\n' cuối.
#[test]
fn g_render_without_fields_is_three_lines_without_trailing_newline() {
    let d = Diagnostic::new(
        Code::new(Prefix::D, 12).unwrap(),
        Responsibility::Data,
        Phase::Runtime,
        "sample headline",
    );
    assert!(d.fields().is_empty());

    let text = d.render();
    // "D-0012" là mã mẫu, chỉ có trong test, chưa đăng ký.
    assert_eq!(
        text,
        "D-0012: sample headline\n  responsibility: DATA\n  phase: runtime"
    );
    assert_eq!(text.split('\n').count(), 3);
    assert!(!text.ends_with('\n'));
}

// Ca h: fields() trả đúng thứ tự gọi with_field, kiểm cả tên và giá trị.
#[test]
fn h_fields_keep_insertion_order_names_and_values() {
    let d = Diagnostic::new(
        Code::new(Prefix::H, 42).unwrap(),
        Responsibility::Hardware,
        Phase::Runtime,
        "device lost",
    )
    .with_field("origin", "driver of core")
    .with_field("at", "step 7")
    .with_field("action", "restart the device");

    let got: Vec<(&str, &str)> = d
        .fields()
        .iter()
        .map(|(name, value)| (name.as_str(), value.as_str()))
        .collect();
    assert_eq!(
        got,
        vec![
            ("origin", "driver of core"),
            ("at", "step 7"),
            ("action", "restart the device"),
        ]
    );

    let r = build_r0110();
    let names: Vec<&str> = r.fields().iter().map(|(name, _)| name.as_str()).collect();
    assert_eq!(names, vec!["detail", "origin", "at", "policy", "action"]);
}

// Ca i: format!("{}", d) == d.render(), cho cả chẩn đoán có trường lẫn không có trường.
#[test]
fn i_display_equals_render() {
    let with_fields = build_r0110();
    assert_eq!(format!("{}", with_fields), with_fields.render());

    let u = build_u0301();
    assert_eq!(format!("{}", u), u.render());

    let bare = Diagnostic::new(
        Code::new(Prefix::D, 12).unwrap(),
        Responsibility::Data,
        Phase::Runtime,
        "sample headline",
    );
    assert_eq!(format!("{}", bare), bare.render());
}

// Ca j: headline(), code(), responsibility(), phase() trả đúng giá trị đã dựng.
#[test]
fn j_accessors_return_constructed_values() {
    let d = build_u0301();
    assert_eq!(d.code(), Code::new(Prefix::U, 301).unwrap());
    assert_eq!(d.code().prefix(), Prefix::U);
    assert_eq!(d.code().number(), 301);
    assert_eq!(d.responsibility(), Responsibility::User);
    assert_eq!(d.phase(), Phase::Compile);
    assert_eq!(
        d.headline(),
        "value from a shorter-lived region stored without keep"
    );

    let e = Diagnostic::new(
        Code::new(Prefix::Ice, 501).unwrap(),
        Responsibility::Unsupported,
        Phase::Runtime,
        "internal invariant broken",
    );
    assert_eq!(e.code(), Code::new(Prefix::Ice, 501).unwrap());
    assert_eq!(e.code().prefix(), Prefix::Ice);
    assert_eq!(e.code().number(), 501);
    assert_eq!(e.responsibility(), Responsibility::Unsupported);
    assert_eq!(e.phase(), Phase::Runtime);
    assert_eq!(e.headline(), "internal invariant broken");
}

// ---------------------------------------------------------------------------
// Mã đã đăng ký: 16 mã N, R, X, ICE cộng U-0101 qua diag::lookup, REGISTERED và codes::
// ---------------------------------------------------------------------------

/// 16 mã đã đăng ký cần kiểm, dạng (tiền tố, số hiệu).
const SIXTEEN_REGISTERED: [(Prefix, u16); 16] = [
    (Prefix::N, 34),
    (Prefix::N, 35),
    (Prefix::N, 36),
    (Prefix::N, 37),
    (Prefix::N, 38),
    (Prefix::R, 113),
    (Prefix::R, 114),
    (Prefix::R, 115),
    (Prefix::R, 116),
    (Prefix::X, 213),
    (Prefix::X, 214),
    (Prefix::Ice, 510),
    (Prefix::Ice, 511),
    (Prefix::Ice, 512),
    (Prefix::Ice, 513),
    (Prefix::Ice, 514),
];

#[test]
fn sixteen_registered_codes_lookup_some_runtime_with_meaning() {
    for (prefix, number) in SIXTEEN_REGISTERED {
        let code = Code::new(prefix, number).expect("số hiệu trong 0..=9999");
        let entry = lookup(code).unwrap_or_else(|| panic!("{code} phải có trong REGISTERED"));
        assert_eq!(entry.phase, Phase::Runtime, "{code}: phase");
        assert!(!entry.meaning.is_empty(), "{code}: meaning rỗng");
    }
}

#[test]
fn registered_has_all_spec_codes_distinct() {
    // Bảng đủ: 51 mã + U-0201..U-0205 của typeck = 56 hàng,
    // Thay cho 17 hàng cũ chỉ có mã init+U-0101. +4 mã đã cấp
    // (N-0041, N-0042, X-0241, X-0242) = 60 hàng; +2 mã dữ liệu
    // (D-0405 tok, D-0406 checkpoint) = 62 hàng; +U-0206 khai báo cấu hình = 63;
    // +U-0102 cú pháp, +N-0043 chưa hạ được = 65; +D-0407 file chương trình, báo cáo = 66;
    // +N-0044 lane gpu = 67; +ICE-0502 lỗi nội bộ driver = 68.
    assert_eq!(REGISTERED.len(), 68);
    let texts: HashSet<String> = REGISTERED.iter().map(|r| r.code.to_string()).collect();
    assert_eq!(texts.len(), 68, "mã trùng trong REGISTERED");
    for (prefix, number) in SIXTEEN_REGISTERED {
        let code = Code::new(prefix, number).expect("số hiệu trong 0..=9999");
        assert!(
            REGISTERED.iter().any(|r| r.code == code),
            "{code} thiếu trong REGISTERED"
        );
    }
    assert!(
        REGISTERED.iter().any(|r| r.code == codes::U_0101),
        "U-0101 thiếu trong REGISTERED"
    );
    // Các mã mới phải có mặt và phase đúng như đăng ký.
    for (code, phase) in [
        (codes::N_0041, Phase::Runtime),
        (codes::N_0042, Phase::Compile),
        (codes::N_0043, Phase::Compile),
        (codes::U_0102, Phase::Compile),
        (codes::X_0241, Phase::Runtime),
        (codes::X_0242, Phase::Runtime),
        (codes::ICE_0502, Phase::Compile),
    ] {
        let entry = lookup(code).unwrap_or_else(|| panic!("{code} phải có trong REGISTERED"));
        assert_eq!(entry.phase, phase, "{code}: phase");
        assert!(!entry.meaning.is_empty(), "{code}: meaning rỗng");
    }
    // D-0405 (tok) và D-0406 (checkpoint) runtime, dữ liệu.
    for (code, text) in [(codes::D_0405, "D-0405"), (codes::D_0406, "D-0406")] {
        assert_eq!(code.to_string(), text, "hiển thị mã");
        assert_eq!(code.prefix(), Prefix::D, "{code}: prefix");
        let entry = lookup(code).unwrap_or_else(|| panic!("{code} phải có trong REGISTERED"));
        assert_eq!(entry.phase, Phase::Runtime, "{code}: phase");
        assert!(!entry.meaning.is_empty(), "{code}: meaning rỗng");
    }
}

// Ca mới: U-0101 (độ lồng quá sâu) đăng ký ở pha compile, meaning chứa "nesting too deep".
#[test]
fn u0101_nesting_too_deep_is_registered_compile_phase() {
    let code = Code::new(Prefix::U, 101).expect("số hiệu trong 0..=9999");
    let entry = lookup(code).expect("U-0101 phải có trong REGISTERED");
    assert_eq!(entry.phase, Phase::Compile, "U-0101: phase");
    assert!(!entry.meaning.is_empty(), "U-0101: meaning rỗng");
    assert!(
        entry.meaning.contains("nesting too deep"),
        "U-0101: meaning phải chứa \"nesting too deep\""
    );
    assert_eq!(codes::U_0101.to_string(), "U-0101");
    assert!(
        lookup(codes::U_0101).is_some(),
        "lookup(codes::U_0101) phải trả Some"
    );
}

#[test]
fn codes_constants_render_as_display_text() {
    let pairs = [
        (codes::N_0034, "N-0034"),
        (codes::N_0035, "N-0035"),
        (codes::N_0036, "N-0036"),
        (codes::N_0037, "N-0037"),
        (codes::N_0038, "N-0038"),
        (codes::R_0113, "R-0113"),
        (codes::R_0114, "R-0114"),
        (codes::R_0115, "R-0115"),
        (codes::R_0116, "R-0116"),
        (codes::X_0213, "X-0213"),
        (codes::X_0214, "X-0214"),
        (codes::ICE_0502, "ICE-0502"),
        (codes::ICE_0510, "ICE-0510"),
        (codes::ICE_0511, "ICE-0511"),
        (codes::ICE_0512, "ICE-0512"),
        (codes::ICE_0513, "ICE-0513"),
        (codes::ICE_0514, "ICE-0514"),
    ];
    for (code, text) in pairs {
        assert_eq!(code.to_string(), text);
    }
}

#[test]
fn unregistered_codes_lookup_none() {
    // N-0039/D-0404 đã được cấp từ trước; U-0307 và mã mẫu chưa cấp.
    // N-0041..N-0044, X-0241/X-0242 đã cấp, nên mã mẫu chưa cấp là N-0045.
    for (prefix, number) in [(Prefix::U, 307), (Prefix::U, 305), (Prefix::N, 45)] {
        let code = Code::new(prefix, number).expect("số hiệu trong 0..=9999");
        assert!(lookup(code).is_none(), "{code} không được đăng ký");
    }
}

#[test]
fn r0114_meaning_has_enomem_and_no_proc_while_r0116_has_proc() {
    let r114 = lookup(codes::R_0114).expect("R-0114 phải đăng ký");
    assert!(r114.meaning.contains("ENOMEM"), "R-0114 phải nhắc ENOMEM");
    assert!(
        !r114.meaning.contains("/proc"),
        "R-0114 không được nhắc /proc"
    );
    let r116 = lookup(codes::R_0116).expect("R-0116 phải đăng ký");
    assert!(r116.meaning.contains("/proc"), "R-0116 phải nhắc /proc");
}

#[test]
fn sample_codes_d0000_d0012_x9999_are_not_registered() {
    // Mã mẫu chỉ có trong test (xem test d và test g), không có trong REGISTERED.
    for (prefix, number) in [(Prefix::D, 0), (Prefix::D, 12), (Prefix::X, 9999)] {
        let code = Code::new(prefix, number).expect("số hiệu trong 0..=9999");
        assert!(
            lookup(code).is_none(),
            "{code} là mã mẫu, không được đăng ký"
        );
    }
}

#[test]
fn codes_superset_of_diag_registered() {
    // Nguồn ở crate::codes; diag::REGISTERED là cùng một bảng.
    assert!(mll_core::codes::REGISTERED.len() >= REGISTERED.len());
    for entry in REGISTERED {
        assert_eq!(
            mll_core::codes::lookup(entry.code),
            Some(entry),
            "{} phải có ở nguồn codes",
            entry.code
        );
    }
    assert_eq!(
        mll_core::codes::lookup(mll_core::codes::consts::N_0040).map(|r| r.code.to_string()),
        Some("N-0040".to_string())
    );
    assert_eq!(
        mll_core::codes::lookup(mll_core::codes::consts::X_0240).map(|r| r.code.to_string()),
        Some("X-0240".to_string())
    );
}

#[test]
fn prefix_responsibility_matches_d16() {
    assert_eq!(Prefix::U.responsibility(), Responsibility::User);
    assert_eq!(Prefix::D.responsibility(), Responsibility::Data);
    assert_eq!(Prefix::H.responsibility(), Responsibility::Hardware);
    assert_eq!(Prefix::R.responsibility(), Responsibility::Hardware);
    assert_eq!(Prefix::N.responsibility(), Responsibility::Unsupported);
    assert_eq!(Prefix::X.responsibility(), Responsibility::Compiler);
    assert_eq!(Prefix::Ice.responsibility(), Responsibility::Compiler);
}

#[test]
fn ice0502_is_internal_driver_error_and_n0032_keeps_memory_meaning() {
    let ice = lookup(codes::ICE_0502).expect("ICE-0502 phải có trong REGISTERED");
    assert_eq!(ice.phase, Phase::Compile, "ICE-0502: phase");
    assert!(
        ice.meaning.contains("internal driver error"),
        "ICE-0502: meaning = {:?}",
        ice.meaning
    );
    let n32 = lookup(codes::N_0032).expect("N-0032 phải có trong REGISTERED");
    assert!(
        n32.meaning.contains("memory feature"),
        "N-0032: meaning = {:?}",
        n32.meaning
    );
}

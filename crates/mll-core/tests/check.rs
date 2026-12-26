//! Kiểm thử cổng `mll_core::check::check_program`.
//!
//! Hợp đồng: chạy `check_program_regions` và `typeck::check_program`, trả lỗi
//! đứng đầu theo span; mã và span giữ nguyên (so sánh với Diagnostic gốc của
//! lỗi nguồn); chương trình đúng trả Ok. Chỉ dùng API công khai. Không kiểm
//! quy tắc hòa span: không dựng được hai lỗi cùng span một cách đáng tin cậy.

use mll_core::check::check_program;
use mll_core::parser::parse;
use mll_core::regions::check_program_regions;
use mll_core::typeck;

/// Lỗi vùng nhớ (U-0302, dòng 6) đứng trước lỗi kiểu (U-0201, dòng 8).
const REGION_FIRST: &str = "train T on C {\n    can_fail: true\n    a: f32[2, 3]\n    b: f32[2, 3]\n    s = silu(b)\n    a = silu(b)\n    after update {\n        y: bf16[2, 3] = silu(s)\n    }\n}\n";

/// Lỗi kiểu (U-0201, dòng 7) đứng trước lỗi vùng nhớ (U-0302, dòng 9).
const TYPE_FIRST: &str = "train T on C {\n    can_fail: true\n    a: f32[2, 3]\n    b: f32[2, 3]\n    s = silu(b)\n    after update {\n        y: bf16[2, 3] = silu(s)\n    }\n    a = silu(b)\n}\n";

#[test]
fn region_error_before_type_error_is_returned() {
    let program = parse(REGION_FIRST).expect("parse Ok");
    let regions = check_program_regions(&program);
    let types = typeck::check_program(&program);
    assert_eq!(
        regions.len(),
        1,
        "điều kiện: đúng một lỗi vùng nhớ: {regions:?}"
    );
    assert_eq!(types.len(), 1, "điều kiện: đúng một lỗi kiểu: {types:?}");
    assert_eq!(regions[0].code_number(), 302);
    assert_eq!(check_program(&program), Err(regions[0].diagnostic()));
}

#[test]
fn type_error_before_region_error_is_returned() {
    let program = parse(TYPE_FIRST).expect("parse Ok");
    let regions = check_program_regions(&program);
    let types = typeck::check_program(&program);
    assert_eq!(
        regions.len(),
        1,
        "điều kiện: đúng một lỗi vùng nhớ: {regions:?}"
    );
    assert_eq!(types.len(), 1, "điều kiện: đúng một lỗi kiểu: {types:?}");
    assert_eq!(types[0].number(), 201);
    assert_eq!(check_program(&program), Err(types[0].diagnostic()));
}

#[test]
fn region_only_program_returns_region_diagnostic() {
    let src = "train T on C {\n    can_fail: true\n    a: f32[2, 3]\n    a = silu(a)\n}\n";
    let program = parse(src).expect("parse Ok");
    let regions = check_program_regions(&program);
    assert!(
        typeck::check_program(&program).is_empty(),
        "điều kiện: không có lỗi kiểu"
    );
    assert_eq!(regions.len(), 1, "{regions:?}");
    assert_eq!(regions[0].code_number(), 302);
    assert_eq!(check_program(&program), Err(regions[0].diagnostic()));
}

#[test]
fn type_only_program_returns_type_diagnostic() {
    let src = "train T on C {\n    can_fail: true\n    a: f32[2, 3]\n    s = silu(a)\n    after update {\n        y: bf16[2, 3] = silu(s)\n    }\n}\n";
    let program = parse(src).expect("parse Ok");
    let types = typeck::check_program(&program);
    assert!(
        check_program_regions(&program).is_empty(),
        "điều kiện: không có lỗi vùng nhớ"
    );
    assert_eq!(types.len(), 1, "{types:?}");
    assert_eq!(types[0].number(), 201);
    assert_eq!(check_program(&program), Err(types[0].diagnostic()));
}

#[test]
fn correct_program_returns_ok() {
    let src = "infer T {\n    can_fail: true\n    a: f32[2, 3]\n    y = silu(a)\n}\n";
    let program = parse(src).expect("parse Ok");
    assert_eq!(check_program(&program), Ok(()));
}

// ---------------------------------------------------------------------------
// Danh sách tên của save/load_checkpoint, cấu hình
// optimizer và epochs qua cổng. Mỗi ca lỗi có ca đúng đi cặp chỉ khác đúng một chỗ.
// ---------------------------------------------------------------------------

/// Train có hai tham số w1, w2; `call` là lệnh save_checkpoint, đặt sau backward.
fn save_program(call: &str) -> String {
    format!(
        "train T on C {{\n    can_fail: true\n    w1: f32[2, 2]\n    w2: f32[2, 2]\n    y = scale(w1, 2.0)\n    l = sum(y)\n    backward(l)\n    {call}\n}}\n"
    )
}

/// Train có hai tham số w1, w2; `call` là lệnh load_checkpoint, đặt đầu thân.
fn load_program(call: &str) -> String {
    format!(
        "train T on C {{\n    can_fail: true\n    w1: f32[2, 2]\n    w2: f32[2, 2]\n    {call}\n    y = scale(w1, 2.0)\n    l = sum(y)\n    backward(l)\n}}\n"
    )
}

/// Mã của lỗi cổng cho `src`; chương trình phải bị chối.
fn gate_code(src: &str) -> String {
    let program = parse(src).expect("parse Ok");
    check_program(&program)
        .expect_err("phải bị chối")
        .code()
        .to_string()
}

#[test]
fn ckpt_save_list_of_declared_tensors_passes_gate() {
    let src = save_program("save_checkpoint(\"p.ckpt\", w1, w2)");
    let program = parse(&src).expect("parse Ok");
    assert_eq!(check_program(&program), Ok(()));
}

#[test]
fn ckpt_load_list_of_declared_tensors_passes_gate() {
    let src = load_program("load_checkpoint(\"p.ckpt\", w1, w2)");
    let program = parse(&src).expect("parse Ok");
    assert_eq!(check_program(&program), Ok(()));
}

#[test]
fn ckpt_unknown_name_in_list_is_u0205() {
    let save = save_program("save_checkpoint(\"p.ckpt\", w1, zz)");
    assert_eq!(gate_code(&save), "U-0205");
    let load = load_program("load_checkpoint(\"p.ckpt\", zz)");
    assert_eq!(gate_code(&load), "U-0205");
}

#[test]
fn ckpt_duplicate_name_in_list_is_u0205() {
    let save = save_program("save_checkpoint(\"p.ckpt\", w1, w1)");
    assert_eq!(gate_code(&save), "U-0205");
    let load = load_program("load_checkpoint(\"p.ckpt\", w2, w2)");
    assert_eq!(gate_code(&load), "U-0205");
}

#[test]
fn ckpt_non_name_argument_is_rejected() {
    // Đặc tả không đặt mã cho đối số không phải tên: chỉ kiểm là có lỗi.
    let save = parse(&save_program("save_checkpoint(\"p.ckpt\", 3)")).expect("parse Ok");
    assert!(check_program(&save).is_err());
    let load = parse(&load_program("load_checkpoint(\"p.ckpt\", \"w1\")")).expect("parse Ok");
    assert!(check_program(&load).is_err());
}

// ---------------------------------------------------------------------------
// Cổng trả lỗi đầu tiên; chương trình decode đúng đi qua,
// member khác `last`, `pos` và append hai phần tử bị chối đúng mã.
// ---------------------------------------------------------------------------

/// Chương trình decode tối thiểu (D = 4) với `body` trong `repeat 8 times`.
fn decode_src(body: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, 4]\n    w_out: f32[4, 8]\n    sequence s from prompt {{\n        repeat 8 times {{\n{body}        }}\n    }}\n}}\n"
    )
}

#[test]
fn decode_program_with_s_last_passes_gate() {
    let body = "            x = embedding(s.last, wte)\n            logits = x @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n";
    let program = parse(&decode_src(body)).expect("parse Ok");
    assert_eq!(check_program(&program), Ok(()));
}

#[test]
fn unknown_sequence_member_fails_gate_with_u0302() {
    let body = "            x = embedding(s.len, wte)\n            logits = x @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n";
    assert_eq!(gate_code(&decode_src(body)), "U-0302");
}

#[test]
fn two_element_append_fails_gate_with_u0203() {
    let src = "infer M {\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    lg: f32[2, 8]\n    sequence s from prompt {\n        repeat 2 times {\n            next = sample(lg, 1.0, 0, 42)\n            tokens.append(keep next)\n        }\n    }\n}\n";
    assert_eq!(gate_code(src), "U-0203");
}

#[test]
fn optimizer_with_backward_and_epochs_passes_gate() {
    let src = "train T on C {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n    }\n    optimizer: AdamW {\n        lr: 0.5\n        weight_decay: 0.0\n    }\n    epochs: 3\n    w1: f32[2, 2]\n    y = scale(w1, 2.0)\n    l = sum(y)\n    backward(l)\n}\n";
    let program = parse(src).expect("parse Ok");
    assert_eq!(check_program(&program), Ok(()));
}

#[test]
fn adam_optimizer_with_backward_passes_gate() {
    let src = "train T on C {\n    can_fail: true\n    optimizer: Adam {\n        lr: 0.5\n    }\n    w1: f32[2, 2]\n    y = scale(w1, 2.0)\n    l = sum(y)\n    backward(l)\n}\n";
    let program = parse(src).expect("parse Ok");
    assert_eq!(check_program(&program), Ok(()));
}

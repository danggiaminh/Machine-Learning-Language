//! Kiểm thử kiểm vùng.
//!
//! Kỳ vọng theo hạng vùng, bảng quyền theo pha và các mã
//! U-0301/U-0302/U-0303.
//! Có ca end-to-end từ fixture thật: `train_tinylm.mll` phải qua (gán có
//! `keep`), còn bản thiếu `keep`/thiếu `can_fail` phải bị từ chối.
//! Tensor/AST trong test đều nhỏ.

use mll_core::ast::{Expr, ExprKind};
use mll_core::diag::lookup;
use mll_core::lexer::Span;
use mll_core::parser::parse;
use mll_core::regions::{
    AccessKind, AccessPhase, CellKind, Region, RegionEnv, RegionError, RegionErrorKind,
    check_program_regions, check_store, expr_region,
};
use mll_core::typeck;

const Z: Span = Span {
    start: 0,
    end: 0,
    line: 1,
    col: 1,
};

fn ex(kind: ExprKind) -> Expr {
    Expr { kind, span: Z }
}

fn nm(s: &str) -> Expr {
    ex(ExprKind::Name(s.to_string()))
}

fn member(base: Expr, name: &str) -> Expr {
    ex(ExprKind::Member {
        base: Box::new(base),
        member: mll_core::ast::Ident {
            name: name.to_string(),
            span: Z,
        },
    })
}

/// Dataset mẫu của fixture: có field `input` và `target` để thử ô Staging.
const DATASET_CORPUS: &str = include_str!("../../../tests/fixtures/mll/dataset_corpus.mll");

fn prog_errors(src: &str) -> Vec<RegionError> {
    let program = parse(src).expect("parse Ok");
    check_program_regions(&program)
}

/// Lỗi phải là ghi vào ô Weights (U-0302), không phải U-0301.
fn assert_weights_write(err: &RegionError) {
    assert!(
        matches!(
            err.kind,
            RegionErrorKind::ForbiddenAccess {
                cell: CellKind::Weights,
                access: AccessKind::Write,
                ..
            }
        ),
        "phải là ghi Weights: {err:?}"
    );
    assert_eq!(err.code_number(), 302, "{err:?}");
}

#[test]
fn ranks_match_spec_order() {
    assert_eq!(Region::Scratch.rank(), 0);
    assert_eq!(Region::Step.rank(), 1);
    assert_eq!(Region::Request.rank(), 2);
    assert_eq!(Region::Session.rank(), 3);
    assert!(Region::Session > Region::Request);
    assert!(Region::Request > Region::Step);
    assert!(Region::Step > Region::Scratch);
}

#[test]
fn expr_region_defaults_to_step_and_uses_env() {
    let mut env = RegionEnv::new();
    env.insert("best_loss", Region::Session);
    env.insert("prompt", Region::Request);
    assert_eq!(expr_region(&env, &nm("best_loss")), Region::Session);
    assert_eq!(expr_region(&env, &nm("prompt")), Region::Request);
    assert_eq!(expr_region(&env, &member(nm("step"), "loss")), Region::Step);
    assert_eq!(expr_region(&env, &nm("unknown_local")), Region::Step);
}

#[test]
fn store_lower_into_higher_without_keep_is_u0301() {
    let mut env = RegionEnv::new();
    env.insert("last_logits", Region::Session);
    let err = check_store(
        &env,
        AccessPhase::AfterUpdate,
        &nm("last_logits"),
        &member(nm("step"), "logits"),
        Z,
    )
    .expect_err("gán step vào session thiếu keep phải lỗi");
    assert_eq!(err.code_number(), 301);
    assert!(matches!(
        err.kind,
        RegionErrorKind::StoreWithoutKeep {
            source: Region::Step,
            target: Region::Session,
            ..
        }
    ));
    assert_eq!(err.diagnostic().code().to_string(), "U-0301");
    assert!(lookup(err.diagnostic().code()).is_some());
}

#[test]
fn store_lower_into_higher_with_keep_is_ok() {
    let mut env = RegionEnv::new();
    env.insert("best_loss", Region::Session);
    let value = ex(ExprKind::Keep(Box::new(member(nm("step"), "loss"))));
    check_store(&env, AccessPhase::AfterUpdate, &nm("best_loss"), &value, Z)
        .expect("keep chép lên session phải Ok");
}

#[test]
fn store_higher_or_equal_into_lower_is_ok() {
    let mut env = RegionEnv::new();
    env.insert("token", Region::Step);
    env.insert("prompt", Region::Request);
    // request (2) -> step (1): hợp lệ khi s <= r.
    check_store(&env, AccessPhase::Infer, &nm("token"), &nm("prompt"), Z)
        .expect("request vào step phải Ok");
    // step -> step: hợp lệ.
    check_store(
        &env,
        AccessPhase::Infer,
        &nm("token"),
        &member(nm("step"), "loss"),
        Z,
    )
    .expect("step vào step phải Ok");
}

#[test]
fn scratch_access_by_user_code_is_u0302() {
    let src = "train T on C {\n    can_fail: true\n    after update {\n        x = scratch.buf\n    }\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    assert!(
        errors.iter().any(|e| matches!(
            e.kind,
            RegionErrorKind::ForbiddenAccess {
                region: Region::Scratch,
                ..
            }
        )),
        "phải có U-0302 cho scratch: {errors:?}"
    );
    assert!(
        errors.iter().any(|e| e.code_number() == 302),
        "phải có U-0302: {errors:?}"
    );
    for error in &errors {
        assert!(matches!(error.code_number(), 301 | 302),);
        assert!(lookup(error.diagnostic().code()).is_some());
    }
}

#[test]
fn missing_can_fail_is_u0303() {
    let src = "train T on C {\n    memory: TrainMemory { budget: 4 GiB }\n    epochs: 1\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    assert_eq!(errors.len(), 1, "chỉ thiếu can_fail: {errors:?}");
    assert!(matches!(
        errors[0].kind,
        RegionErrorKind::MissingCanFail { .. }
    ));
    assert_eq!(errors[0].diagnostic().code().to_string(), "U-0303");
}

#[test]
fn untyped_can_fail_true_is_accepted() {
    let src = "train T on C {\n    can_fail: true\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    assert!(
        errors.is_empty(),
        "can_fail không kiểu phải hợp lệ: {errors:?}"
    );
}

#[test]
fn typed_can_fail_fields_do_not_satisfy_u0303() {
    for field in ["can_fail: bool = true", "can_fail: f32[] = true"] {
        let src = format!("train T on C {{\n    {field}\n}}\n");
        let program = parse(&src).expect("parse Ok");
        let errors = check_program_regions(&program);
        assert_eq!(
            errors.len(),
            1,
            "{field} phải chỉ thiếu can_fail: {errors:?}"
        );
        assert!(
            matches!(errors[0].kind, RegionErrorKind::MissingCanFail { .. }),
            "{field} phải ra MissingCanFail: {errors:?}"
        );
        assert_eq!(errors[0].code_number(), 303, "{field} phải là U-0303");
        assert_eq!(errors[0].diagnostic().code().to_string(), "U-0303");
    }
}

#[test]
fn fixture_train_tinylm_passes_region_check() {
    let src = include_str!("../../../tests/fixtures/mll/train_tinylm.mll");
    let program = parse(src).expect("fixture phải parse Ok");
    let errors = check_program_regions(&program);
    assert!(errors.is_empty(), "fixture hợp lệ phải qua: {errors:?}");
}

#[test]
fn fixture_without_keep_is_rejected() {
    let src = "train TinyLM on Corpus {\n    can_fail: true\n    best_loss: f32[] = 1000.0\n    after update {\n        best_loss = step.loss\n    }\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    assert!(
        errors.iter().any(|e| e.code_number() == 301),
        "thiếu keep phải có U-0301: {errors:?}"
    );
}

#[test]
fn fixture_without_can_fail_is_rejected() {
    let src = "train TinyLM on Corpus {\n    memory: TrainMemory { budget: 4 GiB }\n    best_loss: f32[] = 1000.0\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    assert!(
        errors.iter().any(|e| e.code_number() == 303),
        "thiếu can_fail phải có U-0303: {errors:?}"
    );
}
#[test]
fn fixture_infer_tinylm_passes_region_check() {
    let src = include_str!("../../../tests/fixtures/mll/infer_tinylm.mll");
    let program = parse(src).expect("fixture infer phải parse Ok");
    let errors = check_program_regions(&program);
    assert!(
        errors.is_empty(),
        "fixture infer hợp lệ phải qua: {errors:?}"
    );
}

#[test]
fn append_without_keep_is_u0301() {
    // Append là phép lưu vào ô request; thiếu keep từ step phải bị bắt.
    let src = "infer T {\n    output tokens: i64[gen <= 1536]\n    can_fail: true\n    sequence s from tokens {\n        next = TinyLM.next_token(s)\n        tokens.append(next)\n    }\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    assert!(
        errors.iter().any(|e| e.code_number() == 301),
        "append thiếu keep phải có U-0301: {errors:?}"
    );
}

#[test]
fn field_init_from_step_into_session_without_keep_is_u0301() {
    let src = "train T on C {\n    can_fail: true\n    best_loss: f32[] = step.loss\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    assert!(
        errors.iter().any(|e| e.code_number() == 301),
        "khởi tạo Field thiếu keep phải có U-0301: {errors:?}"
    );
}
#[test]
fn weights_write_in_infer_is_u0302_and_read_is_ok() {
    // Weights là ô nên infer chỉ đọc, không ghi; biến session người dùng cũng không có.
    let src = "infer T {\n    can_fail: true\n    weights: f32[2, 2]\n    r = silu(weights)\n    weights = copy(r)\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    assert!(
        errors.iter().any(|e| matches!(
            e.kind,
            RegionErrorKind::ForbiddenAccess {
                cell: CellKind::Weights,
                access: mll_core::regions::AccessKind::Write,
                ..
            }
        )),
        "ghi weights ở infer phải U-0302: {errors:?}"
    );
}

#[test]
fn user_session_variable_in_infer_is_u0302_on_read() {
    let mut env = RegionEnv::new();
    env.insert_cell("mine", CellKind::UserSession);
    let err = check_store(
        &env,
        AccessPhase::Infer,
        &nm("mine"),
        &member(nm("step"), "x"),
        Z,
    );
    assert!(err.is_err());
}

#[test]
fn dynamic_dim_and_output_without_bound_are_u0304() {
    let src = "infer T {\n    input prompt: i64[seq]\n    output tokens: i64[gen]\n    can_fail: true\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    assert!(
        errors.iter().filter(|e| e.code_number() == 304).count() >= 2,
        "phải có U-0304 cho seq/gen: {errors:?}"
    );
    for e in errors.iter().filter(|e| e.code_number() == 304) {
        assert_eq!(e.diagnostic().code().to_string(), "U-0304");
        assert!(lookup(e.diagnostic().code()).is_some());
    }
}

#[test]
fn literal_into_session_needs_no_keep() {
    let mut env = RegionEnv::new();
    env.insert_cell("best_loss", CellKind::UserSession);
    check_store(
        &env,
        AccessPhase::AfterUpdate,
        &nm("best_loss"),
        &ex(ExprKind::Float(0.0)),
        Z,
    )
    .expect("hằng vào session không cần keep");
}

#[test]
fn nested_can_fail_does_not_count() {
    let src = "train T on C {\n    after update {\n        can_fail: true\n    }\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    assert!(
        errors.iter().any(|e| e.code_number() == 303),
        "can_fail lồng không tính: {errors:?}"
    );
}

#[test]
fn assign_pair_checks_every_target_against_value_region() {
    // Arm AssignPair đi đúng cấu trúc arm Assign cho từng đích: cả hai ô
    // session nhận giá trị hạng step thiếu keep đều báo U-0301.
    // Hai đích có initializer là UserSession (không phải Weights): mỗi đích báo U-0301.
    let src = "train T on C {\n    can_fail: true\n    v: f32[2, 2] = 0.0\n    idx: i64[2, 2] = 0\n    (v, idx) = step.loss\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    let stores: Vec<_> = errors
        .iter()
        .filter_map(|e| match &e.kind {
            RegionErrorKind::StoreWithoutKeep {
                source,
                target,
                target_label,
                ..
            } => Some((*source, *target, target_label.clone())),
            _ => None,
        })
        .collect();
    assert_eq!(stores.len(), 2, "phải báo từng đích: {errors:?}");
    assert!(
        stores
            .iter()
            .all(|(s, t, _)| *s == Region::Step && *t == Region::Session)
    );
    assert!(stores.iter().any(|(_, _, label)| label == "\"v\""));
    assert!(stores.iter().any(|(_, _, label)| label == "\"idx\""));
}

#[test]
fn assign_pair_checks_value_access_once_not_per_target() {
    // Giá trị của AssignPair chỉ được kiểm truy cập
    // một lần cho cả lệnh — trước đây mỗi đích lặp lại lỗi đọc value.
    let src = "train T on C {\n    can_fail: true\n    v: f32[2, 2]\n    idx: i64[2, 2]\n    after update {\n        (v, idx) = scratch.buf\n    }\n}\n";
    let program = parse(src).expect("parse Ok");
    let errors = check_program_regions(&program);
    let forbidden: Vec<_> = errors
        .iter()
        .filter(|e| {
            matches!(
                e.kind,
                RegionErrorKind::ForbiddenAccess {
                    region: Region::Scratch,
                    ..
                }
            )
        })
        .collect();
    assert_eq!(
        forbidden.len(),
        1,
        "lỗi đọc value phải báo đúng một lần: {errors:?}"
    );
}

// ---------------------------------------------------------------------------
// Xếp ô typed field (Weights / Staging / UserSession) và luật
// ghi Weights, load_checkpoint, backward/save_checkpoint trong infer.
// ---------------------------------------------------------------------------

#[test]
fn weights_read_in_infer_and_train_body_is_ok() {
    let infer =
        "infer T {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c = a + b\n}\n";
    let errors = prog_errors(infer);
    assert!(
        errors.is_empty(),
        "đọc Weights trong infer phải qua: {errors:?}"
    );
    let train = "train T on C {\n    can_fail: true\n    w: f32[2, 2]\n    y = silu(w)\n}\n";
    let errors = prog_errors(train);
    assert!(
        errors.is_empty(),
        "đọc Weights trong thân train phải qua: {errors:?}"
    );
}

#[test]
fn weights_write_in_train_body_is_u0302_not_u0301() {
    let src = "train T on C {\n    can_fail: true\n    v: f32[2, 2]\n    v = silu(v)\n}\n";
    let errors = prog_errors(src);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_weights_write(&errors[0]);
}

#[test]
fn weights_write_in_after_update_is_u0302_even_with_keep() {
    let src = "train T on C {\n    can_fail: true\n    v: f32[2, 2]\n    after update {\n        v = keep step.loss\n    }\n}\n";
    let errors = prog_errors(src);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_weights_write(&errors[0]);
}

#[test]
fn axpy_in_place_on_field_is_u0302() {
    // Hệ quả: a = axpy(a, b, 0.5) trên field là ghi, không phải cộng tại chỗ.
    let src = "infer T {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    a = axpy(a, b, 0.5)\n}\n";
    let errors = prog_errors(src);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_weights_write(&errors[0]);
}

#[test]
fn copy_then_axpy_on_copy_is_clean() {
    let src = "infer T {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    t = copy(a)\n    t = axpy(t, b, 0.5)\n}\n";
    let errors = prog_errors(src);
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn train_overwrite_param_is_u0302() {
    let src = "train T on C {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    a = a + b\n}\n";
    let errors = prog_errors(src);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_weights_write(&errors[0]);
}

#[test]
fn initialized_field_is_usersession_and_unreadable_in_infer() {
    let src = "infer T {\n    can_fail: true\n    c: f32[2, 2] = 0.0\n    d = c\n}\n";
    let errors = prog_errors(src);
    assert!(
        errors.iter().any(|e| matches!(
            e.kind,
            RegionErrorKind::ForbiddenAccess {
                cell: CellKind::UserSession,
                access: AccessKind::Read,
                ..
            }
        )),
        "đọc field có initializer trong infer phải U-0302: {errors:?}"
    );
}

#[test]
fn staging_fields_read_ok_and_write_forbidden() {
    // input/target trùng field của Corpus mà train tham chiếu: Staging.
    let train = "train T on Corpus {\n    can_fail: true\n    input: i64[4]\n    target: i64[4]\n    y = input\n    z = target\n    input = step.loss\n}\n";
    let src = format!("{DATASET_CORPUS}\n{train}");
    let errors = prog_errors(&src);
    assert_eq!(errors.len(), 1, "chỉ ghi input bị cấm: {errors:?}");
    assert!(
        matches!(
            errors[0].kind,
            RegionErrorKind::ForbiddenAccess {
                cell: CellKind::Staging,
                access: AccessKind::Write,
                ..
            }
        ),
        "{errors:?}"
    );
    assert_eq!(errors[0].code_number(), 302);
}

#[test]
fn staging_needs_the_dataset_the_train_references() {
    // Corpus có field input nhưng train tham chiếu Other: input là Weights.
    let train =
        "train T on Other {\n    can_fail: true\n    input: i64[4]\n    input = step.loss\n}\n";
    let src = format!("{DATASET_CORPUS}\n{train}");
    let errors = prog_errors(&src);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_weights_write(&errors[0]);
}

#[test]
fn load_checkpoint_is_initialization_not_a_write() {
    let infer =
        "infer T {\n    can_fail: true\n    w: f32[2, 2]\n    load_checkpoint(\"w.ckpt\")\n}\n";
    let errors = prog_errors(infer);
    assert!(errors.is_empty(), "{errors:?}");
    let train = "train T on C {\n    can_fail: true\n    w: f32[2, 2]\n    load_checkpoint(\"w.ckpt\")\n}\n";
    let errors = prog_errors(train);
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn backward_in_infer_is_trainonlycall_u0302() {
    let src =
        "infer T {\n    can_fail: true\n    a: f32[2, 2]\n    l = sum(a)\n    backward(l)\n}\n";
    let errors = prog_errors(src);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(
        matches!(errors[0].kind, RegionErrorKind::TrainOnlyCall { .. }),
        "{errors:?}"
    );
    assert_eq!(errors[0].code_number(), 302);
    assert!(
        errors[0].headline().contains("backward"),
        "{}",
        errors[0].headline()
    );
}

#[test]
fn save_checkpoint_in_infer_is_trainonlycall_u0302() {
    let src = "infer T {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2.0)\n    save_checkpoint(\"x.ckpt\")\n}\n";
    let errors = prog_errors(src);
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert!(
        matches!(errors[0].kind, RegionErrorKind::TrainOnlyCall { .. }),
        "{errors:?}"
    );
    assert_eq!(errors[0].code_number(), 302);
    assert!(
        errors[0].headline().contains("save_checkpoint"),
        "{}",
        errors[0].headline()
    );
}

#[test]
fn backward_and_save_checkpoint_in_train_body_are_ok() {
    let src = "train T on C {\n    can_fail: true\n    a: f32[2, 2]\n    l = sum(a)\n    backward(l)\n    save_checkpoint(\"x.ckpt\")\n}\n";
    let errors = prog_errors(src);
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn untyped_field_does_not_enter_the_env() {
    // Field không kiểu (epochs) không vào env: không thành Weights hay UserSession.
    let src = "train T on C {\n    can_fail: true\n    epochs: 1\n    after update {\n        epochs = step.loss\n    }\n}\n";
    let errors = prog_errors(src);
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn assign_pair_into_weights_is_u0302_per_target() {
    let src = "train T on C {\n    can_fail: true\n    v: f32[2, 2]\n    idx: i64[2, 2]\n    (v, idx) = step.loss\n}\n";
    let errors = prog_errors(src);
    assert_eq!(errors.len(), 2, "mỗi đích một lỗi: {errors:?}");
    for err in &errors {
        assert_weights_write(err);
    }
}

// Danh sách tên và cấu hình optimizer/epochs không tạo
// lỗi vùng nhớ. Load là khởi tạo, không phải ghi; save chạy sau bước cuối.

// ---------------------------------------------------------------------------
// Member khác `last` của sequence là U-0302; `s.last` đọc sạch.
// ---------------------------------------------------------------------------

/// Mã của mọi lỗi từ cả hai bộ kiểm công khai (vùng nhớ và kiểu). U-0302 có thể do bộ
/// nào báo thì ca vẫn kiểm được.
fn all_codes(src: &str) -> Vec<String> {
    let program = parse(src).expect("parse Ok");
    let mut codes: Vec<String> = check_program_regions(&program)
        .iter()
        .map(|e| e.diagnostic().code().to_string())
        .collect();
    codes.extend(
        typeck::check_program(&program)
            .iter()
            .map(|e| e.diagnostic().code().to_string()),
    );
    codes
}

/// Chương trình decode tối thiểu (D = 4) với `body` trong `repeat 8 times`.
fn decode_src(body: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, 4]\n    w_out: f32[4, 8]\n    sequence s from prompt {{\n        repeat 8 times {{\n{body}        }}\n    }}\n}}\n"
    )
}

#[test]
fn unknown_member_on_sequence_is_u0302() {
    let len = "            x = embedding(s.len, wte)\n            logits = x @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n";
    let codes = all_codes(&decode_src(len));
    assert!(codes.iter().any(|c| c == "U-0302"), "{codes:?}");
    // Đối chứng: đổi đúng `s.len` thành `s.last` thì không có lỗi nào.
    let last = len.replace("s.len", "s.last");
    let clean = all_codes(&decode_src(&last));
    assert!(clean.is_empty(), "{clean:?}");
    // `s.pos` cũng đọc được.
    let clean = all_codes(&decode_src(&len.replace("s.len", "s.pos")));
    assert!(clean.is_empty(), "{clean:?}");
}

#[test]
fn s_last_read_in_sequence_has_no_region_error() {
    let body = "            x = embedding(s.last, wte)\n            logits = x @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n";
    let errors = prog_errors(&decode_src(body));
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn ckpt_name_lists_in_train_have_no_region_error() {
    let src = "train T on C {\n    can_fail: true\n    w1: f32[2, 2]\n    w2: f32[2, 2]\n    load_checkpoint(\"p.ckpt\", w1, w2)\n    y = scale(w1, 2.0)\n    l = sum(y)\n    backward(l)\n    save_checkpoint(\"p.ckpt\", w1, w2)\n}\n";
    let errors = prog_errors(src);
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn ckpt_load_list_in_infer_has_no_region_error() {
    let src = "infer T {\n    can_fail: true\n    w1: f32[2, 2]\n    w2: f32[2, 2]\n    load_checkpoint(\"p.ckpt\", w1, w2)\n    y = scale(w1, 2.0)\n}\n";
    let errors = prog_errors(src);
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn optimizer_and_epochs_have_no_region_error() {
    let src = "train T on C {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n    }\n    optimizer: AdamW {\n        lr: 0.5\n        weight_decay: 0.0\n    }\n    epochs: 3\n    w1: f32[2, 2]\n    y = scale(w1, 2.0)\n    l = sum(y)\n    backward(l)\n}\n";
    let errors = prog_errors(src);
    assert!(errors.is_empty(), "{errors:?}");
}

/// Hằng âm trong khai báo và gán state không bị báo U-0301.
#[test]
fn negative_literal_state_is_not_u0301() {
    let sources = [
        "train T on C {\n    can_fail: true\n    best: f32[] = -1.0\n}\n",
        "train T on C {\n    can_fail: true\n    best: f32[] = 1.0\n    best = -2.0\n}\n",
        "train T on C {\n    can_fail: true\n    best: f32[] = 1.0\n    after update {\n        best = -2.0\n    }\n}\n",
    ];
    for src in sources {
        let errors = prog_errors(src);
        assert!(errors.is_empty(), "không được có lỗi: {errors:?}\n{src}");
    }
}

/// `save_checkpoint` trong `after` của infer là U-0302 (train only).
#[test]
fn save_checkpoint_in_infer_after_block_is_u0302() {
    let src = "infer T {\n    can_fail: true\n    w: f32[2, 2]\n    after whatever {\n        save_checkpoint(\"x.ckpt\", w)\n    }\n}\n";
    let errors = prog_errors(src);
    assert!(
        errors.iter().any(|e| e.code_number() == 302),
        "phải có U-0302: {errors:?}"
    );
}

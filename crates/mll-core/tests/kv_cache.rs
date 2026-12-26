//! `KvCache` trong thân `sequence` qua cổng `check::check_program`.
//!
//! Cache khai bằng `tên: KvCache { heads, head_dim, max_tokens }`, ghi bằng
//! `kv.append(keep k, keep v)`, đọc bằng `attend(q, kv, SCALE)`. Mọi ca so mã
//! lỗi; ca nào có vị trí đáng kể thì so cả `dòng:cột`.

use mll_core::check::check_program;
use mll_core::diag::Diagnostic;
use mll_core::parser::parse;
use mll_core::schema::{KvCacheCfg, kv_cache};

const CACHE: &str = "        kv: KvCache { heads: 2, head_dim: 4, max_tokens: 32 }\n";
const STEP: &str = "            x = embedding(s.last, wte)\n            kv.append(keep x, keep x)\n            y = attend(x, kv, 0.5)\n            logits = y @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n";

/// Khối infer D = 8 với `head` đứng trước `repeat` trong thân sequence và `body`
/// trong `repeat`.
fn source(head: &str, body: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 16]\n    output tokens: i64[gen <= 8]\n    wte: f32[8, 8]\n    w_out: f32[8, 8]\n    sequence s from prompt {{\n{head}        repeat 8 times {{\n{body}        }}\n    }}\n}}\n"
    )
}

fn gate(src: &str) -> Result<(), Diagnostic> {
    check_program(&parse(src).expect("parse Ok"))
}

fn error(src: &str) -> (String, String) {
    let d = gate(src).expect_err("phải có lỗi");
    (d.code().to_string(), d.headline().to_string())
}

#[test]
fn approved_syntax_passes() {
    assert_eq!(gate(&source(CACHE, STEP)), Ok(()));
}

#[test]
fn two_caches_with_equal_settings_pass() {
    let head = "        kv0: KvCache { heads: 2, head_dim: 4, max_tokens: 32 }\n        kv1: KvCache { heads: 2, head_dim: 4, max_tokens: 32 }\n";
    let body = "            x = embedding(s.last, wte)\n            kv0.append(keep x, keep x)\n            y = attend(x, kv0, 0.5)\n            kv1.append(keep y, keep y)\n            z = attend(y, kv1, 0.5)\n            next = argmax(z)\n            tokens.append(keep next)\n";
    assert_eq!(gate(&source(head, body)), Ok(()));
}

#[test]
fn position_is_an_i64_vector_of_one() {
    let body = "            x = embedding(s.last, wte)\n            p = embedding(s.pos, wte)\n            h = x + p\n            next = argmax(h)\n            tokens.append(keep next)\n";
    assert_eq!(gate(&source("", body)), Ok(()));
    let bad = body.replace("h = x + p", "h = x + s.pos");
    assert_eq!(error(&source("", &bad)).0, "U-0201");
}

#[test]
fn position_outside_the_sequence_is_rejected() {
    let src = source(CACHE, STEP).replace(
        "    sequence s",
        "    p = embedding(s.pos, wte)\n    sequence s",
    );
    assert!(gate(&src).is_err());
}

#[test]
fn settings_are_checked() {
    for (fields, needle) in [
        (
            "heads: 2, head_dim: 4",
            "missing required field `max_tokens`",
        ),
        (
            "heads: 2, max_tokens: 32",
            "missing required field `head_dim`",
        ),
        (
            "heads: 2, head_dim: 4, max_tokens: 32, pages: 3",
            "unknown field `pages`",
        ),
        (
            "heads: 2, heads: 2, head_dim: 4, max_tokens: 32",
            "more than once",
        ),
        ("heads: 0, head_dim: 4, max_tokens: 32", "field `heads`"),
        (
            "heads: 2, head_dim: 4.5, max_tokens: 32",
            "field `head_dim`",
        ),
        (
            "heads: 2, head_dim: 4, max_tokens: 4294967296",
            "field `max_tokens`",
        ),
    ] {
        let head = format!("        kv: KvCache {{ {fields} }}\n");
        let (code, text) = error(&source(&head, STEP));
        assert_eq!(code, "U-0206", "{fields}: {text}");
        assert!(text.contains(needle), "{fields}: {text}");
    }
}

#[test]
fn settings_are_read_from_the_field() {
    let program = parse(&source(CACHE, STEP)).expect("parse Ok");
    let mll_core::ast::Item::Infer(infer) = &program.items[0] else {
        panic!("khối infer");
    };
    let field = infer.body.iter().find_map(|stmt| match stmt {
        mll_core::ast::Stmt::Sequence { body, .. } => match &body[0] {
            mll_core::ast::Stmt::Field(f) => Some(f),
            _ => None,
        },
        _ => None,
    });
    assert_eq!(
        kv_cache(field.expect("field kv")),
        Ok(Some(KvCacheCfg {
            heads: 2,
            head_dim: 4,
            max_tokens: 32
        }))
    );
}

#[test]
fn cache_belongs_directly_in_a_sequence_body() {
    // Đỉnh khối, trong `repeat`, và trong khối train.
    let top = source("", STEP).replace("    sequence s", &format!("{}    sequence s", &CACHE[4..]));
    let inside = source("", &format!("    {CACHE}{STEP}"));
    let train = format!(
        "train T on C {{\n    can_fail: true\n    w: f32[2, 2]\n{}}}\n",
        &CACHE[4..]
    );
    for src in [top, inside, train] {
        let (code, text) = error(&src);
        assert_eq!(code, "U-0206", "{text}");
        assert!(text.contains("`sequence` body"), "{text}");
    }
}

#[test]
fn cache_declared_after_repeat_is_reported_as_misplaced() {
    let tail = "        }\n    }\n}\n";
    let src = source("", STEP).replace(tail, &format!("        }}\n{CACHE}    }}\n}}\n"));
    let (code, text) = error(&src);
    assert_eq!(code, "U-0206");
    assert!(
        text.contains("must be declared before this `repeat`"),
        "{text}"
    );
}

#[test]
fn caches_of_one_sequence_must_match() {
    let head = format!("{CACHE}        kv1: KvCache {{ heads: 2, head_dim: 4, max_tokens: 16 }}\n");
    let (code, text) = error(&source(&head, STEP));
    assert_eq!(code, "U-0206", "{text}");
    assert!(text.contains("`kv1`") && text.contains("`kv`"), "{text}");
}

#[test]
fn cache_name_must_be_new() {
    for name in ["wte", "tokens", "prompt", "s"] {
        let head = CACHE.replace("kv:", &format!("{name}:"));
        let (code, text) = error(&source(&head, STEP));
        assert_eq!(code, "U-0205", "{name}: {text}");
        assert!(text.contains(name), "{text}");
    }
    let (code, _) = error(&source(&format!("{CACHE}{CACHE}"), STEP));
    assert_eq!(code, "U-0205");
}

#[test]
fn append_needs_keep_on_both_values() {
    for call in [
        "kv.append(x, keep x)",
        "kv.append(keep x, x)",
        "kv.append(x, x)",
    ] {
        let body = STEP.replace("kv.append(keep x, keep x)", call);
        let (code, text) = error(&source(CACHE, &body));
        assert_eq!(code, "U-0301", "{call}: {text}");
    }
}

#[test]
fn append_takes_exactly_two_values() {
    for call in ["kv.append(keep x)", "kv.append(keep x, keep x, keep x)"] {
        let body = STEP.replace("kv.append(keep x, keep x)", call);
        let (code, text) = error(&source(CACHE, &body));
        assert_eq!(code, "U-0205", "{call}: {text}");
        assert!(text.contains("expected 2"), "{text}");
    }
}

#[test]
fn values_must_be_one_token_of_heads_times_head_dim() {
    // heads * head_dim = 6, mà x là f32[1, 8].
    let narrow = CACHE.replace("head_dim: 4", "head_dim: 3");
    let (code, text) = error(&source(&narrow, STEP));
    assert_eq!(code, "U-0203", "{text}");
    assert!(
        text.contains("f32[1, 6]") && text.contains("f32[1, 8]"),
        "{text}"
    );
    // Hai token một lúc.
    let rows = STEP.replace("kv.append(keep x, keep x)", "kv.append(keep wte, keep wte)");
    assert_eq!(error(&source(CACHE, &rows)).0, "U-0203");
    let query = STEP.replace("attend(x, kv, 0.5)", "attend(wte, kv, 0.5)");
    assert_eq!(error(&source(CACHE, &query)).0, "U-0203");
}

#[test]
fn values_must_be_f32() {
    let body = STEP.replace(
        "            kv.append(keep x, keep x)\n",
        "            h = cast(x, bf16)\n            kv.append(keep h, keep h)\n",
    );
    assert_eq!(error(&source(CACHE, &body)).0, "U-0201");
}

#[test]
fn attend_takes_a_cache() {
    let body = STEP.replace("attend(x, kv, 0.5)", "attend(x, wte, 0.5)");
    let (code, text) = error(&source(CACHE, &body));
    assert_eq!(code, "U-0205", "{text}");
    assert!(text.contains("KvCache") && text.contains("wte"), "{text}");
    let missing = STEP.replace("attend(x, kv, 0.5)", "attend(x, kv)");
    assert_eq!(error(&source(CACHE, &missing)).0, "U-0205");
}

#[test]
fn cache_is_not_a_tensor() {
    for stmt in [
        "z = kv @ w_out",
        "z = silu(kv)",
        "kv = silu(x)",
        "z = kv.pages",
    ] {
        let body = format!("{STEP}            {stmt}\n");
        let (code, text) = error(&source(CACHE, &body));
        assert!(
            code == "U-0302" || code == "U-0205",
            "{stmt}: {code} {text}"
        );
    }
}

#[test]
fn the_sequence_itself_still_rejects_append() {
    let body = STEP.replace("kv.append(keep x, keep x)", "s.append(keep x)");
    assert_eq!(error(&source(CACHE, &body)).0, "U-0302");
}

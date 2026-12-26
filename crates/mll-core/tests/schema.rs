//! Kiểm thử bộ phân giải `mll_core::schema::resolve` và lỗi schema qua
//! `mll_core::check::check_program`.
//!
//! Hợp đồng: mỗi lỗi schema mang mã U-0206, có span và tên field (hoặc tên khai báo)
//! trong thông điệp; mặc định ở spec core được áp; khối không có `memory:` có `memory`
//! là None; check_program trả lỗi đứng đầu theo span; U-0206 có trong codes.
//! Chỉ dùng API công khai. Tên không có trong đặc tả (giả định, sửa một chỗ nếu lệch):
//! `SchemaError::diagnostic()`, `SchemaError::span` (pub), `ProgramConfig::blocks`
//! (theo thứ tự khối trong nguồn), trường `TrainMemoryCfg` và `InferMemoryCfg` cùng tên
//! với DSL, `autocast` là String.
//! Không kiểm loss_scale "không hữu hạn": lexer từ chối literal tràn f64 (FloatOverflow),
//! nên không dựng được giá trị đó từ nguồn.

use mll_core::ast::Program;
use mll_core::check::check_program;
use mll_core::codes::lookup;
use mll_core::diag::{Code, Prefix};
use mll_core::lexer::Span;
use mll_core::parser::parse;
use mll_core::regions::check_program_regions;
use mll_core::schema::{
    InferMemoryCfg, MemoryCfg, OptimizerCfg, ProgramConfig, TrainMemoryCfg, resolve,
};
use mll_core::typeck;

/// Lỗi schema đã rút gọn để kiểm: mã, thông điệp đã render, span.
struct Fail {
    code: String,
    text: String,
    span: Span,
}

fn parsed(src: &str) -> Program {
    match parse(src) {
        Ok(p) => p,
        Err(e) => panic!("parse lỗi: {e:?}\nnguồn:\n{src}"),
    }
}

/// Nguồn phải bị `resolve` từ chối; trả lỗi đã rút gọn.
fn fail(src: &str) -> Fail {
    let program = parsed(src);
    match resolve(&program) {
        Ok(_) => panic!("nguồn phải bị từ chối:\n{src}"),
        Err(e) => {
            let d = e.diagnostic();
            Fail {
                code: d.code().to_string(),
                text: d.render(),
                span: e.span,
            }
        }
    }
}

/// Nguồn phải được `resolve` chấp nhận.
fn resolved(src: &str) -> ProgramConfig {
    let program = parsed(src);
    match resolve(&program) {
        Ok(cfg) => cfg,
        Err(e) => panic!("resolve lỗi: {}\nnguồn:\n{src}", e.diagnostic().render()),
    }
}

/// Khối `head`, dòng `inner` mở khối lồng, các field mỗi dòng một, rồi hai dấu `}`.
/// Field thứ i nằm ở dòng 3 + i.
fn block(head: &str, inner: &str, fields: &[&str]) -> String {
    let mut s = format!("{head}\n    {inner}\n");
    for f in fields {
        s.push_str("        ");
        s.push_str(f);
        s.push('\n');
    }
    s.push_str("    }\n}\n");
    s
}

const TRAIN: &str = "train TinyLM on Corpus {";
const INFER: &str = "infer TinyLM {";
const TRAIN_MEM: &str = "memory: TrainMemory {";
const INFER_MEM: &str = "memory: InferMemory {";
const ADAM: &str = "optimizer: Adam {";
const ADAMW: &str = "optimizer: AdamW {";

fn train_mem(cfg: &ProgramConfig) -> &TrainMemoryCfg {
    match cfg.blocks[0].memory.as_ref() {
        Some(MemoryCfg::Train(t)) => t,
        _ => panic!("cần MemoryCfg::Train ở khối đầu"),
    }
}

fn infer_mem(cfg: &ProgramConfig) -> &InferMemoryCfg {
    match cfg.blocks[0].memory.as_ref() {
        Some(MemoryCfg::Infer(i)) => i,
        _ => panic!("cần MemoryCfg::Infer ở khối đầu"),
    }
}

fn opt(cfg: &ProgramConfig) -> &OptimizerCfg {
    match cfg.blocks[0].optimizer.as_ref() {
        Some(o) => o,
        None => panic!("thiếu optimizer ở khối đầu"),
    }
}

fn expect_u0206(f: &Fail, needle: &str) {
    assert_eq!(f.code, "U-0206", "thông điệp: {}", f.text);
    assert!(
        f.text.contains(needle),
        "thông điệp thiếu '{needle}': {}",
        f.text
    );
}

fn expect_check_u0206(program: &Program, needle: &str) {
    match check_program(program) {
        Ok(()) => panic!("phải trả lỗi schema có '{needle}'"),
        Err(d) => {
            let text = d.render();
            assert_eq!(d.code().to_string(), "U-0206", "thông điệp: {text}");
            assert!(text.contains(needle), "thông điệp thiếu '{needle}': {text}");
        }
    }
}

// ---------------------------------------------------------------------------
// (a) Khai báo và loại khối
// ---------------------------------------------------------------------------

#[test]
fn unknown_declaration_name_is_u0206_and_names_it() {
    let f = fail(&block(TRAIN, "memory: Nope {", &["budget: 1 GiB"]));
    expect_u0206(&f, "Nope");
    // Span nằm trong khối lồng `memory: Nope {` (dòng 2 đến dòng 4).
    assert!((2..=4).contains(&f.span.line), "dòng {}", f.span.line);
}

#[test]
fn train_block_with_infer_memory_is_u0206() {
    let fields = ["budget: 1 GiB", "paged_budget: 512 MiB", "max_sequences: 4"];
    let f = fail(&block(TRAIN, INFER_MEM, &fields));
    expect_u0206(&f, "InferMemory");
    assert!((2..=6).contains(&f.span.line), "dòng {}", f.span.line);
}

#[test]
fn infer_block_with_train_memory_is_u0206() {
    let f = fail(&block(INFER, TRAIN_MEM, &["budget: 1 GiB"]));
    expect_u0206(&f, "TrainMemory");
    assert!((2..=4).contains(&f.span.line), "dòng {}", f.span.line);
}

// ---------------------------------------------------------------------------
// (b) Field: lạ, thiếu, trùng, sai loại giá trị
// ---------------------------------------------------------------------------

#[test]
fn unknown_field_is_u0206_and_names_field() {
    let f = fail(&block(TRAIN, TRAIN_MEM, &["budget: 1 GiB", "zzz: 1"]));
    expect_u0206(&f, "zzz");
    assert_eq!(f.span.line, 4);
}

#[test]
fn loss_scale_in_infer_memory_is_unknown_field() {
    let fields = [
        "budget: 768 MiB",
        "paged_budget: 512 MiB",
        "max_sequences: 8",
        "loss_scale: 1.0",
    ];
    let f = fail(&block(INFER, INFER_MEM, &fields));
    expect_u0206(&f, "loss_scale");
    assert_eq!(f.span.line, 6);
}

#[test]
fn missing_required_field_is_u0206_and_names_field() {
    let f = fail(&block(TRAIN, TRAIN_MEM, &["alignment: 256 B"]));
    expect_u0206(&f, "budget");
    // Span nằm trong khối lồng `memory:` (dòng 2 đến dòng 4); vị trí cụ thể không được đặc tả.
    assert!((2..=4).contains(&f.span.line), "dòng {}", f.span.line);
}

#[test]
fn duplicate_field_is_u0206_at_second_occurrence() {
    let f = fail(&block(
        TRAIN,
        TRAIN_MEM,
        &["budget: 1 GiB", "budget: 2 GiB"],
    ));
    expect_u0206(&f, "budget");
    assert_eq!(f.span.line, 4);
}

#[test]
fn bytes_field_with_plain_integer_is_u0206() {
    let f = fail(&block(TRAIN, TRAIN_MEM, &["budget: 5"]));
    expect_u0206(&f, "budget");
    assert_eq!(f.span.line, 3);
}

#[test]
fn u32_field_with_float_is_u0206() {
    let fields = [
        "budget: 768 MiB",
        "paged_budget: 512 MiB",
        "max_sequences: 2.5",
    ];
    let f = fail(&block(INFER, INFER_MEM, &fields));
    expect_u0206(&f, "max_sequences");
    assert_eq!(f.span.line, 5);
}

#[test]
fn f32_field_with_bool_is_u0206() {
    let fields = ["budget: 1 GiB", "loss_scale: true"];
    let f = fail(&block(TRAIN, TRAIN_MEM, &fields));
    expect_u0206(&f, "loss_scale");
    assert_eq!(f.span.line, 4);
}

#[test]
fn bool_field_with_integer_is_u0206() {
    let fields = ["budget: 1 GiB", "debug_poison: 1"];
    let f = fail(&block(TRAIN, TRAIN_MEM, &fields));
    expect_u0206(&f, "debug_poison");
    assert_eq!(f.span.line, 4);
}

#[test]
fn str_field_with_integer_is_u0206() {
    let fields = ["budget: 1 GiB", "autocast: 1"];
    let f = fail(&block(TRAIN, TRAIN_MEM, &fields));
    expect_u0206(&f, "autocast");
    assert_eq!(f.span.line, 4);
}

#[test]
fn enum_field_with_bare_name_is_u0206() {
    let fields = ["budget: 1 GiB", "on_over_budget: fail"];
    let f = fail(&block(TRAIN, TRAIN_MEM, &fields));
    expect_u0206(&f, "on_over_budget");
    assert_eq!(f.span.line, 4);
}

#[test]
fn enum_field_with_unknown_member_is_u0206() {
    let fields = ["budget: 1 GiB", "on_over_budget: OverBudget.bogus"];
    let f = fail(&block(TRAIN, TRAIN_MEM, &fields));
    expect_u0206(&f, "on_over_budget");
    assert_eq!(f.span.line, 4);
}

#[test]
fn enum_field_with_member_of_other_enum_is_u0206() {
    let fields = ["budget: 1 GiB", "on_over_budget: Admission.reserve_max"];
    let f = fail(&block(TRAIN, TRAIN_MEM, &fields));
    expect_u0206(&f, "on_over_budget");
    assert_eq!(f.span.line, 4);
}

// ---------------------------------------------------------------------------
// (c) Khai báo của người dùng
// ---------------------------------------------------------------------------

#[test]
fn user_declaration_clashing_with_prelude_is_u0206() {
    let f = fail("memory TrainMemory {\n    budget: bytes\n}\n");
    expect_u0206(&f, "TrainMemory");
    assert_eq!(f.span.line, 1);
}

#[test]
fn user_declarations_with_same_name_are_u0206_at_second() {
    let f = fail("enum Mode {\n    fast\n}\n\nenum Mode {\n    slow\n}\n");
    expect_u0206(&f, "Mode");
    // Khai báo thứ hai nằm ở dòng 5 đến dòng 7.
    assert!((5..=7).contains(&f.span.line), "dòng {}", f.span.line);
}

#[test]
fn user_memory_is_checked_even_when_unused() {
    let f = fail("memory Mine {\n    budget: bytes\n    alignment: bytes = 100 B\n}\n");
    expect_u0206(&f, "alignment");
    assert_eq!(f.span.line, 3);
}

#[test]
fn user_memory_in_train_block_is_u0206() {
    let src = concat!(
        "memory Mine {\n",
        "    budget: bytes\n",
        "}\n",
        "\n",
        "train TinyLM on Corpus {\n",
        "    memory: Mine {\n",
        "        budget: 1 GiB\n",
        "    }\n",
        "}\n",
    );
    let f = fail(src);
    expect_u0206(&f, "Mine");
    // Khối `memory: Mine {` nằm ở dòng 6 đến dòng 8.
    assert!((6..=8).contains(&f.span.line), "dòng {}", f.span.line);
}

#[test]
fn valid_user_memory_resolves() {
    let _cfg = resolved("memory Mine {\n    budget: bytes\n    alignment: bytes = 256 B\n}\n");
}

// ---------------------------------------------------------------------------
// (d) Giá trị: căn lề, autocast, loss_scale, số của optimizer, kích thước tràn
// ---------------------------------------------------------------------------

#[test]
fn alignment_zero_is_u0206() {
    let fields = ["budget: 1 GiB", "alignment: 0 B"];
    let f = fail(&block(TRAIN, TRAIN_MEM, &fields));
    expect_u0206(&f, "alignment");
    assert_eq!(f.span.line, 4);
}

#[test]
fn alignment_not_power_of_two_is_u0206() {
    let fields = ["budget: 1 GiB", "alignment: 100 B"];
    let f = fail(&block(TRAIN, TRAIN_MEM, &fields));
    expect_u0206(&f, "alignment");
    assert_eq!(f.span.line, 4);
}

#[test]
fn autocast_outside_allowed_set_is_u0206() {
    let fields = ["budget: 1 GiB", "autocast: \"fp8\""];
    let f = fail(&block(TRAIN, TRAIN_MEM, &fields));
    expect_u0206(&f, "autocast");
    assert_eq!(f.span.line, 4);
}

#[test]
fn loss_scale_zero_is_u0206() {
    let fields = ["budget: 1 GiB", "loss_scale: 0.0"];
    let f = fail(&block(TRAIN, TRAIN_MEM, &fields));
    expect_u0206(&f, "loss_scale");
    assert_eq!(f.span.line, 4);
}

#[test]
fn negative_lr_is_u0206() {
    let f = fail(&block(TRAIN, ADAMW, &["lr: -0.1"]));
    expect_u0206(&f, "lr");
    assert_eq!(f.span.line, 3);
}

#[test]
fn negative_eps_is_u0206() {
    let f = fail(&block(TRAIN, ADAMW, &["eps: -1.0"]));
    expect_u0206(&f, "eps");
    assert_eq!(f.span.line, 3);
}

#[test]
fn beta1_of_one_is_u0206() {
    let f = fail(&block(TRAIN, ADAMW, &["beta1: 1.0"]));
    expect_u0206(&f, "beta1");
    assert_eq!(f.span.line, 3);
}

#[test]
fn negative_weight_decay_is_u0206() {
    let f = fail(&block(TRAIN, ADAMW, &["weight_decay: -0.5"]));
    expect_u0206(&f, "weight_decay");
    assert_eq!(f.span.line, 3);
}

#[test]
fn size_literal_exactly_2_pow_64_is_u0206() {
    let f = fail(&block(TRAIN, TRAIN_MEM, &["budget: 17179869184 GiB"]));
    expect_u0206(&f, "budget");
    assert_eq!(f.span.line, 3);
}

// ---------------------------------------------------------------------------
// (e) Biên hợp lệ đi cùng các ca lỗi ở trên
// ---------------------------------------------------------------------------

#[test]
fn alignment_64_b_is_accepted() {
    let fields = ["budget: 1 GiB", "alignment: 64 B"];
    let cfg = resolved(&block(TRAIN, TRAIN_MEM, &fields));
    assert_eq!(train_mem(&cfg).alignment, 64);
}

#[test]
fn beta1_zero_is_accepted() {
    let cfg = resolved(&block(TRAIN, ADAMW, &["beta1: 0.0"]));
    assert_eq!(opt(&cfg).beta1, 0.0);
}

#[test]
fn size_literal_just_below_2_pow_64_is_accepted() {
    let cfg = resolved(&block(TRAIN, TRAIN_MEM, &["budget: 17179869183 GiB"]));
    assert_eq!(train_mem(&cfg).budget, ((1u64 << 34) - 1) << 30);
}

#[test]
fn autocast_off_bf16_f16_are_accepted() {
    for v in ["off", "bf16", "f16"] {
        let value = format!("autocast: \"{v}\"");
        let fields = ["budget: 1 GiB", value.as_str()];
        let cfg = resolved(&block(TRAIN, TRAIN_MEM, &fields));
        assert_eq!(train_mem(&cfg).autocast, v);
    }
}

// ---------------------------------------------------------------------------
// (f) Mặc định được áp; khối không có memory:
// ---------------------------------------------------------------------------

#[test]
fn block_without_memory_has_no_memory_config() {
    let cfg = resolved("train TinyLM on Corpus {\n    epochs: 1\n}\n");
    assert!(cfg.blocks[0].memory.is_none());
}

#[test]
fn train_memory_defaults_are_applied() {
    let cfg = resolved(&block(TRAIN, TRAIN_MEM, &["budget: 1 GiB"]));
    let t = train_mem(&cfg);
    assert_eq!(t.budget, 1 << 30);
    assert_eq!(t.alignment, 256);
    assert_eq!(t.loss_scale, 1.0);
    assert_eq!(t.autocast, "off");
    assert!(!t.debug_poison);
}

#[test]
fn train_memory_explicit_values_override_defaults() {
    let fields = [
        "budget: 1 GiB",
        "alignment: 512 B",
        "loss_scale: 16.0",
        "autocast: \"bf16\"",
        "debug_poison: true",
    ];
    let cfg = resolved(&block(TRAIN, TRAIN_MEM, &fields));
    let t = train_mem(&cfg);
    assert_eq!(t.alignment, 512);
    assert_eq!(t.loss_scale, 16.0);
    assert_eq!(t.autocast, "bf16");
    assert!(t.debug_poison);
}

#[test]
fn infer_memory_defaults_are_applied() {
    let fields = [
        "budget: 768 MiB",
        "paged_budget: 512 MiB",
        "max_sequences: 8",
    ];
    let cfg = resolved(&block(INFER, INFER_MEM, &fields));
    let i = infer_mem(&cfg);
    assert_eq!(i.budget, 768 << 20);
    assert_eq!(i.paged_budget, 512 << 20);
    assert_eq!(i.max_sequences, 8);
    assert_eq!(i.page_tokens, 16);
    assert_eq!(i.alignment, 256);
    assert!(!i.debug_poison);
}

#[test]
fn adamw_defaults_are_applied() {
    let cfg = resolved(&block(TRAIN, ADAMW, &["lr: 0.01"]));
    let o = opt(&cfg);
    assert_eq!(o.lr, 0.01);
    assert_eq!(o.beta1, 0.9);
    assert_eq!(o.beta2, 0.999);
    assert_eq!(o.eps, 1e-8);
    assert_eq!(o.weight_decay, 0.01);
    assert_eq!(o.states, 2);
}

#[test]
fn adam_weight_decay_default_is_zero() {
    let cfg = resolved(&block(TRAIN, ADAM, &["lr: 0.01"]));
    assert_eq!(opt(&cfg).weight_decay, 0.0);
}

// ---------------------------------------------------------------------------
// (g) check_program: lỗi schema đứng đầu theo span, cùng bộ với vùng nhớ và kiểu
// ---------------------------------------------------------------------------

/// Lỗi schema (field `zzz`) đứng trước lỗi vùng nhớ (U-0302, dòng `a = silu(b)`).
const SCHEMA_FIRST: &str = concat!(
    "train T on C {\n",
    "    can_fail: true\n",
    "    memory: TrainMemory {\n",
    "        zzz: 1\n",
    "    }\n",
    "    a: f32[2, 3]\n",
    "    b: f32[2, 3]\n",
    "    s = silu(b)\n",
    "    a = silu(b)\n",
    "    after update {\n",
    "        y: bf16[2, 3] = silu(s)\n",
    "    }\n",
    "}\n",
);

/// Lỗi vùng nhớ (U-0302, dòng 6) đứng trước lỗi schema (field `zzz` ở cuối khối).
const REGION_BEFORE_SCHEMA: &str = concat!(
    "train T on C {\n",
    "    can_fail: true\n",
    "    a: f32[2, 3]\n",
    "    b: f32[2, 3]\n",
    "    s = silu(b)\n",
    "    a = silu(b)\n",
    "    after update {\n",
    "        y: bf16[2, 3] = silu(s)\n",
    "    }\n",
    "    memory: TrainMemory {\n",
    "        zzz: 1\n",
    "    }\n",
    "}\n",
);

/// Hai lỗi schema ở hai khối: khối train (`zzz`) đứng trước khối infer (`yyy`).
const TRAIN_ERR_FIRST: &str = concat!(
    "train TinyLM on Corpus {\n",
    "    can_fail: true\n",
    "    memory: TrainMemory {\n",
    "        budget: 1 GiB\n",
    "        zzz: 1\n",
    "    }\n",
    "}\n",
    "\n",
    "infer TinyLM {\n",
    "    can_fail: true\n",
    "    memory: InferMemory {\n",
    "        budget: 768 MiB\n",
    "        paged_budget: 512 MiB\n",
    "        max_sequences: 8\n",
    "        yyy: 1\n",
    "    }\n",
    "}\n",
);

/// Hai lỗi schema ở hai khối: khối infer (`yyy`) đứng trước khối train (`zzz`).
const INFER_ERR_FIRST: &str = concat!(
    "infer TinyLM {\n",
    "    can_fail: true\n",
    "    memory: InferMemory {\n",
    "        budget: 768 MiB\n",
    "        paged_budget: 512 MiB\n",
    "        max_sequences: 8\n",
    "        yyy: 1\n",
    "    }\n",
    "}\n",
    "\n",
    "train TinyLM on Corpus {\n",
    "    can_fail: true\n",
    "    memory: TrainMemory {\n",
    "        budget: 1 GiB\n",
    "        zzz: 1\n",
    "    }\n",
    "}\n",
);

#[test]
fn schema_error_before_region_error_is_returned() {
    let program = parsed(SCHEMA_FIRST);
    let regions = check_program_regions(&program);
    let types = typeck::check_program(&program);
    assert_eq!(
        regions.len(),
        1,
        "điều kiện: đúng một lỗi vùng nhớ: {regions:?}"
    );
    assert_eq!(types.len(), 1, "điều kiện: đúng một lỗi kiểu: {types:?}");
    expect_check_u0206(&program, "zzz");
}

#[test]
fn region_error_before_schema_error_is_returned() {
    let program = parsed(REGION_BEFORE_SCHEMA);
    let regions = check_program_regions(&program);
    assert_eq!(
        regions.len(),
        1,
        "điều kiện: đúng một lỗi vùng nhớ: {regions:?}"
    );
    assert_eq!(regions[0].code_number(), 302);
    assert_eq!(check_program(&program), Err(regions[0].diagnostic()));
}

#[test]
fn check_program_returns_train_schema_error_when_it_comes_first() {
    expect_check_u0206(&parsed(TRAIN_ERR_FIRST), "zzz");
}

#[test]
fn check_program_returns_infer_schema_error_when_it_comes_first() {
    expect_check_u0206(&parsed(INFER_ERR_FIRST), "yyy");
}

// ---------------------------------------------------------------------------
// (h) Mã U-0206 đã đăng ký
// ---------------------------------------------------------------------------

#[test]
fn u0206_is_registered_in_codes() {
    let code = Code::new(Prefix::U, 206).expect("U-0206 là mã hợp lệ");
    assert_eq!(code.to_string(), "U-0206");
    assert!(lookup(code).is_some());
}

// ---------------------------------------------------------------------------
// Khai trùng: dataset, field của dataset, `can_fail`.
// ---------------------------------------------------------------------------

const PLAIN_TRAIN: &str = "train M on A {\n    can_fail: true\n    w: f32[2, 2]\n}\n";

#[test]
fn dataset_name_declared_twice_is_refused_at_the_second() {
    let src = format!(
        "dataset A {{\n    path: \"a.tok\"\n}}\ndataset A {{\n    path: \"b.tok\"\n}}\n{PLAIN_TRAIN}"
    );
    let f = fail(&src);
    expect_u0206(&f, "dataset `A` is declared more than once");
    assert_eq!(f.span.line, 4);
}

#[test]
fn dataset_field_given_twice_is_refused_at_the_second() {
    let src = format!("dataset A {{\n    path: \"a.tok\"\n    path: \"b.tok\"\n}}\n{PLAIN_TRAIN}");
    let f = fail(&src);
    expect_u0206(&f, "field `path` appears more than once in dataset `A`");
    assert_eq!(f.span.line, 3);
}

#[test]
fn can_fail_given_twice_is_refused_at_the_second() {
    for (head, name) in [(TRAIN, "train"), (INFER, "infer")] {
        for second in ["true", "false"] {
            let f = fail(&format!(
                "{head}\n    can_fail: true\n    can_fail: {second}\n}}\n"
            ));
            expect_u0206(
                &f,
                &format!("field `can_fail` appears more than once in the {name} block"),
            );
            assert_eq!(f.span.line, 3);
        }
    }
}

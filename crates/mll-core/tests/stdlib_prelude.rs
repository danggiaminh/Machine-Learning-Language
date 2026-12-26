//! Kiểm thử prelude chuẩn `mll_core::prelude::prelude`.
//!
//! Hợp đồng: prelude được parse một lần (cùng một con trỏ); có ba enum, hai memory
//! (TrainMemory, InferMemory) và hai optimizer (Adam, AdamW); mỗi mặc định bằng đúng
//! số hoặc thành viên trong đặc tả (so sánh bằng, dung sai 0: literal đọc thành f64 nguyên
//! vẹn, không có phép tính); Adam và AdamW chỉ khác weight_decay; mỗi optimizer có
//! đúng hai state m, v; bốn khai báo dùng trong một chương trình người dùng đều được
//! phân giải. Không gọi resolve(prelude()): prelude là nguồn chuẩn, khai báo lại tên
//! của nó là lỗi U-0206. Không kiểm `OptimizerCfg.kind`: tên kiểu không có trong đặc tả.
//! Chỉ dùng API công khai. Giả định tên: payload có `fields`, `members`, `states`;
//! `ProgramConfig::blocks` theo thứ tự khối trong nguồn.

use mll_core::ast::{DeclField, ExprKind, Item, Program};
use mll_core::parser::parse;
use mll_core::prelude::prelude;
use mll_core::schema::{ProgramConfig, resolve};

/// Chương trình dùng đủ bốn khai báo của prelude và các enum thành viên.
const USE_ALL: &str = concat!(
    "train TinyLM on Corpus {\n",
    "    can_fail: true\n",
    "    optimizer: Adam {\n",
    "        lr: 0.001\n",
    "    }\n",
    "    memory: TrainMemory {\n",
    "        budget: 1 GiB\n",
    "        on_over_budget: OverBudget.fail\n",
    "    }\n",
    "}\n",
    "\n",
    "train TinyLM2 on Corpus {\n",
    "    optimizer: AdamW {\n",
    "        lr: 0.001\n",
    "    }\n",
    "}\n",
    "\n",
    "infer TinyLM {\n",
    "    can_fail: true\n",
    "    memory: InferMemory {\n",
    "        budget: 768 MiB\n",
    "        paged_budget: 512 MiB\n",
    "        max_sequences: 8\n",
    "        admission: Admission.reserve_max\n",
    "        on_paged_full: PagedFull.fail_sequence\n",
    "    }\n",
    "}\n",
);

/// Nguồn một khối train với `optimizer: kind { lr: 0.001 }`.
fn opt_program(kind: &str) -> String {
    format!("train TinyLM on Corpus {{\n    optimizer: {kind} {{\n        lr: 0.001\n    }}\n}}\n")
}

/// Nguồn phải được `resolve` chấp nhận.
fn resolved(src: &str) -> ProgramConfig {
    let program = match parse(src) {
        Ok(p) => p,
        Err(e) => panic!("parse lỗi: {e:?}\nnguồn:\n{src}"),
    };
    match resolve(&program) {
        Ok(cfg) => cfg,
        Err(e) => panic!("resolve lỗi: {}\nnguồn:\n{src}", e.diagnostic().render()),
    }
}

/// Field của memory `name` trong prelude.
fn memory_fields<'a>(p: &'a Program, name: &str) -> &'a [DeclField] {
    let found = p.items.iter().find_map(|item| match item {
        Item::Memory(m) if m.name.name == name => Some(m),
        _ => None,
    });
    match found {
        Some(m) => m.fields.as_slice(),
        None => panic!("thiếu memory {name}"),
    }
}

/// Field của optimizer `name` trong prelude.
fn optimizer_fields<'a>(p: &'a Program, name: &str) -> &'a [DeclField] {
    let found = p.items.iter().find_map(|item| match item {
        Item::Optimizer(o) if o.name.name == name => Some(o),
        _ => None,
    });
    match found {
        Some(o) => o.fields.as_slice(),
        None => panic!("thiếu optimizer {name}"),
    }
}

/// Tên các state của optimizer `name`, theo thứ tự khai báo.
fn state_names(p: &Program, name: &str) -> Vec<String> {
    let found = p.items.iter().find_map(|item| match item {
        Item::Optimizer(o) if o.name.name == name => Some(o),
        _ => None,
    });
    match found {
        Some(o) => o.states.iter().map(|s| s.name.name.clone()).collect(),
        None => panic!("thiếu optimizer {name}"),
    }
}

/// Thành viên của enum `name`, theo thứ tự khai báo.
fn enum_members(p: &Program, name: &str) -> Vec<String> {
    let found = p.items.iter().find_map(|item| match item {
        Item::Enum(e) if e.name.name == name => Some(e),
        _ => None,
    });
    match found {
        Some(e) => e.members.iter().map(|m| m.name.clone()).collect(),
        None => panic!("thiếu enum {name}"),
    }
}

fn field<'a>(fields: &'a [DeclField], name: &str) -> &'a DeclField {
    match fields.iter().find(|f| f.name.name == name) {
        Some(f) => f,
        None => panic!("thiếu field {name}"),
    }
}

/// Biểu thức mặc định của field `name` (không kèm span).
fn default_of<'a>(fields: &'a [DeclField], name: &str) -> Option<&'a ExprKind> {
    field(fields, name).default.as_ref().map(|e| &e.kind)
}

fn float_of(fields: &[DeclField], name: &str) -> Option<f64> {
    match default_of(fields, name) {
        Some(ExprKind::Float(v)) => Some(*v),
        _ => None,
    }
}

fn int_of(fields: &[DeclField], name: &str) -> Option<u64> {
    match default_of(fields, name) {
        Some(ExprKind::Int(v)) => Some(*v),
        _ => None,
    }
}

fn bool_of(fields: &[DeclField], name: &str) -> Option<bool> {
    match default_of(fields, name) {
        Some(ExprKind::Bool(b)) => Some(*b),
        _ => None,
    }
}

fn str_of(fields: &[DeclField], name: &str) -> Option<String> {
    match default_of(fields, name) {
        Some(ExprKind::Str(s)) => Some(s.clone()),
        _ => None,
    }
}

/// Quantity `value unit` với value là số nguyên.
fn qty_of(fields: &[DeclField], name: &str) -> Option<(u64, String)> {
    match default_of(fields, name) {
        Some(ExprKind::Quantity { value, unit }) => match value.kind {
            ExprKind::Int(v) => Some((v, unit.name.clone())),
            _ => None,
        },
        _ => None,
    }
}

/// Thành viên enum `Enum.member`: (tên enum, tên thành viên).
fn member_of(fields: &[DeclField], name: &str) -> Option<(String, String)> {
    match default_of(fields, name) {
        Some(ExprKind::Member { base, member }) => match &base.kind {
            ExprKind::Name(n) => Some((n.clone(), member.name.clone())),
            _ => None,
        },
        _ => None,
    }
}

fn pair(a: &str, b: &str) -> (String, String) {
    (a.to_string(), b.to_string())
}

// ---------------------------------------------------------------------------
// (a) Prelude: parse một lần, đủ khai báo, phân giải được
// ---------------------------------------------------------------------------

#[test]
fn prelude_is_parsed_once_and_shared() {
    assert!(std::ptr::eq(prelude(), prelude()));
}

#[test]
fn prelude_declares_three_enums_two_memories_two_optimizers() {
    let p = prelude();
    let enums = p
        .items
        .iter()
        .filter(|i| matches!(i, Item::Enum(_)))
        .count();
    let memories = p
        .items
        .iter()
        .filter(|i| matches!(i, Item::Memory(_)))
        .count();
    let optimizers = p
        .items
        .iter()
        .filter(|i| matches!(i, Item::Optimizer(_)))
        .count();
    assert_eq!((enums, memories, optimizers), (3, 2, 2));
    assert!(!memory_fields(p, "TrainMemory").is_empty());
    assert!(!memory_fields(p, "InferMemory").is_empty());
    assert!(!optimizer_fields(p, "Adam").is_empty());
    assert!(!optimizer_fields(p, "AdamW").is_empty());
}

#[test]
fn prelude_declarations_resolve_in_a_user_program() {
    let cfg = resolved(USE_ALL);
    assert!(cfg.blocks[0].memory.is_some(), "khối 0: thiếu memory");
    assert!(cfg.blocks[0].optimizer.is_some(), "khối 0: thiếu optimizer");
    assert!(cfg.blocks[1].optimizer.is_some(), "khối 1: thiếu optimizer");
    assert!(cfg.blocks[2].memory.is_some(), "khối 2: thiếu memory");
}

// ---------------------------------------------------------------------------
// (b) Thành viên enum và mặc định
// ---------------------------------------------------------------------------

#[test]
fn enum_members_match_spec() {
    let p = prelude();
    assert_eq!(enum_members(p, "OverBudget"), ["fail"]);
    assert_eq!(enum_members(p, "Admission"), ["reserve_max", "on_demand"]);
    assert_eq!(enum_members(p, "PagedFull"), ["fail_sequence"]);
}

#[test]
fn train_memory_defaults_match_spec() {
    let f = memory_fields(prelude(), "TrainMemory");
    assert!(field(f, "budget").default.is_none());
    assert_eq!(
        member_of(f, "on_over_budget"),
        Some(pair("OverBudget", "fail"))
    );
    assert_eq!(qty_of(f, "alignment"), Some((256, "B".to_string())));
    assert_eq!(bool_of(f, "debug_poison"), Some(false));
    assert_eq!(float_of(f, "loss_scale"), Some(1.0));
    assert_eq!(str_of(f, "autocast"), Some("off".to_string()));
}

#[test]
fn infer_memory_defaults_match_spec() {
    let f = memory_fields(prelude(), "InferMemory");
    assert!(field(f, "budget").default.is_none());
    assert!(field(f, "paged_budget").default.is_none());
    assert!(field(f, "max_sequences").default.is_none());
    assert_eq!(int_of(f, "page_tokens"), Some(16));
    assert_eq!(
        member_of(f, "admission"),
        Some(pair("Admission", "reserve_max"))
    );
    assert_eq!(
        member_of(f, "on_paged_full"),
        Some(pair("PagedFull", "fail_sequence"))
    );
    assert_eq!(
        member_of(f, "on_over_budget"),
        Some(pair("OverBudget", "fail"))
    );
    assert_eq!(qty_of(f, "alignment"), Some((256, "B".to_string())));
    assert_eq!(bool_of(f, "debug_poison"), Some(false));
}

// ---------------------------------------------------------------------------
// (c) Optimizer: mặc định theo đặc tả, state m và v, Adam khác AdamW ở weight_decay
// ---------------------------------------------------------------------------

#[test]
fn adam_defaults_match_spec() {
    let f = optimizer_fields(prelude(), "Adam");
    assert_eq!(float_of(f, "lr"), Some(0.001));
    assert_eq!(float_of(f, "beta1"), Some(0.9));
    assert_eq!(float_of(f, "beta2"), Some(0.999));
    assert_eq!(float_of(f, "eps"), Some(1e-8));
    assert_eq!(float_of(f, "weight_decay"), Some(0.0));
}

#[test]
fn adamw_defaults_match_spec() {
    let f = optimizer_fields(prelude(), "AdamW");
    assert_eq!(float_of(f, "lr"), Some(0.001));
    assert_eq!(float_of(f, "beta1"), Some(0.9));
    assert_eq!(float_of(f, "beta2"), Some(0.999));
    assert_eq!(float_of(f, "eps"), Some(1e-8));
    assert_eq!(float_of(f, "weight_decay"), Some(0.01));
}

#[test]
fn optimizers_declare_states_m_then_v() {
    assert_eq!(state_names(prelude(), "Adam"), ["m", "v"]);
    assert_eq!(state_names(prelude(), "AdamW"), ["m", "v"]);
}

#[test]
fn adam_and_adamw_declare_same_fields_and_differ_only_in_weight_decay() {
    let p = prelude();
    let a = optimizer_fields(p, "Adam");
    let w = optimizer_fields(p, "AdamW");
    let names = |f: &[DeclField]| {
        f.iter()
            .map(|d| d.name.name.clone())
            .collect::<Vec<String>>()
    };
    assert_eq!(names(a), names(w));
    for name in ["lr", "beta1", "beta2", "eps"] {
        assert_eq!(float_of(a, name), float_of(w, name), "{name}");
    }
    assert_eq!(float_of(a, "weight_decay"), Some(0.0));
    assert_eq!(float_of(w, "weight_decay"), Some(0.01));
}

#[test]
fn adam_and_adamw_resolve_to_configs_differing_only_in_weight_decay() {
    let a = resolved(&opt_program("Adam"));
    let w = resolved(&opt_program("AdamW"));
    let ca = match a.blocks[0].optimizer.as_ref() {
        Some(c) => c,
        None => panic!("thiếu optimizer Adam"),
    };
    let cw = match w.blocks[0].optimizer.as_ref() {
        Some(c) => c,
        None => panic!("thiếu optimizer AdamW"),
    };
    assert_eq!(ca.lr, cw.lr);
    assert_eq!(ca.beta1, cw.beta1);
    assert_eq!(ca.beta2, cw.beta2);
    assert_eq!(ca.eps, cw.eps);
    assert_eq!(ca.states, 2);
    assert_eq!(cw.states, 2);
    assert_eq!(ca.weight_decay, 0.0);
    assert_eq!(cw.weight_decay, 0.01);
}

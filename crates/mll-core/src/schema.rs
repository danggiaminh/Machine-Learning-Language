//! Bộ phân giải khai báo cấu hình : đối chiếu `memory: Tên { ... }` và
//! `optimizer: Tên { ... }` trong từng khối `train`/`infer` với các khai báo
//! `memory`, `enum`, `optimizer` của prelude (`crate::prelude`) và của chương
//! trình, áp mặc định, kiểm loại và miền giá trị.
//!
//! Mọi lỗi mang mã U-0206, có span và tên field (hoặc tên khai báo) trong
//! thông điệp. `resolve` duyệt prelude trước, rồi các item của chương trình
//! theo thứ tự nguồn, và trả lỗi đầu tiên gặp; trong một khối hay một khai
//! báo, lỗi của từng field đi theo thứ tự field, thiếu field bắt buộc báo sau
//! cùng tại span của literal `Tên { ... }`.
//!
//! Loại giá trị theo kiểu của field: `bytes` nhận literal kích thước
//! (`256 B`, `1 GiB`, tràn u64 là lỗi); `u32` nhận số nguyên trong u32;
//! `f32` nhận số nguyên hoặc số thực, kể cả `-` một ngôi, có trị tuyệt đối
//! không quá `f32::MAX` và, khi khác 0, không bị ép f32 thành 0.0 (ví dụ
//! `0.000...01` dưới subnormal nhỏ nhất của f32); `bool` nhận `true`/`false`; `str` nhận chuỗi; enum
//! nhận `Enum.thành_viên`. Dtype khác `f32`, `bool` chưa được nhận trong
//! khai báo. Miền giá trị kiểm theo tên field ở mọi khai báo (cả mặc định):
//! `alignment` là lũy thừa của 2 khác 0; `autocast` thuộc `off`, `bf16`,
//! `f16`; `loss_scale` hữu hạn và > 0; `lr`, `eps`, `weight_decay` >= 0;
//! `beta1`, `beta2` thuộc [0, 1).
//!
//! Khối train chỉ nhận `memory: TrainMemory` và `optimizer: Adam | AdamW`;
//! khối infer chỉ nhận `memory: InferMemory` và không nhận `optimizer`.
//! `Adam` chỉ nhận `weight_decay` bằng 0. `epochs:` không kiểu của khối train
//! phải là số nguyên >= 1 và xuất hiện tối đa một lần.
//! Khai báo `memory`/`optimizer` khác của người dùng vẫn được kiểm.
//! `tên: KvCache { heads, head_dim, max_tokens }` trong thân `sequence` không phải
//! khai báo của prelude: trường của nó kiểm ở `kv_cache`, chỗ đứng ở
//! `check_kv_caches`.
//! Tên khai báo (memory, enum, optimizer) dùng chung một không gian tên.

use std::collections::{HashMap, HashSet};

use crate::ast::{
    DeclField, DeclType, EnumDecl, Expr, ExprKind, Field, Ident, Item, MemoryDecl, OptimizerDecl,
    Program, Stmt,
};
use crate::codes::consts::U_0206;
use crate::diag::{Diagnostic, Phase, Responsibility};
use crate::lexer::Span;
use crate::prelude::prelude;

/// Lỗi schema: mã U-0206, thông điệp nêu tên field hoặc khai báo, và span.
#[derive(Debug, Clone, PartialEq)]
pub struct SchemaError {
    pub message: String,
    pub span: Span,
}

impl SchemaError {
    fn new(message: impl Into<String>, span: Span) -> SchemaError {
        SchemaError {
            message: message.into(),
            span,
        }
    }

    /// Diagnostic U-0206 (người dùng, lúc biên dịch) kèm trường `span` "dòng:cột".
    pub fn diagnostic(&self) -> Diagnostic {
        let message = self.message.clone();
        Diagnostic::new(U_0206, Responsibility::User, Phase::Compile, message)
            .with_field("span", format!("{}:{}", self.span.line, self.span.col))
    }
}

/// `enum OverBudget` của spec core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverBudget {
    Fail,
}

/// `enum Admission` của spec core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    ReserveMax,
    OnDemand,
}

/// `enum PagedFull` của spec core.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PagedFull {
    FailSequence,
}

/// Cấu hình `TrainMemory` đã áp mặc định.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainMemoryCfg {
    pub budget: u64,
    pub on_over_budget: OverBudget,
    pub alignment: u64,
    pub debug_poison: bool,
    pub loss_scale: f64,
    /// `"off"`, `"bf16"` hoặc `"f16"`.
    pub autocast: String,
}

/// Cấu hình `InferMemory` đã áp mặc định.
#[derive(Debug, Clone, PartialEq)]
pub struct InferMemoryCfg {
    pub budget: u64,
    pub paged_budget: u64,
    pub max_sequences: u32,
    pub page_tokens: u32,
    pub admission: Admission,
    pub on_paged_full: PagedFull,
    pub on_over_budget: OverBudget,
    pub alignment: u64,
    pub debug_poison: bool,
}

/// Cấu hình `memory:` của một khối.
#[derive(Debug, Clone, PartialEq)]
pub enum MemoryCfg {
    Train(TrainMemoryCfg),
    Infer(InferMemoryCfg),
}

/// Loại optimizer khối train nhận.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizerKind {
    Adam,
    AdamW,
}

/// Cấu hình `optimizer:` đã áp mặc định; `states` là số dòng `state` của khai báo.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizerCfg {
    pub kind: OptimizerKind,
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
    pub weight_decay: f64,
    pub states: u32,
}

/// Cấu hình của một khối `train`/`infer`; None khi khối không có field đó.
/// `epochs` chỉ được đọc ở khối train: số nguyên >= 1, thiếu là None (driver
/// coi là 1).
#[derive(Debug, Clone, PartialEq)]
pub struct BlockConfig {
    pub memory: Option<MemoryCfg>,
    pub optimizer: Option<OptimizerCfg>,
    pub epochs: Option<u64>,
}

/// Một `BlockConfig` cho mỗi khối `train`/`infer`, theo thứ tự khối trong nguồn.
#[derive(Debug, Clone, PartialEq)]
pub struct ProgramConfig {
    pub blocks: Vec<BlockConfig>,
}

/// Khai báo có tên trong không gian tên chung.
#[derive(Clone, Copy)]
enum Decl<'a> {
    Memory(&'a MemoryDecl),
    Enum(&'a EnumDecl),
    Optimizer(&'a OptimizerDecl),
}

type Table<'a> = HashMap<&'a str, Decl<'a>>;

/// Kiểu của field sau khi phân giải tên enum.
enum FieldTy<'a> {
    Num,
    Bool,
    Bytes,
    U32,
    Str,
    Enum(&'a EnumDecl),
}

/// Giá trị đã kiểm loại; `Member` là tên thành viên của enum của field.
#[derive(Debug, Clone, PartialEq)]
enum Value {
    Bytes(u64),
    U32(u32),
    Num(f64),
    Bool(bool),
    Str(String),
    Member(String),
}

/// Một field của khai báo: tên, kiểu, mặc định đã kiểm (None là bắt buộc).
struct Slot<'a> {
    name: &'a str,
    ty: FieldTy<'a>,
    default: Option<Value>,
}

type Values<'a> = HashMap<&'a str, Value>;

/// Mỗi dataset khai một lần, và mỗi field của nó một lần.
fn check_datasets(program: &Program) -> Result<(), SchemaError> {
    let mut names: HashSet<&str> = HashSet::new();
    for item in &program.items {
        let Item::Dataset(decl) = item else { continue };
        let dataset = decl.name.name.as_str();
        if !names.insert(dataset) {
            return Err(SchemaError::new(
                format!("dataset `{dataset}` is declared more than once"),
                decl.name.span,
            ));
        }
        let mut fields: HashSet<&str> = HashSet::new();
        for field in &decl.fields {
            let key = field.name.name.as_str();
            if !fields.insert(key) {
                return Err(SchemaError::new(
                    format!("field `{key}` appears more than once in dataset `{dataset}`"),
                    field.span,
                ));
            }
        }
    }
    Ok(())
}

/// Phân giải cấu hình của mọi khối và kiểm mọi khai báo.
pub fn resolve(program: &Program) -> Result<ProgramConfig, SchemaError> {
    check_datasets(program)?;
    // Chương trình không khai báo và không dùng cấu hình thì không cần đọc
    // prelude (khoảng 0,1 ms mỗi tiến trình).
    // Khối vẫn được duyệt để đọc `epochs`; không có field `memory`/`optimizer`
    // nên bảng rỗng là đủ.
    if !program.items.iter().any(uses_config) {
        let empty: Table = HashMap::new();
        let mut blocks = Vec::new();
        for item in &program.items {
            if let Some(body) = block_body(item) {
                let is_train = matches!(item, Item::Train(_));
                blocks.push(resolve_block(body, is_train, &empty)?);
            }
        }
        return Ok(ProgramConfig { blocks });
    }
    let std_items = &prelude().items;
    let mut table: Table = HashMap::new();
    for item in std_items {
        if let Some((name, decl)) = named_decl(item) {
            table.entry(name.name.as_str()).or_insert(decl);
        }
    }
    let mut seen: HashSet<&str> = table.keys().copied().collect();
    let std_names = seen.clone();
    for item in &program.items {
        if let Some((name, decl)) = named_decl(item) {
            table.entry(name.name.as_str()).or_insert(decl);
        }
    }

    for item in std_items {
        if let Some((_, decl)) = named_decl(item) {
            check_decl(decl, &table).map_err(|e| SchemaError {
                message: format!("stdlib prelude: {}", e.message),
                span: e.span,
            })?;
        }
    }

    let mut blocks = Vec::new();
    for item in &program.items {
        match item {
            Item::Train(train) => blocks.push(resolve_block(&train.body, true, &table)?),
            Item::Infer(infer) => blocks.push(resolve_block(&infer.body, false, &table)?),
            Item::Dataset(_) => {}
            Item::Memory(_) | Item::Enum(_) | Item::Optimizer(_) => {
                if let Some((name, decl)) = named_decl(item) {
                    let key = name.name.as_str();
                    if std_names.contains(key) {
                        let message = format!("declaration `{key}` is already in the prelude");
                        return Err(SchemaError::new(message, name.span));
                    }
                    if !seen.insert(key) {
                        let message = format!("declaration `{key}` is declared more than once");
                        return Err(SchemaError::new(message, name.span));
                    }
                    check_decl(decl, &table)?;
                }
            }
        }
    }
    Ok(ProgramConfig { blocks })
}

fn block_body(item: &Item) -> Option<&[Stmt]> {
    match item {
        Item::Train(t) => Some(&t.body),
        Item::Infer(i) => Some(&i.body),
        Item::Dataset(_) | Item::Memory(_) | Item::Enum(_) | Item::Optimizer(_) => None,
    }
}

/// Item là một khai báo cấu hình, hay là khối có field cấu hình.
fn uses_config(item: &Item) -> bool {
    named_decl(item).is_some()
        || block_body(item).is_some_and(|body| {
            body.iter()
                .any(|stmt| matches!(stmt, Stmt::Field(f) if is_config_field(f)))
        })
}

/// Field cấu hình của khối: `memory` hoặc `optimizer`, không có kiểu.
fn is_config_field(f: &Field) -> bool {
    f.ty.is_none() && matches!(f.name.name.as_str(), "memory" | "optimizer")
}

fn named_decl(item: &Item) -> Option<(&Ident, Decl<'_>)> {
    match item {
        Item::Memory(m) => Some((&m.name, Decl::Memory(m))),
        Item::Enum(e) => Some((&e.name, Decl::Enum(e))),
        Item::Optimizer(o) => Some((&o.name, Decl::Optimizer(o))),
        Item::Dataset(_) | Item::Train(_) | Item::Infer(_) => None,
    }
}

/// Kiểm một khai báo: thành viên enum không trùng; field không trùng, kiểu
/// phân giải được, mặc định đúng loại và miền; state không trùng tên field hay nhau.
fn check_decl(decl: Decl<'_>, table: &Table<'_>) -> Result<(), SchemaError> {
    match decl {
        Decl::Enum(e) => {
            let mut members = HashSet::new();
            for m in &e.members {
                if !members.insert(m.name.as_str()) {
                    let message = format!(
                        "enum `{}` declares member `{}` more than once",
                        e.name.name, m.name
                    );
                    return Err(SchemaError::new(message, m.span));
                }
            }
            Ok(())
        }
        Decl::Memory(m) => slots(&m.name.name, &m.fields, table).map(|_| ()),
        Decl::Optimizer(o) => {
            slots(&o.name.name, &o.fields, table)?;
            let mut names: HashSet<&str> = HashSet::new();
            names.extend(o.fields.iter().map(|f| f.name.name.as_str()));
            for s in &o.states {
                if !names.insert(s.name.name.as_str()) {
                    return Err(SchemaError::new(
                        format!(
                            "state `{}` of optimizer `{}` clashes with another field or state",
                            s.name.name, o.name.name
                        ),
                        s.span,
                    ));
                }
            }
            Ok(())
        }
    }
}

/// Các field của khai báo `owner` với kiểu đã phân giải và mặc định đã kiểm.
fn slots<'a>(
    owner: &str,
    fields: &'a [DeclField],
    table: &Table<'a>,
) -> Result<Vec<Slot<'a>>, SchemaError> {
    let mut out: Vec<Slot<'a>> = Vec::new();
    for f in fields {
        let name = f.name.name.as_str();
        if out.iter().any(|s| s.name == name) {
            return Err(SchemaError::new(
                format!("field `{name}` is declared more than once in `{owner}`"),
                f.span,
            ));
        }
        let ty = field_ty(&f.ty, name, owner, table)?;
        let default = match &f.default {
            Some(expr) => {
                let value = eval(expr, &ty, name, owner, f.span)?;
                check_domain(name, &value, f.span)?;
                Some(value)
            }
            None => None,
        };
        out.push(Slot { name, ty, default });
    }
    Ok(out)
}

fn field_ty<'a>(
    ty: &DeclType,
    field: &str,
    owner: &str,
    table: &Table<'a>,
) -> Result<FieldTy<'a>, SchemaError> {
    match ty {
        DeclType::DType(d) => match d.name.as_str() {
            "f32" => Ok(FieldTy::Num),
            "bool" => Ok(FieldTy::Bool),
            other => Err(SchemaError::new(
                format!(
                    "field `{field}` of `{owner}` has type `{other}`, which declarations do not \
                     accept (use f32, bool, bytes, u32, str or an enum)"
                ),
                d.span,
            )),
        },
        DeclType::Bytes(_) => Ok(FieldTy::Bytes),
        DeclType::U32(_) => Ok(FieldTy::U32),
        DeclType::Str(_) => Ok(FieldTy::Str),
        DeclType::Enum(name) => match table.get(name.name.as_str()) {
            Some(Decl::Enum(e)) => Ok(FieldTy::Enum(e)),
            _ => Err(SchemaError::new(
                format!(
                    "field `{field}` of `{owner}` has unknown type `{}` (not an enum)",
                    name.name
                ),
                name.span,
            )),
        },
    }
}

fn unit_bytes(unit: &str) -> Option<u64> {
    match unit {
        "B" => Some(1),
        "KiB" => Some(1 << 10),
        "MiB" => Some(1 << 20),
        "GiB" => Some(1 << 30),
        _ => None,
    }
}

/// Số literal: số nguyên, số thực, hoặc một `-` trước một trong hai.
fn number(expr: &Expr) -> Option<f64> {
    match &expr.kind {
        ExprKind::Int(v) => Some(*v as f64),
        ExprKind::Float(v) => Some(*v),
        ExprKind::Neg(inner) => match inner.kind {
            ExprKind::Int(v) => Some(-(v as f64)),
            ExprKind::Float(v) => Some(-v),
            _ => None,
        },
        _ => None,
    }
}

/// Kiểm loại giá trị của field `field` (khai báo `owner`); lỗi đặt tại `at`.
fn eval(
    expr: &Expr,
    ty: &FieldTy<'_>,
    field: &str,
    owner: &str,
    at: Span,
) -> Result<Value, SchemaError> {
    let mismatch =
        |want: &str| SchemaError::new(format!("field `{field}` of `{owner}` expects {want}"), at);
    match ty {
        FieldTy::Bytes => {
            let want = "a size literal such as `256 B` or `1 GiB`";
            let ExprKind::Quantity { value, unit } = &expr.kind else {
                return Err(mismatch(want));
            };
            let (ExprKind::Int(v), Some(mult)) = (&value.kind, unit_bytes(&unit.name)) else {
                return Err(mismatch(want));
            };
            match v.checked_mul(mult) {
                Some(b) => Ok(Value::Bytes(b)),
                None => Err(SchemaError::new(
                    format!("size literal of field `{field}` of `{owner}` overflows u64"),
                    at,
                )),
            }
        }
        FieldTy::U32 => match expr.kind {
            ExprKind::Int(v) => match u32::try_from(v) {
                Ok(n) => Ok(Value::U32(n)),
                Err(_) => Err(SchemaError::new(
                    format!("field `{field}` of `{owner}` is out of range for u32: {v}"),
                    at,
                )),
            },
            _ => Err(mismatch("an integer")),
        },
        FieldTy::Num => match number(expr) {
            // Khác 0 nhưng ép f32 thành 0.0 (dưới subnormal nhỏ nhất của
            // f32): giá trị lặng lẽ thành 0 nên chối.
            Some(v) if v != 0.0 && (v as f32) == 0.0 => Err(SchemaError::new(
                format!(
                    "field `{field}` of `{owner}` is too small for f32: nonzero {v:e} rounds to 0.0"
                ),
                at,
            )),
            Some(v) if v.abs() <= f64::from(f32::MAX) => Ok(Value::Num(v)),
            Some(_) => Err(SchemaError::new(
                format!("field `{field}` of `{owner}` is out of range for f32"),
                at,
            )),
            None => Err(mismatch("a number")),
        },
        FieldTy::Bool => match expr.kind {
            ExprKind::Bool(b) => Ok(Value::Bool(b)),
            _ => Err(mismatch("`true` or `false`")),
        },
        FieldTy::Str => match &expr.kind {
            ExprKind::Str(s) => Ok(Value::Str(s.clone())),
            _ => Err(mismatch("a string")),
        },
        FieldTy::Enum(e) => {
            let enum_name = e.name.name.as_str();
            let want = format!("a member `{enum_name}.<name>`");
            let ExprKind::Member { base, member } = &expr.kind else {
                return Err(mismatch(&want));
            };
            if !matches!(&base.kind, ExprKind::Name(n) if n == enum_name) {
                return Err(mismatch(&want));
            }
            if e.members.iter().any(|m| m.name == member.name) {
                Ok(Value::Member(member.name.clone()))
            } else {
                Err(SchemaError::new(
                    format!(
                        "enum `{enum_name}` has no member `{}` (field `{field}` of `{owner}`)",
                        member.name
                    ),
                    at,
                ))
            }
        }
    }
}

/// Miền giá trị theo tên field.
fn check_domain(field: &str, value: &Value, at: Span) -> Result<(), SchemaError> {
    let bad = |rule: &str| Err(SchemaError::new(format!("field `{field}` {rule}"), at));
    match (field, value) {
        ("alignment", Value::Bytes(a)) if !a.is_power_of_two() => bad(&format!(
            "must be a power of two greater than zero, got {a}"
        )),
        ("autocast", Value::Str(s)) if !matches!(s.as_str(), "off" | "bf16" | "f16") => bad(
            &format!("must be \"off\", \"bf16\" or \"f16\", got \"{s}\""),
        ),
        ("loss_scale", Value::Num(v)) if !v.is_finite() || *v <= 0.0 => {
            bad(&format!("must be finite and greater than zero, got {v}"))
        }
        ("lr" | "eps" | "weight_decay", Value::Num(v)) if *v < 0.0 => {
            bad(&format!("must not be negative, got {v}"))
        }
        ("beta1" | "beta2", Value::Num(v)) if !(0.0..1.0).contains(v) => {
            bad(&format!("must be in [0, 1), got {v}"))
        }
        _ => Ok(()),
    }
}

/// Phân giải `memory:`, `optimizer:` và (khối train) `epochs:` ở đỉnh một khối.
fn resolve_block(
    body: &[Stmt],
    is_train: bool,
    table: &Table<'_>,
) -> Result<BlockConfig, SchemaError> {
    let block = if is_train { "train" } else { "infer" };
    let mut memory = None;
    let mut optimizer = None;
    let mut epochs = None;
    let mut can_fail = false;
    for stmt in body {
        let Stmt::Field(f) = stmt else { continue };
        let key = f.name.name.as_str();
        // Giá trị của `can_fail` do `regions` kiểm.
        if key == "can_fail" && f.ty.is_none() && std::mem::replace(&mut can_fail, true) {
            return Err(SchemaError::new(
                format!("field `can_fail` appears more than once in the {block} block"),
                f.span,
            ));
        }
        if is_train && key == "epochs" && f.ty.is_none() {
            let Some(value) = &f.value else { continue };
            if epochs.is_some() {
                return Err(SchemaError::new(
                    "field `epochs` appears more than once in the train block",
                    f.span,
                ));
            }
            epochs = Some(match &value.kind {
                ExprKind::Int(n) if *n >= 1 => *n,
                _ => {
                    return Err(SchemaError::new(
                        "field `epochs` of the train block must be an integer >= 1",
                        value.span,
                    ));
                }
            });
            continue;
        }
        if !is_config_field(f) {
            continue;
        }
        let Some(value) = &f.value else { continue };
        let already = if key == "memory" {
            memory.is_some()
        } else {
            optimizer.is_some()
        };
        if already {
            return Err(SchemaError::new(
                format!("field `{key}` appears more than once in the {block} block"),
                f.span,
            ));
        }
        let ExprKind::StructLit { name, fields } = &value.kind else {
            let message = format!("field `{key}` of the {block} block must be `Name {{ ... }}`");
            return Err(SchemaError::new(message, value.span));
        };
        if key == "memory" {
            memory = Some(resolve_memory(name, fields, is_train, value.span, table)?);
        } else if is_train {
            optimizer = Some(resolve_optimizer(name, fields, value.span, table)?);
        } else {
            return Err(SchemaError::new(
                "field `optimizer` is not accepted in an infer block",
                f.span,
            ));
        }
    }
    Ok(BlockConfig {
        memory,
        optimizer,
        epochs,
    })
}

/// Field của literal `Tên { ... }` đối chiếu với khai báo: field lạ, trùng,
/// sai loại, ngoài miền; rồi áp mặc định và báo field bắt buộc còn thiếu.
fn apply<'a>(
    owner: &str,
    decl_fields: &'a [DeclField],
    given: &[Field],
    lit_span: Span,
    table: &Table<'a>,
) -> Result<Values<'a>, SchemaError> {
    let schema = slots(owner, decl_fields, table)?;
    let mut values: Values<'a> = HashMap::new();
    for f in given {
        let name = f.name.name.as_str();
        let Some(slot) = schema.iter().find(|s| s.name == name) else {
            return Err(SchemaError::new(
                format!("unknown field `{name}` in `{owner}`"),
                f.span,
            ));
        };
        if values.contains_key(slot.name) {
            return Err(SchemaError::new(
                format!("field `{name}` is given more than once in `{owner}`"),
                f.span,
            ));
        }
        let (None, Some(expr)) = (&f.ty, &f.value) else {
            return Err(SchemaError::new(
                format!("field `{name}` of `{owner}` takes a value, not a type"),
                f.span,
            ));
        };
        let value = eval(expr, &slot.ty, name, owner, f.span)?;
        check_domain(name, &value, f.span)?;
        values.insert(slot.name, value);
    }
    for slot in &schema {
        if values.contains_key(slot.name) {
            continue;
        }
        match &slot.default {
            Some(v) => {
                values.insert(slot.name, v.clone());
            }
            None => {
                return Err(SchemaError::new(
                    format!("missing required field `{}` in `{owner}`", slot.name),
                    lit_span,
                ));
            }
        }
    }
    Ok(values)
}

/// Lỗi khi khai báo của prelude thiếu field `field` đúng loại mà bộ phân giải cần.
fn shape_error(owner: &str, field: &str, at: Span) -> SchemaError {
    SchemaError::new(
        format!("declaration `{owner}` does not provide field `{field}` of the expected type"),
        at,
    )
}

/// Bộ đọc giá trị đã áp mặc định của một literal.
struct Reader<'v, 'a> {
    owner: &'v str,
    values: &'v Values<'a>,
    at: Span,
}

impl Reader<'_, '_> {
    fn bytes(&self, field: &str) -> Result<u64, SchemaError> {
        match self.values.get(field) {
            Some(Value::Bytes(v)) => Ok(*v),
            _ => Err(shape_error(self.owner, field, self.at)),
        }
    }

    fn u32(&self, field: &str) -> Result<u32, SchemaError> {
        match self.values.get(field) {
            Some(Value::U32(v)) => Ok(*v),
            _ => Err(shape_error(self.owner, field, self.at)),
        }
    }

    fn num(&self, field: &str) -> Result<f64, SchemaError> {
        match self.values.get(field) {
            Some(Value::Num(v)) => Ok(*v),
            _ => Err(shape_error(self.owner, field, self.at)),
        }
    }

    fn bool(&self, field: &str) -> Result<bool, SchemaError> {
        match self.values.get(field) {
            Some(Value::Bool(v)) => Ok(*v),
            _ => Err(shape_error(self.owner, field, self.at)),
        }
    }

    fn str(&self, field: &str) -> Result<String, SchemaError> {
        match self.values.get(field) {
            Some(Value::Str(v)) => Ok(v.clone()),
            _ => Err(shape_error(self.owner, field, self.at)),
        }
    }

    fn member(&self, field: &str) -> Result<&str, SchemaError> {
        match self.values.get(field) {
            Some(Value::Member(v)) => Ok(v.as_str()),
            _ => Err(shape_error(self.owner, field, self.at)),
        }
    }

    fn over_budget(&self) -> Result<OverBudget, SchemaError> {
        match self.member("on_over_budget")? {
            "fail" => Ok(OverBudget::Fail),
            _ => Err(shape_error(self.owner, "on_over_budget", self.at)),
        }
    }
}

fn resolve_memory(
    name: &Ident,
    fields: &[Field],
    is_train: bool,
    lit_span: Span,
    table: &Table<'_>,
) -> Result<MemoryCfg, SchemaError> {
    let decl = match table.get(name.name.as_str()) {
        Some(Decl::Memory(m)) => *m,
        Some(_) => {
            return Err(SchemaError::new(
                format!("`{}` is not a memory declaration", name.name),
                name.span,
            ));
        }
        None => {
            return Err(SchemaError::new(
                format!("unknown memory declaration `{}`", name.name),
                name.span,
            ));
        }
    };
    let (block, wanted) = if is_train {
        ("train", "TrainMemory")
    } else {
        ("infer", "InferMemory")
    };
    if decl.name.name != wanted {
        return Err(SchemaError::new(
            format!(
                "{block} blocks accept only `memory: {wanted}`, found `{}`",
                name.name
            ),
            name.span,
        ));
    }
    let values = apply(wanted, &decl.fields, fields, lit_span, table)?;
    let r = Reader {
        owner: wanted,
        values: &values,
        at: lit_span,
    };
    if is_train {
        Ok(MemoryCfg::Train(TrainMemoryCfg {
            budget: r.bytes("budget")?,
            on_over_budget: r.over_budget()?,
            alignment: r.bytes("alignment")?,
            debug_poison: r.bool("debug_poison")?,
            loss_scale: r.num("loss_scale")?,
            autocast: r.str("autocast")?,
        }))
    } else {
        let admission = match r.member("admission")? {
            "reserve_max" => Admission::ReserveMax,
            "on_demand" => Admission::OnDemand,
            _ => return Err(shape_error(wanted, "admission", lit_span)),
        };
        let on_paged_full = match r.member("on_paged_full")? {
            "fail_sequence" => PagedFull::FailSequence,
            _ => return Err(shape_error(wanted, "on_paged_full", lit_span)),
        };
        Ok(MemoryCfg::Infer(InferMemoryCfg {
            budget: r.bytes("budget")?,
            paged_budget: r.bytes("paged_budget")?,
            max_sequences: r.u32("max_sequences")?,
            page_tokens: r.u32("page_tokens")?,
            admission,
            on_paged_full,
            on_over_budget: r.over_budget()?,
            alignment: r.bytes("alignment")?,
            debug_poison: r.bool("debug_poison")?,
        }))
    }
}

fn resolve_optimizer(
    name: &Ident,
    fields: &[Field],
    lit_span: Span,
    table: &Table<'_>,
) -> Result<OptimizerCfg, SchemaError> {
    let decl = match table.get(name.name.as_str()) {
        Some(Decl::Optimizer(o)) => *o,
        Some(_) => {
            return Err(SchemaError::new(
                format!("`{}` is not an optimizer declaration", name.name),
                name.span,
            ));
        }
        None => {
            return Err(SchemaError::new(
                format!("unknown optimizer declaration `{}`", name.name),
                name.span,
            ));
        }
    };
    let kind = match decl.name.name.as_str() {
        "Adam" => OptimizerKind::Adam,
        "AdamW" => OptimizerKind::AdamW,
        _ => {
            return Err(SchemaError::new(
                format!(
                    "train blocks accept only `optimizer: Adam` or `optimizer: AdamW` in this \
                     version, found `{}`",
                    name.name
                ),
                name.span,
            ));
        }
    };
    let owner = decl.name.name.as_str();
    let values = apply(owner, &decl.fields, fields, lit_span, table)?;
    let r = Reader {
        owner,
        values: &values,
        at: lit_span,
    };
    let weight_decay = r.num("weight_decay")?;
    // Adam ghép weight_decay vào grad (L2), khác AdamW (tách rời); driver chỉ
    // có bước AdamW nên Adam chỉ nhận weight_decay = 0, khi đó hai bước trùng.
    if kind == OptimizerKind::Adam && weight_decay != 0.0 {
        let span = fields
            .iter()
            .find(|f| f.name.name == "weight_decay")
            .map_or(lit_span, |f| f.span);
        return Err(SchemaError::new(
            "field `weight_decay` of `Adam` must be 0 (use `AdamW` for weight decay)",
            span,
        ));
    }
    Ok(OptimizerCfg {
        kind,
        lr: r.num("lr")?,
        beta1: r.num("beta1")?,
        beta2: r.num("beta2")?,
        eps: r.num("eps")?,
        weight_decay,
        states: u32::try_from(decl.states.len()).unwrap_or(u32::MAX),
    })
}

/// Khởi tạo trọng số của một field tensor ở đỉnh khối `train`:
/// `w: f32[V, C] = normal(std, seed)`, `uniform(limit, seed)` (đều trên
/// `[-limit, limit]`), `zeros()`, `ones()`. Thuật toán sinh số do driver giữ
/// (xem `mll-cli`), ở đây chỉ kiểm dạng và miền đối số.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum WeightInit {
    Normal { std: f64, seed: u64 },
    Uniform { limit: f64, seed: u64 },
    Zeros,
    Ones,
}

/// Tên hàm khởi tạo trọng số được nhận.
const WEIGHT_INIT_CALLEES: [&str; 4] = ["normal", "uniform", "zeros", "ones"];

/// Callee của initializer nếu nó là lời gọi khởi tạo trọng số (`normal`,
/// `uniform`, `zeros`, `ones`) theo tên, chưa kiểm đối số.
pub fn weight_init_callee(value: &Expr) -> Option<&str> {
    let ExprKind::Call { callee, .. } = &value.kind else {
        return None;
    };
    match &callee.kind {
        ExprKind::Name(n) if WEIGHT_INIT_CALLEES.contains(&n.as_str()) => Some(n.as_str()),
        _ => None,
    }
}

/// Phân giải initializer khởi tạo trọng số của một typed field: `Ok(None)` khi
/// field không có kiểu, không có initializer hoặc initializer không phải lời
/// gọi khởi tạo trọng số (driver xử lý như cũ). Lỗi U-0206: dtype không phải
/// số thực (`f32`, `bf16`, `f16`, `f64`), sai số đối số, `std`/`limit` không
/// phải số hữu hạn >= 0, `seed` không phải literal số nguyên không âm.
pub fn weight_init(field: &Field) -> Result<Option<WeightInit>, SchemaError> {
    let (Some(ty), Some(value)) = (&field.ty, &field.value) else {
        return Ok(None);
    };
    let Some(callee) = weight_init_callee(value) else {
        return Ok(None);
    };
    let ExprKind::Call { args, .. } = &value.kind else {
        return Ok(None);
    };
    let fname = field.name.name.as_str();
    let err = |msg: String, at: Span| {
        Err(SchemaError::new(
            format!("initializer `{callee}(...)` of field `{fname}` {msg}"),
            at,
        ))
    };
    if !matches!(ty.dtype.name.as_str(), "f32" | "bf16" | "f16" | "f64") {
        return err(
            format!(
                "needs a floating-point tensor (f32, bf16, f16 or f64), found {}",
                ty.dtype.name
            ),
            ty.span,
        );
    }
    let want = if matches!(callee, "normal" | "uniform") {
        2
    } else {
        0
    };
    if args.len() != want {
        let form = match callee {
            "normal" => "normal(std, seed)",
            "uniform" => "uniform(limit, seed)",
            "zeros" => "zeros()",
            _ => "ones()",
        };
        return err(
            format!(
                "takes exactly {want} arguments as `{form}`, found {}",
                args.len()
            ),
            value.span,
        );
    }
    match callee {
        "zeros" => return Ok(Some(WeightInit::Zeros)),
        "ones" => return Ok(Some(WeightInit::Ones)),
        _ => {}
    }
    let scale_name = if callee == "normal" { "std" } else { "limit" };
    let scale = match number(&args[0]) {
        Some(v) if v.is_finite() && v >= 0.0 => v,
        _ => {
            return err(
                format!("needs `{scale_name}` to be a finite number >= 0"),
                args[0].span,
            );
        }
    };
    let ExprKind::Int(seed) = args[1].kind else {
        return err(
            "needs `seed` to be a non-negative integer literal".to_string(),
            args[1].span,
        );
    };
    Ok(Some(if callee == "normal" {
        WeightInit::Normal { std: scale, seed }
    } else {
        WeightInit::Uniform { limit: scale, seed }
    }))
}

/// Tên cấu hình của KV-cache trong thân `sequence`.
pub const KV_CACHE: &str = "KvCache";

/// Giá trị lớn nhất của một trường `KvCache`. Vị trí token của kernel là i32, và
/// `max_tokens` còn được làm tròn lên nguyên trang.
pub const KV_CACHE_MAX: u32 = 1 << 30;

/// Cấu hình của `tên: KvCache { heads, head_dim, max_tokens }`: một token K hay
/// V là `heads` đầu, mỗi đầu `head_dim` phần tử; cache giữ tối đa `max_tokens`
/// token (prompt cộng phần sinh ra).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvCacheCfg {
    pub heads: u32,
    pub head_dim: u32,
    pub max_tokens: u32,
}

impl KvCacheCfg {
    /// Số phần tử của K (hay V) một token: `heads * head_dim`.
    pub fn width(&self) -> u64 {
        u64::from(self.heads) * u64::from(self.head_dim)
    }
}

/// Field không kiểu có giá trị `KvCache { ... }`, chưa kiểm các trường.
pub fn is_kv_cache(field: &Field) -> bool {
    field.ty.is_none()
        && matches!(
            field.value.as_ref().map(|v| &v.kind),
            Some(ExprKind::StructLit { name, .. }) if name.name == KV_CACHE
        )
}

/// Cấu hình KV-cache của một field; `Ok(None)` khi field không phải `KvCache`.
/// Cả ba trường bắt buộc và là số nguyên trong `[1, KV_CACHE_MAX]`, không thì
/// U-0206.
pub fn kv_cache(field: &Field) -> Result<Option<KvCacheCfg>, SchemaError> {
    if !is_kv_cache(field) {
        return Ok(None);
    }
    let Some(value) = &field.value else {
        return Ok(None);
    };
    let ExprKind::StructLit { fields, .. } = &value.kind else {
        return Ok(None);
    };
    const NAMES: [&str; 3] = ["heads", "head_dim", "max_tokens"];
    let mut given: [Option<u32>; 3] = [None; 3];
    for f in fields {
        let name = f.name.name.as_str();
        let Some(at) = NAMES.iter().position(|n| *n == name) else {
            return Err(SchemaError::new(
                format!(
                    "unknown field `{name}` in `{KV_CACHE}` (it takes heads, head_dim, max_tokens)"
                ),
                f.span,
            ));
        };
        if given[at].is_some() {
            return Err(SchemaError::new(
                format!("field `{name}` is given more than once in `{KV_CACHE}`"),
                f.span,
            ));
        }
        let number = match (&f.ty, f.value.as_ref().map(|v| &v.kind)) {
            (None, Some(ExprKind::Int(n))) => u32::try_from(*n)
                .ok()
                .filter(|n| (1..=KV_CACHE_MAX).contains(n)),
            _ => None,
        };
        let Some(number) = number else {
            return Err(SchemaError::new(
                format!(
                    "field `{name}` of `{KV_CACHE}` must be an integer from 1 to {KV_CACHE_MAX}"
                ),
                f.span,
            ));
        };
        given[at] = Some(number);
    }
    if let Some(at) = given.iter().position(Option::is_none) {
        return Err(SchemaError::new(
            format!("missing required field `{}` in `{KV_CACHE}`", NAMES[at]),
            value.span,
        ));
    }
    let [heads, head_dim, max_tokens] = given.map(Option::unwrap_or_default);
    Ok(Some(KvCacheCfg {
        heads,
        head_dim,
        max_tokens,
    }))
}

/// Kiểm mọi `KvCache` của chương trình: chỉ khai thẳng trong thân một
/// `sequence` và trước `repeat`, cấu hình hợp lệ, và các cache của cùng một
/// `sequence` khai giống nhau (chúng dùng chung một bảng trang).
pub fn check_kv_caches(program: &Program) -> Result<(), SchemaError> {
    for item in &program.items {
        if let Some(body) = block_body(item) {
            check_kv_cache_places(body, false)?;
        }
    }
    Ok(())
}

fn check_kv_cache_places(stmts: &[Stmt], in_sequence: bool) -> Result<(), SchemaError> {
    let mut first: Option<(&str, KvCacheCfg)> = None;
    let mut repeat: Option<Span> = None;
    for stmt in stmts {
        match stmt {
            Stmt::Field(field) if is_kv_cache(field) => {
                let name = field.name.name.as_str();
                if !in_sequence {
                    return Err(SchemaError::new(
                        format!(
                            "`{name}: {KV_CACHE}` must be declared directly in a `sequence` body"
                        ),
                        field.span,
                    ));
                }
                // Báo ở `repeat`: đứng trước mọi lỗi "chưa khai" trong thân nó.
                if let Some(span) = repeat {
                    return Err(SchemaError::new(
                        format!(
                            "`{name}: {KV_CACHE}` must be declared before this `repeat`, not after it"
                        ),
                        span,
                    ));
                }
                let Some(cfg) = kv_cache(field)? else {
                    continue;
                };
                match first {
                    Some((other, seen)) if seen != cfg => {
                        return Err(SchemaError::new(
                            format!(
                                "`{name}` and `{other}` must have the same heads, head_dim and max_tokens: every {KV_CACHE} of a sequence shares one page table"
                            ),
                            field.span,
                        ));
                    }
                    Some(_) => {}
                    None => first = Some((name, cfg)),
                }
            }
            Stmt::Sequence { body, .. } => check_kv_cache_places(body, true)?,
            Stmt::Repeat { body, span, .. } => {
                repeat.get_or_insert(*span);
                check_kv_cache_places(body, false)?;
            }
            Stmt::After { body, .. } => check_kv_cache_places(body, false)?,
            _ => {}
        }
    }
    Ok(())
}

/// Kiểm mọi initializer khởi tạo trọng số ở đỉnh các khối `train` (lỗi đầu
/// tiên theo thứ tự nguồn).
pub fn check_weight_inits(program: &Program) -> Result<(), SchemaError> {
    for item in &program.items {
        let Item::Train(train) = item else { continue };
        for stmt in &train.body {
            if let Stmt::Field(field) = stmt {
                weight_init(field)?;
            }
        }
    }
    Ok(())
}

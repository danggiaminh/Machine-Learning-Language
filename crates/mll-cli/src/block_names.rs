//! Mỗi khối `train`/`infer` là một phạm vi tên như ở type
//! checker. Lowering giữ một bảng tên cho cả chương trình, nên tên được
//! nhiều khối định nghĩa được đổi trên AST thành `tên\u{E001}<khối>` trước khi
//! hạ; mọi chỗ in bỏ dấu (`versions::display`). Chương trình không có tên
//! trùng giữa các khối đi đúng đường cũ, AST không bị đụng tới.
//!
//! "Tên được định nghĩa trong khối" là field có kiểu, cổng và đích gán (kể cả
//! câu lồng trong `sequence`/`repeat`/`after`); field không kiểu là cấu hình.
//! Khối giữ tên gốc là khối đầu tiên định nghĩa tên đó, xét các khối `train`
//! theo thứ tự nguồn rồi các khối `infer`; mỗi khối sau dùng bản có dấu của
//! mình. Ngoại lệ: tên là field có kiểu ở từ hai khối
//! trở lên thì khối khai kiểu sau dùng đúng bản của khối khai kiểu đầu tiên
//! (cùng thứ tự trên; tên gốc hoặc tên có dấu), để lowering báo U-0205 như cũ.
//!
//! Số khối là chỉ số trong dãy item `train`/`infer` theo thứ tự nguồn. Lệnh
//! checkpoint không danh sách chỉ thấy tên mà khối chứa lệnh định nghĩa
//! ([`Scoped::foreign`]); field dataset chỉ tra trong các khối `train` tham
//! chiếu dataset đó ([`dataset_tensor`]).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use mll_core::ast::{Expr, ExprKind, Item, Program, Stmt};

use crate::versions;

/// Ký tự đánh dấu khối: vùng Private Use như dấu phiên bản, lexer không nhận
/// trong tên người dùng nên không trùng tên nào khác.
pub(crate) const MARK: char = '\u{E001}';

/// Chương trình sau khi tách phạm vi tên theo khối.
pub(crate) struct Scoped<'a> {
    /// Chương trình đã đổi tên; mượn bản gốc khi không tên nào trùng.
    pub(crate) program: Cow<'a, Program>,
}

/// Tên nội bộ của `name` ở khối số `block`.
fn internal(name: &str, block: usize) -> String {
    format!("{name}{MARK}{block}")
}

/// Thân của một khối `train` (`true`) hay `infer` (`false`).
fn block_body(item: &Item) -> Option<(bool, &[Stmt])> {
    match item {
        Item::Train(d) => Some((true, &d.body)),
        Item::Infer(d) => Some((false, &d.body)),
        Item::Dataset(_) | Item::Memory(_) | Item::Enum(_) | Item::Optimizer(_) => None,
    }
}

/// Tên một khối định nghĩa; `typed` là những tên là field có kiểu.
#[derive(Default)]
struct Defined<'a> {
    all: HashSet<&'a str>,
    typed: HashSet<&'a str>,
}

impl<'a> Defined<'a> {
    fn collect(&mut self, stmts: &'a [Stmt]) {
        for stmt in stmts {
            match stmt {
                Stmt::Field(field) if field.ty.is_some() => {
                    self.all.insert(&field.name.name);
                    self.typed.insert(&field.name.name);
                }
                Stmt::Port { name, .. } => {
                    self.all.insert(&name.name);
                }
                Stmt::Assign { target, .. } => {
                    if let ExprKind::Name(name) = &target.kind {
                        self.all.insert(name);
                    }
                }
                Stmt::AssignPair { targets, .. } => {
                    self.all.extend(targets.iter().map(|t| t.name.as_str()));
                }
                Stmt::Sequence { body, .. }
                | Stmt::Repeat { body, .. }
                | Stmt::After { body, .. } => self.collect(body),
                Stmt::Field(_) | Stmt::Expr(_) | Stmt::StopWhen { .. } => {}
            }
        }
    }
}

/// Đổi mọi chỗ xuất hiện của các tên trong một khối sang tên có dấu; `names`
/// cho số khối của bản mà khối đó dùng.
struct Renamer<'a> {
    names: &'a HashMap<String, usize>,
}

impl Renamer<'_> {
    fn name(&self, name: &mut String) {
        if let Some(&block) = self.names.get(name.as_str()) {
            *name = internal(name, block);
        }
    }

    fn stmts(&self, stmts: &mut [Stmt]) {
        for stmt in stmts {
            match stmt {
                // Field không kiểu là cấu hình khối: giữ nguyên cả giá trị.
                Stmt::Field(field) => {
                    if field.ty.is_some() {
                        self.name(&mut field.name.name);
                        if let Some(value) = &mut field.value {
                            self.expr(value);
                        }
                    }
                }
                Stmt::Port { name, .. } => self.name(&mut name.name),
                Stmt::Assign { target, value, .. } => {
                    if let ExprKind::Name(name) = &mut target.kind {
                        self.name(name);
                    }
                    self.expr(value);
                }
                Stmt::AssignPair { targets, value, .. } => {
                    for target in targets {
                        self.name(&mut target.name);
                    }
                    self.expr(value);
                }
                Stmt::Expr(expr) => self.expr(expr),
                Stmt::StopWhen { cond, .. } => self.expr(cond),
                Stmt::Repeat { count, body, .. } => {
                    self.expr(count);
                    self.stmts(body);
                }
                Stmt::Sequence { from, body, .. } => {
                    self.expr(from);
                    self.stmts(body);
                }
                Stmt::After { body, .. } => self.stmts(body),
            }
        }
    }

    fn expr(&self, expr: &mut Expr) {
        match &mut expr.kind {
            ExprKind::Name(name) => self.name(name),
            ExprKind::Call { callee, args } => {
                // Tên hàm giữ nguyên; ở `<cổng>.append(...)` thì đổi tên cổng.
                if let ExprKind::Member { base, member } = &mut callee.kind
                    && member.name == "append"
                {
                    self.expr(base);
                }
                // Đối số thứ hai của `cast` là tên dtype.
                let is_cast = matches!(&callee.kind, ExprKind::Name(n) if n == "cast");
                for (i, arg) in args.iter_mut().enumerate() {
                    if !(is_cast && i == 1) {
                        self.expr(arg);
                    }
                }
            }
            ExprKind::Keep(inner) | ExprKind::Neg(inner) => self.expr(inner),
            ExprKind::Quantity { value, .. } | ExprKind::Named { value, .. } => self.expr(value),
            ExprKind::Binary { lhs, rhs, .. } => {
                self.expr(lhs);
                self.expr(rhs);
            }
            // `Model.eos`, `s.last`, struct cấu hình và literal: không phải tên
            // tensor.
            ExprKind::Member { .. }
            | ExprKind::StructLit { .. }
            | ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::Str(_)
            | ExprKind::Bool(_) => {}
        }
    }
}

impl<'a> Scoped<'a> {
    pub(crate) fn new(program: &'a Program) -> Self {
        let blocks: Vec<(bool, Defined<'_>)> = program
            .items
            .iter()
            .filter_map(block_body)
            .map(|(train, body)| {
                let mut defined = Defined::default();
                defined.collect(body);
                (train, defined)
            })
            .collect();
        // Khối train trước, rồi khối infer; trong mỗi loại theo thứ tự nguồn.
        let priority = (0..blocks.len())
            .filter(|&b| blocks[b].0)
            .chain((0..blocks.len()).filter(|&b| !blocks[b].0));
        let mut keeper: HashMap<&str, usize> = HashMap::new();
        // Khối đầu tiên (theo ưu tiên) khai kiểu từng tên.
        let mut first_typed: HashMap<&str, usize> = HashMap::new();
        let mut per_block: Vec<HashMap<String, usize>> = vec![HashMap::new(); blocks.len()];
        for b in priority {
            // Quyết định cho một tên chỉ tùy các khối trước định nghĩa chính tên
            // đó, nên thứ tự duyệt tập tên không đổi kết quả.
            for &name in &blocks[b].1.all {
                let keep = *keeper.entry(name).or_insert(b);
                // Số khối của bản mà khối `b` dùng.
                let version = if blocks[b].1.typed.contains(name) {
                    *first_typed.entry(name).or_insert(b)
                } else {
                    b
                };
                if version != keep {
                    per_block[b].insert(name.to_string(), version);
                }
            }
        }
        if per_block.iter().all(HashMap::is_empty) {
            return Scoped {
                program: Cow::Borrowed(program),
            };
        }
        let mut out = program.clone();
        let mut block = 0usize;
        for item in &mut out.items {
            let body = match item {
                Item::Train(d) => &mut d.body,
                Item::Infer(d) => &mut d.body,
                Item::Dataset(_) | Item::Memory(_) | Item::Enum(_) | Item::Optimizer(_) => continue,
            };
            if !per_block[block].is_empty() {
                Renamer {
                    names: &per_block[block],
                }
                .stmts(body);
            }
            block += 1;
        }
        Scoped {
            program: Cow::Owned(out),
        }
    }

    /// Khối số `block` có tự định nghĩa tên nội bộ `name` không.
    pub(crate) fn defines(&self, block: usize, name: &str) -> bool {
        let body = self.program.items.iter().filter_map(block_body).nth(block);
        body.is_some_and(|(_, body)| {
            let mut own = Defined::default();
            own.collect(body);
            own.all.contains(name)
        })
    }

    /// Tên nội bộ mà lệnh checkpoint không danh sách ở khối số `block` bỏ qua:
    /// mọi tên khối khác định nghĩa mà khối đó không định nghĩa (gồm bản cùng
    /// tên của khối khác).
    pub(crate) fn foreign(&self, block: usize) -> HashSet<String> {
        let mut own = Defined::default();
        let mut others = Defined::default();
        let bodies = self.program.items.iter().filter_map(block_body);
        for (b, (_, body)) in bodies.enumerate() {
            if b == block {
                own.collect(body);
            } else {
                others.collect(body);
            }
        }
        others
            .all
            .difference(&own.all)
            .map(|&name| name.to_string())
            .collect()
    }
}

/// Câu ở đỉnh các khối `train` tham chiếu `dataset`.
fn train_stmts<'a>(program: &'a Program, dataset: &'a str) -> impl Iterator<Item = &'a Stmt> {
    program
        .items
        .iter()
        .filter_map(move |item| match item {
            Item::Train(d) if d.data.name == dataset => Some(&d.body),
            _ => None,
        })
        .flatten()
}

/// Tên nội bộ của tensor `name` (field của `dataset`) ở khối train tham chiếu
/// dataset đó: field có kiểu trước, rồi đích gán; `None` khi không khối train
/// nào như vậy định nghĩa nó (tensor cùng tên của khối khác không thuộc dataset).
pub(crate) fn dataset_tensor(program: &Program, dataset: &str, name: &str) -> Option<String> {
    let same = |n: &str| versions::display(n) == name;
    let typed = train_stmts(program, dataset).find_map(|stmt| match stmt {
        Stmt::Field(field) if field.ty.is_some() && same(&field.name.name) => {
            Some(field.name.name.clone())
        }
        Stmt::Port { name, .. } if same(&name.name) => Some(name.name.clone()),
        _ => None,
    });
    let assigned = || {
        train_stmts(program, dataset).find_map(|stmt| match stmt {
            Stmt::Assign { target, .. } => match &target.kind {
                ExprKind::Name(n) if same(n) => Some(n.clone()),
                _ => None,
            },
            Stmt::AssignPair { targets, .. } => targets
                .iter()
                .find(|t| same(&t.name))
                .map(|t| t.name.clone()),
            _ => None,
        })
    };
    typed.or_else(assigned)
}

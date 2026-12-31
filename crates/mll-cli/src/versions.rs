//! Gán lại tên: `y = silu(y)` hay residual `x = x + h` mang
//! nghĩa giá trị mới. Lần gán cần một ô riêng (đích cũng là toán hạng, hoặc
//! khối có `backward` nên cần SSA) được đổi tên thành một phiên bản nội bộ và
//! mọi câu sau đọc phiên bản mới nhất. Gán lại kiểu khác vẫn ghi vào ô cũ như
//! trước. `axpy` giữ nguyên tên vì nó ghi tại chỗ theo đúng nghĩa. Mọi tên in
//! ra bỏ hậu tố phiên bản và dấu khối ([`display`]).

use std::borrow::Cow;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};

use mll_core::ast::{Expr, ExprKind, Stmt};

use crate::block_names::MARK as BLOCK_MARK;

/// Ký tự đánh dấu phiên bản: vùng Private Use, lexer không nhận trong tên
/// người dùng nên không trùng tên nào khác.
const MARK: char = '\u{E000}';

/// Bỏ `mark` cùng các chữ số ngay sau nó. Cả báo cáo (hàng chục MB) đi qua
/// đây, nên cắt theo `mark` thay vì duyệt từng ký tự.
fn strip(text: &str, mark: char) -> Cow<'_, str> {
    if !text.contains(mark) {
        return Cow::Borrowed(text);
    }
    let mut parts = text.split(mark);
    let mut out = String::with_capacity(text.len());
    out.push_str(parts.next().unwrap_or(""));
    for part in parts {
        out.push_str(part.trim_start_matches(|c: char| c.is_ascii_digit()));
    }
    Cow::Owned(out)
}

/// Tên nội bộ không còn số phiên bản, giữ dấu khối.
pub(crate) fn base(name: &str) -> Cow<'_, str> {
    strip(name, MARK)
}

/// Phiên bản liền trước của `name` (tên gốc khi là phiên bản 1, chính nó khi
/// chưa có phiên bản): số phiên bản của một tên tăng từng một.
pub(crate) fn previous(name: &str) -> Cow<'_, str> {
    match version(name) {
        0 => Cow::Borrowed(name),
        1 => base(name),
        n => Cow::Owned(format!("{}{MARK}{}", base(name), n - 1)),
    }
}

/// Số phiên bản của tên nội bộ; 0 khi chưa có.
fn version(name: &str) -> u64 {
    name.split_once(MARK)
        .map(|(_, rest)| rest.split(|c: char| !c.is_ascii_digit()).next())
        .and_then(|digits| digits?.parse().ok())
        .unwrap_or(0)
}

/// Tên nội bộ có số phiên bản (không nạp từ checkpoint).
pub(crate) fn is_versioned(name: &str) -> bool {
    name.contains(MARK)
}

/// Tên người dùng của một chuỗi có thể chứa tên nội bộ: bỏ dấu phiên bản và
/// dấu khối (`block_names`) cùng các chữ số ngay sau chúng.
pub(crate) fn display(text: &str) -> Cow<'_, str> {
    let unversioned = base(text);
    if !unversioned.contains(BLOCK_MARK) {
        return unversioned;
    }
    Cow::Owned(strip(&unversioned, BLOCK_MARK).into_owned())
}

/// Mỗi biến một lần (theo thứ tự xuất hiện đầu), lấy phiên bản đăng ký sau
/// cùng. Hai tên cùng chữ ở hai khối là hai biến.
pub(crate) fn latest_of(names: &[String]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    for name in names {
        match at.entry(base(name).into_owned()) {
            Entry::Occupied(e) => out[*e.get()].clone_from(name),
            Entry::Vacant(e) => {
                e.insert(out.len());
                out.push(name.clone());
            }
        }
    }
    out
}

/// `name` là phiên bản mới nhất của biến đó trong `names`.
pub(crate) fn is_latest<'a>(name: &str, mut names: impl Iterator<Item = &'a String>) -> bool {
    let (variable, number) = (base(name), version(name));
    !names.any(|other| version(other) > number && base(other) == variable)
}

/// Trạng thái phiên bản của cả chương trình. Tên của các khối đã tách ở
/// `block_names`, nên một bảng chung là đủ.
#[derive(Default)]
pub(crate) struct Versions {
    current: HashMap<String, String>,
    count: HashMap<String, u32>,
    assigned: HashSet<String>,
    /// (phiên bản mới, tên trước đó): hai bên phải cùng shape và dtype.
    pairs: Vec<(String, String)>,
}

impl Versions {
    /// Phiên bản mới nhất của `name` (chính nó khi chưa đổi).
    pub(crate) fn latest<'a>(&'a self, name: &'a str) -> &'a str {
        self.current.get(name).map_or(name, String::as_str)
    }

    pub(crate) fn pairs(&self) -> &[(String, String)] {
        &self.pairs
    }

    /// Bản sao của thân khối với các tên đã đổi. Đối số của
    /// `load_checkpoint`/`save_checkpoint` giữ tên gốc: nạp vào giá trị đầu,
    /// lưu dùng [`Versions::latest`] sau khi hạ xong.
    pub(crate) fn apply(&mut self, body: &[Stmt]) -> Vec<Stmt> {
        let ssa = body
            .iter()
            .any(|s| matches!(s, Stmt::Expr(e) if callee(e) == Some("backward")));
        let mut out = Vec::with_capacity(body.len());
        for stmt in body {
            let mut stmt = stmt.clone();
            match &mut stmt {
                Stmt::Assign { target, value, .. } => {
                    let name = match &target.kind {
                        ExprKind::Name(n) => Some(n.clone()),
                        _ => None,
                    };
                    let reads_target = name.as_deref().is_some_and(|n| reads(value, n));
                    let in_place = name.as_deref().is_some_and(|n| is_axpy_into(value, n));
                    self.rename(value);
                    if let Some(name) = name {
                        if !in_place && (reads_target || (ssa && self.assigned.contains(&name))) {
                            self.push_version(&name);
                        }
                        if let ExprKind::Name(t) = &mut target.kind {
                            *t = self.latest(&name).to_string();
                        }
                        self.assigned.insert(name);
                    }
                }
                Stmt::AssignPair { targets, value, .. } => {
                    let read: Vec<bool> = targets.iter().map(|t| reads(value, &t.name)).collect();
                    self.rename(value);
                    for (target, read) in targets.iter_mut().zip(read) {
                        let name = target.name.clone();
                        if read || (ssa && self.assigned.contains(&name)) {
                            self.push_version(&name);
                        }
                        target.name = self.latest(&name).to_string();
                        self.assigned.insert(name);
                    }
                }
                Stmt::Expr(expr) => {
                    if !matches!(callee(expr), Some("load_checkpoint" | "save_checkpoint")) {
                        self.rename(expr);
                    }
                }
                Stmt::Field(field) => {
                    if let Some(value) = &mut field.value {
                        self.rename(value);
                    }
                }
                _ => {}
            }
            out.push(stmt);
        }
        out
    }

    fn push_version(&mut self, name: &str) {
        let n = self.count.entry(name.to_string()).or_insert(0);
        *n += 1;
        let new = format!("{name}{MARK}{n}");
        let previous = self.latest(name).to_string();
        self.pairs.push((new.clone(), previous));
        self.current.insert(name.to_string(), new);
    }

    /// Đổi mọi tên đọc trong `expr` sang phiên bản mới nhất (không đụng tên
    /// hàm và `Model.member`).
    fn rename(&self, expr: &mut Expr) {
        match &mut expr.kind {
            ExprKind::Name(n) => {
                if let Some(new) = self.current.get(n.as_str()) {
                    n.clone_from(new);
                }
            }
            ExprKind::Call { args, .. } => {
                for a in args {
                    self.rename(a);
                }
            }
            ExprKind::Keep(inner) | ExprKind::Neg(inner) => self.rename(inner),
            ExprKind::Quantity { value, .. } | ExprKind::Named { value, .. } => self.rename(value),
            ExprKind::Binary { lhs, rhs, .. } => {
                self.rename(lhs);
                self.rename(rhs);
            }
            _ => {}
        }
    }
}

/// Tên hàm của `f(...)`.
fn callee(expr: &Expr) -> Option<&str> {
    match &expr.kind {
        ExprKind::Call { callee, .. } => match &callee.kind {
            ExprKind::Name(n) => Some(n),
            _ => None,
        },
        ExprKind::Keep(inner) => self::callee(inner),
        _ => None,
    }
}

/// `expr` có đọc tensor `name` không.
fn reads(expr: &Expr, name: &str) -> bool {
    match &expr.kind {
        ExprKind::Name(n) => n == name,
        ExprKind::Call { args, .. } => args.iter().any(|a| reads(a, name)),
        ExprKind::Keep(inner) | ExprKind::Neg(inner) => reads(inner, name),
        ExprKind::Quantity { value, .. } | ExprKind::Named { value, .. } => reads(value, name),
        ExprKind::Binary { lhs, rhs, .. } => reads(lhs, name) || reads(rhs, name),
        _ => false,
    }
}

/// `name = axpy(name, ...)`.
fn is_axpy_into(expr: &Expr, name: &str) -> bool {
    match &expr.kind {
        ExprKind::Keep(inner) => is_axpy_into(inner, name),
        ExprKind::Call { args, .. } => {
            callee(expr) == Some("axpy")
                && matches!(args.first().map(|a| &a.kind), Some(ExprKind::Name(n)) if n == name)
        }
        _ => false,
    }
}

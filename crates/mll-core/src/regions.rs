//! Kiểm vùng lúc biên dịch cho code người dùng.
//!
//! Luật: bảng hạng (`session > request > step > scratch`),
//! bảng quyền theo pha và các bất biến vùng.
//! Phạm vi đợt này là lớp kiểm tối thiểu
//! trên AST hiện có:
//!
//! - `U-0301`: gán giá trị hạng `r` vào ô hạng `s` chỉ hợp lệ khi
//!   `s <= r`. Nếu `s > r` mà biểu thức không bọc ngoài bằng `keep`, báo lỗi.
//!   `keep` chép sang vùng của ô đích nên hợp thức hoá phép gán.
//! - `U-0302`: truy cập ô/vùng cấm theo pha. Ở đợt này pha suy ra được
//!   từ cây là `after update` trong `train` và thân `infer`; các pha
//!   `forward`/`backward`/`update` do core sinh vẫn chưa có điểm neo trong
//!   AST người dùng nên không suy đoán.
//!   Ghi vào ô `Weights` ở mọi pha, ghi `Staging` ở thân `train`, và lời
//!   gọi `backward`/`save_checkpoint` trong `infer` cũng là `U-0302`;
//!   `load_checkpoint` là khởi tạo trọng số nên không bị kiểm như phép ghi.
//! - `U-0303`: mọi khối `train`/`infer` (đều giữ bộ nhớ cả phiên)
//!   phải có trường `can_fail: true` ở đỉnh thân khối.
//!
//! Cũng được kiểm: nhận diện ô (`CellKind`), điểm phát
//! compile của U-0304 cho chiều động/output thiếu cận, literal là
//! nguồn trung tính không cần keep, và `can_fail` chỉ nhận ở đỉnh khối.
//! Chưa thuộc đợt này: offset/planner (Bước 5), ngân sách (R-0110), kiểm
//! tài nguyên lúc chạy phần còn lại của `U-0303`, và code do compiler
//! sinh.

use crate::ast::{Dim, Expr, ExprKind, Item, PortDir, Program, Stmt, TypeExpr};
use crate::diag::{Diagnostic, Phase as DiagPhase, Responsibility};
use crate::lexer::Span;
use std::collections::HashMap;
use std::fmt;

/// Một hạng vùng.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Region {
    Scratch = 0,
    Step = 1,
    Request = 2,
    Session = 3,
}

impl Region {
    pub const ALL: [Region; 4] = [
        Region::Scratch,
        Region::Step,
        Region::Request,
        Region::Session,
    ];

    pub const fn rank(self) -> u8 {
        self as u8
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Region::Scratch => "scratch",
            Region::Step => "step",
            Region::Request => "request",
            Region::Session => "session",
        }
    }
}

impl fmt::Display for Region {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Pha truy cập suy ra được từ cây.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessPhase {
    /// Thân `infer`: prefill/decode và các khối lồng trong đó.
    Infer,
    /// Khối `after update` của `train`.
    AfterUpdate,
    /// Thân `train` ngoài `after update`: chưa phân biệt forward/backward/
    /// update trong AST người dùng ở đợt này.
    TrainBody,
}

#[derive(Debug, Clone, PartialEq)]
pub enum RegionErrorKind {
    /// Gán hạng thấp vào ô hạng cao thiếu `keep`.
    StoreWithoutKeep {
        source: Region,
        source_label: String,
        target: Region,
        target_label: String,
    },
    /// Truy cập vùng/ô không có trong bảng quyền của pha.
    ForbiddenAccess {
        region: Region,
        cell: CellKind,
        access: AccessKind,
        label: String,
        phase: AccessPhase,
        what: &'static str,
    },
    /// Ở compile: chiều động hoặc output thiếu cận trên đã khai báo.
    MissingBound { label: String },
    /// Khối giữ bộ nhớ thiếu `can_fail: true`.
    MissingCanFail { block_label: String },
    /// Lời gọi chỉ thuộc pha train (`backward`, `save_checkpoint`)
    /// nằm trong thân `infer`.
    TrainOnlyCall { name: String },
}

#[derive(Debug, Clone, PartialEq)]
pub struct RegionError {
    pub kind: RegionErrorKind,
    pub span: Span,
}

impl RegionError {
    pub fn code_number(&self) -> u16 {
        match self.kind {
            RegionErrorKind::StoreWithoutKeep { .. } => crate::codes::consts::U_0301.number(),
            RegionErrorKind::ForbiddenAccess { .. } | RegionErrorKind::TrainOnlyCall { .. } => {
                crate::codes::consts::U_0302.number()
            }
            RegionErrorKind::MissingCanFail { .. } => crate::codes::consts::U_0303.number(),
            RegionErrorKind::MissingBound { .. } => crate::codes::consts::U_0304.number(),
        }
    }

    pub fn headline(&self) -> String {
        match &self.kind {
            RegionErrorKind::StoreWithoutKeep {
                source,
                source_label,
                target,
                target_label,
            } => format!(
                "{source_label} lives in region {source} (rank {}), {target_label} lives in region {target} (rank {}): store without keep",
                source.rank(),
                target.rank()
            ),
            RegionErrorKind::ForbiddenAccess {
                region,
                cell,
                access,
                label,
                phase,
                what,
            } => format!(
                "{what}: {access:?} to {label} ({}, region {region}) is not accessible in phase {}",
                cell.as_str(),
                phase_label(*phase)
            ),
            RegionErrorKind::MissingBound { label } => format!(
                "{label} has no declared upper bound (dynamic dimension or output capacity)"
            ),
            RegionErrorKind::MissingCanFail { block_label } => {
                format!("{block_label} holds memory but does not declare can_fail: true")
            }
            RegionErrorKind::TrainOnlyCall { name } => {
                format!("`{name}(...)` is not permitted in an infer block (train only)")
            }
        }
    }

    pub fn diagnostic(&self) -> Diagnostic {
        let code = crate::codes::Code::new(crate::diag::Prefix::U, self.code_number())
            .expect("region error numbers are within 0..=9999");
        // Mọi điểm phát ở tầng regions đều là compile-time (kể cả
        // MissingBound). Hàng REGISTERED của U-0304 ghi Runtime cho điểm append cùng mã
        // lúc chạy — xem ghi chú đầu codes.rs (một-mã-một-phase theo điểm phát
        // sau cùng). Không đổi hành vi: giữ Compile tại đây một cách tường minh
        // thay vì nhánh if/else suy biến.
        let phase = DiagPhase::Compile;
        let mut diag = Diagnostic::new(code, Responsibility::User, phase, self.headline())
            .with_field("span", format!("{}:{}", self.span.line, self.span.col));
        if let RegionErrorKind::StoreWithoutKeep {
            source,
            source_label,
            target,
            target_label,
        } = &self.kind
        {
            diag = diag
                .with_field(
                    "detail",
                    format!(
                        "{source_label} lives in region {source} (rank {}), {target_label} lives in region {target} (rank {})",
                        source.rank(),
                        target.rank()
                    ),
                )
                .with_field(
                    "action",
                    format!(
                        "write {target_label} = keep {source_label}, or remove the assignment"
                    ),
                );
        }
        diag
    }
}

fn phase_label(phase: AccessPhase) -> &'static str {
    match phase {
        AccessPhase::Infer => "infer (prefill/decode)",
        AccessPhase::AfterUpdate => "after update",
        AccessPhase::TrainBody => "train body",
    }
}

pub type RegionResult<T> = Result<T, RegionError>;

/// Danh tính ô theo hàng của bảng quyền.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CellKind {
    Weights,
    Grads,
    OptimizerState,
    Staging,
    /// Biến cấp session do người dùng khai báo trong khối.
    UserSession,
    Prompt,
    Output,
    SequencePages,
    /// KV-cache khai trong thân `sequence`: chỉ `append`, đọc qua `attend`.
    KvCache,
    Step,
    Scratch,
}

impl CellKind {
    pub const fn region(self) -> Region {
        match self {
            CellKind::Weights
            | CellKind::Grads
            | CellKind::OptimizerState
            | CellKind::Staging
            | CellKind::UserSession => Region::Session,
            CellKind::Prompt | CellKind::Output | CellKind::SequencePages | CellKind::KvCache => {
                Region::Request
            }
            CellKind::Step => Region::Step,
            CellKind::Scratch => Region::Scratch,
        }
    }
    pub const fn as_str(self) -> &'static str {
        match self {
            CellKind::Weights => "weights",
            CellKind::Grads => "grads",
            CellKind::OptimizerState => "optimizer state",
            CellKind::Staging => "staging",
            CellKind::UserSession => "user session variable",
            CellKind::Prompt => "prompt",
            CellKind::Output => "output",
            CellKind::SequencePages => "sequence pages",
            CellKind::KvCache => "kv cache",
            CellKind::Step => "step",
            CellKind::Scratch => "scratch",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AccessKind {
    Read,
    Write,
    Append,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CellInfo {
    pub region: Region,
    pub kind: CellKind,
}

/// Môi trường vùng tối thiểu: tên biến -> vùng của ô chứa nó.
///
/// Vùng mặc định: biến cấp khối `train` là `session`; `input`/
/// `output` của `infer` là `request`; biểu thức sinh ra trong một bước vào
/// `step`. Mục `step`/`scratch` làm gốc cho các member cùng tên (`step.loss`).
#[derive(Debug, Clone, Default)]
pub struct RegionEnv {
    vars: HashMap<String, CellInfo>,
}

impl RegionEnv {
    pub fn new() -> Self {
        RegionEnv {
            vars: HashMap::new(),
        }
    }

    pub fn insert(&mut self, name: impl Into<String>, region: Region) {
        let kind = match region {
            Region::Session => CellKind::UserSession,
            Region::Request => CellKind::Prompt,
            Region::Step => CellKind::Step,
            Region::Scratch => CellKind::Scratch,
        };
        self.vars.insert(name.into(), CellInfo { region, kind });
    }

    pub fn insert_cell(&mut self, name: impl Into<String>, kind: CellKind) {
        self.vars.insert(
            name.into(),
            CellInfo {
                region: kind.region(),
                kind,
            },
        );
    }

    /// Ô của một tên đứng một mình: chỉ env tường minh. Biến đặt tên `weights`,
    /// `scratch`... là biến thường.
    pub fn cell_of(&self, name: &str) -> Option<CellInfo> {
        self.vars.get(name).cloned()
    }

    /// Ô của tên làm gốc cho một member (`step.loss`, `scratch.buf`): env tường
    /// minh trước, quy ước tên sau.
    fn base_cell_of(&self, name: &str) -> Option<CellInfo> {
        if let Some(cell) = self.cell_of(name) {
            return Some(cell);
        }
        let kind = match name {
            "weights" => CellKind::Weights,
            "grads" => CellKind::Grads,
            "staging" => CellKind::Staging,
            "step" => CellKind::Step,
            "scratch" => CellKind::Scratch,
            _ => return None,
        };
        Some(CellInfo {
            region: kind.region(),
            kind,
        })
    }

    pub fn region_of(&self, name: &str) -> Option<Region> {
        self.cell_of(name).map(|c| c.region)
    }
}

/// Hạng của biểu thức trong môi trường cho trước. Kết quả biểu thức trong
/// một bước vào `step`; tên/member đã khai báo lấy vùng của ô gốc.
pub fn expr_region(env: &RegionEnv, expr: &Expr) -> Region {
    match &expr.kind {
        ExprKind::Name(name) => env.region_of(name).unwrap_or(Region::Step),
        ExprKind::Member { .. } => root_cell(env, expr)
            .map_or_else(|| expr_region(env, member_root(expr)), |cell| cell.region),
        ExprKind::Keep(inner) => {
            // `keep` tự thân không có hạng nguồn: nó chép sang vùng của ô đích
            // tại phép gán. Ở đây chỉ xuyên qua để giữ hạng của biểu thức con;
            // ngoại lệ hợp lệ của phép gán khác vùng được xử lý riêng ở `check_assign`.
            expr_region(env, inner)
        }
        // Literal không có vùng sống: trung tính với phép gán (không cần keep).
        _ if is_literal(expr) => Region::Session,
        _ => Region::Step,
    }
}

/// Literal, kể cả literal bị đảo dấu (`-1.0` là `Neg` của `1.0`).
fn is_literal(expr: &Expr) -> bool {
    match &expr.kind {
        ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Str(_) => true,
        ExprKind::Neg(inner) => is_literal(inner),
        _ => false,
    }
}

fn expr_label(expr: &Expr) -> String {
    match &expr.kind {
        ExprKind::Name(name) => format!("\"{name}\""),
        ExprKind::Member { base, member } => {
            format!("\"{}.{}\"", expr_label(base).trim_matches('"'), member.name)
        }
        ExprKind::Keep(inner) => expr_label(inner),
        _ => "\"<expression>\"".to_string(),
    }
}

fn is_keep(expr: &Expr) -> bool {
    matches!(expr.kind, ExprKind::Keep(_))
}

fn access_allowed(cell: CellKind, access: AccessKind, phase: AccessPhase) -> bool {
    use AccessKind::*;
    use CellKind::*;
    match phase {
        AccessPhase::AfterUpdate => match (cell, access) {
            (Weights, Read) | (Grads, Read) | (UserSession, Read) | (Step, Read) => true,
            // Ghi biến session người dùng ở after update chỉ qua keep ở tầng lệnh;
            // ô đích của phép lưu keep được tách riêng trong check_assign.
            (UserSession, Write) => true,
            (OptimizerState, _)
            | (Staging, _)
            | (Prompt, _)
            | (Output, _)
            | (SequencePages, _)
            | (KvCache, _)
            | (Scratch, _) => false,
            (_, Append) => false,
            _ => false,
        },
        AccessPhase::Infer => matches!(
            (cell, access),
            (Weights, Read) | (Step, Read | Write) | (Prompt, Read) | (Output | KvCache, Append)
        ),
        AccessPhase::TrainBody => !matches!(
            (cell, access),
            (Scratch, _)
                | (OptimizerState, _)
                | (Weights, Write)
                | (Staging, Write)
                | (Output, _)
                | (Prompt, _)
                | (SequencePages | KvCache, _)
        ),
    }
}

fn check_access(env: &RegionEnv, phase: AccessPhase, expr: &Expr, errors: &mut Vec<RegionError>) {
    check_access_kind(env, phase, expr, AccessKind::Read, errors);
}

fn check_access_kind(
    env: &RegionEnv,
    phase: AccessPhase,
    expr: &Expr,
    access: AccessKind,
    errors: &mut Vec<RegionError>,
) {
    let mut check_cell = |cell: Option<CellInfo>, name: &str, span: Span| {
        if let Some(cell) = cell
            && !access_allowed(cell.kind, access, phase)
        {
            errors.push(RegionError {
                kind: RegionErrorKind::ForbiddenAccess {
                    region: cell.region,
                    cell: cell.kind,
                    access,
                    label: format!("\"{name}\""),
                    phase,
                    what: "value accessed in forbidden region",
                },
                span,
            });
        }
    };
    match &expr.kind {
        ExprKind::Name(name) => check_cell(env.cell_of(name), name, expr.span),
        // `s.last` (token cuối) và `s.pos` (vị trí của nó) là đọc sạch, không
        // chạm trang của sequence. Member khác của sequence vẫn là truy cập
        // trang (U-0302).
        ExprKind::Member { base, member } => {
            let reads_token = matches!(member.name.as_str(), "last" | "pos")
                && access == AccessKind::Read
                && matches!(base.kind, ExprKind::Name(_))
                && root_cell(env, base).map(|c| c.kind) == Some(CellKind::SequencePages);
            if reads_token {
                return;
            }
            match &base.kind {
                ExprKind::Name(name) => check_cell(env.base_cell_of(name), name, base.span),
                _ => check_access_kind(env, phase, base, access, errors),
            }
        }
        ExprKind::Keep(inner) => check_access_kind(env, phase, inner, AccessKind::Read, errors),
        ExprKind::Neg(inner) => check_access_kind(env, phase, inner, access, errors),
        ExprKind::Binary { lhs, rhs, .. } => {
            check_access_kind(env, phase, lhs, access, errors);
            check_access_kind(env, phase, rhs, access, errors);
        }
        ExprKind::Call { callee, args } => {
            if phase == AccessPhase::Infer
                && let ExprKind::Name(name) = &callee.kind
                && is_train_only_call(name)
            {
                errors.push(RegionError {
                    kind: RegionErrorKind::TrainOnlyCall { name: name.clone() },
                    span: expr.span,
                });
            }
            check_access_kind(env, phase, callee, access, errors);
            for arg in args {
                // Trang sequence và KV-cache chỉ qua op của sequence (đối số lời gọi).
                if matches!(arg.kind, ExprKind::Name(_))
                    && matches!(
                        root_cell(env, arg).map(|c| c.kind),
                        Some(CellKind::SequencePages | CellKind::KvCache)
                    )
                    && access == AccessKind::Read
                {
                    continue;
                }
                check_access_kind(env, phase, arg, access, errors);
            }
        }
        ExprKind::Quantity { value, .. } | ExprKind::Named { value, .. } => {
            check_access_kind(env, phase, value, access, errors)
        }
        ExprKind::StructLit { fields, .. } => {
            for field in fields {
                if let Some(value) = &field.value {
                    check_access_kind(env, phase, value, access, errors);
                }
            }
        }
        _ => {}
    }
}

/// Lời gọi chỉ có nghĩa ở pha train: chạy gradient hoặc ghi checkpoint.
fn is_train_only_call(name: &str) -> bool {
    matches!(name, "backward" | "save_checkpoint")
}

fn target_region(env: &RegionEnv, target: &Expr) -> Region {
    expr_region(env, target)
}

fn root_cell(env: &RegionEnv, expr: &Expr) -> Option<CellInfo> {
    match &expr.kind {
        ExprKind::Name(name) => env.cell_of(name),
        ExprKind::Member { base, .. } => match &base.kind {
            ExprKind::Name(name) => env.base_cell_of(name),
            _ => root_cell(env, base),
        },
        ExprKind::Keep(inner) => root_cell(env, inner),
        _ => None,
    }
}

/// Biểu thức gốc của chuỗi member (`a.b.c` -> `a`).
fn member_root(expr: &Expr) -> &Expr {
    match &expr.kind {
        ExprKind::Member { base, .. } => member_root(base),
        _ => expr,
    }
}

fn check_assign(
    env: &RegionEnv,
    phase: AccessPhase,
    target: &Expr,
    value: &Expr,
    span: Span,
    errors: &mut Vec<RegionError>,
) {
    check_assign_mode(env, phase, target, value, span, AccessKind::Write, errors);
}

fn check_assign_mode(
    env: &RegionEnv,
    phase: AccessPhase,
    target: &Expr,
    value: &Expr,
    span: Span,
    mode: AccessKind,
    errors: &mut Vec<RegionError>,
) {
    check_assign_mode_inner(env, phase, target, value, span, mode, true, errors);
}

/// `check_value_access=false` dùng cho đích thứ hai trở đi của
/// AssignPair: giá trị chỉ được kiểm truy cập một lần cho cả
/// lệnh, lỗi StoreWithoutKeep vẫn báo riêng cho từng đích.
#[allow(clippy::too_many_arguments)]
fn check_assign_mode_inner(
    env: &RegionEnv,
    phase: AccessPhase,
    target: &Expr,
    value: &Expr,
    span: Span,
    mode: AccessKind,
    check_value_access: bool,
    errors: &mut Vec<RegionError>,
) {
    // Ghi biến session người dùng ở after update từ nguồn có vùng sống
    // thấp hơn chỉ qua keep — kiểm tại tầng lệnh; literal và nguồn
    // cùng Session không thoát vùng nên không đòi keep.
    if phase == AccessPhase::AfterUpdate
        && mode == AccessKind::Write
        && root_cell(env, target).map(|c| c.kind) == Some(CellKind::UserSession)
        && !is_keep(value)
        && !is_literal(value)
        && expr_region(env, value) < Region::Session
    {
        errors.push(RegionError {
            kind: RegionErrorKind::StoreWithoutKeep {
                source: expr_region(env, value),
                source_label: expr_label(value),
                target: Region::Session,
                target_label: expr_label(target),
            },
            span,
        });
        if check_value_access {
            check_access(env, phase, value, errors);
        }
        return;
    }
    // Đích là thao tác ghi/append, không phải thao tác đọc.
    check_access_kind(env, phase, target, mode, errors);
    if check_value_access {
        check_access(env, phase, value, errors);
    }
    // Ghi bị cấm vào ô Weights/Staging đã báo ForbiddenAccess cho đích này;
    // mỗi đích chỉ một lỗi nên không báo thêm StoreWithoutKeep.
    if let Some(cell) = root_cell(env, target)
        && matches!(cell.kind, CellKind::Weights | CellKind::Staging)
        && !access_allowed(cell.kind, mode, phase)
    {
        return;
    }
    let target_region = target_region(env, target);
    let source_region = expr_region(env, value);
    if !is_keep(value) && target_region > source_region {
        errors.push(RegionError {
            kind: RegionErrorKind::StoreWithoutKeep {
                source: source_region,
                source_label: expr_label(value),
                target: target_region,
                target_label: expr_label(target),
            },
            span,
        });
    }
}

fn append_call_parts<'e>(env: &RegionEnv, expr: &'e Expr) -> Option<(&'e Expr, &'e [Expr])> {
    // `tokens.append(v)`, `kv.append(k, v)`: base là ô đích (request), các đối
    // số là giá trị lưu. Chỉ KV-cache nhận nhiều giá trị.
    if let ExprKind::Call { callee, args } = &expr.kind
        && let ExprKind::Member { base, member } = &callee.kind
        && member.name == "append"
        && (args.len() == 1 || root_cell(env, base).map(|c| c.kind) == Some(CellKind::KvCache))
    {
        return Some((base, args));
    }
    None
}

fn check_expr_stmt(
    env: &RegionEnv,
    phase: AccessPhase,
    expr: &Expr,
    errors: &mut Vec<RegionError>,
) {
    if let Some((base, values)) = append_call_parts(env, expr) {
        for value in values {
            check_assign_mode(
                env,
                phase,
                base,
                value,
                expr.span,
                AccessKind::Append,
                errors,
            );
        }
    } else if is_load_checkpoint(expr) {
        // Nạp trọng số từ file là khởi tạo, không phải ghi ở pha.
    } else {
        check_access(env, phase, expr, errors);
    }
}

fn is_load_checkpoint(expr: &Expr) -> bool {
    let ExprKind::Call { callee, .. } = &expr.kind else {
        return false;
    };
    matches!(&callee.kind, ExprKind::Name(name) if name == "load_checkpoint")
}

fn check_type_bounds(ty: &TypeExpr, what: &str, errors: &mut Vec<RegionError>) {
    if let Some(dims) = &ty.dims {
        for dim in dims {
            if let Dim::Named { name, max, span } = dim
                && max.is_none()
            {
                errors.push(RegionError {
                    kind: RegionErrorKind::MissingBound {
                        label: format!("{} dimension {}", what, name.name),
                    },
                    span: *span,
                });
            }
        }
    }
}

fn check_port_bounds(stmt: &Stmt, errors: &mut Vec<RegionError>) {
    if let Stmt::Port { dir, name, ty, .. } = stmt {
        check_type_bounds(
            ty,
            &format!(
                "{} \"{}\"",
                if *dir == PortDir::Output {
                    "output"
                } else {
                    "input"
                },
                name.name
            ),
            errors,
        );
        if *dir == PortDir::Output {
            // Sức chứa hợp lệ: dims không rỗng và mọi chiều đều có cận
            // (Fixed, hoặc Named có max). Chỉ báo một lần ở mức sức chứa khi
            // dims trống/thiếu; chiều trần đã được check_type_bounds báo.
            let has_capacity = ty.dims.as_ref().is_some_and(|dims| {
                !dims.is_empty()
                    && dims
                        .iter()
                        .all(|d| matches!(d, Dim::Fixed { .. } | Dim::Named { max: Some(_), .. }))
            });
            let has_unbounded = ty.dims.as_ref().is_some_and(|dims| {
                dims.iter()
                    .any(|d| matches!(d, Dim::Named { max: None, .. }))
            });
            if !has_capacity && !has_unbounded {
                errors.push(RegionError {
                    kind: RegionErrorKind::MissingBound {
                        label: format!("output \"{}\"", name.name),
                    },
                    span: ty.span,
                });
            }
        }
    }
}

fn scan_stmts(env: &RegionEnv, phase: AccessPhase, stmts: &[Stmt], errors: &mut Vec<RegionError>) {
    for stmt in stmts {
        match stmt {
            Stmt::Field(field) => {
                if let Some(ty) = &field.ty {
                    check_type_bounds(ty, &format!("field \"{}\"", field.name.name), errors);
                }
                if let Some(value) = &field.value {
                    // Chỉ khởi tạo đọc nguồn có vùng thấp hơn mới là phép lưu cần `keep`;
                    // hằng/structliteral cấu hình không có vùng sống để thoát.
                    let is_storage_cell = matches!(
                        env.cell_of(&field.name.name).map(|c| c.kind),
                        Some(
                            CellKind::UserSession
                                | CellKind::Step
                                | CellKind::Prompt
                                | CellKind::Output
                                | CellKind::SequencePages
                        )
                    );
                    let is_storing = is_storage_cell
                        && !is_keep(value)
                        && env
                            .region_of(&field.name.name)
                            .map(|target| target > expr_region(env, value))
                            .unwrap_or(false)
                        && !is_literal(value)
                        && !matches!(value.kind, ExprKind::StructLit { .. });
                    if is_storing {
                        let target = Expr {
                            kind: ExprKind::Name(field.name.name.clone()),
                            span: field.span,
                        };
                        check_assign(env, phase, &target, value, field.span, errors);
                    } else {
                        check_access(env, phase, value, errors);
                    }
                }
            }
            // `r = kv.append(...)` không phải lỗi vùng: `typeck` báo câu lệnh không
            // có giá trị.
            Stmt::Assign { value, .. } if append_call_parts(env, value).is_some() => {}
            Stmt::Assign {
                target,
                value,
                span,
            } => check_assign(env, phase, target, value, *span, errors),
            Stmt::AssignPair {
                targets,
                value,
                span,
            } => {
                for (i, target) in targets.iter().enumerate() {
                    let target = Expr {
                        kind: ExprKind::Name(target.name.clone()),
                        span: target.span,
                    };
                    // Giá trị kiểm một lần (đích đầu); đích sau chỉ kiểm
                    // phần đích của chính nó.
                    check_assign_mode_inner(
                        env,
                        phase,
                        &target,
                        value,
                        *span,
                        AccessKind::Write,
                        i == 0,
                        errors,
                    );
                }
            }
            Stmt::Expr(expr) => check_expr_stmt(env, phase, expr, errors),
            Stmt::StopWhen { cond, .. } => check_access(env, phase, cond, errors),
            Stmt::Repeat { count, body, .. } => {
                check_access(env, phase, count, errors);
                scan_stmts(env, phase, body, errors);
            }
            Stmt::Sequence {
                name, from, body, ..
            } => {
                check_access(env, phase, from, errors);
                let mut inner = env.clone();
                inner.insert_cell(name.name.clone(), CellKind::SequencePages);
                for stmt in body {
                    if let Stmt::Field(field) = stmt
                        && crate::schema::is_kv_cache(field)
                    {
                        inner.insert_cell(field.name.name.clone(), CellKind::KvCache);
                    }
                }
                scan_stmts(&inner, phase, body, errors);
            }
            Stmt::After { body, .. } => {
                // `infer` không có bước cập nhật: `after` trong đó không nới luật.
                let phase = match phase {
                    AccessPhase::Infer => AccessPhase::Infer,
                    AccessPhase::TrainBody | AccessPhase::AfterUpdate => AccessPhase::AfterUpdate,
                };
                scan_stmts(env, phase, body, errors);
            }
            Stmt::Port { .. } => check_port_bounds(stmt, errors),
        }
    }
}

fn has_can_fail_true(stmts: &[Stmt]) -> bool {
    stmts.iter().any(|stmt| match stmt {
        // can_fail là field cấu hình không kiểu; field có kiểu là tensor,
        // không phải khai báo can_fail (xem `typed_field_cell`).
        Stmt::Field(field) => {
            field.ty.is_none()
                && field.name.name == "can_fail"
                && matches!(
                    field.value.as_ref().map(|v| &v.kind),
                    Some(ExprKind::Bool(true))
                )
        }
        _ => false,
    })
}

fn check_block_can_fail(label: &str, span: Span, body: &[Stmt], errors: &mut Vec<RegionError>) {
    // Mọi train/infer giữ bộ nhớ cả phiên (session/pool/weights),
    // nên can_fail là bắt buộc vô điều kiện và chỉ tính ở đỉnh khối.
    if !has_can_fail_true(body) {
        errors.push(RegionError {
            kind: RegionErrorKind::MissingCanFail {
                block_label: label.to_string(),
            },
            span,
        });
    }
}

/// Ô của một typed field ở đỉnh khối `train`/`infer`: có initializer là
/// biến session người dùng; không initializer mà trùng tên field của dataset
/// khối `train` tham chiếu là `Staging`; còn lại là `Weights`. Field không
/// kiểu (cấu hình như `memory`, `can_fail`, `epochs`) không có ô.
fn typed_field_cell(field: &crate::ast::Field, staging: &[&str]) -> Option<CellKind> {
    field.ty.as_ref()?;
    Some(if field.value.is_some() {
        CellKind::UserSession
    } else if staging.contains(&field.name.name.as_str()) {
        CellKind::Staging
    } else {
        CellKind::Weights
    })
}

/// Kiểm cả chương trình ở mức tối thiểu và thu mọi lỗi vùng.
///
/// Môi trường biến suy: typed field ở đỉnh khối xếp ô theo
/// `typed_field_cell`, cổng của `infer` vào `request`; tên gốc
/// `step`/`scratch` được nhận diện như trong các fixture. Chương trình không
/// có `train`/`infer` cho kết quả rỗng, không tự báo lỗi.
pub fn check_program_regions(program: &Program) -> Vec<RegionError> {
    let mut errors = Vec::new();
    let dataset_fields: HashMap<&str, Vec<&str>> = program
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Dataset(dataset) => Some((
                dataset.name.name.as_str(),
                dataset
                    .fields
                    .iter()
                    .map(|f| f.name.name.as_str())
                    .collect(),
            )),
            _ => None,
        })
        .collect();
    for item in &program.items {
        match item {
            Item::Train(train) => {
                let staging = dataset_fields
                    .get(train.data.name.as_str())
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                let mut env = RegionEnv::new();
                for stmt in &train.body {
                    match stmt {
                        Stmt::Field(field) => {
                            if let Some(kind) = typed_field_cell(field, staging) {
                                env.insert_cell(field.name.name.clone(), kind);
                            }
                        }
                        // `input` của train là dữ liệu chỉ đọc, như field dataset.
                        Stmt::Port { name, .. } => {
                            env.insert_cell(name.name.clone(), CellKind::Staging);
                        }
                        _ => {}
                    }
                }
                scan_stmts(&env, AccessPhase::TrainBody, &train.body, &mut errors);
                check_block_can_fail(
                    &format!("train \"{}\"", train.model.name),
                    train.span,
                    &train.body,
                    &mut errors,
                );
            }
            Item::Infer(infer) => {
                let mut env = RegionEnv::new();
                for stmt in &infer.body {
                    match stmt {
                        Stmt::Port { dir, name, .. } => {
                            env.insert_cell(
                                name.name.clone(),
                                if *dir == PortDir::Output {
                                    CellKind::Output
                                } else {
                                    CellKind::Prompt
                                },
                            );
                        }
                        Stmt::Field(field) => {
                            if let Some(kind) = typed_field_cell(field, &[]) {
                                env.insert_cell(field.name.name.clone(), kind);
                            }
                        }
                        Stmt::Sequence { name, .. } => {
                            env.insert_cell(name.name.clone(), CellKind::SequencePages);
                        }
                        _ => {}
                    }
                }
                scan_stmts(&env, AccessPhase::Infer, &infer.body, &mut errors);
                check_block_can_fail(
                    &format!("infer \"{}\"", infer.model.name),
                    infer.span,
                    &infer.body,
                    &mut errors,
                );
            }
            Item::Dataset(dataset) => {
                for field in &dataset.fields {
                    if let Some(ty) = &field.ty {
                        check_type_bounds(
                            ty,
                            &format!("dataset field \"{}\"", field.name.name),
                            &mut errors,
                        );
                    }
                }
            }
            Item::Memory(_) | Item::Enum(_) | Item::Optimizer(_) => {}
        }
    }
    errors
}

/// Kiểm một phép gán đơn lẻ (API cho planner/typeck sau này tái dùng).
pub fn check_store(
    env: &RegionEnv,
    phase: AccessPhase,
    target: &Expr,
    value: &Expr,
    span: Span,
) -> RegionResult<()> {
    let mut errors = Vec::new();
    check_assign(env, phase, target, value, span, &mut errors);
    if let Some(first) = errors.into_iter().next() {
        Err(first)
    } else {
        Ok(())
    }
}

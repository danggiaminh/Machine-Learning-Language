//! AST của mll. Chỉ dữ liệu, không logic ngoài `span()`.
//!
//! Chỉ phủ các cấu trúc: `dataset`,
//! `train ... on ...`, `infer`, và khai báo cấu hình `memory`, `enum`,
//! `optimizer`.
use crate::lexer::Span;

/// Toàn bộ chương trình: dãy khai báo cấp cao nhất.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub items: Vec<Item>,
}

impl Item {
    pub fn span(&self) -> Span {
        match self {
            Item::Dataset(d) => d.span,
            Item::Train(d) => d.span,
            Item::Infer(d) => d.span,
            Item::Memory(d) => d.span,
            Item::Enum(d) => d.span,
            Item::Optimizer(d) => d.span,
        }
    }
}

/// Khai báo cấp cao nhất.
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    Dataset(DatasetDecl),
    Train(TrainDecl),
    Infer(InferDecl),
    /// `memory TrainMemory { ... }`.
    Memory(MemoryDecl),
    /// `enum OverBudget { ... }`.
    Enum(EnumDecl),
    /// `optimizer Adam { ... }`.
    Optimizer(OptimizerDecl),
}

/// `memory Tên { decl_field* }`.
#[derive(Debug, Clone, PartialEq)]
pub struct MemoryDecl {
    pub name: Ident,
    pub fields: Vec<DeclField>,
    pub span: Span,
}

/// `enum Tên { tên* }`, mỗi dòng một thành viên, theo thứ tự nguồn.
#[derive(Debug, Clone, PartialEq)]
pub struct EnumDecl {
    pub name: Ident,
    pub members: Vec<Ident>,
    pub span: Span,
}

/// `optimizer Tên { decl_field* state_decl* }`.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizerDecl {
    pub name: Ident,
    pub fields: Vec<DeclField>,
    pub states: Vec<StateDecl>,
    pub span: Span,
}

/// `tên: Kiểu (= expr)?` trong `memory`/`optimizer`; `default` None là field bắt buộc.
#[derive(Debug, Clone, PartialEq)]
pub struct DeclField {
    pub name: Ident,
    pub ty: DeclType,
    pub default: Option<Expr>,
    pub span: Span,
}

/// Kiểu của một `DeclField`.
#[derive(Debug, Clone, PartialEq)]
pub enum DeclType {
    /// Dtype vô hướng: `f32`, `bool`, ...
    DType(Ident),
    /// `bytes`: literal kích thước `256 B`, `1 GiB`.
    Bytes(Span),
    /// `u32`.
    U32(Span),
    /// `str`.
    Str(Span),
    /// Tên một `enum`.
    Enum(Ident),
}

/// `state tên: like param (= expr)?`.
#[derive(Debug, Clone, PartialEq)]
pub struct StateDecl {
    pub name: Ident,
    pub init: Option<Expr>,
    pub span: Span,
}

/// Tên định danh kèm vị trí.
#[derive(Debug, Clone, PartialEq)]
pub struct Ident {
    pub name: String,
    pub span: Span,
}

/// `dataset Corpus { ... }`.
#[derive(Debug, Clone, PartialEq)]
pub struct DatasetDecl {
    pub name: Ident,
    pub fields: Vec<Field>,
    pub span: Span,
}

/// `train TinyLM on Corpus { ... }`.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainDecl {
    pub model: Ident,
    pub data: Ident,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// `infer TinyLM { ... }`.
#[derive(Debug, Clone, PartialEq)]
pub struct InferDecl {
    pub model: Ident,
    pub body: Vec<Stmt>,
    pub span: Span,
}

/// Ba dạng: `tên: kiểu` (ty Some, value None); `tên: kiểu = giá trị` (cả hai);
/// `tên: giá trị` (ty None, value Some).
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub name: Ident,
    pub ty: Option<TypeExpr>,
    pub value: Option<Expr>,
    pub span: Span,
}

/// Hướng cổng của khối `infer`; khối `train` chỉ có `input`.
#[derive(Debug, Clone, PartialEq)]
pub enum PortDir {
    Input,
    Output,
}

/// Câu lệnh trong thân `train`, `infer` và các khối lồng.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// `epochs: 1`; `best_loss: f32[] = 1000.0`; `next: i64[] = ...`.
    Field(Field),
    /// `input prompt: i64[seq <= 512]` của `infer`, hay `input x: f32[32, 3]` của
    /// `train`: dữ liệu mà optimizer không sửa.
    Port {
        dir: PortDir,
        name: Ident,
        ty: TypeExpr,
        span: Span,
    },
    /// `best_loss = keep min(...)`.
    Assign {
        target: Expr,
        value: Expr,
        span: Span,
    },
    /// `(values, indices) = topk(x, 2)`: gán cặp đích từ một biểu thức đa
    /// đầu ra (hiện chỉ `topk` dùng; parser sinh đúng 2 đích).
    AssignPair {
        targets: Vec<Ident>,
        value: Expr,
        span: Span,
    },
    /// Biểu thức đứng một mình: `tokens.append(keep next)`.
    Expr(Expr),
    /// `stop when next == TinyLM.eos`.
    StopWhen { cond: Expr, span: Span },
    /// `repeat 1536 times { ... }`.
    Repeat {
        count: Expr,
        body: Vec<Stmt>,
        span: Span,
    },
    /// `sequence s from prompt { ... }`.
    Sequence {
        name: Ident,
        from: Expr,
        body: Vec<Stmt>,
        span: Span,
    },
    /// `after update { ... }`.
    After {
        event: Ident,
        body: Vec<Stmt>,
        span: Span,
    },
}

impl Stmt {
    pub fn span(&self) -> Span {
        match self {
            Stmt::Field(f) => f.span,
            Stmt::Expr(e) => e.span,
            Stmt::Port { span, .. }
            | Stmt::Assign { span, .. }
            | Stmt::AssignPair { span, .. }
            | Stmt::StopWhen { span, .. }
            | Stmt::Repeat { span, .. }
            | Stmt::Sequence { span, .. }
            | Stmt::After { span, .. } => *span,
        }
    }
}

/// `f32` (không có ngoặc) khác `f32[]` (ngoặc rỗng, tensor 0 chiều):
/// dims None khác Some(vec![]).
#[derive(Debug, Clone, PartialEq)]
pub struct TypeExpr {
    pub dtype: Ident,
    pub dims: Option<Vec<Dim>>,
    pub span: Span,
}

/// Một chiều trong `[...]` của kiểu tensor.
#[derive(Debug, Clone, PartialEq)]
pub enum Dim {
    /// Chiều cố định: `8` trong `f32[8, 512, 32000]`.
    Fixed { value: u64, span: Span },
    /// Chiều có tên: `seq <= 512`; max None khi không có cận.
    Named {
        name: Ident,
        max: Option<u64>,
        span: Span,
    },
}

/// Biểu thức kèm vị trí.
#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

/// Các dạng biểu thức.
#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    Int(u64),
    Float(f64),
    Str(String),
    Bool(bool),
    Name(String),
    /// `TinyLM.eos`, `step.loss`.
    Member {
        base: Box<Expr>,
        member: Ident,
    },
    /// `min(best_loss, step.loss)`.
    Call {
        callee: Box<Expr>,
        args: Vec<Expr>,
    },
    /// `keep next`.
    Keep(Box<Expr>),
    /// `4 GiB`, `512 KiB`.
    Quantity {
        value: Box<Expr>,
        unit: Ident,
    },
    /// `Adam { lr: 0.0003 }`.
    StructLit {
        name: Ident,
        fields: Vec<Field>,
    },
    /// `next == TinyLM.eos`.
    Binary {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    /// `-x`: unary chỉ có một dạng `Neg`; không có literal âm.
    Neg(Box<Expr>),
    /// Đối số có tên của lời gọi: `every: 100`. Chỉ parser của `save_checkpoint` tạo ra.
    Named {
        name: Ident,
        value: Box<Expr>,
    },
}

/// Toán tử hai ngôi: so sánh, số học từng phần tử và matmul (`@`).
#[derive(Debug, Clone, PartialEq)]
pub enum BinOp {
    Eq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    /// `a + b` (`sum`). Ngữ nghĩa dtype thuộc type checker.
    Add,
    /// `a - b` (`sum`).
    Sub,
    /// `a * b` (`term`): luôn nhân từng phần tử, không bao giờ là matmul.
    Mul,
    /// `a / b` (`term`).
    Div,
    /// `a @ b`, matmul 2-D (`term`, cùng bậc với `*` và `/`).
    MatMul,
}

//! Type checker cho mll.
//!
//! Lớp kiểu trên AST: `TensorType` gồm dtype và shape tĩnh; kiểm các phép số
//! học hai ngôi, `@`, `Neg`, literal vô hướng, chữ ký mọi op gọi trong biểu
//! thức (`infer_call`) và các lời gọi câu lệnh (`check_statement_call`).
//!
//! Quy tắc cốt lõi:
//! - Không ép kiểu ngầm. Hai toán hạng cùng vai của một op số học tensor phải
//!   cùng dtype; đầu ra cùng dtype đó. Cặp dtype khác nhau bị từ chối kể cả
//!   khi có thể nâng dtype (ví dụ f32 + bf16).
//! - Không tự nâng dtype: div trên integer bị từ chối; sub/div
//!   trên bool bị từ chối; `sum` trên i32/i8/bool bị từ chối vì tổng của chúng cần
//!   đầu ra lên i64, khác với dtype nguồn. Người dùng phải `cast` tường minh.
//! - Shape kết quả của phép hai ngôi từng phần tử là broadcast căn phải.
//!   Chiều động có tên hiện chưa có cơ chế suy luận/đẳng thức giữa
//!   các chiều, nên chỉ chấp nhận khi hai tên chiều và cận trên khớp nhau
//!   hoặc một phía là miền động; không tự suy ra equality giữa hai tên khác
//!   nhau.
//! - `a @ b` (`BinOp::MatMul`) là matmul 2-D, không broadcast: hai
//!   toán hạng là tensor 2-D cùng dtype float, `a.shape[1] == b.shape[0]`,
//!   kết quả `[a.shape[0], b.shape[1]]` (xem `check_matmul_types`). `a * b`
//!   luôn là nhân từng phần tử.
//! - Literal nguyên đứng một mình, kể cả literal âm như `-5`, mang kiểu i64
//!   scalar và phải nằm trong miền i64; literal float (kể cả âm) mang f32.
//! - Tham số vô hướng số thực giữ dạng `double` ở miền kernel,
//!   không quyết định dtype đầu ra. Hằng biên dịch ngoài miền của kiểu tính
//!   float báo lỗi U lúc biên dịch: hữu hạn nhưng vượt FLT_MAX.
//!   ±inf và NaN từ literal không thể xuất hiện qua cú pháp hiện tại, nhưng
//!   API vẫn bảo toàn quy tắc: chỉ chặn giá trị hữu hạn vượt FLT_MAX.
//!
//! - Luật của các op mà CLI hạ được nằm ở `infer_call`; `check_program`
//!   kiểm cả chương trình theo thứ tự nguồn, mỗi khối `train`/`infer` một
//!   môi trường, và gán kiểu "không biết" cho đích sau lỗi để không sinh
//!   lỗi dây chuyền.
//!
//! Lỗi dùng các mã U-02xx đã đăng ký trong `crate::codes`; mọi phân
//! loại đều là compile-time, responsibility = User.

use crate::ast::{BinOp, Dim, Expr, ExprKind, Field, Ident, Item, Program, Stmt, TypeExpr};
use crate::diag::{Diagnostic, Phase, Prefix, Responsibility};
use crate::dtype::DType;
use crate::lexer::Span;
use crate::schema::{KvCacheCfg, is_kv_cache, kv_cache};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Mã U đã đăng ký của type checker trong bảng duy nhất `crate::codes`.
pub const TYPE_DTYPE_MISMATCH_NUMBER: u16 = crate::codes::consts::U_0201.number();
/// Mã U đã đăng ký cho tổ hợp op/dtype bị cấm vì cần nâng dtype.
pub const TYPE_UNSUPPORTED_COMBINATION_NUMBER: u16 = crate::codes::consts::U_0202.number();
/// Mã U đã đăng ký cho lỗi shape/broadcast.
pub const TYPE_SHAPE_NUMBER: u16 = crate::codes::consts::U_0203.number();
/// Mã U đã đăng ký cho hằng vô hướng ngoài miền.
pub const TYPE_SCALAR_RANGE_NUMBER: u16 = crate::codes::consts::U_0204.number();
/// Mã U đã đăng ký cho tên chưa khai báo/thiếu chữ ký.
pub const TYPE_NAME_NUMBER: u16 = crate::codes::consts::U_0205.number();

/// Một chiều của shape tĩnh trong type checker.
///
/// `Static(n)` là kích thước cố định đã biết. `Dynamic(name, bound)` giữ
/// tên chiều động và cận trên tùy chọn từ cú pháp `name <= bound` hoặc
/// `name` thuần. Type checker hiện không có bộ giải ràng buộc chiều, nên
/// chỉ coi hai chiều động là tương thích khi tên và bound khớp nhau.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DimType {
    Static(u64),
    Dynamic { name: String, bound: Option<u64> },
}

impl DimType {
    pub fn static_dim(n: u64) -> Self {
        DimType::Static(n)
    }

    pub fn is_one(&self) -> bool {
        matches!(self, DimType::Static(1))
    }

    /// Hai chiều có thể broadcast cùng một vị trí không? Chỉ dùng cho kiểm
    /// tính tương thích; kết quả shape dùng `broadcast_dim` để chọn chiều.
    fn compatible(&self, other: &Self) -> bool {
        match (self, other) {
            (DimType::Static(a), DimType::Static(b)) => a == b || *a == 1 || *b == 1,
            (DimType::Static(1), _) | (_, DimType::Static(1)) => true,
            (DimType::Static(_), DimType::Dynamic { .. })
            | (DimType::Dynamic { .. }, DimType::Static(_)) => false,
            (DimType::Dynamic { name: a, bound: ab }, DimType::Dynamic { name: b, bound: bb }) => {
                a == b && ab == bb
            }
        }
    }

    fn broadcast(self, other: Self, span: Span) -> Result<Self, TypeError> {
        if !self.compatible(&other) {
            return Err(TypeError::shape(span, "incompatible broadcast dimensions"));
        }
        Ok(match (self, other) {
            (DimType::Static(1), b) => b,
            (a, DimType::Static(1)) => a,
            (a, _) => a,
        })
    }
}

/// Kiểu tensor tối thiểu: dtype + shape tĩnh (có thể có chiều động).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorType {
    pub dtype: DType,
    pub shape: Vec<DimType>,
}

impl TensorType {
    pub fn new(dtype: DType, shape: Vec<DimType>) -> Self {
        TensorType { dtype, shape }
    }

    pub fn scalar(dtype: DType) -> Self {
        TensorType {
            dtype,
            shape: Vec::new(),
        }
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }
}

impl fmt::Display for TensorType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.dtype.name())?;
        if !self.shape.is_empty() {
            write!(f, "[")?;
            for (i, d) in self.shape.iter().enumerate() {
                if i > 0 {
                    write!(f, ", ")?;
                }
                match d {
                    DimType::Static(n) => write!(f, "{n}")?,
                    DimType::Dynamic {
                        name,
                        bound: Some(b),
                    } => write!(f, "{name} <= {b}")?,
                    DimType::Dynamic { name, bound: None } => write!(f, "{name}")?,
                }
            }
            write!(f, "]")?;
        }
        Ok(())
    }
}

/// Hằng ngoài miền theo dạng literal: nguyên in đủ chữ số (không làm tròn qua f64), thực in
/// như `f64`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ScalarValue {
    Int(i128),
    Float(f64),
}

impl fmt::Display for ScalarValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Int(v) => write!(f, "{v}"),
            Self::Float(v) => write!(f, "{v}"),
        }
    }
}

/// Lỗi type checker. Tất cả đều là lỗi biên dịch của người dùng (U).
#[derive(Debug, Clone, PartialEq)]
pub struct TypeError {
    pub kind: TypeErrorKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeErrorKind {
    DtypeMismatch {
        expected: DType,
        found: DType,
    },
    ScalarLiteralMismatch {
        literal_dtype: DType,
        target: DType,
    },
    UnsupportedCombination {
        op: &'static str,
        dtype: DType,
    },
    ShapeMismatch {
        message: String,
    },
    ScalarOutOfRange {
        value: ScalarValue,
    },
    UnknownName {
        name: String,
    },
    Arity {
        expected: usize,
        found: usize,
    },
    /// Dạng biểu thức hợp lệ về cú pháp nhưng chưa có schema
    /// (Member/StructLit/Quantity/Str); tách khỏi UnknownName (m6).
    UnsupportedExpression,
    /// Lời gọi chỉ hợp lệ ở dạng câu lệnh (`is_statement_call`) đứng ở vị
    /// trí biểu thức; `name` là tên callee.
    StatementCall {
        name: String,
    },
    /// Đích của `cast` không phải một tên (chuỗi, số, biểu thức); tên lạ vẫn
    /// là `UnknownName`. Span là span của đối số đích.
    InvalidCastTarget,
    /// Đối số `k` của `topk` không phải literal nguyên không âm; span là
    /// span của đối số `k`.
    InvalidTopkK,
    /// Đối số từ thứ hai của `save_checkpoint`/`load_checkpoint` không phải
    /// tên tensor (`name` là `None`), hoặc là tên đã có trong danh sách.
    CheckpointListName {
        name: Option<String>,
    },
    /// Đối số có tên của `save_checkpoint` sai (tên lạ, lặp lại, giá trị không
    /// phải số bước), hoặc `load_checkpoint` nhận đối số có tên (U-0206).
    CheckpointOption {
        message: String,
    },
    /// Tên của một `KvCache` đã được dùng, hoặc cache đứng ở chỗ cần tensor và
    /// ngược lại.
    KvCacheUse {
        message: String,
    },
    /// Tensor hay cổng khai lần thứ hai ở đỉnh một khối (U-0206).
    DuplicateName {
        name: String,
    },
}

impl TypeError {
    fn dtype_mismatch(span: Span, expected: DType, found: DType) -> Self {
        TypeError {
            kind: TypeErrorKind::DtypeMismatch { expected, found },
            span,
        }
    }

    fn unsupported(span: Span, op: &'static str, dtype: DType) -> Self {
        TypeError {
            kind: TypeErrorKind::UnsupportedCombination { op, dtype },
            span,
        }
    }

    fn shape(span: Span, message: &str) -> Self {
        TypeError {
            kind: TypeErrorKind::ShapeMismatch {
                message: message.to_string(),
            },
            span,
        }
    }

    fn scalar_range(span: Span, value: ScalarValue) -> Self {
        TypeError {
            kind: TypeErrorKind::ScalarOutOfRange { value },
            span,
        }
    }

    fn unknown_name(span: Span, name: &str) -> Self {
        TypeError {
            kind: TypeErrorKind::UnknownName {
                name: name.to_string(),
            },
            span,
        }
    }

    fn kv_cache_use(span: Span, message: String) -> Self {
        TypeError {
            kind: TypeErrorKind::KvCacheUse { message },
            span,
        }
    }

    fn unsupported_expression(span: Span) -> Self {
        TypeError {
            kind: TypeErrorKind::UnsupportedExpression,
            span,
        }
    }

    pub fn number(&self) -> u16 {
        match self.kind {
            TypeErrorKind::DtypeMismatch { .. } | TypeErrorKind::ScalarLiteralMismatch { .. } => {
                TYPE_DTYPE_MISMATCH_NUMBER
            }
            TypeErrorKind::UnsupportedCombination { .. } => TYPE_UNSUPPORTED_COMBINATION_NUMBER,
            TypeErrorKind::ShapeMismatch { .. } => TYPE_SHAPE_NUMBER,
            TypeErrorKind::ScalarOutOfRange { .. } => TYPE_SCALAR_RANGE_NUMBER,
            TypeErrorKind::UnknownName { .. }
            | TypeErrorKind::Arity { .. }
            | TypeErrorKind::UnsupportedExpression
            | TypeErrorKind::StatementCall { .. }
            | TypeErrorKind::InvalidCastTarget
            | TypeErrorKind::InvalidTopkK
            | TypeErrorKind::CheckpointListName { .. }
            | TypeErrorKind::KvCacheUse { .. } => TYPE_NAME_NUMBER,
            TypeErrorKind::DuplicateName { .. } | TypeErrorKind::CheckpointOption { .. } => {
                crate::codes::consts::U_0206.number()
            }
        }
    }

    pub fn headline(&self) -> String {
        match &self.kind {
            TypeErrorKind::DtypeMismatch { expected, found } => {
                format!(
                    "dtype mismatch: expected {}, found {}",
                    expected.name(),
                    found.name()
                )
            }
            TypeErrorKind::ScalarLiteralMismatch {
                literal_dtype,
                target,
            } => format!(
                "scalar literal dtype {} is incompatible with target {}",
                literal_dtype.name(),
                target.name()
            ),
            TypeErrorKind::UnsupportedCombination { op, dtype } => {
                format!("unsupported combination: {op} on {}", dtype.name())
            }
            TypeErrorKind::ShapeMismatch { message } => format!("shape mismatch: {message}"),
            TypeErrorKind::ScalarOutOfRange { value } => {
                format!("scalar constant out of range for the compute type: {value}")
            }
            TypeErrorKind::UnknownName { name } => format!("unknown name `{name}`"),
            TypeErrorKind::UnsupportedExpression => {
                "unsupported expression form in type checker".to_string()
            }
            TypeErrorKind::DuplicateName { name } => {
                format!("`{name}` is declared more than once in this block")
            }
            TypeErrorKind::StatementCall { name } => {
                format!("`{name}(...)` is a statement and has no value")
            }
            TypeErrorKind::InvalidCastTarget => {
                "cast target must be a dtype name (f64, f32, bf16, f16, i64, i32, i8, bool)"
                    .to_string()
            }
            TypeErrorKind::InvalidTopkK => {
                "topk k must be a non-negative integer literal".to_string()
            }
            TypeErrorKind::Arity { expected, found } => {
                format!("wrong number of arguments: expected {expected}, found {found}")
            }
            TypeErrorKind::CheckpointListName { name: Some(name) } => {
                format!("tensor `{name}` appears twice in the checkpoint name list")
            }
            TypeErrorKind::CheckpointListName { name: None } => {
                "checkpoint name list entries must be tensor names".to_string()
            }
            TypeErrorKind::KvCacheUse { message } | TypeErrorKind::CheckpointOption { message } => {
                message.clone()
            }
        }
    }

    pub fn diagnostic(&self) -> Diagnostic {
        let number = self.number();
        let code = crate::diag::Code::new(Prefix::U, number)
            .expect("type checker error numbers are within 0..=9999");
        Diagnostic::new(code, Responsibility::User, Phase::Compile, self.headline())
            .with_field("span", format!("{}:{}", self.span.line, self.span.col))
    }
}

pub type TypeResult<T> = Result<T, TypeError>;

fn is_float_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::F64 | DType::F32 | DType::BF16 | DType::F16)
}

#[allow(dead_code)]
fn is_integer_dtype(dtype: DType) -> bool {
    matches!(dtype, DType::I64 | DType::I32 | DType::I8)
}

fn require_same_dtype(
    span: Span,
    expected: DType,
    found: DType,
    message_op: &'static str,
) -> TypeResult<()> {
    if expected == found {
        Ok(())
    } else {
        let _ = message_op;
        Err(TypeError::dtype_mismatch(span, expected, found))
    }
}

/// Kiểm miền hằng vô hướng số thực cho kiểu tính float.
///
/// Chỉ chặn giá trị hữu hạn có trị tuyệt đối lớn hơn `f32::MAX` khi dtype
/// đích dùng kiểu tính float. f64 nhận mọi giá trị hữu hạn của `f64`.
/// ±inf/NaN hợp lệ ở miền kernel và không bị chặn tại đây.
pub fn check_float_scalar_constant(span: Span, value: f64, dtype: DType) -> TypeResult<()> {
    if dtype == DType::F64 {
        return Ok(());
    }
    if is_float_dtype(dtype) && value.is_finite() && value.abs() > f64::from(f32::MAX) {
        return Err(TypeError::scalar_range(span, ScalarValue::Float(value)));
    }
    Ok(())
}

/// Broadcast hai shape (căn phải).
pub fn broadcast_shapes(a: &[DimType], b: &[DimType], span: Span) -> TypeResult<Vec<DimType>> {
    let ndim = a.len().max(b.len());
    let mut out = Vec::with_capacity(ndim);
    for i in 0..ndim {
        let da = dim_at(a, ndim, i);
        let db = dim_at(b, ndim, i);
        out.push(match (da, db) {
            (Some(x), Some(y)) => x.broadcast(y, span)?,
            (Some(x), None) => x,
            (None, Some(y)) => y,
            (None, None) => unreachable!("ndim from max of the two lengths"),
        });
    }
    Ok(out)
}

fn dim_at(shape: &[DimType], ndim: usize, i: usize) -> Option<DimType> {
    let offset = ndim - shape.len();
    if i < offset {
        None
    } else {
        shape.get(i - offset).cloned()
    }
}

/// Ký hiệu op cho diagnostic.
fn bin_op_name(op: &BinOp) -> &'static str {
    match op {
        BinOp::Add => "add",
        BinOp::Sub => "sub",
        BinOp::Mul => "mul",
        BinOp::Div => "div",
        BinOp::Eq => "eq",
        BinOp::NotEq => "ne",
        BinOp::Lt => "lt",
        BinOp::Le => "le",
        BinOp::Gt => "gt",
        BinOp::Ge => "ge",
        BinOp::MatMul => "matmul",
    }
}

/// Luật kiểu của `a @ b` (`BinOp::MatMul`): matmul 2-D, không
/// broadcast, không có đường literal vô hướng.
///
/// Thứ tự kiểm, lỗi đầu tiên thắng:
/// 1. Hai toán hạng đều là tensor 2-D. Scalar hay literal (0 chiều) là
///    `ShapeMismatch` (U-0203).
/// 2. Cùng dtype; lệch là `DtypeMismatch` (U-0201), không nâng kiểu.
/// 3. Dtype thuộc họ float (f64/f32/bf16/f16); nguyên/bool là
///    `UnsupportedCombination { op: "matmul" }` (U-0202), khớp `matmul.h`
///    trả `MLL_E_UNSUPPORTED` cho nguyên/bool.
/// 4. `a.shape[1] == b.shape[0]` theo đẳng thức `DimType`: chiều tĩnh bằng
///    nhau, chiều động cùng tên và cùng cận. Không broadcast chiều 1, không
///    suy đẳng thức giữa hai tên khác nhau. Lệch là `ShapeMismatch` (U-0203).
///
/// Kết quả `[a.shape[0], b.shape[1]]`, cùng dtype với toán hạng.
fn check_matmul_types(span: Span, lhs: &TensorType, rhs: &TensorType) -> TypeResult<TensorType> {
    if lhs.ndim() != 2 || rhs.ndim() != 2 {
        return Err(TypeError::shape(
            span,
            &format!("matmul operands must be 2-D tensors, found {lhs} @ {rhs}"),
        ));
    }
    if lhs.dtype != rhs.dtype {
        return Err(TypeError::dtype_mismatch(span, lhs.dtype, rhs.dtype));
    }
    if !is_float_dtype(lhs.dtype) {
        return Err(TypeError::unsupported(
            span,
            bin_op_name(&BinOp::MatMul),
            lhs.dtype,
        ));
    }
    if lhs.shape[1] != rhs.shape[0] {
        return Err(TypeError::shape(
            span,
            &format!("matmul inner dimensions differ, found {lhs} @ {rhs}"),
        ));
    }
    Ok(TensorType::new(
        lhs.dtype,
        vec![lhs.shape[0].clone(), rhs.shape[1].clone()],
    ))
}

fn check_binary_dtype(span: Span, inner_dtype: DType, op: &BinOp) -> TypeResult<()> {
    match (inner_dtype, op) {
        // Tổ hợp cần nâng dtype hoặc không có nghĩa: mll từ chối.
        (_, BinOp::Div) if matches!(inner_dtype, DType::I64 | DType::I32 | DType::I8) => {
            Err(TypeError::unsupported(span, bin_op_name(op), inner_dtype))
        }
        (DType::Bool, BinOp::Sub | BinOp::Div) => {
            Err(TypeError::unsupported(span, bin_op_name(op), inner_dtype))
        }
        _ => Ok(()),
    }
}

fn integer_range(dtype: DType) -> Option<(i128, i128)> {
    match dtype {
        DType::I64 => Some((i64::MIN as i128, i64::MAX as i128)),
        DType::I32 => Some((i32::MIN as i128, i32::MAX as i128)),
        DType::I8 => Some((i8::MIN as i128, i8::MAX as i128)),
        _ => None,
    }
}

fn unsupported_scalar(span: Span, literal_dtype: DType, target: DType) -> TypeError {
    TypeError {
        kind: TypeErrorKind::ScalarLiteralMismatch {
            literal_dtype,
            target,
        },
        span,
    }
}

/// Kiểm một literal vô hướng theo dtype ngữ cảnh đã biết.
///
/// Đây là lớp kiểm tối thiểu: literal nguyên phải vừa miền nguyên đích;
/// literal float chỉ vào dtype float và bị kiểm miền f32-kind như trước; mọi
/// literal số vào bool bị từ chối thay vì âm thầm ép kiểu.
fn check_scalar_literal_for_target(
    span: Span,
    value: ScalarLiteral,
    target: DType,
) -> TypeResult<()> {
    match value {
        ScalarLiteral::Int(v) => {
            let Some((lo, hi)) = integer_range(target) else {
                return Err(unsupported_scalar(span, DType::I64, target));
            };
            let v = v as i128;
            if v < lo || v > hi {
                return Err(TypeError::scalar_range(span, ScalarValue::Int(v)));
            }
            Ok(())
        }
        ScalarLiteral::NegInt(v) => {
            let Some((lo, hi)) = integer_range(target) else {
                return Err(unsupported_scalar(span, DType::I64, target));
            };
            let v = -(v as i128);
            if v < lo || v > hi {
                return Err(TypeError::scalar_range(span, ScalarValue::Int(v)));
            }
            Ok(())
        }
        ScalarLiteral::Float(v) => {
            if !is_float_dtype(target) {
                return Err(unsupported_scalar(span, DType::F32, target));
            }
            check_float_scalar_constant(span, v, target)
        }
    }
}

#[derive(Clone, Copy)]
enum ScalarLiteral {
    Int(u64),
    NegInt(u64),
    Float(f64),
}

fn scalar_literal(expr: &Expr) -> Option<ScalarLiteral> {
    match &expr.kind {
        ExprKind::Keep(inner) => scalar_literal(inner),
        ExprKind::Int(v) => Some(ScalarLiteral::Int(*v)),
        ExprKind::Float(v) => Some(ScalarLiteral::Float(*v)),
        // Đệ quy qua mọi lớp Neg/Keep: Neg(Neg(Float(big))) và
        // Neg(Keep(Float(big))) vẫn là literal vô hướng đã ký, phải qua
        // cùng phép kiểm miền như một lớp Neg (trước đây
        // chỉ gấp một lớp nên hai dạng trên lọt kiểm).
        ExprKind::Neg(inner) => scalar_literal(inner).map(|lit| match lit {
            ScalarLiteral::Int(v) => ScalarLiteral::NegInt(v),
            ScalarLiteral::NegInt(v) => ScalarLiteral::Int(v),
            ScalarLiteral::Float(v) => ScalarLiteral::Float(-v),
        }),
        _ => None,
    }
}

/// Môi trường tên tối thiểu cho type checker biểu thức.
///
/// Chỉ lưu kiểu tensor của biến đã khai báo. Member/call chưa có schema
/// tổng quát trong AST hiện tại, nên type checker từ chối các dạng đó thay
/// vì suy đoán.
#[derive(Debug, Clone, Default)]
pub struct TypeEnv {
    vars: HashMap<String, TensorType>,
    /// KV-cache của `sequence` đang duyệt; không phải tensor nên ở bảng riêng.
    caches: HashMap<String, KvCacheCfg>,
}

impl TypeEnv {
    pub fn new() -> Self {
        TypeEnv {
            vars: HashMap::new(),
            caches: HashMap::new(),
        }
    }

    pub fn insert(&mut self, name: impl Into<String>, ty: TensorType) {
        self.vars.insert(name.into(), ty);
    }

    pub fn get(&self, name: &str) -> Option<&TensorType> {
        self.vars.get(name)
    }
}

/// Suy ra kiểu của một biểu thức số học/tensor trong môi trường cho trước.
///
/// Hỗ trợ: literal, tên biến, `Neg`, `Keep` (xuyên qua), phép hai
/// ngôi số học/so sánh, matmul `@`, và các lời gọi op đã chốt `embedding`, `cast`,
/// `sum`, `mean`, `max`, `argmax`, `sample` cùng các op CLI hạ được (xem
/// `infer_call`). `Member`/`StructLit`/`Quantity`/chuỗi
/// là dạng hợp lệ về cú pháp nhưng chưa có schema nên trả
/// `UnsupportedExpression` (planner/schema bước sau), không giả dạng
/// `UnknownName`; biến chưa khai báo vẫn là `UnknownName`.
pub fn infer_expr(env: &TypeEnv, expr: &Expr) -> TypeResult<TensorType> {
    // Vị trí độc lập (không có dtype đích từ ngữ cảnh): literal float
    // (kể cả dưới `Keep`/`Neg`) vẫn phải qua cùng phép kiểm miền
    // như đường binary-op, với dtype đầu ra F32 của vị trí này — trước
    // đây chỉ kiểm khi nằm trong binary op nên hằng vượt FLT_MAX đứng
    // một mình lọt qua. Vị trí lồng trong biểu thức lớn hơn đi
    // `infer_expr_inner`, không kiểm ở đây (đích thật sẽ kiểm ở đó).
    match scalar_literal(expr) {
        Some(ScalarLiteral::Float(v)) => {
            // cast trực tiếp trên literal: dtype đích của cast mới là ngữ cảnh
            // thật (cast(Float(big), f64) hợp lệ) — check_cast kiểm theo đích
            // đó; kiểm F32 cứng ở đây sẽ là false-positive.
            let is_direct_cast_literal = matches!(&expr.kind, ExprKind::Call { callee, args }
                if args.len() == 1 && call_name(callee) == Some("cast"));
            if !is_direct_cast_literal {
                check_float_scalar_constant(expr.span, v, DType::F32)?;
            }
        }
        // Literal nguyên âm đứng một mình mang kiểu I64 như `Int`, nên
        // phải nằm trong miền i64: `-9223372036854775808` (i64::MIN) hợp lệ,
        // `-9223372036854775809` là `ScalarOutOfRange` (U-0204). Cùng phép
        // kiểm với đường binary khi dtype đích là i64; số học trên i128 nên
        // không tràn với mọi giá trị u64 của lexer.
        Some(lit @ ScalarLiteral::NegInt(_)) => {
            check_scalar_literal_for_target(expr.span, lit, DType::I64)?;
        }
        // Literal nguyên dương giữ hành vi cũ, không kiểm cận ở vị trí độc
        // lập: đối số `seed` của `sample` là u64 ở kernel và đi qua đây.
        Some(ScalarLiteral::Int(_)) | None => {}
    }
    infer_expr_inner(env, expr)
}

fn infer_expr_inner(env: &TypeEnv, expr: &Expr) -> TypeResult<TensorType> {
    match &expr.kind {
        ExprKind::Int(_) => {
            // Literal nguyên là tham số vô hướng; dtype tensor do ngữ cảnh
            // quyết định. Ở vị trí biểu thức độc lập, dùng i64 như kiểu
            // nguyên mặc định tối thiểu và shape 0 chiều.
            Ok(TensorType::scalar(DType::I64))
        }
        ExprKind::Float(_) => {
            // Literal float là tham số vô hướng. Ở vị trí độc lập, wrapper
            // `infer_expr` đã áp kiểm miền với dtype F32 đầu ra của
            // vị trí này trước khi tới đây; ở vị trí lồng, dtype đích do
            // ngữ cảnh (binary-op/call) kiểm khi biết dtype đích thật.
            Ok(TensorType::scalar(DType::F32))
        }
        // Neg/Keep phủ trên literal là SIGNED scalar literal, không phải phép
        // neg/không-identity trên tensor. Ở vị trí độc lập, dtype theo literal
        // đã gấp, giống `Int`/`Float`: nguyên (kể cả nguyên âm, `-5`) là
        // I64, float (kể cả float âm) là F32. Miền i64 của nguyên âm do
        // wrapper `infer_expr` kiểm. Caller binary vẫn gấp literal riêng qua
        // `scalar_literal` (Neg(Neg(Float)) / Neg(Keep(Float)) đi đường folded
        // ở infer_binary); trong phép binary, dtype ở đây chỉ có tác dụng khi
        // cả hai phía đều là literal (dtype của phía trái, xem `infer_binary`).
        ExprKind::Neg(inner) if scalar_literal(inner).is_some() => match scalar_literal(inner) {
            Some(ScalarLiteral::Float(_)) => Ok(TensorType::scalar(DType::F32)),
            _ => Ok(TensorType::scalar(DType::I64)),
        },
        ExprKind::Bool(_) => Ok(TensorType::scalar(DType::Bool)),
        ExprKind::Name(name) => env.get(name).cloned().ok_or_else(|| {
            if env.caches.contains_key(name) {
                TypeError::kv_cache_use(
                    expr.span,
                    format!(
                        "`{name}` is a KvCache, not a tensor: write it with `{name}.append(keep k, keep v)` and read it with `attend(q, {name}, scale)`"
                    ),
                )
            } else {
                TypeError::unknown_name(expr.span, name)
            }
        }),
        ExprKind::Neg(inner) => {
            let ty = infer_expr_inner(env, inner)?;
            if ty.dtype == DType::Bool {
                return Err(TypeError::unsupported(expr.span, "neg", ty.dtype));
            }
            Ok(ty)
        }
        ExprKind::Keep(inner) => infer_expr_inner(env, inner),
        ExprKind::Binary { op, lhs, rhs } => infer_binary(env, expr.span, op.clone(), lhs, rhs),
        ExprKind::Call { callee, args } => infer_call(env, expr, callee, args),
        // `s.last`: token cuối của sequence `s`; `s.pos`: vị trí của nó. Cả
        // hai kiểu `i64[1]`, chỉ có trong thân `sequence s` (môi trường giữ khóa
        // `s.last`, `s.pos`, dấu chấm không có trong tên người dùng). Ngoài thân,
        // hoặc `s` không phải sequence, là tên lạ như mọi tên chưa khai báo.
        ExprKind::Member { base, member }
            if SEQUENCE_MEMBERS.contains(&member.name.as_str()) =>
        {
            match &base.kind {
            ExprKind::Name(seq) => {
                let key = sequence_key(seq, &member.name);
                env.get(&key)
                    .cloned()
                    .ok_or_else(|| TypeError::unknown_name(expr.span, &key))
            }
            _ => Err(TypeError::unsupported_expression(expr.span)),
        }
        }
        ExprKind::Member { .. }
        | ExprKind::Quantity { .. }
        | ExprKind::Named { .. }
        | ExprKind::StructLit { .. }
        | ExprKind::Str(_) => Err(TypeError::unsupported_expression(expr.span)),
    }
}

/// Member đọc được của sequence trong thân `sequence s`, đều là `i64[1]`.
const SEQUENCE_MEMBERS: [&str; 2] = ["last", "pos"];

/// Khóa môi trường của `s.<member>` trong thân `sequence s`.
fn sequence_key(seq: &str, member: &str) -> String {
    format!("{seq}.{member}")
}

fn infer_binary(
    env: &TypeEnv,
    span: Span,
    op: BinOp,
    lhs: &Expr,
    rhs: &Expr,
) -> TypeResult<TensorType> {
    let lt = infer_expr_inner(env, lhs)?;
    let rt = infer_expr_inner(env, rhs)?;

    // `a @ b` không có đường literal vô hướng. Literal hay scalar ở một
    // phía là lỗi shape của matmul (`check_matmul_types`), không kiểm literal
    // theo dtype đích như các phép từng phần tử bên dưới.
    if matches!(op, BinOp::MatMul) {
        return check_matmul_types(span, &lt, &rt);
    }

    // Literal vô hướng không quyết định dtype đầu ra:
    // khi một phía là literal đơn và phía còn lại là tensor, kiểm
    // literal theo dtype đích rồi dùng dtype tensor. Khi cả hai đều là
    // literal đơn, dùng dtype của lhs ở vị trí độc lập (i64 cho literal
    // nguyên kể cả nguyên âm, f32 cho literal float kể cả float âm; #8) và
    // vẫn kiểm miền của cả hai phía theo dtype đó.
    let lhs_scalar = scalar_literal(lhs);
    let rhs_scalar = scalar_literal(rhs);
    let inferred = if let (Some(lv), None) = (lhs_scalar, rhs_scalar) {
        check_scalar_literal_for_target(lhs.span, lv, rt.dtype)?;
        infer_binary_types(span, op.clone(), &lt, &rt, lhs, rhs)?
    } else if let (None, Some(rv)) = (lhs_scalar, rhs_scalar) {
        check_scalar_literal_for_target(rhs.span, rv, lt.dtype)?;
        infer_binary_types(span, op.clone(), &lt, &rt, lhs, rhs)?
    } else if let (Some(lv), Some(rv)) = (lhs_scalar, rhs_scalar) {
        check_scalar_literal_for_target(lhs.span, lv, lt.dtype)?;
        check_scalar_literal_for_target(rhs.span, rv, lt.dtype)?;
        infer_binary_types(span, op.clone(), &lt, &rt, lhs, rhs)?
    } else {
        infer_binary_types(span, op.clone(), &lt, &rt, lhs, rhs)?
    };
    Ok(inferred)
}

fn infer_binary_types(
    span: Span,
    op: BinOp,
    lt: &TensorType,
    rt: &TensorType,
    lhs: &Expr,
    rhs: &Expr,
) -> TypeResult<TensorType> {
    // Phòng thủ: caller duy nhất (`infer_binary`) đã tách `@` trước đường
    // literal; nếu `MatMul` vẫn tới đây thì không được rơi vào nhánh so sánh
    // bên dưới (sẽ ra bool âm thầm).
    if matches!(op, BinOp::MatMul) {
        return check_matmul_types(span, lt, rt);
    }
    let lhs_is_scalar_literal = scalar_literal(lhs).is_some();
    let rhs_is_scalar_literal = scalar_literal(rhs).is_some();

    let dtype = if lhs_is_scalar_literal && !rhs_is_scalar_literal {
        rt.dtype
    } else if rhs_is_scalar_literal && !lhs_is_scalar_literal {
        lt.dtype
    } else {
        if lt.dtype != rt.dtype {
            return Err(TypeError::dtype_mismatch(span, lt.dtype, rt.dtype));
        }
        lt.dtype
    };

    if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) {
        check_binary_dtype(span, dtype, &op)?;
        let shape = broadcast_shapes(&lt.shape, &rt.shape, span)?;
        return Ok(TensorType::new(dtype, shape));
    }

    // So sánh trả bool, shape broadcast như phép số học;
    // đầu ra không phải số học có dtype cố định theo chữ ký op.
    let shape = broadcast_shapes(&lt.shape, &rt.shape, span)?;
    Ok(TensorType::new(DType::Bool, shape))
}

fn call_name(callee: &Expr) -> Option<&str> {
    match &callee.kind {
        ExprKind::Name(name) => Some(name.as_str()),
        _ => None,
    }
}

/// Nhãn của callee cho thông điệp tên lạ: tên thuần hoặc đường member nối
/// bằng dấu chấm (`TinyLM.next_token`).
fn callee_label(callee: &Expr) -> String {
    match &callee.kind {
        ExprKind::Name(name) => name.clone(),
        ExprKind::Member { base, member } => format!("{}.{}", callee_label(base), member.name),
        _ => "<expression>".to_string(),
    }
}

/// Nhãn của lời gọi `<tên>.append(...)`, câu lệnh ghi vào cổng ra hay `KvCache`.
fn append_label(expr: &Expr) -> Option<String> {
    let ExprKind::Call { callee, .. } = &expr.kind else {
        return None;
    };
    match &callee.kind {
        ExprKind::Member { member, .. } if member.name == "append" => Some(callee_label(callee)),
        _ => None,
    }
}

/// Lời gọi chỉ đứng làm câu lệnh, không có giá trị trả về.
fn is_statement_call(name: &str) -> bool {
    matches!(
        name,
        "backward" | "save_checkpoint" | "load_checkpoint" | "paged_kv_write"
    )
}

fn infer_call(env: &TypeEnv, expr: &Expr, callee: &Expr, args: &[Expr]) -> TypeResult<TensorType> {
    let Some(name) = call_name(callee) else {
        return Err(TypeError::unknown_name(expr.span, &callee_label(callee)));
    };
    let span = expr.span;
    match name {
        "embedding" => check_embedding(env, span, args),
        "cross_entropy" => check_cross_entropy(env, span, args),
        "cast" => check_cast(env, span, args),
        "sum" => check_sum(env, span, args),
        "mean" => check_mean(env, span, args),
        "max" => check_max(env, span, args),
        "argmax" => check_argmax(env, span, args),
        "sample" => check_sample(env, span, args),
        "silu" | "gelu" | "relu" | "copy" => check_same_as_input(env, span, args),
        "minimum" | "maximum" => check_minmax(env, span, args),
        "softmax" => check_softmax(env, span, args),
        "scale" => check_scale(env, span, args),
        "axpy" => check_axpy(env, span, args),
        "rmsnorm" => check_norm(env, span, args, false),
        "layernorm" => check_norm(env, span, args, true),
        "masked_fill" => check_masked_fill(env, span, args),
        "rope" => check_rope(env, span, args),
        "dense_attention" => check_dense_attention(env, span, args),
        "paged_attention" => check_paged_attention(env, span, args),
        "attend" => check_attend(env, span, args),
        // Câu lệnh không có giá trị: dùng ở vị trí biểu thức là
        // `StatementCall` (U-0205), luật của chúng ở `check_statement_call`.
        _ if is_statement_call(name) => Err(TypeError {
            kind: TypeErrorKind::StatementCall {
                name: name.to_string(),
            },
            span,
        }),
        _ => Err(TypeError::unknown_name(span, name)),
    }
}

fn expect_arity(span: Span, args: &[Expr], expected: usize) -> TypeResult<()> {
    if args.len() == expected {
        Ok(())
    } else {
        Err(TypeError {
            kind: TypeErrorKind::Arity {
                expected,
                found: args.len(),
            },
            span,
        })
    }
}

/// `embedding(idx, weight)`: idx phải i64/i32 (lỗi dtype báo expected i64,
/// found là dtype thật; thông điệp đầy đủ xem `check_embedding`), weight 2D [V, D],
/// đầu ra append D vào shape(idx), cùng dtype với weight. (embedding.h)
pub fn check_embedding(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 2)?;
    let idx = infer_expr(env, &args[0])?;
    let weight = infer_expr(env, &args[1])?;
    if !matches!(idx.dtype, DType::I64 | DType::I32) {
        return Err(TypeError::dtype_mismatch(span, DType::I64, idx.dtype));
    }
    if weight.shape.len() != 2 {
        return Err(TypeError::shape(span, "embedding weight must be 2D [V, D]"));
    }
    let mut shape = idx.shape.clone();
    shape.push(weight.shape[1].clone());
    Ok(TensorType::new(weight.dtype, shape))
}

/// `cross_entropy(logits, target)` (cross_entropy.h): logits số thực
/// `{F64, F32, BF16, F16}` có ndim >= 1 (trục cuối là C lớp); target i64 có
/// shape đúng `logits.shape[:-1]`, không broadcast. Kết quả 0-D cùng dtype
/// logits (loss trung bình). Sai dtype là `DtypeMismatch` (U-0201; logits
/// nguyên/bool báo expected f32), sai shape là `ShapeMismatch` (U-0203).
pub fn check_cross_entropy(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 2)?;
    let logits = infer_expr(env, &args[0])?;
    let target = infer_expr(env, &args[1])?;
    if !is_float_dtype(logits.dtype) {
        return Err(TypeError::dtype_mismatch(span, DType::F32, logits.dtype));
    }
    if target.dtype != DType::I64 {
        return Err(TypeError::dtype_mismatch(span, DType::I64, target.dtype));
    }
    require_last_dim(span, "cross_entropy", &logits)?;
    let leading = &logits.shape[..logits.shape.len() - 1];
    if target.shape.as_slice() != leading {
        return Err(TypeError::shape(
            span,
            &format!("cross_entropy target {target} must be logits.shape[:-1] of {logits}"),
        ));
    }
    Ok(TensorType::scalar(logits.dtype))
}

/// `cast(x, dtype)`: mọi cặp trong 8 dtype đều hợp lệ; shape giữ nguyên.
/// Đích là tên dtype ở đối số thứ hai: parser dựng dạng `Name` cho token
/// dtype riêng trong `cast(x, bf16)` (xem parser), typeck vẫn nhận
/// dạng đó. Mọi tên khác đều lỗi. (cast.h)
pub fn check_cast(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 2)?;
    let target = target_dtype(&args[1])?;
    // Literal vô hướng ngay dưới cast: dtype đích của cast là ngữ cảnh thật
    // (cast(Float(big), f64) phải Ok, cast(Float(big), f32) phải Err U-0204).
    // Kiểm theo target trực tiếp, KHÔNG đi infer_expr (nó sẽ ép F32 cứng —
    // false-positive). Tensor input đi đường thường.
    if let Some(lit) = scalar_literal(&args[0]) {
        check_scalar_literal_for_target(args[0].span, lit, target)?;
        return Ok(TensorType::new(target, Vec::new()));
    }
    let input = infer_expr(env, &args[0])?;
    let _ = env;
    Ok(TensorType::new(target, input.shape))
}

fn target_dtype(expr: &Expr) -> TypeResult<DType> {
    match &expr.kind {
        ExprKind::Name(name) => {
            DType::from_name(name).ok_or_else(|| TypeError::unknown_name(expr.span, name))
        }
        _ => Err(TypeError {
            kind: TypeErrorKind::InvalidCastTarget,
            span: expr.span,
        }),
    }
}

/// `sum(x)`: chỉ i32/i8/bool bị cấm vì đầu ra cần i64.
/// Nguồn i64 vẫn ra i64, không có phép nâng, nên nhận.
pub fn check_sum(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 1)?;
    let input = infer_expr(env, &args[0])?;
    if matches!(input.dtype, DType::I32 | DType::I8 | DType::Bool) {
        return Err(TypeError::unsupported(span, "sum", input.dtype));
    }
    Ok(TensorType::scalar(input.dtype))
}

/// `mean(x)`: chỉ nhận dtype số thực trong đợt này.
pub fn check_mean(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 1)?;
    let input = infer_expr(env, &args[0])?;
    if !is_float_dtype(input.dtype) {
        return Err(TypeError::unsupported(span, "mean", input.dtype));
    }
    Ok(TensorType::scalar(input.dtype))
}

/// `max(x)`: giữ dtype nguồn, giảm toàn bộ về scalar. Chưa có header
/// kernel trong cây để cấm/cho phép riêng bool; giữ đều mọi dtype thay
/// vì tự đặt cấm thiếu căn cứ.
pub fn check_max(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 1)?;
    let input = infer_expr(env, &args[0])?;
    Ok(TensorType::scalar(input.dtype))
}

/// `argmax(x)`: đầu ra chỉ số i64 scalar.
pub fn check_argmax(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 1)?;
    let _ = infer_expr(env, &args[0])?;
    Ok(TensorType::scalar(DType::I64))
}

/// `sample(logits, temperature, top_k, seed)`: đầu ra scalar i64.
///
/// `logits` chỉ nhận họ float `{F64, F32, BF16, F16}` — đúng tập
/// `is_float_dtype` hiện hành (typeck.rs:286) và đúng hợp đồng kernel
/// `mll_sample` (nguyên/bool là `E_UNSUPPORTED` ở kernel); dtype ngoài tập
/// báo `UnsupportedCombination` theo mẫu `check_mean`/`check_sum`. Logits
/// phải có ít nhất một chiều (op theo chiều cuối). Ba tham số vô hướng còn
/// lại chỉ được suy kiểu (shape/dtype không ràng buộc ở typeck): miền giá
/// trị là việc của planner và kernel kiểm `E_ARG` ở runtime (temperature
/// double, top_k i64, seed u64 ở chữ ký `mll_sample`). Đầu ra i64 shape
/// `logits.shape[:-1]` như kernel.
pub fn check_sample(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 4)?;
    let logits = infer_expr(env, &args[0])?;
    if !is_float_dtype(logits.dtype) {
        return Err(TypeError::unsupported(span, "sample", logits.dtype));
    }
    require_last_dim(span, "sample", &logits)?;
    let _ = infer_expr(env, &args[1])?;
    let _ = infer_expr(env, &args[2])?;
    let _ = infer_expr(env, &args[3])?;
    let shape = logits.shape[..logits.ndim() - 1].to_vec();
    Ok(TensorType::new(DType::I64, shape))
}

/// `topk(x, k)`: trả `(values, indices)` — values cùng dtype với `x` và
/// shape `x.shape[:-1] + [k]`, indices cùng shape với dtype i64.
///
/// `k` phải là literal nguyên không âm (`ExprKind::Int`, dạng duy nhất
/// parser sinh cho số nguyên không dấu); mọi hình khác (Float/Name/Neg/
/// Bool) là `InvalidTopkK` (U-0205) với span của đối số `k`. `x` phải có ít
/// nhất một chiều (op theo chiều cuối); scalar là `ShapeMismatch`. `k`
/// không bị chặn cận trên ở typeck kể cả khi vượt chiều cuối của `x`: cận
/// `0 <= k <= C` là việc của planner/kernel. Không chặn dtype của `x` (kể
/// cả bool), cùng mức với `check_argmax` hiện hành.
///
/// Hàm này KHÔNG đăng ký vào `infer_expr_inner` và không thêm arm
/// `"topk"` ở đó: `infer_expr` trả một kiểu đơn nên không biểu diễn được
/// đầu ra cặp; `topk` ở vị trí biểu thức thường giữ hành vi mặc định của
/// callee lạ (`UnknownName`). API này dành cho caller xử lý
/// `Stmt::AssignPair`.
pub fn check_topk(
    env: &TypeEnv,
    span: Span,
    args: &[Expr],
) -> TypeResult<(TensorType, TensorType)> {
    expect_arity(span, args, 2)?;
    let x = infer_expr(env, &args[0])?;
    let k = match &args[1].kind {
        ExprKind::Int(v) => *v,
        _ => {
            return Err(TypeError {
                kind: TypeErrorKind::InvalidTopkK,
                span: args[1].span,
            });
        }
    };
    require_last_dim(span, "topk", &x)?;
    let mut shape = x.shape[..x.ndim() - 1].to_vec();
    shape.push(DimType::Static(k));
    Ok((
        TensorType::new(x.dtype, shape.clone()),
        TensorType::new(DType::I64, shape),
    ))
}

// ---------------------------------------------------------------------------
// Luật của các op mà CLI hạ được. Vai và thứ tự đối số theo `lower_program`
// của `mll-cli`. Luật chỉ kiểm điều ngôn ngữ đòi: arity, tên, dtype và shape
// giữa các toán hạng. Giới hạn riêng của driver (chỉ f32, chỉ 2-D, literal
// hằng, `k <= C`) không thuộc tầng này. Chiều động so với chiều khác luôn
// được coi là khớp: không đủ dữ liệu để kết luận sai.
// ---------------------------------------------------------------------------

/// Hai chiều khớp nhau trừ khi cả hai tĩnh và khác giá trị.
fn dims_agree(a: &DimType, b: &DimType) -> bool {
    match (a, b) {
        (DimType::Static(x), DimType::Static(y)) => x == y,
        _ => true,
    }
}

/// Hai shape cùng số chiều và từng cặp chiều khớp theo `dims_agree`.
fn shapes_agree(a: &[DimType], b: &[DimType]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| dims_agree(x, y))
}

/// Broadcast căn phải chỉ báo lỗi khi hai chiều tĩnh khác nhau và không
/// chiều nào bằng 1. Chiều động nhường cho chiều tĩnh ở kết quả.
fn broadcast_lenient(a: &[DimType], b: &[DimType], span: Span) -> TypeResult<Vec<DimType>> {
    let ndim = a.len().max(b.len());
    let mut out = Vec::with_capacity(ndim);
    for i in 0..ndim {
        out.push(match (dim_at(a, ndim, i), dim_at(b, ndim, i)) {
            (Some(x), Some(y)) => {
                if x.is_one() {
                    y
                } else if y.is_one() {
                    x
                } else if !dims_agree(&x, &y) {
                    return Err(TypeError::shape(span, "incompatible broadcast dimensions"));
                } else if matches!(x, DimType::Dynamic { .. }) {
                    y
                } else {
                    x
                }
            }
            (Some(x), None) => x,
            (None, Some(y)) => y,
            (None, None) => unreachable!("ndim from max of the two lengths"),
        });
    }
    Ok(out)
}

/// Op theo chiều cuối đòi ít nhất một chiều.
fn require_last_dim(span: Span, op: &str, x: &TensorType) -> TypeResult<()> {
    if x.ndim() == 0 {
        return Err(TypeError::shape(
            span,
            &format!("{op} operates on the last dimension and needs ndim >= 1, found {x}"),
        ));
    }
    Ok(())
}

fn last_dim(x: &TensorType) -> &DimType {
    x.shape.last().expect("caller checked ndim >= 1")
}

/// Hai toán hạng cùng vai dtype: lệch là `DtypeMismatch`, không nâng kiểu.
fn require_operand_dtype(span: Span, first: &TensorType, other: &TensorType) -> TypeResult<()> {
    require_same_dtype(span, first.dtype, other.dtype, "operand")
}

fn require_operand_shape(
    span: Span,
    op: &str,
    first: &TensorType,
    other: &TensorType,
) -> TypeResult<()> {
    if shapes_agree(&first.shape, &other.shape) {
        Ok(())
    } else {
        Err(TypeError::shape(
            span,
            &format!("{op} operands must have equal shapes, found {first} and {other}"),
        ))
    }
}

/// Tham số vô hướng của op (alpha, eps, scale, value, số nguyên cấu hình).
/// Literal float qua phép kiểm miền theo dtype của toán hạng chính;
/// literal nguyên được nhận; dạng khác chỉ cần suy được kiểu.
fn check_scalar_param(env: &TypeEnv, arg: &Expr, dtype: DType) -> TypeResult<()> {
    match scalar_literal(arg) {
        Some(ScalarLiteral::Float(v)) => check_float_scalar_constant(arg.span, v, dtype),
        Some(_) => Ok(()),
        None => infer_expr(env, arg).map(|_| ()),
    }
}

/// `silu(x)`, `gelu(x)`, `relu(x)`, `copy(x)`: đầu ra cùng kiểu với `x`.
fn check_same_as_input(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 1)?;
    infer_expr(env, &args[0])
}

/// `minimum(a, b)`, `maximum(a, b)`: cùng dtype, shape broadcast.
fn check_minmax(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 2)?;
    let a = infer_expr(env, &args[0])?;
    let b = infer_expr(env, &args[1])?;
    require_operand_dtype(span, &a, &b)?;
    let shape = broadcast_lenient(&a.shape, &b.shape, span)?;
    Ok(TensorType::new(a.dtype, shape))
}

/// `softmax(x)`: theo chiều cuối, đầu ra cùng kiểu với `x`.
fn check_softmax(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 1)?;
    let x = infer_expr(env, &args[0])?;
    require_last_dim(span, "softmax", &x)?;
    Ok(x)
}

/// `scale(x, alpha)`: đầu ra cùng kiểu với `x`.
fn check_scale(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 2)?;
    let x = infer_expr(env, &args[0])?;
    check_scalar_param(env, &args[1], x.dtype)?;
    Ok(x)
}

/// `axpy(y, x, alpha)`: `y` là tensor tích lũy; `x` cùng dtype và shape.
fn check_axpy(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 3)?;
    let y = infer_expr(env, &args[0])?;
    let x = infer_expr(env, &args[1])?;
    require_operand_dtype(span, &y, &x)?;
    require_operand_shape(span, "axpy", &y, &x)?;
    check_scalar_param(env, &args[2], y.dtype)?;
    Ok(y)
}

/// `rmsnorm(x, weight, eps)`, `layernorm(x, weight, bias, eps)`: theo chiều
/// cuối D của `x`; weight/bias cùng dtype với `x`, shape `[D]` hoặc `[1, D]`.
fn check_norm(env: &TypeEnv, span: Span, args: &[Expr], bias: bool) -> TypeResult<TensorType> {
    let op = if bias { "layernorm" } else { "rmsnorm" };
    let expected = if bias { 4 } else { 3 };
    expect_arity(span, args, expected)?;
    let x = infer_expr(env, &args[0])?;
    require_last_dim(span, op, &x)?;
    let d = last_dim(&x);
    for param in &args[1..expected - 1] {
        let p = infer_expr(env, param)?;
        require_operand_dtype(span, &x, &p)?;
        let fits = match p.shape.as_slice() {
            [pd] => dims_agree(pd, d),
            [one, pd] => dims_agree(one, &DimType::Static(1)) && dims_agree(pd, d),
            _ => false,
        };
        if !fits {
            return Err(TypeError::shape(
                span,
                &format!(
                    "{op} parameter must be [D] or [1, D] with D the last dimension of {x}, found {p}"
                ),
            ));
        }
    }
    check_scalar_param(env, &args[expected - 1], x.dtype)?;
    Ok(x)
}

/// `masked_fill(x, mask, value)`: mask broadcast được lên `x`; đầu ra cùng
/// kiểu với `x`.
fn check_masked_fill(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 3)?;
    let x = infer_expr(env, &args[0])?;
    let mask = infer_expr(env, &args[1])?;
    broadcast_lenient(&mask.shape, &x.shape, span)?;
    check_scalar_param(env, &args[2], x.dtype)?;
    Ok(x)
}

/// `rope(x, cos, sin)` hoặc `rope(x, cos, sin, heads)`: chiều cuối của `x` chia
/// đều cho `heads` (mặc định 1), mỗi head chia đôi; cos/sin cùng dtype với `x`,
/// chiều cuối bằng nửa bề rộng một head, các chiều trước bằng 1 hoặc bằng chiều
/// tương ứng của `x` (căn phải). `heads` là hằng nguyên >= 1.
fn check_rope(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, args.len().clamp(3, 4))?;
    let x = infer_expr(env, &args[0])?;
    require_last_dim(span, "rope", &x)?;
    let heads = match args.get(3).map(|arg| (&arg.kind, arg.span)) {
        None => 1,
        Some((&ExprKind::Int(heads), _)) if heads >= 1 => heads,
        Some((_, at)) => {
            return Err(TypeError::shape(
                at,
                "rope heads must be an integer literal, at least 1",
            ));
        }
    };
    let half = match last_dim(&x) {
        DimType::Static(n) if n % 2 != 0 => {
            return Err(TypeError::shape(
                span,
                &format!("rope needs an even last dimension, found {x}"),
            ));
        }
        DimType::Static(n) if !(n / 2).is_multiple_of(heads) => {
            return Err(TypeError::shape(
                span,
                &format!(
                    "rope with heads {heads} needs a last dimension divisible by 2 * heads, found {x}"
                ),
            ));
        }
        DimType::Static(n) => Some(DimType::Static(n / 2 / heads)),
        DimType::Dynamic { .. } => None,
    };
    for table in &args[1..3] {
        let t = infer_expr(env, table)?;
        require_operand_dtype(span, &x, &t)?;
        let last_ok = t.ndim() >= 1
            && t.ndim() <= x.ndim()
            && half.as_ref().is_none_or(|h| dims_agree(last_dim(&t), h));
        let prefix_ok = last_ok && {
            let x_prefix = &x.shape[..x.ndim() - 1];
            let t_prefix = &t.shape[..t.ndim() - 1];
            let offset = x_prefix.len() - t_prefix.len();
            t_prefix
                .iter()
                .enumerate()
                .all(|(i, td)| td.is_one() || dims_agree(td, &x_prefix[offset + i]))
        };
        if !prefix_ok {
            return Err(TypeError::shape(
                span,
                &format!(
                    "rope cos/sin {t} does not fit x {x} with heads {heads} (last dimension must be half of one head, leading dimensions 1 or equal)"
                ),
            ));
        }
    }
    Ok(x)
}

/// `dense_attention(q, k, v, scale, causal)`: q/k/v cùng dtype, cùng chiều
/// cuối D; k và v cùng số hàng S. Đầu ra cùng kiểu với `q`.
fn check_dense_attention(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 5)?;
    let q = infer_expr(env, &args[0])?;
    let k = infer_expr(env, &args[1])?;
    let v = infer_expr(env, &args[2])?;
    require_operand_dtype(span, &q, &k)?;
    require_operand_dtype(span, &q, &v)?;
    for t in [&q, &k, &v] {
        require_last_dim(span, "dense_attention", t)?;
    }
    let d_ok = dims_agree(last_dim(&q), last_dim(&k)) && dims_agree(last_dim(&q), last_dim(&v));
    let s_ok =
        k.ndim() < 2 || v.ndim() < 2 || dims_agree(&k.shape[k.ndim() - 2], &v.shape[v.ndim() - 2]);
    if !d_ok || !s_ok {
        return Err(TypeError::shape(
            span,
            &format!(
                "dense_attention needs equal last dimension D for q/k/v and equal rows S for k/v, found q {q}, k {k}, v {v}"
            ),
        ));
    }
    check_scalar_param(env, &args[3], q.dtype)?;
    let _ = infer_expr(env, &args[4])?;
    Ok(q)
}

/// `paged_attention(q, block_table, tok_seq, ctx_len, scale, h_q, h_kv,
/// page_tokens)`: đầu ra cùng kiểu với `q`. Luật riêng của bảng trang và
/// các số nguyên cấu hình thuộc planner.
fn check_paged_attention(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 8)?;
    let q = infer_expr(env, &args[0])?;
    for arg in &args[1..4] {
        let _ = infer_expr(env, arg)?;
    }
    for arg in &args[4..8] {
        check_scalar_param(env, arg, q.dtype)?;
    }
    Ok(q)
}

/// Một token của cache: `f32[1, heads * head_dim]`. `what` là tên đối số trong
/// thông điệp.
fn require_cache_token(
    span: Span,
    what: &str,
    cache: &str,
    cfg: &KvCacheCfg,
    found: &TensorType,
) -> TypeResult<()> {
    if found.dtype != DType::F32 {
        return Err(TypeError::dtype_mismatch(span, DType::F32, found.dtype));
    }
    let want = [DimType::static_dim(1), DimType::static_dim(cfg.width())];
    if found.shape == want {
        return Ok(());
    }
    Err(TypeError::shape(
        span,
        &format!(
            "{what} of KvCache `{cache}` must be f32[1, {}] (one token, heads {} * head_dim {}), found {found}",
            cfg.width(),
            cfg.heads,
            cfg.head_dim
        ),
    ))
}

/// `attend(q, kv, scale)`: attention của `q` trên mọi token đã có trong
/// `KvCache` `kv`; đầu ra cùng kiểu với `q`.
fn check_attend(env: &TypeEnv, span: Span, args: &[Expr]) -> TypeResult<TensorType> {
    expect_arity(span, args, 3)?;
    let cache = match &args[1].kind {
        ExprKind::Name(name) => env.caches.get(name).map(|cfg| (name.as_str(), cfg)),
        _ => None,
    };
    let Some((name, cfg)) = cache else {
        let found = match &args[1].kind {
            ExprKind::Name(name) => format!("`{name}`"),
            _ => "an expression".to_string(),
        };
        return Err(TypeError::kv_cache_use(
            args[1].span,
            format!(
                "the second argument of attend must be a KvCache of this sequence, found {found}"
            ),
        ));
    };
    let q = infer_expr(env, &args[0])?;
    require_cache_token(args[0].span, "q", name, cfg, &q)?;
    check_scalar_param(env, &args[2], q.dtype)?;
    Ok(q)
}

/// Luật của lời gọi đứng làm câu lệnh: `backward(loss)`,
/// `save_checkpoint(path, ...)`, `load_checkpoint(path, ...)` và `paged_kv_write(k, v,
/// block_table, tok_seq, tok_pos, h_kv, page_tokens)`. Trả `None` nếu
/// `name` không phải lời gọi câu lệnh.
fn check_statement_call(
    env: &TypeEnv,
    span: Span,
    name: &str,
    args: &[Expr],
) -> Option<TypeResult<()>> {
    Some(match name {
        // Loss phải là tensor số thực; luật một phần tử ở CLI.
        "backward" => expect_arity(span, args, 1).and_then(|()| {
            let loss = infer_expr(env, &args[0])?;
            if is_float_dtype(loss.dtype) {
                Ok(())
            } else {
                Err(TypeError::unsupported(span, "backward", loss.dtype))
            }
        }),
        "save_checkpoint" | "load_checkpoint" => check_checkpoint_call(env, span, name, args),
        "paged_kv_write" => expect_arity(span, args, 7).and_then(|()| {
            let k = infer_expr(env, &args[0])?;
            let v = infer_expr(env, &args[1])?;
            require_operand_dtype(span, &k, &v)?;
            require_operand_shape(span, "paged_kv_write", &k, &v)?;
            for arg in &args[2..5] {
                let _ = infer_expr(env, arg)?;
            }
            for arg in &args[5..7] {
                check_scalar_param(env, arg, k.dtype)?;
            }
            Ok(())
        }),
        _ => return None,
    })
}

/// `save_checkpoint(path, w1, w2, ...)` / `load_checkpoint(path, ...)`: ít
/// nhất một đối số (đường dẫn, driver kiểm literal chuỗi); mỗi đối số sau đó
/// là tên tensor có trong môi trường (không có: `UnknownName`), không trùng
/// tên trước trong danh sách, không phải dạng khác (`CheckpointListName`).
/// Cả ba lỗi là U-0205, span của đối số. Chỉ `save_checkpoint` nhận đối số có
/// tên; `load_checkpoint` từ chối mọi `Named` với `CheckpointOption` (U-0206).
/// Đối số có tên của `save_checkpoint`: xem [`check_checkpoint_option`].
fn check_checkpoint_call(env: &TypeEnv, span: Span, callee: &str, args: &[Expr]) -> TypeResult<()> {
    if args.is_empty() {
        return expect_arity(span, args, 1);
    }
    let mut seen: HashSet<&str> = HashSet::new();
    let mut has_every = false;
    for arg in &args[1..] {
        if let ExprKind::Named { name, value } = &arg.kind {
            if callee != "save_checkpoint" {
                return Err(TypeError {
                    kind: TypeErrorKind::CheckpointOption {
                        message: format!(
                            "{callee} has no option `{}`; only `save_checkpoint` supports `every: N`, the number of training steps between two saves",
                            name.name
                        ),
                    },
                    span: arg.span,
                });
            }
            check_checkpoint_option(name, value, has_every).map_err(|message| TypeError {
                kind: TypeErrorKind::CheckpointOption { message },
                span: arg.span,
            })?;
            has_every = true;
            continue;
        }
        let ExprKind::Name(name) = &arg.kind else {
            return Err(TypeError {
                kind: TypeErrorKind::CheckpointListName { name: None },
                span: arg.span,
            });
        };
        if env.get(name).is_none() {
            return Err(TypeError::unknown_name(arg.span, name));
        }
        if !seen.insert(name.as_str()) {
            return Err(TypeError {
                kind: TypeErrorKind::CheckpointListName {
                    name: Some(name.clone()),
                },
                span: arg.span,
            });
        }
    }
    Ok(())
}

/// Đối số có tên duy nhất của `save_checkpoint` là `every: N`, N nguyên từ 1, một lần.
fn check_checkpoint_option(name: &Ident, value: &Expr, has_every: bool) -> Result<(), String> {
    if name.name != "every" {
        return Err(format!(
            "save_checkpoint has no option `{}`; its only option is `every: N`, the number of training steps between two saves",
            name.name
        ));
    }
    if has_every {
        return Err("`every` is given twice".to_string());
    }
    match value.kind {
        ExprKind::Int(n) if n >= 1 => Ok(()),
        _ => Err("`every` must be an integer >= 1, a number of training steps".to_string()),
    }
}

// ---------------------------------------------------------------------------
// Kiểm cả chương trình.
// ---------------------------------------------------------------------------

/// Kiểu của một chú thích `TypeExpr`; `None` khi tên dtype lạ.
fn type_of(ty: &TypeExpr) -> Option<TensorType> {
    let dtype = DType::from_name(&ty.dtype.name)?;
    let shape = ty
        .dims
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .map(|d| match d {
            Dim::Fixed { value, .. } => DimType::Static(*value),
            Dim::Named { name, max, .. } => DimType::Dynamic {
                name: name.name.clone(),
                bound: *max,
            },
        })
        .collect();
    Some(TensorType::new(dtype, shape))
}

/// Môi trường của một thân khối. `unknown` giữ tên mang kiểu "không biết"
/// sau một lỗi để không sinh lỗi dây chuyền; `declared` giữ kiểu chú thích
/// của field, port và phép gán có chú thích.
#[derive(Debug, Clone, Default)]
struct Scope {
    env: TypeEnv,
    unknown: HashSet<String>,
    declared: HashMap<String, TensorType>,
}

impl Scope {
    fn declare(&mut self, name: &str, ty: Option<TensorType>) {
        match ty {
            Some(ty) => {
                self.unknown.remove(name);
                self.declared.insert(name.to_string(), ty.clone());
                self.env.insert(name, ty);
            }
            None => self.poison(name),
        }
    }

    fn bind(&mut self, name: &str, ty: TensorType) {
        self.unknown.remove(name);
        self.env.insert(name, ty);
    }

    /// Khai `KvCache` của thân `sequence`. Tên đã có (tensor, cổng, chuỗi hay
    /// cache khác) là lỗi; cấu hình sai đã báo ở `schema` nên chỉ đánh dấu tên.
    fn declare_cache(&mut self, field: &Field) -> TypeResult<()> {
        let name = field.name.name.as_str();
        let is_sequence = self.env.get(&sequence_key(name, "last")).is_some();
        if is_sequence || self.env.get(name).is_some() || self.env.caches.contains_key(name) {
            return Err(TypeError::kv_cache_use(
                field.span,
                format!("`{name}` is already declared; a KvCache needs a name of its own"),
            ));
        }
        match kv_cache(field) {
            Ok(Some(cfg)) => {
                self.env.caches.insert(name.to_string(), cfg);
            }
            Ok(None) => {}
            Err(_) => self.poison(name),
        }
        Ok(())
    }

    fn poison(&mut self, name: &str) {
        self.unknown.insert(name.to_string());
    }

    fn mentions_unknown(&self, expr: &Expr) -> bool {
        match &expr.kind {
            ExprKind::Name(name) => self.unknown.contains(name),
            ExprKind::Member { base, .. } => self.mentions_unknown(base),
            ExprKind::Call { callee, args } => {
                self.mentions_unknown(callee) || args.iter().any(|a| self.mentions_unknown(a))
            }
            ExprKind::Keep(inner) | ExprKind::Neg(inner) => self.mentions_unknown(inner),
            ExprKind::Quantity { value, .. } | ExprKind::Named { value, .. } => {
                self.mentions_unknown(value)
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                self.mentions_unknown(lhs) || self.mentions_unknown(rhs)
            }
            ExprKind::StructLit { fields, .. } => fields
                .iter()
                .any(|f| f.value.as_ref().is_some_and(|v| self.mentions_unknown(v))),
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Str(_) | ExprKind::Bool(_) => false,
        }
    }

    /// Kiểu của biểu thức; `Ok(None)` khi nó dùng tên mang kiểu "không biết".
    fn eval(&self, expr: &Expr) -> TypeResult<Option<TensorType>> {
        if self.mentions_unknown(expr) {
            return Ok(None);
        }
        infer_expr(&self.env, expr).map(Some)
    }

    /// Gán `found` lên `name`: tên có chú thích đòi khớp dtype và shape rồi
    /// giữ kiểu chú thích; tên step nhận kiểu mới, trừ khi `sample` hay `argmax`
    /// ghi một phần tử vào tên đang là i64 một phần tử: tên giữ hạng đang có, như
    /// driver (`sample` vào `[1, 1]` thì vẫn nhận kiểu mới).
    fn assign(
        &mut self,
        name: &str,
        found: TensorType,
        value: &Expr,
        span: Span,
        errors: &mut Vec<TypeError>,
    ) {
        let from_sample = is_call_to(value, "sample");
        match self.declared.get(name).cloned() {
            Some(declared) => {
                if let Err(err) = check_assign_type(span, &declared, &found, from_sample) {
                    errors.push(err);
                }
                self.bind(name, declared);
            }
            None => {
                let one =
                    |t: &TensorType| t.dtype == DType::I64 && t.shape.iter().all(DimType::is_one);
                let kept = self.env.get(name).filter(|t| {
                    (from_sample && t.ndim() < 2 || is_call_to(value, "argmax"))
                        && one(&found)
                        && one(t)
                        && !self.unknown.contains(name)
                });
                let ty = kept.cloned().unwrap_or(found);
                self.bind(name, ty);
            }
        }
    }
}

/// Giá trị là `op(...)` (có thể bọc `keep`).
fn is_call_to(expr: &Expr, op: &str) -> bool {
    match &expr.kind {
        ExprKind::Keep(inner) => is_call_to(inner, op),
        ExprKind::Call { callee, .. } => call_name(callee) == Some(op),
        _ => false,
    }
}

/// Kiểu giá trị khớp kiểu đích: cùng dtype và shape. Kết quả `sample` nhận
/// thêm đích cùng shape sau khi bỏ các chiều tĩnh bằng 1 (`i64[r, 1]`,
/// `i64[]` cho một phần tử): driver coi `[r]` là `[r, 1]`.
fn check_assign_type(
    span: Span,
    declared: &TensorType,
    found: &TensorType,
    from_sample: bool,
) -> TypeResult<()> {
    if declared.dtype != found.dtype {
        return Err(TypeError::dtype_mismatch(span, declared.dtype, found.dtype));
    }
    let squeeze = |shape: &[DimType]| -> Vec<DimType> {
        shape.iter().filter(|d| !d.is_one()).cloned().collect()
    };
    let fits = shapes_agree(&declared.shape, &found.shape)
        || (from_sample && shapes_agree(&squeeze(&declared.shape), &squeeze(&found.shape)));
    if fits {
        Ok(())
    } else {
        Err(TypeError::shape(
            span,
            &format!("cannot assign {found} to {declared}"),
        ))
    }
}

/// Kiểm kiểu cả chương trình, mỗi khối `train`/`infer` một môi trường.
///
/// Typed field và port ở đỉnh khối vào môi trường trước theo thứ tự khai
/// báo; initializer của field ở đỉnh không được kiểm. Sau đó các câu được
/// duyệt theo thứ tự nguồn; thân `repeat`, `sequence`, `after` dùng bản sao
/// môi trường: tên gán lần đầu trong thân ở lại thân đó, còn tên đã có trước
/// khối mà gán lại trong thân thì ra ngoài vẫn giữ kiểu cũ. Với `repeat`,
/// driver mang giá trị tên đó sang bước sau và ra sau vòng, và đòi cùng shape
/// và dtype. Field không kiểu là cấu hình (`memory`, `can_fail`, ...) và không
/// được kiểm, trừ `KvCache` trong thân `sequence`.
pub fn check_program(program: &Program) -> Vec<TypeError> {
    let mut errors = Vec::new();
    for item in &program.items {
        let body = match item {
            Item::Train(train) => &train.body,
            Item::Infer(infer) => &infer.body,
            Item::Dataset(_) | Item::Memory(_) | Item::Enum(_) | Item::Optimizer(_) => continue,
        };
        let mut scope = Scope::default();
        let mut seen: HashSet<&str> = HashSet::new();
        for stmt in body {
            let (name, ty) = match stmt {
                Stmt::Field(field) => match &field.ty {
                    Some(ty) => (&field.name, ty),
                    None => continue,
                },
                Stmt::Port { name, ty, .. } => (name, ty),
                _ => continue,
            };
            if seen.insert(&name.name) {
                scope.declare(&name.name, type_of(ty));
                continue;
            }
            // Không biết lần khai nào đúng: câu dùng tên này không báo thêm lỗi.
            errors.push(TypeError {
                kind: TypeErrorKind::DuplicateName {
                    name: name.name.clone(),
                },
                span: name.span,
            });
            scope.poison(&name.name);
        }
        check_stmts(&mut scope, body, true, &mut errors);
    }
    errors
}

fn check_stmts(scope: &mut Scope, stmts: &[Stmt], top_level: bool, errors: &mut Vec<TypeError>) {
    for stmt in stmts {
        match stmt {
            Stmt::Field(field) => {
                if top_level {
                    continue;
                }
                let Some(ty) = &field.ty else {
                    if is_kv_cache(field)
                        && let Err(err) = scope.declare_cache(field)
                    {
                        errors.push(err);
                    }
                    continue;
                };
                let name = field.name.name.as_str();
                let Some(value) = &field.value else {
                    scope.declare(name, type_of(ty));
                    continue;
                };
                match scope.eval(value) {
                    Ok(Some(found)) => match type_of(ty) {
                        Some(declared) => {
                            if let Err(err) = check_assign_type(
                                field.span,
                                &declared,
                                &found,
                                is_call_to(value, "sample"),
                            ) {
                                errors.push(err);
                            }
                            scope.declare(name, Some(declared));
                        }
                        None => scope.poison(name),
                    },
                    Ok(None) => scope.poison(name),
                    Err(err) => {
                        errors.push(err);
                        scope.poison(name);
                    }
                }
            }
            Stmt::Port { .. } => {}
            Stmt::Assign {
                target,
                value,
                span,
            } => {
                let result = match append_label(value) {
                    Some(name) => Err(TypeError {
                        kind: TypeErrorKind::StatementCall { name },
                        span: value.span,
                    }),
                    None => scope.eval(value),
                };
                let ExprKind::Name(name) = &target.kind else {
                    if let Err(err) = result {
                        errors.push(err);
                    }
                    continue;
                };
                match result {
                    Ok(Some(found)) => scope.assign(name, found, value, *span, errors),
                    Ok(None) => scope.poison(name),
                    Err(err) => {
                        errors.push(err);
                        scope.poison(name);
                    }
                }
            }
            // Lỗi gán lên từng đích mang span của chính đích đó: lỗi vùng nhớ
            // (U-0302, `regions.rs`) dùng đúng span này nên hai lỗi hòa span
            // và lỗi vùng nhớ thắng ở `check.rs`.
            Stmt::AssignPair { targets, value, .. } => {
                let result = match &value.kind {
                    ExprKind::Call { callee, args } if call_name(callee) == Some("topk") => {
                        if scope.mentions_unknown(value) {
                            Ok(None)
                        } else {
                            check_topk(&scope.env, value.span, args).map(Some)
                        }
                    }
                    // Đa đầu ra khác `topk` chưa có luật: chỉ kiểm biểu thức.
                    _ => scope.eval(value).map(|_| None),
                };
                match result {
                    Ok(Some((values, indices))) if targets.len() == 2 => {
                        scope.assign(&targets[0].name, values, value, targets[0].span, errors);
                        scope.assign(&targets[1].name, indices, value, targets[1].span, errors);
                    }
                    Ok(_) => targets.iter().for_each(|t| scope.poison(&t.name)),
                    Err(err) => {
                        errors.push(err);
                        targets.iter().for_each(|t| scope.poison(&t.name));
                    }
                }
            }
            Stmt::Expr(expr) => {
                if let Err(err) = check_expr_stmt(scope, expr) {
                    errors.push(err);
                }
            }
            Stmt::StopWhen { cond, .. } => {
                if let Err(err) = scope.eval(cond) {
                    errors.push(err);
                }
            }
            // Thân `sequence s` thấy thêm `s.last`, `s.pos` (`i64[1]`, chỉ đọc).
            Stmt::Sequence { name, body, .. } => {
                let mut inner = scope.clone();
                for member in SEQUENCE_MEMBERS {
                    inner.bind(
                        &sequence_key(&name.name, member),
                        TensorType::new(DType::I64, vec![DimType::static_dim(1)]),
                    );
                }
                check_stmts(&mut inner, body, false, errors);
            }
            Stmt::Repeat { body, .. } | Stmt::After { body, .. } => {
                let mut inner = scope.clone();
                check_stmts(&mut inner, body, false, errors);
            }
        }
    }
}

/// Câu biểu thức: `<cache>.append(k, v)` đòi hai token đúng hình của cache
/// (`require_cache_token`); `<port>.append(x)` đòi `x` cùng dtype với port (U-0201) và
/// đúng một phần tử khi mọi chiều của `x` tĩnh (U-0203); lời gọi câu lệnh đi
/// `check_statement_call`; còn lại chỉ cần suy được kiểu.
fn check_expr_stmt(scope: &Scope, expr: &Expr) -> TypeResult<()> {
    if scope.mentions_unknown(expr) {
        return Ok(());
    }
    if let ExprKind::Call { callee, args } = &expr.kind {
        if let ExprKind::Member { base, member } = &callee.kind
            && member.name == "append"
            && let ExprKind::Name(port) = &base.kind
        {
            if let Some(cfg) = scope.env.caches.get(port) {
                expect_arity(expr.span, args, 2)?;
                for (what, arg) in ["k", "v"].into_iter().zip(args) {
                    let found = infer_expr(&scope.env, arg)?;
                    require_cache_token(arg.span, what, port, cfg, &found)?;
                }
                return Ok(());
            }
            expect_arity(expr.span, args, 1)?;
            let target = scope
                .env
                .get(port)
                .cloned()
                .ok_or_else(|| TypeError::unknown_name(base.span, port))?;
            let found = infer_expr(&scope.env, &args[0])?;
            require_same_dtype(expr.span, target.dtype, found.dtype, "append")?;
            let numel = found.shape.iter().try_fold(1u64, |acc, d| match d {
                DimType::Static(n) => Some(acc.saturating_mul(*n)),
                DimType::Dynamic { .. } => None,
            });
            if numel.is_some_and(|n| n != 1) {
                return Err(TypeError::shape(
                    expr.span,
                    &format!("append takes exactly one element per step, found {found}"),
                ));
            }
            return Ok(());
        }
        if let Some(name) = call_name(callee)
            && let Some(result) = check_statement_call(&scope.env, expr.span, name, args)
        {
            return result;
        }
    }
    infer_expr(&scope.env, expr).map(|_| ())
}

/// Kiểm tra một phép hai ngôi trên kiểu tensor đã suy ra: số học từng phần
/// tử (broadcast), so sánh (ra bool) và matmul `@` (`check_matmul_types`).
/// API này tách khỏi AST để planner/dispatcher sau này tái dùng.
pub fn check_binary_op_type(
    span: Span,
    op: BinOp,
    lhs: &TensorType,
    rhs: &TensorType,
) -> TypeResult<TensorType> {
    if matches!(op, BinOp::MatMul) {
        return check_matmul_types(span, lhs, rhs);
    }
    if matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div) {
        require_same_dtype(span, lhs.dtype, rhs.dtype, bin_op_name(&op))?;
        check_binary_dtype(span, lhs.dtype, &op)?;
        let shape = broadcast_shapes(&lhs.shape, &rhs.shape, span)?;
        return Ok(TensorType::new(lhs.dtype, shape));
    }
    require_same_dtype(span, lhs.dtype, rhs.dtype, bin_op_name(&op))?;
    let shape = broadcast_shapes(&lhs.shape, &rhs.shape, span)?;
    Ok(TensorType::new(DType::Bool, shape))
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn integer_helpers_cover_all_dtypes() {
        assert!(is_integer_dtype(DType::I32));
        assert!(!is_integer_dtype(DType::Bool));
        assert!(is_float_dtype(DType::BF16));
    }
}

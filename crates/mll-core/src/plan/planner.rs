//! Planner greedy cho một bước.
//!
//! Thuật toán: sắp tensor theo `size` giảm dần (hòa
//! thì `def` nhỏ hơn trước), mỗi tensor đặt vào khe sớm nhất không xung đột
//! khoảng sống `[def, last]` (tính cả hai đầu mút). Mọi kích thước đều làm
//! tròn lên bội căn lề thực. Verifier (`verifier.rs`) là code riêng, không dùng
//! chung thuật toán này.
//!
//! Chèn copy cho matmul theo hợp đồng `matmul.h`: đầu vào nhận dạng
//! hàng-chính/cột-chính của cblas, đầu ra nhận hàng-chính hoặc cột-chính
//! (cột-chính là hàng-chính của ma trận chuyển vị). Operand nằm
//! ngoài tập đó được vật liệu hoá thành một tensor hàng-chính tổng hợp mới
//! (`<call>:copy:a|b|out`) cùng đưa vào kế hoạch; đầu ra không hàng-chính
//! ghi vào tensor tạm rồi copy ngược lại sau matmul. Khi autocast bật
//! trong `PlanConfig`, bản copy đầu vào cho toán hạng số thực rộng hơn
//! đích nửa còn đồng thời cast về elem đích (xem `autocast_dest_elem`),
//! ở mọi matmul hoặc chỉ ở matmul thuộc `PlanConfig.autocast_ops`.
//! Khi `PlanConfig.retain_matmul_copies` bật, bản copy đầu vào sống tới
//! op_index lớn nhất của step, vì backward của matmul đọc lại nó sau forward.

use crate::autodiff::{
    AutodiffError, BackwardGraph, BinaryKind, ForwardOp, Graph, ReduceGradKind, TensorId,
    build_backward, verify_backward_order,
};
use crate::dtype::DType;
use crate::plan::types::{AlignmentError, KernelPath, MatmulRoute, SessionPlanInput};
use std::collections::{HashMap, HashSet};
use std::fmt;
use std::ops::Range;

/// Một tensor của đồ thị một bước: kích thước lưu trữ, khoảng sống theo chỉ
/// số op. `size_bytes` là kích thước chưa làm tròn; planner làm tròn lên bội
/// căn lề thực.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorSpec {
    pub name: String,
    pub size_bytes: u64,
    pub def: u32,
    pub last: u32,
}

impl TensorSpec {
    pub fn new(name: impl Into<String>, size_bytes: u64, def: u32, last: u32) -> Self {
        TensorSpec {
            name: name.into(),
            size_bytes,
            def,
            last,
        }
    }
}

/// Shape/stride của một toán hạng matmul 2 chiều (stride theo phần tử).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi matmul trong đồ thị: `out = a @ b`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatmulCallSpec {
    pub id: String,
    pub op_index: u32,
    pub a: MatmulOperandSpec,
    pub b: MatmulOperandSpec,
    pub out: MatmulOperandSpec,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CopyOperand {
    A,
    B,
    Out,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CopyTiming {
    BeforeMatmul,
    AfterMatmul,
}

/// Layout đích của một copy do planner chèn: luôn hàng-chính liền.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CopyDestLayout {
    RowMajor,
}

/// Một copy vật liệu hoá do planner chèn quanh một lời gọi matmul.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyInsertion {
    pub call_id: String,
    pub operand: CopyOperand,
    pub source: String,
    pub dest: String,
    pub dest_layout: CopyDestLayout,
    pub timing: CopyTiming,
}

/// Toán hạng hiệu dụng sau khi chèn copy: tên tensor mà dispatcher phải dùng.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveMatmul {
    pub call_id: String,
    pub op_index: u32,
    pub a: String,
    pub b: String,
    pub out: String,
    /// Đường kernel đã chốt lúc lập kế hoạch; dispatcher đọc trường
    /// này để chọn kernel, planner không đổi hành vi copy/layout hiện có.
    pub route: MatmulRoute,
}

/// Loại phép toán binary elementwise v1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryOpKind {
    Add,
    Sub,
    Mul,
    Div,
}

/// Shape/stride của một toán hạng binary 2 chiều (stride theo phần tử).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi binary elementwise trong đồ thị: `out = a \<op\> b`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BinaryCallSpec {
    pub id: String,
    pub op_index: u32,
    pub op: BinaryOpKind,
    pub a: BinaryOperandSpec,
    pub b: BinaryOperandSpec,
    pub out: BinaryOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi binary sau lập kế hoạch: tên tensor
/// mà dispatcher phải dùng. v1 chỉ chấp nhận hàng-chính liền nên không
/// chèn copy và tên giữ nguyên như `BinaryCallSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveBinary {
    pub call_id: String,
    pub op_index: u32,
    pub op: BinaryOpKind,
    pub a: String,
    pub b: String,
    pub out: String,
}

/// Loại phép toán unary elementwise v1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum UnaryOpKind {
    Silu,
    Gelu,
    Relu,
}

/// Shape/stride của một toán hạng unary 2 chiều (stride theo phần tử).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnaryOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi unary elementwise trong đồ thị: `out = <op>(x)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnaryCallSpec {
    pub id: String,
    pub op_index: u32,
    pub op: UnaryOpKind,
    pub x: UnaryOperandSpec,
    pub out: UnaryOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi unary sau lập kế hoạch: tên tensor
/// mà dispatcher phải dùng. v1 chỉ chấp nhận hàng-chính liền nên không
/// chèn copy và tên giữ nguyên như `UnaryCallSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveUnary {
    pub call_id: String,
    pub op_index: u32,
    pub op: UnaryOpKind,
    pub x: String,
    pub out: String,
}

/// Loại phép toán compare elementwise v1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CompareOpKind {
    Minimum,
    Maximum,
    Eq,
    Lt,
}

/// Shape/stride của một toán hạng compare 2 chiều (stride theo phần tử).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompareOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi compare elementwise trong đồ thị: `out = <op>(a, b)`
/// (eq/lt là dạng trung tố tương đương).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompareCallSpec {
    pub id: String,
    pub op_index: u32,
    pub op: CompareOpKind,
    pub a: CompareOperandSpec,
    pub b: CompareOperandSpec,
    pub out: CompareOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi compare sau lập kế hoạch: tên tensor
/// mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ cho kernel so
/// sánh nên không chèn copy và tên giữ nguyên như `CompareCallSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveCompare {
    pub call_id: String,
    pub op_index: u32,
    pub op: CompareOpKind,
    pub a: String,
    pub b: String,
    pub out: String,
}

/// Shape/stride của một toán hạng cast 2 chiều (stride theo phần tử).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CastOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi cast trong đồ thị: `out = cast(x)` (đổi kiểu phần tử,
/// giữ nguyên shape; kích thước phần tử của x và out có thể khác nhau).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CastCallSpec {
    pub id: String,
    pub op_index: u32,
    pub x: CastOperandSpec,
    pub out: CastOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi cast sau lập kế hoạch: tên tensor
/// mà dispatcher phải dùng. v1 chỉ chấp nhận hàng-chính liền nên không
/// chèn copy và tên giữ nguyên như `CastCallSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveCast {
    pub call_id: String,
    pub op_index: u32,
    pub x: String,
    pub out: String,
}

/// Loại phép toán scalar v1: `scale` (nhân một scalar) và `axpy`
/// (`y += alpha * x`, y là toán hạng inout).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScaleAxpyKind {
    Scale,
    Axpy,
}

/// Shape/stride của một toán hạng scalar 2 chiều (stride theo phần tử).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScalarOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi scalar trong đồ thị: `out = scale(x, alpha)` khi
/// [`ScaleAxpyKind::Scale`] (`y_or_out` là đầu ra, khác x), hoặc
/// `y = axpy(y, x, alpha)` khi [`ScaleAxpyKind::Axpy`] (`y_or_out` là y,
/// toán hạng inout bị tích lũy tại chỗ).
#[derive(Debug, Clone, PartialEq)]
pub struct ScaleAxpyCallSpec {
    pub id: String,
    pub op_index: u32,
    pub kind: ScaleAxpyKind,
    pub alpha: f64,
    pub x: ScalarOperandSpec,
    pub y_or_out: ScalarOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi scalar sau lập kế hoạch: tên tensor
/// mà dispatcher phải dùng. `out` là `y_or_out` của call gốc (đầu ra với
/// scale, y inout với axpy). v1 không chèn copy nên tên giữ nguyên như
/// `ScaleAxpyCallSpec`.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveScaleAxpy {
    pub call_id: String,
    pub op_index: u32,
    pub kind: ScaleAxpyKind,
    pub alpha: f64,
    pub x: String,
    pub out: String,
}

/// Shape/stride của một toán hạng softmax 2 chiều (stride theo phần tử).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoftmaxOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi softmax last-dim trong đồ thị: `out = softmax(x)`
/// (softmax trên chiều cuối với `cols` phần tử mỗi hàng).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SoftmaxCallSpec {
    pub id: String,
    pub op_index: u32,
    pub x: SoftmaxOperandSpec,
    pub out: SoftmaxOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi softmax sau lập kế hoạch: tên
/// tensor mà dispatcher phải dùng. v1 chỉ chấp nhận hàng-chính liền nên
/// không chèn copy và tên giữ nguyên như `SoftmaxCallSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveSoftmax {
    pub call_id: String,
    pub op_index: u32,
    pub x: String,
    pub out: String,
}

/// Loại phép toán norm v1: `rmsnorm` (không bias) và `layernorm` (có bias).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NormKind {
    RmsNorm,
    LayerNorm,
}

/// Shape/stride của một toán hạng norm 2 chiều (stride theo phần tử).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NormOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi norm trong đồ thị: `out = rmsnorm(x, weight, eps)` (kind
/// [`NormKind::RmsNorm`], `bias` phải là `None`) hoặc
/// `out = layernorm(x, weight, bias, eps)` (kind [`NormKind::LayerNorm`],
/// `bias` phải là `Some`). `weight`/`bias` là tensor `[1, D]` với
/// `D == x.cols` (kernel layernorm/rmsnorm nhận trọng số 1-D dài D; phiên bản
/// CLI 2D đại diện trọng số là `[1, D]`).
#[derive(Debug, Clone, PartialEq)]
pub struct NormCallSpec {
    pub id: String,
    pub op_index: u32,
    pub kind: NormKind,
    pub eps: f64,
    pub x: NormOperandSpec,
    pub weight: NormOperandSpec,
    pub out: NormOperandSpec,
    pub bias: Option<NormOperandSpec>,
}

/// Toán hạng hiệu dụng của một lời gọi norm sau lập kế hoạch: tên tensor
/// mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ cho kernel norm
/// nên không chèn copy và tên giữ nguyên như `NormCallSpec`; `bias` là tên
/// tensor bias khi kind là layernorm, `None` khi rmsnorm.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveNorm {
    pub call_id: String,
    pub op_index: u32,
    pub kind: NormKind,
    pub eps: f64,
    pub x: String,
    pub weight: String,
    pub bias: Option<String>,
    pub out: String,
}

/// Loại phép toán reduce v1: tổng (`sum`), trung bình (`mean`) và giá
/// trị lớn nhất (`max`) trên toàn tensor về một scalar cùng dtype.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceKind {
    Sum,
    Mean,
    Max,
}

/// Shape/stride của một toán hạng reduce 2 chiều (stride theo phần tử).
/// Toán hạng ra của reduce mã hoá scalar bằng `rows == 1 && cols == 1` với
/// stride `(1, 1)` (numel 1); kernel binding là tensor 0-D (ndim=0) — quy
/// tắc scalar-out được kiểm ở mức spec tại đây.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReduceOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi reduce trong đồ thị: `out = sum(x)` / `mean(x)` / `max(x)`.
/// `out` là scalar `[1, 1]` với stride `(1, 1)` (xem [`ReduceOperandSpec`]);
/// `x` có thể rỗng (numel 0: sum là +0, mean là NaN, max là identity — ngữ
/// nghĩa kernel đứng nguyên, planner chỉ lập kế hoạch).
#[derive(Debug, Clone, PartialEq)]
pub struct ReduceCallSpec {
    pub id: String,
    pub op_index: u32,
    pub kind: ReduceKind,
    pub x: ReduceOperandSpec,
    pub out: ReduceOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi reduce sau lập kế hoạch: tên tensor
/// mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ cho kernel reduce
/// nên không chèn copy và tên giữ nguyên như `ReduceCallSpec`. PlannedTensor
/// của `out` có size đúng 1 phần tử.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveReduce {
    pub call_id: String,
    pub op_index: u32,
    pub kind: ReduceKind,
    pub x: String,
    pub out: String,
}

/// Shape/stride của một toán hạng embedding 2 chiều (stride theo phần tử).
/// Planner chỉ biết kích thước phần tử theo byte, không biết dtype thật:
/// `idx` elem thuộc {4, 8} đứng cho i32/i64 (elem 8 mơ hồ f64-hoặc-i64 và
/// binding sẽ quyết định — cùng lớp mơ hồ elem với norm/reduce), còn
/// `weight`/`out` phải bằng elem nhau và thuộc {1, 2, 4, 8}.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi embedding trong đồ thị: `out = embedding(idx, weight)`.
/// `weight` là bảng `[V, D]` (rows=V, cols=D); `idx` là bảng 2 chiều bất
/// kỳ [rows, cols]; `out` có hình `[idx.rows, idx.cols * weight.cols]`
/// cùng elem với `weight` (quy tắc kiểm ở mức spec, xem
/// `validate_embedding_calls`). `idx` rỗng (numel 0) được phép và cho
/// `out` rỗng; `weight` với V=0 mà `idx` không rỗng là lỗi miền của
/// kernel lúc chạy (D-0401), planner vẫn chấp nhận.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingCallSpec {
    pub id: String,
    pub op_index: u32,
    pub idx: EmbeddingOperandSpec,
    pub weight: EmbeddingOperandSpec,
    pub out: EmbeddingOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi embedding sau lập kế hoạch: tên
/// tensor mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ cho
/// kernel embedding nên không chèn copy và tên giữ nguyên như
/// `EmbeddingCallSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveEmbedding {
    pub call_id: String,
    pub op_index: u32,
    pub idx: String,
    pub weight: String,
    pub out: String,
}

/// Shape/stride của một toán hạng cross_entropy 2 chiều (stride theo phần
/// tử). Planner chỉ biết kích thước phần tử theo byte, không biết dtype
/// thật: `logits` và `out` phải elem 4 (f32), `target` phải elem 8 (i64).
/// Tensor 1-D `[n]` biểu diễn `[n, 1]`, tensor 0-D biểu diễn `[1, 1]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossEntropyOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi cross_entropy trong đồ thị: `out = cross_entropy(logits,
/// target)`, loss trung bình theo hàng. `logits` là f32 `[n, C]` (rows=n,
/// cols=C), `target` là i64 `[n]` biểu diễn `[n, 1]`, `out` là f32 0-D biểu
/// diễn `[1, 1]` (quy tắc kiểm ở mức spec, xem
/// `validate_cross_entropy_calls`). `n = 0` được phép (kernel ghi NaN như
/// mean trên 0 phần tử); nhãn ngoài `[0, C)`, kể cả mọi nhãn khi `C = 0` mà
/// `n > 0`, là lỗi miền của kernel lúc chạy (D-0401), planner vẫn chấp nhận.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrossEntropyCallSpec {
    pub id: String,
    pub op_index: u32,
    pub logits: CrossEntropyOperandSpec,
    pub target: CrossEntropyOperandSpec,
    pub out: CrossEntropyOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi cross_entropy sau lập kế hoạch: tên
/// tensor mà dispatcher phải dùng. v1 chỉ chấp nhận layout liền nên không
/// chèn copy và tên giữ nguyên như `CrossEntropyCallSpec`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveCrossEntropy {
    pub call_id: String,
    pub op_index: u32,
    pub logits: String,
    pub target: String,
    pub out: String,
}

/// Shape/stride của một toán hạng masked_fill 2 chiều (stride theo phần
/// tử). Planner chỉ biết kích thước phần tử theo byte, không biết dtype
/// thật: `x`/`out` phải bằng elem nhau và thuộc {1, 2, 4, 8}, `mask` elem
/// phải bằng 1 (bool theo kích thước).
#[derive(Debug, Clone, PartialEq)]
pub struct MaskedFillOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi masked_fill trong đồ thị: `out = masked_fill(x, mask, value)`.
/// `out` cùng shape và elem với `x`; `mask` (elem 1) broadcast vào `x`
/// theo từng chiều (mỗi chiều của mask bằng chiều tương ứng của x hoặc
/// bằng 1 — quy tắc kiểm ở mức spec, xem `validate_masked_fill_calls`).
#[derive(Debug, Clone, PartialEq)]
pub struct MaskedFillCallSpec {
    pub id: String,
    pub op_index: u32,
    pub value: f64,
    pub x: MaskedFillOperandSpec,
    pub mask: MaskedFillOperandSpec,
    pub out: MaskedFillOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi masked_fill sau lập kế hoạch: tên
/// tensor mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ cho
/// kernel masked_fill nên không chèn copy và tên giữ nguyên như
/// `MaskedFillCallSpec`.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveMaskedFill {
    pub call_id: String,
    pub op_index: u32,
    pub value: f64,
    pub x: String,
    pub mask: String,
    pub out: String,
}

/// Shape/stride của một toán hạng rope 2 chiều (stride theo phần tử).
/// Planner chỉ biết kích thước phần tử theo byte, không biết dtype thật:
/// cả bốn toán hạng phải bằng elem nhau và thuộc {2, 4, 8} (half-split
/// kernel vận hành trên nửa chiều cuối; elem 1 không đủ ý nghĩa số học).
#[derive(Debug, Clone, PartialEq)]
pub struct RopeOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi rope trong đồ thị: `out = rope(x, cos, sin, heads)` (half-split
/// như `ref/rope.h` trong từng head: nửa sau của mỗi head là nửa đầu đã quay).
/// `out` cùng shape và elem với `x`; `heads >= 1` và `x.cols` là bội dương của
/// `2 * heads` (`x.cols / heads` là chiều cuối D của kernel); `cos`/`sin` dùng
/// chung cho mọi head, có `cols == x.cols / heads / 2` và `rows == 1` hoặc
/// `== x.rows` (broadcast theo hàng) — quy tắc kiểm ở mức spec, xem
/// `validate_rope_calls`. Kernel cấm `out` alias với mọi đầu vào;
/// các đầu vào chồng nhau lẫn nhau được phép.
#[derive(Debug, Clone, PartialEq)]
pub struct RopeCallSpec {
    pub id: String,
    pub op_index: u32,
    pub x: RopeOperandSpec,
    pub cos: RopeOperandSpec,
    pub sin: RopeOperandSpec,
    pub out: RopeOperandSpec,
    pub heads: u64,
}

/// Toán hạng hiệu dụng của một lời gọi rope sau lập kế hoạch: tên tensor
/// mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ cho kernel
/// rope nên không chèn copy và tên giữ nguyên như `RopeCallSpec`.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveRope {
    pub call_id: String,
    pub op_index: u32,
    pub x: String,
    pub cos: String,
    pub sin: String,
    pub out: String,
    pub heads: u64,
}

/// Shape/stride của một toán hạng argmax 2 chiều (stride theo phần tử).
/// Planner chỉ biết kích thước phần tử theo byte, không biết dtype thật:
/// `x` elem thuộc {1, 2, 4, 8} (elem 1 ở mức planner bao gồm bool — kernel
/// `mll_argmax` từ chối bool bằng `MLL_E_UNSUPPORTED` ở runner, không phải
/// ở planner; xem hợp đồng `ref/select.h`), còn `out` elem phải bằng 8
/// (i64). Toán hạng ra của argmax mã hoá scalar bằng `rows == 1 && cols == 1`
/// với stride `(1, 1)` (numel 1, size 8 byte); kernel binding là tensor 0-D
/// (ndim=0) — quy tắc scalar-out được kiểm ở mức spec tại đây.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArgmaxOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi argmax trong đồ thị: `out = argmax(x)` (chỉ số phẳng của
/// phần tử cực đại toàn tensor, ra scalar i64). `out` là scalar `[1, 1]`
/// với stride `(1, 1)` và elem 8 (xem [`ArgmaxOperandSpec`]); `x` có thể
/// rỗng (rows == 0 hoặc cols == 0) — planner/verifier chấp nhận và kernel
/// trả `MLL_E_INDEX` ở runner (bước 7: sau shape/dtype, trước data NULL),
/// không reject ở planner để giữ đúng lớp kiểm của kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArgmaxCallSpec {
    pub id: String,
    pub op_index: u32,
    pub x: ArgmaxOperandSpec,
    pub out: ArgmaxOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi argmax sau lập kế hoạch: tên tensor
/// mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ cho kernel
/// argmax nên không chèn copy và tên giữ nguyên như `ArgmaxCallSpec`.
/// PlannedTensor của `out` có size đúng 1 phần tử i64 (8 byte thô).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveArgmax {
    pub call_id: String,
    pub op_index: u32,
    pub x: String,
    pub out: String,
}

/// Shape/stride của một toán hạng dense_attention 2 chiều (stride theo
/// phần tử). Planner chỉ nhận 2-D: không batch — `q`/`out` là `[L, D]`,
/// `k`/`v` là `[S, D]`. Planner chỉ biết kích thước phần tử theo byte,
/// không biết dtype thật: cả bốn toán hạng phải bằng elem nhau và thuộc
/// {2, 4, 8}; kernel chặn dtype cụ thể (int/bool cùng elem) ở runner.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseAttnOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi dense_attention trong đồ thị: `out = dense_attention(q, k,
/// v, scale, is_causal)` ở dạng 2-D không batch (`q` `[L, D]`, `k`/`v`
/// `[S, D]`, `out` `[L, D]`). `scale` là f64 (NaN/±inf hợp lệ; miền bị
/// chặn với elem ∈ {2, 4} xem `validate_dense_attn_calls`); `is_causal`
/// áp mask căn góc trên-trái khi đúng. Kernel cấm `out` alias với mọi
/// đầu vào; các đầu vào chồng nhau lẫn nhau được phép.
#[derive(Debug, Clone, PartialEq)]
pub struct DenseAttnCallSpec {
    pub id: String,
    pub op_index: u32,
    pub q: DenseAttnOperandSpec,
    pub k: DenseAttnOperandSpec,
    pub v: DenseAttnOperandSpec,
    pub out: DenseAttnOperandSpec,
    pub scale: f64,
    pub is_causal: bool,
}

/// Toán hạng hiệu dụng của một lời gọi dense_attention sau lập kế hoạch:
/// tên tensor mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ
/// cho kernel dense_attention nên không chèn copy và tên giữ nguyên như
/// `DenseAttnCallSpec`; `scale`/`is_causal` giữ nguyên giá trị spec.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveDenseAttn {
    pub call_id: String,
    pub op_index: u32,
    pub q: String,
    pub k: String,
    pub v: String,
    pub out: String,
    pub scale: f64,
    pub is_causal: bool,
}

/// Shape/stride của một toán hạng sample 2 chiều (stride theo phần tử).
/// Planner chỉ nhận 2-D: `logits` là `[R, C]`, `out` là `[R, 1]` (mỗi hàng
/// một chỉ số đã chọn). Planner chỉ biết kích thước phần tử theo byte,
/// không biết dtype thật: `logits` elem thuộc {2, 4, 8} — int cùng elem
/// với float lọt qua planner rồi kernel trả `MLL_E_UNSUPPORTED` ở runner
/// (phân lớp elem-size như cast/argmax); `out` elem phải bằng 8 (i64).
/// Bộ sinh SplitMix64 và việc chọn chỉ số của kernel không thuộc
/// planner này.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampleOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi sample trong đồ thị: `out = sample(logits, temperature,
/// top_k, seed)` ở dạng 2-D (`logits` `[R, C]`, `out` `[R, 1]`).
/// `temperature`/`top_k` bị chặn miền ở planner (xem
/// `validate_sample_calls`, mã hoá bằng `SampleShape`); `seed` là u64 của
/// kernel, mọi giá trị đều hợp lệ ở planner. RNG của kernel không thuộc
/// planner: planner chỉ mang `seed` nguyên vẹn vào [`EffectiveSample`].
#[derive(Debug, Clone, PartialEq)]
pub struct SampleCallSpec {
    pub id: String,
    pub op_index: u32,
    pub logits: SampleOperandSpec,
    pub out: SampleOperandSpec,
    pub temperature: f64,
    pub top_k: i64,
    pub seed: u64,
}

/// Toán hạng hiệu dụng của một lời gọi sample sau lập kế hoạch: tên tensor
/// mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ cho kernel
/// sample nên không chèn copy và tên giữ nguyên như `SampleCallSpec`;
/// `temperature`/`top_k`/`seed` giữ nguyên giá trị spec.
#[derive(Debug, Clone, PartialEq)]
pub struct EffectiveSample {
    pub call_id: String,
    pub op_index: u32,
    pub logits: String,
    pub out: String,
    pub temperature: f64,
    pub top_k: i64,
    pub seed: u64,
}

/// Shape/stride của một toán hạng copy tường minh của user op 2 chiều
/// (stride theo phần tử). Đây là copy của user op (`out = copy(src)`),
/// khác hẳn copy do planner chèn quanh matmul (`CopyInsertion` với
/// `CopyOperand`/`CopyDestLayout`/`CopyTiming` ở đầu file): lát này không
/// vật liệu hoá hay copy ngược operand matmul nào, chỉ mô tả hai toán hạng
/// src/out mà user khai báo tường minh. Planner chỉ nhận 2-D: cả hai toán
/// hạng là `[R, C]` cùng hình dạng. Planner chỉ biết kích thước phần tử
/// theo byte, không biết dtype thật: src và out phải bằng elem nhau và
/// thuộc {1, 2, 4, 8} — bool/i8 cùng elem 1 không phân biệt ở planner;
/// kernel xử lý đúng theo dtype thật ở runner (kể cả chuẩn hoá bool
/// khác 0 thành 1 theo `copy.h`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi copy tường minh trong đồ thị: `out = copy(src)` ở dạng
/// 2-D (`src`/`out` cùng `[R, C]`, cùng elem). Đây là user op tường minh,
/// không phải `CopyInsertion` do planner tự chèn quanh matmul. Copy luôn
/// ngoài chỗ: kernel cấm khoảng byte out∩src (kể cả cùng tensor) khi
/// numel > 0 (`copy.h` bước 7); planner không kiểm alias này — verifier
/// chặn bằng `CopyOperandOverlap` (ICE-0501).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyCallSpec {
    pub id: String,
    pub op_index: u32,
    pub src: CopyOperandSpec,
    pub out: CopyOperandSpec,
}

/// Toán hạng hiệu dụng của một lời gọi copy tường minh sau lập kế hoạch:
/// tên tensor mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ cho
/// kernel copy nên không chèn copy phụ và tên giữ nguyên như
/// `CopyCallSpec`. Khác `CopyInsertion` của matmul: đây là chính user op,
/// không có timing/layout đích do planner sinh.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveCopyCall {
    pub call_id: String,
    pub op_index: u32,
    pub src: String,
    pub out: String,
}

/// Shape/stride của một toán hạng topk 2 chiều (stride theo phần tử).
/// Planner chỉ nhận 2-D: `x` là `[R, C]`, còn `values`/`indices` là
/// `[R, k]` (khớp kernel `values.shape == x.shape[:-1]+[k]` của
/// `select.h`). Planner chỉ biết kích thước phần tử theo byte, không biết
/// dtype thật: `x` và `values` phải bằng elem nhau và thuộc {1, 2, 4, 8};
/// `indices` elem phải bằng 8 (i64). Elem 1 gồm bool/i8 không phân biệt ở
/// planner — kernel từ chối bool (`MLL_E_UNSUPPORTED`) còn i8 hợp lệ ở
/// runner (phân lớp elem-size như argmax/cast).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopkOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi topk trong đồ thị: `(values, indices) = topk(x, k)` ở
/// dạng 2-D (`x` `[R, C]`, `values`/`indices` `[R, k]`).
/// `k` là tham số plan `i64`. Phân lớp miền `k`: kernel coi `k` là dữ liệu
/// runtime — `0 <= k <= C` hợp lệ, ngoài miền là `MLL_E_INDEX` kiểm trước
/// `E_SHAPE` chiều cuối (`select.h`); planner chặn miền này typed bằng
/// `TopkShape` thay vì để kernel khi đi qua planner (lệnh kiểm: rows, rồi
/// miền k, rồi cols==k — khớp thứ tự rows/k/chiều-cuối của kernel). Khi
/// không qua planner, kernel vẫn tự kiểm `E_INDEX` ở runner. Kernel cấm
/// `values`∩`indices` và mỗi output∩`x`; planner không kiểm alias này —
/// verifier chặn bằng `TopkOperandOverlap` (ICE-0501). Tie-break chỉ số
/// tăng dần của kernel không thuộc planner: planner chỉ mang `k` nguyên
/// vẹn vào [`EffectiveTopk`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TopkCallSpec {
    pub id: String,
    pub op_index: u32,
    pub x: TopkOperandSpec,
    pub values: TopkOperandSpec,
    pub indices: TopkOperandSpec,
    pub k: i64,
}

/// Toán hạng hiệu dụng của một lời gọi topk sau lập kế hoạch: tên tensor
/// mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ cho kernel
/// topk nên không chèn copy và tên giữ nguyên như `TopkCallSpec`; `k`
/// giữ nguyên giá trị spec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectiveTopk {
    pub call_id: String,
    pub op_index: u32,
    pub x: String,
    pub values: String,
    pub indices: String,
    pub k: i64,
}

/// Shape/stride của một toán hạng paged 2 chiều (stride theo phần tử),
/// dùng chung cho cả paged_attention lẫn paged_kv_write. Planner chỉ nhận
/// 2-D: `q`/`out` là `[N*Hq, D]`, `block_table` là `[B, M]`,
/// `tok_seq`/`ctx_len`/`tok_pos` là `[N, 1]`, `k_new`/`v_new` là
/// `[Ntok*Hkv, D]`. Planner chỉ biết kích thước phần tử theo byte, không biết
/// dtype thật: `q`/`out` (attn) và `k_new`/`v_new` (kv_write) phải bằng
/// elem nhau và thuộc {2, 4, 8}; `block_table`/`tok_seq`/`ctx_len`/
/// `tok_pos` elem phải bằng 4 (i32).
///
/// `kv_cache` KHÔNG phải tensor arena: nó không có operand spec nào trong
/// plan. Descriptor của `kv_cache` do runner dựng tại điểm gọi từ
/// `PoolMemory` view + tham số plan (P suy từ pool, strides contiguous
/// 5-D); planner chỉ biết các tham số hình dạng của cache qua
/// `h_q`/`h_kv`/`page_tokens` trong call spec.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedOperandSpec {
    pub tensor: String,
    pub rows: u64,
    pub cols: u64,
    pub stride0: i64,
    pub stride1: i64,
    pub element_size_bytes: u64,
}

/// Một lời gọi paged_attention trong đồ thị ở dạng 2-D:
/// `out = paged_attention(q, block_table, tok_seq, ctx_len, scale,
/// h_q, h_kv, page_tokens)` với `q`/`out` là `[N*Hq, D]` phẳng,
/// `block_table` là `[B, M]`, `tok_seq`/`ctx_len` là `[N, 1]`.
/// `scale` là f64 (miền theo elem như dense — xem
/// `validate_paged_attn_calls`); `h_q`/`h_kv`/`page_tokens` (= T của
/// kernel) là tham số plan, checked > 0 và `h_q % h_kv == 0` ở planner.
/// `kv_cache` không xuất hiện ở đây (xem [`PagedOperandSpec`]): runner
/// dựng descriptor của nó từ pool thật và chạy qua wrapper checked sẵn
/// có (alias vật lý X-0230 ở `PoolMemory::check_call`).
#[derive(Debug, Clone, PartialEq)]
pub struct PagedAttnCallSpec {
    pub id: String,
    pub op_index: u32,
    pub q: PagedOperandSpec,
    pub out: PagedOperandSpec,
    pub block_table: PagedOperandSpec,
    pub tok_seq: PagedOperandSpec,
    pub ctx_len: PagedOperandSpec,
    pub scale: f64,
    pub h_q: u64,
    pub h_kv: u64,
    pub page_tokens: u64,
}

/// Toán hạng hiệu dụng của một lời gọi paged_attention sau lập kế hoạch:
/// tên tensor mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ
/// cho kernel paged_attention nên không chèn copy và tên giữ nguyên như
/// `PagedAttnCallSpec`; `scale`/`h_q`/`h_kv`/`page_tokens` giữ nguyên giá
/// trị spec. Không có trường `kv_cache`: descriptor đó do runner dựng từ
/// pool (xem [`PagedOperandSpec`]).
#[derive(Debug, Clone, PartialEq)]
pub struct EffectivePagedAttn {
    pub call_id: String,
    pub op_index: u32,
    pub q: String,
    pub out: String,
    pub block_table: String,
    pub tok_seq: String,
    pub ctx_len: String,
    pub scale: f64,
    pub h_q: u64,
    pub h_kv: u64,
    pub page_tokens: u64,
}

/// Một lời gọi paged_kv_write trong đồ thị ở dạng 2-D:
/// `paged_kv_write(k_new, v_new, block_table, tok_seq, tok_pos,
/// h_kv, page_tokens)` với `k_new`/`v_new` là `[Ntok*Hkv, D]`,
/// `block_table` là `[B, M]`, `tok_seq`/`tok_pos` là `[Ntok, 1]`.
/// Không có output arena: ghi thẳng vào pool qua `kv_cache`, vốn không
/// phải tensor arena và không có spec nào trong plan (xem
/// [`PagedOperandSpec`]) — runner dựng descriptor của nó từ pool thật.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PagedKvWriteCallSpec {
    pub id: String,
    pub op_index: u32,
    pub k_new: PagedOperandSpec,
    pub v_new: PagedOperandSpec,
    pub block_table: PagedOperandSpec,
    pub tok_seq: PagedOperandSpec,
    pub tok_pos: PagedOperandSpec,
    pub h_kv: u64,
    pub page_tokens: u64,
}

/// Toán hạng hiệu dụng của một lời gọi paged_kv_write sau lập kế hoạch:
/// tên tensor mà dispatcher phải dùng. v1 chỉ chấp nhận layout hợp lệ
/// cho kernel paged_kv_write nên không chèn copy và tên giữ nguyên như
/// `PagedKvWriteCallSpec`; `h_kv`/`page_tokens` giữ nguyên giá trị spec.
/// Không có arena out: đầu ghi duy nhất là `kv_cache` trong pool, do
/// runner dựng descriptor (xem [`PagedOperandSpec`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EffectivePagedKvWrite {
    pub call_id: String,
    pub op_index: u32,
    pub k_new: String,
    pub v_new: String,
    pub block_table: String,
    pub tok_seq: String,
    pub tok_pos: String,
    pub h_kv: u64,
    pub page_tokens: u64,
}

/// Một tensor đã đặt offset trong vùng `step`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlannedTensor {
    pub name: String,
    pub offset_bytes: u64,
    /// Kích thước đã làm tròn lên bội căn lề (khoảng planner thực chiếm).
    pub size_bytes: u64,
    pub raw_size_bytes: u64,
    pub def: u32,
    pub last: u32,
    pub placement_index: usize,
}

/// Kết quả lập kế hoạch một bước.
///
/// Chỉ `PartialEq`, không `Eq`: `scale_ops` mang `alpha: f64`, nên
/// `Eq` không còn đúng cho toàn bộ struct.
#[derive(Debug, Clone, PartialEq)]
pub struct StepPlan {
    pub alignment_bytes: u64,
    pub tensors: Vec<PlannedTensor>,
    /// `S_step`: đỉnh offset + size đã làm tròn.
    pub s_step_bytes: u64,
    /// Cận dưới: tổng size các tensor cùng sống tại một op, lấy giá trị lớn nhất.
    pub lower_bound_bytes: u64,
    /// Tổng size đã làm tròn nếu cấp riêng từng tensor (giới hạn trên tham chiếu).
    /// Cấp riêng vẫn chịu làm tròn căn lề nên dùng cùng size đã làm tròn như S_step.
    pub separate_bytes: u64,
    pub copies: Vec<CopyInsertion>,
    pub matmuls: Vec<EffectiveMatmul>,
    pub binary_ops: Vec<EffectiveBinary>,
    pub unary_ops: Vec<EffectiveUnary>,
    pub compare_ops: Vec<EffectiveCompare>,
    pub cast_ops: Vec<EffectiveCast>,
    pub scale_ops: Vec<EffectiveScaleAxpy>,
    pub softmax_ops: Vec<EffectiveSoftmax>,
    pub norm_ops: Vec<EffectiveNorm>,
    pub reduce_ops: Vec<EffectiveReduce>,
    pub embedding_ops: Vec<EffectiveEmbedding>,
    pub cross_entropy_ops: Vec<EffectiveCrossEntropy>,
    pub masked_fill_ops: Vec<EffectiveMaskedFill>,
    pub rope_ops: Vec<EffectiveRope>,
    pub argmax_ops: Vec<EffectiveArgmax>,
    pub dense_attn_ops: Vec<EffectiveDenseAttn>,
    pub sample_ops: Vec<EffectiveSample>,
    pub copy_ops: Vec<EffectiveCopyCall>,
    pub topk_ops: Vec<EffectiveTopk>,
    pub paged_attn_ops: Vec<EffectivePagedAttn>,
    pub paged_kv_write_ops: Vec<EffectivePagedKvWrite>,
    /// Đường kernel toàn cục đã chốt lúc lập kế hoạch; runner đọc trường
    /// này để truyền vào dispatch wrapper của cả matmul lẫn binary.
    pub kernel_path: KernelPath,
    /// Đích autocast đã chốt lúc lập kế hoạch: bản sao của
    /// `SessionPlanInput.config.autocast` tại điểm dựng plan duy nhất.
    /// `CopyInsertion` không mang dtype đích (bf16/f16 cùng elem 2 trong
    /// plan), nên runner đọc trường này để biết dtype đích thật của các
    /// cast copy đầu vào do autocast chèn và xử lý out tạm khi kernel
    /// matmul đòi out cùng dtype với toán hạng đã cast.
    pub autocast_dtype: Option<DType>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PlannerError {
    Alignment(AlignmentError),
    InvalidLiveRange {
        tensor: String,
        def: u32,
        last: u32,
    },
    DuplicateTensor {
        name: String,
    },
    DuplicateMatmulCall {
        id: String,
    },
    UnknownTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    SizeOverflow {
        tensor: String,
    },
    MatmulShape {
        call_id: String,
        detail: String,
    },
    InvalidMatmulOperand {
        call_id: String,
        operand: CopyOperand,
        detail: String,
    },
    DuplicateBinaryCall {
        id: String,
    },
    BinaryShape {
        call_id: String,
        detail: String,
    },
    UnknownBinaryTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateUnaryCall {
        id: String,
    },
    UnaryShape {
        call_id: String,
        detail: String,
    },
    UnknownUnaryTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateCompareCall {
        id: String,
    },
    CompareShape {
        call_id: String,
        detail: String,
    },
    UnknownCompareTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateCastCall {
        id: String,
    },
    CastShape {
        call_id: String,
        detail: String,
    },
    UnknownCastTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateScaleAxpyCall {
        id: String,
    },
    ScaleAxpyShape {
        call_id: String,
        detail: String,
    },
    UnknownScaleAxpyTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateSoftmaxCall {
        id: String,
    },
    SoftmaxShape {
        call_id: String,
        detail: String,
    },
    UnknownSoftmaxTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateNormCall {
        id: String,
    },
    NormShape {
        call_id: String,
        detail: String,
    },
    UnknownNormTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateReduceCall {
        id: String,
    },
    ReduceShape {
        call_id: String,
        detail: String,
    },
    UnknownReduceTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateEmbeddingCall {
        id: String,
    },
    EmbeddingShape {
        call_id: String,
        detail: String,
    },
    UnknownEmbeddingTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateCrossEntropyCall {
        id: String,
    },
    CrossEntropyShape {
        call_id: String,
        detail: String,
    },
    UnknownCrossEntropyTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateMaskedFillCall {
        id: String,
    },
    MaskedFillShape {
        call_id: String,
        detail: String,
    },
    UnknownMaskedFillTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateRopeCall {
        id: String,
    },
    RopeShape {
        call_id: String,
        detail: String,
    },
    UnknownRopeTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateArgmaxCall {
        id: String,
    },
    ArgmaxShape {
        call_id: String,
        detail: String,
    },
    UnknownArgmaxTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateDenseAttnCall {
        id: String,
    },
    DenseAttnShape {
        call_id: String,
        detail: String,
    },
    UnknownDenseAttnTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateSampleCall {
        id: String,
    },
    SampleShape {
        call_id: String,
        detail: String,
    },
    UnknownSampleTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateCopyCall {
        id: String,
    },
    CopyShape {
        call_id: String,
        detail: String,
    },
    UnknownCopyTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicateTopkCall {
        id: String,
    },
    TopkShape {
        call_id: String,
        detail: String,
    },
    UnknownTopkTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicatePagedAttnCall {
        id: String,
    },
    PagedAttnShape {
        call_id: String,
        detail: String,
    },
    UnknownPagedAttnTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    DuplicatePagedKvWriteCall {
        id: String,
    },
    PagedKvWriteShape {
        call_id: String,
        detail: String,
    },
    UnknownPagedKvWriteTensor {
        call_id: String,
        operand: CopyOperand,
        name: String,
    },
    /// `build_backward_for_step`: không dựng được backward. `op_kind` là
    /// `kind` của op `Opaque` nằm trên đường tới loss (`minimum`,
    /// `maximum`, `topk_values`, `paged_attn`,
    /// `matmul_copy_not_retained`), `axpy_inplace` cho axpy ở bất kỳ đâu, hoặc
    /// `non_differentiable_loss` khi loss là lá hằng do một op sinh ra;
    /// `call_id` là call của op đó (bảng ở doc của
    /// `build_backward_for_step_typed`).
    UnsupportedBackwardOp {
        call_id: String,
        op_kind: &'static str,
    },
    /// `build_backward_for_step`: tensor loss không có trong
    /// `plan.tensors`, hoặc có ở đó nhưng không được cấp `TensorId` trong
    /// graph (không xuất hiện ở operand/output nào, hoặc chỉ là toán hạng
    /// của op không vào graph như đầu vào của op không khả vi hay của
    /// paged_kv_write).
    UnknownLossTensor {
        name: String,
    },
    /// `build_backward_for_step`: tensor loss không do phép nào của bước sinh
    /// ra (đầu vào, tham số hay hằng), nên không có gì để vi phân.
    LossNotComputed {
        name: String,
    },
    /// `build_backward_for_step`: lỗi của autodiff
    /// (`build_backward`/`verify_backward_order`) hoặc bất biến của
    /// builder (một tên tensor bị định nghĩa lần hai, layernorm không có
    /// bias), kèm văn bản gốc của tầng autodiff khi có.
    BackwardBuild {
        detail: String,
    },
}

/// `op_index` của phần tử đầu có trường `$field` bằng `$id` trong các danh sách lời gọi.
macro_rules! op_index_in {
    ($field:ident == $id:expr, $($list:expr),+) => {
        None$(.or_else(|| $list.iter().find(|c| c.$field == $id).map(|c| c.op_index)))+
    };
}

impl PlanCalls<'_> {
    /// `op_index` của lời gọi có id `call_id`.
    pub fn op_index_of(&self, call_id: &str) -> Option<u32> {
        op_index_in!(
            id == call_id,
            self.matmuls,
            self.binaries,
            self.unaries,
            self.compares,
            self.casts,
            self.scalars,
            self.softmaxes,
            self.norms,
            self.reduces,
            self.embeddings,
            self.cross_entropies,
            self.masked_fills,
            self.ropes,
            self.argmaxes,
            self.dense_attns,
            self.samples,
            self.copies,
            self.topks,
            self.attns,
            self.kv_writes
        )
    }
}

impl StepPlan {
    /// `op_index` của lời gọi có id `call_id`.
    pub fn op_index_of(&self, call_id: &str) -> Option<u32> {
        op_index_in!(
            call_id == call_id,
            self.matmuls,
            self.binary_ops,
            self.unary_ops,
            self.compare_ops,
            self.cast_ops,
            self.scale_ops,
            self.softmax_ops,
            self.norm_ops,
            self.reduce_ops,
            self.embedding_ops,
            self.cross_entropy_ops,
            self.masked_fill_ops,
            self.rope_ops,
            self.argmax_ops,
            self.dense_attn_ops,
            self.sample_ops,
            self.copy_ops,
            self.topk_ops,
            self.paged_attn_ops,
            self.paged_kv_write_ops
        )
    }
}

impl PlannerError {
    /// Id của lời gọi gây lỗi; `None` khi lỗi không thuộc một lời gọi.
    pub fn call_id(&self) -> Option<&str> {
        match self {
            PlannerError::UnknownTensor { call_id, .. }
            | PlannerError::MatmulShape { call_id, .. }
            | PlannerError::InvalidMatmulOperand { call_id, .. }
            | PlannerError::BinaryShape { call_id, .. }
            | PlannerError::UnknownBinaryTensor { call_id, .. }
            | PlannerError::UnaryShape { call_id, .. }
            | PlannerError::UnknownUnaryTensor { call_id, .. }
            | PlannerError::CompareShape { call_id, .. }
            | PlannerError::UnknownCompareTensor { call_id, .. }
            | PlannerError::CastShape { call_id, .. }
            | PlannerError::UnknownCastTensor { call_id, .. }
            | PlannerError::ScaleAxpyShape { call_id, .. }
            | PlannerError::UnknownScaleAxpyTensor { call_id, .. }
            | PlannerError::SoftmaxShape { call_id, .. }
            | PlannerError::UnknownSoftmaxTensor { call_id, .. }
            | PlannerError::NormShape { call_id, .. }
            | PlannerError::UnknownNormTensor { call_id, .. }
            | PlannerError::ReduceShape { call_id, .. }
            | PlannerError::UnknownReduceTensor { call_id, .. }
            | PlannerError::EmbeddingShape { call_id, .. }
            | PlannerError::UnknownEmbeddingTensor { call_id, .. }
            | PlannerError::CrossEntropyShape { call_id, .. }
            | PlannerError::UnknownCrossEntropyTensor { call_id, .. }
            | PlannerError::MaskedFillShape { call_id, .. }
            | PlannerError::UnknownMaskedFillTensor { call_id, .. }
            | PlannerError::RopeShape { call_id, .. }
            | PlannerError::UnknownRopeTensor { call_id, .. }
            | PlannerError::ArgmaxShape { call_id, .. }
            | PlannerError::UnknownArgmaxTensor { call_id, .. }
            | PlannerError::DenseAttnShape { call_id, .. }
            | PlannerError::UnknownDenseAttnTensor { call_id, .. }
            | PlannerError::SampleShape { call_id, .. }
            | PlannerError::UnknownSampleTensor { call_id, .. }
            | PlannerError::CopyShape { call_id, .. }
            | PlannerError::UnknownCopyTensor { call_id, .. }
            | PlannerError::TopkShape { call_id, .. }
            | PlannerError::UnknownTopkTensor { call_id, .. }
            | PlannerError::PagedAttnShape { call_id, .. }
            | PlannerError::UnknownPagedAttnTensor { call_id, .. }
            | PlannerError::PagedKvWriteShape { call_id, .. }
            | PlannerError::UnknownPagedKvWriteTensor { call_id, .. }
            | PlannerError::UnsupportedBackwardOp { call_id, .. } => Some(call_id),
            PlannerError::DuplicateMatmulCall { id }
            | PlannerError::DuplicateBinaryCall { id }
            | PlannerError::DuplicateUnaryCall { id }
            | PlannerError::DuplicateCompareCall { id }
            | PlannerError::DuplicateCastCall { id }
            | PlannerError::DuplicateScaleAxpyCall { id }
            | PlannerError::DuplicateSoftmaxCall { id }
            | PlannerError::DuplicateNormCall { id }
            | PlannerError::DuplicateReduceCall { id }
            | PlannerError::DuplicateEmbeddingCall { id }
            | PlannerError::DuplicateCrossEntropyCall { id }
            | PlannerError::DuplicateMaskedFillCall { id }
            | PlannerError::DuplicateRopeCall { id }
            | PlannerError::DuplicateArgmaxCall { id }
            | PlannerError::DuplicateDenseAttnCall { id }
            | PlannerError::DuplicateSampleCall { id }
            | PlannerError::DuplicateCopyCall { id }
            | PlannerError::DuplicateTopkCall { id }
            | PlannerError::DuplicatePagedAttnCall { id }
            | PlannerError::DuplicatePagedKvWriteCall { id } => Some(id),
            PlannerError::Alignment(_)
            | PlannerError::InvalidLiveRange { .. }
            | PlannerError::DuplicateTensor { .. }
            | PlannerError::SizeOverflow { .. }
            | PlannerError::UnknownLossTensor { .. }
            | PlannerError::LossNotComputed { .. }
            | PlannerError::BackwardBuild { .. } => None,
        }
    }
}

impl fmt::Display for PlannerError {
    /// `match` ở đây liệt kê đủ biến thể và chỉ chọn nhóm; chuỗi nằm ở hàm `fmt_*`
    /// của nhóm, ngay dưới. Biến thể mới phải thêm ở cả hai nơi: trình biên dịch chỉ
    /// bắt được chỗ thiếu ở đây.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlannerError::Alignment(_)
            | PlannerError::InvalidLiveRange { .. }
            | PlannerError::DuplicateTensor { .. }
            | PlannerError::SizeOverflow { .. } => self.fmt_layout(f),
            PlannerError::DuplicateMatmulCall { .. }
            | PlannerError::UnknownTensor { .. }
            | PlannerError::MatmulShape { .. }
            | PlannerError::InvalidMatmulOperand { .. }
            | PlannerError::DuplicateEmbeddingCall { .. }
            | PlannerError::EmbeddingShape { .. }
            | PlannerError::UnknownEmbeddingTensor { .. }
            | PlannerError::DuplicateDenseAttnCall { .. }
            | PlannerError::DenseAttnShape { .. }
            | PlannerError::UnknownDenseAttnTensor { .. } => self.fmt_matrix_ops(f),
            PlannerError::DuplicateBinaryCall { .. }
            | PlannerError::BinaryShape { .. }
            | PlannerError::UnknownBinaryTensor { .. }
            | PlannerError::DuplicateUnaryCall { .. }
            | PlannerError::UnaryShape { .. }
            | PlannerError::UnknownUnaryTensor { .. }
            | PlannerError::DuplicateCompareCall { .. }
            | PlannerError::CompareShape { .. }
            | PlannerError::UnknownCompareTensor { .. }
            | PlannerError::DuplicateCastCall { .. }
            | PlannerError::CastShape { .. }
            | PlannerError::UnknownCastTensor { .. } => self.fmt_elementwise(f),
            PlannerError::DuplicateScaleAxpyCall { .. }
            | PlannerError::ScaleAxpyShape { .. }
            | PlannerError::UnknownScaleAxpyTensor { .. }
            | PlannerError::DuplicateMaskedFillCall { .. }
            | PlannerError::MaskedFillShape { .. }
            | PlannerError::UnknownMaskedFillTensor { .. }
            | PlannerError::DuplicateCopyCall { .. }
            | PlannerError::CopyShape { .. }
            | PlannerError::UnknownCopyTensor { .. } => self.fmt_constant_ops(f),
            PlannerError::DuplicateSoftmaxCall { .. }
            | PlannerError::SoftmaxShape { .. }
            | PlannerError::UnknownSoftmaxTensor { .. }
            | PlannerError::DuplicateNormCall { .. }
            | PlannerError::NormShape { .. }
            | PlannerError::UnknownNormTensor { .. }
            | PlannerError::DuplicateRopeCall { .. }
            | PlannerError::RopeShape { .. }
            | PlannerError::UnknownRopeTensor { .. }
            | PlannerError::DuplicateTopkCall { .. }
            | PlannerError::TopkShape { .. }
            | PlannerError::UnknownTopkTensor { .. } => self.fmt_last_dim(f),
            PlannerError::DuplicateReduceCall { .. }
            | PlannerError::ReduceShape { .. }
            | PlannerError::UnknownReduceTensor { .. }
            | PlannerError::DuplicateCrossEntropyCall { .. }
            | PlannerError::CrossEntropyShape { .. }
            | PlannerError::UnknownCrossEntropyTensor { .. }
            | PlannerError::DuplicateArgmaxCall { .. }
            | PlannerError::ArgmaxShape { .. }
            | PlannerError::UnknownArgmaxTensor { .. }
            | PlannerError::DuplicateSampleCall { .. }
            | PlannerError::SampleShape { .. }
            | PlannerError::UnknownSampleTensor { .. } => self.fmt_reduction(f),
            PlannerError::DuplicatePagedAttnCall { .. }
            | PlannerError::PagedAttnShape { .. }
            | PlannerError::UnknownPagedAttnTensor { .. }
            | PlannerError::DuplicatePagedKvWriteCall { .. }
            | PlannerError::PagedKvWriteShape { .. }
            | PlannerError::UnknownPagedKvWriteTensor { .. } => self.fmt_paged(f),
            PlannerError::UnsupportedBackwardOp { .. }
            | PlannerError::UnknownLossTensor { .. }
            | PlannerError::LossNotComputed { .. }
            | PlannerError::BackwardBuild { .. } => self.fmt_backward(f),
        }
    }
}

impl PlannerError {
    /// Xếp chỗ tensor trong bước: căn lề, khoảng sống, tên trùng và tràn size.
    fn fmt_layout(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlannerError::Alignment(e) => write!(f, "{e}"),
            PlannerError::InvalidLiveRange { tensor, def, last } => {
                write!(f, "tensor {tensor} has invalid live range [{def}, {last}]")
            }
            PlannerError::DuplicateTensor { name } => write!(f, "duplicate tensor {name}"),
            PlannerError::SizeOverflow { tensor } => {
                write!(f, "size overflow for tensor {tensor}")
            }
            _ => unreachable!("error outside this group: {self:?}"),
        }
    }

    /// Matmul, embedding và dense attention.
    fn fmt_matrix_ops(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlannerError::DuplicateMatmulCall { id } => {
                write!(f, "duplicate matmul call {id}")
            }
            PlannerError::UnknownTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "matmul {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::MatmulShape { call_id, detail } => {
                write!(f, "matmul {call_id} shape mismatch: {detail}")
            }
            PlannerError::InvalidMatmulOperand {
                call_id,
                operand,
                detail,
            } => write!(f, "matmul {call_id} operand {operand:?}: {detail}"),
            PlannerError::DuplicateEmbeddingCall { id } => {
                write!(f, "duplicate embedding call {id}")
            }
            PlannerError::EmbeddingShape { call_id, detail } => {
                write!(f, "embedding {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownEmbeddingTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "embedding {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateDenseAttnCall { id } => {
                write!(f, "duplicate dense_attention call {id}")
            }
            PlannerError::DenseAttnShape { call_id, detail } => {
                write!(f, "dense_attention {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownDenseAttnTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "dense_attention {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            _ => unreachable!("error outside this group: {self:?}"),
        }
    }

    /// Binary, unary, so sánh và cast.
    fn fmt_elementwise(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlannerError::DuplicateBinaryCall { id } => {
                write!(f, "duplicate binary call {id}")
            }
            PlannerError::BinaryShape { call_id, detail } => {
                write!(f, "binary {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownBinaryTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "binary {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateUnaryCall { id } => {
                write!(f, "duplicate unary call {id}")
            }
            PlannerError::UnaryShape { call_id, detail } => {
                write!(f, "unary {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownUnaryTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "unary {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateCompareCall { id } => {
                write!(f, "duplicate compare call {id}")
            }
            PlannerError::CompareShape { call_id, detail } => {
                write!(f, "compare {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownCompareTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "compare {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateCastCall { id } => {
                write!(f, "duplicate cast call {id}")
            }
            PlannerError::CastShape { call_id, detail } => {
                write!(f, "cast {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownCastTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "cast {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            _ => unreachable!("error outside this group: {self:?}"),
        }
    }

    /// scale/axpy, masked_fill và copy.
    fn fmt_constant_ops(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlannerError::DuplicateScaleAxpyCall { id } => {
                write!(f, "duplicate scale/axpy call {id}")
            }
            PlannerError::ScaleAxpyShape { call_id, detail } => {
                write!(f, "scale/axpy {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownScaleAxpyTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "scale/axpy {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateMaskedFillCall { id } => {
                write!(f, "duplicate masked_fill call {id}")
            }
            PlannerError::MaskedFillShape { call_id, detail } => {
                write!(f, "masked_fill {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownMaskedFillTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "masked_fill {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateCopyCall { id } => {
                write!(f, "duplicate copy call {id}")
            }
            PlannerError::CopyShape { call_id, detail } => {
                write!(f, "copy {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownCopyTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "copy {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            _ => unreachable!("error outside this group: {self:?}"),
        }
    }

    /// Softmax, norm, rope và topk.
    fn fmt_last_dim(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlannerError::DuplicateSoftmaxCall { id } => {
                write!(f, "duplicate softmax call {id}")
            }
            PlannerError::SoftmaxShape { call_id, detail } => {
                write!(f, "softmax {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownSoftmaxTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "softmax {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateNormCall { id } => {
                write!(f, "duplicate norm call {id}")
            }
            PlannerError::NormShape { call_id, detail } => {
                write!(f, "norm {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownNormTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "norm {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateRopeCall { id } => {
                write!(f, "duplicate rope call {id}")
            }
            PlannerError::RopeShape { call_id, detail } => {
                write!(f, "rope {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownRopeTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "rope {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateTopkCall { id } => {
                write!(f, "duplicate topk call {id}")
            }
            PlannerError::TopkShape { call_id, detail } => {
                write!(f, "topk {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownTopkTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "topk {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            _ => unreachable!("error outside this group: {self:?}"),
        }
    }

    /// Reduce, cross entropy, argmax và sample.
    fn fmt_reduction(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlannerError::DuplicateReduceCall { id } => {
                write!(f, "duplicate reduce call {id}")
            }
            PlannerError::ReduceShape { call_id, detail } => {
                write!(f, "reduce {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownReduceTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "reduce {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateCrossEntropyCall { id } => {
                write!(f, "duplicate cross_entropy call {id}")
            }
            PlannerError::CrossEntropyShape { call_id, detail } => {
                write!(f, "cross_entropy {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownCrossEntropyTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "cross_entropy {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateArgmaxCall { id } => {
                write!(f, "duplicate argmax call {id}")
            }
            PlannerError::ArgmaxShape { call_id, detail } => {
                write!(f, "argmax {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownArgmaxTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "argmax {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicateSampleCall { id } => {
                write!(f, "duplicate sample call {id}")
            }
            PlannerError::SampleShape { call_id, detail } => {
                write!(f, "sample {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownSampleTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "sample {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            _ => unreachable!("error outside this group: {self:?}"),
        }
    }

    /// Paged attention và paged KV write.
    fn fmt_paged(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlannerError::DuplicatePagedAttnCall { id } => {
                write!(f, "duplicate paged_attention call {id}")
            }
            PlannerError::PagedAttnShape { call_id, detail } => {
                write!(f, "paged_attention {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownPagedAttnTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "paged_attention {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            PlannerError::DuplicatePagedKvWriteCall { id } => {
                write!(f, "duplicate paged_kv_write call {id}")
            }
            PlannerError::PagedKvWriteShape { call_id, detail } => {
                write!(f, "paged_kv_write {call_id} shape mismatch: {detail}")
            }
            PlannerError::UnknownPagedKvWriteTensor {
                call_id,
                operand,
                name,
            } => write!(
                f,
                "paged_kv_write {call_id} operand {operand:?} refers to unknown tensor {name}"
            ),
            _ => unreachable!("error outside this group: {self:?}"),
        }
    }

    /// Dựng backward cho bước (`build_backward_for_step`).
    fn fmt_backward(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PlannerError::UnsupportedBackwardOp { call_id, op_kind } => {
                write!(f, "unsupported backward op {op_kind} in call {call_id}")
            }
            PlannerError::UnknownLossTensor { name } => {
                write!(f, "backward loss tensor {name} is not in the plan tensors")
            }
            PlannerError::LossNotComputed { name } => {
                write!(
                    f,
                    "backward loss tensor {name} is not computed by any operation (it is an input, a parameter or a constant), so there is nothing to differentiate"
                )
            }
            PlannerError::BackwardBuild { detail } => {
                write!(f, "backward build failed: {detail}")
            }
            _ => unreachable!("error outside this group: {self:?}"),
        }
    }
}

impl std::error::Error for PlannerError {}

type PlannerResult<T> = Result<T, PlannerError>;

fn round_up(size: u64, alignment: u64, tensor: &str) -> PlannerResult<u64> {
    if alignment == 0 {
        return Err(PlannerError::InvalidLiveRange {
            tensor: tensor.to_string(),
            def: 0,
            last: 0,
        });
    }
    if size == 0 {
        return Ok(0);
    }
    let quotient = size.div_ceil(alignment);
    quotient
        .checked_mul(alignment)
        .ok_or_else(|| PlannerError::SizeOverflow {
            tensor: tensor.to_string(),
        })
}

fn intervals_conflict(a_def: u32, a_last: u32, b_def: u32, b_last: u32) -> bool {
    a_def <= b_last && b_def <= a_last
}

/// Tập layout kernel nhận cho đầu vào, theo `matmul.h`: hàng-chính hoặc
/// cột-chính của cblas. Stride tính theo phần tử.
fn input_layout_accepted(rows: u64, cols: u64, stride0: i64, stride1: i64) -> bool {
    if stride0 < 0 || stride1 < 0 {
        return false;
    }
    let (r, c, s0, s1) = (rows as i128, cols as i128, stride0 as i128, stride1 as i128);
    let row_major = (c == 1 || s1 == 1) && (r == 1 || s0 >= c);
    let col_major = (r == 1 || s0 == 1) && (c == 1 || s1 >= r);
    row_major || col_major
}

/// Tập layout kernel nhận cho đầu ra, theo `matmul.h`: hàng-chính hoặc
/// cột-chính của lát (đối xứng qua chuyển vị). Nhất quán với đường kernel:
/// hàng-chính được ưu tiên khi cả hai cùng thỏa — ở đây tập chấp nhận là
/// hợp của hai dạng nên thứ tự ưu tiên không ảnh hưởng quyết định copy.
/// Stride tính theo phần tử; stride âm luôn ngoài tập như bước kiểm 1 của
/// kernel.
fn output_layout_accepted(rows: u64, cols: u64, stride0: i64, stride1: i64) -> bool {
    if stride0 < 0 || stride1 < 0 {
        return false;
    }
    let (r, c, s0, s1) = (rows as i128, cols as i128, stride0 as i128, stride1 as i128);
    let row_major = (c == 1 || s1 == 1) && (r == 1 || s0 >= c);
    let col_major = (r == 1 || s0 == 1) && (c == 1 || s1 >= r);
    row_major || col_major
}

/// `true` khi mọi phần tử view 2 chiều chạm tới nằm trong `rows*cols` phần tử của
/// lát ([`operand_numel_bytes`]). Stride của chiều dài 1 không tính (không bước);
/// stride âm ở chiều dài hơn 1 đi ra trước phần tử đầu. Toán hạng rỗng không chạm
/// byte nào. Số học i128 checked, tràn coi như không vừa.
fn view_fits_operand_slice(rows: u64, cols: u64, stride0: i64, stride1: i64) -> bool {
    if rows == 0 || cols == 0 {
        return true;
    }
    if (rows > 1 && stride0 < 0) || (cols > 1 && stride1 < 0) {
        return false;
    }
    let (r, c, s0, s1) = (rows as i128, cols as i128, stride0 as i128, stride1 as i128);
    // Chỉ số phần tử xa nhất: (r-1)*s0 + (c-1)*s1.
    let last = (r - 1)
        .checked_mul(s0)
        .zip((c - 1).checked_mul(s1))
        .and_then(|(x, y)| x.checked_add(y));
    matches!((last, r.checked_mul(c)), (Some(last), Some(numel)) if last < numel)
}

/// `true` khi `stride0` đúng bằng `cols` (bước hàng của view hàng-chính liền).
/// `cols > i64::MAX` không bao giờ bằng một `i64`: so sau `try_from`, không ép
/// `as` (ép sẽ quấn vòng thành stride âm và lọt kiểm ở toán hạng rỗng hay một
/// hàng).
fn stride_eq_cols(stride0: i64, cols: u64) -> bool {
    i64::try_from(cols) == Ok(stride0)
}

fn operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &MatmulOperandSpec,
) -> PlannerResult<u64> {
    if spec.element_size_bytes == 0 && spec.rows.checked_mul(spec.cols).unwrap_or(0) > 0 {
        return Err(PlannerError::InvalidMatmulOperand {
            call_id: call_id.to_string(),
            operand,
            detail: "element_size_bytes is zero for a non-empty operand".to_string(),
        });
    }
    spec.rows
        .checked_mul(spec.cols)
        .and_then(|n| n.checked_mul(spec.element_size_bytes))
        .ok_or_else(|| PlannerError::MatmulShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Elem đích của bản copy vật liệu hoá đầu vào khi autocast bật,
/// theo bảng cast đã đối chiếu với cast kernel
/// (`mll-backend-cpu/csrc/ref/cast.h` + đường fast scalar fallback):
/// đích `bf16`/`f16` từ nguồn rộng hơn (elem 4 = f32, elem 8 = f64 trong
/// miền matmul kernel nhận — nguyên i64/i32/i8/bool là
/// `MLL_E_UNSUPPORTED` ở `matmul.h`) được làm tròn RNE một lần từ giá trị
/// chính xác, kể cả f64->f16 (đường nhanh giữ scalar nguyên văn, không
/// qua f32 hai lần). Nguồn nửa (elem 2, gồm cả nửa còn lại bf16<->f16),
/// nguồn nguyên/bool (elem 1) và elem ngoài tập ABI thì không cast lại.
/// Tắt (`None`) hoặc đích không phải nửa là không có cast đích — kiểm
/// hợp lệ của đích thuộc `validate_plan_config`, như các trường cấu hình
/// khác planner không tự kiểm ngoài alignment.
fn autocast_dest_elem(autocast: Option<DType>, source_elem: u64) -> Option<u64> {
    let target = autocast?;
    if !matches!(target, DType::BF16 | DType::F16) {
        return None;
    }
    if matches!(source_elem, 4 | 8) {
        Some(target.size_bytes() as u64)
    } else {
        None
    }
}

/// Đích autocast của một lời gọi matmul ở `op_index`: `autocast`, hoặc
/// `None` khi `autocast_ops` có mà không chứa `op_index`.
fn autocast_for_call(
    autocast: Option<DType>,
    autocast_ops: Option<&Range<u32>>,
    op_index: u32,
) -> Option<DType> {
    autocast.filter(|_| autocast_ops.is_none_or(|ops| ops.contains(&op_index)))
}

/// Số byte của một operand đầu vào tại kích thước phần tử đích cho trước
/// (đường autocast: đích nửa, khác kích thước phần tử nguồn).
fn operand_bytes_with_elem(
    call_id: &str,
    operand: CopyOperand,
    spec: &MatmulOperandSpec,
    elem: u64,
) -> PlannerResult<u64> {
    if elem == 0 && spec.rows.checked_mul(spec.cols).unwrap_or(0) > 0 {
        return Err(PlannerError::InvalidMatmulOperand {
            call_id: call_id.to_string(),
            operand,
            detail: "element_size_bytes is zero for a non-empty operand".to_string(),
        });
    }
    spec.rows
        .checked_mul(spec.cols)
        .and_then(|n| n.checked_mul(elem))
        .ok_or_else(|| PlannerError::MatmulShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

struct Expansion {
    specs: Vec<TensorSpec>,
    copies: Vec<CopyInsertion>,
    matmuls: Vec<EffectiveMatmul>,
}

/// Khóa dedup cho bản copy vật liệu hoá của operand đầu vào.
///
/// Chỉ gồm các operand đầu vào (`A`/`B`): bản copy của đầu ra là vùng ghi
/// riêng cho từng call (`AfterMatmul`) nên không bao giờ tái dùng — dùng
/// chung sẽ làm các call ghi đè lẫn nhau. `dest_layout` luôn là
/// [`CopyDestLayout::RowMajor`] ở đường copy hiện tại, nhưng vẫn nằm trong
/// khóa để không dedup khác layout đích nếu đường này đổi sau này. Phần
/// operand giữ nguyên mô tả của call đầu tiên dùng khóa: cùng tensor +
/// vai trò + layout đích nhưng khác shape/stride/element-size nhìn từ
/// hai call khác nhau vẫn là hai view khác nhau của tensor nguồn, copy
/// hàng-chính tổng hợp chứa dữ liệu theo view đó nên không được gộp.
///
/// `dest_element_size_bytes` là kích thước phần tử của bản copy: elem đích
/// khi call được autocast cast, không thì bằng `element_size_bytes`. Nhờ đó
/// call trong và ngoài phạm vi autocast dù đọc cùng một view cũng không dùng
/// chung bản copy: runner nhận ra cast qua raw size co lại của đích copy.
///
/// `version` là phiên bản nội dung của tensor nguồn lúc call đọc nó (số
/// lần ghi chạy trước lúc đọc, xem [`source_version`]). Tên nguồn có thể
/// bị ghi lại giữa hai lần đọc (tên được gán lại bởi matmul hay bất kỳ op
/// nào khác, hoặc axpy ghi tại chỗ): hai lần đọc khác phiên bản thấy hai
/// nội dung khác nhau, nên chỉ gộp các lần đọc cùng phiên bản. Bản copy
/// chụp nguồn lúc call sở hữu đọc, và không lần ghi nào xen giữa hai lần
/// đọc cùng phiên bản, nên mọi call của nhóm đọc đúng nội dung nguồn.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct InputCopyKey {
    operand: CopyOperand,
    dest_layout: CopyDestLayout,
    tensor: String,
    rows: u64,
    cols: u64,
    stride0: i64,
    stride1: i64,
    element_size_bytes: u64,
    dest_element_size_bytes: u64,
    version: usize,
}

/// Thời điểm trong lịch chạy forward của một step, đúng thứ tự của runner
/// (`run_step_inner` ở dispatch): `(op_index, lớp, vị trí matmul, pha)`.
/// Tại cùng op_index mọi op không phải matmul (lớp 0) chạy trước mọi matmul
/// (lớp 1); các matmul cùng op_index chạy theo vị trí trong danh sách (sắp
/// ổn định theo op_index); trong một matmul, đọc toán hạng (copy
/// `BeforeMatmul`, pha 0) xảy ra trước ghi `out` (kernel rồi copy
/// `AfterMatmul`, pha 1). So sánh tuple từ điển cho đúng thứ tự đó.
type RunTime = (u32, u8, usize, u8);

/// Mọi thời điểm ghi của từng tensor arena trong step, mỗi danh sách đã sắp
/// tăng. Xét đủ mọi op ghi: `out` của mọi loại op, `y_or_out` của
/// scale/axpy (axpy ghi `y` tại chỗ), cả `values` lẫn `indices` của topk, và
/// `out` gốc của matmul (kernel ghi trực tiếp hoặc copy `AfterMatmul` ghi
/// ngay sau kernel, cùng pha 1). paged_kv_write chỉ ghi pool, không ghi
/// tensor arena nào. Đích copy tổng hợp không có mặt: chúng không bao giờ
/// là nguồn của copy đầu vào.
fn collect_write_times<'a>(calls: &PlanCalls<'a>) -> HashMap<&'a str, Vec<RunTime>> {
    let mut writes: HashMap<&'a str, Vec<RunTime>> = HashMap::new();
    let mut other = |name: &'a str, op_index: u32| {
        writes.entry(name).or_default().push((op_index, 0, 0, 0));
    };
    for c in calls.binaries {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.unaries {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.compares {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.casts {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.scalars {
        other(c.y_or_out.tensor.as_str(), c.op_index);
    }
    for c in calls.softmaxes {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.norms {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.reduces {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.embeddings {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.cross_entropies {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.masked_fills {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.ropes {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.argmaxes {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.dense_attns {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.samples {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.copies {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for c in calls.topks {
        other(c.values.tensor.as_str(), c.op_index);
        other(c.indices.tensor.as_str(), c.op_index);
    }
    for c in calls.attns {
        other(c.out.tensor.as_str(), c.op_index);
    }
    for (pos, c) in calls.matmuls.iter().enumerate() {
        writes
            .entry(c.out.tensor.as_str())
            .or_default()
            .push((c.op_index, 1, pos, 1));
    }
    for times in writes.values_mut() {
        times.sort_unstable();
    }
    writes
}

/// Phiên bản nội dung của tensor `name` mà matmul ở vị trí `pos` (op_index
/// `op_index`) đọc: số lần ghi chạy trước lúc nó đọc toán hạng. Hai lần đọc
/// cùng phiên bản thì không lần ghi nào chạy xen giữa. Lần ghi của chính call
/// đó (`x = x @ w`) chạy sau lúc đọc nên không tính.
fn source_version(
    writes: &HashMap<&str, Vec<RunTime>>,
    name: &str,
    op_index: u32,
    pos: usize,
) -> usize {
    let read: RunTime = (op_index, 1, pos, 0);
    writes
        .get(name)
        .map_or(0, |times| times.partition_point(|&t| t < read))
}

/// Vai trò chữ thường dùng trong tên copy tổng hợp (`{call}:copy:a|b`).
/// collect: đường copy đầu vào chỉ lặp qua `A`/`B`; `Out` ở đây là lỗi
/// cấu trúc của planner (copy đầu ra đi đường riêng `AfterMatmul`), nên
/// trả lỗi typed thay vì panic — `expand_matmul_copies` là hàm không
/// panic theo hợp đồng.
fn input_copy_role(call_id: &str, operand: CopyOperand) -> PlannerResult<&'static str> {
    match operand {
        CopyOperand::A => Ok("a"),
        CopyOperand::B => Ok("b"),
        CopyOperand::Out => Err(PlannerError::InvalidMatmulOperand {
            call_id: call_id.to_string(),
            operand,
            detail: "input-copy role requested for output operand".to_string(),
        }),
    }
}

/// `autocast` là đích autocast của call đang xét ([`autocast_for_call`]).
fn input_copy_key(
    operand: CopyOperand,
    spec: &MatmulOperandSpec,
    version: usize,
    autocast: Option<DType>,
) -> InputCopyKey {
    InputCopyKey {
        operand,
        dest_layout: CopyDestLayout::RowMajor,
        tensor: spec.tensor.clone(),
        rows: spec.rows,
        cols: spec.cols,
        stride0: spec.stride0,
        stride1: spec.stride1,
        element_size_bytes: spec.element_size_bytes,
        dest_element_size_bytes: autocast_dest_elem(autocast, spec.element_size_bytes)
            .unwrap_or(spec.element_size_bytes),
        version,
    }
}

/// Chọn đường kernel cho một matmul theo shape, quyết định
/// một lần lúc lập kế hoạch.
///
/// Bảng ngưỡng (hằng số chính là bảng này):
/// - `Own`: `min(M, N) <= 64` hoặc `M == 1`/`N == 1`
///   (điều kiện `M == 1`/`N == 1` đã bị `min(M, N) <= 64` bao gồm với
///   M,N > 0; giữ dạng hằng số tường minh).
/// - Clause `K <= 64 -> Own` đã bỏ: flip-set gồm 5 ô route Own
///   nhờ clause này (trong ma trận đo
///   61 ô); trong đó 2 ô Blas thắng chắc (s=0,140
///   IQR 0,085; s=0,312 IQR 0,089), 3 ô còn lại không kết luận —
///   kết luận bỏ clause dựa trên 2 ô kết luận đó, K không còn là tiêu
///   chí suy Own.
/// - `Blas`: còn lại.
/// - `OwnBatched`: khi có số lát batch > 1 và lát <= 128 mỗi chiều.
///
/// Giới hạn tín hiệu hiện có: `MatmulCallSpec` chỉ mô tả matmul 2D
/// (`planner.rs` khai báo `MatmulCallSpec{a,b,out}` 2D), repo chưa có
/// đường compiler phân rã batch vào planner, nên planner không có số lát
/// batch để suy `OwnBatched` — không bịa trường batch, `OwnBatched` chỉ là
/// phương án dự phòng cho khi spec mang batch sau này. Tương tự,
/// `MatmulOperandSpec` chỉ có `element_size_bytes` (không có dtype):
/// element size 2 gợi ý họ half (`f16`/`bf16`) nhưng không phân biệt được
/// hai loại, nên ngưỡng riêng cho bf16 (`min(M, N) <= 256`) KHÔNG áp dụng;
/// route dựa trên shape thuần (`M = a.rows`, `N = b.cols`; `K = a.cols`
/// không còn là tiêu chí suy Own) và không phân biệt dtype/half.
///
/// Cổng toàn cục `KernelPath` không áp tại đây: hàm thuần này chỉ suy từ
/// shape. `plan_step_calls` nhận `SessionPlanInput` nên áp cổng `Ref` ->
/// `Blas` ở đó; `expand_matmul_copies` giữ nguyên chữ ký nội bộ và ghi route
/// theo shape.
fn matmul_route(m: u64, n: u64, k: u64) -> MatmulRoute {
    const OWN_MIN_DIM_MAX: u64 = 64;
    // OwnBatched dự phòng: batch_slices > 1 && m <= 128 && n <= 128 && k <= 128.
    // Hiện không có tín hiệu batch trong MatmulCallSpec nên nhánh này không
    // bao giờ được chọn; giữ hằng số tại chỗ để bảng ngưỡng đọc được ở đây.
    const OWN_BATCHED_MAX_DIM: u64 = 128;
    let _ = OWN_BATCHED_MAX_DIM;
    // K không còn dùng cho route Own (xem comment phía trên); giữ
    // tham số để chữ ký/call-site không đổi, chỉ bỏ điều kiện.
    let _ = k;
    if m.min(n) <= OWN_MIN_DIM_MAX || m == 1 || n == 1 {
        MatmulRoute::Own
    } else {
        MatmulRoute::Blas
    }
}

/// Đếm trước số lần mỗi khóa copy đầu vào được cần, để quyết
/// dedup (≥2 lần) trước khi tạo spec tổng hợp nào. Đếm dùng cùng điều
/// kiện cần-copy với vòng tạo ở [`expand_matmul_call`] (bỏ qua
/// `empty_result`, `zero_inner`; layout được nhận chỉ bỏ qua khi autocast
/// cũng không áp dụng cho toán hạng đó) nên quyết định copy không đổi.
/// Validation shape/tensor vẫn diễn ra trong vòng tạo như cũ; khóa
/// của call lỗi không bao giờ được dùng vì lỗi trả về ngay ở call đó.
/// Khóa gồm phiên bản nguồn lúc đọc (`source_version`): lần đọc sau một
/// lần ghi nguồn không bao giờ đếm chung với lần đọc trước lần ghi đó.
fn count_input_copy_uses(
    matmuls: &[MatmulCallSpec],
    autocast: Option<DType>,
    autocast_ops: Option<&Range<u32>>,
    writes: &HashMap<&str, Vec<RunTime>>,
) -> HashMap<InputCopyKey, usize> {
    let mut input_copy_uses: HashMap<InputCopyKey, usize> = HashMap::new();
    for (pos, call) in matmuls.iter().enumerate() {
        let empty_result = call.a.rows == 0 || call.b.cols == 0;
        if empty_result {
            continue;
        }
        let zero_inner = call.a.cols == 0;
        let call_autocast = autocast_for_call(autocast, autocast_ops, call.op_index);
        if !zero_inner
            && (!input_layout_accepted(call.a.rows, call.a.cols, call.a.stride0, call.a.stride1)
                || autocast_dest_elem(call_autocast, call.a.element_size_bytes).is_some())
        {
            let version = source_version(writes, &call.a.tensor, call.op_index, pos);
            let key = input_copy_key(CopyOperand::A, &call.a, version, call_autocast);
            *input_copy_uses.entry(key).or_insert(0) += 1;
        }
        if !zero_inner
            && (!input_layout_accepted(call.b.rows, call.b.cols, call.b.stride0, call.b.stride1)
                || autocast_dest_elem(call_autocast, call.b.element_size_bytes).is_some())
        {
            let version = source_version(writes, &call.b.tensor, call.op_index, pos);
            let key = input_copy_key(CopyOperand::B, &call.b, version, call_autocast);
            *input_copy_uses.entry(key).or_insert(0) += 1;
        }
    }
    input_copy_uses
}

/// Chủ sở hữu bản dùng chung cho khóa ≥2 lần (verifier kiểm lại): call
/// có op_index nhỏ nhất trong các call dùng khóa, hòa thì call đứng trước
/// trong `matmuls`. Runner chạy matmul theo op_index tăng (sắp ổn định)
/// và chạy copy `BeforeMatmul` ngay trước call sở hữu, nên chủ sở hữu phải
/// là call chạy đầu tiên của nhóm; lấy lần dùng đầu theo vị trí danh sách
/// thì call op_index nhỏ hơn đứng sau trong danh sách đọc bản copy trước
/// khi bản này được ghi. Tên theo mẫu cũ `{call}:copy:a|b` của call sở
/// hữu. Danh sách có op_index không giảm (mọi chương trình CLI) cho chủ sở
/// hữu đúng là lần dùng đầu tiên như cũ, nên tên, thứ tự synthetic và thứ
/// tự `copies` không đổi; plan không dùng chung không đi qua map này.
/// Giá trị: (vị trí call sở hữu trong `matmuls`, op_index của nó, tên).
fn shared_copy_owners(
    matmuls: &[MatmulCallSpec],
    autocast: Option<DType>,
    autocast_ops: Option<&Range<u32>>,
    writes: &HashMap<&str, Vec<RunTime>>,
    input_copy_uses: &HashMap<InputCopyKey, usize>,
) -> PlannerResult<HashMap<InputCopyKey, (usize, u32, String)>> {
    let mut shared_copy: HashMap<InputCopyKey, (usize, u32, String)> = HashMap::new();
    for (pos, call) in matmuls.iter().enumerate() {
        let empty_result = call.a.rows == 0 || call.b.cols == 0;
        if empty_result {
            continue;
        }
        let zero_inner = call.a.cols == 0;
        let call_autocast = autocast_for_call(autocast, autocast_ops, call.op_index);
        for (operand, spec) in [(CopyOperand::A, &call.a), (CopyOperand::B, &call.b)] {
            if zero_inner
                || (input_layout_accepted(spec.rows, spec.cols, spec.stride0, spec.stride1)
                    && autocast_dest_elem(call_autocast, spec.element_size_bytes).is_none())
            {
                continue;
            }
            let version = source_version(writes, &spec.tensor, call.op_index, pos);
            let key = input_copy_key(operand, spec, version, call_autocast);
            if input_copy_uses.get(&key).copied().unwrap_or(0) >= 2 {
                let role = input_copy_role(&call.id, operand)?;
                // So sánh chặt: hòa op_index giữ call đứng trước (pos tăng dần).
                let earlier = shared_copy
                    .get(&key)
                    .is_none_or(|&(_, owner_op, _)| call.op_index < owner_op);
                if earlier {
                    let name = format!("{}:copy:{}", call.id, role);
                    shared_copy.insert(key, (pos, call.op_index, name));
                }
            }
        }
    }
    Ok(shared_copy)
}

/// Kiểm một matmul trước khi chèn copy, lỗi trả theo đúng thứ tự: shape của
/// a/b/out khớp nhau, toán hạng có trong danh sách tensor và đúng kích thước,
/// view nằm gọn trong lát arena.
fn validate_matmul_call(
    call: &MatmulCallSpec,
    by_name: &HashMap<&str, &TensorSpec>,
) -> PlannerResult<()> {
    if call.a.cols != call.b.rows || call.out.rows != call.a.rows || call.out.cols != call.b.cols {
        return Err(PlannerError::MatmulShape {
            call_id: call.id.clone(),
            detail: format!(
                "a=[{},{}], b=[{},{}], out=[{},{}]",
                call.a.rows, call.a.cols, call.b.rows, call.b.cols, call.out.rows, call.out.cols
            ),
        });
    }
    // Mọi operand phải có trong danh sách tensor và khớp kích thước
    // rows*cols*element_size; thiếu/sai là lỗi planner, không dồn muộn.
    for (operand, spec) in [
        (CopyOperand::A, &call.a),
        (CopyOperand::B, &call.b),
        (CopyOperand::Out, &call.out),
    ] {
        let Some(found) = by_name.get(spec.tensor.as_str()) else {
            return Err(PlannerError::UnknownTensor {
                call_id: call.id.clone(),
                operand,
                name: spec.tensor.clone(),
            });
        };
        let expected = operand_numel_bytes(&call.id, operand, spec)?;
        if found.size_bytes != expected {
            return Err(PlannerError::MatmulShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                    spec.tensor, found.size_bytes, expected
                ),
            });
        }
    }
    // Lát arena cấp rows*cols*elem: view đệm hoặc xen kẽ sẽ khiến kernel hay
    // copy chèn đọc/ghi quá lát. Đặt sau phép kiểm kích thước để lỗi cũ giữ nguyên thứ tự. Áp cho
    // mọi toán hạng có phần tử, kể cả khi kết quả rỗng, để khớp `desc_for` của
    // dispatcher.
    for (operand, spec) in [
        (CopyOperand::A, &call.a),
        (CopyOperand::B, &call.b),
        (CopyOperand::Out, &call.out),
    ] {
        if !view_fits_operand_slice(spec.rows, spec.cols, spec.stride0, spec.stride1) {
            return Err(PlannerError::InvalidMatmulOperand {
                call_id: call.id.clone(),
                operand,
                detail: format!(
                    "tensor {} strides ({},{}) overrun the slice of shape [{},{}]",
                    spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                ),
            });
        }
    }
    Ok(())
}

/// Đích của một bản copy đầu vào cỡ `size` byte: bản dùng chung khi `key` có
/// trong `shared_copy` (lần dùng đầu tạo spec, các lần sau nới khoảng sống),
/// không thì bản riêng của call. Trả tên đích và `true` khi chính call này
/// phải phát `CopyInsertion`.
//
// too_many_arguments: trạng thái vòng tạo của `expand_matmul_copies` được
// truyền rời từng phần, như ở `expand_matmul_call`.
#[allow(clippy::too_many_arguments)]
fn input_copy_dest(
    pos: usize,
    call: &MatmulCallSpec,
    operand: CopyOperand,
    size: u64,
    key: &InputCopyKey,
    shared_copy: &HashMap<InputCopyKey, (usize, u32, String)>,
    shared_copy_span: &mut HashMap<InputCopyKey, (usize, u32, u32)>,
    specs: &mut Vec<TensorSpec>,
) -> PlannerResult<(String, bool)> {
    Ok(match shared_copy.get(key) {
        Some((owner_pos, _, shared)) => match shared_copy_span.get_mut(key) {
            Some((idx, def, last)) => {
                *def = (*def).min(call.op_index);
                *last = (*last).max(call.op_index);
                let shared_name = shared.clone();
                let entry = (*idx, *def, *last);
                specs[entry.0].def = entry.1;
                specs[entry.0].last = entry.2;
                (shared_name, *owner_pos == pos)
            }
            None => {
                let entry = shared.clone();
                let idx = specs.len();
                specs.push(TensorSpec::new(
                    entry.clone(),
                    size,
                    call.op_index,
                    call.op_index,
                ));
                shared_copy_span.insert(key.clone(), (idx, call.op_index, call.op_index));
                (entry, *owner_pos == pos)
            }
        },
        None => {
            let role = input_copy_role(&call.id, operand)?;
            let dest = format!("{}:copy:{}", call.id, role);
            specs.push(TensorSpec::new(
                dest.clone(),
                size,
                call.op_index,
                call.op_index,
            ));
            (dest, true)
        }
    })
}

/// Chèn copy đầu ra cho call có layout `out` không được nhận: kernel ghi vào
/// tensor tổng hợp, copy `AfterMatmul` chép về `out` gốc. Trả tên tensor tổng
/// hợp.
fn insert_output_copy(
    call: &MatmulCallSpec,
    specs: &mut Vec<TensorSpec>,
    copies: &mut Vec<CopyInsertion>,
) -> PlannerResult<String> {
    let dest = format!("{}:copy:out", call.id);
    specs.push(TensorSpec::new(
        dest.clone(),
        operand_numel_bytes(&call.id, CopyOperand::Out, &call.out)?,
        call.op_index,
        call.op_index,
    ));
    copies.push(CopyInsertion {
        call_id: call.id.clone(),
        operand: CopyOperand::Out,
        source: dest.clone(),
        dest: call.out.tensor.clone(),
        dest_layout: CopyDestLayout::RowMajor,
        timing: CopyTiming::AfterMatmul,
    });
    Ok(dest)
}

/// Chèn copy đầu vào (a rồi b) và đầu ra cho một matmul đã qua
/// [`validate_matmul_call`]; trả toán hạng hiệu dụng của nó. `pos` là vị trí
/// của `call` trong danh sách matmul.
#[allow(clippy::too_many_arguments)]
fn expand_matmul_call(
    pos: usize,
    call: &MatmulCallSpec,
    autocast: Option<DType>,
    autocast_ops: Option<&Range<u32>>,
    writes: &HashMap<&str, Vec<RunTime>>,
    shared_copy: &HashMap<InputCopyKey, (usize, u32, String)>,
    shared_copy_span: &mut HashMap<InputCopyKey, (usize, u32, u32)>,
    specs: &mut Vec<TensorSpec>,
    copies: &mut Vec<CopyInsertion>,
) -> PlannerResult<EffectiveMatmul> {
    // M = 0 hoặc N = 0: kernel trả OK trước khi kiểm layout, không cần copy.
    // K = 0 (M,N > 0): kernel vẫn kiểm layout của out trước khi ghi +0,
    // nên chỉ bỏ qua layout của a/b, không bỏ qua layout của out.
    let empty_result = call.a.rows == 0 || call.b.cols == 0;
    let zero_inner = call.a.cols == 0;
    let mut eff_a = call.a.tensor.clone();
    let mut eff_b = call.b.tensor.clone();
    let mut eff_out = call.out.tensor.clone();

    if !empty_result {
        // Operand đầu vào a/b: copy được vật liệu hoá một lần cho
        // mọi call dùng cùng khóa khi dùng ≥2 lần: lần dùng
        // đầu tiên trong danh sách tạo spec tổng hợp (đúng tại vị trí
        // cũ trong `specs`), các lần dùng sau chỉ trỏ operand hiệu
        // dụng vào bản dùng chung và nới khoảng sống [min def,
        // max last], không tạo tensor mới. Chỉ call sở hữu (op_index
        // nhỏ nhất, xem `shared_copy_owners`) phát `CopyInsertion`, tức một
        // lượt đọc+ghi O(numel) cho cả nhóm, chạy trước mọi call đọc.
        // Không giả định nguồn được ghi đúng một lần: tên có thể được
        // gán lại (bởi matmul hay op bất kỳ) hoặc axpy ghi tại chỗ giữa
        // hai lần đọc. Khóa nhóm mang phiên bản nguồn lúc đọc
        // (`source_version` trên lịch ghi `writes`), nên mọi call của một
        // nhóm đọc cùng một nội dung nguồn, đúng nội dung bản copy chụp
        // ở call sở hữu; lần đọc sau một lần ghi thuộc nhóm (và bản
        // copy) khác.
        let call_autocast = autocast_for_call(autocast, autocast_ops, call.op_index);
        for (operand, spec) in [(CopyOperand::A, &call.a), (CopyOperand::B, &call.b)] {
            if zero_inner
                || (input_layout_accepted(spec.rows, spec.cols, spec.stride0, spec.stride1)
                    && autocast_dest_elem(call_autocast, spec.element_size_bytes).is_none())
            {
                continue;
            }
            // Bản copy vừa vật liệu hoá layout vừa cast khi autocast
            // áp dụng: tensor tổng hợp mang kích thước phần tử đích
            // (nửa), runner chạy qua cast kernel theo descriptor đích
            // như các cast-copy hiện hành quanh matmul. Khi không áp
            // dụng, kích thước giữ nguyên theo nguồn như cũ.
            let size = match autocast_dest_elem(call_autocast, spec.element_size_bytes) {
                Some(dest_elem) => operand_bytes_with_elem(&call.id, operand, spec, dest_elem)?,
                None => operand_numel_bytes(&call.id, operand, spec)?,
            };
            let version = source_version(writes, &spec.tensor, call.op_index, pos);
            let key = input_copy_key(operand, spec, version, call_autocast);
            let (dest, needs_insertion) = input_copy_dest(
                pos,
                call,
                operand,
                size,
                &key,
                shared_copy,
                shared_copy_span,
                specs,
            )?;
            if needs_insertion {
                copies.push(CopyInsertion {
                    call_id: call.id.clone(),
                    operand,
                    source: spec.tensor.clone(),
                    dest: dest.clone(),
                    dest_layout: CopyDestLayout::RowMajor,
                    timing: CopyTiming::BeforeMatmul,
                });
            }
            match operand {
                CopyOperand::A => eff_a = dest,
                CopyOperand::B => eff_b = dest,
                CopyOperand::Out => {
                    return Err(PlannerError::InvalidMatmulOperand {
                        call_id: call.id.clone(),
                        operand,
                        detail: "output operand routed through input-copy path".to_string(),
                    });
                }
            }
        }
        if !output_layout_accepted(
            call.out.rows,
            call.out.cols,
            call.out.stride0,
            call.out.stride1,
        ) {
            eff_out = insert_output_copy(call, specs, copies)?;
        }
    }
    Ok(EffectiveMatmul {
        call_id: call.id.clone(),
        op_index: call.op_index,
        a: eff_a,
        b: eff_b,
        out: eff_out,
        route: matmul_route(call.a.rows, call.b.cols, call.a.cols),
    })
}

/// Chèn copy quanh các matmul và trả spec mở rộng (tensor gốc rồi tensor
/// tổng hợp), danh sách copy và toán hạng hiệu dụng. `retain_until` là
/// `Some(op lớn nhất của step)` khi `PlanConfig.retain_matmul_copies` bật:
/// `last` của mọi đích copy `BeforeMatmul` (riêng hay dùng chung) được nới
/// tới giá trị đó. `None` không đổi khoảng sống nào. `writes` là mọi thời
/// điểm ghi của từng tensor trong step ([`collect_write_times`]): bản copy
/// đầu vào chỉ được dùng chung giữa các lần đọc cùng phiên bản nguồn.
/// `autocast` chỉ áp cho matmul thuộc `autocast_ops` (`None` là mọi matmul,
/// xem [`autocast_for_call`]).
fn expand_matmul_copies(
    tensors: &[TensorSpec],
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    autocast: Option<DType>,
    autocast_ops: Option<&Range<u32>>,
    retain_until: Option<u32>,
    writes: &HashMap<&str, Vec<RunTime>>,
) -> PlannerResult<Expansion> {
    let mut specs = tensors.to_vec();
    let mut seen: HashSet<&str> = HashSet::new();
    for spec in &specs {
        if !seen.insert(spec.name.as_str()) {
            return Err(PlannerError::DuplicateTensor {
                name: spec.name.clone(),
            });
        }
    }
    let mut copies = Vec::new();
    let mut effective = Vec::new();
    let mut call_ids: HashSet<&str> = HashSet::new();
    // `by_name` is the caller's single lookup over the same immutable
    // `tensors` (shared with the call validators), built once instead of
    // per matmul call. Synthetic copy tensors appended to `specs` are
    // intentionally not in this map: operand validation only consults the
    // original tensor list.

    let input_copy_uses = count_input_copy_uses(matmuls, autocast, autocast_ops, writes);
    let shared_copy =
        shared_copy_owners(matmuls, autocast, autocast_ops, writes, &input_copy_uses)?;
    // Khoảng sống bản dùng chung = [min def, max last] trên các call dùng
    // nó (mỗi call dùng ở đúng op_index của nó). Các call dedup được chèn
    // vào `shared_copy_span` theo thứ tự vòng tạo; khi bước vào call thứ
    // hai trở đi, spec đã nằm sẵn trong `specs` với khoảng sống tạm của
    // call đầu và được nới tại chỗ — không thêm thuật toán mới.
    let mut shared_copy_span: HashMap<InputCopyKey, (usize, u32, u32)> = HashMap::new();

    for (pos, call) in matmuls.iter().enumerate() {
        if !call_ids.insert(call.id.as_str()) {
            return Err(PlannerError::DuplicateMatmulCall {
                id: call.id.clone(),
            });
        }
        validate_matmul_call(call, by_name)?;
        effective.push(expand_matmul_call(
            pos,
            call,
            autocast,
            autocast_ops,
            writes,
            &shared_copy,
            &mut shared_copy_span,
            &mut specs,
            &mut copies,
        )?);
    }

    // Giữ sống bản copy đầu vào cho backward: kernel backward của matmul đọc
    // lại bản copy sau khi forward xong, nên đích copy không được nhường
    // byte cho tensor nào ghi sau nó trong step. Chỉ đích `BeforeMatmul` được
    // nới; bản dùng chung có đúng một `CopyInsertion` (ở call sở hữu) nên
    // được nới đúng một lần. Chỉ duyệt phần spec tổng hợp (sau `tensors`),
    // nên tensor người dùng trùng tên copy không bị nới; trùng tên đó vẫn bị
    // chối ở kiểm ngay dưới. `max` không bao giờ thu hẹp khoảng sống, và
    // `def` (op_index nhỏ nhất của call đọc bản copy) không vượt op lớn nhất
    // của step, nên `def <= last` giữ nguyên.
    if let Some(until) = retain_until {
        let retained: HashSet<&str> = copies
            .iter()
            .filter(|copy| copy.timing == CopyTiming::BeforeMatmul)
            .map(|copy| copy.dest.as_str())
            .collect();
        for spec in specs.iter_mut().skip(tensors.len()) {
            if retained.contains(spec.name.as_str()) {
                spec.last = spec.last.max(until);
            }
        }
    }

    // Synthetic names must not collide with user tensor names.
    let mut all: HashSet<&str> = HashSet::new();
    for spec in &specs {
        if !all.insert(spec.name.as_str()) {
            return Err(PlannerError::DuplicateTensor {
                name: spec.name.clone(),
            });
        }
    }
    Ok(Expansion {
        specs,
        copies,
        matmuls: effective,
    })
}

fn binary_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &BinaryOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::BinaryShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::BinaryShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::BinaryShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Validate các lời gọi binary trên danh sách tensor gốc và trả toán hạng
/// hiệu dụng. v1: ba toán hạng cùng rows/cols từng đôi một; mỗi toán hạng
/// tồn tại trong `tensors` với `size_bytes == rows*cols*element_size_bytes`
/// (kiểm tra checked); stride phải hàng-chính liền (`stride0 == cols &&
/// stride1 == 1`) cho cả ba — mọi layout khác là lỗi `BinaryShape`, không
/// chèn copy. Tensor rỗng (rows*cols == 0, size 0) được phép.
fn validate_binary_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
) -> PlannerResult<Vec<EffectiveBinary>> {
    let matmul_ids: HashSet<&str> = matmuls.iter().map(|m| m.id.as_str()).collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(binaries.len());
    for call in binaries {
        if !seen.insert(call.id.as_str()) {
            return Err(PlannerError::DuplicateBinaryCall {
                id: call.id.clone(),
            });
        }
        if matmul_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateBinaryCall) cho cùng một
            // lỗi id-trùng: planner và verifier không được báo hai
            // kind khác nhau cho cùng fault.
            return Err(PlannerError::DuplicateBinaryCall {
                id: call.id.clone(),
            });
        }
        // Broadcast: mỗi chiều của a, b bằng nhau hoặc một bên là 1,
        // và out đúng bằng shape kết quả.
        let joins = |a: u64, b: u64, out: u64| {
            (a == b && out == a) || (a == 1 && out == b) || (b == 1 && out == a)
        };
        if !joins(call.a.rows, call.b.rows, call.out.rows)
            || !joins(call.a.cols, call.b.cols, call.out.cols)
        {
            return Err(PlannerError::BinaryShape {
                call_id: call.id.clone(),
                detail: format!(
                    "a=[{},{}], b=[{},{}], out=[{},{}]",
                    call.a.rows,
                    call.a.cols,
                    call.b.rows,
                    call.b.cols,
                    call.out.rows,
                    call.out.cols
                ),
            });
        }
        for (operand, spec) in [
            (CopyOperand::A, &call.a),
            (CopyOperand::B, &call.b),
            (CopyOperand::Out, &call.out),
        ] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownBinaryTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            let expected = binary_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::BinaryShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            if spec.stride1 != 1 || !stride_eq_cols(spec.stride0, spec.cols) {
                return Err(PlannerError::BinaryShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
        effective.push(EffectiveBinary {
            call_id: call.id.clone(),
            op_index: call.op_index,
            op: call.op,
            a: call.a.tensor.clone(),
            b: call.b.tensor.clone(),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn unary_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &UnaryOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::UnaryShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::UnaryShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::UnaryShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Validate các lời gọi unary trên danh sách tensor gốc và trả toán hạng
/// hiệu dụng. v1: x/out cùng rows/cols; mỗi toán hạng tồn tại trong
/// `tensors` với `size_bytes == rows*cols*element_size_bytes` (kiểm tra
/// checked); stride phải hàng-chính liền (`stride0 == cols && stride1 == 1`)
/// cho cả hai — mọi layout khác là lỗi `UnaryShape`, không chèn copy.
/// Tensor rỗng (rows*cols == 0, size 0) được phép.
fn validate_unary_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
) -> PlannerResult<Vec<EffectiveUnary>> {
    let matmul_ids: HashSet<&str> = matmuls.iter().map(|m| m.id.as_str()).collect();
    let binary_ids: HashSet<&str> = binaries.iter().map(|b| b.id.as_str()).collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(unaries.len());
    for call in unaries {
        if !seen.insert(call.id.as_str()) {
            return Err(PlannerError::DuplicateUnaryCall {
                id: call.id.clone(),
            });
        }
        if matmul_ids.contains(call.id.as_str()) || binary_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateUnaryCall).
            return Err(PlannerError::DuplicateUnaryCall {
                id: call.id.clone(),
            });
        }
        if call.x.rows != call.out.rows || call.x.cols != call.out.cols {
            return Err(PlannerError::UnaryShape {
                call_id: call.id.clone(),
                detail: format!(
                    "x=[{},{}], out=[{},{}]",
                    call.x.rows, call.x.cols, call.out.rows, call.out.cols
                ),
            });
        }
        for (operand, spec) in [(CopyOperand::A, &call.x), (CopyOperand::Out, &call.out)] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownUnaryTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            let expected = unary_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::UnaryShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            if spec.stride1 != 1 || !stride_eq_cols(spec.stride0, spec.cols) {
                return Err(PlannerError::UnaryShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
        effective.push(EffectiveUnary {
            call_id: call.id.clone(),
            op_index: call.op_index,
            op: call.op,
            x: call.x.tensor.clone(),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn compare_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &CompareOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::CompareShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::CompareShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::CompareShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Một chiều broadcast: bằng nhau hoặc một phía là 1 (0 chỉ hòa với 0/1).
fn compare_dim_broadcast(a_dim: u64, b_dim: u64) -> Option<u64> {
    if a_dim == b_dim {
        Some(a_dim)
    } else if a_dim == 1 {
        Some(b_dim)
    } else if b_dim == 1 {
        Some(a_dim)
    } else {
        None
    }
}

/// Stride đầu vào compare chấp nhận được cho shape `[rows, cols]`:
/// hàng-chính liền, hoặc stride nhân tử broadcast (0) ở chiều có kích thước
/// 1 tương ứng — gồm cả trường hợp suy biến cả hai chiều bằng 1 (`(0, 0)`).
fn compare_input_stride_accepted(rows: u64, cols: u64, stride0: i64, stride1: i64) -> bool {
    if stride_eq_cols(stride0, cols) && stride1 == 1 {
        return true;
    }
    if rows == 1 && stride0 == 0 && stride1 == 1 {
        return true;
    }
    if cols == 1 && stride_eq_cols(stride0, cols) && stride1 == 0 {
        return true;
    }
    rows == 1 && cols == 1 && stride0 == 0 && stride1 == 0
}

/// Validate các lời gọi compare trên danh sách tensor gốc và trả toán hạng
/// hiệu dụng. v1: shape broadcast theo từng chiều (bằng nhau hoặc một phía
/// bằng 1), out đúng shape broadcast; out phải hàng-chính liền
/// (`stride0 == out.cols && stride1 == 1`); a/b nhận hàng-chính liền hoặc
/// stride broadcast 0 ở chiều kích thước 1. Element size: minimum/maximum
/// cả ba bằng nhau; eq/lt hai đầu vào bằng nhau và out bằng 1 byte. Mỗi
/// toán hạng tồn tại trong `tensors` với `size_bytes` khớp shape đã kiểm
/// tra checked (riêng out của eq/lt có thể khác kích thước phần tử đầu
/// vào). Tensor rỗng (rows*cols == 0, size 0) được phép trong từng
/// toán hạng tuân thủ quy tắc broadcast trên.
fn validate_compare_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
) -> PlannerResult<Vec<EffectiveCompare>> {
    let matmul_ids: HashSet<&str> = matmuls.iter().map(|m| m.id.as_str()).collect();
    let binary_ids: HashSet<&str> = binaries.iter().map(|b| b.id.as_str()).collect();
    let unary_ids: HashSet<&str> = unaries.iter().map(|u| u.id.as_str()).collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(compares.len());
    for call in compares {
        if !seen.insert(call.id.as_str()) {
            return Err(PlannerError::DuplicateCompareCall {
                id: call.id.clone(),
            });
        }
        if matmul_ids.contains(call.id.as_str())
            || binary_ids.contains(call.id.as_str())
            || unary_ids.contains(call.id.as_str())
        {
            // Nhất quán kind với verifier (DuplicateCompareCall).
            return Err(PlannerError::DuplicateCompareCall {
                id: call.id.clone(),
            });
        }
        let (Some(b_rows), Some(b_cols)) = (
            compare_dim_broadcast(call.a.rows, call.b.rows),
            compare_dim_broadcast(call.a.cols, call.b.cols),
        ) else {
            return Err(PlannerError::CompareShape {
                call_id: call.id.clone(),
                detail: format!(
                    "a=[{},{}], b=[{},{}] are not broadcast-compatible",
                    call.a.rows, call.a.cols, call.b.rows, call.b.cols
                ),
            });
        };
        if call.out.rows != b_rows || call.out.cols != b_cols {
            return Err(PlannerError::CompareShape {
                call_id: call.id.clone(),
                detail: format!(
                    "a=[{},{}], b=[{},{}], out=[{},{}] expected broadcast out=[{},{}]",
                    call.a.rows,
                    call.a.cols,
                    call.b.rows,
                    call.b.cols,
                    call.out.rows,
                    call.out.cols,
                    b_rows,
                    b_cols
                ),
            });
        }
        match call.op {
            CompareOpKind::Minimum | CompareOpKind::Maximum => {
                if call.a.element_size_bytes != call.b.element_size_bytes
                    || call.a.element_size_bytes != call.out.element_size_bytes
                {
                    return Err(PlannerError::CompareShape {
                        call_id: call.id.clone(),
                        detail: format!(
                            "minimum/maximum require equal element sizes, got a={}, b={}, out={}",
                            call.a.element_size_bytes,
                            call.b.element_size_bytes,
                            call.out.element_size_bytes
                        ),
                    });
                }
            }
            CompareOpKind::Eq | CompareOpKind::Lt => {
                if call.a.element_size_bytes != call.b.element_size_bytes
                    || call.out.element_size_bytes != 1
                {
                    return Err(PlannerError::CompareShape {
                        call_id: call.id.clone(),
                        detail: format!(
                            "eq/lt require equal input element sizes and out element size 1, got a={}, b={}, out={}",
                            call.a.element_size_bytes,
                            call.b.element_size_bytes,
                            call.out.element_size_bytes
                        ),
                    });
                }
            }
        }
        for (operand, spec) in [
            (CopyOperand::A, &call.a),
            (CopyOperand::B, &call.b),
            (CopyOperand::Out, &call.out),
        ] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownCompareTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            let expected = compare_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::CompareShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            let stride_ok = match operand {
                CopyOperand::Out => spec.stride1 == 1 && stride_eq_cols(spec.stride0, spec.cols),
                _ => {
                    compare_input_stride_accepted(spec.rows, spec.cols, spec.stride0, spec.stride1)
                }
            };
            if !stride_ok {
                return Err(PlannerError::CompareShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has strides stride0={}, stride1={} for shape [{},{}] outside the accepted compare layouts",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
        effective.push(EffectiveCompare {
            call_id: call.id.clone(),
            op_index: call.op_index,
            op: call.op,
            a: call.a.tensor.clone(),
            b: call.b.tensor.clone(),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn cast_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &CastOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::CastShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::CastShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::CastShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Validate các lời gọi cast trên danh sách tensor gốc và trả toán hạng
/// hiệu dụng. v1: x/out cùng rows/cols (kích thước phần tử có thể khác —
/// đó là mục đích của cast); mỗi toán hạng tồn tại trong `tensors` với
/// `size_bytes == rows*cols*element_size_bytes` của chính nó (kiểm tra
/// checked); stride phải hàng-chính liền (`stride0 == cols && stride1 == 1`)
/// cho cả hai — mọi layout khác là lỗi `CastShape`, không chèn copy.
/// Tensor rỗng (rows*cols == 0, size 0) được phép.
fn validate_cast_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
) -> PlannerResult<Vec<EffectiveCast>> {
    let matmul_ids: HashSet<&str> = matmuls.iter().map(|m| m.id.as_str()).collect();
    let binary_ids: HashSet<&str> = binaries.iter().map(|b| b.id.as_str()).collect();
    let unary_ids: HashSet<&str> = unaries.iter().map(|u| u.id.as_str()).collect();
    let compare_ids: HashSet<&str> = compares.iter().map(|c| c.id.as_str()).collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(casts.len());
    for call in casts {
        if !seen.insert(call.id.as_str()) {
            return Err(PlannerError::DuplicateCastCall {
                id: call.id.clone(),
            });
        }
        if matmul_ids.contains(call.id.as_str())
            || binary_ids.contains(call.id.as_str())
            || unary_ids.contains(call.id.as_str())
            || compare_ids.contains(call.id.as_str())
        {
            // Nhất quán kind với verifier (DuplicateCastCall).
            return Err(PlannerError::DuplicateCastCall {
                id: call.id.clone(),
            });
        }
        if call.x.rows != call.out.rows || call.x.cols != call.out.cols {
            return Err(PlannerError::CastShape {
                call_id: call.id.clone(),
                detail: format!(
                    "x=[{},{}], out=[{},{}]",
                    call.x.rows, call.x.cols, call.out.rows, call.out.cols
                ),
            });
        }
        for (operand, spec) in [(CopyOperand::A, &call.x), (CopyOperand::Out, &call.out)] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownCastTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            // Elem size phải thuộc tập dtype ABI {1,2,4,8}: planner
            // không mang dtype nên đây là chốt chặn lớp kế hoạch cho các giá
            // trị vô nghĩa (vd 99) có thể khớp TensorSpec nhưng không ứng
            // được với bất kỳ dtype_code nào ở binding/kernel.
            if !matches!(spec.element_size_bytes, 1 | 2 | 4 | 8) {
                return Err(PlannerError::CastShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has element_size_bytes {}; expected one of {{1,2,4,8}}",
                        spec.tensor, spec.element_size_bytes
                    ),
                });
            }
            let expected = cast_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::CastShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            if spec.stride1 != 1 || !stride_eq_cols(spec.stride0, spec.cols) {
                return Err(PlannerError::CastShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
        effective.push(EffectiveCast {
            call_id: call.id.clone(),
            op_index: call.op_index,
            x: call.x.tensor.clone(),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn scalar_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &ScalarOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::ScaleAxpyShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::ScaleAxpyShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::ScaleAxpyShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Validate các lời gọi scale/axpy trên danh sách tensor gốc và trả toán
/// hạng hiệu dụng. v1:
/// - `alpha` phải hữu hạn; với phần tử không phải 8 byte thì
///   `|alpha| <= f32::MAX` (khớp chốt chặn kernel cho họ f32-kind), còn
///   elem 8 chấp nhận mọi alpha hữu hạn.
/// - Kích thước phần tử của x và y/out bằng nhau và thuộc tập ABI
///   {1,2,4,8}.
/// - Scale: x và out cùng rows/cols. Axpy: x broadcast được vào y theo
///   từng chiều (bằng y hoặc bằng 1), out chính là y.
/// - y/out phải hàng-chính liền (`stride0 == cols && stride1 == 1`); x
///   nhận hàng-chính liền hoặc stride broadcast 0 ở chiều kích thước 1
///   (đúng mẫu stride đầu vào của compare).
///
/// Mỗi toán hạng tồn tại trong `tensors` với
/// `size_bytes == rows*cols*element_size_bytes` (kiểm tra checked).
/// Tensor rỗng (rows*cols == 0, size 0) được phép. Mọi vi phạm
/// shape/alpha/layout là lỗi `ScaleAxpyShape`, thiếu tensor là
/// `UnknownScaleAxpyTensor`; không chèn copy.
fn validate_scale_axpy_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
) -> PlannerResult<Vec<EffectiveScaleAxpy>> {
    let matmul_ids: HashSet<&str> = matmuls.iter().map(|m| m.id.as_str()).collect();
    let binary_ids: HashSet<&str> = binaries.iter().map(|b| b.id.as_str()).collect();
    let unary_ids: HashSet<&str> = unaries.iter().map(|u| u.id.as_str()).collect();
    let compare_ids: HashSet<&str> = compares.iter().map(|c| c.id.as_str()).collect();
    let cast_ids: HashSet<&str> = casts.iter().map(|c| c.id.as_str()).collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(scalars.len());
    for call in scalars {
        if !seen.insert(call.id.as_str()) {
            return Err(PlannerError::DuplicateScaleAxpyCall {
                id: call.id.clone(),
            });
        }
        if matmul_ids.contains(call.id.as_str())
            || binary_ids.contains(call.id.as_str())
            || unary_ids.contains(call.id.as_str())
            || compare_ids.contains(call.id.as_str())
            || cast_ids.contains(call.id.as_str())
        {
            // Nhất quán kind với verifier (DuplicateScaleAxpyCall).
            return Err(PlannerError::DuplicateScaleAxpyCall {
                id: call.id.clone(),
            });
        }
        if !call.alpha.is_finite() {
            return Err(PlannerError::ScaleAxpyShape {
                call_id: call.id.clone(),
                detail: format!("alpha {} is not finite", call.alpha),
            });
        }
        if call.x.element_size_bytes != call.y_or_out.element_size_bytes
            || !matches!(call.x.element_size_bytes, 1 | 2 | 4 | 8)
        {
            return Err(PlannerError::ScaleAxpyShape {
                call_id: call.id.clone(),
                detail: format!(
                    "scale/axpy requires equal element sizes in {{1,2,4,8}}, got x={}, y_or_out={}",
                    call.x.element_size_bytes, call.y_or_out.element_size_bytes
                ),
            });
        }
        if call.x.element_size_bytes != 8 && call.alpha.abs() > f32::MAX as f64 {
            return Err(PlannerError::ScaleAxpyShape {
                call_id: call.id.clone(),
                detail: format!(
                    "alpha {} exceeds f32::MAX for element size {}",
                    call.alpha, call.x.element_size_bytes
                ),
            });
        }
        match call.kind {
            ScaleAxpyKind::Scale => {
                if call.x.rows != call.y_or_out.rows || call.x.cols != call.y_or_out.cols {
                    return Err(PlannerError::ScaleAxpyShape {
                        call_id: call.id.clone(),
                        detail: format!(
                            "x=[{},{}], out=[{},{}]",
                            call.x.rows, call.x.cols, call.y_or_out.rows, call.y_or_out.cols
                        ),
                    });
                }
            }
            ScaleAxpyKind::Axpy => {
                if !(call.x.rows == call.y_or_out.rows || call.x.rows == 1)
                    || !(call.x.cols == call.y_or_out.cols || call.x.cols == 1)
                {
                    return Err(PlannerError::ScaleAxpyShape {
                        call_id: call.id.clone(),
                        detail: format!(
                            "x=[{},{}] does not broadcast into y=[{},{}]",
                            call.x.rows, call.x.cols, call.y_or_out.rows, call.y_or_out.cols
                        ),
                    });
                }
            }
        }
        for (operand, spec) in [
            (CopyOperand::A, &call.x),
            (CopyOperand::Out, &call.y_or_out),
        ] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownScaleAxpyTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            let expected = scalar_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::ScaleAxpyShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            let stride_ok = match operand {
                CopyOperand::Out => spec.stride1 == 1 && stride_eq_cols(spec.stride0, spec.cols),
                _ => {
                    compare_input_stride_accepted(spec.rows, spec.cols, spec.stride0, spec.stride1)
                }
            };
            if !stride_ok {
                return Err(PlannerError::ScaleAxpyShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has strides stride0={}, stride1={} for shape [{},{}] outside the accepted scale/axpy layouts",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
        effective.push(EffectiveScaleAxpy {
            call_id: call.id.clone(),
            op_index: call.op_index,
            kind: call.kind,
            alpha: call.alpha,
            x: call.x.tensor.clone(),
            out: call.y_or_out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn softmax_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &SoftmaxOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::SoftmaxShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::SoftmaxShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::SoftmaxShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Validate các lời gọi softmax trên danh sách tensor gốc và trả toán
/// hạng hiệu dụng. v1: x/out cùng rows/cols từng đôi (last-dim softmax,
/// không broadcast); kích thước phần tử của x và out bằng nhau và thuộc
/// {2,4,8} (họ float của kernel: f16/bf16=2, f32=4, f64=8 — elem 1 là
/// int/bool, kernel trả E_UNSUPPORTED nên bị loại tường minh ở planner).
/// Mỗi toán hạng tồn tại trong `tensors` với
/// `size_bytes == rows*cols*element_size_bytes` (kiểm tra checked);
/// stride phải hàng-chính liền (`stride0 == cols && stride1 == 1`) cho
/// cả hai — gồm cả trường hợp suy biến `cols == 1` khi `stride0 == 1`
/// (kernel out stride0 == 0 hợp lệ ở dim size 1, planner chuẩn hoá về
/// 1). Tensor rỗng (rows*cols == 0, size 0) được phép.
//
// too_many_arguments: như các `validate_*_calls` phía sau, hàm nhận danh sách
// call của từng loại op đứng trước để chặn id trùng chéo loại; gom lại thì
// phải đổi chữ ký cả họ validator.
#[allow(clippy::too_many_arguments)]
fn validate_softmax_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
) -> PlannerResult<Vec<EffectiveSoftmax>> {
    let matmul_ids: HashSet<&str> = matmuls.iter().map(|m| m.id.as_str()).collect();
    let binary_ids: HashSet<&str> = binaries.iter().map(|b| b.id.as_str()).collect();
    let unary_ids: HashSet<&str> = unaries.iter().map(|u| u.id.as_str()).collect();
    let compare_ids: HashSet<&str> = compares.iter().map(|c| c.id.as_str()).collect();
    let cast_ids: HashSet<&str> = casts.iter().map(|c| c.id.as_str()).collect();
    let scalar_ids: HashSet<&str> = scalars.iter().map(|s| s.id.as_str()).collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(softmaxes.len());
    for call in softmaxes {
        if !seen.insert(call.id.as_str()) {
            return Err(PlannerError::DuplicateSoftmaxCall {
                id: call.id.clone(),
            });
        }
        if matmul_ids.contains(call.id.as_str())
            || binary_ids.contains(call.id.as_str())
            || unary_ids.contains(call.id.as_str())
            || compare_ids.contains(call.id.as_str())
            || cast_ids.contains(call.id.as_str())
            || scalar_ids.contains(call.id.as_str())
        {
            // Nhất quán kind với verifier (DuplicateSoftmaxCall).
            return Err(PlannerError::DuplicateSoftmaxCall {
                id: call.id.clone(),
            });
        }
        if call.x.rows != call.out.rows || call.x.cols != call.out.cols {
            return Err(PlannerError::SoftmaxShape {
                call_id: call.id.clone(),
                detail: format!(
                    "x=[{},{}], out=[{},{}]",
                    call.x.rows, call.x.cols, call.out.rows, call.out.cols
                ),
            });
        }
        if call.x.element_size_bytes != call.out.element_size_bytes
            || !matches!(call.x.element_size_bytes, 2 | 4 | 8)
        {
            return Err(PlannerError::SoftmaxShape {
                call_id: call.id.clone(),
                detail: format!(
                    "softmax requires equal x/out element sizes in {{2,4,8}} (f16/bf16, f32, f64), got x={}, out={}",
                    call.x.element_size_bytes, call.out.element_size_bytes
                ),
            });
        }
        for (operand, spec) in [(CopyOperand::A, &call.x), (CopyOperand::Out, &call.out)] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownSoftmaxTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            let expected = softmax_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::SoftmaxShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            if spec.stride1 != 1 || !stride_eq_cols(spec.stride0, spec.cols) {
                return Err(PlannerError::SoftmaxShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
        effective.push(EffectiveSoftmax {
            call_id: call.id.clone(),
            op_index: call.op_index,
            x: call.x.tensor.clone(),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn norm_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &NormOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::NormShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::NormShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::NormShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Stride kiểm tra cho trọng số/bias norm `[1, D]`: `stride0` không bao giờ
/// được dùng ở chiều kích thước 1 nên kernel bỏ qua nó; planner v1 chấp
/// nhận `stride0` thuộc {cols, 0, 1} (contiguous `cols`, hoặc degenerate
/// của tensor `[1, D]`), còn `stride1` luôn phải là 1 trên chiều dài D.
fn norm_weight_stride_accepted(cols: u64, stride0: i64, stride1: i64) -> bool {
    stride1 == 1 && (stride_eq_cols(stride0, cols) || stride0 == 0 || stride0 == 1)
}

/// D lớn nhất của layernorm f64 (D = số cột của x) mà kernel nhận, 2^25.
///
/// Bản Rust của `MLL_LN_MAX_D_F64` trong
/// `crates/mll-backend-cpu/csrc/ref/norm.h` (bước 5a: D lớn hơn trả
/// `MLL_E_UNSUPPORTED`, kể cả khi `numel(out) = 0`); hai bên phải khớp.
/// Planner từ chối trước bằng `NormShape`. `mll-core` không link C nên không
/// đọc được macro; test `crates/mll-backend-cpu/tests/norm_limit.rs` nối hai
/// bên ở đúng biên.
pub const LAYERNORM_MAX_D_F64: u64 = 1 << 25;

/// D lớn nhất của layernorm f32, bf16 và f16 mà kernel nhận, 2^29.
///
/// Bản Rust của `MLL_LN_MAX_D_F32` trong
/// `crates/mll-backend-cpu/csrc/ref/norm.h`; cùng quy ước với
/// [`LAYERNORM_MAX_D_F64`].
pub const LAYERNORM_MAX_D_F32: u64 = 1 << 29;

/// Nhóm tham số của [`validate_norm_calls`]: `bias` có hay không theo `kind`,
/// rồi miền của `eps`.
fn check_norm_params(call: &NormCallSpec) -> PlannerResult<()> {
    match call.kind {
        NormKind::LayerNorm if call.bias.is_none() => {
            return Err(PlannerError::NormShape {
                call_id: call.id.clone(),
                detail: "layernorm requires a bias operand".to_string(),
            });
        }
        NormKind::RmsNorm if call.bias.is_some() => {
            return Err(PlannerError::NormShape {
                call_id: call.id.clone(),
                detail: "rmsnorm forbids a bias operand".to_string(),
            });
        }
        _ => {}
    }
    if !call.eps.is_finite() {
        return Err(PlannerError::NormShape {
            call_id: call.id.clone(),
            detail: format!("eps {} is not finite", call.eps),
        });
    }
    if call.eps < 0.0 {
        return Err(PlannerError::NormShape {
            call_id: call.id.clone(),
            detail: format!("norm requires eps >= 0, got eps {}", call.eps),
        });
    }
    if call.x.element_size_bytes != 8 && call.eps.abs() > f32::MAX as f64 {
        return Err(PlannerError::NormShape {
            call_id: call.id.clone(),
            detail: format!(
                "eps {} exceeds f32::MAX for element size {}",
                call.eps, call.x.element_size_bytes
            ),
        });
    }
    Ok(())
}

/// Nhóm elem của [`validate_norm_calls`]: mọi toán hạng cùng elem với `x`
/// (`elem` là elem của `x`) và thuộc {2, 4, 8}.
fn check_norm_elems(call: &NormCallSpec, elem: u64) -> PlannerResult<()> {
    let bias_elem_ok = call
        .bias
        .as_ref()
        .is_none_or(|b| b.element_size_bytes == elem);
    if call.weight.element_size_bytes != elem
        || call.out.element_size_bytes != elem
        || !bias_elem_ok
        || !matches!(elem, 2 | 4 | 8)
    {
        return Err(PlannerError::NormShape {
            call_id: call.id.clone(),
            detail: format!(
                "norm requires equal x/weight/out(/bias) element sizes in {{2,4,8}} (f16/bf16, f32, f64), got x={}, weight={}, out={}, bias={}",
                call.x.element_size_bytes,
                call.weight.element_size_bytes,
                call.out.element_size_bytes,
                call.bias.as_ref().map_or(0, |b| b.element_size_bytes),
            ),
        });
    }
    Ok(())
}

/// Nhóm hình dạng của [`validate_norm_calls`]: `x` và `out` cùng số hàng, số
/// cột, rồi giới hạn D của layernorm theo `elem`.
fn check_norm_shapes(call: &NormCallSpec, elem: u64) -> PlannerResult<()> {
    if call.x.rows != call.out.rows || call.x.cols != call.out.cols {
        return Err(PlannerError::NormShape {
            call_id: call.id.clone(),
            detail: format!(
                "x=[{},{}], out=[{},{}]",
                call.x.rows, call.x.cols, call.out.rows, call.out.cols
            ),
        });
    }
    // Layernorm D-limit (kernel norm.h step 5a): D == x.cols.
    if matches!(call.kind, NormKind::LayerNorm) {
        let limit = if elem == 8 {
            LAYERNORM_MAX_D_F64
        } else {
            LAYERNORM_MAX_D_F32
        };
        if call.x.cols > limit {
            return Err(PlannerError::NormShape {
                call_id: call.id.clone(),
                detail: format!(
                    "layernorm D limit exceeded for element size {}: D={} exceeds max {}",
                    elem, call.x.cols, limit
                ),
            });
        }
    }
    Ok(())
}

/// Nhóm toán hạng của [`validate_norm_calls`]: từng toán hạng có trong
/// `by_name`, đúng kích thước, rồi đúng hình dạng (`weight`/`bias`) và stride.
fn check_norm_operands(
    call: &NormCallSpec,
    by_name: &HashMap<&str, &TensorSpec>,
) -> PlannerResult<()> {
    // x->A, weight->B, bias->Out, out->Out (xem ghi chú mapping ở `validate_norm_calls`).
    let mut operands: Vec<(CopyOperand, &NormOperandSpec, bool)> = vec![
        (CopyOperand::A, &call.x, false),
        (CopyOperand::B, &call.weight, true),
        (CopyOperand::Out, &call.out, false),
    ];
    if let Some(bias) = &call.bias {
        operands.push((CopyOperand::Out, bias, true));
    }
    for (operand, spec, is_weight_like) in operands {
        let Some(found) = by_name.get(spec.tensor.as_str()) else {
            return Err(PlannerError::UnknownNormTensor {
                call_id: call.id.clone(),
                operand,
                name: spec.tensor.clone(),
            });
        };
        let expected = norm_operand_numel_bytes(&call.id, operand, spec)?;
        if found.size_bytes != expected {
            return Err(PlannerError::NormShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                    spec.tensor, found.size_bytes, expected
                ),
            });
        }
        if is_weight_like {
            if spec.rows != 1 || spec.cols != call.x.cols {
                return Err(PlannerError::NormShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has shape [{},{}]; norm weight/bias must be [1, {}]",
                        spec.tensor, spec.rows, spec.cols, call.x.cols
                    ),
                });
            }
            if !norm_weight_stride_accepted(spec.cols, spec.stride0, spec.stride1) {
                return Err(PlannerError::NormShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride1==1 and stride0 in {{cols, 0, 1}}",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        } else if spec.stride1 != 1 || !stride_eq_cols(spec.stride0, spec.cols) {
            return Err(PlannerError::NormShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                    spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                ),
            });
        }
    }
    Ok(())
}

/// Validate các lời gọi norm trên danh sách tensor gốc và trả toán hạng
/// hiệu dụng. v1: `eps` hữu hạn và >= 0, và khi elem != 8 phải thỏa
/// `|eps| <= f32::MAX` (eps âm: kernel sẽ trả E_ARG, planner chặt hơn và
/// từ chối ngay bằng `NormShape`); kích thước phần tử của mọi toán hạng
/// bằng nhau và thuộc {2,4,8} (họ float của kernel: f16/bf16=2, f32=4,
/// f64=8 — elem 1 bị loại như softmax). Shape: x/out cùng rows/cols;
/// weight/bias là `[1, D]` với `D == x.cols`; x/out phải hàng-chính liền
/// (`stride0 == cols && stride1 == 1`), weight/bias nhận stride degenerate
/// xem [`norm_weight_stride_accepted`]. Layernorm có giới hạn D của kernel:
/// elem 2/4 từ chối `D >` [`LAYERNORM_MAX_D_F32`] (2^29), elem 8 từ chối
/// `D >` [`LAYERNORM_MAX_D_F64`] (2^25). Mỗi toán hạng
/// tồn tại trong `tensors` với `size_bytes == rows*cols*element_size_bytes`
/// (kiểm tra checked). Tensor rỗng (rows*cols == 0, size 0) được phép;
/// `cols == 0` không kích hoạt giới hạn D vì `D == 0` thấp hơn mọi giới
/// hạn. `bias` bắt buộc iff kind là layernorm, bị cấm iff rmsnorm — vi
/// phạm là `NormShape`.
//
// Mapping `CopyOperand` cho [`PlannerError::UnknownNormTensor`]: enum chỉ
// có ba slot A/B/Out nên x->A, weight->B, out->Out, và bias->Out (không có
// slot sạch cho bias; chọn Out và phân biệt bằng tên tensor trong lỗi,
// ghi chú tại chỗ này để không ai phải đoán).
#[allow(clippy::too_many_arguments)]
fn validate_norm_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
) -> PlannerResult<Vec<EffectiveNorm>> {
    let matmul_ids: HashSet<&str> = matmuls.iter().map(|m| m.id.as_str()).collect();
    let binary_ids: HashSet<&str> = binaries.iter().map(|b| b.id.as_str()).collect();
    let unary_ids: HashSet<&str> = unaries.iter().map(|u| u.id.as_str()).collect();
    let compare_ids: HashSet<&str> = compares.iter().map(|c| c.id.as_str()).collect();
    let cast_ids: HashSet<&str> = casts.iter().map(|c| c.id.as_str()).collect();
    let scalar_ids: HashSet<&str> = scalars.iter().map(|s| s.id.as_str()).collect();
    let softmax_ids: HashSet<&str> = softmaxes.iter().map(|s| s.id.as_str()).collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(norms.len());
    for call in norms {
        if !seen.insert(call.id.as_str()) {
            return Err(PlannerError::DuplicateNormCall {
                id: call.id.clone(),
            });
        }
        if matmul_ids.contains(call.id.as_str())
            || binary_ids.contains(call.id.as_str())
            || unary_ids.contains(call.id.as_str())
            || compare_ids.contains(call.id.as_str())
            || cast_ids.contains(call.id.as_str())
            || scalar_ids.contains(call.id.as_str())
            || softmax_ids.contains(call.id.as_str())
        {
            // Nhất quán kind với verifier (DuplicateNormCall).
            return Err(PlannerError::DuplicateNormCall {
                id: call.id.clone(),
            });
        }
        // Thứ tự các nhóm kiểm là thứ tự báo lỗi: giữ nguyên khi sửa.
        check_norm_params(call)?;
        let elem = call.x.element_size_bytes;
        check_norm_elems(call, elem)?;
        check_norm_shapes(call, elem)?;
        check_norm_operands(call, by_name)?;
        effective.push(EffectiveNorm {
            call_id: call.id.clone(),
            op_index: call.op_index,
            kind: call.kind,
            eps: call.eps,
            x: call.x.tensor.clone(),
            weight: call.weight.tensor.clone(),
            bias: call.bias.as_ref().map(|b| b.tensor.clone()),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn reduce_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &ReduceOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::ReduceShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::ReduceShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::ReduceShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Validate các lời gọi reduce trên danh sách tensor gốc và trả toán hạng
/// hiệu dụng. Quy tắc phần tử theo elem (planner chỉ biết elem, không biết
/// dtype thật — elem 8 là f64-hoặc-i64 mơ hồ và binding sẽ quyết định,
/// cùng lớp với norm): x và out phải bằng elem nhau; sum/mean nhận elem
/// thuộc {2,4,8} (elem 1 bị từ chối), max nhận elem thuộc {1,2,4,8}; elem
/// khác là `ReduceShape`. Toán hạng ra phải là scalar-out ở mức spec:
/// rows==1, cols==1, stride (1,1) — kernel binding là tensor 0-D (ndim=0)
/// nhưng planner mã hoá scalar là [1,1] numel 1, nên TensorSpec của out
/// phải có size đúng 1*elem (kiểm checked như mọi toán hạng). x phải
/// hàng-chính liền (stride0==cols && stride1==1); với x rỗng (numel 0)
/// stride0==cols vẫn bắt buộc ở planner dù kernel lỏng hơn (false-reject
/// ở biên rỗng, chấp nhận được ở v1). x rỗng (numel 0) được phép.
//
// Mapping `CopyOperand` cho [`PlannerError::UnknownReduceTensor`]: enum chỉ
// có ba slot A/B/Out nên x->A, out->Out.
#[allow(clippy::too_many_arguments)]
fn validate_reduce_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
) -> PlannerResult<Vec<EffectiveReduce>> {
    let prior_ids: HashSet<&str> = matmuls
        .iter()
        .map(|m| m.id.as_str())
        .chain(binaries.iter().map(|b| b.id.as_str()))
        .chain(unaries.iter().map(|u| u.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|s| s.id.as_str()))
        .chain(softmaxes.iter().map(|s| s.id.as_str()))
        .chain(norms.iter().map(|n| n.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(reduces.len());
    for call in reduces {
        if !seen.insert(call.id.as_str()) || prior_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateReduceCall).
            return Err(PlannerError::DuplicateReduceCall {
                id: call.id.clone(),
            });
        }
        let elem = call.x.element_size_bytes;
        let elem_ok = match call.kind {
            ReduceKind::Sum | ReduceKind::Mean => matches!(elem, 2 | 4 | 8),
            ReduceKind::Max => matches!(elem, 1 | 2 | 4 | 8),
        };
        if call.out.element_size_bytes != elem || !elem_ok {
            return Err(PlannerError::ReduceShape {
                call_id: call.id.clone(),
                detail: format!(
                    "reduce {:?} requires equal x/out element sizes (sum/mean: {{2,4,8}}, max: {{1,2,4,8}}), got x={}, out={}",
                    call.kind, call.x.element_size_bytes, call.out.element_size_bytes
                ),
            });
        }
        if call.out.rows != 1
            || call.out.cols != 1
            || call.out.stride0 != 1
            || call.out.stride1 != 1
        {
            return Err(PlannerError::ReduceShape {
                call_id: call.id.clone(),
                detail: format!(
                    "reduce out must be a scalar operand [1,1] with strides (1,1), got shape [{},{}] strides ({},{})",
                    call.out.rows, call.out.cols, call.out.stride0, call.out.stride1
                ),
            });
        }
        // x->A, out->Out (xem ghi chú mapping ở doc).
        for (operand, spec) in [(CopyOperand::A, &call.x), (CopyOperand::Out, &call.out)] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownReduceTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            let expected = reduce_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::ReduceShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            if operand == CopyOperand::A
                && (spec.stride1 != 1 || !stride_eq_cols(spec.stride0, spec.cols))
            {
                return Err(PlannerError::ReduceShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
        effective.push(EffectiveReduce {
            call_id: call.id.clone(),
            op_index: call.op_index,
            kind: call.kind,
            x: call.x.tensor.clone(),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn embedding_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &EmbeddingOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::EmbeddingShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::EmbeddingShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::EmbeddingShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Validate các lời gọi embedding trên danh sách tensor gốc và trả toán
/// hạng hiệu dụng. Quy tắc phần tử theo elem (planner chỉ biết elem,
/// không biết dtype thật — xem [`EmbeddingOperandSpec`]): `idx` elem thuộc
/// {4, 8} (i32/i64 theo kích thước), `weight` và `out` phải bằng elem
/// nhau và thuộc {1, 2, 4, 8}; elem khác là `EmbeddingShape`. Hình dạng:
/// `weight` là bảng 2 chiều [V, D] (rows=V, cols=D), `idx` 2 chiều bất
/// kỳ, và `out.rows == idx.rows`, `out.cols == idx.cols * weight.cols`
/// (nhân checked; tràn là `EmbeddingShape`). Cả ba toán hạng phải
/// hàng-chính liền (stride0==cols && stride1==1) ở v1 — kernel lỏng hơn
/// (chấp nhận stride bất kỳ) nên đây là false-reject có tài liệu ở mức
/// planner; binding CLI vốn liền nên không mất gì thực tế. Với toán hạng
/// rỗng (numel 0) stride0==cols vẫn bắt buộc ở planner như reduce.
/// `idx` rỗng (numel 0) được phép (out cũng rỗng); `weight` V=0 với `idx`
/// không rỗng được planner chấp nhận — đó là lỗi miền của kernel lúc
/// chạy (D-0401).
//
// Mapping `CopyOperand` cho [`PlannerError::UnknownEmbeddingTensor`]:
// enum chỉ có ba slot A/B/Out nên idx->A, weight->B, out->Out.
#[allow(clippy::too_many_arguments)]
fn validate_embedding_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
    embeddings: &[EmbeddingCallSpec],
) -> PlannerResult<Vec<EffectiveEmbedding>> {
    let prior_ids: HashSet<&str> = matmuls
        .iter()
        .map(|m| m.id.as_str())
        .chain(binaries.iter().map(|b| b.id.as_str()))
        .chain(unaries.iter().map(|u| u.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|s| s.id.as_str()))
        .chain(softmaxes.iter().map(|s| s.id.as_str()))
        .chain(norms.iter().map(|n| n.id.as_str()))
        .chain(reduces.iter().map(|r| r.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(embeddings.len());
    for call in embeddings {
        if !seen.insert(call.id.as_str()) || prior_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateEmbeddingCall).
            return Err(PlannerError::DuplicateEmbeddingCall {
                id: call.id.clone(),
            });
        }
        if !matches!(call.idx.element_size_bytes, 4 | 8) {
            return Err(PlannerError::EmbeddingShape {
                call_id: call.id.clone(),
                detail: format!(
                    "embedding idx requires element size in {{4,8}} (i32/i64), got {}",
                    call.idx.element_size_bytes
                ),
            });
        }
        let weight_elem = call.weight.element_size_bytes;
        if call.out.element_size_bytes != weight_elem || !matches!(weight_elem, 1 | 2 | 4 | 8) {
            return Err(PlannerError::EmbeddingShape {
                call_id: call.id.clone(),
                detail: format!(
                    "embedding requires equal weight/out element sizes in {{1,2,4,8}}, got weight={}, out={}",
                    weight_elem, call.out.element_size_bytes
                ),
            });
        }
        let expected_out_cols = call.idx.cols.checked_mul(call.weight.cols).ok_or_else(|| {
            PlannerError::EmbeddingShape {
                call_id: call.id.clone(),
                detail: format!(
                    "embedding out cols overflow: idx.cols={} * weight.cols={}",
                    call.idx.cols, call.weight.cols
                ),
            }
        })?;
        if call.out.rows != call.idx.rows || call.out.cols != expected_out_cols {
            return Err(PlannerError::EmbeddingShape {
                call_id: call.id.clone(),
                detail: format!(
                    "embedding out shape must be [idx.rows, idx.cols*weight.cols] = [{}, {}], got [{}, {}]",
                    call.idx.rows, expected_out_cols, call.out.rows, call.out.cols
                ),
            });
        }
        // idx->A, weight->B, out->Out (xem ghi chú mapping ở doc).
        for (operand, spec) in [
            (CopyOperand::A, &call.idx),
            (CopyOperand::B, &call.weight),
            (CopyOperand::Out, &call.out),
        ] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownEmbeddingTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            let expected = embedding_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::EmbeddingShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            if spec.stride1 != 1 || !stride_eq_cols(spec.stride0, spec.cols) {
                return Err(PlannerError::EmbeddingShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
        effective.push(EffectiveEmbedding {
            call_id: call.id.clone(),
            op_index: call.op_index,
            idx: call.idx.tensor.clone(),
            weight: call.weight.tensor.clone(),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn cross_entropy_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &CrossEntropyOperandSpec,
) -> PlannerResult<u64> {
    let numel =
        spec.rows
            .checked_mul(spec.cols)
            .ok_or_else(|| PlannerError::CrossEntropyShape {
                call_id: call_id.to_string(),
                detail: format!("operand {operand:?} size overflow"),
            })?;
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::CrossEntropyShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Validate các lời gọi cross_entropy trên danh sách tensor gốc và trả toán
/// hạng hiệu dụng. Quy tắc phần tử theo elem (planner chỉ biết elem, không
/// biết dtype thật — xem [`CrossEntropyOperandSpec`]): `logits` và `out`
/// elem 4 (f32), `target` elem 8 (i64); elem khác là `CrossEntropyShape`.
/// Hình dạng: `logits` là `[n, C]`, `target` là `[n, 1]` (tensor 1-D `[n]`)
/// cùng `n` với `logits`, `out` là `[1, 1]` (0-D); lệch là
/// `CrossEntropyShape`. Cả ba toán hạng phải tồn tại trong `tensors` với
/// `size_bytes == rows*cols*elem` (nhân checked; tràn là
/// `CrossEntropyShape`) và hàng-chính liền (`stride0 == cols`, so không ép
/// kiểu, và `stride1 == 1`) ở v1 — kernel lỏng hơn (nhận stride bất kỳ cho
/// logits/target) nên đây là false-reject có tài liệu như embedding. Id trùng
/// trong lát `cross_entropies` hoặc trùng id của một lời gọi loại khác trong
/// `calls` là `DuplicateCrossEntropyCall`. `n = 0` và `C = 0` được phép ở
/// planner; nhãn ngoài `[0, C)` chỉ biết lúc chạy (kernel trả MLL_E_INDEX,
/// D-0401).
//
// Mapping `CopyOperand` cho [`PlannerError::UnknownCrossEntropyTensor`]:
// enum chỉ có ba slot A/B/Out nên logits->A, target->B, out->Out.
fn validate_cross_entropy_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    calls: &PlanCalls<'_>,
) -> PlannerResult<Vec<EffectiveCrossEntropy>> {
    // Phân rã đủ 20 trường, không dùng `..`: loại op mới thêm vào `PlanCalls`
    // mà quên đưa vào tập id bên dưới là lỗi biên dịch.
    let PlanCalls {
        matmuls,
        binaries,
        unaries,
        compares,
        casts,
        scalars,
        softmaxes,
        norms,
        reduces,
        embeddings,
        cross_entropies,
        masked_fills,
        ropes,
        argmaxes,
        dense_attns,
        samples,
        copies,
        topks,
        attns,
        kv_writes,
    } = *calls;
    let other_ids: HashSet<&str> = matmuls
        .iter()
        .map(|c| c.id.as_str())
        .chain(binaries.iter().map(|c| c.id.as_str()))
        .chain(unaries.iter().map(|c| c.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|c| c.id.as_str()))
        .chain(softmaxes.iter().map(|c| c.id.as_str()))
        .chain(norms.iter().map(|c| c.id.as_str()))
        .chain(reduces.iter().map(|c| c.id.as_str()))
        .chain(embeddings.iter().map(|c| c.id.as_str()))
        .chain(masked_fills.iter().map(|c| c.id.as_str()))
        .chain(ropes.iter().map(|c| c.id.as_str()))
        .chain(argmaxes.iter().map(|c| c.id.as_str()))
        .chain(dense_attns.iter().map(|c| c.id.as_str()))
        .chain(samples.iter().map(|c| c.id.as_str()))
        .chain(copies.iter().map(|c| c.id.as_str()))
        .chain(topks.iter().map(|c| c.id.as_str()))
        .chain(attns.iter().map(|c| c.id.as_str()))
        .chain(kv_writes.iter().map(|c| c.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(cross_entropies.len());
    for call in cross_entropies {
        if !seen.insert(call.id.as_str()) || other_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateCrossEntropyCall).
            return Err(PlannerError::DuplicateCrossEntropyCall {
                id: call.id.clone(),
            });
        }
        let elems = (
            call.logits.element_size_bytes,
            call.target.element_size_bytes,
            call.out.element_size_bytes,
        );
        if elems != (4, 8, 4) {
            return Err(PlannerError::CrossEntropyShape {
                call_id: call.id.clone(),
                detail: format!(
                    "cross_entropy requires element sizes logits=4 (f32), target=8 (i64), out=4 (f32), got logits={}, target={}, out={}",
                    elems.0, elems.1, elems.2
                ),
            });
        }
        if call.target.rows != call.logits.rows || call.target.cols != 1 {
            return Err(PlannerError::CrossEntropyShape {
                call_id: call.id.clone(),
                detail: format!(
                    "cross_entropy target shape must be [logits.rows, 1] = [{}, 1], got [{}, {}]",
                    call.logits.rows, call.target.rows, call.target.cols
                ),
            });
        }
        if call.out.rows != 1 || call.out.cols != 1 {
            return Err(PlannerError::CrossEntropyShape {
                call_id: call.id.clone(),
                detail: format!(
                    "cross_entropy out must be a 0-D scalar represented as [1, 1], got [{}, {}]",
                    call.out.rows, call.out.cols
                ),
            });
        }
        // logits->A, target->B, out->Out (xem ghi chú mapping ở doc).
        for (operand, spec) in [
            (CopyOperand::A, &call.logits),
            (CopyOperand::B, &call.target),
            (CopyOperand::Out, &call.out),
        ] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownCrossEntropyTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            let expected = cross_entropy_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::CrossEntropyShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            // cols > i64::MAX không bao giờ bằng stride0: so sau `try_from`,
            // không ép `as` (ép sẽ quấn vòng âm thầm).
            let stride0_ok = i64::try_from(spec.cols) == Ok(spec.stride0);
            if spec.stride1 != 1 || !stride0_ok {
                return Err(PlannerError::CrossEntropyShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
        effective.push(EffectiveCrossEntropy {
            call_id: call.id.clone(),
            op_index: call.op_index,
            logits: call.logits.tensor.clone(),
            target: call.target.tensor.clone(),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn masked_fill_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &MaskedFillOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::MaskedFillShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::MaskedFillShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::MaskedFillShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Validate các lời gọi masked_fill trên danh sách tensor gốc và trả
/// toán hạng hiệu dụng. Quy tắc phần tử theo elem (planner chỉ biết
/// elem, không biết dtype thật — xem [`MaskedFillOperandSpec`]):
/// `x`/`out` phải bằng elem nhau và thuộc {1, 2, 4, 8}, `mask` elem
/// phải bằng 1 (bool); vi phạm là `MaskedFillShape`. Giá trị `value`:
/// với elem != 8 phải hữu hạn (finite) và |value| <= f32::MAX (NaN/inf
/// và |value| > FLT_MAX bị kernel f32/bf16/f16 từ chối); elem == 8
/// được coi là f64 và chấp nhận mọi giá trị f64 kể cả NaN/inf như
/// kernel. Hình dạng: `out` cùng rows/cols với `x`; `mask` broadcast
/// vào `x` theo từng chiều (mask dim == x dim hoặc == 1, áp cho từng
/// chiều 2D độc lập). Stride: `x`/`out` phải hàng-chính liền
/// (stride0 == cols && stride1 == 1); `mask` nhận stride liên tục
/// chuẩn hoá (cols, 1) hoặc mẫu broadcast chuẩn hoá (0 trên chiều có
/// kích thước 1: stride0 == 0 khi mask.rows == 1, stride1 == 0 khi
/// mask.cols == 1) — cả hai dạng đều đọc đúng cùng dữ liệu lưu trữ.
/// Cả ba toán hạng phải tồn tại trong `tensors` với
/// `size_bytes == rows*cols*element_size_bytes` (kiểm tra checked;
/// mask có thể nhỏ hơn x khi broadcast). Tensor rỗng (numel 0) được
/// phép.
//
// Mapping `CopyOperand` cho [`PlannerError::UnknownMaskedFillTensor`]:
// enum chỉ có ba slot A/B/Out nên x->A, mask->B, out->Out.
#[allow(clippy::too_many_arguments)]
fn validate_masked_fill_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
    embeddings: &[EmbeddingCallSpec],
    masked_fills: &[MaskedFillCallSpec],
) -> PlannerResult<Vec<EffectiveMaskedFill>> {
    let prior_ids: HashSet<&str> = matmuls
        .iter()
        .map(|m| m.id.as_str())
        .chain(binaries.iter().map(|b| b.id.as_str()))
        .chain(unaries.iter().map(|u| u.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|s| s.id.as_str()))
        .chain(softmaxes.iter().map(|s| s.id.as_str()))
        .chain(norms.iter().map(|n| n.id.as_str()))
        .chain(reduces.iter().map(|r| r.id.as_str()))
        .chain(embeddings.iter().map(|e| e.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(masked_fills.len());
    for call in masked_fills {
        if !seen.insert(call.id.as_str()) || prior_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateMaskedFillCall).
            return Err(PlannerError::DuplicateMaskedFillCall {
                id: call.id.clone(),
            });
        }
        let x_elem = call.x.element_size_bytes;
        if call.out.element_size_bytes != x_elem || !matches!(x_elem, 1 | 2 | 4 | 8) {
            return Err(PlannerError::MaskedFillShape {
                call_id: call.id.clone(),
                detail: format!(
                    "masked_fill requires equal x/out element sizes in {{1,2,4,8}}, got x={}, out={}",
                    x_elem, call.out.element_size_bytes
                ),
            });
        }
        if call.mask.element_size_bytes != 1 {
            return Err(PlannerError::MaskedFillShape {
                call_id: call.id.clone(),
                detail: format!(
                    "masked_fill mask requires element size 1 (bool), got {}",
                    call.mask.element_size_bytes
                ),
            });
        }
        if x_elem != 8 && !(call.value.is_finite() && call.value.abs() <= f32::MAX as f64) {
            return Err(PlannerError::MaskedFillShape {
                call_id: call.id.clone(),
                detail: format!(
                    "masked_fill value {} requires finite |value| <= f32::MAX ({}) for element size {}",
                    call.value,
                    f32::MAX,
                    x_elem
                ),
            });
        }
        if call.out.rows != call.x.rows || call.out.cols != call.x.cols {
            return Err(PlannerError::MaskedFillShape {
                call_id: call.id.clone(),
                detail: format!(
                    "masked_fill out shape must equal x shape = [{}, {}], got [{}, {}]",
                    call.x.rows, call.x.cols, call.out.rows, call.out.cols
                ),
            });
        }
        if !(call.mask.rows == call.x.rows || call.mask.rows == 1)
            || !(call.mask.cols == call.x.cols || call.mask.cols == 1)
        {
            return Err(PlannerError::MaskedFillShape {
                call_id: call.id.clone(),
                detail: format!(
                    "masked_fill mask shape [{}, {}] does not broadcast into x shape [{}, {}]",
                    call.mask.rows, call.mask.cols, call.x.rows, call.x.cols
                ),
            });
        }
        // x->A, mask->B, out->Out (xem ghi chú mapping ở doc).
        for (operand, spec) in [
            (CopyOperand::A, &call.x),
            (CopyOperand::B, &call.mask),
            (CopyOperand::Out, &call.out),
        ] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownMaskedFillTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            let expected = masked_fill_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::MaskedFillShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            let strides_ok = match operand {
                CopyOperand::B => {
                    let stride0_ok = if spec.rows == 1 {
                        spec.stride0 == 0 || stride_eq_cols(spec.stride0, spec.cols)
                    } else {
                        stride_eq_cols(spec.stride0, spec.cols)
                    };
                    let stride1_ok = if spec.cols == 1 {
                        spec.stride1 == 0 || spec.stride1 == 1
                    } else {
                        spec.stride1 == 1
                    };
                    stride0_ok && stride1_ok
                }
                _ => spec.stride1 == 1 && stride_eq_cols(spec.stride0, spec.cols),
            };
            if !strides_ok {
                return Err(PlannerError::MaskedFillShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has strides stride0={}, stride1={} for shape [{},{}]; v1 requires contiguous (cols,1) for x/out and contiguous-or-broadcast strides for mask",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
        effective.push(EffectiveMaskedFill {
            call_id: call.id.clone(),
            op_index: call.op_index,
            value: call.value,
            x: call.x.tensor.clone(),
            mask: call.mask.tensor.clone(),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn rope_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &RopeOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::RopeShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::RopeShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::RopeShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Nhóm toán hạng của [`validate_rope_calls`]: từng toán hạng có trong
/// `by_name`, đúng kích thước, rồi đúng stride.
fn check_rope_operands(
    call: &RopeCallSpec,
    by_name: &HashMap<&str, &TensorSpec>,
) -> PlannerResult<()> {
    // x->A, cos->B, sin->Out, out->Out (xem ghi chú mapping ở `validate_rope_calls`).
    // Cờ cuối đánh dấu toán hạng bảng cos/sin (stride broadcast) vì
    // sin và out dùng chung slot Out nên không phân biệt bằng operand.
    for (operand, spec, is_table) in [
        (CopyOperand::A, &call.x, false),
        (CopyOperand::B, &call.cos, true),
        (CopyOperand::Out, &call.sin, true),
        (CopyOperand::Out, &call.out, false),
    ] {
        let Some(found) = by_name.get(spec.tensor.as_str()) else {
            return Err(PlannerError::UnknownRopeTensor {
                call_id: call.id.clone(),
                operand,
                name: spec.tensor.clone(),
            });
        };
        let expected = rope_operand_numel_bytes(&call.id, operand, spec)?;
        if found.size_bytes != expected {
            return Err(PlannerError::RopeShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                    spec.tensor, found.size_bytes, expected
                ),
            });
        }
        let strides_ok = if is_table {
            let stride0_ok = if spec.rows == 1 {
                spec.stride0 == 0 || stride_eq_cols(spec.stride0, spec.cols)
            } else {
                stride_eq_cols(spec.stride0, spec.cols)
            };
            spec.stride1 == 1 && stride0_ok
        } else {
            spec.stride1 == 1 && stride_eq_cols(spec.stride0, spec.cols)
        };
        if !strides_ok {
            return Err(PlannerError::RopeShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has strides stride0={}, stride1={} for shape [{},{}]; v1 requires contiguous (cols,1) for x/out and contiguous-or-broadcast strides for cos/sin",
                    spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                ),
            });
        }
    }
    Ok(())
}

/// Validate các lời gọi rope trên danh sách tensor gốc và trả toán hạng
/// hiệu dụng. Quy tắc phần tử theo elem (planner chỉ biết elem, không
/// biết dtype thật — xem [`RopeOperandSpec`]): cả bốn toán hạng phải
/// bằng elem nhau và thuộc {2, 4, 8}; vi phạm là `RopeShape`. Hình
/// dạng: `out` cùng rows/cols với `x`; `x.cols` phải chẵn và >= 2 luôn
/// (kể cả khi `x.rows == 0`: kernel kiểm D trước khi xét numel nên
/// `cols == 0` và cols lẻ đều bị từ chối); `cos`/`sin` có
/// `cols == x.cols / 2` và `rows == 1` hoặc `== x.rows`. Stride: `x`/`out`
/// phải hàng-chính liền (stride0 == cols && stride1 == 1); `cos`/`sin`
/// cần stride1 == 1 và (khi rows == 1) stride0 thuộc {cos.cols, 0} —
/// dạng liên tục hay mẫu broadcast stride-0 đều đọc đúng vì kernel
/// tính stride hiệu dụng 0 cho chiều broadcast — còn khi rows > 1 thì
/// stride0 == cos.cols. Cả bốn toán hạng phải tồn tại trong `tensors`
/// với `size_bytes == rows*cols*element_size_bytes` (kiểm tra checked).
/// Tensor rỗng (rows == 0, cols >= 2 chẵn) được phép.
//
// Mapping `CopyOperand` cho [`PlannerError::UnknownRopeTensor`]:
// enum chỉ có ba slot A/B/Out nên x->A, cos->B, sin->Out, out->Out
// (sin và out cùng dùng slot Out vì enum không có slot thứ tư; trường
// `name` luôn phân biệt toán hạng nào thiếu).
#[allow(clippy::too_many_arguments)]
fn validate_rope_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
    embeddings: &[EmbeddingCallSpec],
    masked_fills: &[MaskedFillCallSpec],
    ropes: &[RopeCallSpec],
) -> PlannerResult<Vec<EffectiveRope>> {
    let prior_ids: HashSet<&str> = matmuls
        .iter()
        .map(|m| m.id.as_str())
        .chain(binaries.iter().map(|b| b.id.as_str()))
        .chain(unaries.iter().map(|u| u.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|s| s.id.as_str()))
        .chain(softmaxes.iter().map(|s| s.id.as_str()))
        .chain(norms.iter().map(|n| n.id.as_str()))
        .chain(reduces.iter().map(|r| r.id.as_str()))
        .chain(embeddings.iter().map(|e| e.id.as_str()))
        .chain(masked_fills.iter().map(|m| m.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(ropes.len());
    for call in ropes {
        if !seen.insert(call.id.as_str()) || prior_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateRopeCall).
            return Err(PlannerError::DuplicateRopeCall {
                id: call.id.clone(),
            });
        }
        let x_elem = call.x.element_size_bytes;
        let elem_ok = matches!(x_elem, 2 | 4 | 8)
            && call.cos.element_size_bytes == x_elem
            && call.sin.element_size_bytes == x_elem
            && call.out.element_size_bytes == x_elem;
        if !elem_ok {
            return Err(PlannerError::RopeShape {
                call_id: call.id.clone(),
                detail: format!(
                    "rope requires equal x/cos/sin/out element sizes in {{2,4,8}}, got x={}, cos={}, sin={}, out={}",
                    x_elem,
                    call.cos.element_size_bytes,
                    call.sin.element_size_bytes,
                    call.out.element_size_bytes
                ),
            });
        }
        if call.out.rows != call.x.rows || call.out.cols != call.x.cols {
            return Err(PlannerError::RopeShape {
                call_id: call.id.clone(),
                detail: format!(
                    "rope out shape must equal x shape = [{}, {}], got [{}, {}]",
                    call.x.rows, call.x.cols, call.out.rows, call.out.cols
                ),
            });
        }
        // D = x.cols phải chẵn và >= 2 luôn, kể cả khi x rỗng theo hàng:
        // kernel kiểm hình dạng D trước khi xét numel.
        if call.x.cols < 2 || call.x.cols % 2 != 0 {
            return Err(PlannerError::RopeShape {
                call_id: call.id.clone(),
                detail: format!(
                    "rope x cols (last dim D) must be even and >= 2, got {}",
                    call.x.cols
                ),
            });
        }
        let heads = call.heads;
        if heads == 0 || !(call.x.cols / 2).is_multiple_of(heads) {
            return Err(PlannerError::RopeShape {
                call_id: call.id.clone(),
                detail: format!(
                    "rope x cols must be a multiple of 2 * heads, got cols {} and heads {heads}",
                    call.x.cols
                ),
            });
        }
        let half = call.x.cols / 2 / heads;
        for (role, spec) in [("cos", &call.cos), ("sin", &call.sin)] {
            if spec.cols != half {
                return Err(PlannerError::RopeShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "rope {role} cols must equal x.cols/heads/2 = {half}, got {}",
                        spec.cols
                    ),
                });
            }
            if spec.rows != 1 && spec.rows != call.x.rows {
                return Err(PlannerError::RopeShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "rope {role} rows must be 1 or x.rows = {}, got {}",
                        call.x.rows, spec.rows
                    ),
                });
            }
        }
        check_rope_operands(call, by_name)?;
        effective.push(EffectiveRope {
            call_id: call.id.clone(),
            op_index: call.op_index,
            x: call.x.tensor.clone(),
            cos: call.cos.tensor.clone(),
            sin: call.sin.tensor.clone(),
            out: call.out.tensor.clone(),
            heads,
        });
    }
    Ok(effective)
}

fn argmax_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &ArgmaxOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::ArgmaxShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::ArgmaxShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::ArgmaxShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Validate các lời gọi argmax trên danh sách tensor gốc và trả toán hạng
/// hiệu dụng. Quy tắc phần tử theo elem (planner chỉ biết elem, không biết
/// dtype thật — xem [`ArgmaxOperandSpec`]): `x` elem thuộc {1, 2, 4, 8} —
/// elem 1 lọt qua planner kể cả khi dtype thật là bool, vì kernel
/// `mll_argmax` từ chối bool bằng `MLL_E_UNSUPPORTED` ở runner (phân lớp
/// như slice cast); `out` elem phải bằng 8 (i64). Toán hạng ra phải là
/// scalar-out ở mức spec: rows == 1, cols == 1, stride (1, 1) — kernel
/// binding là tensor 0-D (ndim=0) nhưng planner mã hoá scalar là [1, 1]
/// numel 1, nên TensorSpec của out phải có size đúng 8 byte (kiểm checked
/// như mọi toán hạng). `x` phải hàng-chính liền (stride0 == cols &&
/// stride1 == 1) — kể cả khi cols == 0 cho stride (0, 1); với x rỗng
/// (numel 0) stride0 == cols vẫn bắt buộc ở planner. x rỗng (rows == 0
/// hoặc cols == 0) được phép qua planner/verifier: kernel trả
/// `MLL_E_INDEX` ở runner (bước 7 sau shape/dtype), không reject ở đây.
///
/// Mã hoá out sai elem/scalar là `ArgmaxShape` nhất quán với verifier
/// (verifier không có dữ liệu shape/elem của spec nên không kiểm lại
/// scalar-out/elem — kiểm tra đó là việc của planner).
//
// Mapping `CopyOperand` cho [`PlannerError::UnknownArgmaxTensor`]: enum chỉ
// có ba slot A/B/Out nên x->A, out->Out.
#[allow(clippy::too_many_arguments)]
fn validate_argmax_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
    embeddings: &[EmbeddingCallSpec],
    masked_fills: &[MaskedFillCallSpec],
    ropes: &[RopeCallSpec],
    argmaxes: &[ArgmaxCallSpec],
) -> PlannerResult<Vec<EffectiveArgmax>> {
    let prior_ids: HashSet<&str> = matmuls
        .iter()
        .map(|m| m.id.as_str())
        .chain(binaries.iter().map(|b| b.id.as_str()))
        .chain(unaries.iter().map(|u| u.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|s| s.id.as_str()))
        .chain(softmaxes.iter().map(|s| s.id.as_str()))
        .chain(norms.iter().map(|n| n.id.as_str()))
        .chain(reduces.iter().map(|r| r.id.as_str()))
        .chain(embeddings.iter().map(|e| e.id.as_str()))
        .chain(masked_fills.iter().map(|m| m.id.as_str()))
        .chain(ropes.iter().map(|r| r.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(argmaxes.len());
    for call in argmaxes {
        if !seen.insert(call.id.as_str()) || prior_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateArgmaxCall).
            return Err(PlannerError::DuplicateArgmaxCall {
                id: call.id.clone(),
            });
        }
        if !matches!(call.x.element_size_bytes, 1 | 2 | 4 | 8) {
            return Err(PlannerError::ArgmaxShape {
                call_id: call.id.clone(),
                detail: format!(
                    "argmax x requires element size in {{1,2,4,8}}, got {}",
                    call.x.element_size_bytes
                ),
            });
        }
        if call.out.element_size_bytes != 8 {
            return Err(PlannerError::ArgmaxShape {
                call_id: call.id.clone(),
                detail: format!(
                    "argmax out requires element size 8 (i64), got {}",
                    call.out.element_size_bytes
                ),
            });
        }
        if call.out.rows != 1
            || call.out.cols != 1
            || call.out.stride0 != 1
            || call.out.stride1 != 1
        {
            return Err(PlannerError::ArgmaxShape {
                call_id: call.id.clone(),
                detail: format!(
                    "argmax out must be a scalar operand [1,1] with strides (1,1), got shape [{},{}] strides ({},{})",
                    call.out.rows, call.out.cols, call.out.stride0, call.out.stride1
                ),
            });
        }
        // x->A, out->Out (xem ghi chú mapping ở doc).
        for (operand, spec) in [(CopyOperand::A, &call.x), (CopyOperand::Out, &call.out)] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownArgmaxTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            let expected = argmax_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::ArgmaxShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            if operand == CopyOperand::A {
                // `cols as i64` wrap với cols>=2^63 làm stride âm
                // giả khớp rồi lọt qua planner ở tensor zero-size. Chặn bằng
                // try_from chuyển thành ArgmaxShape đúng lớp kiểm này.
                let expected_stride0 =
                    i64::try_from(spec.cols).map_err(|_| PlannerError::ArgmaxShape {
                        call_id: call.id.clone(),
                        detail: format!(
                            "argmax x cols {} exceeds i64 range for stride0",
                            spec.cols
                        ),
                    })?;
                if spec.stride1 != 1 || spec.stride0 != expected_stride0 {
                    return Err(PlannerError::ArgmaxShape {
                        call_id: call.id.clone(),
                        detail: format!(
                            "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                            spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                        ),
                    });
                }
            }
        }
        effective.push(EffectiveArgmax {
            call_id: call.id.clone(),
            op_index: call.op_index,
            x: call.x.tensor.clone(),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn dense_attn_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &DenseAttnOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::DenseAttnShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::DenseAttnShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::DenseAttnShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Nhóm toán hạng của [`validate_dense_attn_calls`]: từng toán hạng có trong
/// `by_name`, đúng kích thước, rồi đúng stride.
fn check_dense_attn_operands(
    call: &DenseAttnCallSpec,
    by_name: &HashMap<&str, &TensorSpec>,
) -> PlannerResult<()> {
    // q->A, k->B, v->Out, out->Out (xem ghi chú mapping ở `validate_dense_attn_calls`).
    for (operand, spec) in [
        (CopyOperand::A, &call.q),
        (CopyOperand::B, &call.k),
        (CopyOperand::Out, &call.v),
        (CopyOperand::Out, &call.out),
    ] {
        let Some(found) = by_name.get(spec.tensor.as_str()) else {
            return Err(PlannerError::UnknownDenseAttnTensor {
                call_id: call.id.clone(),
                operand,
                name: spec.tensor.clone(),
            });
        };
        let expected = dense_attn_operand_numel_bytes(&call.id, operand, spec)?;
        if found.size_bytes != expected {
            return Err(PlannerError::DenseAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                    spec.tensor, found.size_bytes, expected
                ),
            });
        }
        // `cols as i64` trần wrap với cols>=2^63 (như ở
        // argmax): dùng try_from, chuyển thành DenseAttnShape.
        let expected_stride0 =
            i64::try_from(spec.cols).map_err(|_| PlannerError::DenseAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "dense_attention operand {operand:?} cols {} exceeds i64 range for stride0",
                    spec.cols
                ),
            })?;
        if spec.stride1 != 1 || spec.stride0 != expected_stride0 {
            return Err(PlannerError::DenseAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                    spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                ),
            });
        }
    }
    Ok(())
}

/// Validate các lời gọi dense_attention trên danh sách tensor gốc và trả
/// toán hạng hiệu dụng. Dạng 2-D không batch: `q`/`out` `[L, D]`,
/// `k`/`v` `[S, D]` (xem [`DenseAttnOperandSpec`]). Quy tắc phần tử theo
/// elem (planner chỉ biết elem, không biết dtype thật): cả bốn toán hạng
/// phải bằng elem nhau và thuộc {2, 4, 8}; vi phạm là `DenseAttnShape`.
/// Hình dạng: `out` cùng dims với `q`; `k` cùng dims với `v`; mọi cols
/// bằng nhau (D chung). `scale`: elem == 8 → mọi f64 kể cả NaN/±inf
/// (kernel f64 nhận mọi scale); elem ∈ {2, 4} → chỉ reject khi scale hữu
/// hạn và |scale| > f32::MAX as f64 (khớp kernel `dense_attention.h`
/// bước 4 và wrapper `check_float_scalar` ở dispatch.rs) — NaN/±inf qua
/// ở mọi elem. Mã hoá miền scale là `DenseAttnShape` nhất quán với phép
/// scalar (scale/axpy dùng `ScaleAxpyShape` cho alpha; verifier không
/// kiểm lại scale vì `EffectiveDenseAttn` không mang elem). Stride: mọi
/// operand phải hàng-chính liền (stride0 == cols của chính nó && stride1
/// == 1), kể cả cols == 0 cho stride0 == 0. Cả bốn toán hạng phải tồn tại
/// trong `tensors` với `size_bytes == rows*cols*element_size_bytes` (kiểm
/// tra checked). Zero-size qua planner: L == 0 hoặc D == 0 (numel out == 0)
/// qua; S == 0 với L, D > 0 qua (kernel ghi +0, không đọc k/v).
//
// Mapping `CopyOperand` cho [`PlannerError::UnknownDenseAttnTensor`]:
// enum chỉ có ba slot A/B/Out nên q->A, k->B, v->Out, out->Out (v và out
// cùng dùng slot Out vì enum không có slot thứ tư; trường `name` luôn
// phân biệt toán hạng nào thiếu — như rope sin/out trùng slot Out).
#[allow(clippy::too_many_arguments)]
fn validate_dense_attn_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
    embeddings: &[EmbeddingCallSpec],
    masked_fills: &[MaskedFillCallSpec],
    ropes: &[RopeCallSpec],
    argmaxes: &[ArgmaxCallSpec],
    dense_attns: &[DenseAttnCallSpec],
) -> PlannerResult<Vec<EffectiveDenseAttn>> {
    let prior_ids: HashSet<&str> = matmuls
        .iter()
        .map(|m| m.id.as_str())
        .chain(binaries.iter().map(|b| b.id.as_str()))
        .chain(unaries.iter().map(|u| u.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|s| s.id.as_str()))
        .chain(softmaxes.iter().map(|s| s.id.as_str()))
        .chain(norms.iter().map(|n| n.id.as_str()))
        .chain(reduces.iter().map(|r| r.id.as_str()))
        .chain(embeddings.iter().map(|e| e.id.as_str()))
        .chain(masked_fills.iter().map(|m| m.id.as_str()))
        .chain(ropes.iter().map(|r| r.id.as_str()))
        .chain(argmaxes.iter().map(|a| a.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(dense_attns.len());
    for call in dense_attns {
        if !seen.insert(call.id.as_str()) || prior_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateDenseAttnCall).
            return Err(PlannerError::DuplicateDenseAttnCall {
                id: call.id.clone(),
            });
        }
        let q_elem = call.q.element_size_bytes;
        let elem_ok = matches!(q_elem, 2 | 4 | 8)
            && call.k.element_size_bytes == q_elem
            && call.v.element_size_bytes == q_elem
            && call.out.element_size_bytes == q_elem;
        if !elem_ok {
            return Err(PlannerError::DenseAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "dense_attention requires equal q/k/v/out element sizes in {{2,4,8}}, got q={}, k={}, v={}, out={}",
                    q_elem,
                    call.k.element_size_bytes,
                    call.v.element_size_bytes,
                    call.out.element_size_bytes
                ),
            });
        }
        if call.out.rows != call.q.rows || call.out.cols != call.q.cols {
            return Err(PlannerError::DenseAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "dense_attention out shape must equal q shape = [{}, {}], got [{}, {}]",
                    call.q.rows, call.q.cols, call.out.rows, call.out.cols
                ),
            });
        }
        if call.k.rows != call.v.rows || call.k.cols != call.v.cols {
            return Err(PlannerError::DenseAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "dense_attention k shape must equal v shape = [{}, {}], got [{}, {}]",
                    call.v.rows, call.v.cols, call.k.rows, call.k.cols
                ),
            });
        }
        if call.q.cols != call.k.cols || call.q.cols != call.v.cols || call.q.cols != call.out.cols
        {
            return Err(PlannerError::DenseAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "dense_attention D (cols) must be common to q/k/v/out, got q={}, k={}, v={}, out={}",
                    call.q.cols, call.k.cols, call.v.cols, call.out.cols
                ),
            });
        }
        // Scale: elem 8 nhận mọi f64; elem {2,4} chỉ reject scale hữu hạn
        // vượt f32::MAX (NaN/±inf qua ở mọi elem — kernel bước 4).
        if q_elem != 8 && call.scale.is_finite() && call.scale.abs() > f32::MAX as f64 {
            return Err(PlannerError::DenseAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "dense_attention scale {} exceeds f32::MAX for element size {}",
                    call.scale, q_elem
                ),
            });
        }
        check_dense_attn_operands(call, by_name)?;
        effective.push(EffectiveDenseAttn {
            call_id: call.id.clone(),
            op_index: call.op_index,
            q: call.q.tensor.clone(),
            k: call.k.tensor.clone(),
            v: call.v.tensor.clone(),
            out: call.out.tensor.clone(),
            scale: call.scale,
            is_causal: call.is_causal,
        });
    }
    Ok(effective)
}

fn sample_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &SampleOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::SampleShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::SampleShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::SampleShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Nhóm elem của [`validate_sample_calls`]: `logits` thuộc {2, 4, 8}
/// (`logits_elem` là elem của `logits`), rồi `out` elem 8.
fn check_sample_elems(call: &SampleCallSpec, logits_elem: u64) -> PlannerResult<()> {
    if !matches!(logits_elem, 2 | 4 | 8) {
        return Err(PlannerError::SampleShape {
            call_id: call.id.clone(),
            detail: format!(
                "sample logits requires element size in {{2,4,8}}, got {}",
                logits_elem
            ),
        });
    }
    if call.out.element_size_bytes != 8 {
        return Err(PlannerError::SampleShape {
            call_id: call.id.clone(),
            detail: format!(
                "sample out requires element size 8 (i64), got {}",
                call.out.element_size_bytes
            ),
        });
    }
    Ok(())
}

/// Nhóm hình dạng của [`validate_sample_calls`]: số hàng, số cột và stride của
/// `out`.
fn check_sample_shapes(call: &SampleCallSpec) -> PlannerResult<()> {
    if call.out.rows != call.logits.rows {
        return Err(PlannerError::SampleShape {
            call_id: call.id.clone(),
            detail: format!(
                "sample out rows must equal logits rows = {}, got {}",
                call.logits.rows, call.out.rows
            ),
        });
    }
    if call.out.cols != 1 {
        return Err(PlannerError::SampleShape {
            call_id: call.id.clone(),
            detail: format!(
                "sample out cols must be 1 ([R,1] for logits [R,C]), got {}",
                call.out.cols
            ),
        });
    }
    if call.out.stride0 != 1 || call.out.stride1 != 1 {
        return Err(PlannerError::SampleShape {
            call_id: call.id.clone(),
            detail: format!(
                "sample out operand tensor {} has strides stride0={}, stride1={} for shape [{},{}]; v1 requires strides (1,1)",
                call.out.tensor, call.out.stride0, call.out.stride1, call.out.rows, call.out.cols
            ),
        });
    }
    Ok(())
}

/// Nhóm tham số của [`validate_sample_calls`]: miền của `temperature` theo
/// `logits_elem`, rồi `top_k`.
fn check_sample_params(call: &SampleCallSpec, logits_elem: u64) -> PlannerResult<()> {
    // Temperature: hữu hạn && > 0 ở mọi elem (khớp kernel bước 4:
    // NaN/<=0/+inf là E_ARG); elem {2,4} thêm trần f32::MAX như kernel
    // bước 4 với kiểu tính float. Dùng chung kind SampleShape (mẫu
    // dense scale) cho mọi vi phạm miền tham số.
    if !call.temperature.is_finite() || call.temperature <= 0.0 {
        return Err(PlannerError::SampleShape {
            call_id: call.id.clone(),
            detail: format!(
                "sample temperature {} must be finite and > 0",
                call.temperature
            ),
        });
    }
    if logits_elem != 8 && call.temperature.abs() > f32::MAX as f64 {
        return Err(PlannerError::SampleShape {
            call_id: call.id.clone(),
            detail: format!(
                "sample temperature {} exceeds f32::MAX for element size {}",
                call.temperature, logits_elem
            ),
        });
    }
    if call.top_k < 0 {
        return Err(PlannerError::SampleShape {
            call_id: call.id.clone(),
            detail: format!("sample top_k {} must be >= 0", call.top_k),
        });
    }
    // seed: mọi u64 hợp lệ, không kiểm (hợp đồng kernel seed u64).
    Ok(())
}

/// Nhóm toán hạng của [`validate_sample_calls`]: từng toán hạng có trong
/// `by_name`, đúng kích thước, rồi đúng stride (`logits`).
fn check_sample_operands(
    call: &SampleCallSpec,
    by_name: &HashMap<&str, &TensorSpec>,
) -> PlannerResult<()> {
    // logits->A, out->Out (xem ghi chú mapping ở `validate_sample_calls`).
    for (operand, spec) in [
        (CopyOperand::A, &call.logits),
        (CopyOperand::Out, &call.out),
    ] {
        let Some(found) = by_name.get(spec.tensor.as_str()) else {
            return Err(PlannerError::UnknownSampleTensor {
                call_id: call.id.clone(),
                operand,
                name: spec.tensor.clone(),
            });
        };
        let expected = sample_operand_numel_bytes(&call.id, operand, spec)?;
        if found.size_bytes != expected {
            return Err(PlannerError::SampleShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                    spec.tensor, found.size_bytes, expected
                ),
            });
        }
        if operand == CopyOperand::A {
            // `cols as i64` trần wrap với cols>=2^63 (như ở
            // argmax/dense): dùng try_from, chuyển thành SampleShape.
            let expected_stride0 =
                i64::try_from(spec.cols).map_err(|_| PlannerError::SampleShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "sample logits cols {} exceeds i64 range for stride0",
                        spec.cols
                    ),
                })?;
            if spec.stride1 != 1 || spec.stride0 != expected_stride0 {
                return Err(PlannerError::SampleShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Validate các lời gọi sample trên danh sách tensor gốc và trả toán hạng
/// hiệu dụng. Dạng 2-D: `logits` `[R, C]`, `out` `[R, 1]` (xem
/// [`SampleOperandSpec`]). Quy tắc phần tử theo elem (planner chỉ biết
/// elem, không biết dtype thật): `logits` elem thuộc {2, 4, 8} — elem
/// 1/16 ngoài miền planner; int cùng elem với float lọt qua planner rồi
/// kernel trả `MLL_E_UNSUPPORTED` ở runner (phân lớp như cast/argmax);
/// `out` elem phải bằng 8 (i64). Hình dạng: `out.rows == logits.rows`,
/// `out.cols == 1`, `out` stride `(1, 1)`; `logits` phải hàng-chính liền
/// (stride0 == cols && stride1 == 1) bằng `i64::try_from(cols)` — không
/// trần `as i64`. `temperature`: bắt buộc hữu hạn và > 0
/// (NaN/±inf/0/âm reject ở mọi elem, khớp kernel bước 4); thêm với
/// logits elem ∈ {2, 4}: hữu hạn mà |temperature| > f32::MAX cũng reject
/// (khớp kernel bước 4 với kiểu tính float), còn elem 8 nhận mọi hữu hạn
/// dương kể cả 1e300. `top_k` < 0 reject; `seed` mọi u64 hợp lệ, không
/// kiểm. Mã hoá mọi vi phạm miền tham số (temperature/top_k) là
/// `SampleShape` dùng chung — nhất quán mẫu dense (scale dùng
/// `DenseAttnShape`) và scalar (alpha dùng `ScaleAxpyShape`); không tạo
/// kind riêng cho tham số. Cả hai toán hạng phải tồn tại trong `tensors`
/// với size checked `rows*cols*element_size_bytes` (out tương đương
/// rows*1*8 vì cols == 1 đã kiểm). Zero qua planner: R == 0 qua; C == 0
/// với R > 0 qua (kernel trả `MLL_E_INDEX` bước 5b ở runner, trước alias
/// — cùng mẫu argmax rỗng).
///
/// Mapping `CopyOperand` cho [`PlannerError::UnknownSampleTensor`]:
/// logits->A, out->Out (enum chỉ có ba slot A/B/Out).
#[allow(clippy::too_many_arguments)]
fn validate_sample_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
    embeddings: &[EmbeddingCallSpec],
    masked_fills: &[MaskedFillCallSpec],
    ropes: &[RopeCallSpec],
    argmaxes: &[ArgmaxCallSpec],
    dense_attns: &[DenseAttnCallSpec],
    samples: &[SampleCallSpec],
) -> PlannerResult<Vec<EffectiveSample>> {
    let prior_ids: HashSet<&str> = matmuls
        .iter()
        .map(|m| m.id.as_str())
        .chain(binaries.iter().map(|b| b.id.as_str()))
        .chain(unaries.iter().map(|u| u.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|s| s.id.as_str()))
        .chain(softmaxes.iter().map(|s| s.id.as_str()))
        .chain(norms.iter().map(|n| n.id.as_str()))
        .chain(reduces.iter().map(|r| r.id.as_str()))
        .chain(embeddings.iter().map(|e| e.id.as_str()))
        .chain(masked_fills.iter().map(|m| m.id.as_str()))
        .chain(ropes.iter().map(|r| r.id.as_str()))
        .chain(argmaxes.iter().map(|a| a.id.as_str()))
        .chain(dense_attns.iter().map(|d| d.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(samples.len());
    for call in samples {
        if !seen.insert(call.id.as_str()) || prior_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateSampleCall).
            return Err(PlannerError::DuplicateSampleCall {
                id: call.id.clone(),
            });
        }
        // Thứ tự các nhóm kiểm là thứ tự báo lỗi: giữ nguyên khi sửa.
        let logits_elem = call.logits.element_size_bytes;
        check_sample_elems(call, logits_elem)?;
        check_sample_shapes(call)?;
        check_sample_params(call, logits_elem)?;
        check_sample_operands(call, by_name)?;
        effective.push(EffectiveSample {
            call_id: call.id.clone(),
            op_index: call.op_index,
            logits: call.logits.tensor.clone(),
            out: call.out.tensor.clone(),
            temperature: call.temperature,
            top_k: call.top_k,
            seed: call.seed,
        });
    }
    Ok(effective)
}

fn copy_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &CopyOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::CopyShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::CopyShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::CopyShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Validate các lời gọi copy tường minh của user op trên danh sách tensor
/// gốc và trả toán hạng hiệu dụng. Đây là user op `out = copy(src)`, khác
/// hẳn `CopyInsertion` do planner chèn quanh matmul (xem
/// [`CopyOperandSpec`]). Dạng 2-D: `src`/`out` cùng `[R, C]` (xem
/// [`CopyCallSpec`]). Quy tắc phần tử theo elem (planner chỉ biết elem,
/// không biết dtype thật): src và out phải bằng elem nhau và thuộc
/// {1, 2, 4, 8} — bool/i8 cùng elem 1 không phân biệt ở planner, kernel xử
/// lý đúng theo dtype thật ở runner (ghi phân lớp như mẫu argmax/cast).
/// Hình dạng: `out` cùng dims với `src` (rows và cols đều bằng). Stride:
/// cả hai toán hạng phải hàng-chính liền (stride0 == cols của chính nó &&
/// stride1 == 1) bằng `i64::try_from(cols)` — không trần `as i64`.
/// Cả hai toán hạng phải tồn tại trong `tensors` với size checked
/// `rows*cols*element_size_bytes`. Zero-size qua planner: rows == 0 hoặc
/// cols == 0 qua (kernel numel=0 trả OK ở runner, theo `copy.h`).
///
/// Mapping `CopyOperand` cho [`PlannerError::UnknownCopyTensor`]:
/// src->A, out->Out (enum chỉ có ba slot A/B/Out).
#[allow(clippy::too_many_arguments)]
fn validate_copy_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
    embeddings: &[EmbeddingCallSpec],
    masked_fills: &[MaskedFillCallSpec],
    ropes: &[RopeCallSpec],
    argmaxes: &[ArgmaxCallSpec],
    dense_attns: &[DenseAttnCallSpec],
    samples: &[SampleCallSpec],
    copies: &[CopyCallSpec],
) -> PlannerResult<Vec<EffectiveCopyCall>> {
    let prior_ids: HashSet<&str> = matmuls
        .iter()
        .map(|m| m.id.as_str())
        .chain(binaries.iter().map(|b| b.id.as_str()))
        .chain(unaries.iter().map(|u| u.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|s| s.id.as_str()))
        .chain(softmaxes.iter().map(|s| s.id.as_str()))
        .chain(norms.iter().map(|n| n.id.as_str()))
        .chain(reduces.iter().map(|r| r.id.as_str()))
        .chain(embeddings.iter().map(|e| e.id.as_str()))
        .chain(masked_fills.iter().map(|m| m.id.as_str()))
        .chain(ropes.iter().map(|r| r.id.as_str()))
        .chain(argmaxes.iter().map(|a| a.id.as_str()))
        .chain(dense_attns.iter().map(|d| d.id.as_str()))
        .chain(samples.iter().map(|s| s.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(copies.len());
    for call in copies {
        if !seen.insert(call.id.as_str()) || prior_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateCopyCall).
            return Err(PlannerError::DuplicateCopyCall {
                id: call.id.clone(),
            });
        }
        let src_elem = call.src.element_size_bytes;
        if !matches!(src_elem, 1 | 2 | 4 | 8) || call.out.element_size_bytes != src_elem {
            return Err(PlannerError::CopyShape {
                call_id: call.id.clone(),
                detail: format!(
                    "copy requires equal src/out element sizes in {{1,2,4,8}}, got src={}, out={}",
                    src_elem, call.out.element_size_bytes
                ),
            });
        }
        if call.out.rows != call.src.rows || call.out.cols != call.src.cols {
            return Err(PlannerError::CopyShape {
                call_id: call.id.clone(),
                detail: format!(
                    "copy out shape must equal src shape = [{}, {}], got [{}, {}]",
                    call.src.rows, call.src.cols, call.out.rows, call.out.cols
                ),
            });
        }
        // src->A, out->Out (xem ghi chú mapping ở doc).
        for (operand, spec) in [(CopyOperand::A, &call.src), (CopyOperand::Out, &call.out)] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownCopyTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            let expected = copy_operand_numel_bytes(&call.id, operand, spec)?;
            if found.size_bytes != expected {
                return Err(PlannerError::CopyShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                        spec.tensor, found.size_bytes, expected
                    ),
                });
            }
            // `cols as i64` trần wrap với cols>=2^63 (như ở
            // argmax/sample): dùng try_from, chuyển thành CopyShape.
            let expected_stride0 =
                i64::try_from(spec.cols).map_err(|_| PlannerError::CopyShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "copy operand {operand:?} cols {} exceeds i64 range for stride0",
                        spec.cols
                    ),
                })?;
            if spec.stride1 != 1 || spec.stride0 != expected_stride0 {
                return Err(PlannerError::CopyShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                        spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                    ),
                });
            }
        }
        effective.push(EffectiveCopyCall {
            call_id: call.id.clone(),
            op_index: call.op_index,
            src: call.src.tensor.clone(),
            out: call.out.tensor.clone(),
        });
    }
    Ok(effective)
}

fn topk_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &TopkOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::TopkShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::TopkShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::TopkShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Nhóm elem của [`validate_topk_calls`]: `x`/`values` cùng elem thuộc
/// {1, 2, 4, 8}, rồi `indices` elem 8.
fn check_topk_elems(call: &TopkCallSpec) -> PlannerResult<()> {
    let x_elem = call.x.element_size_bytes;
    let values_elem = call.values.element_size_bytes;
    if !matches!(x_elem, 1 | 2 | 4 | 8) || values_elem != x_elem {
        return Err(PlannerError::TopkShape {
            call_id: call.id.clone(),
            detail: format!(
                "topk requires equal x/values element sizes in {{1,2,4,8}}, got x={}, values={}",
                x_elem, values_elem
            ),
        });
    }
    if call.indices.element_size_bytes != 8 {
        return Err(PlannerError::TopkShape {
            call_id: call.id.clone(),
            detail: format!(
                "topk indices requires element size 8 (i64), got {}",
                call.indices.element_size_bytes
            ),
        });
    }
    Ok(())
}

/// Nhóm hình dạng của [`validate_topk_calls`], theo thứ tự của kernel: số hàng
/// của `values`/`indices`, miền của `k`, rồi số cột của `values`/`indices`.
fn check_topk_shapes(call: &TopkCallSpec) -> PlannerResult<()> {
    if call.values.rows != call.x.rows {
        return Err(PlannerError::TopkShape {
            call_id: call.id.clone(),
            detail: format!(
                "topk values rows must equal x rows = {}, got {}",
                call.x.rows, call.values.rows
            ),
        });
    }
    if call.indices.rows != call.x.rows {
        return Err(PlannerError::TopkShape {
            call_id: call.id.clone(),
            detail: format!(
                "topk indices rows must equal x rows = {}, got {}",
                call.x.rows, call.indices.rows
            ),
        });
    }
    // Miền k TRƯỚC kiểm cols==k của output: khớp kernel, nơi k ngoài
    // miền là E_INDEX (bước 5) trước E_SHAPE chiều cuối (bước 6).
    // Planner chặn typed bằng TopkShape (dùng chung kind với shape,
    // mẫu dense/sample cho tham số) thay vì để kernel E_INDEX runtime.
    if call.k < 0 {
        return Err(PlannerError::TopkShape {
            call_id: call.id.clone(),
            detail: format!(
                "topk k {} must satisfy 0 <= k <= cols {}",
                call.k, call.x.cols
            ),
        });
    }
    let k_u64 = u64::try_from(call.k).map_err(|_| PlannerError::TopkShape {
        call_id: call.id.clone(),
        detail: format!(
            "topk k {} must satisfy 0 <= k <= cols {}",
            call.k, call.x.cols
        ),
    })?;
    if k_u64 > call.x.cols {
        return Err(PlannerError::TopkShape {
            call_id: call.id.clone(),
            detail: format!(
                "topk k {} must satisfy 0 <= k <= cols {}",
                call.k, call.x.cols
            ),
        });
    }
    if call.values.cols != k_u64 {
        return Err(PlannerError::TopkShape {
            call_id: call.id.clone(),
            detail: format!(
                "topk values cols must equal k = {}, got {}",
                k_u64, call.values.cols
            ),
        });
    }
    if call.indices.cols != k_u64 {
        return Err(PlannerError::TopkShape {
            call_id: call.id.clone(),
            detail: format!(
                "topk indices cols must equal k = {}, got {}",
                k_u64, call.indices.cols
            ),
        });
    }
    Ok(())
}

/// Nhóm toán hạng của [`validate_topk_calls`]: từng toán hạng có trong
/// `by_name`, đúng kích thước, rồi đúng stride.
fn check_topk_operands(
    call: &TopkCallSpec,
    by_name: &HashMap<&str, &TensorSpec>,
) -> PlannerResult<()> {
    // x->A, values->B, indices->Out (xem ghi chú mapping ở `validate_topk_calls`).
    for (operand, spec) in [
        (CopyOperand::A, &call.x),
        (CopyOperand::B, &call.values),
        (CopyOperand::Out, &call.indices),
    ] {
        let Some(found) = by_name.get(spec.tensor.as_str()) else {
            return Err(PlannerError::UnknownTopkTensor {
                call_id: call.id.clone(),
                operand,
                name: spec.tensor.clone(),
            });
        };
        let expected = topk_operand_numel_bytes(&call.id, operand, spec)?;
        if found.size_bytes != expected {
            return Err(PlannerError::TopkShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                    spec.tensor, found.size_bytes, expected
                ),
            });
        }
        // `cols as i64` trần wrap với cols>=2^63 (như ở
        // argmax/sample/copy): dùng try_from, chuyển thành TopkShape.
        let expected_stride0 = i64::try_from(spec.cols).map_err(|_| PlannerError::TopkShape {
            call_id: call.id.clone(),
            detail: format!(
                "topk operand {operand:?} cols {} exceeds i64 range for stride0",
                spec.cols
            ),
        })?;
        if spec.stride1 != 1 || spec.stride0 != expected_stride0 {
            return Err(PlannerError::TopkShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0==cols && stride1==1",
                    spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols
                ),
            });
        }
    }
    Ok(())
}

/// Validate các lời gọi topk trên danh sách tensor gốc và trả toán hạng
/// hiệu dụng. Dạng 2-D: `x` `[R, C]`, `values`/`indices` `[R, k]`.
/// Quy tắc phần tử theo elem (planner chỉ biết elem, không biết dtype
/// thật): `x` và `values` phải bằng elem nhau và thuộc {1, 2, 4, 8} —
/// bool/i8 cùng elem 1 không phân biệt ở planner, kernel xử lý đúng theo
/// dtype thật ở runner (bool bị từ chối, xem [`TopkOperandSpec`]);
/// `indices` elem phải bằng 8. Thứ tự kiểm hình dạng khớp kernel
/// (`select.h` bước 4-6): rows của hai output bằng rows của x, rồi miền
/// `k` (`0 <= k <= C`, planner chặn typed bằng `TopkShape` — kernel là
/// runtime `E_INDEX`), rồi cols của hai output bằng `k`. Stride: cả ba
/// toán hạng phải hàng-chính liền (stride0 == cols của chính nó &&
/// stride1 == 1) bằng `i64::try_from(cols)` — không trần `as i64`.
/// Cả ba toán hạng phải tồn tại trong `tensors` với size
/// checked (x: R*C*elemx; values: R*k*elemx; indices: R*k*8 — qua các
/// kiểm hình dạng trên, size từ spec của chính operand bằng đúng các
/// tích này). Zero qua planner: R == 0 qua; C == 0 với k == 0 qua;
/// k == 0 cho sizes output bằng 0 hợp lệ (kernel OK kể cả C == 0).
///
/// Mapping `CopyOperand` cho [`PlannerError::UnknownTopkTensor`]:
/// x->A, values->B, indices->Out (enum chỉ có ba slot A/B/Out).
#[allow(clippy::too_many_arguments)]
fn validate_topk_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
    embeddings: &[EmbeddingCallSpec],
    masked_fills: &[MaskedFillCallSpec],
    ropes: &[RopeCallSpec],
    argmaxes: &[ArgmaxCallSpec],
    dense_attns: &[DenseAttnCallSpec],
    samples: &[SampleCallSpec],
    copies: &[CopyCallSpec],
    topks: &[TopkCallSpec],
) -> PlannerResult<Vec<EffectiveTopk>> {
    let prior_ids: HashSet<&str> = matmuls
        .iter()
        .map(|m| m.id.as_str())
        .chain(binaries.iter().map(|b| b.id.as_str()))
        .chain(unaries.iter().map(|u| u.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|s| s.id.as_str()))
        .chain(softmaxes.iter().map(|s| s.id.as_str()))
        .chain(norms.iter().map(|n| n.id.as_str()))
        .chain(reduces.iter().map(|r| r.id.as_str()))
        .chain(embeddings.iter().map(|e| e.id.as_str()))
        .chain(masked_fills.iter().map(|m| m.id.as_str()))
        .chain(ropes.iter().map(|r| r.id.as_str()))
        .chain(argmaxes.iter().map(|a| a.id.as_str()))
        .chain(dense_attns.iter().map(|d| d.id.as_str()))
        .chain(samples.iter().map(|s| s.id.as_str()))
        .chain(copies.iter().map(|c| c.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(topks.len());
    for call in topks {
        if !seen.insert(call.id.as_str()) || prior_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicateTopkCall).
            return Err(PlannerError::DuplicateTopkCall {
                id: call.id.clone(),
            });
        }
        // Thứ tự các nhóm kiểm là thứ tự báo lỗi: giữ nguyên khi sửa.
        check_topk_elems(call)?;
        check_topk_shapes(call)?;
        check_topk_operands(call, by_name)?;
        effective.push(EffectiveTopk {
            call_id: call.id.clone(),
            op_index: call.op_index,
            x: call.x.tensor.clone(),
            values: call.values.tensor.clone(),
            indices: call.indices.tensor.clone(),
            k: call.k,
        });
    }
    Ok(effective)
}

fn paged_attn_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &PagedOperandSpec,
) -> PlannerResult<u64> {
    let numel = spec
        .rows
        .checked_mul(spec.cols)
        .ok_or_else(|| PlannerError::PagedAttnShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::PagedAttnShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::PagedAttnShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

fn paged_kv_write_operand_numel_bytes(
    call_id: &str,
    operand: CopyOperand,
    spec: &PagedOperandSpec,
) -> PlannerResult<u64> {
    let numel =
        spec.rows
            .checked_mul(spec.cols)
            .ok_or_else(|| PlannerError::PagedKvWriteShape {
                call_id: call_id.to_string(),
                detail: format!("operand {operand:?} size overflow"),
            })?;
    if spec.element_size_bytes == 0 && numel > 0 {
        return Err(PlannerError::PagedKvWriteShape {
            call_id: call_id.to_string(),
            detail: format!(
                "operand {operand:?} element_size_bytes is zero for a non-empty operand"
            ),
        });
    }
    numel
        .checked_mul(spec.element_size_bytes)
        .ok_or_else(|| PlannerError::PagedKvWriteShape {
            call_id: call_id.to_string(),
            detail: format!("operand {operand:?} size overflow"),
        })
}

/// Nhóm (b) của [`validate_paged_attn_calls`]: elem của `q`/`out` (`q_elem` là
/// elem của `q`), rồi của ba toán hạng i32.
fn check_paged_attn_elems(call: &PagedAttnCallSpec, q_elem: u64) -> PlannerResult<()> {
    if !matches!(q_elem, 2 | 4 | 8) || call.out.element_size_bytes != q_elem {
        return Err(PlannerError::PagedAttnShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_attention requires equal q/out element sizes in {{2,4,8}}, got q={}, out={}",
                q_elem, call.out.element_size_bytes
            ),
        });
    }
    for (role, spec) in [
        ("block_table", &call.block_table),
        ("tok_seq", &call.tok_seq),
        ("ctx_len", &call.ctx_len),
    ] {
        if spec.element_size_bytes != 4 {
            return Err(PlannerError::PagedAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "paged_attention {role} requires element size 4 (i32), got {}",
                    spec.element_size_bytes
                ),
            });
        }
    }
    Ok(())
}

/// Nhóm (c) của [`validate_paged_attn_calls`]: số hàng và số cột của `out`,
/// `tok_seq`, `ctx_len`. `n_tokens` là `N = q.rows / h_q`, đã kiểm chia hết.
fn check_paged_attn_shapes(call: &PagedAttnCallSpec, n_tokens: u64) -> PlannerResult<()> {
    // D = 0 không có đường chạy: kernel và pool đòi D >= 1.
    if call.q.cols == 0 {
        return Err(PlannerError::PagedAttnShape {
            call_id: call.id.clone(),
            detail: "paged_attention requires D >= 1, got q cols = 0".to_string(),
        });
    }
    if call.out.rows != call.q.rows || call.out.cols != call.q.cols {
        return Err(PlannerError::PagedAttnShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_attention out shape must equal q shape = [{}, {}], got [{}, {}]",
                call.q.rows, call.q.cols, call.out.rows, call.out.cols
            ),
        });
    }
    if call.tok_seq.rows != n_tokens {
        return Err(PlannerError::PagedAttnShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_attention tok_seq rows must equal N = q.rows/h_q = {}, got {}",
                n_tokens, call.tok_seq.rows
            ),
        });
    }
    if call.ctx_len.rows != n_tokens {
        return Err(PlannerError::PagedAttnShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_attention ctx_len rows must equal N = q.rows/h_q = {}, got {}",
                n_tokens, call.ctx_len.rows
            ),
        });
    }
    if call.tok_seq.cols != 1 {
        return Err(PlannerError::PagedAttnShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_attention tok_seq cols must be 1 ([N,1]), got {}",
                call.tok_seq.cols
            ),
        });
    }
    if call.ctx_len.cols != 1 {
        return Err(PlannerError::PagedAttnShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_attention ctx_len cols must be 1 ([N,1]), got {}",
                call.ctx_len.cols
            ),
        });
    }
    // block_table rows/cols tự do kể cả 0 (kernel/runtime chặn typed).
    Ok(())
}

/// Nhóm (d) của [`validate_paged_attn_calls`]: miền của `scale` theo `q_elem`.
fn check_paged_attn_scale(call: &PagedAttnCallSpec, q_elem: u64) -> PlannerResult<()> {
    if q_elem != 8 && call.scale.is_finite() && call.scale.abs() > f32::MAX as f64 {
        return Err(PlannerError::PagedAttnShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_attention scale {} exceeds f32::MAX for element size {}",
                call.scale, q_elem
            ),
        });
    }
    Ok(())
}

/// Nhóm (e) và (f) của [`validate_paged_attn_calls`]: từng toán hạng arena có
/// trong `by_name`, đúng kích thước, rồi đúng stride.
fn check_paged_attn_operands(
    call: &PagedAttnCallSpec,
    by_name: &HashMap<&str, &TensorSpec>,
) -> PlannerResult<()> {
    // q->A, block_table->B, tok_seq->Out, ctx_len->Out, out->Out.
    for (operand, spec, is_vector) in [
        (CopyOperand::A, &call.q, false),
        (CopyOperand::B, &call.block_table, false),
        (CopyOperand::Out, &call.tok_seq, true),
        (CopyOperand::Out, &call.ctx_len, true),
        (CopyOperand::Out, &call.out, false),
    ] {
        let Some(found) = by_name.get(spec.tensor.as_str()) else {
            return Err(PlannerError::UnknownPagedAttnTensor {
                call_id: call.id.clone(),
                operand,
                name: spec.tensor.clone(),
            });
        };
        let expected = paged_attn_operand_numel_bytes(&call.id, operand, spec)?;
        if found.size_bytes != expected {
            return Err(PlannerError::PagedAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                    spec.tensor, found.size_bytes, expected
                ),
            });
        }
        let expected_stride0 = if is_vector {
            1
        } else {
            // `cols as i64` trần wrap với cols>=2^63:
            // dùng try_from, chuyển thành PagedAttnShape.
            i64::try_from(spec.cols).map_err(|_| PlannerError::PagedAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "paged_attention operand {operand:?} cols {} exceeds i64 range for stride0",
                    spec.cols
                ),
            })?
        };
        if spec.stride1 != 1 || spec.stride0 != expected_stride0 {
            return Err(PlannerError::PagedAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0=={} && stride1==1",
                    spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols, expected_stride0
                ),
            });
        }
    }
    Ok(())
}

/// Validate các lời gọi paged_attention trên danh sách tensor gốc và trả
/// toán hạng hiệu dụng. Dạng 2-D: `q`/`out` `[N*Hq, D]` phẳng,
/// `block_table` `[B, M]`, `tok_seq`/`ctx_len` `[N, 1]` (xem
/// [`PagedAttnCallSpec`]). `kv_cache` không có spec ở đây: descriptor do
/// runner dựng từ pool (xem [`PagedOperandSpec`]).
///
/// Thứ tự kiểm:
/// (a) tham số plan: `h_q >= 1`, `h_kv >= 1`, `page_tokens >= 1` và
/// `h_q % h_kv == 0`, sai là `PagedAttnShape`;
/// (b) elem: `q`/`out` bằng nhau và thuộc {2, 4, 8} (khớp dtype chung
/// {f64, f32, bf16, f16} của `paged_attention.h` theo kích thước);
/// `block_table`/`tok_seq`/`ctx_len` elem == 4 (i32);
/// (c) hình dạng: `q.rows % h_q == 0`, đặt `N = q.rows / h_q` (checked);
/// `D = q.cols >= 1`; `out` cùng dims với `q`; `tok_seq.rows == N` và
/// `ctx_len.rows == N`;
/// `tok_seq.cols == 1` và `ctx_len.cols == 1`; `block_table` rows/cols tự
/// do kể cả 0 (kernel/runtime chặn typed khi dùng);
/// (d) `scale`: elem 8 nhận mọi f64; elem {2, 4} chỉ reject scale hữu hạn
/// với |scale| > f32::MAX (mẫu dense; khớp `paged_attention.h` bước 4 —
/// NaN/±inf qua);
/// (e) stride: `q`/`out`/`block_table` là `(cols, 1)`, `tok_seq`/`ctx_len`
/// là `(1, 1)` — stride0 tính bằng `i64::try_from(cols)`, không trần
/// `as i64`;
/// (f) mọi operand arena phải tồn tại trong `tensors` với size checked
/// `rows*cols*element_size_bytes`.
/// Zero qua planner: `q.rows == 0` cho N == 0 qua (kernel numel(out) == 0
/// trả OK ở runner).
///
/// Mapping `CopyOperand` cho [`PlannerError::UnknownPagedAttnTensor`]:
/// q->A, block_table->B, tok_seq->Out, ctx_len->Out, out->Out (enum chỉ
/// có ba slot A/B/Out; trường `name` luôn phân biệt toán hạng nào thiếu).
#[allow(clippy::too_many_arguments)]
fn validate_paged_attn_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
    embeddings: &[EmbeddingCallSpec],
    masked_fills: &[MaskedFillCallSpec],
    ropes: &[RopeCallSpec],
    argmaxes: &[ArgmaxCallSpec],
    dense_attns: &[DenseAttnCallSpec],
    samples: &[SampleCallSpec],
    copies: &[CopyCallSpec],
    topks: &[TopkCallSpec],
    paged_attns: &[PagedAttnCallSpec],
) -> PlannerResult<Vec<EffectivePagedAttn>> {
    let prior_ids: HashSet<&str> = matmuls
        .iter()
        .map(|m| m.id.as_str())
        .chain(binaries.iter().map(|b| b.id.as_str()))
        .chain(unaries.iter().map(|u| u.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|s| s.id.as_str()))
        .chain(softmaxes.iter().map(|s| s.id.as_str()))
        .chain(norms.iter().map(|n| n.id.as_str()))
        .chain(reduces.iter().map(|r| r.id.as_str()))
        .chain(embeddings.iter().map(|e| e.id.as_str()))
        .chain(masked_fills.iter().map(|m| m.id.as_str()))
        .chain(ropes.iter().map(|r| r.id.as_str()))
        .chain(argmaxes.iter().map(|a| a.id.as_str()))
        .chain(dense_attns.iter().map(|d| d.id.as_str()))
        .chain(samples.iter().map(|s| s.id.as_str()))
        .chain(copies.iter().map(|c| c.id.as_str()))
        .chain(topks.iter().map(|t| t.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(paged_attns.len());
    for call in paged_attns {
        if !seen.insert(call.id.as_str()) || prior_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicatePagedAttnCall).
            return Err(PlannerError::DuplicatePagedAttnCall {
                id: call.id.clone(),
            });
        }
        // (a) Tham số plan.
        if call.h_q == 0 || call.h_kv == 0 || call.page_tokens == 0 {
            return Err(PlannerError::PagedAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "paged_attention requires h_q>=1, h_kv>=1 and page_tokens>=1, got h_q={}, h_kv={}, page_tokens={}",
                    call.h_q, call.h_kv, call.page_tokens
                ),
            });
        }
        if call.h_q % call.h_kv != 0 {
            return Err(PlannerError::PagedAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "paged_attention h_q {} must be a multiple of h_kv {} (h_q % h_kv == 0)",
                    call.h_q, call.h_kv
                ),
            });
        }
        // (b) Elem.
        let q_elem = call.q.element_size_bytes;
        check_paged_attn_elems(call, q_elem)?;
        // (c) Hình dạng; N = q.rows / h_q checked (h_q >= 1 đã kiểm ở (a)).
        if call.q.rows % call.h_q != 0 {
            return Err(PlannerError::PagedAttnShape {
                call_id: call.id.clone(),
                detail: format!(
                    "paged_attention q rows {} must be divisible by h_q {} (q.rows % h_q == 0)",
                    call.q.rows, call.h_q
                ),
            });
        }
        let n_tokens =
            call.q
                .rows
                .checked_div(call.h_q)
                .ok_or_else(|| PlannerError::PagedAttnShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "paged_attention q rows {} cannot be divided by h_q {}",
                        call.q.rows, call.h_q
                    ),
                })?;
        check_paged_attn_shapes(call, n_tokens)?;
        // (d) Scale theo elem (mẫu dense).
        check_paged_attn_scale(call, q_elem)?;
        // (e)+(f) Tồn tại, size checked, stride — theo thứ tự mapping.
        check_paged_attn_operands(call, by_name)?;
        effective.push(EffectivePagedAttn {
            call_id: call.id.clone(),
            op_index: call.op_index,
            q: call.q.tensor.clone(),
            out: call.out.tensor.clone(),
            block_table: call.block_table.tensor.clone(),
            tok_seq: call.tok_seq.tensor.clone(),
            ctx_len: call.ctx_len.tensor.clone(),
            scale: call.scale,
            h_q: call.h_q,
            h_kv: call.h_kv,
            page_tokens: call.page_tokens,
        });
    }
    Ok(effective)
}

/// Nhóm (b) của [`validate_paged_kv_write_calls`]: elem của `k_new`/`v_new`,
/// rồi của ba toán hạng i32.
fn check_paged_kv_write_elems(call: &PagedKvWriteCallSpec) -> PlannerResult<()> {
    let k_elem = call.k_new.element_size_bytes;
    if !matches!(k_elem, 2 | 4 | 8) || call.v_new.element_size_bytes != k_elem {
        return Err(PlannerError::PagedKvWriteShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_kv_write requires equal k_new/v_new element sizes in {{2,4,8}}, got k_new={}, v_new={}",
                k_elem, call.v_new.element_size_bytes
            ),
        });
    }
    for (role, spec) in [
        ("block_table", &call.block_table),
        ("tok_seq", &call.tok_seq),
        ("tok_pos", &call.tok_pos),
    ] {
        if spec.element_size_bytes != 4 {
            return Err(PlannerError::PagedKvWriteShape {
                call_id: call.id.clone(),
                detail: format!(
                    "paged_kv_write {role} requires element size 4 (i32), got {}",
                    spec.element_size_bytes
                ),
            });
        }
    }
    Ok(())
}

/// Nhóm (c) của [`validate_paged_kv_write_calls`]: số hàng và số cột của
/// `tok_seq`, `tok_pos`. `n_tok` là `Ntok = k_new.rows / h_kv`, đã kiểm chia hết.
fn check_paged_kv_write_shapes(call: &PagedKvWriteCallSpec, n_tok: u64) -> PlannerResult<()> {
    if call.k_new.cols == 0 {
        return Err(PlannerError::PagedKvWriteShape {
            call_id: call.id.clone(),
            detail: "paged_kv_write requires D >= 1, got k_new cols = 0".to_string(),
        });
    }
    if call.tok_seq.rows != n_tok {
        return Err(PlannerError::PagedKvWriteShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_kv_write tok_seq rows must equal Ntok = k_new rows / h_kv = {}, got {}",
                n_tok, call.tok_seq.rows
            ),
        });
    }
    if call.tok_pos.rows != n_tok {
        return Err(PlannerError::PagedKvWriteShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_kv_write tok_pos rows must equal Ntok = k_new rows / h_kv = {}, got {}",
                n_tok, call.tok_pos.rows
            ),
        });
    }
    if call.tok_seq.cols != 1 {
        return Err(PlannerError::PagedKvWriteShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_kv_write tok_seq cols must be 1 ([Ntok,1]), got {}",
                call.tok_seq.cols
            ),
        });
    }
    if call.tok_pos.cols != 1 {
        return Err(PlannerError::PagedKvWriteShape {
            call_id: call.id.clone(),
            detail: format!(
                "paged_kv_write tok_pos cols must be 1 ([Ntok,1]), got {}",
                call.tok_pos.cols
            ),
        });
    }
    // block_table rows/cols tự do kể cả 0 (kernel/runtime chặn typed).
    Ok(())
}

/// Nhóm (d) và (e) của [`validate_paged_kv_write_calls`]: từng toán hạng arena
/// có trong `by_name`, đúng kích thước, rồi đúng stride.
fn check_paged_kv_write_operands(
    call: &PagedKvWriteCallSpec,
    by_name: &HashMap<&str, &TensorSpec>,
) -> PlannerResult<()> {
    // k_new->A, v_new->B, block_table->Out, tok_seq->Out, tok_pos->Out.
    for (operand, spec, is_vector) in [
        (CopyOperand::A, &call.k_new, false),
        (CopyOperand::B, &call.v_new, false),
        (CopyOperand::Out, &call.block_table, false),
        (CopyOperand::Out, &call.tok_seq, true),
        (CopyOperand::Out, &call.tok_pos, true),
    ] {
        let Some(found) = by_name.get(spec.tensor.as_str()) else {
            return Err(PlannerError::UnknownPagedKvWriteTensor {
                call_id: call.id.clone(),
                operand,
                name: spec.tensor.clone(),
            });
        };
        let expected = paged_kv_write_operand_numel_bytes(&call.id, operand, spec)?;
        if found.size_bytes != expected {
            return Err(PlannerError::PagedKvWriteShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has size {} bytes, expected {} from shape",
                    spec.tensor, found.size_bytes, expected
                ),
            });
        }
        let expected_stride0 = if is_vector {
            1
        } else {
            i64::try_from(spec.cols).map_err(|_| PlannerError::PagedKvWriteShape {
                call_id: call.id.clone(),
                detail: format!(
                    "paged_kv_write operand {operand:?} cols {} exceeds i64 range for stride0",
                    spec.cols
                ),
            })?
        };
        if spec.stride1 != 1 || spec.stride0 != expected_stride0 {
            return Err(PlannerError::PagedKvWriteShape {
                call_id: call.id.clone(),
                detail: format!(
                    "operand {operand:?} tensor {} has non-contiguous strides stride0={}, stride1={} for shape [{},{}]; v1 requires stride0=={} && stride1==1",
                    spec.tensor, spec.stride0, spec.stride1, spec.rows, spec.cols, expected_stride0
                ),
            });
        }
    }
    Ok(())
}

/// Validate các lời gọi paged_kv_write trên danh sách tensor gốc và trả
/// toán hạng hiệu dụng. Dạng 2-D: `k_new`/`v_new` `[Ntok*Hkv, D]`,
/// `block_table` `[B, M]`, `tok_seq`/`tok_pos` `[Ntok, 1]` (xem
/// [`PagedKvWriteCallSpec`]). Không có arena out và không có spec của
/// `kv_cache`: đầu ghi duy nhất là pool, descriptor do runner dựng (xem
/// [`PagedOperandSpec`]).
///
/// Thứ tự kiểm:
/// (a) tham số plan: `h_kv >= 1`, `page_tokens >= 1`, sai là
/// `PagedKvWriteShape`;
/// (b) elem: `k_new`/`v_new` bằng nhau và thuộc {2, 4, 8};
/// `block_table`/`tok_seq`/`tok_pos` elem == 4 (i32);
/// (c) hình dạng: `k_new` cùng dims với `v_new` ([Ntok*Hkv, D]); `D >= 1`;
/// `tok_seq.rows == Ntok` và `tok_pos.rows == Ntok`;
/// `tok_seq.cols == 1` và `tok_pos.cols == 1`; `block_table` rows/cols
/// tự do kể cả 0 (kernel/runtime chặn typed khi dùng);
/// (d) stride: `k_new`/`v_new`/`block_table` là `(cols, 1)`,
/// `tok_seq`/`tok_pos` là `(1, 1)` — `i64::try_from(cols)`, không trần
/// `as i64`;
/// (e) mọi operand arena phải tồn tại trong `tensors` với size checked
/// `rows*cols*element_size_bytes`.
/// Id trùng với bất kỳ loại call trước nào (17 loại trước cộng thêm
/// paged_attention) là `DuplicatePagedKvWriteCall` — trùng id với một
/// paged_attention phải bị Duplicate ở đây.
///
/// Mapping `CopyOperand` cho [`PlannerError::UnknownPagedKvWriteTensor`]:
/// k_new->A, v_new->B, block_table->Out, tok_seq->Out, tok_pos->Out.
#[allow(clippy::too_many_arguments)]
fn validate_paged_kv_write_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
    binaries: &[BinaryCallSpec],
    unaries: &[UnaryCallSpec],
    compares: &[CompareCallSpec],
    casts: &[CastCallSpec],
    scalars: &[ScaleAxpyCallSpec],
    softmaxes: &[SoftmaxCallSpec],
    norms: &[NormCallSpec],
    reduces: &[ReduceCallSpec],
    embeddings: &[EmbeddingCallSpec],
    masked_fills: &[MaskedFillCallSpec],
    ropes: &[RopeCallSpec],
    argmaxes: &[ArgmaxCallSpec],
    dense_attns: &[DenseAttnCallSpec],
    samples: &[SampleCallSpec],
    copies: &[CopyCallSpec],
    topks: &[TopkCallSpec],
    paged_attns: &[PagedAttnCallSpec],
    paged_kv_writes: &[PagedKvWriteCallSpec],
) -> PlannerResult<Vec<EffectivePagedKvWrite>> {
    let prior_ids: HashSet<&str> = matmuls
        .iter()
        .map(|m| m.id.as_str())
        .chain(binaries.iter().map(|b| b.id.as_str()))
        .chain(unaries.iter().map(|u| u.id.as_str()))
        .chain(compares.iter().map(|c| c.id.as_str()))
        .chain(casts.iter().map(|c| c.id.as_str()))
        .chain(scalars.iter().map(|s| s.id.as_str()))
        .chain(softmaxes.iter().map(|s| s.id.as_str()))
        .chain(norms.iter().map(|n| n.id.as_str()))
        .chain(reduces.iter().map(|r| r.id.as_str()))
        .chain(embeddings.iter().map(|e| e.id.as_str()))
        .chain(masked_fills.iter().map(|m| m.id.as_str()))
        .chain(ropes.iter().map(|r| r.id.as_str()))
        .chain(argmaxes.iter().map(|a| a.id.as_str()))
        .chain(dense_attns.iter().map(|d| d.id.as_str()))
        .chain(samples.iter().map(|s| s.id.as_str()))
        .chain(copies.iter().map(|c| c.id.as_str()))
        .chain(topks.iter().map(|t| t.id.as_str()))
        .chain(paged_attns.iter().map(|p| p.id.as_str()))
        .collect();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut effective = Vec::with_capacity(paged_kv_writes.len());
    for call in paged_kv_writes {
        if !seen.insert(call.id.as_str()) || prior_ids.contains(call.id.as_str()) {
            // Nhất quán kind với verifier (DuplicatePagedKvWriteCall).
            return Err(PlannerError::DuplicatePagedKvWriteCall {
                id: call.id.clone(),
            });
        }
        // (a) Tham số plan.
        if call.h_kv == 0 || call.page_tokens == 0 {
            return Err(PlannerError::PagedKvWriteShape {
                call_id: call.id.clone(),
                detail: format!(
                    "paged_kv_write requires h_kv>=1 and page_tokens>=1, got h_kv={}, page_tokens={}",
                    call.h_kv, call.page_tokens
                ),
            });
        }
        // (b) Elem.
        check_paged_kv_write_elems(call)?;
        // (c) Hình dạng.
        if call.k_new.rows != call.v_new.rows || call.k_new.cols != call.v_new.cols {
            return Err(PlannerError::PagedKvWriteShape {
                call_id: call.id.clone(),
                detail: format!(
                    "paged_kv_write k_new/v_new shape must be equal [Ntok*Hkv,D] = [{}, {}], got k_new=[{}, {}], v_new=[{}, {}]",
                    call.k_new.rows,
                    call.k_new.cols,
                    call.k_new.rows,
                    call.k_new.cols,
                    call.v_new.rows,
                    call.v_new.cols
                ),
            });
        }
        // Ntok = k_new.rows / h_kv checked (h_kv >= 1 đã kiểm ở (a)) —
        // phẳng hoá [Ntok*Hkv, D] khớp conversion của runner sang
        // [Ntok, Hkv, D] của kernel (đối chiếu attn: N = q.rows / h_q).
        // Trước đây lấy thẳng k_new.rows làm Ntok: chỉ đúng khi Hkv=1
        // (lệch ngữ nghĩa planner-vs-runner khi Hkv>1).
        if call.k_new.rows % call.h_kv != 0 {
            return Err(PlannerError::PagedKvWriteShape {
                call_id: call.id.clone(),
                detail: format!(
                    "paged_kv_write k_new rows {} must be divisible by h_kv {} (k_new.rows % h_kv == 0)",
                    call.k_new.rows, call.h_kv
                ),
            });
        }
        let n_tok = call.k_new.rows.checked_div(call.h_kv).ok_or_else(|| {
            PlannerError::PagedKvWriteShape {
                call_id: call.id.clone(),
                detail: format!(
                    "paged_kv_write k_new rows {} cannot be divided by h_kv {}",
                    call.k_new.rows, call.h_kv
                ),
            }
        })?;
        check_paged_kv_write_shapes(call, n_tok)?;
        // (d)+(e) Tồn tại, size checked, stride — theo thứ tự mapping.
        check_paged_kv_write_operands(call, by_name)?;
        effective.push(EffectivePagedKvWrite {
            call_id: call.id.clone(),
            op_index: call.op_index,
            k_new: call.k_new.tensor.clone(),
            v_new: call.v_new.tensor.clone(),
            block_table: call.block_table.tensor.clone(),
            tok_seq: call.tok_seq.tensor.clone(),
            tok_pos: call.tok_pos.tensor.clone(),
            h_kv: call.h_kv,
            page_tokens: call.page_tokens,
        });
    }
    Ok(effective)
}

/// Các lời gọi op của một bước cho [`plan_step_calls`], mỗi loại op một lát.
///
/// Doc của từng trường ghi trường nào của [`StepPlan`] nhận op hiệu dụng của
/// loại đó. Trường rỗng nghĩa là bước không có lời gọi loại đó, và trường
/// tương ứng của plan rỗng; `PlanCalls::default()` là bước không có lời gọi
/// nào.
///
/// `kv_cache` của paged_attention và paged_kv_write không phải tensor arena:
/// plan không có spec của nó, runner dựng descriptor từ pool tại điểm gọi
/// (xem [`PagedOperandSpec`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct PlanCalls<'a> {
    /// Matmul, vào `matmuls`; copy planner chèn quanh matmul vào `copies`.
    pub matmuls: &'a [MatmulCallSpec],
    /// Binary elementwise, vào `binary_ops`.
    pub binaries: &'a [BinaryCallSpec],
    /// Unary elementwise, vào `unary_ops`.
    pub unaries: &'a [UnaryCallSpec],
    /// Compare elementwise, vào `compare_ops`.
    pub compares: &'a [CompareCallSpec],
    /// Cast, vào `cast_ops`.
    pub casts: &'a [CastCallSpec],
    /// Scale/axpy với hệ số scalar, vào `scale_ops`.
    pub scalars: &'a [ScaleAxpyCallSpec],
    /// Softmax, vào `softmax_ops`.
    pub softmaxes: &'a [SoftmaxCallSpec],
    /// Norm (rmsnorm/layernorm), vào `norm_ops`.
    pub norms: &'a [NormCallSpec],
    /// Reduce (sum/mean/max về scalar), vào `reduce_ops`.
    pub reduces: &'a [ReduceCallSpec],
    /// Embedding, vào `embedding_ops`.
    pub embeddings: &'a [EmbeddingCallSpec],
    /// Cross entropy (loss trung bình về scalar), vào `cross_entropy_ops`.
    pub cross_entropies: &'a [CrossEntropyCallSpec],
    /// masked_fill, vào `masked_fill_ops`.
    pub masked_fills: &'a [MaskedFillCallSpec],
    /// Rope, vào `rope_ops`.
    pub ropes: &'a [RopeCallSpec],
    /// Argmax, vào `argmax_ops`.
    pub argmaxes: &'a [ArgmaxCallSpec],
    /// Dense attention, vào `dense_attn_ops`.
    pub dense_attns: &'a [DenseAttnCallSpec],
    /// Sample, vào `sample_ops`.
    pub samples: &'a [SampleCallSpec],
    /// User op `out = copy(src)`, vào `copy_ops`; khác hẳn `CopyInsertion` do
    /// planner chèn quanh matmul.
    pub copies: &'a [CopyCallSpec],
    /// `(values, indices) = topk(x, k)` ở dạng 2-D (xem [`TopkCallSpec`]),
    /// vào `topk_ops`.
    pub topks: &'a [TopkCallSpec],
    /// paged_attention, vào `paged_attn_ops`.
    pub attns: &'a [PagedAttnCallSpec],
    /// paged_kv_write, vào `paged_kv_write_ops`. Không có out trong arena nên
    /// không có kiểm liveness cho out. Thứ tự giữa paged_attention và
    /// paged_kv_write tại cùng `op_index` do liveness qua `op_index` người
    /// dùng đặt quyết định.
    pub kv_writes: &'a [PagedKvWriteCallSpec],
}

/// Op hiệu dụng của mọi loại op trừ matmul, do [`validate_step_calls`] dựng;
/// mỗi trường vào trường cùng tên của [`StepPlan`].
struct EffectiveOps {
    binary_ops: Vec<EffectiveBinary>,
    unary_ops: Vec<EffectiveUnary>,
    compare_ops: Vec<EffectiveCompare>,
    cast_ops: Vec<EffectiveCast>,
    scale_ops: Vec<EffectiveScaleAxpy>,
    softmax_ops: Vec<EffectiveSoftmax>,
    norm_ops: Vec<EffectiveNorm>,
    reduce_ops: Vec<EffectiveReduce>,
    embedding_ops: Vec<EffectiveEmbedding>,
    cross_entropy_ops: Vec<EffectiveCrossEntropy>,
    masked_fill_ops: Vec<EffectiveMaskedFill>,
    rope_ops: Vec<EffectiveRope>,
    argmax_ops: Vec<EffectiveArgmax>,
    dense_attn_ops: Vec<EffectiveDenseAttn>,
    sample_ops: Vec<EffectiveSample>,
    copy_ops: Vec<EffectiveCopyCall>,
    topk_ops: Vec<EffectiveTopk>,
    paged_attn_ops: Vec<EffectivePagedAttn>,
    paged_kv_write_ops: Vec<EffectivePagedKvWrite>,
}

/// Chạy validator của mọi loại op trừ matmul (toán hạng matmul được kiểm
/// trong [`expand_matmul_copies`]) và gom op hiệu dụng. Thứ tự gọi quyết định
/// lỗi nào được trả khi nhiều lời gọi cùng sai; không đổi chỗ.
fn validate_step_calls(
    by_name: &HashMap<&str, &TensorSpec>,
    calls: &PlanCalls<'_>,
) -> PlannerResult<EffectiveOps> {
    // Phân rã đủ 20 trường, không dùng `..`: thêm trường vào `PlanCalls` mà
    // quên kiểm ở đây là lỗi biên dịch, không phải lời gọi bị bỏ qua.
    // `cross_entropies` đi qua `calls` ở validator cuối; `fills` và `dense` là
    // tên ngắn để mỗi danh sách tham số bên dưới gọn trong hai dòng.
    let PlanCalls {
        matmuls,
        binaries,
        unaries,
        compares,
        casts,
        scalars,
        softmaxes,
        norms,
        reduces,
        embeddings,
        cross_entropies: _,
        masked_fills: fills,
        ropes,
        argmaxes,
        dense_attns: dense,
        samples,
        copies,
        topks,
        attns,
        kv_writes,
    } = *calls;
    let binary_ops = validate_binary_calls(by_name, matmuls, binaries)?;
    let unary_ops = validate_unary_calls(by_name, matmuls, binaries, unaries)?;
    let compare_ops = validate_compare_calls(by_name, matmuls, binaries, unaries, compares)?;
    let cast_ops = validate_cast_calls(by_name, matmuls, binaries, unaries, compares, casts)?;
    let scale_ops = validate_scale_axpy_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars,
    )?;
    let softmax_ops = validate_softmax_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes,
    )?;
    let norm_ops = validate_norm_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms,
    )?;
    let reduce_ops = validate_reduce_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms, reduces,
    )?;
    let embedding_ops = validate_embedding_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms, reduces,
        embeddings,
    )?;
    let masked_fill_ops = validate_masked_fill_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms, reduces,
        embeddings, fills,
    )?;
    let rope_ops = validate_rope_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms, reduces,
        embeddings, fills, ropes,
    )?;
    let argmax_ops = validate_argmax_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms, reduces,
        embeddings, fills, ropes, argmaxes,
    )?;
    let dense_attn_ops = validate_dense_attn_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms, reduces,
        embeddings, fills, ropes, argmaxes, dense,
    )?;
    let sample_ops = validate_sample_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms, reduces,
        embeddings, fills, ropes, argmaxes, dense, samples,
    )?;
    let copy_ops = validate_copy_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms, reduces,
        embeddings, fills, ropes, argmaxes, dense, samples, copies,
    )?;
    let topk_ops = validate_topk_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms, reduces,
        embeddings, fills, ropes, argmaxes, dense, samples, copies, topks,
    )?;
    let paged_attn_ops = validate_paged_attn_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms, reduces,
        embeddings, fills, ropes, argmaxes, dense, samples, copies, topks, attns,
    )?;
    let paged_kv_write_ops = validate_paged_kv_write_calls(
        by_name, matmuls, binaries, unaries, compares, casts, scalars, softmaxes, norms, reduces,
        embeddings, fills, ropes, argmaxes, dense, samples, copies, topks, attns, kv_writes,
    )?;
    let cross_entropy_ops = validate_cross_entropy_calls(by_name, calls)?;
    Ok(EffectiveOps {
        binary_ops,
        unary_ops,
        compare_ops,
        cast_ops,
        scale_ops,
        softmax_ops,
        norm_ops,
        reduce_ops,
        embedding_ops,
        cross_entropy_ops,
        masked_fill_ops,
        rope_ops,
        argmax_ops,
        dense_attn_ops,
        sample_ops,
        copy_ops,
        topk_ops,
        paged_attn_ops,
        paged_kv_write_ops,
    })
}

/// Planner tự kiểm liveness của binary trước khi xếp offset: cả ba toán
/// hạng phải sống tại op_index (def <= op_index <= last). Verifier kiểm
/// lại độc lập; planner không được sinh plan mà verifier sẽ từ chối
/// (fix closeout lát binary).
fn check_binary_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    binaries: &[BinaryCallSpec],
) -> PlannerResult<()> {
    for call in binaries {
        for (operand, name) in [
            (CopyOperand::A, call.a.tensor.as_str()),
            (CopyOperand::B, call.b.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            // validate_binary_calls đã kiểm tồn tại + size; ở đây chỉ còn
            // liveness. Tên thiếu đã bị chặn ở validate nên unwrap an toàn
            // qua nhánh UnknownBinaryTensor tương ứng.
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownBinaryTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::BinaryShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Unary closeout tương tự: cả x và out phải sống tại op_index.
fn check_unary_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    unaries: &[UnaryCallSpec],
) -> PlannerResult<()> {
    for call in unaries {
        for (operand, name) in [
            (CopyOperand::A, call.x.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownUnaryTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::UnaryShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Compare closeout tương tự: cả a, b và out phải sống tại op_index
/// (out của eq/lt mang kích thước phần tử khác vẫn sống như tensor
/// bình thường trong vùng step).
fn check_compare_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    compares: &[CompareCallSpec],
) -> PlannerResult<()> {
    for call in compares {
        for (operand, name) in [
            (CopyOperand::A, call.a.tensor.as_str()),
            (CopyOperand::B, call.b.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownCompareTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::CompareShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Cast closeout tương tự: cả x và out phải sống tại op_index
/// (out mang kích thước phần tử khác vẫn sống như tensor bình thường
/// trong vùng step).
fn check_cast_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    casts: &[CastCallSpec],
) -> PlannerResult<()> {
    for call in casts {
        for (operand, name) in [
            (CopyOperand::A, call.x.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownCastTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::CastShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Scale/axpy closeout tương tự: cả x và y/out phải sống tại
/// op_index (y của axpy là toán hạng inout nên cũng phải sống như
/// tensor bình thường trong vùng step).
fn check_scale_axpy_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    scalars: &[ScaleAxpyCallSpec],
) -> PlannerResult<()> {
    for call in scalars {
        for (operand, name) in [
            (CopyOperand::A, call.x.tensor.as_str()),
            (CopyOperand::Out, call.y_or_out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownScaleAxpyTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::ScaleAxpyShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Softmax closeout tương tự: cả x và out phải sống tại op_index.
fn check_softmax_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    softmaxes: &[SoftmaxCallSpec],
) -> PlannerResult<()> {
    for call in softmaxes {
        for (operand, name) in [
            (CopyOperand::A, call.x.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownSoftmaxTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::SoftmaxShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Norm closeout tương tự: cả x, weight, bias (khi có) và out phải
/// sống tại op_index. Mapping operand: x->A, weight->B, bias->Out,
/// out->Out (xem ghi chú ở validate_norm_calls).
fn check_norm_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    norms: &[NormCallSpec],
) -> PlannerResult<()> {
    for call in norms {
        let mut operands: Vec<(CopyOperand, &str)> = vec![
            (CopyOperand::A, call.x.tensor.as_str()),
            (CopyOperand::B, call.weight.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ];
        if let Some(bias) = &call.bias {
            operands.push((CopyOperand::Out, bias.tensor.as_str()));
        }
        for (operand, name) in operands {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownNormTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::NormShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Embedding closeout tương tự: cả idx, weight và out phải sống tại
/// op_index. Mapping operand: idx->A, weight->B, out->Out (xem ghi
/// chú ở validate_embedding_calls).
fn check_embedding_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    embeddings: &[EmbeddingCallSpec],
) -> PlannerResult<()> {
    for call in embeddings {
        for (operand, name) in [
            (CopyOperand::A, call.idx.tensor.as_str()),
            (CopyOperand::B, call.weight.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownEmbeddingTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::EmbeddingShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// CrossEntropy closeout tương tự: cả logits, target và out phải sống
/// tại op_index. Mapping operand: logits->A, target->B, out->Out (xem
/// ghi chú ở validate_cross_entropy_calls).
fn check_cross_entropy_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    cross_entropies: &[CrossEntropyCallSpec],
) -> PlannerResult<()> {
    for call in cross_entropies {
        for (operand, name) in [
            (CopyOperand::A, call.logits.tensor.as_str()),
            (CopyOperand::B, call.target.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownCrossEntropyTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::CrossEntropyShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// MaskedFill closeout tương tự: cả x, mask và out phải sống tại
/// op_index. Mapping operand: x->A, mask->B, out->Out (xem ghi
/// chú ở validate_masked_fill_calls).
fn check_masked_fill_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    masked_fills: &[MaskedFillCallSpec],
) -> PlannerResult<()> {
    for call in masked_fills {
        for (operand, name) in [
            (CopyOperand::A, call.x.tensor.as_str()),
            (CopyOperand::B, call.mask.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownMaskedFillTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::MaskedFillShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Rope closeout tương tự: cả x, cos, sin và out phải sống tại
/// op_index. Mapping operand: x->A, cos->B, sin->Out, out->Out
/// (xem ghi chú ở validate_rope_calls).
fn check_rope_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    ropes: &[RopeCallSpec],
) -> PlannerResult<()> {
    for call in ropes {
        for (operand, name) in [
            (CopyOperand::A, call.x.tensor.as_str()),
            (CopyOperand::B, call.cos.tensor.as_str()),
            (CopyOperand::Out, call.sin.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownRopeTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::RopeShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Argmax closeout tương tự: cả x và out phải sống tại op_index.
/// Mapping operand: x->A, out->Out (xem ghi chú ở validate_argmax_calls).
fn check_argmax_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    argmaxes: &[ArgmaxCallSpec],
) -> PlannerResult<()> {
    for call in argmaxes {
        for (operand, name) in [
            (CopyOperand::A, call.x.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownArgmaxTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::ArgmaxShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// DenseAttention closeout tương tự: cả q, k, v và out phải sống tại
/// op_index. Mapping operand: q->A, k->B, v->Out, out->Out (xem ghi
/// chú ở validate_dense_attn_calls).
fn check_dense_attn_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    dense_attns: &[DenseAttnCallSpec],
) -> PlannerResult<()> {
    for call in dense_attns {
        for (operand, name) in [
            (CopyOperand::A, call.q.tensor.as_str()),
            (CopyOperand::B, call.k.tensor.as_str()),
            (CopyOperand::Out, call.v.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownDenseAttnTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::DenseAttnShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Sample closeout tương tự: cả logits và out phải sống tại
/// op_index. Mapping operand: logits->A, out->Out (xem ghi chú ở
/// validate_sample_calls).
fn check_sample_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    samples: &[SampleCallSpec],
) -> PlannerResult<()> {
    for call in samples {
        for (operand, name) in [
            (CopyOperand::A, call.logits.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownSampleTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::SampleShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Copy closeout tương tự: cả src và out phải sống tại op_index.
/// Mapping operand: src->A, out->Out (xem ghi chú ở
/// validate_copy_calls).
fn check_copy_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    copies: &[CopyCallSpec],
) -> PlannerResult<()> {
    for call in copies {
        for (operand, name) in [
            (CopyOperand::A, call.src.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownCopyTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::CopyShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Topk closeout tương tự: cả x, values và indices phải sống tại
/// op_index. Mapping operand: x->A, values->B, indices->Out (xem ghi
/// chú ở validate_topk_calls).
fn check_topk_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    topks: &[TopkCallSpec],
) -> PlannerResult<()> {
    for call in topks {
        for (operand, name) in [
            (CopyOperand::A, call.x.tensor.as_str()),
            (CopyOperand::B, call.values.tensor.as_str()),
            (CopyOperand::Out, call.indices.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownTopkTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::TopkShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// PagedAttention closeout tương tự: cả q, block_table, tok_seq,
/// ctx_len và out phải sống tại op_index. Mapping operand:
/// q->A, block_table->B, tok_seq->Out, ctx_len->Out, out->Out (xem
/// ghi chú ở validate_paged_attn_calls). `kv_cache` không phải
/// tensor arena nên không có liveness của nó ở đây.
fn check_paged_attn_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    attns: &[PagedAttnCallSpec],
) -> PlannerResult<()> {
    for call in attns {
        for (operand, name) in [
            (CopyOperand::A, call.q.tensor.as_str()),
            (CopyOperand::B, call.block_table.tensor.as_str()),
            (CopyOperand::Out, call.tok_seq.tensor.as_str()),
            (CopyOperand::Out, call.ctx_len.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownPagedAttnTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::PagedAttnShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// PagedKvWrite closeout tương tự: cả k_new, v_new, block_table,
/// tok_seq và tok_pos phải sống tại op_index. Mapping operand:
/// k_new->A, v_new->B, block_table->Out, tok_seq->Out,
/// tok_pos->Out (xem ghi chú ở validate_paged_kv_write_calls).
/// KvWrite không có arena out nên không có liveness out;
/// `kv_cache` là pool, không phải tensor arena.
fn check_paged_kv_write_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    kv_writes: &[PagedKvWriteCallSpec],
) -> PlannerResult<()> {
    for call in kv_writes {
        for (operand, name) in [
            (CopyOperand::A, call.k_new.tensor.as_str()),
            (CopyOperand::B, call.v_new.tensor.as_str()),
            (CopyOperand::Out, call.block_table.tensor.as_str()),
            (CopyOperand::Out, call.tok_seq.tensor.as_str()),
            (CopyOperand::Out, call.tok_pos.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownPagedKvWriteTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::PagedKvWriteShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Reduce closeout tương tự: cả x và out phải sống tại op_index.
/// Mapping operand: x->A, out->Out (xem ghi chú ở validate_reduce_calls).
fn check_reduce_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    reduces: &[ReduceCallSpec],
) -> PlannerResult<()> {
    for call in reduces {
        for (operand, name) in [
            (CopyOperand::A, call.x.tensor.as_str()),
            (CopyOperand::Out, call.out.tensor.as_str()),
        ] {
            let Some(spec) = by_name.get(name) else {
                return Err(PlannerError::UnknownReduceTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: name.to_string(),
                });
            };
            if !(spec.def <= call.op_index && call.op_index <= spec.last) {
                return Err(PlannerError::ReduceShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {name} live range [{}, {}] does not cover op_index {}",
                        spec.def, spec.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Matmul closeout tương tự: cả a, b và out phải sống tại op_index. Tên
/// thiếu dùng cùng lỗi `UnknownTensor` như `validate_matmul_call`. Bản copy
/// tổng hợp do planner chèn có `def`/`last` phủ đúng các call dùng nó (bản
/// dùng chung lấy min/max op_index của các call, bản riêng lấy op_index của
/// call), nên không cần kiểm thêm liveness của copy; nguồn copy đã được kiểm
/// ở đây trên tensor gốc.
fn check_matmul_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    matmuls: &[MatmulCallSpec],
) -> PlannerResult<()> {
    for call in matmuls {
        for (operand, spec) in [
            (CopyOperand::A, &call.a),
            (CopyOperand::B, &call.b),
            (CopyOperand::Out, &call.out),
        ] {
            let Some(found) = by_name.get(spec.tensor.as_str()) else {
                return Err(PlannerError::UnknownTensor {
                    call_id: call.id.clone(),
                    operand,
                    name: spec.tensor.clone(),
                });
            };
            if !(found.def <= call.op_index && call.op_index <= found.last) {
                return Err(PlannerError::MatmulShape {
                    call_id: call.id.clone(),
                    detail: format!(
                        "operand {operand:?} tensor {} live range [{}, {}] does not cover op_index {}",
                        spec.tensor, found.def, found.last, call.op_index
                    ),
                });
            }
        }
    }
    Ok(())
}

/// Closeout liveness của mọi loại op, chạy sau mọi validator và trước khi xếp
/// offset. Thứ tự gọi quyết định lỗi nào được trả khi nhiều lời gọi cùng sai;
/// không đổi chỗ. Matmul kiểm cuối để lỗi của loại op khác vẫn thắng như cũ.
fn check_call_liveness(
    by_name: &HashMap<&str, &TensorSpec>,
    calls: &PlanCalls<'_>,
) -> PlannerResult<()> {
    // Phân rã đủ 20 trường, không dùng `..`: quên kiểm một loại op ở đây là
    // lỗi biên dịch.
    let PlanCalls {
        matmuls,
        binaries,
        unaries,
        compares,
        casts,
        scalars,
        softmaxes,
        norms,
        reduces,
        embeddings,
        cross_entropies,
        masked_fills,
        ropes,
        argmaxes,
        dense_attns,
        samples,
        copies,
        topks,
        attns,
        kv_writes,
    } = *calls;
    check_binary_liveness(by_name, binaries)?;
    check_unary_liveness(by_name, unaries)?;
    check_compare_liveness(by_name, compares)?;
    check_cast_liveness(by_name, casts)?;
    check_scale_axpy_liveness(by_name, scalars)?;
    check_softmax_liveness(by_name, softmaxes)?;
    check_norm_liveness(by_name, norms)?;
    check_embedding_liveness(by_name, embeddings)?;
    check_cross_entropy_liveness(by_name, cross_entropies)?;
    check_masked_fill_liveness(by_name, masked_fills)?;
    check_rope_liveness(by_name, ropes)?;
    check_argmax_liveness(by_name, argmaxes)?;
    check_dense_attn_liveness(by_name, dense_attns)?;
    check_sample_liveness(by_name, samples)?;
    check_copy_liveness(by_name, copies)?;
    check_topk_liveness(by_name, topks)?;
    check_paged_attn_liveness(by_name, attns)?;
    check_paged_kv_write_liveness(by_name, kv_writes)?;
    check_reduce_liveness(by_name, reduces)?;
    check_matmul_liveness(by_name, matmuls)?;
    Ok(())
}

/// Op lớn nhất của step: op_index lớn nhất trên mọi lời gọi của mọi loại
/// op, `None` khi step không có lời gọi nào. Effective op trong `StepPlan`
/// giữ op_index của lời gọi sinh ra nó, nên op lớn nhất mà builder backward
/// tính từ plan (`build_backward_for_step_typed`) không vượt giá trị này, và
/// bản copy được nới tới đây luôn được builder coi là giữ sống.
fn last_op_index(calls: &PlanCalls<'_>) -> Option<u32> {
    // Phân rã đủ 20 trường, không dùng `..`: quên một loại op ở đây là lỗi
    // biên dịch, không phải op lớn nhất bị tính thiếu.
    let PlanCalls {
        matmuls,
        binaries,
        unaries,
        compares,
        casts,
        scalars,
        softmaxes,
        norms,
        reduces,
        embeddings,
        cross_entropies,
        masked_fills,
        ropes,
        argmaxes,
        dense_attns,
        samples,
        copies,
        topks,
        attns,
        kv_writes,
    } = *calls;
    matmuls
        .iter()
        .map(|c| c.op_index)
        .chain(binaries.iter().map(|c| c.op_index))
        .chain(unaries.iter().map(|c| c.op_index))
        .chain(compares.iter().map(|c| c.op_index))
        .chain(casts.iter().map(|c| c.op_index))
        .chain(scalars.iter().map(|c| c.op_index))
        .chain(softmaxes.iter().map(|c| c.op_index))
        .chain(norms.iter().map(|c| c.op_index))
        .chain(reduces.iter().map(|c| c.op_index))
        .chain(embeddings.iter().map(|c| c.op_index))
        .chain(cross_entropies.iter().map(|c| c.op_index))
        .chain(masked_fills.iter().map(|c| c.op_index))
        .chain(ropes.iter().map(|c| c.op_index))
        .chain(argmaxes.iter().map(|c| c.op_index))
        .chain(dense_attns.iter().map(|c| c.op_index))
        .chain(samples.iter().map(|c| c.op_index))
        .chain(copies.iter().map(|c| c.op_index))
        .chain(topks.iter().map(|c| c.op_index))
        .chain(attns.iter().map(|c| c.op_index))
        .chain(kv_writes.iter().map(|c| c.op_index))
        .max()
}

/// Kiểm `def <= last` của mọi spec (tensor gốc lẫn copy tổng hợp), rồi làm
/// tròn size của từng spec lên bội `alignment`. Trả size đã làm tròn theo thứ
/// tự `specs` và `separate_bytes` là tổng của chúng, cộng có kiểm tra tràn.
fn align_spec_sizes(specs: &[TensorSpec], alignment: u64) -> PlannerResult<(Vec<u64>, u64)> {
    for spec in specs {
        if spec.def > spec.last {
            return Err(PlannerError::InvalidLiveRange {
                tensor: spec.name.clone(),
                def: spec.def,
                last: spec.last,
            });
        }
    }

    let aligned_sizes: Vec<u64> = specs
        .iter()
        .map(|s| round_up(s.size_bytes, alignment, &s.name))
        .collect::<PlannerResult<Vec<_>>>()?;

    let mut separate_bytes = 0u64;
    for (spec, size) in specs.iter().zip(&aligned_sizes) {
        separate_bytes =
            separate_bytes
                .checked_add(*size)
                .ok_or_else(|| PlannerError::SizeOverflow {
                    tensor: spec.name.clone(),
                })?;
    }
    Ok((aligned_sizes, separate_bytes))
}

/// `lower_bound_bytes` của plan. `specs` và `aligned_sizes` phải đã qua
/// [`align_spec_sizes`].
fn lower_bound_at_defs(specs: &[TensorSpec], aligned_sizes: &[u64]) -> PlannerResult<u64> {
    // Lower bound at def points (see module design notes): max, trên từng giá
    // trị def phân biệt, của tổng size các spec có def <= điểm <= last. Tính
    // bằng quét sự kiện O(n log n) thay cho cộng lại mọi spec ở từng điểm;
    // kết quả giống hệt bản cũ:
    // - mọi spec đã qua kiểm def <= last ở `align_spec_sizes`, nên spec có
    //   last < điểm thì def <= last < điểm: nó đã được cộng (đúng một lần, ở
    //   điểm def của nó) trước khi bị trừ. Sau hai vòng trong, `live_bytes`
    //   bằng đúng tổng bản cũ tính tại điểm đó;
    // - điểm được duyệt là các def phân biệt theo thứ tự tăng, như `BTreeSet`
    //   cũ; thứ tự cộng trong một điểm không đổi tổng vì không có tràn.
    // Tràn: `align_spec_sizes` đã cộng có kiểm tra size của MỌI spec vào
    // `separate_bytes` mà không tràn. `live_bytes` luôn là tổng của một tập con
    // các spec (mỗi spec nhiều nhất một lần) nên không vượt `separate_bytes`, và
    // mỗi lần trừ chỉ trừ size đang nằm trong tổng. Nhánh lỗi của
    // `checked_add`/`checked_sub` vì vậy không bao giờ chạy; giữ để phòng thủ,
    // cùng biến thể `SizeOverflow`.
    let mut by_def: Vec<usize> = (0..specs.len()).collect();
    by_def.sort_unstable_by_key(|&i| specs[i].def);
    let mut by_last: Vec<usize> = (0..specs.len()).collect();
    by_last.sort_unstable_by_key(|&i| specs[i].last);
    let mut lower_bound_bytes = 0u64;
    let mut live_bytes = 0u64;
    let (mut next_def, mut next_last) = (0usize, 0usize);
    while let Some(&first) = by_def.get(next_def) {
        let point = specs[first].def;
        while let Some(&i) = by_def.get(next_def).filter(|&&i| specs[i].def == point) {
            let Some(sum) = live_bytes.checked_add(aligned_sizes[i]) else {
                return Err(PlannerError::SizeOverflow {
                    tensor: specs[i].name.clone(),
                });
            };
            live_bytes = sum;
            next_def += 1;
        }
        while let Some(&i) = by_last.get(next_last).filter(|&&i| specs[i].last < point) {
            let Some(rest) = live_bytes.checked_sub(aligned_sizes[i]) else {
                return Err(PlannerError::SizeOverflow {
                    tensor: specs[i].name.clone(),
                });
            };
            live_bytes = rest;
            next_last += 1;
        }
        lower_bound_bytes = lower_bound_bytes.max(live_bytes);
    }
    Ok(lower_bound_bytes)
}

/// Kết quả của [`place_tensors`]; cả hai trường theo chỉ số của `specs`.
struct Placement {
    /// Offset trong vùng `step`.
    offsets: Vec<Option<u64>>,
    /// Thứ tự đặt, vào `PlannedTensor.placement_index`.
    placement_of: Vec<usize>,
}

/// Xếp offset greedy: đặt từng spec theo size đã làm tròn giảm dần (hòa
/// thì `def` nhỏ hơn trước, rồi chỉ số nhỏ hơn trước), mỗi spec vào khe sớm
/// nhất không xung đột với các tensor đã đặt có khoảng sống giao nó.
fn place_tensors(specs: &[TensorSpec], aligned_sizes: &[u64]) -> PlannerResult<Placement> {
    let mut order: Vec<usize> = (0..specs.len()).collect();
    order.sort_by(|&i, &j| {
        aligned_sizes[j]
            .cmp(&aligned_sizes[i])
            .then_with(|| specs[i].def.cmp(&specs[j].def))
            .then_with(|| i.cmp(&j))
    });

    // Tensor đã đặt, theo thứ tự đặt: phần tử thứ k của `placed` và
    // `placed_live` là tensor có placement_index == k (mỗi vòng dưới push
    // đúng một lần vào cả hai). `placed_live` là mảng gọn (def, last) song
    // song với `placed`, cho vòng lọc xung đột đi tuần tự trên 8 byte/phần tử.
    struct Placed {
        spec_index: usize,
        offset: u64,
        size: u64,
    }
    // Chỉ mục khoảng theo khối: `block_span[b]` = (min def, max last)
    // của khối `placed_live[b * PLACE_BLOCK..]` (tối đa PLACE_BLOCK phần tử).
    // Khoảng bao của khối không giao [def, last] của tensor đang đặt thì
    // không phần tử nào của khối giao (mọi def >= min def > last, hoặc mọi
    // last <= max last < def), nên bỏ cả khối không mất xung đột nào; khối
    // còn lại quét từng phần tử bằng đúng `intervals_conflict` cũ. Tập xung
    // đột vì vậy trùng bản cũ. Ca mọi tensor sống tới op cuối: không khối nào
    // bị bỏ, chi phí thêm là một phép so mỗi PLACE_BLOCK phần tử.
    const PLACE_BLOCK: usize = 64;
    let mut placed: Vec<Placed> = Vec::with_capacity(specs.len());
    let mut placed_live: Vec<(u32, u32)> = Vec::with_capacity(specs.len());
    let mut block_span: Vec<(u32, u32)> = Vec::with_capacity(specs.len().div_ceil(PLACE_BLOCK));
    // Bộ đệm xung đột dùng lại giữa các vòng: (offset, placement_index).
    let mut conflicts: Vec<(u64, usize)> = Vec::new();
    let mut offsets: Vec<Option<u64>> = vec![None; specs.len()];
    let mut placement_of: Vec<usize> = vec![0; specs.len()];

    for (placement_index, &idx) in order.iter().enumerate() {
        let spec = &specs[idx];
        let size = aligned_sizes[idx];
        conflicts.clear();
        let blocks = placed_live.chunks(PLACE_BLOCK).zip(&block_span);
        for (block, (chunk, &(min_def, max_last))) in blocks.enumerate() {
            if !intervals_conflict(min_def, max_last, spec.def, spec.last) {
                continue;
            }
            let base = block * PLACE_BLOCK;
            for (j, &(def, last)) in chunk.iter().enumerate() {
                if intervals_conflict(def, last, spec.def, spec.last) {
                    conflicts.push((placed[base + j].offset, base + j));
                }
            }
        }
        // Bản cũ sắp ổn định theo (offset, placement_index); placement_index
        // duy nhất nên đó là thứ tự toàn phần, và sắp tuple (offset, k) cho
        // đúng dãy ấy bất kể thứ tự gom. Thân vòng dưới giữ nguyên, nên thứ
        // tự và tên tensor của mọi `SizeOverflow` giữ nguyên.
        conflicts.sort_unstable();
        let mut offset = 0u64;
        for &(other_offset, k) in &conflicts {
            let end = offset
                .checked_add(size)
                .ok_or_else(|| PlannerError::SizeOverflow {
                    tensor: spec.name.clone(),
                })?;
            if end <= other_offset {
                break;
            }
            let other = &placed[k];
            let after =
                other
                    .offset
                    .checked_add(other.size)
                    .ok_or_else(|| PlannerError::SizeOverflow {
                        tensor: specs[other.spec_index].name.clone(),
                    })?;
            offset = offset.max(after);
        }
        offsets[idx] = Some(offset);
        placement_of[idx] = placement_index;
        match block_span.get_mut(placement_index / PLACE_BLOCK) {
            Some(span) => {
                span.0 = span.0.min(spec.def);
                span.1 = span.1.max(spec.last);
            }
            None => block_span.push((spec.def, spec.last)),
        }
        placed.push(Placed {
            spec_index: idx,
            offset,
            size,
        });
        placed_live.push((spec.def, spec.last));
    }
    Ok(Placement {
        offsets,
        placement_of,
    })
}

/// Dựng `PlannedTensor` của mọi spec theo thứ tự `specs`, và tính `S_step`:
/// đỉnh offset + size đã làm tròn.
fn planned_tensors(
    specs: &[TensorSpec],
    aligned_sizes: &[u64],
    placement: &Placement,
) -> PlannerResult<(Vec<PlannedTensor>, u64)> {
    let Placement {
        offsets,
        placement_of,
    } = placement;
    let mut s_step_bytes = 0u64;
    let mut planned = Vec::with_capacity(specs.len());
    for (idx, spec) in specs.iter().enumerate() {
        let offset = offsets[idx].expect("planner placed every tensor");
        let end =
            offset
                .checked_add(aligned_sizes[idx])
                .ok_or_else(|| PlannerError::SizeOverflow {
                    tensor: spec.name.clone(),
                })?;
        s_step_bytes = s_step_bytes.max(end);
        planned.push(PlannedTensor {
            name: spec.name.clone(),
            offset_bytes: offset,
            size_bytes: aligned_sizes[idx],
            raw_size_bytes: spec.size_bytes,
            def: spec.def,
            last: spec.last,
            placement_index: placement_of[idx],
        });
    }
    Ok((planned, s_step_bytes))
}

/// Lối tắt của [`plan_step_calls`] cho bước chỉ có matmul: mọi trường khác
/// của [`PlanCalls`] rỗng. `matmuls` có thể rỗng.
pub fn plan_step(
    input: &SessionPlanInput,
    tensors: &[TensorSpec],
    matmuls: &[MatmulCallSpec],
) -> PlannerResult<StepPlan> {
    plan_step_calls(
        input,
        tensors,
        &PlanCalls {
            matmuls,
            ..Default::default()
        },
    )
}

/// Lập kế hoạch một bước bằng thuật toán greedy cho mọi lời gọi op
/// trong `calls`.
///
/// Mọi lời gọi được kiểm trên danh sách `tensors` gốc, trước khi copy tổng
/// hợp của matmul được thêm vào; tensor gốc và copy tổng hợp rồi đi qua cùng
/// một đường xếp offset, nên `s_step_bytes` gồm cả copy. Kiểm tra overlap độc
/// lập thuộc verifier, không dùng chung code ở đây. `kernel_path` của
/// plan lấy từ `input.kernel_path`; `KernelPath::Ref` ép mọi matmul về route
/// `Blas`.
pub fn plan_step_calls(
    input: &SessionPlanInput,
    tensors: &[TensorSpec],
    calls: &PlanCalls<'_>,
) -> PlannerResult<StepPlan> {
    // Map tên dựng một lần cho 19 validator, closeout liveness bên dưới và
    // `expand_matmul_copies`: trước đây mỗi nơi dựng lại đúng map này
    // từ cùng lát `tensors` bất biến. `collect` giữ phần tử sau cùng khi
    // trùng tên, như từng bản dựng riêng; mọi nơi dùng chỉ tra `get`.
    let by_name: HashMap<&str, &TensorSpec> =
        tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    // Thứ tự các bước từ đây quyết định lỗi nào được trả khi nhiều chỗ cùng
    // sai; không đổi chỗ.
    let ops = validate_step_calls(&by_name, calls)?;
    check_call_liveness(&by_name, calls)?;
    let alignment = input
        .config
        .effective_alignment()
        .map_err(PlannerError::Alignment)?;
    let retain_until = if input.config.retain_matmul_copies {
        last_op_index(calls)
    } else {
        None
    };
    // Lịch ghi của mọi tensor (mọi loại op), để bản copy đầu vào matmul chỉ
    // được dùng chung khi nguồn không bị ghi giữa lúc chụp và lúc đọc.
    let writes = collect_write_times(calls);
    let mut expansion = expand_matmul_copies(
        tensors,
        &by_name,
        calls.matmuls,
        input.config.autocast,
        input.config.autocast_ops.as_ref(),
        retain_until,
        &writes,
    )?;
    // Cổng KernelPath toàn cục: route trong expansion suy từ shape;
    // chỉ khi KernelPath::Fast được cấu hình mới giữ đường fast, Ref ép mọi
    // matmul về Blas. Đây là chỗ planner đã nhận SessionPlanInput nên nối
    // đúng dữ liệu sẵn có mà không thêm tham số vào chữ ký công khai.
    if matches!(input.kernel_path, KernelPath::Ref) {
        for eff in &mut expansion.matmuls {
            eff.route = MatmulRoute::Blas;
        }
    }
    let specs = &expansion.specs;
    let (aligned_sizes, separate_bytes) = align_spec_sizes(specs, alignment)?;
    let lower_bound_bytes = lower_bound_at_defs(specs, &aligned_sizes)?;
    let placement = place_tensors(specs, &aligned_sizes)?;
    let (planned, s_step_bytes) = planned_tensors(specs, &aligned_sizes, &placement)?;

    Ok(StepPlan {
        alignment_bytes: alignment,
        tensors: planned,
        s_step_bytes,
        lower_bound_bytes,
        separate_bytes,
        copies: expansion.copies,
        matmuls: expansion.matmuls,
        binary_ops: ops.binary_ops,
        unary_ops: ops.unary_ops,
        compare_ops: ops.compare_ops,
        cast_ops: ops.cast_ops,
        scale_ops: ops.scale_ops,
        softmax_ops: ops.softmax_ops,
        norm_ops: ops.norm_ops,
        reduce_ops: ops.reduce_ops,
        embedding_ops: ops.embedding_ops,
        cross_entropy_ops: ops.cross_entropy_ops,
        masked_fill_ops: ops.masked_fill_ops,
        rope_ops: ops.rope_ops,
        argmax_ops: ops.argmax_ops,
        dense_attn_ops: ops.dense_attn_ops,
        sample_ops: ops.sample_ops,
        copy_ops: ops.copy_ops,
        topk_ops: ops.topk_ops,
        paged_attn_ops: ops.paged_attn_ops,
        paged_kv_write_ops: ops.paged_kv_write_ops,
        kernel_path: input.kernel_path,
        autocast_dtype: input.config.autocast,
    })
}

/// Tham chiếu tới một effective op trong `StepPlan` khi dựng graph
/// backward. Thứ tự khai báo variant ở đây là thứ tự segment của
/// `run_step_inner` trong tầng dispatch (xem doc của
/// [`build_backward_for_step_typed`]); lịch hợp nhất được tạo bằng cách xếp
/// ổn định theo `op_index` trên danh sách đã đặt theo thứ tự này.
#[derive(Clone, Copy)]
enum BackwardOpRef<'a> {
    Unary(&'a EffectiveUnary),
    Binary(&'a EffectiveBinary),
    Compare(&'a EffectiveCompare),
    Cast(&'a EffectiveCast),
    Scale(&'a EffectiveScaleAxpy),
    Softmax(&'a EffectiveSoftmax),
    Norm(&'a EffectiveNorm),
    Reduce(&'a EffectiveReduce),
    Embedding(&'a EffectiveEmbedding),
    CrossEntropy(&'a EffectiveCrossEntropy),
    MaskedFill(&'a EffectiveMaskedFill),
    Rope(&'a EffectiveRope),
    Argmax(&'a EffectiveArgmax),
    DenseAttn(&'a EffectiveDenseAttn),
    Sample(&'a EffectiveSample),
    Copy(&'a EffectiveCopyCall),
    Topk(&'a EffectiveTopk),
    PagedAttn(&'a EffectivePagedAttn),
    PagedKvWrite(&'a EffectivePagedKvWrite),
    Matmul(&'a EffectiveMatmul),
}

impl<'a> BackwardOpRef<'a> {
    fn op_index(&self) -> u32 {
        match self {
            BackwardOpRef::Unary(op) => op.op_index,
            BackwardOpRef::Binary(op) => op.op_index,
            BackwardOpRef::Compare(op) => op.op_index,
            BackwardOpRef::Cast(op) => op.op_index,
            BackwardOpRef::Scale(op) => op.op_index,
            BackwardOpRef::Softmax(op) => op.op_index,
            BackwardOpRef::Norm(op) => op.op_index,
            BackwardOpRef::Reduce(op) => op.op_index,
            BackwardOpRef::Embedding(op) => op.op_index,
            BackwardOpRef::CrossEntropy(op) => op.op_index,
            BackwardOpRef::MaskedFill(op) => op.op_index,
            BackwardOpRef::Rope(op) => op.op_index,
            BackwardOpRef::Argmax(op) => op.op_index,
            BackwardOpRef::DenseAttn(op) => op.op_index,
            BackwardOpRef::Sample(op) => op.op_index,
            BackwardOpRef::Copy(op) => op.op_index,
            BackwardOpRef::Topk(op) => op.op_index,
            BackwardOpRef::PagedAttn(op) => op.op_index,
            BackwardOpRef::PagedKvWrite(op) => op.op_index,
            BackwardOpRef::Matmul(op) => op.op_index,
        }
    }

    /// Gọi `f` với mọi tên tensor mà op đọc khi chạy forward. Matmul đọc
    /// tensor gốc của toán hạng (trước copy planner chèn); axpy đọc cả `y`
    /// mà nó cộng dồn tại chỗ.
    fn visit_reads(self, copies: &MatmulCopies<'a>, mut f: impl FnMut(&'a str)) {
        match self {
            BackwardOpRef::Unary(op) => f(&op.x),
            BackwardOpRef::Binary(op) => {
                f(&op.a);
                f(&op.b);
            }
            BackwardOpRef::Compare(op) => {
                f(&op.a);
                f(&op.b);
            }
            BackwardOpRef::Cast(op) => f(&op.x),
            BackwardOpRef::Scale(op) => {
                f(&op.x);
                if op.kind == ScaleAxpyKind::Axpy {
                    f(&op.out);
                }
            }
            BackwardOpRef::Softmax(op) => f(&op.x),
            BackwardOpRef::Norm(op) => {
                f(&op.x);
                f(&op.weight);
                if let Some(bias) = &op.bias {
                    f(bias);
                }
            }
            BackwardOpRef::Reduce(op) => f(&op.x),
            BackwardOpRef::Embedding(op) => {
                f(&op.idx);
                f(&op.weight);
            }
            BackwardOpRef::CrossEntropy(op) => {
                f(&op.logits);
                f(&op.target);
            }
            BackwardOpRef::MaskedFill(op) => {
                f(&op.x);
                f(&op.mask);
            }
            BackwardOpRef::Rope(op) => {
                f(&op.x);
                f(&op.cos);
                f(&op.sin);
            }
            BackwardOpRef::Argmax(op) => f(&op.x),
            BackwardOpRef::DenseAttn(op) => {
                f(&op.q);
                f(&op.k);
                f(&op.v);
            }
            BackwardOpRef::Sample(op) => f(&op.logits),
            BackwardOpRef::Copy(op) => f(&op.src),
            BackwardOpRef::Topk(op) => f(&op.x),
            BackwardOpRef::PagedAttn(op) => {
                f(&op.q);
                f(&op.block_table);
                f(&op.tok_seq);
                f(&op.ctx_len);
            }
            BackwardOpRef::PagedKvWrite(op) => {
                f(&op.k_new);
                f(&op.v_new);
                f(&op.block_table);
                f(&op.tok_seq);
                f(&op.tok_pos);
            }
            BackwardOpRef::Matmul(op) => {
                f(copies.source_of(&op.a));
                f(copies.source_of(&op.b));
            }
        }
    }
}

/// Copy đầu vào planner chèn trước một matmul.
#[derive(Clone, Copy)]
struct InputCopy<'a> {
    /// Tensor gốc được vật liệu hoá.
    source: &'a str,
    /// Raw size của bản copy nhỏ hơn của nguồn: autocast đã cast về nửa.
    shrinks: bool,
    /// Đích copy có trong `plan.tensors` và sống tới op lớn nhất của step,
    /// nên không tensor nào ghi đè byte của nó trước khi backward đọc lại.
    retained: bool,
}

/// Các copy planner chèn quanh matmul (`plan.copies`), dựng một lần cho cả
/// lịch. `before` tra theo `dest` của copy `BeforeMatmul` (toán hạng hiệu
/// dụng `a`/`b`); `after` tra theo `source` của copy `AfterMatmul` (`out`
/// hiệu dụng) ra `dest` (`out` gốc). Tra bằng tên hiệu dụng, không lọc theo
/// `call_id`: bản copy đầu vào dùng chung giữa nhiều call chỉ được phát ở
/// call sở hữu (op_index nhỏ nhất).
struct MatmulCopies<'a> {
    before: HashMap<&'a str, InputCopy<'a>>,
    after: HashMap<&'a str, &'a str>,
}

impl<'a> MatmulCopies<'a> {
    /// `step_max_op` là op_index lớn nhất của step: đích copy có `last` nhỏ
    /// hơn giá trị này có thể bị tensor ghi sau nó dùng lại byte.
    fn new(plan: &'a StepPlan, step_max_op: u32) -> Self {
        let mut copies = MatmulCopies {
            before: HashMap::new(),
            after: HashMap::new(),
        };
        if plan.copies.is_empty() {
            return copies;
        }
        // Tên trùng trong `plan.tensors` thì lấy bản đầu.
        let mut planned: HashMap<&str, &PlannedTensor> = HashMap::new();
        for t in &plan.tensors {
            planned.entry(t.name.as_str()).or_insert(t);
        }
        for copy in &plan.copies {
            let (source, dest) = (copy.source.as_str(), copy.dest.as_str());
            match copy.timing {
                CopyTiming::BeforeMatmul => {
                    let first = InputCopy {
                        source,
                        shrinks: false,
                        retained: true,
                    };
                    let entry = copies.before.entry(dest).or_insert(first);
                    let (src, dst) = (planned.get(source), planned.get(dest));
                    let sizes = (src.map(|t| t.raw_size_bytes), dst.map(|t| t.raw_size_bytes));
                    entry.shrinks |= matches!(sizes, (Some(s), Some(d)) if d < s);
                    // Đích vắng mặt (plan hỏng) coi là không giữ sống: matmul
                    // khi đó thành `Opaque`, không bao giờ đọc vùng không rõ.
                    entry.retained &= dst.is_some_and(|t| t.last >= step_max_op);
                }
                CopyTiming::AfterMatmul => {
                    copies.after.entry(source).or_insert(dest);
                }
            }
        }
        copies
    }

    /// Tên tensor gốc của toán hạng hiệu dụng `name`: nguồn của copy
    /// `BeforeMatmul` vào `name` nếu có, không thì chính `name`.
    fn source_of(&self, name: &'a str) -> &'a str {
        self.before.get(name).map_or(name, |copy| copy.source)
    }
}

/// Trạng thái dựng `Graph` autodiff từ `StepPlan`: mỗi nút graph (lá hay
/// kết quả op) gắn đúng một tên vào `forward_names`, nên `forward_names[id]`
/// luôn là tên tensor plan của `TensorId` đó — dạng tầng runtime
/// `run_backward_chain` tiêu thụ.
struct StepBackwardBuilder<'a> {
    graph: Graph,
    forward_names: Vec<String>,
    by_name: HashMap<&'a str, TensorId>,
    /// Tên được một op đọc, cộng tên loss. Đầu ra của lá hằng hay `Opaque`
    /// ngoài tập này không được cấp id.
    read_or_loss: HashSet<&'a str>,
    /// Lá hằng: tên đầu ra tới `call_id` của op sinh ra nó.
    constants: HashMap<&'a str, &'a str>,
    /// Nút `Opaque`: id tới `call_id` và `kind`, để dịch lỗi autodiff.
    opaque_calls: HashMap<TensorId, (&'a str, &'static str)>,
}

impl<'a> StepBackwardBuilder<'a> {
    fn new(read_or_loss: HashSet<&'a str>) -> Self {
        StepBackwardBuilder {
            graph: Graph::new(),
            forward_names: Vec::new(),
            by_name: HashMap::new(),
            read_or_loss,
            constants: HashMap::new(),
            opaque_calls: HashMap::new(),
        }
    }

    /// Gắn tên cho nút vừa được `Graph` cấp id.
    fn name_node(&mut self, id: TensorId, name: &'a str) {
        debug_assert_eq!(id as usize, self.forward_names.len());
        self.forward_names.push(name.to_string());
        self.by_name.insert(name, id);
    }

    /// Id của một toán hạng đầu vào: đã có (lá cũ hoặc kết quả của op
    /// trước) thì dùng lại, chưa có thì khai báo lá mới tại đây.
    fn input_id(&mut self, name: &'a str) -> TensorId {
        if let Some(id) = self.by_name.get(name) {
            return *id;
        }
        let id = self.graph.leaf();
        self.name_node(id, name);
        id
    }

    /// Một tên đầu ra đã có id (đã xuất hiện làm đầu vào trước đó, hoặc đã
    /// là đầu ra của op trước) là định nghĩa lần hai phá vỡ SSA tuyến tính
    /// của autodiff: graph không biểu diễn được việc ghi đè cùng tên, nên
    /// lỗi typed `BackwardBuild` thay vì âm thầm tạo hai nút trùng tên.
    fn check_new_output(&self, out: &str, call_id: &str) -> PlannerResult<()> {
        if self.by_name.contains_key(out) {
            return Err(PlannerError::BackwardBuild {
                detail: format!(
                    "call {call_id} output tensor {out} is already defined in the backward graph (duplicate SSA definition)"
                ),
            });
        }
        Ok(())
    }

    /// Đẩy một op forward và gắn tên đầu ra cho id do `Graph::push` cấp.
    fn push_op(&mut self, op: ForwardOp, out: &'a str, call_id: &str) -> PlannerResult<TensorId> {
        self.check_new_output(out, call_id)?;
        let id = self.graph.push(op);
        self.name_node(id, out);
        Ok(id)
    }

    /// Đầu ra của op không khả vi: lá hằng, không có op sinh ra trong graph
    /// nên gradient không chảy về đầu vào của op đó.
    fn constant(&mut self, out: &'a str, call_id: &'a str) -> PlannerResult<()> {
        if !self.read_or_loss.contains(out) {
            return Ok(());
        }
        self.check_new_output(out, call_id)?;
        let id = self.graph.leaf();
        self.name_node(id, out);
        self.constants.insert(out, call_id);
        Ok(())
    }

    /// Op khả vi chưa có kernel backward: nút `Opaque` trên các đầu vào khả
    /// vi `inputs` (theo slot). `build_backward` chỉ lỗi khi nút nằm trên
    /// đường tới loss.
    fn opaque(
        &mut self,
        kind: &'static str,
        inputs: [Option<&'a str>; 3],
        out: &'a str,
        call_id: &'a str,
    ) -> PlannerResult<()> {
        if !self.read_or_loss.contains(out) {
            return Ok(());
        }
        let inputs = inputs.map(|slot| slot.map(|name| self.input_id(name)));
        let id = self.push_op(ForwardOp::Opaque { kind, inputs }, out, call_id)?;
        self.opaque_calls.insert(id, (call_id, kind));
        Ok(())
    }

    /// Lỗi của `build_backward`: `Opaque` trên đường tới loss thành
    /// `UnsupportedBackwardOp` của call sinh ra nó; lỗi khác thành
    /// `BackwardBuild` kèm văn bản gốc.
    fn backward_error(&self, e: AutodiffError) -> PlannerError {
        if let AutodiffError::UnsupportedForwardForBackward { forward_index } = e {
            let opaque = TensorId::try_from(forward_index)
                .ok()
                .and_then(|id| self.opaque_calls.get(&id));
            if let Some(&(call_id, kind)) = opaque {
                return unsupported_backward_op(call_id, kind);
            }
        }
        PlannerError::BackwardBuild {
            detail: format!("build_backward: {e}"),
        }
    }
}

fn unsupported_backward_op(call_id: &str, op_kind: &'static str) -> PlannerError {
    PlannerError::UnsupportedBackwardOp {
        call_id: call_id.to_string(),
        op_kind,
    }
}

/// Lịch hợp nhất: khởi tạo theo thứ tự segment của dispatch, rồi
/// sắp xếp ổn định theo op_index. sort_by_key trong std là sort ổn
/// định, nên trong cùng op_index thứ tự segment (và trong segment,
/// thứ tự plan) được giữ nguyên — đúng vòng lặp của
/// run_step_inner (chọn op_index nhỏ nhất còn lại, rồi chạy
/// hết từng segment tại op_index đó theo thứ tự segment).
fn merged_backward_ops(plan: &StepPlan) -> Vec<BackwardOpRef<'_>> {
    let mut merged: Vec<BackwardOpRef<'_>> = Vec::new();
    merged.extend(plan.unary_ops.iter().map(BackwardOpRef::Unary));
    merged.extend(plan.binary_ops.iter().map(BackwardOpRef::Binary));
    merged.extend(plan.compare_ops.iter().map(BackwardOpRef::Compare));
    merged.extend(plan.cast_ops.iter().map(BackwardOpRef::Cast));
    merged.extend(plan.scale_ops.iter().map(BackwardOpRef::Scale));
    merged.extend(plan.softmax_ops.iter().map(BackwardOpRef::Softmax));
    merged.extend(plan.norm_ops.iter().map(BackwardOpRef::Norm));
    merged.extend(plan.reduce_ops.iter().map(BackwardOpRef::Reduce));
    merged.extend(plan.embedding_ops.iter().map(BackwardOpRef::Embedding));
    merged.extend(
        plan.cross_entropy_ops
            .iter()
            .map(BackwardOpRef::CrossEntropy),
    );
    merged.extend(plan.masked_fill_ops.iter().map(BackwardOpRef::MaskedFill));
    merged.extend(plan.rope_ops.iter().map(BackwardOpRef::Rope));
    merged.extend(plan.argmax_ops.iter().map(BackwardOpRef::Argmax));
    merged.extend(plan.dense_attn_ops.iter().map(BackwardOpRef::DenseAttn));
    merged.extend(plan.sample_ops.iter().map(BackwardOpRef::Sample));
    merged.extend(plan.copy_ops.iter().map(BackwardOpRef::Copy));
    merged.extend(plan.topk_ops.iter().map(BackwardOpRef::Topk));
    merged.extend(plan.paged_attn_ops.iter().map(BackwardOpRef::PagedAttn));
    merged.extend(
        plan.paged_kv_write_ops
            .iter()
            .map(BackwardOpRef::PagedKvWrite),
    );
    merged.extend(plan.matmuls.iter().map(BackwardOpRef::Matmul));
    merged.sort_by_key(|op| op.op_index());
    merged
}

/// Đưa một op so sánh vào graph: `Eq`, `Lt` thành lá hằng; `Minimum`,
/// `Maximum` thành `Binary`.
fn push_effective_compare<'a>(
    builder: &mut StepBackwardBuilder<'a>,
    eff: &'a EffectiveCompare,
) -> PlannerResult<()> {
    let kind = match eff.op {
        CompareOpKind::Minimum => BinaryKind::Min,
        CompareOpKind::Maximum => BinaryKind::Max,
        CompareOpKind::Eq | CompareOpKind::Lt => {
            builder.constant(&eff.out, &eff.call_id)?;
            return Ok(());
        }
    };
    let a = builder.input_id(&eff.a);
    let b = builder.input_id(&eff.b);
    builder.push_op(ForwardOp::Binary { kind, a, b }, &eff.out, &eff.call_id)?;
    Ok(())
}

/// Nút `RmsNorm` hay `LayerNorm` của một op norm, toán hạng lấy id theo
/// slot. LayerNorm không có bias thì lỗi trước khi cấp id nào.
fn norm_forward_op<'a>(
    builder: &mut StepBackwardBuilder<'a>,
    eff: &'a EffectiveNorm,
) -> PlannerResult<ForwardOp> {
    let bias = match (eff.kind, eff.bias.as_deref()) {
        (NormKind::RmsNorm, _) => None,
        (NormKind::LayerNorm, Some(bias)) => Some(bias),
        (NormKind::LayerNorm, None) => {
            return Err(PlannerError::BackwardBuild {
                detail: format!("layernorm call {} has no bias tensor", eff.call_id),
            });
        }
    };
    let x = builder.input_id(&eff.x);
    let weight = builder.input_id(&eff.weight);
    let eps_bits = eff.eps.to_bits();
    let fwd = match bias {
        None => ForwardOp::RmsNorm {
            x,
            weight,
            eps_bits,
        },
        Some(bias) => {
            let bias = builder.input_id(bias);
            ForwardOp::LayerNorm {
                x,
                weight,
                bias,
                eps_bits,
            }
        }
    };
    Ok(fwd)
}

/// Đưa một matmul cùng các copy planner chèn quanh nó vào graph; thứ tự
/// cấp id và lý do xem doc của [`build_backward_for_step_typed`].
fn push_effective_matmul<'a>(
    builder: &mut StepBackwardBuilder<'a>,
    eff: &'a EffectiveMatmul,
    copies: &MatmulCopies<'a>,
    is_float: &dyn Fn(&str) -> bool,
) -> PlannerResult<()> {
    let copy_a = copies.before.get(eff.a.as_str()).copied();
    let copy_b = copies.before.get(eff.b.as_str()).copied();
    let copy_out = copies.after.get(eff.out.as_str()).copied();
    let source_a = copy_a.map_or(eff.a.as_str(), |copy| copy.source);
    let source_b = copy_b.map_or(eff.b.as_str(), |copy| copy.source);
    if [copy_a, copy_b].iter().flatten().any(|copy| !copy.retained) {
        // Byte của bản copy có thể đã bị ghi đè trước khi backward
        // đọc lại: matmul thành `Opaque` trên tensor gốc, chỉ lỗi
        // khi nằm trên đường tới loss; op sau đọc `out` gốc nối
        // vào nó.
        let out = copy_out.unwrap_or(eff.out.as_str());
        let inputs = [Some(source_a), Some(source_b), None];
        builder.opaque("matmul_copy_not_retained", inputs, out, &eff.call_id)?;
        return Ok(());
    }
    // Lá theo slot `a` rồi `b`, như matmul không có copy.
    builder.input_id(source_a);
    builder.input_id(source_b);
    // Copy của `b` trước copy của `a`, nên lượt backward (ngược
    // thứ tự thêm) qua copy của `a` trước. Bản dùng chung đã có
    // trong graph thì call này đọc lại cùng id.
    for (dest, copy) in [(eff.b.as_str(), copy_b), (eff.a.as_str(), copy_a)] {
        let Some(copy) = copy else { continue };
        if builder.by_name.contains_key(dest) {
            continue;
        }
        // Planner chọn copy autocast theo kích thước phần tử, không
        // theo dtype; đích autocast luôn là bf16/f16. Như cast của
        // người dùng, cast từ nguồn không phải số thực thì không
        // khả vi: không đẩy op nào, `Matmul2D` bên dưới đọc đích
        // copy như một lá và grad dừng ở đó, không bao giờ cast
        // grad về nguồn số nguyên. Chỉ hỏi `is_float` cho nguồn:
        // caller có thể không biết tên tổng hợp của đích.
        if copy.shrinks && !is_float(copy.source) {
            continue;
        }
        let x = builder.input_id(copy.source);
        let fwd = if copy.shrinks {
            ForwardOp::Cast { x }
        } else {
            ForwardOp::Identity { x }
        };
        builder.push_op(fwd, dest, &eff.call_id)?;
    }
    let a = builder.input_id(&eff.a);
    let b = builder.input_id(&eff.b);
    let fwd = ForwardOp::Matmul2D { a, b };
    match copy_out {
        None => {
            builder.push_op(fwd, &eff.out, &eff.call_id)?;
        }
        // Matmul ghi `out` hiệu dụng; copy `AfterMatmul` chép ra
        // `out` gốc mà op sau đọc.
        Some(out) => {
            let x = builder.push_op(fwd, &eff.out, &eff.call_id)?;
            builder.push_op(ForwardOp::Identity { x }, out, &eff.call_id)?;
        }
    }
    Ok(())
}

/// Đưa một op của lịch hợp nhất vào graph, toán hạng lấy id theo slot. Nhánh
/// cho ra `ForwardOp` dùng chung lần đẩy ở cuối hàm; nhánh khác (lá hằng,
/// `Opaque`, matmul, op không có đầu ra trong arena) trả về sớm.
fn push_effective_op<'a>(
    builder: &mut StepBackwardBuilder<'a>,
    op: BackwardOpRef<'a>,
    copies: &MatmulCopies<'a>,
    is_float: &dyn Fn(&str) -> bool,
) -> PlannerResult<()> {
    let (fwd, out, call_id) = match op {
        BackwardOpRef::Unary(eff) => {
            let x = builder.input_id(&eff.x);
            let fwd = match eff.op {
                UnaryOpKind::Silu => ForwardOp::Silu { x },
                UnaryOpKind::Gelu => ForwardOp::Gelu { x },
                UnaryOpKind::Relu => ForwardOp::Relu { x },
            };
            (fwd, &eff.out, &eff.call_id)
        }
        BackwardOpRef::Binary(eff) => {
            let kind = match eff.op {
                BinaryOpKind::Add => BinaryKind::Add,
                BinaryOpKind::Sub => BinaryKind::Sub,
                BinaryOpKind::Mul => BinaryKind::Mul,
                BinaryOpKind::Div => BinaryKind::Div,
            };
            let a = builder.input_id(&eff.a);
            let b = builder.input_id(&eff.b);
            (ForwardOp::Binary { kind, a, b }, &eff.out, &eff.call_id)
        }
        BackwardOpRef::Compare(eff) => return push_effective_compare(builder, eff),
        BackwardOpRef::Cast(eff) => {
            let both_float = is_float(eff.x.as_str()) && is_float(eff.out.as_str());
            if !both_float {
                builder.constant(&eff.out, &eff.call_id)?;
                return Ok(());
            }
            let x = builder.input_id(&eff.x);
            (ForwardOp::Cast { x }, &eff.out, &eff.call_id)
        }
        BackwardOpRef::Scale(eff) => match eff.kind {
            ScaleAxpyKind::Scale => {
                let x = builder.input_id(&eff.x);
                let alpha_bits = eff.alpha.to_bits();
                (ForwardOp::Scale { x, alpha_bits }, &eff.out, &eff.call_id)
            }
            // axpy cộng dồn vào `y` tại chỗ, graph SSA không biểu diễn
            // được: chối ở mọi vị trí, kể cả ngoài đường tới loss.
            ScaleAxpyKind::Axpy => {
                return Err(unsupported_backward_op(&eff.call_id, "axpy_inplace"));
            }
        },
        BackwardOpRef::Softmax(eff) => {
            let x = builder.input_id(&eff.x);
            (ForwardOp::SoftmaxLast { x }, &eff.out, &eff.call_id)
        }
        BackwardOpRef::Norm(eff) => (norm_forward_op(builder, eff)?, &eff.out, &eff.call_id),
        BackwardOpRef::Reduce(eff) => {
            let kind = match eff.kind {
                ReduceKind::Sum => ReduceGradKind::Sum,
                ReduceKind::Mean => ReduceGradKind::Mean,
                ReduceKind::Max => ReduceGradKind::Max,
            };
            let x = builder.input_id(&eff.x);
            (ForwardOp::Reduce { kind, x }, &eff.out, &eff.call_id)
        }
        BackwardOpRef::Embedding(eff) => {
            let idx = builder.input_id(&eff.idx);
            let weight = builder.input_id(&eff.weight);
            let fwd = ForwardOp::Embedding { idx, weight };
            (fwd, &eff.out, &eff.call_id)
        }
        // `target` là toán hạng phụ (chỉ số lớp, không nhận đóng góp), nên
        // không hỏi `is_float` như cast: nó không bao giờ là lá nhận grad.
        BackwardOpRef::CrossEntropy(eff) => {
            let logits = builder.input_id(&eff.logits);
            let target = builder.input_id(&eff.target);
            let fwd = ForwardOp::CrossEntropyMean { logits, target };
            (fwd, &eff.out, &eff.call_id)
        }
        BackwardOpRef::MaskedFill(eff) => {
            let x = builder.input_id(&eff.x);
            let mask = builder.input_id(&eff.mask);
            (ForwardOp::MaskedFill { x, mask }, &eff.out, &eff.call_id)
        }
        BackwardOpRef::Rope(eff) => {
            let x = builder.input_id(&eff.x);
            let cos = builder.input_id(&eff.cos);
            let sin = builder.input_id(&eff.sin);
            let heads = eff.heads;
            (
                ForwardOp::Rope { x, cos, sin, heads },
                &eff.out,
                &eff.call_id,
            )
        }
        BackwardOpRef::Argmax(eff) => {
            builder.constant(&eff.out, &eff.call_id)?;
            return Ok(());
        }
        BackwardOpRef::DenseAttn(eff) => {
            let q = builder.input_id(&eff.q);
            let k = builder.input_id(&eff.k);
            let v = builder.input_id(&eff.v);
            let fwd = ForwardOp::DenseAttn {
                q,
                k,
                v,
                scale_bits: eff.scale.to_bits(),
                is_causal: eff.is_causal,
            };
            (fwd, &eff.out, &eff.call_id)
        }
        BackwardOpRef::Sample(eff) => {
            builder.constant(&eff.out, &eff.call_id)?;
            return Ok(());
        }
        BackwardOpRef::Copy(eff) => {
            let x = builder.input_id(&eff.src);
            (ForwardOp::Identity { x }, &eff.out, &eff.call_id)
        }
        BackwardOpRef::Topk(eff) => {
            let inputs = [Some(eff.x.as_str()), None, None];
            builder.opaque("topk_values", inputs, &eff.values, &eff.call_id)?;
            builder.constant(&eff.indices, &eff.call_id)?;
            return Ok(());
        }
        BackwardOpRef::PagedAttn(eff) => {
            let inputs = [Some(eff.q.as_str()), None, None];
            builder.opaque("paged_attn", inputs, &eff.out, &eff.call_id)?;
            return Ok(());
        }
        BackwardOpRef::PagedKvWrite(_) => return Ok(()),
        BackwardOpRef::Matmul(eff) => {
            return push_effective_matmul(builder, eff, copies, is_float);
        }
    };
    builder.push_op(fwd, out, call_id)?;
    Ok(())
}

/// [`build_backward_for_step_typed`] với mọi tensor coi là số thực, nên mọi
/// cast đều thành `Cast { x }`.
pub fn build_backward_for_step(
    plan: &StepPlan,
    loss_tensor: &str,
) -> PlannerResult<(Graph, BackwardGraph, Vec<String>)> {
    build_backward_for_step_typed(plan, loss_tensor, &|_: &str| true)
}

/// Dựng đồ thị autodiff forward/backward cho một `StepPlan` đã lập kế
/// hoạch, để tầng runtime (`run_backward_chain`) tiêu thụ trực tiếp: trả về
/// `(graph, backward, forward_names)` với bất biến `forward_names[tensor_id]`
/// là tên tensor trong `plan.tensors` của `tensor_id` đó. `is_float(name)`
/// cho biết tensor `name` có dtype số thực hay không; builder chỉ hỏi nó ở
/// cast và ở nguồn của copy co raw size quanh matmul.
///
/// Lịch duyệt hợp nhất mirror đúng `run_step_inner` của tầng dispatch:
/// `op_index` tăng dần là khóa chính; trong cùng một `op_index`, thứ tự
/// segment là unary → binary → compare → cast → scale → softmax → norm →
/// reduce → embedding → cross_entropy → masked_fill → rope → argmax →
/// dense_attn → sample → copy → topk → paged_attn → paged_kv_write →
/// matmul; trong cùng một
/// segment, thứ tự giữ nguyên như trong plan (sắp xếp ổn định theo
/// `op_index`). Mỗi tên tensor được cấp id khi gặp lần đầu theo lịch này:
/// gặp lần đầu làm toán hạng thì là lá (`Graph::leaf`), gặp lần đầu làm đầu
/// ra thì id được tạo lúc xử lý op đó. Tên không được cấp id thì không có
/// trong `forward_names`.
///
/// | Effective op | Nút graph |
/// |---|---|
/// | unary `Silu`, `Gelu`, `Relu` | `Silu { x }`, `Gelu { x }`, `Relu { x }` |
/// | binary | `Binary { kind, a, b }`, `Add`/`Sub`/`Mul`/`Div` sang `BinaryKind` cùng tên |
/// | compare `Eq`, `Lt` | lá hằng `out` |
/// | compare `Minimum`, `Maximum` | `Binary { kind, a, b }` với `BinaryKind::Min`, `Max` |
/// | cast | `Cast { x }` khi `is_float` đúng với cả `x` lẫn `out`, không thì lá hằng `out` |
/// | scale | `Scale { x, alpha_bits }`, `alpha_bits = alpha.to_bits()` |
/// | axpy | lỗi `axpy_inplace` ở mọi vị trí |
/// | softmax | `SoftmaxLast { x }` |
/// | norm `RmsNorm` | `RmsNorm { x, weight, eps_bits }`, `eps_bits = eps.to_bits()` |
/// | norm `LayerNorm` | `LayerNorm { x, weight, bias, eps_bits }` |
/// | reduce `Sum`, `Mean`, `Max` | `Reduce { kind, x }`, `ReduceGradKind` cùng tên |
/// | embedding | `Embedding { idx, weight }`; `idx` là toán hạng phụ |
/// | cross_entropy | `CrossEntropyMean { logits, target }`; `target` là toán hạng phụ |
/// | masked_fill | `MaskedFill { x, mask }`; `mask` là toán hạng phụ |
/// | rope | `Rope { x, cos, sin }`; `cos`, `sin` là toán hạng phụ |
/// | argmax, sample | lá hằng `out` |
/// | dense_attn | `DenseAttn { q, k, v, scale_bits, is_causal }`, `scale_bits = scale.to_bits()` |
/// | copy | `Identity { x }` với `x` là `src` |
/// | topk | `Opaque` `topk_values` trên `x` cho `values`; lá hằng `indices` |
/// | paged_attn | `Opaque` `paged_attn` trên `q` |
/// | paged_kv_write | bỏ qua: không có đầu ra trong arena |
/// | matmul không có copy | `Matmul2D { a, b }` |
/// | matmul có copy, mọi copy đầu vào giữ sống | `Cast`/`Identity` cho copy, `Matmul2D` trên tên hiệu dụng (xem dưới) |
/// | matmul có copy đầu vào không giữ sống | `Opaque` `matmul_copy_not_retained` trên tensor gốc |
///
/// Lá hằng là lá không có op sinh ra trong graph: gradient dừng ở đó, không
/// chảy về đầu vào của op không khả vi. Như mọi lá, nó chỉ nhận đóng góp khi
/// một op khả vi đọc nó ở slot khả vi. Lá hằng và `Opaque` chỉ vào graph khi
/// có op đọc đầu ra của chúng hoặc đầu ra đó là loss; không thì chúng không
/// thêm gì, kể cả lá cho đầu vào. Op khả vi khác luôn vào graph. `Opaque`
/// chỉ gây lỗi khi nằm trên đường tới loss. Toán hạng phụ có tên trong
/// `forward_names` nhưng không bao giờ nhận đóng góp.
///
/// Matmul có copy: planner chèn copy (`plan.copies`, `CopyInsertion`) quanh
/// toán hạng hay đầu ra không đúng layout, và với autocast còn cast toán hạng
/// về nửa. Matmul đó vào graph theo thứ tự: lá cho tensor gốc của `a` rồi `b`
/// (nguồn của copy `BeforeMatmul`, hoặc chính toán hạng khi không có copy);
/// rồi mỗi copy `BeforeMatmul` vào `b` rồi vào `a` hiệu dụng chưa có trong
/// graph, thành `Cast { x: nguồn }` khi raw size của đích nhỏ hơn của nguồn
/// (autocast) và `Identity { x: nguồn }` khi không nhỏ hơn, đầu ra mang tên
/// đích `{call}:copy:a|b`; rồi `Matmul2D { a, b }` trên tên hiệu dụng, ra
/// `out` hiệu dụng; copy `AfterMatmul` thêm `Identity { x: out hiệu dụng }`
/// ra `out` gốc. Copy co raw size mà nguồn không phải số thực theo `is_float`
/// không có op nào, như cast của người dùng: đích copy là lá và grad dừng ở
/// đó. Copy của `b` đứng trước copy của `a`: khi cả hai toán hạng qua copy,
/// lượt backward (ngược thứ tự thêm) trả đóng góp về tensor gốc theo slot `a`
/// rồi `b` như matmul không có copy, nên `leaves_in_order` và thứ tự cộng dồn
/// (khi `a`, `b` chung nguồn) giữ như matmul đó. Khi chỉ `a` qua copy, đóng
/// góp của `Matmul2D` vào `b` đến trước đóng góp vào nguồn của `a`. Bản copy
/// dùng chung giữa nhiều call vào graph một lần, ở call đầu tiên theo lịch,
/// và mọi call đọc cùng id. Tên tổng hợp của copy và của `out` hiệu dụng vì
/// vậy có trong `forward_names`. Copy được tra theo tên hiệu dụng, không theo
/// `call_id`.
///
/// Kernel backward của matmul đọc lại bản copy đầu vào sau forward, nên bản
/// copy phải giữ sống: đích có trong `plan.tensors` với `last` không nhỏ hơn
/// op_index lớn nhất của step (planner làm vậy khi
/// `PlanConfig.retain_matmul_copies` bật). Một copy đầu vào của call không giữ
/// sống thì byte của nó có thể đã bị tensor ghi sau ghi đè, nên matmul vào
/// graph như `Opaque` `matmul_copy_not_retained` đọc tensor gốc và ghi `out`
/// gốc; như mọi `Opaque`, nó chỉ gây lỗi khi nằm trên đường tới loss.
///
/// `cross_entropy` vào graph như mọi op khả vi khác: lá cho `logits` rồi
/// `target` theo slot, rồi `CrossEntropyMean` ra `out`. `target` là chỉ số
/// lớp nên `is_float` không được hỏi cho nó; nó có tên trong
/// `forward_names` nhưng không bao giờ nhận đóng góp hay vào
/// `leaves_in_order`.
///
/// Lỗi:
/// - [`PlannerError::UnknownLossTensor`]: `loss_tensor` không có trong
///   `plan.tensors`.
/// - [`PlannerError::LossNotComputed`]: `loss_tensor` không do effective op nào
///   sinh ra: đầu vào, tham số hay hằng, kể cả khi không op nào đọc nó.
/// - [`PlannerError::UnsupportedBackwardOp`]: axpy ở bất kỳ đâu
///   (`axpy_inplace`, báo tại axpy đầu tiên theo lịch); loss là lá hằng
///   (`non_differentiable_loss`, `call_id` của op sinh ra nó); hoặc một
///   `Opaque` trên đường tới loss (`op_kind` là `kind` của nó; nhiều `Opaque`
///   thì báo cái có id nhỏ nhất).
/// - [`PlannerError::BackwardBuild`]: một đầu ra bị định nghĩa lần hai,
///   layernorm không có bias, hoặc lỗi khác của `build_backward` hay
///   `verify_backward_order` (luôn được gọi trước khi trả Ok), kèm văn bản
///   gốc.
pub fn build_backward_for_step_typed(
    plan: &StepPlan,
    loss_tensor: &str,
    is_float: &dyn Fn(&str) -> bool,
) -> PlannerResult<(Graph, BackwardGraph, Vec<String>)> {
    if !plan.tensors.iter().any(|t| t.name == loss_tensor) {
        return Err(PlannerError::UnknownLossTensor {
            name: loss_tensor.to_string(),
        });
    }
    let merged = merged_backward_ops(plan);

    // Op lớn nhất của step theo effective op: mỗi effective op giữ op_index
    // của lời gọi sinh ra nó, nên giá trị này không vượt op lớn nhất mà
    // planner dùng khi nới bản copy (`retain_matmul_copies`). Lịch đã sắp
    // tăng nên phần tử cuối là lớn nhất; lịch rỗng thì không có matmul nào
    // để tra copy.
    let step_max_op = merged.last().map_or(0, |op| op.op_index());
    // Copy quanh matmul dựng một lần cho cả lịch. Tập tên được đọc quyết
    // định đầu ra nào của lá hằng hay `Opaque` vào graph.
    let copies = MatmulCopies::new(plan, step_max_op);
    let mut read_or_loss: HashSet<&str> = HashSet::new();
    read_or_loss.insert(loss_tensor);
    for &op in &merged {
        op.visit_reads(&copies, |name| {
            read_or_loss.insert(name);
        });
    }

    let mut builder = StepBackwardBuilder::new(read_or_loss);
    for &op in &merged {
        push_effective_op(&mut builder, op, &copies, is_float)?;
    }

    if let Some(&call_id) = builder.constants.get(loss_tensor) {
        return Err(unsupported_backward_op(call_id, "non_differentiable_loss"));
    }
    // Lá (không op nào sinh ra) không lan truyền gradient về đâu cả.
    let Some(loss_id) = builder
        .by_name
        .get(loss_tensor)
        .copied()
        .filter(|&id| builder.graph.producer(id).is_some())
    else {
        return Err(PlannerError::LossNotComputed {
            name: loss_tensor.to_string(),
        });
    };
    let backward = match build_backward(&builder.graph, loss_id) {
        Ok(backward) => backward,
        Err(e) => return Err(builder.backward_error(e)),
    };
    verify_backward_order(&builder.graph, &backward).map_err(|e| PlannerError::BackwardBuild {
        detail: format!("verify_backward_order: {e}"),
    })?;
    Ok((builder.graph, backward, builder.forward_names))
}

//! Lời của lỗi chỉ số ngoài miền (D-0401). Kernel chỉ trả mã `MLL_E_INDEX`; module này
//! đọc lại arena để nêu op, tensor, vị trí, giá trị và miền, cùng dòng của op trong
//! nguồn. Kernel quét chỉ số trước khi ghi nên dữ liệu trong arena còn đúng thứ nó đã đọc.

use std::collections::HashMap;

use mll_backend_cpu::dispatch::TensorBinding;
use mll_core::codes;
use mll_core::diag::{Diagnostic, Phase};
use mll_core::dtype::DType;
use mll_core::lexer::Span;
use mll_core::plan::StepPlan;

use crate::prefill::block_name;
use crate::{DriverFailure, PreparedPlan, first_offsets, versions, widen_bf16, widen_f16};

/// Tensor của plan đọc từ arena; mọi binding của driver là liền khối.
struct Values<'a> {
    bytes: &'a [u8],
    dtype: DType,
    shape: &'a [i64],
}

impl Values<'_> {
    fn len(&self) -> usize {
        self.bytes.len() / self.dtype.size_bytes()
    }

    fn dim(&self, axis: usize) -> i64 {
        self.shape.get(axis).copied().unwrap_or(1)
    }

    fn last_dim(&self) -> i64 {
        self.shape.last().copied().unwrap_or(1)
    }

    /// Phần tử của tensor chỉ số (i32, i64); `None` với dtype khác hay ngoài vùng.
    fn int(&self, i: usize) -> Option<i64> {
        match self.dtype {
            DType::I32 => Some(i32::from_ne_bytes(self.element(i)?).into()),
            DType::I64 => Some(i64::from_ne_bytes(self.element(i)?)),
            _ => None,
        }
    }

    /// Phần tử của tensor thực, mở rộng chính xác lên f64.
    fn float(&self, i: usize) -> Option<f64> {
        match self.dtype {
            DType::F64 => Some(f64::from_ne_bytes(self.element(i)?)),
            DType::F32 => Some(f32::from_ne_bytes(self.element(i)?).into()),
            DType::BF16 => Some(widen_bf16(u16::from_ne_bytes(self.element(i)?)).into()),
            DType::F16 => Some(widen_f16(u16::from_ne_bytes(self.element(i)?)).into()),
            _ => None,
        }
    }

    fn element<const N: usize>(&self, i: usize) -> Option<[u8; N]> {
        self.bytes.get(i * N..)?.first_chunk().copied()
    }
}

struct Tensors<'a> {
    offsets: HashMap<&'a str, usize>,
    bindings: &'a [TensorBinding],
    arena: &'a [u8],
}

impl<'a> Tensors<'a> {
    fn get(&self, name: &str) -> Option<Values<'a>> {
        let binding = self.bindings.iter().find(|b| b.name == name)?;
        let dtype = DType::from_code(binding.dtype_code)?;
        let bytes = binding.shape.iter().try_fold(dtype.size_bytes(), |n, &d| {
            n.checked_mul(usize::try_from(d).ok()?)
        })?;
        let start = *self.offsets.get(name)?;
        Some(Values {
            bytes: self.arena.get(start..start.checked_add(bytes)?)?,
            dtype,
            shape: &binding.shape,
        })
    }

    /// Chỉ số đầu tiên của `name` nằm ngoài `[low, high)`.
    fn outside(&self, op: &'static str, name: &'a str, low: i64, high: i64) -> Option<Finding<'a>> {
        let values = self.get(name)?;
        let (position, value) = (0..values.len())
            .filter_map(|i| Some((i, values.int(i)?)))
            .find(|(_, v)| !(low..high).contains(v))?;
        Some(Finding {
            op,
            tensor: name,
            position,
            value: value.to_string(),
            index: Some(value),
            bound: format!("outside [{low}, {high})"),
        })
    }
}

/// Phần tử làm op hỏng.
struct Finding<'a> {
    op: &'static str,
    tensor: &'a str,
    position: usize,
    value: String,
    /// Giá trị khi nó là một chỉ số nguyên.
    index: Option<i64>,
    bound: String,
}

/// Chẩn đoán cho op trả `MLL_E_INDEX` trong lần chạy `plan`: op kiểm chỉ số đầu tiên sau
/// `last_done` (runner chạy theo `op_index`). `None` khi không tìm lại được phần tử sai.
pub(crate) fn describe(
    prepared: &PreparedPlan,
    plan: &StepPlan,
    bindings: &[TensorBinding],
    arena: &[u8],
    last_done: Option<u32>,
) -> Option<DriverFailure> {
    let tensors = Tensors {
        offsets: first_offsets(plan),
        bindings,
        arena,
    };
    let (op_index, found) = checked_ops(plan)
        .into_iter()
        .filter(|&(op_index, _)| last_done.is_none_or(|done| op_index > done))
        .min_by_key(|&(op_index, _)| op_index)
        .map(|(op_index, op)| (op_index, op.find(&tensors)))?;
    let found = found?;
    let mut diagnostic = Diagnostic::new(
        codes::consts::D_0401,
        codes::consts::D_0401.prefix().responsibility(),
        Phase::Runtime,
        format!(
            "runtime data outside declared bounds: {}: {}",
            found.op,
            place(prepared, &found)
        ),
    );
    if let Some(span) = op_span(prepared, op_index) {
        diagnostic = diagnostic.with_field("span", format!("{}:{}", span.line, span.col));
    }
    Some(DriverFailure {
        diagnostic,
        stops_session: false,
    })
}

/// Phần tử sai theo tên người dùng viết; token của prompt theo vị trí trong prompt.
fn place(prepared: &PreparedPlan, found: &Finding<'_>) -> String {
    let Finding {
        tensor,
        position,
        value,
        index,
        bound,
        ..
    } = found;
    let decode = prepared.infer_decode.as_ref();
    let last = decode.and_then(|d| d.last_name.as_deref());
    if let Some(last) = last
        && (*tensor == last || *tensor == block_name(last))
        && let Some(at) = decode
            .and_then(|d| d.prompt.as_ref())
            .and_then(|prompt| prompt.iter().position(|t| Some(*t) == *index))
    {
        return format!("prompt token {at} is {value}, {bound}");
    }
    let name = tensor.strip_suffix(&block_name("")).unwrap_or(tensor);
    format!(
        "`{}` has value {value} at position {position}, {bound}",
        versions::display(name)
    )
}

/// Câu sinh ra op; op của bản khối (`prefill`) thuộc câu của thân mà nó chép.
fn op_span(prepared: &PreparedPlan, op_index: u32) -> Option<Span> {
    let op = op_index as usize;
    if let Some(span) = prepared.call_spans.get(op) {
        return Some(*span);
    }
    let decode = prepared.infer_decode.as_ref()?;
    let first = decode.block.as_ref()?.ops.start as usize;
    let call = op.checked_sub(first)? + decode.body.start;
    prepared.call_spans.get(call).copied()
}

/// Op có thể trả `MLL_E_INDEX`.
enum CheckedOp<'a> {
    /// (idx, weight).
    Embedding(&'a str, &'a str),
    /// (logits, target).
    CrossEntropy(&'a str, &'a str),
    /// (x, out).
    Cast(&'a str, &'a str),
    Sample(&'a str),
    /// (tên op, tok_seq, vị trí token, miền thấp của vị trí, bảng trang, page_tokens).
    Paged(&'static str, &'a str, &'a str, i64, &'a str, u64),
}

fn checked_ops(plan: &StepPlan) -> Vec<(u32, CheckedOp<'_>)> {
    let mut ops: Vec<(u32, CheckedOp<'_>)> = Vec::new();
    for e in &plan.embedding_ops {
        ops.push((e.op_index, CheckedOp::Embedding(&e.idx, &e.weight)));
    }
    for e in &plan.cross_entropy_ops {
        ops.push((e.op_index, CheckedOp::CrossEntropy(&e.logits, &e.target)));
    }
    for e in &plan.cast_ops {
        ops.push((e.op_index, CheckedOp::Cast(&e.x, &e.out)));
    }
    for e in &plan.sample_ops {
        ops.push((e.op_index, CheckedOp::Sample(&e.logits)));
    }
    for e in &plan.paged_attn_ops {
        let op = CheckedOp::Paged(
            "paged_attention",
            &e.tok_seq,
            &e.ctx_len,
            1,
            &e.block_table,
            e.page_tokens,
        );
        ops.push((e.op_index, op));
    }
    for e in &plan.paged_kv_write_ops {
        let op = CheckedOp::Paged(
            "paged_kv_write",
            &e.tok_seq,
            &e.tok_pos,
            0,
            &e.block_table,
            e.page_tokens,
        );
        ops.push((e.op_index, op));
    }
    ops
}

impl<'a> CheckedOp<'a> {
    fn find(&self, tensors: &Tensors<'a>) -> Option<Finding<'a>> {
        match *self {
            CheckedOp::Embedding(idx, weight) => {
                tensors.outside("embedding", idx, 0, tensors.get(weight)?.dim(0))
            }
            CheckedOp::CrossEntropy(logits, target) => {
                tensors.outside("cross_entropy", target, 0, tensors.get(logits)?.last_dim())
            }
            CheckedOp::Cast(x, out) => bad_cast(tensors, x, out),
            CheckedOp::Sample(logits) => bad_sample_row(tensors, logits),
            CheckedOp::Paged(op, seq, position, low, table, page_tokens) => {
                let table = tensors.get(table)?;
                let tokens = table.dim(1).checked_mul(i64::try_from(page_tokens).ok()?)?;
                tensors
                    .outside(op, seq, 0, table.dim(0))
                    .or_else(|| tensors.outside(op, position, low, tokens.checked_add(low)?))
            }
        }
    }
}

/// Phần tử thực đầu tiên mà kiểu nguyên đích không chứa được (sau khi cắt phần lẻ).
fn bad_cast<'a>(tensors: &Tensors<'a>, x: &'a str, out: &str) -> Option<Finding<'a>> {
    let target = tensors.get(out)?.dtype;
    // [low, high) sau khi cắt; hai đầu biểu diễn đúng trong f64.
    let bits = match target {
        DType::I64 => 63,
        DType::I32 => 31,
        DType::I8 => 7,
        _ => return None,
    };
    let high = 2f64.powi(bits);
    let values = tensors.get(x)?;
    let (position, value) = (0..values.len())
        .filter_map(|i| Some((i, values.float(i)?)))
        .find(|(_, v)| !(-high..high).contains(&v.trunc()))?;
    Some(Finding {
        op: "cast",
        tensor: x,
        position,
        value: number(value),
        index: None,
        bound: format!("which {} cannot hold", target.name()),
    })
}

/// Hàng logits đầu tiên không cho phân phối nào: có NaN, hay giá trị lớn nhất vô hạn.
fn bad_sample_row<'a>(tensors: &Tensors<'a>, logits: &'a str) -> Option<Finding<'a>> {
    let values = tensors.get(logits)?;
    let classes = usize::try_from(values.last_dim()).ok()?.max(1);
    (0..values.len() / classes).find_map(|row| {
        let elements =
            (row * classes..(row + 1) * classes).filter_map(|i| Some((i, values.float(i)?)));
        // NaN đứng trên mọi số, như thứ hạng top-k của kernel.
        let (position, largest) = elements.reduce(|best, next| {
            let above = next.1 > best.1 || (next.1.is_nan() && !best.1.is_nan());
            if above { next } else { best }
        })?;
        (!largest.is_finite()).then(|| Finding {
            op: "sample",
            tensor: logits,
            position,
            value: number(largest),
            index: None,
            bound: format!(
                "so row {row} has no token to sample (its largest logit must be finite)"
            ),
        })
    })
}

/// Số thực đủ chữ số để nhận ra; số rất lớn hay rất nhỏ theo dạng mũ.
fn number(value: f64) -> String {
    if value == 0.0 || !value.is_finite() || (1e-6..1e16).contains(&value.abs()) {
        format!("{value}")
    } else {
        format!("{value:e}")
    }
}

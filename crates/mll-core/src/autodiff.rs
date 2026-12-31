//! Autodiff cho một đồ thị bước đã biên dịch.
//!
//! Phạm vi:
//! - Đồ thị là một dãy SSA tuyến tính: đầu vào lá do [`Graph::leaf`] khai
//!   báo, mỗi op sinh đúng một tensor mới qua [`Graph::push`]. Không có
//!   control flow, không có view, không có tensor dùng lại làm đầu ra của
//!   hai op khác nhau.
//! - Mỗi biến thể của [`ForwardOp`] trừ `Opaque` ánh xạ tới đúng một kernel
//!   đã có ([`ForwardOp::backward_kernel`]): kernel backward
//!   (`csrc/backward`) cho matmul, rmsnorm, layernorm, softmax, silu, gelu, cross
//!   entropy, binary, reduce, embedding, masked_fill, rope, dense attention;
//!   kernel sẵn có `mll_copy`, `mll_cast`, `mll_scale` cho `Identity`, `Cast`,
//!   `Scale`. Module không tự suy diễn công thức đạo hàm.
//! - [`ForwardOp::Opaque`] đứng cho op khả vi chưa có kernel backward. Nằm
//!   trên đường tới loss thì [`build_backward`] trả
//!   [`AutodiffError::UnsupportedForwardForBackward`]; ngoài đường đó thì bị
//!   bỏ qua như mọi op không liên quan tới loss. Op không khả vi (so sánh,
//!   argmax, sample, chỉ số của topk) không có biến thể: tầng dựng đồ thị
//!   đăng ký đầu ra của chúng như lá hằng.
//! - Mỗi op có tối đa ba đầu vào khả vi ([`ForwardOp::inputs`]; slot 0, 1, 2
//!   mang vai trò [`GradRole`] Primary, Secondary, Tertiary) và tối đa hai
//!   toán hạng phụ ([`ForwardOp::aux_inputs`]: idx, mask, cos, sin, target).
//!   Toán hạng phụ phải tồn tại và đứng trước op như đầu vào thường, nhưng
//!   không nhận đóng góp, không vào `leaves_in_order` và không là cạnh khi
//!   tìm tổ tiên của loss.
//! - [`build_backward`] sinh các [`BackwardStep`] theo thứ tự ngược chiều
//!   topô của đồ thị forward, rồi ánh xạ mỗi đóng góp về lá đích theo thứ
//!   tự lần đầu chạm (giữ ngữ nghĩa cộng dồn: một lá nhận nhiều
//!   đóng góp thì các đóng góp được cộng theo thứ tự đó khi thực thi).
//!   Module này chỉ sinh đồ thị và thứ tự cộng dồn; việc chạy kernel,
//!   cấp phát vùng `step`/`session` và `zero_grad` thuộc planner/runtime.
//! - Kiểm vùng cho code do compiler sinh được xét ở đây ở mức tối thiểu:
//!   mọi bước backward ghi vào `grads` (`CellKind::Grads`, vùng `session`)
//!   ở pha `backward`; lệnh ghi trái với bảng quyền là lỗi cấu
//!   trúc [`AutodiffError::InternalInvariant`] (ICE-0501), không phải lỗi
//!   người dùng.
//!
//! Ngữ nghĩa: gradient cộng dồn
//! vào lá qua nhiều lần backward; đặt lại gradient giữa hai lần thì không
//! cộng dồn. Module này không tự đặt lại `grads` về 0: việc đó thuộc pha
//! `update` của runtime, không phải của sinh đồ thị.

use crate::diag::{Diagnostic, Phase, Responsibility};
use crate::regions::{AccessPhase, CellKind};
use std::collections::{HashMap, HashSet};
use std::fmt;

/// Định danh tensor trong một đồ thị bước. Lá và kết quả op dùng chung
/// không gian id; thứ tự khai báo là thứ tự topô của đồ thị forward.
pub type TensorId = u32;

/// Loại phép toán nhị phân từng phần tử của [`ForwardOp::Binary`].
/// Một biến thể cho mỗi kernel riêng ở `csrc/backward/binary_bwd.h`
/// (`mll_add_backward`, `mll_sub_backward`, `mll_mul_backward`,
/// `mll_div_backward`); công thức grad từng phần tử chép đúng header đó:
///
/// | kind | grad_a | grad_b |
/// |---|---|---|
/// | `Add` | `gy` | `gy` |
/// | `Sub` | `gy` | `-gy` |
/// | `Mul` | `gy * b` | `gy * a` |
/// | `Div` | `gy / b` | `gy * (-a / (b * b))` |
/// | `Max` | `gy` nếu `a > b`, `gy / 2` nếu bằng, còn lại 0 | đối xứng |
/// | `Min` | `gy` nếu `a < b`, `gy / 2` nếu bằng, còn lại 0 | đối xứng |
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryKind {
    Add,
    Sub,
    Mul,
    Div,
    /// `maximum(a, b)`.
    Max,
    /// `minimum(a, b)`.
    Min,
}

/// Loại phép rút gọn toàn tensor về một vô hướng của [`ForwardOp::Reduce`].
/// Mỗi loại một kernel riêng ở `csrc/backward/reduce_bwd.h`: `mll_sum_backward`,
/// `mll_mean_backward`, `mll_max_backward`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ReduceGradKind {
    Sum,
    Mean,
    Max,
}

/// Một op forward đã biên dịch, kèm mọi toán hạng tensor mà kernel backward
/// của nó đọc. Trường `*_bits` là `f64::to_bits` của tham số vô hướng.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ForwardOp {
    /// `out = a @ b` 2D (batch/1D chưa có).
    Matmul2D { a: TensorId, b: TensorId },
    /// `out = rms_norm(x, weight, eps)` theo chiều cuối.
    RmsNorm {
        x: TensorId,
        weight: TensorId,
        eps_bits: u64,
    },
    /// `out = softmax(x, dim=-1)`.
    SoftmaxLast { x: TensorId },
    /// `out = silu(x)` từng phần tử.
    Silu { x: TensorId },
    /// `out = relu(x)` từng phần tử; đạo hàm tại 0 là 0.
    Relu { x: TensorId },
    /// `out = cross_entropy(logits, target)` scalar mean. `target`
    /// (chỉ số lớp) là toán hạng phụ, không có đóng góp gradient.
    CrossEntropyMean { logits: TensorId, target: TensorId },
    /// `out = a <kind> b` từng phần tử có broadcast căn phải.
    /// Trường `a`/`b` cùng tên với `Matmul2D`; `a == b` (cùng một tensor
    /// dùng hai lần, vd `x * x`) hợp lệ: [`ForwardOp::inputs`] trả cả hai
    /// slot và `build_backward` sinh hai đóng góp vào cùng đích đó.
    Binary {
        kind: BinaryKind,
        a: TensorId,
        b: TensorId,
    },
    /// `out = gelu(x)` từng phần tử, dạng erf (approximate='none').
    Gelu { x: TensorId },
    /// `out = layer_norm(x, weight, bias, eps)` theo chiều cuối; cả ba đầu
    /// vào đều khả vi.
    LayerNorm {
        x: TensorId,
        weight: TensorId,
        bias: TensorId,
        eps_bits: u64,
    },
    /// `out = sum(x)`, `mean(x)` hoặc `max(x)` trên toàn tensor, ra vô hướng.
    Reduce { kind: ReduceGradKind, x: TensorId },
    /// `out = embedding(idx, weight)`: chỉ `weight` khả vi; `idx` (chỉ số
    /// nguyên) là toán hạng phụ.
    Embedding { idx: TensorId, weight: TensorId },
    /// `out = masked_fill(x, mask, value)`: `mask` (bool) là toán hạng phụ;
    /// `value` là hằng của call, không phải tensor.
    MaskedFill { x: TensorId, mask: TensorId },
    /// `out = rope(x, cos, sin, heads)` dạng half-split trong từng head:
    /// bảng `cos`, `sin` là toán hạng phụ, không nhận gradient.
    Rope {
        x: TensorId,
        cos: TensorId,
        sin: TensorId,
        heads: u64,
    },
    /// `out = dense_attention(q, k, v, scale, is_causal)`; cả ba đầu vào
    /// đều khả vi.
    DenseAttn {
        q: TensorId,
        k: TensorId,
        v: TensorId,
        scale_bits: u64,
        is_causal: bool,
    },
    /// `out = copy(x)`: grad của `x` là grad của `out`.
    Identity { x: TensorId },
    /// `out = cast(x)` giữa hai dtype số thực: grad của `x` là grad của
    /// `out` cast về dtype của `x`.
    Cast { x: TensorId },
    /// `out = alpha * x`: grad của `x` là `alpha` nhân grad của `out`.
    Scale { x: TensorId, alpha_bits: u64 },
    /// Op khả vi chưa có kernel backward. `kind` là tên op trong thông báo
    /// lỗi; `inputs` giữ các đầu vào khả vi (các `Some`, theo thứ tự). Không
    /// bao giờ sinh bước backward: nằm trên đường tới loss thì
    /// [`build_backward`] lỗi.
    Opaque {
        kind: &'static str,
        inputs: [Option<TensorId>; 3],
    },
}

/// Vai trò của slot 0, 1, 2 trong [`ForwardOp::inputs`].
const SLOT_ROLES: [GradRole; 3] = [GradRole::Primary, GradRole::Secondary, GradRole::Tertiary];

impl ForwardOp {
    /// Đầu vào khả vi theo slot, dồn về đầu mảng: slot `s` là `inputs()[s]`.
    fn input_slots(&self) -> [Option<TensorId>; 3] {
        match *self {
            ForwardOp::Matmul2D { a, b } => [Some(a), Some(b), None],
            ForwardOp::Binary { a, b, .. } => [Some(a), Some(b), None],
            ForwardOp::RmsNorm { x, weight, .. } => [Some(x), Some(weight), None],
            ForwardOp::LayerNorm {
                x, weight, bias, ..
            } => [Some(x), Some(weight), Some(bias)],
            ForwardOp::DenseAttn { q, k, v, .. } => [Some(q), Some(k), Some(v)],
            ForwardOp::CrossEntropyMean { logits, .. } => [Some(logits), None, None],
            ForwardOp::Embedding { weight, .. } => [Some(weight), None, None],
            ForwardOp::SoftmaxLast { x }
            | ForwardOp::Silu { x }
            | ForwardOp::Gelu { x }
            | ForwardOp::Relu { x }
            | ForwardOp::Reduce { x, .. }
            | ForwardOp::MaskedFill { x, .. }
            | ForwardOp::Rope { x, .. }
            | ForwardOp::Identity { x }
            | ForwardOp::Cast { x }
            | ForwardOp::Scale { x, .. } => [Some(x), None, None],
            ForwardOp::Opaque { inputs, .. } => {
                let mut slots = [None; 3];
                for (slot, id) in slots.iter_mut().zip(inputs.into_iter().flatten()) {
                    *slot = Some(id);
                }
                slots
            }
        }
    }

    /// Toán hạng phụ, theo thứ tự tham số của kernel backward.
    fn aux_slots(&self) -> [Option<TensorId>; 2] {
        match *self {
            ForwardOp::CrossEntropyMean { target, .. } => [Some(target), None],
            ForwardOp::Embedding { idx, .. } => [Some(idx), None],
            ForwardOp::MaskedFill { mask, .. } => [Some(mask), None],
            ForwardOp::Rope { cos, sin, .. } => [Some(cos), Some(sin)],
            ForwardOp::Matmul2D { .. }
            | ForwardOp::RmsNorm { .. }
            | ForwardOp::SoftmaxLast { .. }
            | ForwardOp::Silu { .. }
            | ForwardOp::Binary { .. }
            | ForwardOp::Gelu { .. }
            | ForwardOp::Relu { .. }
            | ForwardOp::LayerNorm { .. }
            | ForwardOp::Reduce { .. }
            | ForwardOp::DenseAttn { .. }
            | ForwardOp::Identity { .. }
            | ForwardOp::Cast { .. }
            | ForwardOp::Scale { .. }
            | ForwardOp::Opaque { .. } => [None, None],
        }
    }

    /// Đầu vào khả vi theo slot của kernel backward: slot 0, 1, 2 mang vai
    /// trò [`GradRole::Primary`], [`GradRole::Secondary`],
    /// [`GradRole::Tertiary`]. Không gộp trùng: một tensor ở hai slot (vd
    /// `x * x`, hay `q == k == v`) cho một đóng góp mỗi slot vào cùng đích.
    /// Với `Opaque`, là các `Some` của `inputs` theo thứ tự.
    pub fn inputs(&self) -> Vec<TensorId> {
        self.input_slots().into_iter().flatten().collect()
    }

    /// Toán hạng phụ: kernel backward đọc chúng nhưng chúng không nhận
    /// gradient. Theo thứ tự tham số của kernel: `target` của cross entropy,
    /// `idx` của embedding, `mask` của masked_fill, `cos` rồi `sin` của rope.
    pub fn aux_inputs(&self) -> Vec<TensorId> {
        self.aux_slots().into_iter().flatten().collect()
    }

    /// Tên kernel mà bước backward của op gọi; `Opaque` không có kernel nên
    /// trả `"opaque"`.
    pub fn backward_kernel(&self) -> &'static str {
        match self {
            ForwardOp::Matmul2D { .. } => "mll_matmul_backward",
            ForwardOp::RmsNorm { .. } => "mll_rmsnorm_backward",
            ForwardOp::SoftmaxLast { .. } => "mll_softmax_backward",
            ForwardOp::Silu { .. } => "mll_silu_backward",
            ForwardOp::CrossEntropyMean { .. } => "mll_cross_entropy_backward",
            ForwardOp::Binary { kind, .. } => match kind {
                BinaryKind::Add => "mll_add_backward",
                BinaryKind::Sub => "mll_sub_backward",
                BinaryKind::Mul => "mll_mul_backward",
                BinaryKind::Div => "mll_div_backward",
                BinaryKind::Max => "mll_maximum_backward",
                BinaryKind::Min => "mll_minimum_backward",
            },
            ForwardOp::Gelu { .. } => "mll_gelu_backward",
            ForwardOp::Relu { .. } => "mll_relu_backward",
            ForwardOp::LayerNorm { .. } => "mll_layernorm_backward",
            ForwardOp::Reduce { kind, .. } => match kind {
                ReduceGradKind::Sum => "mll_sum_backward",
                ReduceGradKind::Mean => "mll_mean_backward",
                ReduceGradKind::Max => "mll_max_backward",
            },
            ForwardOp::Embedding { .. } => "mll_embedding_backward",
            ForwardOp::MaskedFill { .. } => "mll_masked_fill_backward",
            ForwardOp::Rope { .. } => "mll_rope_backward",
            ForwardOp::DenseAttn { .. } => "mll_dense_attention_backward",
            ForwardOp::Identity { .. } => "mll_copy",
            ForwardOp::Cast { .. } => "mll_cast",
            ForwardOp::Scale { .. } => "mll_scale",
            ForwardOp::Opaque { .. } => "opaque",
        }
    }
}

/// Một nút của đồ thị forward: op sinh ra `out`, hoặc lá đầu vào.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GraphNode {
    Leaf,
    Op(ForwardOp),
}

/// Đồ thị bước SSA tuyến tính tối thiểu cho autodiff.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Graph {
    nodes: Vec<GraphNode>,
    /// tensor -> op sinh ra nó (None cho lá); chỉ mục = TensorId.
    producer: Vec<Option<usize>>,
}

impl Graph {
    pub fn new() -> Self {
        Graph {
            nodes: Vec::new(),
            producer: Vec::new(),
        }
    }

    /// Khai báo một đầu vào lá (tham số, hằng số, hoặc activation từ bước
    /// trước). Trả id của lá.
    pub fn leaf(&mut self) -> TensorId {
        let id = self.nodes.len() as TensorId;
        self.nodes.push(GraphNode::Leaf);
        self.producer.push(None);
        id
    }

    /// Thêm một op forward; thứ tự topô được kiểm thật ở
    /// [`build_backward`] (kể cả release) chứ không ở đây, để đồ thị tự
    /// dựng trong test hoặc từ tầng gọi vẫn tới được cửa kiểm có mã lỗi.
    /// Trả id của tensor kết quả.
    pub fn push(&mut self, op: ForwardOp) -> TensorId {
        let id = self.nodes.len() as TensorId;
        let op_index = self.nodes.len();
        self.nodes.push(GraphNode::Op(op));
        self.producer.push(Some(op_index));
        id
    }

    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    pub fn node(&self, id: TensorId) -> Option<&GraphNode> {
        self.nodes.get(id as usize)
    }

    /// Chỉ số op (trong thứ tự thêm) sinh ra tensor; None cho lá.
    pub fn producer(&self, id: TensorId) -> Option<usize> {
        self.producer.get(id as usize).copied().flatten()
    }

    /// Các op của đồ thị theo thứ tự thêm, kèm tensor kết quả của chúng.
    pub fn ops(&self) -> Vec<(TensorId, ForwardOp)> {
        let mut out = Vec::new();
        for (i, node) in self.nodes.iter().enumerate() {
            if let GraphNode::Op(op) = node {
                out.push((i as TensorId, *op));
            }
        }
        out
    }
}

impl Default for Graph {
    fn default() -> Self {
        Self::new()
    }
}

/// Vai trò của một đầu vào khả vi trong một bước backward, theo slot của
/// kernel ([`ForwardOp::inputs`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GradRole {
    /// Slot 0: a của matmul và binary, x của op một đầu vào và của norm, q
    /// của dense attention, weight của embedding, logits của cross entropy.
    Primary,
    /// Slot 1: b của matmul và binary, weight của rmsnorm và layernorm, k
    /// của dense attention.
    Secondary,
    /// Slot 2: bias của layernorm, v của dense attention.
    Tertiary,
}

/// Một đóng góp gradient của một bước backward vào một tensor đích.
/// `step_index` là vị trí của bước backward trong đồ thị backward đã sinh
/// (0 = chạy đầu tiên trong pha backward).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GradContribution {
    pub step_index: usize,
    pub target: TensorId,
    pub role: GradRole,
}

/// Một bước backward đã sinh: gọi kernel backward của forward op
/// `forward_index` với upstream gradient của tensor `out`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackwardStep {
    /// Vị trí trong đồ thị backward (thứ tự thực thi).
    pub index: usize,
    /// Tensor kết quả của op forward tương ứng.
    pub out: TensorId,
    /// Vị trí nút của op forward trong đồ thị gốc (thứ tự thêm), bằng `out`.
    pub forward_index: usize,
    pub op: ForwardOp,
    /// Đóng góp kernel này sinh ra, theo slot: slot `s` là đóng góp vào
    /// `op.inputs()[s]` với vai trò của slot đó; slot không có đầu vào khả
    /// vi là `None`. Toán hạng phụ không có slot.
    pub contributions: [Option<GradContribution>; 3],
}

impl BackwardStep {
    pub fn kernel(&self) -> &'static str {
        self.op.backward_kernel()
    }
}

/// Đồ thị backward đã sinh hoàn chỉnh.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackwardGraph {
    pub steps: Vec<BackwardStep>,
    /// Mọi đóng góp theo thứ tự bước backward, rồi slot trong bước.
    /// Cộng dồn vào lá theo đúng thứ tự này.
    pub contributions: Vec<GradContribution>,
    /// Các lá (theo thứ tự lần đầu chạm trong `contributions`).
    pub leaves_in_order: Vec<TensorId>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AutodiffError {
    /// Đồ thị rỗng hoặc loss không phải tensor tồn tại trong đồ thị.
    UnknownLoss,
    /// Một tensor được dùng trước khi khai báo / id ngoài đồ thị.
    UnknownTensor(TensorId),
    /// Một op [`ForwardOp::Opaque`] (khả vi nhưng chưa có kernel backward)
    /// là tổ tiên của loss. `forward_index` là vị trí nút của op đó, cũng là
    /// id tensor đầu ra của nó; nhiều op như vậy thì báo vị trí nhỏ nhất.
    /// Đây là thiếu tính năng có chủ đích, không phải bất biến hỏng.
    UnsupportedForwardForBackward { forward_index: usize },
    /// Bất biến nội bộ bị phá (đồ thị không phải DAG tuyến tính, đồ thị
    /// backward không khớp đồ thị forward, hoặc bước sinh ghi vào ô cấm
    /// theo pha) — phát ICE-0501.
    InternalInvariant { detail: String },
}

impl AutodiffError {
    pub fn diagnostic(&self) -> Diagnostic {
        match self {
            AutodiffError::UnknownLoss => Diagnostic::new(
                crate::codes::consts::ICE_0501,
                Responsibility::Compiler,
                Phase::Compile,
                "autodiff: loss tensor is not in the graph",
            ),
            AutodiffError::UnknownTensor(id) => Diagnostic::new(
                crate::codes::consts::ICE_0501,
                Responsibility::Compiler,
                Phase::Compile,
                format!("autodiff: unknown tensor id {id}"),
            ),
            AutodiffError::UnsupportedForwardForBackward { forward_index } => Diagnostic::new(
                // N-0042 (chưa hỗ trợ) thay ICE-0501 — đây là thiếu
                // tính năng có chủ đích, không phải bất biến nội bộ hỏng.
                crate::codes::consts::N_0042,
                Responsibility::Unsupported,
                Phase::Compile,
                format!("autodiff: forward op at index {forward_index} has no backward kernel"),
            ),
            AutodiffError::InternalInvariant { detail } => Diagnostic::new(
                crate::codes::consts::ICE_0501,
                Responsibility::Compiler,
                Phase::Compile,
                format!("autodiff: internal invariant violated: {detail}"),
            ),
        }
    }
}

impl fmt::Display for AutodiffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AutodiffError::UnknownLoss => write!(f, "autodiff: unknown loss tensor"),
            AutodiffError::UnknownTensor(id) => write!(f, "autodiff: unknown tensor id {id}"),
            AutodiffError::UnsupportedForwardForBackward { forward_index } => write!(
                f,
                "autodiff: forward op {forward_index} has no backward kernel yet"
            ),
            AutodiffError::InternalInvariant { detail } => {
                write!(f, "autodiff: internal invariant violated: {detail}")
            }
        }
    }
}

impl std::error::Error for AutodiffError {}

/// Pha của bước do compiler sinh trong đồ thị backward.
pub const BACKWARD_PHASE: AccessPhase = AccessPhase::TrainBody;

/// Kiểm tối thiểu quyền của code do compiler sinh ở pha backward:
/// bước backward ghi `grads` (session) và vùng `step`, dùng `scratch`
/// làm workspace của backend (scratch ở backward là "chỉ backend";
/// khác với cấm scratch cho code người dùng ở `regions.rs` — hai tầng
/// khác nhau, không rò rỉ quyền cho user code); ghi vào
/// weights/optimizer state/staging ở pha này là vi phạm bất biến nội bộ
/// (ICE-0501). Hàm này cố ý hẹp: nó chỉ khóa bất biến đã có điểm neo rõ
/// trong bảng quyền theo pha, không suy đoán các ô còn lại. Gọi kiểm hai lần
/// (Grads/Step) trong `build_backward` hiện mang tính tài liệu hóa bất
/// biến cho tới khi planner thật sự cấp vùng ở tầng tích hợp sau.
pub fn check_backward_write(kind: CellKind) -> Result<(), AutodiffError> {
    match kind {
        CellKind::Grads | CellKind::Step | CellKind::Scratch => Ok(()),
        CellKind::Weights
        | CellKind::OptimizerState
        | CellKind::Staging
        | CellKind::UserSession
        | CellKind::Prompt
        | CellKind::Output
        | CellKind::SequencePages
        | CellKind::KvCache => Err(AutodiffError::InternalInvariant {
            detail: format!(
                "backward step must not write {} in phase {:?} (AccessKind::Write)",
                kind.as_str(),
                BACKWARD_PHASE
            ),
        }),
    }
}

/// Mọi đầu vào khả vi rồi mọi toán hạng phụ của `op` (nút ở vị trí `idx`)
/// phải tồn tại và đứng trước nút đó. Hai loại toán hạng cho cùng một lỗi.
fn check_operands(graph: &Graph, op: &ForwardOp, idx: usize) -> Result<(), AutodiffError> {
    let operands = op.input_slots().into_iter().chain(op.aux_slots());
    for id in operands.flatten() {
        if graph.node(id).is_none() {
            return Err(AutodiffError::UnknownTensor(id));
        }
        if (id as usize) >= idx {
            return Err(AutodiffError::InternalInvariant {
                detail: format!("tensor {id} used by op {idx} before definition"),
            });
        }
    }
    Ok(())
}

/// Sinh đồ thị backward cho `loss` trên `graph`.
///
/// Thuật toán: tìm tổ tiên của `loss` theo cạnh [`ForwardOp::inputs`]
/// (toán hạng phụ không phải cạnh), kiểm chúng, rồi duyệt các op theo thứ
/// tự ngược chiều thêm; chỉ op là tổ tiên của `loss` mới sinh bước backward
/// (op không liên quan tới loss bị bỏ qua, như autograd). Mỗi bước sinh một
/// đóng góp cho từng slot đầu vào khả vi của op; đóng góp vào một tensor
/// trung gian sẽ được bước backward của op sinh ra nó nhận ở lượt duyệt
/// tiếp theo (thứ tự ngược chiều bảo đảm upstream đã sẵn sàng khi cần).
/// Toán hạng phụ không có đóng góp và không vào `leaves_in_order`.
///
/// Lỗi, chỉ xét trên tổ tiên của `loss`: `loss` ngoài đồ thị là
/// [`AutodiffError::UnknownLoss`]; đầu vào hay toán hạng phụ không tồn tại
/// là [`AutodiffError::UnknownTensor`], đứng sau op dùng nó là
/// [`AutodiffError::InternalInvariant`] (op có vị trí nhỏ nhất báo trước).
/// Chỉ khi cấu trúc sạch, một `Opaque` là tổ tiên mới cho
/// [`AutodiffError::UnsupportedForwardForBackward`].
pub fn build_backward(graph: &Graph, loss: TensorId) -> Result<BackwardGraph, AutodiffError> {
    if graph.node(loss).is_none() {
        return Err(AutodiffError::UnknownLoss);
    }
    // Tổ tiên của loss (kể cả loss) trong đồ thị forward. Chỉ các op là
    // tổ tiên của loss mới được kiểm và sinh bước: op không liên quan tới
    // loss bị bỏ qua hoàn toàn, kể cả khi nó dùng tensor chưa định nghĩa
    // (đồ thị do compiler sinh vẫn phải hợp lệ toàn cục ở tầng gọi).
    //
    // Duyệt bằng stack tường minh trên heap, không đệ quy, nên chuỗi op dài
    // (vd 50.000 op đơn ngôi) không làm tràn stack của thread. Cạnh là
    // `inputs()`; toán hạng phụ không phải cạnh. Kết quả là mọi id tới được
    // từ `root`; mỗi id mở rộng đúng một lần (chu trình hay cạnh trùng dừng
    // ở `insert`); id ngoài đồ thị vẫn vào tập nhưng không mở rộng. Mỗi lần
    // mở rộng đẩy tối đa 3 id (số đầu vào khả vi tối đa của một op) và chỉ
    // nút op mới mở rộng, nên stack giữ tối đa 1 + 3 × (số op đã mở rộng)
    // phần tử, không quá 1 + 3 × `graph.len()`.
    fn ancestors(graph: &Graph, root: TensorId, out: &mut HashSet<TensorId>) {
        let mut stack: Vec<TensorId> = vec![root];
        while let Some(id) = stack.pop() {
            if !out.insert(id) {
                continue;
            }
            if let Some(GraphNode::Op(op)) = graph.nodes.get(id as usize) {
                stack.extend(op.input_slots().into_iter().flatten());
            }
        }
    }
    let mut needed: HashSet<TensorId> = HashSet::new();
    ancestors(graph, loss, &mut needed);

    // Kiểm SSA tuyến tính trên tổ tiên của loss: mọi đầu vào khả vi và
    // toán hạng phụ phải tồn tại và đứng trước op của nó. Lỗi cấu trúc ở
    // bất kỳ tổ tiên nào được báo trước `Opaque`; trong các `Opaque` là tổ
    // tiên, op có vị trí nhỏ nhất được báo.
    let mut first_opaque: Option<usize> = None;
    for (idx, node) in graph.nodes.iter().enumerate() {
        if !needed.contains(&(idx as TensorId)) {
            continue;
        }
        if let GraphNode::Op(op) = node {
            check_operands(graph, op, idx)?;
            if first_opaque.is_none() && matches!(op, ForwardOp::Opaque { .. }) {
                first_opaque = Some(idx);
            }
        }
    }
    if let Some(forward_index) = first_opaque {
        return Err(AutodiffError::UnsupportedForwardForBackward { forward_index });
    }

    let mut steps: Vec<BackwardStep> = Vec::new();
    let mut contributions: Vec<GradContribution> = Vec::new();
    let mut leaves_in_order: Vec<TensorId> = Vec::new();
    let mut leaf_seen: HashSet<TensorId> = HashSet::new();

    for (forward_index, node) in graph.nodes.iter().enumerate().rev() {
        let out = forward_index as TensorId;
        let op = match node {
            GraphNode::Op(op) if needed.contains(&out) => *op,
            _ => continue,
        };
        // Kiểm quyền ghi tối thiểu một lần cho mỗi bước sinh: mọi đóng góp
        // ở pha backward đều ghi vào grads/step.
        check_backward_write(CellKind::Grads)?;
        check_backward_write(CellKind::Step)?;

        let step_index = steps.len();
        let mut step_contribs: [Option<GradContribution>; 3] = [None; 3];
        for (slot, input) in op.input_slots().into_iter().enumerate() {
            let Some(target) = input else { continue };
            let contrib = GradContribution {
                step_index,
                target,
                role: SLOT_ROLES[slot],
            };
            step_contribs[slot] = Some(contrib);
            contributions.push(contrib);
            if graph.producer(target).is_none() && leaf_seen.insert(target) {
                leaves_in_order.push(target);
            }
        }
        steps.push(BackwardStep {
            index: step_index,
            out,
            forward_index,
            op,
            contributions: step_contribs,
        });
    }

    Ok(BackwardGraph {
        steps,
        contributions,
        leaves_in_order,
    })
}

/// Nhóm các đóng góp theo tensor đích, giữ nguyên thứ tự bước backward.
/// Trả về theo thứ tự lần đầu chạm — thứ tự cộng dồn vào `grads` tại runtime.
pub fn contributions_by_target(backward: &BackwardGraph) -> Vec<(TensorId, Vec<GradContribution>)> {
    let mut order: Vec<TensorId> = Vec::new();
    let mut map: HashMap<TensorId, Vec<GradContribution>> = HashMap::new();
    for contrib in &backward.contributions {
        if !map.contains_key(&contrib.target) {
            order.push(contrib.target);
        }
        map.entry(contrib.target).or_default().push(*contrib);
    }
    order
        .into_iter()
        .map(|t| {
            let v = map.remove(&t).unwrap_or_default();
            (t, v)
        })
        .collect()
}

/// Kiểm bất biến của một [`BackwardGraph`] so với `graph`, cho test và cho
/// các tầng sau tự kiểm trước khi chạy:
/// - `index` của các bước liên tục từ 0; `forward_index` giảm ngặt (thứ tự
///   ngược chiều thêm của forward, mỗi op tối đa một bước).
/// - Mỗi bước phản chiếu đúng op của đồ thị: `out` do op ở vị trí
///   `forward_index` sinh ra, và `op` trùng op đó.
/// - Mọi đầu vào khả vi và toán hạng phụ của op tồn tại và đứng trước `out`
///   (cùng lỗi như [`build_backward`]).
/// - Cả ba slot đóng góp: slot `s` có đóng góp khi và chỉ khi op có đầu vào
///   khả vi thứ `s`, và đóng góp đó trỏ đúng đầu vào ấy, mang vai trò của
///   slot và chỉ số của bước. Toán hạng phụ không có slot nên không nhận
///   đóng góp. Bước `Opaque` không có đóng góp nào; hàm này nhận bước đó,
///   còn việc từ chối chạy nó thuộc tầng thực thi.
/// - `backward.contributions` là đóng góp của các bước nối theo thứ tự, và
///   `leaves_in_order` là các đích không có op sinh ra, theo lần chạm đầu.
pub fn verify_backward_order(graph: &Graph, backward: &BackwardGraph) -> Result<(), AutodiffError> {
    let mut flat = backward.contributions.iter();
    let mut leaves = backward.leaves_in_order.iter();
    let mut leaf_seen: HashSet<TensorId> = HashSet::new();
    let mut prev_forward: Option<usize> = None;
    for (expected, step) in backward.steps.iter().enumerate() {
        if step.index != expected {
            return Err(AutodiffError::InternalInvariant {
                detail: format!("backward step index {} != {}", step.index, expected),
            });
        }
        if prev_forward.is_some_and(|prev| step.forward_index >= prev) {
            return Err(AutodiffError::InternalInvariant {
                detail: "backward steps are not in reverse forward order".into(),
            });
        }
        prev_forward = Some(step.forward_index);
        let Some(node) = graph.node(step.out) else {
            return Err(AutodiffError::UnknownTensor(step.out));
        };
        // Tầng thực thi đọc toán hạng từ `step.op`: bước lệch op forward thì
        // grad được tính trên tensor sai, nên chặn ở đây.
        let op_matches = matches!(node, GraphNode::Op(op) if *op == step.op);
        if !op_matches || graph.producer(step.out) != Some(step.forward_index) {
            return Err(AutodiffError::InternalInvariant {
                detail: format!("backward step {} does not mirror its op", step.index),
            });
        }
        check_operands(graph, &step.op, step.forward_index)?;
        let slots = match step.op {
            ForwardOp::Opaque { .. } => [None; 3],
            op => op.input_slots(),
        };
        for (slot, (contrib, input)) in step.contributions.iter().zip(slots).enumerate() {
            let want = input.map(|target| GradContribution {
                step_index: step.index,
                target,
                role: SLOT_ROLES[slot],
            });
            if *contrib != want {
                return Err(AutodiffError::InternalInvariant {
                    detail: format!("backward step {} slot {slot} != op input", step.index),
                });
            }
            if let Some(c) = contrib {
                if flat.next() != Some(c) {
                    return Err(AutodiffError::InternalInvariant {
                        detail: format!("contributions out of order at step {}", step.index),
                    });
                }
                if graph.producer(c.target).is_none()
                    && leaf_seen.insert(c.target)
                    && leaves.next() != Some(&c.target)
                {
                    return Err(AutodiffError::InternalInvariant {
                        detail: format!("leaves_in_order out of order at {}", c.target),
                    });
                }
            }
        }
    }
    if flat.next().is_some() {
        return Err(AutodiffError::InternalInvariant {
            detail: "contributions has entries no step produced".into(),
        });
    }
    if leaves.next().is_some() {
        return Err(AutodiffError::InternalInvariant {
            detail: "leaves_in_order has extra entries".into(),
        });
    }
    Ok(())
}

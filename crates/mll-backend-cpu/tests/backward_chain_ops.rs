//! Kiểm thử chuỗi backward: mọi biến thể của `run_backward_chain`,
//! chuỗi hai và ba bước kết thúc bằng `mean` hoặc `sum`, cộng dồn ở tensor dùng nhiều
//! lần, tiền kiểm workspace, cast giữ dtype nguồn, và `Opaque` tới runner.
//!
//! Kỳ vọng tính tay, phép tính ghi ngay trên từng ca. Dung sai:
//! f32 rtol 1e-5, atol 1e-6; f64 rtol 1e-10,
//! atol 1e-12. Copy và chọn (embedding, masked_fill) khớp bit, không dung sai.
//! Đối chiếu với `dispatch_*_backward_checked` trực tiếp: khớp từng bit.
//!
//! `harness = false` (Cargo.toml): `main` init BLAS trên luồng chính trước mọi ca,
//! theo mẫu tests/run_step_api.rs.

use mll_backend_cpu::blas_init::{WarmupBuffer, init as blas_init};
use mll_backend_cpu::dispatch::{
    BackwardChain, DispatchError, StepRunOptions, TensorBinding, backward_chain_workspace,
    dispatch_add_checked, dispatch_cast_checked, dispatch_copy_checked,
    dispatch_cross_entropy_backward_checked, dispatch_dense_attention_backward_checked,
    dispatch_embedding_backward_checked, dispatch_gelu_backward_checked,
    dispatch_layernorm_backward_checked, dispatch_masked_fill_backward_checked,
    dispatch_matmul_backward_checked, dispatch_max_backward_checked,
    dispatch_mean_backward_checked, dispatch_mul_backward_checked, dispatch_rope_backward_checked,
    dispatch_scale_checked, dispatch_sum_backward_checked, require_blas_ready, run_backward_chain,
    run_step, safe,
};
use mll_backend_cpu::ffi::MllTensor;
use mll_backend_cpu::region::ProbeRegion;
use mll_core::autodiff::{BackwardGraph, BackwardStep, ForwardOp, Graph, TensorId, build_backward};
use mll_core::dtype::DType;
use mll_core::plan::planner::{
    CrossEntropyCallSpec, CrossEntropyOperandSpec, EmbeddingCallSpec, EmbeddingOperandSpec,
    MaskedFillCallSpec, MaskedFillOperandSpec, RopeCallSpec, RopeOperandSpec, UnaryCallSpec,
    UnaryOpKind, UnaryOperandSpec,
};
use mll_core::plan::{
    BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, CastCallSpec, CastOperandSpec, CopyCallSpec,
    CopyOperandSpec, DenseAttnCallSpec, DenseAttnOperandSpec, KernelPath, MatmulCallSpec,
    MatmulOperandSpec, NormCallSpec, NormKind, NormOperandSpec, PlanCalls, PlanConfig,
    ReduceCallSpec, ReduceKind, ReduceOperandSpec, ScalarOperandSpec, ScaleAxpyCallSpec,
    ScaleAxpyKind, SessionPlanInput, StepPlan, TensorSpec, build_backward_for_step, plan_step,
    plan_step_calls,
};
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Mã dtype theo dtype.rs và mll_common.h: f64 = 1, f32 = 2, bf16 = 3, f16 = 4, i64 = 5,
/// i32 = 6, bool = 8.
const F64: i32 = 1;
const F32: i32 = 2;
const BF16: i32 = 3;
const F16: i32 = 4;
const I64: i32 = 5;
const I32: i32 = 6;
const BOOL: i32 = 8;

/// Workspace dư cho các ca chạy thường. Ca kiểm `backward_chain_workspace` tự cấp đúng số byte.
const WS_BYTES: usize = 1 << 20;

/// Chữ ký chung của các wrapper backward một đầu ra có (grad_x, grad_out, x).
type DirectBwd = unsafe fn(
    &MllTensor,
    &MllTensor,
    &MllTensor,
    &[(usize, usize)],
    *mut c_void,
    usize,
) -> Result<(), DispatchError>;

/// Tạo `OperandSpec` với tensor, rows, cols, stride0 (stride1 = 1) và số byte mỗi phần tử.
macro_rules! opnd {
    ($ty:ident, $t:expr, $rows:expr, $cols:expr, $s0:expr, $elem:expr) => {
        $ty {
            tensor: $t.to_string(),
            rows: $rows,
            cols: $cols,
            stride0: $s0,
            stride1: 1,
            element_size_bytes: $elem,
        }
    };
}

// ---------------------------------------------------------------------------
// Bộ đệm căn 64 byte, descriptor và byte của dữ liệu.

/// Bộ đệm byte căn 64, để arena, workspace và buffer trực tiếp có địa chỉ căn.
struct Buf {
    raw: Vec<u8>,
    start: usize,
    len: usize,
}

impl Buf {
    fn new(len: usize, fill: u8) -> Buf {
        let raw = vec![fill; len + 64];
        let start = (64 - (raw.as_ptr() as usize) % 64) % 64;
        Buf { raw, start, len }
    }

    fn from_bytes(src: &[u8]) -> Buf {
        let mut b = Buf::new(src.len(), 0);
        b.bytes_mut().copy_from_slice(src);
        b
    }

    fn bytes(&self) -> &[u8] {
        &self.raw[self.start..self.start + self.len]
    }

    fn bytes_mut(&mut self) -> &mut [u8] {
        let (s, n) = (self.start, self.len);
        &mut self.raw[s..s + n]
    }

    fn addr(&self) -> usize {
        self.raw.as_ptr() as usize + self.start
    }

    fn ptr(&mut self) -> *mut c_void {
        self.raw.as_mut_ptr().wrapping_add(self.start).cast()
    }
}

/// Seed 1.0 ở phần tử đầu của `n` phần tử f32, các phần tử còn lại 0.
fn seed32(n: usize) -> Buf {
    let mut b = Buf::new(4 * n, 0);
    b.bytes_mut()[..4].copy_from_slice(&1.0f32.to_ne_bytes());
    b
}

/// Seed 1.0 ở phần tử đầu của `n` phần tử f64, các phần tử còn lại 0.
fn seed64(n: usize) -> Buf {
    let mut b = Buf::new(8 * n, 0);
    b.bytes_mut()[..8].copy_from_slice(&1.0f64.to_ne_bytes());
    b
}

fn f32b(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn i32b(v: &[i32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn i64b(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn rf32(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_ne_bytes(*c))
        .collect()
}

fn rf64(b: &[u8]) -> Vec<f64> {
    b.as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_ne_bytes(*c))
        .collect()
}

fn ru16(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|c| u16::from_ne_bytes(*c))
        .collect()
}

/// Stride C-contiguous theo phần tử cho `shape` (rỗng khi là số vô hướng 0-D).
fn contig_stride(shape: &[i64]) -> Vec<i64> {
    let mut st = vec![0i64; shape.len()];
    let mut acc = 1i64;
    for (d, s) in shape.iter().zip(st.iter_mut()).rev() {
        *s = acc;
        acc *= d;
    }
    st
}

fn pad8(v: &[i64]) -> [i64; 8] {
    let mut out = [0i64; 8];
    out[..v.len()].copy_from_slice(v);
    out
}

/// Descriptor C-contiguous của `buf` với mã dtype `code`; ndim là hạng của `shape`.
fn desc(buf: &mut Buf, code: i32, shape: &[i64]) -> MllTensor {
    MllTensor {
        data: buf.ptr(),
        dtype: code,
        ndim: shape.len() as i32,
        shape: pad8(shape),
        stride: pad8(&contig_stride(shape)),
    }
}

// ---------------------------------------------------------------------------
// Đặc tả tensor, plan và so sánh.

#[derive(Clone)]
struct TSpec {
    name: &'static str,
    code: i32,
    shape: Vec<i64>,
    def: u32,
    last: u32,
}

/// Tensor đặc tả. Đầu vào ghi trước khi chạy có `def = 0`.
fn ts(name: &'static str, code: i32, shape: &[i64], def: u32, last: u32) -> TSpec {
    TSpec {
        name,
        code,
        shape: shape.to_vec(),
        def,
        last,
    }
}

fn elem_size(code: i32) -> usize {
    match code {
        F64 | I64 => 8,
        F32 | I32 => 4,
        BF16 | F16 => 2,
        BOOL => 1,
        other => panic!("dtype lạ: {other}"),
    }
}

fn numel(shape: &[i64]) -> usize {
    shape.iter().map(|d| *d as usize).product()
}

fn tensor_bytes(s: &TSpec) -> usize {
    numel(&s.shape) * elem_size(s.code)
}

fn planner_tensor(s: &TSpec) -> TensorSpec {
    TensorSpec::new(s.name, tensor_bytes(s) as u64, s.def, s.last)
}

fn spec_of<'a>(specs: &'a [TSpec], name: &str) -> &'a TSpec {
    specs
        .iter()
        .find(|s| s.name == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name}"))
}

fn tensor_off(plan: &StepPlan, name: &str) -> usize {
    plan.tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name} trong plan"))
        .offset_bytes as usize
}

fn session() -> SessionPlanInput {
    session_on(false)
}

/// Phiên plan; `fast` chọn KernelPath::Fast thay cho Ref.
fn session_on(fast: bool) -> SessionPlanInput {
    let mut config = PlanConfig::train(1 << 26);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    SessionPlanInput {
        config,
        kernel_path: if fast {
            KernelPath::Fast
        } else {
            KernelPath::Ref
        },
        thread_count: 1,
    }
}

/// Các lời gọi planner của một plan. Mỗi trường là một loại op.
#[derive(Default)]
struct Ops {
    binaries: Vec<BinaryCallSpec>,
    unaries: Vec<UnaryCallSpec>,
    casts: Vec<CastCallSpec>,
    scalars: Vec<ScaleAxpyCallSpec>,
    norms: Vec<NormCallSpec>,
    reduces: Vec<ReduceCallSpec>,
    embeddings: Vec<EmbeddingCallSpec>,
    masked_fills: Vec<MaskedFillCallSpec>,
    ropes: Vec<RopeCallSpec>,
    dense_attns: Vec<DenseAttnCallSpec>,
    copies: Vec<CopyCallSpec>,
    matmuls: Vec<MatmulCallSpec>,
    cross_entropies: Vec<CrossEntropyCallSpec>,
}

/// Plan với mọi loại op của `Ops`; các slot không dùng là slice rỗng.
/// Cùng thứ tự trường với `PlanCalls`.
fn plan_ops_on(fast: bool, tensors: &[TensorSpec], ops: &Ops) -> StepPlan {
    plan_step_calls(
        &session_on(fast),
        tensors,
        &PlanCalls {
            binaries: &ops.binaries,
            unaries: &ops.unaries,
            casts: &ops.casts,
            scalars: &ops.scalars,
            norms: &ops.norms,
            reduces: &ops.reduces,
            embeddings: &ops.embeddings,
            masked_fills: &ops.masked_fills,
            ropes: &ops.ropes,
            dense_attns: &ops.dense_attns,
            copies: &ops.copies,
            matmuls: &ops.matmuls,
            cross_entropies: &ops.cross_entropies,
            ..Default::default()
        },
    )
    .expect("plan phải Ok")
}

/// Plan chỉ có tensor, không có op (như ca cross entropy của dispatch.rs).
fn plan_only(specs: &[TSpec]) -> StepPlan {
    let tensors: Vec<TensorSpec> = specs.iter().map(planner_tensor).collect();
    plan_step(&session(), &tensors, &[]).expect("plan tensor phải Ok")
}

fn close32(what: &str, got: &[f32], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: sai số phần tử");
    for (i, (g, w)) in got.iter().zip(want.iter().copied()).enumerate() {
        let g = f64::from(*g);
        assert!(
            (g - w).abs() <= 1e-6 + 1e-5 * w.abs(),
            "{what}[{i}] = {g}, kỳ vọng {w} (f32: rtol 1e-5, atol 1e-6)"
        );
    }
}

fn close64(what: &str, got: &[f64], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: sai số phần tử");
    for (i, (g, w)) in got.iter().zip(want.iter().copied()).enumerate() {
        assert!(
            (g - w).abs() <= 1e-12 + 1e-10 * w.abs(),
            "{what}[{i}] = {g}, kỳ vọng {w} (f64: rtol 1e-10, atol 1e-12)"
        );
    }
}

/// Khớp tuyệt đối, dùng cho copy và chọn (embedding, masked_fill).
fn exact32(what: &str, got: &[f32], want: &[f64]) {
    assert_eq!(got.len(), want.len(), "{what}: sai số phần tử");
    for (i, (g, w)) in got.iter().zip(want.iter().copied()).enumerate() {
        assert!(
            f64::from(*g) == w,
            "{what}[{i}] = {g}, kỳ vọng {w} (khớp bit)"
        );
    }
}

fn same_bits(what: &str, got: &[u8], want: &[u8]) {
    assert!(got == want, "{what}: khác từng bit với lời gọi trực tiếp");
}

fn all_zero(what: &str, bytes: &[u8]) {
    assert!(
        bytes.iter().all(|b| *b == 0),
        "{what}: toán hạng phụ phải có grad bằng 0"
    );
}

// ---------------------------------------------------------------------------
// Chuỗi đã dựng: plan, đồ thị backward, arena forward và arena grad.

struct Chain {
    plan: StepPlan,
    graph: Graph,
    backward: BackwardGraph,
    names: Vec<String>,
    bindings: Vec<TensorBinding>,
    /// Binding grad: cùng shape/dtype với `bindings` cùng tên, stride contiguous theo shape logic.
    gbindings: Vec<TensorBinding>,
    fwd: Buf,
    grad: Buf,
    grad_off: Vec<usize>,
    grad_len: Vec<usize>,
    seed: TensorId,
}

impl Chain {
    /// Ghi đầu vào vào arena forward, dựng binding theo thứ tự `names` (tensor id) và bố cục
    /// arena grad: mỗi tensor chiếm numel·elem byte làm tròn lên bội 64, bump theo tensor id.
    /// Arena grad khởi tạo rác 0xFF để ca kiểm được việc runner có chạm hay không.
    fn assemble(
        plan: StepPlan,
        graph: Graph,
        backward: BackwardGraph,
        names: Vec<String>,
        specs: &[TSpec],
        loss: &str,
        fills: &[(&str, Vec<u8>)],
    ) -> Chain {
        let mut fwd = Buf::new(plan.s_step_bytes as usize, 0);
        for (name, bytes) in fills {
            let off = tensor_off(&plan, name);
            fwd.bytes_mut()[off..off + bytes.len()].copy_from_slice(bytes);
        }
        let mut bindings = Vec::with_capacity(names.len());
        let mut grad_off = Vec::with_capacity(names.len());
        let mut grad_len = Vec::with_capacity(names.len());
        let mut total = 0usize;
        for name in &names {
            let s = spec_of(specs, name);
            let stride = contig_stride(&s.shape);
            bindings.push(TensorBinding {
                name: name.clone(),
                dtype_code: s.code,
                shape: s.shape.clone(),
                stride,
            });
            let raw = tensor_bytes(s);
            grad_off.push(total);
            grad_len.push(raw);
            total += raw.div_ceil(64) * 64;
        }
        let grad = Buf::new(total, 0xFF);
        let seed = names
            .iter()
            .position(|n| n.as_str() == loss)
            .expect("loss có trong names") as TensorId;
        let gbindings = bindings.clone();
        Chain {
            plan,
            graph,
            backward,
            names,
            bindings,
            gbindings,
            fwd,
            grad,
            grad_off,
            grad_len,
            seed,
        }
    }

    fn index(&self, name: &str) -> usize {
        self.names
            .iter()
            .position(|n| n.as_str() == name)
            .unwrap_or_else(|| panic!("thiếu tên {name}"))
    }

    fn grad_bytes(&self, name: &str) -> &[u8] {
        let i = self.index(name);
        &self.grad.bytes()[self.grad_off[i]..self.grad_off[i] + self.grad_len[i]]
    }

    fn grad_f32(&self, name: &str) -> Vec<f32> {
        rf32(self.grad_bytes(name))
    }

    /// Dung lượng workspace chính xác mà `run` cần cho chuỗi này.
    fn needed(&mut self) -> Result<usize, DispatchError> {
        let fp = self.fwd.ptr();
        let gp = self.grad.ptr();
        // SAFETY: plan, graph, backward và bindings sống suốt lời gọi; fwd và grad là hai bộ
        // đệm căn 64 rời nhau, đủ kích thước theo plan và bố cục grad; không chạm dữ liệu.
        unsafe {
            backward_chain_workspace(
                &self.plan,
                &self.graph,
                &self.backward,
                &self.names,
                &self.bindings,
                &self.gbindings,
                fp,
                gp,
                self.seed,
            )
        }
    }

    /// Chạy chuỗi với seed 1.0 và workspace `ws` có `ws_len` byte căn 64, không giao arena.
    fn run(&mut self, ws: &mut Buf, ws_len: usize) -> Result<(), DispatchError> {
        let forbidden = [
            (self.fwd.addr(), self.fwd.len),
            (self.grad.addr(), self.grad.len),
        ];
        let fp = self.fwd.ptr();
        let gp = self.grad.ptr();
        let wp = ws.ptr();
        // SAFETY: như `needed`; ws có ws_len byte căn 64 và không giao hai arena; forbidden
        // gồm cả hai arena; seed ghi vào phần tử đầu của grad tensor seed.
        unsafe {
            run_backward_chain(
                &self.plan,
                &self.graph,
                &self.backward,
                &self.names,
                &self.bindings,
                &self.gbindings,
                fp,
                gp,
                self.seed,
                1.0,
                &forbidden,
                wp,
                ws_len,
            )
        }
    }

    fn run_default(&mut self) -> Result<(), DispatchError> {
        let mut ws = Buf::new(WS_BYTES, 0);
        self.run(&mut ws, WS_BYTES)
    }
}

/// Dựng chuỗi từ plan có op và đồ thị do `build_backward_for_step` sinh.
fn plan_chain(specs: &[TSpec], ops: &Ops, loss: &str, fills: &[(&str, Vec<u8>)]) -> Chain {
    plan_chain_on(false, specs, ops, loss, fills)
}

/// Như `plan_chain`, đường kernel theo `fast` (true: KernelPath::Fast).
fn plan_chain_on(
    fast: bool,
    specs: &[TSpec],
    ops: &Ops,
    loss: &str,
    fills: &[(&str, Vec<u8>)],
) -> Chain {
    let tensors: Vec<TensorSpec> = specs.iter().map(planner_tensor).collect();
    let plan = plan_ops_on(fast, &tensors, ops);
    let (graph, backward, names) =
        build_backward_for_step(&plan, loss).expect("build_backward_for_step phải Ok");
    Chain::assemble(plan, graph, backward, names, specs, loss, fills)
}

// ---------------------------------------------------------------------------
// Mục 1: mỗi biến thể một bước. Loss là đầu ra Reduce (một phần tử) hoặc CE (vô hướng);
// các biến thể khác seed phần tử đầu của đầu ra.

/// gelu erf: gelu'(x) = Φ(x) + x·φ(x). Với x = [1, -1, 2, 0.5]:
/// gelu'(1) = 0.8413447461 + 0.2419707245 = 1.0833154706; gelu'(-1) = 0.1586552539 - 0.2419707245
/// = -0.0833154706; gelu'(2) = 0.9772498681 + 2·0.0539909665 = 1.0852318011;
/// gelu'(0.5) = 0.6914624613 + 0.5·0.3520653268 = 0.8674951247.
/// Seed chỉ ở y[0] nên grad_x = [gelu'(1), 0, 0, 0].
fn case_gelu_direct() {
    let specs = [ts("x", F32, &[2, 2], 0, 1), ts("y", F32, &[2, 2], 1, 1)];
    let mut ops = Ops::default();
    ops.unaries.push(UnaryCallSpec {
        id: "gelu0".to_string(),
        op_index: 1,
        op: UnaryOpKind::Gelu,
        x: opnd!(UnaryOperandSpec, "x", 2, 2, 2, 4),
        out: opnd!(UnaryOperandSpec, "y", 2, 2, 2, 4),
    });
    let xb = f32b(&[1.0, -1.0, 2.0, 0.5]);
    let mut c = plan_chain(&specs, &ops, "y", &[("x", xb.clone())]);
    c.run_default().expect("gelu: backward chain phải Ok");
    close32(
        "gelu grad_x",
        &c.grad_f32("x"),
        &[1.0833154706, 0.0, 0.0, 0.0],
    );

    let mut gx = Buf::new(16, 0);
    let mut sd = seed32(4);
    let mut xbuf = Buf::from_bytes(&xb);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgx = desc(&mut gx, F32, &[2, 2]);
    let dsd = desc(&mut sd, F32, &[2, 2]);
    let dx = desc(&mut xbuf, F32, &[2, 2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau, đủ kích thước; ws có WS_BYTES byte căn 64.
    let res = unsafe { dispatch_gelu_backward_checked(&dgx, &dsd, &dx, &[], wp, WS_BYTES) };
    res.expect("gelu trực tiếp phải Ok");
    same_bits("gelu grad_x", gx.bytes(), c.grad_bytes("x"));
}

/// layernorm, eps = 3, D = 2. Hàng 0 x = [1, 3]: μ = 2, var = 1, σ = sqrt(1 + 3) = 2,
/// x̂ = [-0.5, 0.5]. Hàng 1 x = [5, 3] không dùng vì seed chỉ ở y[0,0].
/// γ = [2, 4], dy = [1, 0]: dxhat = [2, 0], mean(dxhat) = 1, mean(dxhat·x̂) = -0.5.
/// dx_c = (dxhat_c - 1 - x̂_c·(-0.5))/σ: dx = [(2-1-0.25)/2, (0-1-(-0.25))/2] = [0.375, -0.375].
/// dγ = dy·x̂ = [-0.5, 0]; dβ = dy = [1, 0].
fn case_layernorm_direct() {
    let specs = [
        ts("x", F32, &[2, 2], 0, 1),
        ts("w", F32, &[1, 2], 0, 1),
        ts("b", F32, &[1, 2], 0, 1),
        ts("y", F32, &[2, 2], 1, 1),
    ];
    let mut ops = Ops::default();
    ops.norms.push(NormCallSpec {
        id: "ln0".to_string(),
        op_index: 1,
        kind: NormKind::LayerNorm,
        eps: 3.0,
        x: opnd!(NormOperandSpec, "x", 2, 2, 2, 4),
        weight: opnd!(NormOperandSpec, "w", 1, 2, 2, 4),
        out: opnd!(NormOperandSpec, "y", 2, 2, 2, 4),
        bias: Some(opnd!(NormOperandSpec, "b", 1, 2, 2, 4)),
    });
    let xb = f32b(&[1.0, 3.0, 5.0, 3.0]);
    let wb = f32b(&[2.0, 4.0]);
    let bb = f32b(&[0.5, -0.5]);
    let mut c = plan_chain(
        &specs,
        &ops,
        "y",
        &[("x", xb.clone()), ("w", wb.clone()), ("b", bb.clone())],
    );
    c.run_default().expect("layernorm: backward chain phải Ok");
    close32("ln grad_x", &c.grad_f32("x"), &[0.375, -0.375, 0.0, 0.0]);
    close32("ln grad_w", &c.grad_f32("w"), &[-0.5, 0.0]);
    close32("ln grad_b", &c.grad_f32("b"), &[1.0, 0.0]);

    let mut gx = Buf::new(16, 0);
    let mut gw = Buf::new(8, 0);
    let mut gb = Buf::new(8, 0);
    let mut sd = seed32(4);
    let mut xbuf = Buf::from_bytes(&xb);
    let mut wbuf = Buf::from_bytes(&wb);
    let mut bbuf = Buf::from_bytes(&bb);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgx = desc(&mut gx, F32, &[2, 2]);
    let dgw = desc(&mut gw, F32, &[2]);
    let dgb = desc(&mut gb, F32, &[2]);
    let dsd = desc(&mut sd, F32, &[2, 2]);
    let dx = desc(&mut xbuf, F32, &[2, 2]);
    let dw = desc(&mut wbuf, F32, &[2]);
    let db = desc(&mut bbuf, F32, &[2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau; weight và bias dạng 1-D như rmsnorm.
    let res = unsafe {
        dispatch_layernorm_backward_checked(
            &dgx,
            &dgw,
            &dgb,
            &dsd,
            &dx,
            &dw,
            &db,
            3.0,
            &[],
            wp,
            WS_BYTES,
        )
    };
    res.expect("layernorm trực tiếp phải Ok");
    same_bits("ln grad_x", gx.bytes(), c.grad_bytes("x"));
    same_bits("ln grad_w", gw.bytes(), c.grad_bytes("w"));
    same_bits("ln grad_b", gb.bytes(), c.grad_bytes("b"));
}

/// Reduce một bước: loss là đầu ra một phần tử, seed 1. grad_x = [1/4]·4 cho mean (4 là lũy
/// thừa của 2 nên 1/4 đúng), [1]·4 cho sum, và one-hot tại đối số lớn nhất cho max.
fn reduce_case(kind: ReduceKind, direct: DirectBwd, x: [f32; 4], want: [f64; 4]) {
    let specs = [ts("x", F32, &[2, 2], 0, 1), ts("s", F32, &[], 1, 1)];
    let mut ops = Ops::default();
    ops.reduces.push(ReduceCallSpec {
        id: "rd0".to_string(),
        op_index: 1,
        kind,
        x: opnd!(ReduceOperandSpec, "x", 2, 2, 2, 4),
        out: opnd!(ReduceOperandSpec, "s", 1, 1, 1, 4),
    });
    let xb = f32b(&x);
    let mut c = plan_chain(&specs, &ops, "s", &[("x", xb.clone())]);
    c.run_default().expect("reduce: backward chain phải Ok");
    close32("reduce grad_x", &c.grad_f32("x"), &want);

    let mut gx = Buf::new(16, 0);
    let mut sd = seed32(1);
    let mut xbuf = Buf::from_bytes(&xb);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgx = desc(&mut gx, F32, &[2, 2]);
    let dsd = desc(&mut sd, F32, &[]);
    let dx = desc(&mut xbuf, F32, &[2, 2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau; grad_out là số vô hướng 0-D.
    let res = unsafe { direct(&dgx, &dsd, &dx, &[], wp, WS_BYTES) };
    res.expect("reduce trực tiếp phải Ok");
    same_bits("reduce grad_x", gx.bytes(), c.grad_bytes("x"));
}

/// sum: x = [1.5, -2, 0.25, 3], grad_x = [1, 1, 1, 1].
fn case_sum_direct() {
    reduce_case(
        ReduceKind::Sum,
        dispatch_sum_backward_checked,
        [1.5, -2.0, 0.25, 3.0],
        [1.0; 4],
    );
}

/// mean: numel 4 (lũy thừa của 2), grad_x = 1/4 = 0.25 mỗi phần tử.
fn case_mean_direct() {
    reduce_case(
        ReduceKind::Mean,
        dispatch_mean_backward_checked,
        [1.5, -2.0, 0.25, 3.0],
        [0.25; 4],
    );
}

/// max: x = [1, 4, 2, 3] không có hòa, max tại chỉ số 1 nên grad_x = [0, 1, 0, 0].
fn case_max_direct() {
    reduce_case(
        ReduceKind::Max,
        dispatch_max_backward_checked,
        [1.0, 4.0, 2.0, 3.0],
        [0.0, 1.0, 0.0, 0.0],
    );
}

/// embedding: idx = [[0, 1], [0, 0]], weight 3x2 = [[1,2],[3,4],[5,6]], seed out[0,0].
/// out[0,0] = weight[idx[0,0], 0] nên grad_weight[0, 0] = 1, các phần tử còn lại 0.
/// Khớp bit (copy/chọn). idx là toán hạng phụ: grad của nó phải bằng 0.
fn case_embedding_direct() {
    let specs = [
        ts("idx", I32, &[2, 2], 0, 1),
        ts("weight", F32, &[3, 2], 0, 1),
        ts("out", F32, &[2, 4], 1, 1),
    ];
    let mut ops = Ops::default();
    ops.embeddings.push(EmbeddingCallSpec {
        id: "emb0".to_string(),
        op_index: 1,
        idx: opnd!(EmbeddingOperandSpec, "idx", 2, 2, 2, 4),
        weight: opnd!(EmbeddingOperandSpec, "weight", 3, 2, 2, 4),
        out: opnd!(EmbeddingOperandSpec, "out", 2, 4, 4, 4),
    });
    let ib = i32b(&[0, 1, 0, 0]);
    let wb = f32b(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mut c = plan_chain(
        &specs,
        &ops,
        "out",
        &[("idx", ib.clone()), ("weight", wb.clone())],
    );
    c.run_default().expect("embedding: backward chain phải Ok");
    exact32(
        "embedding grad_weight",
        &c.grad_f32("weight"),
        &[1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
    all_zero("embedding idx", c.grad_bytes("idx"));

    let mut gw = Buf::new(24, 0);
    let mut sd = seed32(8);
    let mut ibuf = Buf::from_bytes(&ib);
    let mut wbuf = Buf::from_bytes(&wb);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgw = desc(&mut gw, F32, &[3, 2]);
    // grad_out trực tiếp có dạng idx.shape + [D] = [2, 2, 2], cùng byte với [2, 4] của chuỗi.
    let dsd = desc(&mut sd, F32, &[2, 2, 2]);
    let didx = desc(&mut ibuf, I32, &[2, 2]);
    let dw = desc(&mut wbuf, F32, &[3, 2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau, đủ kích thước; ws có WS_BYTES byte căn 64.
    let res =
        unsafe { dispatch_embedding_backward_checked(&dgw, &dsd, &didx, &dw, &[], wp, WS_BYTES) };
    res.expect("embedding trực tiếp phải Ok");
    same_bits("embedding grad_weight", gw.bytes(), c.grad_bytes("weight"));
}

/// masked_fill: x = [1, 2, 3, 4], mask = [0, 1, 0, 1], seed out[0] (không bị che).
/// grad_x = (mask ? 0 : grad_out) = [1, 0, 0, 0]. Khớp bit. mask là toán hạng phụ.
fn case_masked_fill_direct() {
    let specs = [
        ts("x", F32, &[2, 2], 0, 1),
        ts("mask", BOOL, &[2, 2], 0, 1),
        ts("out", F32, &[2, 2], 1, 1),
    ];
    let mut ops = Ops::default();
    ops.masked_fills.push(MaskedFillCallSpec {
        id: "mf0".to_string(),
        op_index: 1,
        value: -1.5,
        x: opnd!(MaskedFillOperandSpec, "x", 2, 2, 2, 4),
        mask: opnd!(MaskedFillOperandSpec, "mask", 2, 2, 2, 1),
        out: opnd!(MaskedFillOperandSpec, "out", 2, 2, 2, 4),
    });
    let xb = f32b(&[1.0, 2.0, 3.0, 4.0]);
    let mb: Vec<u8> = vec![0, 1, 0, 1];
    let mut c = plan_chain(
        &specs,
        &ops,
        "out",
        &[("x", xb.clone()), ("mask", mb.clone())],
    );
    c.run_default()
        .expect("masked_fill: backward chain phải Ok");
    exact32(
        "masked_fill grad_x",
        &c.grad_f32("x"),
        &[1.0, 0.0, 0.0, 0.0],
    );
    all_zero("masked_fill mask", c.grad_bytes("mask"));

    let mut gx = Buf::new(16, 0);
    let mut sd = seed32(4);
    let mut xbuf = Buf::from_bytes(&xb);
    let mut mbuf = Buf::from_bytes(&mb);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgx = desc(&mut gx, F32, &[2, 2]);
    let dsd = desc(&mut sd, F32, &[2, 2]);
    let dx = desc(&mut xbuf, F32, &[2, 2]);
    let dm = desc(&mut mbuf, BOOL, &[2, 2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau, đủ kích thước; ws có WS_BYTES byte căn 64.
    let res =
        unsafe { dispatch_masked_fill_backward_checked(&dgx, &dsd, &dx, &dm, &[], wp, WS_BYTES) };
    res.expect("masked_fill trực tiếp phải Ok");
    same_bits("masked_fill grad_x", gx.bytes(), c.grad_bytes("x"));
}

/// rope half-split (cặp (x[i], x[i+h]), h = 1), cos = 0.6, sin = 0.8 (f32).
/// Thuận: out0 = x0·c - x1·s, out1 = x1·c + x0·s. Seed out[0,0]: grad_x0 = c = 0.6,
/// grad_x1 = -s = -0.8, hàng 1 bằng 0. cos và sin là toán hạng phụ: grad bằng 0.
fn case_rope_direct() {
    let specs = [
        ts("x", F32, &[2, 2], 0, 1),
        ts("cos", F32, &[1, 1], 0, 1),
        ts("sin", F32, &[1, 1], 0, 1),
        ts("out", F32, &[2, 2], 1, 1),
    ];
    let mut ops = Ops::default();
    ops.ropes.push(RopeCallSpec {
        id: "rp0".to_string(),
        op_index: 1,
        x: opnd!(RopeOperandSpec, "x", 2, 2, 2, 4),
        cos: opnd!(RopeOperandSpec, "cos", 1, 1, 1, 4),
        sin: opnd!(RopeOperandSpec, "sin", 1, 1, 1, 4),
        out: opnd!(RopeOperandSpec, "out", 2, 2, 2, 4),
        heads: 1,
    });
    let xb = f32b(&[1.0, 2.0, 3.0, 4.0]);
    let cb = f32b(&[0.6]);
    let sb = f32b(&[0.8]);
    let mut c = plan_chain(
        &specs,
        &ops,
        "out",
        &[("x", xb.clone()), ("cos", cb.clone()), ("sin", sb.clone())],
    );
    c.run_default().expect("rope: backward chain phải Ok");
    close32("rope grad_x", &c.grad_f32("x"), &[0.6, -0.8, 0.0, 0.0]);
    all_zero("rope cos", c.grad_bytes("cos"));
    all_zero("rope sin", c.grad_bytes("sin"));

    let mut gx = Buf::new(16, 0);
    let mut sd = seed32(4);
    let mut xbuf = Buf::from_bytes(&xb);
    let mut cbuf = Buf::from_bytes(&cb);
    let mut sbuf = Buf::from_bytes(&sb);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgx = desc(&mut gx, F32, &[2, 2]);
    let dsd = desc(&mut sd, F32, &[2, 2]);
    let dx = desc(&mut xbuf, F32, &[2, 2]);
    let dc = desc(&mut cbuf, F32, &[1, 1]);
    let ds = desc(&mut sbuf, F32, &[1, 1]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau, đủ kích thước; ws có WS_BYTES byte căn 64.
    let res =
        unsafe { dispatch_rope_backward_checked(&dgx, &dsd, &dx, &dc, &ds, &[], wp, WS_BYTES) };
    res.expect("rope trực tiếp phải Ok");
    same_bits("rope grad_x", gx.bytes(), c.grad_bytes("x"));
}

/// dense attention, không causal, scale = 0.5, S = 2 khóa (một khóa cho q/k bằng 0 nên cần hai).
/// q0 = [1,1], k0 = [1,0], k1 = [0,1]: điểm 0.5·1 = 0.5 cả hai, softmax P0 = [0.5, 0.5].
/// v0[0] = 1, v1[0] = 3; G0 = [1, 0]. dP = [1, 3], Σ P·dP = 2, dS = P(dP - 2) = [-0.5, 0.5].
/// dQ0 = s·(-0.5·k0 + 0.5·k1) = [-0.25, 0.25]; dK0 = s·(-0.5)·q0 = [-0.25, -0.25];
/// dK1 = s·0.5·q0 = [0.25, 0.25]; dV0 = dV1 = P0·G0 = [0.5, 0]. Hàng 1 của G bằng 0.
fn case_dense_attn_direct() {
    let specs = [
        ts("q", F32, &[2, 2], 0, 1),
        ts("k", F32, &[2, 2], 0, 1),
        ts("v", F32, &[2, 2], 0, 1),
        ts("out", F32, &[2, 2], 1, 1),
    ];
    let mut ops = Ops::default();
    ops.dense_attns.push(DenseAttnCallSpec {
        id: "da0".to_string(),
        op_index: 1,
        q: opnd!(DenseAttnOperandSpec, "q", 2, 2, 2, 4),
        k: opnd!(DenseAttnOperandSpec, "k", 2, 2, 2, 4),
        v: opnd!(DenseAttnOperandSpec, "v", 2, 2, 2, 4),
        out: opnd!(DenseAttnOperandSpec, "out", 2, 2, 2, 4),
        scale: 0.5,
        is_causal: false,
    });
    let qb = f32b(&[1.0, 1.0, 2.0, 0.0]);
    let kb = f32b(&[1.0, 0.0, 0.0, 1.0]);
    let vb = f32b(&[1.0, 2.0, 3.0, 4.0]);
    let mut c = plan_chain(
        &specs,
        &ops,
        "out",
        &[("q", qb.clone()), ("k", kb.clone()), ("v", vb.clone())],
    );
    c.run_default().expect("dense_attn: backward chain phải Ok");
    close32(
        "dense_attn grad_q",
        &c.grad_f32("q"),
        &[-0.25, 0.25, 0.0, 0.0],
    );
    close32(
        "dense_attn grad_k",
        &c.grad_f32("k"),
        &[-0.25, -0.25, 0.25, 0.25],
    );
    close32("dense_attn grad_v", &c.grad_f32("v"), &[0.5, 0.0, 0.5, 0.0]);

    let mut gq = Buf::new(16, 0);
    let mut gk = Buf::new(16, 0);
    let mut gv = Buf::new(16, 0);
    let mut sd = seed32(4);
    let mut qbuf = Buf::from_bytes(&qb);
    let mut kbuf = Buf::from_bytes(&kb);
    let mut vbuf = Buf::from_bytes(&vb);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgq = desc(&mut gq, F32, &[2, 2]);
    let dgk = desc(&mut gk, F32, &[2, 2]);
    let dgv = desc(&mut gv, F32, &[2, 2]);
    let dsd = desc(&mut sd, F32, &[2, 2]);
    let dq = desc(&mut qbuf, F32, &[2, 2]);
    let dk = desc(&mut kbuf, F32, &[2, 2]);
    let dv = desc(&mut vbuf, F32, &[2, 2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau, đủ kích thước; ws có WS_BYTES byte căn 64.
    let res = unsafe {
        dispatch_dense_attention_backward_checked(
            &dgq,
            &dgk,
            &dgv,
            &dsd,
            &dq,
            &dk,
            &dv,
            0.5,
            0,
            &[],
            wp,
            WS_BYTES,
        )
    };
    res.expect("dense_attn trực tiếp phải Ok");
    same_bits("dense_attn grad_q", gq.bytes(), c.grad_bytes("q"));
    same_bits("dense_attn grad_k", gk.bytes(), c.grad_bytes("k"));
    same_bits("dense_attn grad_v", gv.bytes(), c.grad_bytes("v"));
}

/// Cross entropy trung bình, đồ thị dựng tay (không có op trong plan). logits = [[1,0],[0,2]],
/// target = [0, 1], N = 2, seed 1 ở loss vô hướng. Hàng 0: softmax = [0.7310585786,
/// 0.2689414214], grad = (softmax - onehot)/2 = [-0.1344707107, 0.1344707107].
/// Hàng 1: softmax = [0.1192029220, 0.8807970780], grad = [0.0596014610, -0.0596014610].
/// target là toán hạng phụ: grad bằng 0.
fn case_cross_entropy_direct() {
    let mut g = Graph::new();
    let logits = g.leaf();
    let target = g.leaf();
    let loss = g.push(ForwardOp::CrossEntropyMean { logits, target });
    let backward = build_backward(&g, loss).expect("build_backward cross entropy phải Ok");
    let specs = [
        ts("logits", F32, &[2, 2], 0, 1),
        ts("target", I64, &[2], 0, 1),
        ts("loss", F32, &[], 1, 1),
    ];
    let plan = plan_only(&specs);
    let names = vec![
        "logits".to_string(),
        "target".to_string(),
        "loss".to_string(),
    ];
    let lb = f32b(&[1.0, 0.0, 0.0, 2.0]);
    let tb = i64b(&[0, 1]);
    let mut c = Chain::assemble(
        plan,
        g,
        backward,
        names,
        &specs,
        "loss",
        &[("logits", lb.clone()), ("target", tb.clone())],
    );
    c.run_default()
        .expect("cross entropy: backward chain phải Ok");
    close32(
        "ce grad_logits",
        &c.grad_f32("logits"),
        &[-0.1344707107, 0.1344707107, 0.0596014610, -0.0596014610],
    );
    all_zero("ce target", c.grad_bytes("target"));

    let mut gl = Buf::new(16, 0);
    let mut sd = seed32(1);
    let mut lbuf = Buf::from_bytes(&lb);
    let mut tbuf = Buf::from_bytes(&tb);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgl = desc(&mut gl, F32, &[2, 2]);
    let dsd = desc(&mut sd, F32, &[]);
    let dl = desc(&mut lbuf, F32, &[2, 2]);
    let dt = desc(&mut tbuf, I64, &[2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau; target dạng 1-D như trong chuỗi.
    let res =
        unsafe { dispatch_cross_entropy_backward_checked(&dgl, &dsd, &dl, &dt, &[], wp, WS_BYTES) };
    res.expect("cross entropy trực tiếp phải Ok");
    same_bits("ce grad_logits", gl.bytes(), c.grad_bytes("logits"));
}

/// identity (copy): grad_x nhận grad_out. Seed y[0] nên grad_x = [1, 0, 0, 0]. Khớp bit.
fn case_identity_direct() {
    let specs = [ts("x", F32, &[2, 2], 0, 1), ts("y", F32, &[2, 2], 1, 1)];
    let mut ops = Ops::default();
    ops.copies.push(CopyCallSpec {
        id: "cp0".to_string(),
        op_index: 1,
        src: opnd!(CopyOperandSpec, "x", 2, 2, 2, 4),
        out: opnd!(CopyOperandSpec, "y", 2, 2, 2, 4),
    });
    let xb = f32b(&[1.0, 2.0, 3.0, 4.0]);
    let mut c = plan_chain(&specs, &ops, "y", &[("x", xb.clone())]);
    c.run_default().expect("identity: backward chain phải Ok");
    exact32("identity grad_x", &c.grad_f32("x"), &[1.0, 0.0, 0.0, 0.0]);

    let mut gx = Buf::new(16, 0);
    let mut sd = seed32(4);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgx = desc(&mut gx, F32, &[2, 2]);
    let dsd = desc(&mut sd, F32, &[2, 2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau, đủ kích thước; ws có WS_BYTES byte căn 64.
    let res = unsafe { dispatch_copy_checked(&dgx, &dsd, &[], wp, WS_BYTES) };
    res.expect("copy trực tiếp phải Ok");
    same_bits("identity grad_x", gx.bytes(), c.grad_bytes("x"));
}

/// cast f32 -> f64: grad_out f64 được cast về f32 (dtype nguồn). Seed f64 ở y[0] nên
/// grad_x (f32) = [1, 0, 0, 0]. Khớp bit.
fn case_cast_f32_f64_direct() {
    let specs = [ts("x", F32, &[2, 2], 0, 1), ts("y", F64, &[2, 2], 1, 1)];
    let mut ops = Ops::default();
    ops.casts.push(CastCallSpec {
        id: "ct0".to_string(),
        op_index: 1,
        x: opnd!(CastOperandSpec, "x", 2, 2, 2, 4),
        out: opnd!(CastOperandSpec, "y", 2, 2, 2, 8),
    });
    let xb = f32b(&[1.5, -2.0, 0.25, 3.0]);
    let mut c = plan_chain(&specs, &ops, "y", &[("x", xb.clone())]);
    c.run_default()
        .expect("cast f32->f64: backward chain phải Ok");
    let gx = c.grad_bytes("x");
    assert_eq!(gx.len(), 16, "grad_x phải là f32: 4 phần tử x 4 byte");
    exact32("cast grad_x (f32)", &rf32(gx), &[1.0, 0.0, 0.0, 0.0]);

    let mut gxb = Buf::new(16, 0);
    let mut sd = seed64(4);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgx = desc(&mut gxb, F32, &[2, 2]);
    let dsd = desc(&mut sd, F64, &[2, 2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau, đủ kích thước; ws có WS_BYTES byte căn 64.
    let res = unsafe { dispatch_cast_checked(&dgx, &dsd, KernelPath::Ref, &[], wp, WS_BYTES) };
    res.expect("cast trực tiếp phải Ok");
    same_bits("cast grad_x", gxb.bytes(), c.grad_bytes("x"));
}

/// scale: alpha = 2.5, seed y[0] nên grad_x = [2.5, 0, 0, 0]. Khớp bit.
fn case_scale_direct() {
    let specs = [ts("x", F32, &[2, 2], 0, 1), ts("y", F32, &[2, 2], 1, 1)];
    let mut ops = Ops::default();
    ops.scalars.push(ScaleAxpyCallSpec {
        id: "sc0".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.5,
        x: opnd!(ScalarOperandSpec, "x", 2, 2, 2, 4),
        y_or_out: opnd!(ScalarOperandSpec, "y", 2, 2, 2, 4),
    });
    let xb = f32b(&[1.0, 2.0, 3.0, 4.0]);
    let mut c = plan_chain(&specs, &ops, "y", &[("x", xb.clone())]);
    c.run_default().expect("scale: backward chain phải Ok");
    close32("scale grad_x", &c.grad_f32("x"), &[2.5, 0.0, 0.0, 0.0]);

    let mut gx = Buf::new(16, 0);
    let mut sd = seed32(4);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgx = desc(&mut gx, F32, &[2, 2]);
    let dsd = desc(&mut sd, F32, &[2, 2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau, đủ kích thước; ws có WS_BYTES byte căn 64.
    let res =
        unsafe { dispatch_scale_checked(&dgx, &dsd, 2.5, KernelPath::Ref, &[], wp, WS_BYTES) };
    res.expect("scale trực tiếp phải Ok");
    same_bits("scale grad_x", gx.bytes(), c.grad_bytes("x"));
}

// ---------------------------------------------------------------------------
// Mục 2: chuỗi hai và ba bước, kết thúc bằng mean hoặc sum.

/// gelu -> mean: loss = mean(y), y = gelu(x), x = [1, -1, 2, 0.5]. grad_y = 1/4 mỗi phần tử,
/// grad_x = gelu'(x)/4 = [0.2708288677, -0.0208288677, 0.2713079503, 0.2168737812].
fn case_chain_gelu_mean() {
    let specs = [
        ts("x", F32, &[2, 2], 0, 1),
        ts("y", F32, &[2, 2], 1, 2),
        ts("m", F32, &[], 2, 2),
    ];
    let mut ops = Ops::default();
    ops.unaries.push(UnaryCallSpec {
        id: "gelu1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Gelu,
        x: opnd!(UnaryOperandSpec, "x", 2, 2, 2, 4),
        out: opnd!(UnaryOperandSpec, "y", 2, 2, 2, 4),
    });
    ops.reduces.push(ReduceCallSpec {
        id: "rd1".to_string(),
        op_index: 2,
        kind: ReduceKind::Mean,
        x: opnd!(ReduceOperandSpec, "y", 2, 2, 2, 4),
        out: opnd!(ReduceOperandSpec, "m", 1, 1, 1, 4),
    });
    let mut c = plan_chain(&specs, &ops, "m", &[("x", f32b(&[1.0, -1.0, 2.0, 0.5]))]);
    c.run_default().expect("gelu->mean: backward chain phải Ok");
    close32(
        "gelu->mean grad_x",
        &c.grad_f32("x"),
        &[0.2708288677, -0.0208288677, 0.2713079503, 0.2168737812],
    );
}

/// layernorm -> mean: x = [[1,3],[5,3]], γ = [2,4], β = [0.5,-0.5], eps = 3, σ = 2 cho cả hai hàng.
/// dy = 1/4 mỗi phần tử; dxhat = [0.5, 1.0] mỗi hàng; mean(dxhat) = 0.75.
/// Hàng 0 (x̂ = [-0.5, 0.5]): mean(dxhat·x̂) = 0.125, dx = [-0.09375, 0.09375].
/// Hàng 1 (x̂ = [0.5, -0.5]): mean(dxhat·x̂) = -0.125, dx = [-0.09375, 0.09375].
/// dγ = Σ dy·x̂ = [0, 0]; dβ = Σ dy = [0.5, 0.5].
fn case_chain_layernorm_mean() {
    let specs = [
        ts("x", F32, &[2, 2], 0, 1),
        ts("w", F32, &[1, 2], 0, 1),
        ts("b", F32, &[1, 2], 0, 1),
        ts("y", F32, &[2, 2], 1, 2),
        ts("m", F32, &[], 2, 2),
    ];
    let mut ops = Ops::default();
    ops.norms.push(NormCallSpec {
        id: "ln2".to_string(),
        op_index: 1,
        kind: NormKind::LayerNorm,
        eps: 3.0,
        x: opnd!(NormOperandSpec, "x", 2, 2, 2, 4),
        weight: opnd!(NormOperandSpec, "w", 1, 2, 2, 4),
        out: opnd!(NormOperandSpec, "y", 2, 2, 2, 4),
        bias: Some(opnd!(NormOperandSpec, "b", 1, 2, 2, 4)),
    });
    ops.reduces.push(ReduceCallSpec {
        id: "rd2".to_string(),
        op_index: 2,
        kind: ReduceKind::Mean,
        x: opnd!(ReduceOperandSpec, "y", 2, 2, 2, 4),
        out: opnd!(ReduceOperandSpec, "m", 1, 1, 1, 4),
    });
    let mut c = plan_chain(
        &specs,
        &ops,
        "m",
        &[
            ("x", f32b(&[1.0, 3.0, 5.0, 3.0])),
            ("w", f32b(&[2.0, 4.0])),
            ("b", f32b(&[0.5, -0.5])),
        ],
    );
    c.run_default()
        .expect("layernorm->mean: backward chain phải Ok");
    close32(
        "ln->mean grad_x",
        &c.grad_f32("x"),
        &[-0.09375, 0.09375, -0.09375, 0.09375],
    );
    close32("ln->mean grad_w", &c.grad_f32("w"), &[0.0, 0.0]);
    close32("ln->mean grad_b", &c.grad_f32("b"), &[0.5, 0.5]);
}

/// embedding -> mean: idx = [[0,1],[0,0]] (chỉ số 0 lặp ba lần), weight 3x2, out 2x4 có 8 phần tử,
/// dy = 1/8. grad_weight[0] = 3·(1/8) = [0.375, 0.375]; grad_weight[1] = [0.125, 0.125];
/// grad_weight[2] = [0, 0]. Idx là toán hạng phụ: grad bằng 0.
fn case_chain_embedding_mean() {
    let specs = [
        ts("idx", I32, &[2, 2], 0, 1),
        ts("weight", F32, &[3, 2], 0, 1),
        ts("out", F32, &[2, 4], 1, 2),
        ts("m", F32, &[], 2, 2),
    ];
    let mut ops = Ops::default();
    ops.embeddings.push(EmbeddingCallSpec {
        id: "emb1".to_string(),
        op_index: 1,
        idx: opnd!(EmbeddingOperandSpec, "idx", 2, 2, 2, 4),
        weight: opnd!(EmbeddingOperandSpec, "weight", 3, 2, 2, 4),
        out: opnd!(EmbeddingOperandSpec, "out", 2, 4, 4, 4),
    });
    ops.reduces.push(ReduceCallSpec {
        id: "rd3".to_string(),
        op_index: 2,
        kind: ReduceKind::Mean,
        x: opnd!(ReduceOperandSpec, "out", 2, 4, 4, 4),
        out: opnd!(ReduceOperandSpec, "m", 1, 1, 1, 4),
    });
    let mut c = plan_chain(
        &specs,
        &ops,
        "m",
        &[
            ("idx", i32b(&[0, 1, 0, 0])),
            ("weight", f32b(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        ],
    );
    c.run_default()
        .expect("embedding->mean: backward chain phải Ok");
    close32(
        "emb->mean grad_weight",
        &c.grad_f32("weight"),
        &[0.375, 0.375, 0.125, 0.125, 0.0, 0.0],
    );
    all_zero("emb->mean idx", c.grad_bytes("idx"));
}

/// chuỗi embedding -> matmul -> cross_entropy qua planner rồi backward. idx, target là
/// i64 [3] = [0,1,2]; w f32 [3,2] = [[1,2],[3,4],[5,6]]; m f32 [2,3] = [[1,2,3],[4,5,6]]; loss là
/// trung bình CE. Kỳ vọng tính tay (cùng số với ca chương trình trong tests/run.rs):
/// h = w @ m = [[9,12,15],[19,26,33],[29,40,51]]; loss = 4.3506249;
/// grad_w = [[0.6493248, 0.6493248],[0.3330291, 0.3330291],[-0.0000056, -0.0000056]];
/// grad_m = [[-0.3325473, -0.9832896, 1.3158368],[-0.6650951, -1.3005422, 1.9656373]].
/// run_backward_chain không chạy forward nên ca này ghi sẵn e = w và h vào arena forward;
/// mọi tensor sống đến op 3 để backward đọc được (không dùng lại chỗ của idx, e).
/// idx và target là toán hạng phụ: grad bằng 0. Dung sai f32 (close32).
fn case_chain_embedding_matmul_cross_entropy() {
    let specs = [
        ts("idx", I64, &[3], 0, 3),
        ts("weight", F32, &[3, 2], 0, 3),
        ts("e", F32, &[3, 2], 1, 3),
        ts("m", F32, &[2, 3], 0, 3),
        ts("h", F32, &[3, 3], 2, 3),
        ts("target", I64, &[3], 0, 3),
        ts("l", F32, &[], 3, 3),
    ];
    let mut ops = Ops::default();
    ops.embeddings.push(EmbeddingCallSpec {
        id: "emb1".to_string(),
        op_index: 1,
        idx: opnd!(EmbeddingOperandSpec, "idx", 3, 1, 1, 8),
        weight: opnd!(EmbeddingOperandSpec, "weight", 3, 2, 2, 4),
        out: opnd!(EmbeddingOperandSpec, "e", 3, 2, 2, 4),
    });
    ops.matmuls.push(MatmulCallSpec {
        id: "mm1".to_string(),
        op_index: 2,
        a: opnd!(MatmulOperandSpec, "e", 3, 2, 2, 4),
        b: opnd!(MatmulOperandSpec, "m", 2, 3, 3, 4),
        out: opnd!(MatmulOperandSpec, "h", 3, 3, 3, 4),
    });
    ops.cross_entropies.push(CrossEntropyCallSpec {
        id: "ce1".to_string(),
        op_index: 3,
        logits: opnd!(CrossEntropyOperandSpec, "h", 3, 3, 3, 4),
        target: opnd!(CrossEntropyOperandSpec, "target", 3, 1, 1, 8),
        out: opnd!(CrossEntropyOperandSpec, "l", 1, 1, 1, 4),
    });
    let mut c = plan_chain(
        &specs,
        &ops,
        "l",
        &[
            ("idx", i64b(&[0, 1, 2])),
            ("weight", f32b(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            ("e", f32b(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            (
                "h",
                f32b(&[9.0, 12.0, 15.0, 19.0, 26.0, 33.0, 29.0, 40.0, 51.0]),
            ),
            ("m", f32b(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            ("target", i64b(&[0, 1, 2])),
        ],
    );
    c.run_default()
        .expect("embedding->matmul->cross_entropy: backward chain phải Ok");
    close32(
        "chain CE grad_weight",
        &c.grad_f32("weight"),
        &[
            0.6493248, 0.6493248, 0.3330291, 0.3330291, -0.0000056, -0.0000056,
        ],
    );
    close32(
        "chain CE grad_m",
        &c.grad_f32("m"),
        &[
            -0.3325473, -0.9832896, 1.3158368, -0.6650951, -1.3005422, 1.9656373,
        ],
    );
    all_zero("chain CE idx", c.grad_bytes("idx"));
    all_zero("chain CE target", c.grad_bytes("target"));
}

/// scale -> copy -> sum: y = 2.5·x, z = y, s = Σz. grad_s = 1 nên grad_z = 1, grad_x = 2.5.
fn case_chain_scale_copy_sum() {
    let specs = [
        ts("x", F32, &[2, 2], 0, 1),
        ts("y", F32, &[2, 2], 1, 2),
        ts("z", F32, &[2, 2], 2, 3),
        ts("s", F32, &[], 3, 3),
    ];
    let mut ops = Ops::default();
    ops.scalars.push(ScaleAxpyCallSpec {
        id: "sc1".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.5,
        x: opnd!(ScalarOperandSpec, "x", 2, 2, 2, 4),
        y_or_out: opnd!(ScalarOperandSpec, "y", 2, 2, 2, 4),
    });
    ops.copies.push(CopyCallSpec {
        id: "cp1".to_string(),
        op_index: 2,
        src: opnd!(CopyOperandSpec, "y", 2, 2, 2, 4),
        out: opnd!(CopyOperandSpec, "z", 2, 2, 2, 4),
    });
    ops.reduces.push(ReduceCallSpec {
        id: "rd4".to_string(),
        op_index: 3,
        kind: ReduceKind::Sum,
        x: opnd!(ReduceOperandSpec, "z", 2, 2, 2, 4),
        out: opnd!(ReduceOperandSpec, "s", 1, 1, 1, 4),
    });
    let mut c = plan_chain(&specs, &ops, "s", &[("x", f32b(&[1.0, 2.0, 3.0, 4.0]))]);
    c.run_default()
        .expect("scale->copy->sum: backward chain phải Ok");
    close32(
        "scale->copy->sum grad_x",
        &c.grad_f32("x"),
        &[2.5, 2.5, 2.5, 2.5],
    );
}

// ---------------------------------------------------------------------------
// Mục 3: cộng dồn.

/// dense_attn với q = k = v = X, X0 = [1,1], X1 = [3,-1], scale = 0.5, không causal.
/// Điểm 0.5·<X0,X0> = 0.5·<X0,X1> = 1 nên P = [0.5, 0.5]. G0 = [1, 0], dP = [X0[0], X1[0]] = [1, 3].
/// dS = [-0.5, 0.5]. dQ0 = [0.5, -0.5], dK0 = [-0.25, -0.25], dK1 = [0.25, 0.25], dV0 = dV1 = [0.5, 0].
/// Tổng theo tensor X: X0 = dQ0 + dK0 + dV0 = [0.75, -0.75]; X1 = dK1 + dV1 = [0.75, 0.25].
/// Bit: (g_q + g_k) + g_v từ ba đóng góp tính riêng.
fn case_accum_dense_attn_qkv() {
    let specs = [ts("x", F32, &[2, 2], 0, 1), ts("out", F32, &[2, 2], 1, 1)];
    let mut ops = Ops::default();
    ops.dense_attns.push(DenseAttnCallSpec {
        id: "da1".to_string(),
        op_index: 1,
        q: opnd!(DenseAttnOperandSpec, "x", 2, 2, 2, 4),
        k: opnd!(DenseAttnOperandSpec, "x", 2, 2, 2, 4),
        v: opnd!(DenseAttnOperandSpec, "x", 2, 2, 2, 4),
        out: opnd!(DenseAttnOperandSpec, "out", 2, 2, 2, 4),
        scale: 0.5,
        is_causal: false,
    });
    let xb = f32b(&[1.0, 1.0, 3.0, -1.0]);
    let mut c = plan_chain(&specs, &ops, "out", &[("x", xb.clone())]);
    c.run_default().expect("q=k=v: backward chain phải Ok");
    close32("q=k=v grad_x", &c.grad_f32("x"), &[0.75, -0.75, 0.75, 0.25]);

    let mut gq = Buf::new(16, 0);
    let mut gk = Buf::new(16, 0);
    let mut gv = Buf::new(16, 0);
    let mut sd = seed32(4);
    let mut q1 = Buf::from_bytes(&xb);
    let mut k1 = Buf::from_bytes(&xb);
    let mut v1 = Buf::from_bytes(&xb);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgq = desc(&mut gq, F32, &[2, 2]);
    let dgk = desc(&mut gk, F32, &[2, 2]);
    let dgv = desc(&mut gv, F32, &[2, 2]);
    let dsd = desc(&mut sd, F32, &[2, 2]);
    let dq = desc(&mut q1, F32, &[2, 2]);
    let dk = desc(&mut k1, F32, &[2, 2]);
    let dv = desc(&mut v1, F32, &[2, 2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau; ba đầu vào là ba bản sao cùng dữ liệu X.
    let res = unsafe {
        dispatch_dense_attention_backward_checked(
            &dgq,
            &dgk,
            &dgv,
            &dsd,
            &dq,
            &dk,
            &dv,
            0.5,
            0,
            &[],
            wp,
            WS_BYTES,
        )
    };
    res.expect("dense_attn q=k=v trực tiếp phải Ok");
    let (a, b, d) = (rf32(gq.bytes()), rf32(gk.bytes()), rf32(gv.bytes()));
    let summed: Vec<u8> = (0..4)
        .flat_map(|i| ((a[i] + b[i]) + d[i]).to_ne_bytes())
        .collect();
    same_bits("q=k=v grad_x", &summed, c.grad_bytes("x"));
}

/// Chuỗi layernorm với weight và bias là cùng một tensor W (x như ca layernorm).
fn ln_shared_chain() -> Chain {
    let specs = [
        ts("x", F32, &[2, 2], 0, 1),
        ts("w", F32, &[1, 2], 0, 1),
        ts("y", F32, &[2, 2], 1, 1),
    ];
    let mut ops = Ops::default();
    ops.norms.push(NormCallSpec {
        id: "ln1".to_string(),
        op_index: 1,
        kind: NormKind::LayerNorm,
        eps: 3.0,
        x: opnd!(NormOperandSpec, "x", 2, 2, 2, 4),
        weight: opnd!(NormOperandSpec, "w", 1, 2, 2, 4),
        out: opnd!(NormOperandSpec, "y", 2, 2, 2, 4),
        bias: Some(opnd!(NormOperandSpec, "w", 1, 2, 2, 4)),
    });
    plan_chain(
        &specs,
        &ops,
        "y",
        &[("x", f32b(&[1.0, 3.0, 5.0, 3.0])), ("w", f32b(&[2.0, 4.0]))],
    )
}

/// layernorm với weight = bias = W = [2, 4], seed y[0,0]. grad_x = [0.375, -0.375, 0, 0].
/// grad_W = dγ + dβ = [-0.5 + 1, 0 + 0] = [0.5, 0]. Bit: fl(dγ + dβ) từ hai lời gọi riêng.
fn case_accum_layernorm_w_eq_b() {
    let mut c = ln_shared_chain();
    c.run_default()
        .expect("layernorm w=b: backward chain phải Ok");
    close32(
        "ln w=b grad_x",
        &c.grad_f32("x"),
        &[0.375, -0.375, 0.0, 0.0],
    );
    close32("ln w=b grad_W", &c.grad_f32("w"), &[0.5, 0.0]);

    let xb = f32b(&[1.0, 3.0, 5.0, 3.0]);
    let wb = f32b(&[2.0, 4.0]);
    let mut gx = Buf::new(16, 0);
    let mut gw = Buf::new(8, 0);
    let mut gb = Buf::new(8, 0);
    let mut sd = seed32(4);
    let mut xbuf = Buf::from_bytes(&xb);
    let mut w1 = Buf::from_bytes(&wb);
    let mut b1 = Buf::from_bytes(&wb);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dgx = desc(&mut gx, F32, &[2, 2]);
    let dgw = desc(&mut gw, F32, &[2]);
    let dgb = desc(&mut gb, F32, &[2]);
    let dsd = desc(&mut sd, F32, &[2, 2]);
    let dx = desc(&mut xbuf, F32, &[2, 2]);
    let dw = desc(&mut w1, F32, &[2]);
    let db = desc(&mut b1, F32, &[2]);
    // SAFETY: các bộ đệm sống suốt lời gọi, rời nhau; weight và bias là hai bản sao cùng W.
    let res = unsafe {
        dispatch_layernorm_backward_checked(
            &dgx,
            &dgw,
            &dgb,
            &dsd,
            &dx,
            &dw,
            &db,
            3.0,
            &[],
            wp,
            WS_BYTES,
        )
    };
    res.expect("layernorm w=b trực tiếp phải Ok");
    let (gwv, gbv) = (rf32(gw.bytes()), rf32(gb.bytes()));
    let shared: Vec<u8> = (0..2)
        .flat_map(|i| (gwv[i] + gbv[i]).to_ne_bytes())
        .collect();
    same_bits("ln w=b grad_x", gx.bytes(), c.grad_bytes("x"));
    same_bits("ln w=b grad_W", &shared, c.grad_bytes("w"));
}

/// x dùng ở hai op: y = 2·x (scale), z = x·y (mul), s = Σz = 2·Σx². grad_x = 4·x.
/// x = [1, -2, 0.5, 3] nên grad_x = [4, -8, 2, 12].
/// run_backward_chain không chạy forward, nên backward của mul đọc y từ arena forward: ca này
/// ghi sẵn y = 2·x = [2, -4, 1, 6] (giá trị forward của y). Không ghi thì đóng góp của mul vào
/// grad_x bằng 0 và kết quả sai thành 2·x.
/// Trace: grad_z = 1. mul cho grad_x đóng góp grad_z·y = y = 2x và grad_y đóng góp grad_z·x = x.
/// scale cho grad_x đóng góp 2·grad_y = 2x. Tổng: 2x + 2x = 4x.
fn case_accum_x_two_ops() {
    let specs = [
        ts("x", F32, &[2, 2], 0, 2),
        ts("y", F32, &[2, 2], 1, 2),
        ts("z", F32, &[2, 2], 2, 3),
        ts("s", F32, &[], 3, 3),
    ];
    let mut ops = Ops::default();
    ops.scalars.push(ScaleAxpyCallSpec {
        id: "sc2".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.0,
        x: opnd!(ScalarOperandSpec, "x", 2, 2, 2, 4),
        y_or_out: opnd!(ScalarOperandSpec, "y", 2, 2, 2, 4),
    });
    ops.binaries.push(BinaryCallSpec {
        id: "mul2".to_string(),
        op_index: 2,
        op: BinaryOpKind::Mul,
        a: opnd!(BinaryOperandSpec, "x", 2, 2, 2, 4),
        b: opnd!(BinaryOperandSpec, "y", 2, 2, 2, 4),
        out: opnd!(BinaryOperandSpec, "z", 2, 2, 2, 4),
    });
    ops.reduces.push(ReduceCallSpec {
        id: "rd5".to_string(),
        op_index: 3,
        kind: ReduceKind::Sum,
        x: opnd!(ReduceOperandSpec, "z", 2, 2, 2, 4),
        out: opnd!(ReduceOperandSpec, "s", 1, 1, 1, 4),
    });
    let mut c = plan_chain(
        &specs,
        &ops,
        "s",
        &[
            ("x", f32b(&[1.0, -2.0, 0.5, 3.0])),
            ("y", f32b(&[2.0, -4.0, 1.0, 6.0])),
        ],
    );
    c.run_default().expect("x hai op: backward chain phải Ok");
    close32("x hai op grad_x", &c.grad_f32("x"), &[4.0, -8.0, 2.0, 12.0]);
}

/// Cùng chuỗi x hai op, tiền kiểm một lần rồi chạy hai lần. Lần hai đổi x trong arena
/// forward (y giữ nguyên): grad_x = y + 2·x = [2,-4,1,6] + [4,2,2,2] = [6,-2,3,8], tức
/// chuỗi đã tiền kiểm đọc dữ liệu hiện tại và xóa grad cũ trước khi cộng.
fn case_prepared_chain_runs_again() {
    let specs = [
        ts("x", F32, &[2, 2], 0, 2),
        ts("y", F32, &[2, 2], 1, 2),
        ts("z", F32, &[2, 2], 2, 3),
        ts("s", F32, &[], 3, 3),
    ];
    let mut ops = Ops::default();
    ops.scalars.push(ScaleAxpyCallSpec {
        id: "sc2".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.0,
        x: opnd!(ScalarOperandSpec, "x", 2, 2, 2, 4),
        y_or_out: opnd!(ScalarOperandSpec, "y", 2, 2, 2, 4),
    });
    ops.binaries.push(BinaryCallSpec {
        id: "mul2".to_string(),
        op_index: 2,
        op: BinaryOpKind::Mul,
        a: opnd!(BinaryOperandSpec, "x", 2, 2, 2, 4),
        b: opnd!(BinaryOperandSpec, "y", 2, 2, 2, 4),
        out: opnd!(BinaryOperandSpec, "z", 2, 2, 2, 4),
    });
    ops.reduces.push(ReduceCallSpec {
        id: "rd5".to_string(),
        op_index: 3,
        kind: ReduceKind::Sum,
        x: opnd!(ReduceOperandSpec, "z", 2, 2, 2, 4),
        out: opnd!(ReduceOperandSpec, "s", 1, 1, 1, 4),
    });
    let mut c = plan_chain(
        &specs,
        &ops,
        "s",
        &[
            ("x", f32b(&[1.0, -2.0, 0.5, 3.0])),
            ("y", f32b(&[2.0, -4.0, 1.0, 6.0])),
        ],
    );
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let forbidden = [(c.fwd.addr(), c.fwd.len), (c.grad.addr(), c.grad.len)];
    let fp = c.fwd.ptr();
    let gp = c.grad.ptr();
    let x_off = tensor_off(&c.plan, "x");
    // SAFETY: như `Chain::run`; plan, đồ thị và binding sống hết đời `chain`, hai arena và
    // ws không đổi địa chỉ giữa hai lượt.
    let chain = unsafe {
        BackwardChain::new(
            &c.plan,
            &c.graph,
            &c.backward,
            &c.names,
            &c.bindings,
            &c.gbindings,
            fp,
            gp,
            c.seed,
            1.0,
        )
    }
    .expect("tiền kiểm chuỗi phải Ok");
    // SAFETY: cùng điều kiện.
    unsafe { chain.run(&forbidden, wp, WS_BYTES) }.expect("lượt một phải Ok");
    let first = c.grad.bytes().to_vec();
    let grad_x = c.index("x");
    let (at, len) = (c.grad_off[grad_x], c.grad_len[grad_x]);
    close32(
        "lượt một grad_x",
        &rf32(&first[at..at + len]),
        &[4.0, -8.0, 2.0, 12.0],
    );
    c.fwd.bytes_mut()[x_off..x_off + 16].copy_from_slice(&f32b(&[2.0, 1.0, 1.0, 1.0]));
    // SAFETY: cùng điều kiện.
    unsafe { chain.run(&forbidden, wp, WS_BYTES) }.expect("lượt hai phải Ok");
    close32("lượt hai grad_x", &c.grad_f32("x"), &[6.0, -2.0, 3.0, 8.0]);
}

// ---------------------------------------------------------------------------
// Mục 4: tiền kiểm workspace.

/// Chuỗi layernorm w=b (có cộng dồn nên cần vùng tạm). Đủ `needed` byte thì chạy đúng; thiếu
/// 1 byte thì `WorkspaceTooSmall` với `needed` đúng bằng giá trị này và arena grad còn nguyên 0xFF.
fn case_workspace_needed_and_short() {
    let mut c = ln_shared_chain();
    let needed = c.needed().expect("backward_chain_workspace phải Ok");
    assert!(
        needed > 0,
        "chuỗi có cộng dồn phải cần workspace, được {needed}"
    );

    let mut ok_ws = Buf::new(needed, 0);
    c.run(&mut ok_ws, needed)
        .expect("đủ needed byte thì run_backward_chain phải Ok");
    close32("ws đủ grad_x", &c.grad_f32("x"), &[0.375, -0.375, 0.0, 0.0]);
    close32("ws đủ grad_W", &c.grad_f32("w"), &[0.5, 0.0]);

    c.grad.bytes_mut().fill(0xFF);
    let mut short_ws = Buf::new(needed, 0);
    match c.run(&mut short_ws, needed - 1) {
        Err(DispatchError::WorkspaceTooSmall { needed: got, .. }) => {
            assert_eq!(
                got, needed,
                "WorkspaceTooSmall.needed phải đúng dung lượng cần"
            );
        }
        other => panic!("kỳ vọng WorkspaceTooSmall khi thiếu 1 byte, được {other:?}"),
    }
    assert!(
        c.grad.bytes().iter().all(|b| *b == 0xFF),
        "thiếu workspace không được chạm arena grad"
    );
}

// ---------------------------------------------------------------------------
// Mục 5: cast giữ dtype nguồn ở grad.

/// f32 -> bf16 -> f32 rồi sum. grad_s = 1, grad_z = 1 (f32), grad_y = cast(1) = 1.0 bf16
/// (bit 0x3F80), grad_x = cast(1) = 1.0 f32. Đầu vào 1 + 2^-10 làm tròn về 1.0 ở bf16 nhưng
/// không ảnh hưởng grad vì backward chỉ cast gradient.
fn case_cast_bf16_roundtrip_sum() {
    let specs = [
        ts("x", F32, &[2, 2], 0, 1),
        ts("y", BF16, &[2, 2], 1, 2),
        ts("z", F32, &[2, 2], 2, 3),
        ts("s", F32, &[], 3, 3),
    ];
    let mut ops = Ops::default();
    ops.casts.push(CastCallSpec {
        id: "c1".to_string(),
        op_index: 1,
        x: opnd!(CastOperandSpec, "x", 2, 2, 2, 4),
        out: opnd!(CastOperandSpec, "y", 2, 2, 2, 2),
    });
    ops.casts.push(CastCallSpec {
        id: "c2".to_string(),
        op_index: 2,
        x: opnd!(CastOperandSpec, "y", 2, 2, 2, 2),
        out: opnd!(CastOperandSpec, "z", 2, 2, 2, 4),
    });
    ops.reduces.push(ReduceCallSpec {
        id: "rd6".to_string(),
        op_index: 3,
        kind: ReduceKind::Sum,
        x: opnd!(ReduceOperandSpec, "z", 2, 2, 2, 4),
        out: opnd!(ReduceOperandSpec, "s", 1, 1, 1, 4),
    });
    let mut c = plan_chain(
        &specs,
        &ops,
        "s",
        &[("x", f32b(&[1.0 + f32::EPSILON * 8192.0, 3.0, -0.5, 0.25]))],
    );
    c.run_default()
        .expect("cast bf16 roundtrip: backward chain phải Ok");
    let gy = c.grad_bytes("y");
    assert_eq!(gy.len(), 8, "grad_y phải là bf16: 4 phần tử x 2 byte");
    assert_eq!(
        ru16(gy),
        vec![0x3F80u16; 4],
        "grad_y bf16 phải là 1.0 từng bit"
    );
    close32("cast bf16 grad_z", &c.grad_f32("z"), &[1.0, 1.0, 1.0, 1.0]);
    close32(
        "cast bf16 grad_x (f32)",
        &c.grad_f32("x"),
        &[1.0, 1.0, 1.0, 1.0],
    );
}

/// f32 -> f64 rồi sum. grad_s = 1 (f64), grad_y = 1.0 f64 (bit 0x3FF0...), grad_x (f32) = 1.0.
fn case_cast_f64_sum() {
    let specs = [
        ts("x", F32, &[2, 2], 0, 1),
        ts("y", F64, &[2, 2], 1, 2),
        ts("s", F64, &[], 2, 2),
    ];
    let mut ops = Ops::default();
    ops.casts.push(CastCallSpec {
        id: "c3".to_string(),
        op_index: 1,
        x: opnd!(CastOperandSpec, "x", 2, 2, 2, 4),
        out: opnd!(CastOperandSpec, "y", 2, 2, 2, 8),
    });
    ops.reduces.push(ReduceCallSpec {
        id: "rd7".to_string(),
        op_index: 2,
        kind: ReduceKind::Sum,
        x: opnd!(ReduceOperandSpec, "y", 2, 2, 2, 8),
        out: opnd!(ReduceOperandSpec, "s", 1, 1, 1, 8),
    });
    let mut c = plan_chain(&specs, &ops, "s", &[("x", f32b(&[1.5, -2.0, 0.25, 3.0]))]);
    c.run_default()
        .expect("cast f64 sum: backward chain phải Ok");
    close64(
        "cast f64 grad_y",
        &rf64(c.grad_bytes("y")),
        &[1.0, 1.0, 1.0, 1.0],
    );
    close32(
        "cast f64 grad_x (f32)",
        &c.grad_f32("x"),
        &[1.0, 1.0, 1.0, 1.0],
    );
}

// ---------------------------------------------------------------------------
// Mục 6: Opaque tới runner qua đồ thị dựng tay.

/// Opaque nằm trên đường tới loss. `build_backward` từ chối op này nên bước backward được dựng
/// tay với `op = Opaque`. `verify_backward_order` qua được (index 0, out tồn tại, không có
/// đóng góp). Runner phải trả `BackwardUnsupported` trước khi chạm arena grad hay forward.
fn case_opaque_backward_unsupported() {
    let mut g = Graph::new();
    let x = g.leaf();
    let y = g.push(ForwardOp::Opaque {
        kind: "minimum",
        inputs: [Some(x), None, None],
    });
    let forward_index = g.producer(y).expect("y phải có op sinh ra");
    let backward = BackwardGraph {
        steps: vec![BackwardStep {
            index: 0,
            out: y,
            forward_index,
            op: ForwardOp::Opaque {
                kind: "minimum",
                inputs: [Some(x), None, None],
            },
            contributions: [None, None, None],
        }],
        contributions: Vec::new(),
        leaves_in_order: Vec::new(),
    };
    let specs = [ts("x", F32, &[2, 2], 0, 1), ts("y", F32, &[2, 2], 1, 1)];
    let plan = plan_only(&specs);
    let names = vec!["x".to_string(), "y".to_string()];
    let mut c = Chain::assemble(
        plan,
        g,
        backward,
        names,
        &specs,
        "y",
        &[("x", f32b(&[1.0, 2.0, 3.0, 4.0]))],
    );
    let fwd_before = c.fwd.bytes().to_vec();
    let grad_before = c.grad.bytes().to_vec();
    match c.run_default() {
        Err(DispatchError::BackwardUnsupported { .. }) => {}
        other => panic!("kỳ vọng BackwardUnsupported với Opaque, được {other:?}"),
    }
    assert!(
        c.grad.bytes() == grad_before.as_slice(),
        "Opaque không được chạm arena grad"
    );
    assert!(
        c.fwd.bytes() == fwd_before.as_slice(),
        "Opaque không được chạm arena forward"
    );
}

// ---------------------------------------------------------------------------
// Mục 7: cộng dồn tại chỗ bằng axpy. Vùng tạm đo đúng byte, trùng bit với
// tham chiếu dựng tay theo đường Ref và Fast, và số nguyên. Không dùng dung sai: so khớp bit
// hoặc khớp số nguyên.

/// Mẫu bit của 1.0 theo dtype (f32, bf16, f16).
fn one_bytes(code: i32) -> Vec<u8> {
    match code {
        F32 => 1.0f32.to_ne_bytes().to_vec(),
        BF16 => 0x3F80u16.to_ne_bytes().to_vec(),
        F16 => 0x3C00u16.to_ne_bytes().to_vec(),
        other => panic!("dtype lạ cho seed 1.0: {other}"),
    }
}

/// `n` phần tử 1.0 theo dtype `code`.
fn ones(code: i32, n: usize) -> Buf {
    let one = one_bytes(code);
    let mut b = Buf::new(one.len() * n, 0);
    for chunk in b.bytes_mut().chunks_exact_mut(one.len()) {
        chunk.copy_from_slice(&one);
    }
    b
}

fn u16b(v: &[u16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

/// Mẫu bit (mở rộng bằng 0) của phần tử `i` theo dtype `code`.
fn bits_at(b: &[u8], code: i32, i: usize) -> u64 {
    let e = elem_size(code);
    let mut raw = [0u8; 8];
    raw[..e].copy_from_slice(&b[i * e..(i + 1) * e]);
    u64::from_ne_bytes(raw)
}

fn kpath(fast: bool) -> KernelPath {
    if fast {
        KernelPath::Fast
    } else {
        KernelPath::Ref
    }
}

/// Dữ liệu (x, w, v) của ca cộng dồn. Với g = 1 đóng góp của x là w và v. Cặp (0.1, 0.2) làm
/// tròn; (-0.0, -0.0) giữ dấu; (1, 2^-12) làm tròn về 1 ở bf16/f16 (f32 giữ nguyên);
/// (0.1, -0.1) triệt tiêu về +0.
fn accum_data(code: i32) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    match code {
        F32 => (
            f32b(&[1.0, -2.0, 0.5, 0.25]),
            f32b(&[0.1, -0.0, 1.0, 0.1]),
            f32b(&[0.2, -0.0, 1.0 / 4096.0, -0.1]),
        ),
        BF16 => (
            u16b(&[0x3F80, 0xC000, 0x3F00, 0x3E80]),
            u16b(&[0x3DCD, 0x8000, 0x3F80, 0x3DCD]),
            u16b(&[0x3E4D, 0x8000, 0x3980, 0xBDCD]),
        ),
        F16 => (
            u16b(&[0x3C00, 0xC000, 0x3800, 0x3400]),
            u16b(&[0x2E66, 0x8000, 0x3C00, 0x2E66]),
            u16b(&[0x3266, 0x8000, 0x0C00, 0xAE66]),
        ),
        other => panic!("dtype lạ cho ca cộng dồn: {other}"),
    }
}

/// Chuỗi `u = x·w + x·v`, rồi sum về scalar s với seed f32. Dtype nửa cast u sang f32 trước
/// khi sum (seed chỉ đặt ở f32, ca cast cũ đã kiểm); f32 sum trực tiếp trên u.
/// x nhận hai đóng góp từ hai phép nhân, và hai đóng góp này được cộng dồn tại chỗ.
fn accum_chain(code: i32, fast: bool) -> Chain {
    let half = code != F32;
    let e = elem_size(code);
    let shape = [2i64, 2];
    let (xb, wb, vb) = accum_data(code);
    let mut specs = vec![
        ts("x", code, &shape, 0, 2),
        ts("w", code, &shape, 0, 1),
        ts("v", code, &shape, 0, 2),
        ts("y", code, &shape, 1, 3),
        ts("z", code, &shape, 2, 3),
        ts("u", code, &shape, 3, 4),
    ];
    let mut ops = Ops::default();
    ops.binaries.push(BinaryCallSpec {
        id: "mxw".to_string(),
        op_index: 1,
        op: BinaryOpKind::Mul,
        a: opnd!(BinaryOperandSpec, "x", 2, 2, 2, e as _),
        b: opnd!(BinaryOperandSpec, "w", 2, 2, 2, e as _),
        out: opnd!(BinaryOperandSpec, "y", 2, 2, 2, e as _),
    });
    ops.binaries.push(BinaryCallSpec {
        id: "mxv".to_string(),
        op_index: 2,
        op: BinaryOpKind::Mul,
        a: opnd!(BinaryOperandSpec, "x", 2, 2, 2, e as _),
        b: opnd!(BinaryOperandSpec, "v", 2, 2, 2, e as _),
        out: opnd!(BinaryOperandSpec, "z", 2, 2, 2, e as _),
    });
    ops.binaries.push(BinaryCallSpec {
        id: "yz".to_string(),
        op_index: 3,
        op: BinaryOpKind::Add,
        a: opnd!(BinaryOperandSpec, "y", 2, 2, 2, e as _),
        b: opnd!(BinaryOperandSpec, "z", 2, 2, 2, e as _),
        out: opnd!(BinaryOperandSpec, "u", 2, 2, 2, e as _),
    });
    if half {
        specs.push(ts("t", F32, &shape, 4, 5));
        specs.push(ts("s", F32, &[], 5, 5));
        ops.casts.push(CastCallSpec {
            id: "cu".to_string(),
            op_index: 4,
            x: opnd!(CastOperandSpec, "u", 2, 2, 2, e as _),
            out: opnd!(CastOperandSpec, "t", 2, 2, 2, 4),
        });
        ops.reduces.push(ReduceCallSpec {
            id: "st".to_string(),
            op_index: 5,
            kind: ReduceKind::Sum,
            x: opnd!(ReduceOperandSpec, "t", 2, 2, 2, 4),
            out: opnd!(ReduceOperandSpec, "s", 1, 1, 1, 4),
        });
    } else {
        specs.push(ts("s", F32, &[], 4, 4));
        ops.reduces.push(ReduceCallSpec {
            id: "su".to_string(),
            op_index: 4,
            kind: ReduceKind::Sum,
            x: opnd!(ReduceOperandSpec, "u", 2, 2, 2, 4),
            out: opnd!(ReduceOperandSpec, "s", 1, 1, 1, 4),
        });
    }
    plan_chain_on(fast, &specs, &ops, "s", &[("x", xb), ("w", wb), ("v", vb)])
}

/// Trùng bit với tham chiếu dựng tay. Với g = 1 ở mọi phần tử, đóng góp của x là g·w (bước
/// y = x·w) và g·v (bước z = x·v). Tham chiếu tính mỗi đóng góp bằng kernel mul backward vào
/// buffer riêng, rồi cộng bằng `dispatch_add_checked` cùng đường với chuỗi.
/// Ngoài so bit, kiểm: phần tử 1 là -0.0 giữ dấu, phần tử 2 là 1 + 2^-12 (f32 giữ nguyên,
/// bf16/f16 làm tròn về 1.0), phần tử 3 triệt tiêu về +0.
fn accum_bitwise(code: i32, fast: bool) {
    let n = 4usize;
    let e = elem_size(code);
    let shape = [2i64, 2];
    let (xb, wb, vb) = accum_data(code);
    let mut c = accum_chain(code, fast);
    c.run_default().expect("cộng dồn: backward chain phải Ok");

    let mut xbuf = Buf::from_bytes(&xb);
    let mut wbuf = Buf::from_bytes(&wb);
    let mut vbuf = Buf::from_bytes(&vb);
    let mut gone = ones(code, n);
    let mut gxw = Buf::new(n * e, 0);
    let mut gw = Buf::new(n * e, 0);
    let mut gxv = Buf::new(n * e, 0);
    let mut gv = Buf::new(n * e, 0);
    let mut out = Buf::new(n * e, 0);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let dx = desc(&mut xbuf, code, &shape);
    let dw = desc(&mut wbuf, code, &shape);
    let dv = desc(&mut vbuf, code, &shape);
    let dg = desc(&mut gone, code, &shape);
    let dgxw = desc(&mut gxw, code, &shape);
    let dgw = desc(&mut gw, code, &shape);
    let dgxv = desc(&mut gxv, code, &shape);
    let dgv = desc(&mut gv, code, &shape);
    let dout = desc(&mut out, code, &shape);
    // SAFETY: mọi buffer sống tới hết hàm và rời nhau (đầu ra không giao đầu vào); ws có
    // WS_BYTES byte căn 64.
    let r1 =
        unsafe { dispatch_mul_backward_checked(&dgxw, &dgw, &dg, &dx, &dw, &[], wp, WS_BYTES) };
    r1.expect("mul backward x·w phải Ok");
    // SAFETY: như trên; đầu ra gxv và gv là buffer riêng, không giao đầu vào.
    let r2 =
        unsafe { dispatch_mul_backward_checked(&dgxv, &dgv, &dg, &dx, &dv, &[], wp, WS_BYTES) };
    r2.expect("mul backward x·v phải Ok");
    // SAFETY: như trên; add không dùng workspace.
    let r3 = unsafe {
        dispatch_add_checked(
            &dout,
            &dgxw,
            &dgxv,
            kpath(fast),
            &[],
            std::ptr::null_mut(),
            0,
        )
    };
    r3.expect("add tham chiếu phải Ok");

    same_bits("cộng dồn grad_x", out.bytes(), c.grad_bytes("x"));
    same_bits("cộng dồn grad_w", gw.bytes(), c.grad_bytes("w"));
    same_bits("cộng dồn grad_v", gv.bytes(), c.grad_bytes("v"));

    let got = c.grad_bytes("x");
    let one_plus: u64 = match code {
        F32 => 0x3F80_0800,
        BF16 => 0x3F80,
        _ => 0x3C00,
    };
    assert!(
        got.iter().any(|b| *b != 0),
        "cộng dồn: grad_x không được toàn 0"
    );
    assert_eq!(
        bits_at(got, code, 1),
        0,
        "phần tử 1: kernel backward cộng từ +0 nên -0.0 thành +0"
    );
    assert_eq!(
        bits_at(got, code, 2),
        one_plus,
        "phần tử 2: 1 + 2^-12 làm tròn theo dtype"
    );
    assert_eq!(
        bits_at(got, code, 3),
        0,
        "phần tử 3: 0.1 + (-0.1) phải là +0"
    );
}

fn case_accum_bitwise_f32_ref() {
    accum_bitwise(F32, false);
}

fn case_accum_bitwise_f32_fast() {
    accum_bitwise(F32, true);
}

fn case_accum_bitwise_bf16_ref() {
    accum_bitwise(BF16, false);
}

fn case_accum_bitwise_bf16_fast() {
    accum_bitwise(BF16, true);
}

fn case_accum_bitwise_f16_ref() {
    accum_bitwise(F16, false);
}

fn case_accum_bitwise_f16_fast() {
    accum_bitwise(F16, true);
}

/// Vùng tạm của `y = x * x` (f32 [64, 64], seed ở y) hơn `a * b` cùng shape đúng một ô 16384
/// byte, vì x nhận hai đóng góp. `a * b` không cộng dồn nên vùng tạm chỉ là scratch kernel,
/// lấy từ `mll_mul_backward_workspace` gọi trực tiếp qua `kernels` (công khai).
fn case_ws_mul_square_one_slot() {
    let big = [64i64, 64];
    let specs_sq = [ts("x", F32, &big, 0, 1), ts("y", F32, &big, 1, 1)];
    let mut ops_sq = Ops::default();
    ops_sq.binaries.push(BinaryCallSpec {
        id: "wsq".to_string(),
        op_index: 1,
        op: BinaryOpKind::Mul,
        a: opnd!(BinaryOperandSpec, "x", 64, 64, 64, 4),
        b: opnd!(BinaryOperandSpec, "x", 64, 64, 64, 4),
        out: opnd!(BinaryOperandSpec, "y", 64, 64, 64, 4),
    });
    let mut sq = plan_chain(&specs_sq, &ops_sq, "y", &[]);
    let need_sq = sq.needed().expect("backward_chain_workspace x*x phải Ok");

    let specs_ab = [
        ts("a", F32, &big, 0, 1),
        ts("b", F32, &big, 0, 1),
        ts("y", F32, &big, 1, 1),
    ];
    let mut ops_ab = Ops::default();
    ops_ab.binaries.push(BinaryCallSpec {
        id: "wab".to_string(),
        op_index: 1,
        op: BinaryOpKind::Mul,
        a: opnd!(BinaryOperandSpec, "a", 64, 64, 64, 4),
        b: opnd!(BinaryOperandSpec, "b", 64, 64, 64, 4),
        out: opnd!(BinaryOperandSpec, "y", 64, 64, 64, 4),
    });
    let mut ab = plan_chain(&specs_ab, &ops_ab, "y", &[]);
    let need_ab = ab.needed().expect("backward_chain_workspace a*b phải Ok");

    assert_eq!(
        need_sq,
        need_ab + 16384,
        "x*x: đúng một ô 16384 byte (64·64·4, căn 64) hơn a*b cùng shape"
    );

    // Năm bộ đệm rời nhau, cùng dtype và shape như chuỗi; hàm workspace chỉ đọc dtype và shape.
    let mut p0 = Buf::new(64 * 64 * 4, 0);
    let mut p1 = Buf::new(64 * 64 * 4, 0);
    let mut p2 = Buf::new(64 * 64 * 4, 0);
    let mut p3 = Buf::new(64 * 64 * 4, 0);
    let mut p4 = Buf::new(64 * 64 * 4, 0);
    let d0 = desc(&mut p0, F32, &big);
    let d1 = desc(&mut p1, F32, &big);
    let d2 = desc(&mut p2, F32, &big);
    let d3 = desc(&mut p3, F32, &big);
    let d4 = desc(&mut p4, F32, &big);
    // SAFETY: mỗi descriptor trỏ tới bộ đệm riêng sống tới hết hàm; hàm workspace không ghi.
    let scratch =
        unsafe { mll_backend_cpu::kernels::mll_mul_backward_workspace(&d0, &d1, &d2, &d3, &d4) };
    assert_eq!(
        need_ab, scratch,
        "a*b không cộng dồn: vùng tạm phải chỉ là scratch kernel"
    );
}

/// dense attention với q = k = v (một tensor dùng ba lần) cần hai ô cộng dồn so với ba tensor
/// riêng (không cộng dồn, vùng tạm 0). Tensor 2x2 f32 = 16 byte, căn 64 thành ô 64 byte.
fn case_ws_dense_attn_qkv_two_slots() {
    let shape = [2i64, 2];
    let specs_same = [ts("x", F32, &shape, 0, 1), ts("out", F32, &shape, 1, 1)];
    let mut ops_same = Ops::default();
    ops_same.dense_attns.push(DenseAttnCallSpec {
        id: "wqkv".to_string(),
        op_index: 1,
        q: opnd!(DenseAttnOperandSpec, "x", 2, 2, 2, 4),
        k: opnd!(DenseAttnOperandSpec, "x", 2, 2, 2, 4),
        v: opnd!(DenseAttnOperandSpec, "x", 2, 2, 2, 4),
        out: opnd!(DenseAttnOperandSpec, "out", 2, 2, 2, 4),
        scale: 0.5,
        is_causal: false,
    });
    let mut same = plan_chain(&specs_same, &ops_same, "out", &[]);
    let need_same = same
        .needed()
        .expect("backward_chain_workspace q=k=v phải Ok");

    let specs_sep = [
        ts("q", F32, &shape, 0, 1),
        ts("k", F32, &shape, 0, 1),
        ts("v", F32, &shape, 0, 1),
        ts("out", F32, &shape, 1, 1),
    ];
    let mut ops_sep = Ops::default();
    ops_sep.dense_attns.push(DenseAttnCallSpec {
        id: "wsep".to_string(),
        op_index: 1,
        q: opnd!(DenseAttnOperandSpec, "q", 2, 2, 2, 4),
        k: opnd!(DenseAttnOperandSpec, "k", 2, 2, 2, 4),
        v: opnd!(DenseAttnOperandSpec, "v", 2, 2, 2, 4),
        out: opnd!(DenseAttnOperandSpec, "out", 2, 2, 2, 4),
        scale: 0.5,
        is_causal: false,
    });
    let mut sep = plan_chain(&specs_sep, &ops_sep, "out", &[]);
    let need_sep = sep
        .needed()
        .expect("backward_chain_workspace q, k, v riêng phải Ok");

    assert_eq!(
        need_same,
        need_sep + 2 * 64,
        "q = k = v: đúng hai ô 64 byte (16 byte căn 64) hơn ba tensor riêng"
    );
}

/// Số nguyên: `y = x * x` với seed i64 = 1 ở y[0] cho grad_x = [2·x0, 0, 0, 0]. Đích số nguyên
/// không qua axpy: cộng vào ô tổng bằng add rồi copy về grad.
fn case_int64_accumulation_is_typed_unsupported() {
    let shape = [2i64, 2];
    let specs = [ts("x", I64, &shape, 0, 1), ts("y", I64, &shape, 1, 1)];
    let mut ops = Ops::default();
    ops.binaries.push(BinaryCallSpec {
        id: "isq".to_string(),
        op_index: 1,
        op: BinaryOpKind::Mul,
        a: opnd!(BinaryOperandSpec, "x", 2, 2, 2, 8),
        b: opnd!(BinaryOperandSpec, "x", 2, 2, 2, 8),
        out: opnd!(BinaryOperandSpec, "y", 2, 2, 2, 8),
    });
    let mut c = plan_chain(&specs, &ops, "y", &[("x", i64b(&[3, -2, 5, 7]))]);
    let before = c.grad.bytes().to_vec();
    match c.run_default() {
        Err(DispatchError::BackwardUnsupported { op }) => {
            assert_eq!(op, "grad accumulation for dtype i64");
        }
        other => panic!("kỳ vọng BackwardUnsupported khi cộng dồn i64, được {other:?}"),
    }
    assert!(
        c.grad.bytes() == before.as_slice(),
        "chối cộng dồn i64 không được chạm arena grad"
    );
}

// ---------------------------------------------------------------------------
// Mục 8 (Phần A.3): matmul autocast qua planner. Forward chạy bằng `run_step` (ghi các bản
// copy và out vào arena), backward bằng `run_backward_chain`: Cast(a), Cast(b), Matmul2D trên bản
// copy, grad_out được cast về dtype của a vào ô tạm. Tham chiếu dựng tay: cast a, b, grad_out bằng
// `dispatch_cast_checked`, gọi `dispatch_matmul_backward_checked`, cast grad về f32. So khớp từng
// bit, và đối chiếu số tính tay. Không dung sai: mọi giá trị tính tay là số nhị phân hữu hạn.

/// a [2,3] và b [3,4] f32. Các giá trị 0.1, 0.3, -0.7, 0.2, 0.9, -0.35 không biểu diễn đúng ở
/// bf16 và f16; 1.5, -2.25, 0.4 (a) và phần còn lại của b là đối chứng.
const MM_A: [f32; 6] = [0.1, 0.3, -0.7, 1.5, -2.25, 0.4];
const MM_B: [f32; 12] = [
    0.2, -1.3, 0.55, 2.7, 0.9, -0.15, 1.1, 0.6, -0.35, 0.8, 1.7, -2.6,
];
/// grad_out [2,4] với seed 1.0 ở phần tử đầu (runner seed phần tử đầu của loss).
const MM_G: [f32; 8] = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];

/// Chuyển `src` (dtype `from`, shape `shape`) sang dtype `to` bằng `dispatch_cast_checked`.
fn cast_bytes(src: &[u8], shape: &[i64], from: i32, to: i32) -> Vec<u8> {
    let n = src.len() / elem_size(from);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let mut s = Buf::from_bytes(src);
    let mut d = Buf::new(n * elem_size(to), 0);
    let dd = desc(&mut d, to, shape);
    let ds = desc(&mut s, from, shape);
    // SAFETY: src, d và ws sống tới hết hàm và rời nhau; ws có WS_BYTES byte căn 64.
    let res = unsafe { dispatch_cast_checked(&dd, &ds, KernelPath::Ref, &[], wp, WS_BYTES) };
    res.expect("cast tham chiếu phải Ok");
    d.bytes().to_vec()
}

/// Kernel backward matmul trực tiếp trên bộ đệm đã đúng dtype `code`; trả (grad_a, grad_b).
fn matmul_kernel_ref(a: &[u8], b: &[u8], g: &[u8], code: i32) -> (Vec<u8>, Vec<u8>) {
    matmul_kernel_ref_dims(2, 3, 4, a, b, g, code)
}

/// Như `matmul_kernel_ref` cho [m,k] x [k,n] -> [m,n].
fn matmul_kernel_ref_dims(
    m: usize,
    k: usize,
    n: usize,
    a: &[u8],
    b: &[u8],
    g: &[u8],
    code: i32,
) -> (Vec<u8>, Vec<u8>) {
    let e = elem_size(code);
    let (mi, ki, ni) = (m as i64, k as i64, n as i64);
    let mut ws = Buf::new(WS_BYTES, 0);
    let wp = ws.ptr();
    let mut ab = Buf::from_bytes(a);
    let mut bb = Buf::from_bytes(b);
    let mut gout = Buf::from_bytes(g);
    let mut ga = Buf::new(m * k * e, 0);
    let mut gbg = Buf::new(k * n * e, 0);
    let dga = desc(&mut ga, code, &[mi, ki]);
    let dgb = desc(&mut gbg, code, &[ki, ni]);
    let dg = desc(&mut gout, code, &[mi, ni]);
    let da = desc(&mut ab, code, &[mi, ki]);
    let db = desc(&mut bb, code, &[ki, ni]);
    // SAFETY: mọi bộ đệm sống tới hết hàm và rời nhau (đầu ra không giao đầu vào); ws có WS_BYTES
    // byte căn 64.
    let res =
        unsafe { dispatch_matmul_backward_checked(&dga, &dgb, &dg, &da, &db, &[], wp, WS_BYTES) };
    res.expect("matmul backward tham chiếu phải Ok");
    (ga.bytes().to_vec(), gbg.bytes().to_vec())
}

/// Tham chiếu dựng tay đường autocast: cast a, b, grad_out về dtype `code`, gọi kernel backward
/// trên bản đã cast, rồi cast grad_a, grad_b về f32.
fn matmul_autocast_ref(a: &[u8], b: &[u8], g: &[u8], code: i32) -> (Vec<u8>, Vec<u8>) {
    matmul_autocast_ref_dims(2, 3, 4, a, b, g, code)
}

/// Như `matmul_autocast_ref` cho [m,k] x [k,n] -> [m,n].
fn matmul_autocast_ref_dims(
    m: usize,
    k: usize,
    n: usize,
    a: &[u8],
    b: &[u8],
    g: &[u8],
    code: i32,
) -> (Vec<u8>, Vec<u8>) {
    let (mi, ki, ni) = (m as i64, k as i64, n as i64);
    let a_k = cast_bytes(a, &[mi, ki], F32, code);
    let b_k = cast_bytes(b, &[ki, ni], F32, code);
    let g_k = cast_bytes(g, &[mi, ni], F32, code);
    let (ga_k, gb_k) = matmul_kernel_ref_dims(m, k, n, &a_k, &b_k, &g_k, code);
    (
        cast_bytes(&ga_k, &[mi, ki], code, F32),
        cast_bytes(&gb_k, &[ki, ni], code, F32),
    )
}

/// Dựng matmul [2,3] x [3,4] -> [2,4] ở op 1 qua planner rồi chạy forward bằng `run_step`.
/// `a_stride0` là stride0 của a (3: hàng-chính; 0: broadcast). `autocast` và `retain` vào cấu
/// hình planner. Bindings forward mang stride của a; bindings grad luôn contiguous theo shape logic.
fn matmul_forward_chain(a_stride0: i64, autocast: Option<DType>, retain: bool) -> Chain {
    matmul_forward_chain_dims((2, 3, 4), a_stride0, &MM_A, &MM_B, autocast, retain)
}

/// Như `matmul_forward_chain` cho [m,k] x [k,n] -> [m,n] với dữ liệu a, b (f32, row-major).
fn matmul_forward_chain_dims(
    (m, k, n): (usize, usize, usize),
    a_stride0: i64,
    a_data: &[f32],
    b_data: &[f32],
    autocast: Option<DType>,
    retain: bool,
) -> Chain {
    let (mi, ki, ni) = (m as i64, k as i64, n as i64);
    let mut config = PlanConfig::train(1 << 26);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    config.autocast = autocast;
    config.retain_matmul_copies = retain;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let tensors = [
        TensorSpec::new("a", (m * k * 4) as _, 0, 1),
        TensorSpec::new("b", (k * n * 4) as _, 0, 1),
        TensorSpec::new("out", (m * n * 4) as _, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: opnd!(MatmulOperandSpec, "a", m as u64, k as u64, a_stride0, 4),
        b: opnd!(MatmulOperandSpec, "b", k as u64, n as u64, ni, 4),
        out: opnd!(MatmulOperandSpec, "out", m as u64, n as u64, ni, 4),
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            matmuls: &[call],
            ..Default::default()
        },
    )
    .expect("plan matmul autocast phải Ok");
    let copy_code = autocast.map_or(F32, |dt| dt.code());
    let specs = [
        ts("a", F32, &[mi, ki], 0, 1),
        ts("b", F32, &[ki, ni], 0, 1),
        ts("out", F32, &[mi, ni], 1, 1),
        ts("mm:copy:a", copy_code, &[mi, ki], 0, 1),
        ts("mm:copy:b", copy_code, &[ki, ni], 0, 1),
    ];
    let (graph, backward, names) =
        build_backward_for_step(&plan, "out").expect("build_backward_for_step matmul phải Ok");
    let mut c = Chain::assemble(
        plan,
        graph,
        backward,
        names,
        &specs,
        "out",
        &[("a", f32b(a_data)), ("b", f32b(b_data))],
    );
    for bind in c.bindings.iter_mut() {
        if bind.name == "a" {
            bind.stride = vec![a_stride0, 1];
        }
    }
    let fp = c.fwd.ptr();
    // SAFETY: plan và bindings sống suốt lời gọi; arena forward có đủ s_step_bytes; không có
    // workspace ngoài (ws null, 0 byte: runner tự cấp).
    let res = unsafe {
        run_step(
            &c.plan,
            &c.bindings,
            fp,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    res.expect("run_step matmul phải Ok");
    c
}

/// Autocast qua planner với dtype `dt`: chạy backward, so khớp bit với tham chiếu dựng tay, rồi
/// đối chiếu số tính tay `expect_a` (grad của a, 6 phần tử) và `expect_b` (grad của b, 12 phần tử).
fn matmul_autocast_case(dt: DType, expect_a: [f64; 6], expect_b: [f64; 12]) {
    let code = dt.code();
    let mut c = matmul_forward_chain(3, Some(dt), true);
    c.run_default()
        .expect("matmul autocast: backward chain phải Ok");
    exact32(
        "matmul autocast grad_a (tính tay)",
        &c.grad_f32("a"),
        &expect_a,
    );
    exact32(
        "matmul autocast grad_b (tính tay)",
        &c.grad_f32("b"),
        &expect_b,
    );
    let (ref_a, ref_b) = matmul_autocast_ref(&f32b(&MM_A), &f32b(&MM_B), &f32b(&MM_G), code);
    same_bits("matmul autocast grad_a", c.grad_bytes("a"), &ref_a);
    same_bits("matmul autocast grad_b", c.grad_bytes("b"), &ref_b);
}

/// bf16, tính tay (làm tròn về gần nhất, không có hòa):
/// 0.2 -> 205/1024 = 0.2001953125 (0.2·1024 = 204.8); 0.9 -> 230/256 = 0.8984375 (0.9·256 = 230.4);
/// -0.35 -> -179/512 = -0.349609375 (0.35·512 = 179.2); 0.1 -> 205/2048 = 0.10009765625
/// (0.1·2048 = 204.8); 0.3 -> 154/512 = 0.30078125 (0.3·512 = 153.6); -0.7 -> -179/256 =
/// -0.69921875 (0.7·256 = 179.2).
/// grad_a[0,k] = bf16(b[k,0]) với b[k,0] = 0.2, 0.9, -0.35 (phần tử 0, 4, 8 của b);
/// grad_b[k,0] = bf16(a[0,k]) với a[0,k] = 0.1, 0.3, -0.7; mọi phần tử khác bằng 0.
fn case_matmul_autocast_bf16_chain() {
    matmul_autocast_case(
        DType::BF16,
        [0.2001953125, 0.8984375, -0.349609375, 0.0, 0.0, 0.0],
        [
            0.10009765625,
            0.0,
            0.0,
            0.0,
            0.30078125,
            0.0,
            0.0,
            0.0,
            -0.69921875,
            0.0,
            0.0,
            0.0,
        ],
    );
}

/// f16, tính tay: 0.2 -> 1638/8192 = 0.199951171875 (0.2·8192 = 1638.4); 0.9 -> 1843/2048 =
/// 0.89990234375 (0.9·2048 = 1843.2); -0.35 -> -1434/4096 = -0.35009765625 (0.35·4096 = 1433.6);
/// 0.1 -> 1638/16384 = 0.0999755859375 (0.1·16384 = 1638.4); 0.3 -> 1229/4096 = 0.300048828125
/// (0.3·4096 = 1228.8); -0.7 -> -1434/2048 = -0.7001953125 (0.7·2048 = 1433.6).
fn case_matmul_autocast_f16_chain() {
    matmul_autocast_case(
        DType::F16,
        [0.199951171875, 0.89990234375, -0.35009765625, 0.0, 0.0, 0.0],
        [
            0.0999755859375,
            0.0,
            0.0,
            0.0,
            0.300048828125,
            0.0,
            0.0,
            0.0,
            -0.7001953125,
            0.0,
            0.0,
            0.0,
        ],
    );
}

/// Autocast bf16: `backward_chain_workspace` cho số byte chính xác (có ô tạm cho grad_out cast).
/// Thiếu 1 byte thì `WorkspaceTooSmall` với `needed` đúng bằng giá trị này và arena grad còn nguyên
/// 0xFF. Đủ byte thì chạy đúng, khớp tham chiếu dựng tay.
fn case_matmul_autocast_workspace_short() {
    let mut c = matmul_forward_chain(3, Some(DType::BF16), true);
    let needed = c
        .needed()
        .expect("backward_chain_workspace matmul autocast phải Ok");
    assert!(
        needed > 0,
        "autocast cần ô tạm cho grad_out đã cast, được {needed}"
    );
    c.grad.bytes_mut().fill(0xFF);
    let mut short_ws = Buf::new(needed, 0);
    match c.run(&mut short_ws, needed - 1) {
        Err(DispatchError::WorkspaceTooSmall { needed: got, .. }) => {
            assert_eq!(
                got, needed,
                "WorkspaceTooSmall.needed phải đúng dung lượng cần"
            );
        }
        other => panic!("kỳ vọng WorkspaceTooSmall khi thiếu 1 byte, được {other:?}"),
    }
    assert!(
        c.grad.bytes().iter().all(|b| *b == 0xFF),
        "thiếu workspace không được chạm arena grad"
    );
    let mut ok_ws = Buf::new(needed, 0);
    c.run(&mut ok_ws, needed)
        .expect("đủ needed byte thì run_backward_chain phải Ok");
    let (ref_a, ref_b) = matmul_autocast_ref(&f32b(&MM_A), &f32b(&MM_B), &f32b(&MM_G), BF16);
    same_bits("ws đủ grad_a", c.grad_bytes("a"), &ref_a);
    same_bits("ws đủ grad_b", c.grad_bytes("b"), &ref_b);
}

/// Shape (m, k, n) có một chiều bằng 1 để lời gọi con của backward đi đường gemv (nhánh
/// M == 1 hoặc N == 1 của `mm_gemv_plan`, ref/matmul.c). grad_a = grad_out·bᵀ là lời gọi (m, n, k)
/// = (M, K, N); grad_b = aᵀ·grad_out là (K, N, M). Vậy (1,3,4): grad_a đi gemv (M == 1), grad_b
/// đi gemm; (2,3,1): grad_b đi gemv (N == 1), grad_a đi gemm; (2,1,4): cả hai đi gemv (K == 1).
const GEMV_SHAPES: [(usize, usize, usize); 3] = [(1, 3, 4), (2, 3, 1), (2, 1, 4)];

/// Dữ liệu bội 1/8 trong [-0.75, 0.75]: biểu diễn đúng ở f32, bf16 và f16 (ít hơn 8 bit nghĩa).
fn gemv_data(len: usize, seed: usize) -> Vec<f32> {
    (0..len)
        .map(|i| ((i * 7 + seed) % 13) as f32 * 0.125 - 0.75)
        .collect()
}

/// Tính tay với grad_out = e₀ (seed 1 ở [0,0]): grad_a[i,kk] = [i == 0]·b[kk,0] và
/// grad_b[kk,j] = [j == 0]·a[0,kk]. Không có phép cộng nào khác 0 nên mọi kết quả là số của đầu vào.
fn gemv_seed_grads(m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> (Vec<f64>, Vec<f64>) {
    let mut ga = vec![0.0f64; m * k];
    for kk in 0..k {
        ga[kk] = f64::from(b[kk * n]);
    }
    let mut gb = vec![0.0f64; k * n];
    for kk in 0..k {
        gb[kk * n] = f64::from(a[kk]);
    }
    (ga, gb)
}

/// Một lời gọi matmul có chiều 1 qua planner rồi backward trên arena grad 0xFF (NaN). Nếu kernel
/// gemv không ghi đủ một phần tử đích thì NaN còn lại làm ca fail; so thêm khớp bit với kernel
/// gọi trực tiếp trên bộ đệm 0.
fn gemv_direct_case(shape: (usize, usize, usize), dt: Option<DType>, label: &str) {
    let (m, k, n) = shape;
    let a = gemv_data(m * k, 1);
    let b = gemv_data(k * n, 4);
    let mut g = vec![0.0f32; m * n];
    g[0] = 1.0;
    let mut c = matmul_forward_chain_dims(shape, k as i64, &a, &b, dt, true);
    let what = format!("gemv {label} {m}x{k}x{n}");
    c.run_default()
        .unwrap_or_else(|e| panic!("{what}: backward chain phải Ok, được {e:?}"));
    let (want_a, want_b) = gemv_seed_grads(m, k, n, &a, &b);
    exact32(&format!("{what} grad_a"), &c.grad_f32("a"), &want_a);
    exact32(&format!("{what} grad_b"), &c.grad_f32("b"), &want_b);
    let (ref_a, ref_b) = match dt {
        None => matmul_kernel_ref_dims(m, k, n, &f32b(&a), &f32b(&b), &f32b(&g), F32),
        Some(d) => matmul_autocast_ref_dims(m, k, n, &f32b(&a), &f32b(&b), &f32b(&g), d.code()),
    };
    same_bits(&format!("{what} grad_a"), c.grad_bytes("a"), &ref_a);
    same_bits(&format!("{what} grad_b"), c.grad_bytes("b"), &ref_b);
}

/// Matmul f32 có chiều 1: backward ghi thẳng grad lên nền NaN qua đường gemv.
fn case_matmul_gemv_direct_grad() {
    for shape in GEMV_SHAPES {
        gemv_direct_case(shape, None, "f32");
    }
}

/// Matmul autocast bf16 và f16 có chiều 1: bản copy nửa chính xác do matmul gemv ghi thẳng, rồi
/// cast về f32 qua backward. Dữ liệu bội 1/8 nên cast không làm tròn.
fn case_matmul_gemv_autocast_direct_grad() {
    for shape in GEMV_SHAPES {
        gemv_direct_case(shape, Some(DType::BF16), "bf16");
        gemv_direct_case(shape, Some(DType::F16), "f16");
    }
}

/// Layout copy: a broadcast (stride0 = 0) không autocast, bản copy đi qua Identity. Grad của a
/// theo shape logic [2,3] là 24 byte f32. Tính tay: grad_a[0,k] = b[k,0] = 0.2, 0.9, -0.35 và
/// grad_a[1,:] = 0; grad_b[k,0] = a_copy[0,k] = a[0,k] = 0.1, 0.3, -0.7, các phần tử khác bằng 0.
/// Nhân với 1.0 và cộng với 0 là chính xác trong f32, nên không cần dung sai.
fn case_matmul_layout_broadcast_grad_shape() {
    let mut c = matmul_forward_chain(0, None, true);
    c.run_default()
        .expect("layout copy: backward chain phải Ok");
    assert_eq!(
        c.grad_bytes("a").len(),
        24,
        "grad của a theo shape logic [2,3] f32"
    );
    assert_eq!(
        c.grad_bytes("b").len(),
        48,
        "grad của b theo shape logic [3,4] f32"
    );
    exact32(
        "layout grad_a (tính tay)",
        &c.grad_f32("a"),
        &[
            f64::from(MM_B[0]),
            f64::from(MM_B[4]),
            f64::from(MM_B[8]),
            0.0,
            0.0,
            0.0,
        ],
    );
    exact32(
        "layout grad_b (tính tay)",
        &c.grad_f32("b"),
        &[
            f64::from(MM_A[0]),
            0.0,
            0.0,
            0.0,
            f64::from(MM_A[1]),
            0.0,
            0.0,
            0.0,
            f64::from(MM_A[2]),
            0.0,
            0.0,
            0.0,
        ],
    );
    // Tham chiếu: a đã materialize theo stride0 = 0 (hai hàng giống nhau), kernel f32 trực tiếp.
    let a_mat: [f32; 6] = [MM_A[0], MM_A[1], MM_A[2], MM_A[0], MM_A[1], MM_A[2]];
    let (ref_a, ref_b) = matmul_kernel_ref(&f32b(&a_mat), &f32b(&MM_B), &f32b(&MM_G), F32);
    same_bits("layout grad_a", c.grad_bytes("a"), &ref_a);
    same_bits("layout grad_b", c.grad_bytes("b"), &ref_b);
}

// ---------------------------------------------------------------------------
// Mục 6: descriptor gradient hỏng và binding forward hỏng bị từ chối trước mọi
// byte ghi. Mỗi ca đổi binding rồi chạy; needed() (backward_chain_workspace) và run đều phải trả
// DescriptorInsideArena có detail chứa cụm mong đợi, và arena grad còn nguyên 0xFF.

/// Chuỗi gelu -> mean của `case_chain_gelu_mean` (x [2,2], y = gelu(x), m = mean(y)), dựng lại
/// để mỗi ca đổi binding rồi chạy.
fn gelu_mean_chain() -> Chain {
    let specs = [
        ts("x", F32, &[2, 2], 0, 1),
        ts("y", F32, &[2, 2], 1, 2),
        ts("m", F32, &[], 2, 2),
    ];
    let mut ops = Ops::default();
    ops.unaries.push(UnaryCallSpec {
        id: "gelu1".to_string(),
        op_index: 1,
        op: UnaryOpKind::Gelu,
        x: opnd!(UnaryOperandSpec, "x", 2, 2, 2, 4),
        out: opnd!(UnaryOperandSpec, "y", 2, 2, 2, 4),
    });
    ops.reduces.push(ReduceCallSpec {
        id: "rd1".to_string(),
        op_index: 2,
        kind: ReduceKind::Mean,
        x: opnd!(ReduceOperandSpec, "y", 2, 2, 2, 4),
        out: opnd!(ReduceOperandSpec, "m", 1, 1, 1, 4),
    });
    plan_chain(&specs, &ops, "m", &[("x", f32b(&[1.0, -1.0, 2.0, 0.5]))])
}

/// `needed` và `run` đều phải từ chối bằng DescriptorInsideArena, detail chứa mọi cụm trong
/// `wants`; arena grad không bị chạm byte nào.
fn expect_descriptor_refused(label: &str, c: &mut Chain, wants: &[&str]) {
    fn check<T: std::fmt::Debug>(what: &str, res: Result<T, DispatchError>, wants: &[&str]) {
        match res {
            Err(DispatchError::DescriptorInsideArena { detail }) => {
                for w in wants {
                    assert!(
                        detail.contains(*w),
                        "{what}: detail {detail:?} phải chứa {w:?}"
                    );
                }
            }
            other => panic!("{what}: kỳ vọng DescriptorInsideArena, được {other:?}"),
        }
    }
    let needed = c.needed();
    check(&format!("{label}: needed()"), needed, wants);
    let run = c.run_default();
    check(&format!("{label}: run"), run, wants);
    assert!(
        c.grad.bytes().iter().all(|b| *b == 0xFF),
        "{label}: lỗi descriptor không được chạm arena grad"
    );
}

/// Grad x của chuỗi gelu có stride hỏng cấu trúc: âm, 0, chồng nhau, tràn, và vượt lát.
fn case_grad_descriptor_malformed_strides_refused() {
    let cases: [([i64; 2], &str); 5] = [
        ([-2, 1], "non-negative"),
        ([0, 1], "stride 0"),
        ([1, 1], "non-overlap"),
        ([i64::MAX, 1], "overflow"),
        ([4, 1], "view spans"),
    ];
    for (stride, want) in cases {
        let mut c = gelu_mean_chain();
        let xi = c.index("x");
        c.gbindings[xi].stride = stride.to_vec();
        expect_descriptor_refused(&format!("grad x stride {stride:?}"), &mut c, &[want]);
    }
}

/// Matmul backward yêu cầu grad_a hàng-chính: stride cột-chính [1,2] của [2,3] bị từ chối, detail
/// nêu grad_a và row-major. Đối chứng: `a` broadcast (stride0 = 0) thì grad đi qua ô đóng góp rồi
/// mới cộng vào grad của `a`, nên grad cột-chính vẫn nhận và đúng giá trị như hàng-chính.
fn case_matmul_grad_a_column_major_refused() {
    let mut c = matmul_forward_chain(3, None, true);
    let ai = c.index("a");
    c.gbindings[ai].stride = vec![1, 2];
    expect_descriptor_refused(
        "matmul grad_a stride [1,2]",
        &mut c,
        &["matmul backward grad_a", "row-major"],
    );

    let logical = |stride: [usize; 2]| -> Vec<f32> {
        let mut c = matmul_forward_chain(0, None, true);
        let ai = c.index("a");
        c.gbindings[ai].stride = stride.iter().map(|&s| s as i64).collect();
        c.run_default()
            .expect("a broadcast: backward chain phải Ok");
        let raw = c.grad_f32("a");
        (0..2)
            .flat_map(|i| (0..3).map(move |j| (i, j)))
            .map(|(i, j)| raw[i * stride[0] + j * stride[1]])
            .collect()
    };
    exact32(
        "broadcast a: grad cột-chính bằng grad hàng-chính",
        &logical([1, 2]),
        &logical([3, 1])
            .iter()
            .map(|&v| f64::from(v))
            .collect::<Vec<_>>(),
    );
}

/// Matmul backward yêu cầu grad_b hàng-chính: stride cột-chính [1,3] của [3,4] bị từ chối, detail
/// nêu grad_b.
fn case_matmul_grad_b_column_major_refused() {
    let mut c = matmul_forward_chain(0, None, true);
    let bi = c.index("b");
    c.gbindings[bi].stride = vec![1, 3];
    expect_descriptor_refused("matmul grad_b stride [1,3]", &mut c, &["grad_b"]);
}

/// gelu với grad x cột-chính (stride [1,2] của [2,2]) được chấp nhận. Phần tử logic (i,j) nằm ở
/// chỉ số vật lý i + 2j: thứ tự vật lý là (0,0), (1,0), (0,1), (1,1).
fn case_grad_column_major_gelu_is_transposed_ok() {
    let mut c = gelu_mean_chain();
    let xi = c.index("x");
    c.gbindings[xi].stride = vec![1, 2];
    c.run_default().expect("grad x cột-chính phải Ok");
    close32(
        "gelu grad_x cột-chính",
        &c.grad_f32("x"),
        &[0.2708288677, 0.2713079503, -0.0208288677, 0.2168737812],
    );
}

/// Binding forward x có stride âm: `needed` và `run` từ chối với "malformed descriptor".
fn case_forward_binding_negative_stride_refused() {
    let mut c = gelu_mean_chain();
    let xi = c.index("x");
    c.bindings[xi].stride = vec![-2, 1];
    expect_descriptor_refused(
        "forward binding x stride [-2,1]",
        &mut c,
        &["malformed descriptor"],
    );
}

// Điểm vào (harness = false): init BLAS trước mọi ca, rồi chạy tuần tự các ca.

/// Chuỗi an toàn của `c`, tiền kiểm trên vùng chưa cấp thật.
fn safe_chain(c: &Chain) -> safe::BackwardChain<'_> {
    let arena = ProbeRegion::new(c.plan.s_step_bytes).expect("vùng hỏi");
    let grad = ProbeRegion::new(c.grad.len as u64).expect("vùng hỏi");
    safe::BackwardChain::new(
        &c.plan,
        &c.graph,
        &c.backward,
        &c.names,
        &c.bindings,
        &c.gbindings,
        &arena,
        &grad,
        c.seed,
        1.0,
    )
    .expect("tiền kiểm chuỗi an toàn phải Ok")
}

/// Mọi byte của arena grad (kể cả phần đệm không được chạm) như bản con trỏ, trên hai bộ arena
/// khác địa chỉ, gọi từ luồng không phải luồng init BLAS.
fn case_safe_chain_matches_raw_bits() {
    let work = || {
        let chains = [
            ("gelu_mean", gelu_mean_chain()),
            ("layernorm w=b", ln_shared_chain()),
            (
                "matmul bf16",
                matmul_forward_chain(3, Some(DType::BF16), true),
            ),
        ];
        for (who, mut c) in chains {
            let before = Buf::from_bytes(c.grad.bytes());
            let fwd = Buf::from_bytes(c.fwd.bytes());
            c.run_default()
                .unwrap_or_else(|e| panic!("[{who}] bản thô: {e:?}"));
            let needed = c.needed().expect("bản thô đã chạy được");
            let chain = safe_chain(&c);
            assert_eq!(chain.workspace_bytes(), needed, "[{who}] workspace");
            let asked = safe::backward_chain_workspace(
                &c.plan,
                &c.graph,
                &c.backward,
                &c.names,
                &c.bindings,
                &c.gbindings,
                fwd.bytes(),
                before.bytes(),
                c.seed,
            );
            assert_eq!(asked.ok(), Some(needed), "[{who}] hỏi workspace");

            let mut ws = Buf::new(needed, 0);
            for round in 0..2 {
                let mut arena = Buf::from_bytes(fwd.bytes());
                let mut grad = Buf::from_bytes(before.bytes());
                chain
                    .run(arena.bytes_mut(), grad.bytes_mut(), ws.bytes_mut())
                    .unwrap_or_else(|e| panic!("[{who}] lượt {round}: {e:?}"));
                same_bits(who, grad.bytes(), c.grad.bytes());
                same_bits(who, arena.bytes(), c.fwd.bytes());
            }
            let mut arena = Buf::from_bytes(fwd.bytes());
            let mut grad = Buf::from_bytes(before.bytes());
            safe::run_backward_chain(
                &c.plan,
                &c.graph,
                &c.backward,
                &c.names,
                &c.bindings,
                &c.gbindings,
                arena.bytes_mut(),
                grad.bytes_mut(),
                ws.bytes_mut(),
                c.seed,
                1.0,
            )
            .unwrap_or_else(|e| panic!("[{who}] một lượt: {e:?}"));
            same_bits(who, grad.bytes(), c.grad.bytes());
        }
    };
    std::thread::spawn(work)
        .join()
        .unwrap_or_else(|payload| std::panic::resume_unwind(payload));
}

/// Arena, grad hay workspace ngắn hoặc lệch căn bị chối, arena grad còn nguyên 0xFF.
fn case_safe_chain_refuses_bad_regions() {
    let c = ln_shared_chain();
    let chain = safe_chain(&c);
    let (arena_len, needed) = (c.plan.s_step_bytes as usize, chain.workspace_bytes());
    // Lát grad cuối kết thúc trước phần đệm căn 64 của nó.
    let grad_len = c.grad_off.last().unwrap() + c.grad_len.last().unwrap();
    let mut arena = Buf::new(arena_len + 64, 0);
    let mut grad = Buf::new(grad_len + 64, 0xFF);
    let mut ws = Buf::new(needed + 64, 0);
    let all = |len: usize| 0..len;
    let bad = [
        (
            all(arena_len - 1),
            all(grad_len),
            all(needed),
            "step arena holds",
        ),
        (
            4..arena_len + 4,
            all(grad_len),
            all(needed),
            "step arena is not aligned",
        ),
        (
            all(arena_len),
            all(grad_len - 1),
            all(needed),
            "grad arena holds",
        ),
        (
            all(arena_len),
            all(0),
            all(needed),
            "grad arena holds 0 bytes",
        ),
        (
            all(arena_len),
            4..grad_len + 4,
            all(needed),
            "grad arena is not aligned",
        ),
        (
            all(arena_len),
            all(grad_len),
            8..needed + 8,
            "workspace is not aligned",
        ),
    ];
    for (a, g, w, want) in bad {
        let result = chain.run(
            &mut arena.bytes_mut()[a],
            &mut grad.bytes_mut()[g],
            &mut ws.bytes_mut()[w],
        );
        match result {
            Err(DispatchError::DescriptorInsideArena { detail }) => {
                assert!(detail.contains(want), "{detail:?} không chứa {want:?}");
            }
            other => panic!("{want}: kỳ vọng DescriptorInsideArena, được {other:?}"),
        }
    }
    for short in [0, needed - 1] {
        let result = chain.run(
            &mut arena.bytes_mut()[..arena_len],
            &mut grad.bytes_mut()[..grad_len],
            &mut ws.bytes_mut()[..short],
        );
        match result {
            Err(DispatchError::WorkspaceTooSmall {
                needed: n,
                provided,
            }) => {
                assert_eq!((n, provided), (needed, short));
            }
            other => panic!("ws {short} byte: kỳ vọng WorkspaceTooSmall, được {other:?}"),
        }
    }
    assert!(grad.bytes().iter().all(|b| *b == 0xFF), "grad bị ghi");

    let fwd = ProbeRegion::new(c.plan.s_step_bytes).expect("vùng hỏi");
    let asked = safe::backward_chain_workspace(
        &c.plan,
        &c.graph,
        &c.backward,
        &c.names,
        &c.bindings,
        &c.gbindings,
        &fwd,
        &grad.bytes()[..grad_len - 1],
        c.seed,
    );
    assert!(asked.is_err(), "hỏi trên grad ngắn: {asked:?}");
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic không rõ thông điệp".to_string()
    }
}

fn main() {
    // Init BLAS trên luồng chính của tiến trình đúng 1 luồng, trước mọi việc khác.
    let mut warm = WarmupBuffer::new();
    match blas_init(&mut warm) {
        Ok(outcome) => println!("INIT blas_init Ok ({outcome:?})"),
        Err(e) => {
            println!("FAIL init_blas: init OpenBLAS lỗi: {e:?} (không skip lặng)");
            std::process::exit(2);
        }
    }
    if let Err(e) = require_blas_ready() {
        println!("FAIL init_blas: require_blas_ready sau init lỗi: {e:?}");
        std::process::exit(2);
    }

    let cases: [(&str, fn()); 48] = [
        (
            "safe_chain_matches_raw_bits",
            case_safe_chain_matches_raw_bits,
        ),
        (
            "safe_chain_refuses_bad_regions",
            case_safe_chain_refuses_bad_regions,
        ),
        ("prepared_chain_runs_again", case_prepared_chain_runs_again),
        ("gelu_direct", case_gelu_direct),
        ("layernorm_direct", case_layernorm_direct),
        ("sum_direct", case_sum_direct),
        ("mean_direct", case_mean_direct),
        ("max_direct", case_max_direct),
        ("embedding_direct", case_embedding_direct),
        ("masked_fill_direct", case_masked_fill_direct),
        ("rope_direct", case_rope_direct),
        ("dense_attn_direct", case_dense_attn_direct),
        ("cross_entropy_direct", case_cross_entropy_direct),
        ("identity_direct", case_identity_direct),
        ("cast_f32_f64_direct", case_cast_f32_f64_direct),
        ("scale_direct", case_scale_direct),
        ("chain_gelu_mean", case_chain_gelu_mean),
        ("chain_layernorm_mean", case_chain_layernorm_mean),
        ("chain_embedding_mean", case_chain_embedding_mean),
        (
            "chain_embedding_matmul_cross_entropy",
            case_chain_embedding_matmul_cross_entropy,
        ),
        ("chain_scale_copy_sum", case_chain_scale_copy_sum),
        ("accum_dense_attn_qkv", case_accum_dense_attn_qkv),
        ("accum_layernorm_w_eq_b", case_accum_layernorm_w_eq_b),
        ("accum_x_two_ops", case_accum_x_two_ops),
        (
            "workspace_needed_and_short",
            case_workspace_needed_and_short,
        ),
        ("cast_bf16_roundtrip_sum", case_cast_bf16_roundtrip_sum),
        ("cast_f64_sum", case_cast_f64_sum),
        (
            "opaque_backward_unsupported",
            case_opaque_backward_unsupported,
        ),
        ("ws_mul_square_one_slot", case_ws_mul_square_one_slot),
        (
            "ws_dense_attn_qkv_two_slots",
            case_ws_dense_attn_qkv_two_slots,
        ),
        ("accum_bitwise_f32_ref", case_accum_bitwise_f32_ref),
        ("accum_bitwise_f32_fast", case_accum_bitwise_f32_fast),
        ("accum_bitwise_bf16_ref", case_accum_bitwise_bf16_ref),
        ("accum_bitwise_bf16_fast", case_accum_bitwise_bf16_fast),
        ("accum_bitwise_f16_ref", case_accum_bitwise_f16_ref),
        ("accum_bitwise_f16_fast", case_accum_bitwise_f16_fast),
        (
            "int64_accumulation_is_typed_unsupported",
            case_int64_accumulation_is_typed_unsupported,
        ),
        (
            "matmul_autocast_bf16_chain",
            case_matmul_autocast_bf16_chain,
        ),
        ("matmul_autocast_f16_chain", case_matmul_autocast_f16_chain),
        ("matmul_gemv_direct_grad", case_matmul_gemv_direct_grad),
        (
            "matmul_gemv_autocast_direct_grad",
            case_matmul_gemv_autocast_direct_grad,
        ),
        (
            "matmul_autocast_workspace_short",
            case_matmul_autocast_workspace_short,
        ),
        (
            "matmul_layout_broadcast_grad_shape",
            case_matmul_layout_broadcast_grad_shape,
        ),
        (
            "grad_descriptor_malformed_strides_refused",
            case_grad_descriptor_malformed_strides_refused,
        ),
        (
            "matmul_grad_a_column_major_refused",
            case_matmul_grad_a_column_major_refused,
        ),
        (
            "matmul_grad_b_column_major_refused",
            case_matmul_grad_b_column_major_refused,
        ),
        (
            "grad_column_major_gelu_is_transposed_ok",
            case_grad_column_major_gelu_is_transposed_ok,
        ),
        (
            "forward_binding_negative_stride_refused",
            case_forward_binding_negative_stride_refused,
        ),
    ];
    let mut n_pass = 0usize;
    let mut n_fail = 0usize;
    for (name, case) in cases {
        match catch_unwind(AssertUnwindSafe(case)) {
            Ok(()) => {
                println!("PASS {name}");
                n_pass += 1;
            }
            Err(payload) => {
                println!(
                    "FAIL {name}: {}",
                    panic_message(payload.as_ref()).replace('\n', " ")
                );
                n_fail += 1;
            }
        }
    }
    println!("KẾT QUẢ backward_chain_ops: {n_pass} PASS, {n_fail} FAIL");
    if n_fail > 0 {
        std::process::exit(1);
    }
}

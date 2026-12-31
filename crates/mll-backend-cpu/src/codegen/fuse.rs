//! Gộp chuỗi phép từng phần tử f32 liên tiếp thành một vòng lặp sinh mã.
//!
//! Nhóm (dựng một lần từ plan) gồm các op có `op_index` liên tiếp, mỗi chỉ số
//! đúng một op, thuộc relu, add/sub/mul/div, scale/axpy, cast f32→f32; mọi toán
//! hạng là f32 liền mạch cùng một shape, ít nhất [`MIN_NUMEL`] phần tử. Con trỏ
//! và chồng lấn kiểm lại ở mỗi lượt chạy; không đạt thì các op đi từng kernel C
//! như cũ (cùng kết quả, cùng lỗi).
//!
//! Ghi tensor trung gian chỉ bị bỏ khi driver cam kết không đọc nó
//! ([`crate::dispatch::PreparedStep::set_discard_unobserved`]), khoảng sống của
//! nó nằm trọn trong nhóm, kết thúc trước op cuối của plan, và không op nào
//! ngoài nhóm nhắc tới nó. Khi đích của từng op còn được đọc (`on_op_done`),
//! nhóm không ghi hai lần vào một vùng: op ghi lên vùng nhóm đã ghi mở nhóm mới.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::Ordering;

use mll_core::dtype::DType;
use mll_core::plan::{BinaryOpKind, PlannedTensor, ScaleAxpyKind, StepPlan, UnaryOpKind};

use super::{CodegenMode, FUSED_GROUPS, FUSED_OPS, MIN_NUMEL, Node, Program, compile, run_kernel};
use crate::dispatch::{
    OnOpDone, StepOpQueues, StepRunCtx, TensorBinding, binary_flat_contiguous, check_float_scalar,
    descriptor_outside_arena, notify_op_done,
};
use crate::ffi::{MLL_MAX_DIMS, MllTensor};
use crate::paged_pool::tensor_byte_range;

/// Trần số op của một nhóm, giữ thời gian dịch và số giá trị sống cùng lúc có
/// hạn; chuỗi dài hơn thành nhiều nhóm.
const MAX_OPS: usize = 64;

/// Phần gộp của một lượt chạy.
pub(crate) struct FusionRun<'a> {
    pub(crate) plan: &'a FusionPlan,
    pub(crate) mode: CodegenMode,
    /// Không ai đọc tensor mà chỉ nhóm dùng.
    pub(crate) discard_unobserved: bool,
}

/// Mọi nhóm gộp được của một plan, theo `op_index` đầu nhóm. Sở hữu dữ liệu để
/// [`crate::dispatch::PreparedStep`] giữ nó mà vẫn covariant theo plan.
pub(crate) struct FusionPlan {
    groups: HashMap<u32, Group>,
}

#[derive(Clone, Copy)]
enum Kind<'a> {
    Relu(&'a str),
    Binary(BinaryOpKind, &'a str, &'a str),
    Scale(f64, &'a str),
    /// `out` là `y`.
    Axpy(f64, &'a str),
    Cast(&'a str),
}

#[derive(Clone, Copy)]
struct Candidate<'a> {
    index: u32,
    out: &'a str,
    kind: Kind<'a>,
}

struct Group {
    /// `(op_index, đích)` theo thứ tự chạy.
    ops: Vec<(u32, String)>,
    /// Tên tensor của từng buffer.
    names: Vec<String>,
    shape: Vec<i64>,
    numel: usize,
    alphas: Vec<f64>,
    /// `(đích, toán hạng đọc)` của từng op (không kể `y` của axpy): phải rời nhau.
    reads: Vec<(usize, usize)>,
    /// Vị trí trong nhóm của op đầu tiên ghi buffer.
    first_write: Vec<Option<usize>>,
    /// Vị trí của op cuối cùng đọc buffer từ bộ nhớ (trước khi nhóm ghi nó).
    last_load: Vec<Option<usize>>,
    /// Ghi mọi đích.
    full: Program,
    /// Bỏ ghi tensor chết trong nhóm; `None` khi không bỏ được gì.
    elided: Option<Program>,
}

/// Khoảng sống, vùng và nơi tensor được nhắc tới, để chia nhóm và bỏ ghi.
struct Usage<'a> {
    /// Tensor của planner; lần đầu tên xuất hiện thắng.
    planned: HashMap<&'a str, &'a PlannedTensor>,
    /// `op_index` nhỏ nhất và lớn nhất của op nhắc tới tên.
    mentions: HashMap<&'a str, (u32, u32)>,
    /// Tên nằm trong bản copy chèn quanh matmul.
    copied: HashSet<&'a str>,
    /// Số op tại mỗi `op_index`.
    ops_at: HashMap<u32, usize>,
    final_index: u32,
}

impl<'a> Usage<'a> {
    fn new(plan: &'a StepPlan) -> Self {
        // Phá cấu trúc đủ trường: thêm danh sách op mới thì dòng này không còn
        // biên dịch cho tới khi nó được đếm.
        let StepPlan {
            alignment_bytes: _,
            tensors,
            s_step_bytes: _,
            lower_bound_bytes: _,
            separate_bytes: _,
            copies,
            matmuls,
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
            kernel_path: _,
            autocast_dtype: _,
        } = plan;
        let mut usage = Self {
            planned: HashMap::with_capacity(tensors.len()),
            mentions: HashMap::with_capacity(tensors.len()),
            copied: HashSet::new(),
            ops_at: HashMap::new(),
            final_index: 0,
        };
        for tensor in tensors {
            usage.planned.entry(tensor.name.as_str()).or_insert(tensor);
        }
        for copy in copies {
            usage.copied.insert(&copy.source);
            usage.copied.insert(&copy.dest);
        }
        for o in matmuls {
            usage.op(o.op_index, &[&o.a, &o.b, &o.out]);
        }
        for o in binary_ops {
            usage.op(o.op_index, &[&o.a, &o.b, &o.out]);
        }
        for o in unary_ops {
            usage.op(o.op_index, &[&o.x, &o.out]);
        }
        for o in compare_ops {
            usage.op(o.op_index, &[&o.a, &o.b, &o.out]);
        }
        for o in cast_ops {
            usage.op(o.op_index, &[&o.x, &o.out]);
        }
        for o in scale_ops {
            usage.op(o.op_index, &[&o.x, &o.out]);
        }
        for o in softmax_ops {
            usage.op(o.op_index, &[&o.x, &o.out]);
        }
        for o in norm_ops {
            usage.op(o.op_index, &[&o.x, &o.weight, &o.out]);
            if let Some(bias) = &o.bias {
                usage.mention(o.op_index, bias);
            }
        }
        for o in reduce_ops {
            usage.op(o.op_index, &[&o.x, &o.out]);
        }
        for o in embedding_ops {
            usage.op(o.op_index, &[&o.idx, &o.weight, &o.out]);
        }
        for o in cross_entropy_ops {
            usage.op(o.op_index, &[&o.logits, &o.target, &o.out]);
        }
        for o in masked_fill_ops {
            usage.op(o.op_index, &[&o.x, &o.mask, &o.out]);
        }
        for o in rope_ops {
            usage.op(o.op_index, &[&o.x, &o.cos, &o.sin, &o.out]);
        }
        for o in argmax_ops {
            usage.op(o.op_index, &[&o.x, &o.out]);
        }
        for o in dense_attn_ops {
            usage.op(o.op_index, &[&o.q, &o.k, &o.v, &o.out]);
        }
        for o in sample_ops {
            usage.op(o.op_index, &[&o.logits, &o.out]);
        }
        for o in copy_ops {
            usage.op(o.op_index, &[&o.src, &o.out]);
        }
        for o in topk_ops {
            usage.op(o.op_index, &[&o.x, &o.values, &o.indices]);
        }
        for o in paged_attn_ops {
            let names = [&o.q, &o.out, &o.block_table, &o.tok_seq, &o.ctx_len];
            usage.op(o.op_index, &names);
        }
        for o in paged_kv_write_ops {
            let names = [&o.k_new, &o.v_new, &o.block_table, &o.tok_seq, &o.tok_pos];
            usage.op(o.op_index, &names);
        }
        usage
    }

    fn op(&mut self, index: u32, names: &[&'a String]) {
        *self.ops_at.entry(index).or_default() += 1;
        self.final_index = self.final_index.max(index);
        for &name in names {
            self.mention(index, name);
        }
    }

    fn mention(&mut self, index: u32, name: &'a str) {
        let range = self.mentions.entry(name).or_insert((index, index));
        range.0 = range.0.min(index);
        range.1 = range.1.max(index);
    }

    /// Không ai đọc `name` sau khi nhóm `[first, last]` chạy xong.
    fn dies_within(&self, name: &str, first: u32, last: u32) -> bool {
        let inside = |lo: u32, hi: u32| lo >= first && hi <= last;
        self.planned
            .get(name)
            .is_some_and(|t| inside(t.def, t.last) && t.last < self.final_index)
            && self
                .mentions
                .get(name)
                .is_some_and(|&(lo, hi)| inside(lo, hi))
            && !self.copied.contains(name)
    }
}

/// Shape và số phần tử khi binding là f32 liền mạch hàng-chính.
fn dense_f32(binding: &TensorBinding) -> Option<(&[i64], usize)> {
    if DType::from_code(binding.dtype_code) != Some(DType::F32)
        || binding.shape.is_empty()
        || binding.shape.len() > MLL_MAX_DIMS
        || binding.stride.len() != binding.shape.len()
    {
        return None;
    }
    let mut numel: i64 = 1;
    for (&dim, &stride) in binding.shape.iter().zip(&binding.stride).rev() {
        if dim <= 0 || stride != numel {
            return None;
        }
        numel = numel.checked_mul(dim)?;
    }
    Some((&binding.shape, usize::try_from(numel).ok()?))
}

/// Ứng viên gộp theo `op_index` tăng dần.
fn candidates(plan: &StepPlan) -> Vec<Candidate<'_>> {
    let mut out = Vec::new();
    for op in &plan.unary_ops {
        if op.op == UnaryOpKind::Relu {
            out.push(Candidate {
                index: op.op_index,
                out: &op.out,
                kind: Kind::Relu(&op.x),
            });
        }
    }
    for op in &plan.binary_ops {
        out.push(Candidate {
            index: op.op_index,
            out: &op.out,
            kind: Kind::Binary(op.op, &op.a, &op.b),
        });
    }
    for op in &plan.scale_ops {
        out.push(Candidate {
            index: op.op_index,
            out: &op.out,
            kind: match op.kind {
                ScaleAxpyKind::Scale => Kind::Scale(op.alpha, &op.x),
                ScaleAxpyKind::Axpy => Kind::Axpy(op.alpha, &op.x),
            },
        });
    }
    for op in &plan.cast_ops {
        out.push(Candidate {
            index: op.op_index,
            out: &op.out,
            kind: Kind::Cast(&op.x),
        });
    }
    out.sort_by_key(|c| c.index);
    out
}

impl FusionPlan {
    /// `discard`: không ai đọc đích của từng op, nên một nhóm được ghi một vùng
    /// nhiều lần.
    pub(crate) fn new<'a>(
        plan: &'a StepPlan,
        binding_of: impl Fn(&str) -> Option<&'a TensorBinding>,
        discard: bool,
    ) -> Self {
        let usage = Usage::new(plan);
        // Shape chung của mọi toán hạng khi op gộp được.
        let eligible = |c: &Candidate<'a>| -> Option<(&'a [i64], usize)> {
            if usage.ops_at.get(&c.index) != Some(&1) {
                return None;
            }
            let (shape, numel) = dense_f32(binding_of(c.out)?)?;
            let same = |name| {
                binding_of(name)
                    .and_then(dense_f32)
                    .is_some_and(|(s, _)| s == shape)
            };
            let inputs_same = match c.kind {
                Kind::Relu(x) | Kind::Scale(_, x) | Kind::Axpy(_, x) | Kind::Cast(x) => same(x),
                Kind::Binary(_, a, b) => same(a) && same(b),
            };
            (inputs_same && numel >= MIN_NUMEL).then_some((shape, numel))
        };
        // Vùng `(offset, cỡ)` của đích; hai tên planner xếp chồng có cùng vùng.
        let slot = |name: &str| {
            usage
                .planned
                .get(name)
                .map(|t| (t.offset_bytes, t.size_bytes))
        };
        let mut groups = HashMap::new();
        let mut run: Vec<Candidate<'a>> = Vec::new();
        let mut run_slots: HashSet<(u64, u64)> = HashSet::new();
        let mut run_shape: (&'a [i64], usize) = (&[], 0);
        let mut flush = |run: &mut Vec<Candidate<'a>>, (shape, numel): (&'a [i64], usize)| {
            if run.len() >= 2 {
                groups.insert(run[0].index, Group::new(run, shape, numel, &usage));
            }
            run.clear();
        };
        for candidate in candidates(plan) {
            let Some(shape) = eligible(&candidate) else {
                continue;
            };
            let written = slot(candidate.out);
            let extends = run.last().is_some_and(|last| {
                last.index.checked_add(1) == Some(candidate.index)
                    && shape == run_shape
                    && run.len() < MAX_OPS
            }) && (discard || written.is_none_or(|w| !run_slots.contains(&w)));
            if !extends {
                flush(&mut run, run_shape);
                run_slots.clear();
                run_shape = shape;
            }
            run_slots.extend(written);
            run.push(candidate);
        }
        flush(&mut run, run_shape);
        Self { groups }
    }

    /// `(op đầu, số op, đích được bỏ ghi)` của từng nhóm.
    #[cfg(test)]
    pub(crate) fn summary(&self) -> Vec<(u32, usize, Vec<String>)> {
        let mut out: Vec<_> = self
            .groups
            .iter()
            .map(|(&first, g)| {
                let skipped = g.elided.as_ref().map_or_else(Vec::new, |kept| {
                    g.full
                        .stores
                        .iter()
                        .filter(|s| !kept.stores.contains(s))
                        .map(|&(b, _)| g.names[b].clone())
                        .collect()
                });
                (first, g.ops.len(), skipped)
            })
            .collect();
        out.sort_by_key(|entry| entry.0);
        out
    }
}

/// Trạng thái dựng [`Program`] của một nhóm.
#[derive(Default)]
struct Builder<'a> {
    names: Vec<&'a str>,
    /// Nút giữ giá trị hiện tại của buffer.
    current: Vec<Option<usize>>,
    first_write: Vec<Option<usize>>,
    last_write: Vec<Option<usize>>,
    last_load: Vec<Option<usize>>,
    alphas: Vec<f64>,
    program: Program,
}

impl<'a> Builder<'a> {
    fn buffer(&mut self, name: &'a str) -> usize {
        if let Some(found) = self.names.iter().position(|&n| n == name) {
            return found;
        }
        self.names.push(name);
        self.current.push(None);
        self.first_write.push(None);
        self.last_write.push(None);
        self.last_load.push(None);
        self.names.len() - 1
    }

    /// Buffer của `name` và nút giữ giá trị của nó tại op thứ `position`; đọc bộ
    /// nhớ khi nhóm chưa ghi nó.
    fn read(&mut self, name: &'a str, position: usize) -> (usize, usize) {
        let buffer = self.buffer(name);
        if self.first_write[buffer].is_none() {
            self.last_load[buffer] = Some(position);
        }
        let node = match self.current[buffer] {
            Some(node) => node,
            None => {
                let node = self.program.push(Node::Load(buffer));
                self.current[buffer] = Some(node);
                node
            }
        };
        (buffer, node)
    }

    fn scalar(&mut self, value: f64) -> usize {
        self.alphas.push(value);
        self.program.push(Node::Scalar(self.alphas.len() - 1))
    }

    fn write(&mut self, name: &'a str, node: usize, position: usize) -> usize {
        let buffer = self.buffer(name);
        self.first_write[buffer].get_or_insert(position);
        self.current[buffer] = Some(node);
        self.last_write[buffer] = Some(position);
        buffer
    }
}

impl Group {
    fn new(run: &[Candidate<'_>], shape: &[i64], numel: usize, usage: &Usage<'_>) -> Self {
        let mut b = Builder::default();
        let mut reads = Vec::new();
        for (position, c) in run.iter().enumerate() {
            let (inputs, value) = match c.kind {
                Kind::Relu(x) => {
                    let (bx, vx) = b.read(x, position);
                    (vec![bx], b.program.push(Node::Relu(vx)))
                }
                Kind::Binary(op, x, y) => {
                    let (bx, vx) = b.read(x, position);
                    let (by, vy) = b.read(y, position);
                    let node = match op {
                        BinaryOpKind::Add => Node::Add(vx, vy),
                        BinaryOpKind::Sub => Node::Sub(vx, vy),
                        BinaryOpKind::Mul => Node::Mul(vx, vy),
                        BinaryOpKind::Div => Node::Div(vx, vy),
                    };
                    (vec![bx, by], b.program.push(node))
                }
                Kind::Scale(alpha, x) => {
                    let (bx, vx) = b.read(x, position);
                    let k = b.scalar(alpha);
                    (vec![bx], b.program.push(Node::Mul(vx, k)))
                }
                Kind::Axpy(alpha, x) => {
                    let (bx, vx) = b.read(x, position);
                    let k = b.scalar(alpha);
                    let t = b.program.push(Node::Mul(vx, k));
                    let (_, vy) = b.read(c.out, position);
                    (vec![bx], b.program.push(Node::Add(vy, t)))
                }
                Kind::Cast(x) => {
                    let (bx, vx) = b.read(x, position);
                    (vec![bx], vx)
                }
            };
            let out = b.write(c.out, value, position);
            reads.extend(inputs.into_iter().map(|input| (out, input)));
        }
        // Ghi theo thứ tự lần ghi cuối, để hai tên chung một vùng giữ đúng giá
        // trị của lần ghi sau.
        let mut written: Vec<usize> = (0..b.names.len())
            .filter(|&k| b.last_write[k].is_some())
            .collect();
        written.sort_by_key(|&k| b.last_write[k]);
        let mut full = b.program;
        full.buffers = b.names.len();
        full.scalars = b.alphas.len();
        full.stores = written
            .iter()
            .filter_map(|&k| b.current[k].map(|node| (k, node)))
            .collect();
        let first = run.first().map_or(0, |c| c.index);
        let last = run.last().map_or(0, |c| c.index);
        let kept: Vec<(usize, usize)> = full
            .stores
            .iter()
            .copied()
            .filter(|&(k, _)| {
                b.last_load[k].is_some() || !usage.dies_within(b.names[k], first, last)
            })
            .collect();
        let elided = (kept.len() < full.stores.len()).then(|| Program {
            stores: kept,
            ..full.clone()
        });
        Self {
            ops: run.iter().map(|c| (c.index, c.out.to_string())).collect(),
            names: b.names.iter().map(|&name| name.to_string()).collect(),
            shape: shape.to_vec(),
            numel,
            alphas: b.alphas,
            reads,
            first_write: b.first_write,
            last_load: b.last_load,
            full,
            elided,
        }
    }

    /// Con trỏ của từng buffer khi mọi điều kiện của lượt chạy đạt. `observed`:
    /// có người đọc đích của từng op sau khi nó xong.
    fn checked_buffers(&self, ctx: &StepRunCtx<'_>, observed: bool) -> Option<Vec<*mut f32>> {
        let f32_code = DType::F32 as i32;
        if self
            .alphas
            .iter()
            .any(|&a| check_float_scalar(a, f32_code).is_err())
        {
            return None;
        }
        let mut bufs = Vec::with_capacity(self.names.len());
        let mut ranges = Vec::with_capacity(self.names.len());
        for name in &self.names {
            let desc: MllTensor = (ctx.tensor_desc)(name).ok()?;
            descriptor_outside_arena(&desc, ctx.forbidden_ranges).ok()?;
            let ndim = self.shape.len();
            if desc.dtype != f32_code
                || usize::try_from(desc.ndim).ok() != Some(ndim)
                || desc.shape[..ndim] != self.shape[..]
                || !binary_flat_contiguous(&desc, ndim)
                || desc.data.is_null()
                || !desc.data.addr().is_multiple_of(size_of::<f32>())
            {
                return None;
            }
            ranges.push(tensor_byte_range(&desc).ok()?);
            bufs.push(desc.data.cast::<f32>());
        }
        let overlap = |x: (usize, usize), y: (usize, usize)| x.0 < y.1 && y.0 < x.1;
        // Đích giao toán hạng đọc của cùng op: kernel C trả MLL_E_ALIAS.
        if self
            .reads
            .iter()
            .any(|&(out, input)| overlap(ranges[out], ranges[input]))
        {
            return None;
        }
        // Một op đọc bộ nhớ sau khi một tên khác cùng chỗ đã bị ghi.
        let stale = |write: Option<usize>, load: Option<usize>| matches!((write, load), (Some(w), Some(l)) if w < l);
        for i in 0..bufs.len() {
            for j in i + 1..bufs.len() {
                if !overlap(ranges[i], ranges[j]) {
                    continue;
                }
                let (wi, wj) = (self.first_write[i], self.first_write[j]);
                // Chỉ cho trùng đúng hoàn toàn.
                if ranges[i] != ranges[j]
                    || (observed && wi.is_some() && wj.is_some())
                    || stale(wj, self.last_load[i])
                    || stale(wi, self.last_load[j])
                {
                    return None;
                }
            }
        }
        Some(bufs)
    }
}

/// Chạy nhóm bắt đầu tại `op_index`, nếu có và mọi điều kiện đạt: khi đó lấy
/// các op của nhóm khỏi hàng đợi, gọi `on_op_done` đủ từng op theo thứ tự và
/// trả `true`. Trả `false` thì chưa byte nào bị ghi.
///
/// # Safety
/// Như `run_step_inner`, với `ctx` dựng từ đúng tham số của lượt chạy đó.
pub(crate) unsafe fn fuse_run(
    ctx: &StepRunCtx<'_>,
    queues: &mut StepOpQueues<'_>,
    op_index: u32,
    on_op_done: &mut OnOpDone<'_>,
) -> bool {
    let Some(run) = &ctx.fusion else {
        return false;
    };
    let Some(group) = run.plan.groups.get(&op_index) else {
        return false;
    };
    let observed = !run.discard_unobserved;
    let Some(bufs) = group.checked_buffers(ctx, observed) else {
        return false;
    };
    let program = match &group.elided {
        Some(elided) if !observed => elided,
        _ => &group.full,
    };
    let Some(kernel) = compile(run.mode, program) else {
        return false;
    };
    let scalars: Vec<f32> = group.alphas.iter().map(|&a| a as f32).collect();
    // SAFETY: `kernel` dịch từ `program` (buffer và scalar đúng số lượng);
    // `checked_buffers` đã kiểm mỗi buffer đủ `numel` phần tử f32 căn 4, hai
    // buffer rời nhau hoặc trùng đúng; arena của lượt chạy không ai khác ghi.
    unsafe { run_kernel(kernel, &bufs, &scalars, group.numel, ctx.thread_pool) };
    FUSED_GROUPS.fetch_add(1, Ordering::Relaxed);
    FUSED_OPS.fetch_add(group.ops.len() as u64, Ordering::Relaxed);
    for (index, name) in &group.ops {
        // Mỗi chỉ số đúng một op: đúng một hàng đợi có nó.
        queues.unary.take_at(*index);
        queues.binary.take_at(*index);
        queues.cast.take_at(*index);
        queues.scale_axpy.take_at(*index);
        notify_op_done(on_op_done, *index, name);
    }
    true
}

//! Lập kế hoạch cho chương trình đã hạ: đăng ký tensor arena, dựng spec từng lời
//! gọi, gọi planner và verifier, rồi kiểm ngân sách. Chạy ở thời biên dịch,
//! trước init backend và trước query tài nguyên.
//!
//! [`prepare_plan`] giữ thứ tự các bước, mỗi bước một hàm. [`TensorTable`] và
//! [`CallSpecs`] duyệt cùng dãy lời gọi, mỗi nhóm op một hàm; `match` liệt kê đủ
//! mọi biến thể của `LoweredCall` nằm ở [`TensorTable::touch_call`] và
//! [`CallSpecs::push`], nên thêm biến thể mới là phải chọn nhóm cho nó.
//!
//! Thứ tự các phép kiểm, trong từng hàm lẫn giữa các hàm, là một phần của hành
//! vi: chương trình sai nhiều chỗ báo lỗi gặp đầu tiên.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use mll_backend_cpu::dispatch::TensorBinding;
use mll_core::codes;
use mll_core::dtype::DType;
use mll_core::lexer::Span;
use mll_core::plan::{
    ArgmaxCallSpec, ArgmaxOperandSpec, BinaryCallSpec, BinaryOperandSpec, CastCallSpec,
    CastOperandSpec, CompareCallSpec, CompareOpKind, CompareOperandSpec, CopyCallSpec,
    CopyOperandSpec, CrossEntropyCallSpec, DenseAttnCallSpec, DenseAttnOperandSpec,
    EmbeddingCallSpec, EmbeddingOperandSpec, MaskedFillCallSpec, MaskedFillOperandSpec,
    MatmulCallSpec, MatmulOperandSpec, NormCallSpec, NormOperandSpec, PagedAttnCallSpec,
    PagedKvWriteCallSpec, PagedOperandSpec, PlanCalls, PlanConfig, ReduceCallSpec,
    ReduceOperandSpec, RegionBlocks, RopeCallSpec, RopeOperandSpec, SampleCallSpec,
    SampleOperandSpec, ScalarOperandSpec, ScaleAxpyCallSpec, ScaleAxpyKind, SessionPlanInput,
    SoftmaxCallSpec, SoftmaxOperandSpec, StepPlan, TensorSpec, TopkCallSpec, TopkOperandSpec,
    UnaryCallSpec, UnaryOperandSpec, check_budget, plan_step_calls, validate_plan_config,
    verify_step,
};

use crate::prefill::{PromptBlock, block_calls};
use crate::{
    At, CheckpointIo, DriverFailure, LoweredCall, LoweredProgram, PreparedPlan, backward_layout,
    backward_workspace_probe, budget_failure, check_backward_loss_one_element, codegen_from_env,
    elem_size, forward_bindings, kernel_path_from_env, paged_config_for, paged_metadata_bytes,
    paged_pool_len, paged_table_entries, plan_config_for, runner_scratch_probe,
    thread_count_from_env, train, unsupported,
};

/// Shape lưu của từng tensor: (hàng, cột, dtype, ndim).
type Shapes = HashMap<String, (u64, u64, DType, u8)>;

/// Phần ngân sách để dành cho scratch của bản khối khi không dò được cỡ ở prepare
/// (lane fast): execute kiểm lại với cỡ thật và không còn đường quay về.
const BLOCK_SCRATCH_RESERVE: u64 = 4 << 20;

/// Lập kế hoạch + kiểm độc lập + kiểm ngân sách cho các lời gọi đã hạ.
/// Chạy ở thời biên dịch, TRƯỚC init backend và TRƯỚC query tài nguyên.
///
/// Nạp prompt theo khối (`prefill.rs`) là tùy chọn: không lập được plan hay không vừa
/// ngân sách với bản khối thì lập lại không có nó.
pub(crate) fn prepare_plan(lowered: &LoweredProgram) -> Result<PreparedPlan, DriverFailure> {
    // `MLL_THREADS` đọc trước mọi việc: executor matmul lane fast chỉ khởi tạo
    // một lần và đọc trần luồng đúng lúc đó, nên đặt trần ngay tại đây.
    let threads = thread_count_from_env()?;
    if let Some(n) = threads {
        mll_backend_cpu::dispatch::set_matmul_thread_limit(n);
    }
    let block = lowered
        .infer_decode
        .as_ref()
        .and_then(|decode| block_calls(decode, &lowered.calls));
    if let Some(block) = block
        && let Ok(prepared) = prepare_with(lowered, threads, Some(block))
    {
        return Ok(prepared);
    }
    prepare_with(lowered, threads, None)
}

fn prepare_with(
    lowered: &LoweredProgram,
    threads: Option<usize>,
    block: Option<(Vec<LoweredCall>, PromptBlock)>,
) -> Result<PreparedPlan, DriverFailure> {
    let calls = &lowered.calls;
    let mut tensors = TensorTable::of_program(lowered);
    check_checkpoint_slots(lowered, &tensors.shapes)?;
    let prewritten = extend_liveness(lowered, &mut tensors.specs);
    let (input, gpu) = session_plan_input(lowered)?;
    let mut call_specs = CallSpecs::of_calls(calls, &lowered.call_spans)?;
    let mut infer_decode = lowered.infer_decode.clone();
    let mut block_bindings = Vec::new();
    let has_block = block.is_some();
    if let (Some((block_calls, block)), Some(decode)) = (block, &mut infer_decode) {
        for (i, call) in block_calls.iter().enumerate() {
            call_specs.push(calls.len() + i, call)?;
        }
        block_bindings = tensors.add_block(&block_calls, &block.ops);
        decode.block = Some(block);
    }
    let plan = plan_and_verify(&input, &tensors.specs, &call_specs, &lowered.call_spans)?;
    if let Some(site) = &lowered.backward {
        check_backward_loss_one_element(&plan, &tensors.shapes, site).at(site.span)?;
    }
    // Cỡ PoolMemory (chỉ khi có paged op) tính vào ngân sách như khối
    // `paged_pool_bytes` thật; khi có `InferMemory`, `check_budget` còn
    // so nó với `paged_budget`.
    let table_entries = paged_table_entries(
        calls,
        lowered.checkpoint_load.as_ref(),
        &lowered.weight_inits,
    )?;
    let (paged_pool_len, paged_pool_pages) = paged_pool_len(calls, table_entries)?;
    let arena_len = plan.s_step_bytes.max(64) as usize;
    let mut synthetic_bindings = synthetic_bindings(
        &plan,
        &tensors.shapes,
        &call_specs.matmuls,
        lowered.autocast,
    );
    synthetic_bindings.extend(block_bindings);
    let regions = budget_regions(
        lowered,
        &input.config,
        &plan,
        &tensors,
        &synthetic_bindings,
        paged_pool_len,
    )?;
    if has_block && regions.runner_scratch_bytes == 0 {
        let mut blocks = regions.blocks;
        blocks.scratch_bytes = blocks.scratch_bytes.saturating_add(BLOCK_SCRATCH_RESERVE);
        check_budget(&input.config, &blocks).map_err(|e| budget_failure(&e))?;
    }
    Ok(PreparedPlan {
        runner_scratch_bytes: regions.runner_scratch_bytes,
        budget_config: input.config,
        // Như `train.rs`: mỗi epoch đi qua đủ W khối tok, một khối mỗi bước.
        run_count_hint: lowered.epochs.max(1).saturating_mul(
            lowered
                .tok_loads
                .iter()
                .map(|l| l.batches)
                .max()
                .unwrap_or(1)
                .max(1),
        ),
        threads,
        gpu,
        gpu_device_bytes: if gpu {
            gpu_device_bytes(&call_specs.matmuls)
        } else {
            0
        },
        calls_snapshot: calls.to_vec(),
        call_spans: lowered.call_spans.clone(),
        backward: lowered.backward.clone(),
        loss_scale: lowered.loss_scale,
        tok_loads: lowered.tok_loads.clone(),
        checkpoint_load: lowered.checkpoint_load.clone(),
        checkpoint_save: lowered.checkpoint_save.clone(),
        infer_decode,
        plan,
        shapes: tensors.shapes,
        order: tensors.order,
        prewritten,
        blocks: regions.blocks,
        arena_len,
        paged_pool_len,
        paged_pool_pages,
        synthetic_bindings,
        train: regions.train,
        weight_inits: lowered.weight_inits.clone(),
        row_vectors: lowered.row_vectors.clone(),
    })
}

/// Tensor arena mà chương trình chạm tới: spec cho planner, shape và thứ tự đăng
/// ký cho binding.
#[derive(Default)]
struct TensorTable {
    specs: Vec<TensorSpec>,
    shapes: Shapes,
    order: Vec<String>,
    /// Tên -> chỉ số trong `specs`, cập nhật đúng lúc push (chỉ
    /// [`TensorTable::touch`] push vào `specs`, mỗi tên đúng một lần) nên tra map
    /// trùng với `specs.iter_mut().find` cũ mà không quét tuyến tính; thứ tự
    /// `specs` (planner dùng) không đổi.
    spec_idx: HashMap<String, usize>,
}

impl TensorTable {
    fn of_program(lowered: &LoweredProgram) -> Self {
        let mut table = TensorTable::default();
        for (idx, call) in lowered.calls.iter().enumerate() {
            table.touch_call(call, idx as u32);
        }
        // Slot arena cho hai cổng infer: cổng input/output không xuất hiện trong
        // call nào (prompt nuôi logits qua tensor `s.last`; vòng decode giữ token
        // ở bộ đệm riêng), nên chạm tường minh ở đây để sức chứa của chúng vẫn
        // tính vào ngân sách như trước. Bước 0 ở đây chỉ là chốt `def`;
        // `extend_liveness` kéo mọi spec tới op cuối.
        if let Some(decode) = &lowered.infer_decode {
            table.touch(&decode.input_name, 1, decode.input_bound, DType::I64, 2, 0);
            table.touch(
                &decode.output_name,
                decode.output_bound,
                1,
                DType::I64,
                2,
                0,
            );
        }
        table
    }

    /// Thêm tensor riêng của bản khối ở các op `ops` và trả binding của chúng:
    /// chúng không vào `shapes`/`order` nên vòng fill, báo cáo và checkpoint không
    /// thấy. Tensor của chương trình sống tới op cuối của bản khối nên không chung
    /// byte với tensor nào của nó. Gọi sau `extend_liveness`.
    fn add_block(&mut self, calls: &[LoweredCall], ops: &Range<u32>) -> Vec<TensorBinding> {
        let mut block = TensorTable::default();
        let mut written: HashSet<&str> = HashSet::new();
        for (step, call) in ops.clone().zip(calls) {
            block.touch_call(call, step);
            written.extend(call.written_names().into_iter().flatten());
        }
        for spec in &mut self.specs {
            spec.last = ops.end - 1;
        }
        let own = |name: &String| !self.shapes.contains_key(name);
        block.order.retain(own);
        for mut spec in block.specs {
            if self.shapes.contains_key(&spec.name) {
                continue;
            }
            if !written.contains(spec.name.as_str()) {
                spec.def = ops.start; // vòng decode ghi trước mỗi lượt
            }
            self.specs.push(spec);
        }
        forward_bindings(&block.order, &block.shapes, &[])
    }

    /// Đăng ký đầu tiên thắng cho `def`/shape; mỗi lần tensor xuất hiện (kể
    /// cả làm đích) thì nới `last` tới step đó. Trước đây `last == def`
    /// luôn: verifier binary (n1) đòi cả ba toán hạng cùng sống tại
    /// op_index, nên đích làm đầu vào của op sau (x trong `y = x * c`)
    /// phải sống tới op đó. Matmul từng qua được vì verifier không kiểm
    /// liveness cho matmul, nhưng đi cùng một quy tắc cho cả hai loại.
    fn touch(&mut self, name: &str, rows: u64, cols: u64, dtype: DType, ndim: u8, step: u32) {
        if !self.shapes.contains_key(name) {
            self.shapes
                .insert(name.to_string(), (rows, cols, dtype, ndim));
            self.order.push(name.to_string());
            self.spec_idx.insert(name.to_string(), self.specs.len());
            self.specs.push(TensorSpec::new(
                name,
                rows.saturating_mul(cols).saturating_mul(elem_size(dtype)),
                step,
                step,
            ));
        } else if let Some(spec) = self.spec_idx.get(name).and_then(|&i| self.specs.get_mut(i)) {
            spec.last = spec.last.max(step);
        }
    }

    /// Chạm mọi tensor của `call` tại op `step`.
    fn touch_call(&mut self, call: &LoweredCall, step: u32) {
        match call {
            LoweredCall::Matmul { .. }
            | LoweredCall::Embedding { .. }
            | LoweredCall::DenseAttn { .. } => self.touch_matrix_ops(call, step),
            LoweredCall::Binary { .. }
            | LoweredCall::Unary { .. }
            | LoweredCall::Compare { .. }
            | LoweredCall::Cast { .. } => self.touch_elementwise(call, step),
            LoweredCall::Scalar { .. }
            | LoweredCall::MaskedFill { .. }
            | LoweredCall::Copy { .. } => self.touch_constant_ops(call, step),
            LoweredCall::Softmax { .. }
            | LoweredCall::Norm { .. }
            | LoweredCall::Rope { .. }
            | LoweredCall::Topk { .. } => self.touch_last_dim(call, step),
            LoweredCall::Reduce { .. }
            | LoweredCall::Argmax { .. }
            | LoweredCall::CrossEntropy { .. }
            | LoweredCall::Sample { .. } => self.touch_reduction(call, step),
            LoweredCall::PagedAttn { .. } | LoweredCall::PagedKvWrite { .. } => {
                self.touch_paged(call, step)
            }
        }
    }

    /// Matmul, embedding và dense attention: shape đích ghép từ nhiều toán hạng.
    fn touch_matrix_ops(&mut self, call: &LoweredCall, step: u32) {
        match call {
            LoweredCall::Matmul {
                lhs,
                rhs,
                dest,
                rows,
                inner,
                cols,
            } => {
                self.touch(lhs, *rows, *inner, DType::F32, 2, step);
                self.touch(rhs, *inner, *cols, DType::F32, 2, step);
                // out cùng sống với a/b qua chính lời gọi này; đặt last khác sẽ khiến
                // planner trùng offset out với input và kernel trả MLL_E_ALIAS.
                self.touch(dest, *rows, *cols, DType::F32, 2, step);
            }
            LoweredCall::Embedding {
                idx,
                idx_dtype,
                idx_ndim,
                weight,
                dest,
                idx_rows,
                idx_cols,
                weight_rows,
                weight_cols,
            } => {
                self.touch(idx, *idx_rows, *idx_cols, *idx_dtype, *idx_ndim, step);
                self.touch(weight, *weight_rows, *weight_cols, DType::F32, 2, step);
                // Không tràn: lowering đã kiểm `idx_cols.checked_mul(weight_cols)`
                // trước khi dựng LoweredCall::Embedding.
                self.touch(
                    dest,
                    *idx_rows,
                    *idx_cols * *weight_cols,
                    DType::F32,
                    2,
                    step,
                );
            }
            LoweredCall::DenseAttn {
                q,
                k,
                v,
                dest,
                rows,
                cols,
                s_rows,
                ..
            } => {
                // q/dest là [L, D], k/v là [S, D] (rows/cols là của q,
                // s_rows là của k — như cos_rows của rope, chạm với
                // shape thật để TensorSpec đúng cỡ kể cả khi S == 0).
                self.touch(q, *rows, *cols, DType::F32, 2, step);
                self.touch(k, *s_rows, *cols, DType::F32, 2, step);
                self.touch(v, *s_rows, *cols, DType::F32, 2, step);
                self.touch(dest, *rows, *cols, DType::F32, 2, step);
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }

    /// Op từng phần tử: hai ngôi, một ngôi, so sánh và cast.
    fn touch_elementwise(&mut self, call: &LoweredCall, step: u32) {
        match call {
            LoweredCall::Binary {
                lhs,
                rhs,
                dest,
                rows,
                cols,
                lhs_shape,
                rhs_shape,
                ..
            } => {
                self.touch(lhs, lhs_shape.0, lhs_shape.1, DType::F32, 2, step);
                self.touch(rhs, rhs_shape.0, rhs_shape.1, DType::F32, 2, step);
                // Cùng mẫu đăng ký khoảng sống như matmul ở trên.
                self.touch(dest, *rows, *cols, DType::F32, 2, step);
            }
            LoweredCall::Unary {
                src,
                dest,
                rows,
                cols,
                ..
            } => {
                self.touch(src, *rows, *cols, DType::F32, 2, step);
                self.touch(dest, *rows, *cols, DType::F32, 2, step);
            }
            LoweredCall::Compare {
                lhs,
                rhs,
                dest,
                op,
                rows,
                cols,
            } => {
                let out_dtype = match op {
                    CompareOpKind::Eq | CompareOpKind::Lt => DType::Bool,
                    CompareOpKind::Minimum | CompareOpKind::Maximum => DType::F32,
                };
                self.touch(lhs, *rows, *cols, DType::F32, 2, step);
                self.touch(rhs, *rows, *cols, DType::F32, 2, step);
                self.touch(dest, *rows, *cols, out_dtype, 2, step);
            }
            LoweredCall::Cast {
                src,
                src_dtype,
                dest,
                target,
                rows,
                cols,
            } => {
                self.touch(src, *rows, *cols, *src_dtype, 2, step);
                self.touch(dest, *rows, *cols, *target, 2, step);
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }

    /// scale/axpy, masked_fill (kèm một hằng số) và copy.
    fn touch_constant_ops(&mut self, call: &LoweredCall, step: u32) {
        match call {
            LoweredCall::Scalar {
                kind,
                dest,
                x,
                y,
                rows,
                cols,
                ..
            } => {
                match kind {
                    ScaleAxpyKind::Scale => {
                        self.touch(x, *rows, *cols, DType::F32, 2, step);
                        self.touch(dest, *rows, *cols, DType::F32, 2, step);
                    }
                    ScaleAxpyKind::Axpy => {
                        // dest == y (ép tại lowering) nên chạm y một lần là
                        // đủ cho cả đầu vào inout lẫn đích.
                        let y_name = y.as_deref().unwrap_or(dest.as_str());
                        self.touch(y_name, *rows, *cols, DType::F32, 2, step);
                        self.touch(x, *rows, *cols, DType::F32, 2, step);
                    }
                }
            }
            LoweredCall::MaskedFill {
                x,
                mask,
                dest,
                rows,
                cols,
                ..
            } => {
                self.touch(x, *rows, *cols, DType::F32, 2, step);
                self.touch(mask, *rows, *cols, DType::Bool, 2, step);
                self.touch(dest, *rows, *cols, DType::F32, 2, step);
            }
            LoweredCall::Copy {
                dest,
                src,
                rows,
                cols,
                ..
            } => {
                self.touch(src, *rows, *cols, DType::F32, 2, step);
                self.touch(dest, *rows, *cols, DType::F32, 2, step);
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }

    /// Op chạy theo chiều cuối: softmax, norm, rope và topk.
    fn touch_last_dim(&mut self, call: &LoweredCall, step: u32) {
        match call {
            LoweredCall::Softmax {
                src,
                dest,
                rows,
                cols,
            } => {
                self.touch(src, *rows, *cols, DType::F32, 2, step);
                self.touch(dest, *rows, *cols, DType::F32, 2, step);
            }
            LoweredCall::Norm {
                x,
                weight,
                bias,
                dest,
                rows,
                cols,
                ..
            } => {
                // weight/bias là [1, D] đã khai báo; chạm với shape thật
                // của chúng (đã kiểm tại lowering) để TensorSpec đúng cỡ.
                // Spec của call (xem dưới) dùng stride0 = cols_x cho x/out
                // và cols (== D) cho weight/bias với rows == 1.
                self.touch(x, *rows, *cols, DType::F32, 2, step);
                self.touch(weight, 1, *cols, DType::F32, 2, step);
                if let Some(b) = bias {
                    self.touch(b, 1, *cols, DType::F32, 2, step);
                }
                self.touch(dest, *rows, *cols, DType::F32, 2, step);
            }
            LoweredCall::Rope {
                x,
                cos,
                sin,
                cos_rows,
                sin_rows,
                dest,
                rows,
                cols,
                heads,
            } => {
                // cos/sin chạm với rows khai báo thật (đã kiểm tại
                // lowering: rows == 1 hoặc == x.rows, cols == x.cols/heads/2)
                // để TensorSpec và binding đúng cỡ/shape; spec của call
                // (xem dưới) dùng cùng rows.
                let half = *cols / 2 / *heads;
                self.touch(x, *rows, *cols, DType::F32, 2, step);
                self.touch(cos, *cos_rows, half, DType::F32, 2, step);
                self.touch(sin, *sin_rows, half, DType::F32, 2, step);
                self.touch(dest, *rows, *cols, DType::F32, 2, step);
            }
            LoweredCall::Topk {
                values,
                indices,
                x,
                k,
                rows,
                cols,
                ..
            } => {
                // x là [R, C] (cols của variant); cả hai đích là [R, k]
                // với slot u64 kẹp về 0 khi k âm (planner chặn miền k
                // typed trước khi kiểm cols == k, như spec cols = 0
                // trong test planner k âm).
                let k_cols = u64::try_from(*k).unwrap_or(0);
                self.touch(x, *rows, *cols, DType::F32, 2, step);
                self.touch(values, *rows, k_cols, DType::F32, 2, step);
                self.touch(indices, *rows, k_cols, DType::I64, 2, step);
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }

    /// Op rút về scalar hay chỉ số: reduce, argmax, cross entropy và sample.
    fn touch_reduction(&mut self, call: &LoweredCall, step: u32) {
        match call {
            LoweredCall::Reduce {
                dest,
                src,
                rows,
                cols,
                ..
            } => {
                self.touch(src, *rows, *cols, DType::F32, 2, step);
                // Scalar dest: 1x1 ndim 0 — TensorSpec = 1*1*4 bytes.
                self.touch(dest, 1, 1, DType::F32, 0, step);
            }
            LoweredCall::CrossEntropy {
                dest,
                logits,
                target,
                rows,
                cols,
            } => {
                self.touch(logits, *rows, *cols, DType::F32, 2, step);
                // Target 1-D [n] (rows = n, cols = 1), binding ndim 1.
                self.touch(target, *rows, 1, DType::I64, 1, step);
                // Scalar dest: 1x1 ndim 0 như reduce.
                self.touch(dest, 1, 1, DType::F32, 0, step);
            }
            LoweredCall::Argmax {
                dest,
                x,
                rows,
                cols,
                ..
            } => {
                self.touch(x, *rows, *cols, DType::F32, 2, step);
                // Scalar i64 dest: 1x1 ndim 0 — TensorSpec = 1*1*8 bytes.
                self.touch(dest, 1, 1, DType::I64, 0, step);
            }
            LoweredCall::Sample {
                dest,
                logits,
                top_k,
                rows,
                cols,
                dest_ndim,
                ..
            } => {
                self.touch(logits, *rows, *cols, DType::F32, 2, step);
                // `top_k = 1` chạy argmax (xem `push_sample`) nhưng đích giữ
                // shape của sample (`dest_ndim`, một phần tử).
                if *top_k == 1 {
                    self.touch(dest, 1, 1, DType::I64, *dest_ndim, step);
                } else {
                    self.touch(dest, *rows, 1, DType::I64, 2, step);
                }
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }

    /// Paged attention và paged KV write (kv_cache nằm trong pool, không trong arena).
    fn touch_paged(&mut self, call: &LoweredCall, step: u32) {
        let (rows, cols) = call.paged_flat_shape();
        match call {
            LoweredCall::PagedAttn {
                dest,
                q,
                block_table,
                tok_seq,
                ctx_len,
                block_rows,
                block_cols,
                tok_rows,
                ..
            } => {
                // q/dest phẳng [N*H_Q, D]; block_table [1, M] thật;
                // tok_seq/ctx_len [N, 1] với N = tok_rows đã chốt ở
                // lowering (tok_rows == ctx rows tại đó).
                self.touch(q, rows, cols, DType::F32, 2, step);
                self.touch(block_table, *block_rows, *block_cols, DType::I32, 2, step);
                self.touch(tok_seq, *tok_rows, 1, DType::I32, 2, step);
                self.touch(ctx_len, *tok_rows, 1, DType::I32, 2, step);
                self.touch(dest, rows, cols, DType::F32, 2, step);
            }
            LoweredCall::PagedKvWrite {
                k_new,
                v_new,
                block_table,
                tok_seq,
                tok_pos,
                block_rows,
                block_cols,
                tok_rows,
                ..
            } => {
                // Không có arena out: chạm đúng năm toán hạng arena
                // (k_new/v_new phẳng [Ntok*H_KV, D], block_table [1, M],
                // tok_seq/tok_pos [Ntok, 1]).
                self.touch(k_new, rows, cols, DType::F32, 2, step);
                self.touch(v_new, rows, cols, DType::F32, 2, step);
                self.touch(block_table, *block_rows, *block_cols, DType::I32, 2, step);
                self.touch(tok_seq, *tok_rows, 1, DType::I32, 2, step);
                self.touch(tok_pos, *tok_rows, 1, DType::I32, 2, step);
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }
}

/// Lệnh checkpoint chỉ chạm tensor có slot arena; tên lạ hay lệnh không chạm
/// tensor nào là lỗi ngay, trước mọi việc lập kế hoạch.
fn check_checkpoint_slots(lowered: &LoweredProgram, shapes: &Shapes) -> Result<(), DriverFailure> {
    // Tên trong danh sách phải có slot arena (một op nào đó dùng nó).
    for io in [&lowered.checkpoint_load, &lowered.checkpoint_save]
        .into_iter()
        .flatten()
    {
        for name in io.names.iter().flatten() {
            if !shapes.contains_key(name) {
                return Err(unsupported(format!(
                    "checkpoint tensor {name} is not used by any lowered op, so it has no arena slot"
                ))
                .at(io.span));
            }
        }
    }
    // Dạng không danh sách chỉ thấy tensor của khối chứa lệnh: khối đó không
    // có tensor nào trong arena thì lệnh sẽ nạp/lưu rỗng mà vẫn báo thành công.
    for (command, io) in [
        ("load_checkpoint", &lowered.checkpoint_load),
        ("save_checkpoint", &lowered.checkpoint_save),
    ] {
        if let Some(io) = io
            && io.names.is_none()
            && !shapes.keys().any(|name| io.covers(name))
        {
            return Err(unsupported(format!(
                "`{command}` without a name list covers only the tensors of its own block, and that block has none in the arena; move `{command}` into the block whose tensors it is meant for"
            ))
            .at(io.span));
        }
    }
    Ok(())
}

/// Mở rộng khoảng sống tự nhiên của từng spec cho những lần driver đọc ghi arena
/// ngoài các op. Trả tập tensor mà vòng fill không được điền mẫu
/// (`PreparedPlan::prewritten`).
fn extend_liveness(lowered: &LoweredProgram, specs: &mut [TensorSpec]) -> HashSet<String> {
    let calls = &lowered.calls;
    // Khoảng sống (thay cách "giữ mọi tensor tới op cuối").
    // `touch` cho mỗi tensor khoảng sống tự nhiên [lần chạm đầu,
    // lần chạm cuối]. Khoảng đó chưa đủ cho driver, vì driver đọc ghi arena
    // NGOÀI các op, còn planner đặt tensor khác (kể cả bản copy autocast chỉ
    // sống tại op của nó) vào vùng của một tensor chưa tới `def`. Nên:
    // (a) ô nào driver ghi ngoài op thì sống từ op 0, ở cả hai quy tắc dưới
    //     (`driver_written`): input (đọc trước, hoặc ở cùng op với, lần ghi
    //     đầu, hay không bao giờ bị ghi; vòng fill điền mẫu trước khi chạy),
    //     đích của op không ghi đủ vùng đích
    //     (`LoweredCall::writes_whole_dest`), tensor nạp từ tok, tensor nạp có
    //     tên từ checkpoint, tensor có khởi tạo trọng số (vòng fill ghi cả khi
    //     op ghi đè nó trước khi đọc), ô vòng decode ghi (`s.last`...) và ô đầu thân của biến mang
    //     sang (`decode.rs` ghi chúng giữa các bước). `load_checkpoint` không
    //     danh sách ghi được cả tensor do chương trình tính, nên khi đó mọi
    //     tensor sống từ op 0;
    // (b) ô nào driver đọc sau vòng chạy thì sống tới op cuối: backward đọc lại
    //     tensor forward, checkpoint save đọc arena, vòng decode đọc `next`, ô
    //     cuối thân rồi chạy lại thân trên cùng arena.
    // Quy tắc hẹp áp khi chương trình không có backward, checkpoint load/save
    // không danh sách, infer decode hay `sample`: chỉ tensor ở (a) sống từ op 0
    // và chỉ tensor trong danh sách lưu sống tới op cuối. Tensor còn lại bị ghi
    // trước mọi lần đọc, giữ khoảng sống tự nhiên và vào `prewritten` để vòng
    // fill không điền mẫu (op sinh ra nó ghi đủ vùng trước). Snapshot từng đích
    // đọc ngay khi op của nó xong, lúc tensor còn sống, nên không cần nới
    // `last`. Chương trình còn lại mở rộng MỌI tensor tới op cuối: hai tensor
    // khai báo không chung byte, chỉ bản copy của planner còn dùng được vùng
    // chưa tới `def` (có `backward` thì bản copy cũng sống tới op cuối).
    let listed = |io: &Option<CheckpointIo>| io.as_ref().is_none_or(|c| c.names.is_some());
    let mut prewritten: HashSet<String> = HashSet::new();
    let narrow_liveness = lowered.backward.is_none()
        && listed(&lowered.checkpoint_load)
        && listed(&lowered.checkpoint_save)
        && lowered.infer_decode.is_none()
        && !calls
            .iter()
            .any(|c| matches!(c, LoweredCall::Sample { .. }));
    // Lần đọc và lần ghi đầu của mỗi tên, theo `op_index`.
    let mut first_read: HashMap<&str, usize> = HashMap::new();
    let mut first_write: HashMap<&str, usize> = HashMap::new();
    let mut partial_dests: HashSet<&str> = HashSet::new();
    for (i, c) in calls.iter().enumerate() {
        for n in c.operand_names() {
            first_read.entry(n).or_insert(i);
        }
        for n in c.written_names().into_iter().flatten() {
            first_write.entry(n).or_insert(i);
            if !c.writes_whole_dest() {
                partial_dests.insert(n);
            }
        }
    }
    let tok_names: HashSet<&str> = lowered
        .tok_loads
        .iter()
        .flat_map(|l| [l.input_name.as_str(), l.target_name.as_str()])
        .collect();
    let load_names: HashSet<&str> = lowered
        .checkpoint_load
        .iter()
        .flat_map(|c| c.names.iter().flatten())
        .map(String::as_str)
        .collect();
    // Ô vòng decode ghi: `loop_inputs` và ô đầu thân của biến mang sang.
    let loop_slots: HashSet<&str> = lowered
        .infer_decode
        .iter()
        .flat_map(|d| {
            let heads = d.carry.iter().map(|(head, _)| head.as_str());
            d.loop_inputs().chain(heads)
        })
        .collect();
    // Tensor driver ghi ngoài các op (mục (a) ở trên).
    let driver_written = |name: &str| {
        let r = first_read.get(name).copied().unwrap_or(usize::MAX);
        let w = first_write.get(name).copied().unwrap_or(usize::MAX);
        r <= w
            || partial_dests.contains(name)
            || tok_names.contains(name)
            || load_names.contains(name)
            || loop_slots.contains(name)
            || lowered.weight_inits.contains_key(name)
    };
    let final_step = u32::try_from(calls.len().saturating_sub(1)).unwrap_or(u32::MAX);
    if narrow_liveness {
        let save_names: HashSet<&str> = lowered
            .checkpoint_save
            .iter()
            .flat_map(|c| c.names.iter().flatten())
            .map(String::as_str)
            .collect();
        for spec in specs.iter_mut() {
            if driver_written(&spec.name) {
                spec.def = 0;
            } else {
                prewritten.insert(spec.name.clone());
            }
            if save_names.contains(spec.name.as_str()) {
                spec.last = spec.last.max(final_step);
            }
        }
    } else {
        let load_all = lowered
            .checkpoint_load
            .as_ref()
            .is_some_and(|c| c.names.is_none());
        for spec in specs.iter_mut() {
            if load_all || driver_written(&spec.name) {
                spec.def = 0;
            }
            spec.last = spec.last.max(final_step);
        }
    }
    prewritten
}

/// Byte bộ nhớ thiết bị lớn nhất một matmul 4 byte/phần tử đủ lớn để lên GPU cần (0 khi không
/// có). Matmul bf16/f16 chạy CPU nên ước này không thiếu.
fn gpu_device_bytes(matmuls: &[MatmulCallSpec]) -> u64 {
    let dim = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
    matmuls
        .iter()
        .filter(|mm| mm.a.element_size_bytes == 4)
        .filter(|mm| mll_backend_cpu::gpu::offloads(dim(mm.a.rows), dim(mm.b.cols), dim(mm.a.cols)))
        .map(|mm| mll_backend_cpu::gpu::matmul_device_bytes(mm.a.rows, mm.a.cols, mm.b.cols))
        .max()
        .unwrap_or(0)
}

/// Đầu vào của planner: cấu hình từ khối `memory:` đã kiểm tổ hợp, đường kernel
/// theo `MLL_KERNEL_PATH` (kèm cờ lane gpu).
fn session_plan_input(lowered: &LoweredProgram) -> Result<(SessionPlanInput, bool), DriverFailure> {
    let mut config = plan_config_for(lowered.memory.as_ref());
    // Thang loss của TrainMemory (None khi không có).
    config.loss_scale = lowered.loss_scale;
    // Autocast của cùng khối memory, chỉ cho matmul của khối đó; planner chèn
    // cast quanh matmul, runner xử lý out ở dtype đích.
    config.autocast = lowered.autocast;
    config.autocast_ops = lowered.autocast_ops.clone();
    // Backward của matmul đọc lại bản copy đầu vào sau forward: giữ sống
    // chúng tới op cuối của step khi chương trình có `backward`.
    config.retain_matmul_copies = lowered.backward.is_some();
    let (kernel_path, gpu) = kernel_path_from_env()?;
    mll_backend_cpu::codegen::set_mode(codegen_from_env()?);
    let input = SessionPlanInput {
        config,
        kernel_path,
        thread_count: 1,
    };
    // Planner không gọi `validate_plan_config` (chỉ căn lề/autocast): kiểm
    // tổ hợp cấu hình trước khi lập plan; `check_budget` dưới kiểm lại.
    validate_plan_config(&input.config).map_err(|e| budget_failure(&e))?;
    Ok((input, gpu))
}

/// Spec lời gọi cho planner, mỗi loại op một danh sách theo thứ tự `op_index`;
/// tên trường theo [`PlanCalls`].
#[derive(Default)]
struct CallSpecs {
    matmuls: Vec<MatmulCallSpec>,
    binaries: Vec<BinaryCallSpec>,
    unaries: Vec<UnaryCallSpec>,
    compares: Vec<CompareCallSpec>,
    casts: Vec<CastCallSpec>,
    scalars: Vec<ScaleAxpyCallSpec>,
    softmaxes: Vec<SoftmaxCallSpec>,
    norms: Vec<NormCallSpec>,
    reduces: Vec<ReduceCallSpec>,
    embeddings: Vec<EmbeddingCallSpec>,
    cross_entropies: Vec<CrossEntropyCallSpec>,
    masked_fills: Vec<MaskedFillCallSpec>,
    ropes: Vec<RopeCallSpec>,
    argmaxes: Vec<ArgmaxCallSpec>,
    dense_attns: Vec<DenseAttnCallSpec>,
    samples: Vec<SampleCallSpec>,
    copies: Vec<CopyCallSpec>,
    topks: Vec<TopkCallSpec>,
    attns: Vec<PagedAttnCallSpec>,
    kv_writes: Vec<PagedKvWriteCallSpec>,
}

impl CallSpecs {
    /// Dừng ở lời gọi sai đầu tiên (chỉ `sample` có phép kiểm riêng ở đây).
    fn of_calls(calls: &[LoweredCall], spans: &[Span]) -> Result<Self, DriverFailure> {
        let mut specs = CallSpecs::default();
        for (idx, call) in calls.iter().enumerate() {
            specs.push(idx, call).at(spans.get(idx).copied())?;
        }
        Ok(specs)
    }

    /// Nối spec của `call` (op thứ `idx`) vào danh sách của loại op đó.
    fn push(&mut self, idx: usize, call: &LoweredCall) -> Result<(), DriverFailure> {
        match call {
            LoweredCall::Matmul { .. }
            | LoweredCall::Embedding { .. }
            | LoweredCall::DenseAttn { .. } => self.push_matrix_ops(idx, call),
            LoweredCall::Binary { .. }
            | LoweredCall::Unary { .. }
            | LoweredCall::Compare { .. }
            | LoweredCall::Cast { .. } => self.push_elementwise(idx, call),
            LoweredCall::Scalar { .. }
            | LoweredCall::MaskedFill { .. }
            | LoweredCall::Copy { .. } => self.push_constant_ops(idx, call),
            LoweredCall::Softmax { .. }
            | LoweredCall::Norm { .. }
            | LoweredCall::Rope { .. }
            | LoweredCall::Topk { .. } => self.push_last_dim(idx, call),
            LoweredCall::Reduce { .. }
            | LoweredCall::Argmax { .. }
            | LoweredCall::CrossEntropy { .. } => self.push_reduction(idx, call),
            LoweredCall::Sample { .. } => self.push_sample(idx, call)?,
            LoweredCall::PagedAttn { .. } | LoweredCall::PagedKvWrite { .. } => {
                self.push_paged(idx, call)
            }
        }
        Ok(())
    }

    /// Matmul, embedding và dense attention.
    fn push_matrix_ops(&mut self, idx: usize, call: &LoweredCall) {
        let op_index = idx as u32;
        match call {
            LoweredCall::Matmul {
                dest,
                lhs,
                rhs,
                rows,
                inner,
                cols,
            } => {
                self.matmuls.push(MatmulCallSpec {
                    id: format!("call{}", self.matmuls.len()),
                    op_index,
                    a: MatmulOperandSpec {
                        tensor: lhs.clone(),
                        rows: *rows,
                        cols: *inner,
                        stride0: *inner as i64,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                    b: MatmulOperandSpec {
                        tensor: rhs.clone(),
                        rows: *inner,
                        cols: *cols,
                        stride0: *cols as i64,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                    out: MatmulOperandSpec {
                        tensor: dest.clone(),
                        rows: *rows,
                        cols: *cols,
                        stride0: *cols as i64,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                });
            }
            LoweredCall::Embedding {
                dest,
                idx,
                idx_dtype,
                weight,
                idx_rows,
                idx_cols,
                weight_rows,
                weight_cols,
                ..
            } => {
                // CLI v1: cả ba toán hạng liên tục (cols, 1) khớp binding
                // toàn cục; idx là i32 (4 byte) hoặc i64 (8 byte) theo
                // dtype đã khai báo, weight/out f32. idx 0-D giữ descriptor 0-D;
                // dispatcher đưa out `[1, D]` về `[D]` cho kernel.
                let idx_op = EmbeddingOperandSpec {
                    tensor: idx.clone(),
                    rows: *idx_rows,
                    cols: *idx_cols,
                    stride0: *idx_cols as i64,
                    stride1: 1,
                    element_size_bytes: elem_size(*idx_dtype),
                };
                let weight_op = EmbeddingOperandSpec {
                    tensor: weight.clone(),
                    rows: *weight_rows,
                    cols: *weight_cols,
                    stride0: *weight_cols as i64,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                // Không tràn: lowering đã kiểm `idx_cols.checked_mul(weight_cols)`
                // trước khi dựng LoweredCall::Embedding.
                let out_cols = *idx_cols * *weight_cols;
                let out_op = EmbeddingOperandSpec {
                    tensor: dest.clone(),
                    rows: *idx_rows,
                    cols: out_cols,
                    stride0: out_cols as i64,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                self.embeddings.push(EmbeddingCallSpec {
                    id: format!("em{}", self.embeddings.len()),
                    op_index,
                    idx: idx_op,
                    weight: weight_op,
                    out: out_op,
                });
            }
            LoweredCall::DenseAttn {
                dest,
                q,
                k,
                v,
                scale,
                is_causal,
                rows,
                cols,
                s_rows,
            } => {
                // CLI v1: cả bốn toán hạng liên tục (cols, 1) elem 4 khớp
                // binding toàn cục; q/out là [L, D] = [rows, cols], k/v
                // là [S, D] = [s_rows, cols].
                let operand = |tensor: &str, rows: u64, cols: u64| DenseAttnOperandSpec {
                    tensor: tensor.to_string(),
                    rows,
                    cols,
                    stride0: cols as i64,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                self.dense_attns.push(DenseAttnCallSpec {
                    id: format!("da{idx}"),
                    op_index,
                    q: operand(q, *rows, *cols),
                    k: operand(k, *s_rows, *cols),
                    v: operand(v, *s_rows, *cols),
                    out: operand(dest, *rows, *cols),
                    scale: *scale,
                    is_causal: *is_causal,
                });
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }

    /// Binary, unary, so sánh và cast.
    fn push_elementwise(&mut self, idx: usize, call: &LoweredCall) {
        let op_index = idx as u32;
        match call {
            LoweredCall::Binary {
                dest,
                lhs,
                rhs,
                op,
                rows,
                cols,
                lhs_shape,
                rhs_shape,
            } => {
                let operand = |tensor: &str, (rows, cols): (u64, u64)| BinaryOperandSpec {
                    tensor: tensor.to_string(),
                    rows,
                    cols,
                    stride0: cols as i64,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                self.binaries.push(BinaryCallSpec {
                    id: format!("bin{}", self.binaries.len()),
                    op_index,
                    op: *op,
                    a: operand(lhs, *lhs_shape),
                    b: operand(rhs, *rhs_shape),
                    out: operand(dest, (*rows, *cols)),
                });
            }
            LoweredCall::Unary {
                dest,
                src,
                op,
                rows,
                cols,
            } => {
                let operand = |tensor: &str| UnaryOperandSpec {
                    tensor: tensor.to_string(),
                    rows: *rows,
                    cols: *cols,
                    stride0: *cols as i64,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                self.unaries.push(UnaryCallSpec {
                    id: format!("un{}", self.unaries.len()),
                    op_index,
                    op: *op,
                    x: operand(src),
                    out: operand(dest),
                });
            }
            LoweredCall::Compare {
                dest,
                lhs,
                rhs,
                op,
                rows,
                cols,
            } => {
                // v1 restriction: operand shapes equal out shape, so
                // contiguous strides (cols, 1) match both the spec and the
                // per-tensor binding. Broadcast strides are rejected at
                // lowering (see the module doc of main.rs).
                let out_dtype = match op {
                    CompareOpKind::Eq | CompareOpKind::Lt => DType::Bool,
                    CompareOpKind::Minimum | CompareOpKind::Maximum => DType::F32,
                };
                let operand = |tensor: &str, dtype: DType| CompareOperandSpec {
                    tensor: tensor.to_string(),
                    rows: *rows,
                    cols: *cols,
                    stride0: *cols as i64,
                    stride1: 1,
                    element_size_bytes: elem_size(dtype),
                };
                self.compares.push(CompareCallSpec {
                    id: format!("cmp{}", self.compares.len()),
                    op_index,
                    op: *op,
                    a: operand(lhs, DType::F32),
                    b: operand(rhs, DType::F32),
                    out: operand(dest, out_dtype),
                });
            }
            LoweredCall::Cast {
                dest,
                src,
                src_dtype,
                target,
                rows,
                cols,
            } => {
                let operand = |tensor: &str, dtype: DType| CastOperandSpec {
                    tensor: tensor.to_string(),
                    rows: *rows,
                    cols: *cols,
                    stride0: *cols as i64,
                    stride1: 1,
                    element_size_bytes: elem_size(dtype),
                };
                self.casts.push(CastCallSpec {
                    id: format!("cast{}", self.casts.len()),
                    op_index,
                    x: operand(src, *src_dtype),
                    out: operand(dest, *target),
                });
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }

    /// scale/axpy, masked_fill và copy.
    fn push_constant_ops(&mut self, idx: usize, call: &LoweredCall) {
        let op_index = idx as u32;
        match call {
            LoweredCall::Scalar {
                kind,
                dest,
                x,
                y,
                alpha,
                rows,
                cols,
            } => {
                // CLI v1: mọi toán hạng cùng shape và liên tục (cols, 1)
                // như các op elementwise khác; broadcast của planner
                // chưa hạ ở CLI (xem ghi chú module đầu `main.rs`).
                let operand = |tensor: &str| ScalarOperandSpec {
                    tensor: tensor.to_string(),
                    rows: *rows,
                    cols: *cols,
                    stride0: *cols as i64,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                let y_or_out = match kind {
                    ScaleAxpyKind::Scale => operand(dest),
                    ScaleAxpyKind::Axpy => operand(y.as_deref().unwrap_or(dest.as_str())),
                };
                self.scalars.push(ScaleAxpyCallSpec {
                    id: format!("sa{}", self.scalars.len()),
                    op_index,
                    kind: *kind,
                    alpha: *alpha,
                    x: operand(x),
                    y_or_out,
                });
            }
            LoweredCall::MaskedFill {
                dest,
                x,
                mask,
                value,
                rows,
                cols,
            } => {
                // CLI v1: x/out/mask liên tục (cols, 1) khớp binding toàn
                // cục; mask cùng shape với x nên stride mask cũng là
                // (cols, 1) với elem 1 (bool) — broadcast của planner chưa
                // hạ ở CLI (xem ghi chú ở lowering).
                let operand = |tensor: &str, elem: u64| MaskedFillOperandSpec {
                    tensor: tensor.to_string(),
                    rows: *rows,
                    cols: *cols,
                    stride0: *cols as i64,
                    stride1: 1,
                    element_size_bytes: elem,
                };
                self.masked_fills.push(MaskedFillCallSpec {
                    id: format!("mf{}", self.masked_fills.len()),
                    op_index,
                    value: *value,
                    x: operand(x, 4),
                    mask: operand(mask, 1),
                    out: operand(dest, 4),
                });
            }
            LoweredCall::Copy {
                dest,
                src,
                rows,
                cols,
                ..
            } => {
                // src/out cùng shape liên tục (cols, 1) elem 4 khớp
                // binding toàn cục f32.
                let operand = |tensor: &str| CopyOperandSpec {
                    tensor: tensor.to_string(),
                    rows: *rows,
                    cols: *cols,
                    stride0: *cols as i64,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                self.copies.push(CopyCallSpec {
                    id: format!("cp{idx}"),
                    op_index,
                    src: operand(src),
                    out: operand(dest),
                });
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }

    /// Softmax, norm, rope và topk.
    fn push_last_dim(&mut self, idx: usize, call: &LoweredCall) {
        let op_index = idx as u32;
        match call {
            LoweredCall::Softmax {
                dest,
                src,
                rows,
                cols,
            } => {
                let operand = |tensor: &str| SoftmaxOperandSpec {
                    tensor: tensor.to_string(),
                    rows: *rows,
                    cols: *cols,
                    stride0: *cols as i64,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                self.softmaxes.push(SoftmaxCallSpec {
                    id: format!("sm{}", self.softmaxes.len()),
                    op_index,
                    x: operand(src),
                    out: operand(dest),
                });
            }
            LoweredCall::Norm {
                kind,
                dest,
                x,
                weight,
                bias,
                eps,
                rows,
                cols,
            } => {
                // CLI v1: x/out liên tục (cols, 1) như softmax; weight/bias
                // là [1, D] liên tục (stride0 = D == cols, stride1 = 1) —
                // planner chấp nhận stride0 ∈ {cols, 0, 1} khi rows == 1
                // cho trọng số suy biến, ta gửi dạng liên tục thật.
                let operand = |tensor: &str, rows: u64, cols: u64| NormOperandSpec {
                    tensor: tensor.to_string(),
                    rows,
                    cols,
                    stride0: cols as i64,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                self.norms.push(NormCallSpec {
                    id: format!("nm{}", self.norms.len()),
                    op_index,
                    kind: *kind,
                    eps: *eps,
                    x: operand(x, *rows, *cols),
                    weight: operand(weight, 1, *cols),
                    out: operand(dest, *rows, *cols),
                    bias: bias.as_deref().map(|b| operand(b, 1, *cols)),
                });
            }
            LoweredCall::Rope {
                dest,
                x,
                cos,
                sin,
                cos_rows,
                sin_rows,
                rows,
                cols,
                heads,
            } => {
                // CLI v1: x/out liên tục (cols, 1) như masked_fill; cos/sin
                // liên tục (cols_of_cos, 1) với rows như khai báo — rows
                // == 1 thì binding stride [half, 1] được kernel đọc như
                // broadcast theo hàng (kernel tự tính stride hiệu dụng 0
                // cho chiều kích thước 1, xem ledger/rope.h); planner
                // chấp nhận stride0 = half cho rows == 1 (dạng liên tục).
                let half = *cols / 2 / *heads;
                let operand = |tensor: &str, rows: u64, cols: u64| RopeOperandSpec {
                    tensor: tensor.to_string(),
                    rows,
                    cols,
                    stride0: cols as i64,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                self.ropes.push(RopeCallSpec {
                    id: format!("rp{}", self.ropes.len()),
                    op_index,
                    x: operand(x, *rows, *cols),
                    cos: operand(cos, *cos_rows, half),
                    sin: operand(sin, *sin_rows, half),
                    out: operand(dest, *rows, *cols),
                    heads: *heads,
                });
            }
            LoweredCall::Topk {
                values,
                indices,
                x,
                k,
                rows,
                cols,
                ..
            } => {
                // x liên tục (C, 1) elem 4 khớp binding toàn cục; cả hai
                // đích [R, k] liên tục (k, 1) với values elem 4 (f32) và
                // indices elem 8 (i64). Slot cols của đích kẹp về 0 khi
                // k âm (xem touch ở trên) để planner chặn miền k typed;
                // `k` nguyên gốc mang vào spec.
                let k_cols = u64::try_from(*k).unwrap_or(0);
                let operand = |tensor: &str, r: u64, c: u64, elem: u64| TopkOperandSpec {
                    tensor: tensor.to_string(),
                    rows: r,
                    cols: c,
                    stride0: c as i64,
                    stride1: 1,
                    element_size_bytes: elem,
                };
                self.topks.push(TopkCallSpec {
                    id: format!("tk{idx}"),
                    op_index,
                    x: operand(x, *rows, *cols, 4),
                    values: operand(values, *rows, k_cols, 4),
                    indices: operand(indices, *rows, k_cols, 8),
                    k: *k,
                });
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }

    /// Reduce, argmax và cross entropy.
    fn push_reduction(&mut self, idx: usize, call: &LoweredCall) {
        let op_index = idx as u32;
        match call {
            LoweredCall::Reduce {
                kind,
                dest,
                src,
                rows,
                cols,
            } => {
                self.reduces.push(ReduceCallSpec {
                    id: format!("rd{}", self.reduces.len()),
                    op_index,
                    kind: *kind,
                    x: ReduceOperandSpec {
                        tensor: src.clone(),
                        rows: *rows,
                        cols: *cols,
                        stride0: *cols as i64,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                    out: ReduceOperandSpec {
                        tensor: dest.clone(),
                        rows: 1,
                        cols: 1,
                        stride0: 1,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                });
            }
            LoweredCall::CrossEntropy {
                dest,
                logits,
                target,
                rows,
                cols,
            } => {
                // logits f32 [n, C] liền, target i64 [n] biểu diễn [n, 1]
                // elem 8, out f32 0-D biểu diễn [1, 1] như reduce.
                use mll_core::plan::CrossEntropyOperandSpec;
                let operand = |t: &str, r: u64, c: u64, elem: u64| CrossEntropyOperandSpec {
                    tensor: t.to_string(),
                    rows: r,
                    cols: c,
                    stride0: c as i64,
                    stride1: 1,
                    element_size_bytes: elem,
                };
                self.cross_entropies.push(CrossEntropyCallSpec {
                    id: format!("ce{}", self.cross_entropies.len()),
                    op_index,
                    logits: operand(logits, *rows, *cols, 4),
                    target: operand(target, *rows, 1, 8),
                    out: operand(dest, 1, 1, 4),
                });
            }
            LoweredCall::Argmax {
                dest,
                x,
                rows,
                cols,
                ..
            } => {
                // x liên tục (cols, 1) elem 4 như reduce; out scalar
                // 1x1 stride (1, 1) elem 8 (i64).
                self.argmaxes.push(ArgmaxCallSpec {
                    id: format!("am{idx}"),
                    op_index,
                    x: ArgmaxOperandSpec {
                        tensor: x.clone(),
                        rows: *rows,
                        cols: *cols,
                        stride0: *cols as i64,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                    out: ArgmaxOperandSpec {
                        tensor: dest.clone(),
                        rows: 1,
                        cols: 1,
                        stride0: 1,
                        stride1: 1,
                        element_size_bytes: 8,
                    },
                });
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }

    /// Sample, kể cả dạng `top_k = 1` chạy argmax.
    fn push_sample(&mut self, idx: usize, call: &LoweredCall) -> Result<(), DriverFailure> {
        let op_index = idx as u32;
        match call {
            // `top_k = 1` là greedy ở mọi nơi trong CLI: chạy argmax
            // trên logits một hàng (lowering đòi đúng vậy) vào đích i64 một
            // phần tử (dispatcher đưa nó về scalar cho kernel argmax), kernel
            // sample không đổi. `temperature` vẫn phải hợp lệ như
            // khi gọi sample: cùng luật và cùng lỗi của planner. Dòng báo cáo
            // giữ lời gọi sample của nguồn.
            LoweredCall::Sample {
                dest,
                logits,
                temperature,
                top_k: 1,
                rows,
                cols,
                ..
            } => {
                let detail = if !temperature.is_finite() || *temperature <= 0.0 {
                    Some(format!(
                        "sample temperature {temperature} must be finite and > 0"
                    ))
                } else if temperature.abs() > f32::MAX as f64 {
                    Some(format!(
                        "sample temperature {temperature} exceeds f32::MAX for element size 4"
                    ))
                } else {
                    None
                };
                if let Some(detail) = detail {
                    let e = mll_core::plan::PlannerError::SampleShape {
                        call_id: format!("sp{idx}"),
                        detail,
                    };
                    return Err(DriverFailure::planner(&e));
                }
                self.argmaxes.push(ArgmaxCallSpec {
                    id: format!("am{idx}"),
                    op_index,
                    x: ArgmaxOperandSpec {
                        tensor: logits.clone(),
                        rows: *rows,
                        cols: *cols,
                        stride0: *cols as i64,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                    out: ArgmaxOperandSpec {
                        tensor: dest.clone(),
                        rows: 1,
                        cols: 1,
                        stride0: 1,
                        stride1: 1,
                        element_size_bytes: 8,
                    },
                });
            }
            LoweredCall::Sample {
                dest,
                logits,
                temperature,
                top_k,
                seed,
                rows,
                cols,
                ..
            } => {
                // logits liên tục (cols, 1) elem 4 khớp binding toàn
                // cục; out [R, 1] stride (1, 1) elem 8 (i64).
                self.samples.push(SampleCallSpec {
                    id: format!("sp{idx}"),
                    op_index,
                    logits: SampleOperandSpec {
                        tensor: logits.clone(),
                        rows: *rows,
                        cols: *cols,
                        stride0: *cols as i64,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                    out: SampleOperandSpec {
                        tensor: dest.clone(),
                        rows: *rows,
                        cols: 1,
                        stride0: 1,
                        stride1: 1,
                        element_size_bytes: 8,
                    },
                    temperature: *temperature,
                    top_k: *top_k,
                    seed: *seed,
                });
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
        Ok(())
    }

    /// Paged attention và paged KV write.
    fn push_paged(&mut self, idx: usize, call: &LoweredCall) {
        let op_index = idx as u32;
        match call {
            LoweredCall::PagedAttn {
                dest,
                q,
                block_table,
                tok_seq,
                ctx_len,
                scale,
                h_q,
                h_kv,
                page_tokens,
                rows,
                cols,
                block_rows,
                block_cols,
                tok_rows,
                cache: _,
            } => {
                // q/out liên tục (D, 1) elem 4 khớp binding phẳng;
                // block_table (M, 1) elem 4; tok_seq/ctx_len (1, 1)
                // elem 4. Số nguyên có dấu giữ ở LoweredCall; spec u64
                // kẹp âm/0 về 0 qua try_from để planner chặn miền typed
                // (h_q/h_kv/page_tokens >= 1, h_q % h_kv == 0).
                let vec_op = |tensor: &str| PagedOperandSpec {
                    tensor: tensor.to_string(),
                    rows: *tok_rows,
                    cols: 1,
                    stride0: 1,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                self.attns.push(PagedAttnCallSpec {
                    id: format!("pa{idx}"),
                    op_index,
                    q: PagedOperandSpec {
                        tensor: q.clone(),
                        rows: *rows,
                        cols: *cols,
                        stride0: *cols as i64,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                    out: PagedOperandSpec {
                        tensor: dest.clone(),
                        rows: *rows,
                        cols: *cols,
                        stride0: *cols as i64,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                    block_table: PagedOperandSpec {
                        tensor: block_table.clone(),
                        rows: *block_rows,
                        cols: *block_cols,
                        stride0: *block_cols as i64,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                    tok_seq: vec_op(tok_seq),
                    ctx_len: vec_op(ctx_len),
                    scale: *scale,
                    h_q: u64::try_from(*h_q).unwrap_or(0),
                    h_kv: u64::try_from(*h_kv).unwrap_or(0),
                    page_tokens: u64::try_from(*page_tokens).unwrap_or(0),
                });
            }
            LoweredCall::PagedKvWrite {
                k_new,
                v_new,
                block_table,
                tok_seq,
                tok_pos,
                h_kv,
                page_tokens,
                rows,
                cols,
                block_rows,
                block_cols,
                tok_rows,
                cache: _,
            } => {
                // k_new/v_new liên tục (D, 1) elem 4; block_table
                // (M, 1); tok_seq/tok_pos (1, 1) — cùng khuôn attn.
                let flat_op = |tensor: &str| PagedOperandSpec {
                    tensor: tensor.to_string(),
                    rows: *rows,
                    cols: *cols,
                    stride0: *cols as i64,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                let vec_op = |tensor: &str| PagedOperandSpec {
                    tensor: tensor.to_string(),
                    rows: *tok_rows,
                    cols: 1,
                    stride0: 1,
                    stride1: 1,
                    element_size_bytes: 4,
                };
                self.kv_writes.push(PagedKvWriteCallSpec {
                    id: format!("pk{idx}"),
                    op_index,
                    k_new: flat_op(k_new),
                    v_new: flat_op(v_new),
                    block_table: PagedOperandSpec {
                        tensor: block_table.clone(),
                        rows: *block_rows,
                        cols: *block_cols,
                        stride0: *block_cols as i64,
                        stride1: 1,
                        element_size_bytes: 4,
                    },
                    tok_seq: vec_op(tok_seq),
                    tok_pos: vec_op(tok_pos),
                    h_kv: u64::try_from(*h_kv).unwrap_or(0),
                    page_tokens: u64::try_from(*page_tokens).unwrap_or(0),
                });
            }
            _ => unreachable!("op outside this group: {}", call.symbol()),
        }
    }

    fn plan_calls(&self) -> PlanCalls<'_> {
        PlanCalls {
            matmuls: &self.matmuls,
            binaries: &self.binaries,
            unaries: &self.unaries,
            compares: &self.compares,
            casts: &self.casts,
            scalars: &self.scalars,
            softmaxes: &self.softmaxes,
            norms: &self.norms,
            reduces: &self.reduces,
            embeddings: &self.embeddings,
            cross_entropies: &self.cross_entropies,
            masked_fills: &self.masked_fills,
            ropes: &self.ropes,
            argmaxes: &self.argmaxes,
            dense_attns: &self.dense_attns,
            samples: &self.samples,
            copies: &self.copies,
            topks: &self.topks,
            attns: &self.attns,
            kv_writes: &self.kv_writes,
        }
    }
}

/// Lập kế hoạch bước rồi kiểm lại bằng verifier độc lập.
fn plan_and_verify(
    input: &SessionPlanInput,
    tensors: &[TensorSpec],
    calls: &CallSpecs,
    spans: &[Span],
) -> Result<StepPlan, DriverFailure> {
    let calls = calls.plan_calls();
    let plan = plan_step_calls(input, tensors, &calls).map_err(|e| {
        // Planner không phải verifier: ICE-0501 chỉ dành cho lỗi chồng
        // byte do verifier phát hiện; planner chối là N-0043 ở dòng của lời gọi.
        let op = e.call_id().and_then(|id| calls.op_index_of(id));
        DriverFailure::planner(&e).at(op.and_then(|op| spans.get(op as usize)).copied())
    })?;
    let errors = verify_step(&plan);
    if let Some(first) = errors.first() {
        return Err(DriverFailure::new(
            codes::consts::ICE_0501,
            format!("plan verification failed: {}", first.headline()),
            false,
        ));
    }
    Ok(plan)
}

/// Binding cho tensor tổng hợp của planner (`{call}:copy:a|b|out`):
/// CLI chỉ khai báo tensor thật nên các tên này không có trong
/// `shapes`. Shape lấy từ MatmulCallSpec tương ứng (cast giữ
/// shape, dest layout của planner luôn RowMajor); dtype là dtype
/// đích autocast khi tensor là đích cast nửa (size co về elem 2 từ
/// nguồn không phải elem 2), ngược lại là dtype của tensor nguồn.
fn synthetic_bindings(
    plan: &StepPlan,
    shapes: &Shapes,
    matmuls: &[MatmulCallSpec],
    autocast: Option<DType>,
) -> Vec<TensorBinding> {
    let mut bindings: Vec<TensorBinding> = Vec::new();
    for t in &plan.tensors {
        if shapes.contains_key(&t.name) {
            continue;
        }
        let Some((call_id, role)) = t.name.split_once(":copy:") else {
            continue;
        };
        let Some(spec) = matmuls.iter().find(|s| s.id == call_id) else {
            continue;
        };
        let operand = match role {
            "a" => &spec.a,
            "b" => &spec.b,
            "out" => &spec.out,
            _ => continue,
        };
        let (rows, cols) = (operand.rows, operand.cols);
        // Toán hạng matmul của CLI luôn là tensor thật; vắng thì không dựng
        // binding và runner báo thiếu binding typed.
        let Some(&(_, _, source_dtype, _)) = shapes.get(&operand.tensor) else {
            continue;
        };
        // So trên raw_size_bytes (chưa căn 64): size_bytes đã làm tròn
        // lên bội căn lề sẽ không bao giờ khớp numel*2 ở tensor nhỏ.
        let dtype = match autocast {
            Some(dest)
                if operand.element_size_bytes != 2
                    && t.raw_size_bytes == rows.saturating_mul(cols).saturating_mul(2) =>
            {
                dest
            }
            _ => source_dtype,
        };
        bindings.push(TensorBinding {
            name: t.name.clone(),
            dtype_code: dtype as i32,
            shape: vec![rows as i64, cols as i64],
            stride: vec![cols as i64, 1],
        });
    }
    bindings
}

/// Phần của kế hoạch chốt được khi kiểm ngân sách.
struct BudgetedRegions {
    blocks: RegionBlocks,
    train: Option<train::TrainPlan>,
    runner_scratch_bytes: u64,
}

/// Tính các khối vùng nhớ của chương trình (gồm vùng huấn luyện hoặc backward và
/// scratch của runner forward) rồi so với ngân sách khai báo.
fn budget_regions(
    lowered: &LoweredProgram,
    config: &PlanConfig,
    plan: &StepPlan,
    tensors: &TensorTable,
    synthetic_bindings: &[TensorBinding],
    paged_pool_len: u64,
) -> Result<BudgetedRegions, DriverFailure> {
    // Ngân sách khai báo (R-0110) tính trên khối thật của plan, trước query:
    // step của planner, metadata và dữ liệu pool, cộng vùng backward khi có
    // `backward(loss)` (arena grad vào `grads_bytes`, workspace của chuỗi
    // vào `scratch_bytes`), cỡ tính bằng đúng các hàm execute dùng.
    let mut blocks = RegionBlocks::from_step_plan(
        plan,
        RegionBlocks {
            weights_bytes: 0,
            grads_bytes: 0,
            optimizer_state_bytes: 0,
            staging_bytes: 0,
            step_bytes: 0,
            scratch_bytes: 0,
            paged_metadata_bytes: paged_metadata_bytes(&paged_config_for(
                lowered.infer_decode.as_ref(),
            )),
            paged_pool_bytes: paged_pool_len,
        },
    );
    // Có `optimizer:` thì vòng huấn luyện còn cần m, v của từng tham số
    // (`optimizer_state_bytes`); mọi lỗi dựng chuỗi và cỡ báo ngay tại đây,
    // trước bước đầu (`train::plan_session`).
    let mut train_plan: Option<train::TrainPlan> = None;
    if let Some(opt) = &lowered.optimizer {
        let forward = forward_bindings(&tensors.order, &tensors.shapes, synthetic_bindings);
        train_plan = Some(
            train::plan_session(
                plan,
                &forward,
                &tensors.shapes,
                lowered,
                opt,
                config,
                &mut blocks,
            )
            .at(lowered.optimizer_span)?,
        );
    } else if let Some(site) = &lowered.backward {
        let forward = forward_bindings(&tensors.order, &tensors.shapes, synthetic_bindings);
        // Lỗi dựng chuỗi backward không báo ở đây: execute gọi lại cùng các
        // hàm sau forward và báo đúng lỗi đó tại đúng chỗ như trước.
        if let Ok(layout) = backward_layout(plan, &forward, &tensors.shapes, site) {
            blocks.grads_bytes = layout.grad_bytes;
            // Workspace chỉ cần hỏi khi phần còn lại đã vừa ngân sách; vượt
            // rồi thì R-0110 đã chắc và không cấp vùng dò cỡ.
            if check_budget(config, &blocks).is_ok()
                && let Some(ws) = backward_workspace_probe(plan, &layout, &forward)
            {
                blocks.scratch_bytes = ws;
            }
        }
    }
    // Scratch của runner forward vào ngân sách, đúng cỡ execute cấp
    // (`run_step_scratch_bytes`, sàn workspace của plan, không còn tối thiểu
    // 1 MiB), cho cả vòng lặp lẫn chạy một lần; cộng (không lấy max) với
    // workspace backward ở trên. Vượt rồi thì R-0110 đã chắc, không cấp vùng
    // dò. Không dò ở đây (lane fast có matmul, paged op, cấp vùng dò hỏng: xem
    // `runner_scratch_probe`) thì 0 và execute đếm, kiểm lại trước bước đầu.
    let mut runner_scratch_bytes: u64 = 0;
    if check_budget(config, &blocks).is_ok() {
        let forward = forward_bindings(&tensors.order, &tensors.shapes, synthetic_bindings);
        if let Some(bytes) = runner_scratch_probe(plan, &forward, paged_pool_len) {
            runner_scratch_bytes = bytes;
            blocks.scratch_bytes = blocks.scratch_bytes.saturating_add(bytes);
        }
    }
    check_budget(config, &blocks).map_err(|e| budget_failure(&e))?;
    Ok(BudgetedRegions {
        blocks,
        train: train_plan,
        runner_scratch_bytes,
    })
}

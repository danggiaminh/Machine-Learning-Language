//! Hạ chương trình đã qua cổng kiểm thành dãy lời gọi op cùng các lệnh đi kèm:
//! nạp tok, checkpoint, `backward`, vòng decode và cấu hình khối.
//!
//! [`lower_program`] duyệt item theo thứ tự nguồn. Mỗi khối `train`/`infer` hạ
//! từng câu vào trạng thái chung [`Lowering`]; mỗi op có một hàm `lower_*`
//! riêng, chỉ đọc ghi bảng tensor đã khai báo và danh sách lời gọi. Sau vòng
//! khối, [`Lowering::finish`] nạp tok và kiểm các ràng buộc của cả chương trình.
//!
//! Thứ tự các phép kiểm, trong từng hàm lẫn giữa các hàm, là một phần của hành
//! vi: chương trình sai nhiều chỗ báo lỗi gặp đầu tiên.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::Path;

use mll_core::ast::{DatasetDecl, Expr, ExprKind, Field, Ident, Item, Program, Stmt};
use mll_core::codes;
use mll_core::dtype::DType;
use mll_core::lexer::Span;
use mll_core::plan::{
    BinaryOpKind, CompareOpKind, NormKind, ReduceKind, ScaleAxpyKind, UnaryOpKind,
};
use mll_core::schema::{BlockConfig, MemoryCfg, OptimizerCfg, WeightInit};

use crate::{
    At, BackwardSite, CheckpointIo, DeclaredTensor, DecodeBlock, DriverFailure, InferDecode,
    LoweredCall, LoweredProgram, PromptInput, SemRank, TokLoad, block_names, broadcast_dims,
    broadcast_out_shape, check_paged_page_limit, check_paged_shared_layout, decode_block,
    dtype_name, expr_name, finish_decode_block, in_cast_dtypes, insert_declared_tensor_field,
    loop_targets, parse_dtype, parse_int_arg, parse_paged_arg, parse_sample_seed,
    parse_scalar_alpha, real_path, reject_1d_operands, reject_rank_mismatch, require_2d_f32,
    require_dest_shape_dtype, require_equal_compare_shapes, require_f32_operands,
    resolve_relative_to_program, resolve_tok_load, take_block_config, track_semantic_ranks,
    unknown_tensor, unsupported, versions,
};

/// Hạ tối thiểu: chỉ nhận khai báo tensor `name: f32[r, c]` với chiều cố
/// định và phép gán `name = a <op> b` giữa hai tensor đã khai báo thuần
/// với op thuộc `+`, `-`, `*`, `/`, `@`. Phân định theo toán tử:
/// `@` luôn là matmul và đòi `a.cols == b.rows`; `*`/`+`/`-`/`/` luôn
/// elementwise và đòi shape bằng nhau. Lệch ở cả hai đường là U-0203.
/// Đích được chèn vào bảng đã khai báo (ghi đè im lặng nếu trùng tên,
/// cùng hành vi đường matmul cũ). Mọi dạng khác (op khác, chiều động,
/// dtype khác, khối lồng) đều là lỗi tường minh của driver, không chạy lặng.
pub(crate) fn lower_program(
    program: &Program,
    program_path: &Path,
    inputs: &[PromptInput],
) -> Result<LoweredProgram, DriverFailure> {
    // Cấu hình khối đã kiểm ở cổng `check_program`; `resolve` thuần nên gọi lại
    // ở đây chỉ để lấy giá trị đã áp mặc định. Một `BlockConfig` cho mỗi item
    // train/infer theo thứ tự nguồn.
    let program_config = mll_core::schema::resolve(program).map_err(|e| DriverFailure {
        diagnostic: e.diagnostic(),
        stops_session: false,
    })?;
    // Mỗi khối là một phạm vi tên: tên trùng giữa các khối đổi trên AST
    // trước khi hạ; không trùng thì đây chính là `program` gốc.
    let scoped = block_names::Scoped::new(program);
    let program: &Program = &scoped.program;
    let mut block_configs = program_config.blocks.iter();
    let mut blocks_seen = 0usize;
    let mut lowering = Lowering::new(program, program_path, inputs);
    for item in &program.items {
        // Cấu hình của khối, lấy theo đúng thứ tự item train/infer mà `resolve`
        // dùng, trước mọi đường hạ của khối (kể cả infer decode). Khối này có
        // khai `memory:` không (tối đa một khối, `take_block_config`).
        let mut has_memory = false;
        if matches!(item, Item::Train(_) | Item::Infer(_)) {
            let block = block_configs.next().ok_or_else(|| {
                unsupported("schema config has fewer blocks than the program's train/infer items")
            })?;
            has_memory = block.memory.is_some();
            take_block_config(
                block,
                |name| config_span(item, name),
                &mut lowering.memory,
                &mut lowering.optimizer,
                &mut lowering.epochs,
            )?;
            blocks_seen += 1;
        }
        // Chỉ số của khối này (`block_names`); item không phải khối thoát ở đầu
        // `lower_block`.
        let block_index = blocks_seen.saturating_sub(1);
        lowering
            .lower_block(item, block_index, has_memory)
            .at(item.span())?;
    }
    lowering.finish(&scoped, &program_config.blocks)
}

/// Trạng thái hạ dùng chung cho mọi khối: các khối gộp vào một kế hoạch, nên
/// bảng tensor, danh sách lời gọi và các lệnh "tối đa một mỗi chương trình" là
/// của cả chương trình.
struct Lowering<'a> {
    program_path: &'a Path,
    inputs: &'a [PromptInput],
    /// Dataset đã khai báo, theo tên.
    datasets: HashMap<String, &'a DatasetDecl>,
    /// Tên dataset đã khai báo mà khối train tham chiếu, theo lần tham chiếu
    /// đầu tiên (xem [`collect_referenced_datasets`]).
    referenced_datasets: Vec<String>,
    warnings: Vec<String>,
    declared: HashMap<String, DeclaredTensor>,
    calls: Vec<LoweredCall>,
    /// Vị trí của câu sinh ra từng lời gọi.
    call_spans: Vec<Span>,
    backward: Option<BackwardSite>,
    memory: Option<MemoryCfg>,
    /// Khoảng lời gọi của khối khai `memory:` (`LoweredProgram::autocast_ops`).
    autocast_ops: Option<Range<u32>>,
    optimizer: Option<OptimizerCfg>,
    epochs: Option<u64>,
    weight_fields: Vec<String>,
    weight_inits: HashMap<String, WeightInit>,
    checkpoint_load: Option<CheckpointIo>,
    checkpoint_save: Option<CheckpointIo>,
    infer_decode: Option<InferDecode>,
    saw_block: bool,
    /// Hạng ngữ nghĩa khác shape lưu.
    ranks: HashMap<String, SemRank>,
    /// Tên field khai báo kiểu (`sample` ghi vào đó giữ hạng khai báo).
    typed_fields: HashSet<String>,
    /// Số lời gọi đã cập nhật vào bảng hạng.
    tracked_calls: usize,
    /// Tên gán lại đổi thành phiên bản mới (`versions`), nên đích không còn
    /// trùng toán hạng (trừ `axpy`). Các chỗ trong module này nói op tại chỗ bị
    /// verifier chặn ICE-0501 là lớp chắn nội bộ, chương trình nguồn không tới.
    versions: versions::Versions,
    /// Vocab đã gắn cho từng tensor chỉ số.
    vocabs: IndexVocabs,
}

/// Vocab V mà một tensor chỉ số đã gắn ở lời gọi ĐẦU TIÊN dùng nó: V của
/// embedding (số hàng weight) khi nó là `idx`, C của cross_entropy (cols của
/// logits) khi nó là `target`. Vòng fill điền `flat % V` theo đúng V này.
/// Chỉ mục dựng tăng dần theo `calls` (chỉ được nối thêm): mỗi lần tra chỉ đọc
/// phần mới nên cả chương trình tuyến tính, không quét lại từ đầu ở mỗi
/// embedding.
#[derive(Default)]
struct IndexVocabs {
    /// Số lời gọi đầu của `calls` đã đưa vào `by_name`.
    scanned: usize,
    by_name: HashMap<String, u64>,
}

impl IndexVocabs {
    fn vocab_of(&mut self, calls: &[LoweredCall], name: &str) -> Option<u64> {
        for call in &calls[self.scanned..] {
            let (tensor, vocab) = match call {
                LoweredCall::Embedding {
                    idx, weight_rows, ..
                } => (idx, *weight_rows),
                LoweredCall::CrossEntropy { target, cols, .. } => (target, *cols),
                _ => continue,
            };
            self.by_name.entry(tensor.clone()).or_insert(vocab);
        }
        self.scanned = calls.len();
        self.by_name.get(name).copied()
    }
}

/// Số lời gọi đã hạ và bảng hạng khi tới câu đầu và câu sau cuối của thân
/// `repeat` (khối decode).
#[derive(Default)]
struct LoopMarks {
    calls_start: Option<usize>,
    calls_end: Option<usize>,
    ranks_start: HashMap<String, SemRank>,
    ranks_end: Option<HashMap<String, SemRank>>,
}

impl<'a> Lowering<'a> {
    fn new(program: &'a Program, program_path: &'a Path, inputs: &'a [PromptInput]) -> Self {
        let mut datasets: HashMap<String, &DatasetDecl> = HashMap::new();
        for item in &program.items {
            if let Item::Dataset(d) = item {
                datasets.entry(d.name.name.clone()).or_insert(d);
            }
        }
        let (referenced_datasets, warnings) = collect_referenced_datasets(program, &datasets);
        Lowering {
            program_path,
            inputs,
            datasets,
            referenced_datasets,
            warnings,
            declared: HashMap::new(),
            calls: Vec::new(),
            call_spans: Vec::new(),
            backward: None,
            memory: None,
            autocast_ops: None,
            optimizer: None,
            epochs: None,
            weight_fields: Vec::new(),
            weight_inits: HashMap::new(),
            checkpoint_load: None,
            checkpoint_save: None,
            infer_decode: None,
            saw_block: false,
            ranks: HashMap::new(),
            typed_fields: HashSet::new(),
            tracked_calls: 0,
            versions: versions::Versions::default(),
            vocabs: IndexVocabs::default(),
        }
    }

    /// Hạ một khối `train`/`infer`; item khác không có gì để hạ. `block_index` là
    /// chỉ số của khối (`block_names`), `has_memory` khi khối khai `memory:`.
    fn lower_block(
        &mut self,
        item: &Item,
        block_index: usize,
        has_memory: bool,
    ) -> Result<(), DriverFailure> {
        // Khối infer có `sequence`: cổng, sequence, repeat, append và
        // stop when đi qua `decode_block`; các câu còn lại (câu đỉnh khối, rồi
        // câu gán của thân `repeat` ở vị trí của sequence, `s.last` và câu của
        // `KvCache` đã đổi sang tensor nội bộ) đi chính vòng hạ bên dưới. Khối infer không có
        // `sequence` giữ đường cũ (gồm lỗi unsupported của Port/Sequence ở
        // nhánh cuối vòng stmt).
        let mut decode: Option<DecodeBlock> = match item {
            Item::Infer(d) if d.body.iter().any(|s| matches!(s, Stmt::Sequence { .. })) => {
                if self.infer_decode.is_some() {
                    return Err(unsupported(
                        "a second infer block with a `sequence` is not lowered yet (only one infer decode sequence per program)",
                    ));
                }
                Some(decode_block(d, &mut self.declared)?)
            }
            _ => None,
        };
        let mut loop_names: Vec<(String, String)> = Vec::new();
        let body: Vec<Stmt> = match (&mut decode, item) {
            (Some(block), _) => {
                let (renamed, names) = apply_decode_versions(block, &mut self.versions);
                loop_names = names;
                renamed
            }
            (None, Item::Train(d)) => self.versions.apply(&d.body),
            (None, Item::Infer(d)) => self.versions.apply(&d.body),
            (None, Item::Dataset(_) | Item::Memory(_) | Item::Enum(_) | Item::Optimizer(_)) => {
                return Ok(());
            }
        };
        let mut marks = LoopMarks::default();
        self.saw_block = true;
        // Field của dataset mà khối train tham chiếu là ô Staging, không phải
        // tham số; khối infer không có tham số.
        let is_train = matches!(item, Item::Train(_));
        let staging: Vec<&str> = match item {
            Item::Train(d) => self
                .datasets
                .get(d.data.name.as_str())
                .map(|ds| ds.fields.iter().map(|f| f.name.name.as_str()).collect())
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        // Lời gọi của khối là `block_first_call..calls.len()` sau vòng câu.
        let block_first_call = self.calls.len();
        for (stmt_pos, stmt) in body.iter().enumerate() {
            self.track_ranks();
            if decode.as_ref().is_some_and(|b| b.body_start == stmt_pos) {
                marks.calls_start = Some(self.calls.len());
                marks.ranks_start = self.ranks.clone();
            }
            if decode.as_ref().is_some_and(|b| b.body_end == stmt_pos) {
                marks.calls_end = Some(self.calls.len());
                marks.ranks_end = Some(self.ranks.clone());
            }
            self.lower_stmt(stmt, is_train, &staging, block_index)
                .at(stmt.span())?;
            self.call_spans.resize(self.calls.len(), stmt.span());
        }
        // Lời gọi của câu cuối khối.
        self.track_ranks();
        self.record_block_ops(block_first_call, block_index, has_memory);
        if let Some(block) = decode {
            self.finish_decode(block, loop_names, marks)?;
        }
        Ok(())
    }

    /// Hạ một câu đỉnh khối (hay câu phẳng của vòng decode).
    fn lower_stmt(
        &mut self,
        stmt: &Stmt,
        is_train: bool,
        staging: &[&str],
        block_index: usize,
    ) -> Result<(), DriverFailure> {
        reject_rank_mismatch(stmt, &self.declared, &self.ranks)?;
        reject_1d_operands(stmt, &self.declared)?;
        match stmt {
            Stmt::Field(field) => self.lower_field(field, is_train, staging)?,
            Stmt::Port { name, ty, span, .. } if is_train => {
                self.lower_train_input(name, ty, *span)?;
            }
            Stmt::Assign { target, value, .. } => {
                lower_assign(
                    target,
                    value,
                    &mut self.declared,
                    &mut self.calls,
                    &mut self.vocabs,
                    &self.ranks,
                )?;
            }
            Stmt::AssignPair { targets, value, .. } => {
                lower_topk_pair(targets, value, &mut self.declared, &mut self.calls)?;
            }
            Stmt::Expr(expr) => self.lower_expr_stmt(expr, block_index)?,
            _ => {
                return Err(unsupported(
                    "statement forms other than tensor fields and `a <op> b` are not lowered yet",
                ));
            }
        }
        Ok(())
    }

    /// Đưa các lời gọi hạ từ lần trước vào bảng hạng.
    fn track_ranks(&mut self) {
        track_semantic_ranks(
            &self.calls[self.tracked_calls..],
            &self.typed_fields,
            &mut self.ranks,
        );
        self.tracked_calls = self.calls.len();
    }

    /// Ghi khoảng lời gọi của khối vừa hạ vào nơi cần nó: autocast khi khối khai
    /// `memory:`, và lệnh `backward` khi nó ở khối này.
    fn record_block_ops(&mut self, block_first_call: usize, block_index: usize, has_memory: bool) {
        // `op_index` của một lời gọi là vị trí của nó trong `calls`.
        let index = |n: usize| u32::try_from(n).unwrap_or(u32::MAX);
        let block_ops = index(block_first_call)..index(self.calls.len());
        if has_memory {
            self.autocast_ops = Some(block_ops.clone());
        }
        if let Some(site) = self.backward.as_mut().filter(|s| s.block == block_index) {
            site.ops = block_ops;
            site.op_spans = self.call_spans[block_first_call..].to_vec();
        }
    }

    /// Kiểm vòng decode của khối infer có `sequence` khi đã hạ hết các câu của
    /// khối, rồi ghi vào `infer_decode`.
    fn finish_decode(
        &mut self,
        block: DecodeBlock,
        loop_names: Vec<(String, String)>,
        marks: LoopMarks,
    ) -> Result<(), DriverFailure> {
        // Không gặp: thân (hay chỗ kết thúc thân) nằm ở cuối khối.
        let body_range = marks.calls_start.unwrap_or(self.calls.len())
            ..marks.calls_end.unwrap_or(self.calls.len());
        let ranks_at_body_end = marks.ranks_end.unwrap_or_else(|| self.ranks.clone());
        let seq_span = block.seq_span;
        let decoded = finish_decode_block(
            block,
            body_range,
            loop_names,
            (&mut self.calls, &self.call_spans),
            &self.declared,
            self.inputs,
            [&marks.ranks_start, &ranks_at_body_end],
        )
        .at(seq_span)?;
        self.infer_decode = Some(decoded);
        Ok(())
    }

    /// Field của khối: field cấu hình không kiểu được bỏ qua, còn lại là khai báo
    /// tensor. `staging` là field của dataset mà khối train tham chiếu.
    fn lower_field(
        &mut self,
        field: &Field,
        is_train: bool,
        staging: &[&str],
    ) -> Result<(), DriverFailure> {
        // `can_fail` không kiểu được nhận và bỏ qua ở cả train lẫn infer; giá
        // trị khác `true` đã bị cổng kiểm báo U-0303 trước khi hạ.
        if field.name.name == "can_fail" && field.ty.is_none() {
            return Ok(());
        }
        // `memory:`/`optimizer:` không kiểu là cấu hình khối, đã lấy qua
        // `take_block_config` ở đầu vòng item. Có kiểu thì là khai báo tensor
        // như mọi field khác. `epochs:` của khối train cũng vậy.
        if (field.name.name == "memory"
            || field.name.name == "optimizer"
            || (is_train && field.name.name == "epochs"))
            && field.ty.is_none()
        {
            return Ok(());
        }
        // Khởi tạo trọng số: chỉ ở khối train, field không phải
        // của dataset; đối số đã kiểm ở cổng (U-0206).
        let init = if is_train {
            mll_core::schema::weight_init(field).map_err(|e| DriverFailure {
                diagnostic: e.diagnostic(),
                stops_session: false,
            })?
        } else {
            None
        };
        // Field của dataset mang tên hiển thị.
        let shown = versions::display(&field.name.name);
        let is_staging = staging.contains(&shown.as_ref());
        if init.is_some() && is_staging {
            return Err(unsupported(format!(
                "initializer on field `{}`, which the referenced dataset fills, is not lowered yet",
                field.name.name
            )));
        }
        insert_declared_tensor_field(field, &mut self.declared, init.is_some())?;
        self.typed_fields.insert(field.name.name.clone());
        if is_train && (field.value.is_none() || init.is_some()) && !is_staging {
            self.weight_fields.push(field.name.name.clone());
        }
        if let Some(init) = init {
            self.weight_inits.insert(field.name.name.clone(), init);
        }
        Ok(())
    }

    /// `input x: f32[...]` của khối train: khai báo tensor như field có kiểu,
    /// nhưng không bao giờ là ứng viên tham số của optimizer.
    fn lower_train_input(
        &mut self,
        name: &mll_core::ast::Ident,
        ty: &mll_core::ast::TypeExpr,
        span: Span,
    ) -> Result<(), DriverFailure> {
        let field = Field {
            name: name.clone(),
            ty: Some(ty.clone()),
            value: None,
            span,
        };
        insert_declared_tensor_field(&field, &mut self.declared, false)?;
        self.typed_fields.insert(name.name.clone());
        Ok(())
    }

    /// Câu biểu thức: checkpoint, `backward` hoặc `paged_kv_write`.
    fn lower_expr_stmt(&mut self, expr: &Expr, block_index: usize) -> Result<(), DriverFailure> {
        let ExprKind::Call { callee, args } = &expr.kind else {
            return Err(unsupported(
                "expression statements other than `paged_kv_write(...)`, `backward(...)`, `save_checkpoint(...)` and `load_checkpoint(...)` are not lowered yet",
            ));
        };
        let callee_name = expr_name(callee)?;
        if callee_name.as_str() == "save_checkpoint" || callee_name.as_str() == "load_checkpoint" {
            return self.lower_checkpoint(&callee_name, args, block_index, expr.span);
        }
        if callee_name.as_str() == "backward" {
            return self.lower_backward(args, block_index, expr.span);
        }
        if callee_name.as_str() != "paged_kv_write" {
            return Err(unsupported(format!(
                "expression statement callee {callee_name:?} is not lowered yet (only `paged_kv_write`, `backward`, `save_checkpoint` and `load_checkpoint`)"
            )));
        }
        lower_paged_kv_write(args, &self.declared, &mut self.calls)
    }

    /// Checkpoint dạng Expr-statement:
    /// `save_checkpoint("path"[, tên...][, every: N])` /
    /// `load_checkpoint("path"[, tên...])`, đường dẫn là Str literal, tối đa một lệnh mỗi loại mỗi chương trình. Chỉ phân giải đường
    /// dẫn tại đây (tương đối theo thư mục file `.mll` như tok loader); việc
    /// đọc/ghi file chạy ở execute. Dạng gán `tên = save_checkpoint(...)` KHÔNG
    /// đi qua nhánh này (đường Assign giữ nguyên hành vi chối hiện hành).
    fn lower_checkpoint(
        &mut self,
        callee_name: &str,
        args: &[Expr],
        block_index: usize,
        span: Span,
    ) -> Result<(), DriverFailure> {
        // `save_checkpoint` trong infer đã bị cổng kiểm báo U-0302 trước khi
        // hạ; `load_checkpoint` được phép. Đối số sau đường dẫn là danh sách
        // tên; tên lạ, tên trùng, đối số không phải tên đã bị cổng
        // kiểm báo U-0205 trước khi hạ.
        if args.is_empty() {
            return Err(unsupported(format!(
                "{callee_name} takes at least 1 argument (found 0)"
            )));
        }
        let mut names: Vec<String> = Vec::new();
        let mut every: Option<u64> = None;
        for arg in &args[1..] {
            match &arg.kind {
                // Chỉ `save_checkpoint` nhận đối số có tên (`every: N`);
                // `load_checkpoint` từ chối mọi Named ở cả typeck lẫn đây để
                // hợp đồng AST/API chặt dù parser nguồn hiện không sinh ra.
                ExprKind::Named { name, value } => {
                    if callee_name != "save_checkpoint" {
                        return Err(unsupported(format!(
                            "{callee_name} has no option `{}`; only `save_checkpoint` supports `every: N`",
                            name.name
                        )));
                    }
                    // Cổng kiểm đã bảo đảm đây là `every` với số nguyên từ 1.
                    every = u64::try_from(parse_int_arg(value, "save_checkpoint every")?).ok();
                }
                _ => names.push(expr_name(arg)?),
            }
        }
        let names = (!names.is_empty()).then_some(names);
        let ExprKind::Str(literal) = &args[0].kind else {
            return Err(unsupported(format!(
                "{} argument must be a string literal",
                callee_name
            )));
        };
        let slot = if callee_name == "save_checkpoint" {
            &mut self.checkpoint_save
        } else {
            &mut self.checkpoint_load
        };
        if slot.is_some() {
            return Err(unsupported(format!(
                "a second `{callee_name}(...)` in one program is not lowered yet (only one {callee_name} per program)"
            )));
        }
        // load_checkpoint chạy SAU vòng fill nên sẽ lặng lẽ ghi đè
        // input/target vừa nạp từ tok trong khi báo cáo vẫn in "tok loader".
        // Chặn tổ hợp này tường minh ở lowering thay vì thứ tự âm thầm
        // (save_checkpoint + tok giữ nguyên: lưu diễn ra sau mọi op nên không
        // ghi đè gì). Dạng có danh sách tên được nhận khi không
        // tên nào là tensor do dataset điền; kiểm ở cuối vòng hạ sau khi tok
        // loader đã phân giải.
        if callee_name == "load_checkpoint"
            && !self.referenced_datasets.is_empty()
            && names.is_none()
        {
            return Err(unsupported(
                "`load_checkpoint` combined with a referenced tok dataset is not lowered yet (checkpoint load would silently overwrite tok-filled input/target tensors); list the tensors to load instead, e.g. `load_checkpoint(\"path\", w1, w2)`, naming no dataset-filled tensor",
            ));
        }
        *slot = Some(CheckpointIo {
            source: literal.clone(),
            resolved: resolve_relative_to_program(literal, self.program_path),
            names,
            every,
            block: block_index,
            span,
            // Điền sau vòng hạ, khi đã biết vòng decode.
            skipped: HashSet::new(),
        });
        Ok(())
    }

    /// Backward dạng Expr-statement: `backward(loss)` đúng 1 đối số tên
    /// thuần đã khai báo. Không kiểm tra thêm ở lowering: builder ở execute sẽ
    /// báo typed nếu loss không có trong plan. Lệnh backward thứ hai là lỗi
    /// unsupported tường minh. Dạng gán `tên = backward(x)` KHÔNG đi qua nhánh
    /// này (đường Assign giữ nguyên hành vi chối hiện hành).
    fn lower_backward(
        &mut self,
        args: &[Expr],
        block_index: usize,
        span: Span,
    ) -> Result<(), DriverFailure> {
        // `backward` trong infer đã bị cổng kiểm báo U-0302 trước khi hạ.
        if args.len() != 1 {
            return Err(unsupported(format!(
                "backward takes exactly 1 argument (found {})",
                args.len()
            )));
        }
        let loss = expr_name(&args[0])?;
        if !self.declared.contains_key(&loss) {
            return Err(unknown_tensor(&loss));
        }
        if self.backward.is_some() {
            return Err(unsupported(
                "a second `backward(...)` in one program is not lowered yet (only one backward per program)",
            ));
        }
        // `ops` điền khi hạ xong cả khối.
        self.backward = Some(BackwardSite {
            span,
            op_spans: Vec::new(),
            loss,
            block: block_index,
            ops: 0..0,
        });
        Ok(())
    }

    /// Phần sau vòng khối: nạp tok, kiểm các ràng buộc của cả chương trình rồi
    /// dựng [`LoweredProgram`]. `blocks` là cấu hình các khối theo thứ tự nguồn.
    fn finish(
        mut self,
        scoped: &block_names::Scoped<'_>,
        blocks: &[BlockConfig],
    ) -> Result<LoweredProgram, DriverFailure> {
        // Cấu hình có vị trí ở field đầu tiên mang tên đó.
        let config_at = |name: &str| {
            let mut items = scoped.program.items.iter();
            items.find_map(|item| config_span(item, name))
        };
        let first_item = scoped.program.items.first().map(Item::span);
        let tok_loads = self.resolve_tok_loads(&scoped.program)?;
        if !self.saw_block {
            return Err(unsupported("program has no train/infer block to run").at(first_item));
        }
        if self.calls.is_empty() {
            return Err(
                unsupported("program declares no lowerable operation (`name = a <op> b`)")
                    .at(first_item),
            );
        }
        // Cấu hình của khối chứa `backward`: `loss_scale`, `optimizer:` của
        // khối khác không thuộc phép tính của loss đó.
        let backward_config = self
            .backward
            .as_ref()
            .and_then(|site| blocks.get(site.block));
        let (loss_scale, autocast) =
            train_memory_options(self.memory.as_ref(), backward_config).at(config_at("memory"))?;
        let epochs = self.check_training_config(blocks, backward_config, config_at)?;
        check_tok_batches(scoped, blocks, &tok_loads)?;
        check_tok_values(&tok_loads, &self.calls, &mut self.vocabs)?;
        self.check_version_shapes()?;
        self.resolve_checkpoint_names(scoped);
        self.check_checkpoint_order()?;
        // Pool của chương trình có `KvCache` do vòng decode cấp trang.
        if self.calls.iter().any(|c| c.cache().is_some())
            && let Some(raw) = self
                .calls
                .iter()
                .position(|c| c.is_paged() && c.cache().is_none())
        {
            return Err(unsupported(
                "a program with a `KvCache` cannot also call `paged_attention` or `paged_kv_write`: both use the one KV pool of the program, and the decode loop assigns its pages",
            )
            .at(self.call_spans[raw]));
        }
        check_paged_shared_layout(&self.calls, &self.call_spans)?;
        check_paged_page_limit(
            &self.calls,
            &self.call_spans,
            self.checkpoint_load.as_ref(),
            &self.weight_inits,
        )?;
        self.warnings
            .extend(whole_vector_rope_warning(&self.calls, &self.call_spans));
        Ok(LoweredProgram {
            optimizer_span: config_at("optimizer"),
            memory_span: config_at("memory"),
            call_spans: self.call_spans,
            warnings: self.warnings,
            calls: self.calls,
            tok_loads,
            backward: self.backward,
            memory: self.memory,
            loss_scale,
            autocast,
            autocast_ops: self.autocast_ops,
            checkpoint_load: self.checkpoint_load,
            checkpoint_save: self.checkpoint_save,
            infer_decode: self.infer_decode,
            optimizer: self.optimizer,
            epochs,
            weight_fields: self.weight_fields,
            weight_inits: self.weight_inits,
            row_vectors: self
                .ranks
                .into_iter()
                .filter(|&(_, rank)| rank == SemRank::Row)
                .map(|(name, _)| name)
                .collect(),
        })
    }

    /// Nạp tok cho dataset được tham chiếu (sau khi bảng tensor đầy đủ): thiếu
    /// source/format, format khác "tok", lỗi đọc file, vượt cận hay lệch chiều
    /// của kiểu field hay lệch numel đều dừng tường minh tại đây, trước mọi
    /// kiểm cuối vòng và trước init backend.
    fn resolve_tok_loads(&self, program: &Program) -> Result<Vec<TokLoad>, DriverFailure> {
        let mut tok_loads: Vec<TokLoad> = Vec::new();
        if self.saw_block {
            for dataset_name in &self.referenced_datasets {
                let decl = self.datasets[dataset_name.as_str()];
                // Tensor `input`/`target` của khối train tham chiếu dataset.
                let names = ["input", "target"]
                    .map(|n| block_names::dataset_tensor(program, dataset_name, n));
                let load = resolve_tok_load(decl, &self.declared, self.program_path, names);
                tok_loads.push(load.at(decl.span)?);
            }
            // Hai lần nạp không được điền trùng một tensor (cùng tên input/
            // target ở hai dataset sẽ ghi đè im lặng ở execute).
            let mut filled: Vec<&str> = Vec::new();
            for load in &tok_loads {
                for name in [&load.input_name, &load.target_name] {
                    if filled.contains(&name.as_str()) {
                        return Err(unsupported(format!(
                            "dataset tok loader: tensor {name} is filled by more than one referenced dataset"
                        ))
                        .at(load.span));
                    }
                    filled.push(name.as_str());
                }
            }
            // `load_checkpoint` có danh sách tên đi cùng dataset:
            // không tên nào được là tensor do dataset điền.
            if let Some(load) = &self.checkpoint_load
                && let Some(names) = &load.names
                && let Some(name) = names.iter().find(|n| filled.contains(&n.as_str()))
            {
                return Err(unsupported(format!(
                    "`load_checkpoint` names tensor `{name}`, which the referenced tok dataset fills: the checkpoint value would silently overwrite the tok data; remove it from the list"
                ))
                .at(self.checkpoint_load.as_ref().map(|io| io.span)));
            }
        }
        Ok(tok_loads)
    }

    /// Ràng buộc giữa `optimizer:`, `epochs:`, `backward` và vòng decode; trả số
    /// epoch (thiếu là 1). `backward_config` là cấu hình của khối chứa `backward`.
    fn check_training_config(
        &self,
        blocks: &[BlockConfig],
        backward_config: Option<&BlockConfig>,
        config_at: impl Fn(&str) -> Option<Span>,
    ) -> Result<u64, DriverFailure> {
        // Optimizer cập nhật tham số bằng grad của `backward(loss)`; `epochs`
        // lớn hơn 1 chỉ có nghĩa khi có bước cập nhật giữa các lần forward.
        if self.optimizer.is_some() && backward_config.is_none_or(|c| c.optimizer.is_none()) {
            return Err(unsupported(
                "`optimizer:` needs `backward(loss)` in the train block: without it there is no gradient to update the parameters with",
            )
            .at(config_at("optimizer")));
        }
        // Vòng decode chạy plan nhiều lần trên cùng arena; backward hay bước
        // cập nhật của khối train trong cùng kế hoạch không có chỗ trong vòng
        // đó.
        if self.infer_decode.is_some() && (self.backward.is_some() || self.optimizer.is_some()) {
            return Err(unsupported(
                "an infer decode `sequence` together with `backward(...)` or `optimizer:` in one program is not lowered yet",
            )
            .at(self.backward.as_ref().map(|site| site.span)));
        }
        if let Some(save) = &self.checkpoint_save
            && let Some(every) = save.every
            && self.optimizer.is_none()
        {
            return Err(unsupported(format!(
                "`every: {every}` of `save_checkpoint` needs `optimizer:` in the train block: without training steps there is nothing to save in between"
            ))
            .at(save.span));
        }
        let epochs = self.epochs.unwrap_or(1);
        let epochs_trained = blocks
            .iter()
            .any(|c| c.epochs.is_some() && c.optimizer.is_some());
        if epochs > 1 && !epochs_trained {
            return Err(unsupported(format!(
                "`epochs: {epochs}` needs `optimizer:` in the train block: without an update step every epoch would repeat the same forward"
            ))
            .at(config_at("epochs")));
        }
        Ok(epochs)
    }

    /// Vị trí câu đầu tiên ghi tensor `name`.
    fn span_writing(&self, name: &str) -> Option<Span> {
        let writes = |c: &LoweredCall| c.written_names().into_iter().flatten().any(|n| n == name);
        let at = self.calls.iter().position(writes)?;
        self.call_spans.get(at).copied()
    }

    /// Phiên bản mới giữ shape và dtype của tên như khi gán lại ở ô cũ.
    fn check_version_shapes(&self) -> Result<(), DriverFailure> {
        for (new, previous) in self.versions.pairs() {
            if let (Some(a), Some(b)) = (self.declared.get(previous), self.declared.get(new)) {
                require_dest_shape_dtype(
                    &versions::display(previous),
                    a.rows,
                    a.cols,
                    a.dtype,
                    a.ndim,
                    b.rows,
                    b.cols,
                    b.dtype,
                    b.ndim,
                )
                .at(self.span_writing(new))?;
            }
        }
        Ok(())
    }

    /// Tên mà hai lệnh checkpoint chạm tới, khi đã hạ xong mọi khối.
    fn resolve_checkpoint_names(&mut self, scoped: &block_names::Scoped<'_>) {
        // Checkpoint lưu giá trị cuối của mỗi tên.
        if let Some(names) = self.checkpoint_save.as_mut().and_then(|c| c.names.as_mut()) {
            for name in names {
                *name = self.versions.latest(name).to_string();
            }
        }
        // Dạng không danh sách chỉ thấy tensor của khối chứa lệnh, và
        // không thấy hai cổng hay ô do vòng decode ghi (`s.last`...): chúng không
        // phải giá trị của mô hình, không op nào ghi nên nếu không bỏ thì load
        // luôn thiếu.
        for io in [self.checkpoint_load.as_mut(), self.checkpoint_save.as_mut()]
            .into_iter()
            .flatten()
        {
            io.skipped = scoped.foreign(io.block);
            if let Some(decode) = &self.infer_decode {
                io.skipped.insert(decode.input_name.clone());
                io.skipped.insert(decode.output_name.clone());
                io.skipped.extend(decode.loop_inputs().map(str::to_string));
            }
        }
    }

    /// Driver nạp trước khối đầu và lưu sau khối cuối, nên khối đứng sau khối
    /// lưu không thấy giá trị vừa lưu. Cùng một khối thì là tiếp tục huấn
    /// luyện.
    fn check_checkpoint_order(&self) -> Result<(), DriverFailure> {
        if let (Some(load), Some(save)) = (&self.checkpoint_load, &self.checkpoint_save)
            && load.block > save.block
            && real_path(&load.resolved) == real_path(&save.resolved)
        {
            return Err(unsupported(format!(
                "`load_checkpoint` reads {:?}, which is saved by an earlier block: the driver loads every checkpoint before any block runs, so this block would get the file that existed before this run, not the value just saved; put the two blocks in two separate programs",
                load.source
            ))
            .at(load.span));
        }
        Ok(())
    }
}

/// Vị trí field cấu hình `name` (không kiểu) ở đỉnh khối `train`/`infer`.
fn config_span(item: &Item, name: &str) -> Option<Span> {
    let body = match item {
        Item::Train(d) => &d.body,
        Item::Infer(d) => &d.body,
        Item::Dataset(_) | Item::Memory(_) | Item::Enum(_) | Item::Optimizer(_) => return None,
    };
    body.iter().find_map(|stmt| match stmt {
        Stmt::Field(f) if f.ty.is_none() && f.name.name == name => Some(f.span),
        _ => None,
    })
}

/// Tên các dataset đã khai báo mà khối train tham chiếu, và cảnh báo
/// cho khối train tham chiếu tên lạ khi chương trình có khai dataset. Chỉ
/// dataset VỪA khai báo VỪA được tham chiếu mới vào đường tok; dataset không
/// được tham chiếu giữ hành vi cũ (bỏ qua lặng lẽ) và train tham chiếu tên chưa
/// khai báo cũng giữ hành vi cũ (pattern fill), để mọi chương trình hiện hành
/// không vỡ. Nạp/entity kiểm của dataset hoãn tới cuối vòng hạ khi bảng tensor
/// đã đầy đủ; thứ tự lần nạp theo lần tham chiếu đầu tiên.
fn collect_referenced_datasets(
    program: &Program,
    datasets: &HashMap<String, &DatasetDecl>,
) -> (Vec<String>, Vec<String>) {
    let mut referenced_datasets: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();
    for item in &program.items {
        // Chương trình có khai dataset mà `train ... on X` không trúng tên nào
        // thường là gõ sai tên: giữ hành vi cũ (điền mẫu) nhưng báo.
        if let Item::Train(d) = item
            && !datasets.is_empty()
            && !datasets.contains_key(&d.data.name)
        {
            let mut declared_names: Vec<&str> = datasets.keys().map(String::as_str).collect();
            declared_names.sort_unstable();
            warnings.push(format!(
                "warning: train {} on {}: no dataset is named {} (declared: {}); inputs are filled with the built-in pattern, not data",
                d.model.name,
                d.data.name,
                d.data.name,
                declared_names.join(", ")
            ));
        }
        if let Item::Train(d) = item
            && datasets.contains_key(&d.data.name)
            && !referenced_datasets.contains(&d.data.name)
        {
            referenced_datasets.push(d.data.name.clone());
        }
    }
    (referenced_datasets, warnings)
}

/// Khối decode áp phiên bản riêng từng đoạn (trước, thân, sau `repeat`) để có
/// tên của mỗi biến ở đầu và cuối thân; infer không có `backward` nên kết quả
/// trùng với áp một lần. Trả các câu đã đổi tên cùng cặp (tên đầu thân, tên
/// cuối thân) của từng đích; `next_name` của khối thành phiên bản ở cuối thân.
fn apply_decode_versions(
    block: &mut DecodeBlock,
    versions: &mut versions::Versions,
) -> (Vec<Stmt>, Vec<(String, String)>) {
    let (before, rest) = block.stmts.split_at(block.body_start);
    let (inner, after) = rest.split_at(block.body_end - block.body_start);
    let mut renamed = versions.apply(before);
    let targets = loop_targets(inner);
    let heads: Vec<String> = targets
        .iter()
        .map(|&n| versions.latest(n).to_string())
        .collect();
    renamed.extend(versions.apply(inner));
    let loop_names = heads
        .into_iter()
        .zip(&targets)
        .map(|(head, &n)| (head, versions.latest(n).to_string()))
        .collect();
    let next_at_end = versions.latest(&block.next_name).to_string();
    renamed.extend(versions.apply(after));
    block.next_name = next_at_end;
    (renamed, loop_names)
}

/// `loss_scale` và dtype autocast của `memory: TrainMemory` (`None` khi vắng).
/// `loss_scale` chỉ áp khi khối khai nó cũng chứa `backward`.
fn train_memory_options(
    memory: Option<&MemoryCfg>,
    backward_config: Option<&BlockConfig>,
) -> Result<(Option<f64>, Option<DType>), DriverFailure> {
    match memory {
        Some(MemoryCfg::Train(t)) => {
            let autocast = match t.autocast.as_str() {
                "off" => None,
                "bf16" => Some(DType::BF16),
                "f16" => Some(DType::F16),
                other => {
                    return Err(unsupported(format!(
                        "TrainMemory autocast \"{other}\" is not lowered"
                    )));
                }
            };
            // Tối đa một khối có `memory:`.
            let own_memory = backward_config.is_some_and(|c| c.memory.is_some());
            Ok((own_memory.then_some(t.loss_scale), autocast))
        }
        Some(MemoryCfg::Infer(_)) | None => Ok((None, None)),
    }
}

/// Dữ liệu nhiều khối (W > 1) chỉ chạy trong vòng huấn luyện, nơi mỗi bước nạp
/// một khối: khối có `optimizer:` phải tự định nghĩa cả hai tensor được điền,
/// không thì nó chạy W bước vì dữ liệu của khối khác.
fn check_tok_batches(
    scoped: &block_names::Scoped<'_>,
    blocks: &[BlockConfig],
    tok_loads: &[TokLoad],
) -> Result<(), DriverFailure> {
    let optimizer_block = blocks.iter().position(|c| c.optimizer.is_some());
    let own_data = |load: &TokLoad| {
        optimizer_block.is_some_and(|block| {
            scoped.defines(block, &load.input_name) && scoped.defines(block, &load.target_name)
        })
    };
    if let Some(load) = tok_loads
        .iter()
        .find(|load| load.batches > 1 && !own_data(load))
    {
        return Err(unsupported(format!(
            "tok dataset {:?} holds {} batches of {} tokens; more than one batch needs `optimizer:` in the train block (one batch per training step)",
            load.source, load.batches, load.numel
        ))
        .at(load.span));
    }
    Ok(())
}

/// Cảnh báo khi Q hay K của KV-cache nhiều head đi thẳng từ `rope` không ghi số head:
/// `rope` khi đó xoay cả vector như một head, trộn giá trị giữa các head, khác mô hình
/// kiểu Llama. Kết quả giữ nguyên vì mô hình huấn luyện bằng chính mll vẫn đúng.
fn whole_vector_rope_warning(calls: &[LoweredCall], spans: &[Span]) -> Option<String> {
    let mut ropes: Vec<usize> = Vec::new();
    let mut cache_heads = 0;
    for (i, call) in calls.iter().enumerate() {
        let (operand, heads) = match call {
            LoweredCall::PagedKvWrite { k_new, h_kv, .. } => (k_new, *h_kv),
            LoweredCall::PagedAttn { q, h_kv, .. } => (q, *h_kv),
            _ => continue,
        };
        let source = calls[..i].iter().rposition(|c| c.dest() == operand);
        if let Some(at) = source
            && heads > 1
            && matches!(calls[at], LoweredCall::Rope { heads: 1, .. })
        {
            ropes.push(at);
            cache_heads = heads;
        }
    }
    ropes.sort_unstable();
    ropes.dedup();
    let span = spans.get(*ropes.first()?)?;
    let names: Vec<&str> = ropes.iter().map(|&i| calls[i].dest()).collect();
    Some(format!(
        "warning: {}:{}: rope for {} has no head count, but the KvCache has {cache_heads} heads: it rotates the whole vector as one head, unlike Llama-style models; if each head should rotate on its own, write `rope(x, cos, sin, {cache_heads})` with cos and sin of head_dim / 2 columns",
        span.line,
        span.col,
        names.join(", ")
    ))
}

/// Token của dataset nằm trong miền của op đọc nó (vocab của embedding, số lớp của
/// cross_entropy), ở mọi khối: báo trước khi chạy thay vì giữa chừng huấn luyện.
fn check_tok_values(
    tok_loads: &[TokLoad],
    calls: &[LoweredCall],
    vocabs: &mut IndexVocabs,
) -> Result<(), DriverFailure> {
    for load in tok_loads {
        let used = usize::try_from(load.batches.saturating_mul(load.numel)).unwrap_or(usize::MAX);
        let readers = [(0, &load.input_name), (1, &load.target_name)];
        for (first, name) in readers {
            let Some(vocab) = vocabs.vocab_of(calls, name) else {
                continue;
            };
            let bad = load
                .tokens
                .iter()
                .enumerate()
                .skip(first)
                .take(used)
                .find(|&(_, &t)| u64::try_from(t).map_or(true, |t| t >= vocab));
            if let Some((position, value)) = bad {
                return Err(DriverFailure::new(
                    codes::consts::D_0401,
                    format!(
                        "tok dataset {:?}: token {position} is {value}, outside [0, {vocab}) of the op that reads `{}`",
                        load.source,
                        versions::display(name)
                    ),
                    false,
                ));
            }
        }
    }
    Ok(())
}

/// Phép gán `dest = ...`: op dạng hàm hoặc phép toán hai ngôi. `ranks` là bảng
/// hạng ngữ nghĩa mà một số op đọc khi hạ.
fn lower_assign(
    target: &Expr,
    value: &Expr,
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
    vocabs: &mut IndexVocabs,
    ranks: &HashMap<String, SemRank>,
) -> Result<(), DriverFailure> {
    let dest = expr_name(target)?;
    if let ExprKind::Call { callee, args } = &value.kind {
        let callee_name = expr_name(callee)?;
        return lower_call(&callee_name, dest, args, declared, calls, vocabs, ranks);
    }
    lower_operator(dest, value, declared, calls)
}

/// Phép gán `dest = callee(args)`: mỗi op một hàm; tên không phải op nào rơi vào
/// [`lower_unary`] và bị chối ở đó.
fn lower_call(
    callee_name: &str,
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
    vocabs: &mut IndexVocabs,
    ranks: &HashMap<String, SemRank>,
) -> Result<(), DriverFailure> {
    match callee_name {
        "cast" => lower_cast(dest, args, declared, calls),
        "softmax" => lower_softmax(dest, args, declared, calls),
        "rmsnorm" | "layernorm" => lower_norm(callee_name, dest, args, declared, calls),
        "sum" => lower_reduce(ReduceKind::Sum, callee_name, dest, args, declared, calls),
        "mean" => lower_reduce(ReduceKind::Mean, callee_name, dest, args, declared, calls),
        "max" => lower_reduce(ReduceKind::Max, callee_name, dest, args, declared, calls),
        "argmax" => lower_argmax(dest, args, declared, calls, ranks),
        "embedding" => lower_embedding(dest, args, declared, calls, vocabs, ranks),
        "cross_entropy" => lower_cross_entropy(dest, args, declared, calls, vocabs, ranks),
        "masked_fill" => lower_masked_fill(dest, args, declared, calls),
        "rope" => lower_rope(dest, args, declared, calls),
        "dense_attention" => lower_dense_attention(dest, args, declared, calls),
        "sample" => lower_sample(dest, args, declared, calls, ranks),
        "copy" => lower_copy(dest, args, declared, calls),
        "paged_attention" => lower_paged_attention(dest, args, declared, calls),
        "scale" => lower_scalar(
            ScaleAxpyKind::Scale,
            callee_name,
            dest,
            args,
            declared,
            calls,
        ),
        "axpy" => lower_scalar(
            ScaleAxpyKind::Axpy,
            callee_name,
            dest,
            args,
            declared,
            calls,
        ),
        "minimum" => lower_min_max(
            CompareOpKind::Minimum,
            callee_name,
            dest,
            args,
            declared,
            calls,
        ),
        "maximum" => lower_min_max(
            CompareOpKind::Maximum,
            callee_name,
            dest,
            args,
            declared,
            calls,
        ),
        _ => lower_unary(callee_name, dest, args, declared, calls),
    }
}

/// Cast dạng hàm `dest = cast(src, dtype)`: đúng hai đối số, nguồn là tên đã
/// khai báo thuần (dtype nào hỗ trợ cũng được), đích là tên dtype thuần.
/// `dest == src` bị chặn ngay tại lowering bằng chính mã ICE-0501 của verifier
/// (xem ghi chú tại điểm chặn).
fn lower_cast(
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    if args.len() != 2 {
        return Err(unsupported(format!(
            "cast takes exactly 2 arguments (found {})",
            args.len()
        )));
    }
    let src = expr_name(&args[0])?;
    let s = declared.get(&src).ok_or_else(|| unknown_tensor(&src))?;
    let (s_rows, s_cols, s_dtype) = (s.rows, s.cols, s.dtype);
    if s.ndim != 2 {
        return Err(unsupported(format!(
            "cast source {src} must be a 2-D tensor (found ndim {})",
            s.ndim
        )));
    }
    if !in_cast_dtypes(s_dtype) {
        return Err(unsupported(format!(
            "cast source {src} has dtype {} outside (f32|bf16|f16|i32|bool)",
            dtype_name(s_dtype)
        )));
    }
    let target_name = expr_name(&args[1])?;
    let target = parse_dtype(&target_name)?;
    if !in_cast_dtypes(target) {
        return Err(unsupported(format!(
            "cast target dtype {} is not supported (f32|bf16|f16|i32|bool)",
            dtype_name(target)
        )));
    }
    // Tại chỗ (dest == src) là chồng lấn x∩out mà verifier phân loại ICE-0501
    // (CastOperandOverlap). Planner gộp một TensorSpec cho mỗi tensor nên cast
    // tại chỗ khác cỡ phần tử không tới được verifier (planner chặn CastShape
    // theo cỡ trước); bề mặt ngoài giữ đúng ICE-0501 như unary tại chỗ bằng
    // cách phát hiện chồng lấn tại lowering.
    if dest == src {
        return Err(DriverFailure::new(
            codes::consts::ICE_0501,
            format!("plan verification failed: cast x/out overlap on {dest} (in-place cast)"),
            false,
        ));
    }
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            s_rows,
            s_cols,
            target,
            2,
        )?;
    }
    calls.push(LoweredCall::Cast {
        dest: dest.clone(),
        src,
        src_dtype: s_dtype,
        target,
        rows: s_rows,
        cols: s_cols,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: s_rows,
            cols: s_cols,
            dtype: target,
            ndim: 2,
        },
    );
    Ok(())
}

/// Softmax dạng hàm: `dest = softmax(x)` đúng một đối số tên thuần đã
/// khai báo f32; đích mới nhận shape nguồn, tên đích đã khai báo phải là f32
/// cùng shape (chốt triple như cast). `dest == src` được hạ xuống;
/// verifier/kernel chặn chồng lấn x∩out (SoftmaxOperandOverlap -> ICE-0501).
fn lower_softmax(
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    if args.len() != 1 {
        return Err(unsupported(format!(
            "softmax takes exactly 1 argument (found {})",
            args.len()
        )));
    }
    let src = expr_name(&args[0])?;
    let s = declared.get(&src).ok_or_else(|| unknown_tensor(&src))?;
    let (s_rows, s_cols, s_dtype) = (s.rows, s.cols, s.dtype);
    if s_dtype != DType::F32 {
        return Err(unsupported(format!(
            "softmax operand {src} must be f32 (found {})",
            dtype_name(s_dtype)
        )));
    }
    require_2d_f32(&src, s)?;
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            s_rows,
            s_cols,
            DType::F32,
            2,
        )?;
    }
    calls.push(LoweredCall::Softmax {
        dest: dest.clone(),
        src,
        rows: s_rows,
        cols: s_cols,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: s_rows,
            cols: s_cols,
            dtype: DType::F32,
            ndim: 2,
        },
    );
    Ok(())
}

/// Norm dạng hàm: `dest = rmsnorm(x, weight, EPS)` đúng 3 đối số hoặc
/// `dest = layernorm(x, weight, bias, EPS)` đúng 4 đối số; x/weight/bias là tên
/// thuần đã khai báo f32 (weight/bias phải `[1, D]` với D == x.cols), EPS là
/// literal như alpha của scalar (Float/Neg/Int/NegInt <= 2^53). Đích mới nhận
/// shape của x; tên đích đã khai báo phải là f32 cùng shape (chốt triple như
/// cast). `dest == x` được hạ xuống; verifier chặn chồng lấn out∩x
/// (NormOperandOverlap -> ICE-0501). EPS âm vẫn qua lowering và bị planner từ
/// chối (NormShape) — planner là nguồn duy nhất của miền eps.
fn lower_norm(
    callee_name: &str,
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    let (kind, expected) = if callee_name == "rmsnorm" {
        (NormKind::RmsNorm, 3usize)
    } else {
        (NormKind::LayerNorm, 4usize)
    };
    if args.len() != expected {
        return Err(unsupported(format!(
            "{callee_name} takes exactly {expected} arguments (found {})",
            args.len()
        )));
    }
    let eps = parse_scalar_alpha(&args[expected - 1], "norm eps")?;
    let x_name = expr_name(&args[0])?;
    let w_name = expr_name(&args[1])?;
    let b_name = if matches!(kind, NormKind::LayerNorm) {
        Some(expr_name(&args[2])?)
    } else {
        None
    };
    let xt = declared
        .get(&x_name)
        .ok_or_else(|| unknown_tensor(&x_name))?;
    let (x_rows, x_cols, x_dtype) = (xt.rows, xt.cols, xt.dtype);
    if x_dtype != DType::F32 {
        return Err(unsupported(format!(
            "{callee_name} operand {x_name} must be f32 (found {})",
            dtype_name(x_dtype)
        )));
    }
    require_2d_f32(&x_name, xt)?;
    let wt = declared
        .get(&w_name)
        .ok_or_else(|| unknown_tensor(&w_name))?;
    let (w_rows, w_cols, w_dtype) = (wt.rows, wt.cols, wt.dtype);
    if w_dtype != DType::F32 {
        return Err(unsupported(format!(
            "{callee_name} operand {w_name} must be f32 (found {})",
            dtype_name(w_dtype)
        )));
    }
    require_2d_f32(&w_name, wt)?;
    if w_rows != 1 || w_cols != x_cols {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "{callee_name} weight {w_name} is {w_rows}x{w_cols}; expected 1x{x_cols} ([1, D] with D == x.cols)"
            ),
            false,
        ));
    }
    if let Some(b) = &b_name {
        let bt = declared.get(b).ok_or_else(|| unknown_tensor(b))?;
        let (b_rows, b_cols, b_dtype) = (bt.rows, bt.cols, bt.dtype);
        if b_dtype != DType::F32 {
            return Err(unsupported(format!(
                "{callee_name} operand {b} must be f32 (found {})",
                dtype_name(b_dtype)
            )));
        }
        require_2d_f32(b, bt)?;
        if b_rows != 1 || b_cols != x_cols {
            return Err(DriverFailure::new(
                codes::consts::U_0203,
                format!(
                    "{callee_name} bias {b} is {b_rows}x{b_cols}; expected 1x{x_cols} ([1, D] with D == x.cols)"
                ),
                false,
            ));
        }
    }
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            x_rows,
            x_cols,
            DType::F32,
            2,
        )?;
    }
    calls.push(LoweredCall::Norm {
        kind,
        dest: dest.clone(),
        x: x_name,
        weight: w_name,
        bias: b_name,
        eps,
        rows: x_rows,
        cols: x_cols,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: x_rows,
            cols: x_cols,
            dtype: DType::F32,
            ndim: 2,
        },
    );
    Ok(())
}

/// Reduce dạng hàm: `dest = sum(x)` / `mean(x)` / `max(x)` đúng một đối
/// số tên thuần đã khai báo, nguồn phải 2-D f32 (scalar src là identity — từ
/// chối tường minh); đích là scalar f32 mới hoặc đã khai báo `f32[]` (đích 2-D
/// đã khai báo -> U-0203 qua chốt ndim).
fn lower_reduce(
    kind: ReduceKind,
    callee_name: &str,
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    if args.len() != 1 {
        return Err(unsupported(format!(
            "{callee_name} takes exactly 1 argument (found {})",
            args.len()
        )));
    }
    let src = expr_name(&args[0])?;
    let st = declared.get(&src).ok_or_else(|| unknown_tensor(&src))?;
    if st.ndim != 2 {
        return Err(unsupported(format!(
            "{callee_name} source {src} must be a 2-D tensor (found ndim {}; reducing a scalar is the identity and is not lowered yet)",
            st.ndim
        )));
    }
    if st.dtype != DType::F32 {
        return Err(unsupported(format!(
            "{callee_name} operand {src} must be f32 (found {})",
            dtype_name(st.dtype)
        )));
    }
    let (s_rows, s_cols) = (st.rows, st.cols);
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            1,
            1,
            DType::F32,
            0,
        )?;
    }
    calls.push(LoweredCall::Reduce {
        kind,
        dest: dest.clone(),
        src,
        rows: s_rows,
        cols: s_cols,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: 1,
            cols: 1,
            dtype: DType::F32,
            ndim: 0,
        },
    );
    Ok(())
}

/// Argmax dạng hàm: `dest = argmax(x)` đúng một đối số tên thuần đã khai
/// báo, nguồn phải 2-D f32 (scalar/dtype khác -> unsupported như mẫu reduce;
/// rows/cols nhận mọi giá trị kể cả 0 — x rỗng sẽ lỗi typed ở execute qua
/// kernel E_INDEX, không reject ở đây). Tên mới là scalar i64; tên đã có, i64 và
/// đúng một phần tử (như `y = sample(x, ...)`), giữ hạng của nó, cùng luật với
/// [`lower_sample`]. Đích khác dtype hay khác số phần tử -> U-0203 qua tam chốt;
/// field khai kiểu mà không phải `i64[]` đã bị typeck chặn trước khi hạ.
fn lower_argmax(
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
    ranks: &HashMap<String, SemRank>,
) -> Result<(), DriverFailure> {
    if args.len() != 1 {
        return Err(unsupported(format!(
            "argmax takes exactly 1 argument (found {})",
            args.len()
        )));
    }
    let x_name = expr_name(&args[0])?;
    let xt = declared
        .get(&x_name)
        .ok_or_else(|| unknown_tensor(&x_name))?;
    if xt.ndim != 2 {
        return Err(unsupported(format!(
            "argmax source {x_name} must be a 2-D tensor (found ndim {}; argmax of a scalar is not lowered yet)",
            xt.ndim
        )));
    }
    if xt.dtype != DType::F32 {
        return Err(unsupported(format!(
            "argmax operand {x_name} must be f32 (found {})",
            dtype_name(xt.dtype)
        )));
    }
    let (x_rows, x_cols) = (xt.rows, xt.cols);
    // Giá trị đang có của tên: chính ô đích, hay phiên bản liền trước ([`versions`])
    // khi lần gán này mở phiên bản mới.
    let current = if declared.contains_key(&dest) {
        Cow::Borrowed(dest.as_str())
    } else {
        versions::previous(&dest)
    };
    let (dest_ndim, dest_rank) = declared
        .get(&*current)
        .filter(|t| (t.dtype, t.rows, t.cols) == (DType::I64, 1, 1))
        .map_or((0, None), |t| (t.ndim, ranks.get(&*current).copied()));
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            1,
            1,
            DType::I64,
            dest_ndim,
        )?;
    }
    calls.push(LoweredCall::Argmax {
        dest: dest.clone(),
        x: x_name,
        rows: x_rows,
        cols: x_cols,
        dest_ndim,
        dest_rank,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: 1,
            cols: 1,
            dtype: DType::I64,
            ndim: dest_ndim,
        },
    );
    Ok(())
}

/// Embedding dạng hàm:
/// `dest = embedding(idx, weight)` đúng 2 đối số tên thuần đã khai báo; idx
/// phải là tensor 0-D, 1-D hoặc 2-D khai báo i32 hoặc i64 (planner nhận idx
/// elem {4, 8}), weight phải 2-D f32 `[V, D]`. idx 0-D (đích argmax) cho đích
/// vector `[D]` lưu `[1, D]` ([`SemRank::Row`]); idx 1-D `[n]` (kể cả đích
/// `sample(..., top_k=1)` và vector lưu `[1, n]`, như chỉ số `topk` trên
/// vector) cho `[n, D]`; idx 2-D `[r, c]` cho `[r, c * D]`.
/// Đích đã khai báo phải là f32 2-D cùng
/// shape đó (tam chốt kể cả ndim, nên đích scalar bị từ chối). `dest ==
/// idx`/`dest == weight` được hạ xuống và bị chặn ở lowering bằng cùng chốt
/// shape/dtype (idx i32 khác f32; weight f32 thì shape lệch) — verifier
/// out∩idx/out∩weight (ICE-0501) là lớp chắn độc lập.
fn lower_embedding(
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
    vocabs: &mut IndexVocabs,
    ranks: &HashMap<String, SemRank>,
) -> Result<(), DriverFailure> {
    if args.len() != 2 {
        return Err(unsupported(format!(
            "embedding takes exactly 2 arguments (found {})",
            args.len()
        )));
    }
    let idx_name = expr_name(&args[0])?;
    let w_name = expr_name(&args[1])?;
    let it = declared
        .get(&idx_name)
        .ok_or_else(|| unknown_tensor(&idx_name))?;
    let (mut idx_rows, mut idx_cols, idx_dtype, mut idx_ndim) =
        (it.rows, it.cols, it.dtype, it.ndim);
    if idx_dtype != DType::I32 && idx_dtype != DType::I64 {
        return Err(unsupported(format!(
            "embedding idx {idx_name} must be i32 or i64 (found {idx_dtype:?}; f32 idx is not an index tensor)"
        )));
    }
    // Vector `[n]` lưu `[1, n]` ([`SemRank::Row`]) là idx 1-D `[n]`; binding giữ
    // `[1, n]`, dispatcher bỏ chiều hàng của idx.
    if idx_ndim == 2 && ranks.get(&idx_name) == Some(&SemRank::Row) {
        (idx_rows, idx_cols, idx_ndim) = (idx_cols, 1, 1);
    }
    // idx 1-D `[n]` là (n, 1): đích 2-D [n, D], không phẳng. idx 0-D (argmax,
    // field `i64[]`) cũng là (1, 1): đích lưu [1, D], ngữ nghĩa [D].
    if idx_ndim != 0 && idx_ndim != 1 && idx_ndim != 2 {
        return Err(unsupported(format!(
            "embedding idx {idx_name} must be a 0-D, 1-D or 2-D tensor (found ndim {idx_ndim})"
        )));
    }
    let wt = declared
        .get(&w_name)
        .ok_or_else(|| unknown_tensor(&w_name))?;
    let (w_rows, w_cols, w_dtype, w_ndim) = (wt.rows, wt.cols, wt.dtype, wt.ndim);
    if w_dtype != DType::F32 {
        return Err(unsupported(format!(
            "embedding weight {w_name} must be f32 (found {})",
            dtype_name(w_dtype)
        )));
    }
    if w_ndim != 2 {
        return Err(unsupported(format!(
            "embedding weight {w_name} must be a 2-D tensor (found ndim {w_ndim})"
        )));
    }
    // Một tensor idx chỉ dùng được với một vocab V: mẫu điền flat%V theo
    // lời gọi đầu sẽ vượt cận ở lời gọi sau nếu V khác — từ chối ở lowering
    // thay vì đổ lỗi dữ liệu D-0401 gây hiểu nhầm. Đợt 6a: `target` của
    // cross_entropy (V = C) tính chung.
    if let Some(prev) = vocabs.vocab_of(calls, &idx_name)
        && prev != w_rows
    {
        return Err(unsupported(format!(
            "embedding idx {idx_name} already used with vocab {prev}; shared idx with different vocab ({w_rows}) is not lowered yet"
        )));
    }
    let out_rows = idx_rows;
    // Chiều do người dùng khai báo: nhân có kiểm để tràn u64 thành lỗi typed
    // thay vì panic.
    let out_cols = idx_cols.checked_mul(w_cols).ok_or_else(|| {
        unsupported(format!(
            "embedding output size overflows u64 ({idx_cols} * {w_cols})"
        ))
    })?;
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            out_rows,
            out_cols,
            DType::F32,
            2,
        )?;
    }
    calls.push(LoweredCall::Embedding {
        dest: dest.clone(),
        idx: idx_name,
        idx_dtype,
        idx_ndim,
        weight: w_name,
        idx_rows,
        idx_cols,
        weight_rows: w_rows,
        weight_cols: w_cols,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: out_rows,
            cols: out_cols,
            dtype: DType::F32,
            ndim: 2,
        },
    );
    Ok(())
}

/// Cross entropy dạng hàm: `dest = cross_entropy(logits, target)` đúng
/// 2 đối số tên thuần đã khai báo; logits f32 2-D `[n, C]`, target i64 1-D
/// `[n]` (planner nhận target elem 8 `[n, 1]`). Đích mới nhận f32 0-D; đích đã
/// khai báo phải là `f32[]` (tam chốt kể cả ndim). Target dùng chung luật "một
/// tensor một vocab" với idx của embedding (V = C ở đây), lệch là N-0043.
fn lower_cross_entropy(
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
    vocabs: &mut IndexVocabs,
    ranks: &HashMap<String, SemRank>,
) -> Result<(), DriverFailure> {
    if args.len() != 2 {
        return Err(unsupported(format!(
            "cross_entropy takes exactly 2 arguments (found {})",
            args.len()
        )));
    }
    let logits_name = expr_name(&args[0])?;
    let target_name = expr_name(&args[1])?;
    let lt = declared
        .get(&logits_name)
        .ok_or_else(|| unknown_tensor(&logits_name))?;
    if lt.dtype != DType::F32 {
        return Err(unsupported(format!(
            "cross_entropy logits {logits_name} must be f32 (found {})",
            dtype_name(lt.dtype)
        )));
    }
    require_2d_f32(&logits_name, lt)?;
    let (rows, cols) = (lt.rows, lt.cols);
    let tt = declared
        .get(&target_name)
        .ok_or_else(|| unknown_tensor(&target_name))?;
    // Số phần tử của target 1-D: tensor 1-D, hoặc vector lưu `[1, n]`
    // ([`SemRank::Row`]) hay `[n, 1]` ([`SemRank::Vector`]).
    let elements = match ranks.get(&target_name) {
        Some(SemRank::Row) => Some(tt.cols),
        Some(SemRank::Vector) => Some(tt.rows),
        _ => (tt.ndim == 1).then_some(tt.rows),
    };
    let Some(elements) = elements.filter(|_| tt.dtype == DType::I64) else {
        return Err(unsupported(format!(
            "cross_entropy target {target_name} must be a 1-D i64 tensor (found {} ndim {})",
            dtype_name(tt.dtype),
            tt.ndim
        )));
    };
    if elements != rows {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "cross_entropy target {target_name} has {elements} elements but logits {logits_name} has {rows} rows"
            ),
            false,
        ));
    }
    if let Some(prev) = vocabs.vocab_of(calls, &target_name)
        && prev != cols
    {
        return Err(unsupported(format!(
            "cross_entropy target {target_name} already used with vocab {prev}; shared index tensor with different vocab ({cols}) is not lowered yet"
        )));
    }
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            1,
            1,
            DType::F32,
            0,
        )?;
    }
    calls.push(LoweredCall::CrossEntropy {
        dest: dest.clone(),
        logits: logits_name,
        target: target_name,
        rows,
        cols,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: 1,
            cols: 1,
            dtype: DType::F32,
            ndim: 0,
        },
    );
    Ok(())
}

/// Masked fill dạng hàm: `dest = masked_fill(x, mask, VALUE)` đúng 3 đối
/// số; x là tên tensor đã khai báo thuần f32 2-D, mask là tên tensor đã khai
/// báo thuần bool 2-D CÙNG shape với x (CLI v1 equal-shape restriction —
/// broadcast của planner bị từ chối ở đây với U-0203, vì binding toàn cục của
/// CLI không mang stride broadcast được), VALUE là literal Float/Neg/Int/NegInt
/// như alpha của scalar. Đích mới nhận f32 shape của x; đích đã khai báo phải
/// là f32 2-D cùng shape (tam chốt kể cả ndim). `dest == x` được hạ xuống;
/// verifier chặn chồng lấn out∩x (MaskedFillOperandOverlap -> ICE-0501). Miền
/// giá trị của VALUE (|value| <= f32::MAX với elem f32) thuộc planner
/// (MaskedFillShape).
fn lower_masked_fill(
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    if args.len() != 3 {
        return Err(unsupported(format!(
            "masked_fill takes exactly 3 arguments (found {})",
            args.len()
        )));
    }
    let value = parse_scalar_alpha(&args[2], "masked_fill value")?;
    let x_name = expr_name(&args[0])?;
    let m_name = expr_name(&args[1])?;
    let xt = declared
        .get(&x_name)
        .ok_or_else(|| unknown_tensor(&x_name))?;
    let (x_rows, x_cols, x_dtype) = (xt.rows, xt.cols, xt.dtype);
    if x_dtype != DType::F32 {
        return Err(unsupported(format!(
            "masked_fill operand {x_name} must be f32 (found {})",
            dtype_name(x_dtype)
        )));
    }
    require_2d_f32(&x_name, xt)?;
    let mt = declared
        .get(&m_name)
        .ok_or_else(|| unknown_tensor(&m_name))?;
    let (m_rows, m_cols, m_dtype, m_ndim) = (mt.rows, mt.cols, mt.dtype, mt.ndim);
    if m_dtype != DType::Bool {
        return Err(unsupported(format!(
            "masked_fill mask {m_name} must be bool (found {})",
            dtype_name(m_dtype)
        )));
    }
    if m_ndim != 2 {
        return Err(unsupported(format!(
            "masked_fill mask {m_name} must be a 2-D tensor (found ndim {m_ndim})"
        )));
    }
    if (m_rows, m_cols) != (x_rows, x_cols) {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "masked_fill mask shape mismatch: {m_name} is {m_rows}x{m_cols}, {x_name} is {x_rows}x{x_cols} (equal shapes required; broadcast masks are planner-only)"
            ),
            false,
        ));
    }
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            x_rows,
            x_cols,
            DType::F32,
            2,
        )?;
    }
    calls.push(LoweredCall::MaskedFill {
        dest: dest.clone(),
        x: x_name,
        mask: m_name,
        value,
        rows: x_rows,
        cols: x_cols,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: x_rows,
            cols: x_cols,
            dtype: DType::F32,
            ndim: 2,
        },
    );
    Ok(())
}

/// Rope dạng hàm: `dest = rope(x, cos, sin)`, tùy chọn thêm hằng nguyên
/// `heads` (mặc định 1; x.cols phải chia hết cho 2·heads, khác -> U-0203); ba
/// đối số đầu là tên thuần đã khai báo f32 2-D; x.cols chẵn >= 2 (odd/0 -> U-0203 ngay tại lowering,
/// planner cũng chặn RopeShape như lưới thứ hai), cos/sin cols == x.cols/heads/2 và
/// rows == 1 hoặc == x.rows (khác -> U-0203). Đích mới nhận f32 shape của x;
/// đích đã khai báo phải là f32 2-D cùng shape (tam chốt kể cả ndim, scalar
/// dest -> U-0203 qua chốt này). `dest == x` được hạ xuống; verifier chặn chồng
/// lấn out∩x (RopeOperandOverlap -> ICE-0501).
fn lower_rope(
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    if !matches!(args.len(), 3 | 4) {
        return Err(unsupported(format!(
            "rope takes 3 or 4 arguments (found {})",
            args.len()
        )));
    }
    let x_name = expr_name(&args[0])?;
    let c_name = expr_name(&args[1])?;
    let s_name = expr_name(&args[2])?;
    let xt = declared
        .get(&x_name)
        .ok_or_else(|| unknown_tensor(&x_name))?;
    let (x_rows, x_cols, x_dtype) = (xt.rows, xt.cols, xt.dtype);
    if x_dtype != DType::F32 {
        return Err(unsupported(format!(
            "rope operand {x_name} must be f32 (found {})",
            dtype_name(x_dtype)
        )));
    }
    require_2d_f32(&x_name, xt)?;
    if x_cols == 0 || x_cols % 2 != 0 {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "rope x shape mismatch: {x_name} is {x_rows}x{x_cols} (x cols must be even and >= 2 for the half-split last dimension)"
            ),
            false,
        ));
    }
    let heads = match args.get(3) {
        Some(arg) => parse_int_arg(arg, "rope heads")?,
        None => 1,
    };
    let heads = u64::try_from(heads)
        .ok()
        .filter(|h| *h >= 1 && (x_cols / 2).is_multiple_of(*h))
        .ok_or_else(|| {
            DriverFailure::new(
                codes::consts::U_0203,
                format!(
                    "rope heads mismatch: {x_name} is {x_rows}x{x_cols}, heads {heads} (heads must be at least 1 and x cols divisible by 2 * heads)"
                ),
                false,
            )
        })?;
    let half = x_cols / 2 / heads;
    let mut cos_sin_rows = [0u64; 2];
    for (slot, (op_name, tname)) in [("cos", c_name.as_str()), ("sin", s_name.as_str())]
        .into_iter()
        .enumerate()
    {
        let t = declared.get(tname).ok_or_else(|| unknown_tensor(tname))?;
        let (t_rows, t_cols, t_dtype) = (t.rows, t.cols, t.dtype);
        if t_dtype != DType::F32 {
            return Err(unsupported(format!(
                "rope {op_name} {tname} must be f32 (found {})",
                dtype_name(t_dtype)
            )));
        }
        require_2d_f32(tname, t)?;
        if t_cols != half || (t_rows != 1 && t_rows != x_rows) {
            return Err(DriverFailure::new(
                codes::consts::U_0203,
                format!(
                    "rope {op_name} shape mismatch: {tname} is {t_rows}x{t_cols}, {x_name} is {x_rows}x{x_cols} (cos/sin cols must equal x cols/heads/2 = {half} and rows must be 1 or x rows = {x_rows})"
                ),
                false,
            ));
        }
        cos_sin_rows[slot] = t_rows;
    }
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            x_rows,
            x_cols,
            DType::F32,
            2,
        )?;
    }
    calls.push(LoweredCall::Rope {
        dest: dest.clone(),
        x: x_name,
        cos: c_name,
        sin: s_name,
        cos_rows: cos_sin_rows[0],
        sin_rows: cos_sin_rows[1],
        rows: x_rows,
        cols: x_cols,
        heads,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: x_rows,
            cols: x_cols,
            dtype: DType::F32,
            ndim: 2,
        },
    );
    Ok(())
}

/// Dense attention dạng hàm:
/// `dest = dense_attention(q, k, v, SCALE, CAUSAL)` đúng 5 đối số; q/k/v là tên
/// thuần đã khai báo f32 2-D (scalar/khác dtype -> unsupported như mẫu rope;
/// unknown -> U-0205); D bằng nhau (q.cols == k.cols == v.cols) và k.rows ==
/// v.rows (khác -> U-0203 với headline rõ); SCALE qua `parse_scalar_alpha` (lỗi
/// giữ nguyên unsupported của helper); CAUSAL bắt buộc ExprKind::Bool (khác —
/// kể cả Int và Name — -> unsupported tường minh). Đích mới nhận f32 `[L, D]`;
/// đích đã khai báo phải là f32 2-D cùng shape (tam chốt kể cả ndim).
/// `dest == q` được hạ xuống; verifier chặn chồng lấn out∩q (ICE-0501) như
/// `dest == x` của rope.
fn lower_dense_attention(
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    if args.len() != 5 {
        return Err(unsupported(format!(
            "dense_attention takes exactly 5 arguments (found {})",
            args.len()
        )));
    }
    let q_name = expr_name(&args[0])?;
    let k_name = expr_name(&args[1])?;
    let v_name = expr_name(&args[2])?;
    let qt = declared
        .get(&q_name)
        .ok_or_else(|| unknown_tensor(&q_name))?;
    let (q_rows, q_cols, q_dtype) = (qt.rows, qt.cols, qt.dtype);
    if q_dtype != DType::F32 {
        return Err(unsupported(format!(
            "dense_attention q {q_name} must be f32 (found {})",
            dtype_name(q_dtype)
        )));
    }
    require_2d_f32(&q_name, qt)?;
    let kt = declared
        .get(&k_name)
        .ok_or_else(|| unknown_tensor(&k_name))?;
    let (k_rows, k_cols, k_dtype) = (kt.rows, kt.cols, kt.dtype);
    if k_dtype != DType::F32 {
        return Err(unsupported(format!(
            "dense_attention k {k_name} must be f32 (found {})",
            dtype_name(k_dtype)
        )));
    }
    require_2d_f32(&k_name, kt)?;
    let vt = declared
        .get(&v_name)
        .ok_or_else(|| unknown_tensor(&v_name))?;
    let (v_rows, v_cols, v_dtype) = (vt.rows, vt.cols, vt.dtype);
    if v_dtype != DType::F32 {
        return Err(unsupported(format!(
            "dense_attention v {v_name} must be f32 (found {})",
            dtype_name(v_dtype)
        )));
    }
    require_2d_f32(&v_name, vt)?;
    if q_cols != k_cols || q_cols != v_cols {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "dense_attention shape mismatch: q {q_name} is {q_rows}x{q_cols}, k {k_name} is {k_rows}x{k_cols}, v {v_name} is {v_rows}x{v_cols} (q/k/v cols must all equal D)"
            ),
            false,
        ));
    }
    if k_rows != v_rows {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "dense_attention shape mismatch: k {k_name} is {k_rows}x{k_cols}, v {v_name} is {v_rows}x{v_cols} (k and v must have equal rows S)"
            ),
            false,
        ));
    }
    let scale = parse_scalar_alpha(&args[3], "dense_attention scale")?;
    let is_causal = match &args[4].kind {
        ExprKind::Bool(b) => *b,
        _ => {
            return Err(unsupported(
                "dense_attention is_causal must be a bool literal (found non-bool argument)",
            ));
        }
    };
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            q_rows,
            q_cols,
            DType::F32,
            2,
        )?;
    }
    calls.push(LoweredCall::DenseAttn {
        dest: dest.clone(),
        q: q_name,
        k: k_name,
        v: v_name,
        scale,
        is_causal,
        rows: q_rows,
        cols: q_cols,
        s_rows: k_rows,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: q_rows,
            cols: q_cols,
            dtype: DType::F32,
            ndim: 2,
        },
    );
    Ok(())
}

/// Sample dạng hàm: `dest = sample(logits, TEMPERATURE, TOP_K, SEED)`
/// đúng 4 đối số; logits là tên thuần đã khai báo f32 2-D với mọi rows/cols kể
/// cả 0 (scalar/khác dtype -> unsupported như mẫu dense; unknown -> U-0205);
/// TEMPERATURE qua `parse_scalar_alpha` (lỗi giữ nguyên unsupported của helper;
/// miền <= 0 do planner chặn typed ở prepare); TOP_K qua `parse_int_arg` (giữ
/// nguyên giá trị có dấu để planner chặn miền âm); SEED qua `parse_sample_seed`
/// (u64 thô). `top_k = 1` là greedy: prepare hạ thành argmax trên logits một
/// hàng, đích i64 đúng `logits.shape[:-1]` như typeck: `[1]` cho logits `[1, C]`,
/// vô hướng cho logits vector ([`SemRank::Row`]), `[1, 1]` cho embedding xếp
/// chồng `[1, 1, D]`. Riêng field khai kiểu một phần tử (`i64[]`, `i64[1]`,
/// `i64[1, 1]`) nhận greedy giữ hạng đã khai, như typeck. Các `top_k` khác nhận
/// i64 `[R, 1]` ndim 2. Đích đã khai báo phải là i64 đúng shape/ndim đó (khác ->
/// U-0203). `dest == logits` luôn lệch dtype/shape ở tam chốt này -> U-0203.
fn lower_sample(
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
    ranks: &HashMap<String, SemRank>,
) -> Result<(), DriverFailure> {
    if args.len() != 4 {
        return Err(unsupported(format!(
            "sample takes exactly 4 arguments (found {})",
            args.len()
        )));
    }
    let logits_name = expr_name(&args[0])?;
    let lt = declared
        .get(&logits_name)
        .ok_or_else(|| unknown_tensor(&logits_name))?;
    if lt.dtype != DType::F32 {
        return Err(unsupported(format!(
            "sample logits {logits_name} must be f32 (found {})",
            dtype_name(lt.dtype)
        )));
    }
    require_2d_f32(&logits_name, lt)?;
    let (rows, cols) = (lt.rows, lt.cols);
    let temperature = parse_scalar_alpha(&args[1], "sample temperature")?;
    // Lúc chạy có DAZ: nhiệt độ f64 dưới chuẩn sẽ đọc là 0 và bị chối. Số chuẩn nhỏ
    // nhất chọn cùng phần tử (đường nhiệt độ rất nhỏ của kernel).
    let temperature = if temperature > 0.0 && temperature < f64::MIN_POSITIVE {
        f64::MIN_POSITIVE
    } else {
        temperature
    };
    let top_k = parse_int_arg(&args[2], "sample top_k")?;
    let seed = parse_sample_seed(&args[3])?;
    // `top_k = 1` là greedy: prepare hạ thành argmax (chỉ số phẳng toàn
    // tensor), nên chỉ đúng nghĩa khi logits có đúng một hàng.
    if top_k == 1 && rows != 1 {
        return Err(unsupported(format!(
            "sample with top_k = 1 lowers to argmax, which needs logits {logits_name} with exactly one row (found {rows} rows)"
        )));
    }
    // Đích đã có (khai kiểu hay gán trước đó, như `y = argmax(x)`) và chứa đúng
    // `rows` phần tử i64 thì giữ hạng của nó, cả ở phiên bản mới ([`versions`]):
    // mọi phiên bản của một tên cùng shape. Tên mới nhận hạng mặc định.
    let known_ndim = declared
        .get(&*versions::base(&dest))
        .filter(|t| (t.dtype, t.rows, t.cols) == (DType::I64, rows, 1))
        .map(|t| t.ndim);
    let dest_ndim = known_ndim.unwrap_or(match (top_k, ranks.get(&logits_name)) {
        (1, Some(SemRank::Row | SemRank::Vector)) => 0,
        (1, None) => 1,
        _ => 2,
    });
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            rows,
            1,
            DType::I64,
            dest_ndim,
        )?;
    }
    calls.push(LoweredCall::Sample {
        dest: dest.clone(),
        logits: logits_name,
        temperature,
        top_k,
        seed,
        rows,
        cols,
        dest_ndim,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows,
            cols: 1,
            dtype: DType::I64,
            ndim: dest_ndim,
        },
    );
    Ok(())
}

/// Copy dạng hàm: `dest = copy(src)` đúng 1 đối số; src là tên thuần đã
/// khai báo f32 2-D với mọi rows/cols kể cả 0 (scalar/khác dtype -> unsupported
/// như mẫu sample; unknown -> U-0205). Đích mới nhận f32 cùng shape; đích đã
/// khai báo phải là f32 2-D cùng shape kể cả ndim (khác -> U-0203 qua tam chốt,
/// gồm guard dtype). `dest == src` được hạ xuống ở đây (shape/dtype khớp) và bị
/// verifier chặn chồng lấn out∩src (ICE-0501) như `dest == x` của rope — không
/// đặc biệt hoá tại lowering.
fn lower_copy(
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    if args.len() != 1 {
        return Err(unsupported(format!(
            "copy takes exactly 1 argument (found {})",
            args.len()
        )));
    }
    let src_name = expr_name(&args[0])?;
    let st = declared
        .get(&src_name)
        .ok_or_else(|| unknown_tensor(&src_name))?;
    if st.dtype != DType::F32 {
        return Err(unsupported(format!(
            "copy src {src_name} must be f32 (found {})",
            dtype_name(st.dtype)
        )));
    }
    require_2d_f32(&src_name, st)?;
    let (rows, cols) = (st.rows, st.cols);
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            rows,
            cols,
            DType::F32,
            2,
        )?;
    }
    calls.push(LoweredCall::Copy {
        dest: dest.clone(),
        src: src_name,
        rows,
        cols,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows,
            cols,
            dtype: DType::F32,
            ndim: 2,
        },
    );
    Ok(())
}

/// Paged attention dạng hàm (mẫu driver):
/// `dest = paged_attention(q, block_table, tok_seq, ctx_len, SCALE, H_Q, H_KV, PAGE_TOKENS)`
/// đúng 8 đối số; bốn tham số đầu là tên thuần đã khai báo (q f32 2-D;
/// block_table/tok_seq/ctx_len i32 2-D, block_table đúng một sequence rows == 1
/// — khác -> U-0203 tường minh; tok/ctx cols == 1 và tok_seq.rows
/// == ctx_len.rows là guard shape duy nhất ở lowering, chia hết q.rows cho H_Q
/// để planner). SCALE qua `parse_scalar_alpha`; ba số nguyên qua
/// `parse_int_arg` giữ nguyên dấu để planner chặn miền 0/âm typed ở prepare.
/// Đích mới nhận f32 `[q.rows, q.cols]`; đích đã khai báo phải là f32 2-D cùng
/// shape kể cả ndim.
fn lower_paged_attention(
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    if args.len() != 8 {
        return Err(unsupported(format!(
            "paged_attention takes exactly 8 arguments (found {})",
            args.len()
        )));
    }
    let q_name = expr_name(&args[0])?;
    let bt_name = expr_name(&args[1])?;
    let ts_name = expr_name(&args[2])?;
    let cl_name = expr_name(&args[3])?;
    let qt = declared
        .get(&q_name)
        .ok_or_else(|| unknown_tensor(&q_name))?;
    if qt.dtype != DType::F32 {
        return Err(unsupported(format!(
            "paged_attention q {q_name} must be f32 (found {})",
            dtype_name(qt.dtype)
        )));
    }
    require_2d_f32(&q_name, qt)?;
    let (q_rows, q_cols) = (qt.rows, qt.cols);
    let bt = declared
        .get(&bt_name)
        .ok_or_else(|| unknown_tensor(&bt_name))?;
    let paged_i32_2d = |role: &str, name: &str, t: &DeclaredTensor| {
        if t.dtype != DType::I32 {
            return Err(unsupported(format!(
                "paged_attention {role} {name} must be i32 (found {})",
                dtype_name(t.dtype)
            )));
        }
        if t.ndim != 2 {
            return Err(unsupported(format!(
                "paged_attention {role} {name} must be a 2-D tensor (found ndim {})",
                t.ndim
            )));
        }
        Ok(())
    };
    paged_i32_2d("block_table", &bt_name, bt)?;
    let (bt_rows, bt_cols) = (bt.rows, bt.cols);
    if bt_rows != 1 {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "paged_attention block_table {bt_name} must have rows == 1 (one sequence; found rows {bt_rows})"
            ),
            false,
        ));
    }
    let tst = declared
        .get(&ts_name)
        .ok_or_else(|| unknown_tensor(&ts_name))?;
    paged_i32_2d("tok_seq", &ts_name, tst)?;
    let (ts_rows, ts_cols) = (tst.rows, tst.cols);
    if ts_cols != 1 {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!("paged_attention tok_seq {ts_name} must have cols == 1 (found cols {ts_cols})"),
            false,
        ));
    }
    let clt = declared
        .get(&cl_name)
        .ok_or_else(|| unknown_tensor(&cl_name))?;
    paged_i32_2d("ctx_len", &cl_name, clt)?;
    let (cl_rows, cl_cols) = (clt.rows, clt.cols);
    if cl_cols != 1 {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!("paged_attention ctx_len {cl_name} must have cols == 1 (found cols {cl_cols})"),
            false,
        ));
    }
    if ts_rows != cl_rows {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "paged_attention shape mismatch: tok_seq {ts_name} is {ts_rows}x{ts_cols}, ctx_len {cl_name} is {cl_rows}x{cl_cols} (tok_seq and ctx_len must have equal rows N)"
            ),
            false,
        ));
    }
    let scale = parse_scalar_alpha(&args[4], "paged_attention scale")?;
    let h_q = parse_paged_arg(&args[5], "paged_attention h_q")?;
    let h_kv = parse_paged_arg(&args[6], "paged_attention h_kv")?;
    let page_tokens = parse_paged_arg(&args[7], "paged_attention page_tokens")?;
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            q_rows,
            q_cols,
            DType::F32,
            2,
        )?;
    }
    calls.push(LoweredCall::PagedAttn {
        dest: dest.clone(),
        q: q_name,
        block_table: bt_name,
        tok_seq: ts_name,
        ctx_len: cl_name,
        scale,
        h_q,
        h_kv,
        page_tokens,
        rows: q_rows,
        cols: q_cols,
        block_rows: bt_rows,
        block_cols: bt_cols,
        tok_rows: ts_rows,
        cache: None,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: q_rows,
            cols: q_cols,
            dtype: DType::F32,
            ndim: 2,
        },
    );
    Ok(())
}

/// Scalar dạng hàm: `dest = scale(x, ALPHA)` đúng 2 đối số (tên tensor
/// thuần đã khai báo, hằng alpha dạng literal); `dest = axpy(y, x, ALPHA)` đúng
/// 3 đối số với ngữ nghĩa inout — đích của axpy PHẢI là chính tensor y đang
/// tích lũy.
fn lower_scalar(
    kind: ScaleAxpyKind,
    callee_name: &str,
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    let expected = match kind {
        ScaleAxpyKind::Scale => 2usize,
        ScaleAxpyKind::Axpy => 3usize,
    };
    if args.len() != expected {
        return Err(unsupported(format!(
            "{} takes exactly {expected} arguments (found {})",
            callee_name,
            args.len()
        )));
    }
    let alpha = parse_scalar_alpha(&args[expected - 1], "scale/axpy alpha")?;
    // Tên/shape các toán hạng theo từng loại; cả hai loại đều đòi toán hạng f32
    // thuần tên đã khai báo.
    let (x_name, y_name) = match kind {
        ScaleAxpyKind::Scale => (expr_name(&args[0])?, None),
        ScaleAxpyKind::Axpy => {
            let y = expr_name(&args[0])?;
            let x = expr_name(&args[1])?;
            if dest != y {
                return Err(unsupported(
                    "axpy dest must be its y tensor (in-place accumulation)",
                ));
            }
            // x trùng y là đọc vùng đang ghi, kernel cấm chồng.
            if x == y {
                return Err(unsupported(format!(
                    "axpy updates {y} in place, so x must be a different tensor; use `t = copy({y})` and pass t"
                )));
            }
            (x, Some(y))
        }
    };
    let xt = declared
        .get(&x_name)
        .ok_or_else(|| unknown_tensor(&x_name))?;
    let (x_rows, x_cols, x_dtype) = (xt.rows, xt.cols, xt.dtype);
    if x_dtype != DType::F32 {
        return Err(unsupported(format!(
            "{callee_name} operand {x_name} must be f32 (found {})",
            dtype_name(x_dtype)
        )));
    }
    // x cũng phải 2-D: scalar x từng lọt qua cổng dtype rồi chết muộn
    // ICE-0511 ở runtime.
    require_2d_f32(&x_name, xt)?;
    let (rows, cols) = match kind {
        ScaleAxpyKind::Scale => (x_rows, x_cols),
        ScaleAxpyKind::Axpy => {
            let y_ref = y_name.as_deref().expect("axpy has a y operand");
            let yt = declared.get(y_ref).ok_or_else(|| unknown_tensor(y_ref))?;
            let (y_rows, y_cols, y_dtype) = (yt.rows, yt.cols, yt.dtype);
            if y_dtype != DType::F32 {
                return Err(unsupported(format!(
                    "axpy operand {y_ref} must be f32 (found {})",
                    dtype_name(y_dtype)
                )));
            }
            require_2d_f32(y_ref, yt)?;
            if (y_rows, y_cols) != (x_rows, x_cols) {
                return Err(DriverFailure::new(
                    codes::consts::U_0203,
                    format!(
                        "axpy shape mismatch: {y_ref} is {y_rows}x{y_cols}, {x_name} is {x_rows}x{x_cols} (equal shapes required)"
                    ),
                    false,
                ));
            }
            (y_rows, y_cols)
        }
    };
    // Chốt chặn đích đã khai báo như cast: tên đích giữ nguyên shape/dtype f32.
    // Scale tại chỗ (`a = scale(a, alpha)`) là chồng lấn x∩out mà verifier phân
    // loại ICE-0501; cho qua lowering để planner/verifier phát diagnostic đó
    // như unary tại chỗ.
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            rows,
            cols,
            DType::F32,
            2,
        )?;
    }
    calls.push(LoweredCall::Scalar {
        kind,
        dest: dest.clone(),
        x: x_name,
        y: y_name,
        alpha,
        rows,
        cols,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows,
            cols,
            dtype: DType::F32,
            ndim: 2,
        },
    );
    Ok(())
}

/// `dest = minimum(a, b)` / `dest = maximum(a, b)`: đúng hai đối số tên thuần,
/// đích f32.
fn lower_min_max(
    op: CompareOpKind,
    callee_name: &str,
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    if args.len() != 2 {
        return Err(unsupported(format!(
            "{callee_name} takes exactly 2 arguments (found {})",
            args.len()
        )));
    }
    let lhs = expr_name(&args[0])?;
    let rhs = expr_name(&args[1])?;
    lower_compare(op, DType::F32, dest, lhs, rhs, declared, calls)
}

/// Unary dạng hàm `dest = silu(x)`, `gelu(x)`, `relu(x)`: callee phải là tên thuần
/// đó, đúng một đối số là tên tensor đã khai báo thuần.
/// `dest == src` (tại chỗ) được hạ xuống ở đây; planner/verifier sẽ từ chối
/// chồng lấn x∩out và bề mặt đó thành diagnostic biên dịch ICE-0501, không đặc
/// biệt hoá tại lowering.
fn lower_unary(
    callee_name: &str,
    dest: String,
    args: &[Expr],
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    let op = match callee_name {
        "silu" => UnaryOpKind::Silu,
        "gelu" => UnaryOpKind::Gelu,
        "relu" => UnaryOpKind::Relu,
        other => {
            return Err(unsupported(format!(
                "call callee {other:?} is not lowered yet (only `silu`, `gelu`, `relu`, `minimum`, `maximum`, `cast`, `scale`, `axpy`, `softmax`, `rmsnorm`, `layernorm`, `sum`, `mean`, `max`, `argmax`, `embedding`, `masked_fill`, `rope`, `dense_attention`, `sample`, `copy` and `paged_attention`; `paged_kv_write` is an expression statement, not an assignment)"
            )));
        }
    };
    if args.len() != 1 {
        return Err(unsupported(format!(
            "{callee_name} takes exactly 1 argument (found {})",
            args.len()
        )));
    }
    let src = expr_name(&args[0])?;
    let s = declared.get(&src).ok_or_else(|| unknown_tensor(&src))?;
    let (s_rows, s_cols, s_dtype) = (s.rows, s.cols, s.dtype);
    if s_dtype != DType::F32 {
        return Err(unsupported(format!(
            "{callee_name} operand {src} must be f32 (found {})",
            dtype_name(s_dtype)
        )));
    }
    require_2d_f32(&src, s)?;
    // Cùng chốt chặn đổi shape như binary: tên đích đã khai báo phải
    // giữ nguyên shape; unary giữ shape nguồn nên đích mới nhận shape đó.
    if let Some(existing) = declared.get(&dest)
        && (existing.rows, existing.cols, existing.dtype, existing.ndim)
            != (s_rows, s_cols, s_dtype, 2)
    {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "tensor {dest} already has shape {}x{}; reassignment to {}x{} changes shape (use a new tensor name)",
                existing.rows, existing.cols, s_rows, s_cols
            ),
            false,
        ));
    }
    calls.push(LoweredCall::Unary {
        dest: dest.clone(),
        src,
        op,
        rows: s_rows,
        cols: s_cols,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: s_rows,
            cols: s_cols,
            dtype: DType::F32,
            ndim: 2,
        },
    );
    Ok(())
}

/// Phép gán toán tử `dest = lhs <op> rhs` giữa hai tên tensor đã khai báo: kiểm
/// chung hai toán hạng và đích, rồi hạ theo loại (matmul, so sánh, từng phần
/// tử).
fn lower_operator(
    dest: String,
    value: &Expr,
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    let (ast_op, lhs_expr, rhs_expr) = match &value.kind {
        ExprKind::Binary { op, lhs, rhs } => (op.clone(), lhs, rhs),
        ExprKind::Keep(_) => {
            return Err(unsupported(format!(
                "`keep` only marks a value stored by `append`; write `{} = ...` without it",
                versions::display(&dest)
            )));
        }
        _ => {
            return Err(unsupported(
                "only `name = a <op> b` and `name = silu(a)` / `name = gelu(a)` assignments are lowered",
            ));
        }
    };
    let lhs = expr_name(lhs_expr)?;
    let rhs = expr_name(rhs_expr)?;
    let a = declared.get(&lhs).ok_or_else(|| unknown_tensor(&lhs))?;
    let b = declared.get(&rhs).ok_or_else(|| unknown_tensor(&rhs))?;
    let (a_rows, a_cols, a_dtype) = (a.rows, a.cols, a.dtype);
    let (b_rows, b_cols, b_dtype) = (b.rows, b.cols, b.dtype);
    let compare_op = match ast_op {
        mll_core::ast::BinOp::Eq => Some(CompareOpKind::Eq),
        mll_core::ast::BinOp::Lt => Some(CompareOpKind::Lt),
        _ => None,
    };
    if matches!(
        ast_op,
        mll_core::ast::BinOp::Add
            | mll_core::ast::BinOp::Sub
            | mll_core::ast::BinOp::Mul
            | mll_core::ast::BinOp::MatMul
            | mll_core::ast::BinOp::Div
    ) && (a_dtype != DType::F32 || b_dtype != DType::F32)
    {
        return Err(unsupported(format!(
            "binary/unary/matmul operands must be f32 ({lhs} is {}, {rhs} is {})",
            dtype_name(a_dtype),
            dtype_name(b_dtype)
        )));
    }
    // Scalar (ndim 0) không làm toán hạng được: binding của nó là ndim 0
    // nên kernel 2-D sẽ lệch shape.
    require_2d_f32(&lhs, a)?;
    require_2d_f32(&rhs, b)?;
    // Phân định theo toán tử: `@` luôn là matmul và đòi
    // `a.cols == b.rows`; `*`/`+`/`-`/`/` luôn elementwise và đòi shape bằng
    // nhau. Lệch ở cả hai đường là U-0203.
    let is_matmul = ast_op == mll_core::ast::BinOp::MatMul;
    if is_matmul && a_cols != b_rows {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "matmul inner dimension mismatch: {lhs} is {a_rows}x{a_cols}, {rhs} is {b_rows}x{b_cols}",
            ),
            false,
        ));
    }
    let out = if is_matmul {
        (a_rows, b_cols, DType::F32)
    } else if let Some(op) = compare_op {
        let _ = op;
        let _ = broadcast_out_shape(&lhs, a_rows, a_cols, &rhs, b_rows, b_cols);
        (a_rows.max(b_rows), a_cols.max(b_cols), DType::Bool)
    } else {
        // Elementwise theo broadcast NumPy . Cặp không broadcast được bị
        // chối ở nhánh dưới.
        let (rows, cols) =
            broadcast_dims((a_rows, a_cols), (b_rows, b_cols)).unwrap_or((a_rows, a_cols));
        (rows, cols, DType::F32)
    };
    require_operator_dest(&dest, out, declared)?;
    if is_matmul {
        calls.push(LoweredCall::Matmul {
            dest: dest.clone(),
            lhs,
            rhs,
            rows: a_rows,
            inner: a_cols,
            cols: b_cols,
        });
        declared.insert(
            dest,
            DeclaredTensor {
                rows: a_rows,
                cols: b_cols,
                dtype: DType::F32,
                ndim: 2,
            },
        );
    } else if let Some(op) = compare_op {
        lower_compare(op, DType::Bool, dest, lhs, rhs, declared, calls)?;
    } else {
        let op = elementwise_op(ast_op)?;
        let (out_rows, out_cols) =
            elementwise_out_shape(&lhs, (a_rows, a_cols), &rhs, (b_rows, b_cols))?;
        calls.push(LoweredCall::Binary {
            dest: dest.clone(),
            lhs,
            rhs,
            op,
            rows: out_rows,
            cols: out_cols,
            lhs_shape: (a_rows, a_cols),
            rhs_shape: (b_rows, b_cols),
        });
        declared.insert(
            dest,
            DeclaredTensor {
                rows: out_rows,
                cols: out_cols,
                dtype: DType::F32,
                ndim: 2,
            },
        );
    }
    Ok(())
}

/// Shape-changing reassignment bị cấm ở lowering: một tên tensor chỉ
/// có một shape trong suốt chương trình; đổi shape phải dùng tên mới. Trước đây
/// dest được ghi đè shape âm thầm khiến planner giữ shape đầu và lỗi nổ muộn ở
/// runtime (ICE-0511) hoặc báo sai call.
fn require_operator_dest(
    dest: &str,
    (out_rows, out_cols, out_dtype): (u64, u64, DType),
    declared: &HashMap<String, DeclaredTensor>,
) -> Result<(), DriverFailure> {
    if let Some(existing) = declared.get(dest)
        && (existing.rows, existing.cols, existing.dtype, existing.ndim)
            != (out_rows, out_cols, out_dtype, 2)
    {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "tensor {dest} already has shape {}x{} dtype {}; reassignment to {}x{} dtype {} changes shape/dtype; declared dest dtype must match the operation output dtype (use a new tensor name)",
                existing.rows,
                existing.cols,
                dtype_name(existing.dtype),
                out_rows,
                out_cols,
                dtype_name(out_dtype)
            ),
            false,
        ));
    }
    Ok(())
}

/// So sánh hai toán hạng f32 2-D cùng shape: `==`, `<` (đích bool) và `minimum`,
/// `maximum` (đích f32).
fn lower_compare(
    op: CompareOpKind,
    out_dtype: DType,
    dest: String,
    lhs: String,
    rhs: String,
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    let a = declared.get(&lhs).ok_or_else(|| unknown_tensor(&lhs))?;
    let b = declared.get(&rhs).ok_or_else(|| unknown_tensor(&rhs))?;
    let (a_rows, a_cols, a_dtype) = (a.rows, a.cols, a.dtype);
    let (b_rows, b_cols, b_dtype) = (b.rows, b.cols, b.dtype);
    require_f32_operands(&lhs, a_dtype, &rhs, b_dtype)?;
    require_2d_f32(&lhs, a)?;
    require_2d_f32(&rhs, b)?;
    let (out_rows, out_cols) = broadcast_out_shape(&lhs, a_rows, a_cols, &rhs, b_rows, b_cols)?;
    require_equal_compare_shapes(&lhs, a_rows, a_cols, &rhs, b_rows, b_cols)?;
    if let Some(existing) = declared.get(&dest) {
        require_dest_shape_dtype(
            &dest,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            out_rows,
            out_cols,
            out_dtype,
            2,
        )?;
    }
    calls.push(LoweredCall::Compare {
        dest: dest.clone(),
        lhs,
        rhs,
        op,
        rows: out_rows,
        cols: out_cols,
    });
    declared.insert(
        dest,
        DeclaredTensor {
            rows: out_rows,
            cols: out_cols,
            dtype: out_dtype,
            ndim: 2,
        },
    );
    Ok(())
}

/// Op từng phần tử của toán tử `+`, `-`, `*`, `/`; so sánh `==`/`<` hạ ở
/// nhánh riêng, toán tử khác chưa hạ được.
fn elementwise_op(ast_op: mll_core::ast::BinOp) -> Result<BinaryOpKind, DriverFailure> {
    match ast_op {
        mll_core::ast::BinOp::Add => Ok(BinaryOpKind::Add),
        mll_core::ast::BinOp::Sub => Ok(BinaryOpKind::Sub),
        mll_core::ast::BinOp::Mul => Ok(BinaryOpKind::Mul),
        mll_core::ast::BinOp::Div => Ok(BinaryOpKind::Div),
        _ => Err(unsupported(
            "only `name = a <op> b` assignments with `+`, `-`, `*`, `/`, `@` and comparisons `==`, `<` are lowered",
        )),
    }
}

/// Shape đích của phép từng phần tử (broadcast NumPy); cặp không
/// broadcast được là U-0203.
fn elementwise_out_shape(
    lhs: &str,
    (a_rows, a_cols): (u64, u64),
    rhs: &str,
    (b_rows, b_cols): (u64, u64),
) -> Result<(u64, u64), DriverFailure> {
    broadcast_dims((a_rows, a_cols), (b_rows, b_cols)).ok_or_else(|| {
        DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "elementwise shape mismatch: {lhs} is {a_rows}x{a_cols}, {rhs} is {b_rows}x{b_cols} (each dimension must be equal or 1)",
            ),
            false,
        )
    })
}

/// Topk pair-dest: `(values, indices) = topk(x, k)` đúng 2 đích khác tên
/// (trùng -> U-0205 như mẫu duplicate tensor name của field); value phải là
/// Call callee thuần `topk` đúng 2 đối số. x là tên thuần đã khai báo f32 2-D
/// `[R, C]` (unknown -> U-0205 qua unknown_tensor; scalar/khác dtype ->
/// unsupported như mẫu sample); k qua `parse_int_arg` sẵn có (Int/Neg(Int) có
/// dấu; Float/Name/Bool -> unsupported của helper) — giá trị âm giữ nguyên để
/// planner chặn typed ở prepare như sample top_k. Guard từng đích qua tam chốt
/// với (rows, k, dtype, 2) riêng: values f32, indices i64; sai -> U-0203.
/// `values == x` với k == C qua được guard shape rồi bị verifier chặn overlap ở
/// prepare (ICE-0501 như rope) — không đặc biệt hoá tại lowering;
/// `indices == x` bị guard dtype chặn U-0203. k có thể bằng 0 (shape `[R, 0]`
/// hợp lệ); với k âm, các slot u64 (guard/insert) kẹp về 0 để planner là nơi
/// chặn miền k typed (planner kiểm k < 0 trước cols == k).
fn lower_topk_pair(
    targets: &[Ident],
    value: &Expr,
    declared: &mut HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    if targets.len() != 2 {
        return Err(unsupported(format!(
            "topk pair assignment takes exactly 2 targets (found {})",
            targets.len()
        )));
    }
    let values_name = targets[0].name.clone();
    let indices_name = targets[1].name.clone();
    if values_name == indices_name {
        return Err(DriverFailure::new(
            codes::consts::U_0205,
            format!("duplicate tensor name {values_name}"),
            false,
        ));
    }
    let ExprKind::Call { callee, args } = &value.kind else {
        return Err(unsupported(
            "pair assignment value must be a `topk(x, k)` call",
        ));
    };
    let callee_name = expr_name(callee)?;
    if callee_name.as_str() != "topk" {
        return Err(unsupported(format!(
            "pair assignment callee {callee_name:?} is not lowered yet (only `topk`)"
        )));
    }
    if args.len() != 2 {
        return Err(unsupported(format!(
            "topk takes exactly 2 arguments (found {})",
            args.len()
        )));
    }
    let x_name = expr_name(&args[0])?;
    let xt = declared
        .get(&x_name)
        .ok_or_else(|| unknown_tensor(&x_name))?;
    if xt.dtype != DType::F32 {
        return Err(unsupported(format!(
            "topk x {x_name} must be f32 (found {})",
            dtype_name(xt.dtype)
        )));
    }
    require_2d_f32(&x_name, xt)?;
    let (rows, cols) = (xt.rows, xt.cols);
    let k = parse_int_arg(&args[1], "topk k")?;
    let k_u64 = u64::try_from(k).unwrap_or(0);
    if let Some(existing) = declared.get(&values_name) {
        require_dest_shape_dtype(
            &values_name,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            rows,
            k_u64,
            DType::F32,
            2,
        )?;
    }
    if let Some(existing) = declared.get(&indices_name) {
        require_dest_shape_dtype(
            &indices_name,
            existing.rows,
            existing.cols,
            existing.dtype,
            existing.ndim,
            rows,
            k_u64,
            DType::I64,
            2,
        )?;
    }
    calls.push(LoweredCall::Topk {
        values: values_name.clone(),
        indices: indices_name.clone(),
        x: x_name,
        k,
        rows,
        cols,
    });
    declared.insert(
        values_name,
        DeclaredTensor {
            rows,
            cols: k_u64,
            dtype: DType::F32,
            ndim: 2,
        },
    );
    declared.insert(
        indices_name,
        DeclaredTensor {
            rows,
            cols: k_u64,
            dtype: DType::I64,
            ndim: 2,
        },
    );
    Ok(())
}

/// Paged KV write dạng Expr-statement (mẫu driver):
/// `paged_kv_write(k_new, v_new, block_table, tok_seq, tok_pos, H_KV, PAGE_TOKENS)`
/// đúng 7 đối số và KHÔNG có đích gán (gán vào dest là lỗi ở đường Assign cũ —
/// callee này không hạ ở đó). k_new/v_new là tên thuần đã khai báo f32 2-D cùng
/// dims; block_table i32 2-D rows == 1 (một sequence như paged_attention);
/// tok_seq/tok_pos i32 2-D cols == 1 và rows bằng nhau (guard shape duy nhất ở
/// lowering; k_new.rows % H_KV để planner). Hai số nguyên qua `parse_int_arg`
/// giữ nguyên dấu cho planner.
fn lower_paged_kv_write(
    args: &[Expr],
    declared: &HashMap<String, DeclaredTensor>,
    calls: &mut Vec<LoweredCall>,
) -> Result<(), DriverFailure> {
    if args.len() != 7 {
        return Err(unsupported(format!(
            "paged_kv_write takes exactly 7 arguments (found {})",
            args.len()
        )));
    }
    let k_name = expr_name(&args[0])?;
    let v_name = expr_name(&args[1])?;
    let bt_name = expr_name(&args[2])?;
    let ts_name = expr_name(&args[3])?;
    let tp_name = expr_name(&args[4])?;
    let paged_i32_2d = |role: &str, name: &str, t: &DeclaredTensor| {
        if t.dtype != DType::I32 {
            return Err(unsupported(format!(
                "paged_kv_write {role} {name} must be i32 (found {})",
                dtype_name(t.dtype)
            )));
        }
        if t.ndim != 2 {
            return Err(unsupported(format!(
                "paged_kv_write {role} {name} must be a 2-D tensor (found ndim {})",
                t.ndim
            )));
        }
        Ok(())
    };
    let kt = declared
        .get(&k_name)
        .ok_or_else(|| unknown_tensor(&k_name))?;
    if kt.dtype != DType::F32 {
        return Err(unsupported(format!(
            "paged_kv_write k_new {k_name} must be f32 (found {})",
            dtype_name(kt.dtype)
        )));
    }
    require_2d_f32(&k_name, kt)?;
    let (k_rows, k_cols) = (kt.rows, kt.cols);
    let vt = declared
        .get(&v_name)
        .ok_or_else(|| unknown_tensor(&v_name))?;
    if vt.dtype != DType::F32 {
        return Err(unsupported(format!(
            "paged_kv_write v_new {v_name} must be f32 (found {})",
            dtype_name(vt.dtype)
        )));
    }
    require_2d_f32(&v_name, vt)?;
    let (v_rows, v_cols) = (vt.rows, vt.cols);
    if (k_rows, k_cols) != (v_rows, v_cols) {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "paged_kv_write shape mismatch: k_new {k_name} is {k_rows}x{k_cols}, v_new {v_name} is {v_rows}x{v_cols} (k_new and v_new must have equal dims)"
            ),
            false,
        ));
    }
    let bt = declared
        .get(&bt_name)
        .ok_or_else(|| unknown_tensor(&bt_name))?;
    paged_i32_2d("block_table", &bt_name, bt)?;
    let (bt_rows, bt_cols) = (bt.rows, bt.cols);
    if bt_rows != 1 {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "paged_kv_write block_table {bt_name} must have rows == 1 (one sequence; found rows {bt_rows})"
            ),
            false,
        ));
    }
    let tst = declared
        .get(&ts_name)
        .ok_or_else(|| unknown_tensor(&ts_name))?;
    paged_i32_2d("tok_seq", &ts_name, tst)?;
    let (ts_rows, ts_cols) = (tst.rows, tst.cols);
    if ts_cols != 1 {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!("paged_kv_write tok_seq {ts_name} must have cols == 1 (found cols {ts_cols})"),
            false,
        ));
    }
    let tpt = declared
        .get(&tp_name)
        .ok_or_else(|| unknown_tensor(&tp_name))?;
    paged_i32_2d("tok_pos", &tp_name, tpt)?;
    let (tp_rows, tp_cols) = (tpt.rows, tpt.cols);
    if tp_cols != 1 {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!("paged_kv_write tok_pos {tp_name} must have cols == 1 (found cols {tp_cols})"),
            false,
        ));
    }
    if ts_rows != tp_rows {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "paged_kv_write shape mismatch: tok_seq {ts_name} is {ts_rows}x{ts_cols}, tok_pos {tp_name} is {tp_rows}x{tp_cols} (tok_seq and tok_pos must have equal rows Ntok)"
            ),
            false,
        ));
    }
    let h_kv = parse_paged_arg(&args[5], "paged_kv_write h_kv")?;
    let page_tokens = parse_paged_arg(&args[6], "paged_kv_write page_tokens")?;
    calls.push(LoweredCall::PagedKvWrite {
        k_new: k_name,
        v_new: v_name,
        block_table: bt_name,
        tok_seq: ts_name,
        tok_pos: tp_name,
        h_kv,
        page_tokens,
        rows: k_rows,
        cols: k_cols,
        block_rows: bt_rows,
        block_cols: bt_cols,
        tok_rows: ts_rows,
        cache: None,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use mll_core::ast::{Expr, ExprKind, Ident, InferDecl, Item, Program, Stmt};
    use mll_core::lexer::Span;

    use super::lower_program;

    const Z: Span = Span {
        start: 0,
        end: 0,
        line: 1,
        col: 1,
    };

    #[test]
    fn load_checkpoint_named_option_rejected_in_lowering() {
        // Parser nguồn không sinh Named cho load_checkpoint; dựng AST trực
        // tiếp để khóa cổng lowering độc lập với typeck (C-5).
        let call = Expr {
            kind: ExprKind::Call {
                callee: Box::new(Expr {
                    kind: ExprKind::Name("load_checkpoint".to_string()),
                    span: Z,
                }),
                args: vec![
                    Expr {
                        kind: ExprKind::Str("p.ckpt".to_string()),
                        span: Z,
                    },
                    Expr {
                        kind: ExprKind::Named {
                            name: Ident {
                                name: "every".to_string(),
                                span: Z,
                            },
                            value: Box::new(Expr {
                                kind: ExprKind::Int(5),
                                span: Z,
                            }),
                        },
                        span: Z,
                    },
                ],
            },
            span: Z,
        };
        let program = Program {
            items: vec![Item::Infer(InferDecl {
                model: Ident {
                    name: "M".to_string(),
                    span: Z,
                },
                body: vec![Stmt::Expr(call)],
                span: Z,
            })],
        };
        let err = lower_program(&program, std::path::Path::new("x.mll"), &[])
            .expect_err("load_checkpoint với Named phải lỗi ở lowering");
        assert_eq!(err.diagnostic.code().to_string(), "N-0043");
        assert!(
            err.diagnostic
                .headline()
                .contains("load_checkpoint has no option `every`"),
            "{}",
            err.diagnostic.headline()
        );
    }
}

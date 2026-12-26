//! KV-cache của vòng decode: `kv: KvCache { heads, head_dim, max_tokens }` trong
//! thân `sequence`, ghi bằng `kv.append(keep k, keep v)`, đọc bằng
//! `attend(q, kv, SCALE)`.
//!
//! Lúc hạ, hai câu đó thành `paged_kv_write` và `paged_attention` có sẵn. Bảng
//! trang và ba chỉ số của chúng là tensor i32 nội bộ, tên có dấu chấm (lexer
//! không cho trong tên người dùng) nên không trùng tên nào khác. Lời gọi mang tên
//! cache (`LoweredCall::cache`) để báo cáo in câu của nguồn.
//!
//! Lúc chạy, `s` là một sequence của `PagedPool`: giữ chỗ đủ trang trước bước đầu,
//! lấy thêm một slot cho mỗi token được đưa vào thân ([`CacheFeed`]). Các cache
//! của `s` ghi cùng vị trí nên chung một dãy trang: pool cấp trang `p` trong
//! `[0, M)`, cache thứ i ghi vào trang vật lý `i * M + p`.

use std::collections::HashMap;

use mll_core::ast::{Expr, ExprKind, Stmt};
use mll_core::codes;
use mll_core::dtype::DType;
use mll_core::lexer::Span;
use mll_core::paged::{PagedConfig, PagedPool, SeqHandle};
use mll_core::schema::{self, KvCacheCfg};

use crate::prefill::{PromptBlock, block_name};
use crate::{
    At, DeclaredTensor, DriverFailure, LoweredCall, driver_paged_config, paged_failure, unsupported,
};

/// Số token một trang giữ, như pool của driver.
fn page_tokens() -> u32 {
    driver_paged_config().page_tokens
}

/// Tên tensor nội bộ `<tên>.<phần>`.
fn internal(name: &str, part: &str) -> String {
    format!("{name}.{part}")
}

/// Bảng trang i32 `[1, M]` của cache `name`.
fn table_name(name: &str) -> String {
    internal(name, "pages")
}

/// Cache của `sequence` đang hạ.
pub(crate) struct Caches {
    seq: String,
    /// Cấu hình chung của mọi cache; `None` khi không khai cache nào.
    cfg: Option<KvCacheCfg>,
    /// Tên cache theo thứ tự khai và cache đó đã `append` trong thân chưa.
    names: Vec<(String, bool, Span)>,
}

impl Caches {
    /// Tách các `KvCache` đứng đầu thân `sequence`; phần còn lại trả nguyên. Cấu
    /// hình và việc mọi cache khai giống nhau đã kiểm ở cổng (U-0206).
    pub(crate) fn split<'b>(
        seq: &str,
        body: &'b [Stmt],
    ) -> Result<(Caches, &'b [Stmt]), DriverFailure> {
        let mut caches = Caches {
            seq: seq.to_string(),
            cfg: None,
            names: Vec::new(),
        };
        let mut rest = body;
        while let [Stmt::Field(field), tail @ ..] = rest {
            let Some(cfg) = schema::kv_cache(field).map_err(|e| DriverFailure {
                diagnostic: e.diagnostic(),
                stops_session: false,
            })?
            else {
                break;
            };
            caches.cfg = Some(cfg);
            caches
                .names
                .push((field.name.name.clone(), false, field.span));
            rest = tail;
        }
        if let Some(late) = rest.iter().find_map(|stmt| match stmt {
            Stmt::Field(field) if schema::is_kv_cache(field) => Some(&field.name),
            _ => None,
        }) {
            return Err(unsupported(format!(
                "KvCache `{}` must come first in the body of sequence {seq}",
                late.name
            ))
            .at(late.span));
        }
        Ok((caches, rest))
    }

    /// Mọi token mà vòng có thể đưa vào cache phải vừa `max_tokens`: prompt dài tới
    /// cận `prompt_bound`, rồi mọi token sinh ra trừ token cuối (U-0304).
    pub(crate) fn check_capacity(
        &self,
        prompt_bound: u64,
        count: u64,
    ) -> Result<(), DriverFailure> {
        let (Some(cfg), Some((name, _, span))) = (self.cfg, self.names.first()) else {
            return Ok(());
        };
        let reach = prompt_bound.saturating_add(count - 1);
        if reach <= u64::from(cfg.max_tokens) {
            return Ok(());
        }
        Err(DriverFailure::new(
            codes::consts::U_0304,
            format!(
                "KvCache `{name}` holds max_tokens = {}, but sequence {} can reach {reach} tokens (prompt bound {prompt_bound} + {count} steps - 1); raise max_tokens to at least {reach}, or lower the prompt bound or the repeat count",
                cfg.max_tokens, self.seq
            ),
            false,
        )
        .at(*span))
    }

    /// Đổi `kv.append(keep k, keep v)` và `y = attend(q, kv, SCALE)` thành lời gọi
    /// `paged_*` trên tensor nội bộ; câu khác giữ nguyên. Mỗi cache có đúng một
    /// `append`, đứng trước mọi `attend` của nó: đọc trước khi ghi sẽ gặp ô của
    /// token hiện tại còn trống.
    pub(crate) fn rewrite(&mut self, stmt: &mut Stmt) -> Result<(), DriverFailure> {
        let Some(cfg) = self.cfg else { return Ok(()) };
        let expr = match stmt {
            Stmt::Expr(expr) | Stmt::Assign { value: expr, .. } => expr,
            _ => return Ok(()),
        };
        let span = expr.span;
        let ExprKind::Call { callee, args } = &expr.kind else {
            return Ok(());
        };
        let name_of = |e: &Expr| match &e.kind {
            ExprKind::Name(n) => Some(n.clone()),
            _ => None,
        };
        let int = |v: u32| literal(ExprKind::Int(u64::from(v)), span);
        let index = |part: &str| literal(ExprKind::Name(internal(&self.seq, part)), span);
        let heads = int(cfg.heads);
        let page = int(page_tokens());
        let (op, args) = match &callee.kind {
            ExprKind::Member { base, member } if member.name == "append" => {
                let Some(at) = name_of(base).and_then(|n| self.position(&n)) else {
                    return Ok(());
                };
                let [k, v] = args.as_slice() else {
                    return Ok(());
                };
                let (name, written, _) = &self.names[at];
                if *written {
                    return Err(unsupported(format!(
                        "KvCache `{name}` is appended twice in the `repeat` body; each step adds one token, so declare one KvCache per layer"
                    )));
                }
                let table = literal(ExprKind::Name(table_name(name)), span);
                let args = vec![
                    without_keep(k),
                    without_keep(v),
                    table,
                    index("seq"),
                    index("write_pos"),
                    heads,
                    page,
                ];
                self.names[at].1 = true;
                ("paged_kv_write", args)
            }
            ExprKind::Name(op) if op == "attend" => {
                let [q, cache, scale] = args.as_slice() else {
                    return Ok(());
                };
                let Some(at) = name_of(cache).and_then(|n| self.position(&n)) else {
                    return Ok(());
                };
                let (name, written, _) = &self.names[at];
                if !*written {
                    return Err(unsupported(format!(
                        "`attend(..., {name}, ...)` stands before `{name}.append(...)`: append the K and V of the current token first, then attend"
                    )));
                }
                let table = literal(ExprKind::Name(table_name(name)), span);
                let args = vec![
                    q.clone(),
                    table,
                    index("seq"),
                    index("ctx_len"),
                    scale.clone(),
                    heads.clone(),
                    heads,
                    page,
                ];
                ("paged_attention", args)
            }
            _ => return Ok(()),
        };
        expr.kind = ExprKind::Call {
            callee: Box::new(literal(ExprKind::Name(op.to_string()), span)),
            args,
        };
        Ok(())
    }

    fn position(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|(n, ..)| n == name)
    }

    /// Câu là `<cache>.append(...)` của một cache ở đây.
    pub(crate) fn is_append(&self, stmt: &Stmt) -> bool {
        let Stmt::Expr(expr) = stmt else { return false };
        let ExprKind::Call { callee, .. } = &expr.kind else {
            return false;
        };
        matches!(&callee.kind, ExprKind::Member { base, member }
            if member.name == "append"
                && matches!(&base.kind, ExprKind::Name(n) if self.position(n).is_some()))
    }

    /// Cache khai mà thân không ghi: vòng sẽ không bao giờ có gì để đọc.
    pub(crate) fn check_written(&self) -> Result<(), DriverFailure> {
        match self.names.iter().find(|(_, written, _)| !written) {
            Some((name, _, span)) => Err(unsupported(format!(
                "KvCache `{name}` is never written; add `{name}.append(keep k, keep v)` to the `repeat` body or remove the declaration"
            ))
            .at(*span)),
            None => Ok(()),
        }
    }

    /// Đưa các tensor nội bộ của cache vào bảng tensor đã khai báo.
    pub(crate) fn declare(&self, declared: &mut HashMap<String, DeclaredTensor>) {
        let Some(cfg) = self.cfg else { return };
        let mut index = |name: String, cols: u64| {
            let tensor = DeclaredTensor {
                rows: 1,
                cols,
                dtype: DType::I32,
                ndim: 2,
            };
            declared.insert(name, tensor);
        };
        for (name, ..) in &self.names {
            index(table_name(name), u64::from(pages_of(&cfg)));
        }
        for part in ["seq", "write_pos", "ctx_len"] {
            index(internal(&self.seq, part), 1);
        }
    }

    /// Gắn tên cache vào các lời gọi `paged_*` của thân và đổi shape của chúng về
    /// (heads, head_dim); trả phần vòng decode cần, `None` khi không có cache.
    pub(crate) fn finish(&self, body: &mut [LoweredCall]) -> Option<DecodeCache> {
        let cfg = self.cfg?;
        let mut attends = false;
        for call in body {
            attends |= matches!(call, LoweredCall::PagedAttn { .. });
            let (LoweredCall::PagedAttn {
                block_table,
                rows,
                cols,
                cache,
                ..
            }
            | LoweredCall::PagedKvWrite {
                block_table,
                rows,
                cols,
                cache,
                ..
            }) = call
            else {
                continue;
            };
            let owner = self
                .names
                .iter()
                .find(|(name, ..)| table_name(name) == *block_table);
            *cache = owner.map(|(name, ..)| name.clone());
            (*rows, *cols) = (u64::from(cfg.heads), u64::from(cfg.head_dim));
        }
        Some(DecodeCache {
            seq: self.seq.clone(),
            cfg,
            tables: self
                .names
                .iter()
                .map(|(name, ..)| table_name(name))
                .collect(),
            seq_index: internal(&self.seq, "seq"),
            write_pos: internal(&self.seq, "write_pos"),
            ctx_len: attends.then(|| internal(&self.seq, "ctx_len")),
        })
    }
}

/// Số trang một cache cần: M của bảng trang.
fn pages_of(cfg: &KvCacheCfg) -> u32 {
    cfg.max_tokens.div_ceil(page_tokens())
}

fn literal(kind: ExprKind, span: Span) -> Expr {
    Expr { kind, span }
}

/// Giá trị bên trong `keep`: op ghi chép K, V vào pool nên không giữ gì thêm.
fn without_keep(expr: &Expr) -> Expr {
    match &expr.kind {
        ExprKind::Keep(inner) => without_keep(inner),
        _ => expr.clone(),
    }
}

/// Cache của vòng decode sau khi hạ.
#[derive(Debug, Clone)]
pub(crate) struct DecodeCache {
    /// Tên `sequence`, cho dòng báo cáo.
    pub(crate) seq: String,
    cfg: KvCacheCfg,
    /// Bảng trang của từng cache, theo thứ tự khai.
    tables: Vec<String>,
    seq_index: String,
    write_pos: String,
    /// `None` khi thân không có `attend` nào: tensor đó không có chỗ trong arena.
    ctx_len: Option<String>,
}

impl DecodeCache {
    /// Tên mọi tensor nội bộ mà vòng ghi trước mỗi bước.
    pub(crate) fn slots(&self) -> impl Iterator<Item = &str> {
        self.tables.iter().map(String::as_str).chain(self.indices())
    }

    /// Các chỉ số có một phần tử mỗi token đưa vào thân.
    pub(crate) fn indices(&self) -> impl Iterator<Item = &str> {
        [&self.seq_index, &self.write_pos]
            .into_iter()
            .chain(&self.ctx_len)
            .map(String::as_str)
    }

    /// Pool giữ đúng một sequence, đủ trang cho `max_tokens` token.
    pub(crate) fn pool_config(&self) -> PagedConfig {
        let pages = pages_of(&self.cfg);
        PagedConfig {
            pages,
            max_sequences: 1,
            max_pages_per_seq: pages,
            ..driver_paged_config()
        }
    }

    /// Giữ chỗ cho prompt và mọi token sinh ra được đưa lại vào thân.
    pub(crate) fn admit(
        &self,
        pool: &mut PagedPool,
        prompt: usize,
        count: u64,
    ) -> Result<SeqHandle, DriverFailure> {
        // Cả hai không quá `max_tokens` (`Caches::check_capacity`).
        let cut = |n: u64| u32::try_from(n).unwrap_or(u32::MAX);
        pool.admit(cut(prompt as u64), cut(count.saturating_sub(1)))
            .map_err(paged_failure)
    }

    /// Dòng báo cáo: số token của prompt và số token cache đang giữ lúc vòng dừng.
    pub(crate) fn report_line(&self, prompt: usize, held: u32) -> String {
        format!(
            "{}: prompt {prompt} tokens, cache {held}/{} tokens\n",
            self.seq, self.cfg.max_tokens
        )
    }
}

/// Phía ghi của cache trong vòng decode: mỗi token lấy một slot của pool rồi ghi
/// vị trí, độ dài ngữ cảnh và mục bảng trang vào arena step.
pub(crate) struct CacheFeed<'p> {
    pool: &'p mut PagedPool,
    handle: SeqHandle,
    /// M: số mục mỗi bảng, cũng là khoảng cách trang giữa hai cache liền nhau.
    pages: u32,
    page_tokens: u32,
    /// Offset trong arena của từng bảng và ba chỉ số.
    tables: Vec<usize>,
    seq_index: usize,
    write_pos: usize,
    ctx_len: Option<usize>,
    block: Option<BlockCells>,
    /// Số token đã có slot.
    held: usize,
}

/// Ba chỉ số của bản khối (`prefill.rs`), mỗi cái `rows` phần tử.
struct BlockCells {
    rows: usize,
    seq_index: usize,
    write_pos: usize,
    ctx_len: Option<usize>,
}

impl<'p> CacheFeed<'p> {
    /// `slot(tên, số byte)` trả offset đã kiểm nằm trong arena của một tensor đúng
    /// cỡ đó.
    pub(crate) fn new(
        cache: &DecodeCache,
        block: Option<&PromptBlock>,
        (pool, handle): (&'p mut PagedPool, SeqHandle),
        slot: impl Fn(&str, usize) -> Result<usize, DriverFailure>,
    ) -> Result<Self, DriverFailure> {
        let pages = pages_of(&cache.cfg);
        let table_bytes = pages as usize * 4;
        let block = block.map(|block| {
            let rows = block.rows;
            let cell = |name: &str| slot(&block_name(name), rows * 4);
            Ok(BlockCells {
                rows,
                seq_index: cell(&cache.seq_index)?,
                write_pos: cell(&cache.write_pos)?,
                ctx_len: cache
                    .ctx_len
                    .as_deref()
                    .filter(|name| block.inputs.contains(*name))
                    .map(cell)
                    .transpose()?,
            })
        });
        Ok(CacheFeed {
            pool,
            handle,
            pages,
            page_tokens: page_tokens(),
            tables: cache
                .tables
                .iter()
                .map(|name| slot(name, table_bytes))
                .collect::<Result<_, _>>()?,
            seq_index: slot(&cache.seq_index, 4)?,
            write_pos: slot(&cache.write_pos, 4)?,
            ctx_len: cache
                .ctx_len
                .as_deref()
                .map(|name| slot(name, 4))
                .transpose()?,
            block: block.transpose()?,
            held: 0,
        })
    }

    /// Các khoảng (offset, số byte) mà feed ghi.
    pub(crate) fn ranges(&self) -> impl Iterator<Item = (usize, usize)> {
        let table_bytes = self.pages as usize * 4;
        let one = [self.seq_index, self.write_pos].into_iter();
        let block = self.block.iter().flat_map(|b| {
            let cells = [b.seq_index, b.write_pos].into_iter().chain(b.ctx_len);
            cells.map(|at| (at, b.rows * 4))
        });
        self.tables
            .iter()
            .map(move |&at| (at, table_bytes))
            .chain(one.chain(self.ctx_len).map(|at| (at, 4)))
            .chain(block)
    }

    /// Đặt mọi mục bảng trang thành chưa gán và chỉ số sequence, một lần trước
    /// token đầu.
    ///
    /// # Safety
    /// `base` trỏ arena step mà `slot` của [`CacheFeed::new`] đã kiểm offset trên
    /// đó; không op nào chạy đồng thời.
    pub(crate) unsafe fn reset(&self, base: *mut u8) {
        // SAFETY: mọi offset cùng cỡ của nó nằm trong arena (điều kiện của hàm).
        unsafe {
            for &table in &self.tables {
                for entry in 0..self.pages as usize {
                    put(base, table + entry * 4, -1);
                }
            }
            put(base, self.seq_index, to_i32(self.handle.slot()));
            if let Some(block) = &self.block {
                for row in 0..block.rows {
                    put(base, block.seq_index + row * 4, to_i32(self.handle.slot()));
                }
            }
        }
    }

    /// Lấy slot của token kế tiếp và ghi trang mới vào mọi bảng; trả vị trí của nó.
    ///
    /// # Safety
    /// Như [`CacheFeed::reset`].
    unsafe fn take_slot(&mut self, base: *mut u8) -> Result<u32, DriverFailure> {
        let slot = self.pool.grow(self.handle).map_err(paged_failure)?;
        self.held += 1;
        if slot.offset == 0 {
            let entry = (slot.position / self.page_tokens) as usize * 4;
            let mut page = slot.page.0;
            for &table in &self.tables {
                // SAFETY: như `reset`; `position / page_tokens < M` vì pool chỉ cấp
                // trong cận đã giữ chỗ.
                unsafe { put(base, table + entry, to_i32(page)) };
                page = page.saturating_add(self.pages);
            }
        }
        Ok(slot.position)
    }

    /// Nhận chỗ cho các token của một khối bắt đầu ở vị trí `at`; token đã có chỗ
    /// giữ nguyên chỗ đó. Chỉ gọi khi `new` nhận `block`.
    ///
    /// # Safety
    /// Như [`CacheFeed::reset`].
    pub(crate) unsafe fn advance_block(
        &mut self,
        base: *mut u8,
        at: usize,
    ) -> Result<(), DriverFailure> {
        let rows = self.block.as_ref().map_or(0, |b| b.rows);
        while self.held < at + rows {
            // SAFETY: điều kiện của hàm.
            unsafe { self.take_slot(base)? };
        }
        let Some(block) = &self.block else {
            return Ok(());
        };
        for row in 0..rows {
            let position = to_i32(u32::try_from(at + row).unwrap_or(u32::MAX));
            // SAFETY: như `reset`; mỗi ô khối có `rows` phần tử.
            unsafe {
                put(base, block.write_pos + row * 4, position);
                if let Some(ctx_len) = block.ctx_len {
                    put(base, ctx_len + row * 4, position.saturating_add(1));
                }
            }
        }
        Ok(())
    }

    /// Nhận chỗ cho token kế tiếp; phải gọi đúng một lần trước mỗi bước đưa một
    /// token mới vào thân.
    ///
    /// # Safety
    /// Như [`CacheFeed::reset`].
    pub(crate) unsafe fn advance(&mut self, base: *mut u8) -> Result<(), DriverFailure> {
        // SAFETY: điều kiện của hàm.
        unsafe {
            let position = self.take_slot(base)?;
            put(base, self.write_pos, to_i32(position));
            if let Some(ctx_len) = self.ctx_len {
                put(base, ctx_len, to_i32(position + 1));
            }
        }
        Ok(())
    }
}

fn to_i32(v: u32) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}

/// # Safety
/// `base + at` trỏ 4 byte ghi được.
unsafe fn put(base: *mut u8, at: usize, value: i32) {
    // SAFETY: điều kiện của hàm.
    unsafe { std::ptr::write_unaligned(base.add(at).cast::<i32>(), value) };
}

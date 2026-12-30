//! Pool trang của vùng paged (KV-cache).
//!
//! Thao tác: admit, grow, release; một trang không bao giờ cấp cho hai sequence
//! (`block_table` là i32, -1 là sentinel). Pool chỉ quản lý chỉ số trang. Byte của trang (memfd,
//! `debug_poison`) thuộc pool memfd của backend, không ở đây.
//!
//! Mã lỗi (kiểu `Copy`, không cấp phát; ánh xạ duy nhất ở [`PagedError::code`]):
//! - R-0122: admit khi hết slot request. Kiểm đầu tiên.
//! - R-0120: admit không giữ chỗ được trang. `reserve_max`: promised_total + need > P.
//!   `on_demand`: free < ceil(prompt / page_tokens). need > M cũng là R-0120.
//! - R-0121: grow khi hết trang trống (`on_demand`). Pool không nhiễm; bên gọi vẫn phải release.
//! - X-0240: lỗi kế toán trang: release hai lần, handle cũ hoặc của pool khác, tag không khớp, vi
//!   phạm bất biến đếm trang, cấu hình sai. Bảng trang hoặc kế toán trang sai.
//! - R-0110: ngân sách metadata của pool không đủ; kiểm trước cấp phát ở
//!   [`PagedPool::new_with_budget`], trả [`PagedError::BudgetShort`].
//! - R-0111: không cấp được metadata của pool lúc bắt đầu session.
//!
//! Bảo đảm:
//! - Chỉ [`PagedPool::new_with_budget`] cấp phát (một lần mỗi mảng, `try_reserve_exact`). admit, grow O(1);
//!   release O(số trang của sequence); [`PagedPool::audit`] O(P + B·M).
//! - Kiểm mọi điều kiện rồi mới ghi: admit, grow, release thành công trọn vẹn hoặc không đổi trạng
//!   thái. Ngoại lệ: lỗi X-0240 bật cờ nhiễm; chỉ nhánh không đạt được khi mã đúng mới có thể đã
//!   ghi một phần, và khi đó pool đã nhiễm.
//! - Không panic: không chỉ số `[]`, số học checked, không `unwrap`. Không `unsafe`.
//! - Sau mỗi thao tác ghi thành công: kiểm bất biến đếm trang bằng bộ đếm (free + assigned = P, promised ≤ P).
//!
//! Phân tích hỏng (hỏng; phòng; khi không phục hồi được; chi phí; test):
//! - Một trang thuộc hai sequence (chồng byte): grow chỉ lấy trang có tag none; release kiểm
//!   tag = chủ và đánh dấu tạm `TAG_RELEASING` để bắt trang lặp trong cùng bảng; handle mang id
//!   pool và generation nên release hai lần, handle cũ sau khi slot đã cấp lại, handle của pool khác
//!   bị chặn trước khi chạm trang nào. X-0240, pool nhiễm. O(1) mỗi trang. Test: release hai lần;
//!   handle cũ sau admit lại; handle của pool khác; trang của request mới không đổi.
//! - Ghi tràn bảng trang: chỉ số trong bảng = len / page_tokens < need ≤ M, vì grow kiểm len < bound
//!   trước khi ghi; mọi truy cập qua `get`/`get_mut`. X-0240. Test: grow đủ bound lần rồi thêm một.
//! - Tràn số: token tính bằng u64; cấu hình ép P, B ≤ i32::MAX và M·page_tokens ≤ 2^31 (tok_pos,
//!   block_table của C ABI là i32); bộ đếm checked; generation u64 cạn thì slot nghỉ hẳn, không
//!   quấn vòng. Test: cấu hình biên.
//! - Đổi một phần rồi mới lỗi: release hai pha (kiểm và đánh dấu, rồi ghi), hoàn tác dấu khi lỗi.
//! - Suy giảm âm thầm: không có số thực; R-0120, R-0121, R-0122 không đổi trạng thái pool.
//! - Không phục hồi: X-0240 làm pool nhiễm; mọi thao tác ghi sau đó trả X-0240 (`Poisoned`), nên
//!   không trang nào được cấp từ pool không còn tin được. Runtime dừng session và dump bằng
//!   [`PagedPool::tags`], [`PagedPool::free_list`], [`PagedPool::block_table`].
//! - Chi phí metadata: 4·P (free) + 4·P (tag) + 4·B·M (bảng trang) + 4·B (slot trống) + B × size_of::<Slot>() (slot).
//!   Công thức này là [`PagedPool::metadata_bytes`], dùng để kiểm ngân sách trước cấp phát.

use core::fmt;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::diag::{Code, Prefix};
use crate::types::PageId;

// Test nội bộ tiêm lỗi trạng thái: mỗi biến thể `Fault` một ca, ghi thẳng trường
// private của `PagedPool` rồi gọi API công khai. File phải có
// mặt trước khi chạy `cargo test`.
#[cfg(test)]
#[path = "paged_fault_tests.rs"]
mod fault_tests;

// Mọi chuyển giữa u32, usize, u64 trong file này không mất bit.
const _: () = assert!(usize::BITS >= 32 && usize::BITS <= 64);

/// Tag của trang không thuộc sequence nào (`none`).
pub const TAG_NONE: u32 = u32::MAX;
/// Tag tạm trong pha 1 của release; không còn sau khi release trả về.
const TAG_RELEASING: u32 = u32::MAX - 1;
/// Tag tạm trong audit; không còn sau khi audit trả về.
const TAG_AUDIT_FREE: u32 = u32::MAX - 2;
const TAG_AUDIT_OWNED: u32 = u32::MAX - 3;

/// Sentinel của mục bảng trang chưa gán trang.
pub const PAGE_UNASSIGNED: i32 = -1;

/// Cận của C ABI: chỉ số trang, chỉ số sequence (`tok_seq`) là i32 không âm.
pub const ABI_INDEX_MAX: u32 = i32::MAX as u32;
/// Cận của M × page_tokens: vị trí lớn nhất M·T − 1 phải vừa `tok_pos` (i32).
pub const MAX_SEQ_TOKENS: u64 = 1 << 31;

/// Nguồn id pool; id 0 không dùng. Cạn thì `new_with_budget` trả X-0240, không quấn vòng.
static NEXT_POOL_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn ix(x: u32) -> usize {
    x as usize
}

/// Ghi `v[i] = val` nếu `i` hợp lệ; trả `false` nếu ngoài mảng (không ghi gì).
#[inline]
fn put<T: Copy>(v: &mut [T], i: usize, val: T) -> bool {
    match v.get_mut(i) {
        Some(r) => {
            *r = val;
            true
        }
        None => false,
    }
}

/// ceil(x / d); `None` khi d = 0. Không tràn: x % d ≠ 0 kéo theo d ≥ 2 nên q + 1 ≤ x.
#[inline]
fn div_ceil_u64(x: u64, d: u64) -> Option<u64> {
    let q = x.checked_div(d)?;
    let r = x.checked_rem(d)?;
    if r == 0 { Some(q) } else { q.checked_add(1) }
}

/// Chính sách nhận request. Mặc định của mll là `ReserveMax` (M-4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Admission {
    ReserveMax,
    OnDemand,
}

/// Cấu hình pool. Mọi trường bắt buộc, không có mặc định ở đây.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PagedConfig {
    /// P: tổng số trang, 1..=i32::MAX.
    pub pages: u32,
    /// T: số token mỗi trang, ≥ 1.
    pub page_tokens: u32,
    /// B: số slot request (`max_sequences`), 1..=i32::MAX; là số hàng của `block_table`.
    pub max_sequences: u32,
    /// M: số trang tối đa mỗi sequence, ≥ 1; là số cột của `block_table`. M·T ≤ 2^31.
    pub max_pages_per_seq: u32,
    pub admission: Admission,
}

/// Trường cấu hình không hợp lệ.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ConfigField {
    /// P = 0 hoặc P > i32::MAX.
    Pages,
    /// T = 0.
    PageTokens,
    /// B = 0 hoặc B > i32::MAX.
    MaxSequences,
    /// M = 0.
    MaxPagesPerSeq,
    /// M·T > 2^31.
    SeqTokens,
    /// B·M tràn usize.
    TableLen,
}

/// Mảng metadata không cấp được (R-0111).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MetaArray {
    FreeList,
    Tags,
    PageTables,
    Slots,
    SlotFreeList,
}

/// Lỗi kế toán trang (X-0240). Gặp trên pool đang chạy thì pool nhiễm.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Fault {
    /// Cấu hình sai; pool không được tạo.
    InvalidConfig(ConfigField),
    /// Đã cấp hết id pool.
    PoolIdExhausted,
    /// Pool đã nhiễm từ một lỗi X-0240 trước; nguyên nhân ở [`PagedPool::poison_cause`].
    Poisoned,
    /// Handle của pool khác.
    ForeignHandle { pool: u64 },
    /// Handle của slot đã trả (release hai lần) hoặc đã cấp cho request khác.
    StaleHandle { slot: u32, generation: u64 },
    /// grow ở vị trí ≥ prompt + cap(output) của sequence.
    BeyondBound { slot: u32, len: u32, bound: u32 },
    /// `reserve_max`: sequence sẽ giữ quá số trang đã hứa.
    BeyondPromise {
        slot: u32,
        pages: u32,
        promised: u32,
    },
    /// `reserve_max`: hết trang trống dù promised bảo đảm còn.
    ReserveExhausted { slot: u32 },
    /// Trang trong free list mang tag khác none.
    TagNotNone { page: u32, tag: u32 },
    /// Trang trong bảng của slot `expected` mang tag `found`.
    TagMismatch {
        page: u32,
        expected: u32,
        found: u32,
    },
    /// Một trang xuất hiện hai lần trong free list hoặc trong các bảng trang.
    DuplicatePage { page: u32 },
    /// Mục bảng trang thứ `at` âm, ≥ P, hoặc khác sentinel ở chỗ phải là sentinel.
    BadEntry { slot: u32, at: u32, entry: i32 },
    /// Free list chứa chỉ số trang ≥ P ở vị trí `at`.
    BadFreeEntry { at: u32, page: u32 },
    /// Trang không ở free list, không ở bảng nào, hoặc tag trỏ slot không giữ nó.
    LeakedPage { page: u32, tag: u32 },
    /// Trạng thái slot mâu thuẫn (len, bound, pages, promised, cờ).
    SlotState { slot: u32 },
    /// Danh sách slot trống sai ở vị trí `at` (ngoài khoảng, lặp, trỏ slot đang chạy hay đã nghỉ).
    SlotFreeList { at: u32 },
    /// Vi phạm: free + assigned ≠ P, hoặc tổng trang của các slot ≠ assigned.
    CounterMismatch {
        free: u32,
        assigned: u32,
        total: u32,
    },
    /// Vi phạm: promised_total > P, ≠ tổng promised của slot, hoặc ≠ 0 khi `on_demand`.
    PromisedMismatch { promised: u32, total: u32 },
    /// Bộ đếm tràn (không đạt được khi bất biến đếm trang đúng).
    CounterOverflow,
}

impl Fault {
    /// Mô tả ngắn; chi tiết số nằm ở dạng `Debug`.
    pub const fn description(&self) -> &'static str {
        match self {
            Fault::InvalidConfig(_) => "invalid paged configuration",
            Fault::PoolIdExhausted => "no pool id left",
            Fault::Poisoned => "pool poisoned by an earlier page accounting fault",
            Fault::ForeignHandle { .. } => "handle belongs to another pool",
            Fault::StaleHandle { .. } => "handle already released (release twice) or slot reused",
            Fault::BeyondBound { .. } => "grow past prompt + output bound",
            Fault::BeyondPromise { .. } => "sequence would hold more pages than promised",
            Fault::ReserveExhausted { .. } => "no free page under reserve_max",
            Fault::TagNotNone { .. } => "free page has an owner tag",
            Fault::TagMismatch { .. } => "page tag does not match its sequence",
            Fault::DuplicatePage { .. } => "page appears twice",
            Fault::BadEntry { .. } => "bad page table entry",
            Fault::BadFreeEntry { .. } => "bad free list entry",
            Fault::LeakedPage { .. } => "page is neither free nor held by its owner",
            Fault::SlotState { .. } => "inconsistent slot state",
            Fault::SlotFreeList { .. } => "bad free slot list",
            Fault::CounterMismatch { .. } => "free + assigned != total pages (I-9)",
            Fault::PromisedMismatch { .. } => "promised pages inconsistent (I-9)",
            Fault::CounterOverflow => "page counter overflow",
        }
    }
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({:?})", self.description(), self)
    }
}

/// Mã của vùng paged. Cùng khuôn với `InitCode` của backend CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PagedCode {
    R0110,
    R0111,
    R0120,
    R0121,
    R0122,
    X0240,
}

impl PagedCode {
    pub const fn prefix(self) -> Prefix {
        match self {
            PagedCode::R0110
            | PagedCode::R0111
            | PagedCode::R0120
            | PagedCode::R0121
            | PagedCode::R0122 => Prefix::R,
            PagedCode::X0240 => Prefix::X,
        }
    }

    pub const fn number(self) -> u16 {
        match self {
            PagedCode::R0110 => 110,
            PagedCode::R0111 => 111,
            PagedCode::R0120 => 120,
            PagedCode::R0121 => 121,
            PagedCode::R0122 => 122,
            PagedCode::X0240 => 240,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            PagedCode::R0110 => "R-0110",
            PagedCode::R0111 => "R-0111",
            PagedCode::R0120 => "R-0120",
            PagedCode::R0121 => "R-0121",
            PagedCode::R0122 => "R-0122",
            PagedCode::X0240 => "X-0240",
        }
    }

    /// Mã của `diag` (số luôn ≤ 9999 nên luôn `Some`).
    pub fn to_code(self) -> Option<Code> {
        Code::new(self.prefix(), self.number())
    }
}

/// Lỗi của pool. `Copy`, không cấp phát.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PagedError {
    /// R-0110: ngân sách metadata không đủ cho cấu hình pool; không cấp
    /// phát gì. Kiểm trước cấp phát ở [`PagedPool::new_with_budget`].
    BudgetShort {
        needed_bytes: u64,
        budget_bytes: u64,
    },
    /// R-0111: không cấp được một mảng metadata lúc bắt đầu session.
    MetadataAlloc { array: MetaArray, entries: u64 },
    /// R-0122: mọi slot request đang dùng.
    NoSlot { max_sequences: u32 },
    /// R-0120: need > M, bảng trang của một sequence không đủ chỗ.
    ExceedsTable {
        prompt_tokens: u32,
        output_cap: u32,
        need: u64,
        max_pages: u32,
    },
    /// R-0120, `reserve_max`: promised_total + need > P.
    ReserveShort {
        prompt_tokens: u32,
        output_cap: u32,
        need: u32,
        unreserved: u32,
        total: u32,
    },
    /// R-0120, `on_demand`: free < ceil(prompt / page_tokens).
    PromptShort {
        prompt_tokens: u32,
        prompt_pages: u64,
        free: u32,
        total: u32,
    },
    /// R-0121, `on_demand`: không còn trang trống cho sequence đang chạy.
    GrowShort {
        slot: u32,
        position: u32,
        pages: u32,
        total: u32,
    },
    /// X-0240: bảng trang hoặc kế toán trang sai.
    Fault(Fault),
}

impl PagedError {
    /// Ánh xạ duy nhất từ lỗi sang mã. Mọi `Fault` là X-0240.
    pub const fn code(&self) -> PagedCode {
        match self {
            PagedError::BudgetShort { .. } => PagedCode::R0110,
            PagedError::MetadataAlloc { .. } => PagedCode::R0111,
            PagedError::NoSlot { .. } => PagedCode::R0122,
            PagedError::ExceedsTable { .. }
            | PagedError::ReserveShort { .. }
            | PagedError::PromptShort { .. } => PagedCode::R0120,
            PagedError::GrowShort { .. } => PagedCode::R0121,
            PagedError::Fault(_) => PagedCode::X0240,
        }
    }

    /// Tiêu đề cho khối chẩn đoán; bên gọi dựng `Diagnostic` kèm ngữ cảnh (infer, request).
    pub const fn headline(&self) -> &'static str {
        match self.code() {
            PagedCode::R0110 => "paged pool metadata exceeds its declared budget",
            PagedCode::R0111 => "cannot reserve memory for the paged pool at session start",
            PagedCode::R0120 => "paged region cannot reserve pages for a new sequence",
            PagedCode::R0121 => "paged region has no free page for a running sequence",
            PagedCode::R0122 => "no free request slot in the paged region",
            PagedCode::X0240 => "page accounting fault in the paged pool",
        }
    }

    pub const fn fault(&self) -> Option<Fault> {
        match self {
            PagedError::Fault(f) => Some(*f),
            _ => None,
        }
    }
}

impl fmt::Display for PagedError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}: ", self.code().as_str(), self.headline())?;
        match *self {
            PagedError::BudgetShort {
                needed_bytes,
                budget_bytes,
            } => {
                write!(
                    f,
                    "metadata needs {needed_bytes} bytes, budget is {budget_bytes} bytes"
                )
            }
            PagedError::MetadataAlloc { array, entries } => {
                write!(f, "cannot allocate {entries} entries for {array:?}")
            }
            PagedError::NoSlot { max_sequences } => {
                write!(f, "all {max_sequences} request slots are in use")
            }
            PagedError::ExceedsTable {
                prompt_tokens,
                output_cap,
                need,
                max_pages,
            } => {
                write!(
                    f,
                    "needs {need} pages for prompt {prompt_tokens} + output bound "
                )?;
                write!(
                    f,
                    "{output_cap} tokens, a sequence holds at most {max_pages} pages"
                )
            }
            PagedError::ReserveShort {
                prompt_tokens,
                output_cap,
                need,
                unreserved,
                total,
            } => {
                write!(
                    f,
                    "needs {need} pages for prompt {prompt_tokens} + output bound "
                )?;
                write!(
                    f,
                    "{output_cap} tokens, {unreserved} of {total} pages are unreserved"
                )
            }
            PagedError::PromptShort {
                prompt_tokens,
                prompt_pages,
                free,
                total,
            } => {
                write!(
                    f,
                    "needs {prompt_pages} free pages for prompt {prompt_tokens} tokens, "
                )?;
                write!(f, "{free} of {total} pages are free")
            }
            PagedError::GrowShort {
                slot,
                position,
                pages,
                total,
            } => {
                write!(
                    f,
                    "sequence in slot {slot} needs a page for position {position}, "
                )?;
                write!(f, "holds {pages} pages, 0 of {total} pages are free")
            }
            PagedError::Fault(fault) => write!(f, "{fault}"),
        }
    }
}

impl std::error::Error for PagedError {}

/// Handle của một sequence đã nhận. `Copy` để runtime giữ trong bảng request; dùng sai (release
/// hai lần, sau khi slot cấp lại, trên pool khác) bị chặn bằng id pool và generation (X-0240).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SeqHandle {
    pool: u64,
    slot: u32,
    generation: u64,
}

impl SeqHandle {
    /// Chỉ số hàng trong `block_table`, cũng là giá trị `tok_seq` cho kernel.
    pub fn slot(self) -> u32 {
        self.slot
    }

    pub fn generation(self) -> u64 {
        self.generation
    }
}

/// Chỗ ghi K, V do grow trả về.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct KvSlot {
    /// Trang vật lý.
    pub page: PageId,
    /// Slot trong trang: position mod page_tokens.
    pub offset: u32,
    /// Vị trí token (len trước khi tăng), < 2^31 nên vừa `tok_pos`.
    pub position: u32,
}

/// Trạng thái một slot request. `mark` chỉ dùng trong audit, luôn `false` ngoài audit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Slot {
    active: bool,
    retired: bool,
    mark: bool,
    generation: u64,
    len: u32,
    bound: u32,
    pages: u32,
    promised: u32,
}

const SLOT_EMPTY: Slot = Slot {
    active: false,
    retired: false,
    mark: false,
    generation: 0,
    len: 0,
    bound: 0,
    pages: 0,
    promised: 0,
};

impl Slot {
    /// Không chạy và không giữ gì (không xét `retired`, `generation`).
    fn is_clear(&self) -> bool {
        !self.active
            && !self.mark
            && self.len == 0
            && self.bound == 0
            && self.pages == 0
            && self.promised == 0
    }
}

/// Pool trang. Không `Clone`: bản sao sẽ trùng id pool và nhận handle của nhau.
#[derive(Debug)]
pub struct PagedPool {
    id: u64,
    cfg: PagedConfig,
    /// Ngăn xếp trang trống `free[..free_top]`; độ dài cố định P.
    free: Vec<u32>,
    free_top: u32,
    /// tag(p): slot giữ trang p, hoặc `TAG_NONE`; độ dài P.
    tag: Vec<u32>,
    /// `block_table` [B, M] theo hàng; mục chưa gán là `PAGE_UNASSIGNED`.
    tables: Vec<i32>,
    slots: Vec<Slot>,
    /// Ngăn xếp slot trống `slot_free[..slot_free_top]`; độ dài B.
    slot_free: Vec<u32>,
    slot_free_top: u32,
    active: u32,
    assigned_total: u32,
    promised_total: u32,
    /// Lỗi X-0240 đầu tiên; `Some` thì pool nhiễm.
    poison: Option<Fault>,
}

fn validate_config(cfg: &PagedConfig) -> Result<usize, Fault> {
    if cfg.pages == 0 || cfg.pages > ABI_INDEX_MAX {
        return Err(Fault::InvalidConfig(ConfigField::Pages));
    }
    if cfg.page_tokens == 0 {
        return Err(Fault::InvalidConfig(ConfigField::PageTokens));
    }
    if cfg.max_sequences == 0 || cfg.max_sequences > ABI_INDEX_MAX {
        return Err(Fault::InvalidConfig(ConfigField::MaxSequences));
    }
    if cfg.max_pages_per_seq == 0 {
        return Err(Fault::InvalidConfig(ConfigField::MaxPagesPerSeq));
    }
    let m = u64::from(cfg.max_pages_per_seq);
    match m.checked_mul(u64::from(cfg.page_tokens)) {
        Some(seq_tokens) if seq_tokens <= MAX_SEQ_TOKENS => {}
        _ => return Err(Fault::InvalidConfig(ConfigField::SeqTokens)),
    }
    match ix(cfg.max_sequences).checked_mul(ix(cfg.max_pages_per_seq)) {
        Some(len) => Ok(len),
        None => Err(Fault::InvalidConfig(ConfigField::TableLen)),
    }
}

/// Giữ đúng `n` phần tử; thiếu bộ nhớ thì R-0111 thay vì abort.
fn reserve<T>(n: usize, array: MetaArray) -> Result<Vec<T>, PagedError> {
    let mut v = Vec::new();
    match v.try_reserve_exact(n) {
        Ok(()) => Ok(v),
        Err(_) => Err(PagedError::MetadataAlloc {
            array,
            entries: n as u64,
        }),
    }
}

fn next_pool_id() -> Result<u64, Fault> {
    next_id_from(&NEXT_POOL_ID)
}

/// Lấy id kế tiếp từ `counter` rồi tăng nó một, bằng vòng CAS (thay `fetch_update` deprecated,
/// cùng ngữ nghĩa). Trả giá trị trước khi tăng; giá trị đó cộng 1 tràn u64 thì
/// `PoolIdExhausted` và `counter` không đổi, không quấn vòng về 0. Relaxed đủ: chỉ cần mỗi id được
/// trả đúng một lần, không đồng bộ dữ liệu nào khác qua bộ đếm. Tách khỏi `NEXT_POOL_ID` để test
/// trên bộ đếm cục bộ mà không làm cạn id của các test chạy song song.
fn next_id_from(counter: &AtomicU64) -> Result<u64, Fault> {
    let mut cur = counter.load(Ordering::Relaxed);
    loop {
        let Some(next) = cur.checked_add(1) else {
            return Err(Fault::PoolIdExhausted);
        };
        match counter.compare_exchange_weak(cur, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(id) => return Ok(id),
            Err(actual) => cur = actual,
        }
    }
}

impl PagedPool {
    /// Số byte metadata một pool có cấu hình `cfg` sẽ cấp phát lúc tạo:
    /// 4·P (free) + 4·P (tag) + 4·B·M (bảng trang) + 4·B (slot trống) +
    /// cỡ một `Slot` cho mỗi slot. Cộng bằng u128 rồi kẹp ở `u64::MAX` để
    /// không tràn trên cấu hình biên.
    pub fn metadata_bytes(cfg: &PagedConfig) -> u64 {
        let p = u128::from(cfg.pages);
        let b = u128::from(cfg.max_sequences);
        let m = u128::from(cfg.max_pages_per_seq);
        let total = 4 * p + 4 * p + 4 * b * m + 4 * b + (size_of::<Slot>() as u128) * b;
        u64::try_from(total.min(u128::from(u64::MAX))).unwrap_or(u64::MAX)
    }

    /// Tạo pool lúc bắt đầu session, đã kiểm ngân sách metadata trước khi
    /// cấp phát: `metadata_bytes(cfg) > budget_bytes` trả R-0110
    /// ([`PagedError::BudgetShort`]) và không cấp mảng nào. Cấu hình sai:
    /// X-0240 (`InvalidConfig`); thiếu bộ nhớ: R-0111. Đây là lần cấp phát
    /// duy nhất của pool; không còn constructor không kiểm ngân sách để
    /// caller trực tiếp bỏ qua bước tính ngân sách (trước đây chỉ CLI
    /// pre-charge qua `budget.rs`).
    pub fn new_with_budget(cfg: PagedConfig, budget_bytes: u64) -> Result<PagedPool, PagedError> {
        let table_len = validate_config(&cfg).map_err(PagedError::Fault)?;
        let needed_bytes = Self::metadata_bytes(&cfg);
        if needed_bytes > budget_bytes {
            return Err(PagedError::BudgetShort {
                needed_bytes,
                budget_bytes,
            });
        }
        Self::from_validated(cfg, table_len)
    }

    /// Phần thân của [`PagedPool::new_with_budget`] sau khi cấu hình và ngân
    /// sách đã hợp lệ: cấp phát một lần mỗi mảng metadata.
    fn from_validated(cfg: PagedConfig, table_len: usize) -> Result<PagedPool, PagedError> {
        let (p, b) = (cfg.pages, cfg.max_sequences);
        let mut free: Vec<u32> = reserve(ix(p), MetaArray::FreeList)?;
        let mut tag: Vec<u32> = reserve(ix(p), MetaArray::Tags)?;
        let mut tables: Vec<i32> = reserve(table_len, MetaArray::PageTables)?;
        let mut slots: Vec<Slot> = reserve(ix(b), MetaArray::Slots)?;
        let mut slot_free: Vec<u32> = reserve(ix(b), MetaArray::SlotFreeList)?;
        // Dung lượng đã đủ nên extend, resize không cấp phát lại. Đỉnh ngăn xếp ở cuối mảng:
        // trang 0 và slot 0 được lấy trước.
        free.extend((0..p).rev());
        tag.resize(ix(p), TAG_NONE);
        tables.resize(table_len, PAGE_UNASSIGNED);
        slots.resize(ix(b), SLOT_EMPTY);
        slot_free.extend((0..b).rev());
        let id = next_pool_id().map_err(PagedError::Fault)?;
        Ok(PagedPool {
            id,
            cfg,
            free,
            free_top: p,
            tag,
            tables,
            slots,
            slot_free,
            slot_free_top: b,
            active: 0,
            assigned_total: 0,
            promised_total: 0,
            poison: None,
        })
    }

    /// Ghi nhận lỗi X-0240 đầu tiên (pool nhiễm) rồi trả lỗi.
    fn fail(&mut self, f: Fault) -> PagedError {
        if self.poison.is_none() {
            self.poison = Some(f);
        }
        PagedError::Fault(f)
    }

    fn ensure_live(&self) -> Result<(), PagedError> {
        match self.poison {
            None => Ok(()),
            Some(_) => Err(PagedError::Fault(Fault::Poisoned)),
        }
    }

    fn counter_mismatch(&self) -> Fault {
        Fault::CounterMismatch {
            free: self.free_top,
            assigned: self.assigned_total,
            total: self.cfg.pages,
        }
    }

    fn promised_mismatch(&self) -> Fault {
        Fault::PromisedMismatch {
            promised: self.promised_total,
            total: self.cfg.pages,
        }
    }

    /// Bất biến đếm trang bằng bộ đếm, O(1): free + assigned = P; promised ≤ P (`reserve_max`) hoặc = 0.
    fn counter_fault(&self) -> Option<Fault> {
        let total = self.cfg.pages;
        if u64::from(self.free_top) + u64::from(self.assigned_total) != u64::from(total) {
            return Some(self.counter_mismatch());
        }
        let promised_ok = match self.cfg.admission {
            Admission::ReserveMax => self.promised_total <= total,
            Admission::OnDemand => self.promised_total == 0,
        };
        if !promised_ok {
            return Some(self.promised_mismatch());
        }
        let used = u64::from(self.active) + u64::from(self.slot_free_top);
        if used > u64::from(self.cfg.max_sequences) {
            return Some(Fault::SlotFreeList {
                at: self.slot_free_top,
            });
        }
        None
    }

    /// Kiểm bất biến đếm trang (bộ đếm) sau mỗi thao tác ghi; vi phạm là X-0240.
    fn post_check(&mut self) -> Result<(), PagedError> {
        match self.counter_fault() {
            None => Ok(()),
            Some(f) => Err(self.fail(f)),
        }
    }

    /// Handle phải đúng pool, slot đang chạy, đúng generation; sai thì X-0240.
    fn resolve(&mut self, h: SeqHandle) -> Result<Slot, PagedError> {
        if h.pool != self.id {
            return Err(self.fail(Fault::ForeignHandle { pool: h.pool }));
        }
        match self.peek(h) {
            Some(st) => Ok(st),
            None => Err(self.fail(Fault::StaleHandle {
                slot: h.slot,
                generation: h.generation,
            })),
        }
    }

    /// Như `resolve` nhưng chỉ đọc và không làm nhiễm pool.
    fn peek(&self, h: SeqHandle) -> Option<Slot> {
        if h.pool != self.id {
            return None;
        }
        match self.slots.get(ix(h.slot)).copied() {
            Some(st) if st.active && st.generation == h.generation => Some(st),
            _ => None,
        }
    }

    /// Hàng `slot` của `block_table` (độ dài M).
    fn row(&self, slot: usize) -> Option<&[i32]> {
        let m = ix(self.cfg.max_pages_per_seq);
        let start = slot.checked_mul(m)?;
        let end = start.checked_add(m)?;
        self.tables.get(start..end)
    }

    /// Vị trí của mục `at` thuộc hàng `slot` trong `tables`.
    fn entry_at(&self, slot: u32, at: u32) -> Option<usize> {
        let start = ix(slot).checked_mul(ix(self.cfg.max_pages_per_seq))?;
        start.checked_add(ix(at))
    }

    fn entry(&self, slot: u32, at: u32) -> Option<i32> {
        let i = self.entry_at(slot, at)?;
        self.tables.get(i).copied()
    }

    /// admit: nhận sequence có prompt `prompt_tokens` token, sức chứa output `output_cap`
    /// token. Thứ tự kiểm: slot (R-0122), bảng trang (R-0120), trang (R-0120). Lỗi R không đổi
    /// trạng thái. `reserve_max` giữ chỗ need trang; `on_demand` chỉ kiểm trang cho prompt.
    pub fn admit(&mut self, prompt_tokens: u32, output_cap: u32) -> Result<SeqHandle, PagedError> {
        self.ensure_live()?;
        let top = self.slot_free_top;
        if top == 0 {
            let max_sequences = self.cfg.max_sequences;
            return Err(PagedError::NoSlot { max_sequences });
        }
        let t = u64::from(self.cfg.page_tokens);
        // Tổng ≤ 2^33: không tràn u64.
        let bound = u64::from(prompt_tokens) + u64::from(output_cap);
        let need = match div_ceil_u64(bound, t) {
            Some(n) => n,
            None => return Err(self.fail(Fault::InvalidConfig(ConfigField::PageTokens))),
        };
        let max_pages = self.cfg.max_pages_per_seq;
        if need > u64::from(max_pages) {
            return Err(PagedError::ExceedsTable {
                prompt_tokens,
                output_cap,
                need,
                max_pages,
            });
        }
        // need ≤ M nên bound ≤ M·T ≤ 2^31: vừa u32.
        let (need, bound) = match (u32::try_from(need), u32::try_from(bound)) {
            (Ok(n), Ok(b)) => (n, b),
            _ => return Err(self.fail(Fault::CounterOverflow)),
        };
        let promised = self.admission_pages(prompt_tokens, output_cap, need)?;
        let at = top - 1;
        let slot = match self.slot_free.get(ix(at)).copied() {
            Some(s) => s,
            None => return Err(self.fail(Fault::SlotFreeList { at })),
        };
        let st = match self.slots.get(ix(slot)).copied() {
            Some(st) if !st.retired && st.is_clear() => st,
            _ => return Err(self.fail(Fault::SlotFreeList { at })),
        };
        let (promised_total, active) = match (
            self.promised_total.checked_add(promised),
            self.active.checked_add(1),
        ) {
            (Some(p), Some(a)) => (p, a),
            _ => return Err(self.fail(Fault::CounterOverflow)),
        };
        let admitted = Slot {
            active: true,
            bound,
            promised,
            ..st
        };
        if !put(&mut self.slots, ix(slot), admitted) {
            return Err(self.fail(Fault::SlotState { slot }));
        }
        self.slot_free_top = at;
        self.promised_total = promised_total;
        self.active = active;
        self.post_check()?;
        Ok(SeqHandle {
            pool: self.id,
            slot,
            generation: st.generation,
        })
    }

    /// Kiểm trang theo admission (R-0120), không ghi gì; trả số trang hứa (0 khi `on_demand`).
    fn admission_pages(
        &mut self,
        prompt_tokens: u32,
        output_cap: u32,
        need: u32,
    ) -> Result<u32, PagedError> {
        let total = self.cfg.pages;
        match self.cfg.admission {
            Admission::ReserveMax => {
                let unreserved = match total.checked_sub(self.promised_total) {
                    Some(u) => u,
                    None => return Err(self.fail(self.promised_mismatch())),
                };
                if need > unreserved {
                    return Err(PagedError::ReserveShort {
                        prompt_tokens,
                        output_cap,
                        need,
                        unreserved,
                        total,
                    });
                }
                Ok(need)
            }
            Admission::OnDemand => {
                let t = u64::from(self.cfg.page_tokens);
                let prompt_pages = match div_ceil_u64(u64::from(prompt_tokens), t) {
                    Some(n) => n,
                    None => return Err(self.fail(Fault::InvalidConfig(ConfigField::PageTokens))),
                };
                let free = self.free_top;
                if u64::from(free) < prompt_pages {
                    return Err(PagedError::PromptShort {
                        prompt_tokens,
                        prompt_pages,
                        free,
                        total,
                    });
                }
                Ok(0)
            }
        }
    }

    /// grow: gọi trước khi ghi K, V của token ở vị trí len; trả trang và slot để ghi.
    /// Lấy trang mới khi len chia hết cho page_tokens. R-0121 (`on_demand`, hết trang) không đổi
    /// trạng thái; bên gọi release sequence như mọi lối ra khác.
    pub fn grow(&mut self, h: SeqHandle) -> Result<KvSlot, PagedError> {
        self.ensure_live()?;
        let st = self.resolve(h)?;
        let slot = h.slot;
        let len = st.len;
        if len >= st.bound {
            let bound = st.bound;
            return Err(self.fail(Fault::BeyondBound { slot, len, bound }));
        }
        let t = self.cfg.page_tokens;
        let (at, offset) = match (len.checked_div(t), len.checked_rem(t)) {
            (Some(q), Some(r)) => (q, r),
            _ => return Err(self.fail(Fault::InvalidConfig(ConfigField::PageTokens))),
        };
        let entry_at = match self.entry_at(slot, at) {
            Some(e) => e,
            None => return Err(self.fail(Fault::SlotState { slot })),
        };
        let len_after = match len.checked_add(1) {
            Some(v) => v,
            None => return Err(self.fail(Fault::CounterOverflow)),
        };
        let page = if offset == 0 {
            let page = self.check_new_page(slot, st, at, entry_at)?;
            let (pages, assigned, top, entry) = match (
                st.pages.checked_add(1),
                self.assigned_total.checked_add(1),
                self.free_top.checked_sub(1),
                i32::try_from(page),
            ) {
                (Some(a), Some(b), Some(c), Ok(d)) => (a, b, c, d),
                _ => return Err(self.fail(Fault::CounterOverflow)),
            };
            let next = Slot {
                len: len_after,
                pages,
                ..st
            };
            // Ghi: mọi chỉ số đã đọc được ở check_new_page.
            let ok = put(&mut self.tag, ix(page), slot)
                && put(&mut self.tables, entry_at, entry)
                && put(&mut self.slots, ix(slot), next);
            if !ok {
                return Err(self.fail(Fault::SlotState { slot }));
            }
            self.free_top = top;
            self.assigned_total = assigned;
            page
        } else {
            let page = self.check_current_page(slot, st, at, entry_at)?;
            let next = Slot {
                len: len_after,
                ..st
            };
            if !put(&mut self.slots, ix(slot), next) {
                return Err(self.fail(Fault::SlotState { slot }));
            }
            page
        };
        self.post_check()?;
        Ok(KvSlot {
            page: PageId(page),
            offset,
            position: len,
        })
    }

    /// Điều kiện lấy trang mới (mục `at` = pages), không ghi gì. Trả trang ở đỉnh free list.
    fn check_new_page(
        &mut self,
        slot: u32,
        st: Slot,
        at: u32,
        entry_at: usize,
    ) -> Result<u32, PagedError> {
        if at != st.pages || at >= self.cfg.max_pages_per_seq {
            return Err(self.fail(Fault::SlotState { slot }));
        }
        let reserve = self.cfg.admission == Admission::ReserveMax;
        if reserve && st.pages >= st.promised {
            let (pages, promised) = (st.pages, st.promised);
            return Err(self.fail(Fault::BeyondPromise {
                slot,
                pages,
                promised,
            }));
        }
        let top = match self.free_top.checked_sub(1) {
            Some(v) => v,
            None if reserve => return Err(self.fail(Fault::ReserveExhausted { slot })),
            None => {
                return Err(PagedError::GrowShort {
                    slot,
                    position: st.len,
                    pages: st.pages,
                    total: self.cfg.pages,
                });
            }
        };
        let page = match self.free.get(ix(top)).copied() {
            Some(p) if p < self.cfg.pages => p,
            Some(page) => return Err(self.fail(Fault::BadFreeEntry { at: top, page })),
            None => return Err(self.fail(self.counter_mismatch())),
        };
        match self.tag.get(ix(page)).copied() {
            Some(TAG_NONE) => {}
            Some(tag) => return Err(self.fail(Fault::TagNotNone { page, tag })),
            None => return Err(self.fail(Fault::BadFreeEntry { at: top, page })),
        }
        match self.tables.get(entry_at).copied() {
            Some(PAGE_UNASSIGNED) => Ok(page),
            Some(entry) => Err(self.fail(Fault::BadEntry { slot, at, entry })),
            None => Err(self.fail(Fault::SlotState { slot })),
        }
    }

    /// Điều kiện ghi tiếp vào trang hiện tại (mục `at` = pages − 1), không ghi gì.
    fn check_current_page(
        &mut self,
        slot: u32,
        st: Slot,
        at: u32,
        entry_at: usize,
    ) -> Result<u32, PagedError> {
        if at.checked_add(1) != Some(st.pages) {
            return Err(self.fail(Fault::SlotState { slot }));
        }
        let entry = match self.tables.get(entry_at).copied() {
            Some(e) => e,
            None => return Err(self.fail(Fault::SlotState { slot })),
        };
        let page = match u32::try_from(entry) {
            Ok(p) if p < self.cfg.pages => p,
            _ => return Err(self.fail(Fault::BadEntry { slot, at, entry })),
        };
        match self.tag.get(ix(page)).copied() {
            Some(found) if found == slot => Ok(page),
            Some(found) => Err(self.fail(Fault::TagMismatch {
                page,
                expected: slot,
                found,
            })),
            None => Err(self.fail(Fault::BadEntry { slot, at, entry })),
        }
    }

    /// release: trả mọi trang và slot của sequence; trả số trang đã trả. Hai pha: kiểm và
    /// đánh dấu mọi trang, rồi mới ghi; lỗi ở pha 1 thì hoàn tác dấu, pool không đổi ngoài cờ
    /// nhiễm. Release hai lần: lần thứ hai gặp handle cũ (X-0240), không trang nào bị trả lại.
    pub fn release(&mut self, h: SeqHandle) -> Result<u32, PagedError> {
        self.ensure_live()?;
        let st = self.resolve(h)?;
        let slot = h.slot;
        let n = st.pages;
        if n > self.cfg.max_pages_per_seq {
            return Err(self.fail(Fault::SlotState { slot }));
        }
        let old_top = self.free_top;
        let new_top = match old_top.checked_add(n) {
            Some(v) if v <= self.cfg.pages => v,
            _ => return Err(self.fail(self.counter_mismatch())),
        };
        let (assigned, promised_total, active) = match (
            self.assigned_total.checked_sub(n),
            self.promised_total.checked_sub(st.promised),
            self.active.checked_sub(1),
        ) {
            (Some(a), Some(p), Some(c)) => (a, p, c),
            _ => return Err(self.fail(self.counter_mismatch())),
        };
        // Slot về ngăn xếp nếu generation còn tăng được; cạn thì slot nghỉ hẳn, không quấn vòng.
        let next_generation = st.generation.checked_add(1);
        let slot_top = self.slot_free_top;
        let new_slot_top = match next_generation {
            None => slot_top,
            Some(_) => match slot_top.checked_add(1) {
                Some(v) if ix(v) <= self.slot_free.len() => v,
                _ => return Err(self.fail(Fault::SlotFreeList { at: slot_top })),
            },
        };
        // Pha 1: kiểm tag = slot cho từng trang và đánh dấu; lỗi thì hoàn tác.
        if let Err(f) = self.mark_release(slot, n) {
            return Err(self.fail(f));
        }
        // Pha 2: ghi. Mọi chỉ số đã kiểm ở pha 1 và ở trên.
        for at in 0..n {
            if !self.commit_release_one(slot, old_top, at) {
                return Err(self.fail(Fault::SlotState { slot }));
            }
        }
        let cleared = Slot {
            retired: next_generation.is_none(),
            generation: next_generation.unwrap_or(st.generation),
            ..SLOT_EMPTY
        };
        if !put(&mut self.slots, ix(slot), cleared) {
            return Err(self.fail(Fault::SlotState { slot }));
        }
        if new_slot_top != slot_top && !put(&mut self.slot_free, ix(slot_top), slot) {
            return Err(self.fail(Fault::SlotFreeList { at: slot_top }));
        }
        self.free_top = new_top;
        self.assigned_total = assigned;
        self.promised_total = promised_total;
        self.active = active;
        self.slot_free_top = new_slot_top;
        self.post_check()?;
        Ok(n)
    }

    /// Pha 1 của release: mục k < n phải là trang < P mang tag = slot; đánh dấu `TAG_RELEASING`.
    /// Trang lặp trong bảng gặp lại dấu của chính nó (`DuplicatePage`). Lỗi thì hoàn tác dấu.
    fn mark_release(&mut self, slot: u32, n: u32) -> Result<(), Fault> {
        for at in 0..n {
            if let Err(f) = self.mark_one(slot, at) {
                self.unmark(slot, at);
                return Err(f);
            }
        }
        Ok(())
    }

    fn mark_one(&mut self, slot: u32, at: u32) -> Result<(), Fault> {
        let entry = match self.entry(slot, at) {
            Some(e) => e,
            None => return Err(Fault::SlotState { slot }),
        };
        let page = match u32::try_from(entry) {
            Ok(p) if p < self.cfg.pages => p,
            _ => return Err(Fault::BadEntry { slot, at, entry }),
        };
        match self.tag.get(ix(page)).copied() {
            Some(found) if found == slot => {}
            Some(TAG_RELEASING) => return Err(Fault::DuplicatePage { page }),
            Some(found) => {
                return Err(Fault::TagMismatch {
                    page,
                    expected: slot,
                    found,
                });
            }
            None => return Err(Fault::BadEntry { slot, at, entry }),
        }
        if put(&mut self.tag, ix(page), TAG_RELEASING) {
            Ok(())
        } else {
            Err(Fault::BadEntry { slot, at, entry })
        }
    }

    /// Hoàn tác dấu của các mục 0..end (đã đánh dấu thành công ở pha 1).
    fn unmark(&mut self, slot: u32, end: u32) {
        for at in 0..end {
            let page = match self.entry(slot, at).map(u32::try_from) {
                Some(Ok(p)) => p,
                _ => continue,
            };
            if self.tag.get(ix(page)).copied() == Some(TAG_RELEASING) {
                put(&mut self.tag, ix(page), slot);
            }
        }
    }

    /// Pha 2 cho mục `at`: tag none, đẩy trang vào free list, đặt sentinel. `false` chỉ khi mã sai.
    fn commit_release_one(&mut self, slot: u32, old_top: u32, at: u32) -> bool {
        let (entry_at, free_at) = match (self.entry_at(slot, at), old_top.checked_add(at)) {
            (Some(e), Some(f)) => (e, ix(f)),
            _ => return false,
        };
        let page = match self.tables.get(entry_at).copied().map(u32::try_from) {
            Some(Ok(p)) => p,
            _ => return false,
        };
        if self.tag.get(ix(page)).copied() != Some(TAG_RELEASING) {
            return false;
        }
        put(&mut self.tag, ix(page), TAG_NONE)
            && put(&mut self.free, free_at, page)
            && put(&mut self.tables, entry_at, PAGE_UNASSIGNED)
    }

    pub fn config(&self) -> PagedConfig {
        self.cfg
    }

    /// P.
    pub fn total_pages(&self) -> u32 {
        self.cfg.pages
    }

    /// free_count.
    pub fn free_count(&self) -> u32 {
        self.free_top
    }

    pub fn assigned_total(&self) -> u32 {
        self.assigned_total
    }

    pub fn promised_total(&self) -> u32 {
        self.promised_total
    }

    /// Số sequence đang giữ slot.
    pub fn active_sequences(&self) -> u32 {
        self.active
    }

    pub fn is_poisoned(&self) -> bool {
        self.poison.is_some()
    }

    /// Lỗi X-0240 đầu tiên đã làm pool nhiễm.
    pub fn poison_cause(&self) -> Option<Fault> {
        self.poison
    }

    /// len của sequence; `None` nếu handle không còn hiệu lực. Các truy vấn `seq_*` chỉ đọc.
    pub fn seq_len(&self, h: SeqHandle) -> Option<u32> {
        self.peek(h).map(|st| st.len)
    }

    /// prompt + cap(output) của sequence.
    pub fn seq_bound(&self, h: SeqHandle) -> Option<u32> {
        self.peek(h).map(|st| st.bound)
    }

    pub fn seq_pages(&self, h: SeqHandle) -> Option<u32> {
        self.peek(h).map(|st| st.pages)
    }

    /// Trang đã hứa (`reserve_max`); 0 khi `on_demand`.
    pub fn seq_promised(&self, h: SeqHandle) -> Option<u32> {
        self.peek(h).map(|st| st.promised)
    }

    /// Hàng của sequence trong `block_table` (độ dài M; mục từ số trang trở đi là -1).
    pub fn page_table(&self, h: SeqHandle) -> Option<&[i32]> {
        self.peek(h)?;
        self.row(ix(h.slot))
    }

    /// `block_table` [B, M] theo hàng cho kernel; hàng của slot trống toàn -1.
    pub fn block_table(&self) -> &[i32] {
        &self.tables
    }

    /// tag của mọi trang (`TAG_NONE` hoặc chỉ số slot); dùng cho bản dump.
    pub fn tags(&self) -> &[u32] {
        &self.tag
    }

    /// Phần đang dùng của free list; đỉnh ở cuối.
    pub fn free_list(&self) -> &[u32] {
        self.free.get(..ix(self.free_top)).unwrap_or(&[])
    }

    /// Kiểm bất biến đếm trang đầy đủ, O(P + B·M): bộ đếm khớp tổng theo slot; mỗi trang ở đúng một chỗ (free
    /// list với tag none, hoặc đúng một mục bảng của slot đang chạy với tag = slot); phần bảng
    /// chưa gán là sentinel; danh sách slot trống không lặp. Dùng dấu tạm, khôi phục trước khi
    /// trả. Lỗi là X-0240 và làm pool nhiễm.
    pub fn audit(&mut self) -> Result<(), PagedError> {
        self.ensure_live()?;
        match self.audit_inner() {
            Ok(()) => Ok(()),
            Err(f) => Err(self.fail(f)),
        }
    }

    fn audit_inner(&mut self) -> Result<(), Fault> {
        if let Some(f) = self.counter_fault() {
            return Err(f);
        }
        self.audit_slots()?;
        self.audit_slot_free()?;
        self.audit_rows()?;
        self.audit_tag_values()?;
        let marked = self.audit_mark();
        let result = match marked {
            Ok(()) => self.audit_all_marked(),
            Err(f) => Err(f),
        };
        self.audit_restore();
        result
    }

    /// Từng slot: cờ, len ≤ bound, pages = ceil(len / T), need ≤ M, promised đúng chính sách.
    /// Tổng pages = assigned_total, tổng promised = promised_total; chạy + nghỉ + trống = B.
    fn audit_slots(&self) -> Result<(), Fault> {
        let t = u64::from(self.cfg.page_tokens);
        let m = u64::from(self.cfg.max_pages_per_seq);
        let reserve = self.cfg.admission == Admission::ReserveMax;
        let (mut pages, mut promised, mut active, mut retired) = (0u64, 0u64, 0u64, 0u64);
        for (slot, st) in (0u32..).zip(self.slots.iter()) {
            if !st.active {
                if !st.is_clear() {
                    return Err(Fault::SlotState { slot });
                }
                retired += u64::from(st.retired);
                continue;
            }
            let need = div_ceil_u64(u64::from(st.bound), t);
            let held = div_ceil_u64(u64::from(st.len), t);
            let promise_ok = if reserve {
                need == Some(u64::from(st.promised))
            } else {
                st.promised == 0
            };
            let ok = !st.retired
                && !st.mark
                && st.len <= st.bound
                && need.is_some_and(|x| x <= m)
                && held == Some(u64::from(st.pages))
                && promise_ok;
            if !ok {
                return Err(Fault::SlotState { slot });
            }
            // B ≤ 2^31, mỗi số hạng < 2^32: tổng không tràn u64.
            pages += u64::from(st.pages);
            promised += u64::from(st.promised);
            active += 1;
        }
        if pages != u64::from(self.assigned_total) {
            return Err(self.counter_mismatch());
        }
        if promised != u64::from(self.promised_total) {
            return Err(self.promised_mismatch());
        }
        let slots = active + retired + u64::from(self.slot_free_top);
        if active != u64::from(self.active) || slots != u64::from(self.cfg.max_sequences) {
            return Err(Fault::SlotFreeList {
                at: self.slot_free_top,
            });
        }
        Ok(())
    }

    /// Danh sách slot trống: mỗi mục trỏ slot không chạy, chưa nghỉ, không lặp (dấu tạm `mark`).
    fn audit_slot_free(&mut self) -> Result<(), Fault> {
        let mut result = Ok(());
        for at in 0..self.slot_free_top {
            let slot = self.slot_free.get(ix(at)).copied();
            let st = slot.and_then(|s| self.slots.get(ix(s)).copied());
            match (slot, st) {
                (Some(s), Some(st)) if !st.active && !st.retired && !st.mark => {
                    put(&mut self.slots, ix(s), Slot { mark: true, ..st });
                }
                _ => {
                    result = Err(Fault::SlotFreeList { at });
                    break;
                }
            }
        }
        for st in &mut self.slots {
            st.mark = false;
        }
        result
    }

    /// Bảng trang: mục < pages của slot đang chạy nằm trong [0, P); mọi mục khác là sentinel.
    fn audit_rows(&self) -> Result<(), Fault> {
        let total = self.cfg.pages;
        for (slot, st) in (0u32..).zip(self.slots.iter()) {
            let held = if st.active { st.pages } else { 0 };
            let row = match self.row(ix(slot)) {
                Some(r) => r,
                None => return Err(Fault::SlotState { slot }),
            };
            for (at, &entry) in (0u32..).zip(row.iter()) {
                let ok = if at < held {
                    u32::try_from(entry).is_ok_and(|p| p < total)
                } else {
                    entry == PAGE_UNASSIGNED
                };
                if !ok {
                    return Err(Fault::BadEntry { slot, at, entry });
                }
            }
        }
        Ok(())
    }

    /// Mọi tag là `TAG_NONE` hoặc chỉ số slot đang chạy; không giá trị tạm nào sót lại.
    fn audit_tag_values(&self) -> Result<(), Fault> {
        for (page, &tag) in (0u32..).zip(self.tag.iter()) {
            let ok = tag == TAG_NONE || self.slots.get(ix(tag)).is_some_and(|st| st.active);
            if !ok {
                return Err(Fault::LeakedPage { page, tag });
            }
        }
        Ok(())
    }

    /// Đánh dấu: trang trong free list (tag none thành `TAG_AUDIT_FREE`), rồi trang trong bảng của
    /// slot đang chạy (tag = slot thành `TAG_AUDIT_OWNED`). Gặp dấu sẵn có là trang lặp. Dừng ở
    /// lỗi đầu tiên; `audit_restore` gỡ dấu.
    fn audit_mark(&mut self) -> Result<(), Fault> {
        let total = self.cfg.pages;
        for at in 0..self.free_top {
            let page = match self.free.get(ix(at)).copied() {
                Some(p) if p < total => p,
                Some(page) => return Err(Fault::BadFreeEntry { at, page }),
                None => return Err(self.counter_mismatch()),
            };
            match self.tag.get(ix(page)).copied() {
                Some(TAG_NONE) => {
                    put(&mut self.tag, ix(page), TAG_AUDIT_FREE);
                }
                Some(TAG_AUDIT_FREE) => return Err(Fault::DuplicatePage { page }),
                Some(tag) => return Err(Fault::TagNotNone { page, tag }),
                None => return Err(Fault::BadFreeEntry { at, page }),
            }
        }
        for slot in 0..self.cfg.max_sequences {
            let st = match self.slots.get(ix(slot)).copied() {
                Some(st) => st,
                None => return Err(Fault::SlotState { slot }),
            };
            if st.active {
                self.audit_mark_row(slot, st.pages)?;
            }
        }
        Ok(())
    }

    fn audit_mark_row(&mut self, slot: u32, pages: u32) -> Result<(), Fault> {
        let total = self.cfg.pages;
        for at in 0..pages {
            let entry = match self.entry(slot, at) {
                Some(e) => e,
                None => return Err(Fault::SlotState { slot }),
            };
            let page = match u32::try_from(entry) {
                Ok(p) if p < total => p,
                _ => return Err(Fault::BadEntry { slot, at, entry }),
            };
            match self.tag.get(ix(page)).copied() {
                Some(found) if found == slot => {
                    put(&mut self.tag, ix(page), TAG_AUDIT_OWNED);
                }
                Some(TAG_AUDIT_FREE) => return Err(Fault::DuplicatePage { page }),
                Some(TAG_AUDIT_OWNED) => return Err(Fault::DuplicatePage { page }),
                Some(found) => {
                    return Err(Fault::TagMismatch {
                        page,
                        expected: slot,
                        found,
                    });
                }
                None => return Err(Fault::BadEntry { slot, at, entry }),
            }
        }
        Ok(())
    }

    /// Sau khi đánh dấu, mọi trang phải mang dấu; trang không dấu là trang thất lạc.
    fn audit_all_marked(&self) -> Result<(), Fault> {
        for (page, &tag) in (0u32..).zip(self.tag.iter()) {
            if tag != TAG_AUDIT_FREE && tag != TAG_AUDIT_OWNED {
                return Err(Fault::LeakedPage { page, tag });
            }
        }
        Ok(())
    }

    /// Gỡ dấu theo đúng thứ tự đánh dấu, chỉ chạm tag đang mang dấu audit. Với mỗi trang, mục đầu
    /// tiên theo thứ tự này trỏ tới nó là mục đã đánh dấu nó, nên tag gốc được trả đúng.
    fn audit_restore(&mut self) {
        for at in 0..self.free_top {
            let page = match self.free.get(ix(at)).copied() {
                Some(p) => p,
                None => break,
            };
            if self.tag.get(ix(page)).copied() == Some(TAG_AUDIT_FREE) {
                put(&mut self.tag, ix(page), TAG_NONE);
            }
        }
        for slot in 0..self.cfg.max_sequences {
            let pages = match self.slots.get(ix(slot)).copied() {
                Some(st) if st.active => st.pages,
                _ => continue,
            };
            for at in 0..pages {
                let page = match self.entry(slot, at).map(u32::try_from) {
                    Some(Ok(p)) => p,
                    _ => continue,
                };
                if self.tag.get(ix(page)).copied() == Some(TAG_AUDIT_OWNED) {
                    put(&mut self.tag, ix(page), slot);
                }
            }
        }
    }
}

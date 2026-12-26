//! Test tiêm lỗi trạng thái của `paged.rs`.
//!
//! Mỗi biến thể `Fault` một ca: ghi thẳng trường private của `PagedPool` để dựng trạng thái hỏng,
//! rồi gọi API công khai. Mỗi ca có pool kiểm:
//! - lỗi đúng `PagedError::Fault(f)`, mã X-0240;
//! - pool nhiễm, `poison_cause` là lỗi X-0240 đầu tiên;
//! - trạng thái không đổi ngoài cờ nhiễm (kiểm mọi điều kiện rồi mới ghi; release, audit hoàn tác
//!   dấu tạm);
//! - mọi thao tác ghi sau đó trả `Poisoned`, không đổi trạng thái, không đổi `poison_cause`.
//!
//! Không chạm `NEXT_POOL_ID` (bộ đếm id dùng chung giữa các test chạy song song).

use core::sync::atomic::{AtomicU64, Ordering};

use super::*;
use crate::types::PageId;

/// Cấu hình A: P = 4, T = 2, B = 2, M = 3, `reserve_max`.
const A: PagedConfig = PagedConfig {
    pages: 4,
    page_tokens: 2,
    max_sequences: 2,
    max_pages_per_seq: 3,
    admission: Admission::ReserveMax,
};

/// Cấu hình B: như A, `on_demand`.
const B: PagedConfig = PagedConfig {
    admission: Admission::OnDemand,
    ..A
};

fn pool(cfg: PagedConfig) -> PagedPool {
    match PagedPool::new_with_budget(cfg, u64::MAX) {
        Ok(p) => p,
        Err(e) => panic!("PagedPool::new_with_budget({cfg:?}): {e}"),
    }
}

fn ok<T>(r: Result<T, PagedError>) -> T {
    match r {
        Ok(v) => v,
        Err(e) => panic!("mong Ok, nhận {e}"),
    }
}

fn err<T: core::fmt::Debug>(r: Result<T, PagedError>) -> PagedError {
    match r {
        Ok(v) => panic!("mong Err, nhận Ok({v:?})"),
        Err(e) => e,
    }
}

/// Toàn bộ trạng thái của pool trừ cờ nhiễm.
#[derive(Debug, PartialEq, Eq)]
struct Snap {
    id: u64,
    cfg: PagedConfig,
    free: Vec<u32>,
    free_top: u32,
    tag: Vec<u32>,
    tables: Vec<i32>,
    slots: Vec<Slot>,
    slot_free: Vec<u32>,
    slot_free_top: u32,
    active: u32,
    assigned_total: u32,
    promised_total: u32,
}

fn snap(p: &PagedPool) -> Snap {
    Snap {
        id: p.id,
        cfg: p.cfg,
        free: p.free.clone(),
        free_top: p.free_top,
        tag: p.tag.clone(),
        tables: p.tables.clone(),
        slots: p.slots.clone(),
        slot_free: p.slot_free.clone(),
        slot_free_top: p.slot_free_top,
        active: p.active,
        assigned_total: p.assigned_total,
        promised_total: p.promised_total,
    }
}

/// Kiểm chung: `e` là X-0240 với lỗi `f`; pool nhiễm với nguyên nhân `cause`; trạng thái bằng
/// `before`; admit, grow, release, audit sau đó đều trả `Poisoned` và không đổi gì.
fn assert_poisoned(p: &mut PagedPool, before: &Snap, e: PagedError, f: Fault, cause: Fault) {
    assert_eq!(e, PagedError::Fault(f));
    assert_eq!(e.code(), PagedCode::X0240);
    assert_eq!(e.fault(), Some(f));
    assert!(e.to_string().starts_with("X-0240: "), "{e}");
    assert!(p.is_poisoned());
    assert_eq!(p.poison_cause(), Some(cause));
    assert_eq!(&snap(p), before, "pool đổi ngoài cờ nhiễm");
    let poisoned = Err(PagedError::Fault(Fault::Poisoned));
    let h = SeqHandle {
        pool: p.id,
        slot: 0,
        generation: 0,
    };
    assert_eq!(p.admit(1, 1).map(|_| ()), poisoned);
    assert_eq!(p.grow(h).map(|_| ()), poisoned);
    assert_eq!(p.release(h).map(|_| ()), poisoned);
    assert_eq!(p.audit(), poisoned);
    assert_eq!(p.poison_cause(), Some(cause), "nguyên nhân nhiễm bị ghi đè");
    assert_eq!(&snap(p), before, "thao tác trên pool nhiễm đổi trạng thái");
}

/// Kiểm chung khi lỗi vừa gặp cũng là nguyên nhân nhiễm.
fn check(p: &mut PagedPool, before: &Snap, e: PagedError, f: Fault) {
    assert_poisoned(p, before, e, f, f);
}

/// Bố cục pool mới mà mọi ca dựa vào: trang 0 và slot 0 được lấy trước.
#[test]
fn f00_fresh_layout() {
    for cfg in [A, B] {
        let p = pool(cfg);
        assert_eq!(p.free, [3, 2, 1, 0]);
        assert_eq!(p.free_top, 4);
        assert_eq!(p.tag, [TAG_NONE; 4]);
        assert_eq!(p.tables, [PAGE_UNASSIGNED; 6]);
        assert_eq!(p.slots, [SLOT_EMPTY; 2]);
        assert_eq!(p.slot_free, [1, 0]);
        assert_eq!(p.slot_free_top, 2);
        assert_eq!((p.active, p.assigned_total, p.promised_total), (0, 0, 0));
        assert_eq!(p.poison, None);
    }
}

/// 1. InvalidConfig: `new` từ chối từng trường (không có pool); trong pool, `cfg.page_tokens = 0`
///    tiêm vào làm admit và grow trả InvalidConfig(PageTokens) thay vì chia cho 0.
#[test]
fn f01_invalid_config() {
    let cases = [
        (PagedConfig { pages: 0, ..A }, ConfigField::Pages),
        (
            PagedConfig {
                pages: ABI_INDEX_MAX + 1,
                ..A
            },
            ConfigField::Pages,
        ),
        (
            PagedConfig {
                page_tokens: 0,
                ..A
            },
            ConfigField::PageTokens,
        ),
        (
            PagedConfig {
                max_sequences: 0,
                ..A
            },
            ConfigField::MaxSequences,
        ),
        (
            PagedConfig {
                max_sequences: ABI_INDEX_MAX + 1,
                ..A
            },
            ConfigField::MaxSequences,
        ),
        (
            PagedConfig {
                max_pages_per_seq: 0,
                ..A
            },
            ConfigField::MaxPagesPerSeq,
        ),
        (
            PagedConfig {
                max_pages_per_seq: 3,
                page_tokens: 1 << 30,
                ..A
            },
            ConfigField::SeqTokens,
        ),
    ];
    for (cfg, field) in cases {
        let e = err(PagedPool::new_with_budget(cfg, u64::MAX));
        assert_eq!(e, PagedError::Fault(Fault::InvalidConfig(field)), "{cfg:?}");
        assert_eq!(e.code(), PagedCode::X0240, "{cfg:?}");
    }
    // Biên đạt: M·T = 2^31 đúng cận.
    let edge = PagedConfig {
        max_pages_per_seq: 2,
        page_tokens: 1 << 30,
        ..A
    };
    assert!(PagedPool::new_with_budget(edge, u64::MAX).is_ok());

    // Ngân sách metadata thiếu bị từ chối trước cấp phát (R-0110),
    // không có pool nào được tạo; ngân sách đúng bằng metadata thì qua.
    let needed = PagedPool::metadata_bytes(&A);
    let e = err(PagedPool::new_with_budget(A, needed - 1));
    assert_eq!(
        e,
        PagedError::BudgetShort {
            needed_bytes: needed,
            budget_bytes: needed - 1,
        }
    );
    assert_eq!(e.code(), PagedCode::R0110);
    assert!(PagedPool::new_with_budget(A, needed).is_ok());

    let mut p = pool(A);
    p.cfg.page_tokens = 0;
    let before = snap(&p);
    let e = err(p.admit(1, 1));
    check(
        &mut p,
        &before,
        e,
        Fault::InvalidConfig(ConfigField::PageTokens),
    );

    let mut p = pool(A);
    let h = ok(p.admit(1, 1));
    p.cfg.page_tokens = 0;
    let before = snap(&p);
    let e = err(p.grow(h));
    check(
        &mut p,
        &before,
        e,
        Fault::InvalidConfig(ConfigField::PageTokens),
    );
}

/// 2. PoolIdExhausted: bộ đếm cục bộ; cạn thì Err và bộ đếm không đổi, không quấn về 0.
#[test]
fn f02_pool_id_exhausted() {
    let c = AtomicU64::new(u64::MAX);
    assert_eq!(next_id_from(&c), Err(Fault::PoolIdExhausted));
    assert_eq!(c.load(Ordering::Relaxed), u64::MAX);

    let c = AtomicU64::new(5);
    assert_eq!(next_id_from(&c), Ok(5));
    assert_eq!(c.load(Ordering::Relaxed), 6);

    let c = AtomicU64::new(u64::MAX - 1);
    assert_eq!(next_id_from(&c), Ok(u64::MAX - 1));
    assert_eq!(c.load(Ordering::Relaxed), u64::MAX);
    assert_eq!(next_id_from(&c), Err(Fault::PoolIdExhausted));
    assert_eq!(c.load(Ordering::Relaxed), u64::MAX);

    assert_eq!(
        PagedError::Fault(Fault::PoolIdExhausted).code(),
        PagedCode::X0240
    );
}

/// 3. Poisoned: release hai lần làm pool nhiễm (StaleHandle); admit sau đó trả Poisoned, nguyên
///    nhân vẫn là StaleHandle.
#[test]
fn f03_poisoned() {
    let mut p = pool(A);
    let h = ok(p.admit(1, 1));
    assert_eq!(p.release(h), Ok(0));
    let before = snap(&p);
    let stale = Fault::StaleHandle {
        slot: 0,
        generation: 0,
    };
    assert_eq!(p.release(h), Err(PagedError::Fault(stale)));
    let e = err(p.admit(1, 1));
    assert_poisoned(&mut p, &before, e, Fault::Poisoned, stale);
}

/// 4. ForeignHandle: handle của p1 dùng trên p2 (release) và p3 (grow). p1 không nhiễm và vẫn
///    release được handle của nó.
#[test]
fn f04_foreign_handle() {
    let mut p1 = pool(A);
    let mut p2 = pool(A);
    let mut p3 = pool(A);
    assert_ne!(p1.id, p2.id);
    assert_ne!(p1.id, p3.id);
    let h = ok(p1.admit(1, 1));
    let f = Fault::ForeignHandle { pool: p1.id };

    let before = snap(&p2);
    let e = err(p2.release(h));
    check(&mut p2, &before, e, f);

    let before = snap(&p3);
    let e = err(p3.grow(h));
    check(&mut p3, &before, e, f);

    assert!(!p1.is_poisoned());
    assert_eq!(p1.poison_cause(), None);
    assert_eq!(p1.release(h), Ok(0));
    assert!(!p1.is_poisoned());
}

/// 5. StaleHandle: slot 0 cấp lại với generation 1; handle cũ (generation 0) bị chặn trước khi
///    chạm trang nào; sequence mới không đổi.
#[test]
fn f05_stale_handle() {
    let mut p = pool(A);
    let h0 = ok(p.admit(1, 1));
    assert_eq!((h0.slot(), h0.generation()), (0, 0));
    assert_eq!(p.release(h0), Ok(0));
    let h1 = ok(p.admit(1, 1));
    assert_eq!((h1.slot(), h1.generation()), (0, 1));
    let before = snap(&p);
    let e = err(p.release(h0));
    check(
        &mut p,
        &before,
        e,
        Fault::StaleHandle {
            slot: 0,
            generation: 0,
        },
    );
    assert_eq!(p.seq_len(h1), Some(0));
    assert_eq!(p.seq_bound(h1), Some(2));
    assert_eq!(p.seq_promised(h1), Some(1));
}

/// 6. BeyondBound: admit(1, 0) có bound 1; grow lần hai vượt bound.
#[test]
fn f06_beyond_bound() {
    let mut p = pool(A);
    let h = ok(p.admit(1, 0));
    assert_eq!(
        p.grow(h),
        Ok(KvSlot {
            page: PageId(0),
            offset: 0,
            position: 0,
        })
    );
    let before = snap(&p);
    let e = err(p.grow(h));
    check(
        &mut p,
        &before,
        e,
        Fault::BeyondBound {
            slot: 0,
            len: 1,
            bound: 1,
        },
    );
}

/// 7. BeyondPromise: promised của slot tiêm về 0; grow cần trang mới.
#[test]
fn f07_beyond_promise() {
    let mut p = pool(A);
    let h = ok(p.admit(1, 1));
    p.slots[0].promised = 0;
    let before = snap(&p);
    let e = err(p.grow(h));
    check(
        &mut p,
        &before,
        e,
        Fault::BeyondPromise {
            slot: 0,
            pages: 0,
            promised: 0,
        },
    );
}

/// 8. ReserveExhausted: `reserve_max` hứa còn trang nhưng free list tiêm về rỗng.
#[test]
fn f08_reserve_exhausted() {
    let mut p = pool(A);
    let h = ok(p.admit(1, 1));
    p.free_top = 0;
    let before = snap(&p);
    let e = err(p.grow(h));
    check(&mut p, &before, e, Fault::ReserveExhausted { slot: 0 });
}

/// 9. TagNotNone: trang ở đỉnh free list mang tag khác none (grow); trang trong free list mang
///    tag của slot đang chạy (audit, dấu tạm được gỡ hết).
#[test]
fn f09_tag_not_none() {
    let mut p = pool(A);
    let h = ok(p.admit(1, 1));
    p.tag[0] = 1;
    let before = snap(&p);
    let e = err(p.grow(h));
    check(&mut p, &before, e, Fault::TagNotNone { page: 0, tag: 1 });

    let mut p = pool(A);
    let _h = ok(p.admit(1, 1));
    p.tag[1] = 0;
    let before = snap(&p);
    let e = err(p.audit());
    check(&mut p, &before, e, Fault::TagNotNone { page: 1, tag: 0 });
}

/// 10. TagMismatch: trang của slot 0 mang tag 1; release (pha 1) và grow ghi tiếp vào trang
///     hiện tại đều chặn.
#[test]
fn f10_tag_mismatch() {
    let f = Fault::TagMismatch {
        page: 0,
        expected: 0,
        found: 1,
    };
    let first = Ok(KvSlot {
        page: PageId(0),
        offset: 0,
        position: 0,
    });

    let mut p = pool(A);
    let h = ok(p.admit(1, 1));
    assert_eq!(p.grow(h), first);
    p.tag[0] = 1;
    let before = snap(&p);
    let e = err(p.release(h));
    check(&mut p, &before, e, f);

    let mut p = pool(A);
    let h = ok(p.admit(1, 1));
    assert_eq!(p.grow(h), first);
    p.tag[0] = 1;
    let before = snap(&p);
    let e = err(p.grow(h));
    check(&mut p, &before, e, f);
}

/// 11. DuplicatePage: trang 0 xuất hiện hai lần trong bảng của slot 0 (release hoàn tác dấu
///     TAG_RELEASING, tag[0] trở lại 0); trang 1 hai lần trong free list (audit).
#[test]
fn f11_duplicate_page() {
    let mut p = pool(A);
    let h = ok(p.admit(1, 3));
    let grown = [ok(p.grow(h)), ok(p.grow(h)), ok(p.grow(h))];
    assert_eq!(
        grown,
        [
            KvSlot {
                page: PageId(0),
                offset: 0,
                position: 0,
            },
            KvSlot {
                page: PageId(0),
                offset: 1,
                position: 1,
            },
            KvSlot {
                page: PageId(1),
                offset: 0,
                position: 2,
            },
        ]
    );
    p.tables[1] = 0;
    let before = snap(&p);
    let e = err(p.release(h));
    check(&mut p, &before, e, Fault::DuplicatePage { page: 0 });
    assert_eq!(p.tag[0], 0, "dấu TAG_RELEASING phải được hoàn tác");

    let mut p = pool(A);
    p.free[3] = 1;
    let before = snap(&p);
    let e = err(p.audit());
    check(&mut p, &before, e, Fault::DuplicatePage { page: 1 });
}

/// 12. BadEntry: mục bảng ≥ P khi release; mục chưa gán khác sentinel khi grow lấy trang mới;
///     mục của slot trống khác sentinel khi audit.
#[test]
fn f12_bad_entry() {
    let mut p = pool(A);
    let h = ok(p.admit(1, 1));
    let _slot = ok(p.grow(h));
    p.tables[0] = 9;
    let before = snap(&p);
    let e = err(p.release(h));
    check(
        &mut p,
        &before,
        e,
        Fault::BadEntry {
            slot: 0,
            at: 0,
            entry: 9,
        },
    );

    let mut p = pool(A);
    let h = ok(p.admit(1, 1));
    p.tables[0] = 2;
    let before = snap(&p);
    let e = err(p.grow(h));
    check(
        &mut p,
        &before,
        e,
        Fault::BadEntry {
            slot: 0,
            at: 0,
            entry: 2,
        },
    );

    let mut p = pool(A);
    p.tables[3] = 5;
    let before = snap(&p);
    let e = err(p.audit());
    check(
        &mut p,
        &before,
        e,
        Fault::BadEntry {
            slot: 1,
            at: 0,
            entry: 5,
        },
    );
}

/// 13. BadFreeEntry: free list chứa trang 7 ≥ P, ở đỉnh (grow) và ở đáy (audit).
#[test]
fn f13_bad_free_entry() {
    let mut p = pool(A);
    p.free[3] = 7;
    let h = ok(p.admit(1, 1));
    let before = snap(&p);
    let e = err(p.grow(h));
    check(&mut p, &before, e, Fault::BadFreeEntry { at: 3, page: 7 });

    let mut p = pool(A);
    p.free[0] = 7;
    let before = snap(&p);
    let e = err(p.audit());
    check(&mut p, &before, e, Fault::BadFreeEntry { at: 0, page: 7 });
}

/// 14. LeakedPage: tag trỏ slot 1 không chạy.
#[test]
fn f14_leaked_page() {
    let mut p = pool(A);
    p.tag[2] = 1;
    let before = snap(&p);
    let e = err(p.audit());
    check(&mut p, &before, e, Fault::LeakedPage { page: 2, tag: 1 });
}

/// 15. SlotState: pages lệch len (grow); pages > M (release); slot không chạy mà còn len (audit).
#[test]
fn f15_slot_state() {
    let mut p = pool(A);
    let h = ok(p.admit(1, 1));
    p.slots[0].pages = 1;
    let before = snap(&p);
    let e = err(p.grow(h));
    check(&mut p, &before, e, Fault::SlotState { slot: 0 });

    let mut p = pool(A);
    let h = ok(p.admit(1, 1));
    p.slots[0].pages = 4;
    let before = snap(&p);
    let e = err(p.release(h));
    check(&mut p, &before, e, Fault::SlotState { slot: 0 });

    let mut p = pool(A);
    p.slots[1].len = 1;
    let before = snap(&p);
    let e = err(p.audit());
    check(&mut p, &before, e, Fault::SlotState { slot: 1 });
}

/// 16. SlotFreeList: danh sách slot trống trỏ slot 0 đang chạy.
#[test]
fn f16_slot_free_list() {
    let mut p = pool(A);
    let _h = ok(p.admit(1, 1));
    p.slot_free[0] = 0;
    let before = snap(&p);
    let e = err(p.admit(1, 1));
    check(&mut p, &before, e, Fault::SlotFreeList { at: 0 });
}

/// 17. CounterMismatch: free + assigned ≠ P.
#[test]
fn f17_counter_mismatch() {
    let mut p = pool(A);
    p.assigned_total = 1;
    let before = snap(&p);
    let e = err(p.audit());
    check(
        &mut p,
        &before,
        e,
        Fault::CounterMismatch {
            free: 4,
            assigned: 1,
            total: 4,
        },
    );
}

/// 18. PromisedMismatch: promised ≠ 0 khi `on_demand` (audit); promised > P khi `reserve_max`
///     (admit, trước mọi lần ghi).
#[test]
fn f18_promised_mismatch() {
    let mut p = pool(B);
    p.promised_total = 1;
    let before = snap(&p);
    let e = err(p.audit());
    check(
        &mut p,
        &before,
        e,
        Fault::PromisedMismatch {
            promised: 1,
            total: 4,
        },
    );

    let mut p = pool(A);
    p.promised_total = 5;
    let before = snap(&p);
    let e = err(p.admit(1, 1));
    check(
        &mut p,
        &before,
        e,
        Fault::PromisedMismatch {
            promised: 5,
            total: 4,
        },
    );
}

/// 19. CounterOverflow: bộ đếm sequence đang chạy ở u32::MAX; admit không quấn vòng.
#[test]
fn f19_counter_overflow() {
    let mut p = pool(A);
    p.active = u32::MAX;
    let before = snap(&p);
    let e = err(p.admit(1, 1));
    check(&mut p, &before, e, Fault::CounterOverflow);
}

/// Số ca của từng biến thể. Match đầy đủ, không nhánh `_`: thêm biến thể `Fault` mới thì file
/// này không biên dịch (E0004) cho tới khi có ca cho nó.
const fn case_of(f: Fault) -> usize {
    match f {
        Fault::InvalidConfig(_) => 1,
        Fault::PoolIdExhausted => 2,
        Fault::Poisoned => 3,
        Fault::ForeignHandle { .. } => 4,
        Fault::StaleHandle { .. } => 5,
        Fault::BeyondBound { .. } => 6,
        Fault::BeyondPromise { .. } => 7,
        Fault::ReserveExhausted { .. } => 8,
        Fault::TagNotNone { .. } => 9,
        Fault::TagMismatch { .. } => 10,
        Fault::DuplicatePage { .. } => 11,
        Fault::BadEntry { .. } => 12,
        Fault::BadFreeEntry { .. } => 13,
        Fault::LeakedPage { .. } => 14,
        Fault::SlotState { .. } => 15,
        Fault::SlotFreeList { .. } => 16,
        Fault::CounterMismatch { .. } => 17,
        Fault::PromisedMismatch { .. } => 18,
        Fault::CounterOverflow => 19,
    }
}

/// 19 biến thể, mỗi biến thể đúng một ca f01..f19; mỗi biến thể có mô tả và mã X-0240.
#[test]
fn f20_every_variant_has_a_case() {
    let all = [
        Fault::InvalidConfig(ConfigField::Pages),
        Fault::PoolIdExhausted,
        Fault::Poisoned,
        Fault::ForeignHandle { pool: 1 },
        Fault::StaleHandle {
            slot: 0,
            generation: 0,
        },
        Fault::BeyondBound {
            slot: 0,
            len: 1,
            bound: 1,
        },
        Fault::BeyondPromise {
            slot: 0,
            pages: 0,
            promised: 0,
        },
        Fault::ReserveExhausted { slot: 0 },
        Fault::TagNotNone { page: 0, tag: 1 },
        Fault::TagMismatch {
            page: 0,
            expected: 0,
            found: 1,
        },
        Fault::DuplicatePage { page: 0 },
        Fault::BadEntry {
            slot: 0,
            at: 0,
            entry: 9,
        },
        Fault::BadFreeEntry { at: 3, page: 7 },
        Fault::LeakedPage { page: 2, tag: 1 },
        Fault::SlotState { slot: 0 },
        Fault::SlotFreeList { at: 0 },
        Fault::CounterMismatch {
            free: 4,
            assigned: 1,
            total: 4,
        },
        Fault::PromisedMismatch {
            promised: 1,
            total: 4,
        },
        Fault::CounterOverflow,
    ];
    let mut seen = [false; 20];
    for f in all {
        let n = case_of(f);
        assert!((1..=19).contains(&n), "{f:?}");
        assert!(!seen[n], "{f:?}: ca {n} lặp");
        seen[n] = true;
        assert!(!f.description().is_empty(), "{f:?}");
        assert!(f.to_string().starts_with(f.description()), "{f:?}");
        assert_eq!(PagedError::Fault(f).code(), PagedCode::X0240, "{f:?}");
    }
    assert_eq!(seen.iter().filter(|&&s| s).count(), 19);
}

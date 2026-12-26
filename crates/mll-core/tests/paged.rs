//! Kiểm pool trang của vùng paged qua API công khai `mll_core::paged`.
//!
//! Phạm vi: cấu trúc pool, admit, grow, release, vết
//! chạy prompt 300 token, R-0120, R-0121, R-0122, bất biến đếm trang, property
//! test, release hai lần. Doc của `PagedConfig`, `ConfigField`, `PagedError`, `Fault` là hợp đồng API
//! được dùng làm kỳ vọng khi đặc tả không nói rõ.
//!
//! Kỳ vọng là hằng số lấy từ đặc tả, hoặc từ mô hình đếm đơn giản viết trong file này (`dung_trang`,
//! `du_doan_admit`, `du_doan_grow_loi`, `kiem_trang_thai`). Không suy kỳ vọng từ phần cài đặt.
//!
//! Dung sai: 0. Mọi so sánh là số nguyên, enum, `Option`, `Vec` hoặc chuỗi, khớp chính xác. Lý do:
//! mô hình đếm là số nguyên, và vết chạy mẫu dùng số nguyên (115, 19, 27).
//!
//! Các điểm lấy theo doc của API:
//! - Release hai lần, handle cũ, handle của pool khác: X-0240 (`Fault`).
//!   Mã kỳ vọng nằm ở hằng `MA_LOI_KE_TOAN`.
//! - `ExceedsTable` (need > M) trả R-0120.
//! - `BeyondBound` (grow qua prompt + cap) và `InvalidConfig` lấy theo doc của API (X-0240).

use mll_core::paged::{
    Admission, ConfigField, Fault, MetaArray, PAGE_UNASSIGNED, PagedCode, PagedConfig, PagedError,
    PagedPool, SeqHandle, TAG_NONE,
};

/// Mã của lỗi kế toán (X-0240). Nếu mã đổi, chỉ đổi hằng này.
const MA_LOI_KE_TOAN: PagedCode = PagedCode::X0240;
/// 2^31: cận của M·T (doc `PagedConfig`), và cũng là giá trị vượt i32::MAX khi kiểm P, B.
const HAI_MU_31: u32 = 1 << 31;
/// Số thao tác ngẫu nhiên của mỗi chế độ (5·10^5 cho mỗi admission).
const SO_BUOC_NGAU_NHIEN: usize = 500_000;
/// Seed cố định của hai property test; in ra khi ca hỏng.
const SEED_RESERVE_MAX: u64 = 0x5EED_0006_0001_A001;
const SEED_ON_DEMAND: u64 = 0x5EED_0006_0002_B002;
/// Cấu hình property test: P = 64, T = 4, B = 8, M = 16. M·T = 64 = prompt tối đa + cap tối đa.
const NGAU_P: u32 = 64;
const NGAU_T: u32 = 4;
const NGAU_B: u32 = 8;
const NGAU_M: u32 = 16;

// ---------------------------------------------------------------------------------------------
// Hàm phụ dùng chung
// ---------------------------------------------------------------------------------------------

/// ceil(so_token / t): `need = ceil((len(prompt) + cap(output)) / page_tokens)`.
fn so_trang(so_token: u32, t: u32) -> u32 {
    so_token.div_ceil(t)
}

/// Tạo pool từ cấu hình hợp lệ; nếu bị từ chối thì đó là lỗi của test.
fn pool_ok(cfg: PagedConfig) -> PagedPool {
    match PagedPool::new_with_budget(cfg, u64::MAX) {
        Ok(pool) => pool,
        Err(loi) => panic!("cấu hình {cfg:?} phải hợp lệ, nhưng bị từ chối: {loi}"),
    }
}

/// Lỗi khi tạo pool từ cấu hình không hợp lệ; nếu pool được tạo thì đó là lỗi của test.
fn loi_cau_hinh(cfg: PagedConfig) -> PagedError {
    match PagedPool::new_with_budget(cfg, u64::MAX) {
        Ok(_) => panic!("cấu hình {cfg:?} phải bị từ chối"),
        Err(loi) => loi,
    }
}

/// Kiểm mã của một lỗi: `code()` là `ma`, `as_str()` và chuỗi hiển thị của `to_code()` là `chuoi`,
/// và chuỗi hiển thị của lỗi bắt đầu bằng `chuoi`.
fn kiem_ma(loi: PagedError, ma: PagedCode, chuoi: &str) {
    assert_eq!(loi.code(), ma, "mã sai cho lỗi: {loi}");
    assert_eq!(loi.code().as_str(), chuoi, "as_str sai cho lỗi: {loi}");
    assert_eq!(
        loi.code().to_code().map(|c| c.to_string()).as_deref(),
        Some(chuoi),
        "to_code không hiển thị đúng mã: {loi}"
    );
    assert!(
        loi.to_string().starts_with(chuoi),
        "chuỗi hiển thị không bắt đầu bằng mã {chuoi}: {loi}"
    );
}

/// Kiểm bất biến đếm trang đầy đủ bằng `audit()`; vi phạm là lỗi của test.
fn audit_ok(pool: &mut PagedPool, buoc: &str) {
    if let Err(loi) = pool.audit() {
        panic!("I-9 bị vi phạm ({buoc}): {loi}");
    }
}

/// Ảnh chụp trạng thái công khai của pool, để chứng minh lỗi R không đổi gì. Không gồm cờ nhiễm.
#[derive(Debug, PartialEq, Eq)]
struct Anh {
    trong: u32,
    gan: u32,
    hua: u32,
    dang_chay: u32,
    tags: Vec<u32>,
    bang: Vec<i32>,
    freelist: Vec<u32>,
}

fn chup(pool: &PagedPool) -> Anh {
    Anh {
        trong: pool.free_count(),
        gan: pool.assigned_total(),
        hua: pool.promised_total(),
        dang_chay: pool.active_sequences(),
        tags: pool.tags().to_vec(),
        bang: pool.block_table().to_vec(),
        freelist: pool.free_list().to_vec(),
    }
}

/// Bộ sinh SplitMix64 tự viết, không dùng crate ngoài. Cùng seed cho cùng dãy số.
struct SplitMix64(u64);

impl SplitMix64 {
    fn tiep(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Số đều trong [0, n); n ≥ 1.
    fn so(&mut self, n: u32) -> u32 {
        (self.tiep() % u64::from(n)) as u32
    }
}

// ---------------------------------------------------------------------------------------------
// Mô hình đếm đơn giản cho property test
// ---------------------------------------------------------------------------------------------

/// Sequence đang chạy trong mô hình đếm: handle, prompt, cap, và độ dài đã ghi theo mô hình.
#[derive(Clone, Copy)]
struct Dang {
    h: SeqHandle,
    prompt: u32,
    cap: u32,
    len: u32,
}

/// Số trang đang giữ theo mô hình: tổng trang(len) của mọi sequence đang chạy.
fn dung_trang(dang: &[Dang], t: u32) -> u32 {
    dang.iter().map(|d| so_trang(d.len, t)).sum()
}

/// Trang đã hứa theo mô hình: khi reserve_max là tổng need của sequence đang chạy; khi on_demand
/// là 0 (`seq_promised` và `promised_total` đều 0).
fn hua_dang_giu(dang: &[Dang], t: u32, adm: Admission) -> u32 {
    match adm {
        Admission::ReserveMax => dang.iter().map(|d| so_trang(d.prompt + d.cap, t)).sum(),
        Admission::OnDemand => 0,
    }
}

/// Dự đoán của admit: `None` nếu nhận, `Some(mã)` nếu từ chối. Thứ tự kiểm: slot
/// (R-0122), rồi trang theo admission (R-0120). Không có need > M trong dải tham số của property
/// test vì prompt + cap ≤ 64 = M·T.
fn du_doan_admit(dang: &[Dang], cfg: PagedConfig, prompt: u32, cap: u32) -> Option<PagedCode> {
    if dang.len() >= cfg.max_sequences as usize {
        return Some(PagedCode::R0122);
    }
    match cfg.admission {
        Admission::ReserveMax => {
            let can = so_trang(prompt + cap, cfg.page_tokens);
            let da_hua = hua_dang_giu(dang, cfg.page_tokens, cfg.admission);
            if da_hua + can > cfg.pages {
                Some(PagedCode::R0120)
            } else {
                None
            }
        }
        Admission::OnDemand => {
            let trong = cfg.pages - dung_trang(dang, cfg.page_tokens);
            if trong < so_trang(prompt, cfg.page_tokens) {
                Some(PagedCode::R0120)
            } else {
                None
            }
        }
    }
}

/// Dự đoán của grow: `true` nếu grow sẽ báo R-0121. Chỉ on_demand, khi len chia hết T
/// (cần trang mới) và không còn trang trống. reserve_max không bao giờ báo R-0121.
fn du_doan_grow_loi(dang: &[Dang], cfg: PagedConfig, i: usize) -> bool {
    if cfg.admission != Admission::OnDemand || !dang[i].len.is_multiple_of(cfg.page_tokens) {
        return false;
    }
    cfg.pages - dung_trang(dang, cfg.page_tokens) == 0
}

/// Kiểm toàn bộ trạng thái pool so với mô hình đếm, sau mỗi bước: bộ đếm trang, tag, bảng trang
/// của từng sequence, block_table [B, M] theo hàng, và free list.
fn kiem_trang_thai(pool: &PagedPool, dang: &[Dang], cfg: PagedConfig, seed: u64, buoc: usize) {
    let t = cfg.page_tokens;
    let p = cfg.pages as usize;
    let m = cfg.max_pages_per_seq as usize;
    let b = cfg.max_sequences as usize;
    let dung = dung_trang(dang, t);

    assert_eq!(
        pool.assigned_total(),
        dung,
        "seed {seed:#x}, bước {buoc}: assigned_total"
    );
    assert_eq!(
        pool.free_count(),
        cfg.pages - dung,
        "seed {seed:#x}, bước {buoc}: free_count"
    );
    assert_eq!(
        pool.promised_total(),
        hua_dang_giu(dang, t, cfg.admission),
        "seed {seed:#x}, bước {buoc}: promised_total"
    );
    assert_eq!(
        pool.active_sequences() as usize,
        dang.len(),
        "seed {seed:#x}, bước {buoc}: active_sequences"
    );

    let tags = pool.tags();
    let bang = pool.block_table();
    assert_eq!(tags.len(), p, "seed {seed:#x}, bước {buoc}: độ dài tags");
    assert_eq!(
        bang.len(),
        b * m,
        "seed {seed:#x}, bước {buoc}: độ dài block_table"
    );
    assert_eq!(
        tags.iter().filter(|&&g| g != TAG_NONE).count(),
        dung as usize,
        "seed {seed:#x}, bước {buoc}: số trang có tag khác none"
    );
    assert_eq!(
        pool.free_list().len(),
        (cfg.pages - dung) as usize,
        "seed {seed:#x}, bước {buoc}: độ dài free list"
    );

    let mut da_thay = vec![false; p];
    let mut slot_dung = vec![false; b];
    for d in dang {
        let s = d.h.slot() as usize;
        assert!(s < b, "seed {seed:#x}, bước {buoc}: slot {s} ngoài [0, B)");
        slot_dung[s] = true;
        assert_eq!(
            pool.seq_len(d.h),
            Some(d.len),
            "seed {seed:#x}, bước {buoc}: seq_len"
        );
        assert_eq!(
            pool.seq_bound(d.h),
            Some(d.prompt + d.cap),
            "seed {seed:#x}, bước {buoc}: seq_bound"
        );
        let trang = so_trang(d.len, t);
        assert_eq!(
            pool.seq_pages(d.h),
            Some(trang),
            "seed {seed:#x}, bước {buoc}: seq_pages"
        );
        let hua = match cfg.admission {
            Admission::ReserveMax => so_trang(d.prompt + d.cap, t),
            Admission::OnDemand => 0,
        };
        assert_eq!(
            pool.seq_promised(d.h),
            Some(hua),
            "seed {seed:#x}, bước {buoc}: seq_promised"
        );

        let hang = pool
            .page_table(d.h)
            .expect("handle đang chạy phải có bảng trang");
        assert_eq!(
            hang.len(),
            m,
            "seed {seed:#x}, bước {buoc}: độ dài bảng trang"
        );
        for (i, &muc) in hang.iter().enumerate() {
            if (i as u32) < trang {
                assert!(
                    muc >= 0 && (muc as u32) < cfg.pages,
                    "seed {seed:#x}, bước {buoc}: mục {i} = {muc} ngoài [0, P)"
                );
                let pg = muc as usize;
                assert!(
                    !da_thay[pg],
                    "seed {seed:#x}, bước {buoc}: trang {pg} thuộc hai sequence"
                );
                da_thay[pg] = true;
                assert_eq!(
                    tags[pg],
                    d.h.slot(),
                    "seed {seed:#x}, bước {buoc}: tag của trang {pg}"
                );
            } else {
                assert_eq!(
                    muc, PAGE_UNASSIGNED,
                    "seed {seed:#x}, bước {buoc}: mục {i} sau số trang phải là -1"
                );
            }
        }
        assert_eq!(
            &bang[s * m..(s + 1) * m],
            hang,
            "seed {seed:#x}, bước {buoc}: block_table của slot {s}"
        );
    }
    for (s, &dung_s) in slot_dung.iter().enumerate() {
        if !dung_s {
            assert!(
                bang[s * m..(s + 1) * m]
                    .iter()
                    .all(|&x| x == PAGE_UNASSIGNED),
                "seed {seed:#x}, bước {buoc}: hàng của slot trống {s} không toàn -1"
            );
        }
    }
    assert_eq!(
        da_thay.iter().filter(|&&x| x).count(),
        dung as usize,
        "seed {seed:#x}, bước {buoc}: số trang thuộc sequence khác số trang đã đếm"
    );
}

/// Property test (admit, grow, release ngẫu nhiên, seed cố định). Sau mỗi thao tác:
/// `audit()` Ok, trạng thái khớp mô hình đếm, lỗi R không đổi trạng thái, không có X-0240.
/// GrowShort (R-0121) làm sequence đó release như mọi lối ra khác.
fn chay_ngau_nhien(seed: u64, adm: Admission) {
    let cfg = PagedConfig {
        pages: NGAU_P,
        page_tokens: NGAU_T,
        max_sequences: NGAU_B,
        max_pages_per_seq: NGAU_M,
        admission: adm,
    };
    let mut pool = pool_ok(cfg);
    let mut rng = SplitMix64(seed);
    let mut dang: Vec<Dang> = Vec::new();
    let mut so_nhan = 0u32;
    let mut so_het_slot = 0u32;
    let mut so_tu_choi_trang = 0u32;
    let mut so_grow_ok = 0u32;
    let mut so_grow_short = 0u32;
    let mut so_release = 0u32;

    for buoc in 0..SO_BUOC_NGAU_NHIEN {
        let chon = rng.so(100);
        let co_the_grow: Vec<usize> = (0..dang.len())
            .filter(|&i| dang[i].len < dang[i].prompt + dang[i].cap)
            .collect();

        if chon < 20 || dang.is_empty() {
            // admit: 20% số bước, hoặc bắt buộc khi chưa có sequence nào.
            let prompt = rng.so(41);
            let cap = rng.so(25);
            let du_doan = du_doan_admit(&dang, cfg, prompt, cap);
            let truoc = chup(&pool);
            match pool.admit(prompt, cap) {
                Ok(h) => {
                    assert!(
                        du_doan.is_none(),
                        "seed {seed:#x}, bước {buoc}: admit({prompt}, {cap}) được nhận, \
                         mô hình dự đoán {du_doan:?}"
                    );
                    dang.push(Dang {
                        h,
                        prompt,
                        cap,
                        len: 0,
                    });
                    so_nhan += 1;
                }
                Err(loi) => {
                    let ma = du_doan.unwrap_or_else(|| {
                        panic!(
                            "seed {seed:#x}, bước {buoc}: admit({prompt}, {cap}) bị từ chối \
                             ({loi}), mô hình dự đoán nhận"
                        )
                    });
                    kiem_ma(loi, ma, ma.as_str());
                    assert_eq!(
                        chup(&pool),
                        truoc,
                        "seed {seed:#x}, bước {buoc}: lỗi R làm đổi trạng thái"
                    );
                    match loi {
                        PagedError::NoSlot { .. } => so_het_slot += 1,
                        PagedError::ReserveShort { .. } | PagedError::PromptShort { .. } => {
                            so_tu_choi_trang += 1
                        }
                        autre => {
                            panic!("seed {seed:#x}, bước {buoc}: lỗi không mong đợi {autre:?}")
                        }
                    }
                }
            }
        } else if !co_the_grow.is_empty() && chon < 98 {
            // grow một sequence còn chỗ trong bound.
            let i = co_the_grow[rng.so(co_the_grow.len() as u32) as usize];
            let d = dang[i];
            let du_doan_loi = du_doan_grow_loi(&dang, cfg, i);
            let truoc = chup(&pool);
            match pool.grow(d.h) {
                Ok(kv) => {
                    assert!(
                        !du_doan_loi,
                        "seed {seed:#x}, bước {buoc}: grow được nhận nhưng mô hình dự đoán R-0121"
                    );
                    assert_eq!(kv.position, d.len, "seed {seed:#x}, bước {buoc}: position");
                    assert_eq!(
                        kv.offset,
                        d.len % NGAU_T,
                        "seed {seed:#x}, bước {buoc}: offset"
                    );
                    dang[i].len += 1;
                    so_grow_ok += 1;
                }
                Err(loi) => {
                    assert!(
                        du_doan_loi,
                        "seed {seed:#x}, bước {buoc}: grow lỗi ({loi}), mô hình dự đoán thành công"
                    );
                    let trang = so_trang(d.len, NGAU_T);
                    assert_eq!(
                        loi,
                        PagedError::GrowShort {
                            slot: d.h.slot(),
                            position: d.len,
                            pages: trang,
                            total: NGAU_P,
                        },
                        "seed {seed:#x}, bước {buoc}: GrowShort sai"
                    );
                    kiem_ma(loi, PagedCode::R0121, "R-0121");
                    assert_eq!(
                        chup(&pool),
                        truoc,
                        "seed {seed:#x}, bước {buoc}: R-0121 làm đổi trạng thái"
                    );
                    assert_eq!(
                        pool.release(d.h),
                        Ok(trang),
                        "seed {seed:#x}, bước {buoc}: release sau R-0121"
                    );
                    dang.swap_remove(i);
                    so_grow_short += 1;
                }
            }
        } else {
            // release một sequence ngẫu nhiên.
            let i = rng.so(dang.len() as u32) as usize;
            let d = dang[i];
            assert_eq!(
                pool.release(d.h),
                Ok(so_trang(d.len, NGAU_T)),
                "seed {seed:#x}, bước {buoc}: release"
            );
            dang.swap_remove(i);
            so_release += 1;
        }

        if let Err(loi) = pool.audit() {
            panic!("seed {seed:#x}, bước {buoc}: I-9 vi phạm: {loi}");
        }
        kiem_trang_thai(&pool, &dang, cfg, seed, buoc);
    }

    // Cuối: release hết. free_count = P, promised_total = 0, active = 0, audit Ok.
    while let Some(d) = dang.pop() {
        assert_eq!(
            pool.release(d.h),
            Ok(so_trang(d.len, NGAU_T)),
            "seed {seed:#x}: release cuối"
        );
    }
    assert_eq!(pool.free_count(), NGAU_P, "seed {seed:#x}: free_count cuối");
    assert_eq!(
        pool.promised_total(),
        0,
        "seed {seed:#x}: promised_total cuối"
    );
    assert_eq!(
        pool.active_sequences(),
        0,
        "seed {seed:#x}: active_sequences cuối"
    );
    audit_ok(&mut pool, "cuối property test");
    assert!(!pool.is_poisoned(), "seed {seed:#x}: pool bị nhiễm");

    // Phủ: chạy phải đi qua các nhánh chính, nếu không thì ca này vô nghĩa.
    assert!(
        so_nhan > 0 && so_grow_ok > 0 && so_release > 0,
        "seed {seed:#x}: thiếu nhánh thành công"
    );
    assert!(so_het_slot > 0, "seed {seed:#x}: không gặp R-0122");
    match adm {
        Admission::ReserveMax => {
            assert!(so_tu_choi_trang > 0, "seed {seed:#x}: không gặp R-0120");
            assert_eq!(
                so_grow_short, 0,
                "seed {seed:#x}: reserve_max không được báo R-0121"
            );
        }
        Admission::OnDemand => {
            assert!(so_grow_short > 0, "seed {seed:#x}: không gặp R-0121");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Ca kiểm
// ---------------------------------------------------------------------------------------------

/// Vết chạy: một request prompt 300, cap 1,536; T = 16; reserve_max; P = 1,024; B = 8; M = 128.
/// Kiểm từng bước và `audit()` sau mỗi bước. Kết thúc bằng release 27 trang.
#[test]
fn vet_muc_3_4_mot_request_prompt_300() {
    let cfg = PagedConfig {
        pages: 1024,
        page_tokens: 16,
        max_sequences: 8,
        max_pages_per_seq: 128,
        admission: Admission::ReserveMax,
    };
    let mut pool = pool_ok(cfg);

    // admit: need = ceil((300 + 1,536) / 16) = 115; chưa có trang; promised_total = 115.
    assert_eq!(so_trang(300 + 1536, 16), 115);
    let h = pool
        .admit(300, 1536)
        .expect("admit (300, 1536) phải được nhận");
    assert_eq!(pool.seq_promised(h), Some(115));
    assert_eq!(pool.promised_total(), 115);
    assert_eq!(pool.seq_pages(h), Some(0));
    assert_eq!(pool.free_count(), 1024);
    audit_ok(&mut pool, "sau admit");

    // prefill: ghi vị trí 0 đến 299. Vị trí 299 ở trang chỉ số 18, slot 11; 19 trang.
    let mut cuoi = None;
    for vi_tri in 0..300u32 {
        let kv = pool.grow(h).expect("grow khi prefill không được lỗi");
        assert_eq!(kv.position, vi_tri);
        assert_eq!(kv.offset, vi_tri % 16);
        let muc = pool.page_table(h).expect("handle đang chạy")[(vi_tri / 16) as usize];
        assert_eq!(
            muc,
            kv.page.0 as i32,
            "vị trí {vi_tri} phải nằm ở mục {}",
            vi_tri / 16
        );
        audit_ok(&mut pool, "trong prefill");
        cuoi = Some(kv);
    }
    let kv = cuoi.expect("prefill có 300 lần grow");
    assert_eq!(kv.position, 299);
    assert_eq!(kv.offset, 11);
    assert_eq!(pool.seq_pages(h), Some(19));
    assert_eq!(
        pool.page_table(h).expect("handle đang chạy")[18],
        kv.page.0 as i32
    );

    // decode token 1 đến 4: vị trí 300 đến 303 lấp slot 12 đến 15 của trang chỉ số 18; vẫn 19 trang.
    for vi_tri in 300..304u32 {
        let kv = pool.grow(h).expect("decode không được lỗi");
        assert_eq!(kv.position, vi_tri);
        assert_eq!(kv.offset, vi_tri % 16);
        assert_eq!(
            kv.page.0 as i32,
            pool.page_table(h).expect("handle đang chạy")[18]
        );
        assert_eq!(pool.seq_pages(h), Some(19));
    }
    audit_ok(&mut pool, "sau decode token 1 đến 4");

    // decode token 5: vị trí 304, offset 0, grow lấy trang mới: 20 trang.
    let kv = pool.grow(h).expect("decode token 5 không được lỗi");
    assert_eq!((kv.position, kv.offset), (304, 0));
    assert_eq!(pool.seq_pages(h), Some(20));
    audit_ok(&mut pool, "sau decode token 5");

    // Tới tổng 420 token (EOS ở token sinh thứ 120): ceil(420 / 16) = 27 trang.
    for vi_tri in 305..420u32 {
        let kv = pool.grow(h).expect("decode tới EOS không được lỗi");
        assert_eq!(kv.position, vi_tri);
        audit_ok(&mut pool, "trong decode tới EOS");
    }
    assert_eq!(pool.seq_len(h), Some(420));
    assert_eq!(pool.seq_pages(h), Some(so_trang(420, 16)));
    assert_eq!(pool.seq_pages(h), Some(27));

    // release: trả 27 trang; promised_total về 0; handle không còn hiệu lực.
    assert_eq!(pool.release(h), Ok(27));
    assert_eq!(pool.promised_total(), 0);
    assert_eq!(pool.free_count(), 1024);
    assert_eq!(pool.assigned_total(), 0);
    assert_eq!(pool.active_sequences(), 0);
    assert_eq!(pool.seq_len(h), None);
    assert!(pool.page_table(h).is_none());
    assert_eq!(pool.free_list().len(), 1024);
    assert!(pool.tags().iter().all(|&g| g == TAG_NONE));
    let dong = h.slot() as usize * 128;
    assert!(
        pool.block_table()[dong..dong + 128]
            .iter()
            .all(|&x| x == PAGE_UNASSIGNED)
    );
    audit_ok(&mut pool, "sau release");
    assert!(!pool.is_poisoned());
}

/// `reserve_max` với P = 512. Bốn sequence prompt 300 giữ 460 trang; request thứ 5 cần 115
/// trang, còn 52: R-0120 (`ReserveShort`), không đổi trạng thái, bốn sequence đang chạy không hỏng.
#[test]
fn r0120_reserve_max_tu_choi_request_thu_5() {
    let cfg = PagedConfig {
        pages: 512,
        page_tokens: 16,
        max_sequences: 8,
        max_pages_per_seq: 128,
        admission: Admission::ReserveMax,
    };
    let mut pool = pool_ok(cfg);
    let mut dang_giu = Vec::new();
    for _ in 0..4 {
        dang_giu.push(pool.admit(300, 1536).expect("4 request đầu phải được nhận"));
    }
    assert_eq!(pool.promised_total(), 460);
    let truoc = chup(&pool);

    let loi = pool
        .admit(300, 1536)
        .expect_err("request thứ 5 phải bị từ chối");
    assert_eq!(
        loi,
        PagedError::ReserveShort {
            prompt_tokens: 300,
            output_cap: 1536,
            need: 115,
            unreserved: 52,
            total: 512,
        }
    );
    kiem_ma(loi, PagedCode::R0120, "R-0120");
    assert!(
        loi.to_string()
            .starts_with("R-0120: paged region cannot reserve pages for a new sequence"),
        "tiêu đề của R-0120 sai: {loi}"
    );
    assert_eq!(chup(&pool), truoc, "R-0120 không được đổi trạng thái");
    assert!(!pool.is_poisoned());
    for h in &dang_giu {
        assert_eq!(pool.seq_promised(*h), Some(115));
    }
    audit_ok(&mut pool, "sau R-0120");
}

/// `reserve_max` kiểm slot trước trang. B = 2, P = 10. Hai request prompt 16, cap 64
/// cần 5 trang mỗi request, tổng hứa = P. Request thứ 3 báo R-0122 (`NoSlot`), không phải R-0120,
/// dù trang đã hết.
#[test]
fn r0122_het_slot_duoc_kiem_truoc_trang() {
    let cfg = PagedConfig {
        pages: 10,
        page_tokens: 16,
        max_sequences: 2,
        max_pages_per_seq: 8,
        admission: Admission::ReserveMax,
    };
    let mut pool = pool_ok(cfg);
    let a = pool
        .admit(16, 64)
        .expect("request 1: need ceil(80 / 16) = 5");
    let b = pool
        .admit(16, 64)
        .expect("request 2: need 5, promised_total = P");
    assert_eq!(pool.promised_total(), 10);
    let truoc = chup(&pool);

    let loi = pool
        .admit(16, 64)
        .expect_err("request thứ 3 phải bị từ chối");
    assert_eq!(loi, PagedError::NoSlot { max_sequences: 2 });
    kiem_ma(loi, PagedCode::R0122, "R-0122");
    assert_eq!(chup(&pool), truoc, "R-0122 không được đổi trạng thái");
    assert!(!pool.is_poisoned());
    assert_eq!(pool.seq_promised(a), Some(5));
    assert_eq!(pool.seq_promised(b), Some(5));
    audit_ok(&mut pool, "sau R-0122");
}

/// Doc của `PagedError::ExceedsTable`: need > M thì R-0120, trước kiểm trang. Lỗi R không
/// tiêu slot, nên request vừa bảng vẫn được nhận sau đó.
#[test]
fn r0120_need_vuot_bang_trang() {
    let cfg = PagedConfig {
        pages: 16,
        page_tokens: 16,
        max_sequences: 1,
        max_pages_per_seq: 4,
        admission: Admission::ReserveMax,
    };
    let mut pool = pool_ok(cfg);
    let truoc = chup(&pool);
    // need = ceil((60 + 5) / 16) = 5 > M = 4
    let loi = pool
        .admit(60, 5)
        .expect_err("need 5 > M = 4 phải bị từ chối");
    assert_eq!(
        loi,
        PagedError::ExceedsTable {
            prompt_tokens: 60,
            output_cap: 5,
            need: 5,
            max_pages: 4
        }
    );
    kiem_ma(loi, PagedCode::R0120, "R-0120");
    assert_eq!(chup(&pool), truoc, "R-0120 không được đổi trạng thái");
    let h = pool.admit(1, 1).expect("request nhỏ phải được nhận");
    assert_eq!(pool.seq_promised(h), Some(1));
    audit_ok(&mut pool, "sau R-0120");
}

/// `on_demand`: admit chỉ kiểm trang cho prompt; free < ceil(prompt / T) thì R-0120.
/// Admit thành công không giữ trang, nên `promised_total` vẫn 0.
#[test]
fn r0120_on_demand_prompt_short() {
    let cfg = PagedConfig {
        pages: 2,
        page_tokens: 16,
        max_sequences: 1,
        max_pages_per_seq: 4,
        admission: Admission::OnDemand,
    };
    let mut pool = pool_ok(cfg);
    let truoc = chup(&pool);
    // prompt 33 cần ceil(33 / 16) = 3 trang, còn 2
    let loi = pool
        .admit(33, 0)
        .expect_err("prompt 33 cần 3 trang, chỉ còn 2");
    assert_eq!(
        loi,
        PagedError::PromptShort {
            prompt_tokens: 33,
            prompt_pages: 3,
            free: 2,
            total: 2
        }
    );
    kiem_ma(loi, PagedCode::R0120, "R-0120");
    assert_eq!(chup(&pool), truoc, "R-0120 không được đổi trạng thái");
    // prompt 32 cần 2 trang: đủ, được nhận; on_demand không giữ chỗ nên promised = 0
    let h = pool.admit(32, 0).expect("prompt 32 cần 2 trang, còn đủ");
    assert_eq!(pool.seq_promised(h), Some(0));
    assert_eq!(pool.promised_total(), 0);
    audit_ok(&mut pool, "sau R-0120 và admit 32");
}

/// `on_demand`: admit chỉ kiểm trang cho prompt và không giữ chỗ. Hai request prompt
/// 8 (cần 2 trang mỗi cái, P = 2) cùng qua kiểm; prefill của request sau gặp R-0121.
#[test]
fn on_demand_admit_chi_kiem_khong_giu_trang() {
    let cfg = PagedConfig {
        pages: 2,
        page_tokens: 4,
        max_sequences: 2,
        max_pages_per_seq: 4,
        admission: Admission::OnDemand,
    };
    let mut pool = pool_ok(cfg);
    let a = pool.admit(8, 0).expect("a: prompt cần 2 trang, còn 2");
    let b = pool
        .admit(8, 0)
        .expect("b: admit không giữ trang nên vẫn còn 2");
    assert_eq!(pool.free_count(), 2);
    for _ in 0..8 {
        pool.grow(a).expect("prefill của a có đủ trang");
    }
    assert_eq!(pool.free_count(), 0);
    let truoc = chup(&pool);

    let loi = pool.grow(b).expect_err("prefill của b gặp hết trang");
    assert_eq!(
        loi,
        PagedError::GrowShort {
            slot: b.slot(),
            position: 0,
            pages: 0,
            total: 2
        }
    );
    kiem_ma(loi, PagedCode::R0121, "R-0121");
    assert_eq!(chup(&pool), truoc, "R-0121 không được đổi trạng thái");
    assert!(!pool.is_poisoned());
    audit_ok(&mut pool, "sau R-0121 của b");
}

/// `on_demand`: grow không xin được trang thì báo R-0121 và không đổi trạng thái. Bên
/// gọi release sequence đó; trang trả về đỉnh free list và được cấp lại cho sequence khác.
#[test]
fn r0121_grow_short_giu_nguyen_trang_thai_va_phuc_hoi() {
    let cfg = PagedConfig {
        pages: 2,
        page_tokens: 4,
        max_sequences: 2,
        max_pages_per_seq: 4,
        admission: Admission::OnDemand,
    };
    let mut pool = pool_ok(cfg);
    let a = pool.admit(4, 12).expect("a: prompt 4 cần 1 trang, còn 2");
    let b = pool.admit(4, 12).expect("b: prompt 4 cần 1 trang, còn 2");
    for _ in 0..4 {
        pool.grow(a).expect("grow a vị trí 0 đến 3");
    }
    for _ in 0..4 {
        pool.grow(b).expect("grow b vị trí 0 đến 3");
    }
    assert_eq!(pool.free_count(), 0);
    let trang_a = pool.page_table(a).expect("a đang chạy")[0];
    let truoc = chup(&pool);

    // a sang vị trí 4 cần trang mới, hết trang trống
    let loi = pool.grow(a).expect_err("grow a vị trí 4 phải báo R-0121");
    assert_eq!(
        loi,
        PagedError::GrowShort {
            slot: a.slot(),
            position: 4,
            pages: 1,
            total: 2
        }
    );
    kiem_ma(loi, PagedCode::R0121, "R-0121");
    assert_eq!(chup(&pool), truoc, "R-0121 không được đổi trạng thái");
    assert!(!pool.is_poisoned());

    // bên gọi release sequence; trang của a trả về đỉnh free list
    assert_eq!(pool.release(a), Ok(1));
    let kv = pool.grow(b).expect("b lấy lại trang vừa trả");
    assert_eq!((kv.position, kv.offset), (4, 0));
    assert_eq!(kv.page.0 as i32, trang_a);
    audit_ok(&mut pool, "sau khi b lấy lại trang");
}

/// `reserve_max` đã nhận thì không hỏng vì thiếu trang. Prompt 3, cap 4, T = 2: need = 4 = P.
/// Grow đủ 7 token (tới bound) không lỗi và giữ đúng 4 trang. Request prompt = cap = 0 cũng được
/// nhận với need 0.
#[test]
fn reserve_max_request_da_nhan_khong_hong_khi_grow() {
    let cfg = PagedConfig {
        pages: 4,
        page_tokens: 2,
        max_sequences: 2,
        max_pages_per_seq: 4,
        admission: Admission::ReserveMax,
    };
    let mut pool = pool_ok(cfg);
    let h = pool.admit(3, 4).expect("admit (3, 4): need 4 = P");
    assert_eq!(pool.seq_promised(h), Some(4));
    let rong = pool
        .admit(0, 0)
        .expect("admit (0, 0): need 0, vẫn còn chỗ hứa");
    assert_eq!(pool.seq_promised(rong), Some(0));
    assert_eq!(pool.promised_total(), 4);
    for k in 0..7u32 {
        let kv = pool.grow(h).expect("reserve_max không được báo R-0121");
        assert_eq!(kv.position, k);
        audit_ok(&mut pool, "trong grow");
    }
    assert_eq!(pool.seq_pages(h), Some(4));
    assert_eq!(pool.free_count(), 0);
    assert_eq!(pool.release(h), Ok(4));
    assert_eq!(pool.release(rong), Ok(0));
    assert_eq!(pool.promised_total(), 0);
    assert_eq!(pool.free_count(), 4);
    audit_ok(&mut pool, "sau release");
}

/// Release hai lần là X-0240 (`StaleHandle`). Lần thứ hai không trả trang nào,
/// tag, bảng, free list và bộ đếm giữ nguyên, pool nhiễm, và admit sau đó bị `Poisoned`.
#[test]
fn release_hai_lan_la_x0240_va_lam_nhiem_pool() {
    let cfg = PagedConfig {
        pages: 8,
        page_tokens: 4,
        max_sequences: 2,
        max_pages_per_seq: 4,
        admission: Admission::ReserveMax,
    };
    let mut pool = pool_ok(cfg);
    let h = pool.admit(4, 4).expect("admit (4, 4)");
    for _ in 0..5 {
        pool.grow(h).expect("grow không được lỗi");
    }
    assert_eq!(pool.seq_pages(h), Some(2));
    assert_eq!(pool.release(h), Ok(2));
    let sau_lan_1 = chup(&pool);

    let loi = pool.release(h).expect_err("release lần 2 phải lỗi");
    assert!(
        matches!(loi, PagedError::Fault(Fault::StaleHandle { .. })),
        "kỳ vọng StaleHandle, được {loi}"
    );
    kiem_ma(loi, MA_LOI_KE_TOAN, "X-0240");
    assert_eq!(
        chup(&pool),
        sau_lan_1,
        "release lần 2 không được đổi trạng thái"
    );
    assert!(pool.is_poisoned());
    assert!(matches!(
        pool.poison_cause(),
        Some(Fault::StaleHandle { .. })
    ));

    let tu_choi = pool
        .admit(4, 4)
        .expect_err("pool đã nhiễm phải từ chối admit");
    assert_eq!(tu_choi, PagedError::Fault(Fault::Poisoned));
    kiem_ma(tu_choi, MA_LOI_KE_TOAN, "X-0240");
}

/// Handle cũ sau khi slot được cấp cho request mới bị `StaleHandle` (X-0240). Với B = 1,
/// hai handle cùng slot 0 nhưng khác generation. Trạng thái của request mới không đổi.
#[test]
fn handle_cu_sau_khi_slot_duoc_cap_lai_bi_chan() {
    let cfg = PagedConfig {
        pages: 8,
        page_tokens: 4,
        max_sequences: 1,
        max_pages_per_seq: 4,
        admission: Admission::ReserveMax,
    };
    let mut pool = pool_ok(cfg);
    let h1 = pool.admit(4, 4).expect("h1");
    pool.grow(h1).expect("grow h1");
    pool.grow(h1).expect("grow h1");
    assert_eq!(pool.release(h1), Ok(1));

    let h2 = pool.admit(4, 4).expect("h2 dùng lại slot 0");
    assert_eq!(h2.slot(), h1.slot());
    assert_ne!(h2.generation(), h1.generation());
    pool.grow(h2).expect("grow h2");
    let bang_h2 = pool.page_table(h2).expect("h2 đang chạy").to_vec();
    let tags_truoc = pool.tags().to_vec();

    let loi = pool.release(h1).expect_err("handle cũ phải bị chặn");
    assert!(
        matches!(loi, PagedError::Fault(Fault::StaleHandle { .. })),
        "kỳ vọng StaleHandle, được {loi}"
    );
    kiem_ma(loi, MA_LOI_KE_TOAN, "X-0240");
    assert_eq!(
        pool.page_table(h2).expect("h2 vẫn hợp lệ").to_vec(),
        bang_h2
    );
    assert_eq!(pool.tags().to_vec(), tags_truoc);
    assert_eq!(pool.seq_len(h1), None);
    assert!(pool.is_poisoned());
}

/// Handle của pool khác bị `ForeignHandle` (X-0240) trước khi chạm trang nào. Pool B
/// giữ nguyên đếm và tag; pool A vẫn chạy bình thường.
#[test]
fn handle_cua_pool_khac_bi_chan_truoc_khi_cham_trang() {
    let cfg = PagedConfig {
        pages: 8,
        page_tokens: 4,
        max_sequences: 2,
        max_pages_per_seq: 4,
        admission: Admission::ReserveMax,
    };
    let mut pool_a = pool_ok(cfg);
    let mut pool_b = pool_ok(cfg);
    let ha = pool_a.admit(4, 4).expect("admit trên pool A");
    let truoc_b = chup(&pool_b);

    let loi = pool_b
        .release(ha)
        .expect_err("handle của pool A phải bị chặn trên pool B");
    assert!(
        matches!(loi, PagedError::Fault(Fault::ForeignHandle { .. })),
        "kỳ vọng ForeignHandle, được {loi}"
    );
    kiem_ma(loi, MA_LOI_KE_TOAN, "X-0240");
    assert_eq!(chup(&pool_b), truoc_b, "pool B không được chạm trang nào");

    assert!(!pool_a.is_poisoned());
    for _ in 0..5 {
        pool_a.grow(ha).expect("pool A vẫn grow");
    }
    assert_eq!(pool_a.release(ha), Ok(2));
    assert_eq!(pool_a.free_count(), 8);
    audit_ok(&mut pool_a, "pool A sau handle lạ");
}

/// Grow tại vị trí ≥ prompt + cap là X-0240 (`BeyondBound`), và pool nhiễm.
/// prompt 1 + cap 1 = bound 2: hai grow đầu được nhận, grow thứ ba bị chặn.
#[test]
fn grow_qua_bound_la_x0240() {
    let cfg = PagedConfig {
        pages: 4,
        page_tokens: 4,
        max_sequences: 1,
        max_pages_per_seq: 1,
        admission: Admission::ReserveMax,
    };
    let mut pool = pool_ok(cfg);
    let h = pool.admit(1, 1).expect("admit (1, 1): need 1 = M");
    assert_eq!(pool.seq_bound(h), Some(2));
    pool.grow(h).expect("vị trí 0");
    pool.grow(h).expect("vị trí 1");
    let loi = pool.grow(h).expect_err("vị trí 2 ≥ bound 2 phải bị chặn");
    assert_eq!(
        loi,
        PagedError::Fault(Fault::BeyondBound {
            slot: h.slot(),
            len: 2,
            bound: 2
        })
    );
    kiem_ma(loi, MA_LOI_KE_TOAN, "X-0240");
    assert!(pool.is_poisoned());
}

/// Doc của `PagedConfig` và `ConfigField`: P ∈ [1, i32::MAX], T ≥ 1, B ∈ [1, i32::MAX], M ≥ 1.
/// Cấu hình sai là X-0240 (`InvalidConfig`) và pool không được tạo. Mỗi ca chỉ sai một trường.
#[test]
fn cau_hinh_sai_tra_x0240_dung_truong() {
    let nen = PagedConfig {
        pages: 1024,
        page_tokens: 16,
        max_sequences: 8,
        max_pages_per_seq: 128,
        admission: Admission::ReserveMax,
    };
    let ca = [
        (PagedConfig { pages: 0, ..nen }, ConfigField::Pages),
        (
            PagedConfig {
                pages: HAI_MU_31,
                ..nen
            },
            ConfigField::Pages,
        ),
        (
            PagedConfig {
                page_tokens: 0,
                ..nen
            },
            ConfigField::PageTokens,
        ),
        (
            PagedConfig {
                max_sequences: 0,
                ..nen
            },
            ConfigField::MaxSequences,
        ),
        (
            PagedConfig {
                max_sequences: HAI_MU_31,
                ..nen
            },
            ConfigField::MaxSequences,
        ),
        (
            PagedConfig {
                max_pages_per_seq: 0,
                ..nen
            },
            ConfigField::MaxPagesPerSeq,
        ),
    ];
    for (cfg, truong) in ca {
        let loi = loi_cau_hinh(cfg);
        assert_eq!(
            loi,
            PagedError::Fault(Fault::InvalidConfig(truong)),
            "cấu hình {cfg:?}"
        );
        kiem_ma(loi, MA_LOI_KE_TOAN, "X-0240");
    }
}

/// Doc của `PagedConfig.max_pages_per_seq` và `ConfigField::SeqTokens`: M·T ≤ 2^31. Đúng bằng 2^31
/// thì nhận; vượt một đơn vị thì X-0240 (`SeqTokens`).
#[test]
fn cau_hinh_bien_m_nhan_t_bang_2_31() {
    let vua_du_1 = PagedConfig {
        pages: 1,
        page_tokens: HAI_MU_31,
        max_sequences: 1,
        max_pages_per_seq: 1,
        admission: Admission::ReserveMax,
    };
    assert_eq!(pool_ok(vua_du_1).config(), vua_du_1);
    let vuot_1 = PagedConfig {
        page_tokens: HAI_MU_31 + 1,
        ..vua_du_1
    };
    let loi = loi_cau_hinh(vuot_1);
    assert_eq!(
        loi,
        PagedError::Fault(Fault::InvalidConfig(ConfigField::SeqTokens))
    );
    kiem_ma(loi, MA_LOI_KE_TOAN, "X-0240");

    let vua_du_2 = PagedConfig {
        pages: 1,
        page_tokens: 1 << 30,
        max_sequences: 1,
        max_pages_per_seq: 2,
        admission: Admission::ReserveMax,
    };
    assert_eq!(pool_ok(vua_du_2).config(), vua_du_2);
    let vuot_2 = PagedConfig {
        page_tokens: (1 << 30) + 1,
        ..vua_du_2
    };
    let loi = loi_cau_hinh(vuot_2);
    assert_eq!(
        loi,
        PagedError::Fault(Fault::InvalidConfig(ConfigField::SeqTokens))
    );
    kiem_ma(loi, MA_LOI_KE_TOAN, "X-0240");
}

/// Mục của `page_table` của các handle đang chạy đôi một khác
/// nhau và nhỏ hơn P; mục từ số trang trở đi là -1; `block_table` là [B, M] theo hàng; tag của mỗi
/// trang trỏ đúng slot giữ nó; free list không chứa trang đang giữ.
#[test]
fn bang_trang_cac_muc_khong_am_khac_nhau_va_nho_hon_p() {
    let cfg = PagedConfig {
        pages: 16,
        page_tokens: 4,
        max_sequences: 3,
        max_pages_per_seq: 4,
        admission: Admission::ReserveMax,
    };
    let mut pool = pool_ok(cfg);
    let a = pool.admit(8, 4).expect("a: need ceil(12 / 4) = 3");
    let b = pool.admit(4, 4).expect("b: need ceil(8 / 4) = 2");
    let c = pool.admit(0, 8).expect("c: need ceil(8 / 4) = 2");
    for _ in 0..9 {
        pool.grow(a).expect("grow a");
    }
    for _ in 0..5 {
        pool.grow(b).expect("grow b");
    }
    for _ in 0..2 {
        pool.grow(c).expect("grow c");
    }
    audit_ok(&mut pool, "sau grow");

    let m = 4usize;
    let mut da_thay = [false; 16];
    for h in [a, b, c] {
        let so = pool.seq_pages(h).expect("handle đang chạy") as usize;
        let hang = pool.page_table(h).expect("handle đang chạy").to_vec();
        assert_eq!(hang.len(), m);
        for (i, &muc) in hang.iter().enumerate() {
            if i < so {
                assert!(
                    muc >= 0 && (muc as usize) < 16,
                    "mục {i} = {muc} ngoài [0, 16)"
                );
                let pg = muc as usize;
                assert!(!da_thay[pg], "trang {pg} xuất hiện hai lần");
                da_thay[pg] = true;
                assert_eq!(pool.tags()[pg], h.slot(), "tag của trang {pg}");
            } else {
                assert_eq!(muc, PAGE_UNASSIGNED, "mục {i} sau số trang phải là -1");
            }
        }
        let s = h.slot() as usize;
        assert_eq!(
            &pool.block_table()[s * m..(s + 1) * m],
            hang.as_slice(),
            "block_table của hàng {s}"
        );
    }
    assert_eq!(da_thay.iter().filter(|&&x| x).count(), 6);
    assert_eq!(pool.free_count(), 10);
    assert_eq!(pool.free_list().len(), 10);
    assert!(
        pool.free_list().iter().all(|&p| !da_thay[p as usize]),
        "free list chứa trang đang giữ"
    );
    audit_ok(&mut pool, "cuối");
}

/// Bảng mã qua API: mỗi biến thể của `PagedError` có đúng một mã. `code().as_str()` và
/// `to_code()` cùng hiển thị mã đó, và chuỗi hiển thị bắt đầu bằng mã.
#[test]
fn bang_ma_loi_theo_muc_2_9() {
    let cac: [(PagedError, PagedCode, &str); 7] = [
        (
            PagedError::MetadataAlloc {
                array: MetaArray::Tags,
                entries: 1024,
            },
            PagedCode::R0111,
            "R-0111",
        ),
        (
            PagedError::NoSlot { max_sequences: 8 },
            PagedCode::R0122,
            "R-0122",
        ),
        (
            PagedError::ExceedsTable {
                prompt_tokens: 60,
                output_cap: 5,
                need: 5,
                max_pages: 4,
            },
            PagedCode::R0120,
            "R-0120",
        ),
        (
            PagedError::ReserveShort {
                prompt_tokens: 300,
                output_cap: 1536,
                need: 115,
                unreserved: 52,
                total: 512,
            },
            PagedCode::R0120,
            "R-0120",
        ),
        (
            PagedError::PromptShort {
                prompt_tokens: 33,
                prompt_pages: 3,
                free: 2,
                total: 2,
            },
            PagedCode::R0120,
            "R-0120",
        ),
        (
            PagedError::GrowShort {
                slot: 0,
                position: 4,
                pages: 1,
                total: 2,
            },
            PagedCode::R0121,
            "R-0121",
        ),
        (PagedError::Fault(Fault::Poisoned), MA_LOI_KE_TOAN, "X-0240"),
    ];
    for (loi, ma, chuoi) in cac {
        kiem_ma(loi, ma, chuoi);
    }
}

/// Property test cho `reserve_max`: 5·10^5 thao tác ngẫu nhiên, seed cố định. Sau mỗi thao tác
/// `audit()` Ok, trạng thái khớp mô hình đếm, lỗi R không đổi trạng thái, không có X-0240, và
/// `reserve_max` không bao giờ báo R-0121.
#[test]
fn tinh_chat_ngau_nhien_reserve_max() {
    chay_ngau_nhien(SEED_RESERVE_MAX, Admission::ReserveMax);
}

/// Property test cho `on_demand`: 5·10^5 thao tác ngẫu nhiên, seed cố định. GrowShort (R-0121)
/// làm sequence đó release. Các tiêu chí như bản reserve_max.
#[test]
fn tinh_chat_ngau_nhien_on_demand() {
    chay_ngau_nhien(SEED_ON_DEMAND, Admission::OnDemand);
}

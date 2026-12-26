//! Test đơn vị nội bộ của `blas_init.rs`.
//!
//! - Guard `RunningGuard` đưa Running sang FailedTerminal(X-0214) khi thân init panic
//!   hoặc thoát mà chưa ghi trạng thái cuối. Kiểm qua `init_with` trên một `AtomicU32` cục bộ.
//! - Mã hoá và giải mã từ trạng thái với 12 mã, gồm R-0116 (giá trị 12).
//! - `classify_post_warmup` (VmLck của V1 xét trước Δ) và
//!   `blas_thread_count_ok` (kiểm runtime `openblas_get_num_threads() == 1`) — thuần, không cần
//!   mlock thật (máy này memlock 8192 KiB, không CAP_IPC_LOCK) hay đổi build OpenBLAS.
//!
//! Ràng buộc: không gọi `init`, không chạm `STATE`, không đặt panic hook. Các ca panic in thông
//! báo của hook mặc định; libtest thu lại cùng output của ca.

use core::sync::atomic::{AtomicU32, Ordering};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};

use super::*;

/// Báo cáo giả: mọi trường số bằng 0, `VmPair` 0, headroom `Unlimited`.
fn report() -> InitReport {
    let vm = VmPair {
        vmlck_kb: 0,
        vmsize_kb: 0,
        vmdata_kb: 0,
    };
    InitReport {
        overcommit: 0,
        as_cur: 0,
        data_cur: 0,
        checked: vm,
        headroom_as: Headroom::Unlimited,
        headroom_data: Headroom::Unlimited,
        v0: vm,
        v1: vm,
        delta_vmsize_kb: 0,
        delta_vmdata_kb: 0,
    }
}

/// Trạng thái đã giải mã của từ `st`.
fn state_of(st: &AtomicU32) -> InitState {
    decode(st.load(Ordering::Acquire))
}

/// Gọi `init_with` với thân panic, trong `catch_unwind`. Trả `true` nếu panic lan ra bên gọi.
fn panics_through(st: &AtomicU32) -> bool {
    catch_unwind(AssertUnwindSafe(|| {
        init_with(st, || -> Result<InitReport, Fail> { panic!("tiêm") })
    }))
    .is_err()
}

/// Gọi `init_with` với thân trả Ok và bật cờ khi chạy. Trả kết quả và cờ.
fn call_ok(st: &AtomicU32) -> (Result<InitOutcome, InitError>, bool) {
    let ran = Cell::new(false);
    let r = init_with(st, || {
        ran.set(true);
        Ok(report())
    });
    (r, ran.get())
}

/// Thân panic khi đang NotRun. Panic lan ra; trạng thái thành FailedTerminal(X-0214),
/// không kẹt ở Running.
#[test]
fn c1_1_panic_from_not_run_is_terminal_x0214() {
    let st = AtomicU32::new(TAG_NOT_RUN);
    assert!(
        panics_through(&st),
        "panic của thân init phải lan ra bên gọi"
    );
    assert_eq!(state_of(&st), InitState::FailedTerminal(InitCode::X0214));
    assert_eq!(
        st.load(Ordering::Acquire),
        encode_failed(true, InitCode::X0214)
    );
}

/// Gọi lại sau ca thân panic. Trả X-0214 kèm PriorFailure; thân không chạy; trạng thái giữ nguyên.
#[test]
fn c1_2_after_panic_no_rerun() {
    let st = AtomicU32::new(TAG_NOT_RUN);
    assert!(panics_through(&st));
    let (r, ran) = call_ok(&st);
    assert_eq!(
        r,
        Err(InitError {
            code: InitCode::X0214,
            detail: Detail::PriorFailure,
        })
    );
    assert!(!ran, "thân init không được chạy lại sau FailedTerminal");
    assert_eq!(state_of(&st), InitState::FailedTerminal(InitCode::X0214));
}

/// Thân panic khi đang FailedRetryable(R-0113). Trạng thái thành FailedTerminal(X-0214).
#[test]
fn c1_3_panic_from_failed_retryable_is_terminal_x0214() {
    let st = AtomicU32::new(encode_failed(false, InitCode::R0113));
    assert_eq!(state_of(&st), InitState::FailedRetryable(InitCode::R0113));
    assert!(panics_through(&st));
    assert_eq!(state_of(&st), InitState::FailedTerminal(InitCode::X0214));
}

/// Thân trả Ok. Ran(report), trạng thái Ok; gọi lại trả AlreadyOk, thân không chạy.
#[test]
fn c1_4_ok_then_already_ok() {
    let st = AtomicU32::new(TAG_NOT_RUN);
    let (r, ran) = call_ok(&st);
    assert_eq!(r, Ok(InitOutcome::Ran(report())));
    assert!(ran);
    assert_eq!(st.load(Ordering::Acquire), TAG_OK);
    assert_eq!(state_of(&st), InitState::Ok);
    let (r, ran) = call_ok(&st);
    assert_eq!(r, Ok(InitOutcome::AlreadyOk));
    assert!(!ran, "đã Ok thì không chạy thân init");
    assert_eq!(state_of(&st), InitState::Ok);
}

/// Lỗi chạy lại được (R-0116, ProcRead Overcommit errno 24 = EMFILE). Err đúng mã và số
/// liệu; trạng thái FailedRetryable(R-0116); gọi lại thì thân chạy, Ran, trạng thái Ok.
#[test]
fn c1_5_retryable_r0116_then_rerun_ok() {
    let st = AtomicU32::new(TAG_NOT_RUN);
    let detail = Detail::ProcRead {
        file: ProcFile::Overcommit,
        errno: 24,
    };
    let r = init_with(&st, || Err(Fail::retry(InitCode::R0116, detail)));
    assert_eq!(
        r,
        Err(InitError {
            code: InitCode::R0116,
            detail,
        })
    );
    assert_eq!(state_of(&st), InitState::FailedRetryable(InitCode::R0116));
    assert_eq!(
        st.load(Ordering::Acquire),
        encode_failed(false, InitCode::R0116)
    );
    let (r, ran) = call_ok(&st);
    assert_eq!(r, Ok(InitOutcome::Ran(report())));
    assert!(ran, "FailedRetryable thì thân init phải chạy lại");
    assert_eq!(state_of(&st), InitState::Ok);
}

/// Lỗi không chạy lại (X-0213, Buffer). Err đúng mã và số liệu; FailedTerminal(X-0213);
/// gọi lại trả X-0213 kèm PriorFailure, thân không chạy.
#[test]
fn c1_6_terminal_x0213_no_rerun() {
    let st = AtomicU32::new(TAG_NOT_RUN);
    let r = init_with(&st, || Err(Fail::term(InitCode::X0213, Detail::Buffer)));
    assert_eq!(
        r,
        Err(InitError {
            code: InitCode::X0213,
            detail: Detail::Buffer,
        })
    );
    assert_eq!(state_of(&st), InitState::FailedTerminal(InitCode::X0213));
    let (r, ran) = call_ok(&st);
    assert_eq!(
        r,
        Err(InitError {
            code: InitCode::X0213,
            detail: Detail::PriorFailure,
        })
    );
    assert!(!ran);
    assert_eq!(state_of(&st), InitState::FailedTerminal(InitCode::X0213));
}

/// Đang Running (lồng hoặc đồng thời). X-0214 InitRunning; thân không chạy; từ trạng thái
/// vẫn đúng TAG_RUNNING.
#[test]
fn c1_7_running_rejected_state_unchanged() {
    let st = AtomicU32::new(TAG_RUNNING);
    let (r, ran) = call_ok(&st);
    assert_eq!(
        r,
        Err(InitError {
            code: InitCode::X0214,
            detail: Detail::InitRunning,
        })
    );
    assert!(!ran);
    assert_eq!(st.load(Ordering::Acquire), TAG_RUNNING);
}

/// Mã hoá trạng thái. Mọi mã trong `InitCode::ALL` (12 mã) đi trọn vòng qua
/// encode_failed/decode và from_u8; giá trị 1..=12 mỗi giá trị đúng một mã; từ lạ đóng an toàn
/// thành FailedTerminal(X-0214).
#[test]
fn c1_8_state_word_encoding() {
    assert_eq!(InitCode::ALL.len(), 12);
    let mut seen = [false; 13];
    for c in InitCode::ALL {
        assert_eq!(
            decode(encode_failed(false, c)),
            InitState::FailedRetryable(c),
            "{c:?}"
        );
        assert_eq!(
            decode(encode_failed(true, c)),
            InitState::FailedTerminal(c),
            "{c:?}"
        );
        assert_eq!(InitCode::from_u8(c as u8), Some(c), "{c:?}");
        assert_eq!(
            encode_failed(true, c) >> 16,
            0,
            "{c:?}: mã tràn khỏi bit 8-15"
        );
        let v = usize::from(c as u8);
        assert!((1..=12).contains(&v), "{c:?} = {v}");
        assert!(!seen[v], "{c:?}: giá trị {v} trùng mã khác");
        seen[v] = true;
    }
    assert_eq!(InitCode::R0116 as u8, 12);
    assert_eq!(InitCode::from_u8(0), None);
    assert_eq!(InitCode::from_u8(13), None);
    assert_eq!(
        decode(TAG_FAILED_RETRYABLE | (13 << 8)),
        InitState::FailedTerminal(InitCode::X0214)
    );
    assert_eq!(
        decode(TAG_FAILED_TERMINAL),
        InitState::FailedTerminal(InitCode::X0214)
    );
    assert_eq!(decode(5), InitState::FailedTerminal(InitCode::X0214));
    assert_eq!(decode(TAG_NOT_RUN), InitState::NotRun);
    assert_eq!(decode(TAG_RUNNING), InitState::Running);
    assert_eq!(decode(TAG_OK), InitState::Ok);
}

/// Guard trực tiếp. Drop khi chưa `finish` (thoát sớm) đưa Running sang
/// FailedTerminal(X-0214); Drop chỉ CAS từ Running nên không ghi đè trạng thái khác; `finish` ghi
/// trạng thái cuối và Drop sau đó không đổi gì.
#[test]
fn c1_9_running_guard_direct() {
    let st = AtomicU32::new(TAG_RUNNING);
    drop(RunningGuard {
        state: &st,
        done: false,
    });
    assert_eq!(state_of(&st), InitState::FailedTerminal(InitCode::X0214));

    let st = AtomicU32::new(TAG_OK);
    drop(RunningGuard {
        state: &st,
        done: false,
    });
    assert_eq!(st.load(Ordering::Acquire), TAG_OK);

    let retry = encode_failed(false, InitCode::R0113);
    let st = AtomicU32::new(retry);
    drop(RunningGuard {
        state: &st,
        done: false,
    });
    assert_eq!(st.load(Ordering::Acquire), retry);

    let st = AtomicU32::new(TAG_RUNNING);
    RunningGuard {
        state: &st,
        done: false,
    }
    .finish(retry);
    assert_eq!(state_of(&st), InitState::FailedRetryable(InitCode::R0113));
}

/// V1 có VmLck > 0 phải bị từ chối (N-0038) kể cả khi Δ hoàn toàn sạch —
/// snapshot chỉ VmSize/VmData sẽ bỏ sót ca này: `mlockall` xảy ra giữa chuỗi sau lần đọc
/// điều 2(b) không còn đường lọt qua cổng 5(b).
#[test]
fn w1_1_v1_vmlck_positive_fails_even_with_clean_delta() {
    let clean = (Some(DELTA_MIN_KB), Some(DELTA_MIN_KB));
    assert_eq!(
        classify_post_warmup(1, clean.0, clean.1),
        Some(InitCode::N0038),
        "VmLck = 1 kB ở V1 với Δ sạch ở cận dưới vẫn phải hỏng N-0038"
    );
    assert_eq!(
        classify_post_warmup(8192, clean.0, clean.1),
        Some(InitCode::N0038),
        "VmLck = 8192 kB (trần memlock của máy này) ở V1 cũng hỏng N-0038"
    );
}

/// V1 có VmLck = 0 giữ nguyên hành vi từng trường hợp của `classify_delta`
/// (giữ hồi quy: Δ sạch đạt, Δ = 0 hỏng N-0038, Δ vượt cận trên hỏng X-0212, tràn hỏng
/// X-0213) — cổng Δ không được nới hay siết.
#[test]
fn w1_2_v1_vmlck_zero_preserves_classify_delta() {
    assert_eq!(
        classify_post_warmup(0, Some(DELTA_MIN_KB), Some(DELTA_MIN_KB)),
        None
    );
    assert_eq!(
        classify_post_warmup(0, Some(0), Some(0)),
        Some(InitCode::N0038)
    );
    assert_eq!(
        classify_post_warmup(0, Some(DELTA_MAX_KB + 1), Some(DELTA_MIN_KB)),
        Some(InitCode::X0212)
    );
    assert_eq!(
        classify_post_warmup(0, None, Some(DELTA_MIN_KB)),
        Some(InitCode::X0213)
    );
}

/// VmLck ở V1 thắng mọi mã Δ — thứ tự ưu tiên tại cổng 5(b): khóa bộ nhớ
/// xuất hiện giữa chuỗi là bằng chứng vi phạm điều 2(b) trực tiếp hơn bất kỳ Δ nào, kể cả khi
/// Δ tự nó cũng hỏng (0/0, vượt cận, tràn) vẫn báo N-0038 kèm `Detail::VmLck` ở runtime
/// (`check_delta` không đổi mã khi cả hai cùng hỏng, chỉ chọn số liệu mang theo).
#[test]
fn w1_3_v1_vmlck_precedes_bad_delta() {
    assert_eq!(
        classify_post_warmup(4096, Some(0), Some(0)),
        Some(InitCode::N0038)
    );
    assert_eq!(
        classify_post_warmup(u64::MAX, Some(DELTA_MAX_KB + 1), None),
        Some(InitCode::N0038)
    );
}

/// Snapshot giữ VmLck — `.vm()` mang cả ba trường đúng giá trị nguồn, để
/// dữ liệu VmLck của V1 tới được `classify_post_warmup` chứ không bị bỏ ở đường đi.
#[test]
fn w1_4_vm_snapshot_carries_vmlck() {
    let st = ProcStatus {
        threads: 1,
        vmlck_kb: 8192,
        vmsize_kb: 1_048_576,
        vmdata_kb: 524_288,
    };
    assert_eq!(
        st.vm(),
        VmPair {
            vmlck_kb: 8192,
            vmsize_kb: 1_048_576,
            vmdata_kb: 524_288,
        }
    );
}

/// Cổng runtime số luồng OpenBLAS — chỉ đúng 1 mới đạt; 0 và âm (thư viện báo lỗi)
/// không đạt, >1 (build đa luồng lọt qua chuỗi config) không đạt. Đây là hàm thuần đứng sau
/// `check_openblas_threads` trong `imp`, để khẳng định này kiểm được không cần đổi build.
#[test]
fn w1_5_blas_thread_count_only_one_passes() {
    assert!(blas_thread_count_ok(1));
    assert!(!blas_thread_count_ok(0));
    assert!(!blas_thread_count_ok(-1));
    assert!(!blas_thread_count_ok(2));
    assert!(!blas_thread_count_ok(i32::MAX));
}

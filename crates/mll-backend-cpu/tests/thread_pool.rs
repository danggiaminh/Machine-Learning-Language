//! Test tích hợp của thread pool std thuần:
//! `crates/mll-backend-cpu/src/thread_pool.rs`.
//!
//! Kỳ vọng: (a) pool 4 worker, nhiều chunk gửi song song,
//! tổng bằng tổng tuần tự; (b) pool 1 worker đúng kết quả; (c) threads=0
//! không panic và chạy đúng; (d) job panic lan truyền tới caller và pool
//! vẫn dùng được; (e) execute từ worker bị chặn bằng panic rõ ràng; (f) drop
//! pool không treo; (g) song song thật: quan sát được >1 ThreadId khác nhau
//! khi có nhiều job chạy đồng thời (chốt lầy bằng Mutex+Condvar có timeout
//! để test không treo nếu pool vô tình tuần tự hoá).
//!
//! Test chỉ dùng API công khai `mll_backend_cpu::thread_pool::ThreadPool`.
//! Job trong mọi test đều thuần CPU và không chạm OpenBLAS/`blas_init`
//! (ràng buộc ở doc đầu module thread_pool).

use std::any::Any;
use std::collections::HashSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use mll_backend_cpu::thread_pool::ThreadPool;

/// Trích thông điệp panic của một payload `catch_unwind`.
fn panic_message(payload: &(dyn Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_owned()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        String::from("<non-string panic payload>")
    }
}

/// (a) Pool 4 worker: tổng qua nhiều chunk execute song song (từ nhiều
/// luồng caller đồng thời) bằng tổng tuần tự.
#[test]
fn pool4_parallel_chunks_sum_equals_sequential() {
    let pool = Arc::new(ThreadPool::new(4));
    assert_eq!(pool.thread_count(), 4);
    let data: Vec<i64> = (0..1000).collect();
    let expected: i64 = data.iter().sum();
    // 8 luồng caller chia nhau 8 chunk; mỗi luồng sở hữu một bản sao của
    // lát dữ liệu mình (job bắt buộc 'static) và gọi execute chặn đồng bộ.
    let total: i64 = thread::scope(|scope| {
        let mut handles = Vec::new();
        for chunk in data.chunks(125) {
            let owned: Vec<i64> = chunk.to_vec();
            let pool = Arc::clone(&pool);
            handles.push(scope.spawn(move || pool.execute(move || owned.iter().sum::<i64>())));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("caller thread panicked"))
            .sum()
    });
    assert_eq!(total, expected);
}

/// (b) Pool 1 worker: vẫn spawn 1 worker và cho kết quả đúng, kể cả nhiều
/// lần gửi liên tiếp.
#[test]
fn pool1_worker_correct_results() {
    let pool = ThreadPool::new(1);
    assert_eq!(pool.thread_count(), 1);
    assert_eq!(pool.execute(|| 1 + 2), 3);
    assert_eq!(pool.execute(|| String::from("mll")), "mll");
    let sum = pool.execute(|| (0..=100i64).sum::<i64>());
    assert_eq!(sum, 5050);
}

/// (c) threads == 0 dùng mặc định: không panic, thread_count >= 1, chạy đúng.
#[test]
fn zero_threads_uses_default_and_runs() {
    let pool = ThreadPool::new(0);
    assert!(
        pool.thread_count() >= 1,
        "threads=0 phải resolve thành ít nhất 1 worker, got {}",
        pool.thread_count()
    );
    assert_eq!(pool.execute(|| 40 + 2), 42);
}

/// (d) Job panic trên worker: caller nhận panic (payload gốc, qua
/// catch_unwind ở test), và pool vẫn dùng được cho job tiếp theo — worker
/// sống sót vì wrapper catch_unwind trong execute và lưới catch_unwind
/// quanh lời gọi job ở vòng lặp worker.
#[test]
fn job_panic_propagates_and_pool_stays_usable() {
    let pool = ThreadPool::new(2);
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        pool.execute(|| -> i32 { panic!("n59-boom") })
    }));
    let payload = outcome.expect_err("job panic phải lan truyền tới caller dưới dạng panic");
    let message = panic_message(payload.as_ref());
    assert!(
        message.contains("n59-boom"),
        "payload phải giữ thông điệp gốc của job, got: {message:?}"
    );
    // Pool vẫn dùng được ngay sau panic của job.
    assert_eq!(pool.execute(|| 42), 42);
    assert_eq!(pool.execute(|| 1 + 1), 2);
}

/// (e) execute từ chính worker của pool bị chặn: panic tường minh có nêu
/// worker/nested submission, bắt được bằng catch_unwind BÊN TRONG job.
/// Pool vẫn dùng được sau đó.
#[test]
fn execute_from_worker_panics_with_clear_message() {
    let pool = Arc::new(ThreadPool::new(2));
    let inner_pool = Arc::clone(&pool);
    let observed: String = pool.execute(move || {
        let outcome = catch_unwind(AssertUnwindSafe(|| inner_pool.execute(|| 1usize)));
        match outcome {
            Ok(_) => String::from("<no panic>"),
            Err(payload) => panic_message(payload.as_ref()),
        }
    });
    assert!(
        observed.contains("thread_pool") && observed.contains("worker"),
        "thông điệp chặn nested execute phải nêu thread_pool/worker, got: {observed:?}"
    );
    assert_eq!(pool.execute(|| 7), 7);
}

/// (f) Drop pool với nhiều job đã hoàn thành không treo: thực thi tuần tự
/// trong scope, drop tường minh, rồi pool vào scope khác vẫn chạy được
/// (test kết thúc được tức là drop không treo; join ở Drop bảo đảm không
/// thread sống sót).
#[test]
fn drop_after_completed_jobs_does_not_hang() {
    {
        let pool = ThreadPool::new(4);
        for i in 0..16i64 {
            assert_eq!(pool.execute(move || i * 2), i * 2);
        }
        drop(pool);
    }
    let pool = ThreadPool::new(2);
    assert_eq!(pool.execute(|| 5), 5);
}

/// (g) Song song thật: 4 job gửi đồng thời từ 4 luồng caller, mỗi job ghi
/// ThreadId của mình vào tập hợp đồng bộ rồi chốt lầy chờ đủ 4 job cùng đến
/// (Mutex+Condvar với timeout 10 s để test fail thay vì treo nếu pool tuần
/// tự hoá). Một worker không thể tự chạy job thứ hai khi job đầu đang chờ
/// chốt, nên đủ 4 job cùng đến suy ra chúng chạy trên các worker khác nhau;
/// assert quan sát được >1 ThreadId khác nhau (kỳ vọng thực tế: đủ 4).
#[test]
fn jobs_run_on_multiple_distinct_worker_threads() {
    const PARTIES: usize = 4;
    let pool = Arc::new(ThreadPool::new(PARTIES));
    let arrived = Arc::new((Mutex::new(0usize), Condvar::new()));
    let ids = Arc::new(Mutex::new(HashSet::<thread::ThreadId>::new()));

    let results: Vec<bool> = thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..PARTIES {
            let pool = Arc::clone(&pool);
            let arrived = Arc::clone(&arrived);
            let ids = Arc::clone(&ids);
            handles.push(scope.spawn(move || {
                pool.execute(move || {
                    ids.lock().expect("ids lock").insert(thread::current().id());
                    let (lock, cvar) = &*arrived;
                    let mut count = lock.lock().expect("arrived lock");
                    *count += 1;
                    cvar.notify_all();
                    let deadline = Instant::now() + Duration::from_secs(10);
                    while *count < PARTIES {
                        let now = Instant::now();
                        if now >= deadline {
                            break;
                        }
                        let (guard, timeout) = cvar
                            .wait_timeout(count, deadline - now)
                            .expect("arrived condvar");
                        count = guard;
                        if timeout.timed_out() {
                            break;
                        }
                    }
                    *count >= PARTIES
                })
            }));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("caller thread panicked"))
            .collect()
    });

    assert!(
        results.iter().all(|reached| *reached),
        "cả {PARTIES} job phải cùng đến chốt lầy trước timeout (chạy đồng thời), got {results:?}"
    );
    let distinct = ids.lock().expect("ids lock").len();
    assert!(
        distinct > 1,
        "kỳ vọng quan sát được >1 worker thread khác nhau, got {distinct}"
    );
}

// ---------------------------------------------------------------------------------------------
// ThreadPool::execute_batch: gửi cả lô, chờ mọi job,
// trả kết quả theo thứ tự của `jobs`. Chỉ dùng API công khai.
// ---------------------------------------------------------------------------------------------

/// Trả đúng thứ tự: 64 job trả chỉ số của mình. Bốn job chỉ số nhỏ ngủ lâu hơn nên hoàn thành sau.
#[test]
fn execute_batch_tra_ket_qua_dung_thu_tu_64_job() {
    let pool = ThreadPool::new(4);
    let jobs: Vec<_> = (0..64usize)
        .map(|i| {
            move || {
                if i < 4 {
                    thread::sleep(Duration::from_millis(40));
                }
                i
            }
        })
        .collect();
    let got = pool.execute_batch(jobs);
    assert_eq!(
        got,
        (0..64usize).collect::<Vec<_>>(),
        "thứ tự kết quả phải theo chỉ số của jobs"
    );
}

/// Đồng thời thật: hai job hẹn nhau qua kênh. Mỗi job gửi cho job kia rồi chờ tin của job kia
/// tối đa 5 s. Chỉ khi hai job chạy đồng thời trên hai worker thì cả hai mới nhận được.
#[test]
fn execute_batch_chay_dong_thoi_hai_job_hen_nhau() {
    fn rendezvous(
        tx: std::sync::mpsc::Sender<u32>,
        rx: std::sync::mpsc::Receiver<u32>,
    ) -> impl FnOnce() -> bool + Send + 'static {
        move || {
            tx.send(1).expect("gửi tới job kia");
            rx.recv_timeout(Duration::from_secs(5)).is_ok()
        }
    }
    let pool = ThreadPool::new(2);
    let (tx_a, rx_a) = std::sync::mpsc::channel::<u32>();
    let (tx_b, rx_b) = std::sync::mpsc::channel::<u32>();
    let got = pool.execute_batch(vec![rendezvous(tx_b, rx_a), rendezvous(tx_a, rx_b)]);
    assert_eq!(
        got,
        vec![true, true],
        "cả hai job phải nhận được tin của nhau trong 5 s"
    );
}

/// Panic: job 3 và job 5 cùng panic với payload khác nhau. Mọi job còn lại tăng bộ đếm.
/// Phải chờ hết job, rồi panic lại đúng payload của job chỉ số nhỏ nhất (job 3).
/// Sau đó pool vẫn chạy lô mới bình thường.
#[test]
fn execute_batch_panic_tra_payload_job_chi_so_nho_nhat() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let pool = ThreadPool::new(4);
    let counter = Arc::new(AtomicUsize::new(0));
    let make = |i: usize| {
        let counter = Arc::clone(&counter);
        move || {
            if i == 3 {
                panic!("boom-3");
            }
            if i == 5 {
                panic!("boom-5");
            }
            thread::sleep(Duration::from_millis(30));
            counter.fetch_add(1, Ordering::SeqCst);
            i
        }
    };
    let jobs: Vec<_> = (0..8usize).map(make).collect();
    let outcome = catch_unwind(AssertUnwindSafe(|| pool.execute_batch(jobs)));
    let payload = outcome.expect_err("execute_batch phải panic lại khi có job panic");
    let message = panic_message(payload.as_ref());
    assert!(
        message.contains("boom-3"),
        "payload phải là của job 3, got {message:?}"
    );
    assert!(
        !message.contains("boom-5"),
        "không được lấy payload của job 5, got {message:?}"
    );
    assert_eq!(
        counter.load(Ordering::SeqCst),
        6,
        "6 job không panic phải chạy xong trước khi panic lại"
    );
    let again = pool.execute_batch((0..4usize).map(|i| move || i * 10).collect::<Vec<_>>());
    assert_eq!(
        again,
        vec![0, 10, 20, 30],
        "pool phải chạy lô mới bình thường sau panic"
    );
}

/// Lô rỗng trả Vec rỗng.
#[test]
fn execute_batch_rong_tra_vec_rong() {
    let pool = ThreadPool::new(2);
    let got: Vec<u8> = pool.execute_batch(Vec::<fn() -> u8>::new());
    assert!(got.is_empty(), "jobs rỗng phải trả Vec rỗng");
}

/// Pool một worker: 10 job, đủ kết quả đúng thứ tự.
#[test]
fn execute_batch_pool_mot_worker_10_job() {
    let pool = ThreadPool::new(1);
    let jobs: Vec<_> = (0..10u64).map(|i| move || i * i + 1).collect();
    let got = pool.execute_batch(jobs);
    assert_eq!(got, (0..10u64).map(|i| i * i + 1).collect::<Vec<_>>());
}

/// Gọi lồng từ worker: execute_batch bên trong một job của execute phải panic với thông điệp
/// chứa "from a worker thread", và execute bên ngoài lan panic đó về caller.
#[test]
fn execute_batch_goi_tu_worker_panic_lan_ve_caller() {
    let pool = Arc::new(ThreadPool::new(2));
    let inner = Arc::clone(&pool);
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        pool.execute(move || inner.execute_batch(vec![|| 1usize]))
    }));
    let payload = outcome.expect_err("execute_batch từ worker phải panic và lan về caller");
    let message = panic_message(payload.as_ref());
    assert!(
        message.contains("from a worker thread"),
        "thông điệp phải chứa 'from a worker thread', got {message:?}"
    );
    assert_eq!(
        pool.execute(|| 7usize),
        7,
        "pool phải dùng được sau panic lồng"
    );
}

/// Không tạo luồng hệ điều hành mới: 128 job qua hai lô chỉ chạy trên tối đa thread_count() luồng,
/// và không job nào chạy trên luồng gọi.
#[test]
fn execute_batch_khong_tao_luong_moi() {
    let pool = ThreadPool::new(4);
    let caller = thread::current().id();
    let mut seen: HashSet<thread::ThreadId> = HashSet::new();
    for _ in 0..2 {
        let jobs: Vec<_> = (0..64usize).map(|_| || thread::current().id()).collect();
        seen.extend(pool.execute_batch(jobs));
    }
    assert!(
        !seen.contains(&caller),
        "job không được chạy trên luồng gọi"
    );
    assert!(
        seen.len() <= pool.thread_count(),
        "số luồng khác nhau {} vượt số worker {}",
        seen.len(),
        pool.thread_count()
    );
}

/// `try_new` trong điều kiện bình thường cho đủ worker và chạy được việc như `new`. Nhánh
/// không tạo được luồng nào: `thread_limit_falls_back_to_sequential` của mll-cli.
#[test]
fn try_new_gives_a_working_pool() {
    let pool = ThreadPool::try_new(3).expect("tạo được luồng");
    assert_eq!(pool.thread_count(), 3);
    drop(pool);
}

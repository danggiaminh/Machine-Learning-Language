//! Thread pool thuần `std` cho backend CPU.
//!
//! Module này cung cấp runtime song song tối thiểu: `ThreadPool::new`,
//! [`ThreadPool::execute`] (một job, chặn chờ kết quả) và
//! [`ThreadPool::execute_batch`] (cả lô job, chặn tới khi mọi job xong).
//! `crate::dispatch::dispatch_binary_parallel` gửi mọi khoảng của
//! một phép binary bằng một lời gọi `execute_batch`, không tạo luồng nào ngoài
//! worker của pool.
//!
//! # Ràng buộc: pool KHÔNG BAO GIỜ chạm OpenBLAS
//!
//! OpenBLAS được dùng ở chế độ `SINGLE_THREADED` (cổng điều 1 trong
//! `crate::blas_init` đòi nhãn này và `openblas_get_num_threads() == 1`). Chỉ
//! hai luồng được gọi nó:
//!
//! - luồng đã chạy init OpenBLAS (luồng chính; xem doc Safety của các hàm
//!   `dispatch_*_checked` và [`crate::dispatch::require_blas_ready`]), và
//! - worker BLAS riêng `mll-blas-1` do pha 2 của init
//!   ([`crate::blas_init::init_parallel`]) tạo: nó chỉ nhận việc khi luồng kia
//!   đang giữ chốt OpenBLAS của dispatch (vòng ấm của pha 2 và các lời gọi cặp
//!   `matmul_rows_pair`, `matmul_pair_two`).
//!
//! Nhờ vậy không bao giờ có quá hai lời gọi OpenBLAS đồng thời, khớp số vùng
//! đệm mà ngân sách session tính (`crate::blas_init::openblas_regions`).
//!
//! Vì vậy worker của pool này:
//!
//! - KHÔNG BAO GIỜ được gọi kernel OpenBLAS (mọi đường matmul qua cblas), và
//! - KHÔNG BAO GIỜ được gọi bất kỳ hàm nào của `crate::blas_init`
//!   (`init`, `check_ready`, ...) từ worker.
//!
//! Pool chỉ dành cho việc thuần CPU không chạm OpenBLAS (ví dụ
//! chia hàng cho các kernel tự viết không dùng BLAS).
//! Việc bảo đảm job được gửi vào pool không vi phạm ràng buộc trên thuộc
//! trách nhiệm của dispatch, không phải của pool:
//! pool không kiểm tra nội dung job.
//!
//! # Thứ tự khởi tạo (ngoài pool, thuộc trách nhiệm của runtime)
//!
//! `blas_init::init` phải chạy đúng một lần trên luồng
//! chính TRƯỚC khi tạo luồng nào. Do đó pool phải được tạo SAU khi init hoàn
//! tất. Module này không tự gọi `blas_init`; cảnh báo này ghi ở đây để điểm
//! tích hợp không tạo pool trước init.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, PoisonError, mpsc};
use std::thread::{self, JoinHandle, ThreadId};

/// Loại job trong hàng đợi chung: một closure `FnOnce` đã đóng gói việc chạy
/// job của người dùng, bắt panic của nó và chuyển kết quả về cho caller (qua
/// kênh oneshot của [`ThreadPool::execute`], hoặc ô kết quả của lô trong
/// [`ThreadPool::execute_batch`]).
type Job = Box<dyn FnOnce() + Send + 'static>;

/// Payload panic của một job, như `std::thread::Result`.
type Payload = Box<dyn Any + Send + 'static>;

/// Pool các worker thread chia sẻ một hàng đợi `mpsc` chung.
///
/// Tạo pool bằng [`ThreadPool::new`]; gửi việc bằng [`ThreadPool::execute`]
/// (một job, chặn đồng bộ chờ kết quả) hoặc [`ThreadPool::execute_batch`]
/// (cả lô, chặn tới khi mọi job xong). Pool có thể được chia sẻ để gửi việc
/// đồng thời từ nhiều luồng (`ThreadPool` là `Sync`): bọc trong `Arc` để gửi job từ
/// nhiều luồng caller, như mọi pattern `Arc<ThreadPool>` thông thường.
///
/// Xem ràng buộc OpenBLAS ở doc đầu module: không gửi job nào chạm
/// OpenBLAS hay `crate::blas_init` cho pool này.
pub struct ThreadPool {
    /// Sender của hàng đợi chung, trong `Mutex<Option<_>>`.
    ///
    /// Mẫu `std` thường dùng: mỗi lần [`ThreadPool::execute`] clone sender
    /// dưới khóa (rồi gửi ngoài khóa) thay vì giữ khóa trong lúc gửi.
    /// `Option` để `Drop` lấy sender ra và đóng kênh tường minh trước khi
    /// join worker.
    sender: Mutex<Option<mpsc::Sender<Job>>>,
    /// Cờ đóng pool: set ở đầu `Drop` (trước khi đóng kênh và join). Worker
    /// thấy cờ này khi vừa nhận một job chưa chạy sẽ huỷ job đó (xem mục
    /// "Drop semantics" trên [`ThreadPool::execute`]/doc của struct ở `Drop`).
    shutdown: Arc<AtomicBool>,
    /// ThreadId của mọi worker, cố định sau `new`. Dùng để chặn
    /// [`ThreadPool::execute`] và [`ThreadPool::execute_batch`] được gọi từ
    /// chính worker của pool (nested submission): gửi-đồng-bộ-từ-worker có
    /// thể deadlock khi mọi worker đều đang chặn chờ job con. Worker còn sống
    /// suốt đời pool nên ThreadId không bị tái dùng trong lúc pool còn tồn tại.
    worker_ids: Vec<ThreadId>,
    /// Handle của mọi worker; chỉ `Drop` (và `new` khi đang dựng) lấy ra để
    /// join. Bọc `Mutex` để `ThreadPool` là `Sync` (chia sẻ `&self`/`Arc`
    /// cho nhiều luồng caller). Không có đường nào khác chạm vào trường này.
    workers: Mutex<Vec<JoinHandle<()>>>,
    /// Số worker đã spawn (giá trị đã resolve từ tham số của `new`).
    thread_count: usize,
}

impl ThreadPool {
    /// Tạo pool với `threads` worker.
    ///
    /// - `threads == 0`: dùng số luồng mặc định của tiến trình qua
    ///   `std::thread::available_parallelism().unwrap_or(1)`. Lưu ý trung
    ///   thực: `available_parallelism` trả số CPU *khả dụng cho tiến trình
    ///   này* theo cách hiểu của `std` (affinity/cgroup nếu có), không có
    ///   bảo đảm riêng "nhân vật lý" — doc này không hứa hơn số đó.
    /// - `threads == 1`: vẫn spawn đúng 1 worker thật (không chạy inline
    ///   trên luồng caller). Chọn cách spawn đều ở mọi số worker để ngữ
    ///   nghĩa đồng nhất: job luôn chạy trên worker (kể cả khi chỉ có 1),
    ///   và phép chặn nested-submit (gọi `execute` từ worker của chính pool)
    ///   áp dụng nhất quán.
    /// - `threads >= 1`: spawn đúng bấy nhiêu worker.
    ///
    /// Ràng buộc: worker của pool không được gọi kernel OpenBLAS
    /// hay bất kỳ hàm nào của `crate::blas_init` — xem doc đầu module. Tạo
    /// pool sau khi `blas_init::init` đã hoàn tất (runtime gọi init đúng một
    /// lần trên luồng chính trước khi tạo luồng nào).
    ///
    /// # Panics
    ///
    /// Panic nếu hệ thống không spawn được một worker (lỗi của
    /// `std::thread::Builder::spawn`). Trước khi panic, các worker đã spawn
    /// được yêu cầu dừng (kênh đóng) và được join; không để thread sống sót
    /// sau lời gọi `new` thất bại này.
    pub fn new(threads: usize) -> ThreadPool {
        let (pool, count, failed) = ThreadPool::spawn(threads);
        match failed {
            None => pool,
            Some(e) => {
                let i = pool.thread_count;
                drop(pool);
                panic!("thread_pool: failed to spawn worker {i} of {count}: {e}");
            }
        }
    }

    /// Như [`ThreadPool::new`] nhưng khi hệ thống không cho tạo đủ worker (giới hạn số
    /// luồng, thiếu bộ nhớ cho stack) thì dùng số worker đã tạo được; `None` khi không tạo
    /// được worker nào.
    pub fn try_new(threads: usize) -> Option<ThreadPool> {
        let (pool, _, _) = ThreadPool::spawn(threads);
        (pool.thread_count > 0).then_some(pool)
    }

    /// Tạo worker tới khi đủ hoặc gặp lỗi: pool của các worker đã tạo, số worker muốn có,
    /// lỗi đã dừng việc tạo.
    fn spawn(threads: usize) -> (ThreadPool, usize, Option<std::io::Error>) {
        let count = if threads == 0 {
            thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            threads
        };
        let (tx, rx) = mpsc::channel::<Job>();
        let receiver = Arc::new(Mutex::new(rx));
        let shutdown = Arc::new(AtomicBool::new(false));
        let mut workers: Vec<JoinHandle<()>> = Vec::with_capacity(count);
        let mut worker_ids: Vec<ThreadId> = Vec::with_capacity(count);
        let mut failed = None;
        for i in 0..count {
            let rx = Arc::clone(&receiver);
            let sd = Arc::clone(&shutdown);
            let spawned = thread::Builder::new()
                .name(format!("mll-thread-pool-{i}"))
                .spawn(move || worker_loop(rx, sd));
            match spawned {
                Ok(handle) => {
                    worker_ids.push(handle.thread().id());
                    workers.push(handle);
                }
                Err(e) => {
                    failed = Some(e);
                    break;
                }
            }
        }
        let pool = ThreadPool {
            sender: Mutex::new(Some(tx)),
            shutdown,
            thread_count: workers.len(),
            worker_ids,
            workers: Mutex::new(workers),
        };
        (pool, count, failed)
    }

    /// Số worker của pool (giá trị đã resolve; với `new(0)` là số
    /// `available_parallelism` tại thời điểm tạo, tối thiểu 1).
    pub fn thread_count(&self) -> usize {
        self.thread_count
    }

    /// Gửi `job` tới một worker, chặn chờ và trả kết quả của nó.
    ///
    /// Ngữ nghĩa:
    ///
    /// - Job chạy trên một worker (tuỳ `threads == 1` vẫn là worker riêng,
    ///   không inline — xem [`ThreadPool::new`]).
    /// - Hàng đợi là một kênh `mpsc` chung dùng chung của cả pool
    ///   (`Mutex<Sender>`; mẫu clone sender dưới khóa rồi gửi ngoài khóa là
    ///   mẫu `std` thường dùng và được chọn ở đây). Pool KHÔNG hứa thứ tự
    ///   FIFO tuyệt đối của việc thực thi/hoàn thành: các luồng caller đồng
    ///   thời đua nhau trên khóa sender/kênh, và nhiều worker cùng kéo job
    ///   rồi chạy song song nên việc thực thi và hoàn thành có thể lệch thứ
    ///   tự gửi ngay cả khi các message đã vào kênh. Caller không được dựa
    ///   vào thứ tự.
    /// - Panic propagation: nếu `job` panic trên worker, panic được bắt bằng
    ///   `catch_unwind` trong wrapper của job, payload được gửi về caller
    ///   qua kênh kết quả oneshot, và caller gọi `resume_unwind` với
    ///   payload gốc — tức caller nhận đúng panic đó (không nuốt, không
    ///   treo). Worker không chết vì panic của job: wrapper bắt panic trước,
    ///   và vòng lặp của worker cũng bọc `catch_unwind` quanh lời gọi job như
    ///   lưới an toàn, nên worker sống sót và pool dùng tiếp được ngay.
    ///
    /// # Nested submission bị chặn tường minh
    ///
    /// Gọi `execute` từ chính một worker của pool này sẽ panic với thông
    /// điệp `thread_pool: execute called from a worker thread...` (kiểm tra
    /// ThreadId của caller với danh sách worker đã lưu lúc tạo pool), thay vì
    /// âm thầm có nguy cơ deadlock khi pool đã cạn worker. Kiểm tra này chỉ
    /// áp cho chính pool đó: gọi `execute` của một pool KHÁC từ worker của
    /// pool này không bị chặn bởi kiểm tra này (nhưng vẫn có thể deadlock nếu
    /// pool kia cạn — đó là trách nhiệm của caller).
    ///
    /// # Panics
    ///
    /// - Panic của chính `job` (lan truyền, payload giữ nguyên).
    /// - Panic nếu gọi từ worker của chính pool (xem trên).
    /// - Panic nếu kênh công việc đã đóng hoặc kênh kết quả đóng mà không có
    ///   kết quả (pool đang `Drop` huỷ job chưa chạy; trong cách dùng dự kiến
    ///   không xảy ra vì `execute` chặn đồng bộ — xem "Drop semantics").
    ///
    /// # Drop semantics (khi pool bị drop)
    ///
    /// `Drop` set cờ shutdown, đóng kênh công việc và join mọi worker; không
    /// thread nào sống sót sau pool. Job đã được worker lấy và đang chạy thì
    /// được chạy hết (không giết thread giữa chừng). Job còn trong kênh chưa
    /// được worker nào lấy/chạy tại thời điểm `Drop` thì bị HUỶ: worker nhận
    /// job đó sau khi cờ shutdown đã set sẽ drop closure (kèm capture và
    /// sender của kênh kết quả) thay vì chạy nó. Trong cách dùng dự kiến
    /// không có `execute` nào đang chờ tại thời điểm drop vì `execute` chặn
    /// đồng bộ trên cùng luồng sở hữu pool; nếu vẫn có caller đang chờ một
    /// job bị huỷ như vậy, caller đó panic với thông điệp kênh kết quả đóng.
    pub fn execute<F, R>(&self, job: F) -> R
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        if self.is_worker_thread() {
            panic!(
                "thread_pool: execute called from a worker thread of this pool; \
                 nested submission is not supported (would deadlock when the pool is exhausted)"
            );
        }
        // Kênh kết quả oneshot: một cặp mpsc của std dùng một lần, không unsafe.
        let (result_tx, result_rx) = mpsc::channel::<Result<R, Box<dyn Any + Send>>>();
        let wrapped: Job = Box::new(move || {
            let outcome = catch_unwind(AssertUnwindSafe(job));
            // Nếu caller đã không còn chờ (receiver đã drop), gửi lỗi là vô
            // hại và bị bỏ qua; không để việc gửi phá vỡ worker.
            let _ = result_tx.send(outcome);
        });
        let sender_clone = self.job_sender();
        sender_clone
            .send(wrapped)
            .expect("thread_pool: job channel closed before the job was accepted");
        match result_rx.recv() {
            Ok(Ok(value)) => value,
            Ok(Err(payload)) => resume_unwind(payload),
            Err(_) => panic!(
                "thread_pool: job result channel closed without a result \
                 (job was dropped unexecuted during pool shutdown)"
            ),
        }
    }

    /// Gửi cả lô `jobs` vào hàng đợi chung, chặn tới khi MỌI job xong, trả
    /// kết quả đúng thứ tự của `jobs`.
    ///
    /// Ngữ nghĩa:
    ///
    /// - Mọi job chạy trên worker của pool, có thể đồng thời trên nhiều
    ///   worker. Hàm không tạo luồng nào và không chạy job nào trên luồng gọi,
    ///   kể cả khi lô chỉ có một job.
    /// - `jobs` rỗng: trả `Vec` rỗng ngay, không chạm hàng đợi.
    /// - Một hay nhiều job panic: hàm vẫn chờ mọi job khác chạy xong, rồi
    ///   `resume_unwind` đúng payload của job panic có chỉ số nhỏ nhất. Payload
    ///   của các job panic khác và giá trị của các job thành công bị drop trên
    ///   luồng gọi trước khi panic được trao lại. Worker không chết (panic bị
    ///   bắt bằng `catch_unwind` trong wrapper của từng job); pool dùng tiếp
    ///   được ngay.
    /// - Gọi từ chính worker của pool: panic với thông điệp
    ///   `thread_pool: execute_batch called from a worker thread...` trước khi
    ///   gửi job nào, như [`ThreadPool::execute`].
    ///
    /// # Bất biến an toàn (caller `unsafe` được dựa vào)
    ///
    /// Hàm KHÔNG BAO GIỜ trả về hay unwind trước khi mọi job của `jobs` đã kết
    /// thúc, tức một trong hai: lời gọi job đã trả về hoặc đã panic (panic bị
    /// bắt) và mọi giá trị job chụp đã bị drop; hoặc job bị huỷ mà không chạy.
    /// Caller như `crate::dispatch::dispatch_binary_parallel` dựa vào điều
    /// này: job của nó giữ con trỏ thô vào buffer của caller, nên không job nào
    /// được còn chạy khi caller đã trả về.
    ///
    /// Cơ chế:
    ///
    /// - Mỗi job đi cùng một guard. `Drop` của guard ghi kết quả vào ô của job
    ///   rồi giảm bộ đếm `pending` dưới `Mutex` của lô. Guard chỉ bị drop sau
    ///   khi job kết thúc: đường chạy drop guard sau `catch_unwind(job)`; đường
    ///   huỷ drop job trước guard (thứ tự khai báo trường của `BatchJob`).
    /// - Caller chờ trên `Condvar` tới khi `pending == 0` rồi mới đọc kết quả.
    ///   Khoá đó cũng cho quan hệ happens-before: mọi lần job ghi vào buffer
    ///   của caller xảy ra trước khi worker nhả khoá trong guard, nên caller
    ///   thấy đủ các ghi đó khi lấy lại khoá.
    /// - Từ lần gửi job đầu tiên tới khi `pending == 0`, hàm không có lệnh nào
    ///   panic hay return: gửi lỗi chỉ huỷ wrapper của job đó (guard ghi ô là
    ///   "bị huỷ"; panic trong `Drop` của giá trị job chụp bị bắt lại) rồi gửi
    ///   tiếp các job còn lại; cấp phát hỏng thì tiến trình abort, không
    ///   unwind. Các kiểm có thể panic (gọi từ worker, sender đã bị `Drop` lấy)
    ///   đều chạy trước lần gửi đầu tiên, khi chưa job nào chạy.
    ///
    /// Đường job bị huỷ mà không chạy:
    ///
    /// - Pool không thể bị `Drop` khi `&self` còn được mượn, nên trong lúc hàm
    ///   chạy cờ shutdown không bật và sender không bị lấy: job không bị huỷ
    ///   giữa chừng.
    /// - Worker chỉ thoát khi mọi sender đã drop (pool còn giữ sender) và không
    ///   chết vì panic của job, nên phía nhận của kênh còn sống và kênh không
    ///   huỷ message nào.
    /// - Nếu dù vậy một wrapper vẫn bị huỷ (gửi lỗi, hay kênh huỷ message còn
    ///   lại), guard ghi ô đó là "bị huỷ" và giảm `pending`; hàm vẫn chờ đủ mọi
    ///   job khác rồi mới panic với thông điệp
    ///   `thread_pool: execute_batch job {i} of {n} was dropped unexecuted`.
    ///   Job panic thắng job bị huỷ: có job panic thì payload của job panic có
    ///   chỉ số nhỏ nhất được trao lại.
    ///
    /// Chi phí: một `Box` mỗi job, cộng cho cả lô một `Arc` trạng thái, một
    /// `Vec` ô kết quả và một `Vec` kết quả; mỗi job lấy khoá của lô một lần;
    /// caller chỉ được đánh thức một lần, bởi job cuối cùng.
    ///
    /// # Panics
    ///
    /// - Panic của job: payload của job panic có chỉ số nhỏ nhất, giữ nguyên.
    /// - Gọi từ worker của chính pool (xem trên).
    /// - Job bị huỷ mà không chạy (không tới được trong cách dùng hiện hành;
    ///   xem trên).
    pub fn execute_batch<F, R>(&self, jobs: Vec<F>) -> Vec<R>
    where
        F: FnOnce() -> R + Send + 'static,
        R: Send + 'static,
    {
        if self.is_worker_thread() {
            panic!(
                "thread_pool: execute_batch called from a worker thread of this pool; \
                 nested submission is not supported (would deadlock when the pool is exhausted)"
            );
        }
        let total = jobs.len();
        if total == 0 {
            return Vec::new();
        }
        // Lấy sender trước khi gửi job nào: panic ở đây (sender đã bị Drop
        // lấy, không tới được khi còn `&self`) chưa để job nào chạy.
        let sender = self.job_sender();
        let mut slots: Vec<Slot<R>> = Vec::with_capacity(total);
        slots.resize_with(total, || Slot::Pending);
        let batch = Arc::new(Batch {
            state: Mutex::new(BatchState {
                slots,
                pending: total,
            }),
            all_done: Condvar::new(),
        });
        // Từ lần gửi đầu tiên tới khi `pending == 0`: không panic, không return
        // (bất biến an toàn ở doc). Mọi job đều được bọc kèm guard, nên đúng
        // `total` guard bị drop, mỗi guard giảm `pending` đúng một lần.
        for (index, job) in jobs.into_iter().enumerate() {
            let task = BatchJob {
                job,
                guard: SlotGuard {
                    batch: Arc::clone(&batch),
                    index,
                    outcome: None,
                },
            };
            let wrapped: Job = Box::new(move || task.run());
            if let Err(mpsc::SendError(unsent)) = sender.send(wrapped) {
                // Kênh đóng (không tới được khi còn `&self`): huỷ wrapper, guard
                // ghi ô là "bị huỷ" và giảm `pending`; vẫn gửi tiếp. Drop của
                // giá trị job chụp là code người dùng và có thể panic: bắt lại
                // để hàm không unwind khi job gửi trước còn chạy (drop glue vẫn
                // drop guard sau job, nên ô vẫn được ghi).
                let _ = catch_unwind(AssertUnwindSafe(move || drop(unsent)));
            }
        }
        drop(sender);
        let slots = {
            let mut state = batch.state.lock().unwrap_or_else(PoisonError::into_inner);
            while state.pending > 0 {
                state = batch
                    .all_done
                    .wait(state)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            std::mem::take(&mut state.slots)
        };
        collect_batch(slots, total)
    }

    /// Luồng gọi là một worker của chính pool này (ThreadId đã lưu lúc `new`).
    fn is_worker_thread(&self) -> bool {
        self.worker_ids.contains(&thread::current().id())
    }

    /// Bản sao sender của hàng đợi chung: clone dưới khoá, khoá nhả khi hàm trả
    /// về, nên bên gọi gửi ngoài khoá.
    ///
    /// # Panics
    ///
    /// Khi sender đã bị `Drop` lấy (không tới được khi còn `&self`).
    fn job_sender(&self) -> mpsc::Sender<Job> {
        let guard = self
            .sender
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .as_ref()
            .expect("thread_pool: pool is shut down (sender already taken by Drop)")
            .clone()
    }
}

/// Ô kết quả của một job trong lô [`ThreadPool::execute_batch`].
enum Slot<R> {
    /// Chưa có kết quả: job chưa kết thúc và wrapper chưa bị huỷ.
    Pending,
    /// Job chạy xong, trả giá trị.
    Done(R),
    /// Job panic; payload gốc, trao lại cho caller nếu là job panic có chỉ số
    /// nhỏ nhất.
    Panicked(Payload),
    /// Wrapper bị huỷ mà job không chạy.
    Dropped,
}

/// Phần trạng thái của lô nằm dưới khoá.
struct BatchState<R> {
    /// Một ô mỗi job, theo chỉ số trong `jobs`.
    slots: Vec<Slot<R>>,
    /// Số job chưa ghi ô (chưa kết thúc và chưa bị huỷ).
    pending: usize,
}

/// Trạng thái chung của một lô, chia sẻ giữa caller và guard của mọi job.
struct Batch<R> {
    state: Mutex<BatchState<R>>,
    /// Báo caller khi `pending` về 0 (chỉ job cuối cùng báo).
    all_done: Condvar,
}

/// Ghi kết quả của đúng một job khi bị drop, dù job đã chạy xong (bình
/// thường hoặc panic) hay wrapper bị huỷ mà không chạy. `outcome` là `None`
/// nghĩa là job chưa chạy.
struct SlotGuard<R> {
    batch: Arc<Batch<R>>,
    index: usize,
    outcome: Option<Result<R, Payload>>,
}

impl<R> Drop for SlotGuard<R> {
    /// Không panic: khoá bị poison thì vẫn lấy phần bên trong, ô lấy bằng
    /// `get_mut`, bộ đếm giảm bão hoà. Panic ở đây sẽ để `pending` không về 0
    /// và caller chờ mãi.
    fn drop(&mut self) {
        let slot = match self.outcome.take() {
            Some(Ok(value)) => Slot::Done(value),
            Some(Err(payload)) => Slot::Panicked(payload),
            None => Slot::Dropped,
        };
        let last = {
            let mut state = self
                .batch
                .state
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if let Some(cell) = state.slots.get_mut(self.index) {
                // Ô đang là `Pending` (mỗi ô chỉ một guard ghi), drop nó không
                // chạy code nào của người dùng.
                *cell = slot;
            }
            state.pending = state.pending.saturating_sub(1);
            state.pending == 0
        };
        // Báo sau khi nhả khoá. `self.batch` còn giữ `Arc`, nên `Condvar` còn
        // sống dù caller đã thấy `pending == 0` và trả về.
        if last {
            self.batch.all_done.notify_one();
        }
    }
}

/// Một job của lô cùng guard của nó. Trường `job` khai báo TRƯỚC `guard`: khi
/// wrapper bị huỷ mà không chạy, job (và mọi giá trị nó chụp) bị drop trước
/// guard, nên guard chỉ báo xong khi job đã hết.
struct BatchJob<F, R> {
    job: F,
    guard: SlotGuard<R>,
}

impl<F, R> BatchJob<F, R>
where
    F: FnOnce() -> R,
{
    /// Chạy job dưới `catch_unwind`, rồi guard (drop ở cuối hàm) ghi kết quả.
    /// Gọi `job` theo giá trị nên mọi giá trị nó chụp đã bị drop khi
    /// `catch_unwind` trả về.
    fn run(self) {
        let BatchJob { job, mut guard } = self;
        guard.outcome = Some(catch_unwind(AssertUnwindSafe(job)));
    }
}

/// Đọc ô của một lô đã xong (`pending == 0`): trả giá trị theo thứ tự `jobs`;
/// hoặc trao lại payload của job panic có chỉ số nhỏ nhất; hoặc, khi không job
/// nào panic mà có job bị huỷ, panic với chỉ số nhỏ nhất của job bị huỷ. Mọi
/// giá trị và payload khác bị drop trên luồng gọi trước khi panic.
fn collect_batch<R>(slots: Vec<Slot<R>>, total: usize) -> Vec<R> {
    let mut values = Vec::with_capacity(total);
    let mut first_panic: Option<Payload> = None;
    let mut first_dropped: Option<usize> = None;
    for (index, slot) in slots.into_iter().enumerate() {
        match slot {
            Slot::Done(value) => values.push(value),
            Slot::Panicked(payload) => {
                if first_panic.is_none() {
                    first_panic = Some(payload);
                }
            }
            // `Pending` không còn sau `pending == 0`; coi như bị huỷ để không
            // bao giờ trả thiếu phần tử.
            Slot::Pending | Slot::Dropped => {
                if first_dropped.is_none() {
                    first_dropped = Some(index);
                }
            }
        }
    }
    if let Some(payload) = first_panic {
        drop(values);
        resume_unwind(payload);
    }
    if let Some(index) = first_dropped {
        drop(values);
        panic!(
            "thread_pool: execute_batch job {index} of {total} was dropped unexecuted \
             (job channel closed)"
        );
    }
    values
}

impl Drop for ThreadPool {
    /// Đóng kênh, join mọi worker; không để thread sống sót sau pool.
    ///
    /// Thứ tự: set cờ shutdown trước (job chưa chạy bị huỷ), rồi lấy sender
    /// ra khỏi `Mutex<Option<_>>` và drop nó để đóng kênh (worker đang chặn
    /// ở `recv` sẽ nhận lỗi đóng kênh và thoát), cuối cùng join từng worker.
    /// Worker đang chạy job thì chạy hết job rồi mới thoát khi vòng lặp đọc
    /// kênh đã đóng.
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::Release);
        let taken = {
            let mut guard = self
                .sender
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.take()
        };
        drop(taken);
        let mut workers = self
            .workers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for handle in workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Vòng đời của một worker: lặp lại việc nhận job từ receiver dùng chung và
/// chạy job đó, cho tới khi kênh đóng (mọi sender đã drop) thì thoát.
///
/// Receiver được bọc `Arc<Mutex<_>>` vì `mpsc::Receiver` chỉ có một consumer
/// tại một thời điểm theo mẫu std: worker giữ khóa receiver CHỈ trong lúc
/// chặn `recv`, nhả khóa trước khi chạy job để các worker khác nhận job tiếp
/// theo song song. Khi cờ shutdown đã set, job vừa nhận được bị drop thay vì
/// chạy (xem "Drop semantics" ở [`ThreadPool::execute`]).
fn worker_loop(receiver: Arc<Mutex<mpsc::Receiver<Job>>>, shutdown: Arc<AtomicBool>) {
    loop {
        let received = {
            let guard = receiver
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.recv()
        };
        match received {
            Err(_) => break,
            Ok(job) => {
                if shutdown.load(Ordering::Acquire) {
                    drop(job);
                    continue;
                }
                // Wrapper trong execute đã catch_unwind panic của job người
                // dùng và chuyển payload về caller, nên về nguyên tắc lời gọi
                // này không panic. Bọc thêm một lớp catch_unwind ở vòng lặp
                // worker để ngay cả khi wrapper tự nó lỗi bất ngờ, worker vẫn
                // sống sót và tiếp tục nhận job thay vì chết âm thầm (pool sẽ
                // còn thiếu một worker mà không ai biết).
                let _ = catch_unwind(AssertUnwindSafe(job));
            }
        }
    }
}

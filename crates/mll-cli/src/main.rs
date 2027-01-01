//! Trình điều khiển `mll run <file.mll>`.
//!
//! Driver hạ khai báo tensor có shape cố định (tới hai chiều; 0-D và 1-D ở
//! các vai trò nêu dưới), cổng có cận và các câu một op: `tên = a @ b`,
//! elementwise `a + b` / `a - b` / `a * b` / `a / b`, so sánh `a == b` /
//! `a < b` và lời gọi op dạng hàm (`lower_call`; `topk` trả cặp). Báo cáo in
//! matmul bằng `@`, op dạng hàm in đúng lời gọi. `@` luôn là matmul và đòi
//! `a.cols == b.rows`, lệch là U-0203; `*`/`+`/`-`/`/` luôn elementwise,
//! broadcast theo NumPy, shape không broadcast được là U-0203. Dạng chưa hạ
//! được dừng bằng đúng một thông báo có tiền tố kèm trace giải phóng vùng đúng
//! thứ tự `scratch`, `step`, `request`, `session`.
//!Lỗi đã có mã đăng ký đi qua `codes::lookup` lấy phase và
//! trục trách nhiệm theo tiền tố; lỗi nội bộ của driver chưa có mã riêng
//! dùng ICE-0502 qua `DriverFailure::unregistered`, không
//! mượn mã sai nghĩa.
//!
//! Cổng kiểm trước khi hạ: `run_program` gọi `mll_core::check::check_program`
//! giữa parse và lowering. Luật ngôn ngữ (dtype U-0201, shape U-0203, tên
//! U-0205, quyền vùng nhớ theo pha U-0302 gồm `backward`/`save_checkpoint`
//! trong infer và ghi lên tensor khai báo không initializer, thiếu
//! `can_fail: true` U-0303) do cổng báo. Lowering chỉ còn báo giới hạn của
//! driver (N-0043: chỉ 2-D cố định, dtype theo từng op, literal hằng, ...);
//! các kiểm shape/dtype còn giữ ở lowering là hàng rào cho lời gọi C khớp
//! đúng binding. Field `can_fail` không kiểu được nhận và bỏ qua trong
//! `train` và `infer`; `epochs` của khối train là cấu hình (xem dưới),
//! `batch` vẫn bị từ chối.
//!
//! Cấu hình khối (`memory:`, `optimizer:`) đọc từ `mll_core::schema::resolve`,
//! đã kiểm ở cổng (U-0206). Không có `memory:` thì kế hoạch dùng cấu hình
//! mặc định của driver (ngân sách 1 GiB, căn 64, không autocast). Có
//! `memory:` thì các trường của nó vào `PlanConfig` (xem
//! `plan_config_for`); riêng `autocast` chỉ áp cho matmul của khối khai nó
//! (`PlanConfig.autocast_ops`), không sang khối khác. Giới hạn của driver là
//! N-0043: tối đa một khối có `memory:` mỗi chương trình, `debug_poison:
//! true` chưa được thi hành, `InferMemory` phải khớp pool cố định của driver
//! (`driver_paged_config`).
//! Ngân sách tính cả arena grad và workspace của chuỗi backward khi chương
//! trình có `backward(loss)`.
//!
//! Huấn luyện (`train.rs`): `optimizer: Adam | AdamW` của khối train
//! cần `backward(loss)` trong cùng khối (thiếu là N-0043) và chạy `epochs`
//! bước (thiếu là 1) forward, backward, update trên cùng dữ liệu đã nạp;
//! `epochs` lớn hơn 1 mà khối khai nó không có optimizer là N-0043, cũng như
//! dataset tok W > 1 batch mà khối có optimizer không tự định nghĩa cả `input`
//! lẫn `target` nó điền. Ngân sách tính thêm m, v của từng tham số
//! (`optimizer_state_bytes`). Báo cáo: mỗi bước một dòng `step k: loss = ...`
//! (thêm `step k: update skipped: non-finite gradients` khi bỏ bước), rồi
//! snapshot forward của bước cuối, dòng `grad` đã unscale và dòng
//! `param <tên>: [...]` sau cập nhật. Không có optimizer thì báo cáo như trước.
//!
//! Hạng ngữ nghĩa: embedding với idx 2-D `[r, c]` cho `[r, c, D]` nhưng
//! driver lưu `[r, c·D]`; embedding với idx vô hướng (đích `argmax` tên mới) cho `[D]`
//! nhưng driver lưu `[1, D]` (checkpoint vẫn ghi `[D]`); `sample` cho vector
//! `[n]` nhưng top_k khác 1 lưu `[n, 1]` (top_k = 1 lưu đúng shape, xem dưới).
//! Vòng hạ theo dõi hạng này ([`SemRank`], [`track_semantic_ranks`]) và từ chối
//! N-0043 chỗ shape lưu cho kết quả khác NumPy ([`reject_rank_mismatch`]):
//! ghép cặp broadcast (`+ - * / == <`, minimum, maximum, masked_fill, axpy),
//! op theo chiều cuối và `@` (embedding nhiều cột: `flattened embedding`),
//! dense_attention có k, v nhiều hàng (hay q nhiều hàng khi mặt nạ causal che
//! khóa), idx hạng 3, và tên đổi hạng giữa các bước decode. Reduce, argmax,
//! copy, cast, scale và unary chạy trên dạng lưu.
//!
//! Tensor 1-D: khai báo `i64[n]`/`i32[n]` (hay đích `sample` top_k = 1) chỉ dùng
//! được làm `idx` của embedding (đích 2-D `[n, D]`, không phẳng), `target` của
//! `cross_entropy`, token của `append` và tensor input/target nạp từ tok; op
//! khác đọc tensor 1-D, hay tensor số thực 1-D, là N-0043. `l = cross_entropy(logits, target)` hạ
//! với logits f32 `[n, C]`, target i64 `[n]`, đích f32 0-D; target không nạp
//! từ tok điền `flat % C` như idx của embedding.
//!
//! Backward: Expr-statement `backward(loss)` với đúng
//! một đối số tên thuần đã khai báo (tối đa một lệnh mỗi chương trình)
//! được ghi nhận ở lowering; sau forward thành công, driver dựng chuỗi
//! backward trên op của riêng khối chứa lệnh (`decode::segment`) qua
//! `build_backward_for_step_typed` + `run_backward_chain` với seed ở phần tử
//! đầu của loss và in dòng `grad <tên>: [...]` cho mỗi tensor của graph trừ
//! loss và trừ tensor chỉ là toán hạng phụ không nhận đóng góp (idx, mask,
//! cos, sin). Loss không do phép nào của khối sinh ra (input, tham số, hằng)
//! là N-0042. Dạng gán `tên = backward(x)` giữ nguyên hành vi chối không hạ
//! của đường Assign. Seed là `loss_scale.unwrap_or(1.0)`:
//! `loss_scale` là trường đã áp mặc định của `memory: TrainMemory { ... }`
//! (mặc định 1.0) của chính khối đó, được chép vào `PlanConfig.loss_scale`;
//! khối đó không khai `memory:` thì seed 1.0.
//!
//! Checkpoint: Expr-statement
//! `save_checkpoint("path"[, tên...][, every: N])` / `load_checkpoint("path"[, tên...])`
//! với đối số đầu là Str literal, tối đa một lệnh mỗi loại; đường dẫn tương
//! đối tính theo thư mục file `.mll` như tok loader. Load chạy sau vòng
//! fill mẫu/tok nhưng trước runner qua `select_matching` với expected là
//! các tên trong danh sách, hoặc khi không có danh sách là mọi tensor của khối
//! chứa lệnh trong bảng shapes tại prepare (gồm cả đích do lowering tự chèn;
//! khối không có tensor nào là N-0043); save chạy sau
//! forward (và backward hoặc bước cuối của vòng huấn luyện) qua
//! `write_checkpoint` nguyên tử của core, cùng quy tắc chọn tên. Có
//! optimizer thì state `optim.*` của tham số được chọn đi kèm (`train.rs`);
//! số tensor trong dòng báo cáo gồm cả chúng. Báo cáo in
//! `checkpoint loaded (<path>, <n> tensors)` ngay sau dòng input
//! sample và `checkpoint saved (<path>, <n> tensors)` ở cuối báo cáo. Khối
//! đứng sau khối lưu mà nạp đúng file đó là N-0043, vì mọi lần nạp chạy trước
//! khối đầu tiên còn lần lưu chạy sau khối cuối.
//!
//! Vòng decode (`decode.rs`): khối `infer` chứa một
//! `sequence s from <cổng input>` có cổng `i64` một chiều có cận
//! (`input prompt: i64[seq <= B]`, `output tokens: i64[gen <= B]`) và thân
//! sequence đúng một `repeat N times` (`N` không vượt sức chứa output, U-0304).
//! Thân `repeat` gồm câu gán hạ bằng chính vòng hạ của khối (xem
//! `decode_block`; danh sách câu phẳng: câu đỉnh khối rồi câu gán của thân ở
//! chỗ của `sequence`), rồi đúng một `<output>.append(keep next)` và tối đa
//! một `stop when next == <Int>`. `next` là đích i64 một phần tử của
//! `argmax(...)` hay `sample(...)` trong thân. `s.last` (i64 `[1]`) là tensor
//! nội bộ `s.last` của plan: bước 0 là token cuối của prompt, sau đó là token
//! vừa append. Prompt đọc từ `--input <cổng>=<file.tok>` (đường dẫn theo thư
//! mục hiện hành) ở lowering; thiếu cờ khi chương trình đọc `s.last`, prompt
//! rỗng hay dài hơn cận là D-0401, file hỏng là D-0405. Chỉ thân `repeat` chạy
//! mỗi bước; câu trước và sau `sequence` cùng các khối khác chạy đúng một lần.
//! Tên có trước vòng và được gán lại trong thân mang giá trị sang bước sau, sau
//! vòng giữ giá trị của bước cuối. `sample` trong thân ở bước t dùng seed
//! `SEED + t * 0x9E3779B97F4A7C15`. `sample` ở đỉnh khối và `paged_*` trong khối
//! là N-0043. `s.pos` (i64 `[1]`) là vị trí của `s.last`, tính từ 0. Thân sequence
//! khai được `kv: KvCache { heads, head_dim, max_tokens }` trước `repeat`
//! (`kv_cache.rs`). Có `KvCache`, hay thân mang giá trị từ bước này sang bước
//! sau, thì thân chạy cho mọi token của prompt trước token cuối (không append,
//! không xét `stop when`), rồi mới sinh; với `KvCache`, lượt này chạy theo khối
//! nhiều token khi được (`prefill.rs`). Có `KvCache` thì báo cáo thêm dòng
//! `<seq>: prompt P tokens, cache N/M tokens` ngay trước dòng output. Báo cáo:
//! dòng `<cổng input>: [...]` khi prompt được đọc, snapshot (đoạn trước vòng,
//! bước cuối của thân, đoạn sau), rồi `<output>: [...]` ở cuối. Khối infer không có `sequence` giữ đường hạ cũ.
//!
//! `sample(logits, T, 1, SEED)` (top_k = 1) là greedy ở mọi nơi: prepare chạy
//! argmax trên logits một hàng thay cho kernel sample, đích `logits.shape[:-1]`
//! (`[1]`; vô hướng khi logits là vector; tên đã có một phần tử i64 giữ hạng
//! của nó, với mọi top_k), `T` vẫn phải hợp lệ như với sample,
//! dòng báo cáo giữ lời gọi nguồn; logits nhiều hàng với top_k = 1 là N-0043.
//!
//! Ép kiểu hạ được `tên = cast(x, dtype)` với đúng hai đối số,
//! nguồn là tên tensor đã khai báo thuần và đích không đổi shape; dtype
//! nguồn/đích thuộc `f32|bf16|f16|i32|bool`. Chỉ tensor `f32`
//! mới được điền mẫu tất định ở execute: tensor khai báo `bf16`/`f16`/
//! `i32`/`bool` giữ nguyên 0 cho tới khi một phép cast ghi vào (nên cast
//! từ chuỗi bắt đầu bằng `f32` mới cho giá trị mẫu, còn cast trực tiếp từ
//! input phi-`f32` đã khai báo cho ra 0 ở phiên bản này).
//!
//! Hạn chế v1 của phép so sánh: toán hạng luôn là `f32` thuần tên;
//! `==`/`<` ra `bool` (1 byte/phần tử), `minimum`/`maximum` ra `f32`.
//! Planner hỗ trợ broadcast, nhưng binding của CLI là theo tensor toàn
//! cục (`stride` phải khớp mọi lần dùng), nên lần dùng broadcast cần
//! stride `0` trên chiều 1 sẽ xung đột với lần dùng liền kề của cùng
//! tensor đó. Để tránh xung đột binding, lowering ở CLI hiện đòi hai
//! toán hạng so sánh phải cùng shape đúng bằng nhau; mọi chương trình
//! cần broadcast đang bị từ chối tường minh ở lowering.
//!
//! Thứ tự ở mức nền hiện có: (`MLL_KERNEL_PATH` và `MLL_THREADS` đọc
//! ở `prepare_plan`, `MLL_THREADS` ngay đầu hàm và đặt trần luồng của executor
//! matmul trước khi nó khởi tạo) -> biên dịch tối thiểu
//! (parse/lower, lập kế hoạch `plan_step`, kiểm độc lập `verify_step`,
//! ngân sách khai báo trên khối thật) -> `blas_init::init` đúng một lần
//! trên luồng chính -> `open_session` query đúng một lần trên
//! ngân sách thật cộng overhead OpenBLAS 131072 KiB (M-8), callback giữ
//! arena step thật -> chạy runner theo offset. Pool metadata tạo sau
//! `open_session` (đã tính vào ngân sách).
//!
//! Dữ liệu đầu vào: khi khối train tham chiếu một `dataset` đã khai báo
//! với `format: "tok"`, tensor `i64` 2-D
//! trùng tên field `input`/`target` được nạp từ file qua
//! `mll_core::data::read_tok` (input = tok[0..n-1], target = tok[1..n];
//! file dài hơn thì chia W khối, xem mục Bổ sung dưới; không shuffle); mọi
//! tensor đầu vào còn lại được điền mẫu tất định theo vị trí và ghi rõ trong
//! đầu ra.
//! Dataset đã khai báo nhưng không được train block nào tham chiếu bị
//! bỏ qua như hành vi cũ, để chương trình hiện hành không vỡ.
//! Riêng tensor embedding idx không nạp từ tok được điền `flat % V`
//! (V = số hàng weight của lời gọi embedding đầu tiên dùng nó) để chỉ
//! số luôn hợp lệ trong bảng.
//!
//! X-0230/X-0240: dừng cả session, không in output; in thêm dump
//! bảng trang/tags/free list đọc qua [`PagedPool`]. Cờ `--inject-fault`
//! (`release-twice`, `alias-ws`, `kernel-error`, `update-error`) chỉ phục
//! vụ test tiêm lỗi, không phải đường dùng thật; cờ và mã tiêm lỗi chỉ có
//! trong binary khi build với feature Cargo `fault-injection` (mặc định tắt).
//!
//! Bổ sung (thay các đoạn trên khi khác):
//! - Lỗi cú pháp in `parse error at line L, column C (byte B): ...`.
//! - Khởi tạo trọng số `w: f32[..] = normal(std, seed) | uniform(limit, seed)
//!   | zeros() | ones()` ở khối train là tham số như field không initializer
//!   (thuật toán ở [`fill_weight_init`]); checkpoint nạp vẫn thắng.
//! - `input x: T` ở khối train khai dữ liệu: optimizer không bao giờ sửa nó, và
//!   gán vào nó là U-0302. Vòng huấn luyện in `trained parameters: ...` ra
//!   stderr trước bước đầu, rồi in dòng `step k` ra stdout ngay khi bước xong.
//! - `save_checkpoint` kiểm đường dẫn ghi được (D-0406) trước khi chạy. `every: N`
//!   lưu thêm sau mỗi N bước huấn luyện, đè lên cùng file (xem `train.rs`).
//! - Dataset tok: `tokens - 1 = W × numel(input)`, W >= 1; W > 1 cần
//!   optimizer, vòng huấn luyện chạy `epochs × W` bước, bước tuyệt đối s dùng
//!   khối s mod W; dòng input sample thêm `, W batches` khi W > 1. Kiểu field
//!   dataset một chiều (`seq <= N`) áp cho độ dài một hàng, hai chiều là (số
//!   hàng, độ dài hàng), chiều cố định phải khớp đúng (D-0401), quá hai chiều
//!   là N-0043; input và target cùng shape (U-0203); dưới 2 token là D-0401;
//!   field dataset lạ bị chối nêu tên.
//! - `load_checkpoint` có danh sách tên đi được với dataset khi không tên nào
//!   là tensor do dataset điền. Dạng không tên chỉ bắt buộc tensor được đọc
//!   trước lần ghi đầu (hoặc không bao giờ bị ghi); tensor do chương trình tính
//!   nạp khi có trong file. Danh sách tên của checkpoint nhận tensor 1-D.
//!   Dạng không tên của cả load lẫn save bỏ `s.last` và hai cổng của vòng
//!   decode.
//! - Mỗi khối `train`/`infer` là một phạm vi tên (`block_names.rs`): tên được
//!   nhiều khối định nghĩa là biến riêng của từng khối; tên trong file
//!   checkpoint là tên hiển thị, dạng không tên chỉ lấy tensor của khối chứa
//!   lệnh.
//! - Vòng decode chối op đọc thẳng cổng input. `--input` khi không op nào đọc
//!   `s.last` không bị chối: prompt bị bỏ qua (không đọc file), chạy thành
//!   công thì in một dòng `warning: --input <cổng>=... is ignored: ...` ra
//!   stderr.
//! - Ô arena driver ghi ngoài op (input điền mẫu, tensor nạp, tok, khởi tạo,
//!   `s.last`, ô mang sang) sống từ op 0, để bản copy autocast không đè nó.
//! - Mọi paged op của chương trình dùng cùng `page_tokens`, `h_kv`, D (một
//!   pool KV). Pool đủ một trang cho mỗi mục của mỗi `block_table` có giá trị
//!   thật, làm tròn lên 4096 byte; P là số trang nguyên trong đó (như runner
//!   chia), mục bảng ngoài [0, P) là D-0401. Bảng không nạp: chỉ khối 0
//!   trỏ trang 0, mục còn lại là -1; chỉ vừa `page_tokens` token và không đi
//!   cùng bảng khác tên (N-0043). `MLL_E_PAGE` lúc chạy không là X-0240 mà là
//!   N-0043 (bảng không nạp) hoặc D-0401.
//! - Trang mà `paged_kv_write` ghi chỉ được có một mục trong bảng của nó (mục
//!   chưa gán là -1), không thì kernel chối và driver báo D-0401.
//! - Hai bảng trang khác nhau cùng được `paged_kv_write` ghi không được dùng chung
//!   trang (pool là của cả chương trình): driver kiểm sau mỗi lời ghi và báo D-0401
//!   (`execute::PageOwners`). Bảng chỉ `paged_attention` đọc
//!   được trỏ trang của bảng khác.

use mll_backend_cpu::blas_init::{self, WarmupBuffer};
use mll_backend_cpu::codegen::CodegenMode;
use mll_backend_cpu::dispatch::{
    DispatchError, TensorBinding, backward_chain_workspace, open_session, run_backward_chain,
    run_step_scratch_bytes,
};
use mll_backend_cpu::mem_query::CpuMemoryQuery;
use mll_backend_cpu::paged_pool::PAGE_BYTES;
#[cfg(feature = "fault-injection")]
use mll_backend_cpu::paged_pool::PoolMemory;
use mll_core::ast::{ExprKind, Item, Stmt};
use mll_core::autodiff::{BackwardGraph, Graph};
use mll_core::checkpoint::{CheckpointError, CheckpointView};
use mll_core::codes;
use mll_core::diag::{Diagnostic, Phase, Prefix};
use mll_core::dtype::DType;
use mll_core::lexer::Span;
use mll_core::paged::{Admission, PagedConfig, PagedPool};
use mll_core::plan::{
    BinaryOpKind, CompareOpKind, KernelPath, NormKind, PlanConfig, ReduceKind, RegionBlocks,
    ScaleAxpyKind, StepPlan, UnaryOpKind, build_backward_for_step_typed,
};
use mll_core::schema::{BlockConfig, MemoryCfg, OptimizerCfg};
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

mod arena;
mod block_names;
mod decode;
mod execute;
mod fmt1;
mod index_error;
mod kv_cache;
mod lower;
mod prefill;
mod prepare;
mod train;
mod versions;

/// Lỗi tiêm để kiểm chứng, chỉ kích hoạt qua `--inject-fault`.
#[cfg(feature = "fault-injection")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InjectFault {
    /// Release hai lần trên `PagedPool` thật (X-0240).
    ReleaseTwice,
    /// `ws` map cùng byte vật lý với `kv_cache` qua memfd (X-0230).
    AliasWs,
    /// Giả lập kernel trả lỗi giữa bước bằng cách truyền `ws` lệch căn qua
    /// dispatcher thật (lỗi dừng bước, vẫn trả vùng đúng thứ tự).
    KernelError,
    /// Kernel AdamW thật trả lỗi giữa pha update của bước đầu (xem
    /// `train::run`): không ghi checkpoint, giữ chẩn đoán gốc. Chỉ hợp lệ
    /// khi khối train có `optimizer:`.
    UpdateError,
}

/// Một lỗi dừng session: đã mang diagnostic đầy đủ, driver in đúng một lần.
#[derive(Debug)]
struct DriverFailure {
    diagnostic: Diagnostic,
    stops_session: bool,
}

impl DriverFailure {
    /// Đường tạo chẩn đoán duy nhất cho lỗi driver tự phát: phase tra
    /// `codes::lookup(code)`, responsibility suy từ tiền tố
    /// (`Prefix::responsibility`). Không gán cứng Hardware/Runtime;
    /// mã không có trong REGISTERED là lỗi lập trình của driver.
    fn new(code: mll_core::diag::Code, headline: impl Into<String>, stops: bool) -> Self {
        let phase = codes::lookup(code)
            .map(|r| r.phase)
            .unwrap_or_else(|| panic!("driver diagnostic code {code} is not registered"));
        DriverFailure {
            diagnostic: Diagnostic::new(
                code,
                code.prefix().responsibility(),
                phase,
                headline.into(),
            ),
            stops_session: stops,
        }
    }

    /// Lỗi nội bộ của driver lúc chạy, không có mã riêng: ICE-0502 (pha
    /// compile, trách nhiệm COMPILER); không mượn N-0032 của tính năng bộ nhớ.
    fn unregistered(headline: impl Into<String>, stops: bool) -> Self {
        DriverFailure::new(codes::consts::ICE_0502, headline, stops)
    }

    /// Lỗi của planner: không dựng được backward (op chưa có đạo hàm, loss không do
    /// phép nào sinh ra) là N-0042, còn lại là lời gọi mà planner không nhận
    /// (N-0043).
    fn planner(e: &mll_core::plan::PlannerError) -> Self {
        use mll_core::plan::PlannerError;
        let code = match e {
            PlannerError::UnsupportedBackwardOp { .. } | PlannerError::LossNotComputed { .. } => {
                codes::consts::N_0042
            }
            _ => codes::consts::N_0043,
        };
        DriverFailure::new(code, format!("planner failed: {e}"), false)
    }
}

/// Gắn vị trí trong nguồn vào lỗi, dạng trường `span` "dòng:cột" như lỗi kiểu.
trait At {
    /// Lỗi đã có vị trí thì giữ nguyên, nên nơi biết vị trí hẹp nhất gắn trước. Chỉ
    /// mã U và N: lỗi dữ liệu, tài nguyên hay nội bộ không nằm ở một dòng nào.
    fn at(self, span: impl Into<Option<Span>>) -> Self;
}

impl At for DriverFailure {
    fn at(mut self, span: impl Into<Option<Span>>) -> Self {
        let of_source = matches!(self.diagnostic.code().prefix(), Prefix::U | Prefix::N);
        let placed = self
            .diagnostic
            .fields()
            .iter()
            .any(|(name, _)| name == "span");
        if let Some(span) = span.into()
            && of_source
            && !placed
        {
            let position = format!("{}:{}", span.line, span.col);
            self.diagnostic = self.diagnostic.with_field("span", position);
        }
        self
    }
}

impl<T> At for Result<T, DriverFailure> {
    fn at(self, span: impl Into<Option<Span>>) -> Self {
        self.map_err(|e| e.at(span))
    }
}

/// Tensor cố định đã khai báo trong nguồn: hai chiều (`ndim == 2`), một
/// chiều (`ndim == 1`, `[n]` mã hoá `rows = n`, `cols = 1`, binding kernel
/// là ndim 1) hoặc scalar (`ndim == 0`, `rows == cols == 1` mã hóa cỡ `1`;
/// TensorSpec `rows*cols*elem` đúng cho scalar, binding kernel là ndim 0).
#[derive(Debug, Clone)]
struct DeclaredTensor {
    rows: u64,
    cols: u64,
    dtype: DType,
    ndim: u8,
}

/// Hạng ngữ nghĩa của một tensor khi shape driver lưu không nói đúng nó.
/// Tên không có trong bảng hạng mang đúng hạng của [`DeclaredTensor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SemRank {
    /// Embedding với idx 2-D `[r, c]`: ngữ nghĩa `[r, c, D]`, lưu `[r, c·D]`
    /// (kể cả `c == 1`).
    Stacked { c: u64, d: u64 },
    /// Kết quả `sample` (và giá trị tính từ nó): vector `[n]`; top_k khác 1 thì
    /// lưu `[n, 1]`, top_k = 1 thì lưu đúng `[1]`.
    Vector,
    /// Embedding với idx vô hướng (và giá trị tính từ nó): vector `[n]` như
    /// typeck, lưu `[1, n]`. Mọi phép coi nó như ma trận một hàng; chỉ
    /// checkpoint mang shape `[n]`.
    Row,
}

/// Một lần nạp tok đã phân giải ở lowering: file
/// `.tok` của một dataset được train block tham chiếu, kèm tên tensor
/// phải điền (`input` = tok[..n-1], `target` = tok[1..n], thứ tự
/// hàng-chính). `source` giữ nguyên văn literal trong dataset để báo
/// cáo in đúng đường dẫn như đã khai báo.
#[derive(Debug, Clone)]
struct TokLoad {
    /// Vị trí khai báo dataset trong nguồn.
    span: Span,
    source: String,
    tokens: Vec<i64>,
    input_name: String,
    target_name: String,
    /// numel của `input` (bằng của `target`, cùng shape): cỡ một khối.
    numel: u64,
    /// Số khối W = (tokens-1) / numel, W >= 1. Khối b là
    /// input = tokens[b*n .. b*n+n], target = tokens[b*n+1 .. b*n+n+1]; bước
    /// tuyệt đối s của vòng huấn luyện dùng khối s mod W. W = 1 là hành vi cũ.
    batches: u64,
}

impl TokLoad {
    /// Lát token của khối `b` cho input (`target == false`) hoặc target.
    fn block(&self, b: u64, target: bool) -> &[i64] {
        let n = self.numel as usize;
        let start = (b as usize) * n + usize::from(target);
        &self.tokens[start..start + n]
    }
}

/// Một lệnh checkpoint đã phân giải ở lowering: `source` giữ
/// nguyên văn Str literal để báo cáo in đúng đường dẫn như đã khai
/// báo (như tok loader), `resolved` là đường dẫn vật lý đã tính theo
/// thư mục file `.mll` tại lowering để execute không cần đường dẫn
/// chương trình. `names` là danh sách tên sau đường dẫn, theo thứ
/// tự viết; `None` khi lệnh chỉ có đường dẫn (mọi tensor của khối chứa lệnh).
/// Tên ở đây là tên nội bộ; tên ghi vào và tra trong file là tên hiển thị.
#[derive(Debug, Clone)]
struct CheckpointIo {
    source: String,
    resolved: std::path::PathBuf,
    names: Option<Vec<String>>,
    /// `every: N` của `save_checkpoint`: lưu thêm sau mỗi N bước huấn luyện.
    every: Option<u64>,
    /// Chỉ số khối `train`/`infer` chứa lệnh (xem `block_names`).
    block: usize,
    /// Vị trí câu lệnh trong nguồn.
    span: Span,
    /// Tên nội bộ (không số phiên bản) mà dạng không danh sách bỏ qua: tên chỉ
    /// khối khác định nghĩa (gồm bản cùng tên của khối khác), `s.last` và hai
    /// cổng của vòng decode.
    skipped: HashSet<String>,
}

impl CheckpointIo {
    /// Lệnh có chạm tới tensor `name` không.
    fn covers(&self, name: &str) -> bool {
        match &self.names {
            Some(names) => names.iter().any(|n| n == name),
            None => !self.skipped.contains(&*versions::base(name)),
        }
    }
}

/// Vòng decode của khối infer có `sequence` (xem `decode.rs`): tên/cận
/// của hai cổng (slot arena `[1, input_bound]` và `[output_bound, 1]` giữ chỗ
/// trong ngân sách, vòng không ghi vào chúng), `next_name` là đích argmax/
/// sample của thân được append mỗi bước (i64 một phần tử), `count` là số lần
/// lặp của `repeat` (`<= output_bound`), `eos` là số nguyên thô của
/// `stop when next == <eos>`. `last_name` là tensor nội bộ của `s.last`
/// (`<seq>.last`, i64 `[1]`) khi có op đọc nó; `prompt` là token của
/// `--input <input_name>=...` đã đọc ở lowering (khác rỗng khi `last_name`
/// có mặt). `ignored_input_warning` là dòng cảnh báo khi có `--input` cho
/// cổng mà không op nào đọc `s.last` (prompt bị bỏ qua, chỉ in khi chạy
/// thành công). `body` là các lời gọi của thân `repeat` (chỉ số = `op_index`);
/// chỉ chúng chạy lại mỗi bước, phần trước và sau chạy đúng một lần. `pos_name`
/// là tensor nội bộ của `s.pos` khi có op đọc nó; `cache` có mặt khi `sequence`
/// khai `KvCache`; có nó hay có `stateful` thì thân chạy cho mọi token của prompt. `carry`
/// là cặp (tên đầu thân, tên cuối thân) của biến mang giá trị sang bước sau;
/// `stateful` khi thân đọc giá trị mà bước trước ghi.
#[derive(Debug, Clone)]
struct InferDecode {
    body: std::ops::Range<usize>,
    carry: Vec<(String, String)>,
    stateful: bool,
    input_name: String,
    input_bound: u64,
    output_name: String,
    output_bound: u64,
    next_name: String,
    count: u64,
    eos: Option<u64>,
    last_name: Option<String>,
    pos_name: Option<String>,
    cache: Option<kv_cache::DecodeCache>,
    /// Bản khối của đoạn nạp prompt; prepare đặt khi dùng được (`prefill.rs`).
    block: Option<prefill::PromptBlock>,
    prompt: Option<Vec<i64>>,
    ignored_input_warning: Option<String>,
}

impl InferDecode {
    /// Tensor nội bộ mà vòng ghi trước mỗi bước, không op nào ghi: không cần
    /// giá trị từ người dùng, không thuộc checkpoint, và sống từ op 0.
    fn loop_inputs(&self) -> impl Iterator<Item = &str> {
        let cache = self.cache.iter().flat_map(|c| c.slots());
        self.last_name
            .as_deref()
            .into_iter()
            .chain(self.pos_name.as_deref())
            .chain(cache)
    }
}

/// Lệnh `backward(loss)` cùng khối chứa nó: mọi khối gộp vào một kế
/// hoạch, nên những gì thuộc phép tính của loss phải đi theo khối này.
#[derive(Debug, Clone)]
struct BackwardSite {
    /// Vị trí câu `backward(loss)`, và của câu sinh ra từng op trong `ops`.
    span: Span,
    op_spans: Vec<Span>,
    /// Tên tensor đã khai báo thuần.
    loss: String,
    /// Chỉ số khối (`program_config.blocks`): `optimizer:` phải cùng khối này,
    /// và `loss_scale` chỉ áp khi `memory:` cũng ở khối này.
    block: usize,
    /// Khoảng `op_index` của cả khối (kể cả câu sau `backward`): đồ thị
    /// backward chỉ dựng trên các op này (`decode::segment`).
    ops: std::ops::Range<u32>,
}

/// Kết quả hạ tối thiểu: các lời gọi để lập kế hoạch cùng mọi lần nạp
/// tok phải phân giải trước khi chạy (nạp ở lowering để lỗi đọc/bound/
/// numel dừng trước init backend như mọi lỗi biên dịch khác).
#[derive(Debug, Clone)]
struct LoweredProgram {
    /// Vị trí của câu sinh ra từng phần tử của `calls`.
    call_spans: Vec<Span>,
    /// Vị trí `optimizer:` và `memory:` của khối khai chúng.
    optimizer_span: Option<Span>,
    memory_span: Option<Span>,
    calls: Vec<LoweredCall>,
    tok_loads: Vec<TokLoad>,
    /// `backward(loss)`, tối đa một lệnh mỗi chương trình.
    backward: Option<BackwardSite>,
    /// Cấu hình `memory:` đã phân giải của khối duy nhất khai nó; `None`
    /// khi không khối nào khai, prepare dùng cấu hình mặc định của driver.
    memory: Option<MemoryCfg>,
    /// Thang loss của `TrainMemory`: `None` khi khối chứa
    /// `backward` không khai `memory: TrainMemory`. Miền giá trị đã kiểm ở
    /// `schema::resolve`.
    loss_scale: Option<f64>,
    /// Autocast của `TrainMemory`: `"off"` là `None`, `"bf16"`/
    /// `"f16"` là dtype đích; chép vào `PlanConfig.autocast` ở prepare, chỉ áp
    /// cho matmul của khối khai nó (`autocast_ops`).
    autocast: Option<DType>,
    /// Khoảng `op_index` (vị trí trong `calls`) của khối khai `memory:`, `None`
    /// khi không khối nào khai; chép vào `PlanConfig.autocast_ops` vì mọi khối
    /// gộp vào một kế hoạch còn `memory.autocast` thuộc một khối.
    autocast_ops: Option<std::ops::Range<u32>>,
    /// Lệnh `load_checkpoint("path")`, tối đa một lệnh mỗi
    /// chương trình; nạp ở execute sau vòng fill, trước runner.
    checkpoint_load: Option<CheckpointIo>,
    /// Lệnh `save_checkpoint("path")`, tối đa một lệnh mỗi
    /// chương trình; ghi ở execute sau forward/backward thành công.
    checkpoint_save: Option<CheckpointIo>,
    /// Decode của khối infer có `sequence`; `None` cho mọi chương
    /// trình khác, giữ nguyên hành vi cũ từng byte.
    infer_decode: Option<InferDecode>,
    /// `optimizer:` đã phân giải của khối train duy nhất khai nó.
    optimizer: Option<OptimizerCfg>,
    /// `epochs:` của khối train, thiếu là 1; lớn hơn 1 chỉ đi cùng optimizer.
    epochs: u64,
    /// Field có kiểu của khối train không phải field của dataset được tham
    /// chiếu (ô `Weights`), theo thứ tự khai báo: ứng viên tham số của
    /// optimizer.
    weight_fields: Vec<String>,
    /// Khởi tạo trọng số theo tên field (xem [`fill_weight_init`]);
    /// cũng là ứng viên tham số trong `weight_fields`.
    weight_inits: HashMap<String, mll_core::schema::WeightInit>,
    /// Tên mang hạng [`SemRank::Row`] sau khối cuối: checkpoint ghi và đọc chúng
    /// với shape `[n]`.
    row_vectors: HashSet<String>,
    /// Cảnh báo dữ liệu thiếu phát hiện khi hạ; `run_program` in ra stderr khi
    /// chạy thành công.
    warnings: Vec<String>,
}

fn dtype_name(dtype: DType) -> &'static str {
    dtype.name()
}

/// Tập dtype của cast ở CLI: nguồn và đích cast phải
/// thuộc tập này. Planner/kernel chấp nhận thêm dtype khác, nhưng fill/
/// report của phiên bản này chỉ chốt tới đây.
const CAST_DTYPES: [DType; 5] = [DType::F32, DType::BF16, DType::F16, DType::I32, DType::Bool];

fn in_cast_dtypes(dtype: DType) -> bool {
    CAST_DTYPES.contains(&dtype)
}

/// Nới một giá trị bf16 (16 bit cao của binary32) về f32 chính xác: chỉ
/// dịch trái 16 bit, không làm tròn thêm lần nào nữa.
fn widen_bf16(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Nới một giá trị f16 về f32 chính xác theo sign/exp/mantissa chuẩn
/// (gồm subnormal, infinities và NaN), chỉ để in báo cáo.
fn widen_f16(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1 == 1;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as f32;
    let magnitude = if exp == 0 {
        // Subnormal (hoặc 0): frac * 2^-24.
        frac * f32::powi(2.0, -24)
    } else if exp == 31 {
        if frac == 0.0 { f32::INFINITY } else { f32::NAN }
    } else {
        // Normal: (1 + frac/1024) * 2^(exp-15) = (1024 + frac) * 2^(exp-25).
        (1024.0 + frac) * f32::powi(2.0, exp - 25)
    };
    if sign { -magnitude } else { magnitude }
}

fn elem_size(dtype: DType) -> u64 {
    dtype.size_bytes() as u64
}

/// Một phép gán binary đã hạ xuống cho planner: matmul (`dest = lhs @ rhs`)
/// hoặc elementwise (`dest = lhs <op> rhs`, gồm cả `*`).
/// Thứ tự trong danh sách calls chính là `op_index` toàn cục dùng chung cho
/// cả hai loại khi lập kế hoạch và thi hành.
#[derive(Debug, Clone)]
enum LoweredCall {
    Matmul {
        dest: String,
        lhs: String,
        rhs: String,
        rows: u64,
        inner: u64,
        cols: u64,
    },
    Binary {
        dest: String,
        lhs: String,
        rhs: String,
        op: BinaryOpKind,
        /// Shape của đích; toán hạng có thể nhỏ hơn (broadcast).
        rows: u64,
        cols: u64,
        lhs_shape: (u64, u64),
        rhs_shape: (u64, u64),
    },
    Unary {
        dest: String,
        src: String,
        op: UnaryOpKind,
        rows: u64,
        cols: u64,
    },
    Compare {
        dest: String,
        lhs: String,
        rhs: String,
        op: CompareOpKind,
        rows: u64,
        cols: u64,
    },
    Cast {
        dest: String,
        src: String,
        src_dtype: DType,
        target: DType,
        rows: u64,
        cols: u64,
    },
    /// Softmax last-dim: `y = softmax(x)` với x/out cùng shape,
    /// f32 ở CLI; `dest == src` được hạ xuống ở đây và được
    /// verifier/kernel chặn ICE-0501 như unary tại chỗ.
    Softmax {
        dest: String,
        src: String,
        rows: u64,
        cols: u64,
    },
    /// Phép toán scalar: `scale` nhân `x` với hằng `alpha` vào đích
    /// riêng (`y = None`, `dest` là đầu ra); `axpy` tích lũy tại chỗ
    /// `y += alpha * x` (`y = Some(dest)`, lowering ép `dest == y`).
    Scalar {
        kind: ScaleAxpyKind,
        dest: String,
        x: String,
        y: Option<String>,
        alpha: f64,
        rows: u64,
        cols: u64,
    },
    /// Norm last-dim: `dest = rmsnorm(x, weight, eps)` hoặc
    /// `dest = layernorm(x, weight, bias, eps)` với x/out cùng shape và
    /// weight/bias là tensor `[1, D]` (D = x.cols) — CLI đòi
    /// mọi toán hạng phải là tên đã khai báo thuần f32. `lhs()` = x và
    /// `rhs()` = weight nên vòng fill mẫu thấy x+weight là đầu vào;
    /// bias không nằm trong lhs/rhs nên phải được vòng fill tính là
    /// đầu vào tường minh qua [`LoweredCall::operand_names`] (xem
    /// ghi chú ở đó), không thì bias sẽ giữ 0 im lặng — giá trị sai.
    /// `dest == x` được hạ xuống ở đây; verifier chặn chồng lấn
    /// out∩x (NormOperandOverlap -> ICE-0501) như unary/softmax tại chỗ.
    Norm {
        kind: NormKind,
        dest: String,
        x: String,
        weight: String,
        bias: Option<String>,
        eps: f64,
        rows: u64,
        cols: u64,
    },
    /// Reduce toàn tensor xuống scalar: `dest = sum(src)` /
    /// `mean(src)` / `max(src)` với src 2-D f32; dest scalar f32
    /// (ndim 0) nên out_rows/out_cols == 1 — snapshot in đúng một giá trị.
    Reduce {
        kind: ReduceKind,
        dest: String,
        src: String,
        rows: u64,
        cols: u64,
    },
    /// Embedding tra bảng: `dest =
    /// embedding(idx, weight)` với idx i32/i64 2-D đã khai báo, weight
    /// f32 2-D [V, D]; dest f32 [idx_rows, idx_cols * D]. lhs() = idx,
    /// rhs() = weight nên vòng fill mẫu điền idx không nạp tok bằng mẫu
    /// hợp lệ (flat % V, đúng cỡ phần tử của dtype idx) và weight bằng
    /// mẫu f32 như thường lệ; `idx_dtype` mang cỡ đó xuống prepare
    /// (planner nhận idx elem {4, 8}).
    /// idx 1-D `[n]` có `idx_ndim == 1`, `idx_rows = n`,
    /// `idx_cols = 1`; đích vẫn là 2-D `[n, D]`, không phẳng.
    Embedding {
        dest: String,
        idx: String,
        idx_dtype: DType,
        idx_ndim: u8,
        weight: String,
        idx_rows: u64,
        idx_cols: u64,
        weight_rows: u64,
        weight_cols: u64,
    },
    /// Cross entropy trung bình: `dest = cross_entropy(logits,
    /// target)` với logits f32 2-D đã khai báo `[rows, cols]` (cols = C số
    /// lớp), target i64 1-D đã khai báo `[rows]`; dest f32 0-D như reduce.
    /// lhs() = logits, rhs() = target nên vòng fill điền logits theo mẫu
    /// f32 và target không nạp từ tok theo mẫu `flat % C` (chung cơ chế
    /// với idx của embedding).
    CrossEntropy {
        dest: String,
        logits: String,
        target: String,
        rows: u64,
        cols: u64,
    },
    /// Masked fill: `dest = masked_fill(x, mask, VALUE)` với x f32
    /// 2-D đã khai báo, mask bool 2-D đã khai báo CÙNG shape với x (CLI v1
    /// equal-shape; broadcast là planner-only) và VALUE là literal như
    /// alpha của scalar. lhs() = x, rhs() = mask nên vòng fill điền mẫu
    /// f32 cho x và byte pattern 1/0 luân phiên (flat index chẵn -> 1)
    /// cho mask trước mọi kernel. `dest == x` được hạ xuống và bị
    /// verifier chặn chồng lấn out∩x (MaskedFillOperandOverlap ->
    /// ICE-0501) như unary tại chỗ.
    MaskedFill {
        dest: String,
        x: String,
        mask: String,
        value: f64,
        rows: u64,
        cols: u64,
    },
    /// Rope half-split: `dest = rope(x, cos, sin)` với x f32 2-D
    /// đã khai báo có cols chẵn >= 2, cos/sin f32 2-D đã khai báo với
    /// cols == x.cols/heads/2 và rows == 1 hoặc == x.rows. lhs() = x,
    /// rhs() = cos nên vòng fill mẫu điền cả ba đầu vào theo pattern f32
    /// theo vị trí (cos [1,1] = [[1.0]], sin tương tự; cos/sin [R,1]
    /// điền [[1.0], [2.0], ...]). `dest == x` được hạ xuống ở đây;
    /// verifier chặn chồng lấn out∩x (RopeOperandOverlap -> ICE-0501)
    /// như masked_fill tại chỗ.
    Rope {
        dest: String,
        x: String,
        cos: String,
        sin: String,
        cos_rows: u64,
        sin_rows: u64,
        rows: u64,
        cols: u64,
        heads: u64,
    },
    /// Argmax toàn tensor xuống scalar i64: `dest = argmax(x)` với
    /// x 2-D f32 đã khai báo; dest một phần tử i64 nên
    /// out_rows/out_cols == 1 như reduce. lhs() = x và operand_names()
    /// chỉ có x nên dest là dest-only, không bị vòng fill mẫu ghi đè.
    Argmax {
        dest: String,
        x: String,
        rows: u64,
        cols: u64,
        /// Hạng lưu và hạng ngữ nghĩa của đích: tên mới là vô hướng (0, không có),
        /// tên đã có một phần tử i64 giữ hạng của nó.
        dest_ndim: u8,
        dest_rank: Option<SemRank>,
    },
    /// Dense attention: `dest = dense_attention(q, k, v, SCALE,
    /// CAUSAL)` với q f32 2-D đã khai báo [L, D], k/v f32 2-D [S, D]
    /// cùng D và cùng S, SCALE là literal qua `parse_scalar_alpha`,
    /// CAUSAL là bool literal. `rows` = L của q, `cols` = D, `s_rows` =
    /// S của k (cần cho prepare như `cos_rows` của rope). lhs() = q,
    /// rhs() = k nên vòng fill mẫu điền q/k qua lhs/rhs và v qua
    /// operand_names() theo pattern f32 theo vị trí. `dest == q` được
    /// hạ xuống ở đây; verifier chặn chồng lấn out∩q (ICE-0501) như
    /// rope tại chỗ.
    DenseAttn {
        dest: String,
        q: String,
        k: String,
        v: String,
        scale: f64,
        is_causal: bool,
        rows: u64,
        cols: u64,
        s_rows: u64,
    },
    /// Sample một chỉ số mỗi hàng từ logits:
    /// `dest = sample(logits, TEMPERATURE, TOP_K, SEED)` với logits f32
    /// 2-D đã khai báo [R, C]; dest i64 [R, 1] nên out_rows == rows và
    /// out_cols == 1. `lhs()` = logits và rhs() rỗng như khuôn
    /// 1-operand của argmax/reduce, nên dest là dest-only, không bị
    /// vòng fill mẫu ghi đè.
    Sample {
        dest: String,
        logits: String,
        temperature: f64,
        top_k: i64,
        seed: u64,
        rows: u64,
        cols: u64,
        /// Hạng của đích: hạng của tên đã có; tên mới nhận hạng của
        /// `logits.shape[:-1]` khi top_k = 1, còn lại 2.
        dest_ndim: u8,
    },
    /// Copy tường minh: `dest = copy(src)` với src f32 2-D đã
    /// khai báo [R, C]; dest f32 cùng shape nên out_rows/out_cols là
    /// rows/cols của src. `lhs()` = src và rhs() rỗng như khuôn
    /// 1-operand của argmax/sample, nên dest là dest-only, không bị
    /// vòng fill mẫu ghi đè. `dest == src` được hạ xuống ở đây
    /// (shape/dtype khớp) và bị verifier chặn chồng lấn out∩src
    /// (CopyOperandOverlap -> ICE-0501) như rope tại chỗ; kernel cũng
    /// cấm alias tuyệt đối.
    Copy {
        dest: String,
        src: String,
        rows: u64,
        cols: u64,
    },
    /// Topk pair-dest: `(values, indices) = topk(x, k)` với x f32
    /// 2-D đã khai báo [R, C]; `values` f32 [R, k] và `indices` i64
    /// [R, k] dùng chung một `LoweredCall` cho cả op. `rows`/`cols` là
    /// shape của x ([R, C]) như các variant một-nguồn khác; shape đầu ra
    /// của cả hai đích là [rows, k] nên `out_cols()` trả `k` (kẹp về 0
    /// khi âm — giá trị âm giữ nguyên trong `k` để planner chặn typed ở
    /// prepare, xem lowering). `dest()` = `values` (đích chính theo thứ
    /// tự pair-dest), `lhs()` = x và rhs() rỗng như khuôn 1-operand,
    /// nên `values` là dest-only còn `indices` (i64) bị cổng dtype ở
    /// vòng fill bỏ qua; cả hai không bị mẫu ghi đè. `values == x` với
    /// k == C được hạ xuống ở đây (guard shape qua) và bị verifier
    /// chặn chồng lấn values∩x (ICE-0501) như rope tại chỗ; `indices
    /// == x` bị guard dtype chặn U-0203 ngay tại lowering.
    Topk {
        values: String,
        indices: String,
        x: String,
        k: i64,
        rows: u64,
        cols: u64,
    },
    /// Paged attention: `dest = paged_attention(q, block_table,
    /// tok_seq, ctx_len, SCALE, H_Q, H_KV, PAGE_TOKENS)` với q/dest f32
    /// 2-D phẳng `[N*H_Q, D]` (`rows`/`cols` là shape phẳng đó), block_table
    /// i32 2-D một sequence `[1, M]`, tok_seq/ctx_len i32 `[N, 1]` (cùng
    /// rows đã chốt ở lowering; `tok_rows` là N đó cho prepare như
    /// `s_rows` của dense). SCALE qua `parse_scalar_alpha`; H_Q/H_KV/
    /// PAGE_TOKENS qua `parse_int_arg` giữ nguyên dấu để planner
    /// chặn miền typed ở prepare (âm kẹp về 0 ở spec u64). Đây là mẫu
    /// driver: dữ liệu chỉ số (khối 0 ở trang 0, seq 0, ctx_len tăng dần) do
    /// execute điền, không phải ngữ nghĩa ngôn ngữ đầy đủ. `lhs()` = q,
    /// rhs() = block_table. `cache` là tên `KvCache` khi lời gọi hạ từ
    /// `attend(q, kv, SCALE)`: `rows`/`cols` vẫn là (N * H_Q, D), còn
    /// tensor arena là `[N, H_Q * D]` (`paged_flat_shape`).
    PagedAttn {
        dest: String,
        q: String,
        block_table: String,
        tok_seq: String,
        ctx_len: String,
        scale: f64,
        h_q: i64,
        h_kv: i64,
        page_tokens: i64,
        rows: u64,
        cols: u64,
        block_rows: u64,
        block_cols: u64,
        tok_rows: u64,
        cache: Option<String>,
    },
    /// Paged KV write: `paged_kv_write(k_new, v_new, block_table,
    /// tok_seq, tok_pos, H_KV, PAGE_TOKENS)` là Expr-statement, không có
    /// đích arena — đầu ghi duy nhất là `kv_cache` trong PoolMemory do
    /// runner dựng lúc gọi. k_new/v_new f32 2-D phẳng `[Ntok*H_KV, D]`
    /// (`rows`/`cols` là shape phẳng đó; chia hết rows cho H_KV để
    /// planner), block_table i32 `[1, M]`, tok_seq/tok_pos i32 `[Ntok, 1]`
    /// (`tok_rows` là Ntok đó). H_KV/PAGE_TOKENS qua `parse_int_arg`
    /// giữ nguyên dấu như paged_attention. `dest()` danh nghĩa = k_new
    /// và lhs()/rhs() = k_new/v_new: fill dùng operand_names() (chứa cả
    /// năm toán hạng) nên k_new không bao giờ bị coi là dest-only, còn
    /// snapshot đặc biệt theo op_index khi callback tên tổng hợp
    /// `"kv_cache"` nên không đi qua dest() — xem `execute::Snapshot::op_done`.
    /// `out_rows()`/`out_cols()` = 0 vì không có arena output. `cache` như
    /// ở PagedAttn, cho lời gọi hạ từ `kv.append(keep k, keep v)`.
    PagedKvWrite {
        k_new: String,
        v_new: String,
        block_table: String,
        tok_seq: String,
        tok_pos: String,
        h_kv: i64,
        page_tokens: i64,
        rows: u64,
        cols: u64,
        block_rows: u64,
        block_cols: u64,
        tok_rows: u64,
        cache: Option<String>,
    },
}

impl LoweredCall {
    /// Tên `KvCache` của lời gọi hạ từ `kv.append(...)` hay `attend(...)`.
    fn cache(&self) -> Option<&str> {
        match self {
            LoweredCall::PagedAttn { cache, .. } | LoweredCall::PagedKvWrite { cache, .. } => {
                cache.as_deref()
            }
            _ => None,
        }
    }

    /// Lời gọi trên pool KV: `paged_*` của nguồn hay câu của `KvCache`.
    fn is_paged(&self) -> bool {
        matches!(
            self,
            LoweredCall::PagedAttn { .. } | LoweredCall::PagedKvWrite { .. }
        )
    }

    /// Shape arena (hàng, cột) của q/đích hay K/V trong một paged op: `[N*H, D]`
    /// như nguồn viết, hoặc `[N, H*D]` với op của `KvCache`. Op khác là (0, 0).
    fn paged_flat_shape(&self) -> (u64, u64) {
        match self {
            LoweredCall::PagedAttn {
                rows,
                cols,
                tok_rows,
                cache,
                ..
            }
            | LoweredCall::PagedKvWrite {
                rows,
                cols,
                tok_rows,
                cache,
                ..
            } => match cache {
                Some(_) => (*tok_rows, (rows / (*tok_rows).max(1)).saturating_mul(*cols)),
                None => (*rows, *cols),
            },
            _ => (0, 0),
        }
    }

    fn dest(&self) -> &str {
        match self {
            LoweredCall::Matmul { dest, .. }
            | LoweredCall::Binary { dest, .. }
            | LoweredCall::Unary { dest, .. }
            | LoweredCall::Compare { dest, .. }
            | LoweredCall::Cast { dest, .. }
            | LoweredCall::Softmax { dest, .. }
            | LoweredCall::Norm { dest, .. }
            | LoweredCall::Reduce { dest, .. }
            | LoweredCall::Embedding { dest, .. }
            | LoweredCall::CrossEntropy { dest, .. }
            | LoweredCall::MaskedFill { dest, .. }
            | LoweredCall::Rope { dest, .. }
            | LoweredCall::Argmax { dest, .. }
            | LoweredCall::DenseAttn { dest, .. }
            | LoweredCall::Sample { dest, .. }
            | LoweredCall::Copy { dest, .. }
            | LoweredCall::Topk { values: dest, .. }
            | LoweredCall::PagedKvWrite { k_new: dest, .. }
            | LoweredCall::PagedAttn { dest, .. }
            | LoweredCall::Scalar { dest, .. } => dest,
        }
    }

    fn lhs(&self) -> &str {
        match self {
            LoweredCall::Matmul { lhs, .. }
            | LoweredCall::Binary { lhs, .. }
            | LoweredCall::Compare { lhs, .. } => lhs,
            // Unary đặt nguồn vào slot lhs() cố ý: logic điền mẫu ở
            // execute_lowered kiểm `c.lhs() == name || c.rhs() == name` để
            // biết tensor nào là đầu vào cần điền mẫu. lhs=src khiến src
            // của unary được điền mẫu đúng như toán hạng binary, còn
            // rhs() rỗng không bao giờ khớp tên tensor thật nên đích
            // chỉ-đích (dest-only) vẫn bị bỏ qua đúng.
            //
            // Scalar: axpy đặt `y` vào lhs() và `x` vào rhs() nên cả hai
            // đều được điền mẫu như đầu vào (y là inout, phải chứa mẫu
            // trước khi tích lũy); scale đặt `x` vào lhs() còn rhs() rỗng
            // nên đích chỉ-đích bị bỏ qua đúng như unary.
            LoweredCall::Unary { src, .. }
            | LoweredCall::Cast { src, .. }
            | LoweredCall::Reduce { src, .. }
            | LoweredCall::Softmax { src, .. } => src,
            // Norm đặt x vào slot lhs() và weight vào rhs() (xem rhs()).
            LoweredCall::Norm { x, .. } => x,
            LoweredCall::MaskedFill { x, .. } => x,
            LoweredCall::Rope { x, .. } => x,
            LoweredCall::Argmax { x, .. } => x,
            LoweredCall::Sample { logits, .. } => logits,
            LoweredCall::Copy { src, .. } => src,
            LoweredCall::Topk { x, .. } => x,
            LoweredCall::PagedAttn { q, .. } => q,
            LoweredCall::PagedKvWrite { k_new, .. } => k_new,
            LoweredCall::DenseAttn { q, .. } => q,
            LoweredCall::Embedding { idx, .. } => idx,
            LoweredCall::CrossEntropy { logits, .. } => logits,
            LoweredCall::Scalar {
                kind: ScaleAxpyKind::Scale,
                x,
                ..
            } => x,
            LoweredCall::Scalar {
                kind: ScaleAxpyKind::Axpy,
                y,
                ..
            } => y.as_deref().unwrap_or(""),
        }
    }

    fn rhs(&self) -> &str {
        match self {
            LoweredCall::Matmul { rhs, .. }
            | LoweredCall::Binary { rhs, .. }
            | LoweredCall::Compare { rhs, .. } => rhs,
            // Không có toán hạng thứ hai ở unary/cast; rỗng là sentinel
            // không khớp tên tensor nào (xem lhs() ở trên).
            LoweredCall::Unary { .. }
            | LoweredCall::Cast { .. }
            | LoweredCall::Reduce { .. }
            | LoweredCall::Argmax { .. }
            | LoweredCall::Sample { .. }
            | LoweredCall::Copy { .. }
            | LoweredCall::Topk { .. }
            | LoweredCall::Softmax { .. } => "",
            // Norm đặt weight vào slot rhs(): vòng fill mẫu (kiểm lhs/rhs)
            // thấy weight là đầu vào cần điền mẫu như toán hạng binary;
            // bias không có slot lhs/rhs nên xem [`Self::operand_names`].
            LoweredCall::Norm { weight, .. } => weight,
            LoweredCall::MaskedFill { mask, .. } => mask,
            LoweredCall::Rope { cos, .. } => cos,
            LoweredCall::PagedAttn { block_table, .. } => block_table,
            LoweredCall::PagedKvWrite { v_new, .. } => v_new,
            LoweredCall::DenseAttn { k, .. } => k,
            LoweredCall::Embedding { weight, .. } => weight,
            LoweredCall::CrossEntropy { target, .. } => target,
            LoweredCall::Scalar {
                kind: ScaleAxpyKind::Scale,
                ..
            } => "",
            LoweredCall::Scalar {
                kind: ScaleAxpyKind::Axpy,
                x,
                ..
            } => x,
        }
    }

    /// Shape của tensor đích: matmul là `[rows, cols]`, binary là shape
    /// chung của hai toán hạng, unary là shape của nguồn.
    fn out_rows(&self) -> u64 {
        match self {
            LoweredCall::Matmul { rows, .. }
            | LoweredCall::Binary { rows, .. }
            | LoweredCall::Unary { rows, .. }
            | LoweredCall::Compare { rows, .. }
            | LoweredCall::Cast { rows, .. }
            | LoweredCall::Softmax { rows, .. }
            | LoweredCall::Norm { rows, .. }
            | LoweredCall::MaskedFill { rows, .. }
            | LoweredCall::Rope { rows, .. }
            | LoweredCall::DenseAttn { rows, .. }
            | LoweredCall::Sample { rows, .. }
            | LoweredCall::Copy { rows, .. }
            | LoweredCall::Topk { rows, .. }
            | LoweredCall::Scalar { rows, .. } => *rows,
            LoweredCall::PagedAttn { .. } => self.paged_flat_shape().0,
            LoweredCall::Embedding { idx_rows, .. } => *idx_rows,
            // KvWrite không có arena output (ghi vào pool).
            LoweredCall::PagedKvWrite { .. } => 0,
            LoweredCall::Reduce { .. } => 1,
            LoweredCall::Argmax { .. } => 1,
            LoweredCall::CrossEntropy { .. } => 1,
        }
    }

    fn out_cols(&self) -> u64 {
        match self {
            LoweredCall::Matmul { cols, .. }
            | LoweredCall::Binary { cols, .. }
            | LoweredCall::Unary { cols, .. }
            | LoweredCall::Compare { cols, .. }
            | LoweredCall::Cast { cols, .. }
            | LoweredCall::Softmax { cols, .. }
            | LoweredCall::Norm { cols, .. }
            | LoweredCall::MaskedFill { cols, .. }
            | LoweredCall::Rope { cols, .. }
            | LoweredCall::DenseAttn { cols, .. }
            | LoweredCall::Copy { cols, .. }
            | LoweredCall::Scalar { cols, .. } => *cols,
            LoweredCall::PagedAttn { .. } => self.paged_flat_shape().1,
            LoweredCall::PagedKvWrite { .. } => 0,
            // Không tràn: LoweredCall::Embedding chỉ được dựng ở lowering
            // sau khi `idx_cols.checked_mul(weight_cols)` đã thành công.
            LoweredCall::Embedding {
                idx_cols,
                weight_cols,
                ..
            } => *idx_cols * *weight_cols,
            LoweredCall::Reduce { .. } => 1,
            LoweredCall::Argmax { .. } => 1,
            LoweredCall::CrossEntropy { .. } => 1,
            LoweredCall::Sample { .. } => 1,
            // Cols của cả hai đích topk là k (shape [R, k] của x [R, C]);
            // k âm giữ nguyên trong field để planner chặn typed ở
            // prepare, nên ở đây kẹp về 0 cho slot u64 (execute không
            // bao giờ tới được với k âm vì planner đã chối trước).
            LoweredCall::Topk { k, .. } => u64::try_from(*k).unwrap_or(0),
        }
    }

    /// Mọi tên tensor đầu vào của lời gọi (không gồm đích thuần):
    /// matmul/binary/compare là lhs+rhs, unary/cast/softmax là src,
    /// scale là x, axpy là y+x (lhs/rhs của axpy), norm là x+weight
    /// (+bias khi layernorm). Vòng điền mẫu ở execute dùng danh sách
    /// này để quyết định tensor nào được điền mẫu tất định trước khi
    /// chạy: một tensor là input-filled khi nó xuất hiện ở đây trong
    /// bất kỳ lời gọi nào. Trước đây phép kiểm chỉ dựa lhs()/rhs() nên
    /// bias của layernorm (không có slot lhs/rhs) sẽ bị bỏ qua im lặng
    /// và giữ 0 — giá trị bias sai mà không có lỗi nào báo.
    fn operand_names(&self) -> Vec<&str> {
        match self {
            LoweredCall::Matmul { lhs, rhs, .. }
            | LoweredCall::Binary { lhs, rhs, .. }
            | LoweredCall::Compare { lhs, rhs, .. } => vec![lhs.as_str(), rhs.as_str()],
            LoweredCall::Unary { src, .. }
            | LoweredCall::Cast { src, .. }
            | LoweredCall::Reduce { src, .. }
            | LoweredCall::Softmax { src, .. } => vec![src.as_str()],
            LoweredCall::Scalar {
                kind: ScaleAxpyKind::Scale,
                x,
                ..
            } => vec![x.as_str()],
            LoweredCall::Scalar {
                kind: ScaleAxpyKind::Axpy,
                x,
                y,
                dest,
                ..
            } => vec![y.as_deref().unwrap_or(dest.as_str()), x.as_str()],
            LoweredCall::Norm {
                x, weight, bias, ..
            } => {
                let mut names = vec![x.as_str(), weight.as_str()];
                if let Some(b) = bias {
                    names.push(b.as_str());
                }
                names
            }
            LoweredCall::MaskedFill { x, mask, .. } => vec![x.as_str(), mask.as_str()],
            LoweredCall::Rope { x, cos, sin, .. } => vec![x.as_str(), cos.as_str(), sin.as_str()],
            LoweredCall::Argmax { x, .. } => vec![x.as_str()],
            LoweredCall::Sample { logits, .. } => vec![logits.as_str()],
            LoweredCall::Copy { src, .. } => vec![src.as_str()],
            LoweredCall::Topk { x, .. } => vec![x.as_str()],
            LoweredCall::PagedAttn {
                q,
                block_table,
                tok_seq,
                ctx_len,
                ..
            } => vec![
                q.as_str(),
                block_table.as_str(),
                tok_seq.as_str(),
                ctx_len.as_str(),
            ],
            LoweredCall::PagedKvWrite {
                k_new,
                v_new,
                block_table,
                tok_seq,
                tok_pos,
                ..
            } => vec![
                k_new.as_str(),
                v_new.as_str(),
                block_table.as_str(),
                tok_seq.as_str(),
                tok_pos.as_str(),
            ],
            LoweredCall::DenseAttn { q, k, v, .. } => vec![q.as_str(), k.as_str(), v.as_str()],
            LoweredCall::Embedding { idx, weight, .. } => vec![idx.as_str(), weight.as_str()],
            LoweredCall::CrossEntropy { logits, target, .. } => {
                vec![logits.as_str(), target.as_str()]
            }
        }
    }

    /// Ký hiệu toán tử in ra báo cáo theo đúng phép toán đã thi hành.
    fn symbol(&self) -> &'static str {
        match self {
            LoweredCall::Matmul { .. } => "@",
            LoweredCall::Binary { op, .. } => match op {
                BinaryOpKind::Add => "+",
                BinaryOpKind::Sub => "-",
                BinaryOpKind::Mul => "*",
                BinaryOpKind::Div => "/",
            },
            LoweredCall::Unary { op, .. } => match op {
                UnaryOpKind::Silu => "silu",
                UnaryOpKind::Gelu => "gelu",
                UnaryOpKind::Relu => "relu",
            },
            LoweredCall::Compare { op, .. } => match op {
                CompareOpKind::Eq => "==",
                CompareOpKind::Lt => "<",
                CompareOpKind::Minimum => "minimum",
                CompareOpKind::Maximum => "maximum",
            },
            LoweredCall::Cast { .. } => "cast",
            LoweredCall::Reduce { kind, .. } => match kind {
                ReduceKind::Sum => "sum",
                ReduceKind::Mean => "mean",
                ReduceKind::Max => "max",
            },
            LoweredCall::Softmax { .. } => "softmax",
            LoweredCall::Embedding { .. } => "embedding",
            LoweredCall::CrossEntropy { .. } => "cross_entropy",
            LoweredCall::MaskedFill { .. } => "masked_fill",
            LoweredCall::Rope { .. } => "rope",
            LoweredCall::Argmax { .. } => "argmax",
            LoweredCall::Sample { .. } => "sample",
            LoweredCall::Copy { .. } => "copy",
            LoweredCall::Topk { .. } => "topk",
            LoweredCall::PagedAttn { .. } => "paged_attention",
            LoweredCall::PagedKvWrite { .. } => "paged_kv_write",
            LoweredCall::DenseAttn { .. } => "dense_attention",
            LoweredCall::Norm {
                kind: NormKind::RmsNorm,
                ..
            } => "rmsnorm",
            LoweredCall::Norm {
                kind: NormKind::LayerNorm,
                ..
            } => "layernorm",
            LoweredCall::Scalar {
                kind: ScaleAxpyKind::Scale,
                ..
            } => "scale",
            LoweredCall::Scalar {
                kind: ScaleAxpyKind::Axpy,
                ..
            } => "axpy",
        }
    }

    /// Dòng báo cáo cho một lời gọi, dựng thẳng vào `out` thành ba phần:
    /// hàm này ghi phần đầu (tới hết `[`, hoặc `: ` với argmax) rồi trả
    /// phần đuôi (`]\n`, hoặc `\n` với argmax); caller nối phần số vào giữa
    /// rồi nối phần đuôi. Văn bản ghép lại trùng từng byte với khuôn
    /// `format!` cũ: matmul/binary giữ dạng infix (`dest = lhs <sym> rhs:
    /// [...]`); unary in dạng hàm `dest = silu(src): [...]` nên không dùng
    /// symbol()+lhs/rhs được.
    ///
    /// Các dạng hàm chia nhóm ở ba hàm `write_report_head_*` ngay dưới; mỗi
    /// hàm trả `false` và chưa ghi gì khi lời gọi không thuộc nhóm. Ở đây
    /// còn argmax (đuôi riêng) và dạng infix.
    fn write_report_head(&self, out: &mut String) -> &'static str {
        use std::fmt::Write as _;
        const BRACKET_TAIL: &str = "]\n";
        if self.write_report_head_operands(out)
            || self.write_report_head_params(out)
            || self.write_report_head_attention(out)
        {
            return BRACKET_TAIL;
        }
        match self {
            // Argmax in dạng hàm scalar i64 không ngoặc ma trận:
            // `y = argmax(a): 3` (phần số là số nguyên đã
            // giải mã từ snapshot I64); đuôi chỉ là xuống dòng.
            LoweredCall::Argmax { dest, x, .. } => {
                let _ = write!(out, "{dest} = {}({x}): ", self.symbol());
                return "\n";
            }
            _ => {
                let _ = write!(
                    out,
                    "{} = {} {} {}: [",
                    self.dest(),
                    self.lhs(),
                    self.symbol(),
                    self.rhs()
                );
            }
        }
        BRACKET_TAIL
    }

    /// Phần đầu dạng hàm chỉ gồm tên toán hạng (`y = silu(a): [`,
    /// `l = cross_entropy(h, target): [`).
    fn write_report_head_operands(&self, out: &mut String) -> bool {
        use std::fmt::Write as _;
        match self {
            LoweredCall::Compare {
                dest,
                lhs,
                rhs,
                op: CompareOpKind::Minimum | CompareOpKind::Maximum,
                ..
            } => {
                let _ = write!(out, "{dest} = {}({lhs}, {rhs}): [", self.symbol());
            }
            LoweredCall::Unary { dest, src, .. } => {
                let _ = write!(out, "{dest} = {}({src}): [", self.symbol());
            }
            LoweredCall::Reduce { dest, src, .. } => {
                let _ = write!(out, "{dest} = {}({src}): [", self.symbol());
            }
            LoweredCall::Embedding {
                dest, idx, weight, ..
            } => {
                let _ = write!(out, "{dest} = embedding({idx}, {weight}): [");
            }
            // Cross entropy in dạng hàm theo khuôn dòng scalar của reduce
            // (`l = cross_entropy(h, target): [4.4]`).
            LoweredCall::CrossEntropy {
                dest,
                logits,
                target,
                ..
            } => {
                let _ = write!(out, "{dest} = cross_entropy({logits}, {target}): [");
            }
            LoweredCall::Softmax { dest, src, .. } => {
                let _ = write!(out, "{dest} = {}({src}): [", self.symbol());
            }
            LoweredCall::Rope {
                dest,
                x,
                cos,
                sin,
                heads,
                ..
            } => {
                let _ = write!(out, "{dest} = rope({x}, {cos}, {sin}");
                if *heads != 1 {
                    let _ = write!(out, ", {heads}");
                }
                out.push_str("): [");
            }
            // Copy in dạng hàm (`y = copy(a): [1.0 2.0; 3.0 4.0]`).
            LoweredCall::Copy { dest, src, .. } => {
                let _ = write!(out, "{dest} = {}({src}): [", self.symbol());
            }
            _ => return false,
        }
        true
    }

    /// Phần đầu dạng hàm kèm tham số thô sau tên toán hạng: số (value, k,
    /// eps, alpha, tham số của sample) hoặc dtype đích của cast.
    fn write_report_head_params(&self, out: &mut String) -> bool {
        use std::fmt::Write as _;
        match self {
            // Masked fill in dạng hàm kèm value thô (`y = masked_fill(a, m, -1.5): [...]`);
            // value in raw f64 Display (0.0 in thành "0").
            LoweredCall::MaskedFill {
                dest,
                x,
                mask,
                value,
                ..
            } => {
                let _ = write!(out, "{dest} = masked_fill({x}, {mask}, {value}): [");
            }
            // Sample in dạng hàm kèm tham số thô
            // (`y = sample(a, 1, 0, 42): [3; 2]`); temperature in raw
            // f64 Display theo tiền lệ masked_fill value/norm eps
            // (1.0 in thành "1", 0.5 in thành "0.5"), top_k/seed in
            // nguyên Display.
            LoweredCall::Sample {
                dest,
                logits,
                temperature,
                top_k,
                seed,
                ..
            } => {
                let _ = write!(
                    out,
                    "{dest} = sample({logits}, {temperature}, {top_k}, {seed}): ["
                );
            }
            // Topk values in dạng hàm kèm k thô (`v = topk(a, 2): [...]`);
            // dòng indices thứ hai do `execute::Snapshot::op_done` in riêng
            // từ callback thứ hai của cùng op.
            LoweredCall::Topk { values, x, k, .. } => {
                let _ = write!(out, "{values} = topk({x}, {k}): [");
            }
            // Norm in dạng hàm kèm eps (`y = rmsnorm(a, w, 0.001): [...]`,
            // `y = layernorm(a, w, b, 0.001): [...]`); eps in raw f64
            // Display (0.001; 0.0 in thành "0").
            LoweredCall::Norm {
                kind: NormKind::RmsNorm,
                dest,
                x,
                weight,
                eps,
                ..
            } => {
                let _ = write!(out, "{dest} = rmsnorm({x}, {weight}, {eps}): [");
            }
            LoweredCall::Norm {
                kind: NormKind::LayerNorm,
                dest,
                x,
                weight,
                bias,
                eps,
                ..
            } => {
                let b_name = bias.as_deref().unwrap_or("");
                let _ = write!(out, "{dest} = layernorm({x}, {weight}, {b_name}, {eps}): [");
            }
            LoweredCall::Cast {
                dest, src, target, ..
            } => {
                let _ = write!(out, "{dest} = cast({src}, {}): [", dtype_name(*target));
            }
            LoweredCall::Scalar {
                kind: ScaleAxpyKind::Scale,
                dest,
                x,
                alpha,
                ..
            } => {
                let _ = write!(out, "{dest} = scale({x}, {alpha}): [");
            }
            LoweredCall::Scalar {
                kind: ScaleAxpyKind::Axpy,
                dest,
                x,
                y,
                alpha,
                ..
            } => {
                // dest == y được ép tại lowering; in cả hai như nguồn cho
                // đúng ngữ nghĩa inout (`y = axpy(y, x, alpha)`).
                let y_name = y.as_deref().unwrap_or(dest.as_str());
                let _ = write!(out, "{dest} = axpy({y_name}, {x}, {alpha}): [");
            }
            _ => return false,
        }
        true
    }

    /// Phần đầu của họ attention: dense, paged và ghi KV phân trang.
    fn write_report_head_attention(&self, out: &mut String) -> bool {
        use std::fmt::Write as _;
        match self {
            // Dense attention in dạng hàm kèm scale/causal thô
            // (`y = dense_attention(q, k, v, 0, true): [...]`); scale in
            // raw f64 Display theo tiền lệ masked_fill value/norm eps
            // (0.0 in thành "0", 0.5 in thành "0.5") và is_causal in
            // bool Display ("true"/"false").
            LoweredCall::DenseAttn {
                dest,
                q,
                k,
                v,
                scale,
                is_causal,
                ..
            } => {
                let _ = write!(
                    out,
                    "{dest} = dense_attention({q}, {k}, {v}, {scale}, {is_causal}): ["
                );
            }
            // Câu của `KvCache` in như nguồn: `y = attend(q, kv, 0.25): [...]`
            // và `kv.append(k, v): []`.
            LoweredCall::PagedAttn {
                dest,
                q,
                scale,
                cache: Some(cache),
                ..
            } => {
                let _ = write!(out, "{dest} = attend({q}, {cache}, {scale}): [");
            }
            LoweredCall::PagedKvWrite {
                k_new,
                v_new,
                cache: Some(cache),
                ..
            } => {
                let _ = write!(out, "{cache}.append({k_new}, {v_new}): [");
            }
            // Paged attention in dạng hàm kèm tham số thô
            // (`y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2): [...]`);
            // scale in raw f64 Display như dense (0.0 in thành "0").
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
                ..
            } => {
                let _ = write!(
                    out,
                    "{dest} = paged_attention({q}, {block_table}, {tok_seq}, {ctx_len}, {scale}, {h_q}, {h_kv}, {page_tokens}): ["
                );
            }
            // KvWrite không có arena output: dòng báo cáo dùng tên tổng
            // hợp `kv_cache` của callback runner với phần số rỗng (caller
            // ghép thẳng đầu + đuôi) nên in đúng `: []`
            // (`kv_cache = paged_kv_write(k, v, bt, ts, tp, 1, 2): []`).
            LoweredCall::PagedKvWrite {
                k_new,
                v_new,
                block_table,
                tok_seq,
                tok_pos,
                h_kv,
                page_tokens,
                ..
            } => {
                let _ = write!(
                    out,
                    "kv_cache = paged_kv_write({k_new}, {v_new}, {block_table}, {tok_seq}, {tok_pos}, {h_kv}, {page_tokens}): ["
                );
            }
            _ => return false,
        }
        true
    }

    /// Các tên tensor arena mà lời gọi GHI (đích): `dest()` cho mọi biến
    /// thể có đích arena, thêm `indices` của Topk (đích thứ hai);
    /// PagedKvWrite không ghi arena (đích thật là `kv_cache` trong
    /// PoolMemory) nên không có tên nào. Dùng cho quy tắc khoảng sống hẹp
    /// (lần ghi đầu của mỗi tensor) ở prepare.
    fn written_names(&self) -> [Option<&str>; 2] {
        match self {
            LoweredCall::Topk {
                values, indices, ..
            } => [Some(values.as_str()), Some(indices.as_str())],
            LoweredCall::PagedKvWrite { .. } => [None, None],
            _ => [Some(self.dest()), None],
        }
    }

    /// Kernel của lời gọi có ghi TOÀN BỘ vùng đích (mọi phần tử của mọi
    /// đích arena) trước khi op kế tiếp chạy không. Quy tắc khoảng sống
    /// hẹp bỏ điền mẫu cho tensor bị ghi trước khi đọc, nên nó chỉ đúng
    /// khi op sinh ra tensor ghi đủ vùng đó; biến thể trả `false` được
    /// coi như đọc trước khi ghi (sống từ op 0, điền mẫu như cũ). Match
    /// tường minh từng biến thể để biến thể mới buộc phải quyết định lại.
    /// Theo quy ước của kernel và runner:
    /// - matmul: K = 0 vẫn ghi 0 (MM_ZERO), M/N = 0 là vùng rỗng;
    /// - dense/paged attention: hàng không có khoá được nhìn ghi +0;
    /// - mọi biến thể khác ghi từng phần tử của đích theo shape đích;
    /// - axpy đọc-ghi tại chỗ (đích cũng là toán hạng nên đã đọc trước).
    fn writes_whole_dest(&self) -> bool {
        match self {
            LoweredCall::Matmul { .. }
            | LoweredCall::Binary { .. }
            | LoweredCall::Unary { .. }
            | LoweredCall::Compare { .. }
            | LoweredCall::Cast { .. }
            | LoweredCall::Softmax { .. }
            | LoweredCall::Scalar { .. }
            | LoweredCall::Norm { .. }
            | LoweredCall::Reduce { .. }
            | LoweredCall::Embedding { .. }
            | LoweredCall::CrossEntropy { .. }
            | LoweredCall::MaskedFill { .. }
            | LoweredCall::Rope { .. }
            | LoweredCall::Argmax { .. }
            | LoweredCall::DenseAttn { .. }
            | LoweredCall::Sample { .. }
            | LoweredCall::Copy { .. }
            | LoweredCall::Topk { .. }
            | LoweredCall::PagedAttn { .. }
            | LoweredCall::PagedKvWrite { .. } => true,
        }
    }
}

/// Một dòng ra stderr. Không ghi được (stderr đã đóng, đĩa đầy) thì bỏ qua: đó chỉ là
/// kênh phụ, báo cáo và mã thoát vẫn đúng; `eprintln!` thì panic.
pub(crate) fn note(line: &str) {
    use std::io::Write as _;
    let _ = writeln!(std::io::stderr(), "{line}");
}

fn main() {
    std::process::exit(real_main());
}

fn real_main() -> i32 {
    // `args_os`: `args` panic khi một đối số không phải UTF-8.
    let args: Vec<std::ffi::OsString> = std::env::args_os().skip(1).collect();
    let CliArgs {
        #[cfg(feature = "fault-injection")]
        inject,
        inputs,
        hide_tensors,
        file,
    } = match parse_cli(&args) {
        Ok(v) => v,
        Err(message) => {
            note(USAGE);
            note(&message);
            return 2;
        }
    };
    HIDE_TENSORS.store(hide_tensors, std::sync::atomic::Ordering::Relaxed);
    let source = match std::fs::read_to_string(&file) {
        Ok(s) => s,
        Err(e) => {
            // Chưa mở session nên không có trace trả vùng; exit 2 khác exit 1
            // của lỗi run_program (lỗi CLI/IO trước session).
            let failure = DriverFailure::new(
                codes::consts::D_0407,
                format!("cannot read {}: {e}", file.display()),
                false,
            );
            note(&failure.diagnostic.render());
            return 2;
        }
    };
    // Cổng của `--input` chỉ kiểm được sau khi đọc chương trình; cổng lạ vẫn
    // là lỗi dùng (mã thoát 2, stdout rỗng).
    if let Some(message) = unknown_input_port(&source, &inputs) {
        note(USAGE);
        note(&message);
        return 2;
    }
    match run_program(
        &source,
        &file,
        #[cfg(feature = "fault-injection")]
        inject,
        &inputs,
    ) {
        Ok(report) => {
            use std::io::Write as _;
            let mut stdout = std::io::stdout().lock();
            match stdout.write_all(versions::display(&report).as_bytes()) {
                Ok(()) => 0,
                Err(e) => {
                    let failure = DriverFailure::new(
                        codes::consts::D_0407,
                        format!("cannot write report: {e}"),
                        false,
                    );
                    note(&failure.diagnostic.render());
                    trace_release();
                    1
                }
            }
        }
        Err(failure) => {
            note(&versions::display(&failure.diagnostic.render()));
            trace_release();
            1
        }
    }
}

/// Dòng usage của `mll run`, in khi lỗi dùng (mã thoát 2).
#[cfg(feature = "fault-injection")]
const USAGE: &str = "usage: mll run [--no-tensors] [--input <port>=<file.tok>]... [--inject-fault release-twice|alias-ws|kernel-error|update-error] <file.mll>";
#[cfg(not(feature = "fault-injection"))]
const USAGE: &str = "usage: mll run [--no-tensors] [--input <port>=<file.tok>]... <file.mll>";

/// `--no-tensors`: báo cáo in `...` thay cho giá trị tensor ở dòng snapshot,
/// `grad` và `param`; dòng loss, token decode và checkpoint giữ nguyên.
static HIDE_TENSORS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Cờ của `mll run`: lỗi tiêm, các cặp `--input <cổng>=<file.tok>` theo thứ
/// tự viết (mỗi cổng một lần), `--no-tensors` và đường dẫn chương trình.
struct CliArgs {
    #[cfg(feature = "fault-injection")]
    inject: Option<InjectFault>,
    inputs: Vec<PromptInput>,
    hide_tensors: bool,
    file: std::path::PathBuf,
}

/// Một cờ `--input <cổng>=<file.tok>`; đường dẫn giữ nguyên văn, tương đối
/// theo thư mục hiện hành.
#[derive(Debug, Clone)]
struct PromptInput {
    port: String,
    path: std::path::PathBuf,
}

/// Đối số là byte bất kỳ (Linux): đường dẫn chương trình và đường dẫn sau
/// `--input <cổng>=` giữ nguyên byte; cờ, tên cổng và giá trị `--inject-fault`
/// phải là UTF-8, không thì là lỗi dùng.
fn parse_cli(args: &[std::ffi::OsString]) -> Result<CliArgs, String> {
    use std::os::unix::ffi::OsStrExt as _;
    if args.first().and_then(|a| a.to_str()) != Some("run") {
        return Err("expected subcommand `run`".to_string());
    }
    let rest = &args[1..];
    #[cfg(feature = "fault-injection")]
    let mut inject = None;
    let mut inputs: Vec<PromptInput> = Vec::new();
    let mut hide_tensors = false;
    let mut file: Option<std::path::PathBuf> = None;
    let mut i = 0;
    while i < rest.len() {
        match rest[i].to_str() {
            Some("--no-tensors") => {
                hide_tensors = true;
                i += 1;
            }
            Some("--input") => {
                let value = rest.get(i + 1).ok_or("missing value for --input")?;
                let bytes = value.as_bytes();
                let (port, path) = bytes
                    .iter()
                    .position(|&b| b == b'=')
                    .map(|at| (&bytes[..at], &bytes[at + 1..]))
                    .filter(|(port, path)| !port.is_empty() && !path.is_empty())
                    .ok_or_else(|| {
                        format!(
                            "--input value {:?} must have the form <port>=<file.tok>",
                            value.to_string_lossy()
                        )
                    })?;
                let port = std::str::from_utf8(port)
                    .map_err(|_| format!("--input port in {value:?} is not valid UTF-8"))?;
                if inputs.iter().any(|p| p.port == port) {
                    return Err(format!("--input port {port:?} is given more than once"));
                }
                inputs.push(PromptInput {
                    port: port.to_string(),
                    path: std::path::PathBuf::from(std::ffi::OsStr::from_bytes(path)),
                });
                i += 2;
            }
            #[cfg(feature = "fault-injection")]
            Some("--inject-fault") => {
                let kind = rest.get(i + 1).ok_or("missing value for --inject-fault")?;
                inject = Some(match kind.to_str() {
                    Some("release-twice") => InjectFault::ReleaseTwice,
                    Some("alias-ws") => InjectFault::AliasWs,
                    Some("kernel-error") => InjectFault::KernelError,
                    Some("update-error") => InjectFault::UpdateError,
                    _ => {
                        return Err(format!(
                            "unknown inject fault {:?} (expected release-twice|alias-ws|kernel-error|update-error)",
                            kind.to_string_lossy()
                        ));
                    }
                });
                i += 2;
            }
            Some(other) if other.starts_with("--") => {
                return Err(format!("unknown flag {other:?}"));
            }
            None if rest[i].as_bytes().starts_with(b"--") => {
                return Err(format!("unknown flag {:?}", rest[i]));
            }
            _ => {
                if file.is_some() {
                    return Err("expected exactly one <file.mll>".to_string());
                }
                file = Some(std::path::PathBuf::from(&rest[i]));
                i += 1;
            }
        }
    }
    let file = file.ok_or("missing <file.mll>")?;
    Ok(CliArgs {
        #[cfg(feature = "fault-injection")]
        inject,
        inputs,
        hide_tensors,
        file,
    })
}

/// Cổng của cờ `--input` không có trong chương trình: thông điệp lỗi dùng.
/// Chương trình không parse được thì không kiểm ở đây; `run_program` báo
/// lỗi parse như cũ.
fn unknown_input_port(source: &str, inputs: &[PromptInput]) -> Option<String> {
    let program = mll_core::parser::parse(source).ok()?;
    let ports: Vec<&str> = program
        .items
        .iter()
        .filter_map(|item| match item {
            Item::Infer(d) => Some(&d.body),
            _ => None,
        })
        .flatten()
        .filter_map(|stmt| match stmt {
            Stmt::Port {
                dir: mll_core::ast::PortDir::Input,
                name,
                ..
            } => Some(name.name.as_str()),
            _ => None,
        })
        .collect();
    inputs
        .iter()
        .find(|p| !ports.contains(&p.port.as_str()))
        .map(|p| {
            format!(
                "--input port {:?} is not an input port of the program",
                p.port
            )
        })
}

/// Trace giải phóng vùng đúng thứ tự bắt buộc, luôn trên
/// stderr ở cả hai đường (thành công in SAU báo cáo, lỗi in sau dòng
/// chẩn đoán) để thứ tự quan sát được không phụ thuộc kênh. Đây là mặt
/// quan sát của thứ tự trả vùng: arena thật là `AlignedArena` tự giải phóng
/// khi rời hàm; việc trả từng khối là việc
/// của bước tích hợp vùng thật (ghi trong doc đầu module).
fn trace_release() {
    note("release scratch");
    note("release step");
    note("release request");
    note("release session");
}

/// Chạy một chương trình `.mll` đã đọc vào bộ nhớ. `Ok` trả toàn bộ báo
/// cáo để in (trace trả vùng đi stderr, xem `trace_release`); `Err` mang
/// đúng một diagnostic có tiền tố.
///
/// Thứ tự ở mức nền hiện có: biên dịch tối thiểu (parse/lower/
/// plan/verify/budget; `MLL_KERNEL_PATH` đọc ở `kernel_path_from_env` trong
/// `prepare_plan`, cùng `MLL_THREADS`; giá trị lạ là D-0404) -> init backend đúng một lần trên luồng chính (rồi pha 2 của
/// init khi kế hoạch đủ việc chạy cặp) -> mở session (query đúng một lần trên ngân sách THẬT
/// tính từ plan, cộng overhead OpenBLAS 131072 KiB cho mỗi vùng đệm OpenBLAS
/// theo M-8) -> chạy trên arena đã giữ chỗ.
fn run_program(
    source: &str,
    program_path: &std::path::Path,
    #[cfg(feature = "fault-injection")] inject: Option<InjectFault>,
    inputs: &[PromptInput],
) -> Result<String, DriverFailure> {
    // Biên dịch trước init: chương trình hỏng cú pháp/dạng chưa hạ
    // không chạm tài nguyên thật và không tốn lần init OpenBLAS.
    let program = mll_core::parser::parse(source).map_err(|e| {
        // Vị trí in cả dòng và cột (1-based, từ `Span` của lexer) lẫn byte.
        let headline = format!(
            "parse error at line {}, column {} (byte {}): {}",
            e.span.line, e.span.col, e.span.start, e.kind
        );
        DriverFailure::new(e.code(), headline, false).at(e.span)
    })?;
    // Cổng kiểm vùng nhớ và kiểu của core trước khi hạ: lỗi ngôn ngữ ra mã
    // U của chính lỗi đó; lowering chỉ còn báo giới hạn của driver.
    mll_core::check::check_program(&program).map_err(|diagnostic| DriverFailure {
        diagnostic,
        stops_session: false,
    })?;
    let lowered = lower::lower_program(&program, program_path, inputs)?;
    let prepared = prepare::prepare_plan(&lowered)?;
    // `update-error` chỉ có pha update để tiêm khi có optimizer.
    #[cfg(feature = "fault-injection")]
    if inject == Some(InjectFault::UpdateError) && prepared.train.is_none() {
        return Err(unsupported(
            "`--inject-fault update-error` needs `optimizer:` in the train block",
        ));
    }

    // Init backend: đúng một lần, trên luồng chính,
    // sau biên dịch và trước mọi cấp phát của session. `check_ready`
    // không tự init nên driver gọi tường minh ở đây.
    // FTZ/DAZ cho phần chạy: đặt sau biên dịch (hằng số dưới chuẩn vẫn đọc đúng) và
    // trước khi tạo luồng nào, để pool, luồng OpenBLAS và luồng matmul thừa hưởng.
    // SAFETY: hàm C chỉ đổi hai bit FTZ, DAZ trong MXCSR của luồng này.
    unsafe { mll_backend_cpu::kernels::mll_fp_set_ftz_daz() };
    let mut warmup = WarmupBuffer::new();
    if let Err(e) = blas_init::init(&mut warmup) {
        return Err(DriverFailure::new(
            e.code
                .to_code()
                .expect("init code always maps to a registered code"),
            format!("backend init failed: {e:?}"),
            true,
        ));
    }
    drop(warmup);
    // Pha 2 của init: worker BLAS `mll-blas-1` và ấm đồng thời,
    // ngay sau init Ok, vẫn trên luồng chính và trước session, chỉ khi kế hoạch
    // có đủ việc chạy cặp để bù chi phí ấm (`plan_wants_blas_pair`). Chương
    // trình khác giữ đúng hành vi trước đó: một luồng gọi OpenBLAS, không thêm
    // luồng hay vùng đệm, ngân sách ×1, không tốn chừng 13 ms ấm (65 ms bản debug).
    // Err xử lý như init hỏng; Ok(Sequential(_)) chạy tiếp tuần tự như cũ.
    if plan_wants_blas_pair(&prepared)
        && let Err(e) = blas_init::init_parallel()
    {
        return Err(DriverFailure::new(
            e.code
                .to_code()
                .expect("init code always maps to a registered code"),
            format!("backend init failed: init_parallel: {e:?}"),
            true,
        ));
    }

    // Lane gpu: Vulkan init SAU init OpenBLAS (driver sinh luồng, còn OpenBLAS đòi
    // một luồng). Không dùng được thì dừng ở đây, không lùi về CPU.
    let gpu_device = if prepared.gpu {
        let device = mll_backend_cpu::gpu::init()
            .map_err(|e| DriverFailure::new(e.code(), format!("MLL_KERNEL_PATH=gpu: {e}"), true))?;
        Some(device)
    } else {
        None
    };

    let pool_cfg = paged_config_for(lowered.infer_decode.as_ref());

    // Mở session: cổng BLAS -> query đúng một lần trên
    // ngân sách thật -> giữ chỗ arena step. Overhead OpenBLAS (M-8):
    // 131072 KiB (`CPU_FIXED_OVERHEAD_BYTES`) cho mỗi vùng đệm OpenBLAS đã ánh
    // xạ, tức nhân `blas_init::openblas_regions()` (1 khi chỉ init, 2 khi pha 2
    // `Enabled`; tối thiểu 1).
    let blocks = prepared.blocks;
    let arena_len = prepared.arena_len;
    let arena_align = prepared.plan.alignment_bytes;
    let mut reserved_arena: Option<arena::AlignedArena> = None;
    let query = CpuMemoryQuery;
    open_session(
        &query,
        &blocks,
        mll_core::plan::CPU_FIXED_OVERHEAD_BYTES
            .saturating_mul(blas_init::openblas_regions().max(1))
            // Bộ nhớ thiết bị của matmul lớn nhất lên GPU (0 ngoài lane gpu); GPU
            // tích hợp lấy nó từ RAM hệ thống. Matmul vượt trần buffer của thiết bị chạy
            // trên CPU nên không tính quá trần đó.
            .saturating_add(
                prepared
                    .gpu_device_bytes
                    .min(gpu_device.map_or(0, |d| d.max_buffer_bytes)),
            ),
        || {
            reserved_arena = arena::AlignedArena::zeroed(arena_len, arena_align);
            Ok(())
        },
    )
    .map_err(driver_failure_from_dispatch)?;
    let mut arena = reserved_arena.ok_or_else(|| {
        DriverFailure::new(
            codes::consts::R_0111,
            format!(
                "step arena of {arena_len} bytes at alignment {arena_align} cannot be allocated"
            ),
            false,
        )
    })?;

    // Pool metadata tạo sau khi session đã mở (đã tính vào ngân sách);
    // constructor kiểm lại ngân sách metadata trước cấp phát
    // (R-0110 khi thiếu) nên không caller nào bỏ qua được bước charge.
    let mut paged_pool = PagedPool::new_with_budget(pool_cfg, prepared.blocks.paged_metadata_bytes)
        .map_err(|e| {
            let stops = matches!(e.code(), mll_core::paged::PagedCode::X0240);
            DriverFailure::new(
                mll_core::diag::Code::new(e.code().prefix(), e.code().number())
                    .expect("paged code number is within four digits and registered"),
                format!("paged pool init failed: {e}"),
                stops,
            )
        })?;

    let report = execute::execute_lowered(
        &prepared,
        &mut arena,
        &mut paged_pool,
        #[cfg(feature = "fault-injection")]
        inject,
    )?;
    if let Some(device) = gpu_device {
        note(&format!(
            "gpu: {} matmul call(s) on {} (driver {}); other matmuls (small, thin, over a device limit, non-f32, backward) ran on the CPU",
            mll_backend_cpu::gpu::matmul_calls(),
            device.name,
            device.driver()
        ));
    }
    // Có sinh mã: một dòng tóm tắt cuối lượt, cùng kiểu với dòng của làn gpu.
    let codegen = mll_backend_cpu::codegen::mode();
    if codegen != CodegenMode::Off {
        let s = mll_backend_cpu::codegen::stats();
        let lane = if prepared.gpu {
            "gpu"
        } else if prepared.plan.kernel_path == KernelPath::Fast {
            "fast"
        } else {
            "ref"
        };
        note(&format!(
            "codegen: backend={} lane={lane} fused_groups={} fused_ops={} adamw_steps={}",
            codegen.name(),
            s.fused_groups,
            s.fused_ops,
            s.adamw_steps
        ));
    }
    // Cảnh báo cũng có thể chứa tên nội bộ: bỏ dấu như báo cáo.
    for warning in &lowered.warnings {
        note(&versions::display(warning));
    }
    if let Some(warning) = prepared.driver_filled_warning() {
        note(&versions::display(&warning));
    }
    // Cảnh báo `--input` bị bỏ qua chỉ in khi chạy thành công.
    if let Some(warning) = lowered
        .infer_decode
        .as_ref()
        .and_then(|d| d.ignored_input_warning.as_deref())
    {
        note(&versions::display(warning));
    }
    trace_release();
    Ok(report)
}

/// Cấu hình paged pool cố định của driver — nguồn duy nhất cho cả pool
/// thật mở ở `run_program` lẫn khối ngân sách tính ở prepare, để hai
/// nơi không lệch nhau. Chương trình khai `KvCache` đổi số trang theo cache của
/// nó (`paged_config_for`).
fn driver_paged_config() -> PagedConfig {
    PagedConfig {
        pages: 1024,
        page_tokens: 16,
        max_sequences: 8,
        max_pages_per_seq: 64,
        admission: Admission::ReserveMax,
    }
}

/// Cấu hình pool của một chương trình: khai `KvCache` thì pool vừa đủ cho cache
/// đó, còn lại là cấu hình cố định của driver. Prepare và `run_program` cùng gọi
/// hàm này.
fn paged_config_for(decode: Option<&InferDecode>) -> PagedConfig {
    decode
        .and_then(|d| d.cache.as_ref())
        .map_or_else(driver_paged_config, |cache| cache.pool_config())
}

fn paged_metadata_bytes(cfg: &PagedConfig) -> u64 {
    // Một công thức duy nhất ở core (`PagedPool::metadata_bytes`) để số
    // byte charge vào ngân sách không lệch với số byte constructor kiểm.
    PagedPool::metadata_bytes(cfg)
}

/// Tên được đọc trước khi có lời gọi nào ghi nó, theo thứ tự đọc lần đầu:
/// giá trị đầu của nó đến từ ngoài (driver, checkpoint, dataset hay
/// initializer), không từ op nào.
fn input_names(calls: &[LoweredCall]) -> Vec<&str> {
    let mut seen: HashSet<&str> = HashSet::new();
    let mut inputs = Vec::new();
    for call in calls {
        for name in call.operand_names() {
            if seen.insert(name) {
                inputs.push(name);
            }
        }
        seen.extend(call.written_names().into_iter().flatten());
    }
    inputs
}

/// `load_checkpoint` có cấp giá trị đầu cho `name` không.
fn loaded_by(load: Option<&CheckpointIo>, name: &str) -> bool {
    load.is_some_and(|load| load.covers(name))
}

/// Mọi paged op của chương trình dùng chung một pool KV, mà mỗi op tự tính
/// bố trí trang từ `(page_tokens, h_kv, D)` của nó: khác nhau thì op này đọc
/// nhầm chỗ op kia ghi và ra 0 mà không báo. Giá trị < 1 để planner chối.
fn check_paged_shared_layout(calls: &[LoweredCall], spans: &[Span]) -> Result<(), DriverFailure> {
    let mut first: Option<(String, (i64, i64, u64))> = None;
    for (call, &span) in calls.iter().zip(spans) {
        let (op, layout) = match call {
            LoweredCall::PagedKvWrite {
                block_table,
                page_tokens,
                h_kv,
                cols,
                ..
            } => (
                format!("paged_kv_write with block_table {block_table}"),
                (*page_tokens, *h_kv, *cols),
            ),
            LoweredCall::PagedAttn {
                dest,
                page_tokens,
                h_kv,
                cols,
                ..
            } => (
                format!("{dest} = paged_attention"),
                (*page_tokens, *h_kv, *cols),
            ),
            _ => continue,
        };
        if layout.0 < 1 || layout.1 < 1 {
            continue;
        }
        match &first {
            Some((other, expected)) => {
                if *expected != layout {
                    let (t0, h0, d0) = *expected;
                    let (t, h, d) = layout;
                    return Err(unsupported(format!(
                        "{other} has page_tokens = {t0}, h_kv = {h0}, D = {d0} but {op} has page_tokens = {t}, h_kv = {h}, D = {d}: all paged ops of a program share one KV pool, so they need the same page_tokens, h_kv and D"
                    ))
                    .at(span));
                }
            }
            None => first = Some((op, layout)),
        }
    }
    Ok(())
}

/// Driver chưa cấp trang thật cho paged op: `block_table` không nạp thì chỉ
/// khối 0 trỏ một trang (trang 0), vừa `page_tokens` token; mục còn lại là -1.
/// Cần quá số đó thì chối ngay lúc hạ (không thì kernel chối lúc chạy, xem
/// `paged_page_failure`). Hai bảng khác tên mà một bảng không nạp thì KV của
/// hai bên đè nhau trên trang 0. Giá trị nạp từ checkpoint kiểm trước khi chạy
/// (`check_paged_tables`), giá trị do op tính do kernel kiểm; chồng trang giữa
/// hai bảng được ghi, gồm bảng do op tính, kiểm lúc chạy (`execute::PageOwners`).
fn check_paged_page_limit(
    calls: &[LoweredCall],
    spans: &[Span],
    load: Option<&CheckpointIo>,
    inits: &HashMap<String, mll_core::schema::WeightInit>,
) -> Result<(), DriverFailure> {
    // Bảng trang của `KvCache` do vòng decode ghi, trang do pool cấp.
    if calls.iter().any(|c| c.cache().is_some()) {
        return Ok(());
    }
    // Tập tên: `supplied` chạy cho từng paged op, quét `Vec` là bậc hai.
    let inputs: HashSet<&str> = input_names(calls).into_iter().collect();
    let supplied = |name: &str| !inputs.contains(&name) || loaded_by(load, name);
    let mut tables: Vec<&str> = Vec::new();
    // Câu đầu dùng từng bảng, song song với `tables`.
    let mut table_spans: Vec<Span> = Vec::new();
    for (call, &span) in calls.iter().zip(spans) {
        let block_table = match call {
            LoweredCall::PagedKvWrite { block_table, .. }
            | LoweredCall::PagedAttn { block_table, .. } => block_table.as_str(),
            _ => continue,
        };
        if !tables.contains(&block_table) {
            tables.push(block_table);
            table_spans.push(span);
        }
    }
    let missing = tables
        .iter()
        .copied()
        .zip(table_spans)
        .find(|&(t, _)| !supplied(t) && !inits.contains_key(t));
    if let Some((missing, span)) = missing
        && let Some(other) = tables.iter().copied().find(|&t| t != missing)
    {
        return Err(unsupported(format!(
            "block tables {missing} and {other}: {missing} is not loaded, so the driver maps only block 0 to a page (page 0), where the KV of one table can overwrite the other's; load {missing} and {other} with load_checkpoint"
        ))
        .at(span));
    }
    for (call, &span) in calls.iter().zip(spans) {
        let (op, block_table, page_tokens, tokens) = match call {
            LoweredCall::PagedKvWrite {
                block_table,
                page_tokens,
                tok_rows,
                ..
            } => ("paged_kv_write", block_table, *page_tokens, *tok_rows),
            LoweredCall::PagedAttn {
                block_table,
                ctx_len,
                page_tokens,
                tok_rows,
                ..
            } if !supplied(ctx_len) && !inits.contains_key(ctx_len) => {
                ("paged_attention", block_table, *page_tokens, *tok_rows)
            }
            _ => continue,
        };
        // `page_tokens < 1` do planner chối.
        let page = u64::try_from(page_tokens).unwrap_or(0);
        if !supplied(block_table) && page > 0 && tokens > page {
            return Err(unsupported(format!(
                "{op}: {tokens} tokens do not fit: {block_table} is not loaded, so the driver maps only block 0 to a page, which holds page_tokens = {page} tokens; load {block_table} with load_checkpoint or raise page_tokens to at least {tokens}"
            ))
            .at(span));
        }
    }
    Ok(())
}

/// Lấy cấu hình đã phân giải của một khối train/infer vào `memory`,
/// `optimizer` và `epochs`, kèm các giới hạn của driver (N-0043): mọi khối
/// hạ vào cùng một kế hoạch nên tối đa một khối có `memory:`, một khối có
/// `optimizer:` và một khối có `epochs:` mỗi chương trình; `debug_poison:
/// true` chưa được driver thi hành; pool paged của driver cố định
/// (`driver_paged_config`) nên `InferMemory` phải có `max_sequences` không
/// quá số slot của pool, `page_tokens` bằng của pool và `admission` là
/// `reserve_max` như pool.
///
/// `span_of` cho vị trí của một field cấu hình trong khối.
fn take_block_config(
    block: &BlockConfig,
    span_of: impl Fn(&str) -> Option<Span>,
    memory: &mut Option<MemoryCfg>,
    optimizer: &mut Option<OptimizerCfg>,
    epochs: &mut Option<u64>,
) -> Result<(), DriverFailure> {
    if let Some(opt) = &block.optimizer {
        if optimizer.is_some() {
            return Err(unsupported(
                "only one train block with `optimizer:` per program is lowered",
            )
            .at(span_of("optimizer")));
        }
        *optimizer = Some(opt.clone());
    }
    if let Some(n) = block.epochs {
        if epochs.is_some() {
            return Err(
                unsupported("only one train block with `epochs:` per program is lowered")
                    .at(span_of("epochs")),
            );
        }
        *epochs = Some(n);
    }
    let Some(cfg) = &block.memory else {
        return Ok(());
    };
    check_memory_config(cfg, memory.is_some()).at(span_of("memory"))?;
    *memory = Some(cfg.clone());
    Ok(())
}

/// Phần của `memory:` mà driver chưa làm được; `taken` khi một khối trước đã khai
/// `memory:`.
fn check_memory_config(cfg: &MemoryCfg, taken: bool) -> Result<(), DriverFailure> {
    if taken {
        return Err(unsupported(
            "only one train/infer block with `memory:` per program is lowered",
        ));
    }
    let debug_poison = match cfg {
        MemoryCfg::Train(t) => t.debug_poison,
        MemoryCfg::Infer(i) => i.debug_poison,
    };
    if debug_poison {
        return Err(unsupported(
            "`debug_poison: true` is not executed by the driver yet",
        ));
    }
    if let MemoryCfg::Infer(i) = cfg {
        let pool = driver_paged_config();
        if i.max_sequences > pool.max_sequences {
            return Err(unsupported(format!(
                "InferMemory max_sequences {} exceeds the driver's fixed paged pool of {} sequences",
                i.max_sequences, pool.max_sequences
            )));
        }
        if i.page_tokens != pool.page_tokens {
            return Err(unsupported(format!(
                "InferMemory page_tokens {} differs from the driver's fixed paged pool page_tokens {}",
                i.page_tokens, pool.page_tokens
            )));
        }
        if i.admission != mll_core::schema::Admission::ReserveMax {
            return Err(unsupported(
                "InferMemory admission must be Admission.reserve_max, the driver's fixed paged pool policy",
            ));
        }
    }
    Ok(())
}

/// `PlanConfig` của kế hoạch: không có `memory:` thì cấu hình mặc định của
/// driver (1 GiB, căn 64); có thì budget, căn lề và các trường paged của
/// khối đó. Căn lề backend luôn 64 (căn lề hiệu dụng là số lớn hơn).
fn plan_config_for(memory: Option<&MemoryCfg>) -> PlanConfig {
    let mut config = match memory {
        None => {
            let mut c = PlanConfig::train(1 << 30);
            c.declared_alignment = 64;
            c
        }
        Some(MemoryCfg::Train(t)) => {
            let mut c = PlanConfig::train(t.budget);
            c.declared_alignment = t.alignment;
            c.debug_poison = t.debug_poison;
            c
        }
        Some(MemoryCfg::Infer(i)) => {
            let mut c = PlanConfig::infer(i.budget, i.paged_budget, i.max_sequences);
            c.page_tokens = i.page_tokens;
            c.declared_alignment = i.alignment;
            c.debug_poison = i.debug_poison;
            c.admission = match i.admission {
                mll_core::schema::Admission::ReserveMax => {
                    mll_core::plan::AdmissionPolicy::ReserveMax
                }
                mll_core::schema::Admission::OnDemand => mll_core::plan::AdmissionPolicy::OnDemand,
            };
            c
        }
    };
    config.backend_alignment = 64;
    config
}

/// Đăng ký một `Field` tensor vào bảng đã khai báo: nhánh `Field` của
/// [`lower::lower_program`] với các kiểm dtype/scalar/khởi tạo/trùng tên (chốt
/// i64 ở ghi chú dưới).
fn insert_declared_tensor_field(
    field: &mll_core::ast::Field,
    declared: &mut HashMap<String, DeclaredTensor>,
    weight_init: bool,
) -> Result<(), DriverFailure> {
    let Some(ty) = &field.ty else {
        // Field cấu hình lạ (batch, shuffle...): nêu đúng tên field.
        return Err(unsupported(format!(
            "field `{}` without a declared tensor type is not lowered yet (configuration fields lowered here: `memory`, `optimizer`, `can_fail`, and `epochs` in train blocks)",
            field.name.name
        )));
    };
    let dtype = parse_dtype(&ty.dtype.name)?;
    let dims = ty
        .dims
        .as_ref()
        .ok_or_else(|| unsupported("tensor without dimensions is not lowered yet"))?;
    let (rows, cols, ndim) = fixed_shape(dims)?;
    // i64 được
    // thêm riêng ngay tại đây cho scalar (`i64[]`, đích của argmax), 2-D
    // (`i64[R, 1]`, đích của sample), idx của embedding và tensor
    // input/target nạp từ tok — KHÔNG thêm i64 vào CAST_DTYPES
    // nên cast vẫn chối i64 cả hai phía, và mọi op khác vẫn chối toán
    // hạng i64 theo kiểm dtype riêng của từng lowering.
    if !in_cast_dtypes(dtype) && dtype != DType::I64 {
        return Err(unsupported(format!(
            "driver lowers only f32, bf16, f16, i32 and bool tensor fields (plus i64 fields for argmax/sample dest; found {})",
            dtype_name(dtype)
        )));
    }
    // Scalar field: `f32[]` và `i64[]` được hạ;
    // bool/other scalar vẫn bị từ chối tường minh.
    if ndim == 0 && dtype != DType::F32 && dtype != DType::I64 {
        return Err(unsupported(format!(
            "scalar tensor fields must be f32 or i64 (found {})",
            dtype_name(dtype)
        )));
    }
    // Tensor 1-D: chỉ chỉ số i64/i32 (`idx` của embedding, `target`
    // của cross_entropy, input/target nạp từ tok); số thực 1-D chưa nhận.
    if ndim == 1 && dtype != DType::I64 && dtype != DType::I32 {
        return Err(unsupported(format!(
            "one-dimensional tensor fields must be i64 or i32 (found {})",
            dtype_name(dtype)
        )));
    }
    // Khởi tạo trọng số `normal`/`uniform`/`zeros`/`ones` ở khối train được
    // nhận; mọi initializer khác vẫn bị chối như cũ.
    if field.value.is_some() && !weight_init {
        return Err(unsupported(
            "initializer expressions on tensor fields are not lowered yet",
        ));
    }
    if declared
        .insert(
            field.name.name.clone(),
            DeclaredTensor {
                rows,
                cols,
                dtype,
                ndim,
            },
        )
        .is_some()
    {
        return Err(DriverFailure::new(
            codes::consts::U_0205,
            format!("duplicate tensor name {}", field.name.name),
            false,
        ));
    }
    Ok(())
}

/// Tên variant của một câu lệnh, dùng trong mọi lỗi `unsupported` của
/// đường infer decode để thông báo luôn nêu rõ dạng câu đã bị chối.
fn stmt_name(stmt: &Stmt) -> &'static str {
    match stmt {
        Stmt::Field(_) => "Field",
        Stmt::Port { .. } => "Port",
        Stmt::Assign { .. } => "Assign",
        Stmt::AssignPair { .. } => "AssignPair",
        Stmt::Expr(_) => "Expr",
        Stmt::StopWhen { .. } => "StopWhen",
        Stmt::Repeat { .. } => "Repeat",
        Stmt::Sequence { .. } => "Sequence",
        Stmt::After { .. } => "After",
    }
}

/// Khối infer có `sequence` đã tách phần của vòng decode: `stmts` là
/// danh sách câu phẳng cho vòng hạ chung của `lower_program` (câu đỉnh khối
/// trừ cổng, thân `repeat` thay vào chỗ của `sequence` ở
/// `body_start..body_end`, chỉ gồm câu gán và lời gọi ghi KV; `s.last`, `s.pos`
/// và các câu của `KvCache` đã đổi sang tensor nội bộ); các trường còn lại là
/// cổng, số lần lặp, đích được append, eos của `stop when` và các cache.
struct DecodeBlock {
    /// Vị trí của tên sequence và của câu append.
    seq_span: Span,
    append_span: Span,
    stmts: Vec<Stmt>,
    body_start: usize,
    body_end: usize,
    seq_name: String,
    input_name: String,
    input_bound: u64,
    output_name: String,
    output_bound: u64,
    count: u64,
    next_name: String,
    eos: Option<u64>,
    caches: kv_cache::Caches,
}

/// Member đọc được của sequence, đều là tensor nội bộ i64 `[1]`: token cuối và
/// vị trí của nó.
const SEQUENCE_MEMBERS: [&str; 2] = ["last", "pos"];

/// Tên tensor nội bộ của `s.<member>`: chứa dấu chấm, lexer không cho trong tên
/// người dùng nên không trùng tensor nào khác; báo cáo in đúng `s.last`, `s.pos`.
fn sequence_member_name(seq: &str, member: &str) -> String {
    format!("{seq}.{member}")
}

/// Tên mà câu gán của thân `repeat` ghi, mỗi tên một lần, theo thứ tự xuất
/// hiện. Tên khai báo ngay trong thân là của riêng từng bước nên không tính.
fn loop_targets(body: &[Stmt]) -> Vec<&str> {
    let declared: HashSet<&str> = body
        .iter()
        .filter_map(|s| match s {
            Stmt::Field(field) => Some(field.name.name.as_str()),
            _ => None,
        })
        .collect();
    let mut names: Vec<&str> = Vec::new();
    // Kèm `names` để kiểm trùng không quét lại danh sách.
    let mut seen: HashSet<&str> = HashSet::new();
    for stmt in body {
        let targets: Vec<&str> = match stmt {
            Stmt::Assign { target, .. } => match &target.kind {
                ExprKind::Name(name) => vec![name.as_str()],
                _ => Vec::new(),
            },
            Stmt::AssignPair { targets, .. } => targets.iter().map(|t| t.name.as_str()).collect(),
            _ => Vec::new(),
        };
        for name in targets {
            if !declared.contains(name) && seen.insert(name) {
                names.push(name);
            }
        }
    }
    names
}

/// Tên callee của giá trị một câu (bỏ `keep` bọc ngoài): `Assign`,
/// `AssignPair`, field có initializer hay câu biểu thức là lời gọi tên thuần.
fn stmt_callee(stmt: &Stmt) -> Option<&str> {
    let value = match stmt {
        Stmt::Assign { value, .. } | Stmt::AssignPair { value, .. } | Stmt::Expr(value) => value,
        Stmt::Field(field) => field.value.as_ref()?,
        _ => return None,
    };
    let mut value = value;
    while let ExprKind::Keep(inner) = &value.kind {
        value = inner.as_ref();
    }
    match &value.kind {
        ExprKind::Call { callee, .. } => match &callee.kind {
            ExprKind::Name(name) => Some(name.as_str()),
            _ => None,
        },
        _ => None,
    }
}

/// Đổi mọi `<seq>.last`, `<seq>.pos` trong biểu thức thành tên tensor nội bộ.
fn rename_sequence_members(expr: &mut mll_core::ast::Expr, seq: &str) {
    let internal = match &expr.kind {
        ExprKind::Member { base, member }
            if SEQUENCE_MEMBERS.contains(&member.name.as_str())
                && matches!(&base.kind, ExprKind::Name(n) if n == seq) =>
        {
            Some(sequence_member_name(seq, &member.name))
        }
        _ => None,
    };
    if let Some(internal) = internal {
        expr.kind = ExprKind::Name(internal);
        return;
    }
    match &mut expr.kind {
        ExprKind::Member { base, .. } => rename_sequence_members(base, seq),
        ExprKind::Call { callee, args } => {
            rename_sequence_members(callee, seq);
            for arg in args {
                rename_sequence_members(arg, seq);
            }
        }
        ExprKind::Keep(inner) | ExprKind::Neg(inner) => rename_sequence_members(inner, seq),
        ExprKind::Quantity { value, .. } | ExprKind::Named { value, .. } => {
            rename_sequence_members(value, seq)
        }
        ExprKind::StructLit { fields, .. } => {
            for field in fields {
                if let Some(value) = &mut field.value {
                    rename_sequence_members(value, seq);
                }
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            rename_sequence_members(lhs, seq);
            rename_sequence_members(rhs, seq);
        }
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Str(_)
        | ExprKind::Bool(_)
        | ExprKind::Name(_) => {}
    }
}

/// Tách khối `infer` có `sequence`:
///
/// ```text
/// infer M {
///     input prompt: i64[seq <= 512]
///     output tokens: i64[gen <= 64]
///     wte: f32[8, 4]
///     w_out: f32[4, 8]
///     load_checkpoint("m.ckpt", wte, w_out)
///     sequence s from prompt {
///         kv: KvCache { heads: 1, head_dim: 4, max_tokens: 520 }
///         repeat 8 times {
///             x = embedding(s.last, wte)
///             kv.append(keep x, keep x)
///             y = attend(x, kv, 1.0)
///             logits = y @ w_out
///             next = argmax(logits)
///             tokens.append(keep next)
///             stop when next == 3
///         }
///     }
/// }
/// ```
///
/// Cổng i64 một chiều có cận vào `declared` (input `[1, B]`, output `[B, 1]`)
/// như slot giữ chỗ; đúng một cổng mỗi hướng, đúng một `sequence` với `from`
/// là cổng input và thân là các `KvCache` (không bắt buộc) rồi đúng một
/// `repeat <Int>`, `count` không vượt sức chứa output (U-0304). Thân `repeat`: câu
/// gán và câu của `KvCache` (`kv_cache.rs`), hạ ở vòng chung, rồi đúng một
/// `<output>.append(keep next)`, rồi tối đa một `stop when next == <Int>`.
/// `load_checkpoint` chỉ ở đỉnh khối; `sample` ở đỉnh khối và `paged_*` ở bất
/// kỳ đâu trong khối là N-0043. `s.last`, `s.pos` vào `declared` như tensor i64
/// `[1]`.
fn decode_block(
    decl: &mll_core::ast::InferDecl,
    declared: &mut HashMap<String, DeclaredTensor>,
) -> Result<DecodeBlock, DriverFailure> {
    // Thứ tự bốn pha cũng là thứ tự kiểm lỗi.
    let DecodePorts {
        input_name,
        input_bound,
        output_name,
        output_bound,
        seq_name,
        from_expr,
        seq_body,
    } = decode_ports(decl, declared)?;
    let seq = seq_name.name.as_str();
    let seq_span = seq_name.span;
    let (mut caches, seq_body) = kv_cache::Caches::split(seq, seq_body).at(seq_span)?;
    let (count, repeat_body) = decode_repeat_header(
        seq_name,
        from_expr,
        seq_body,
        &input_name,
        &output_name,
        output_bound,
    )
    .at(seq_span)?;
    caches.check_capacity(input_bound, count)?;
    let RepeatBody { body, next, eos } =
        decode_repeat_body(repeat_body, seq, &mut caches, &output_name)
            .at(seq_body.first().map(Stmt::span))?;
    // `decode_repeat_body` đã đòi có append.
    let (next_name, append_span) = next.unwrap_or_else(|| (String::new(), seq_span));
    let (stmts, body_start, body_end) = decode_flat_stmts(decl, body)?;
    for member in SEQUENCE_MEMBERS {
        declared.insert(
            sequence_member_name(seq, member),
            DeclaredTensor {
                rows: 1,
                cols: 1,
                dtype: DType::I64,
                ndim: 1,
            },
        );
    }
    caches.declare(declared);
    Ok(DecodeBlock {
        seq_span,
        append_span,
        stmts,
        body_start,
        body_end,
        seq_name: seq.to_string(),
        input_name,
        input_bound,
        output_name,
        output_bound,
        count,
        next_name,
        eos,
        caches,
    })
}

/// Hai cổng và `sequence` của khối decode (kết quả của `decode_ports`); ba
/// trường cuối mượn từ AST.
struct DecodePorts<'a> {
    input_name: String,
    input_bound: u64,
    output_name: String,
    output_bound: u64,
    seq_name: &'a mll_core::ast::Ident,
    from_expr: &'a mll_core::ast::Expr,
    seq_body: &'a [Stmt],
}

/// Pha 1 của `decode_block`: duyệt câu đỉnh khối, kiểm từng cổng rồi ghi nó vào
/// `declared`, giữ `sequence`; duyệt xong mới báo thiếu cổng input, cổng output
/// hay `sequence` (theo đúng thứ tự này).
fn decode_ports<'a>(
    decl: &'a mll_core::ast::InferDecl,
    declared: &mut HashMap<String, DeclaredTensor>,
) -> Result<DecodePorts<'a>, DriverFailure> {
    let mut input_port: Option<(String, u64)> = None;
    let mut output_port: Option<(String, u64)> = None;
    let mut sequence: Option<SequenceParts<'a>> = None;
    for stmt in &decl.body {
        decode_port_stmt(
            stmt,
            declared,
            [&mut input_port, &mut output_port],
            &mut sequence,
        )
        .at(stmt.span())?;
    }
    let Some((input_name, input_bound)) = input_port else {
        return Err(unsupported(
            "infer decode requires exactly one input port (found 0)",
        ));
    };
    let Some((output_name, output_bound)) = output_port else {
        return Err(unsupported(
            "infer decode requires exactly one output port (found 0)",
        ));
    };
    let Some((seq_name, from_expr, seq_body)) = sequence else {
        return Err(unsupported(
            "infer decode requires exactly one sequence in the infer body (found 0)",
        ));
    };
    Ok(DecodePorts {
        input_name,
        input_bound,
        output_name,
        output_bound,
        seq_name,
        from_expr,
        seq_body,
    })
}

/// `sequence` của khối infer: tên, biểu thức `from` và thân.
type SequenceParts<'a> = (
    &'a mll_core::ast::Ident,
    &'a mll_core::ast::Expr,
    &'a Vec<Stmt>,
);

/// Một câu đỉnh khối ở lần duyệt của `decode_ports`.
fn decode_port_stmt<'a>(
    stmt: &'a Stmt,
    declared: &mut HashMap<String, DeclaredTensor>,
    [input_port, output_port]: [&mut Option<(String, u64)>; 2],
    sequence: &mut Option<SequenceParts<'a>>,
) -> Result<(), DriverFailure> {
    match stmt {
        Stmt::Port { dir, name, ty, .. } => {
            let dir_word = match dir {
                mll_core::ast::PortDir::Input => "input",
                mll_core::ast::PortDir::Output => "output",
            };
            let dtype = parse_dtype(&ty.dtype.name)?;
            if dtype != DType::I64 {
                return Err(unsupported(format!(
                    "infer {dir_word} port {} must be i64 (found {})",
                    name.name,
                    dtype_name(dtype)
                )));
            }
            let bound = match ty.dims.as_deref() {
                Some(
                    [
                        mll_core::ast::Dim::Named {
                            max: Some(bound), ..
                        },
                    ],
                ) => *bound,
                _ => {
                    return Err(unsupported(format!(
                        "infer {dir_word} port {} must declare one named dimension with an upper bound (`i64[seq <= 512]` for input, `i64[gen <= 64]` for output)",
                        name.name
                    )));
                }
            };
            let slot = match dir {
                mll_core::ast::PortDir::Input => input_port,
                mll_core::ast::PortDir::Output => output_port,
            };
            if slot.is_some() {
                return Err(unsupported(format!(
                    "infer decode requires exactly one {dir_word} port (found a second `{}`)",
                    name.name
                )));
            }
            if declared.contains_key(&name.name) {
                return Err(DriverFailure::new(
                    codes::consts::U_0205,
                    format!("duplicate tensor name {}", name.name),
                    false,
                ));
            }
            let tensor = match dir {
                mll_core::ast::PortDir::Input => DeclaredTensor {
                    rows: 1,
                    cols: bound,
                    dtype: DType::I64,
                    ndim: 2,
                },
                mll_core::ast::PortDir::Output => DeclaredTensor {
                    rows: bound,
                    cols: 1,
                    dtype: DType::I64,
                    ndim: 2,
                },
            };
            declared.insert(name.name.clone(), tensor);
            *slot = Some((name.name.clone(), bound));
        }
        Stmt::Sequence {
            name, from, body, ..
        } => {
            if sequence.is_some() {
                return Err(unsupported(
                    "infer decode requires exactly one sequence in the infer body (found a second sequence)",
                ));
            }
            *sequence = Some((name, from, body));
        }
        // Câu đỉnh khối còn lại đi vòng hạ chung (xem lần duyệt thứ hai ở
        // `decode_flat_stmts`).
        _ => {}
    }
    Ok(())
}

/// Pha 2 của `decode_block`: `from` phải là tên cổng input, thân `sequence`
/// đúng một `repeat <Int>` với số lần lặp dương, không vượt sức chứa output
/// (U-0304). Trả số lần lặp và thân `repeat`.
fn decode_repeat_header<'a>(
    seq_name: &mll_core::ast::Ident,
    from_expr: &mll_core::ast::Expr,
    seq_body: &'a [Stmt],
    input_name: &str,
    output_name: &str,
    output_bound: u64,
) -> Result<(u64, &'a [Stmt]), DriverFailure> {
    let from_name = match &from_expr.kind {
        ExprKind::Name(n) => n.clone(),
        _ => {
            return Err(unsupported(format!(
                "infer sequence {} `from` must be the plain name of the input port",
                seq_name.name
            )));
        }
    };
    if from_name != input_name {
        // `{:?}` thoát ký tự dấu khối nên bỏ dấu trước.
        return Err(unsupported(format!(
            "infer sequence {} `from` {:?} does not match input port {:?}",
            seq_name.name,
            versions::display(&from_name),
            versions::display(input_name)
        )));
    }
    if seq_body.len() != 1 {
        let names: Vec<&str> = seq_body.iter().map(stmt_name).collect();
        return Err(unsupported(format!(
            "infer sequence {} body must contain exactly one `repeat` statement (found {} statement(s): {})",
            seq_name.name,
            seq_body.len(),
            names.join(", ")
        )));
    }
    let (count_expr, repeat_body) = match &seq_body[0] {
        Stmt::Repeat { count, body, .. } => (count, body),
        other => {
            return Err(unsupported(format!(
                "infer sequence {} body must be a single `repeat` statement (found {})",
                seq_name.name,
                stmt_name(other)
            )));
        }
    };
    let count = match &count_expr.kind {
        ExprKind::Int(v) => *v,
        _ => {
            return Err(unsupported(
                "infer repeat count must be a positive unsigned integer literal",
            )
            .at(count_expr.span));
        }
    };
    if count == 0 {
        return Err(unsupported(
            "infer repeat count must be a positive unsigned integer literal (found 0)",
        )
        .at(count_expr.span));
    }
    if count > output_bound {
        return Err(DriverFailure::new(
            codes::consts::U_0304,
            format!(
                "infer repeat count {count} exceeds output capacity {output_bound} (output port {output_name} bound gen <= {output_bound})"
            ),
            false,
        )
        .at(count_expr.span));
    }
    Ok((count, repeat_body))
}

/// Pha 3 của `decode_block`: tách thân `repeat`, câu gán và câu của `KvCache` vào
/// `body` (đã đổi sang tensor nội bộ), append và stop when để riêng.
fn decode_repeat_body(
    repeat_body: &[Stmt],
    seq: &str,
    caches: &mut kv_cache::Caches,
    output_name: &str,
) -> Result<RepeatBody, DriverFailure> {
    let mut out = RepeatBody::default();
    for stmt in repeat_body {
        decode_repeat_stmt(stmt, seq, caches, output_name, &mut out).at(stmt.span())?;
    }
    if out.next.is_none() {
        return Err(unsupported(
            "infer decode repeat body must contain exactly one `<output>.append(keep next)` (found 0)",
        ));
    }
    caches.check_written()?;
    Ok(out)
}

/// Thân `repeat` đã tách.
#[derive(Default)]
struct RepeatBody {
    body: Vec<Stmt>,
    /// Tên `next` của append và vị trí câu append.
    next: Option<(String, Span)>,
    eos: Option<u64>,
}

/// Một câu của thân `repeat`.
fn decode_repeat_stmt(
    stmt: &Stmt,
    seq: &str,
    caches: &mut kv_cache::Caches,
    output_name: &str,
    out: &mut RepeatBody,
) -> Result<(), DriverFailure> {
    if let Some(callee) = stmt_callee(stmt)
        && callee.starts_with("paged_")
    {
        return Err(unsupported(format!(
            "`{callee}(...)` inside an infer decode `repeat` body is not lowered yet; declare a `KvCache` in the `sequence` body and use `kv.append(keep k, keep v)` and `attend(q, kv, scale)`"
        )));
    }
    match stmt {
        _ if matches!(
            stmt,
            Stmt::Assign { .. } | Stmt::AssignPair { .. } | Stmt::Field(_)
        ) || caches.is_append(stmt) =>
        {
            if out.next.is_some() {
                return Err(unsupported(format!(
                    "infer decode repeat statement {} after the append is not lowered yet (the append and `stop when` end the body)",
                    stmt_name(stmt)
                )));
            }
            let mut renamed = stmt.clone();
            match &mut renamed {
                Stmt::Assign { target, value, .. } => {
                    rename_sequence_members(target, seq);
                    rename_sequence_members(value, seq);
                }
                Stmt::AssignPair { value, .. } | Stmt::Expr(value) => {
                    rename_sequence_members(value, seq);
                }
                Stmt::Field(field) => {
                    if let Some(value) = &mut field.value {
                        rename_sequence_members(value, seq);
                    }
                }
                _ => {}
            }
            caches.rewrite(&mut renamed)?;
            out.body.push(renamed);
        }
        Stmt::Expr(expr) if decode_append_value(expr).is_some() => {
            if out.next.is_some() {
                return Err(unsupported(
                    "infer decode repeat body must contain exactly one `<output>.append(keep next)` (found a second append)",
                ));
            }
            out.next = Some((decode_append_target(expr, output_name)?, expr.span));
        }
        Stmt::StopWhen { cond, .. } => {
            let Some((next, _)) = &out.next else {
                return Err(unsupported(
                    "infer decode `stop when` must come after the append",
                ));
            };
            if out.eos.is_some() {
                return Err(unsupported(
                    "infer decode repeat body allows at most one `stop when`",
                ));
            }
            out.eos = Some(decode_stop_eos(cond, next)?);
        }
        Stmt::Expr(_) if stmt_callee(stmt) == Some("load_checkpoint") => {
            return Err(unsupported(
                "`load_checkpoint(...)` is lowered only at the top of the infer block, not inside the `repeat` body",
            ));
        }
        other => {
            return Err(unsupported(format!(
                "infer decode repeat statement {} is not lowered yet (only assigns, one append and one optional stop-when are lowered)",
                stmt_name(other)
            )));
        }
    }
    Ok(())
}

/// Pha 4 của `decode_block`: câu đỉnh khối theo thứ tự nguồn, thân `repeat`
/// (`body`) thay vào chỗ `sequence`. Trả danh sách câu phẳng và khoảng
/// `body_start..body_end` của thân trong đó.
fn decode_flat_stmts(
    decl: &mll_core::ast::InferDecl,
    body: Vec<Stmt>,
) -> Result<(Vec<Stmt>, usize, usize), DriverFailure> {
    let mut stmts: Vec<Stmt> = Vec::new();
    let mut body_start = 0usize;
    let mut body_end = 0usize;
    let mut body = Some(body);
    for stmt in &decl.body {
        match stmt {
            Stmt::Port { .. } => {}
            Stmt::Sequence { .. } => {
                body_start = stmts.len();
                stmts.extend(body.take().into_iter().flatten());
                body_end = stmts.len();
            }
            _ => {
                match stmt_callee(stmt) {
                    Some("sample") => {
                        return Err(unsupported(
                            "`sample(...)` at the top of an infer block with a `sequence` is not lowered yet (sample inside the `repeat` body)",
                        )
                        .at(stmt.span()));
                    }
                    Some(callee) if callee.starts_with("paged_") => {
                        return Err(unsupported(format!(
                            "`{callee}(...)` in an infer block with a `sequence` is not lowered yet"
                        ))
                        .at(stmt.span()));
                    }
                    _ => {}
                }
                stmts.push(stmt.clone());
            }
        }
    }
    Ok((stmts, body_start, body_end))
}

/// Giá trị của `<base>.append(<value>)` khi câu là lời gọi member `append`.
fn decode_append_value(expr: &mll_core::ast::Expr) -> Option<&mll_core::ast::Expr> {
    let ExprKind::Call { callee, args } = &expr.kind else {
        return None;
    };
    match &callee.kind {
        ExprKind::Member { member, .. } if member.name == "append" && args.len() == 1 => {
            Some(&args[0])
        }
        _ => None,
    }
}

/// Tên `next` của `<output>.append(keep next)`: đích là cổng output, đối số
/// là `keep` của một tên thuần.
fn decode_append_target(
    expr: &mll_core::ast::Expr,
    output_name: &str,
) -> Result<String, DriverFailure> {
    let ExprKind::Call { callee, args } = &expr.kind else {
        return Err(unsupported(
            "infer decode append statement must be `<output>.append(keep next)`",
        ));
    };
    let ExprKind::Member { base, .. } = &callee.kind else {
        return Err(unsupported(
            "infer decode append callee must be a `<output>.append` member call",
        ));
    };
    let base_name = match &base.kind {
        ExprKind::Name(n) => n.as_str(),
        _ => {
            return Err(unsupported(
                "infer decode append target must be the plain output port name",
            ));
        }
    };
    if base_name != output_name {
        return Err(unsupported(format!(
            "infer decode append target {:?} does not match output port {:?}",
            versions::display(base_name),
            versions::display(output_name)
        )));
    }
    let ExprKind::Keep(inner) = &args[0].kind else {
        return Err(unsupported(
            "infer decode append argument must be `keep <next>`",
        ));
    };
    match &inner.kind {
        ExprKind::Name(n) => Ok(n.clone()),
        _ => Err(unsupported(
            "infer decode append argument must be `keep <next>` with a tensor name: assign the expression to a name on its own line, then append that name",
        )),
    }
}

/// Eos của `stop when <next> == <Int>`.
fn decode_stop_eos(cond: &mll_core::ast::Expr, next: &str) -> Result<u64, DriverFailure> {
    let ExprKind::Binary { op, lhs, rhs } = &cond.kind else {
        return Err(unsupported(format!(
            "infer decode stop-when condition must be `{next} == <eos integer literal>`"
        )));
    };
    if *op != mll_core::ast::BinOp::Eq {
        return Err(unsupported(format!(
            "infer decode stop-when condition must be `{next} == <eos integer literal>` (found operator {op:?})"
        )));
    }
    let lhs_name = match &lhs.kind {
        ExprKind::Name(n) => n.as_str(),
        _ => {
            return Err(unsupported(format!(
                "infer decode stop-when left side must be the appended tensor `{next}`"
            )));
        }
    };
    if lhs_name != next {
        return Err(unsupported(format!(
            "infer decode stop-when left side {:?} does not match appended tensor {:?}",
            versions::display(lhs_name),
            versions::display(next)
        )));
    }
    match &rhs.kind {
        ExprKind::Int(v) => Ok(*v),
        _ => Err(unsupported(
            "infer decode stop-when eos must be an unsigned integer literal",
        )),
    }
}

/// Phần của khối decode cần các lời gọi đã hạ: `next` là đích i64 một
/// phần tử của argmax hay sample trong thân (lời gọi ở `body`); `loop_names`
/// là tên đầu và cuối thân của mỗi biến được gán trong thân; `s.last` hay `s.pos`
/// có op đọc thì cần prompt khác rỗng. Prompt đọc từ `--input <cổng input>=<file>`
/// (D-0405 khi đọc hỏng, D-0401 khi dài hơn cận); không đọc cả hai thì
/// `--input` là tuỳ chọn và nếu có thì bị bỏ qua kèm dòng cảnh báo stderr.
fn finish_decode_block(
    block: DecodeBlock,
    body: std::ops::Range<usize>,
    loop_names: Vec<(String, String)>,
    (calls, spans): (&mut [LoweredCall], &[Span]),
    declared: &HashMap<String, DeclaredTensor>,
    inputs: &[PromptInput],
    body_ranks: [&HashMap<String, SemRank>; 2],
) -> Result<InferDecode, DriverFailure> {
    let cache = block.caches.finish(&mut calls[body.clone()]);
    let calls: &[LoweredCall] = calls;
    let body_calls = &calls[body.clone()];
    check_appended(&block.next_name, body_calls, declared).at(block.append_span)?;
    let seq = block.seq_name.as_str();
    // `s.last`, `s.pos` khi có op đọc chúng.
    let [last_name, pos_name] = SEQUENCE_MEMBERS.map(|member| {
        let name = sequence_member_name(seq, member);
        calls
            .iter()
            .any(|c| c.operand_names().contains(&name.as_str()))
            .then_some(name)
    });
    if cache.is_some() && last_name.is_none() {
        return Err(unsupported(format!(
            "sequence {seq} declares a KvCache but its `repeat` body never reads `{seq}.last`, so every step would write the same values; compute K and V from `{seq}.last`"
        )));
    }
    let port = block.input_name.as_str();
    // Vòng decode không ghi prompt vào slot của cổng input (chỉ đưa token qua
    // `s.last`), nên op đọc thẳng cổng sẽ bỏ qua prompt im lặng.
    if let Some(reader) = calls.iter().position(|c| c.operand_names().contains(&port)) {
        return Err(unsupported(
            format!(
                "infer decode reads input port `{port}` directly, but the decode loop never writes the prompt into it (the prompt would be silently ignored); read `{seq}.last` instead"
            ),
        )
        .at(spans.get(reader).copied()));
    }
    let reads = last_name.clone().or_else(|| pos_name.clone());
    let (prompt, ignored_input_warning) =
        decode_prompt(port, seq, block.input_bound, reads.as_deref(), inputs)?;
    let (carry, stateful) = decode_carry(body_calls, loop_names, body_ranks)?;
    Ok(InferDecode {
        body,
        carry,
        stateful,
        input_name: block.input_name,
        input_bound: block.input_bound,
        output_name: block.output_name,
        output_bound: block.output_bound,
        next_name: block.next_name,
        count: block.count,
        eos: block.eos,
        last_name,
        pos_name,
        cache,
        block: None,
        prompt,
        ignored_input_warning,
    })
}

/// Đích được append mỗi bước phải do `argmax`/`sample` của thân sinh ra, đã
/// khai báo, i64, đúng một phần tử.
fn check_appended(
    next: &str,
    body_calls: &[LoweredCall],
    declared: &HashMap<String, DeclaredTensor>,
) -> Result<(), DriverFailure> {
    let produced = body_calls.iter().any(|c| match c {
        LoweredCall::Argmax { dest, .. } | LoweredCall::Sample { dest, .. } => dest == next,
        _ => false,
    });
    if !produced {
        return Err(unsupported(format!(
            "appended tensor {next} must be the dest of `argmax(...)` or `sample(...)` in the `repeat` body"
        )));
    }
    let nt = declared.get(next).ok_or_else(|| unknown_tensor(next))?;
    if nt.dtype != DType::I64 {
        return Err(DriverFailure::new(
            codes::consts::U_0201,
            format!(
                "appended tensor {next} must be i64 (found {})",
                dtype_name(nt.dtype)
            ),
            false,
        ));
    }
    if nt.rows.saturating_mul(nt.cols) != 1 {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "append takes one element per step, but {next} is {}x{}",
                nt.rows, nt.cols
            ),
            false,
        ));
    }
    Ok(())
}

/// Prompt của cổng `port` (D-0405 khi đọc hỏng, D-0401 khi dài hơn cận `bound`)
/// và dòng cảnh báo khi `--input` bị bỏ qua vì không op nào đọc `s.last` hay
/// `s.pos`; có đọc (`reads` là tên được đọc) thì prompt phải có và khác rỗng.
fn decode_prompt(
    port: &str,
    seq: &str,
    bound: u64,
    reads: Option<&str>,
    inputs: &[PromptInput],
) -> Result<(Option<Vec<i64>>, Option<String>), DriverFailure> {
    // `--input` cho chương trình không đọc `s.last`: prompt bị bỏ qua (không
    // đọc file), chương trình vẫn chạy; `run_program` in một dòng cảnh báo ra
    // stderr khi chạy thành công.
    // `--input` nêu cổng bằng tên hiển thị (cổng có thể mang dấu khối).
    let shown_port = versions::display(port).into_owned();
    let ignored_input = reads.is_none() && inputs.iter().any(|p| p.port == shown_port);
    let ignored_input_warning = ignored_input.then(|| {
        format!(
            "warning: --input {port}=... is ignored: no operation reads `{seq}.last`; read `{seq}.last` in the `repeat` body or drop --input"
        )
    });
    let prompt = match inputs.iter().find(|p| p.port == shown_port) {
        Some(_) if ignored_input => None,
        Some(input) => {
            let tokens = mll_core::data::read_tok(&input.path).map_err(|e| DriverFailure {
                diagnostic: e.diagnostic(),
                stops_session: true,
            })?;
            let len = tokens.len();
            if (len as u64) > bound {
                return Err(DriverFailure::new(
                    codes::consts::D_0401,
                    format!(
                        "prompt for input port {port} has {len} tokens, more than its bound {bound}; refusing to truncate"
                    ),
                    false,
                ));
            }
            Some(tokens)
        }
        None => None,
    };
    if let Some(reads) = reads {
        match &prompt {
            None => {
                return Err(DriverFailure::new(
                    codes::consts::D_0401,
                    format!(
                        "the program reads {reads} but input port {port} has no prompt; pass `--input {port}=<file.tok>`"
                    ),
                    false,
                ));
            }
            Some(tokens) if tokens.is_empty() => {
                return Err(DriverFailure::new(
                    codes::consts::D_0401,
                    format!(
                        "the program reads {reads} but the prompt for input port {port} is empty"
                    ),
                    false,
                ));
            }
            Some(_) => {}
        }
    }
    Ok((prompt, ignored_input_warning))
}

/// Cặp (tên đầu thân, tên cuối thân) của các biến mang sang bước sau.
type CarryPairs = Vec<(String, String)>;

/// Biến mang giá trị sang bước sau (thân đọc một tên trước khi ghi nó), đã kiểm
/// hạng đầu và cuối thân, cùng cờ `stateful`: mỗi bước đổi đầu vào của
/// bước sau.
fn decode_carry(
    body_calls: &[LoweredCall],
    loop_names: Vec<(String, String)>,
    body_ranks: [&HashMap<String, SemRank>; 2],
) -> Result<(CarryPairs, bool), DriverFailure> {
    // Giá trị mang sang bước sau: thân đọc một tên trước khi thân ghi nó
    // (trong cùng một op thì đọc trước ghi).
    let mut written: HashSet<&str> = HashSet::new();
    let mut read_first: HashSet<&str> = HashSet::new();
    for call in body_calls {
        for name in call.operand_names() {
            if !written.contains(name) {
                read_first.insert(name);
            }
        }
        written.extend(call.written_names().into_iter().flatten());
    }
    let carry: Vec<(String, String)> = loop_names
        .into_iter()
        .filter(|(head, tail)| head != tail && read_first.contains(head.as_str()))
        .collect();
    // Phép kiểm hạng chạy một lượt theo hạng ở đầu thân, còn từ bước hai
    // tên đọc trước ghi mang giá trị bước trước ghi: hai hạng phải trùng.
    // `Row` tính và lưu như ma trận một hàng nên không tính là đổi hạng.
    let [at_start, at_end] = body_ranks;
    for name in &read_first {
        let from = carry
            .iter()
            .find(|(head, _)| head == *name)
            .map_or(*name, |(_, tail)| tail.as_str());
        let rank = |ranks: &HashMap<String, SemRank>, name: &str| {
            ranks.get(name).copied().filter(|r| *r != SemRank::Row)
        };
        if rank(at_start, name) != rank(at_end, from) {
            return Err(unsupported(format!(
                "{name} changes rank inside the `repeat` body (an embedding with a 2-D idx is 3-D, a `sample` result is 1-D, an `argmax` result is 0-D), so later steps would read it with the wrong shape",
                name = versions::display(name)
            )));
        }
    }
    // Carry, hay đọc rồi ghi cùng một tên (axpy, gán tại chỗ): mỗi bước đổi
    // đầu vào của bước sau.
    let stateful = !carry.is_empty() || !read_first.is_disjoint(&written);
    Ok((carry, stateful))
}

/// Phân giải + nạp tok cho MỘT dataset đã khai báo và được train block
/// tham chiếu. Lỗi vắng/sai `source`/`format` hay
/// field `input`/`target` không đúng dạng tok là `unsupported` tường
/// minh kèm tên dataset; lỗi đọc file mang nguyên diagnostic của
/// `TokError` (D-0405, stops=true); tensor vượt cận hay lệch chiều cố định
/// của kiểu field (một chiều: độ dài hàng; hai chiều: số hàng và độ dài hàng),
/// hay numel không chia được `tokens.len()-1`, là D-0401 (không cắt ngầm);
/// kiểu quá hai chiều là N-0043. `names` là tên nội bộ của tensor `input`,
/// `target` ở khối train tham chiếu dataset, `None` khi không khối train nào
/// như vậy định nghĩa nó.
fn resolve_tok_load(
    decl: &mll_core::ast::DatasetDecl,
    declared: &HashMap<String, DeclaredTensor>,
    program_path: &std::path::Path,
    names: [Option<String>; 2],
) -> Result<TokLoad, DriverFailure> {
    let dname = decl.name.name.as_str();
    let TokDecl {
        source,
        input_dims,
        target_dims,
    } = read_tok_decl(decl)?;
    let source_path = std::path::Path::new(&source);
    let resolved_path = if source_path.is_absolute() {
        source_path.to_path_buf()
    } else {
        match program_path.parent() {
            Some(dir) => dir.join(source_path),
            None => source_path.to_path_buf(),
        }
    };
    let tokens = mll_core::data::read_tok(&resolved_path).map_err(|e| DriverFailure {
        diagnostic: e.diagnostic(),
        stops_session: true,
    })?;
    // Dưới 2 token thì không có cặp input/target nào (trước đây
    // train chạy im lặng trên dữ liệu rỗng).
    if tokens.len() < 2 {
        return Err(DriverFailure::new(
            codes::consts::D_0401,
            format!(
                "dataset {dname}: tok file {source:?} has {} tokens; the tok loader needs at least 2 (one input/target pair)",
                tokens.len()
            ),
            false,
        ));
    }
    let expected = tokens.len().saturating_sub(1) as u64;
    for (fname, tensor) in ["input", "target"].into_iter().zip(&names) {
        let dims = if fname == "input" {
            input_dims
        } else {
            target_dims
        };
        let t = tensor.as_ref().and_then(|name| declared.get(name));
        check_tok_tensor(dname, fname, t, dims, &source, tokens.len())?;
    }
    // Vòng trên đã trả lỗi khi vắng một trong hai tên.
    let [input_name, target_name] = names.map(Option::unwrap_or_default);
    let input = &declared[input_name.as_str()];
    let target = &declared[target_name.as_str()];
    if (input.rows, input.cols, input.ndim) != (target.rows, target.cols, target.ndim) {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "dataset {dname}: tok loader tensors `input` and `target` must have the same shape (input is {}, target is {})",
                shape_text(input),
                shape_text(target)
            ),
            false,
        ));
    }
    let numel = input.rows.saturating_mul(input.cols);
    Ok(TokLoad {
        span: decl.span,
        source,
        tokens,
        input_name,
        target_name,
        numel,
        batches: expected / numel,
    })
}

/// Các field tok loader đọc từ một khối `dataset`: đường file và các chiều của
/// kiểu khai báo `input`, `target` (tối đa hai).
struct TokDecl<'a> {
    source: String,
    input_dims: &'a [mll_core::ast::Dim],
    target_dims: &'a [mll_core::ast::Dim],
}

/// Đọc khối `dataset`: `source`/`format` là literal chuỗi, `format` là "tok";
/// `input`/`target` khai kiểu i64 tối đa hai chiều, không initializer; field
/// khác bị chối. Lỗi của từng field theo thứ tự nguồn, rồi mới tới thiếu
/// `source`, `format`, `input`, `target`.
fn read_tok_decl(decl: &mll_core::ast::DatasetDecl) -> Result<TokDecl<'_>, DriverFailure> {
    let dname = decl.name.name.as_str();
    let mut source: Option<String> = None;
    let mut format: Option<String> = None;
    // None = field vắng; còn lại là các chiều của kiểu khai báo (tối đa hai).
    let mut input_dims: Option<&[mll_core::ast::Dim]> = None;
    let mut target_dims: Option<&[mll_core::ast::Dim]> = None;
    for field in &decl.fields {
        match field.name.name.as_str() {
            "source" | "format" => {
                let fname = field.name.name.as_str();
                let value = field.value.as_ref().and_then(|e| match &e.kind {
                    ExprKind::Str(s) => Some(s.clone()),
                    _ => None,
                });
                let Some(value) = value else {
                    return Err(unsupported(format!(
                        "dataset {dname}: field `{fname}` must be a string literal for the tok loader"
                    )));
                };
                if fname == "source" {
                    source = Some(value);
                } else {
                    format = Some(value);
                }
            }
            "input" | "target" => {
                let fname = field.name.name.as_str();
                if field.value.is_some() {
                    return Err(unsupported(format!(
                        "dataset {dname}: field `{fname}` must not have an initializer"
                    )));
                }
                let Some(ty) = &field.ty else {
                    return Err(unsupported(format!(
                        "dataset {dname}: field `{fname}` must declare the i64 tensor type it fills"
                    )));
                };
                if ty.dtype.name != "i64" {
                    return Err(unsupported(format!(
                        "dataset {dname}: field `{fname}` must be i64 for the tok loader (found {})",
                        ty.dtype.name
                    )));
                }
                let dims = ty.dims.as_deref().unwrap_or_default();
                if dims.len() > 2 {
                    return Err(unsupported(format!(
                        "dataset {dname}: field `{fname}` has {} dimensions; the tok loader reads at most two (rows, row length)",
                        dims.len()
                    )));
                }
                if fname == "input" {
                    input_dims = Some(dims);
                } else {
                    target_dims = Some(dims);
                }
            }
            // Field khác ngoài source/format/input/target (batch, shuffle,
            // split...): chưa có ngữ nghĩa ở phiên bản này. Trước đây bị
            // bỏ qua im lặng; nay chối tường minh, nêu tên field.
            other => {
                return Err(unsupported(format!(
                    "dataset {dname}: field `{other}` is not supported by the tok loader (only `source`, `format`, `input` and `target` are read; batching comes from the declared shape of `input`)"
                )));
            }
        }
    }
    let Some(source) = source else {
        return Err(unsupported(format!(
            "dataset {dname} is referenced by a train block but declares no `source` string field (tok loader needs a source path)"
        )));
    };
    let Some(format) = format else {
        return Err(unsupported(format!(
            "dataset {dname} is referenced by a train block but declares no `format` string field (expected \"tok\")"
        )));
    };
    if format != "tok" {
        return Err(unsupported(format!(
            "dataset {dname} format {format:?} is not supported (only \"tok\" is lowered yet)"
        )));
    }
    let Some(input_dims) = input_dims else {
        return Err(unsupported(format!(
            "dataset {dname} declares no `input` tensor field for the tok loader to fill"
        )));
    };
    let Some(target_dims) = target_dims else {
        return Err(unsupported(format!(
            "dataset {dname} declares no `target` tensor field for the tok loader to fill"
        )));
    };
    Ok(TokDecl {
        source,
        input_dims,
        target_dims,
    })
}

/// Tensor mà tok loader điền cho field `fname`: đã khai báo ở khối train, i64,
/// 1-D hay 2-D, không vượt cận hay lệch chiều cố định `dims` của kiểu field, và
/// `token_count - 1` là bội của numel của nó.
fn check_tok_tensor(
    dname: &str,
    fname: &str,
    tensor: Option<&DeclaredTensor>,
    dims: &[mll_core::ast::Dim],
    source: &str,
    token_count: usize,
) -> Result<(), DriverFailure> {
    let Some(t) = tensor else {
        return Err(unsupported(format!(
            "dataset {dname} field `{fname}` has no declared tensor `{fname}` in the train block (declare it as i64[R, C] to be filled by the tok loader)"
        )));
    };
    if t.dtype != DType::I64 {
        return Err(unsupported(format!(
            "dataset {dname}: tok loader tensor `{fname}` must be i64 (found {})",
            dtype_name(t.dtype)
        )));
    }
    // 1-D `[n]` mã hoá rows = n, cols = 1 nên numel vẫn là
    // rows * cols.
    if t.ndim != 1 && t.ndim != 2 {
        return Err(unsupported(format!(
            "dataset {dname}: tok loader tensor `{fname}` must be a 1-D or 2-D tensor (found ndim {})",
            t.ndim
        )));
    }
    // `[B, T]` là B hàng dài T; tensor 1-D `[n]` (mã hoá rows = n, cols = 1)
    // là một hàng dài n. Kiểu một chiều áp cho độ dài hàng, kiểu hai chiều
    // là (số hàng, độ dài hàng); chiều cố định phải khớp đúng.
    let (rows, row_len) = if t.ndim == 1 {
        (1, t.rows)
    } else {
        (t.rows, t.cols)
    };
    let sizes = [("number of rows", rows), ("sequence length", row_len)];
    let sizes = &sizes[2usize.saturating_sub(dims.len())..];
    for (dim, &(what, size)) in dims.iter().zip(sizes) {
        let detail = match dim {
            mll_core::ast::Dim::Named {
                name,
                max: Some(max),
                ..
            } if size > *max => {
                // Kiểu một chiều giữ nguyên câu cũ (`seq`).
                let bound_name = if dims.len() == 1 {
                    "seq"
                } else {
                    name.name.as_str()
                };
                format!(
                    "dataset {dname}: {what} {size} ({token_count} tokens from {source:?}) exceeds {bound_name} bound {max} on field `{fname}`; refusing to truncate silently"
                )
            }
            mll_core::ast::Dim::Fixed { value, .. } if size != *value => format!(
                "dataset {dname}: field `{fname}` fixes the {what} to {value} but tensor `{fname}` has {what} {size}"
            ),
            _ => continue,
        };
        return Err(DriverFailure::new(codes::consts::D_0401, detail, false));
    }
    // Nhiều khối: tokens-1 = W × numel với W >= 1; W = 1 là
    // hành vi cũ. Không phải bội là D-0401, không cắt ngầm.
    let expected = token_count.saturating_sub(1) as u64;
    let numel = t.rows.saturating_mul(t.cols);
    if numel == 0 || !expected.is_multiple_of(numel) {
        return Err(DriverFailure::new(
            codes::consts::D_0401,
            format!(
                "dataset {dname}: tok loader tensor `{fname}` numel {numel} != tokens-1 ({expected}) from {source:?} ({token_count} tokens); tokens-1 must be W x numel for a whole number of batches W >= 1"
            ),
            false,
        ));
    }
    Ok(())
}

/// Nguồn ngẫu nhiên SplitMix64 của khởi tạo trọng số (xem [`fill_weight_init`]).
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Số đều trong [0, 1): 53 bit cao nhân 2^-53 (đúng, không làm tròn).
    fn next_unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }
}

/// `ln(x)` với x hữu hạn, dương, chuẩn (không subnormal), chỉ dùng +, -, *, /
/// của f64 (làm tròn đúng theo IEEE 754, Rust không gộp FMA) nên trùng bit
/// trên mọi nền tảng, không phụ thuộc libm: x = m · 2^e với m trong
/// [√½, √2), ln m = 2·atanh(t), t = (m - 1) / (m + 1), chuỗi lẻ 13 số hạng
/// (|t| <= 0.1716, sai số tương đối dưới 1e-16).
fn ln_det(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let t = (m - 1.0) / (m + 1.0);
    let t2 = t * t;
    let mut sum = 1.0 / 25.0;
    for k in (0..12).rev() {
        sum = sum * t2 + 1.0 / (2 * k + 1) as f64;
    }
    e as f64 * std::f64::consts::LN_2 + 2.0 * t * sum
}

/// Điền `numel` phần tử (hàng-chính) của tensor số thực tại `base` theo khởi
/// tạo trọng số. Tất định và độc lập nền tảng:
/// - Nguồn: SplitMix64 (state ban đầu = `seed`; mỗi lần state +=
///   0x9E3779B97F4A7C15, trộn `z ^= z >> 30; z *= 0xBF58476D1CE4E5B9;
///   z ^= z >> 27; z *= 0x94D049BB133111EB; z ^= z >> 31`, nhân wrapping); số
///   đều u = (x >> 11) · 2^-53 trong [0, 1).
/// - `uniform(limit, seed)`: một u mỗi phần tử, giá trị limit · (2u - 1) trong
///   [-limit, limit).
/// - `normal(std, seed)`: Marsaglia polar: a = 2u₁ - 1, b = 2u₂ - 1,
///   s = a² + b², bỏ cặp khi s >= 1 hoặc s == 0; f = sqrt(-2 ln(s) / s) với ln
///   là [`ln_det`]; cặp cho hai phần tử liên tiếp std · a · f rồi std · b · f.
/// - `zeros()`/`ones()`: 0 / 1.
/// - Giá trị tính ở f64 rồi làm tròn một lần về f32 (RNE); bf16/f16 tiếp đó qua
///   hàm chuyển của ABI (`mll_abi_f32_to_bf16`/`_f16`, RNE); f64 ghi thẳng.
fn fill_weight_init(
    arena: &mut [u8],
    base: usize,
    numel: u64,
    dtype: DType,
    init: &mll_core::schema::WeightInit,
) {
    use mll_core::schema::WeightInit;
    let (seed, kind_normal, scale) = match *init {
        WeightInit::Normal { std, seed } => (seed, Some(true), std),
        WeightInit::Uniform { limit, seed } => (seed, Some(false), limit),
        WeightInit::Zeros => (0, None, 0.0),
        WeightInit::Ones => (0, None, 1.0),
    };
    let mut rng = SplitMix64 { state: seed };
    let mut spare: Option<f64> = None;
    let mut next = || -> f64 {
        match kind_normal {
            None => scale,
            Some(false) => scale * (2.0 * rng.next_unit() - 1.0),
            Some(true) => {
                if let Some(z) = spare.take() {
                    return scale * z;
                }
                loop {
                    let a = 2.0 * rng.next_unit() - 1.0;
                    let b = 2.0 * rng.next_unit() - 1.0;
                    let s = a * a + b * b;
                    if s >= 1.0 || s == 0.0 {
                        continue;
                    }
                    let f = (-2.0 * ln_det(s) / s).sqrt();
                    spare = Some(b * f);
                    return scale * (a * f);
                }
            }
        }
    };
    for i in 0..numel as usize {
        let v = next();
        match dtype {
            DType::F64 => {
                let at = base + i * 8;
                arena[at..at + 8].copy_from_slice(&v.to_ne_bytes());
            }
            DType::F32 => {
                let at = base + i * 4;
                arena[at..at + 4].copy_from_slice(&(v as f32).to_ne_bytes());
            }
            DType::BF16 | DType::F16 => {
                // SAFETY: hàm chuyển thuần của ABI, không chạm bộ nhớ.
                let bits = unsafe {
                    if dtype == DType::BF16 {
                        mll_backend_cpu::ffi::raw::mll_abi_f32_to_bf16(v as f32)
                    } else {
                        mll_backend_cpu::ffi::raw::mll_abi_f32_to_f16(v as f32)
                    }
                };
                let at = base + i * 2;
                arena[at..at + 2].copy_from_slice(&bits.to_ne_bytes());
            }
            // Cổng chỉ nhận dtype số thực cho khởi tạo trọng số.
            _ => {}
        }
    }
}

/// Shape của một tensor đã khai báo dạng nguồn (`[n]`, `[r, c]`, `[]`) cho
/// thông báo lỗi.
fn shape_text(t: &DeclaredTensor) -> String {
    match t.ndim {
        0 => "[]".to_string(),
        1 => format!("[{}]", t.rows),
        _ => format!("[{}, {}]", t.rows, t.cols),
    }
}

/// Phân giải đường dẫn literal tương đối theo thư mục file `.mll`
/// (đúng cơ chế tok loader ở [`resolve_tok_load`]); đường dẫn tuyệt
/// đối giữ nguyên.
fn resolve_relative_to_program(
    literal: &str,
    program_path: &std::path::Path,
) -> std::path::PathBuf {
    let path = std::path::Path::new(literal);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        match program_path.parent() {
            Some(dir) => dir.join(path),
            None => path.to_path_buf(),
        }
    }
}

/// Đường dẫn thật, để so hai lệnh checkpoint có trỏ cùng một file. File chưa có
/// thì phân giải thư mục chứa nó, để lần chạy đầu cho cùng kết quả với lần sau.
fn real_path(path: &std::path::Path) -> std::path::PathBuf {
    let absolute = std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf());
    std::fs::canonicalize(&absolute)
        .ok()
        .or_else(|| {
            let dir = std::fs::canonicalize(absolute.parent()?).ok()?;
            Some(dir.join(absolute.file_name()?))
        })
        .unwrap_or(absolute)
}

/// Ánh xạ lỗi checkpoint thành chẩn đoán của core (D-0406, stops=true)
/// đúng khuôn map `TokError` ở [`resolve_tok_load`].
/// Lỗi của một file checkpoint phải nêu file nào (một chương trình có thể
/// nạp và lưu hai file).
fn in_checkpoint(path: &std::path::Path, mut failure: DriverFailure) -> DriverFailure {
    failure.diagnostic = failure
        .diagnostic
        .with_field("file", path.display().to_string());
    failure
}

fn checkpoint_failure(e: CheckpointError) -> DriverFailure {
    DriverFailure {
        diagnostic: e.diagnostic(),
        stops_session: true,
    }
}

/// Shape checkpoint của một tensor đã khai báo: scalar (ndim 0) là
/// shape rỗng `[]`, tensor 1-D (`rows = n`, `cols = 1`) là `[n]`, tensor
/// 2-D là `[rows, cols]`. Cũng là shape binding của driver.
fn checkpoint_shape(rows: u64, cols: u64, ndim: u8) -> Vec<i64> {
    match ndim {
        0 => Vec::new(),
        1 => vec![rows as i64],
        _ => vec![rows as i64, cols as i64],
    }
}

/// Stride hàng-chính liền ứng với [`checkpoint_shape`]: `[]`, `[1]` hoặc
/// `[cols, 1]`.
fn contiguous_stride(cols: u64, ndim: u8) -> Vec<i64> {
    match ndim {
        0 => Vec::new(),
        1 => vec![1],
        _ => vec![cols as i64, 1],
    }
}

/// Số hàng/cột khi in một tensor của driver: tensor 1-D `[n]` (mã hoá
/// `rows = n`, `cols = 1`) in thành một hàng `[1, n]`; còn lại giữ nguyên.
fn report_rows_cols(rows: u64, cols: u64, ndim: u8) -> (u64, u64) {
    if ndim == 1 { (1, rows) } else { (rows, cols) }
}

/// Shape trong file checkpoint của `name`: [`checkpoint_shape`], riêng tên
/// trong `row_vectors` (lưu `[1, n]`) mang shape `[n]`.
fn file_shape(
    name: &str,
    (rows, cols, ndim): (u64, u64, u8),
    row_vectors: &HashSet<String>,
) -> Vec<i64> {
    if row_vectors.contains(name) {
        vec![cols as i64]
    } else {
        checkpoint_shape(rows, cols, ndim)
    }
}

/// Danh sách expected cho `load_matching`: mọi tensor trong bảng
/// shapes tại prepare — gồm cả đích do lowering tự chèn — theo thứ tự
/// `order` của prepare.
fn checkpoint_expected(
    order: &[String],
    shapes: &HashMap<String, (u64, u64, DType, u8)>,
    row_vectors: &HashSet<String>,
) -> Vec<(String, DType, Vec<i64>)> {
    order
        .iter()
        .filter_map(|name| {
            shapes.get(name).map(|&(rows, cols, dtype, ndim)| {
                let shape = file_shape(name, (rows, cols, ndim), row_vectors);
                (name.clone(), dtype, shape)
            })
        })
        .collect()
}

/// Map tên -> offset arena của tensor ĐẦU TIÊN cùng tên trong
/// `plan.tensors` (giữ đúng ngữ nghĩa `.iter().find` cũ), dựng một lần để
/// tra theo tên không còn quét tuyến tính mỗi lần.
fn first_offsets(plan: &StepPlan) -> HashMap<&str, usize> {
    let mut m: HashMap<&str, usize> = HashMap::with_capacity(plan.tensors.len());
    for t in &plan.tensors {
        m.entry(t.name.as_str()).or_insert(t.offset_bytes as usize);
    }
    m
}

/// Tensor để lưu của mọi tên trong bảng shapes tại prepare, mang tên hiển thị và
/// mượn data từ arena hiện tại: đúng các byte
/// `[offset, offset + rows*cols*elem)` của tensor trong plan, dtype và
/// shape suy từ bảng shapes. Tensor chưa từng được op nào ghi vẫn lưu
/// nội dung arena hiện tại của nó (pattern fill/tok fill/nạp checkpoint).
fn checkpoint_tensors_from_arena<'a>(
    order: &'a [String],
    shapes: &HashMap<String, (u64, u64, DType, u8)>,
    row_vectors: &HashSet<String>,
    plan: &StepPlan,
    arena: &'a [u8],
) -> Result<Vec<CheckpointView<'a>>, DriverFailure> {
    let mut tensors: Vec<CheckpointView<'a>> = Vec::with_capacity(order.len());
    let offsets = first_offsets(plan);
    for name in order {
        let Some(&(rows, cols, dtype, ndim)) = shapes.get(name) else {
            continue;
        };
        let offset = offsets
            .get(name.as_str())
            .copied()
            .ok_or_else(|| unsupported(format!("checkpoint tensor {name} has no arena slot")))?;
        let size = (rows as usize)
            .checked_mul(cols as usize)
            .and_then(|n| n.checked_mul(elem_size(dtype) as usize))
            .ok_or_else(|| unsupported(format!("checkpoint tensor {name} byte size overflows")))?;
        let end = offset.checked_add(size).ok_or_else(|| {
            unsupported(format!("checkpoint tensor {name} arena range overflows"))
        })?;
        let data = arena.get(offset..end).ok_or_else(|| {
            unsupported(format!(
                "checkpoint tensor {name} arena range [{offset}, {end}) is outside the arena"
            ))
        })?;
        tensors.push(CheckpointView {
            name: versions::display(name),
            dtype,
            shape: Cow::Owned(file_shape(name, (rows, cols, ndim), row_vectors)),
            data: Cow::Borrowed(data),
        });
    }
    Ok(tensors)
}

fn require_f32_operands(
    lhs: &str,
    a_dtype: DType,
    rhs: &str,
    b_dtype: DType,
) -> Result<(), DriverFailure> {
    if a_dtype != DType::F32 || b_dtype != DType::F32 {
        return Err(unsupported(format!(
            "compare operands must be f32 ({lhs} is {}, {rhs} is {})",
            dtype_name(a_dtype),
            dtype_name(b_dtype)
        )));
    }
    Ok(())
}

/// Shape broadcast của hai shape 2-D (mỗi chiều bằng nhau hoặc một bên là 1;
/// chiều 0 ghép với 1 cho 0), `None` khi không broadcast được.
fn broadcast_dims(a: (u64, u64), b: (u64, u64)) -> Option<(u64, u64)> {
    let dim = |a: u64, b: u64| match () {
        () if a == b || b == 1 => Some(a),
        () if a == 1 => Some(b),
        () => None,
    };
    Some((dim(a.0, b.0)?, dim(a.1, b.1)?))
}

fn broadcast_out_shape(
    lhs: &str,
    a_rows: u64,
    a_cols: u64,
    rhs: &str,
    b_rows: u64,
    b_cols: u64,
) -> Result<(u64, u64), DriverFailure> {
    if let Some(shape) = broadcast_dims((a_rows, a_cols), (b_rows, b_cols)) {
        Ok(shape)
    } else {
        Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "compare broadcast shape mismatch: {lhs} is {a_rows}x{a_cols}, {rhs} is {b_rows}x{b_cols} (each dimension must be equal or 1)"
            ),
            false,
        ))
    }
}

fn require_equal_compare_shapes(
    lhs: &str,
    a_rows: u64,
    a_cols: u64,
    rhs: &str,
    b_rows: u64,
    b_cols: u64,
) -> Result<(), DriverFailure> {
    if a_rows != b_rows || a_cols != b_cols {
        return Err(unsupported(format!(
            "compare operands must have equal shapes (broadcast lowering is not supported yet; {lhs} is {a_rows}x{a_cols}, {rhs} is {b_rows}x{b_cols})"
        )));
    }
    Ok(())
}

// too_many_arguments: hai bộ phẳng (rows, cols, dtype, ndim), một của đích đã
// khai báo và một của kết quả mới, so với nhau từng trường; gom bộ thì phải đổi
// chữ ký và mọi điểm gọi.
#[allow(clippy::too_many_arguments)]
fn require_dest_shape_dtype(
    dest: &str,
    existing_rows: u64,
    existing_cols: u64,
    existing_dtype: DType,
    existing_ndim: u8,
    out_rows: u64,
    out_cols: u64,
    out_dtype: DType,
    out_ndim: u8,
) -> Result<(), DriverFailure> {
    // Chỉ khác hạng: `RxC` hai bên giống nhau nên in shape theo hạng.
    if (existing_rows, existing_cols, existing_dtype) == (out_rows, out_cols, out_dtype)
        && existing_ndim != out_ndim
    {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "tensor {dest} already has shape {:?}; reassignment to shape {:?} changes its rank (use a new tensor name)",
                checkpoint_shape(existing_rows, existing_cols, existing_ndim),
                checkpoint_shape(out_rows, out_cols, out_ndim)
            ),
            false,
        ));
    }
    if (existing_rows, existing_cols, existing_dtype, existing_ndim)
        != (out_rows, out_cols, out_dtype, out_ndim)
    {
        return Err(DriverFailure::new(
            codes::consts::U_0203,
            format!(
                "tensor {dest} already has shape {existing_rows}x{existing_cols} dtype {} ndim {existing_ndim}; reassignment to {out_rows}x{out_cols} dtype {} ndim {out_ndim} changes shape/dtype; declared dest dtype must match the operation output dtype (use a new tensor name)",
                dtype_name(existing_dtype),
                dtype_name(out_dtype)
            ),
            false,
        ));
    }
    Ok(())
}

fn require_2d_f32(name: &str, t: &DeclaredTensor) -> Result<(), DriverFailure> {
    // Chỉ chốt ndim: kiểm dtype f32 thuộc về các điểm gọi riêng lẻ (giữ
    // nguyên văn bản lỗi dtype cũ), còn scalar ndim 0 bị chặn ở đây để
    // binding ndim-0 không bao giờ vào kernel 2-D.
    if t.ndim != 2 {
        return Err(unsupported(format!(
            "operand {name} must be a 2-D tensor (found ndim {})",
            t.ndim
        )));
    }
    Ok(())
}

fn unsupported(detail: impl Into<String>) -> DriverFailure {
    DriverFailure::new(
        codes::consts::N_0043,
        format!("not lowered: {}", detail.into()),
        false,
    )
}

/// Số toán hạng dữ liệu (đứng đầu) của op đọc theo chiều cuối; `None` với op
/// khác. Trên embedding phẳng `[r, c·D]` các op này tính trên `c·D` thay vì
/// `D` của `[r, c, D]`; trên vector lưu `[n, 1]` tính trên 1 thay vì `n`.
fn last_dim_operands(op: &str) -> Option<usize> {
    match op {
        "cross_entropy" | "softmax" | "rmsnorm" | "layernorm" | "topk" | "sample" | "rope"
        | "paged_attention" => Some(1),
        "paged_kv_write" => Some(2),
        "dense_attention" => Some(3),
        _ => None,
    }
}

/// Cập nhật bảng hạng theo các lời gọi đã hạ, đúng thứ tự: `embedding` với
/// idx hạng 2 sinh đích hạng 3; `sample` sinh vector trừ khi ghi vào field
/// khai báo kiểu (giữ hạng khai báo) hay logits hạng 3; `argmax` giữ hạng tên
/// đích đang có; phép từng phần tử,
/// cast, copy, scale/axpy, masked_fill và op theo chiều cuối chuyển hạng của
/// toán hạng sang đích; mọi op khác trả đích về hạng khai báo.
fn track_semantic_ranks(
    calls: &[LoweredCall],
    typed_fields: &HashSet<String>,
    ranks: &mut HashMap<String, SemRank>,
) {
    for call in calls {
        let rank = |name: &str| ranks.get(name).copied();
        let out = match call {
            LoweredCall::Embedding {
                idx,
                idx_ndim,
                idx_cols,
                weight_cols,
                ..
            } => {
                let idx_rank = if rank(idx) == Some(SemRank::Vector) {
                    1
                } else {
                    *idx_ndim
                };
                match idx_rank {
                    0 => Some(SemRank::Row),
                    2 => Some(SemRank::Stacked {
                        c: *idx_cols,
                        d: *weight_cols,
                    }),
                    _ => None,
                }
            }
            LoweredCall::Binary {
                lhs,
                rhs,
                lhs_shape,
                rhs_shape,
                ..
            } => pair_rank(rank(lhs), *lhs_shape, rank(rhs), *rhs_shape),
            LoweredCall::Compare {
                lhs,
                rhs,
                rows,
                cols,
                ..
            } => pair_rank(rank(lhs), (*rows, *cols), rank(rhs), (*rows, *cols)),
            LoweredCall::Unary { src, .. }
            | LoweredCall::Cast { src, .. }
            | LoweredCall::Copy { src, .. }
            | LoweredCall::Softmax { src, .. } => rank(src),
            LoweredCall::Norm { x, .. }
            | LoweredCall::Rope { x, .. }
            | LoweredCall::MaskedFill { x, .. } => rank(x),
            LoweredCall::DenseAttn { q, .. } | LoweredCall::PagedAttn { q, .. } => rank(q),
            // axpy ghi tại chỗ vào y (chính là dest).
            LoweredCall::Scalar { kind, x, dest, .. } => match kind {
                ScaleAxpyKind::Scale => rank(x),
                ScaleAxpyKind::Axpy => rank(dest),
            },
            LoweredCall::Topk { x, k, .. } => rank(x).map(|r| match r {
                SemRank::Stacked { c, .. } => SemRank::Stacked {
                    c,
                    d: u64::try_from(*k).unwrap_or(0),
                },
                SemRank::Vector | SemRank::Row => r,
            }),
            LoweredCall::Sample {
                dest,
                logits,
                dest_ndim,
                ..
            } => {
                // Đích vô hướng (top_k = 1 trên logits vector) không mang hạng.
                let keeps_declared = *dest_ndim == 0
                    || typed_fields.contains(&*versions::base(dest))
                    || matches!(rank(logits), Some(SemRank::Stacked { .. }));
                (!keeps_declared).then_some(SemRank::Vector)
            }
            LoweredCall::Argmax { dest_rank, .. } => *dest_rank,
            LoweredCall::Matmul { .. }
            | LoweredCall::Reduce { .. }
            | LoweredCall::CrossEntropy { .. }
            | LoweredCall::PagedKvWrite { .. } => None,
        };
        for name in call.written_names().into_iter().flatten() {
            match out {
                Some(r) => ranks.insert(name.to_string(), r),
                None => ranks.remove(name),
            };
        }
    }
}

/// Hạng đích của phép từng phần tử có hai toán hạng đã qua
/// [`reject_rank_mismatch`]; `a_shape`, `b_shape` là shape lưu (hàng, cột)
/// của `a`, `b`.
fn pair_rank(
    a: Option<SemRank>,
    a_shape: (u64, u64),
    b: Option<SemRank>,
    b_shape: (u64, u64),
) -> Option<SemRank> {
    use SemRank::{Row, Stacked, Vector};
    let (p, q) = (a_shape.1, b_shape.1);
    match (a, b) {
        (Some(Stacked { c: 1, d: 1 }), Some(other @ Stacked { .. })) => Some(other),
        (Some(this @ Stacked { .. }), Some(Stacked { .. })) => Some(this),
        // [1, 1, D] với ma trận [p, D'] (p > 1) ra [1, p, D'], tức ma trận
        // [p, D'] thường: không còn là embedding xếp chồng.
        (Some(Stacked { .. }), None) if b_shape.0 != 1 => None,
        (None, Some(Stacked { .. })) if a_shape.0 != 1 => None,
        // c giữ nguyên, chiều cuối broadcast D với số cột của bên kia.
        (Some(Stacked { c, d }), _) => Some(Stacked {
            c,
            d: if d == 1 { q } else { d },
        }),
        (_, Some(Stacked { c, d })) => Some(Stacked {
            c,
            d: if d == 1 { p } else { d },
        }),
        // Vector ghép ma trận chỉ lọt khi có một phần tử: đích là ma trận.
        (Some(Vector), Some(Vector)) => Some(Vector),
        // Hai vector một hàng ra vector; ghép với ma trận thì đích là ma trận.
        (Some(Row), Some(Row)) => Some(Row),
        _ => None,
    }
}

/// Từ chối (N-0043) câu lệnh mà kernel, chạy trên shape driver lưu, cho kết
/// quả khác NumPy trên shape ngữ nghĩa. Kiểm trước khi hạ câu đó, nên
/// chương trình hợp lệ không nhận mã U- sinh ra từ cách lưu phẳng.
fn reject_rank_mismatch(
    stmt: &Stmt,
    declared: &HashMap<String, DeclaredTensor>,
    ranks: &HashMap<String, SemRank>,
) -> Result<(), DriverFailure> {
    let (Stmt::Assign { value, .. } | Stmt::AssignPair { value, .. } | Stmt::Expr(value)) = stmt
    else {
        return Ok(());
    };
    let mut value = value;
    while let ExprKind::Keep(inner) = &value.kind {
        value = inner.as_ref();
    }
    match &value.kind {
        ExprKind::Binary { op, lhs, rhs } => {
            use mll_core::ast::BinOp;
            let symbol = match op {
                BinOp::MatMul => {
                    return reject_last_dim("@", [&**lhs, &**rhs], 2, declared, ranks);
                }
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::Eq => "==",
                BinOp::Lt => "<",
                BinOp::NotEq | BinOp::Le | BinOp::Gt | BinOp::Ge => return Ok(()),
            };
            reject_pair(symbol, lhs, rhs, declared, ranks)
        }
        ExprKind::Call { callee, args } => {
            let ExprKind::Name(op) = &callee.kind else {
                return Ok(());
            };
            match (op.as_str(), args.as_slice()) {
                ("minimum" | "maximum" | "axpy" | "masked_fill", [a, b, ..]) => {
                    reject_pair(op, a, b, declared, ranks)
                }
                ("embedding", [idx, ..]) => {
                    if let ExprKind::Name(idx) = &idx.kind
                        && matches!(ranks.get(idx), Some(SemRank::Stacked { .. }))
                    {
                        return Err(unsupported(format!(
                            "embedding idx {idx} is a 3-D tensor: the driver stores an embedding with a 2-D idx as [r, c*D], so it cannot be used as an index tensor; use a 1-D `i64[n]` idx"
                        )));
                    }
                    Ok(())
                }
                (name, _) => {
                    if let Some(data) = last_dim_operands(name) {
                        reject_last_dim(name, args, data, declared, ranks)?;
                    }
                    // [r, 1, D] là r chuỗi một token, còn kernel coi r hàng là
                    // một chuỗi. k, v chỉ trùng nghĩa khi r = 1. q thì chỉ sai
                    // khi mặt nạ causal (vị trí = chỉ số hàng) che được khóa,
                    // tức k có nhiều hàng.
                    if name == "dense_attention" {
                        // Tên đối số thứ `i` khi nó là embedding nhiều hàng.
                        let stacked_rows = |i: usize| match args.get(i).map(|a| &a.kind) {
                            Some(ExprKind::Name(t))
                                if matches!(ranks.get(t), Some(SemRank::Stacked { .. }))
                                    && declared.get(t).is_some_and(|d| d.rows != 1) =>
                            {
                                Some(t)
                            }
                            _ => None,
                        };
                        if let Some(t) = stacked_rows(1).or_else(|| stacked_rows(2)) {
                            return Err(unsupported(format!(
                                "`dense_attention` reads {t}: the driver stores an embedding with a 2-D idx as [r, c*D], so the r rows of {t} ([r, 1, D]) would be read as one sequence; only r = 1 is lowered, or use a 1-D `i64[n]` idx"
                            )));
                        }
                        let causal_off =
                            matches!(args.get(4).map(|a| &a.kind), Some(ExprKind::Bool(false)));
                        let many_keys = matches!(
                            args.get(1).map(|a| &a.kind),
                            Some(ExprKind::Name(k)) if declared.get(k).is_some_and(|d| d.rows > 1)
                        );
                        if let Some(t) = stacked_rows(0)
                            && !causal_off
                            && many_keys
                        {
                            return Err(unsupported(format!(
                                "`dense_attention` reads {t} with is_causal not `false`: the driver stores an embedding with a 2-D idx as [r, c*D], so the causal mask takes the row index of {t} as its position while every row of [r, 1, D] is at position 0; pass `false`, or use a 1-D `i64[n]` idx"
                            )));
                        }
                    }
                    Ok(())
                }
            }
        }
        _ => Ok(()),
    }
}

/// Phần op theo chiều cuối và `@` của [`reject_rank_mismatch`]: embedding
/// phẳng nhiều cột ở toán hạng bất kỳ, hay vector ở một trong `data` toán hạng
/// đầu.
fn reject_last_dim<'a>(
    op: &str,
    args: impl IntoIterator<Item = &'a mll_core::ast::Expr>,
    data: usize,
    declared: &HashMap<String, DeclaredTensor>,
    ranks: &HashMap<String, SemRank>,
) -> Result<(), DriverFailure> {
    for (i, arg) in args.into_iter().enumerate() {
        let ExprKind::Name(name) = &arg.kind else {
            continue;
        };
        match ranks.get(name) {
            Some(SemRank::Stacked { c, .. }) if *c != 1 => {
                return Err(unsupported(format!(
                    "`{op}` reads flattened embedding {name} (the driver stores an embedding with a multi-column idx as [r, c*D], so a last-dimension op would run over c*D instead of D of [r, c, D])"
                )));
            }
            Some(SemRank::Vector)
                if i < data && declared.get(name).is_some_and(|t| t.rows != 1) =>
            {
                return Err(unsupported(format!(
                    "`{op}` reads {name}, a rank-1 result of `sample` that the driver stores as [n, 1], so a last-dimension op would run over one value instead of n"
                )));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Phần ghép cặp broadcast của [`reject_rank_mismatch`]. Scalar, 1-D đã khai
/// báo và tên chưa biết để phép hạ báo.
fn reject_pair(
    op: &str,
    lhs: &mll_core::ast::Expr,
    rhs: &mll_core::ast::Expr,
    declared: &HashMap<String, DeclaredTensor>,
    ranks: &HashMap<String, SemRank>,
) -> Result<(), DriverFailure> {
    let (ExprKind::Name(a), ExprKind::Name(b)) = (&lhs.kind, &rhs.kind) else {
        return Ok(());
    };
    // (hạng khác khai báo, hàng lưu, cột lưu).
    let side = |name: &str| -> Option<(Option<SemRank>, u64, u64)> {
        let t = declared.get(name)?;
        // `Row` ghép cặp đúng như ma trận một hàng mà driver lưu.
        match ranks.get(name).copied().filter(|r| *r != SemRank::Row) {
            Some(rank) => Some((Some(rank), t.rows, t.cols)),
            None => (t.ndim == 2).then_some((None, t.rows, t.cols)),
        }
    };
    let (Some(x), Some(y)) = (side(a), side(b)) else {
        return Ok(());
    };
    let unit = SemRank::Stacked { c: 1, d: 1 };
    let fits = match (x.0, y.0) {
        (None, None) | (Some(SemRank::Vector), Some(SemRank::Vector)) => true,
        // Vector `[n]` chỉ trùng ma trận/khối khi n = 1.
        (Some(SemRank::Vector), _) => x.1 == 1,
        (_, Some(SemRank::Vector)) => y.1 == 1,
        // [r, c, D] với [p, q] (tức [1, p, q]) trùng [r, c·D] với [p, q] khi
        // p = 1 và (c = 1 hoặc q = 1), hoặc khi r = c = 1: [1, D] lưu broadcast
        // với [p, q] ra đúng các số của [1, p, D'] ([`pair_rank`]).
        (Some(SemRank::Stacked { c, .. }), None) => {
            (y.1 == 1 && (c == 1 || y.2 == 1)) || (x.1 == 1 && c == 1)
        }
        (None, Some(SemRank::Stacked { c, .. })) => {
            (x.1 == 1 && (c == 1 || x.2 == 1)) || (y.1 == 1 && c == 1)
        }
        (Some(SemRank::Row), _) | (_, Some(SemRank::Row)) => unreachable!("`side` đã lọc `Row`"),
        (Some(s), Some(t)) => s == t || s == unit || t == unit,
    };
    // masked_fill còn đòi x và mask cùng shape lưu (kernel không broadcast).
    let stacked = [x.0, y.0]
        .iter()
        .any(|r| matches!(r, Some(SemRank::Stacked { .. })));
    let unequal_mask = op == "masked_fill" && stacked && (x.1, x.2) != (y.1, y.2);
    if fits && !unequal_mask {
        return Ok(());
    }
    let (name, rank) = if x.0.is_some() { (a, x.0) } else { (b, y.0) };
    Err(unsupported(match rank {
        Some(SemRank::Stacked { c, d }) => format!(
            "`{op}` pairs {a} with {b} along the wrong axes: the driver stores an embedding with a 2-D idx as [r, c*D], and {name} is [r, {c}, {d}]; use a 1-D `i64[n]` idx for `embedding`"
        ),
        _ => format!(
            "`{op}` pairs {a} with {b} along the wrong axes: {name} holds a rank-1 result of `sample`, which the driver stores as [n, 1]"
        ),
    }))
}

/// Từ chối (N-0043) câu lệnh đọc một tensor 1-D đã khai báo ở vị trí không
/// nhận 1-D. Vị trí được nhận: đối số đầu (`idx`) của `embedding`
/// và đối số thứ hai (`target`) của `cross_entropy` khi biểu thức gán là đúng
/// lời gọi đó; mọi tên khác trong biểu thức (kể cả lồng) là đọc 1-D bị chối.
fn reject_1d_operands(
    stmt: &Stmt,
    declared: &HashMap<String, DeclaredTensor>,
) -> Result<(), DriverFailure> {
    let value = match stmt {
        Stmt::Assign { value, .. } | Stmt::AssignPair { value, .. } => value,
        Stmt::Expr(value) => value,
        _ => return Ok(()),
    };
    let mut top = value;
    while let ExprKind::Keep(inner) = &top.kind {
        top = inner.as_ref();
    }
    let exempt_pos: Option<usize> = match &top.kind {
        ExprKind::Call { callee, .. } => match &callee.kind {
            ExprKind::Name(name) if name == "embedding" => Some(0),
            ExprKind::Name(name) if name == "cross_entropy" => Some(1),
            _ => None,
        },
        _ => None,
    };
    // Danh sách tên của `save_checkpoint`/`load_checkpoint` dạng Expr-statement
    // (đối số từ vị trí 1) chỉ chép byte nguyên tensor, nên nhận mọi tensor
    // 1-D.
    let checkpoint_names = matches!(stmt, Stmt::Expr(_))
        && matches!(&top.kind, ExprKind::Call { callee, .. } if matches!(
            &callee.kind,
            ExprKind::Name(name) if name == "save_checkpoint" || name == "load_checkpoint"
        ));
    let mut stack: Vec<(&mll_core::ast::Expr, bool)> = vec![(top, true)];
    while let Some((expr, is_top)) = stack.pop() {
        match &expr.kind {
            ExprKind::Name(name) => {
                if declared.get(name).is_some_and(|t| t.ndim == 1) {
                    return Err(unsupported(format!(
                        "1-D tensor {name} is only lowered as embedding idx or cross_entropy target"
                    )));
                }
            }
            ExprKind::Call { args, .. } => {
                for (i, arg) in args.iter().enumerate() {
                    let allowed = is_top
                        && (exempt_pos == Some(i) || (checkpoint_names && i >= 1))
                        && matches!(arg.kind, ExprKind::Name(_));
                    if !allowed {
                        stack.push((arg, false));
                    }
                }
            }
            ExprKind::Member { base, .. } => stack.push((base.as_ref(), false)),
            ExprKind::Keep(inner) | ExprKind::Neg(inner) => stack.push((inner.as_ref(), false)),
            ExprKind::Quantity { value, .. } | ExprKind::Named { value, .. } => {
                stack.push((value.as_ref(), false))
            }
            ExprKind::Binary { lhs, rhs, .. } => {
                stack.push((lhs.as_ref(), false));
                stack.push((rhs.as_ref(), false));
            }
            ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::Str(_)
            | ExprKind::Bool(_)
            | ExprKind::StructLit { .. } => {}
        }
    }
    Ok(())
}

fn unknown_tensor(name: &str) -> DriverFailure {
    DriverFailure::new(
        codes::consts::U_0205,
        format!("unknown tensor {name}"),
        false,
    )
}

fn parse_dtype(name: &str) -> Result<DType, DriverFailure> {
    match name {
        "f64" => Ok(DType::F64),
        "f32" => Ok(DType::F32),
        "bf16" => Ok(DType::BF16),
        "f16" => Ok(DType::F16),
        "i64" => Ok(DType::I64),
        "i32" => Ok(DType::I32),
        "i8" => Ok(DType::I8),
        "bool" => Ok(DType::Bool),
        other => Err(DriverFailure::new(
            codes::consts::U_0205,
            format!("unknown dtype {other:?}"),
            false,
        )),
    }
}

/// (rows, cols, ndim): `[]` -> scalar (1, 1, 0); `[n]` -> (n, 1, 1)
/// (chỉ i64/i32, xem `insert_declared_tensor_field`); `[r, c]` -> (r, c, 2).
/// Named dims remain unsupported. Chiều lớn hơn `i64::MAX` là N-0043: kernel
/// nhận shape và stride kiểu i64.
fn fixed_shape(dims: &[mll_core::ast::Dim]) -> Result<(u64, u64, u8), DriverFailure> {
    let values: Vec<u64> = dims
        .iter()
        .map(|d| match d {
            mll_core::ast::Dim::Fixed { value, .. } if i64::try_from(*value).is_err() => {
                Err(unsupported(format!(
                    "dimension {value} exceeds the limit {} (kernels take i64 sizes)",
                    i64::MAX
                )))
            }
            mll_core::ast::Dim::Fixed { value, .. } => Ok(*value),
            mll_core::ast::Dim::Named { .. } => {
                Err(unsupported("dynamic dimensions are not lowered yet"))
            }
        })
        .collect::<Result<Vec<u64>, DriverFailure>>()?;
    match values.as_slice() {
        [] => Ok((1, 1, 0)),
        [n] => Ok((*n, 1, 1)),
        [r, c] => Ok((*r, *c, 2)),
        _ => Err(unsupported(
            "only scalar, one- and two-dimensional tensors are lowered yet",
        )),
    }
}

/// Hằng số thực đứng làm đối số (alpha của scale/axpy, eps của norm,
/// value của masked_fill, scale của attention, temperature của sample): chỉ
/// literal `Float`, `Neg(Float)`, `Int` hoặc `Neg(Int)` (đổi sang f64 khi
/// chính xác tới 2^53). Mọi dạng khác (tên biến, member, biểu thức) chưa hạ
/// được ở phiên bản này; `what` nêu đối số trong lỗi. Kiểm miền giá trị (hữu
/// hạn, |alpha| <= f32::MAX cho toán hạng f32) thuộc planner.
fn parse_scalar_alpha(expr: &mll_core::ast::Expr, what: &str) -> Result<f64, DriverFailure> {
    let exact = |v: u64, sign: &str| {
        if v <= (1u64 << 53) {
            Ok(v as f64)
        } else {
            Err(unsupported(format!(
                "{what} integer literal {sign}{v} exceeds 2^53 exact range"
            )))
        }
    };
    let not_literal = || {
        unsupported(format!(
            "{what} must be a float, negated float, or integer literal"
        ))
    };
    match &expr.kind {
        ExprKind::Float(v) => Ok(*v),
        ExprKind::Neg(inner) => match &inner.kind {
            ExprKind::Float(v) => Ok(-*v),
            // Neg(Int) cũng là signed literal hợp lệ (parser/typeck gấp âm
            // cho Int như NegInt); trước đây -2 bị từ chối.
            ExprKind::Int(v) => exact(*v, "-").map(|x| -x),
            _ => Err(not_literal()),
        },
        ExprKind::Int(v) => exact(*v, ""),
        _ => Err(not_literal()),
    }
}

/// Đối số `top_k` của sample: literal nguyên có dấu.
/// `Int(v)` với `v <= i64::MAX` giữ nguyên; `Neg(Int(v))` gấp dấu với
/// biên `v == 2^63` thành `i64::MIN`. Miền giá trị (âm bị chặn) thuộc
/// planner ở prepare; lowering chỉ kiểm hình dạng literal và giữ
/// nguyên giá trị đã gấp dấu để planner chặn typed.
fn parse_int_arg(expr: &mll_core::ast::Expr, what: &str) -> Result<i64, DriverFailure> {
    match &expr.kind {
        ExprKind::Int(v) => {
            if *v <= i64::MAX as u64 {
                Ok(*v as i64)
            } else {
                Err(unsupported(format!(
                    "{what} integer literal {v} exceeds i64::MAX range"
                )))
            }
        }
        ExprKind::Neg(inner) => match &inner.kind {
            ExprKind::Int(v) => {
                if *v == (1u64 << 63) {
                    Ok(i64::MIN)
                } else if *v < (1u64 << 63) {
                    Ok(-(*v as i64))
                } else {
                    Err(unsupported(format!(
                        "{what} integer literal -{v} exceeds i64::MIN range"
                    )))
                }
            }
            _ => Err(unsupported(format!("{what} must be an integer literal"))),
        },
        _ => Err(unsupported(format!("{what} must be an integer literal"))),
    }
}

/// Đối số `seed` của sample: `Int(v)` u64 thô tại parser, KHÔNG
/// qua `parse_scalar_alpha` (trần 2^53 của nó sai với miền u64 của
/// seed). Mọi hình khác (Neg/Float/Bool/Name) đều bị chối tường minh.
fn parse_sample_seed(expr: &mll_core::ast::Expr) -> Result<u64, DriverFailure> {
    match &expr.kind {
        ExprKind::Int(v) => Ok(*v),
        _ => Err(unsupported(
            "sample seed must be an unsigned integer literal",
        )),
    }
}

/// Số head hay cỡ trang của op paged: như [`parse_int_arg`] và không âm. 0 do planner báo.
fn parse_paged_arg(expr: &mll_core::ast::Expr, what: &str) -> Result<i64, DriverFailure> {
    match parse_int_arg(expr, what)? {
        v if v < 0 => Err(unsupported(format!("{what} must be >= 1 (found {v})"))),
        v => Ok(v),
    }
}

fn expr_name(expr: &mll_core::ast::Expr) -> Result<String, DriverFailure> {
    match &expr.kind {
        ExprKind::Name(name) => Ok(name.clone()),
        _ => Err(unsupported(
            "expected a tensor name here, not an expression: assign the expression to a name on its own line, then use that name",
        )),
    }
}

fn driver_failure_from_dispatch(e: DispatchError) -> DriverFailure {
    match e {
        DispatchError::InitNotReady { code, headline } => {
            DriverFailure::new(code, format!("backend init not ready: {headline}"), true)
        }
        DispatchError::Resource(re) => {
            // Match theo kind (như ResourceError::diagnostic ở lớp dưới)
            // thay vì theo số, để số thứ tư sau này không rơi nhầm N-0040.
            use mll_core::plan::{QueryError, ResourceErrorKind};
            match &re.kind {
                ResourceErrorKind::InsufficientTotal { .. }
                | ResourceErrorKind::Query(QueryError::OutOfProcessResources { .. }) => {
                    DriverFailure::new(
                        codes::consts::R_0111,
                        format!("resource check failed: {re}"),
                        false,
                    )
                }
                ResourceErrorKind::InsufficientContiguous { .. } => DriverFailure::new(
                    codes::consts::R_0112,
                    format!("resource check failed: {re}"),
                    false,
                ),
                ResourceErrorKind::Query(QueryError::Unavailable { .. }) => DriverFailure::new(
                    codes::consts::N_0040,
                    format!("resource check failed: {re}"),
                    false,
                ),
                ResourceErrorKind::Budget(e) => match budget_error_code(&e.kind) {
                    Some(code) => {
                        DriverFailure::new(code, format!("resource check failed: {re}"), false)
                    }
                    None => {
                        DriverFailure::unregistered(format!("resource check failed: {re}"), false)
                    }
                },
                ResourceErrorKind::TotalOverflow { .. } => DriverFailure::new(
                    codes::consts::R_0110,
                    format!("resource check failed: {re}"),
                    false,
                ),
            }
        }
        DispatchError::KernelStatus {
            diagnostic,
            stops_session,
            ..
        } => DriverFailure {
            diagnostic,
            stops_session,
        },
        DispatchError::UnmappedStatus { status } => DriverFailure::unregistered(
            format!("kernel status {status} has no mapped diagnostic yet"),
            false,
        ),
        DispatchError::Pool(pe) => DriverFailure::new(
            mll_core::diag::Code::new(pe.code().prefix(), pe.code().number())
                .expect("pool code number is within four digits and registered"),
            format!("paged pool check failed: {pe}"),
            matches!(pe, mll_backend_cpu::paged_pool::PoolError::Overlap { .. }),
        ),
        // Scalar runtime ngoài miền.
        DispatchError::ScalarOutOfRange { value, dtype_code } => DriverFailure::new(
            codes::consts::D_0401,
            format!("scalar {value} out of range for dtype code {dtype_code}"),
            false,
        ),
        DispatchError::DescriptorInsideArena { detail } => {
            DriverFailure::unregistered(format!("descriptor inside arena/pool: {detail}"), false)
        }
        DispatchError::WorkspaceTooSmall { needed, provided } => DriverFailure::unregistered(
            format!("workspace too small: needed {needed} bytes, provided {provided}"),
            false,
        ),
        // Runner chỉ-matmul đã từ chối plan có binary (n2): lỗi lập trình
        // của driver nếu tới đây, vì execute_lowered luôn gọi runner hợp nhất.
        DispatchError::PagedPoolMissing {
            paged_attn,
            paged_kv_write,
        } => DriverFailure::unregistered(
            format!(
                "plan has {paged_attn} paged_attention and {paged_kv_write} paged_kv_write op(s) but run_step got no PoolMemory"
            ),
            false,
        ),
        DispatchError::BackwardUnsupported { op } => DriverFailure::unregistered(
            format!("backward op {op} is not supported by this runner"),
            false,
        ),
        DispatchError::Gpu(e) => {
            DriverFailure::new(e.code(), format!("gpu matmul failed: {e}"), true)
        }
    }
}

/// Kết quả biên dịch tối thiểu: plan đã qua verify/budget, sẵn sàng mở
/// session (chỉ sau bước này driver mới init backend và query).
struct PreparedPlan {
    /// `MLL_KERNEL_PATH=gpu`.
    gpu: bool,
    /// Byte bộ nhớ thiết bị của matmul lớn nhất lên GPU (0 ngoài lane gpu).
    gpu_device_bytes: u64,
    calls_snapshot: Vec<LoweredCall>,
    /// Vị trí của câu sinh ra từng phần tử của `calls_snapshot`.
    call_spans: Vec<Span>,
    /// `backward(loss)` đã ghi ở lowering, chạy sau forward ở execute;
    /// `None` giữ nguyên hành vi cũ từng byte.
    backward: Option<BackwardSite>,
    /// Thang loss đã chép vào `PlanConfig.loss_scale` của
    /// `SessionPlanInput` ở prepare; planner không mang giá trị này
    /// vào `StepPlan` nên runtime backward giữ bản sao này làm seed.
    loss_scale: Option<f64>,
    /// Lần nạp tok đã phân giải ở lowering, điền vào arena ở execute
    /// trước mọi đường fill mẫu khác (xem `execute::fill_inputs`).
    tok_loads: Vec<TokLoad>,
    /// Lệnh `load_checkpoint("path")`, chạy ở execute sau vòng
    /// fill nhưng trước runner.
    checkpoint_load: Option<CheckpointIo>,
    /// Lệnh `save_checkpoint("path")`, chạy ở execute sau
    /// forward/backward thành công.
    checkpoint_save: Option<CheckpointIo>,
    /// Decode của khối infer, chép nguyên từ lowering; `None` giữ
    /// nguyên hành vi cũ.
    infer_decode: Option<InferDecode>,
    plan: StepPlan,
    shapes: HashMap<String, (u64, u64, DType, u8)>,
    order: Vec<String>,
    /// Tensor bị một op ghi TRƯỚC mọi lần đọc dưới quy tắc khoảng sống
    /// hẹp, và driver không ghi nó ngoài op (xem `prepare::extend_liveness`): op sinh ra
    /// nó ghi đủ vùng trước khi ai đọc nên vòng fill ở execute KHÔNG điền mẫu
    /// (vùng của nó có thể dùng chung với input đã hết sống). Rỗng khi chương
    /// trình giữ quy tắc cũ.
    prewritten: HashSet<String>,
    blocks: RegionBlocks,
    /// Scratch của runner forward đã cộng vào `blocks.scratch_bytes` ở
    /// prepare (`run_step_scratch_bytes` trên vùng dò). Execute hỏi lại cỡ
    /// thật và kiểm lại ngân sách khi cỡ thật lớn hơn.
    runner_scratch_bytes: u64,
    /// Cấu hình ngân sách đã dùng ở prepare, để execute kiểm lại khi scratch
    /// thật của runner lớn hơn phần đã tính.
    budget_config: PlanConfig,
    /// Cận dưới số lần chạy kế hoạch của một lần chạy chương trình (`epochs`,
    /// tối thiểu 1); chỉ dùng cho quyết định pha 2 (`plan_wants_blas_pair`).
    run_count_hint: u64,
    /// `MLL_THREADS` đã kiểm; `None` khi không đặt.
    threads: Option<usize>,
    /// Cỡ arena step cần giữ chỗ (ít nhất 64 byte cho S_step rỗng).
    arena_len: usize,
    /// Cỡ PoolMemory cần cho các paged op (0 khi chương trình không có
    /// paged op — xem `paged_pool_len`); đã tính vào
    /// `blocks.paged_pool_bytes`.
    paged_pool_len: u64,
    /// Số trang vật lý P kernel thấy trong pool (xem `paged_pool_len`): mục
    /// bảng trang hợp lệ là `[0, P)`.
    paged_pool_pages: u64,
    /// Binding cho tensor tổng hợp của planner (`{call}:copy:a|b` —
    /// đích của cast autocast quanh matmul và các copy vật liệu hoá
    /// khác) vốn không có trong bảng declared của CLI; execute nối
    /// các binding này vào danh sách bindings đã dựng từ declared.
    synthetic_bindings: Vec<TensorBinding>,
    /// Vòng huấn luyện khi khối train có `optimizer:` (xem
    /// `train.rs`); `None` giữ nguyên đường một lần forward/backward.
    train: Option<train::TrainPlan>,
    /// Khởi tạo trọng số theo tên field, chép từ lowering.
    weight_inits: HashMap<String, mll_core::schema::WeightInit>,
    /// Tên checkpoint mang shape `[n]` thay vì `[1, n]` ([`SemRank::Row`]).
    row_vectors: HashSet<String>,
}

impl PreparedPlan {
    /// Input không có nguồn nào (initializer, checkpoint, tok, ô do vòng decode
    /// ghi): driver tự điền mẫu hoặc để 0.
    fn driver_filled_inputs(&self) -> Vec<&str> {
        let loop_inputs: Vec<&str> = self
            .infer_decode
            .iter()
            .flat_map(|d| d.loop_inputs())
            .collect();
        input_names(&self.calls_snapshot)
            .into_iter()
            .filter(|&name| {
                !self.weight_inits.contains_key(name)
                    && !loaded_by(self.checkpoint_load.as_ref(), name)
                    && !self
                        .tok_loads
                        .iter()
                        .any(|t| t.input_name == name || t.target_name == name)
                    && !loop_inputs.contains(&name)
            })
            .collect()
    }

    /// Cảnh báo khi kết quả dựa trên dữ liệu driver tự điền. Có optimizer thì
    /// nêu dữ liệu (mọi input không được huấn luyện: token, nhãn, mask...) và tham số
    /// huấn luyện không có giá trị đầu; không có optimizer thì nêu
    /// mọi input như vậy. Dữ liệu được mô tả theo đúng mẫu từng tensor: chỉ
    /// f32 thuần nhận 1, 2, 3..., chỉ số, mask và toán hạng paged có mẫu riêng,
    /// còn lại giữ 0.
    fn driver_filled_warning(&self) -> Option<String> {
        let Some(train) = &self.train else {
            let filled = self.driver_filled_inputs();
            return self.stand_in_input_warning(&filled);
        };
        let mut data = self.driver_filled_inputs();
        data.retain(|name| !train.param_names().any(|p| p == *name));
        let filled: Vec<&str> = train
            .param_names()
            .filter(|name| {
                !self.weight_inits.contains_key(*name)
                    && !loaded_by(self.checkpoint_load.as_ref(), name)
            })
            .collect();
        let params = (!filled.is_empty()).then(|| {
            let data = execute::describe_stand_ins(self, &filled);
            format!(
                "warning: no initial value for parameter(s) {}; they start from stand-in data ({data}); add an initializer such as `= normal(std, seed)` or load_checkpoint",
                filled.join(", ")
            )
        });
        let warnings: Vec<String> = self
            .stand_in_input_warning(&data)
            .into_iter()
            .chain(params)
            .collect();
        (!warnings.is_empty()).then(|| warnings.join("\n"))
    }

    /// Tensor nạp từ checkpoint mà optimizer sẽ sửa và không có giá trị đầu trong nguồn:
    /// có thể là dữ liệu quên khai `input`, khi đó loss vẫn giảm nhưng tham số học sai.
    fn trained_load_warning(&self) -> Option<String> {
        let names: Vec<&str> = self
            .train
            .as_ref()?
            .param_names()
            .filter(|name| {
                !self.weight_inits.contains_key(*name)
                    && loaded_by(self.checkpoint_load.as_ref(), name)
            })
            .collect();
        let first = names.first()?;
        Some(format!(
            "warning: {} loaded from the checkpoint will be changed by training; if any of these is data, declare it `input {first}: ...`; a parameter with an initializer such as `= zeros()` is not listed here",
            names.join(", ")
        ))
    }

    fn stand_in_input_warning(&self, filled: &[&str]) -> Option<String> {
        (!filled.is_empty()).then(|| {
            let data = execute::describe_stand_ins(self, filled);
            format!(
                "warning: no value provided for input tensor(s) {}; the driver filled them with stand-in data ({data}); load them with load_checkpoint",
                filled.join(", ")
            )
        })
    }
}

/// Lập kế hoạch + kiểm độc lập + kiểm ngân sách cho các lời gọi đã hạ.
/// Chạy ở thời biên dịch, TRƯỚC init backend và TRƯỚC query tài nguyên.
/// Pha 2 của init có lời cho kế hoạch này không: tổng Σ m·n·k của các matmul đi
/// tuyến Blas với toán hạng f32/f64 hai chiều và shape thỏa
/// `dispatch::blas_pair_shape_ok` (lời gọi mà `dispatch_matmul_checked` chia cho
/// hai luồng sau pha 2) đạt `dispatch::BLAS_PAIR_PROGRAM_MIN_WORK`. Tổng tính
/// trên một lần chạy kế hoạch; vòng huấn luyện và vòng decode chạy nó nhiều
/// lần nên tổng này là cận dưới của việc chạy cặp được. Chỉ đọc kế hoạch;
/// dispatch vẫn tự kiểm đủ lúc chạy, nên sai ở đây chỉ đổi tốc độ (bỏ lỡ chạy
/// cặp, hoặc ấm thừa), không đổi kết quả.
///
/// Chương trình có `backward(loss)` cộng thêm việc của
/// backward matmul chạy cặp được (`dispatch_matmul_backward_checked` chia hai
/// tích con cho hai luồng): mỗi matmul 2D f32/f64 thỏa
/// `dispatch::blas_pair_backward_shape_ok` góp 2·m·n·k, ở mọi tuyến (backward
/// luôn qua `mll_matmul_backward` của OpenBLAS, kể cả lane fast). Tổng một lần
/// chạy nhân `run_count_hint` (`epochs` × số khối tok, tức số bước vòng huấn
/// luyện), vì pha 2 chỉ tốn một lần cho cả vòng.
fn plan_wants_blas_pair(prepared: &PreparedPlan) -> bool {
    use mll_backend_cpu::dispatch::{
        BLAS_PAIR_PROGRAM_MIN_WORK, blas_pair_backward_shape_ok, blas_pair_shape_ok,
    };
    if prepared.threads == Some(1) {
        return false;
    }
    let dim = |v: u64| i64::try_from(v).unwrap_or(i64::MAX);
    // Việc m·n·k của một matmul chạy cặp được; None nếu không chạy cặp.
    let pair_work = |mm: &mll_core::plan::EffectiveMatmul| -> Option<u64> {
        if mm.route != mll_core::plan::types::MatmulRoute::Blas {
            return None;
        }
        let Some(LoweredCall::Matmul {
            lhs,
            rows,
            inner,
            cols,
            ..
        }) = prepared.calls_snapshot.get(mm.op_index as usize)
        else {
            return None;
        };
        let &(_, _, dtype, ndim) = prepared.shapes.get(lhs)?;
        let f32_or_f64 = matches!(dtype, DType::F32 | DType::F64);
        (ndim == 2 && f32_or_f64 && blas_pair_shape_ok(dim(*rows), dim(*inner), dim(*cols)))
            .then(|| rows.saturating_mul(*inner).saturating_mul(*cols))
    };
    // Việc 2·m·n·k của backward matmul chạy cặp được; None nếu không có
    // backward hoặc không chạy cặp.
    let backward_work = |mm: &mll_core::plan::EffectiveMatmul| -> Option<u64> {
        prepared.backward.as_ref()?;
        let Some(LoweredCall::Matmul {
            lhs,
            rows,
            inner,
            cols,
            ..
        }) = prepared.calls_snapshot.get(mm.op_index as usize)
        else {
            return None;
        };
        let &(_, _, dtype, ndim) = prepared.shapes.get(lhs)?;
        let ok = ndim == 2
            && matches!(dtype, DType::F32 | DType::F64)
            && blas_pair_backward_shape_ok(dim(*rows), dim(*inner), dim(*cols));
        let work = rows.saturating_mul(*inner).saturating_mul(*cols);
        ok.then(|| work.saturating_mul(2))
    };
    let per_run = prepared
        .plan
        .matmuls
        .iter()
        .map(|mm| {
            let fwd = pair_work(mm).unwrap_or(0);
            fwd.saturating_add(backward_work(mm).unwrap_or(0))
        })
        .fold(0u64, u64::saturating_add);
    per_run.saturating_mul(prepared.run_count_hint.max(1)) >= BLAS_PAIR_PROGRAM_MIN_WORK
}

/// Đọc `MLL_KERNEL_PATH` (ref/fast/gpu). Không đặt thì chạy `fast`, trừ CPU
/// thiếu AVX2, FMA hay F16C thì chạy `ref`. Trả đường kernel của planner và cờ
/// lane gpu: `gpu` lập kế hoạch như `ref`, chỉ matmul lên GPU (init sau backend
/// CPU; không dùng được là N-0044, không lùi về CPU). Giá trị lạ là lỗi startup
/// D-0404, không âm thầm rơi về làn mặc định. Đặt `fast` trên máy thiếu AVX2,
/// FMA hay F16C là N-0039: kernel lane fast sẽ SIGILL, và không lùi về ref.
fn kernel_path_from_env() -> Result<(KernelPath, bool), DriverFailure> {
    // `var_os`: giá trị không phải UTF-8 cũng là giá trị lạ, không phải vắng.
    let Some(value) = std::env::var_os("MLL_KERNEL_PATH") else {
        let path = match mll_backend_cpu::cpu_features::check_fast_cpu() {
            Ok(()) => KernelPath::Fast,
            Err(_) => KernelPath::Ref,
        };
        return Ok((path, false));
    };
    match value.to_str() {
        Some("ref") => Ok((KernelPath::Ref, false)),
        Some("gpu") => Ok((KernelPath::Ref, true)),
        Some("fast") => match mll_backend_cpu::cpu_features::check_fast_cpu() {
            Ok(()) => Ok((KernelPath::Fast, false)),
            Err(missing) => Err(DriverFailure::new(
                codes::consts::N_0039,
                format!(
                    "MLL_KERNEL_PATH=fast needs AVX2, FMA, F16C and OS YMM state; missing: {}",
                    missing.join(", ")
                ),
                true,
            )),
        },
        _ => Err(DriverFailure::new(
            codes::consts::D_0404,
            format!("invalid MLL_KERNEL_PATH={value:?}: expected ref, fast or gpu"),
            true,
        )),
    }
}

/// Đọc `MLL_CODEGEN` (off/cranelift/llvm; không đặt hoặc rỗng là off). Giá trị
/// lạ, hay backend không có trong bản build, là lỗi startup D-0404. Sinh mã chỉ
/// áp cho làn fast. Làn gpu lập kế hoạch như ref nên không gộp, và AdamW chạy kernel C.
fn codegen_from_env() -> Result<CodegenMode, DriverFailure> {
    let Some(value) = std::env::var_os("MLL_CODEGEN") else {
        return Ok(CodegenMode::Off);
    };
    let Some(mode) = value.to_str().and_then(CodegenMode::parse) else {
        return Err(DriverFailure::new(
            codes::consts::D_0404,
            format!("invalid MLL_CODEGEN={value:?}: expected off, cranelift or llvm"),
            true,
        ));
    };
    match mode.feature() {
        Some(feature) if !mode.available() => Err(DriverFailure::new(
            codes::consts::D_0404,
            format!(
                "MLL_CODEGEN={} needs a build with --features {feature}",
                mode.name()
            ),
            true,
        )),
        _ => Ok(mode),
    }
}

/// Đọc `MLL_THREADS`: số nguyên trong [1, số luồng logic], không đặt thì
/// `None` (giữ mặc định của driver). Giá trị khác là lỗi startup D-0404.
fn thread_count_from_env() -> Result<Option<usize>, DriverFailure> {
    let Some(value) = std::env::var_os("MLL_THREADS") else {
        return Ok(None);
    };
    let max = std::thread::available_parallelism().map_or(1, |n| n.get());
    match value.to_str().and_then(|v| v.parse::<usize>().ok()) {
        Some(n) if (1..=max).contains(&n) => Ok(Some(n)),
        _ => Err(DriverFailure::new(
            codes::consts::D_0404,
            format!("invalid MLL_THREADS={value:?}: expected an integer in [1, {max}]"),
            true,
        )),
    }
}

fn budget_failure(e: &mll_core::plan::BudgetError) -> DriverFailure {
    // Message cũ giữ nguyên ở đầu; R-0110 vượt ngân sách nối thêm số byte
    // cần (tổng các khối đã tính, kể cả scratch của runner khi đã dò) và
    // ngân sách khai báo. "at least": khi phần còn lại đã vượt, prepare không
    // dò workspace backward và scratch của runner nên tổng là cận dưới.
    let detail = match &e.kind {
        mll_core::plan::BudgetErrorKind::ExceedsBudget {
            needed_bytes,
            budget_bytes,
        } => format!(" (needs at least {needed_bytes} bytes, budget {budget_bytes} bytes)"),
        _ => String::new(),
    };
    let Some(code) = budget_error_code(&e.kind) else {
        return DriverFailure::unregistered(format!("budget check failed: {e}"), false);
    };
    DriverFailure::new(code, format!("budget check failed: {e}{detail}"), false)
}

/// Mã của lỗi ngân sách: vượt/tràn tổng là R-0110, cấu hình sai trong
/// `memory:` của chương trình là U-0206; alignment chưa có mã riêng.
fn budget_error_code(kind: &mll_core::plan::BudgetErrorKind) -> Option<mll_core::diag::Code> {
    use mll_core::plan::BudgetErrorKind;
    match kind {
        BudgetErrorKind::ExceedsBudget { .. }
        | BudgetErrorKind::ExceedsPagedBudget { .. }
        | BudgetErrorKind::TotalOverflow { .. } => Some(codes::consts::R_0110),
        BudgetErrorKind::InvalidConfig { .. } => Some(codes::consts::U_0206),
        BudgetErrorKind::Alignment(_) => None,
    }
}

/// Số trang pool KV phải chứa: tổng số mục của mọi `block_table` khác
/// tên có giá trị thật (do op tính, nạp từ checkpoint, có khởi tạo hay là bảng
/// của `KvCache`), để mỗi mục trỏ được một trang riêng. Không có bảng nào như vậy
/// thì 1 trang, vì bảng driver điền chỉ trỏ trang 0. Tràn u64 trả lỗi driver.
fn paged_table_entries(
    calls: &[LoweredCall],
    load: Option<&CheckpointIo>,
    inits: &HashMap<String, mll_core::schema::WeightInit>,
) -> Result<u64, DriverFailure> {
    let inputs: HashSet<&str> = input_names(calls).into_iter().collect();
    let mut counted: HashSet<&str> = HashSet::new();
    let mut pages: u64 = 0;
    for call in calls {
        let (name, rows, cols) = match call {
            LoweredCall::PagedAttn {
                block_table,
                block_rows,
                block_cols,
                ..
            }
            | LoweredCall::PagedKvWrite {
                block_table,
                block_rows,
                block_cols,
                ..
            } => (block_table.as_str(), *block_rows, *block_cols),
            _ => continue,
        };
        let real = call.cache().is_some()
            || !inputs.contains(&name)
            || loaded_by(load, name)
            || inits.contains_key(name);
        if real && counted.insert(name) {
            pages = rows
                .checked_mul(cols)
                .and_then(|entries| pages.checked_add(entries))
                .ok_or_else(|| unsupported("paged pool page count overflows u64"))?;
        }
    }
    Ok(pages.max(1))
}

/// Cỡ `PoolMemory` cho các paged op của chương trình và số trang vật lý
/// P kernel sẽ thấy trong đó.
///
/// Công thức đã chọn: một trang vật lý của kernel chứa
/// `2 * PAGE_TOKENS * H_KV * D` phần tử (layout `[P,2,T,Hkv,D]`), với
/// elem f32 = 4 byte ở CLI này. Pool chứa ít nhất `entries` trang như
/// vậy (`paged_table_entries`). Mọi paged op dùng cùng (T, H_KV, D)
/// (`check_paged_shared_layout`); lấy trang lớn nhất để không phụ thuộc
/// phép kiểm đó. `PoolMemory::create` đòi bội của `PAGE_BYTES` (4096) và
/// khác 0, nên cỡ làm tròn lên bội `PAGE_BYTES` tiếp theo, tối thiểu một
/// `PAGE_BYTES`. P = cỡ / cỡ trang, đúng phép chia của runner, nên có thể lớn
/// hơn `entries`: driver kiểm bảng trang theo P này, để bảng nạp và bảng do
/// op tính chịu cùng một luật.
/// Trả (0, 0) khi chương trình không có paged op (caller không tạo pool).
/// Cỡ này được tính vào `blocks.paged_pool_bytes` ở prepare; có
/// `InferMemory` thì `check_budget` so nó với `paged_budget`.
/// Tràn số học trả lỗi driver tường minh, không panic / không wrap.
fn paged_pool_len(calls: &[LoweredCall], entries: u64) -> Result<(u64, u64), DriverFailure> {
    let mut needed: u64 = 0;
    let mut seen = false;
    for call in calls {
        let (h_kv, page_tokens, cols) = match call {
            LoweredCall::PagedAttn {
                h_kv,
                page_tokens,
                cols,
                ..
            }
            | LoweredCall::PagedKvWrite {
                h_kv,
                page_tokens,
                cols,
                ..
            } => (*h_kv, *page_tokens, *cols),
            _ => continue,
        };
        seen = true;
        // Âm/0 đã bị planner chặn typed trước khi prepare tính khối
        // này (và execute chỉ tới đây sau planner qua); kẹp về 0 ở
        // đây chỉ để phép tính không panic trên đường lỗi.
        let h = u64::try_from(h_kv).unwrap_or(0);
        let t = u64::try_from(page_tokens).unwrap_or(0);
        let page_bytes = 2u64
            .checked_mul(t)
            .and_then(|v| v.checked_mul(h))
            .and_then(|v| v.checked_mul(cols))
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                unsupported(
                    "paged pool page size overflows u64 for the paged op shapes in this program",
                )
            })?;
        needed = needed.max(page_bytes);
    }
    if !seen {
        return Ok((0, 0));
    }
    let len = needed
        .max(1)
        .checked_mul(entries)
        .and_then(|v| v.checked_add(PAGE_BYTES - 1))
        .map(|v| v / PAGE_BYTES * PAGE_BYTES)
        .ok_or_else(|| unsupported("paged pool size overflows u64"))?
        .max(PAGE_BYTES);
    Ok((len, len / needed.max(1)))
}

/// Đọc tensor i32 liền (bảng trang hay chỉ số paged) từ arena.
fn arena_i32(
    arena: &[u8],
    offsets: &HashMap<&str, usize>,
    shapes: &HashMap<String, (u64, u64, DType, u8)>,
    name: &str,
) -> Result<Vec<i32>, DriverFailure> {
    let range =
        offsets
            .get(name)
            .zip(shapes.get(name))
            .and_then(|(&start, &(rows, cols, _, _))| {
                let len = usize::try_from(rows.checked_mul(cols)?)
                    .ok()?
                    .checked_mul(4)?;
                Some(start..start.checked_add(len)?)
            });
    let bytes = range
        .and_then(|r| arena.get(r))
        .ok_or_else(|| unsupported(format!("paged index tensor {name} has no arena range")))?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| i32::from_ne_bytes(*b))
        .collect())
}

/// Kiểm bảng trang trước kernel đầu tiên, sau khi điền mẫu và nạp
/// checkpoint. Chỉ xét paged op mà `block_table`, `tok_seq` và
/// `tok_pos`/`ctx_len` đều không do op nào ghi, nên giá trị trong arena là
/// giá trị op sẽ đọc; op còn lại do kernel kiểm.
/// - Bảng không nạp, không khởi tạo: driver chỉ ánh xạ khối 0, vừa
///   `page_tokens` token; cần hơn là N-0043, câu chữ nêu số token cần.
/// - Mục bảng trang op sẽ dùng mà ngoài `[0, P)` là lỗi dữ liệu D-0401, câu
///   chữ nêu bảng, vị trí và giá trị.
///
/// Chỉ số seq hay khối ngoài bảng để kernel báo (D-0401); `MLL_E_PAGE` của
/// kernel đi qua `paged_page_failure`.
fn check_paged_tables(prepared: &PreparedPlan, arena: &[u8]) -> Result<(), DriverFailure> {
    let calls = &prepared.calls_snapshot;
    // Bảng của `KvCache` chưa có trang nào trước vòng decode.
    if calls.iter().any(|c| c.cache().is_some()) {
        return Ok(());
    }
    let written: HashSet<&str> = calls
        .iter()
        .flat_map(|c| c.written_names().into_iter().flatten())
        .collect();
    let offsets = first_offsets(&prepared.plan);
    let pages = prepared.paged_pool_pages;
    for (call, &span) in calls.iter().zip(&prepared.call_spans) {
        let (op, block_table, tok_seq, index, page_tokens, block_rows, block_cols) = match call {
            LoweredCall::PagedKvWrite {
                block_table,
                tok_seq,
                tok_pos,
                page_tokens,
                block_rows,
                block_cols,
                ..
            } => (
                "paged_kv_write",
                block_table,
                tok_seq,
                tok_pos,
                *page_tokens,
                *block_rows,
                *block_cols,
            ),
            LoweredCall::PagedAttn {
                block_table,
                tok_seq,
                ctx_len,
                page_tokens,
                block_rows,
                block_cols,
                ..
            } => (
                "paged_attention",
                block_table,
                tok_seq,
                ctx_len,
                *page_tokens,
                *block_rows,
                *block_cols,
            ),
            _ => continue,
        };
        if [block_table, tok_seq, index]
            .iter()
            .any(|n| written.contains(n.as_str()))
        {
            continue;
        }
        // `page_tokens < 1` đã bị planner chối.
        let Some(page) = u64::try_from(page_tokens).ok().filter(|&p| p > 0) else {
            continue;
        };
        let is_write = matches!(call, LoweredCall::PagedKvWrite { .. });
        let seqs = arena_i32(arena, &offsets, &prepared.shapes, tok_seq)?;
        // Số token mỗi dòng cần trong sequence của nó: kv_write tới hết vị trí
        // `tok_pos`, attention đúng `ctx_len`. Giá trị âm cho 0: kernel báo.
        let reach: Vec<u64> = arena_i32(arena, &offsets, &prepared.shapes, index)?
            .into_iter()
            .map(|v| u64::try_from(v).map_or(0, |v| v + u64::from(is_write)))
            .collect();
        let supplied = loaded_by(prepared.checkpoint_load.as_ref(), block_table)
            || prepared.weight_inits.contains_key(block_table);
        let most = reach.iter().copied().max().unwrap_or(0);
        if !supplied && most > page {
            return Err(unsupported(format!(
                "{op}: {most} tokens do not fit: {block_table} is not loaded, so the driver maps only block 0 to a page, which holds page_tokens = {page} tokens; load {block_table} with load_checkpoint or raise page_tokens to at least {most}"
            ))
            .at(span));
        }
        let table = arena_i32(arena, &offsets, &prepared.shapes, block_table)?;
        // Số khối đầu của mỗi sequence mà attention đã kiểm, để không quét lại.
        let mut checked = vec![0u64; usize::try_from(block_rows).unwrap_or(0)];
        for (&seq, &tokens) in seqs.iter().zip(&reach) {
            let Some(seq) = u64::try_from(seq).ok().filter(|&s| s < block_rows) else {
                continue;
            };
            let Some(last) = tokens
                .checked_sub(1)
                .map(|t| t / page)
                .filter(|&b| b < block_cols)
            else {
                continue;
            };
            let Some(done) = checked.get_mut(seq as usize) else {
                continue;
            };
            // kv_write chỉ dùng khối chứa vị trí của dòng; attention dùng mọi
            // khối tới `ctx_len`.
            let first = if is_write { last } else { *done };
            for block in first..=last {
                let at = usize::try_from(seq * block_cols + block).ok();
                let Some(&entry) = at.and_then(|i| table.get(i)) else {
                    continue;
                };
                if !u64::try_from(entry).is_ok_and(|e| e < pages) {
                    return Err(DriverFailure::new(
                        codes::consts::D_0401,
                        format!(
                            "{op}: {block_table}[{seq}][{block}] = {entry} is not a page of the KV pool, which has P = {pages} page(s): block_table entries must be in [0, {pages})"
                        ),
                        false,
                    ));
                }
            }
            if !is_write {
                *done = (*done).max(last + 1);
            }
        }
    }
    Ok(())
}

/// `MLL_E_PAGE` lúc chạy chương trình. Trong driver này bảng trang là dữ
/// liệu của chương trình hay bảng mặc định, không phải kế toán trang của
/// runtime, nên không báo X-0240, không dừng phiên, không dump.
/// - Có bảng không nạp, không khởi tạo, không do op tính (theo luật hai bảng
///   nó là bảng duy nhất): bảng mặc định chỉ ánh xạ khối 0, là N-0043.
/// - Không thì D-0401: mục bảng ngoài `[0, P)`, hai token của một
///   `paged_kv_write` cùng ghi một (trang, vị trí), hoặc trang được ghi có hai
///   mục trong bảng. Kernel không nói ca nào.
///
/// Bảng của `KvCache` thì do vòng decode ghi, nên ở đó đây là lỗi nội bộ X-0240.
fn paged_page_failure(prepared: &PreparedPlan) -> DriverFailure {
    if prepared.calls_snapshot.iter().any(|c| c.cache().is_some()) {
        return DriverFailure::new(
            codes::consts::X_0240,
            "the kernel rejected a page that the decode loop assigned to a KvCache",
            true,
        );
    }
    let inputs = input_names(&prepared.calls_snapshot);
    let load = prepared.checkpoint_load.as_ref();
    let mut tables: Vec<&str> = Vec::new();
    for (call, &span) in prepared.calls_snapshot.iter().zip(&prepared.call_spans) {
        let (table, page_tokens) = match call {
            LoweredCall::PagedKvWrite {
                block_table,
                page_tokens,
                ..
            }
            | LoweredCall::PagedAttn {
                block_table,
                page_tokens,
                ..
            } => (block_table.as_str(), *page_tokens),
            _ => continue,
        };
        if inputs.contains(&table)
            && !loaded_by(load, table)
            && !prepared.weight_inits.contains_key(table)
        {
            return unsupported(format!(
                "{table} is not loaded, so the driver maps only block 0 to a page, which holds page_tokens = {page_tokens} tokens; either a position or ctx_len computed by the program needs another block, or two tokens write the same position; load {table} with load_checkpoint or raise page_tokens"
            ))
            .at(span);
        }
        if !tables.contains(&table) {
            tables.push(table);
        }
    }
    let pages = prepared.paged_pool_pages;
    DriverFailure::new(
        codes::consts::D_0401,
        format!(
            "paged op failed: an entry of block_table {} is not a page of the KV pool (entries must be in [0, {pages}), P = {pages} page(s)), two tokens of one paged_kv_write write the same (page, slot), or a page written by paged_kv_write is mapped by more than one entry of its block_table (unassigned entries must be -1)",
            tables.join(", ")
        ),
        false,
    )
}

/// Ánh xạ lỗi `PoolMemory::create` thành chẩn đoán typed theo mã của
/// lỗi pool thật (cùng khuôn nhánh `DispatchError::Pool`): không
/// panic, không mượn mã sai nghĩa.
fn pool_memory_failure(e: mll_backend_cpu::paged_pool::PoolError) -> DriverFailure {
    let code = e.code();
    DriverFailure::new(
        mll_core::diag::Code::new(code.prefix(), code.number())
            .expect("pool code number is within four digits and registered"),
        format!("paged pool memory creation failed: {e}"),
        matches!(e, mll_backend_cpu::paged_pool::PoolError::Overlap { .. }),
    )
}

/// Giải mã một lát [rows, cols] theo dtype thành văn bản hàng theo
/// đúng khuôn cũ của snapshot closure (`{:.1}` cho float/bf16/f16/f64,
/// nguyên cho i32/i64, 0/1 cho bool/i8; hàng cách nhau `; `, phần tử
/// cách nhau khoảng trắng). Tách từ closure snapshot để đường
/// báo cáo grad dùng lại đúng logic này mà không đổi hành vi cũ. Bọc
/// mỏng của [`decode_rows_into`].
fn decode_rows_text(buf: &[u8], base: usize, rows: u64, cols: u64, dtype: DType) -> String {
    let mut rows_text = String::new();
    decode_rows_into(&mut rows_text, buf, base, rows, cols, dtype);
    rows_text
}

/// Giá trị tensor của một dòng dump (snapshot, `grad`, `param`); `...` khi có
/// `--no-tensors`. Dòng loss đi thẳng qua [`decode_rows_text`].
fn dump_rows_into(out: &mut String, buf: &[u8], base: usize, rows: u64, cols: u64, dtype: DType) {
    if HIDE_TENSORS.load(std::sync::atomic::Ordering::Relaxed) {
        out.push_str("...");
    } else {
        decode_rows_into(out, buf, base, rows, cols, dtype);
    }
}

/// Như [`dump_rows_into`], trả chuỗi mới.
fn dump_rows_text(buf: &[u8], base: usize, rows: u64, cols: u64, dtype: DType) -> String {
    let mut text = String::new();
    dump_rows_into(&mut text, buf, base, rows, cols, dtype);
    text
}

/// Dòng `<tên>: [t0 t1 ...]` của prompt và của token vòng decode (cách nhau
/// một khoảng trắng).
fn tokens_line(name: &str, tokens: &[i64]) -> String {
    use std::fmt::Write as _;
    let mut line = format!("{name}: [");
    for (i, token) in tokens.iter().enumerate() {
        if i > 0 {
            line.push(' ');
        }
        let _ = write!(line, "{token}");
    }
    line.push_str("]\n");
    line
}

/// Như [`decode_rows_text`] nhưng nối thẳng vào `out` (không có `String`
/// trung gian theo hàng hay theo lát): `"; "` giữa các hàng, `' '` giữa
/// các phần tử. f32/f64 in qua [`fmt1`] (trùng từng byte với `{:.1}` của
/// std); bf16/f16 mở rộng về f32 như cũ rồi in cùng đường f32; số nguyên
/// in qua `write!` (ghi vào String không lỗi).
fn decode_rows_into(out: &mut String, buf: &[u8], base: usize, rows: u64, cols: u64, dtype: DType) {
    use std::fmt::Write as _;
    // Lát rỗng không có phần tử nào: quá số hàng này thì in rỗng thay vì lặp
    // theo số hàng (hàng tỉ hàng `[R, 0]` từng in ra hàng tỉ dấu `"; "`).
    if cols == 0 && rows > 1024 {
        return;
    }
    for r in 0..rows {
        if r > 0 {
            out.push_str("; ");
        }
        for c in 0..cols {
            if c > 0 {
                out.push(' ');
            }
            match dtype {
                DType::Bool | DType::I8 => {
                    let at = base + (r * cols + c) as usize;
                    let v = buf[at];
                    out.push_str(if v == 0 { "0" } else { "1" });
                }
                DType::I32 => {
                    let at = base + ((r * cols + c) * 4) as usize;
                    let v = i32::from_ne_bytes(buf[at..at + 4].try_into().unwrap());
                    let _ = write!(out, "{v}");
                }
                DType::BF16 => {
                    let at = base + ((r * cols + c) * 2) as usize;
                    let bits = u16::from_ne_bytes(buf[at..at + 2].try_into().unwrap());
                    fmt1::fmt_f32_1(out, widen_bf16(bits));
                }
                DType::F16 => {
                    let at = base + ((r * cols + c) * 2) as usize;
                    let bits = u16::from_ne_bytes(buf[at..at + 2].try_into().unwrap());
                    fmt1::fmt_f32_1(out, widen_f16(bits));
                }
                DType::F64 => {
                    let at = base + ((r * cols + c) * 8) as usize;
                    let v = f64::from_ne_bytes(buf[at..at + 8].try_into().unwrap());
                    fmt1::fmt_f64_1(out, v);
                }
                DType::I64 => {
                    let at = base + ((r * cols + c) * 8) as usize;
                    let v = i64::from_ne_bytes(buf[at..at + 8].try_into().unwrap());
                    let _ = write!(out, "{v}");
                }
                DType::F32 => {
                    let at = base + ((r * cols + c) * 4) as usize;
                    let v = f32::from_ne_bytes(buf[at..at + 4].try_into().unwrap());
                    fmt1::fmt_f32_1(out, v);
                }
            }
        }
    }
}

/// Dtype số thực theo shapes map của CLI, cho builder backward typed.
/// Tensor không có trong shapes (tensor tổng hợp) coi là số thực, như bản
/// không typed.
fn backward_is_float(shapes: &HashMap<String, (u64, u64, DType, u8)>, name: &str) -> bool {
    shapes.get(name).is_none_or(|&(_, _, dtype, _)| {
        matches!(dtype, DType::F64 | DType::F32 | DType::BF16 | DType::F16)
    })
}

/// Luật một phần tử của `backward(loss)`: loss phải là 0-D hoặc có shape
/// toàn 1. Kiểm sau khi lập plan, trước khi giữ chỗ bộ nhớ. Loss phải là
/// tensor thật trước: builder typed báo loss là hằng
/// (`non_differentiable_loss`) hoặc vắng trong plan thì bỏ qua luật này để
/// lỗi đó được báo ở execute như cũ. Lỗi khác của builder không chặn luật.
fn check_backward_loss_one_element(
    plan: &StepPlan,
    shapes: &HashMap<String, (u64, u64, DType, u8)>,
    site: &BackwardSite,
) -> Result<(), DriverFailure> {
    use mll_core::plan::PlannerError;
    let loss = site.loss.as_str();
    let is_float = |name: &str| backward_is_float(shapes, name);
    let block = decode::segment(plan, site.ops.clone());
    match build_backward_for_step_typed(&block, loss, &is_float) {
        Err(PlannerError::UnsupportedBackwardOp {
            op_kind: "non_differentiable_loss",
            ..
        }) => return Ok(()),
        Err(PlannerError::UnknownLossTensor { .. }) => return Ok(()),
        _ => {}
    }
    let Some(&(rows, cols, _, ndim)) = shapes.get(loss) else {
        return Ok(());
    };
    if ndim == 0 || (rows == 1 && cols == 1) {
        return Ok(());
    }
    Err(unsupported(format!(
        "backward(...) needs a loss with exactly one element, but `{loss}` has shape [{rows}, {cols}]; reduce it with `sum` or `mean` first"
    )))
}

/// Chạy chuỗi backward sau forward thành công và dựng các dòng
/// `grad <tên>: [...]` theo thứ tự tensor_id tăng dần (trừ loss).
///
/// Lỗi của builder map qua đúng đường lỗi planner ở prepare
/// (`planner failed: {e}` qua `DriverFailure::unregistered`); lỗi của
/// runner map qua `driver_failure_from_dispatch` hiện hành. Seed ở phần
/// tử đầu của loss (`seed_id` trong `forward_names`) là
/// `loss_scale.unwrap_or(1.0)`: với backward tuyến tính, nhân seed
/// tương đương nhân thang loss; đường này chỉ chạy khi không có optimizer
/// nên không unscale — grad in ra là grad đã thang.
/// Builder là bản `_typed` với dtype trong `shapes` (cast giữa hai số thực
/// khả vi, cast sang số nguyên là hằng). Workspace căn 64 cấp đúng số byte
/// [`backward_chain_workspace`] trả (cùng tiền kiểm với runner). Dòng grad
/// bỏ qua tensor chỉ là toán hạng phụ (idx, mask, cos, sin) mà không nhận
/// đóng góp nào. Cổng BLAS cho bước matmul do `run_backward_chain` tự
/// kiểm (driver đã `blas_init` ở `run_program`).
fn backward_grad_lines(
    plan: &StepPlan,
    forward_bindings: &[TensorBinding],
    step_base: *mut std::ffi::c_void,
    forbidden_base: &[(usize, usize)],
    shapes: &HashMap<String, (u64, u64, DType, u8)>,
    site: &BackwardSite,
    loss_scale: Option<f64>,
) -> Result<Vec<String>, DriverFailure> {
    let chain = backward_layout(plan, forward_bindings, shapes, site)?;
    let total_usize =
        usize::try_from(chain.grad_bytes).map_err(|_| backward_size_overflow("grad arena"))?;
    // Offset grad căn 64 (`backward_layout`) nên vùng cũng căn 64.
    let mut grad_arena = arena::AlignedArena::zeroed(total_usize, 64).ok_or_else(|| {
        DriverFailure::new(
            codes::consts::R_0111,
            format!("grad arena of {total_usize} bytes cannot be allocated"),
            false,
        )
    })?;
    // Forbidden như forward (arena step, cộng khoảng pool khi có paged
    // op qua forbidden_base) cộng chính arena grad theo yêu cầu
    // của run_backward_chain.
    let mut forbidden_backward: Vec<(usize, usize)> = forbidden_base.to_vec();
    forbidden_backward.push((grad_arena.as_ptr() as usize, grad_arena.len()));
    // Seed = thang loss (mặc định 1.0 khi vắng). Chuỗi
    // backward tuyến tính theo seed nên nhân seed tương đương nhân thang
    // loss. Không có optimizer nên không unscale: grad in ra ở vòng báo
    // cáo bên dưới là grad đã thang, định dạng giữ nguyên.
    let seed_value = loss_scale.unwrap_or(1.0);
    let grad_base = grad_arena.as_mut_ptr() as *mut std::ffi::c_void;
    // Workspace đúng số byte runner cần (vùng tạm cộng dồn + scratch
    // kernel lớn nhất), hỏi qua cùng tiền kiểm của runner; lỗi cấu trúc
    // map như lỗi runner. Prepare tính ngân sách bằng cùng hàm này.
    // SAFETY: step_base trỏ arena forward còn sống; grad_arena đủ tổng
    // bump căn 64 của `backward_layout`; hàm không đọc hay ghi vùng nào.
    let ws_size =
        unsafe { backward_workspace_bytes(plan, &chain, forward_bindings, step_base, grad_base) }?;
    let ws_layout = if ws_size > 0 {
        Some(
            std::alloc::Layout::from_size_align(ws_size, 64).map_err(|_| {
                DriverFailure::unregistered("backward workspace layout invalid", true)
            })?,
        )
    } else {
        None
    };
    let ws_ptr = match ws_layout {
        Some(layout) => {
            // SAFETY: layout hợp lệ, cỡ khác 0; alloc_zeroed trả null khi
            // hết bộ nhớ, kiểm ngay dưới đây trước mọi dùng con trỏ.
            let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
            if ptr.is_null() {
                return Err(DriverFailure::new(
                    codes::consts::R_0111,
                    format!("backward workspace of {ws_size} bytes cannot be allocated"),
                    false,
                ));
            }
            ptr
        }
        None => std::ptr::null_mut(),
    };
    // SAFETY: như lời gọi hỏi workspace ở trên; ws là vùng vừa cấp căn 64
    // đúng `ws_size` byte (hoặc null khi runner không cần) và được thu hồi
    // sau lời gọi.
    let result = unsafe {
        run_backward_chain(
            plan,
            &chain.graph,
            &chain.backward,
            &chain.forward_names,
            forward_bindings,
            &chain.grad_bindings,
            step_base,
            grad_base,
            chain.seed_id,
            seed_value,
            &forbidden_backward,
            ws_ptr as *mut std::ffi::c_void,
            ws_size,
        )
    };
    if let Some(layout) = ws_layout {
        // SAFETY: ws_ptr từ alloc_zeroed với đúng layout này, chưa thu hồi.
        unsafe { std::alloc::dealloc(ws_ptr, layout) };
    }
    result.map_err(driver_failure_from_dispatch)?;
    Ok(backward_report_lines(
        &chain.graph,
        &chain.backward,
        &chain.forward_names,
        chain.seed_id,
        &chain.offsets,
        &grad_arena,
        shapes,
    ))
}

/// Lỗi tràn khi tính cỡ arena grad của chuỗi backward.
fn backward_size_overflow(detail: &str) -> DriverFailure {
    unsupported(format!("backward grad arena size overflows for {detail}"))
}

/// Chuỗi backward đã dựng cùng bố trí arena grad của nó.
struct BackwardLayout {
    graph: Graph,
    backward: BackwardGraph,
    forward_names: Vec<String>,
    seed_id: u32,
    grad_bindings: Vec<TensorBinding>,
    /// Offset grad của từng tensor theo tensor_id trong arena grad.
    offsets: Vec<usize>,
    /// Cỡ arena grad: tổng bump căn 64 theo tensor_id tăng dần.
    grad_bytes: u64,
}

/// Dựng chuỗi backward của `loss` trên op của khối chứa lệnh và bố trí arena
/// grad. Nguồn duy nhất của cỡ arena grad cho cả ngân sách ở prepare lẫn arena
/// thật ở execute.
///
/// Lỗi của builder map qua đúng đường lỗi planner ở prepare
/// ([`DriverFailure::planner`]), ở dòng của op gây lỗi hay của `backward`.
fn backward_layout(
    plan: &StepPlan,
    forward_bindings: &[TensorBinding],
    shapes: &HashMap<String, (u64, u64, DType, u8)>,
    site: &BackwardSite,
) -> Result<BackwardLayout, DriverFailure> {
    let overflow = backward_size_overflow;
    let is_float = |name: &str| backward_is_float(shapes, name);
    let loss = site.loss.as_str();
    // Chỉ op của khối đó: `axpy`, gán lại hay tensor của khối khác không vào đồ thị.
    let block = decode::segment(plan, site.ops.clone());
    let (graph, backward, forward_names) =
        build_backward_for_step_typed(&block, loss, &is_float).map_err(|e| {
            // Lowering đã đòi loss là tên khai báo, nên vắng trong đồ thị của khối
            // nghĩa là không op nào đọc hay ghi nó: cũng là loss không do phép nào
            // sinh ra.
            use mll_core::plan::PlannerError;
            let e = match e {
                PlannerError::UnknownLossTensor { name }
                | PlannerError::LossNotComputed { name } => PlannerError::LossNotComputed {
                    name: versions::display(&name).into_owned(),
                },
                other => other,
            };
            let op = e.call_id().and_then(|id| block.op_index_of(id));
            let at = op.and_then(|op| site.op_spans.get(op.checked_sub(site.ops.start)? as usize));
            DriverFailure::planner(&e).at(at.copied()).at(site.span)
        })?;
    let seed_id = forward_names
        .iter()
        .position(|n| n == loss)
        .ok_or_else(|| {
            unsupported(format!(
                "backward loss tensor {loss} is not in the plan tensors"
            ))
        })? as u32;
    // Shape/dtype theo tensor_id: tensor thật lấy từ shapes map của CLI;
    // tensor tổng hợp của planner (`{call}:copy:a|b|out`) lấy từ binding
    // forward mà `prepare_plan` dựng cho nó (dtype đích của copy, shape
    // toán hạng), để grad binding khớp forward binding như runner đòi.
    let mut grad_bindings: Vec<TensorBinding> = Vec::with_capacity(forward_names.len());
    let mut offsets: Vec<usize> = Vec::with_capacity(forward_names.len());
    let mut total: u64 = 0;
    for name in &forward_names {
        let (dtype, shape) = match shapes.get(name) {
            Some(&(rows, cols, dtype, ndim)) => (dtype, checkpoint_shape(rows, cols, ndim)),
            None => {
                let no_binding = || {
                    unsupported(format!(
                        "backward tensor {name} has no shape in the driver (synthetic copy-inserted tensor)"
                    ))
                };
                let binding = forward_bindings
                    .iter()
                    .find(|b| &b.name == name)
                    .ok_or_else(no_binding)?;
                let dtype = DType::from_code(binding.dtype_code).ok_or_else(no_binding)?;
                (dtype, binding.shape.clone())
            }
        };
        // Kiểm tra tổng checked, căn 64 từng tensor đúng bump của
        // run_backward_chain: mỗi tensor chiếm numel*elem làm
        // tròn lên bội 64 theo tensor_id tăng dần.
        let mut numel: u64 = 1;
        for &dim in &shape {
            let dim = u64::try_from(dim).map_err(|_| overflow(name))?;
            numel = numel.checked_mul(dim).ok_or_else(|| overflow(name))?;
        }
        let raw = numel
            .checked_mul(elem_size(dtype))
            .ok_or_else(|| overflow(name))?;
        let aligned = raw.checked_add(63).ok_or_else(|| overflow(name))? / 64 * 64;
        total = total.checked_add(aligned).ok_or_else(|| overflow(name))?;
        offsets.push((total - aligned) as usize);
        // Grad hàng-chính liền: tensor của driver là 0-D, 1-D hoặc 2-D.
        let stride = match shape.as_slice() {
            [_, cols] => vec![*cols, 1],
            [_] => vec![1],
            _ => Vec::new(),
        };
        grad_bindings.push(TensorBinding {
            name: name.clone(),
            dtype_code: dtype as i32,
            shape,
            stride,
        });
    }
    Ok(BackwardLayout {
        graph,
        backward,
        forward_names,
        seed_id,
        grad_bindings,
        offsets,
        grad_bytes: total,
    })
}

/// Số byte workspace của chuỗi backward: đúng giá trị
/// [`backward_chain_workspace`] trả, cùng tiền kiểm của runner. Nguồn duy
/// nhất của cỡ workspace cho cả ngân sách ở prepare lẫn vùng cấp ở execute.
///
/// # Safety
/// Như [`backward_chain_workspace`]: `step_base` trỏ vùng ít nhất
/// `plan.s_step_bytes` byte, `grad_base` trỏ vùng ít nhất
/// `layout.grad_bytes` byte (hoặc null khi bằng 0); không vùng nào bị đọc
/// hay ghi.
unsafe fn backward_workspace_bytes(
    plan: &StepPlan,
    layout: &BackwardLayout,
    forward_bindings: &[TensorBinding],
    step_base: *mut std::ffi::c_void,
    grad_base: *mut std::ffi::c_void,
) -> Result<usize, DriverFailure> {
    // SAFETY: điều kiện của caller ở tài liệu hàm.
    unsafe {
        backward_chain_workspace(
            plan,
            &layout.graph,
            &layout.backward,
            &layout.forward_names,
            forward_bindings,
            &layout.grad_bindings,
            step_base,
            grad_base,
            layout.seed_id,
        )
    }
    .map_err(driver_failure_from_dispatch)
}

/// Vùng căn 64 chưa khởi tạo, chỉ để dựng descriptor khi hỏi cỡ workspace
/// ở prepare (arena thật chưa tồn tại); không byte nào được đọc hay ghi.
struct ProbeRegion {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl ProbeRegion {
    /// `None` khi layout không hợp lệ hay cấp phát thất bại.
    fn new(len: u64) -> Option<ProbeRegion> {
        let len = usize::try_from(len.max(64)).ok()?;
        let layout = std::alloc::Layout::from_size_align(len, 64).ok()?;
        // SAFETY: layout hợp lệ, cỡ khác 0; null được kiểm ngay dưới.
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            return None;
        }
        Some(ProbeRegion { ptr, layout })
    }

    fn base(&self) -> *mut std::ffi::c_void {
        self.ptr as *mut std::ffi::c_void
    }
}

impl Drop for ProbeRegion {
    fn drop(&mut self) {
        // SAFETY: ptr từ alloc với đúng layout này, chưa thu hồi.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

/// Cỡ workspace của chuỗi backward cho ngân sách ở prepare, hỏi qua
/// [`backward_workspace_bytes`] trên hai vùng dò cỡ đúng cỡ arena step và
/// arena grad. `None` khi không cấp được vùng dò hay tiền kiểm của runner
/// báo lỗi; execute gọi lại cùng hàm và báo lỗi đó sau forward như trước.
fn backward_workspace_probe(
    plan: &StepPlan,
    layout: &BackwardLayout,
    forward_bindings: &[TensorBinding],
) -> Option<u64> {
    let step = ProbeRegion::new(plan.s_step_bytes)?;
    let grad = ProbeRegion::new(layout.grad_bytes)?;
    // SAFETY: `step` có ít nhất `plan.s_step_bytes` byte, `grad` ít nhất
    // `layout.grad_bytes` byte, cả hai sống suốt lời gọi.
    let ws = unsafe {
        backward_workspace_bytes(plan, layout, forward_bindings, step.base(), grad.base())
    }
    .ok()?;
    u64::try_from(ws).ok()
}

/// Scratch của runner forward cho ngân sách ở prepare: đúng hàm mà
/// execute dùng để cấp ([`run_step_scratch_bytes`]), hỏi trên vùng dò cỡ
/// arena step. `None` (execute đếm thay) khi:
/// - không cấp được vùng dò;
/// - plan có matmul tuyến Own/OwnBatched (lane fast): workspace của tuyến đó
///   hỏi qua executor AVX2, mà hỏi ở đây sẽ tạo executor (và luồng của nó)
///   trước init backend, đổi trạng thái tiến trình mà init đo (Threads,
///   VmSize);
/// - chương trình có paged op (`paged_pool_len > 0`): workspace paged hỏi trên
///   pool thật, mà tạo pool dò (memfd, cấp trang thật) trước init cũng đổi
///   trạng thái đó.
///
/// Khi `None`, execute (sau init, trước bước đầu) hỏi lại với plan và pool thật
/// rồi kiểm lại ngân sách với cỡ thật, nên phần được tính vẫn bằng phần cấp.
fn runner_scratch_probe(
    plan: &StepPlan,
    forward: &[TensorBinding],
    paged_pool_len: u64,
) -> Option<u64> {
    if paged_pool_len > 0
        || plan
            .matmuls
            .iter()
            .any(|mm| mm.route != mll_core::plan::types::MatmulRoute::Blas)
    {
        return None;
    }
    let step = ProbeRegion::new(plan.s_step_bytes)?;
    // SAFETY: `step` có ít nhất `plan.s_step_bytes` byte và sống suốt lời gọi;
    // `forward` mô tả đúng vùng đó như ở execute; hàm chỉ dựng descriptor và
    // hỏi workspace, không đọc hay ghi byte nào. Không pool: plan không có
    // paged op (kiểm ở trên).
    let bytes = unsafe { run_step_scratch_bytes(plan, forward, step.base(), None) };
    u64::try_from(bytes).ok()
}

/// Binding forward của mọi tensor theo `order` cộng binding tổng hợp của
/// planner; prepare và execute dựng cùng một danh sách.
///
/// Binding giữ shape khai báo 2-D cho MỌI tensor kể cả norm weight/bias
/// ([1,D]): runner tự chuyển descriptor weight/bias thành 1-D [D] tại
/// điểm gọi kernel norm — binding toàn cục 1-D cho một tên sẽ
/// phá vỡ mọi vai trò 2-D khác của cùng tensor đó. Embedding dest giữ
/// phẳng 2-D [idx_rows, idx_cols*D]; runner tự chuyển descriptor out thành
/// 3-D [idx_rows, idx_cols, D] tại điểm gọi kernel embedding.
/// Tensor tổng hợp (autocast copies quanh
/// matmul) lấy binding đã dựng ở prepare từ MatmulCallSpec; thiếu chúng
/// thì runner báo missing binding cho call0:copy:a|b.
fn forward_bindings(
    order: &[String],
    shapes: &HashMap<String, (u64, u64, DType, u8)>,
    synthetic: &[TensorBinding],
) -> Vec<TensorBinding> {
    let mut bindings: Vec<TensorBinding> = order
        .iter()
        .map(|name| {
            let (rows, cols, dtype, ndim) = shapes[name];
            // Scalar binding: ndim 0, shape/stride rỗng — kernel
            // reduce nhận out 0-D. Tensor 1-D là `[n]` stride
            // `[1]`. Tensor 2-D giữ shape/stride cũ.
            let shape = checkpoint_shape(rows, cols, ndim);
            let stride = contiguous_stride(cols, ndim);
            TensorBinding {
                name: name.clone(),
                dtype_code: dtype as i32,
                shape,
                stride,
            }
        })
        .collect();
    bindings.extend(synthetic.iter().cloned());
    bindings
}

/// Dòng `grad <tên>: [...]` theo thứ tự tensor_id tăng dần (trừ loss).
fn backward_report_lines(
    graph: &Graph,
    backward: &BackwardGraph,
    forward_names: &[String],
    seed_id: u32,
    offsets: &[usize],
    grad_arena: &[u8],
    shapes: &HashMap<String, (u64, u64, DType, u8)>,
) -> Vec<String> {
    // Đích của đóng góp và toán hạng phụ của các op trong graph: tensor chỉ
    // là toán hạng phụ mà không nhận đóng góp nào không có dòng grad.
    let mut has_contribution = vec![false; forward_names.len()];
    for c in &backward.contributions {
        if let Some(flag) = has_contribution.get_mut(c.target as usize) {
            *flag = true;
        }
    }
    let mut differentiable_input = vec![false; forward_names.len()];
    let mut aux_operand = vec![false; forward_names.len()];
    for (_, op) in graph.ops() {
        for id in op.inputs() {
            if let Some(flag) = differentiable_input.get_mut(id as usize) {
                *flag = true;
            }
        }
        for id in op.aux_inputs() {
            if let Some(flag) = aux_operand.get_mut(id as usize) {
                *flag = true;
            }
        }
    }
    let mut lines = Vec::new();
    for (id, name) in forward_names.iter().enumerate() {
        // Tên gán lại: chỉ giá trị cuối của tên có dòng, kể cả khi giá trị đó không
        // nằm trên đường tới loss (khi đó không in gì).
        if id as u32 == seed_id || !versions::is_latest(name, shapes.keys()) {
            continue;
        }
        if !has_contribution[id] && aux_operand[id] && !differentiable_input[id] {
            continue;
        }
        // Tensor tổng hợp (bản copy quanh matmul) không có trong shapes
        // map của CLI và không có dòng grad; các tensor còn lại decode
        // theo dtype/shape như snapshot thường.
        let Some(&(rows, cols, dtype, ndim)) = shapes.get(name) else {
            continue;
        };
        let (rows, cols) = report_rows_cols(rows, cols, ndim);
        let rows_text = dump_rows_text(grad_arena, offsets[id], rows, cols, dtype);
        lines.push(format!("grad {name}: [{rows_text}]\n"));
    }
    lines
}

fn paged_failure(e: mll_core::paged::PagedError) -> DriverFailure {
    let stops = matches!(e.code(), mll_core::paged::PagedCode::X0240);
    // PagedError::to_string() đã mở đầu bằng mã (vd "X-0240: ...");
    // cắt tiền tố đó để Diagnostic không in mã hai lần.
    let text = e.to_string();
    let headline = text
        .split_once(": ")
        .map(|(_, rest)| rest.to_string())
        .unwrap_or(text);
    DriverFailure::new(
        mll_core::diag::Code::new(e.code().prefix(), e.code().number())
            .expect("paged code number is within four digits and registered"),
        headline,
        stops,
    )
}

/// Dựng ca alias ws/kv_cache qua `PoolMemory` thật: `ws` và `kv_cache`
/// cùng byte vật lý qua hai view double-mmap; `check_call` phải chặn
/// trước kernel (X-0230).
#[cfg(feature = "fault-injection")]
fn alias_ws_failure() -> DriverFailure {
    use mll_backend_cpu::ffi::MllTensor;
    use mll_backend_cpu::paged_pool::{Operand, Role};
    let mut pool = match PoolMemory::create(PAGE_BYTES) {
        Ok(p) => p,
        Err(e) => {
            return DriverFailure::new(
                codes::consts::X_0230,
                format!("cannot create pool for alias injection: {e}"),
                true,
            );
        }
    };
    let shape = [4, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let make = |ptr: *mut u8| MllTensor {
        data: ptr as *mut std::ffi::c_void,
        dtype: 2,
        ndim: 1,
        shape,
        stride,
    };
    // SAFETY: pool còn sống tới khi check_call chạy ngay sau; chỉ lấy địa chỉ để dựng descriptor.
    let first = unsafe { pool.views()[0].as_mut_ptr() };
    let second = match pool.map_view(0, PAGE_BYTES) {
        // SAFETY: v vừa map từ pool còn sống; địa chỉ chỉ dùng trong ca alias-injection này.
        Ok(v) => unsafe { v.as_mut_ptr() },
        Err(e) => {
            return DriverFailure::new(
                codes::consts::X_0230,
                format!("cannot map second view for alias injection: {e}"),
                true,
            );
        }
    };
    let kv_cache = make(first);
    let ws_desc = make(second);
    let operands = [
        Operand {
            role: Role::In,
            desc: &kv_cache,
        },
        Operand {
            role: Role::Ws,
            desc: &ws_desc,
        },
    ];
    match pool.check_call(&operands, std::ptr::null(), 0) {
        Err(pe) => {
            // PoolError::to_string() đã chứa mã; cắt tiền tố để Diagnostic
            // không in X-0230 hai lần trong cùng headline.
            let text = pe.to_string();
            let detail = text
                .split_once(": ")
                .map(|(_, rest)| rest.to_string())
                .unwrap_or(text);
            DriverFailure::new(
                codes::consts::X_0230,
                format!("workspace aliases kv_cache physically: {detail}"),
                true,
            )
        }
        Ok(_) => DriverFailure::new(
            codes::consts::X_0230,
            "alias injection did not trigger (pool check passed unexpectedly)",
            true,
        ),
    }
}

/// Đính dump pool vào headline khi lỗi dừng session: bảng trang,
/// tags và free list đọc qua `PagedPool`.
fn append_dump(mut failure: DriverFailure, pool: &PagedPool) -> DriverFailure {
    let dump = format!(
        " [block_table={:?} tags={:?} free_list={:?}]",
        pool.block_table(),
        pool.tags(),
        pool.free_list()
    );
    let code = failure.diagnostic.code();
    let phase = codes::lookup(code)
        .map(|r| r.phase)
        .unwrap_or(Phase::Runtime);
    failure.diagnostic = Diagnostic::new(
        code,
        code.prefix().responsibility(),
        phase,
        format!("{}{dump}", failure.diagnostic.headline()),
    );
    failure
}

#[cfg(test)]
mod tests {
    use super::{DriverFailure, budget_failure, driver_failure_from_dispatch};
    use mll_backend_cpu::dispatch::DispatchError;
    use mll_core::codes;
    use mll_core::diag::{Phase, Responsibility};
    use mll_core::plan::{
        AlignmentError, BudgetError, BudgetErrorKind, ResourceError, ResourceErrorKind,
    };

    fn resource_failure(kind: ResourceErrorKind) -> DriverFailure {
        driver_failure_from_dispatch(DispatchError::Resource(ResourceError { kind }))
    }

    #[test]
    fn unregistered_uses_ice_0502_compile_compiler() {
        let failure = DriverFailure::unregistered("internal driver error", false);
        assert_eq!(failure.diagnostic.code(), codes::consts::ICE_0502);
        assert_eq!(failure.diagnostic.phase(), Phase::Compile);
        assert_eq!(
            failure.diagnostic.responsibility(),
            Responsibility::Compiler
        );
        assert_eq!(failure.diagnostic.headline(), "internal driver error");
        assert!(!failure.stops_session);
    }

    #[test]
    fn resource_dispatch_budget_errors_map_to_registered_codes() {
        let alignment = AlignmentError {
            declared: 3,
            backend: 64,
            span: None,
        };
        let cases = [
            (
                ResourceErrorKind::Budget(BudgetError {
                    kind: BudgetErrorKind::ExceedsBudget {
                        needed_bytes: 10,
                        budget_bytes: 5,
                    },
                }),
                codes::consts::R_0110,
                Responsibility::Hardware,
            ),
            (
                ResourceErrorKind::Budget(BudgetError {
                    kind: BudgetErrorKind::ExceedsPagedBudget {
                        what: "KV pool",
                        needed_bytes: 10,
                        budget_bytes: 5,
                    },
                }),
                codes::consts::R_0110,
                Responsibility::Hardware,
            ),
            (
                ResourceErrorKind::Budget(BudgetError {
                    kind: BudgetErrorKind::TotalOverflow { field: "step" },
                }),
                codes::consts::R_0110,
                Responsibility::Hardware,
            ),
            (
                ResourceErrorKind::Budget(BudgetError {
                    kind: BudgetErrorKind::InvalidConfig {
                        detail: "budget must be greater than zero".into(),
                    },
                }),
                codes::consts::U_0206,
                Responsibility::User,
            ),
            (
                ResourceErrorKind::Budget(BudgetError {
                    kind: BudgetErrorKind::Alignment(alignment),
                }),
                codes::consts::ICE_0502,
                Responsibility::Compiler,
            ),
        ];
        for (kind, code, responsibility) in cases {
            let re = ResourceError { kind };
            let headline = format!("resource check failed: {re}");
            let failure = resource_failure(re.kind);
            assert_eq!(failure.diagnostic.code(), code, "{headline}");
            assert_eq!(failure.diagnostic.phase(), Phase::Compile, "{headline}");
            assert_eq!(
                failure.diagnostic.responsibility(),
                responsibility,
                "{headline}"
            );
            assert_eq!(failure.diagnostic.headline(), headline);
            assert!(!failure.stops_session);
        }
    }

    #[test]
    fn resource_dispatch_total_overflow_maps_r0110() {
        let re = ResourceError {
            kind: ResourceErrorKind::TotalOverflow { field: "overhead" },
        };
        let headline = format!("resource check failed: {re}");
        let failure = resource_failure(re.kind);
        assert_eq!(failure.diagnostic.code(), codes::consts::R_0110);
        assert_eq!(failure.diagnostic.phase(), Phase::Compile);
        assert_eq!(
            failure.diagnostic.responsibility(),
            Responsibility::Hardware
        );
        assert_eq!(failure.diagnostic.headline(), headline);
        assert!(!failure.stops_session);
    }

    #[test]
    fn budget_failure_keeps_r0110_detail_and_maps_alignment_to_ice() {
        let exceeds = BudgetError {
            kind: BudgetErrorKind::ExceedsBudget {
                needed_bytes: 2048,
                budget_bytes: 1024,
            },
        };
        let failure = budget_failure(&exceeds);
        assert_eq!(failure.diagnostic.code(), codes::consts::R_0110);
        assert_eq!(
            failure.diagnostic.headline(),
            "budget check failed: memory plan exceeds declared budget (needs at least 2048 bytes, budget 1024 bytes)"
        );

        let invalid = BudgetError {
            kind: BudgetErrorKind::InvalidConfig {
                detail: "bad budget".into(),
            },
        };
        assert_eq!(
            budget_failure(&invalid).diagnostic.code(),
            codes::consts::U_0206
        );

        let alignment = BudgetError {
            kind: BudgetErrorKind::Alignment(AlignmentError {
                declared: 3,
                backend: 64,
                span: None,
            }),
        };
        assert_eq!(
            budget_failure(&alignment).diagnostic.code(),
            codes::consts::ICE_0502
        );
    }
}

//! Sinh mã tùy chọn cho làn `fast`, bật bằng `MLL_CODEGEN=cranelift|llvm`.
//!
//! Hai việc: gộp chuỗi phép từng phần tử f32 liên tiếp thành một vòng lặp
//! ([`fuse`]) và sinh một lượt AdamW ([`adamw`]). Cả hai dựng cùng một biểu
//! diễn trung gian ([`Program`]) rồi hạ xuống Cranelift hoặc LLVM. Mỗi phép
//! giữ đúng thứ tự toán hạng và làm tròn đúng một lần như kernel C (không gộp
//! nhân-cộng thành FMA).
//!
//! Mặc định tắt. Bản build mặc định không kèm backend nào và đi đúng đường cũ.

pub mod adamw;
pub(crate) mod fuse;
#[cfg(feature = "jit-cranelift")]
mod lower_cranelift;
#[cfg(feature = "jit-llvm")]
mod lower_llvm;
#[cfg(test)]
mod tests;

use std::collections::HashMap;
use std::io::Write as _;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};

use crate::dispatch::BINARY_PARALLEL_MIN_NUMEL;
use crate::thread_pool::ThreadPool;

/// Tensor nhỏ hơn ngưỡng này đi đường kernel C: chi phí kiểm và gọi hàm sinh
/// mã không đáng.
pub const MIN_NUMEL: usize = 4096;

/// Chế độ sinh mã (`MLL_CODEGEN`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CodegenMode {
    /// Chỉ kernel C.
    #[default]
    Off,
    Cranelift,
    Llvm,
}

impl CodegenMode {
    /// `None` khi giá trị lạ; chuỗi rỗng là `off`.
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "" | "off" => Some(Self::Off),
            "cranelift" => Some(Self::Cranelift),
            "llvm" => Some(Self::Llvm),
            _ => None,
        }
    }

    /// Giá trị `MLL_CODEGEN` của chế độ.
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Cranelift => "cranelift",
            Self::Llvm => "llvm",
        }
    }

    /// Cargo feature cần bật để có backend; `None` với `off`.
    pub fn feature(self) -> Option<&'static str> {
        match self {
            Self::Off => None,
            Self::Cranelift => Some("jit-cranelift"),
            Self::Llvm => Some("jit-llvm"),
        }
    }

    /// Bản build này có backend của chế độ.
    pub fn available(self) -> bool {
        match self {
            Self::Off => true,
            Self::Cranelift => cfg!(feature = "jit-cranelift"),
            Self::Llvm => cfg!(feature = "jit-llvm"),
        }
    }
}

static MODE: OnceLock<CodegenMode> = OnceLock::new();

/// Đặt chế độ của tiến trình; driver gọi một lần lúc khởi động, lần gọi sau bị
/// bỏ qua.
pub fn set_mode(mode: CodegenMode) {
    let _ = MODE.set(mode);
}

/// Chế độ của tiến trình; `Off` khi chưa đặt.
pub fn mode() -> CodegenMode {
    MODE.get().copied().unwrap_or_default()
}

static FUSED_GROUPS: AtomicU64 = AtomicU64::new(0);
static FUSED_OPS: AtomicU64 = AtomicU64::new(0);
static ADAMW_STEPS: AtomicU64 = AtomicU64::new(0);

/// Số lượt đã chạy bằng mã sinh ra, cộng dồn cả tiến trình.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Nhóm gộp đã chạy.
    pub fused_groups: u64,
    /// Op nằm trong các nhóm đó.
    pub fused_ops: u64,
    /// Bước AdamW (mỗi param một lượt).
    pub adamw_steps: u64,
}

pub fn stats() -> Stats {
    Stats {
        fused_groups: FUSED_GROUPS.load(Ordering::Relaxed),
        fused_ops: FUSED_OPS.load(Ordering::Relaxed),
        adamw_steps: ADAMW_STEPS.load(Ordering::Relaxed),
    }
}

/// Một giá trị f32 của một phần tử; toán hạng trỏ tới nút đứng trước.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Node {
    /// Phần tử `i` của buffer.
    Load(usize),
    /// Tham số vô hướng.
    Scalar(usize),
    Add(usize, usize),
    Sub(usize, usize),
    Mul(usize, usize),
    Div(usize, usize),
    Sqrt(usize),
    /// `(x < 0) ? 0 : x` như kernel relu: NaN và -0.0 giữ nguyên.
    Relu(usize),
}

/// Thân vòng lặp theo phần tử `i`: tính `nodes` theo thứ tự (mọi `Load` đọc
/// trước lần ghi đầu của khối đang xử lý), rồi ghi `stores`.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Program {
    pub(crate) buffers: usize,
    pub(crate) scalars: usize,
    pub(crate) nodes: Vec<Node>,
    /// `(buffer, nút)` theo thứ tự ghi.
    pub(crate) stores: Vec<(usize, usize)>,
}

impl Program {
    pub(crate) fn push(&mut self, node: Node) -> usize {
        self.nodes.push(node);
        self.nodes.len() - 1
    }

    /// Mọi chỉ số trong phạm vi và toán hạng trỏ ngược.
    fn is_well_formed(&self) -> bool {
        self.nodes.iter().enumerate().all(|(i, node)| match *node {
            Node::Load(b) => b < self.buffers,
            Node::Scalar(s) => s < self.scalars,
            Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) | Node::Div(a, b) => a < i && b < i,
            Node::Sqrt(a) | Node::Relu(a) => a < i,
        }) && self
            .stores
            .iter()
            .all(|&(b, n)| b < self.buffers && n < self.nodes.len())
    }
}

/// Hàm đã sinh: `(con trỏ từng buffer, scalar, n)`, xử lý phần tử `0..n`.
pub(crate) type KernelFn = unsafe extern "C" fn(*const *mut f32, *const f32, usize);

/// Kết quả dịch theo chế độ rồi theo chương trình; `None` là dịch hỏng.
type Cache = HashMap<CodegenMode, HashMap<Program, Option<KernelFn>>>;

static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();

/// Hàm đã sinh cho `program`, dịch một lần mỗi tiến trình. `None` khi không
/// dịch được (báo một lần ra stderr); caller đi đường kernel C.
pub(crate) fn compile(mode: CodegenMode, program: &Program) -> Option<KernelFn> {
    let cache = CACHE.get_or_init(Default::default);
    let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
    let by_program = cache.entry(mode).or_default();
    if let Some(&kernel) = by_program.get(program) {
        return kernel;
    }
    let kernel = match lower(mode, program) {
        Ok(kernel) => Some(kernel),
        Err(why) => {
            // `eprintln!` panic khi stderr đóng (EPIPE).
            let _ = writeln!(
                std::io::stderr(),
                "warning: MLL_CODEGEN={}: {why}; using the C kernels",
                mode.name()
            );
            None
        }
    };
    by_program.insert(program.clone(), kernel);
    kernel
}

fn lower(mode: CodegenMode, program: &Program) -> Result<KernelFn, String> {
    if !program.is_well_formed() {
        return Err("malformed program".to_string());
    }
    match mode {
        #[cfg(feature = "jit-cranelift")]
        CodegenMode::Cranelift => lower_cranelift::compile(program),
        #[cfg(feature = "jit-llvm")]
        CodegenMode::Llvm => lower_llvm::compile(program),
        _ => Err("this build has no backend for that mode".to_string()),
    }
}

/// Chạy `kernel` trên phần tử `0..n`. Khi `n` đủ lớn và có `pool` nhiều hơn một
/// worker, chia thành các khoảng liên tiếp dài bội 8 (ngưỡng và cách chia như
/// binary song song).
///
/// # Safety
/// - `kernel` dịch từ một [`Program`] có đúng `bufs.len()` buffer và
///   `scalars.len()` scalar.
/// - Mỗi `bufs[k]` trỏ `n` phần tử f32 hợp lệ, căn 4 byte; hai buffer bất kỳ rời
///   nhau hoặc trùng đúng địa chỉ đầu.
/// - Không tác nhân nào khác đọc hay ghi các buffer này trong lúc chạy.
pub(crate) unsafe fn run_kernel(
    kernel: KernelFn,
    bufs: &[*mut f32],
    scalars: &[f32],
    n: usize,
    pool: Option<&ThreadPool>,
) {
    let threads = pool.map_or(1, ThreadPool::thread_count);
    let Some(pool) = pool.filter(|_| threads > 1 && n >= BINARY_PARALLEL_MIN_NUMEL) else {
        // SAFETY: theo `# Safety`.
        unsafe { kernel(bufs.as_ptr(), scalars.as_ptr(), n) };
        return;
    };
    struct SendPtr(*mut f32);
    // SAFETY: mỗi khoảng chỉ đọc/ghi phần tử `start..start+len` của từng buffer;
    // các khoảng rời nhau, hai buffer trùng đúng địa chỉ cũng chỉ chạm cùng chỉ
    // số trong một khoảng. `execute_batch` trả về sau khi mọi khoảng xong.
    unsafe impl Send for SendPtr {}
    let chunk = n.div_ceil(threads).next_multiple_of(8);
    let jobs: Vec<_> = (0..n.div_ceil(chunk))
        .map(|k| {
            let start = k * chunk;
            let len = chunk.min(n - start);
            let bufs: Vec<SendPtr> = bufs
                .iter()
                // SAFETY: `start < n`, mỗi buffer dài `n` phần tử.
                .map(|&p| SendPtr(unsafe { p.add(start) }))
                .collect();
            let scalars = scalars.to_vec();
            move || {
                let raw: Vec<*mut f32> = bufs.iter().map(|p| p.0).collect();
                // SAFETY: theo `# Safety` của `run_kernel` trên khoảng này.
                unsafe { kernel(raw.as_ptr(), scalars.as_ptr(), len) }
            }
        })
        .collect();
    pool.execute_batch(jobs);
}

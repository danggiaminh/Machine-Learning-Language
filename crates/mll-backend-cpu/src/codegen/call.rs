//! Ranh giới gọi hàm đã sinh: nơi duy nhất gọi một [`KernelFn`] theo [`Program`] trên tensor
//! của plan. Buffer chỉ tới từ view đã kiểm ([`CheckedBuffers`]), hàm chỉ tới từ bộ dịch kèm số
//! buffer và scalar nó đọc ([`Kernel`]), nên [`run_kernel`] là hàm an toàn.

use std::marker::PhantomData;

use mll_core::dtype::DType;

use super::{CodegenMode, KernelFn, Program, compile};
use crate::dispatch::{BINARY_PARALLEL_MIN_NUMEL, binary_flat_contiguous};
use crate::paged_pool::tensor_byte_range;
use crate::region::TensorView;
use crate::thread_pool::ThreadPool;

/// Hàm đã sinh kèm số buffer và scalar của [`Program`] nguồn.
pub(crate) struct Kernel {
    run: KernelFn,
    buffers: usize,
    scalars: usize,
}

impl Kernel {
    /// `None` khi không dịch được ([`compile`]).
    pub(crate) fn compile(mode: CodegenMode, program: &Program) -> Option<Kernel> {
        Some(Kernel {
            run: compile(mode, program)?,
            buffers: program.buffers,
            scalars: program.scalars,
        })
    }
}

/// Các buffer f32 liền, cùng số phần tử, đôi một rời nhau hoặc trùng đúng cả khoảng.
pub(crate) struct CheckedBuffers<'v> {
    ptrs: Vec<*mut f32>,
    /// Khoảng byte `[đầu, cuối)` của từng buffer.
    ranges: Vec<(usize, usize)>,
    numel: usize,
    _views: PhantomData<TensorView<'v>>,
}

impl<'v> CheckedBuffers<'v> {
    /// `None` khi danh sách rỗng hay một view rỗng, khác f32, không liền, khác số phần tử với
    /// view đầu, hoặc chồng một phần lên view khác.
    pub(crate) fn new(views: &[TensorView<'v>]) -> Option<Self> {
        let mut ptrs = Vec::with_capacity(views.len());
        let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(views.len());
        let mut numel = None;
        for view in views {
            let desc = view.desc();
            let data = desc.data.cast::<f32>();
            if desc.dtype != DType::F32.code()
                || !binary_flat_contiguous(desc, view.shape().len())
                || data.is_null()
                || !data.is_aligned()
            {
                return None;
            }
            // View liền: khoảng byte đúng bằng `số phần tử * 4`.
            let range = tensor_byte_range(desc).ok()?;
            let n = (range.1 - range.0) / size_of::<f32>();
            if n == 0 || *numel.get_or_insert(n) != n {
                return None;
            }
            if ranges.iter().any(|&r| r != range && intersect(r, range)) {
                return None;
            }
            ptrs.push(data);
            ranges.push(range);
        }
        Some(Self {
            ptrs,
            ranges,
            numel: numel?,
            _views: PhantomData,
        })
    }

    pub(crate) fn numel(&self) -> usize {
        self.numel
    }

    /// Buffer `i` và `j` chung bộ nhớ; khi đó chúng trùng đúng cả khoảng.
    pub(crate) fn overlap(&self, i: usize, j: usize) -> bool {
        self.ranges[i] == self.ranges[j]
    }
}

fn intersect(x: (usize, usize), y: (usize, usize)) -> bool {
    x.0 < y.1 && y.0 < x.1
}

/// Con trỏ buffer gửi sang worker của một khoảng.
struct SendPtr(*mut f32);

// SAFETY: mỗi khoảng chỉ đọc/ghi phần tử `start..start+len` của từng buffer; các khoảng rời
// nhau, hai buffer trùng đúng địa chỉ cũng chỉ chạm cùng chỉ số trong một khoảng. Luồng gọi chờ
// trong `execute_batch` tới khi mọi khoảng xong nên bộ nhớ còn sống và không ai khác chạm.
unsafe impl Send for SendPtr {}

/// Chạy `kernel` trên mọi phần tử của `bufs`. Khi đủ lớn và có `pool` nhiều hơn một worker,
/// chia thành các khoảng liên tiếp dài bội 8 (ngưỡng và cách chia như binary song song).
///
/// Trả `false` khi số buffer hay scalar không đúng số `kernel` cần; khi đó chưa byte nào bị ghi.
pub(crate) fn run_kernel(
    kernel: &Kernel,
    bufs: &CheckedBuffers<'_>,
    scalars: &[f32],
    pool: Option<&ThreadPool>,
) -> bool {
    if bufs.ptrs.len() != kernel.buffers || scalars.len() != kernel.scalars {
        return false;
    }
    let run = kernel.run;
    let n = bufs.numel;
    let threads = pool.map_or(1, ThreadPool::thread_count);
    let Some(pool) = pool.filter(|_| threads > 1 && n >= BINARY_PARALLEL_MIN_NUMEL) else {
        // SAFETY: `run` dịch từ chương trình có đúng số buffer và scalar này (vừa kiểm), mỗi
        // buffer đủ `n` phần tử f32 căn 4, hai buffer rời nhau hoặc trùng đúng
        // (`CheckedBuffers::new`). View là `!Send` và mượn arena nên không luồng nào khác chạm.
        unsafe { run(bufs.ptrs.as_ptr(), scalars.as_ptr(), n) };
        return true;
    };
    let chunk = n.div_ceil(threads).next_multiple_of(8);
    let jobs: Vec<_> = (0..n.div_ceil(chunk))
        .map(|k| {
            let start = k * chunk;
            let len = chunk.min(n - start);
            let bufs: Vec<SendPtr> = bufs
                .ptrs
                .iter()
                // SAFETY: `start < n`, mỗi buffer dài `n` phần tử.
                .map(|&p| SendPtr(unsafe { p.add(start) }))
                .collect();
            let scalars = scalars.to_vec();
            move || {
                let raw: Vec<*mut f32> = bufs.iter().map(|p| p.0).collect();
                // SAFETY: như nhánh tuần tự, trên khoảng `start..start+len` của riêng job này.
                unsafe { run(raw.as_ptr(), scalars.as_ptr(), len) }
            }
        })
        .collect();
    pool.execute_batch(jobs);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::region::{AlignedArena, ArenaMut};

    /// `bufs[1][i] += bufs[0][i] * scalars[0]`, như một hàm đã sinh.
    /// # Safety
    /// Hai buffer dài `n`, `bufs[1]` ghi được; `scalars` có một phần tử.
    unsafe extern "C" fn scaled_add(bufs: *const *mut f32, scalars: *const f32, n: usize) {
        for i in 0..n {
            // SAFETY: test gọi qua `run_kernel` với đúng hai buffer và một scalar.
            unsafe { *(*bufs.add(1)).add(i) += *(*bufs).add(i) * *scalars };
        }
    }

    const KERNEL: Kernel = Kernel {
        run: scaled_add,
        buffers: 2,
        scalars: 1,
    };

    fn floats(bytes: &[u8]) -> Vec<f32> {
        let (chunks, _) = bytes.as_chunks();
        chunks.iter().map(|&b| f32::from_ne_bytes(b)).collect()
    }

    #[test]
    fn buffers_must_be_equal_dense_f32_and_disjoint_or_identical() {
        let mut memory = AlignedArena::zeroed(256, 64).expect("cấp được");
        let arena = ArenaMut::new(&mut memory);
        let view = |offset: u64, dtype: DType, shape: &[i64], stride: &[i64]| {
            arena
                .view("t", offset, 256 - offset, dtype.code(), shape, stride)
                .expect("view hợp lệ")
        };
        let f32 = DType::F32;
        let a = view(0, f32, &[2, 4], &[4, 1]);
        let same = view(0, f32, &[8], &[1]);
        let next = view(32, f32, &[8], &[1]);
        let ok = CheckedBuffers::new(&[a, next, same]).expect("rời nhau hoặc trùng đúng");
        assert_eq!(ok.numel, 8);
        assert!(ok.overlap(0, 2) && !ok.overlap(0, 1));
        for (what, views) in [
            ("danh sách rỗng", vec![]),
            ("chồng một phần", vec![a, view(16, f32, &[8], &[1])]),
            ("khác số phần tử", vec![a, view(32, f32, &[4], &[1])]),
            ("khác dtype", vec![view(0, DType::I32, &[8], &[1])]),
            ("stride hở", vec![view(0, f32, &[2, 4], &[8, 1])]),
            ("stride 0", vec![view(0, f32, &[2, 4], &[0, 1])]),
            ("rỗng", vec![view(0, f32, &[0], &[1])]),
        ] {
            assert!(CheckedBuffers::new(&views).is_none(), "{what}");
        }
    }

    #[test]
    fn mismatched_counts_are_refused_before_writing() {
        let mut memory = AlignedArena::zeroed(64, 64).expect("cấp được");
        memory.fill(0x3f);
        {
            let arena = ArenaMut::new(&mut memory);
            let view = |offset| {
                arena
                    .view("t", offset, 16, DType::F32.code(), &[4], &[1])
                    .expect("view hợp lệ")
            };
            let (one, two) = ([view(0)], [view(0), view(16)]);
            let one = CheckedBuffers::new(&one).expect("hợp lệ");
            let two = CheckedBuffers::new(&two).expect("hợp lệ");
            assert!(!run_kernel(&KERNEL, &one, &[1.0], None));
            assert!(!run_kernel(&KERNEL, &two, &[], None));
            assert!(!run_kernel(&KERNEL, &two, &[1.0, 2.0], None));
        }
        assert!(memory.iter().all(|&b| b == 0x3f));
    }

    /// Chia luồng chạm mỗi phần tử đúng một lần, không chạm phần tử ngoài buffer.
    #[test]
    fn chunked_run_matches_sequential_run() {
        let n = BINARY_PARALLEL_MIN_NUMEL + 13;
        let bytes = n * 4;
        let pool = ThreadPool::new(3);
        let run = |pool: Option<&ThreadPool>| {
            let mut memory = AlignedArena::zeroed(2 * bytes + 64, 64).expect("cấp được");
            for (i, b) in memory.as_chunks_mut().0.iter_mut().enumerate() {
                *b = ((i % 1021) as f32).to_ne_bytes();
            }
            {
                let arena = ArenaMut::new(&mut memory);
                let view = |offset: usize| {
                    let (offset, size) = (offset as u64, bytes as u64);
                    arena
                        .view("t", offset, size, DType::F32.code(), &[n as i64], &[1])
                        .expect("view hợp lệ")
                };
                let bufs = CheckedBuffers::new(&[view(0), view(bytes)]).expect("rời nhau");
                assert!(run_kernel(&KERNEL, &bufs, &[0.5], pool));
            }
            floats(&memory)
        };
        let got = run(Some(&pool));
        assert_eq!(got, run(None));
        for (i, &x) in got.iter().enumerate() {
            let start = (i % 1021) as f32;
            let want = if (n..2 * n).contains(&i) {
                start + ((i - n) % 1021) as f32 * 0.5
            } else {
                start
            };
            assert_eq!(x, want, "phần tử {i}");
        }
    }
}

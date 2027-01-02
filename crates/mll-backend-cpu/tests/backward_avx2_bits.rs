//! Backward của relu, add, sub, mul, cross-entropy và layernorm trên làn fast
//! (`mll_*_backward_avx2`, fast/relu_bwd.c, fast/binary_bwd.c, fast/cross_entropy_bwd.c,
//! fast/layernorm_bwd.c) phải trùng từng byte và cùng mã lỗi với làn ref. Phủ mọi cỡ hàng
//! 1..=40 với 1..=9 hàng, dữ liệu lệch 32 byte, ±0, số dưới chuẩn, số lớn, vô cùng và NaN
//! nhiều payload; FTZ/DAZ tắt, bật, và chỉ FTZ; broadcast, layout và dtype mà làn fast giao
//! cho ref; workspace sai. Không có AVX2/FMA/F16C thì test bỏ qua, như gelu_bwd_avx2_bits.rs.

use mll_backend_cpu::cpu_features::{check_fast_cpu, set_ftz_daz};
use mll_backend_cpu::dispatch::{
    dispatch_add_backward_lane_checked, dispatch_cross_entropy_backward_lane_checked,
    dispatch_layernorm_backward_lane_checked, dispatch_mul_backward_lane_checked,
    dispatch_relu_backward_lane_checked, dispatch_sub_backward_lane_checked,
};
use mll_backend_cpu::ffi::{MLL_E_ARG, MLL_MAX_DIMS, MLL_OK, MllStatus, MllTensor};
use mll_backend_cpu::kernels as k;
use mll_core::dtype::DType;
use mll_core::plan::KernelPath;
use std::ffi::c_void;
use std::ptr::null_mut;

/// Bộ sinh số LCG cố định: mọi lần chạy cùng dữ liệu.
struct Lcg(u32);

impl Lcg {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        self.0 ^ (self.0 >> 15)
    }
}

/// Giá trị đặc biệt hữu hạn (mẫu bit): ±0, dưới chuẩn, biên số chuẩn, lớn nhất.
const FINITE: [u32; 10] = [
    0,
    0x8000_0000,
    1,
    0x8000_0001,
    0x007f_ffff,
    0x807f_ffff,
    0x0080_0000,
    0x8080_0000,
    0x7f7f_ffff,
    0xff7f_ffff,
];

/// Vô cùng và NaN (yên lặng, báo hiệu, hai dấu, nhiều payload).
const NON_FINITE: [u32; 9] = [
    0x7f80_0000,
    0xff80_0000,
    0x7fc0_0000,
    0xffc0_0000,
    0x7f80_0001,
    0xff80_0001,
    0x7fc1_2345,
    0xffd5_4321,
    0x7fff_ffff,
];

/// Cách sinh dữ liệu f32.
#[derive(Clone, Copy, Debug)]
enum Data {
    /// |v| trong [2^-4, 2^4), đôi khi ±0: đầu ra hữu hạn, thân vector quyết định mọi bit.
    Plain,
    /// Như `Plain`, thêm số dưới chuẩn, số sát 0 và số lớn.
    Edges,
    /// Như `Edges`, trung bình mỗi 16 ô một vô cùng hay NaN.
    NonFinite,
}

fn values(n: usize, seed: u32, data: Data) -> Vec<u32> {
    let mut rng = Lcg(seed);
    (0..n)
        .map(|_| {
            let (kind, pick, r) = (rng.next_u32() % 16, rng.next_u32(), rng.next_u32());
            let exp = |low: u32, span: u32| (r & 0x807f_ffff) | ((low + pick % span) << 23);
            match (data, kind) {
                (Data::NonFinite, 0) => NON_FINITE[pick as usize % NON_FINITE.len()],
                (Data::Plain, 1) => r & 0x8000_0000,
                (Data::Edges | Data::NonFinite, 1 | 2) => FINITE[pick as usize % FINITE.len()],
                (Data::Edges | Data::NonFinite, 3) => r & 0x807f_ffff,
                (Data::Edges | Data::NonFinite, 4) => exp(1, 30),
                (Data::Edges | Data::NonFinite, 5) => exp(180, 70),
                _ => exp(123, 8),
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Op {
    Relu,
    Add,
    Sub,
    Mul,
    CrossEntropy,
    LayerNorm,
}

/// Mỗi kernel với mỗi dạng shape. Số đi kèm chỉ phân biệt phép hai ngôi: 0 là a, b cùng
/// shape; 1 là a = [cols]; 2 là b = [1, cols].
const SHAPES: [(Op, usize); 12] = [
    (Op::Relu, 0),
    (Op::Add, 0),
    (Op::Add, 1),
    (Op::Add, 2),
    (Op::Sub, 0),
    (Op::Sub, 1),
    (Op::Sub, 2),
    (Op::Mul, 0),
    (Op::Mul, 1),
    (Op::Mul, 2),
    (Op::CrossEntropy, 0),
    (Op::LayerNorm, 0),
];

impl Op {
    /// Số tensor đầu ra; chúng đứng đầu danh sách đối số.
    fn outputs(self) -> usize {
        match self {
            Op::Relu | Op::CrossEntropy => 1,
            Op::Add | Op::Sub | Op::Mul => 2,
            Op::LayerNorm => 3,
        }
    }
}

/// Một tensor cùng buffer riêng của nó; dữ liệu bắt đầu ở phần tử `skip`.
#[derive(Clone)]
struct Arg {
    dtype: DType,
    shape: Vec<usize>,
    stride: Vec<usize>,
    words: Vec<u64>,
    skip: usize,
}

fn row_major(shape: &[usize]) -> Vec<usize> {
    let mut stride = vec![1; shape.len()];
    for d in (1..shape.len()).rev() {
        stride[d - 1] = stride[d] * shape[d];
    }
    stride
}

/// Ô lấp chỗ của buffer đích: lộ ra ô không được ghi và ô bị ghi ngoài tensor.
const FILL: u32 = 0x449a_5000;

fn pack(cells: &[u32]) -> Vec<u64> {
    let high = |p: &[u32]| p.get(1).copied().unwrap_or(FILL);
    cells
        .chunks(2)
        .map(|p| u64::from(p[0]) | u64::from(high(p)) << 32)
        .collect()
}

impl Arg {
    fn f32(shape: &[usize], skip: usize, cells: &[u32]) -> Arg {
        Arg {
            dtype: DType::F32,
            shape: shape.to_vec(),
            stride: row_major(shape),
            words: pack(&[vec![FILL; skip], cells.to_vec(), vec![FILL; 9]].concat()),
            skip,
        }
    }

    fn descriptor(&mut self) -> MllTensor {
        let size = match self.dtype {
            DType::F64 | DType::I64 => 8,
            DType::F32 => 4,
            _ => 2,
        };
        let data = self.words.as_mut_ptr().cast::<u8>();
        let mut t = MllTensor {
            data: data.wrapping_add(self.skip * size).cast(),
            dtype: self.dtype.code(),
            ndim: self.shape.len() as i32,
            shape: [0; MLL_MAX_DIMS],
            stride: [0; MLL_MAX_DIMS],
        };
        for (d, (len, step)) in self.shape.iter().zip(&self.stride).enumerate() {
            t.shape[d] = *len as i64;
            t.stride[d] = *step as i64;
        }
        t
    }
}

/// Đối số của `op`, theo thứ tự của kernel, cho `rows` hàng `cols` cột.
fn args(op: Op, form: usize, rows: usize, cols: usize, seed: u32, data: Data) -> Vec<Arg> {
    let full: &[usize] = &[rows, cols];
    let (row, one_row): (&[usize], &[usize]) = (&[cols], &[1, cols]);
    let out = |shape: &[usize], at: usize| {
        Arg::f32(shape, at, &vec![FILL; shape.iter().product::<usize>()])
    };
    let input = |shape: &[usize], at: u32| {
        let cells = values(shape.iter().product(), seed.wrapping_add(at * 7919), data);
        Arg::f32(shape, (seed.wrapping_add(at) % 9) as usize, &cells)
    };
    match op {
        Op::Relu => vec![out(full, 3), input(full, 1), input(full, 2)],
        Op::Add | Op::Sub | Op::Mul => {
            let a = if form == 1 { row } else { full };
            let b = if form == 2 { one_row } else { full };
            vec![
                out(a, 1),
                out(b, 2),
                input(full, 1),
                input(a, 2),
                input(b, 3),
            ]
        }
        Op::CrossEntropy => {
            let mut rng = Lcg(seed ^ 0xc1a5);
            let labels = (0..rows).map(|_| u64::from(rng.next_u32()) % cols as u64);
            let target = Arg {
                dtype: DType::I64,
                shape: vec![rows],
                stride: vec![1],
                words: labels.collect(),
                skip: 0,
            };
            vec![out(full, 1), input(&[], 1), input(full, 2), target]
        }
        Op::LayerNorm => vec![
            out(full, 1),
            out(row, 2),
            out(row, 3),
            input(full, 1),
            input(full, 2),
            input(row, 3),
            input(row, 4),
        ],
    }
}

/// Workspace đưa cho kernel.
#[derive(Clone, Copy, Debug)]
enum Ws {
    Good,
    Null,
    OneByteShort,
    Misaligned,
    OnFirstOutput,
}

/// Một cách làm sai lời gọi; mặc định là lời gọi đúng.
struct Call<'a> {
    eps: f64,
    ws: Ws,
    null: Option<usize>,
    edit: &'a dyn Fn(&mut [MllTensor]),
}

const GOOD: Call<'static> = Call {
    eps: 1e-5,
    ws: Ws::Good,
    null: None,
    edit: &|_| {},
};

macro_rules! lane {
    ($path:expr, $reference:path, $fast:path) => {
        match $path {
            KernelPath::Ref => $reference,
            KernelPath::Fast => $fast,
        }
    };
}

/// Số byte workspace mà làn `path` đòi cho các descriptor đúng `t`.
fn needed(op: Op, path: KernelPath, t: &[MllTensor], eps: f64) -> usize {
    use k::*;
    let p: Vec<*const MllTensor> = t.iter().map(std::ptr::from_ref).collect();
    // SAFETY: hàm chỉ đọc descriptor, và mọi descriptor sống qua lời gọi.
    unsafe {
        match op {
            Op::Relu => lane!(
                path,
                mll_relu_backward_workspace,
                mll_relu_backward_avx2_workspace
            )(p[0], p[1], p[2]),
            Op::Add => lane!(
                path,
                mll_add_backward_workspace,
                mll_add_backward_avx2_workspace
            )(p[0], p[1], p[2], p[3], p[4]),
            Op::Sub => lane!(
                path,
                mll_sub_backward_workspace,
                mll_sub_backward_avx2_workspace
            )(p[0], p[1], p[2], p[3], p[4]),
            Op::Mul => lane!(
                path,
                mll_mul_backward_workspace,
                mll_mul_backward_avx2_workspace
            )(p[0], p[1], p[2], p[3], p[4]),
            Op::CrossEntropy => lane!(
                path,
                mll_cross_entropy_backward_workspace,
                mll_cross_entropy_backward_avx2_workspace
            )(p[0], p[1], p[2], p[3]),
            Op::LayerNorm => lane!(
                path,
                mll_layernorm_backward_workspace,
                mll_layernorm_backward_avx2_workspace
            )(p[0], p[1], p[2], p[3], p[4], p[5], p[6], eps),
        }
    }
}

/// Chạy `op` trên bản sao của `args`; trả mã trạng thái và mọi buffer sau lời gọi.
fn run(op: Op, path: KernelPath, args: &[Arg], call: &Call<'_>) -> (MllStatus, Vec<Vec<u64>>) {
    use k::*;
    let mut args = args.to_vec();
    let mut t: Vec<MllTensor> = args.iter_mut().map(Arg::descriptor).collect();
    let need = needed(op, path, &t, 1e-5);
    (call.edit)(&mut t);
    let mut p: Vec<*const MllTensor> = t.iter().map(std::ptr::from_ref).collect();
    if let Some(i) = call.null {
        p[i] = std::ptr::null();
    }
    // Workspace căn 64 byte, đúng `need` byte, kẹp giữa hai vùng canh.
    let guard = 0xa5u8;
    let mut pool = vec![guard; need + 256];
    let start = 64 + pool.as_ptr().align_offset(64);
    let base = pool.as_mut_ptr().wrapping_add(start);
    let first = t[0].data.cast::<u8>();
    let (ws, n): (*mut u8, usize) = match call.ws {
        Ws::Good => (base, need),
        Ws::Null => (null_mut(), need),
        Ws::OneByteShort => (base, need.saturating_sub(1)),
        Ws::Misaligned => (base.wrapping_add(4), need),
        Ws::OnFirstOutput => (first.wrapping_add((64 - first as usize % 64) % 64), need),
    };
    let ws = ws.cast::<c_void>();
    let eps = call.eps;
    // SAFETY: mỗi con trỏ là NULL hoặc trỏ descriptor sống qua lời gọi; descriptor trỏ
    // buffer đủ dài, hoặc sai theo cách mà kernel phải chối trước khi đọc dữ liệu; `ws` có
    // `n` byte, hoặc cũng phải bị chối. Test đã hỏi `check_fast_cpu` trước khi vào đây.
    let status = unsafe {
        match op {
            Op::Relu => {
                lane!(path, mll_relu_backward, mll_relu_backward_avx2)(p[0], p[1], p[2], ws, n)
            }
            Op::Add => lane!(path, mll_add_backward, mll_add_backward_avx2)(
                p[0], p[1], p[2], p[3], p[4], ws, n,
            ),
            Op::Sub => lane!(path, mll_sub_backward, mll_sub_backward_avx2)(
                p[0], p[1], p[2], p[3], p[4], ws, n,
            ),
            Op::Mul => lane!(path, mll_mul_backward, mll_mul_backward_avx2)(
                p[0], p[1], p[2], p[3], p[4], ws, n,
            ),
            Op::CrossEntropy => lane!(
                path,
                mll_cross_entropy_backward,
                mll_cross_entropy_backward_avx2
            )(p[0], p[1], p[2], p[3], ws, n),
            Op::LayerNorm => lane!(path, mll_layernorm_backward, mll_layernorm_backward_avx2)(
                p[0], p[1], p[2], p[3], p[4], p[5], p[6], eps, ws, n,
            ),
        }
    };
    let outside = pool[..start].iter().chain(&pool[start + need..]);
    assert!(
        outside.into_iter().all(|b| *b == guard),
        "{op:?} {path:?} ghi ngoài workspace"
    );
    (status, args.into_iter().map(|a| a.words).collect())
}

/// Hai làn cho cùng mã trạng thái và cùng mọi byte; đầu vào và ô ngoài tensor không đổi.
fn check(what: &str, op: Op, args: &[Arg], call: &Call<'_>) -> MllStatus {
    let (want, want_bufs) = run(op, KernelPath::Ref, args, call);
    let (got, got_bufs) = run(op, KernelPath::Fast, args, call);
    assert_eq!(want, got, "{what}, {op:?}: mã trạng thái");
    for (i, (w, g)) in want_bufs.iter().zip(&got_bufs).enumerate() {
        if let Some(at) = (0..w.len()).find(|at| w[*at] != g[*at]) {
            panic!(
                "{what}, {op:?}: tensor {i}, từ 8 byte {at}: ref {:016x} fast {:016x}",
                w[at], g[at]
            );
        }
        let kept = i >= op.outputs() || want != MLL_OK;
        assert!(
            !kept || *g == args[i].words,
            "{what}, {op:?}: tensor {i} bị ghi"
        );
    }
    want
}

/// Chỉ FTZ (bit 15 của MXCSR), không DAZ: khi đó phép cộng tự ra được -0.
fn set_ftz_only() {
    let mut csr = 0u32;
    // SAFETY: SSE luôn có trên x86-64; chỉ đổi bit FTZ của luồng này, luồng kết thúc ngay
    // sau khi test chạy xong.
    unsafe {
        std::arch::asm!("stmxcsr [{}]", in(reg) &mut csr, options(nostack));
        csr |= 1 << 15;
        std::arch::asm!("ldmxcsr [{}]", in(reg) &csr, options(nostack));
    }
}

/// Chạy `body` với FTZ/DAZ tắt, bật, rồi chỉ FTZ. Luồng riêng vì MXCSR thuộc từng luồng.
fn every_fp_mode(body: fn(&str)) {
    if check_fast_cpu().is_err() {
        return;
    }
    let modes: [(&str, fn()); 3] = [
        ("FTZ/DAZ tắt", || {}),
        ("FTZ/DAZ bật", set_ftz_daz),
        ("chỉ FTZ", set_ftz_only),
    ];
    for (name, set) in modes {
        std::thread::spawn(move || {
            set();
            body(name);
        })
        .join()
        .unwrap_or_else(|e| std::panic::resume_unwind(e));
    }
}

#[test]
fn every_small_shape_matches_ref_bits() {
    every_fp_mode(|mode| {
        for (op, form) in SHAPES {
            for rows in 1..=9usize {
                for cols in 1..=40usize {
                    for data in [Data::Plain, Data::Edges, Data::NonFinite] {
                        let seed = (rows * 1000 + cols) as u32;
                        let args = args(op, form, rows, cols, seed, data);
                        let what = format!("{mode}, {data:?}, dạng {form}, {rows}x{cols}");
                        assert_eq!(check(&what, op, &args, &GOOD), MLL_OK, "{what}");
                    }
                }
            }
        }
    });
}

#[test]
fn large_shapes_match_ref_bits() {
    every_fp_mode(|mode| {
        for (op, form) in SHAPES {
            for (rows, cols) in [(3, 1031), (130, 259), (1030, 17), (2, 4099)] {
                for data in [Data::Plain, Data::Edges] {
                    let args = args(op, form, rows, cols, 0x5eed + cols as u32, data);
                    let what = format!("{mode}, {data:?}, dạng {form}, {rows}x{cols}");
                    assert_eq!(check(&what, op, &args, &GOOD), MLL_OK, "{what}");
                }
            }
        }
    });
}

/// Một NaN hay vô cùng ở từng vị trí của từng đầu vào, rồi thêm một NaN payload khác ở cùng
/// cột của đầu vào kế tiếp: cả lời gọi trùng bit với ref.
#[test]
fn one_non_finite_value_at_each_position_matches_ref_bits() {
    every_fp_mode(|mode| {
        for (op, form) in SHAPES {
            let base = args(op, form, 5, 11, 77, Data::Plain);
            let inputs: Vec<usize> = (op.outputs()..base.len())
                .filter(|i| base[*i].dtype == DType::F32)
                .collect();
            let put = |a: &mut Arg, at: usize, v: u32| {
                let n: usize = a.shape.iter().product();
                let cell = a.skip + at % n;
                let shift = 32 * (cell % 2);
                let word = &mut a.words[cell / 2];
                *word = *word & !(0xffff_ffff << shift) | u64::from(v) << shift;
            };
            for (slot, i) in inputs.iter().enumerate() {
                let next = inputs[(slot + 1) % inputs.len()];
                for at in 0..base[*i].shape.iter().product() {
                    for special in NON_FINITE {
                        let mut args = base.clone();
                        put(&mut args[*i], at, special);
                        let what = format!("{mode}, dạng {form}, [{i}][{at}] = {special:08x}");
                        assert_eq!(check(&what, op, &args, &GOOD), MLL_OK);
                        put(&mut args[next], at, 0xffc5_5aa5);
                        assert_eq!(check(&format!("{what} + NaN"), op, &args, &GOOD), MLL_OK);
                    }
                }
            }
        }
    });
}

/// Tổng mu và tổng grad_out * weight của layernorm triệt tiêu gần hết: thứ tự cộng double hiện
/// ra ở float, nên lộ mọi cách gộp làn khác ref.
#[test]
fn layernorm_cancelling_sums_match_ref_bits() {
    every_fp_mode(|mode| {
        for cols in (16..=80).step_by(2) {
            let rows = 7;
            let seed = cols as u32;
            let mut args = args(Op::LayerNorm, 0, rows, cols, seed, Data::Plain);
            for (i, a) in args.iter_mut().enumerate().skip(3).take(2) {
                // Nửa sau mỗi hàng là số đối của nửa đầu; số mũ trải 2^±30.
                let mut cells = values(rows * cols, seed + i as u32, Data::Plain);
                let mut rng = Lcg(seed ^ i as u32);
                for row in cells.chunks_mut(cols) {
                    for j in 0..cols / 2 {
                        row[j] = (row[j] & 0x807f_ffff) | ((97 + rng.next_u32() % 60) << 23);
                        row[cols / 2 + j] = row[j] ^ 0x8000_0000;
                    }
                }
                *a = Arg::f32(&[rows, cols], i, &cells);
            }
            args[5] = Arg::f32(&[cols], 1, &vec![1f32.to_bits(); cols]);
            let what = format!("{mode}, {rows}x{cols}");
            assert_eq!(check(&what, Op::LayerNorm, &args, &GOOD), MLL_OK);
        }
    });
}

/// Layout không liền khối và kiểu khác f32: làn fast cho đúng byte của ref, không ghi ô
/// ngoài tensor.
#[test]
fn other_layouts_and_dtypes_match_ref_bytes() {
    every_fp_mode(|mode| {
        for (op, form) in SHAPES {
            for dtype in [DType::F32, DType::F64, DType::BF16, DType::F16] {
                let mut base = args(op, form, 6, 16, 5, Data::Edges);
                for (i, a) in base.iter_mut().enumerate() {
                    if a.dtype == DType::F32 {
                        a.words = pack(&if i < op.outputs() {
                            vec![FILL; 600]
                        } else {
                            values(600, 50 + i as u32, Data::Edges)
                        });
                        a.dtype = dtype;
                    }
                }
                let what = format!("{mode}, dạng {form}, {dtype:?}");
                assert_eq!(check(&what, op, &base, &GOOD), MLL_OK, "{what}");
                for i in 0..base.len() {
                    let (shape, stride) = (base[i].shape.clone(), base[i].stride.clone());
                    if base[i].dtype == DType::I64 || shape.len() < 2 {
                        continue;
                    }
                    let mut layouts = vec![
                        vec![stride[0] * 2, stride[1] * 2],
                        vec![1, shape[0]],
                        vec![stride[0] + 3, 1],
                    ];
                    if i >= op.outputs() {
                        layouts.push(vec![0, 1]);
                        layouts.push(vec![0, 0]);
                    }
                    for layout in layouts {
                        let mut args = base.clone();
                        let what = format!("{what}, tensor {i} stride {layout:?}");
                        args[i].stride = layout;
                        assert_eq!(check(&what, op, &args, &GOOD), MLL_OK, "{what}");
                    }
                }
            }
        }
    });
}

/// Mọi lời gọi sai cho cùng mã lỗi trên hai làn và không đổi byte nào.
#[test]
fn rejected_calls_return_the_ref_status_and_write_nothing() {
    if check_fast_cpu().is_err() {
        return;
    }
    for (op, form) in SHAPES {
        let args = args(op, form, 4, 16, 9, Data::Plain);
        let refuse = |what: &str, call: Call<'_>| {
            let what = format!("dạng {form}, {what}");
            assert_ne!(check(&what, op, &args, &call), MLL_OK, "{what}, {op:?}");
        };
        let edited = |what: &str, edit: &dyn Fn(&mut [MllTensor])| {
            refuse(what, Call { edit, ..GOOD });
        };
        for i in 0..args.len() {
            let null = Call {
                null: Some(i),
                ..GOOD
            };
            assert_eq!(check("descriptor NULL", op, &args, &null), MLL_E_ARG);
            edited(&format!("data {i} NULL"), &|t| t[i].data = null_mut());
            edited(&format!("data {i} lệch byte"), &|t| {
                t[i].data = t[i].data.cast::<u8>().wrapping_add(1).cast();
            });
            edited(&format!("dtype {i} là i32"), &|t| {
                t[i].dtype = DType::I32.code();
            });
            edited(&format!("dtype {i} là f64"), &|t| {
                t[i].dtype = DType::F64.code();
            });
            edited(&format!("ndim {i} sai"), &|t| {
                t[i].ndim = MLL_MAX_DIMS as i32 + 1;
            });
            if args[i].shape.len() == 2 {
                edited(&format!("tensor {i} đổi chỗ hai chiều"), &|t| {
                    t[i].shape.swap(0, 1);
                    t[i].stride[0] = t[i].shape[1];
                });
            }
            for d in 0..args[i].shape.len() {
                edited(
                    &format!("chiều {d} của tensor {i} ngắn đi 2"),
                    &|t| {
                        t[i].shape[d] = (t[i].shape[d] - 2).max(2);
                    },
                );
            }
        }
        for i in 0..op.outputs() {
            for j in (0..args.len()).filter(|j| *j != i) {
                // Dịch 0 và 8 byte: trùng hẳn và chồng một phần (8 giữ đúng căn lề của i64).
                for shift in [0, 8] {
                    if args[j].shape.is_empty() && shift != 0 {
                        continue;
                    }
                    edited(
                        &format!("đích {i} chồng tensor {j}, lệch {shift}"),
                        &|t| {
                            t[i].data = t[j].data.cast::<u8>().wrapping_add(shift).cast();
                        },
                    );
                }
            }
        }
        let mut t = args.clone();
        let t: Vec<MllTensor> = t.iter_mut().map(Arg::descriptor).collect();
        let need = needed(op, KernelPath::Ref, &t, 1e-5);
        assert_eq!(need, needed(op, KernelPath::Fast, &t, 1e-5), "{op:?}");
        if need > 0 {
            for ws in [
                Ws::Null,
                Ws::OneByteShort,
                Ws::Misaligned,
                Ws::OnFirstOutput,
            ] {
                refuse(&format!("workspace {ws:?}"), Call { ws, ..GOOD });
            }
        }
        if op == Op::LayerNorm {
            for eps in [-1.0, f64::NAN, f64::INFINITY, 1e300] {
                refuse(&format!("eps {eps}"), Call { eps, ..GOOD });
            }
        }
        if op == Op::CrossEntropy {
            for (row, label) in [(0, 16u64), (3, 16), (3, u64::MAX), (1, 1 << 40)] {
                let mut args = args.clone();
                args[3].words[row] = label;
                let status = check("nhãn ngoài khoảng", op, &args, &GOOD);
                assert_ne!(status, MLL_OK, "nhãn {label} ở hàng {row}");
            }
        }
    }
}

#[test]
fn both_dispatch_lanes_agree_and_honour_forbidden_ranges() {
    if check_fast_cpu().is_err() {
        return;
    }
    for (op, form) in SHAPES {
        let base = args(op, form, 6, 21, 3, Data::Plain);
        let outs = [KernelPath::Ref, KernelPath::Fast].map(|path| {
            let mut args = base.clone();
            let t: Vec<MllTensor> = args.iter_mut().map(Arg::descriptor).collect();
            let need = needed(op, path, &t, 1e-5);
            let mut pool = vec![0u8; need + 64];
            let ws = pool.as_mut_ptr();
            let ws = ws.wrapping_add(ws.align_offset(64)).cast::<c_void>();
            let call = |forbidden: &[(usize, usize)]| {
                let t = |i: usize| &t[i];
                // SAFETY: các buffer rời nhau và sống qua lời gọi; `ws` căn 64 byte, đủ
                // `need` byte; CPU có lệnh của làn fast (đã hỏi ở trên).
                unsafe {
                    match op {
                        Op::Relu => dispatch_relu_backward_lane_checked(
                            t(0),
                            t(1),
                            t(2),
                            path,
                            forbidden,
                            ws,
                            need,
                        ),
                        Op::Add => dispatch_add_backward_lane_checked(
                            t(0),
                            t(1),
                            t(2),
                            t(3),
                            t(4),
                            path,
                            forbidden,
                            ws,
                            need,
                        ),
                        Op::Sub => dispatch_sub_backward_lane_checked(
                            t(0),
                            t(1),
                            t(2),
                            t(3),
                            t(4),
                            path,
                            forbidden,
                            ws,
                            need,
                        ),
                        Op::Mul => dispatch_mul_backward_lane_checked(
                            t(0),
                            t(1),
                            t(2),
                            t(3),
                            t(4),
                            path,
                            forbidden,
                            ws,
                            need,
                        ),
                        Op::CrossEntropy => dispatch_cross_entropy_backward_lane_checked(
                            t(0),
                            t(1),
                            t(2),
                            t(3),
                            path,
                            forbidden,
                            ws,
                            need,
                        ),
                        Op::LayerNorm => dispatch_layernorm_backward_lane_checked(
                            t(0),
                            t(1),
                            t(2),
                            t(3),
                            t(4),
                            t(5),
                            t(6),
                            1e-5,
                            path,
                            forbidden,
                            ws,
                            need,
                        ),
                    }
                }
            };
            call(&[]).expect("backward");
            // Descriptor nằm trong khoảng cấm bị từ chối trước kernel.
            let desc = std::ptr::from_ref(&t[0]) as usize;
            assert!(call(&[(desc, desc + std::mem::size_of::<MllTensor>())]).is_err());
            args.into_iter().map(|a| a.words).collect::<Vec<_>>()
        });
        assert_eq!(outs[0], outs[1], "{op:?}, dạng {form}");
        assert_ne!(outs[0][0], base[0].words, "{op:?} không ghi đầu ra");
    }
}

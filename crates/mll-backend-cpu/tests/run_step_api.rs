//! Kiểm thử API `run_step`.
//!
//! Mọi ca kiểm bằng kỳ vọng tường minh: giá trị tính tay với dung sai, dãy callback
//! theo op_index, byte pool ở vị trí đã biết, và lỗi typed.
//!
//! `harness = false` (Cargo.toml): libtest chạy ca trên nhiều luồng, mà
//! `blas_init::init` chỉ nhận tiến trình đúng 1 luồng. File này dùng `main`
//! riêng (mẫu tests/matmul_runtime_shapes.rs): init BLAS trên luồng chính
//! trước mọi việc khác, rồi chạy tuần tự các ca qua `catch_unwind`. Init hỏng
//! thì in FAIL và thoát mã 2; ca hỏng thì in `FAIL tên: lý do`, thoát mã 1 cuối
//! lượt. Chỉ `main` gọi `blas_init::init`.

use mll_backend_cpu::blas_init::{WarmupBuffer, init as blas_init};
use mll_backend_cpu::dispatch::{
    BINARY_PARALLEL_MIN_NUMEL, DispatchError, PreparedStep, StepRunOptions, TensorBinding,
    require_blas_ready, run_step, safe,
};
use mll_backend_cpu::paged_pool::PoolMemory;
use mll_backend_cpu::region::{AlignedArena, ProbeRegion};
use mll_backend_cpu::thread_pool::ThreadPool;
use mll_core::dtype::DType;
use mll_core::plan::planner::{
    EmbeddingCallSpec, EmbeddingOperandSpec, MaskedFillCallSpec, MaskedFillOperandSpec,
    RopeCallSpec, RopeOperandSpec, UnaryCallSpec, UnaryOpKind, UnaryOperandSpec,
};
use mll_core::plan::{
    ArgmaxCallSpec, ArgmaxOperandSpec, BinaryCallSpec, BinaryOpKind, BinaryOperandSpec,
    CastCallSpec, CastOperandSpec, CompareCallSpec, CompareOpKind, CompareOperandSpec,
    CopyCallSpec, CopyOperandSpec, CopyTiming, DenseAttnCallSpec, DenseAttnOperandSpec, KernelPath,
    MatmulCallSpec, MatmulOperandSpec, NormCallSpec, NormKind, NormOperandSpec, PagedAttnCallSpec,
    PagedKvWriteCallSpec, PagedOperandSpec, PlanCalls, PlanConfig, ReduceCallSpec, ReduceKind,
    ReduceOperandSpec, SampleCallSpec, SampleOperandSpec, ScalarOperandSpec, ScaleAxpyCallSpec,
    ScaleAxpyKind, SessionPlanInput, SoftmaxCallSpec, SoftmaxOperandSpec, StepPlan, TensorSpec,
    TopkCallSpec, TopkOperandSpec, plan_step, plan_step_calls,
};
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};

/// Mã dtype theo mll_common.h: f32 = 2, i64 = 5, i32 = 6, bool = 8.
const DT_F32: i32 = 2;
const DT_I32: i32 = 6;
const DT_I64: i32 = 5;
const DT_BOOL: i32 = 8;

/// Dữ liệu vào của một tensor, ghi thẳng vào arena theo offset planner.
enum Data {
    Float(Vec<f32>),
    Int32(Vec<i32>),
    Byte(Vec<u8>),
}

#[derive(Clone, Copy)]
enum Elem {
    Float,
    Int32,
    Int64,
    Byte,
}

/// Kỳ vọng của một tensor đầu ra: giá trị tính tay từng phần tử với dung sai tuyệt đối.
struct Want {
    name: &'static str,
    elem: Elem,
    bytes: usize,
    vals: Vec<f64>,
    tol: f64,
}

struct Row {
    name: &'static str,
    plan: StepPlan,
    bindings: Vec<TensorBinding>,
    arena: Vec<u8>,
    wants: Vec<Want>,
}

fn session(path: KernelPath, autocast: Option<DType>) -> SessionPlanInput {
    // Ngân sách 64 MiB: đủ cho plan 512x512 của ca thread pool.
    let mut config = PlanConfig::train(1 << 26);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    config.autocast = autocast;
    SessionPlanInput {
        config,
        kernel_path: path,
        thread_count: 1,
    }
}

fn tensor_off(plan: &StepPlan, name: &str) -> usize {
    plan.tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name}"))
        .offset_bytes as usize
}

fn bind(name: &str, dtype_code: i32, shape: &[i64], stride: &[i64]) -> TensorBinding {
    TensorBinding {
        name: name.into(),
        dtype_code,
        shape: shape.to_vec(),
        stride: stride.to_vec(),
    }
}

/// Arena đầy sentinel 0xFF rồi ghi dữ liệu vào từng tensor theo offset planner.
fn build_arena(plan: &StepPlan, fills: &[(&str, Data)]) -> Vec<u8> {
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    for (name, data) in fills {
        let off = tensor_off(plan, name);
        let bytes: Vec<u8> = match data {
            Data::Float(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
            Data::Int32(v) => v.iter().flat_map(|x| x.to_ne_bytes()).collect(),
            Data::Byte(v) => v.clone(),
        };
        arena[off..off + bytes.len()].copy_from_slice(&bytes);
    }
    arena
}

fn decode(elem: Elem, region: &[u8]) -> Vec<f64> {
    match elem {
        Elem::Float => region
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f64::from(f32::from_ne_bytes(c)))
            .collect(),
        Elem::Int32 => region
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f64::from(i32::from_ne_bytes(c)))
            .collect(),
        Elem::Int64 => region
            .as_chunks::<8>()
            .0
            .iter()
            .map(|&c| i64::from_ne_bytes(c) as f64)
            .collect(),
        Elem::Byte => region.iter().map(|&b| f64::from(b)).collect(),
    }
}

fn check_wants(plan: &StepPlan, arena: &[u8], wants: &[Want], who: &str) {
    for w in wants {
        let name = w.name;
        let off = tensor_off(plan, name);
        let region = &arena[off..off + w.bytes];
        let got = decode(w.elem, region);
        assert_eq!(got.len(), w.vals.len(), "[{who}] {name} sai số phần tử");
        for (i, (g, e)) in got.iter().zip(&w.vals).enumerate() {
            assert!(
                (g - e).abs() <= w.tol,
                "[{who}] {name}[{i}] = {g}, kỳ vọng {e} (tol {})",
                w.tol
            );
        }
    }
}

fn want_f32(name: &'static str, vals: &[f64], tol: f64) -> Want {
    Want {
        name,
        elem: Elem::Float,
        bytes: 4 * vals.len(),
        vals: vals.to_vec(),
        tol,
    }
}

fn want_i32(name: &'static str, vals: &[f64], tol: f64) -> Want {
    Want {
        name,
        elem: Elem::Int32,
        bytes: 4 * vals.len(),
        vals: vals.to_vec(),
        tol,
    }
}

fn want_i64(name: &'static str, vals: &[f64], tol: f64) -> Want {
    Want {
        name,
        elem: Elem::Int64,
        bytes: 8 * vals.len(),
        vals: vals.to_vec(),
        tol,
    }
}

fn want_u8(name: &'static str, vals: &[f64], tol: f64) -> Want {
    Want {
        name,
        elem: Elem::Byte,
        bytes: vals.len(),
        vals: vals.to_vec(),
        tol,
    }
}

/// (địa chỉ, độ dài) của view 0 của pool.
fn pool_view(pool: &PoolMemory) -> (usize, usize) {
    let view0 = &pool.views()[0];
    (view0.vaddr, view0.len)
}

fn pool_bytes(pool: &PoolMemory) -> Vec<u8> {
    let (base, len) = pool_view(pool);
    // SAFETY: view 0 của pool sống suốt lời gọi; chỉ đọc, không ghi.
    let raw = unsafe { std::slice::from_raw_parts(base as *const u8, len) };
    raw.to_vec()
}

/// Đọc pool thành các số f32 theo thứ tự byte của máy.
fn pool_words(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_ne_bytes(c))
        .collect()
}

/// Khoảng cấm gồm arena và view 0 của pool.
fn forbidden_for(arena: &[u8], pool: &PoolMemory) -> Vec<(usize, usize)> {
    let (base, len) = pool_view(pool);
    vec![(arena.as_ptr() as usize, arena.len()), (base, len)]
}

/// Runner với tùy chọn tường minh; callback ghi vào `seen`.
fn run_new(
    plan: &StepPlan,
    bindings: &[TensorBinding],
    arena: &mut [u8],
    pool: Option<&PoolMemory>,
    thread_pool: Option<&ThreadPool>,
    forbidden: &[(usize, usize)],
    seen: &mut Vec<(u32, String)>,
) -> Result<(), DispatchError> {
    let mut record = |op: u32, name: &str| seen.push((op, name.to_string()));
    let on_op_done = Some(&mut record as &mut dyn FnMut(u32, &str));
    let opts = StepRunOptions {
        pool,
        thread_pool,
        on_op_done,
    };
    // SAFETY: plan, bindings, arena, pool, thread pool và forbidden sống suốt
    // lời gọi; ws null với 0 byte để runner tự cấp scratch.
    unsafe {
        run_step(
            plan,
            bindings,
            arena.as_mut_ptr() as *mut c_void,
            forbidden,
            std::ptr::null_mut(),
            0,
            opts,
        )
    }
}

/// Runner với `StepRunOptions::default()`: tuần tự, không pool, không callback.
fn run_default(
    plan: &StepPlan,
    bindings: &[TensorBinding],
    arena: &mut [u8],
) -> Result<(), DispatchError> {
    // SAFETY: như run_new; không pool, không thread pool, không callback.
    unsafe {
        run_step(
            plan,
            bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    }
}

/// Chạy plan paged trên arena và pool mới.
/// Trả về arena sau chạy, byte pool sau chạy, và dãy callback.
fn run_paged(
    pool: &PoolMemory,
    plan: &StepPlan,
    bindings: &[TensorBinding],
    template: &[u8],
) -> (Vec<u8>, Vec<u8>, Vec<(u32, String)>) {
    let mut arena = template.to_vec();
    let forbidden = forbidden_for(&arena, pool);
    let mut seen = Vec::new();
    let result = run_new(
        plan,
        bindings,
        &mut arena,
        Some(pool),
        None,
        &forbidden,
        &mut seen,
    );
    result.expect("runner paged phải Ok");
    let bytes = pool_bytes(pool);
    (arena, bytes, seen)
}

// ---------------------------------------------------------------------------
// Bảng plan cho ca 1: mọi loại op không paged, cộng matmul có copy và autocast.

fn row_binary(op: BinaryOpKind, name: &'static str, want: &[f64]) -> Row {
    let opnd = |t: &str| BinaryOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = BinaryCallSpec {
        id: "bin0".to_string(),
        op_index: 1,
        op,
        a: opnd("a"),
        b: opnd("b"),
        out: opnd("out"),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            binaries: &[call],
            ..Default::default()
        },
    )
    .expect("plan binary phải Ok");
    assert_eq!(plan.binary_ops.len(), 1);
    let arena = build_arena(
        &plan,
        &[
            ("a", Data::Float(vec![1.0, 2.0, 3.0, 4.0])),
            ("b", Data::Float(vec![2.0, 4.0, 8.0, 4.0])),
        ],
    );
    Row {
        name,
        bindings: vec![
            bind("a", DT_F32, &[2, 2], &[2, 1]),
            bind("b", DT_F32, &[2, 2], &[2, 1]),
            bind("out", DT_F32, &[2, 2], &[2, 1]),
        ],
        wants: vec![want_f32("out", want, 0.0)],
        plan,
        arena,
    }
}

fn row_unary_silu() -> Row {
    let opnd = |t: &str| UnaryOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = UnaryCallSpec {
        id: "silu0".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: opnd("x"),
        out: opnd("out"),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            unaries: &[call],
            ..Default::default()
        },
    )
    .expect("plan unary phải Ok");
    assert_eq!(plan.unary_ops.len(), 1);
    let arena = build_arena(&plan, &[("x", Data::Float(vec![0.0, 1.0, -1.0, 2.0]))]);
    Row {
        name: "unary silu",
        bindings: vec![
            bind("x", DT_F32, &[2, 2], &[2, 1]),
            bind("out", DT_F32, &[2, 2], &[2, 1]),
        ],
        // silu(x) = x / (1 + e^-x); tol 1e-5 cho hàm siêu việt ở f32.
        wants: vec![want_f32(
            "out",
            &[0.0, 0.731058579, -0.268941421, 1.761594156],
            1e-5,
        )],
        plan,
        arena,
    }
}

fn row_compare(op: CompareOpKind, name: &'static str, want: &[f64]) -> Row {
    let opnd_in = |t: &str| CompareOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let opnd_out = |t: &str| CompareOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 1,
    };
    let tensors = [
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let call = CompareCallSpec {
        id: "cmp0".to_string(),
        op_index: 1,
        op,
        a: opnd_in("a"),
        b: opnd_in("b"),
        out: opnd_out("out"),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            compares: &[call],
            ..Default::default()
        },
    )
    .expect("plan compare phải Ok");
    assert_eq!(plan.compare_ops.len(), 1);
    let arena = build_arena(
        &plan,
        &[
            ("a", Data::Float(vec![1.0, 2.0, 3.0, 4.0])),
            ("b", Data::Float(vec![1.0, 0.0, 3.0, 9.0])),
        ],
    );
    Row {
        name,
        bindings: vec![
            bind("a", DT_F32, &[2, 2], &[2, 1]),
            bind("b", DT_F32, &[2, 2], &[2, 1]),
            bind("out", DT_BOOL, &[2, 2], &[2, 1]),
        ],
        wants: vec![want_u8("out", want, 0.0)],
        plan,
        arena,
    }
}

fn row_cast() -> Row {
    let opnd = |t: &str| CastOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("src", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = CastCallSpec {
        id: "cast0".to_string(),
        op_index: 1,
        x: opnd("src"),
        out: opnd("out"),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            casts: &[call],
            ..Default::default()
        },
    )
    .expect("plan cast phải Ok");
    assert_eq!(plan.cast_ops.len(), 1);
    let arena = build_arena(&plan, &[("src", Data::Float(vec![1.9, -2.7, 3.0, 0.5]))]);
    Row {
        name: "cast f32 -> i32",
        bindings: vec![
            bind("src", DT_F32, &[2, 2], &[2, 1]),
            bind("out", DT_I32, &[2, 2], &[2, 1]),
        ],
        // Cắt phần lẻ theo hướng 0: [1.9, -2.7, 3.0, 0.5] -> [1, -2, 3, 0].
        wants: vec![want_i32("out", &[1.0, -2.0, 3.0, 0.0], 0.0)],
        plan,
        arena,
    }
}

fn row_scale() -> Row {
    let opnd = |t: &str| ScalarOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = ScaleAxpyCallSpec {
        id: "sa0".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Scale,
        alpha: 2.5,
        x: opnd("x"),
        y_or_out: opnd("out"),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect("plan scale phải Ok");
    assert_eq!(plan.scale_ops.len(), 1);
    let arena = build_arena(&plan, &[("x", Data::Float(vec![1.0, 2.0, 3.0, 4.0]))]);
    Row {
        name: "scalar scale",
        bindings: vec![
            bind("x", DT_F32, &[2, 2], &[2, 1]),
            bind("out", DT_F32, &[2, 2], &[2, 1]),
        ],
        wants: vec![want_f32("out", &[2.5, 5.0, 7.5, 10.0], 0.0)],
        plan,
        arena,
    }
}

fn row_axpy() -> Row {
    let opnd = |t: &str| ScalarOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("y", 16, 0, 1),
    ];
    let call = ScaleAxpyCallSpec {
        id: "sa1".to_string(),
        op_index: 1,
        kind: ScaleAxpyKind::Axpy,
        alpha: 0.5,
        x: opnd("x"),
        y_or_out: opnd("y"),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            scalars: &[call],
            ..Default::default()
        },
    )
    .expect("plan axpy phải Ok");
    assert_eq!(plan.scale_ops.len(), 1);
    let arena = build_arena(
        &plan,
        &[
            ("x", Data::Float(vec![2.0, 4.0, -2.0, 1.0])),
            ("y", Data::Float(vec![1.0, 2.0, 3.0, 4.0])),
        ],
    );
    Row {
        name: "scalar axpy (y inout)",
        bindings: vec![
            bind("x", DT_F32, &[2, 2], &[2, 1]),
            bind("y", DT_F32, &[2, 2], &[2, 1]),
        ],
        // y += 0.5 * x: [1+1, 2+2, 3-1, 4+0.5].
        wants: vec![want_f32("y", &[2.0, 4.0, 2.0, 4.5], 0.0)],
        plan,
        arena,
    }
}

fn row_softmax() -> Row {
    let opnd = |t: &str| SoftmaxOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 3,
        stride0: 3,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("out", 24, 1, 1),
    ];
    let call = SoftmaxCallSpec {
        id: "sm0".to_string(),
        op_index: 1,
        x: opnd("x"),
        out: opnd("out"),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            softmaxes: &[call],
            ..Default::default()
        },
    )
    .expect("plan softmax phải Ok");
    assert_eq!(plan.softmax_ops.len(), 1);
    let arena = build_arena(
        &plan,
        &[("x", Data::Float(vec![1.0, 2.0, 3.0, 1.0, 1.0, 1.0]))],
    );
    Row {
        name: "softmax",
        bindings: vec![
            bind("x", DT_F32, &[2, 3], &[3, 1]),
            bind("out", DT_F32, &[2, 3], &[3, 1]),
        ],
        // Hàng 1: e^k / tổng với k = 1,2,3; hàng 2: đều 1/3. Tol 1e-5 (f32).
        wants: vec![want_f32(
            "out",
            &[
                0.090030573,
                0.244728475,
                0.665240955,
                0.333333333,
                0.333333333,
                0.333333333,
            ],
            1e-5,
        )],
        plan,
        arena,
    }
}

fn row_rmsnorm() -> Row {
    let opnd = |t: &str, rows: u64, cols: u64, stride0: i64| NormOperandSpec {
        tensor: t.to_string(),
        rows,
        cols,
        stride0,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("w", 8, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = NormCallSpec {
        id: "rn0".to_string(),
        op_index: 1,
        kind: NormKind::RmsNorm,
        eps: 0.001,
        x: opnd("x", 2, 2, 2),
        weight: opnd("w", 1, 2, 2),
        out: opnd("out", 2, 2, 2),
        bias: None,
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            norms: &[call],
            ..Default::default()
        },
    )
    .expect("plan rmsnorm phải Ok");
    assert_eq!(plan.norm_ops.len(), 1);
    let arena = build_arena(
        &plan,
        &[
            ("x", Data::Float(vec![1.0, 2.0, 3.0, 4.0])),
            ("w", Data::Float(vec![1.0, 2.0])),
        ],
    );
    Row {
        name: "rmsnorm",
        bindings: vec![
            bind("x", DT_F32, &[2, 2], &[2, 1]),
            bind("w", DT_F32, &[1, 2], &[2, 1]),
            bind("out", DT_F32, &[2, 2], &[2, 1]),
        ],
        // RMSNorm eps=0.001, x=[[1,2],[3,4]], w=[1,2]: hàng 0 chia sqrt(2.501) = 1.5814550,
        // hàng 1 chia sqrt(12.501) = 3.5356753, rồi nhân w[c]; tol 1e-5 (f32).
        wants: vec![want_f32(
            "out",
            &[0.6323291, 2.529316, 0.8484942, 2.262651],
            1e-5,
        )],
        plan,
        arena,
    }
}

fn row_reduce(kind: ReduceKind, name: &'static str, want: f64) -> Row {
    let opnd = |t: &str, rows: u64, cols: u64, stride0: i64| ReduceOperandSpec {
        tensor: t.to_string(),
        rows,
        cols,
        stride0,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let call = ReduceCallSpec {
        id: "rd0".to_string(),
        op_index: 1,
        kind,
        x: opnd("x", 2, 2, 2),
        out: opnd("out", 1, 1, 1),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            reduces: &[call],
            ..Default::default()
        },
    )
    .expect("plan reduce phải Ok");
    assert_eq!(plan.reduce_ops.len(), 1);
    let arena = build_arena(&plan, &[("x", Data::Float(vec![1.0, 2.0, 3.0, 4.0]))]);
    Row {
        name,
        bindings: vec![
            bind("x", DT_F32, &[2, 2], &[2, 1]),
            // Đích 0-D ở binding, spec [1,1] ở planner.
            bind("out", DT_F32, &[], &[]),
        ],
        wants: vec![want_f32("out", &[want], 0.0)],
        plan,
        arena,
    }
}

fn row_embedding() -> Row {
    let opnd = |t: &str, rows: u64, cols: u64, stride0: i64| EmbeddingOperandSpec {
        tensor: t.to_string(),
        rows,
        cols,
        stride0,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("idx", 16, 0, 1),
        TensorSpec::new("weight", 24, 0, 1),
        TensorSpec::new("out", 32, 0, 1),
    ];
    let call = EmbeddingCallSpec {
        id: "emb0".to_string(),
        op_index: 1,
        idx: opnd("idx", 2, 2, 2),
        weight: opnd("weight", 3, 2, 2),
        out: opnd("out", 2, 4, 4),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            embeddings: &[call],
            ..Default::default()
        },
    )
    .expect("plan embedding phải Ok");
    assert_eq!(plan.embedding_ops.len(), 1);
    let arena = build_arena(
        &plan,
        &[
            ("idx", Data::Int32(vec![0, 1, 2, 0])),
            ("weight", Data::Float(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
        ],
    );
    Row {
        name: "embedding",
        bindings: vec![
            bind("idx", DT_I32, &[2, 2], &[2, 1]),
            bind("weight", DT_F32, &[3, 2], &[2, 1]),
            bind("out", DT_F32, &[2, 4], &[4, 1]),
        ],
        // out[i, j*D + d] = weight[idx[i,j], d]: [[1,2,3,4],[5,6,1,2]].
        wants: vec![want_f32(
            "out",
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0, 2.0],
            0.0,
        )],
        plan,
        arena,
    }
}

fn row_masked_fill() -> Row {
    let opnd = |t: &str, elem: u64| MaskedFillOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: elem,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("mask", 4, 0, 1),
        TensorSpec::new("out", 16, 0, 1),
    ];
    let call = MaskedFillCallSpec {
        id: "mf0".to_string(),
        op_index: 1,
        value: -1.5,
        x: opnd("x", 4),
        mask: opnd("mask", 1),
        out: opnd("out", 4),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            masked_fills: &[call],
            ..Default::default()
        },
    )
    .expect("plan masked_fill phải Ok");
    assert_eq!(plan.masked_fill_ops.len(), 1);
    let arena = build_arena(
        &plan,
        &[
            ("x", Data::Float(vec![1.0, 2.0, 3.0, 4.0])),
            ("mask", Data::Byte(vec![1, 0, 0, 1])),
        ],
    );
    Row {
        name: "masked_fill",
        bindings: vec![
            bind("x", DT_F32, &[2, 2], &[2, 1]),
            bind("mask", DT_BOOL, &[2, 2], &[2, 1]),
            bind("out", DT_F32, &[2, 2], &[2, 1]),
        ],
        // Mask khác 0 được thay bằng -1.5: [[-1.5, 2], [3, -1.5]].
        wants: vec![want_f32("out", &[-1.5, 2.0, 3.0, -1.5], 0.0)],
        plan,
        arena,
    }
}

fn row_rope() -> Row {
    let opnd = |t: &str, rows: u64, cols: u64| RopeOperandSpec {
        tensor: t.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("cos", 4, 0, 1),
        TensorSpec::new("sin", 4, 0, 1),
        TensorSpec::new("out", 16, 0, 1),
    ];
    let call = RopeCallSpec {
        id: "rp0".to_string(),
        op_index: 1,
        x: opnd("x", 2, 2),
        cos: opnd("cos", 1, 1),
        sin: opnd("sin", 1, 1),
        out: opnd("out", 2, 2),
        heads: 1,
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            ropes: &[call],
            ..Default::default()
        },
    )
    .expect("plan rope phải Ok");
    assert_eq!(plan.rope_ops.len(), 1);
    // cos = 1, sin = 0 cho phép đồng nhất: out = x.
    let arena = build_arena(
        &plan,
        &[
            ("x", Data::Float(vec![1.0, 2.0, 3.0, 4.0])),
            ("cos", Data::Float(vec![1.0])),
            ("sin", Data::Float(vec![0.0])),
        ],
    );
    Row {
        name: "rope",
        bindings: vec![
            bind("x", DT_F32, &[2, 2], &[2, 1]),
            bind("cos", DT_F32, &[1, 1], &[1, 1]),
            bind("sin", DT_F32, &[1, 1], &[1, 1]),
            bind("out", DT_F32, &[2, 2], &[2, 1]),
        ],
        wants: vec![want_f32("out", &[1.0, 2.0, 3.0, 4.0], 0.0)],
        plan,
        arena,
    }
}

fn row_argmax() -> Row {
    let x_opnd = |t: &str| ArgmaxOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let out_opnd = |t: &str| ArgmaxOperandSpec {
        tensor: t.to_string(),
        rows: 1,
        cols: 1,
        stride0: 1,
        stride1: 1,
        element_size_bytes: 8,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("out", 8, 0, 1),
    ];
    let call = ArgmaxCallSpec {
        id: "am0".to_string(),
        op_index: 1,
        x: x_opnd("x"),
        out: out_opnd("out"),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            argmaxes: &[call],
            ..Default::default()
        },
    )
    .expect("plan argmax phải Ok");
    assert_eq!(plan.argmax_ops.len(), 1);
    let arena = build_arena(&plan, &[("x", Data::Float(vec![1.0, 2.0, 3.0, 4.0]))]);
    Row {
        name: "argmax",
        bindings: vec![
            bind("x", DT_F32, &[2, 2], &[2, 1]),
            bind("out", DT_I64, &[], &[]),
        ],
        // Chỉ số phẳng của phần tử lớn nhất 4.0 là 3.
        wants: vec![want_i64("out", &[3.0], 0.0)],
        plan,
        arena,
    }
}

fn row_dense_attn() -> Row {
    let opnd = |t: &str| DenseAttnOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("q", 16, 0, 1),
        TensorSpec::new("k", 16, 0, 1),
        TensorSpec::new("v", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = DenseAttnCallSpec {
        id: "da0".to_string(),
        op_index: 1,
        q: opnd("q"),
        k: opnd("k"),
        v: opnd("v"),
        out: opnd("out"),
        scale: 1.0,
        is_causal: true,
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            dense_attns: &[call],
            ..Default::default()
        },
    )
    .expect("plan dense_attn phải Ok");
    assert_eq!(plan.dense_attn_ops.len(), 1);
    // Hàng 0 chỉ thấy khóa 0 (causal) nên out = v[0]; hàng 1 có q = 0, nên
    // trọng số đều: out = (v[0] + v[1]) / 2.
    let arena = build_arena(
        &plan,
        &[
            ("q", Data::Float(vec![1.0, 0.0, 0.0, 0.0])),
            ("k", Data::Float(vec![1.0, 1.0, 1.0, 1.0])),
            ("v", Data::Float(vec![1.0, 2.0, 3.0, 4.0])),
        ],
    );
    Row {
        name: "dense attention causal",
        bindings: vec![
            bind("q", DT_F32, &[2, 2], &[2, 1]),
            bind("k", DT_F32, &[2, 2], &[2, 1]),
            bind("v", DT_F32, &[2, 2], &[2, 1]),
            bind("out", DT_F32, &[2, 2], &[2, 1]),
        ],
        // Có exp trong softmax nên tol 1e-5 (f32).
        wants: vec![want_f32("out", &[1.0, 2.0, 2.0, 3.0], 1e-5)],
        plan,
        arena,
    }
}

fn row_sample() -> Row {
    let tensors = [
        TensorSpec::new("logits", 32, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = SampleCallSpec {
        id: "s0".to_string(),
        op_index: 1,
        logits: SampleOperandSpec {
            tensor: "logits".to_string(),
            rows: 2,
            cols: 4,
            stride0: 4,
            stride1: 1,
            element_size_bytes: 4,
        },
        out: SampleOperandSpec {
            tensor: "out".to_string(),
            rows: 2,
            cols: 1,
            stride0: 1,
            stride1: 1,
            element_size_bytes: 8,
        },
        temperature: 1.0,
        top_k: 0,
        seed: 42,
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            samples: &[call],
            ..Default::default()
        },
    )
    .expect("plan sample phải Ok");
    assert_eq!(plan.sample_ops.len(), 1);
    let arena = build_arena(
        &plan,
        &[(
            "logits",
            Data::Float(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        )],
    );
    Row {
        name: "sample",
        bindings: vec![
            bind("logits", DT_F32, &[2, 4], &[4, 1]),
            bind("out", DT_I64, &[2, 1], &[1, 1]),
        ],
        // Kỳ vọng độc lập đã ghi ở test sample sẵn có: seed 42, temperature 1, top_k 0.
        wants: vec![want_i64("out", &[3.0, 2.0], 0.0)],
        plan,
        arena,
    }
}

fn row_copy() -> Row {
    let opnd = |t: &str| CopyOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("src", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = CopyCallSpec {
        id: "c0".to_string(),
        op_index: 1,
        src: opnd("src"),
        out: opnd("out"),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            copies: &[call],
            ..Default::default()
        },
    )
    .expect("plan copy phải Ok");
    assert_eq!(plan.copy_ops.len(), 1);
    let arena = build_arena(&plan, &[("src", Data::Float(vec![1.0, 2.0, 3.0, 4.0]))]);
    Row {
        name: "copy",
        bindings: vec![
            bind("src", DT_F32, &[2, 2], &[2, 1]),
            bind("out", DT_F32, &[2, 2], &[2, 1]),
        ],
        wants: vec![want_f32("out", &[1.0, 2.0, 3.0, 4.0], 0.0)],
        plan,
        arena,
    }
}

fn row_topk() -> Row {
    let opnd = |t: &str, rows: u64, cols: u64, elem: u64| TopkOperandSpec {
        tensor: t.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    };
    let tensors = [
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 16, 1, 1),
        TensorSpec::new("indices", 32, 1, 1),
    ];
    let call = TopkCallSpec {
        id: "tk0".to_string(),
        op_index: 1,
        x: opnd("x", 2, 4, 4),
        values: opnd("values", 2, 2, 4),
        indices: opnd("indices", 2, 2, 8),
        k: 2,
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            topks: &[call],
            ..Default::default()
        },
    )
    .expect("plan topk phải Ok");
    assert_eq!(plan.topk_ops.len(), 1);
    let arena = build_arena(
        &plan,
        &[(
            "x",
            Data::Float(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        )],
    );
    Row {
        name: "topk k=2",
        bindings: vec![
            bind("x", DT_F32, &[2, 4], &[4, 1]),
            bind("values", DT_F32, &[2, 2], &[2, 1]),
            bind("indices", DT_I64, &[2, 2], &[2, 1]),
        ],
        // Hàng [1,2,3,4] -> [4,3] (chỉ số 3,2); hàng [5,6,7,8] -> [8,7] (3,2).
        wants: vec![
            want_f32("values", &[4.0, 3.0, 8.0, 7.0], 0.0),
            want_i64("indices", &[3.0, 2.0, 3.0, 2.0], 0.0),
        ],
        plan,
        arena,
    }
}

fn row_matmul_copy() -> Row {
    let tensors = [
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        // a quảng bá (stride (0, 1)) buộc planner chèn copy trước matmul.
        a: MatmulOperandSpec {
            tensor: "a".to_string(),
            rows: 2,
            cols: 3,
            stride0: 0,
            stride1: 1,
            element_size_bytes: 4,
        },
        b: MatmulOperandSpec {
            tensor: "b".to_string(),
            rows: 3,
            cols: 4,
            stride0: 4,
            stride1: 1,
            element_size_bytes: 4,
        },
        out: MatmulOperandSpec {
            tensor: "out".to_string(),
            rows: 2,
            cols: 4,
            stride0: 4,
            stride1: 1,
            element_size_bytes: 4,
        },
    };
    let plan = plan_step(&session(KernelPath::Ref, None), &tensors, &[call])
        .expect("plan matmul có copy phải Ok");
    // Toán hạng a hiệu dụng là đích của copy trước matmul; binding theo tên đó.
    let eff_a = plan.matmuls[0].a.clone();
    assert!(
        plan.copies.iter().any(|c| {
            c.timing == CopyTiming::BeforeMatmul && c.source == "a" && c.dest == eff_a
        }),
        "{:?}",
        plan.copies
    );
    // a quảng bá: stride0 = 0 nên cả hai hàng logic đọc [1,2,3]; [4,5,6] không được đọc.
    // b hàng-chính 3x4 = [[1,0,0,1],[0,1,0,1],[0,0,1,1]].
    let arena = build_arena(
        &plan,
        &[
            ("a", Data::Float(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0])),
            (
                "b",
                Data::Float(vec![
                    1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0,
                ]),
            ),
        ],
    );
    Row {
        name: "matmul copy layout",
        bindings: vec![
            bind("a", DT_F32, &[2, 3], &[0, 1]),
            bind("b", DT_F32, &[3, 4], &[4, 1]),
            bind("out", DT_F32, &[2, 4], &[4, 1]),
            // Đích copy là a logic 2x3 ở dạng hàng-chính liền.
            bind(&eff_a, DT_F32, &[2, 3], &[3, 1]),
        ],
        wants: vec![want_f32(
            "out",
            &[1.0, 2.0, 3.0, 6.0, 1.0, 2.0, 3.0, 6.0],
            0.0,
        )],
        plan,
        arena,
    }
}

fn row_matmul_autocast() -> Row {
    let tensors = [
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: MatmulOperandSpec {
            tensor: "a".to_string(),
            rows: 2,
            cols: 3,
            stride0: 3,
            stride1: 1,
            element_size_bytes: 4,
        },
        b: MatmulOperandSpec {
            tensor: "b".to_string(),
            rows: 3,
            cols: 2,
            stride0: 2,
            stride1: 1,
            element_size_bytes: 4,
        },
        out: MatmulOperandSpec {
            tensor: "out".to_string(),
            rows: 2,
            cols: 2,
            stride0: 2,
            stride1: 1,
            element_size_bytes: 4,
        },
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, Some(DType::BF16)),
        &tensors,
        &PlanCalls {
            matmuls: &[call],
            ..Default::default()
        },
    )
    .expect("plan matmul autocast phải Ok");
    // Dtype đích thật xuống plan; a và b hiệu dụng là đích của copy trước matmul.
    assert_eq!(plan.autocast_dtype, Some(DType::BF16));
    let eff_a = plan.matmuls[0].a.clone();
    let eff_b = plan.matmuls[0].b.clone();
    for (src, dst) in [("a", &eff_a), ("b", &eff_b)] {
        assert!(
            plan.copies.iter().any(|c| {
                c.timing == CopyTiming::BeforeMatmul && c.source == src && c.dest == *dst
            }),
            "thiếu copy trước matmul cho {src}"
        );
    }
    let bf16 = DType::BF16.code();
    let arena = build_arena(
        &plan,
        &[
            ("a", Data::Float(vec![0.5, 1.25, -2.0, 3.0, 0.75, -1.0])),
            ("b", Data::Float(vec![1.0, -0.5, 2.0, 0.25, -1.5, 0.5])),
        ],
    );
    Row {
        name: "matmul copy + autocast bf16",
        bindings: vec![
            bind("a", DT_F32, &[2, 3], &[3, 1]),
            bind("b", DT_F32, &[3, 2], &[2, 1]),
            bind("out", DT_F32, &[2, 2], &[2, 1]),
            bind(&eff_a, bf16, &[2, 3], &[3, 1]),
            bind(&eff_b, bf16, &[3, 2], &[2, 1]),
        ],
        // Mọi đầu vào và đầu ra biểu diễn đúng trong bf16 (a @ b = [[6, -0.9375],
        // [6, -1.8125]]), nên kỳ vọng tính tay là chính xác; tol 1e-6 chỉ là chốt an toàn.
        wants: vec![want_f32("out", &[6.0, -0.9375, 6.0, -1.8125], 1e-6)],
        plan,
        arena,
    }
}

fn all_rows() -> Vec<Row> {
    vec![
        row_binary(BinaryOpKind::Add, "binary add", &[3.0, 6.0, 11.0, 8.0]),
        row_binary(BinaryOpKind::Sub, "binary sub", &[-1.0, -2.0, -5.0, 0.0]),
        row_binary(BinaryOpKind::Mul, "binary mul", &[2.0, 8.0, 24.0, 16.0]),
        row_binary(BinaryOpKind::Div, "binary div", &[0.5, 0.5, 0.375, 1.0]),
        row_unary_silu(),
        row_compare(CompareOpKind::Eq, "compare eq", &[1.0, 0.0, 1.0, 0.0]),
        row_compare(CompareOpKind::Lt, "compare lt", &[0.0, 0.0, 0.0, 1.0]),
        row_cast(),
        row_scale(),
        row_axpy(),
        row_softmax(),
        row_rmsnorm(),
        row_reduce(ReduceKind::Sum, "reduce sum", 10.0),
        row_reduce(ReduceKind::Mean, "reduce mean", 2.5),
        row_reduce(ReduceKind::Max, "reduce max", 4.0),
        row_embedding(),
        row_masked_fill(),
        row_rope(),
        row_argmax(),
        row_dense_attn(),
        row_sample(),
        row_copy(),
        row_topk(),
        row_matmul_copy(),
        row_matmul_autocast(),
    ]
}

// ---------------------------------------------------------------------------
// Plan paged và plan binary + topk dùng cho ca 2 đến ca 4.

fn pop(name: &str, rows: u64, cols: u64) -> PagedOperandSpec {
    PagedOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    }
}

fn kv_write_call() -> PagedKvWriteCallSpec {
    PagedKvWriteCallSpec {
        id: "pkw0".to_string(),
        op_index: 1,
        k_new: pop("k_new", 1, 2),
        v_new: pop("v_new", 1, 2),
        block_table: pop("block_table", 1, 2),
        tok_seq: pop("tok_seq", 1, 1),
        tok_pos: pop("tok_pos", 1, 1),
        h_kv: 1,
        page_tokens: 2,
    }
}

fn attn_call() -> PagedAttnCallSpec {
    PagedAttnCallSpec {
        id: "pa0".to_string(),
        op_index: 2,
        q: pop("q", 1, 2),
        out: pop("out", 1, 2),
        block_table: pop("block_table", 1, 2),
        tok_seq: pop("tok_seq", 1, 1),
        ctx_len: pop("ctx_len", 1, 1),
        scale: 1.0,
        h_q: 1,
        h_kv: 1,
        page_tokens: 2,
    }
}

/// Plan paged: kv_write ở op 1 rồi attn ở op 2 (tùy chọn có mặt của từng loại).
fn paged_plan(with_kv: bool, with_attn: bool) -> StepPlan {
    let shared_last = if with_attn { 2 } else { 1 };
    let mut tensors = Vec::new();
    if with_kv {
        tensors.push(TensorSpec::new("k_new", 8, 0, 1));
        tensors.push(TensorSpec::new("v_new", 8, 0, 1));
        tensors.push(TensorSpec::new("tok_pos", 4, 0, 1));
    }
    tensors.push(TensorSpec::new("block_table", 8, 0, shared_last));
    tensors.push(TensorSpec::new("tok_seq", 4, 0, shared_last));
    if with_attn {
        tensors.push(TensorSpec::new("q", 8, 0, 2));
        tensors.push(TensorSpec::new("out", 8, 2, 2));
        tensors.push(TensorSpec::new("ctx_len", 4, 0, 2));
    }
    let kv = if with_kv {
        vec![kv_write_call()]
    } else {
        Vec::new()
    };
    let attns = if with_attn {
        vec![attn_call()]
    } else {
        Vec::new()
    };
    plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            attns: &attns,
            kv_writes: &kv,
            ..Default::default()
        },
    )
    .expect("plan paged phải Ok")
}

/// Binding cho đúng các tensor paged có trong plan.
fn paged_bindings(plan: &StepPlan) -> Vec<TensorBinding> {
    let specs: [(&str, i32, [i64; 2]); 8] = [
        ("k_new", DT_F32, [1, 2]),
        ("v_new", DT_F32, [1, 2]),
        ("block_table", DT_I32, [1, 2]),
        ("tok_seq", DT_I32, [1, 1]),
        ("tok_pos", DT_I32, [1, 1]),
        ("q", DT_F32, [1, 2]),
        ("out", DT_F32, [1, 2]),
        ("ctx_len", DT_I32, [1, 1]),
    ];
    specs
        .into_iter()
        .filter(|(name, _, _)| plan.tensors.iter().any(|t| t.name == *name))
        .map(|(name, code, shape)| bind(name, code, &shape, &[shape[1], 1]))
        .collect()
}

/// Arena paged: điền đầu vào, còn `out` giữ sentinel 0xFF.
fn paged_arena(plan: &StepPlan) -> Vec<u8> {
    let mut fills: Vec<(&str, Data)> = vec![
        ("k_new", Data::Float(vec![1.0, 2.0])),
        ("v_new", Data::Float(vec![3.0, 4.0])),
        ("block_table", Data::Int32(vec![0, -1])),
        ("tok_seq", Data::Int32(vec![0])),
        ("tok_pos", Data::Int32(vec![0])),
        ("q", Data::Float(vec![1.0, 0.0])),
        ("ctx_len", Data::Int32(vec![1])),
    ];
    fills.retain(|(name, _)| plan.tensors.iter().any(|t| t.name == *name));
    build_arena(plan, &fills)
}

/// Plan binary (op 2) và topk (op 1): callback phải đi theo op_index,
/// không theo thứ tự danh sách theo loại.
fn order_plan() -> StepPlan {
    let bopnd = |t: &str| BinaryOperandSpec {
        tensor: t.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let bin = BinaryCallSpec {
        id: "bin0".to_string(),
        op_index: 2,
        op: BinaryOpKind::Add,
        a: bopnd("a"),
        b: bopnd("b"),
        out: bopnd("out"),
    };
    let topd = |t: &str, rows: u64, cols: u64, elem: u64| TopkOperandSpec {
        tensor: t.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: elem,
    };
    let tk = TopkCallSpec {
        id: "tk0".to_string(),
        op_index: 1,
        x: topd("x", 2, 4, 4),
        values: topd("values", 2, 2, 4),
        indices: topd("indices", 2, 2, 8),
        k: 2,
    };
    let tensors = [
        TensorSpec::new("a", 16, 0, 2),
        TensorSpec::new("b", 16, 0, 2),
        TensorSpec::new("out", 16, 2, 2),
        TensorSpec::new("x", 32, 0, 1),
        TensorSpec::new("values", 16, 1, 1),
        TensorSpec::new("indices", 32, 1, 1),
    ];
    plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            binaries: &[bin],
            topks: &[tk],
            ..Default::default()
        },
    )
    .expect("plan binary + topk phải Ok")
}

fn order_bindings() -> Vec<TensorBinding> {
    vec![
        bind("a", DT_F32, &[2, 2], &[2, 1]),
        bind("b", DT_F32, &[2, 2], &[2, 1]),
        bind("out", DT_F32, &[2, 2], &[2, 1]),
        bind("x", DT_F32, &[2, 4], &[4, 1]),
        bind("values", DT_F32, &[2, 2], &[2, 1]),
        bind("indices", DT_I64, &[2, 2], &[2, 1]),
    ]
}

// ---------------------------------------------------------------------------
// Năm ca bổ sung.

/// Ca 1: mỗi loại op không paged có một plan, cộng matmul copy và autocast; mỗi tensor đầu ra
/// khớp giá trị tính tay trong dung sai.
fn run_step_all_op_kinds_match_hand_values() {
    let rows = all_rows();
    for row in &rows {
        let mut new_arena = row.arena.clone();
        let mut seen = Vec::new();
        run_new(
            &row.plan,
            &row.bindings,
            &mut new_arena,
            None,
            None,
            &[],
            &mut seen,
        )
        .unwrap_or_else(|e| panic!("[{}] run_step lỗi: {e:?}", row.name));
        check_wants(&row.plan, &new_arena, &row.wants, row.name);
    }
}

/// Ca 2: dãy (op_index, tên) của callback theo op_index. Topk báo hai lần cùng op_index;
/// tên kv_cache của paged_kv_write đứng trước out.
fn run_step_snapshot_order_follows_op_index() {
    let plan = order_plan();
    assert_eq!(plan.topk_ops.len(), 1);
    assert_eq!(plan.binary_ops.len(), 1);
    assert_eq!(plan.topk_ops[0].op_index, 1);
    assert_eq!(plan.binary_ops[0].op_index, 2);
    let bindings = order_bindings();
    let template = build_arena(
        &plan,
        &[
            ("a", Data::Float(vec![1.0, 2.0, 3.0, 4.0])),
            ("b", Data::Float(vec![2.0, 4.0, 8.0, 4.0])),
            ("x", Data::Float((1..=8).map(|v| v as f32).collect())),
        ],
    );
    let mut arena_new = template.clone();
    let mut seen_new = Vec::new();
    run_new(
        &plan,
        &bindings,
        &mut arena_new,
        None,
        None,
        &[],
        &mut seen_new,
    )
    .expect("run_step binary + topk phải Ok");
    assert_eq!(
        seen_new,
        vec![
            (1u32, "values".to_string()),
            (1u32, "indices".to_string()),
            (2u32, "out".to_string()),
        ],
        "callback phải theo op_index, topk báo hai lần"
    );
    check_wants(
        &plan,
        &arena_new,
        &[
            want_f32("out", &[3.0, 6.0, 11.0, 8.0], 0.0),
            want_f32("values", &[4.0, 3.0, 8.0, 7.0], 0.0),
            want_i64("indices", &[3.0, 2.0, 3.0, 2.0], 0.0),
        ],
        "order",
    );

    // Phần paged: kv_write báo tên tổng hợp kv_cache, attn báo out.
    let pplan = paged_plan(true, true);
    let pbind = paged_bindings(&pplan);
    let ptemplate = paged_arena(&pplan);
    let pool = PoolMemory::create(4096).expect("PoolMemory::create(4096) phải Ok");
    let (_, _, pseen) = run_paged(&pool, &pplan, &pbind, &ptemplate);
    assert_eq!(
        pseen,
        vec![(1u32, "kv_cache".to_string()), (2u32, "out".to_string())],
        "kv_write báo kv_cache rồi attn báo out"
    );
}

/// Ca 3: plan paged (kv_write rồi attn): kiểm dãy callback, out == V đã ghi và byte pool
/// của token 0 ở trang 0 slot 0.
fn run_step_paged_kv_write_then_attn() {
    let plan = paged_plan(true, true);
    assert_eq!(plan.paged_kv_write_ops.len(), 1);
    assert_eq!(plan.paged_attn_ops.len(), 1);
    assert_eq!(plan.paged_kv_write_ops[0].op_index, 1);
    assert_eq!(plan.paged_attn_ops[0].op_index, 2);
    let bindings = paged_bindings(&plan);
    let template = paged_arena(&plan);
    let pool = PoolMemory::create(4096).expect("PoolMemory::create(4096) phải Ok");
    let (arena, bytes, seen) = run_paged(&pool, &plan, &bindings, &template);
    assert_eq!(
        seen,
        vec![(1u32, "kv_cache".to_string()), (2u32, "out".to_string())],
        "callback: kv_cache rồi out"
    );
    // ctx_len = 1: softmax một phần tử nên out bằng V của token đã ghi (tol 1e-5 vì exp).
    check_wants(
        &plan,
        &arena,
        &[want_f32("out", &[3.0, 4.0], 1e-5)],
        "paged",
    );
    // K = [1,2] và V = [3,4] của token 0 nằm ở trang 0 slot 0 của view 0: K ở phần tử f32 0..2,
    // V ở phần tử 4..6 (offset V = T*D = 4 phần tử).
    let words = pool_words(&bytes);
    assert_eq!(
        &words[0..2],
        &[1.0, 2.0],
        "K đã ghi vào pool trang 0 slot 0"
    );
    assert_eq!(
        &words[4..6],
        &[3.0, 4.0],
        "V đã ghi vào pool trang 0 slot 0"
    );
}

/// Ca 4: plan có paged op mà không có pool trả PagedPoolMissing với đúng số đếm,
/// không chạy op nào, không gọi callback, arena không đổi byte nào.
/// Chạy khi BLAS đã sẵn sàng (init trong main), lỗi typed vẫn phải hiện đúng.
/// Số đếm cố ý lệch nhau (0/1 và 1/0) để đảo trường bị bắt.
fn run_step_paged_without_pool_typed_error() {
    // (có kv_write, có attn, số paged_attn kỳ vọng, số paged_kv_write kỳ vọng)
    let cases: [(bool, bool, usize, usize); 3] =
        [(true, false, 0, 1), (false, true, 1, 0), (true, true, 1, 1)];
    for (with_kv, with_attn, want_attn, want_kv) in cases {
        let plan = paged_plan(with_kv, with_attn);
        assert_eq!(plan.paged_attn_ops.len(), want_attn);
        assert_eq!(plan.paged_kv_write_ops.len(), want_kv);
        let bindings = paged_bindings(&plan);
        let mut arena = paged_arena(&plan);
        let before = arena.clone();
        let mut seen = Vec::new();
        let result = run_new(&plan, &bindings, &mut arena, None, None, &[], &mut seen);
        match result {
            Err(DispatchError::PagedPoolMissing {
                paged_attn,
                paged_kv_write,
            }) => {
                assert_eq!(
                    (paged_attn, paged_kv_write),
                    (want_attn, want_kv),
                    "số đếm PagedPoolMissing (attn, kv_write)"
                );
            }
            other => panic!("kỳ vọng PagedPoolMissing, được {other:?}"),
        }
        assert!(seen.is_empty(), "không được gọi callback nào");
        assert!(arena == before, "arena không được đổi byte nào");
    }
}

/// Ca 5: binary 512x512 (262144 phần tử, đủ ngưỡng song song), có thread pool,
/// không có pool. Kết quả trùng byte bản tuần tự và bằng a + b tính tay.
fn run_step_thread_pool_without_paged_pool() {
    const ROWS: i64 = 512;
    const COLS: i64 = 512;
    let n = (ROWS * COLS) as usize;
    assert!(
        n >= 65536 && n >= BINARY_PARALLEL_MIN_NUMEL,
        "binary phải đủ lớn cho đường song song"
    );
    let opnd = |t: &str| BinaryOperandSpec {
        tensor: t.to_string(),
        rows: ROWS as u64,
        cols: COLS as u64,
        stride0: COLS,
        stride1: 1,
        element_size_bytes: 4,
    };
    let size = (n * 4) as u64;
    let tensors = [
        TensorSpec::new("a", size, 0, 1),
        TensorSpec::new("b", size, 0, 1),
        TensorSpec::new("out", size, 1, 1),
    ];
    let call = BinaryCallSpec {
        id: "add0".to_string(),
        op_index: 1,
        op: BinaryOpKind::Add,
        a: opnd("a"),
        b: opnd("b"),
        out: opnd("out"),
    };
    let plan = plan_step_calls(
        &session(KernelPath::Ref, None),
        &tensors,
        &PlanCalls {
            binaries: &[call],
            ..Default::default()
        },
    )
    .expect("plan Add [512,512] phải Ok");
    assert_eq!(plan.binary_ops.len(), 1);
    let a: Vec<f32> = (0..n).map(|i| ((i % 1021) as f32) * 0.25 - 100.0).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i % 331) as f32) * 0.5 + 1.0).collect();
    let arena = build_arena(
        &plan,
        &[("a", Data::Float(a.clone())), ("b", Data::Float(b.clone()))],
    );
    let bindings = [
        bind("a", DT_F32, &[ROWS, COLS], &[COLS, 1]),
        bind("b", DT_F32, &[ROWS, COLS], &[COLS, 1]),
        bind("out", DT_F32, &[ROWS, COLS], &[COLS, 1]),
    ];
    // ThreadPool chỉ được tạo ở đây, sau init BLAS trong main.
    let tp = ThreadPool::new(4);
    assert_eq!(tp.thread_count(), 4, "thread pool phải có 4 luồng");
    let mut seq = arena.clone();
    run_default(&plan, &bindings, &mut seq).expect("runner tuần tự phải Ok");
    let mut par = arena.clone();
    run_new(
        &plan,
        &bindings,
        &mut par,
        None,
        Some(&tp),
        &[],
        &mut Vec::new(),
    )
    .expect("run_step với thread pool phải Ok");
    assert!(par == seq, "kết quả thread pool khác đường tuần tự");
    let out_off = tensor_off(&plan, "out");
    let out_bytes = &par[out_off..out_off + 4 * n];
    for (i, (&chunk, (x, y))) in out_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .zip(a.iter().zip(b.iter()))
        .enumerate()
    {
        let got = f32::from_ne_bytes(chunk);
        assert_eq!(
            got.to_bits(),
            (x + y).to_bits(),
            "out[{i}] không bằng a + b"
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Điểm vào (harness = false): init BLAS trước mọi ca, rồi chạy tuần tự sáu ca.
// ---------------------------------------------------------------------------------------------

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic không rõ thông điệp".to_string()
    }
}

/// Ca 6: chuẩn bị một lần rồi chạy hai lượt. Lượt hai đổi `a` trong arena:
/// out = a + b = [10,20,30,40] + [2,4,8,4] = [12,24,38,44]; topk đọc `x` giữ nguyên.
fn prepared_step_runs_again_on_new_data() {
    let plan = order_plan();
    let bindings = order_bindings();
    let mut arena = build_arena(
        &plan,
        &[
            ("a", Data::Float(vec![1.0, 2.0, 3.0, 4.0])),
            ("b", Data::Float(vec![2.0, 4.0, 8.0, 4.0])),
            ("x", Data::Float((1..=8).map(|v| v as f32).collect())),
        ],
    );
    let base = arena.as_mut_ptr();
    // SAFETY: plan, bindings và arena sống hết đời `step`; arena không đổi địa chỉ.
    let step = unsafe { PreparedStep::new(&plan, &bindings, base as *mut c_void) };
    let mut seen = Vec::new();
    for (round, out) in [[3.0, 6.0, 11.0, 8.0], [12.0, 24.0, 38.0, 44.0]]
        .iter()
        .enumerate()
    {
        if round == 1 {
            let off = tensor_off(&plan, "a");
            for (i, v) in [10.0f32, 20.0, 30.0, 40.0].iter().enumerate() {
                // SAFETY: lát của `a` nằm trọn trong arena; không kernel nào đang chạy.
                unsafe { (base.add(off + 4 * i) as *mut f32).write_unaligned(*v) };
            }
        }
        let mut record = |op: u32, name: &str| seen.push((op, name.to_string()));
        let opts = StepRunOptions {
            pool: None,
            thread_pool: None,
            on_op_done: Some(&mut record),
        };
        // SAFETY: như `run_new`; ws null với 0 byte để runner tự cấp scratch.
        unsafe { step.run(&[], std::ptr::null_mut(), 0, opts) }.expect("lượt chạy phải Ok");
        // SAFETY: lượt chạy đã trả về, không ai ghi arena trong lúc đọc.
        let view = unsafe { std::slice::from_raw_parts(base, plan.s_step_bytes as usize) };
        check_wants(&plan, view, &[want_f32("out", out, 0.0)], "prepared");
    }
    assert_eq!(seen.len(), 6, "mỗi lượt ba callback: {seen:?}");
    assert_eq!(seen[..3], seen[3..], "hai lượt cùng dãy callback");
}

/// Bản sao của `bytes` ở địa chỉ căn 64, lùi vào `shift` byte.
fn aligned_copy(bytes: &[u8], shift: usize) -> AlignedArena {
    let mut arena = AlignedArena::zeroed(bytes.len() + shift, 64).expect("cấp được");
    arena[shift..].copy_from_slice(bytes);
    arena
}

/// Ca 7: API an toàn cho cùng byte với bản con trỏ trên mọi loại op, với scratch tự cấp lẫn
/// scratch của bên gọi, trên hai arena khác địa chỉ, gọi từ luồng không phải luồng init BLAS.
fn safe_step_matches_raw_bits() {
    std::thread::spawn(|| {
        for row in all_rows() {
            let (plan, bindings, who) = (&row.plan, &row.bindings[..], row.name);
            let mut raw = aligned_copy(&row.arena, 0);
            run_default(plan, bindings, &mut raw).unwrap_or_else(|e| panic!("[{who}] thô: {e:?}"));

            let mut first = aligned_copy(&row.arena, 0);
            let mut second = aligned_copy(&row.arena, 0);
            let probe = ProbeRegion::new(plan.s_step_bytes).expect("vùng hỏi");
            let bytes = safe::run_step_scratch_bytes(plan, bindings, &probe, None)
                .unwrap_or_else(|e| panic!("[{who}] hỏi scratch: {e:?}"));
            let on_arena = safe::run_step_scratch_bytes(plan, bindings, &first[..], None);
            assert_eq!(
                on_arena.ok(),
                Some(bytes),
                "[{who}] scratch theo arena thật"
            );

            let step = safe::PreparedStep::new(plan, bindings);
            step.run(&mut first, &mut [], safe::StepRunOptions::default())
                .unwrap_or_else(|e| panic!("[{who}] scratch tự cấp: {e:?}"));
            let mut ws = AlignedArena::zeroed(bytes, 64).expect("cấp được");
            step.run(&mut second, &mut ws, safe::StepRunOptions::default())
                .unwrap_or_else(|e| panic!("[{who}] scratch bên gọi: {e:?}"));
            assert!(first[..] == raw[..], "[{who}] lệch byte, scratch tự cấp");
            assert!(second[..] == raw[..], "[{who}] lệch byte, scratch bên gọi");
        }
    })
    .join()
    .unwrap_or_else(|payload| std::panic::resume_unwind(payload));
}

/// Ca 8: plan paged qua `&mut PoolMemory`: arena, pool và dãy callback như bản con trỏ; callback
/// thấy byte mà op vừa ghi.
fn safe_step_paged_matches_raw() {
    let plan = paged_plan(true, true);
    let bindings = paged_bindings(&plan);
    let template = paged_arena(&plan);
    let raw_pool = PoolMemory::create(4096).expect("pool");
    let (raw_arena, raw_bytes, raw_seen) = run_paged(&raw_pool, &plan, &bindings, &template);

    let mut pool = PoolMemory::create(4096).expect("pool");
    let mut arena = aligned_copy(&template, 0);
    let out = tensor_off(&plan, "out");
    let mut seen = Vec::new();
    let mut out_seen = Vec::new();
    let mut record = |op: u32, name: &str, bytes: &[u8]| {
        seen.push((op, name.to_string()));
        out_seen.push(bytes[out..out + 8].to_vec());
    };
    let opts = safe::StepRunOptions {
        pool: Some(&mut pool),
        thread_pool: None,
        on_op_done: Some(&mut record),
    };
    safe::run_step(&plan, &bindings, &mut arena, &mut [], opts).expect("runner paged phải Ok");
    assert_eq!(seen, raw_seen);
    assert!(arena[..] == raw_arena[..], "arena lệch byte");
    assert!(pool_bytes(&pool) == raw_bytes, "pool lệch byte");
    assert_eq!(out_seen[0], template[out..out + 8], "trước paged_attn");
    assert_eq!(out_seen[1], arena[out..out + 8], "sau paged_attn");
}

/// Ca 9: vùng sai bị chối trước op đầu tiên, arena còn nguyên.
fn safe_step_refuses_bad_regions() {
    let row = row_matmul_autocast();
    let len = row.plan.s_step_bytes as usize;
    let calls = std::cell::Cell::new(0);
    let attempt = |arena: &mut [u8], ws: &mut [u8]| {
        let before = arena.to_vec();
        let mut count = |_: u32, _: &str, _: &[u8]| calls.set(calls.get() + 1);
        let opts = safe::StepRunOptions {
            on_op_done: Some(&mut count),
            ..Default::default()
        };
        let result = safe::run_step(&row.plan, &row.bindings, arena, ws, opts);
        assert!(arena[..] == before[..], "arena bị ghi dù vùng sai");
        match result {
            Err(DispatchError::DescriptorInsideArena { detail }) => detail,
            other => panic!("kỳ vọng DescriptorInsideArena, được {other:?}"),
        }
    };
    let mut ws = AlignedArena::zeroed(1 << 16, 64).expect("cấp được");
    let mut good = aligned_copy(&row.arena, 0);
    let mut shifted = aligned_copy(&row.arena, 4);

    let short = attempt(&mut good[..len - 1], &mut ws);
    assert!(short.contains("step arena holds"), "{short}");
    let empty = attempt(&mut [], &mut ws);
    assert!(empty.contains("step arena holds 0 bytes"), "{empty}");
    let crooked = attempt(&mut shifted[4..], &mut ws);
    assert!(crooked.contains("step arena is not aligned"), "{crooked}");
    let crooked_ws = attempt(&mut good, &mut ws[8..]);
    assert!(
        crooked_ws.contains("workspace is not aligned"),
        "{crooked_ws}"
    );
    assert_eq!(calls.get(), 0, "callback chạy dù vùng sai");

    let query = safe::run_step_scratch_bytes(&row.plan, &row.bindings, &good[..len - 1], None);
    assert!(query.is_err(), "hỏi scratch trên arena ngắn: {query:?}");
    let opts = safe::StepRunOptions::default();
    match safe::run_step(&row.plan, &row.bindings, &mut good, &mut ws[..64], opts) {
        Err(DispatchError::WorkspaceTooSmall { needed, provided }) => {
            assert!(needed > 64 && provided <= 64, "{needed} {provided}");
        }
        other => panic!("kỳ vọng WorkspaceTooSmall, được {other:?}"),
    }

    let plan = paged_plan(true, false);
    let mut arena = aligned_copy(&paged_arena(&plan), 0);
    let opts = safe::StepRunOptions::default();
    let missing = safe::run_step(&plan, &paged_bindings(&plan), &mut arena, &mut [], opts);
    assert!(
        matches!(missing, Err(DispatchError::PagedPoolMissing { .. })),
        "{missing:?}"
    );
}

fn main() {
    // Init BLAS trên luồng chính của tiến trình đúng 1 luồng, trước mọi việc khác.
    let mut warm = WarmupBuffer::new();
    match blas_init(&mut warm) {
        Ok(outcome) => println!("INIT blas_init Ok ({outcome:?})"),
        Err(e) => {
            println!("FAIL init_blas: init OpenBLAS lỗi: {e:?} (không skip lặng)");
            std::process::exit(2);
        }
    }
    if let Err(e) = require_blas_ready() {
        println!("FAIL init_blas: require_blas_ready sau init lỗi: {e:?}");
        std::process::exit(2);
    }

    let cases: [(&str, fn()); 9] = [
        ("safe_step_matches_raw_bits", safe_step_matches_raw_bits),
        ("safe_step_paged_matches_raw", safe_step_paged_matches_raw),
        (
            "safe_step_refuses_bad_regions",
            safe_step_refuses_bad_regions,
        ),
        (
            "prepared_step_runs_again_on_new_data",
            prepared_step_runs_again_on_new_data,
        ),
        (
            "run_step_all_op_kinds_match_hand_values",
            run_step_all_op_kinds_match_hand_values,
        ),
        (
            "run_step_snapshot_order_follows_op_index",
            run_step_snapshot_order_follows_op_index,
        ),
        (
            "run_step_paged_kv_write_then_attn",
            run_step_paged_kv_write_then_attn,
        ),
        (
            "run_step_paged_without_pool_typed_error",
            run_step_paged_without_pool_typed_error,
        ),
        (
            "run_step_thread_pool_without_paged_pool",
            run_step_thread_pool_without_paged_pool,
        ),
    ];
    let mut n_pass = 0usize;
    let mut n_fail = 0usize;
    for (name, case) in cases {
        match catch_unwind(AssertUnwindSafe(case)) {
            Ok(()) => {
                println!("PASS {name}");
                n_pass += 1;
            }
            Err(payload) => {
                println!(
                    "FAIL {name}: {}",
                    panic_message(payload.as_ref()).replace('\n', " ")
                );
                n_fail += 1;
            }
        }
    }
    println!("KẾT QUẢ run_step_api: {n_pass} PASS");
    if n_fail > 0 {
        std::process::exit(1);
    }
}

//! Ca chạy thật cho các ca dispatch.rs cần BLAS.
//!
//! Gồm 14 ca: hai ca cổng BLAS (`open_session`, `matmul_gate`) chỉ kiểm nhánh
//! đã mở (nhánh chưa init vẫn ở dispatch.rs); ca paged và ca binary song song
//! không cần BLAS; hai ca backward chuỗi và ca backward matmul; ba ca autocast
//! và bốn ca thread pool. Mọi lời gọi runner đi qua `run_step`.
//!
//! `harness = false` (cần khai báo `[[test]]` trong crates/mll-backend-cpu/Cargo.toml):
//! libtest chạy ca trên nhiều luồng, mà `blas_init::init` chỉ nhận tiến trình
//! đúng 1 luồng. File này dùng `main` riêng (mẫu tests/run_step_api.rs): init
//! BLAS trên luồng chính trước mọi việc khác, rồi chạy tuần tự 14 ca qua
//! `catch_unwind`. Init hỏng thì in FAIL và thoát mã 2; ca hỏng thì in
//! `FAIL tên: lý do`, thoát mã 1 cuối lượt.

use std::cell::Cell;
use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};

use mll_backend_cpu::blas_init::{WarmupBuffer, init as blas_init};
use mll_backend_cpu::dispatch::{
    DispatchError, StepRunOptions, TensorBinding, dispatch_add_checked, dispatch_binary_parallel,
    dispatch_div_checked, dispatch_matmul_backward_checked, dispatch_matmul_checked,
    dispatch_mul_checked, dispatch_sub_checked, open_session, require_blas_ready,
    run_backward_chain, run_step,
};
use mll_backend_cpu::ffi::{MLL_E_ALIAS, MllTensor};
use mll_backend_cpu::paged_pool::PoolMemory;
use mll_backend_cpu::thread_pool::ThreadPool;
use mll_core::plan::{BinaryOpKind, KernelPath};
use mll_core::plan::{DeviceMemory, MemoryQuery, QueryError, RegionBlocks};

struct FakeBackend {
    result: Result<DeviceMemory, QueryError>,
    calls: Cell<usize>,
}

impl FakeBackend {
    fn new(result: Result<DeviceMemory, QueryError>) -> Self {
        FakeBackend {
            result,
            calls: Cell::new(0),
        }
    }
    fn rich() -> Self {
        Self::new(Ok(DeviceMemory {
            free_bytes: 8 * 1024 * 1024 * 1024,
            largest_contiguous_bytes: None,
        }))
    }
}

impl MemoryQuery for FakeBackend {
    fn query_memory(&self) -> Result<DeviceMemory, QueryError> {
        self.calls.set(self.calls.get() + 1);
        self.result.clone()
    }
}

fn blocks() -> RegionBlocks {
    RegionBlocks {
        weights_bytes: 512,
        step_bytes: 1024,
        ..Default::default()
    }
}

fn tensor(
    data: *mut c_void,
    dtype: i32,
    shape: [i64; 8],
    stride: [i64; 8],
    ndim: i32,
) -> MllTensor {
    MllTensor {
        data,
        dtype,
        ndim,
        shape,
        stride,
    }
}

fn binary_seq(
    out: &MllTensor,
    a: &MllTensor,
    b: &MllTensor,
    op: BinaryOpKind,
) -> Result<(), DispatchError> {
    // SAFETY: buffer của test sống suốt lời gọi; workspace binary luôn 0.
    unsafe {
        match op {
            BinaryOpKind::Add => {
                dispatch_add_checked(out, a, b, KernelPath::Ref, &[], std::ptr::null_mut(), 0)
            }
            BinaryOpKind::Sub => {
                dispatch_sub_checked(out, a, b, KernelPath::Ref, &[], std::ptr::null_mut(), 0)
            }
            BinaryOpKind::Mul => {
                dispatch_mul_checked(out, a, b, KernelPath::Ref, &[], std::ptr::null_mut(), 0)
            }
            BinaryOpKind::Div => {
                dispatch_div_checked(out, a, b, KernelPath::Ref, &[], std::ptr::null_mut(), 0)
            }
        }
    }
}

fn desc2d(data: *mut c_void, rows: i64, cols: i64, stride0: i64) -> MllTensor {
    tensor(
        data,
        2,
        [rows, cols, 0, 0, 0, 0, 0, 0],
        [stride0, 1, 0, 0, 0, 0, 0, 0],
        2,
    )
}

fn binary_test_data(n: usize) -> (Vec<f32>, Vec<f32>) {
    // Giá trị xác định, hữu hạn; b khác 0 để div không sinh inf/NaN
    // (so byte bao gồm cả dấu của -0.0 nếu có).
    let a: Vec<f32> = (0..n).map(|i| ((i % 1021) as f32) * 0.25 - 100.0).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i % 331) as f32) * 0.5 + 1.0).collect();
    (a, b)
}

// ---------------------------------------------------------------------------
// Tiện ích backward và chuỗi backward (kỳ vọng tính naive bằng f64).
// ---------------------------------------------------------------------------

fn g6_pad(v: &[i64]) -> [i64; 8] {
    let mut out = [0i64; 8];
    out[..v.len()].copy_from_slice(v);
    out
}

fn g6_contig(shape: &[i64]) -> [i64; 8] {
    let mut strides = [0i64; 8];
    let mut acc: i64 = 1;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc *= shape[i];
    }
    strides
}

fn g6_f64(buf: &mut [f64], shape: &[i64]) -> MllTensor {
    tensor(
        buf.as_mut_ptr() as *mut c_void,
        1,
        g6_pad(shape),
        g6_contig(shape),
        shape.len() as i32,
    )
}

/// Buffer workspace căn 64 byte (MLL_WS_ALIGN); Vec giữ trong tuple sống
/// suốt lời gọi, phần tử thứ hai là con trỏ đã căn.
fn g6_ws() -> (Vec<u8>, *mut c_void, usize) {
    let mut v = vec![0u8; 8192 + 64];
    let base = v.as_mut_ptr() as usize;
    let off = (64 - (base % 64)) % 64;
    // SAFETY: off < 64 và buffer dài 8192+64 nên phép cộng không vượt vùng.
    let ptr = unsafe { v.as_mut_ptr().add(off) } as *mut c_void;
    (v, ptr, 8192)
}

fn g6_close(actual: &[f64], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "độ dài lệch");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= 1e-9 + 1e-9 * e.abs(),
            "phần tử {i}: được {a}, kỳ vọng {e}"
        );
    }
}

fn bwd_chain_grad_offsets(shapes: &[&[i64]]) -> (Vec<usize>, usize) {
    let mut offsets = Vec::with_capacity(shapes.len());
    let mut bump = 0usize;
    for shape in shapes {
        let numel: usize = shape.iter().map(|d| *d as usize).product();
        offsets.push(bump);
        bump += (numel * 4).div_ceil(64) * 64;
    }
    (offsets, bump)
}

fn bwd_chain_write(arena: &mut [u8], off: usize, vals: &[f32]) {
    for (i, v) in vals.iter().enumerate() {
        arena[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    }
}

fn bwd_chain_read(arena: &[u8], off: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| f32::from_ne_bytes(arena[off + i * 4..off + i * 4 + 4].try_into().unwrap()))
        .collect()
}

fn bwd_chain_close(actual: &[f32], expected: &[f64]) {
    assert_eq!(actual.len(), expected.len(), "độ lệch độ dài grad");
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        let (a, e) = (*a as f64, *e);
        assert!(
            (a - e).abs() <= 1e-4 + 1e-4 * e.abs(),
            "grad[{i}]: được {a}, kỳ vọng {e}"
        );
    }
}

fn bwd_chain_binding(name: &str, shape: &[i64]) -> TensorBinding {
    let mut stride = vec![1i64; shape.len()];
    for i in (0..shape.len().saturating_sub(1)).rev() {
        stride[i] = stride[i + 1] * shape[i + 1];
    }
    TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: shape.to_vec(),
        stride,
    }
}

// ---------------------------------------------------------------------------
// Tiện ích autocast (tham chiếu tính độc lập trong ca).
// ---------------------------------------------------------------------------

fn autocast_rt_f32_to_bf16(x: f32) -> u16 {
    // RNE một lần từ f32: bias = 0x7fff + bit bị bỏ cuối cùng giữ lại.
    // Chỉ dùng cho số hữu hạn thường trong test này.
    let bits = x.to_bits();
    let bias = 0x7fff_u32 + ((bits >> 16) & 1);
    (bits.wrapping_add(bias) >> 16) as u16
}

fn autocast_rt_bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

fn autocast_rt_f32_to_f16(x: f32) -> u16 {
    // RNE một lần từ f32 cho mọi khoảng giá trị của test (kể cả
    // subnormal đích); tràn ngưỡng thành inf đúng như làm tròn RNE.
    let bits = x.to_bits();
    let sign = ((bits >> 31) & 1) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        return (sign << 15) | 0x7c00 | if frac != 0 { 0x0200 } else { 0 };
    }
    if exp == 0 {
        return sign << 15;
    }
    let e = exp - 127 + 15;
    if e <= 0 {
        let m = frac | 0x0080_0000;
        let shift = (14 - e) as u32;
        if shift >= 25 {
            return sign << 15;
        }
        let kept = m >> shift;
        let rest = m & ((1u32 << shift) - 1);
        let half = 1u32 << (shift - 1);
        let mut h = kept;
        if rest > half || (rest == half && kept & 1 == 1) {
            h += 1;
        }
        return (sign << 15) | h as u16;
    }
    let kept = frac >> 13;
    let rest = frac & 0x1fff;
    let mut h = ((e as u16) << 10) | (kept as u16);
    if rest > 0x1000 || (rest == 0x1000 && kept & 1 == 1) {
        h += 1;
    }
    (sign << 15) | h
}

fn autocast_rt_f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let frac = (h & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut e = -14i32;
        let mut f = frac;
        while f & 0x0400 == 0 {
            f <<= 1;
            e -= 1;
        }
        f &= 0x03ff;
        return f32::from_bits((sign << 31) | (((e + 127) as u32) << 23) | (f << 13));
    }
    if exp == 31 {
        return f32::from_bits((sign << 31) | (0xffu32 << 23) | (frac << 13));
    }
    f32::from_bits((sign << 31) | (((exp - 15 + 127) as u32) << 23) | (frac << 13))
}

/// Tự kiểm hàm giải mã f16 của tham chiếu trên giá trị tính tay: nhánh chuẩn (mũ lệch 15)
/// và nhánh subnormal (frac * 2^-24).
fn autocast_rt_f16_decode_checks() {
    assert_eq!(autocast_rt_f16_to_f32(0x3c00), 1.0, "0x3c00 là 1.0");
    assert_eq!(autocast_rt_f16_to_f32(0xc000), -2.0, "0xc000 là -2.0");
    assert_eq!(autocast_rt_f16_to_f32(0x4900), 10.0, "0x4900 là 10.0");
    assert_eq!(
        autocast_rt_f16_to_f32(0x0001),
        2f32.powi(-24),
        "subnormal nhỏ nhất 2^-24"
    );
    assert_eq!(
        autocast_rt_f16_to_f32(0x0200),
        2f32.powi(-15),
        "subnormal 512 * 2^-24"
    );
    assert_eq!(
        autocast_rt_f16_to_f32(0x03ff),
        1023.0 / 1024.0 * 2f32.powi(-14),
        "subnormal lớn nhất 1023 * 2^-24"
    );
}

fn autocast_rt_roundtrip(x: f32, dest: mll_core::dtype::DType) -> f32 {
    use mll_core::dtype::DType;
    match dest {
        DType::BF16 => autocast_rt_bf16_to_f32(autocast_rt_f32_to_bf16(x)),
        DType::F16 => autocast_rt_f16_to_f32(autocast_rt_f32_to_f16(x)),
        other => panic!("test đích autocast phải là nửa, được {other:?}"),
    }
}

const AUTOCAST_RT_A: [f32; 6] = [1.1, 2.7, 0.3, -1.4, 0.9, 2.2];
const AUTOCAST_RT_B: [f32; 6] = [1.3, -0.7, 2.9, 0.4, -1.1, 1.8];

fn autocast_rt_ref(dest: mll_core::dtype::DType) -> Vec<f32> {
    let a: Vec<f32> = AUTOCAST_RT_A
        .iter()
        .map(|&x| autocast_rt_roundtrip(x, dest))
        .collect();
    let b: Vec<f32> = AUTOCAST_RT_B
        .iter()
        .map(|&x| autocast_rt_roundtrip(x, dest))
        .collect();
    let mut out = vec![0.0f32; 4];
    for i in 0..2 {
        for j in 0..2 {
            let mut acc = 0.0f32;
            for kk in 0..3 {
                acc += a[i * 3 + kk] * b[kk * 2 + j];
            }
            out[i * 2 + j] = autocast_rt_roundtrip(acc, dest);
        }
    }
    out
}

fn autocast_rt_plain_ref() -> Vec<f32> {
    let mut out = vec![0.0f32; 4];
    for i in 0..2 {
        for j in 0..2 {
            let mut acc = 0.0f32;
            for kk in 0..3 {
                acc += AUTOCAST_RT_A[i * 3 + kk] * AUTOCAST_RT_B[kk * 2 + j];
            }
            out[i * 2 + j] = acc;
        }
    }
    out
}

/// Plan 2x3 @ 3x2 -> 2x2 qua `plan_step_calls`, arena đã điền
/// a/b f32. Binding của tensor tổng hợp `mm:copy:a|b` mang dtype đích thật
/// theo cấu hình.
fn autocast_rt_setup(
    autocast: Option<mll_core::dtype::DType>,
) -> (mll_core::plan::StepPlan, Vec<TensorBinding>, Vec<u8>) {
    use mll_core::plan::{
        MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig, SessionPlanInput, StepPlan,
        TensorSpec, plan_step_calls,
    };
    let operand = |name: &str, rows: u64, cols: u64, s0: i64, s1: i64| MatmulOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: s0,
        stride1: s1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 24, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 3, 1),
        b: operand("b", 3, 2, 2, 1),
        out: operand("out", 2, 2, 2, 1),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    config.autocast = autocast;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan: StepPlan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            matmuls: &[call],
            ..Default::default()
        },
    )
    .expect("plan autocast test phải Ok");
    let mut bindings = vec![
        TensorBinding {
            name: "a".into(),
            dtype_code: 2,
            shape: vec![2, 3],
            stride: vec![3, 1],
        },
        TensorBinding {
            name: "b".into(),
            dtype_code: 2,
            shape: vec![3, 2],
            stride: vec![2, 1],
        },
        TensorBinding {
            name: "out".into(),
            dtype_code: 2,
            shape: vec![2, 2],
            stride: vec![2, 1],
        },
    ];
    if let Some(dest) = autocast {
        bindings.push(TensorBinding {
            name: "mm:copy:a".into(),
            dtype_code: dest.code(),
            shape: vec![2, 3],
            stride: vec![3, 1],
        });
        bindings.push(TensorBinding {
            name: "mm:copy:b".into(),
            dtype_code: dest.code(),
            shape: vec![3, 2],
            stride: vec![2, 1],
        });
    }
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    for name in ["a", "b"] {
        let off = plan
            .tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize;
        let vals: &[f32] = if name == "a" {
            &AUTOCAST_RT_A
        } else {
            &AUTOCAST_RT_B
        };
        for (i, v) in vals.iter().enumerate() {
            arena[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
        }
    }
    (plan, bindings, arena)
}

fn autocast_rt_read_out(plan: &mll_core::plan::StepPlan, arena: &[u8]) -> Vec<f32> {
    let off = plan
        .tensors
        .iter()
        .find(|t| t.name == "out")
        .unwrap()
        .offset_bytes as usize;
    (0..4)
        .map(|i| f32::from_ne_bytes(arena[off + i * 4..off + i * 4 + 4].try_into().unwrap()))
        .collect()
}

// ---------------------------------------------------------------------------
// Ca 1-2: cổng BLAS, đường đã mở (nhánh chưa init vẫn ở dispatch.rs).
// ---------------------------------------------------------------------------

fn open_session_queries_once_before_reserve_and_skips_reserve_on_shortage() {
    // BLAS đã init trong main nên cổng mở: đủ tài nguyên thì query đúng một lần và giữ chỗ.
    let backend = FakeBackend::rich();
    let mut reserved = false;
    let gated = open_session(&backend, &blocks(), 0, || {
        reserved = true;
        Ok(())
    });
    gated.expect("đủ tài nguyên phải mở được");
    assert_eq!(backend.calls.get(), 1);
    assert!(reserved);

    // Thiếu: query đúng một lần, reserve không chạy (không khối nào được giữ).
    let poor = FakeBackend::new(Ok(DeviceMemory {
        free_bytes: 10,
        largest_contiguous_bytes: None,
    }));
    let mut reserved2 = false;
    let err = open_session(&poor, &blocks(), 0, || {
        reserved2 = true;
        Ok(())
    })
    .expect_err("thiếu tài nguyên phải lỗi");
    assert_eq!(poor.calls.get(), 1);
    assert!(!reserved2, "không được giữ chỗ nào khi thiếu");
    assert!(matches!(err, DispatchError::Resource(_)));
}

fn matmul_gate_follows_blas_state() {
    // BLAS đã init trong main: matmul thật phải qua cổng và cho đúng giá trị.
    let mut a = [1.0f32, 2.0, 3.0, 4.0];
    let mut b = [5.0f32, 6.0, 7.0, 8.0];
    let mut out = [0.0f32; 4];
    let ta = tensor(
        a.as_mut_ptr() as *mut c_void,
        2,
        [2, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tb = tensor(
        b.as_mut_ptr() as *mut c_void,
        2,
        [2, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let to = tensor(
        out.as_mut_ptr() as *mut c_void,
        2,
        [2, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let res = unsafe { dispatch_matmul_checked(&to, &ta, &tb, &[], std::ptr::null_mut(), 0) };
    res.expect("BLAS sẵn sàng thì matmul qua");
    assert_eq!(out, [19.0, 22.0, 43.0, 50.0]);
}

// ---------------------------------------------------------------------------
// Ca 3: wrapper paged (không qua cổng BLAS).
// ---------------------------------------------------------------------------

fn paged_checked_wrappers_run_with_pool_range_in_forbidden() {
    // n51: chứng minh quyết định forbidden bằng đường chạy thật ở tầng
    // wrapper (không qua cổng BLAS: các wrapper paged_checked không gọi
    // require_blas_ready) nên ca này khẳng định vô điều kiện: truyền forbidden
    // gồm khoảng view 0 của pool (nơi data kv_cache nằm) vào
    // dispatch_paged_attention_checked / dispatch_paged_kv_write_checked vẫn phải
    // Ok + đúng giá trị, vì check_descriptors_outside kiểm địa chỉ STRUCT
    // descriptor (dựng trên stack, ngoài mọi khoảng cấm) còn alias vật lý của
    // data trong pool do PoolMemory::check_call xử lý riêng.
    // Cấu hình: P=128 (4096/32), T=2, Hkv=1, D=2, f32; kv_write ghi
    // K=[[1,2]]/V=[[3,4]] vào trang 0 slot 0, attn ctx_len=1 nên out == V slot 0.
    use mll_backend_cpu::dispatch::{
        dispatch_paged_attention_checked, dispatch_paged_kv_write_checked,
    };
    use std::alloc::Layout;
    let pool = PoolMemory::create(4096).expect("PoolMemory::create(4096) phải Ok");
    let (pool_base, pool_len) = {
        let view0 = &pool.views()[0];
        (view0.vaddr, view0.len)
    };
    let kv_ptr = pool.view_ptr(&pool.views()[0]).expect("view 0 còn sống") as *mut c_void;
    let kv_cache = tensor(
        kv_ptr,
        2,
        [128, 2, 2, 1, 2, 0, 0, 0],
        [8, 4, 2, 2, 1, 0, 0, 0],
        5,
    );
    let mut k_new = [1.0f32, 2.0];
    let mut v_new = [3.0f32, 4.0];
    let mut q = [1.0f32, 0.0];
    let mut out = [0.0f32; 2];
    let mut block_table = [0i32, -1];
    let mut tok_seq = [0i32];
    let mut tok_pos = [0i32];
    let mut ctx_len = [1i32];
    let shape3 = [1, 1, 2, 0, 0, 0, 0, 0];
    let stride3 = [2, 2, 1, 0, 0, 0, 0, 0];
    let k_desc = tensor(k_new.as_mut_ptr() as *mut c_void, 2, shape3, stride3, 3);
    let v_desc = tensor(v_new.as_mut_ptr() as *mut c_void, 2, shape3, stride3, 3);
    let q_desc = tensor(q.as_mut_ptr() as *mut c_void, 2, shape3, stride3, 3);
    let out_desc = tensor(out.as_mut_ptr() as *mut c_void, 2, shape3, stride3, 3);
    let bt_desc = tensor(
        block_table.as_mut_ptr() as *mut c_void,
        6,
        [1, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let tok_seq_desc = tensor(
        tok_seq.as_mut_ptr() as *mut c_void,
        6,
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        1,
    );
    let tok_pos_desc = tensor(
        tok_pos.as_mut_ptr() as *mut c_void,
        6,
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        1,
    );
    let ctx_len_desc = tensor(
        ctx_len.as_mut_ptr() as *mut c_void,
        6,
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        1,
    );
    let layout = Layout::from_size_align(1 << 20, 64).expect("layout ws hợp lệ");
    // SAFETY: layout hợp lệ vừa kiểm; dealloc đúng cặp ở cuối ca.
    let ws = unsafe { std::alloc::alloc_zeroed(layout) };
    assert!(!ws.is_null(), "cấp ws thất bại");
    let forbidden = [(pool_base, pool_len)];
    let write_result = unsafe {
        dispatch_paged_kv_write_checked(
            &pool,
            &kv_cache,
            &k_desc,
            &v_desc,
            &bt_desc,
            &tok_seq_desc,
            &tok_pos_desc,
            &forbidden,
            ws as *mut c_void,
            1 << 20,
        )
    };
    write_result.expect("kv_write qua wrapper phải Ok cả khi forbidden chứa khoảng pool");
    let attn_result = unsafe {
        dispatch_paged_attention_checked(
            &pool,
            &out_desc,
            &q_desc,
            &kv_cache,
            &bt_desc,
            &tok_seq_desc,
            &ctx_len_desc,
            1.0,
            KernelPath::Ref,
            &forbidden,
            ws as *mut c_void,
            1 << 20,
        )
    };
    attn_result.expect("attn qua wrapper phải Ok cả khi forbidden chứa khoảng pool");
    assert_eq!(out, [3.0, 4.0], "ctx_len=1 nên out == V của token đã ghi");
    let pool_f32 = kv_ptr as *const f32;
    assert_eq!(unsafe { pool_f32.read() }, 1.0, "K[0] trong pool");
    assert_eq!(unsafe { pool_f32.add(1).read() }, 2.0, "K[1] trong pool");
    assert_eq!(unsafe { pool_f32.add(4).read() }, 3.0, "V[0] trong pool");
    assert_eq!(unsafe { pool_f32.add(5).read() }, 4.0, "V[1] trong pool");
    // SAFETY: ws/layout đúng cặp alloc_zeroed ở trên, chưa free.
    unsafe { std::alloc::dealloc(ws, layout) };
}

// ---------------------------------------------------------------------------
// Ca 4: backward matmul. Alias chạy trước; phần giá trị qua GEMM chạy luôn.
// ---------------------------------------------------------------------------

fn backward_matmul_checked_values_when_blas_ready_and_alias_refusal() {
    let a_vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]; // [2,3]
    let b_vals = [1.0, 0.0, 0.0, 1.0, 2.0, -1.0]; // [3,2]
    let g_vals = [1.0, -1.0, 0.5, 2.0]; // [2,2]
    // Alias vô điều kiện (kernel kiểm alias trước GEMM): grad_a giao a.
    {
        let mut shared = a_vals;
        let mut gb = [0.0f64; 6];
        let mut b = b_vals;
        let mut g = g_vals;
        let (_keep, ws, ws_len) = g6_ws();
        let dga = g6_f64(&mut shared, &[2, 3]);
        let da = g6_f64(&mut shared, &[2, 3]);
        let dgb = g6_f64(&mut gb, &[3, 2]);
        let dg = g6_f64(&mut g, &[2, 2]);
        let db = g6_f64(&mut b, &[3, 2]);
        // SAFETY: buffer sống suốt lời gọi; ca alias từ chối trước ghi.
        let err =
            unsafe { dispatch_matmul_backward_checked(&dga, &dgb, &dg, &da, &db, &[], ws, ws_len) }
                .expect_err("grad_a giao a phải bị từ chối");
        assert!(
            matches!(err, DispatchError::KernelStatus { status, .. } if status == MLL_E_ALIAS),
            "kỳ vọng MLL_E_ALIAS qua KernelStatus, được {err:?}"
        );
    }
    // BLAS đã init trong main: phần giá trị qua GEMM chạy luôn.
    let mut ga = [0.0f64; 6];
    let mut gb = [0.0f64; 6];
    let mut a = a_vals;
    let mut b = b_vals;
    let mut g = g_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dga = g6_f64(&mut ga, &[2, 3]);
    let dgb = g6_f64(&mut gb, &[3, 2]);
    let dg = g6_f64(&mut g, &[2, 2]);
    let da = g6_f64(&mut a, &[2, 3]);
    let db = g6_f64(&mut b, &[3, 2]);
    // SAFETY: buffer sống suốt lời gọi; BLAS đã init trong main.
    let res =
        unsafe { dispatch_matmul_backward_checked(&dga, &dgb, &dg, &da, &db, &[], ws, ws_len) };
    res.expect("matmul backward phải Ok khi BLAS sẵn sàng");
    // grad_a = g @ b^T ([2,3]), grad_b = a^T @ g ([3,2]).
    let mut ea = [0.0f64; 6];
    let mut eb = [0.0f64; 6];
    for i in 0..2 {
        for k in 0..3 {
            ea[i * 3 + k] = (0..2).map(|n| g_vals[i * 2 + n] * b_vals[k * 2 + n]).sum();
        }
    }
    for k in 0..3 {
        for n in 0..2 {
            eb[k * 2 + n] = (0..2).map(|i| a_vals[i * 3 + k] * g_vals[i * 2 + n]).sum();
        }
    }
    g6_close(&ga, &ea);
    g6_close(&gb, &eb);
}

// ---------------------------------------------------------------------------
// Ca 5-6: chuỗi backward (grad tính tay, so với f32 đã ghi vào arena).
// ---------------------------------------------------------------------------

fn backward_chain_matmul_softmax_matches_hand_grad() {
    // Chuỗi thay thế của đề (matmul -> softmax -> sum): autodiff không có
    // ForwardOp cho sum-reduce nên loss là chính output của softmax và
    // seed ghi phần tử đầu (grad_y = [[1,0],[0,0]]). grad_h[1,:] = 0 do
    // hàng upstream thứ hai bằng 0; vẫn kiểm đủ grad_x/grad_w khác 0.
    use mll_core::autodiff::{ForwardOp, Graph, build_backward};
    use mll_core::plan::{
        MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig, SessionPlanInput,
        SoftmaxCallSpec, SoftmaxOperandSpec, TensorSpec, plan_step_calls,
    };
    let mut g = Graph::new();
    let x = g.leaf();
    let w = g.leaf();
    let h = g.push(ForwardOp::Matmul2D { a: x, b: w });
    let y = g.push(ForwardOp::SoftmaxLast { x: h });
    let backward = build_backward(&g, y).expect("backward graph");
    let names: Vec<String> = ["x", "w", "h", "y"].iter().map(|s| s.to_string()).collect();

    let mopnd = |name: &str, rows: u64, cols: u64, s0: i64| MatmulOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: s0,
        stride1: 1,
        element_size_bytes: 4,
    };
    let sopnd = |name: &str, rows: u64, cols: u64, s0: i64| SoftmaxOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: s0,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 24, 0, 1),
        TensorSpec::new("w", 24, 0, 1),
        TensorSpec::new("h", 16, 0, 2),
        TensorSpec::new("y", 16, 2, 2),
    ];
    let mm = MatmulCallSpec {
        id: "mm0".to_string(),
        op_index: 1,
        a: mopnd("x", 2, 3, 3),
        b: mopnd("w", 3, 2, 2),
        out: mopnd("h", 2, 2, 2),
    };
    let sm = SoftmaxCallSpec {
        id: "sm0".to_string(),
        op_index: 2,
        x: sopnd("h", 2, 2, 2),
        out: sopnd("y", 2, 2, 2),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            matmuls: &[mm],
            softmaxes: &[sm],
            ..Default::default()
        },
    )
    .expect("plan matmul+softmax phải Ok");
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let x_vals: [f64; 6] = [1.0, 2.0, 3.0, 0.5, -1.0, 2.0];
    let w_vals: [f64; 6] = [1.0, 0.0, 2.0, -1.0, 0.5, 1.0];
    let mut h_vals = [0.0f64; 4];
    for i in 0..2 {
        for j in 0..2 {
            h_vals[i * 2 + j] = (0..3).map(|k| x_vals[i * 3 + k] * w_vals[k * 2 + j]).sum();
        }
    }
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    bwd_chain_write(
        &mut arena,
        offset_of("x"),
        &x_vals.iter().map(|v| *v as f32).collect::<Vec<_>>(),
    );
    bwd_chain_write(
        &mut arena,
        offset_of("w"),
        &w_vals.iter().map(|v| *v as f32).collect::<Vec<_>>(),
    );
    // Kernel softmax backward đọc h gốc: ghi đúng f32 của x@w.
    let h_f32: Vec<f32> = h_vals.iter().map(|v| *v as f32).collect();
    bwd_chain_write(&mut arena, offset_of("h"), &h_f32);
    let h_back: Vec<f64> = h_f32.iter().map(|v| *v as f64).collect();

    let shapes: [&[i64]; 4] = [&[2, 3], &[3, 2], &[2, 2], &[2, 2]];
    let bindings: Vec<TensorBinding> = ["x", "w", "h", "y"]
        .iter()
        .zip(shapes.iter())
        .map(|(n, s)| bwd_chain_binding(n, s))
        .collect();
    let grad_bindings = bindings.clone();
    let (goff, gtotal) = bwd_chain_grad_offsets(&shapes);
    let mut grad_arena = vec![0xFFu8; gtotal];
    let (_keep, ws, ws_len) = g6_ws();
    // SAFETY: arena/step/ws sống suốt lời gọi; grad đủ bump căn 64;
    // seed là output của softmax (tensor y).
    let res = unsafe {
        run_backward_chain(
            &plan,
            &g,
            &backward,
            &names,
            &bindings,
            &grad_bindings,
            arena.as_mut_ptr() as *mut c_void,
            grad_arena.as_mut_ptr() as *mut c_void,
            y,
            1.0,
            &[],
            ws,
            ws_len,
        )
    };
    res.expect("backward chain matmul->softmax phải Ok");

    // Kỳ vọng f64: hàng 0 của h qua softmax với upstream e0; hàng 1 = 0.
    let row0 = &h_back[0..2];
    let m = row0.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = row0.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    let p: Vec<f64> = e.iter().map(|v| v / s).collect();
    let gh = [p[0] * (1.0 - p[0]), p[1] * (0.0 - p[0]), 0.0, 0.0];
    let mut exp_x = [0.0f64; 6];
    for i in 0..2 {
        for k in 0..3 {
            exp_x[i * 3 + k] = (0..2).map(|j| gh[i * 2 + j] * w_vals[k * 2 + j]).sum();
        }
    }
    let mut exp_w = [0.0f64; 6];
    for k in 0..3 {
        for j in 0..2 {
            exp_w[k * 2 + j] = (0..2).map(|i| x_vals[i * 3 + k] * gh[i * 2 + j]).sum();
        }
    }
    bwd_chain_close(&bwd_chain_read(&grad_arena, goff[0], 6), &exp_x);
    bwd_chain_close(&bwd_chain_read(&grad_arena, goff[1], 6), &exp_w);
    bwd_chain_close(&bwd_chain_read(&grad_arena, goff[2], 4), &gh);
    assert_eq!(
        bwd_chain_read(&grad_arena, goff[3], 4),
        [1.0, 0.0, 0.0, 0.0],
        "grad của loss giữ nguyên seed sau khi chạy"
    );
}

fn backward_chain_diamond_accumulates_into_leaf() {
    // Thay thế cho y = x * x (autodiff không có Mul): x là lá của cả silu
    // lẫn softmax, hai đóng góp vào grad_x phải cộng dồn theo thứ tự
    // bước backward (softmax trước, silu sau qua đường temp+add+copy).
    use mll_core::autodiff::{ForwardOp, Graph, build_backward};
    use mll_core::plan::{
        MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig, SessionPlanInput,
        SoftmaxCallSpec, SoftmaxOperandSpec, TensorSpec, plan_step_calls,
        planner::{UnaryCallSpec, UnaryOpKind, UnaryOperandSpec},
    };
    let mut g = Graph::new();
    let x = g.leaf();
    let h1 = g.push(ForwardOp::Silu { x });
    let h2 = g.push(ForwardOp::SoftmaxLast { x });
    let loss = g.push(ForwardOp::Matmul2D { a: h1, b: h2 });
    let backward = build_backward(&g, loss).expect("backward graph");
    let names: Vec<String> = ["x", "h1", "h2", "out"]
        .iter()
        .map(|s| s.to_string())
        .collect();

    let opnd2 = |name: &str| UnaryOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let sopnd = |name: &str| SoftmaxOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let mopnd = |name: &str| MatmulOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("x", 16, 0, 2),
        TensorSpec::new("h1", 16, 0, 3),
        TensorSpec::new("h2", 16, 0, 3),
        TensorSpec::new("out", 16, 3, 3),
    ];
    let silu = UnaryCallSpec {
        id: "silu0".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: opnd2("x"),
        out: opnd2("h1"),
    };
    let sm = SoftmaxCallSpec {
        id: "sm0".to_string(),
        op_index: 2,
        x: sopnd("x"),
        out: sopnd("h2"),
    };
    let mm = MatmulCallSpec {
        id: "mm0".to_string(),
        op_index: 3,
        a: mopnd("h1"),
        b: mopnd("h2"),
        out: mopnd("out"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            matmuls: &[mm],
            unaries: &[silu],
            softmaxes: &[sm],
            ..Default::default()
        },
    )
    .expect("plan diamond phải Ok");
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let x_vals: [f64; 4] = [0.5, -1.0, 2.0, 0.0];
    let silu_of = |v: f64| v / (1.0 + (-v).exp());
    let h1_f32: Vec<f32> = x_vals.iter().map(|v| silu_of(*v) as f32).collect();
    let mut h2_f64 = [0.0f64; 4];
    for r in 0..2 {
        let row = &x_vals[r * 2..r * 2 + 2];
        let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = row.iter().map(|v| (v - m).exp()).collect();
        let s: f64 = e.iter().sum();
        for (j, ej) in e.iter().enumerate() {
            h2_f64[r * 2 + j] = ej / s;
        }
    }
    // Matmul backward đọc đúng các giá trị f32 đã ghi cho h1/h2.
    let h1_back: Vec<f64> = h1_f32.iter().map(|v| *v as f64).collect();
    let h2_f32: Vec<f32> = h2_f64.iter().map(|v| *v as f32).collect();
    let h2_back: Vec<f64> = h2_f32.iter().map(|v| *v as f64).collect();
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    bwd_chain_write(
        &mut arena,
        offset_of("x"),
        &x_vals.iter().map(|v| *v as f32).collect::<Vec<_>>(),
    );
    bwd_chain_write(&mut arena, offset_of("h1"), &h1_f32);
    bwd_chain_write(&mut arena, offset_of("h2"), &h2_f32);

    let shapes: [&[i64]; 4] = [&[2, 2], &[2, 2], &[2, 2], &[2, 2]];
    let bindings: Vec<TensorBinding> = ["x", "h1", "h2", "out"]
        .iter()
        .zip(shapes.iter())
        .map(|(n, s)| bwd_chain_binding(n, s))
        .collect();
    let grad_bindings = bindings.clone();
    let (goff, gtotal) = bwd_chain_grad_offsets(&shapes);
    let mut grad_arena = vec![0xFFu8; gtotal];
    let (_keep, ws, ws_len) = g6_ws();
    // SAFETY: như test chuỗi trên; seed là output của matmul.
    let res = unsafe {
        run_backward_chain(
            &plan,
            &g,
            &backward,
            &names,
            &bindings,
            &grad_bindings,
            arena.as_mut_ptr() as *mut c_void,
            grad_arena.as_mut_ptr() as *mut c_void,
            loss,
            1.0,
            &[],
            ws,
            ws_len,
        )
    };
    res.expect("backward chain diamond phải Ok");

    // Gy = [[1,0],[0,0]] (seed phần tử đầu). grad_h1 = Gy @ h2^T,
    // grad_h2 = h1^T @ Gy; grad_x = softmax_bwd(x, grad_h2) cộng
    // silu_bwd(x, grad_h1) theo biểu thức của header backward tương ứng.
    let gy = [1.0f64, 0.0, 0.0, 0.0];
    let mut exp_h1 = [0.0f64; 4];
    let mut exp_h2 = [0.0f64; 4];
    for i in 0..2 {
        for j in 0..2 {
            exp_h1[i * 2 + j] = (0..2).map(|k| gy[i * 2 + k] * h2_back[j * 2 + k]).sum();
            exp_h2[i * 2 + j] = (0..2).map(|k| h1_back[k * 2 + i] * gy[k * 2 + j]).sum();
        }
    }
    let mut exp_x = [0.0f64; 4];
    for r in 0..2 {
        let row = &x_vals[r * 2..r * 2 + 2];
        let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = row.iter().map(|v| (v - m).exp()).collect();
        let s: f64 = e.iter().sum();
        let p: Vec<f64> = e.iter().map(|v| v / s).collect();
        let grow = &exp_h2[r * 2..r * 2 + 2];
        let dot: f64 = (0..2).map(|j| grow[j] * p[j]).sum();
        for (j, (pj, xj)) in p.iter().zip(row.iter()).enumerate() {
            let via_softmax = pj * (grow[j] - dot);
            let sigma = 1.0 / (1.0 + (-xj).exp());
            let deriv = sigma * (1.0 + xj * (1.0 - sigma));
            let via_silu = exp_h1[r * 2 + j] * deriv;
            exp_x[r * 2 + j] = via_softmax + via_silu;
        }
    }
    bwd_chain_close(&bwd_chain_read(&grad_arena, goff[0], 4), &exp_x);
    bwd_chain_close(&bwd_chain_read(&grad_arena, goff[1], 4), &exp_h1);
    bwd_chain_close(&bwd_chain_read(&grad_arena, goff[2], 4), &exp_h2);
}

// ---------------------------------------------------------------------------
// Ca 7: binary song song với alias out (không qua cổng BLAS).
// ---------------------------------------------------------------------------

fn binary_parallel_alias_out_is_typed_error_like_sequential() {
    // (e) out trùng a ở cỡ đủ lớn: alias toàn tensor bị chặn trước khi
    // chia việc (rơi về tuần tự), lỗi typed đúng như wrapper thường
    // (KernelStatus MLL_E_ALIAS), không panic, không treo, a nguyên vẹn.
    let (rows, cols) = (512i64, 512i64);
    let n = (rows * cols) as usize;
    let (a_data, b_data) = binary_test_data(n);
    let pool = ThreadPool::new(4);
    // Tham chiếu tuần tự trên bản sao độc lập.
    let mut seq_a = a_data.clone();
    let mut seq_b = b_data.clone();
    let ta_seq = desc2d(seq_a.as_mut_ptr() as *mut c_void, rows, cols, cols);
    let tb_seq = desc2d(seq_b.as_mut_ptr() as *mut c_void, rows, cols, cols);
    let seq_err = binary_seq(&ta_seq, &ta_seq, &tb_seq, BinaryOpKind::Add)
        .expect_err("tuần tự alias phải lỗi");
    // Đường song song trên buffer riêng.
    let mut a = a_data.clone();
    let mut b = b_data.clone();
    let before = a.clone();
    let ta = desc2d(a.as_mut_ptr() as *mut c_void, rows, cols, cols);
    let t_out = desc2d(a.as_mut_ptr() as *mut c_void, rows, cols, cols);
    let tb = desc2d(b.as_mut_ptr() as *mut c_void, rows, cols, cols);
    // SAFETY: buffer sống suốt lời gọi.
    let par_err = unsafe {
        dispatch_binary_parallel(
            &pool,
            &t_out,
            &ta,
            &tb,
            BinaryOpKind::Add,
            KernelPath::Ref,
            &[],
            std::ptr::null_mut(),
            0,
        )
    }
    .expect_err("song song alias phải lỗi typed, không panic/treo");
    assert!(
        matches!(
            &par_err,
            DispatchError::KernelStatus {
                status: MLL_E_ALIAS,
                ..
            }
        ),
        "kỳ vọng KernelStatus MLL_E_ALIAS, được {par_err:?}"
    );
    assert_eq!(
        par_err, seq_err,
        "lỗi song song phải đúng lỗi của wrapper tuần tự"
    );
    assert_eq!(a, before, "alias bị từ chối thì a/out không bị ghi");
}

// ---------------------------------------------------------------------------
// Ca 8-10: autocast matmul. Phần plan chạy vô điều kiện; phần kernel cần BLAS.
// ---------------------------------------------------------------------------

fn autocast_bf16_matmul_runs_via_temp_out_and_snapshots_once() {
    use mll_core::dtype::DType;
    let (plan, bindings, mut arena) = autocast_rt_setup(Some(DType::BF16));
    // Plan: dtype đích thật xuống plan, planner chèn hai cast copy và
    // effective trỏ vào bản copy, out giữ nguyên tên gốc.
    assert_eq!(plan.autocast_dtype, Some(DType::BF16));
    assert_eq!(plan.copies.len(), 2, "{:?}", plan.copies);
    assert_eq!(plan.matmuls[0].a, "mm:copy:a");
    assert_eq!(plan.matmuls[0].b, "mm:copy:b");
    assert_eq!(plan.matmuls[0].out, "out");
    let expected = autocast_rt_ref(DType::BF16);
    // BLAS đã init trong main; workspace tự cấp qua runner hợp nhất (ws null).
    let snapshots = std::cell::RefCell::new(Vec::new());
    let mut record = |op_index: u32, name: &str| {
        snapshots.borrow_mut().push((op_index, name.to_string()));
    };
    let on_op_done = Some(&mut record as &mut dyn FnMut(u32, &str));
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions {
                on_op_done,
                ..Default::default()
            },
        )
    };
    result.expect("matmul autocast bf16 qua run_step phải Ok");
    assert_eq!(
        autocast_rt_read_out(&plan, &arena),
        expected,
        "out f32 phải bằng tham chiếu cast tay f32->bf16, nhân f32, làm tròn về bf16 rồi nới f32"
    );
    assert_eq!(
        snapshots.borrow().as_slice(),
        [(1, "out".to_string())],
        "snapshot gọi đúng một lần với tên out gốc, không gọi cho temp"
    );
    // Workspace tường minh quá nhỏ cho out tạm: lỗi workspace sẵn có,
    // không chạm kernel matmul.
    let (plan2, bindings2, mut arena2) = autocast_rt_setup(Some(DType::BF16));
    let mut tiny_ws = [0u64; 1];
    let refused = unsafe {
        run_step(
            &plan2,
            &bindings2,
            arena2.as_mut_ptr() as *mut c_void,
            &[],
            tiny_ws.as_mut_ptr() as *mut c_void,
            std::mem::size_of::<u64>(),
            StepRunOptions::default(),
        )
    }
    .expect_err("workspace 8 byte không đủ cho out tạm ở dtype đích");
    assert!(
        matches!(refused, DispatchError::WorkspaceTooSmall { .. }),
        "phải là WorkspaceTooSmall sẵn có, được {refused:?}"
    );
}

fn autocast_f16_matmul_runs_via_temp_out() {
    use mll_core::dtype::DType;
    autocast_rt_f16_decode_checks();
    let (plan, bindings, mut arena) = autocast_rt_setup(Some(DType::F16));
    assert_eq!(plan.autocast_dtype, Some(DType::F16));
    assert_eq!(plan.copies.len(), 2, "{:?}", plan.copies);
    let expected = autocast_rt_ref(DType::F16);
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result.expect("matmul autocast f16 qua run_step phải Ok");
    // Dung sai tương đối 1e-5: thứ tự cộng trong sgemm (kể cả FMA) có
    // thể lệch thứ tự tuần tự của tham chiếu ở mức f32, nhỏ hơn nhiều
    // ngưỡng này, trong khi đường f32 thuần lệch tham chiếu f16 ít nhất
    // ~3e-4 tuyệt đối trên dữ liệu này nên vẫn phân biệt được.
    let got = autocast_rt_read_out(&plan, &arena);
    for (g, e) in got.iter().zip(&expected) {
        assert!(
            (g - e).abs() <= 1e-5 * e.abs().max(1.0),
            "out f32 {g} phải khớp tham chiếu cast tay f32->f16 rồi nhân f32 (kỳ vọng {e})"
        );
    }
}

fn autocast_off_matches_plain_reference_on_same_data() {
    use mll_core::dtype::DType;
    let (plan, bindings, mut arena) = autocast_rt_setup(None);
    // Plan: tắt thì plan không mang đích, không chèn copy nào.
    assert_eq!(plan.autocast_dtype, None);
    assert!(plan.copies.is_empty(), "{:?}", plan.copies);
    assert_eq!(plan.matmuls[0].a, "a");
    assert_eq!(plan.matmuls[0].b, "b");
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions::default(),
        )
    };
    result.expect("matmul autocast tắt qua run_step phải Ok");
    // Dung sai tương đối 1e-5 như ca f16: sgemm dùng FMA và thứ tự cộng khác tham chiếu tuần
    // tự nên có thể lệch vài ulp f32; so bằng tuyệt đối sẽ báo lỗi giả.
    let got = autocast_rt_read_out(&plan, &arena);
    let plain = autocast_rt_plain_ref();
    for (i, (g, e)) in got.iter().zip(&plain).enumerate() {
        assert!(
            (g - e).abs() <= 1e-5 * e.abs().max(1.0),
            "out[{i}] = {g} phải khớp đường f32 thuần {e} (dung sai tương đối 1e-5)"
        );
    }
    // Đường tắt phải khác bản làm tròn f16 vượt ngưỡng ở ít nhất một phần tử, để ca vẫn phân
    // biệt được đường tắt với đường autocast.
    let rounded = autocast_rt_ref(DType::F16);
    assert!(
        got.iter()
            .zip(&rounded)
            .any(|(g, r)| (g - r).abs() > 1e-5 * r.abs().max(1.0)),
        "đường tắt phải khác bản làm tròn f16 vượt 1e-5 ở ít nhất một phần tử"
    );
}

// ---------------------------------------------------------------------------
// Ca 11-14: run_step với thread pool (binary lớn song song, không paged op).
// ---------------------------------------------------------------------------

/// Dựng plan Add f32 [512,512] (262144 phần tử >= BINARY_PARALLEL_MIN_NUMEL,
/// đủ điều kiện đường song song khi pool > 1 thread) + arena mẫu đã điền
/// dữ liệu xác định a/b và out sentinel.
fn thread_pool_large_add_setup() -> (mll_core::plan::StepPlan, Vec<TensorBinding>, Vec<u8>) {
    use mll_core::plan::{
        BinaryCallSpec, BinaryOperandSpec, PlanCalls, PlanConfig, SessionPlanInput, TensorSpec,
        plan_step_calls,
    };
    let (rows, cols) = (512i64, 512i64);
    let n = (rows * cols) as usize;
    assert!(n >= mll_backend_cpu::dispatch::BINARY_PARALLEL_MIN_NUMEL);
    let size_bytes = (n * 4) as u64;
    let opnd = |name: &str| BinaryOperandSpec {
        tensor: name.to_string(),
        rows: rows as u64,
        cols: cols as u64,
        stride0: cols,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("a", size_bytes, 0, 1),
        TensorSpec::new("b", size_bytes, 0, 1),
        TensorSpec::new("out", size_bytes, 1, 1),
    ];
    let call = BinaryCallSpec {
        id: "add0".to_string(),
        op_index: 1,
        op: BinaryOpKind::Add,
        a: opnd("a"),
        b: opnd("b"),
        out: opnd("out"),
    };
    let mut config = PlanConfig::train(1 << 26);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            binaries: &[call],
            ..Default::default()
        },
    )
    .expect("plan Add [512,512] phải Ok");
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let (a_data, b_data) = binary_test_data(n);
    for (i, v) in a_data.iter().enumerate() {
        arena[offset_of("a") + i * 4..offset_of("a") + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    }
    for (i, v) in b_data.iter().enumerate() {
        arena[offset_of("b") + i * 4..offset_of("b") + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    }
    for i in 0..n {
        arena[offset_of("out") + i * 4..offset_of("out") + i * 4 + 4]
            .copy_from_slice(&12345.0f32.to_ne_bytes());
    }
    let binding = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![rows, cols],
        stride: vec![cols, 1],
    };
    let bindings = vec![binding("a"), binding("b"), binding("out")];
    (plan, bindings, arena)
}

fn thread_pool_runner_large_add_matches_all_paged_byte_identical() {
    // (a) Plan binary lớn qua run_step với ThreadPool::new(4) phải byte-identical
    // với cùng plan chạy tuần tự (không thread pool). PoolMemory tạo tối thiểu
    // 4096 byte; plan này không có paged op nên pool chỉ đứng ở chữ ký.
    let (plan, bindings, arena_template) = thread_pool_large_add_setup();
    assert_eq!(plan.binary_ops.len(), 1);
    assert_eq!(plan.binary_ops[0].op, BinaryOpKind::Add);
    let paged_pool = PoolMemory::create(4096).expect("PoolMemory::create(4096) phải Ok");
    let thread_pool = ThreadPool::new(4);
    assert_eq!(thread_pool.thread_count(), 4);
    let mut arena_seq = arena_template.clone();
    let mut arena_par = arena_template.clone();
    let seq_result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena_seq.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions {
                pool: Some(&paged_pool),
                ..Default::default()
            },
        )
    };
    seq_result.expect("run_step tuần tự phải Ok khi BLAS đã init");
    let par_result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena_par.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions {
                pool: Some(&paged_pool),
                thread_pool: Some(&thread_pool),
                ..Default::default()
            },
        )
    };
    par_result.expect("run_step với thread pool phải Ok khi BLAS đã init");
    assert!(
        arena_par == arena_seq,
        "toàn bộ arena qua run_step với thread pool phải khớp chạy tuần tự từng byte"
    );
}

fn thread_pool_runner_mixed_binary_matmul_matches_hand_computed() {
    // (b) Plan hỗn hợp: binary (op 0) ghi t, rồi matmul (op 1) đọc t, qua
    // run_step với thread pool. a=[1,2,3,4], b=[10,20,30,40], w=[[2,0],[1,1]]:
    // t = a+b = [11,22,33,44], out = t @ w = [44,22,110,44] tính tay; matmul
    // phải đọc t do binary ghi trước đó.
    use mll_core::plan::{
        BinaryCallSpec, BinaryOperandSpec, MatmulCallSpec, MatmulOperandSpec, PlanCalls,
        PlanConfig, SessionPlanInput, TensorSpec, plan_step_calls,
    };
    let bopnd = |name: &str| BinaryOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let mopnd = |name: &str| MatmulOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("a", 16, 0, 0),
        TensorSpec::new("b", 16, 0, 0),
        TensorSpec::new("t", 16, 0, 1),
        TensorSpec::new("w", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let add = BinaryCallSpec {
        id: "add0".to_string(),
        op_index: 0,
        op: BinaryOpKind::Add,
        a: bopnd("a"),
        b: bopnd("b"),
        out: bopnd("t"),
    };
    let mm = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: mopnd("t"),
        b: mopnd("w"),
        out: mopnd("out"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            matmuls: &[mm],
            binaries: &[add],
            ..Default::default()
        },
    )
    .expect("plan mixed phải Ok");
    assert_eq!(plan.binary_ops.len(), 1);
    assert_eq!(plan.matmuls.len(), 1);
    let paged_pool = PoolMemory::create(4096).expect("PoolMemory::create(4096) phải Ok");
    let thread_pool = ThreadPool::new(4);
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    let write_f32 = |arena: &mut [u8], off: usize, i: usize, v: f32| {
        arena[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    };
    let read_f32 = |arena: &[u8], off: usize, i: usize| -> f32 {
        f32::from_ne_bytes(arena[off + i * 4..off + i * 4 + 4].try_into().unwrap())
    };
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("a"), i, *v);
    }
    for (i, v) in [10.0f32, 20.0, 30.0, 40.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("b"), i, *v);
    }
    for (i, v) in [2.0f32, 0.0, 1.0, 1.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("w"), i, *v);
    }
    let binding = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![2, 2],
        stride: vec![2, 1],
    };
    let bindings = [
        binding("a"),
        binding("b"),
        binding("t"),
        binding("w"),
        binding("out"),
    ];
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions {
                pool: Some(&paged_pool),
                thread_pool: Some(&thread_pool),
                ..Default::default()
            },
        )
    };
    result.expect("run_step với thread pool phải chạy mixed binary+matmul khi BLAS đã init");
    let t_got: Vec<f32> = (0..4)
        .map(|i| read_f32(&arena, offset_of("t"), i))
        .collect();
    assert_eq!(t_got, [11.0, 22.0, 33.0, 44.0], "binary ghi t");
    let out_got: Vec<f32> = (0..4)
        .map(|i| read_f32(&arena, offset_of("out"), i))
        .collect();
    assert_eq!(
        out_got,
        [44.0, 22.0, 110.0, 44.0],
        "matmul phải đọc t do binary ghi trước đó"
    );
}

fn thread_pool_runner_without_binary_unaffected() {
    // (c) Plan không có binary (chỉ matmul) qua run_step với thread pool và
    // callback: đường pool không được ảnh hưởng op khác. a=[[1,2],[3,4]],
    // w=[[2,0],[1,1]] nên out=[[4,2],[10,4]] tính tay.
    use mll_core::plan::{
        MatmulCallSpec, MatmulOperandSpec, PlanCalls, PlanConfig, SessionPlanInput, TensorSpec,
        plan_step_calls,
    };
    let mopnd = |name: &str| MatmulOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = [
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("w", 16, 0, 1),
        TensorSpec::new("out", 16, 0, 1),
    ];
    let mm = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 0,
        a: mopnd("a"),
        b: mopnd("w"),
        out: mopnd("out"),
    };
    let mut config = PlanConfig::train(1 << 20);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            matmuls: &[mm],
            ..Default::default()
        },
    )
    .expect("plan chỉ matmul phải Ok");
    assert!(plan.binary_ops.is_empty(), "plan không có binary");
    assert_eq!(plan.matmuls.len(), 1);
    let paged_pool = PoolMemory::create(4096).expect("PoolMemory::create(4096) phải Ok");
    let thread_pool = ThreadPool::new(4);
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    let write_f32 = |arena: &mut [u8], off: usize, i: usize, v: f32| {
        arena[off + i * 4..off + i * 4 + 4].copy_from_slice(&v.to_ne_bytes());
    };
    let read_f32 = |arena: &[u8], off: usize, i: usize| -> f32 {
        f32::from_ne_bytes(arena[off + i * 4..off + i * 4 + 4].try_into().unwrap())
    };
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    for (i, v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("a"), i, *v);
    }
    for (i, v) in [2.0f32, 0.0, 1.0, 1.0].iter().enumerate() {
        write_f32(&mut arena, offset_of("w"), i, *v);
    }
    let binding = |name: &str| TensorBinding {
        name: name.into(),
        dtype_code: 2,
        shape: vec![2, 2],
        stride: vec![2, 1],
    };
    let bindings = [binding("a"), binding("w"), binding("out")];
    let mut seen: Vec<(u32, String)> = Vec::new();
    let mut record = |op_index: u32, dest: &str| seen.push((op_index, dest.to_string()));
    let on_op_done = Some(&mut record as &mut dyn FnMut(u32, &str));
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions {
                pool: Some(&paged_pool),
                thread_pool: Some(&thread_pool),
                on_op_done,
            },
        )
    };
    result.expect("run_step với thread pool phải chạy matmul khi BLAS đã init");
    assert_eq!(
        seen,
        [(0u32, "out".to_string())],
        "callback gọi một lần với đích của matmul"
    );
    let out_got: Vec<f32> = (0..4)
        .map(|i| read_f32(&arena, offset_of("out"), i))
        .collect();
    assert_eq!(out_got, [4.0, 2.0, 10.0, 4.0], "out = a @ w tính tay");
}

fn thread_pool_runner_single_thread_pool_correct() {
    // (d) Pool 1 thread qua run_step cho kết quả đúng như chạy tuần tự
    // (dispatch_binary_parallel tự fallback tuần tự khi thread_count == 1),
    // nên kỳ vọng là khớp toàn arena từng byte.
    let (plan, bindings, arena_template) = thread_pool_large_add_setup();
    let paged_pool = PoolMemory::create(4096).expect("PoolMemory::create(4096) phải Ok");
    let thread_pool = ThreadPool::new(1);
    assert_eq!(thread_pool.thread_count(), 1);
    let mut arena_seq = arena_template.clone();
    let mut arena_one = arena_template.clone();
    let seq_result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena_seq.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions {
                pool: Some(&paged_pool),
                ..Default::default()
            },
        )
    };
    seq_result.expect("run_step tuần tự phải Ok khi BLAS đã init");
    let one_result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena_one.as_mut_ptr() as *mut c_void,
            &[],
            std::ptr::null_mut(),
            0,
            StepRunOptions {
                pool: Some(&paged_pool),
                thread_pool: Some(&thread_pool),
                ..Default::default()
            },
        )
    };
    one_result.expect("run_step với thread pool 1 luồng phải Ok khi BLAS đã init");
    assert!(
        arena_one == arena_seq,
        "pool 1 luồng: kết quả phải khớp chạy tuần tự từng byte"
    );
}

// ---------------------------------------------------------------------------
// Điểm vào (harness = false): init BLAS trước mọi ca, rồi chạy tuần tự 14 ca.
// ---------------------------------------------------------------------------

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic không rõ thông điệp".to_string()
    }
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

    let cases: [(&str, fn()); 14] = [
        (
            "open_session_queries_once_before_reserve_and_skips_reserve_on_shortage",
            open_session_queries_once_before_reserve_and_skips_reserve_on_shortage,
        ),
        (
            "matmul_gate_follows_blas_state",
            matmul_gate_follows_blas_state,
        ),
        (
            "paged_checked_wrappers_run_with_pool_range_in_forbidden",
            paged_checked_wrappers_run_with_pool_range_in_forbidden,
        ),
        (
            "backward_matmul_checked_values_when_blas_ready_and_alias_refusal",
            backward_matmul_checked_values_when_blas_ready_and_alias_refusal,
        ),
        (
            "backward_chain_matmul_softmax_matches_hand_grad",
            backward_chain_matmul_softmax_matches_hand_grad,
        ),
        (
            "backward_chain_diamond_accumulates_into_leaf",
            backward_chain_diamond_accumulates_into_leaf,
        ),
        (
            "binary_parallel_alias_out_is_typed_error_like_sequential",
            binary_parallel_alias_out_is_typed_error_like_sequential,
        ),
        (
            "autocast_bf16_matmul_runs_via_temp_out_and_snapshots_once",
            autocast_bf16_matmul_runs_via_temp_out_and_snapshots_once,
        ),
        (
            "autocast_f16_matmul_runs_via_temp_out",
            autocast_f16_matmul_runs_via_temp_out,
        ),
        (
            "autocast_off_matches_plain_reference_on_same_data",
            autocast_off_matches_plain_reference_on_same_data,
        ),
        (
            "thread_pool_runner_large_add_matches_all_paged_byte_identical",
            thread_pool_runner_large_add_matches_all_paged_byte_identical,
        ),
        (
            "thread_pool_runner_mixed_binary_matmul_matches_hand_computed",
            thread_pool_runner_mixed_binary_matmul_matches_hand_computed,
        ),
        (
            "thread_pool_runner_without_binary_unaffected",
            thread_pool_runner_without_binary_unaffected,
        ),
        (
            "thread_pool_runner_single_thread_pool_correct",
            thread_pool_runner_single_thread_pool_correct,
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
    println!("KẾT QUẢ runner_values_par: {n_pass} PASS");
    if n_fail > 0 {
        std::process::exit(1);
    }
}

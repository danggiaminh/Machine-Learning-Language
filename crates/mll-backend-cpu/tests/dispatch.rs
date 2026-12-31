//! Kiểm thử dispatcher.
//!
//! Backend giả đếm số lần query để ghim "đúng một lần, sau init, trước giữ
//! chỗ". Ca matmul/scale thật qua FFI chỉ chạy khi cổng BLAS đã sẵn
//! sàng trên máy test; khi chưa init, dispatcher phải từ chối bằng mã gốc
//! của `check_ready` mà không gọi kernel.

use mll_backend_cpu::dispatch::{
    BINARY_PARALLEL_MIN_NUMEL, DispatchError, TensorBinding, check_scalar_for_tensor,
    descriptor_outside_arena, dispatch_add_checked, dispatch_binary_parallel, dispatch_div_checked,
    dispatch_matmul_checked, dispatch_mul_checked, dispatch_paged_with_pool,
    dispatch_scale_checked, dispatch_sub_checked, open_session, require_blas_ready,
    run_backward_chain,
};
use mll_backend_cpu::dispatch::{
    dispatch_add_backward_checked, dispatch_cross_entropy_backward_checked,
    dispatch_dense_attention_backward_checked, dispatch_div_backward_checked,
    dispatch_embedding_backward_checked, dispatch_gelu_backward_checked,
    dispatch_layernorm_backward_checked, dispatch_masked_fill_backward_checked,
    dispatch_max_backward_checked, dispatch_mean_backward_checked, dispatch_mul_backward_checked,
    dispatch_rmsnorm_backward_checked, dispatch_rope_backward_checked,
    dispatch_silu_backward_checked, dispatch_softmax_backward_checked,
    dispatch_sub_backward_checked, dispatch_sum_backward_checked, dispatch_view_backward_checked,
};
use mll_backend_cpu::ffi::{
    MLL_E_ALIAS, MLL_E_ALIAS_PHYS, MLL_E_ARG, MLL_E_INDEX, MLL_E_INTERNAL, MLL_E_INVARIANT,
    MLL_E_PAGE, MLL_E_SHAPE, MLL_E_UNSUPPORTED, MllTensor,
};
use mll_backend_cpu::status_map::map_kernel_status;
use mll_core::plan::{DeviceMemory, KernelPath, MemoryQuery, QueryError, RegionBlocks};
use std::cell::Cell;
use std::ffi::c_void;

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

#[test]
fn open_session_queries_once_before_reserve_and_skips_reserve_on_shortage() {
    // Cổng BLAS đứng trước query: máy test chưa init thì không query, không reserve.
    let backend = FakeBackend::rich();
    let mut reserved = false;
    let gated = open_session(&backend, &blocks(), 0, || {
        reserved = true;
        Ok(())
    });
    match require_blas_ready() {
        Ok(()) => {
            gated.expect("đủ tài nguyên phải mở được");
            assert_eq!(backend.calls.get(), 1);
            assert!(reserved);
        }
        Err(DispatchError::InitNotReady { .. }) => {
            assert!(matches!(gated, Err(DispatchError::InitNotReady { .. })));
            assert_eq!(backend.calls.get(), 0, "chưa init thì chưa được query");
            assert!(!reserved);
            return;
        }
        Err(other) => panic!("cổng lạ: {other:?}"),
    }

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

#[test]
fn status_map_matches_c4_table() {
    let cases = [
        (1, "ICE-0510"),
        (2, "ICE-0511"),
        (3, "ICE-0512"),
        (5, "ICE-0513"),
        (8, "ICE-0514"),
        (4, "X-0231"),
        (6, "D-0401"),
        (7, "X-0240"),
        (11, "X-0230"),
    ];
    for (status, code) in cases {
        let mapped = map_kernel_status(status).expect("phải có ánh xạ");
        assert_eq!(
            mapped.diagnostic.code().to_string(),
            code,
            "status {status}"
        );
    }
    assert!(map_kernel_status(0).is_none(), "MLL_OK không ánh xạ");
    // N-0041/X-0241/X-0242 đã cấp ở codes.rs — ba mã này không
    // còn rơi về None/UnmappedStatus.
    assert_eq!(
        map_kernel_status(MLL_E_UNSUPPORTED)
            .expect("unsupported phải có ánh xạ N-0041")
            .diagnostic
            .code()
            .to_string(),
        "N-0041"
    );
    assert_eq!(
        map_kernel_status(MLL_E_INVARIANT)
            .expect("invariant phải có ánh xạ X-0241")
            .diagnostic
            .code()
            .to_string(),
        "X-0241"
    );
    assert_eq!(
        map_kernel_status(MLL_E_INTERNAL)
            .expect("internal phải có ánh xạ X-0242")
            .diagnostic
            .code()
            .to_string(),
        "X-0242"
    );
    assert!(
        !map_kernel_status(MLL_E_UNSUPPORTED).unwrap().stops_session,
        "unsupported không dừng session"
    );
    assert!(
        map_kernel_status(MLL_E_INVARIANT).unwrap().stops_session
            && map_kernel_status(MLL_E_INTERNAL).unwrap().stops_session,
        "invariant/internal dừng session"
    );
    assert!(map_kernel_status(999).is_none(), "mã lạ ngoài bảng");
    assert!(map_kernel_status(MLL_E_ALIAS_PHYS).unwrap().stops_session);
    assert!(map_kernel_status(MLL_E_PAGE).unwrap().stops_session);
    for status in [1, 2, 3, 5, 8, 4, 6] {
        assert!(
            !map_kernel_status(status).unwrap().stops_session,
            "status {status} không dừng session"
        );
    }
}

#[test]
fn scalar_out_of_range_is_rejected_before_kernel() {
    // Scalar kiểm theo dtype của chính tensor đích, không còn mã tự do.
    let mut sink = [1.0f32];
    let shape = [1, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let mut target = |dtype| tensor(sink.as_mut_ptr() as *mut c_void, dtype, shape, stride, 1);
    assert!(check_scalar_for_tensor(1.0, &target(2)).is_ok());
    assert!(matches!(
        check_scalar_for_tensor(f64::from(f32::MAX) * 2.0, &target(2)),
        Err(DispatchError::ScalarOutOfRange { .. })
    ));
    assert!(matches!(
        check_scalar_for_tensor(f64::from(f32::MAX) * 2.0, &target(3)),
        Err(DispatchError::ScalarOutOfRange { .. })
    ));
    // F64 nhận mọi giá trị; inf/NaN hợp lệ ở miền kernel.
    assert!(check_scalar_for_tensor(f64::from(f32::MAX) * 2.0, &target(1)).is_ok());
    assert!(check_scalar_for_tensor(f64::INFINITY, &target(2)).is_ok());
    assert!(check_scalar_for_tensor(f64::NAN, &target(2)).is_ok());

    // Qua đường dispatch_scale_checked: lỗi scalar tới trước kernel (chưa init BLAS cũng vậy).
    let mut x = [1.0f32];
    let mut out = [0.0f32];
    let tx = tensor(x.as_mut_ptr() as *mut c_void, 2, shape, stride, 1);
    let to = tensor(out.as_mut_ptr() as *mut c_void, 2, shape, stride, 1);
    let err = unsafe {
        dispatch_scale_checked(
            &to,
            &tx,
            f64::from(f32::MAX) * 2.0,
            KernelPath::Ref,
            &[],
            std::ptr::null_mut(),
            0,
        )
    }
    .expect_err("scalar ngoài miền phải bị chặn trước kernel");
    assert!(matches!(err, DispatchError::ScalarOutOfRange { .. }));
    assert_eq!(out, [0.0], "kernel không được chạy");
}

#[test]
fn descriptor_inside_arena_is_rejected() {
    // Struct descriptor nằm trong arena phải bị Err, kể cả descriptor hỏng.
    let mut backing = [0u8; 4096];
    let arena_base = backing.as_mut_ptr() as usize;
    let arena_len = 4096usize;
    // Descriptor hỏng cấu trúc (ndim 99) phải bị từ chối, không qua lặng.
    let broken = tensor(
        backing.as_mut_ptr() as *mut c_void,
        2,
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        99,
    );
    assert!(matches!(
        descriptor_outside_arena(&broken, &[(arena_base, arena_len)]),
        Err(DispatchError::DescriptorInsideArena { .. })
    ));
    // Descriptor thật dựng trong arena: ghi nó vào backing rồi lấy tham chiếu vào trong.
    let desc_value = tensor(
        backing.as_mut_ptr() as *mut c_void,
        2,
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        1,
    );
    let slot = (arena_base + 128) as *mut MllTensor;
    unsafe { slot.write(desc_value) };
    let inside_ref = unsafe { &*slot };
    assert!(matches!(
        descriptor_outside_arena(inside_ref, &[(arena_base, arena_len)]),
        Err(DispatchError::DescriptorInsideArena { .. })
    ));
    // Descriptor trên stack (ngoài arena) phải qua.
    let outside = tensor(
        backing.as_mut_ptr() as *mut c_void,
        2,
        [1, 0, 0, 0, 0, 0, 0, 0],
        [1, 0, 0, 0, 0, 0, 0, 0],
        1,
    );
    assert!(descriptor_outside_arena(&outside, &[(arena_base, arena_len)]).is_ok());
}

#[test]
fn matmul_gate_follows_blas_state() {
    // Trên máy test, blas_init có thể chưa chạy: dispatcher phải từ chối bằng
    // đường cổng BLAS mà không gọi kernel. Nếu đã Ok thì matmul thật phải qua.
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
    match require_blas_ready() {
        Ok(()) => {
            unsafe { dispatch_matmul_checked(&to, &ta, &tb, &[], std::ptr::null_mut(), 0) }
                .expect("BLAS sẵn sàng thì matmul qua");
            assert_eq!(out, [19.0, 22.0, 43.0, 50.0]);
        }
        Err(DispatchError::InitNotReady { .. }) => {
            let err =
                unsafe { dispatch_matmul_checked(&to, &ta, &tb, &[], std::ptr::null_mut(), 0) }
                    .expect_err("chưa init thì cổng phải chặn");
            assert!(matches!(err, DispatchError::InitNotReady { .. }));
            assert_eq!(out, [0.0; 4]);
        }
        Err(other) => panic!("cổng BLAS trả lỗi lạ: {other:?}"),
    }
}

#[test]
fn paged_pool_alias_blocks_kernel_call() {
    // Cả out và in đều trong pool, cùng byte vật lý qua double-mmap -> chặn trước kernel.
    use mll_backend_cpu::paged_pool::{Operand, PoolError, PoolMemory, Role};
    let mut pool = match PoolMemory::create(4096) {
        Ok(pool) => pool,
        // Lỗi tạo pool là lỗi thật của môi trường chạy test, không được bỏ qua lặng lẽ.
        Err(err) => panic!(
            "PoolMemory::create(4096) phải Ok để chạy ca alias, mã {}: {err:?}",
            err.code().as_str()
        ),
    };
    // Lấy địa chỉ view đầu trước khi map mutable (View không còn Copy):
    // borrow của views()[0] không được sống qua map_view.
    // SAFETY: pool còn sống; địa chỉ chỉ dùng để dựng descriptor cho check_call ngay sau.
    let first_addr = unsafe { pool.views()[0].as_mut_ptr() } as usize;
    let second = pool.map_view(0, 4096).expect("map view hai");
    let shape = [4, 0, 0, 0, 0, 0, 0, 0];
    let stride = [1, 0, 0, 0, 0, 0, 0, 0];
    let out_desc = tensor(first_addr as *mut c_void, 2, shape, stride, 1);
    let in_desc = tensor(
        unsafe { second.as_mut_ptr() } as *mut c_void,
        2,
        shape,
        stride,
        1,
    );
    let mut called = false;
    let err = dispatch_paged_with_pool(
        &pool,
        &[
            Operand {
                role: Role::Out,
                desc: &out_desc,
            },
            Operand {
                role: Role::In,
                desc: &in_desc,
            },
        ],
        std::ptr::null(),
        0,
        || {
            called = true;
            0
        },
    )
    .expect_err("alias vật lý phải bị chặn trước kernel");
    assert!(!called, "kernel không được chạy khi pool báo alias");
    assert!(
        matches!(err, DispatchError::Pool(PoolError::Overlap { .. })),
        "{err:?}"
    );
}
#[test]
fn forbidden_pool_range_blocks_matmul_wrapper() {
    // Descriptor ghi vào trong pool phải bị wrapper từ chối trước cổng BLAS.
    let mut backing = [0u8; 4096];
    let pool_base = backing.as_mut_ptr() as usize;
    let desc_value = tensor(
        backing.as_mut_ptr() as *mut c_void,
        2,
        [2, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let slot = (pool_base + 256) as *mut MllTensor;
    unsafe { slot.write(desc_value) };
    let inside_ref = unsafe { &*slot };
    let other = tensor(
        backing.as_mut_ptr() as *mut c_void,
        2,
        [2, 2, 0, 0, 0, 0, 0, 0],
        [2, 1, 0, 0, 0, 0, 0, 0],
        2,
    );
    let err = unsafe {
        dispatch_matmul_checked(
            inside_ref,
            &other,
            &other,
            &[(pool_base, 4096)],
            std::ptr::null_mut(),
            0,
        )
    }
    .expect_err("descriptor trong pool phải bị chặn trước cổng BLAS/kernel");
    assert!(matches!(err, DispatchError::DescriptorInsideArena { .. }));
}

// ---------------------------------------------------------------------------
// Wrapper backward `dispatch_*_backward_checked`.
// Mọi descriptor trỏ vào Vec sống suốt lời gọi; workspace lấy qua hàm
// `_workspace` tương ứng (wrapper tự query) trên buffer căn 64 do
// `g6_ws` cấp. Giá trị kỳ vọng tính naive bằng f64 trong Rust theo công
// thức của header backward từng op.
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

fn g6_f64_strided(buf: &mut [f64], shape: &[i64], stride: &[i64]) -> MllTensor {
    tensor(
        buf.as_mut_ptr() as *mut c_void,
        1,
        g6_pad(shape),
        g6_pad(stride),
        shape.len() as i32,
    )
}

fn g6_i64(buf: &mut [i64], shape: &[i64]) -> MllTensor {
    tensor(
        buf.as_mut_ptr() as *mut c_void,
        5,
        g6_pad(shape),
        g6_contig(shape),
        shape.len() as i32,
    )
}

fn g6_bool(buf: &mut [u8], shape: &[i64]) -> MllTensor {
    tensor(
        buf.as_mut_ptr() as *mut c_void,
        8,
        g6_pad(shape),
        g6_contig(shape),
        shape.len() as i32,
    )
}

fn g6_scalar_f64(buf: &mut [f64]) -> MllTensor {
    tensor(buf.as_mut_ptr() as *mut c_void, 1, [0; 8], [0; 8], 0)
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

/// Gradient tham chiếu `(dA, dB)` tính từ `(a, b, g)`.
type BinaryGradRef = fn(&[f64; 4], &[f64; 4], &[f64; 4]) -> (Vec<f64>, Vec<f64>);

/// Chữ ký chung của các `dispatch_{add,sub,mul,div}_backward_checked`.
type BinaryBackwardChecked = unsafe fn(
    &MllTensor,
    &MllTensor,
    &MllTensor,
    &MllTensor,
    &MllTensor,
    &[(usize, usize)],
    *mut c_void,
    usize,
) -> Result<(), DispatchError>;

#[test]
fn backward_binary_checked_values_and_alias_refusal() {
    let shape = [2i64, 2];
    let a_vals = [1.0, 2.0, 3.0, 4.0];
    let b_vals = [2.0, 0.5, 1.0, 2.0];
    let g_vals = [1.0, -1.0, 0.5, 2.0];
    let cases: [(BinaryGradRef, BinaryBackwardChecked); 4] = [
        (
            |_a, _b, g| (g.to_vec(), g.to_vec()),
            dispatch_add_backward_checked,
        ),
        (
            |_a, _b, g| (g.to_vec(), g.iter().map(|v| -v).collect()),
            dispatch_sub_backward_checked,
        ),
        (
            |a, b, g| {
                (
                    (0..4).map(|i| g[i] * b[i]).collect(),
                    (0..4).map(|i| g[i] * a[i]).collect(),
                )
            },
            dispatch_mul_backward_checked,
        ),
        (
            |a, b, g| {
                (
                    (0..4).map(|i| g[i] / b[i]).collect(),
                    (0..4).map(|i| g[i] * (-a[i] / (b[i] * b[i]))).collect(),
                )
            },
            dispatch_div_backward_checked,
        ),
    ];
    for (expected_fn, call) in cases {
        let mut ga = [0.0f64; 4];
        let mut gb = [0.0f64; 4];
        let mut a = a_vals;
        let mut b = b_vals;
        let mut g = g_vals;
        let (_keep, ws, ws_len) = g6_ws();
        let dga = g6_f64(&mut ga, &shape);
        let dgb = g6_f64(&mut gb, &shape);
        let dg = g6_f64(&mut g, &shape);
        let da = g6_f64(&mut a, &shape);
        let db = g6_f64(&mut b, &shape);
        // SAFETY: mọi buffer sống tới hết vòng lặp; ws căn 64 đủ lớn.
        let res = unsafe { call(&dga, &dgb, &dg, &da, &db, &[], ws, ws_len) };
        res.expect("binary backward cùng shape phải Ok");
        let (ea, eb) = expected_fn(&a_vals, &b_vals, &g_vals);
        g6_close(&ga, &ea);
        g6_close(&gb, &eb);
    }
    // Alias có chủ đích: grad_a dùng chung buffer với a -> MLL_E_ALIAS (4),
    // kernel không ghi.
    let mut shared = [1.0f64; 4];
    let mut gb = [0.0f64; 4];
    let mut b = b_vals;
    let mut g = g_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dga = g6_f64(&mut shared, &shape);
    let da = g6_f64(&mut shared, &shape);
    let dgb = g6_f64(&mut gb, &shape);
    let dg = g6_f64(&mut g, &shape);
    let db = g6_f64(&mut b, &shape);
    // SAFETY: như trên; ca alias được thiết kế để kernel từ chối trước ghi.
    let err = unsafe { dispatch_add_backward_checked(&dga, &dgb, &dg, &da, &db, &[], ws, ws_len) }
        .expect_err("grad_a giao a phải bị từ chối");
    assert!(
        matches!(err, DispatchError::KernelStatus { status, .. } if status == MLL_E_ALIAS),
        "kỳ vọng MLL_E_ALIAS qua KernelStatus, được {err:?}"
    );
    assert_eq!(shared, [1.0; 4], "kernel lỗi trước ghi: a không đổi");
}

#[test]
fn backward_silu_checked_values() {
    let shape = [3i64];
    let x_vals = [-1.5f64, 0.0, 2.0];
    let g_vals = [1.0f64, 2.0, -0.5];
    let mut gx = [0.0f64; 3];
    let mut go = g_vals;
    let mut x = x_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dgx = g6_f64(&mut gx, &shape);
    let dgo = g6_f64(&mut go, &shape);
    let dx = g6_f64(&mut x, &shape);
    // SAFETY: buffer sống suốt lời gọi; ws trả 0 theo header silu_bwd.
    let res = unsafe { dispatch_silu_backward_checked(&dgx, &dgo, &dx, &[], ws, ws_len) };
    res.expect("silu backward phải Ok");
    let expected: Vec<f64> = (0..3)
        .map(|i| {
            let t = (-x_vals[i]).exp();
            let sigma = 1.0 / (1.0 + t);
            let deriv = sigma * (1.0 + x_vals[i] * (1.0 - sigma));
            g_vals[i] * deriv
        })
        .collect();
    g6_close(&gx, &expected);
}

#[test]
fn backward_gelu_checked_values() {
    // Điểm đặc biệt của công thức header (deriv = 0.5*(1+erf(x/sqrt(2)))
    // + x*coef*exp(-x^2/2)): x=0 cho 0.5 đúng; x=±10 erf bão hoà ±1 và
    // số hạng exp dưới tràn (deriv ~1 và ~0 tới 1e-21). Rust std không có
    // erf nên ca giá trị dùng các điểm này, vẫn đối chiếu đúng công thức.
    let shape = [3i64];
    let x_vals = [0.0f64, 10.0, -10.0];
    let g_vals = [2.0f64, 2.0, 2.0];
    let mut gx = [0.0f64; 3];
    let mut go = g_vals;
    let mut x = x_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dgx = g6_f64(&mut gx, &shape);
    let dgo = g6_f64(&mut go, &shape);
    let dx = g6_f64(&mut x, &shape);
    // SAFETY: như silu; ws trả 0 theo header gelu_bwd.
    let res = unsafe { dispatch_gelu_backward_checked(&dgx, &dgo, &dx, &[], ws, ws_len) };
    res.expect("gelu backward phải Ok");
    g6_close(&gx, &[1.0, 2.0, 0.0]);
}

#[test]
fn backward_softmax_checked_values_and_shape_refusal() {
    let shape = [2i64, 3];
    let x_vals = [1.0, 2.0, 3.0, -1.0, 0.5, 0.0];
    let g_vals = [0.5, -1.0, 2.0, 1.0, 0.0, -0.25];
    let mut gx = [0.0f64; 6];
    let mut go = g_vals;
    let mut x = x_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dgx = g6_f64(&mut gx, &shape);
    let dgo = g6_f64(&mut go, &shape);
    let dx = g6_f64(&mut x, &shape);
    // SAFETY: buffer sống suốt lời gọi.
    let res = unsafe { dispatch_softmax_backward_checked(&dgx, &dgo, &dx, &[], ws, ws_len) };
    res.expect("softmax backward phải Ok");
    let mut expected = [0.0f64; 6];
    for r in 0..2 {
        let row = &x_vals[r * 3..r * 3 + 3];
        let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = row.iter().map(|v| (v - m).exp()).collect();
        let s: f64 = e.iter().sum();
        let y: Vec<f64> = e.iter().map(|v| v / s).collect();
        let grow = &g_vals[r * 3..r * 3 + 3];
        let dot: f64 = (0..3).map(|j| grow[j] * y[j]).sum();
        for j in 0..3 {
            expected[r * 3 + j] = y[j] * (grow[j] - dot);
        }
    }
    g6_close(&gx, &expected);
    // Shape có chủ đích: grad_x [2,4] khác x [2,3] -> MLL_E_SHAPE (2).
    let mut wrong = [0.0f64; 8];
    let dwrong = g6_f64(&mut wrong, &[2, 4]);
    // SAFETY: descriptor sai shape nhưng buffer đủ 8 phần tử; kernel từ
    // chối ở bước shape trước khi đọc data.
    let err = unsafe { dispatch_softmax_backward_checked(&dwrong, &dgo, &dx, &[], ws, ws_len) }
        .expect_err("grad_x sai shape phải bị từ chối");
    assert!(
        matches!(err, DispatchError::KernelStatus { status, .. } if status == MLL_E_SHAPE),
        "kỳ vọng MLL_E_SHAPE qua KernelStatus, được {err:?}"
    );
}

#[test]
fn backward_cross_entropy_checked_values() {
    let shape = [2i64, 3];
    let logits_vals = [2.0, 0.0, -1.0, 0.5, 1.5, -0.5];
    let target_vals = [0i64, 2];
    let mut gl = [0.0f64; 6];
    let mut go_scalar = [1.5f64];
    let mut logits = logits_vals;
    let mut target = target_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dgl = g6_f64(&mut gl, &shape);
    let dgo = g6_scalar_f64(&mut go_scalar);
    let dl = g6_f64(&mut logits, &shape);
    let dt = g6_i64(&mut target, &[2]);
    // SAFETY: buffer sống suốt lời gọi; ws trả 0 theo header.
    let res =
        unsafe { dispatch_cross_entropy_backward_checked(&dgl, &dgo, &dl, &dt, &[], ws, ws_len) };
    res.expect("cross_entropy backward phải Ok");
    let mut expected = [0.0f64; 6];
    for r in 0..2 {
        let row = &logits_vals[r * 3..r * 3 + 3];
        let m = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = row.iter().map(|v| (v - m).exp()).collect();
        let s: f64 = e.iter().sum();
        for j in 0..3 {
            let p = e[j] / s;
            let diff = p - if target_vals[r] == j as i64 { 1.0 } else { 0.0 };
            expected[r * 3 + j] = (1.5 * diff) * (1.0 / 2.0);
        }
    }
    g6_close(&gl, &expected);
}

#[test]
fn backward_embedding_checked_values_and_index_refusal() {
    let weight_vals = [10.0, 11.0, 20.0, 21.0, 30.0, 31.0]; // [3,2]
    let idx_vals = [0i64, 2, 2, 1]; // [2,2]
    let g_vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]; // [2,2,2]
    let mut gw = [0.0f64; 6];
    let mut go = g_vals;
    let mut idx = idx_vals;
    let mut w = weight_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dgw = g6_f64(&mut gw, &[3, 2]);
    let dgo = g6_f64(&mut go, &[2, 2, 2]);
    let didx = g6_i64(&mut idx, &[2, 2]);
    let dw = g6_f64(&mut w, &[3, 2]);
    // SAFETY: buffer sống suốt lời gọi; ws là accumulator theo numel(weight).
    let res =
        unsafe { dispatch_embedding_backward_checked(&dgw, &dgo, &didx, &dw, &[], ws, ws_len) };
    res.expect("embedding backward phải Ok");
    // Hàng 0: g[0,0]; hàng 1: g[0,1]; hàng 2: g[1,0]+g[1,1].
    g6_close(&gw, &[1.0, 2.0, 7.0, 8.0, 3.0 + 5.0, 4.0 + 6.0]);
    // Index có chủ đích: idx = 3 ngoài [0,3) -> MLL_E_INDEX (6), không ghi.
    let mut gw2 = [9.0f64; 6];
    let mut bad_idx = [0i64, 3, 2, 1];
    let dgw2 = g6_f64(&mut gw2, &[3, 2]);
    let dbad = g6_i64(&mut bad_idx, &[2, 2]);
    // SAFETY: như trên; kernel quét idx trước ghi và từ chối.
    let err =
        unsafe { dispatch_embedding_backward_checked(&dgw2, &dgo, &dbad, &dw, &[], ws, ws_len) }
            .expect_err("idx ngoài miền phải bị từ chối");
    assert!(
        matches!(err, DispatchError::KernelStatus { status, .. } if status == MLL_E_INDEX),
        "kỳ vọng MLL_E_INDEX qua KernelStatus, được {err:?}"
    );
    assert_eq!(gw2, [9.0; 6], "lỗi index trước ghi: grad_weight không đổi");
}

#[test]
fn backward_reduce_checked_values() {
    let x_vals = [1.0f64, 5.0, 5.0];
    let shape1 = [3i64];
    for (which, expected) in [
        ("sum", [2.0, 2.0, 2.0]),
        ("mean", [2.0 / 3.0, 2.0 / 3.0, 2.0 / 3.0]),
        ("max", [0.0, 1.0, 1.0]),
    ] {
        let mut gx = [0.0f64; 3];
        let mut go = [2.0f64];
        let mut x = x_vals;
        let (_keep, ws, ws_len) = g6_ws();
        let dgx = g6_f64(&mut gx, &shape1);
        let dgo = g6_scalar_f64(&mut go);
        let dx = g6_f64(&mut x, &shape1);
        // SAFETY: buffer sống suốt vòng; ws trả 0 theo header reduce_bwd.
        let res = unsafe {
            match which {
                "sum" => dispatch_sum_backward_checked(&dgx, &dgo, &dx, &[], ws, ws_len),
                "mean" => dispatch_mean_backward_checked(&dgx, &dgo, &dx, &[], ws, ws_len),
                _ => dispatch_max_backward_checked(&dgx, &dgo, &dx, &[], ws, ws_len),
            }
        };
        res.expect("reduce backward phải Ok");
        g6_close(&gx, &expected);
    }
}

#[test]
fn backward_rmsnorm_checked_values_and_eps_gate() {
    let shape = [2i64, 3];
    let x_vals = [1.0, 2.0, 3.0, -1.0, 0.5, 2.0];
    let w_vals = [1.0, 2.0, -0.5];
    let g_vals = [0.5, 1.0, -1.0, 2.0, 0.0, 1.0];
    let eps = 1e-6f64;
    let mut gx = [0.0f64; 6];
    let mut gw = [0.0f64; 3];
    let mut go = g_vals;
    let mut x = x_vals;
    let mut w = w_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dgx = g6_f64(&mut gx, &shape);
    let dgw = g6_f64(&mut gw, &[3]);
    let dgo = g6_f64(&mut go, &shape);
    let dx = g6_f64(&mut x, &shape);
    let dw = g6_f64(&mut w, &[3]);
    // SAFETY: buffer sống suốt lời gọi; ws là accumulator grad_weight.
    let res = unsafe {
        dispatch_rmsnorm_backward_checked(&dgx, &dgw, &dgo, &dx, &dw, eps, &[], ws, ws_len)
    };
    res.expect("rmsnorm backward phải Ok");
    let mut egx = [0.0f64; 6];
    let mut egw = [0.0f64; 3];
    for r in 0..2 {
        let row = &x_vals[r * 3..r * 3 + 3];
        let grow = &g_vals[r * 3..r * 3 + 3];
        let mean_sq: f64 = row.iter().map(|v| v * v).sum::<f64>() / 3.0;
        let t = (mean_sq + eps).sqrt();
        let rr = 1.0 / t;
        let xn: Vec<f64> = row.iter().map(|v| v * rr).collect();
        let c: f64 = (0..3).map(|j| grow[j] * w_vals[j] * xn[j]).sum::<f64>() / 3.0;
        for j in 0..3 {
            egx[r * 3 + j] = rr * (grow[j] * w_vals[j] - xn[j] * c);
            egw[j] += grow[j] * xn[j];
        }
    }
    g6_close(&gx, &egx);
    g6_close(&gw, &egw);
    // Cổng eps vô điều kiện: NaN bị dispatcher chặn trước kernel.
    // SAFETY: như trên; ca này dừng ở cổng finite nên không gọi kernel.
    let err = unsafe {
        dispatch_rmsnorm_backward_checked(&dgx, &dgw, &dgo, &dx, &dw, f64::NAN, &[], ws, ws_len)
    }
    .expect_err("eps NaN phải bị cổng finite chặn");
    assert!(
        matches!(err, DispatchError::ScalarOutOfRange { .. }),
        "kỳ vọng ScalarOutOfRange, được {err:?}"
    );
    // eps âm: cổng finite/độ lớn qua (f64), kernel trả MLL_E_ARG (8).
    // SAFETY: như trên.
    let err = unsafe {
        dispatch_rmsnorm_backward_checked(&dgx, &dgw, &dgo, &dx, &dw, -1.0, &[], ws, ws_len)
    }
    .expect_err("eps âm kernel phải từ chối");
    assert!(
        matches!(err, DispatchError::KernelStatus { status, .. } if status == MLL_E_ARG),
        "kỳ vọng MLL_E_ARG qua KernelStatus, được {err:?}"
    );
}

#[test]
fn backward_layernorm_checked_values() {
    let shape = [2i64, 3];
    let x_vals = [1.0, 2.0, 3.0, -1.0, 0.5, 2.0];
    let w_vals = [1.0, 2.0, -0.5];
    let b_vals = [0.25, -1.0, 3.0];
    let g_vals = [0.5, 1.0, -1.0, 2.0, 0.0, 1.0];
    let eps = 1e-5f64;
    let mut gx = [0.0f64; 6];
    let mut gw = [0.0f64; 3];
    let mut gbias = [0.0f64; 3];
    let mut go = g_vals;
    let mut x = x_vals;
    let mut w = w_vals;
    let mut b = b_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dgx = g6_f64(&mut gx, &shape);
    let dgw = g6_f64(&mut gw, &[3]);
    let dgb = g6_f64(&mut gbias, &[3]);
    let dgo = g6_f64(&mut go, &shape);
    let dx = g6_f64(&mut x, &shape);
    let dw = g6_f64(&mut w, &[3]);
    let db = g6_f64(&mut b, &[3]);
    // SAFETY: buffer sống suốt lời gọi; ws gồm hai accumulator [D].
    let res = unsafe {
        dispatch_layernorm_backward_checked(
            &dgx,
            &dgw,
            &dgb,
            &dgo,
            &dx,
            &dw,
            &db,
            eps,
            &[],
            ws,
            ws_len,
        )
    };
    res.expect("layernorm backward phải Ok");
    let mut egx = [0.0f64; 6];
    let mut egw = [0.0f64; 3];
    let mut egb = [0.0f64; 3];
    for r in 0..2 {
        let row = &x_vals[r * 3..r * 3 + 3];
        let grow = &g_vals[r * 3..r * 3 + 3];
        let mu: f64 = row.iter().sum::<f64>() / 3.0;
        let var: f64 = row.iter().map(|v| (v - mu) * (v - mu)).sum::<f64>() / 3.0;
        let rr = 1.0 / (var + eps).sqrt();
        let xn: Vec<f64> = row.iter().map(|v| (v - mu) * rr).collect();
        let c1: f64 = (0..3).map(|j| grow[j] * w_vals[j]).sum::<f64>() / 3.0;
        let c2: f64 = (0..3).map(|j| grow[j] * w_vals[j] * xn[j]).sum::<f64>() / 3.0;
        for j in 0..3 {
            egx[r * 3 + j] = rr * (grow[j] * w_vals[j] - c1 - xn[j] * c2);
            egw[j] += grow[j] * xn[j];
            egb[j] += grow[j];
        }
    }
    g6_close(&gx, &egx);
    g6_close(&gw, &egw);
    g6_close(&gbias, &egb);
}

#[test]
fn backward_masked_fill_checked_values() {
    let shape = [2i64, 2];
    let x_vals = [1.0, 2.0, 3.0, 4.0];
    let g_vals = [10.0, 20.0, 30.0, 40.0];
    let mask_vals = [1u8, 0, 0, 1];
    let mut gx = [0.0f64; 4];
    let mut go = g_vals;
    let mut x = x_vals;
    let mut mask = mask_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dgx = g6_f64(&mut gx, &shape);
    let dgo = g6_f64(&mut go, &shape);
    let dx = g6_f64(&mut x, &shape);
    let dm = g6_bool(&mut mask, &shape);
    // SAFETY: buffer sống suốt lời gọi; ws trả 0 theo header.
    let res =
        unsafe { dispatch_masked_fill_backward_checked(&dgx, &dgo, &dx, &dm, &[], ws, ws_len) };
    res.expect("masked_fill backward phải Ok");
    g6_close(&gx, &[0.0, 20.0, 30.0, 0.0]);
}

#[test]
fn backward_rope_checked_values() {
    let shape = [2i64, 4];
    let x_vals = [1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -2.0];
    let g_vals = [0.5, 1.0, -1.0, 2.0, 1.0, -0.5, 0.25, 1.5];
    let cos_vals = [1.0, 0.0, 0.5, -0.5];
    let sin_vals = [0.0, 1.0, 0.5, 0.5];
    let mut gx = [0.0f64; 8];
    let mut go = g_vals;
    let mut x = x_vals;
    let mut cos = cos_vals;
    let mut sin = sin_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dgx = g6_f64(&mut gx, &shape);
    let dgo = g6_f64(&mut go, &shape);
    let dx = g6_f64(&mut x, &shape);
    let dcos = g6_f64(&mut cos, &[2, 2]);
    let dsin = g6_f64(&mut sin, &[2, 2]);
    // SAFETY: buffer sống suốt lời gọi; ws trả 0 theo header rope_bwd.
    let res =
        unsafe { dispatch_rope_backward_checked(&dgx, &dgo, &dx, &dcos, &dsin, &[], ws, ws_len) };
    res.expect("rope backward phải Ok");
    let mut expected = [0.0f64; 8];
    for r in 0..2 {
        for i in 0..2 {
            let (g1, g2) = (g_vals[r * 4 + i], g_vals[r * 4 + i + 2]);
            let (c, s) = (cos_vals[r * 2 + i], sin_vals[r * 2 + i]);
            expected[r * 4 + i] = g1 * c + g2 * s;
            expected[r * 4 + i + 2] = g2 * c - g1 * s;
        }
    }
    g6_close(&gx, &expected);
}

#[test]
fn backward_view_checked_values() {
    // x [2,3] hàng-chính; view_y là transpose [3,2] stride [1,3] trên cùng
    // buffer với x (đúng tiền điều kiện của header view_bwd).
    let mut x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let go_vals = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]; // [3,2]
    let mut gx = [0.0f64; 6];
    let mut go = go_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dgx = g6_f64(&mut gx, &[2, 3]);
    let dgo = g6_f64(&mut go, &[3, 2]);
    let dvy = g6_f64_strided(&mut x, &[3, 2], &[1, 3]);
    let dx = g6_f64(&mut x, &[2, 3]);
    // SAFETY: x/go/gx sống suốt lời gọi; view_y dùng cùng buffer với x.
    let res = unsafe { dispatch_view_backward_checked(&dgx, &dgo, &dvy, &dx, &[], ws, ws_len) };
    res.expect("view backward (transpose) phải Ok");
    // grad_x[i,j] = grad_out[j,i]
    g6_close(&gx, &[10.0, 30.0, 50.0, 20.0, 40.0, 60.0]);
}

#[test]
fn backward_dense_attention_checked_values_and_scale_gate() {
    let shape = [2i64, 2]; // L = S = D = 2, không batch
    let q_vals = [1.0, 0.0, 0.0, 1.0];
    let k_vals = [1.0, 1.0, -1.0, 0.5];
    let v_vals = [2.0, 0.0, 1.0, -1.0];
    let g_vals = [0.5, -1.0, 1.0, 2.0];
    let scale = 0.5f64;
    let mut gq = [0.0f64; 4];
    let mut gk = [0.0f64; 4];
    let mut gv = [0.0f64; 4];
    let mut go = g_vals;
    let mut q = q_vals;
    let mut k = k_vals;
    let mut v = v_vals;
    let (_keep, ws, ws_len) = g6_ws();
    let dgq = g6_f64(&mut gq, &shape);
    let dgk = g6_f64(&mut gk, &shape);
    let dgv = g6_f64(&mut gv, &shape);
    let dgo = g6_f64(&mut go, &shape);
    let dq = g6_f64(&mut q, &shape);
    let dk = g6_f64(&mut k, &shape);
    let dv = g6_f64(&mut v, &shape);
    // SAFETY: buffer sống suốt lời gọi; ws gồm accumulator + cache hàng.
    let res = unsafe {
        dispatch_dense_attention_backward_checked(
            &dgq,
            &dgk,
            &dgv,
            &dgo,
            &dq,
            &dk,
            &dv,
            scale,
            0,
            &[],
            ws,
            ws_len,
        )
    };
    res.expect("dense_attention backward phải Ok");
    let mut eq = [0.0f64; 4];
    let mut ek = [0.0f64; 4];
    let mut ev = [0.0f64; 4];
    for i in 0..2 {
        // Thứ tự phép của header: s_j = scale * <q,k>.
        let s: Vec<f64> = (0..2)
            .map(|j| {
                scale * (q_vals[i * 2] * k_vals[j * 2] + q_vals[i * 2 + 1] * k_vals[j * 2 + 1])
            })
            .collect();
        let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
        let sum: f64 = e.iter().sum();
        let p: Vec<f64> = e.iter().map(|x| x / sum).collect();
        let out: Vec<f64> = (0..2)
            .map(|d| p[0] * v_vals[d] + p[1] * v_vals[2 + d])
            .collect();
        let delta: f64 = (0..2).map(|d| g_vals[i * 2 + d] * out[d]).sum();
        let mut ds = [0.0f64; 2];
        for j in 0..2 {
            let dv_dot: f64 = (0..2).map(|d| g_vals[i * 2 + d] * v_vals[j * 2 + d]).sum();
            ds[j] = p[j] * (dv_dot - delta);
        }
        for j in 0..2 {
            for d in 0..2 {
                ev[j * 2 + d] += p[j] * g_vals[i * 2 + d];
                ek[j * 2 + d] += ds[j] * scale * q_vals[i * 2 + d];
            }
        }
        for d in 0..2 {
            eq[i * 2 + d] = (0..2).map(|j| ds[j] * scale * k_vals[j * 2 + d]).sum();
        }
    }
    g6_close(&gq, &eq);
    g6_close(&gk, &ek);
    g6_close(&gv, &ev);
    // Cổng scale vô điều kiện: dtype f32, scale hữu hạn > FLT_MAX bị
    // dispatcher chặn (y hệt forward). Buffer f32 chỉ dựng descriptor;
    // ca này dừng ở cổng trước kernel.
    let mut fq = [0.0f32; 4];
    let mut fk = [0.0f32; 4];
    let mut fv = [0.0f32; 4];
    let mut fg = [0.0f32; 4];
    let mut fo = [0.0f32; 4];
    let fdesc = |b: &mut [f32]| {
        tensor(
            b.as_mut_ptr() as *mut c_void,
            2,
            g6_pad(&shape),
            g6_contig(&shape),
            2,
        )
    };
    let dfq = fdesc(&mut fq);
    let dfk = fdesc(&mut fk);
    let dfv = fdesc(&mut fv);
    let dfgq = fdesc(&mut fg);
    let dfo = fdesc(&mut fo);
    // SAFETY: descriptor f32 hợp lệ cấu trúc; cổng scalar từ chối trước kernel.
    let err = unsafe {
        dispatch_dense_attention_backward_checked(
            &dfgq,
            &dfk,
            &dfv,
            &dfo,
            &dfq,
            &dfk,
            &dfv,
            f64::from(f32::MAX) * 2.0,
            0,
            &[],
            ws,
            ws_len,
        )
    }
    .expect_err("scale > FLT_MAX với f32 phải bị cổng chặn");
    assert!(
        matches!(err, DispatchError::ScalarOutOfRange { .. }),
        "kỳ vọng ScalarOutOfRange, được {err:?}"
    );
}

// ---------------------------------------------------------------------------
// Runtime backward chain `run_backward_chain`.
// Chuỗi kiểm ở đây là
// matmul -> softmax và
// cộng dồn qua diamond silu/softmax về cùng một lá;
// `ForwardOp::Binary` cho chuỗi
// x*x và a/b chạy thật ở các test ngay sau khối này. Arena grad trong test tự bump căn 64 theo
// tensor_id tăng dần đúng hợp đồng của runner; giá trị kỳ vọng tính
// naive bằng f64 từ đúng các số f32 đã ghi vào arena forward.
// ---------------------------------------------------------------------------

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

#[test]
fn backward_chain_zeroes_untouched_grad() {
    // Tensor lá không được đóng contribution nào chạm tới (kể cả khi
    // arena grad chứa rác 0xFF lúc vào) phải bằng 0 sau khi chạy.
    use mll_core::autodiff::{ForwardOp, Graph, build_backward};
    use mll_core::plan::{
        KernelPath, PlanConfig, SessionPlanInput, TensorSpec,
        planner::{PlanCalls, UnaryCallSpec, UnaryOpKind, UnaryOperandSpec, plan_step_calls},
    };
    let mut g = Graph::new();
    let x = g.leaf();
    let unused = g.leaf();
    let y = g.push(ForwardOp::Silu { x });
    let backward = build_backward(&g, y).expect("backward graph");
    let names: Vec<String> = ["x", "unused", "y"].iter().map(|s| s.to_string()).collect();
    let opnd = |name: &str| UnaryOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("unused", 16, 0, 0),
        TensorSpec::new("y", 16, 1, 1),
    ];
    let call = UnaryCallSpec {
        id: "silu0".to_string(),
        op_index: 1,
        op: UnaryOpKind::Silu,
        x: opnd("x"),
        out: opnd("y"),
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
            unaries: &[call],
            ..Default::default()
        },
    )
    .expect("plan phải Ok");
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let x_vals: [f64; 4] = [0.0, 1.0, -1.0, 2.0];
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    bwd_chain_write(
        &mut arena,
        offset_of("x"),
        &x_vals.iter().map(|v| *v as f32).collect::<Vec<_>>(),
    );
    let shapes: [&[i64]; 3] = [&[2, 2], &[2, 2], &[2, 2]];
    let bindings: Vec<TensorBinding> = ["x", "unused", "y"]
        .iter()
        .zip(shapes.iter())
        .map(|(n, s)| bwd_chain_binding(n, s))
        .collect();
    let grad_bindings = bindings.clone();
    let (goff, gtotal) = bwd_chain_grad_offsets(&shapes);
    let mut grad_arena = vec![0xFFu8; gtotal];
    let (_keep, ws, ws_len) = g6_ws();
    // SAFETY: arena sống suốt lời gọi; chuỗi chỉ có silu nên không cần
    // cổng BLAS (runner chỉ gate khi có bước matmul).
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
            1.5,
            &[],
            ws,
            ws_len,
        )
    };
    res.expect("backward chain silu phải Ok");
    // Upstream chỉ có phần tử đầu bằng seed (x = 0 -> deriv = 0.5).
    let exp_x: Vec<f64> = x_vals
        .iter()
        .enumerate()
        .map(|(i, v)| {
            let sigma = 1.0 / (1.0 + (-*v).exp());
            let up = if i == 0 { 1.5 } else { 0.0 };
            up * sigma * (1.0 + *v * (1.0 - sigma))
        })
        .collect();
    bwd_chain_close(&bwd_chain_read(&grad_arena, goff[0], 4), &exp_x);
    assert!(
        grad_arena[goff[unused as usize]..goff[unused as usize] + 16]
            .iter()
            .all(|b| *b == 0),
        "grad của tensor không được chạm tới phải được zero từ rác 0xFF"
    );
    assert_eq!(
        bwd_chain_read(&grad_arena, goff[y as usize], 4),
        [1.5, 0.0, 0.0, 0.0]
    );
}

#[test]
fn backward_chain_binary_mul_self_accumulates() {
    // Loss = x * x với x = [[1,2],[3,4]]
    // f32. Seed 1.0 ghi vào PHẦN TỬ ĐẦU của grad loss (ngữ nghĩa seed của
    // run_backward_chain: gy = [[1,0],[0,0]]). Theo binary_bwd.h (mul):
    // ga += gy*b, gb += gy*a; với a == b == x, slot 0 ghi thẳng grad_x
    // ([[1,0],[0,0]]), slot 1 đi qua đường temp+add+copy cộng thêm cùng
    // lượng đó -> grad_x = [[2,0],[0,0]]. (Giá trị [[2,4],[0,0]]
    // chỉ đúng nếu gy[0,1] = 1, điều seed phần tử-đầu không tạo
    // ra; công thức header + ngữ nghĩa seed cho [[2,0],[0,0]].)
    // Chuỗi không có matmul nên runner không qua cổng BLAS (gate chỉ
    // chạy khi có bước Matmul2D) và các kernel add/mul/copy backward
    // không dùng BLAS — test chạy kernel thật, không early-return.
    use mll_core::autodiff::{BinaryKind, ForwardOp, Graph, build_backward};
    use mll_core::plan::{
        BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, KernelPath, PlanCalls, PlanConfig,
        SessionPlanInput, TensorSpec, plan_step_calls,
    };
    let mut g = Graph::new();
    let x = g.leaf();
    let loss = g.push(ForwardOp::Binary {
        kind: BinaryKind::Mul,
        a: x,
        b: x,
    });
    let backward = build_backward(&g, loss).expect("backward graph");
    let names: Vec<String> = ["x", "loss"].iter().map(|s| s.to_string()).collect();
    let opnd = |name: &str| BinaryOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = vec![
        TensorSpec::new("x", 16, 0, 1),
        TensorSpec::new("loss", 16, 1, 1),
    ];
    let mul = BinaryCallSpec {
        id: "mul0".to_string(),
        op_index: 1,
        op: BinaryOpKind::Mul,
        a: opnd("x"),
        b: opnd("x"),
        out: opnd("loss"),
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
            binaries: &[mul],
            ..Default::default()
        },
    )
    .expect("plan phải Ok");
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    bwd_chain_write(&mut arena, offset_of("x"), &[1.0, 2.0, 3.0, 4.0]);
    let shapes: [&[i64]; 2] = [&[2, 2], &[2, 2]];
    let bindings: Vec<TensorBinding> = ["x", "loss"]
        .iter()
        .zip(shapes.iter())
        .map(|(n, s)| bwd_chain_binding(n, s))
        .collect();
    let grad_bindings = bindings.clone();
    let (goff, gtotal) = bwd_chain_grad_offsets(&shapes);
    let mut grad_arena = vec![0xFFu8; gtotal];
    let (_keep, ws, ws_len) = g6_ws();
    // SAFETY: arena/ws/grad sống suốt lời gọi, đủ kích thước bump căn 64.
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
    res.expect("backward chain binary mul phải Ok");
    bwd_chain_close(
        &bwd_chain_read(&grad_arena, goff[x as usize], 4),
        &[2.0, 0.0, 0.0, 0.0],
    );
    assert_eq!(
        bwd_chain_read(&grad_arena, goff[loss as usize], 4),
        [1.0, 0.0, 0.0, 0.0],
        "grad của loss giữ nguyên seed sau khi chạy"
    );
}

#[test]
fn backward_chain_binary_div_matches_hand_grad() {
    // Y = a / b, a = [[4,2],[6,3]],
    // b = [[2,4],[3,2]] f32, seed 1.0 vào phần tử đầu của loss
    // (gy = [[1,0],[0,0]]). Theo binary_bwd.h (div):
    // ga += gy / b -> ga[0,0] = 1/2 = 0.5, còn lại 0;
    // gb += gy * (-a / (b*b)) -> gb[0,0] = -(4 / (2*2)) = -1 (âm), còn
    // lại 0. Không qua cổng BLAS như test mul ở trên.
    use mll_core::autodiff::{BinaryKind, ForwardOp, Graph, build_backward};
    use mll_core::plan::{
        BinaryCallSpec, BinaryOpKind, BinaryOperandSpec, KernelPath, PlanCalls, PlanConfig,
        SessionPlanInput, TensorSpec, plan_step_calls,
    };
    let mut g = Graph::new();
    let a = g.leaf();
    let b = g.leaf();
    let loss = g.push(ForwardOp::Binary {
        kind: BinaryKind::Div,
        a,
        b,
    });
    let backward = build_backward(&g, loss).expect("backward graph");
    let names: Vec<String> = ["a", "b", "loss"].iter().map(|s| s.to_string()).collect();
    let opnd = |name: &str| BinaryOperandSpec {
        tensor: name.to_string(),
        rows: 2,
        cols: 2,
        stride0: 2,
        stride1: 1,
        element_size_bytes: 4,
    };
    let tensors = vec![
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("loss", 16, 1, 1),
    ];
    let div = BinaryCallSpec {
        id: "div0".to_string(),
        op_index: 1,
        op: BinaryOpKind::Div,
        a: opnd("a"),
        b: opnd("b"),
        out: opnd("loss"),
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
            binaries: &[div],
            ..Default::default()
        },
    )
    .expect("plan phải Ok");
    let offset_of = |name: &str| {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let mut arena = vec![0u8; plan.s_step_bytes as usize];
    bwd_chain_write(&mut arena, offset_of("a"), &[4.0, 2.0, 6.0, 3.0]);
    bwd_chain_write(&mut arena, offset_of("b"), &[2.0, 4.0, 3.0, 2.0]);
    let shapes: [&[i64]; 3] = [&[2, 2], &[2, 2], &[2, 2]];
    let bindings: Vec<TensorBinding> = ["a", "b", "loss"]
        .iter()
        .zip(shapes.iter())
        .map(|(n, s)| bwd_chain_binding(n, s))
        .collect();
    let grad_bindings = bindings.clone();
    let (goff, gtotal) = bwd_chain_grad_offsets(&shapes);
    let mut grad_arena = vec![0xFFu8; gtotal];
    let (_keep, ws, ws_len) = g6_ws();
    // SAFETY: như test mul ở trên.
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
    res.expect("backward chain binary div phải Ok");
    bwd_chain_close(
        &bwd_chain_read(&grad_arena, goff[a as usize], 4),
        &[0.5, 0.0, 0.0, 0.0],
    );
    bwd_chain_close(
        &bwd_chain_read(&grad_arena, goff[b as usize], 4),
        &[-1.0, 0.0, 0.0, 0.0],
    );
}

// ---------------------------------------------------------------------------
// dispatch_binary_parallel qua ThreadPool.
// Các wrapper binary trực tiếp (dispatch_add_checked...) không qua cổng
// BLAS (kernel binary không dùng OpenBLAS — xem csrc/ref/binary.h), nên
// các test này chạy kernel thật không cần blas_init, khác mẫu cổng của
// các runner có matmul ở trên.
// ---------------------------------------------------------------------------

use mll_backend_cpu::thread_pool::ThreadPool;
use mll_core::plan::BinaryOpKind;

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

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    // SAFETY: `v` là slice f32 hợp lệ; đọc đúng `len * 4` byte của nó.
    let raw =
        unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) };
    raw.to_vec()
}

fn binary_test_data(n: usize) -> (Vec<f32>, Vec<f32>) {
    // Giá trị xác định, hữu hạn; b khác 0 để div không sinh inf/NaN
    // (so byte bao gồm cả dấu của -0.0 nếu có).
    let a: Vec<f32> = (0..n).map(|i| ((i % 1021) as f32) * 0.25 - 100.0).collect();
    let b: Vec<f32> = (0..n).map(|i| ((i % 331) as f32) * 0.5 + 1.0).collect();
    (a, b)
}

#[test]
fn binary_parallel_matches_sequential_byte_exact_on_large_tensors() {
    // (a) 512x512 = 262144 phần tử >= ngưỡng, pool 4: cả bốn op phải
    // byte-identical với đường tuần tự trên cùng dữ liệu.
    // Bằng chứng song song gián tiếp: ở cỡ này (numel >= ngưỡng,
    // contiguous, pool 4) dispatch_binary_parallel không có đường tắt
    // về tuần tự — binary_parallel_numel đạt và việc được chia thành
    // đúng thread_count khoảng, gửi đồng thời qua pool.execute từ các
    // luồng scope trước khi join bất kỳ (xem dispatch.rs); test không
    // quan sát được ThreadId của kernel nên không khẳng định trực tiếp.
    let (rows, cols) = (512i64, 512i64);
    let n = (rows * cols) as usize;
    assert!(n >= BINARY_PARALLEL_MIN_NUMEL);
    let (a_data, b_data) = binary_test_data(n);
    let pool = ThreadPool::new(4);
    assert_eq!(pool.thread_count(), 4);
    for op in [
        BinaryOpKind::Add,
        BinaryOpKind::Sub,
        BinaryOpKind::Mul,
        BinaryOpKind::Div,
    ] {
        let mut a = a_data.clone();
        let mut b = b_data.clone();
        let mut seq_out = vec![12345.0f32; n];
        let mut par_out = vec![12345.0f32; n];
        let ta = desc2d(a.as_mut_ptr() as *mut c_void, rows, cols, cols);
        let tb = desc2d(b.as_mut_ptr() as *mut c_void, rows, cols, cols);
        let t_seq = desc2d(seq_out.as_mut_ptr() as *mut c_void, rows, cols, cols);
        let t_par = desc2d(par_out.as_mut_ptr() as *mut c_void, rows, cols, cols);
        binary_seq(&t_seq, &ta, &tb, op).expect("tuần tự phải Ok");
        // SAFETY: buffer sống suốt lời gọi; out disjoint với a/b.
        unsafe {
            dispatch_binary_parallel(
                &pool,
                &t_par,
                &ta,
                &tb,
                op,
                KernelPath::Ref,
                &[],
                std::ptr::null_mut(),
                0,
            )
        }
        .expect("song song phải Ok");
        assert_eq!(
            f32_bytes(&par_out),
            f32_bytes(&seq_out),
            "{op:?}: kết quả song song phải khớp tuần tự từng bit"
        );
        assert_eq!(a, a_data, "{op:?}: toán hạng a không được đổi");
        assert_eq!(b, b_data, "{op:?}: toán hạng b không được đổi");
    }
}

#[test]
fn binary_parallel_small_tensor_below_threshold_is_correct() {
    // (b) 8x8 = 64 phần tử < ngưỡng: fallback tuần tự, kết quả vẫn đúng.
    // Chỉ assert giá trị, không assert đường đi.
    let (rows, cols) = (8i64, 8i64);
    let n = (rows * cols) as usize;
    assert!(n < BINARY_PARALLEL_MIN_NUMEL);
    let (a_data, b_data) = binary_test_data(n);
    let pool = ThreadPool::new(4);
    for op in [
        BinaryOpKind::Add,
        BinaryOpKind::Sub,
        BinaryOpKind::Mul,
        BinaryOpKind::Div,
    ] {
        let mut a = a_data.clone();
        let mut b = b_data.clone();
        let mut seq_out = vec![0.0f32; n];
        let mut par_out = vec![0.0f32; n];
        let ta = desc2d(a.as_mut_ptr() as *mut c_void, rows, cols, cols);
        let tb = desc2d(b.as_mut_ptr() as *mut c_void, rows, cols, cols);
        let t_seq = desc2d(seq_out.as_mut_ptr() as *mut c_void, rows, cols, cols);
        let t_par = desc2d(par_out.as_mut_ptr() as *mut c_void, rows, cols, cols);
        binary_seq(&t_seq, &ta, &tb, op).expect("tuần tự phải Ok");
        // SAFETY: như test (a).
        unsafe {
            dispatch_binary_parallel(
                &pool,
                &t_par,
                &ta,
                &tb,
                op,
                KernelPath::Ref,
                &[],
                std::ptr::null_mut(),
                0,
            )
        }
        .expect("tensor nhỏ phải đúng qua fallback");
        assert_eq!(f32_bytes(&par_out), f32_bytes(&seq_out), "{op:?}");
    }
}

#[test]
fn binary_parallel_noncontiguous_falls_back_to_sequential() {
    // (c) Shape 512x512 nhưng stride0 = 1024 (hàng có đệm, descriptor
    // thô): không liền phẳng nên phải fallback tuần tự cho kết quả đúng
    // của wrapper thường, và byte đệm ngoài view giữ nguyên.
    let (rows, cols) = (512i64, 512i64);
    let stride0 = 1024i64;
    let total = (rows * stride0) as usize;
    assert!(
        (rows * cols) as usize >= BINARY_PARALLEL_MIN_NUMEL,
        "chỉ stride (không phải ngưỡng) mới chặn đường song song"
    );
    let make_padded = |seed: f32| -> Vec<f32> {
        let mut buf = vec![777.0f32; total];
        for r in 0..rows as usize {
            for c in 0..cols as usize {
                buf[r * stride0 as usize + c] = seed + (r * 3 + c) as f32 * 0.125;
            }
        }
        buf
    };
    let pool = ThreadPool::new(4);
    let mut seq_a = make_padded(1.0);
    let mut seq_b = make_padded(2.0);
    let mut seq_out = vec![777.0f32; total];
    let mut par_a = seq_a.clone();
    let mut par_b = seq_b.clone();
    let mut par_out = seq_out.clone();
    let mk = |buf: &mut Vec<f32>| desc2d(buf.as_mut_ptr() as *mut c_void, rows, cols, stride0);
    let (tsa, tsb, tso) = (mk(&mut seq_a), mk(&mut seq_b), mk(&mut seq_out));
    let (tpa, tpb, tpo) = (mk(&mut par_a), mk(&mut par_b), mk(&mut par_out));
    binary_seq(&tso, &tsa, &tsb, BinaryOpKind::Add).expect("tuần tự trên view đệm phải Ok");
    // SAFETY: buffer sống suốt lời gọi; out disjoint với a/b.
    unsafe {
        dispatch_binary_parallel(
            &pool,
            &tpo,
            &tpa,
            &tpb,
            BinaryOpKind::Add,
            KernelPath::Ref,
            &[],
            std::ptr::null_mut(),
            0,
        )
    }
    .expect("fallback tuần tự trên view đệm phải Ok");
    assert_eq!(
        f32_bytes(&par_out),
        f32_bytes(&seq_out),
        "fallback phải khớp tuần tự kể cả byte đệm"
    );
}

#[test]
fn binary_parallel_single_thread_pool_matches_sequential() {
    // (d) Pool 1 thread: thread_count() == 1 nên không chia việc,
    // kết quả đúng như tuần tự.
    let (rows, cols) = (512i64, 512i64);
    let n = (rows * cols) as usize;
    let (a_data, b_data) = binary_test_data(n);
    let pool = ThreadPool::new(1);
    assert_eq!(pool.thread_count(), 1);
    let mut a = a_data.clone();
    let mut b = b_data.clone();
    let mut seq_out = vec![0.0f32; n];
    let mut par_out = vec![0.0f32; n];
    let ta = desc2d(a.as_mut_ptr() as *mut c_void, rows, cols, cols);
    let tb = desc2d(b.as_mut_ptr() as *mut c_void, rows, cols, cols);
    let t_seq = desc2d(seq_out.as_mut_ptr() as *mut c_void, rows, cols, cols);
    let t_par = desc2d(par_out.as_mut_ptr() as *mut c_void, rows, cols, cols);
    binary_seq(&t_seq, &ta, &tb, BinaryOpKind::Mul).expect("tuần tự phải Ok");
    // SAFETY: như test (a).
    unsafe {
        dispatch_binary_parallel(
            &pool,
            &t_par,
            &ta,
            &tb,
            BinaryOpKind::Mul,
            KernelPath::Ref,
            &[],
            std::ptr::null_mut(),
            0,
        )
    }
    .expect("pool 1 phải Ok");
    assert_eq!(f32_bytes(&par_out), f32_bytes(&seq_out));
}

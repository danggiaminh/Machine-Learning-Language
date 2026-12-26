//! Trần luồng của executor matmul lane fast.
//!
//! Executor chỉ khởi tạo một lần mỗi tiến trình, nên file này chỉ có MỘT `#[test]`.
//! Bỏ qua khi máy không có AVX2+FMA.

#![cfg(target_arch = "x86_64")]

use std::ffi::c_void;

use mll_backend_cpu::dispatch::{
    dispatch_matmul_fast_checked, matmul_executor_threads, set_matmul_thread_limit,
};
use mll_backend_cpu::ffi::MllTensor;

/// Mã dtype F32 trong mll-core/src/dtype.rs.
const DTYPE_F32: i32 = 2;

/// Khối căn 64 byte cho workspace (MLL_WS_ALIGN = 64).
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct WsBlock([u8; 64]);

/// Ma trận [rows, cols] f32 liên tục.
fn mat(data: *mut c_void, rows: i64, cols: i64) -> MllTensor {
    MllTensor {
        data,
        dtype: DTYPE_F32,
        ndim: 2,
        shape: [rows, cols, 0, 0, 0, 0, 0, 0],
        stride: [cols, 1, 0, 0, 0, 0, 0, 0],
    }
}

/// Số mục trong /proc/self/task, tức số luồng của tiến trình.
fn task_count() -> usize {
    std::fs::read_dir("/proc/self/task")
        .expect("đọc được /proc/self/task")
        .count()
}

#[test]
fn matmul_thread_limit_one_adds_no_thread_and_matches_identity() {
    if !(is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma")) {
        eprintln!("bỏ qua L7: máy không có AVX2+FMA");
        return;
    }

    set_matmul_thread_limit(1);
    let before = task_count();

    // a là ma trận đơn vị, b[i][j] = (i*3 + j) mod 7; matmul 512x512x512.
    let n: usize = 512;
    let mut a = vec![0.0f32; n * n];
    for i in 0..n {
        a[i * n + i] = 1.0;
    }
    let mut b: Vec<f32> = (0..n * n)
        .map(|idx| (((idx / n) * 3 + idx % n) % 7) as f32)
        .collect();
    let mut out = vec![0.0f32; n * n];

    let n_i64 = n as i64;
    let ta = mat(a.as_mut_ptr().cast::<c_void>(), n_i64, n_i64);
    let tb = mat(b.as_mut_ptr().cast::<c_void>(), n_i64, n_i64);
    let to = mat(out.as_mut_ptr().cast::<c_void>(), n_i64, n_i64);

    let mut ws = vec![WsBlock([0u8; 64]); 1 << 20];
    let ws_bytes = ws.len() * 64;
    unsafe {
        dispatch_matmul_fast_checked(
            &to,
            &ta,
            &tb,
            &[],
            ws.as_mut_ptr().cast::<c_void>(),
            ws_bytes,
        )
    }
    .expect("matmul lane fast 512x512x512 phải qua");

    let after = task_count();
    assert!(
        after <= before,
        "số luồng tăng sau matmul: trước {before}, sau {after}"
    );
    assert_eq!(matmul_executor_threads(), 1, "trần 1 luồng phải được giữ");

    // Đơn vị nhân b phải cho đúng b, từng phần tử.
    for (idx, (&got, &want)) in out.iter().zip(b.iter()).enumerate() {
        assert!(
            got == want,
            "phần tử ({}, {}): ra {got}, kỳ vọng {want}",
            idx / n,
            idx % n
        );
    }
}

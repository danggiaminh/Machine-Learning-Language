//! Kiểm bin `affinity_e2e` qua tiến trình con, theo hợp đồng đầu file bin:
//! bin in đúng MỘT dòng JSON trên stdout, và `route_assert_ok` là `null` khi lỗi tham số,
//! `false` khi `--route fast` mà planner không chốt Own, `true` khi route đạt.
//! Mã thoát: 2 khi lỗi cú pháp tham số, 3 khi route assert thất bại, 0 khi đo xong.
//!
//! Mỗi ca là một tiến trình riêng (bin đòi một cấu hình mỗi tiến trình), nên không cần
//! `harness = false`: file này không init BLAS trong tiến trình kiểm thử.

use std::process::Command;

/// Chạy bin với `args`; trả (mã thoát, stdout).
fn run_bin(args: &[&str]) -> (Option<i32>, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_affinity_e2e"))
        .args(args)
        .output()
        .expect("chạy affinity_e2e phải được");
    (
        out.status.code(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
    )
}

#[test]
fn dtype_f16_is_usage_error_exit_2_with_null_route_assert() {
    let (code, stdout) = run_bin(&["--m", "4", "--n", "4", "--k", "4", "--dtype", "f16"]);
    assert_eq!(code, Some(2), "stdout={stdout:?}");
    assert!(
        stdout.contains("\"route_assert_ok\":null"),
        "stdout={stdout:?}"
    );
}

#[test]
fn route_fast_on_non_own_shape_is_exit_3_with_false() {
    let (code, stdout) = run_bin(&["--m", "128", "--n", "128", "--k", "4", "--route", "fast"]);
    assert_eq!(code, Some(3), "stdout={stdout:?}");
    assert!(
        stdout.contains("\"route_assert_ok\":false"),
        "stdout={stdout:?}"
    );
}

#[test]
fn small_shape_default_route_is_exit_0_with_true() {
    let (code, stdout) = run_bin(&["--m", "4", "--n", "4", "--k", "4"]);
    assert_eq!(code, Some(0), "stdout={stdout:?}");
    assert!(
        stdout.contains("\"route_assert_ok\":true"),
        "stdout={stdout:?}"
    );
}

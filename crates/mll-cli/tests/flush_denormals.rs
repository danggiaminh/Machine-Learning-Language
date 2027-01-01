//! `mll` bật FTZ/DAZ cho cả tiến trình: số dưới chuẩn f32 thành 0 trên làn
//! `ref` và `fast`, ở luồng chính lẫn các luồng con.

use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

/// `u` mang cỡ 1e-40 (dưới chuẩn). Không flush thì nhân ngược 1e40 cho lại số
/// cỡ 1, flush thì ra 0.
const ELEMENTWISE: &str = "\
train T on C {
    can_fail: true
    a: f32[2, 2]
    t = scale(a, 1e-20)
    u = scale(t, 1e-20)
    v = scale(u, 1e20)
    w = scale(v, 1e20)
    s = sum(w)
}
";

/// Tích của `p` nằm dưới 1.2e-38 (dưới chuẩn); đủ lớn để làn `fast` chia luồng.
const MATMUL: &str = "\
train T on C {
    can_fail: true
    a: f32[256, 256]
    p = scale(a, 1e-26)
    q = p @ p
    v = scale(q, 1e20)
    w = scale(v, 1e20)
    s = sum(w)
}
";

fn sum_of(program: &str, lane: &str, threads: &str) -> String {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
        "mll_cli_flush_denormals_{}_{n}.mll",
        std::process::id()
    ));
    std::fs::write(&path, program).expect("write temp program");
    let out = Command::new(env!("CARGO_BIN_EXE_mll"))
        .arg("run")
        .arg(&path)
        .env("MLL_KERNEL_PATH", lane)
        .env("MLL_THREADS", threads)
        .output()
        .expect("run mll binary");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "{lane}/{threads}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8(out.stdout).expect("utf-8 report");
    stdout
        .lines()
        .find_map(|l| l.strip_prefix("s = sum(w): "))
        .unwrap_or_else(|| panic!("{lane}/{threads}: no sum line"))
        .to_owned()
}

fn check(program: &str) {
    let mut lanes = vec!["ref"];
    if mll_backend_cpu::cpu_features::check_fast_cpu().is_ok() {
        lanes.push("fast");
    }
    for lane in lanes {
        for threads in ["1", "2"] {
            assert_eq!(sum_of(program, lane, threads), "[0.0]", "{lane}/{threads}");
        }
    }
}

#[test]
fn elementwise_denormals_flush_to_zero() {
    check(ELEMENTWISE);
}

#[test]
fn matmul_denormal_products_flush_to_zero() {
    check(MATMUL);
}

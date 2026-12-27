//! Làn mặc định của `mll run` khi không đặt `MLL_KERNEL_PATH`: `fast` trên CPU
//! có AVX2, FMA và F16C, `ref` trên CPU thiếu.

use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

/// `rmsnorm` rồi matmul 64x64 trên đầu vào driver điền: hai làn cho bit khác
/// nhau, nên so đầu ra là biết làn nào đã chạy.
const DIFFERS: &str = "\
train T on C {\n    can_fail: true\n    a: f32[64, 64]\n    g: f32[1, 64]\n    x = rmsnorm(a, g, 0.00001)\n    y = x @ x\n    s = sum(y)\n    backward(s)\n}\n";

/// Chạy `mll run` trên [`DIFFERS`] với `MLL_KERNEL_PATH` đặt theo `lane`,
/// `None` là không đặt. Trả stdout của lượt chạy thành công.
fn run(lane: Option<&str>) -> String {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let path = std::env::temp_dir().join(format!(
        "mll_cli_default_lane_{}_{n}.mll",
        std::process::id()
    ));
    std::fs::write(&path, DIFFERS).expect("write temp program");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mll"));
    command.arg("run").arg(&path).env_remove("MLL_KERNEL_PATH");
    if let Some(lane) = lane {
        command.env("MLL_KERNEL_PATH", lane);
    }
    let out = command.output().expect("run mll binary");
    let _ = std::fs::remove_file(&path);
    assert!(
        out.status.success(),
        "lane {lane:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf-8 report")
}

#[test]
fn unset_lane_is_fast_when_the_cpu_allows_it() {
    let reference = run(Some("ref"));
    let default = run(None);
    if mll_backend_cpu::cpu_features::check_fast_cpu().is_err() {
        assert_eq!(default, reference);
        return;
    }
    let fast = run(Some("fast"));
    assert!(
        fast != reference,
        "the program no longer tells the lanes apart"
    );
    assert!(
        default == fast,
        "unset MLL_KERNEL_PATH did not run the fast lane"
    );
}

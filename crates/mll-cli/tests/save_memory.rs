//! Lưu checkpoint không cần thêm bộ nhớ cỡ checkpoint: phần kiểm R-0111 lúc mở phiên
//! không tính nó, nên cần thêm là bị hệ thống giết sau khi đã huấn luyện xong.
//!
//! File này chỉ có một test: số đo là đỉnh RSS của mọi tiến trình con.

use std::process::Command;

/// Đỉnh RSS (KiB) của các tiến trình con đã kết thúc.
fn children_peak_kib() -> i64 {
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
    }
    const RUSAGE_CHILDREN: i32 = -1;
    let mut usage = [0i64; 18];
    // SAFETY: `struct rusage` của Linux x86-64 dài 144 byte (hai timeval rồi 14 long).
    let rc = unsafe { getrusage(RUSAGE_CHILDREN, &mut usage) };
    assert_eq!(rc, 0);
    usage[4] // ru_maxrss
}

#[test]
fn saving_after_training_needs_no_extra_memory() {
    let dir = std::env::temp_dir().join(format!("mll_cli_save_memory_{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tạo thư mục tạm");
    // Trọng số 16 MiB; checkpoint cùng m, v là 48 MiB.
    let source = |save: &str| {
        format!(
            "train T on C {{\n    can_fail: true\n    optimizer: AdamW {{ lr: 0.001 }}\n    w: f32[2048, 2048] = normal(0.02, 1)\n    b: f32[2048, 4] = normal(0.02, 2)\n    y = w @ b\n    s = y * y\n    l = mean(s)\n    backward(l)\n{save}}}\n"
        )
    };
    let peak_of = |save: &str| {
        std::fs::write(dir.join("p.mll"), source(save)).expect("ghi chương trình");
        let status = Command::new(env!("CARGO_BIN_EXE_mll"))
            .current_dir(&dir)
            .env("MLL_THREADS", "1")
            .args(["run", "--no-tensors", "p.mll"])
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .expect("chạy mll");
        assert!(status.success());
        children_peak_kib()
    };
    let without = peak_of("");
    let with = peak_of("    save_checkpoint(\"o.ckpt\")\n");
    let saved = std::fs::metadata(dir.join("o.ckpt"))
        .expect("checkpoint")
        .len();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(saved > 48 << 20, "{saved}");
    assert!(
        with - without < 8 << 10,
        "đỉnh RSS tăng từ {without} lên {with} KiB khi lưu"
    );
}

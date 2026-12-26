//! Hồi quy: gán lại tên, chạy tiếp sau bước bị
//! bỏ, tensor rỗng. Giá trị mong đợi tính độc lập với kernel.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, read_checkpoint, write_checkpoint};
use mll_core::data::write_tok;
use mll_core::dtype::DType;

struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "mll_cli_fixes1224b_{}_{tag}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("tạo thư mục ca");
        CaseDir(dir)
    }
}

impl Drop for CaseDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn run(dir: &CaseDir, source: &str) -> (i32, String, String) {
    let program = dir.0.join("p.mll");
    std::fs::write(&program, source).expect("ghi chương trình");
    let out = Command::new(env!("CARGO_BIN_EXE_mll"))
        .current_dir(&dir.0)
        .arg("run")
        .arg(&program)
        .output()
        .expect("chạy mll");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn assert_lines(stdout: &str, lines: &[&str]) {
    for line in lines {
        assert!(
            stdout.lines().any(|l| l == *line),
            "thiếu dòng {line:?}: {stdout}"
        );
    }
}

fn f32_tensor(name: &str, shape: &[i64], vals: &[f32]) -> CheckpointTensor {
    CheckpointTensor {
        name: name.to_string(),
        dtype: DType::F32,
        shape: shape.to_vec(),
        data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// Gán lại tên (đích cũng là toán hạng) trong khối có backward: giá trị mới,
/// mỗi tên một dòng grad.
#[test]
fn reassignment_chain_with_backward_uses_latest_values() {
    let dir = CaseDir::new("chain");
    let src = "train T on C {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[2, 2]\n    h = a @ w\n    h = silu(h)\n    h = h + a\n    s = sum(h)\n    backward(s)\n}\n";
    let (code, stdout, stderr) = run(&dir, src);
    assert_eq!(code, 0, "{stderr}");
    assert_lines(
        &stdout,
        &[
            "h = a @ w: [7.0 10.0; 15.0 22.0]",
            "h = silu(h): [7.0 10.0; 15.0 22.0]",
            "h = h + a: [8.0 12.0; 18.0 26.0]",
            "s = sum(h): [64.0]",
            "grad a: [4.0 8.0; 4.0 8.0]",
            "grad w: [4.0 4.0; 6.0 6.0]",
            "grad h: [1.0 1.0; 1.0 1.0]",
        ],
    );
    assert_eq!(stdout.matches("grad h:").count(), 1, "{stdout}");
    assert!(!stdout.contains('\u{E000}'), "{stdout:?}");
}

/// `save_checkpoint` sau khi gán lại lưu giá trị cuối dưới tên người dùng, cả
/// khi có và không có danh sách tên.
#[test]
fn reassigned_names_are_saved_with_their_last_value() {
    let dir = CaseDir::new("save");
    let src = "train T on C {\n    can_fail: true\n    a: f32[2, 2]\n    y = silu(a)\n    y = y * y\n    save_checkpoint(\"named.ckpt\", y)\n}\n";
    let (code, stdout, stderr) = run(&dir, src);
    assert_eq!(code, 0, "{stderr}");
    assert_lines(&stdout, &["y = y * y: [0.5 3.1; 8.2 15.4]"]);
    let saved = read_checkpoint(&dir.0.join("named.ckpt")).expect("đọc checkpoint");
    assert_eq!(saved.len(), 1);
    assert_eq!(saved[0].name, "y");
    let first = f32::from_le_bytes(saved[0].data[0..4].try_into().expect("4 byte"));
    assert!((first - 0.534_447).abs() < 1e-5, "{first}");

    let src = src.replace(
        "save_checkpoint(\"named.ckpt\", y)",
        "save_checkpoint(\"all.ckpt\")",
    );
    let (code, _, stderr) = run(&dir, &src);
    assert_eq!(code, 0, "{stderr}");
    let saved = read_checkpoint(&dir.0.join("all.ckpt")).expect("đọc checkpoint");
    let names: Vec<&str> = saved.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["a", "y"]);
}

/// Bước bị bỏ (grad không hữu hạn) vẫn dùng khối dữ liệu của nó: chạy 1 epoch
/// rồi nối 1 epoch cho đúng từng byte như chạy liền 2 epoch.
#[test]
fn resume_after_skipped_step_matches_one_run() {
    let dir = CaseDir::new("resume");
    // Hàng 6, 7 của wte rất lớn nên khối giữa tràn grad sau khi nhân loss_scale.
    let mut wte = vec![1.0_f32; 16];
    for v in &mut wte[12..] {
        *v = 1e4;
    }
    let w2: Vec<f32> = (0..16).map(|i| 0.1 * ((i % 8) + 1) as f32).collect();
    write_checkpoint(
        &dir.0.join("init.ckpt"),
        &[
            f32_tensor("wte", &[8, 2], &wte),
            f32_tensor("w2", &[2, 8], &w2),
        ],
    )
    .expect("ghi checkpoint");
    write_tok(&dir.0.join("d.tok"), &[0, 1, 6, 7, 2, 3, 0]).expect("ghi tok");
    let program = |src: &str, dst: &str, epochs: u32| {
        format!(
            "dataset D {{\n    source: \"d.tok\"\n    format: \"tok\"\n    input: i64[seq <= 2]\n    target: i64[seq <= 2]\n}}\ntrain M on D {{\n    can_fail: true\n    memory: TrainMemory {{\n        budget: 1 GiB\n        loss_scale: 1000000000000000000000000000000000000.0\n    }}\n    optimizer: AdamW {{\n        lr: 0.1\n    }}\n    epochs: {epochs}\n    input: i64[2]\n    target: i64[2]\n    wte: f32[8, 2]\n    w2: f32[2, 8]\n    load_checkpoint(\"{src}\", wte, w2)\n    x = embedding(input, wte)\n    lg = x @ w2\n    l = cross_entropy(lg, target)\n    backward(l)\n    save_checkpoint(\"{dst}\", wte, w2)\n}}\n"
        )
    };
    let (code, full, stderr) = run(&dir, &program("init.ckpt", "full.ckpt", 2));
    assert_eq!(code, 0, "{stderr}");
    assert_lines(
        &full,
        &[
            "step 2: update skipped: non-finite gradients",
            "step 5: update skipped: non-finite gradients",
        ],
    );
    let (code, _, stderr) = run(&dir, &program("init.ckpt", "half.ckpt", 1));
    assert_eq!(code, 0, "{stderr}");
    let (code, second, stderr) = run(&dir, &program("half.ckpt", "resumed.ckpt", 1));
    assert_eq!(code, 0, "{stderr}");
    assert_lines(&second, &["step 2: update skipped: non-finite gradients"]);
    let full = std::fs::read(dir.0.join("full.ckpt")).expect("đọc full");
    let resumed = std::fs::read(dir.0.join("resumed.ckpt")).expect("đọc resumed");
    assert!(full == resumed, "chạy nối khác chạy liền");
}

/// Tensor `[R, 0]` với R lớn không lặp theo số hàng khi in.
#[test]
fn empty_tensor_with_many_rows_prints_empty() {
    let dir = CaseDir::new("empty");
    let src = "train T on C {\n    can_fail: true\n    x: f32[100000, 0]\n    y = silu(x)\n}\n";
    let (code, stdout, stderr) = run(&dir, src);
    assert_eq!(code, 0, "{stderr}");
    assert_lines(&stdout, &["y = silu(x): []"]);
}

/// Chạy có optimizer: cảnh báo khi tham số bắt đầu từ mẫu, khi loss không hữu
/// hạn, và khi `train ... on X` không trúng dataset nào đã khai.
#[test]
fn silent_fallbacks_are_reported_on_stderr() {
    let dir = CaseDir::new("warn");
    let program = |data: &str, lr: &str, init: &str| {
        format!(
            "train M on {data} {{\n    can_fail: true\n    memory: TrainMemory {{\n        budget: 1 GiB\n    }}\n    optimizer: AdamW {{\n        lr: {lr}\n    }}\n    epochs: 3\n    w: f32[2, 2]{init}\n    y = w * w\n    l = sum(y)\n    backward(l)\n}}\n"
        )
    };
    let (code, _, stderr) = run(&dir, &program("C", "0.1", " = ones()"));
    assert_eq!(code, 0, "{stderr}");
    assert!(!stderr.contains("warning:"), "{stderr}");

    let huge = "1000000000000000000000000000000.0";
    let (code, stdout, stderr) = run(&dir, &program("C", huge, ""));
    assert_eq!(code, 0, "{stderr}");
    assert_lines(&stdout, &["step 2: loss = inf"]);
    assert!(
        stderr.contains("warning: no initial value for parameter(s) w;"),
        "{stderr}"
    );
    assert_eq!(stderr.matches("warning: step ").count(), 1, "{stderr}");
    assert!(stderr.contains("warning: step 2: loss is inf;"), "{stderr}");

    let typo = format!(
        "dataset Corpus {{\n    source: \"x.tok\"\n    format: \"tok\"\n    input: i64[seq <= 4]\n    target: i64[seq <= 4]\n}}\n{}",
        program("Corpsu", "0.1", " = ones()")
    );
    let (code, _, stderr) = run(&dir, &typo);
    assert_eq!(code, 0, "{stderr}");
    assert!(
        stderr.contains("no dataset is named Corpsu (declared: Corpus)"),
        "{stderr}"
    );
}

/// Broadcast elementwise: giá trị forward và grad, kể cả
/// bias một hàng và toán hạng dùng hai lần.
#[test]
fn elementwise_broadcast_output_and_grads() {
    let dir = CaseDir::new("broadcast");
    let src = "train T on C {\n    can_fail: true\n    a: f32[2, 3]\n    b: f32[1, 3]\n    c: f32[2, 1]\n    y = a + b\n    z = y * c\n    r = b - c\n    s = sum(z)\n    backward(s)\n}\n";
    let (code, stdout, stderr) = run(&dir, src);
    assert_eq!(code, 0, "{stderr}");
    assert_lines(
        &stdout,
        &[
            "y = a + b: [2.0 4.0 6.0; 5.0 7.0 9.0]",
            "z = y * c: [2.0 4.0 6.0; 10.0 14.0 18.0]",
            "r = b - c: [0.0 1.0 2.0; -1.0 0.0 1.0]",
            "grad a: [1.0 1.0 1.0; 2.0 2.0 2.0]",
            "grad b: [3.0 3.0 3.0]",
            "grad c: [12.0; 21.0]",
        ],
    );
}

/// `MLL_THREADS`: số trong [1, số luồng logic] được nhận, còn lại D-0404.
#[test]
fn mll_threads_is_validated() {
    let dir = CaseDir::new("threads");
    let program = dir.0.join("p.mll");
    std::fs::write(
        &program,
        "train T on C {\n    can_fail: true\n    a: f32[2, 2]\n    y = a + a\n}\n",
    )
    .expect("ghi chương trình");
    let run_with = |value: &str| {
        let out = Command::new(env!("CARGO_BIN_EXE_mll"))
            .env("MLL_THREADS", value)
            .arg("run")
            .arg(&program)
            .output()
            .expect("chạy mll");
        (
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    };
    let (code, stderr) = run_with("1");
    assert_eq!(code, 0, "{stderr}");
    for bad in ["0", "-1", "abc", "", "1000000"] {
        let (code, stderr) = run_with(bad);
        assert_eq!(code, 1, "{bad:?} {stderr}");
        assert!(stderr.contains("D-0404"), "{bad:?} {stderr}");
    }
}

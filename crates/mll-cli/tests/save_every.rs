//! Kiểm thử `save_checkpoint("file", ..., every: N)`: cứ N bước lưu đè lên cùng một
//! file. File giữa chừng phải trùng từng byte với file của lượt chạy dừng đúng ở bước
//! đó, nên bị ngắt rồi chạy tiếp cho kết quả của lượt không bị ngắt.

use std::io::{BufRead as _, BufReader};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::read_checkpoint;
use mll_core::data::write_tok;

/// (mã thoát, stdout, stderr).
type Outcome = (i32, String, String);

/// Thư mục tạm riêng của một ca, xóa khi rơi khỏi phạm vi.
struct CaseDir(PathBuf);

impl CaseDir {
    /// Thư mục có sẵn `c.tok`: 13 token, tức ba khối dữ liệu của [`train`].
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "mll_cli_save_every_{}_{tag}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("tạo thư mục tạm của ca");
        let tokens: Vec<i64> = (0..13).map(|i| (i * 5 + 1) % 8).collect();
        write_tok(&dir.join("c.tok"), &tokens).expect("ghi tok");
        CaseDir(dir)
    }

    fn command(&self, source: &str) -> Command {
        let program = self.0.join("p.mll");
        std::fs::write(&program, source).expect("ghi chương trình");
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_mll"));
        cmd.current_dir(&self.0)
            .args(["run", "--no-tensors"])
            .arg(&program);
        cmd
    }

    fn run(&self, source: &str) -> Outcome {
        let out = self.command(source).output().expect("chạy mll");
        (
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    fn bytes(&self, name: &str) -> Vec<u8> {
        std::fs::read(self.0.join(name)).unwrap_or_else(|e| panic!("đọc {name}: {e}"))
    }

    /// `optim.step` của checkpoint `name`.
    fn step_of(&self, name: &str) -> u64 {
        let tensors = read_checkpoint(&self.0.join(name)).expect("đọc checkpoint");
        let step = tensors
            .iter()
            .find(|t| t.name == "optim.step")
            .expect("optim.step");
        u64::from_le_bytes(step.data.as_slice().try_into().expect("8 byte"))
    }
}

impl Drop for CaseDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Mô hình nhỏ học trên `c.tok`: mỗi epoch là ba bước.
fn train(epochs: u64, load: &str, save: &str) -> String {
    format!(
        "dataset C {{\n    source: \"c.tok\"\n    format: \"tok\"\n    input: i64[seq <= 4]\n    target: i64[seq <= 4]\n}}\n\ntrain T on C {{\n    can_fail: true\n    optimizer: AdamW {{ lr: 0.01 }}\n    epochs: {epochs}\n    input: i64[4]\n    target: i64[4]\n    w: f32[8, 6] = normal(0.5, 1)\n    v: f32[6, 8] = normal(0.5, 2)\n    {load}\n    x = embedding(input, w)\n    y = x @ v\n    loss = cross_entropy(y, target)\n    backward(loss)\n    {save}\n}}\n"
    )
}

/// Các dòng `step k: checkpoint saved ...` của stdout.
fn saved_lines(stdout: &str) -> Vec<&str> {
    stdout
        .lines()
        .filter(|l| l.contains("checkpoint saved"))
        .collect()
}

#[test]
fn saves_every_n_steps_and_once_at_the_end() {
    let dir = CaseDir::new("lines");
    let (code, stdout, stderr) =
        dir.run(&train(3, "", "save_checkpoint(\"m.ckpt\", w, v, every: 4)"));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(
        saved_lines(&stdout),
        [
            "step 4: checkpoint saved (m.ckpt, 7 tensors)",
            "step 8: checkpoint saved (m.ckpt, 7 tensors)",
            "checkpoint saved (m.ckpt, 7 tensors)",
        ],
        "{stdout}"
    );
    // Dòng lưu đứng ngay sau dòng loss của chính bước đó.
    let lines: Vec<&str> = stdout.lines().collect();
    let at = lines
        .iter()
        .position(|l| l.starts_with("step 4: checkpoint"))
        .expect("dòng lưu");
    assert!(lines[at - 1].starts_with("step 4: loss = "), "{stdout}");
    assert!(lines[at + 1].starts_with("step 5: loss = "), "{stdout}");

    // `every` không đổi kết quả cuối, và bước cuối chia hết cho N chỉ lưu một lần.
    let every = dir.bytes("m.ckpt");
    let (code, stdout, stderr) =
        dir.run(&train(3, "", "save_checkpoint(\"m.ckpt\", w, v, every: 9)"));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(saved_lines(&stdout).len(), 1, "{stdout}");
    assert_eq!(dir.bytes("m.ckpt"), every);
    let (code, _, stderr) = dir.run(&train(3, "", "save_checkpoint(\"m.ckpt\", w, v)"));
    assert_eq!(code, 0, "{stderr}");
    assert_eq!(dir.bytes("m.ckpt"), every);
}

/// Giết tiến trình sau lần lưu giữa chừng đầu tiên, rồi chạy tiếp phần còn lại.
#[test]
fn a_killed_run_resumes_to_the_uninterrupted_result() {
    for save in [
        "save_checkpoint(\"m.ckpt\", w, v, every: 3)",
        "save_checkpoint(\"m.ckpt\", every: 3)",
    ] {
        let dir = CaseDir::new("kill");
        // Đủ dài để không lượt nào tự xong trước khi bị giết.
        let mut child = dir
            .command(&train(10_000_000, "", save))
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("chạy mll");
        let stdout = BufReader::new(child.stdout.take().expect("stdout"));
        let saved = stdout
            .lines()
            .map_while(Result::ok)
            .any(|l| l.starts_with("step 3: checkpoint saved"));
        child.kill().expect("giết mll");
        let _ = child.wait();
        assert!(saved, "không thấy lần lưu nào");

        // Tiến trình có thể đã lưu thêm vài lần trước khi chết.
        let done = dir.step_of("m.ckpt");
        assert!(done >= 3 && done.is_multiple_of(3), "{done}");
        let killed = dir.bytes("m.ckpt");
        let plain = save.replace(", every: 3", "");
        let (code, _, stderr) = dir.run(&train(done / 3, "", &plain));
        assert_eq!(code, 0, "{stderr}");
        assert!(
            dir.bytes("m.ckpt") == killed,
            "khác lượt dừng ở bước {done}"
        );

        // m.ckpt đang là file ở bước `done`: chạy tiếp hai epoch.
        let load = "load_checkpoint(\"m.ckpt\", w, v)";
        let (code, _, stderr) = dir.run(&train(2, load, &plain));
        assert_eq!(code, 0, "{stderr}");
        let resumed = dir.bytes("m.ckpt");
        let (code, _, stderr) = dir.run(&train(done / 3 + 2, "", &plain));
        assert_eq!(code, 0, "{stderr}");
        assert!(dir.bytes("m.ckpt") == resumed, "chạy tiếp ra kết quả khác");
    }
}

/// N không cần chia hết số khối dữ liệu: vị trí dữ liệu cũng được lưu.
#[test]
fn a_checkpoint_in_the_middle_of_an_epoch_keeps_the_data_position() {
    let dir = CaseDir::new("position");
    let mut child = dir
        .command(&train(
            10_000_000,
            "",
            "save_checkpoint(\"m.ckpt\", w, v, every: 1000)",
        ))
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("chạy mll");
    let stdout = BufReader::new(child.stdout.take().expect("stdout"));
    let _ = stdout
        .lines()
        .map_while(Result::ok)
        .any(|l| l.starts_with("step 1000: checkpoint saved"));
    child.kill().expect("giết mll");
    let _ = child.wait();
    let done = dir.step_of("m.ckpt");
    let (code, stdout, stderr) = dir.run(&train(
        1,
        "load_checkpoint(\"m.ckpt\", w, v)",
        "save_checkpoint(\"n.ckpt\", w, v)",
    ));
    assert_eq!(code, 0, "{stderr}");
    let resumed: Vec<String> = loss_values(&stdout);
    // Lượt không ngắt, tới hết epoch chứa ba bước vừa chạy tiếp.
    let (code, stdout, stderr) = dir.run(&train((done + 3).div_ceil(3), "", ""));
    assert_eq!(code, 0, "{stderr}");
    let at = usize::try_from(done).expect("số bước");
    assert_eq!(resumed, loss_values(&stdout)[at..at + 3]);
}

fn loss_values(stdout: &str) -> Vec<String> {
    stdout
        .lines()
        .filter(|l| l.starts_with("step "))
        .filter_map(|l| l.split_once(": loss = "))
        .map(|(_, loss)| loss.to_string())
        .collect()
}

/// Bước bị bỏ vì grad không hữu hạn vẫn lưu đúng lịch, kèm vị trí dữ liệu
/// (`optim.data_step`, tensor thứ tám) vì số bước cập nhật ít hơn số bước đã chạy.
#[test]
fn a_skipped_update_is_still_saved_on_schedule() {
    let dir = CaseDir::new("skip");
    let source = train(1, "", "save_checkpoint(\"m.ckpt\", w, v, every: 1)")
        .replace(
            "    epochs: 1\n",
            "    epochs: 1\n    memory: TrainMemory {\n        budget: 1 GiB\n        loss_scale: 3e38\n    }\n",
        )
        .replace("normal(0.5, 1)", "normal(1.5, 1)")
        .replace("normal(0.5, 2)", "normal(1.2, 2)");
    let (code, stdout, stderr) = dir.run(&source);
    assert_eq!(code, 0, "{stderr}");
    assert!(
        stdout.contains(
            "step 2: update skipped: non-finite gradients\nstep 2: checkpoint saved (m.ckpt, 8 tensors)\n"
        ),
        "{stdout}"
    );
}

/// Không ghi được giữa chừng (đĩa đầy): cảnh báo và huấn luyện tiếp, file cũ còn nguyên.
/// Lần lưu cuối không ghi được thì vẫn là lỗi.
#[test]
fn a_failed_periodic_save_warns_and_training_goes_on() {
    let dir = CaseDir::new("full");
    let (code, _, stderr) = dir.run(&train(1, "", "save_checkpoint(\"m.ckpt\", w, v)"));
    assert_eq!(code, 0, "{stderr}");
    let before = dir.bytes("m.ckpt");
    std::fs::write(
        dir.0.join("p.mll"),
        train(1, "", "save_checkpoint(\"m.ckpt\", w, v, every: 1)"),
    )
    .expect("ghi chương trình");
    // Cỡ file tối đa 0: mọi lần ghi trả EFBIG. stdout và stderr là pipe nên không bị chặn.
    let out = Command::new("sh")
        .current_dir(&dir.0)
        .args([
            "-c",
            "trap '' XFSZ; ulimit -f 0; exec \"$0\" run --no-tensors p.mll",
            env!("CARGO_BIN_EXE_mll"),
        ])
        .output()
        .expect("chạy mll");
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{stderr}");
    assert_eq!(loss_values(&stdout).len(), 3, "{stdout}");
    for step in ["step 1", "step 2"] {
        let warning = format!("warning: {step}: checkpoint not saved");
        assert!(stderr.contains(&warning), "thiếu {warning:?}: {stderr}");
    }
    assert!(
        stderr.lines().any(|l| l.starts_with("D-0406: ")),
        "{stderr}"
    );
    assert_eq!(dir.bytes("m.ckpt"), before);
}

#[test]
fn a_wrong_every_is_rejected_before_training() {
    let cases = [
        (
            "save_checkpoint(\"m.ckpt\", every: 0)",
            "U-0206",
            "integer >= 1",
        ),
        (
            "save_checkpoint(\"m.ckpt\", every: -5)",
            "U-0206",
            "integer >= 1",
        ),
        (
            "save_checkpoint(\"m.ckpt\", every: 2.5)",
            "U-0206",
            "integer >= 1",
        ),
        (
            "save_checkpoint(\"m.ckpt\", every: w)",
            "U-0206",
            "integer >= 1",
        ),
        ("save_checkpoint(\"m.ckpt\", evry: 5)", "U-0206", "`evry`"),
        (
            "save_checkpoint(\"m.ckpt\", every: 5, every: 6)",
            "U-0206",
            "twice",
        ),
        (
            "load_checkpoint(\"m.ckpt\", w, every: 5)",
            "U-0102",
            "`,` or `)`",
        ),
    ];
    for (save, code, part) in cases {
        let dir = CaseDir::new("reject");
        let (rc, stdout, stderr) = dir.run(&train(1, "", save));
        assert_eq!(rc, 1, "{save}: {stderr}");
        let first = stderr.lines().next().unwrap_or_default();
        assert!(
            first.starts_with(code) && first.contains(part),
            "{save}: {stderr}"
        );
        assert!(stderr.contains("  span: 21:"), "{save}: {stderr}");
        assert!(!stdout.contains("step 1"), "{save}: {stdout}");
    }
}

/// Không có vòng huấn luyện thì không có bước nào để lưu giữa chừng.
#[test]
fn every_needs_an_optimizer() {
    let dir = CaseDir::new("no_optimizer");
    let source = train(1, "", "save_checkpoint(\"m.ckpt\", w, v, every: 5)")
        .replace("    optimizer: AdamW { lr: 0.01 }\n", "");
    let (rc, _, stderr) = dir.run(&source);
    assert_eq!(rc, 1, "{stderr}");
    let first = stderr.lines().next().unwrap_or_default();
    assert!(
        first.starts_with("N-0043")
            && first.contains("`every: 5`")
            && first.contains("`optimizer:`"),
        "{stderr}"
    );
}

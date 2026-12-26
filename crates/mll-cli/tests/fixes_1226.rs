//! Kiểm thử `mll run`: `input` trong khối `train` là dữ liệu chứ không phải tham
//! số, dòng `trained parameters` trên stderr, dòng loss in ngay trong lúc huấn
//! luyện, đường dẫn `save_checkpoint` kiểm trước khi chạy, thân decode có
//! trạng thái chạy qua cả prompt, tên biến trùng tên
//! vùng nhớ, và số head của `rope`. Chỉ chạy binary `mll` qua `CARGO_BIN_EXE_mll`.

use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, read_checkpoint, write_checkpoint};
use mll_core::dtype::DType;

/// (mã thoát, stdout, stderr).
type Outcome = (i32, String, String);

/// Thư mục tạm riêng của một ca, xóa khi rơi khỏi phạm vi.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "mll_cli_fixes1226_{}_{tag}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("tạo thư mục tạm của ca");
        CaseDir(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn files(&self) -> Vec<String> {
        let mut names: Vec<String> = std::fs::read_dir(&self.0)
            .expect("đọc thư mục ca")
            .map(|e| e.expect("mục").file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }
}

impl Drop for CaseDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn command(dir: &CaseDir, source: &str, args: &[&str]) -> Command {
    let program = dir.path("p.mll");
    std::fs::write(&program, source).expect("ghi chương trình");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mll"));
    cmd.current_dir(&dir.0).arg("run").args(args).arg(&program);
    cmd
}

fn run(dir: &CaseDir, source: &str, args: &[&str]) -> Outcome {
    let out = command(dir, source, args).output().expect("chạy mll");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn f32_tensor(name: &str, shape: &[i64], values: &[f32]) -> CheckpointTensor {
    CheckpointTensor {
        name: name.to_string(),
        dtype: DType::F32,
        shape: shape.to_vec(),
        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

fn read_f32(path: &Path, name: &str) -> Vec<f32> {
    let tensors = read_checkpoint(path).expect("đọc checkpoint");
    let t = tensors.iter().find(|t| t.name == name).expect(name);
    t.data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

const X: [f32; 8] = [1.0, 2.0, -1.0, 0.5, 0.25, -2.0, 3.0, 1.0];

/// Hồi quy t = x @ [2, -1]; `data` là từ khóa đứng trước khai báo x và t.
fn regression(data: &str, epochs: u32) -> String {
    format!(
        "train R on C {{\n    can_fail: true\n    optimizer: AdamW {{ lr: 0.05, weight_decay: 0.0 }}\n    epochs: {epochs}\n    {data}x: f32[4, 2]\n    {data}t: f32[4, 1]\n    w: f32[2, 1]\n    load_checkpoint(\"d.ckpt\", x, t, w)\n    y = x @ w\n    e = y - t\n    s = e * e\n    l = mean(s)\n    backward(l)\n    save_checkpoint(\"o.ckpt\", x, t, w)\n}}\n"
    )
}

fn write_regression_data(dir: &CaseDir) -> Vec<f32> {
    let t: Vec<f32> = X.chunks(2).map(|r| 2.0 * r[0] - r[1]).collect();
    write_checkpoint(
        &dir.path("d.ckpt"),
        &[
            f32_tensor("x", &[4, 2], &X),
            f32_tensor("t", &[4, 1], &t),
            f32_tensor("w", &[2, 1], &[0.0, 0.0]),
        ],
    )
    .expect("ghi dữ liệu");
    t
}

#[test]
fn train_input_is_data_and_only_the_weight_is_trained() {
    let dir = CaseDir::new("input");
    let t = write_regression_data(&dir);
    let (rc, out, err) = run(&dir, &regression("input ", 600), &[]);
    assert_eq!(rc, 0, "{err}");
    let o = dir.path("o.ckpt");
    assert_eq!(read_f32(&o, "x"), X);
    assert_eq!(read_f32(&o, "t"), t);
    let w = read_f32(&o, "w");
    assert!(
        (w[0] - 2.0).abs() < 1e-2 && (w[1] + 1.0).abs() < 1e-2,
        "w = {w:?}"
    );
    assert!(out.contains("param w: "), "{out}");
    assert!(
        !out.contains("param x: ") && !out.contains("param t: "),
        "{out}"
    );
    assert!(err.contains("trained parameters: w\n"), "{err}");
}

#[test]
fn trained_parameters_line_names_every_updated_tensor() {
    let dir = CaseDir::new("listed");
    write_regression_data(&dir);
    let (rc, _, err) = run(&dir, &regression("", 1), &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(err.contains("trained parameters: x, t, w\n"), "{err}");
}

#[test]
fn train_input_without_a_value_is_reported_as_input_not_parameter() {
    let dir = CaseDir::new("unfilled");
    let src = "train R on C {\n    can_fail: true\n    optimizer: AdamW { lr: 0.1 }\n    input x: f32[2, 2]\n    w: f32[2, 1] = ones()\n    y = x @ w\n    l = mean(y)\n    backward(l)\n}\n";
    let (rc, _, err) = run(&dir, src, &[]);
    assert_eq!(rc, 0, "{err}");
    assert!(
        err.contains("no value provided for input tensor(s) x"),
        "{err}"
    );
    assert!(err.contains("trained parameters: w\n"), "{err}");
}

#[test]
fn train_input_may_be_the_dataset_field() {
    let dir = CaseDir::new("dataset");
    mll_core::data::write_tok(&dir.path("d.tok"), &[1, 2, 3, 0, 1]).expect("ghi tok");
    let src = |kw: &str| {
        format!(
            "dataset D {{\n    source: \"d.tok\"\n    format: \"tok\"\n    input: i64[seq <= 4]\n    target: i64[seq <= 4]\n}}\ntrain M on D {{\n    can_fail: true\n    optimizer: AdamW {{ lr: 0.1 }}\n    {kw}input: i64[4]\n    {kw}target: i64[4]\n    w: f32[4, 4] = normal(0.1, 1)\n    z = embedding(input, w)\n    l = cross_entropy(z, target)\n    backward(l)\n}}\n"
        )
    };
    let plain = run(&dir, &src(""), &[]);
    assert_eq!(plain.0, 0, "{}", plain.2);
    assert_eq!(run(&dir, &src("input "), &[]), plain);
}

#[test]
fn train_input_cannot_be_assigned_and_output_stays_infer_only() {
    let dir = CaseDir::new("readonly");
    let src = "train R on C {\n    can_fail: true\n    input x: f32[2, 2]\n    x = x + x\n}\n";
    let (rc, _, err) = run(&dir, src, &[]);
    assert_eq!(rc, 1);
    assert!(err.contains("U-0302"), "{err}");
    let src = "train R on C {\n    can_fail: true\n    output x: f32[2, 2]\n}\n";
    let (rc, _, err) = run(&dir, src, &[]);
    assert_eq!(rc, 1);
    assert!(err.contains("parse error at line 3"), "{err}");
}

/// 20000 dòng loss vượt bộ đệm pipe, nên tiến trình không thể xong khi mới chỉ
/// đọc một dòng: thấy dòng đầu mà chưa có checkpoint nghĩa là in trong lúc chạy.
#[test]
fn loss_lines_are_printed_while_training_runs() {
    let dir = CaseDir::new("live");
    write_regression_data(&dir);
    let mut child = command(&dir, &regression("", 20000), &[])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("chạy mll");
    let mut lines = BufReader::new(child.stdout.take().expect("stdout"));
    let mut seen = String::new();
    while !seen.contains("step 1: loss = ") {
        assert_ne!(lines.read_line(&mut seen).expect("đọc"), 0, "{seen}");
    }
    let saved_early = dir.path("o.ckpt").exists();
    let mut rest = String::new();
    lines.read_to_string(&mut rest).expect("đọc hết");
    assert!(child.wait().expect("chờ").success());
    assert!(
        !saved_early,
        "checkpoint đã ghi trước khi dòng loss đầu hiện"
    );
    assert_eq!(rest.matches("\nstep ").count() + 1, 19999);
    assert!(rest.contains("checkpoint saved (o.ckpt, "), "{rest:.200}");
}

#[test]
fn closed_stdout_does_not_lose_the_checkpoint() {
    let dir = CaseDir::new("closed");
    write_regression_data(&dir);
    let mut child = command(&dir, &regression("", 300), &[])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("chạy mll");
    drop(child.stdout.take());
    let out = child.wait_with_output().expect("chờ");
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("cannot write report"), "{err}");
    let w = read_f32(&dir.path("o.ckpt"), "w");
    assert!(w[0] > 0.5, "w = {w:?}");
}

/// idx = 99 vượt bảng 4 hàng nên lượt chạy sẽ báo D-0401; đường dẫn lưu hỏng
/// phải được báo trước đó.
fn bad_index_program(save: &str) -> String {
    format!(
        "train R on C {{\n    can_fail: true\n    idx: i64[1]\n    w: f32[4, 2]\n    load_checkpoint(\"i.ckpt\", idx, w)\n    e = embedding(idx, w)\n    save_checkpoint(\"{save}\", e)\n}}\n"
    )
}

#[test]
fn bad_save_path_is_reported_before_anything_runs() {
    let dir = CaseDir::new("savepath");
    let idx = CheckpointTensor {
        name: "idx".to_string(),
        dtype: DType::I64,
        shape: vec![1],
        data: 99i64.to_le_bytes().to_vec(),
    };
    write_checkpoint(
        &dir.path("i.ckpt"),
        &[idx, f32_tensor("w", &[4, 2], &[1.0; 8])],
    )
    .expect("ghi");
    std::fs::create_dir(dir.path("sub")).expect("tạo thư mục");
    for save in ["missing/o.ckpt", "sub"] {
        let (rc, out, err) = run(&dir, &bad_index_program(save), &[]);
        assert_eq!((rc, out.as_str()), (1, ""), "{err}");
        assert!(
            err.contains("D-0406") && err.contains(save),
            "{save}: {err}"
        );
    }
    // Đường dẫn tốt: lỗi lúc chạy vẫn là D-0401, file cũ giữ nguyên, không sót
    // file thử.
    std::fs::write(dir.path("old.ckpt"), b"old").expect("ghi");
    let (rc, _, err) = run(&dir, &bad_index_program("old.ckpt"), &[]);
    assert_eq!(rc, 1);
    assert!(err.contains("D-0401"), "{err}");
    assert_eq!(std::fs::read(dir.path("old.ckpt")).expect("đọc"), b"old");
    assert_eq!(dir.files(), ["i.ckpt", "old.ckpt", "p.mll", "sub"]);
}

/// Thân có trạng thái khi `carry`, không thì mỗi bước chỉ phụ thuộc `s.last`.
fn decode_program(carry: bool) -> String {
    let (init, step) = if carry {
        ("    h = a + a\n", "            h = h + x\n")
    } else {
        ("", "            h = x + a\n")
    };
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 8]\n    output tokens: i64[gen <= 8]\n    wte: f32[4, 3]\n    w_out: f32[3, 4]\n    a: f32[1, 3]\n{init}    sequence s from prompt {{\n        repeat 3 times {{\n            x = embedding(s.last, wte)\n{step}            logits = h @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n        }}\n    }}\n}}\n"
    )
}

/// Mẫu điền sẵn: hàng t của wte là 3t + [1, 2, 3], a = [1, 2, 3], argmax luôn là 3.
/// Có trạng thái: h = 2a + x1 + x2 + x3 sau prompt, rồi thêm x3 hai lần.
#[test]
fn stateful_decode_runs_over_the_whole_prompt() {
    let dir = CaseDir::new("stateful");
    for (carry, prompt, line) in [
        (true, &[1i64, 2, 3][..], "h = h + x: [43.0 50.0 57.0]"),
        (true, &[3][..], "h = h + x: [32.0 37.0 42.0]"),
        (false, &[1, 2, 3][..], "h = x + a: [11.0 13.0 15.0]"),
    ] {
        mll_core::data::write_tok(&dir.path("p.tok"), prompt).expect("ghi tok");
        let (rc, out, err) = run(&dir, &decode_program(carry), &["--input", "prompt=p.tok"]);
        assert_eq!(rc, 0, "{err}");
        assert!(out.contains(line), "carry={carry} prompt={prompt:?}: {out}");
        assert!(out.contains("tokens: [3 3 3]"), "{out}");
        assert!(!err.contains("prompt tokens"), "{err}");
    }
}

#[test]
fn region_names_are_ordinary_variable_names() {
    let dir = CaseDir::new("names");
    for name in ["weights", "grads", "staging", "scratch", "step"] {
        for block in ["train T on C", "infer T"] {
            let src = format!(
                "{block} {{\n    can_fail: true\n    a: f32[2, 2]\n    {name} = softmax(a)\n    y = {name} @ a\n}}\n"
            );
            let (rc, out, err) = run(&dir, &src, &[]);
            assert_eq!(rc, 0, "{block} {name}: {err}");
            assert!(out.contains(&format!("y = {name} @ a: [")), "{out}");
        }
    }
}

/// Chương trình quay `x: f32[3, 8]` với `heads` head; bảng có `rows` hàng.
fn rope_program(rows: usize, half: usize, heads: &str) -> String {
    format!(
        "train G on D {{\n    can_fail: true\n    x: f32[3, 8]\n    c: f32[{rows}, {half}]\n    s: f32[{rows}, {half}]\n    load_checkpoint(\"in.ckpt\")\n    y = rope(x, c, s{heads})\n    save_checkpoint(\"y.ckpt\", y)\n}}\n"
    )
}

/// Chạy [`rope_program`] ở một làn; bảng là cos, sin của góc 0.1·(i + 1).
fn run_rope(lane: &str, rows: usize, half: usize, heads: &str) -> (Vec<f32>, [Vec<f32>; 3]) {
    let dir = CaseDir::new("rope");
    let x: Vec<f32> = (0..24).map(|i| (i as f32 * 0.7).sin()).collect();
    let angle = |i: usize| 0.1 * (i + 1) as f32;
    let c: Vec<f32> = (0..rows * half).map(|i| angle(i).cos()).collect();
    let s: Vec<f32> = (0..rows * half).map(|i| angle(i).sin()).collect();
    let table = [rows as i64, half as i64];
    write_checkpoint(
        &dir.path("in.ckpt"),
        &[
            f32_tensor("x", &[3, 8], &x),
            f32_tensor("c", &table, &c),
            f32_tensor("s", &table, &s),
        ],
    )
    .expect("ghi in.ckpt");
    let out = command(&dir, &rope_program(rows, half, heads), &[])
        .env("MLL_KERNEL_PATH", lane)
        .output()
        .expect("chạy mll");
    assert!(
        out.status.success(),
        "{lane}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    (read_f32(&dir.path("y.ckpt"), "y"), [x, c, s])
}

/// Mỗi head quay riêng: cặp (i, i + D/2) nằm trong head, mọi head dùng chung
/// bảng cos, sin rộng D/2 của hàng.
#[test]
fn rope_with_heads_rotates_inside_each_head() {
    for lane in ["ref", "fast"] {
        for (rows, heads) in [(3, 2), (1, 2), (3, 4)] {
            let (d, half) = (8 / heads, 4 / heads);
            let (y, [x, c, s]) = run_rope(lane, rows, half, &format!(", {heads}"));
            for (i, got) in y.iter().enumerate() {
                let (row, j) = (i / 8, i % d);
                let t = (row % rows) * half + j % half;
                let want = if j < half {
                    x[i] * c[t] - x[i + half] * s[t]
                } else {
                    x[i] * c[t] + x[i - half] * s[t]
                };
                assert!(
                    (got - want).abs() < 1e-6,
                    "{lane} heads={heads} rows={rows} [{i}]: {got} != {want}"
                );
            }
        }
        assert_eq!(run_rope(lane, 3, 4, ", 1").0, run_rope(lane, 3, 4, "").0);
    }
}

/// Mẫu tự điền: a = w = [1 2 3 4], c = s = 1. Loss sum(y·w) cho
/// grad = [w0 + w1, w1 - w0, w2 + w3, w3 - w2] khi quay trong từng head.
#[test]
fn rope_with_heads_backpropagates_inside_each_head() {
    let source = "train G on D {\n    can_fail: true\n    a: f32[1, 4]\n    w: f32[1, 4]\n    c: f32[1, 1]\n    s: f32[1, 1]\n    y = rope(a, c, s, 2)\n    z = y * w\n    l = sum(z)\n    backward(l)\n}\n";
    let (code, out, err) = run(&CaseDir::new("rope_grad"), source, &[]);
    assert_eq!(code, 0, "{err}");
    assert!(
        out.contains("y = rope(a, c, s, 2): [-1.0 3.0 -1.0 7.0]"),
        "{out}"
    );
    assert!(out.contains("grad a: [3.0 1.0 7.0 1.0]"), "{out}");
}

#[test]
fn rope_rejects_heads_that_do_not_fit() {
    for (half, heads, want) in [
        (4, ", 0", "heads"),
        (4, ", -1", "heads"),
        (4, ", 3", "heads 3"),
        (4, ", 8", "heads 8"),
        (4, ", 2", "heads 2"),
        (4, ", 1.5", "heads"),
        (4, ", x", "heads"),
        (4, ", 1, 1", "argument"),
    ] {
        let source = rope_program(3, half, heads);
        let (code, out, err) = run(&CaseDir::new("rope_bad"), &source, &[]);
        assert_ne!(code, 0, "{heads}: {out}");
        assert!(err.contains(want), "{heads}: {err}");
        assert!(!err.contains("ICE"), "{heads}: {err}");
    }
}

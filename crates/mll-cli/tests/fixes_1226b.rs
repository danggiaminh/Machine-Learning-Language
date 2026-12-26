//! Kiểm thử `mll run` cho các phát hiện mức vừa và thấp của đợt phân tích
//! 2026-12-26: đạo hàm của `relu`, `maximum`, `minimum`; vị trí và giá trị của chỉ
//! số ngoài miền; token ngoài vocab báo trước khi chạy; số có số mũ; cảnh báo dữ
//! liệu thay thế; dòng `grad` của tên gán lại; khai trùng; stderr hỏng; giới hạn
//! bộ nhớ và số luồng của tiến trình; và lời của vài thông báo lỗi.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, write_checkpoint};
use mll_core::data::write_tok;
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
            "mll_cli_fixes1226b_{}_{tag}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("tạo thư mục tạm của ca");
        CaseDir(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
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

fn outcome(cmd: &mut Command) -> Outcome {
    let out = cmd.output().expect("chạy mll");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn run(dir: &CaseDir, source: &str, args: &[&str]) -> Outcome {
    outcome(&mut command(dir, source, args))
}

/// Chạy qua `sh` sau khi đặt một giới hạn của tiến trình (`ulimit ...`).
fn run_limited(dir: &CaseDir, source: &str, limit: &str) -> Outcome {
    let program = dir.path("p.mll");
    std::fs::write(&program, source).expect("ghi chương trình");
    let mut cmd = Command::new("sh");
    cmd.current_dir(&dir.0)
        .args([
            "-c",
            &format!("{limit}; exec \"$0\" run --no-tensors \"$1\""),
        ])
        .arg(env!("CARGO_BIN_EXE_mll"))
        .arg(&program);
    outcome(&mut cmd)
}

fn f32_tensor(name: &str, shape: &[i64], values: &[f32]) -> CheckpointTensor {
    CheckpointTensor {
        name: name.to_string(),
        dtype: DType::F32,
        shape: shape.to_vec(),
        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

fn save(path: &Path, tensors: &[CheckpointTensor]) {
    write_checkpoint(path, tensors).expect("ghi checkpoint");
}

/// Mã lỗi, các đoạn phải có, và `span` nếu cần.
fn expect_error(out: &Outcome, code: &str, parts: &[&str], span: Option<&str>) {
    let (exit, stdout, stderr) = out;
    assert_ne!(*exit, 0, "{stdout}\n{stderr}");
    assert!(stderr.starts_with(code), "{stderr}");
    for part in parts {
        assert!(stderr.contains(part), "thiếu {part:?} trong:\n{stderr}");
    }
    if let Some(span) = span {
        assert!(
            stderr.lines().any(|l| l.trim() == format!("span: {span}")),
            "thiếu span {span}:\n{stderr}"
        );
    }
}

// ---- relu, maximum, minimum ----

/// Giá trị và đạo hàm, theo quy ước thông dụng (hai phần tử bằng nhau: mỗi bên
/// nhận một nửa; relu tại 0 có đạo hàm 0). `k` nhân từng phần tử nên grad của mỗi ô
/// nhìn thấy riêng.
#[test]
fn relu_maximum_minimum_values_and_gradients() {
    let dir = CaseDir::new("act");
    let rows: [&[f32]; 3] = [
        &[1.0, -2.0, 3.0, 0.0],
        &[2.0, -3.0, 3.0, -1.0],
        &[1.0, 2.0, 4.0, 8.0],
    ];
    let named = ["a", "b", "k"].map(String::from);
    let tensors: Vec<_> = named
        .iter()
        .zip(rows)
        .map(|(n, v)| f32_tensor(n, &[1, 4], v))
        .collect();
    save(&dir.path("d.ckpt"), &tensors);
    for (call, value, grads) in [
        (
            "maximum(a, b)",
            "[2.0 -2.0 3.0 0.0]",
            &["grad a: [0.0 2.0 2.0 8.0]", "grad b: [1.0 0.0 2.0 0.0]"][..],
        ),
        (
            "minimum(a, b)",
            "[1.0 -3.0 3.0 -1.0]",
            &["grad a: [1.0 0.0 2.0 0.0]", "grad b: [0.0 2.0 2.0 8.0]"][..],
        ),
        (
            "relu(a)",
            "[1.0 0.0 3.0 0.0]",
            &["grad a: [1.0 0.0 4.0 0.0]"][..],
        ),
    ] {
        let src = format!(
            "train T on D {{\n    can_fail: true\n    a: f32[1, 4]\n    b: f32[1, 4]\n    k: f32[1, 4]\n    load_checkpoint(\"d.ckpt\")\n    m = {call}\n    s = m * k\n    u = s + b\n    l = sum({})\n    backward(l)\n}}\n",
            if call.contains('b') { "s" } else { "u" }
        );
        for path in ["ref", "fast"] {
            let (code, stdout, stderr) =
                outcome(command(&dir, &src, &[]).env("MLL_KERNEL_PATH", path));
            assert_eq!(code, 0, "{call} {path}: {stderr}");
            for want in std::iter::once(format!("m = {call}: {value}"))
                .chain(grads.iter().map(|g| g.to_string()))
            {
                assert!(
                    stdout.lines().any(|l| l == want),
                    "{call} {path}: thiếu {want:?}\n{stdout}"
                );
            }
        }
    }
}

/// `relu` là op theo hàng như `silu`: chạy được cả trong thân sinh token có cache.
#[test]
fn relu_works_in_a_cached_decode_body() {
    let dir = CaseDir::new("relu_kv");
    let src = cached_decode(
        "            h = relu(x)\n            kv.append(keep h, keep h)\n            y = attend(h, kv, 1.0)\n            n = argmax(y)\n            out.append(keep n)\n",
    );
    write_tok(&dir.path("p.tok"), &[1, 2, 3]).expect("ghi prompt");
    let (code, _, stderr) = run(&dir, &src, &["--input", "prompt=p.tok"]);
    assert_eq!(code, 0, "{stderr}");
}

// ---- Chỉ số ngoài miền ----

/// Thân sinh token có `KvCache`; dòng đầu của `body` là dòng 10.
fn cached_decode(body: &str) -> String {
    format!(
        "infer I {{\n    can_fail: true\n    input prompt: i64[seq <= 80]\n    output out: i64[gen <= 4]\n    w: f32[8, 8]\n    sequence s from prompt {{\n        kv: KvCache {{ max_tokens: 96, heads: 2, head_dim: 4 }}\n        repeat 4 times {{\n            x = embedding(s.last, w)\n{body}        }}\n    }}\n}}\n"
    )
}

const ATTEND: &str = "            kv.append(keep x, keep x)\n            y = attend(x, kv, 1.0)\n            n = argmax(y)\n            out.append(keep n)\n";

/// Prompt ngắn đi từng token; prompt dài đi theo khối nhiều hàng.
#[test]
fn prompt_token_outside_the_vocab_is_named() {
    let dir = CaseDir::new("prompt_oov");
    for len in [3usize, 70] {
        let mut prompt: Vec<i64> = (0..len as i64).map(|i| i % 8).collect();
        prompt[len - 2] = 99;
        write_tok(&dir.path("p.tok"), &prompt).expect("ghi prompt");
        let out = run(&dir, &cached_decode(ATTEND), &["--input", "prompt=p.tok"]);
        expect_error(
            &out,
            "D-0401",
            &["99", "[0, 8)", &format!("prompt token {}", len - 2)],
            Some("9:13"),
        );
    }
}

/// Embedding, cross_entropy và cast nêu tensor, vị trí, giá trị và miền.
#[test]
fn index_errors_name_tensor_position_value_and_bound() {
    let dir = CaseDir::new("index");
    let ints = |name: &str, shape: &[i64], v: &[i64]| CheckpointTensor {
        name: name.to_string(),
        dtype: DType::I64,
        shape: shape.to_vec(),
        data: v.iter().flat_map(|v| v.to_le_bytes()).collect(),
    };
    save(
        &dir.path("d.ckpt"),
        &[
            ints("idx", &[4], &[0, 1, -7, 2]),
            ints("t", &[4], &[0, 1, 2, 5]),
            f32_tensor("x", &[1, 3], &[1.0, 3.0e9, f32::NAN]),
        ],
    );
    let block = |fields: &str, names: &str, body: &str| {
        format!(
            "train T on D {{\n    can_fail: true\n{fields}    load_checkpoint(\"d.ckpt\", {names})\n{body}}}\n"
        )
    };
    let cases = [
        (
            block(
                "    idx: i64[4]\n    w: f32[5, 5]\n",
                "idx",
                "    a = w + w\n    e = embedding(idx, a)\n",
            ),
            ["idx", "-7", "position 2", "[0, 5)"],
            "7:5",
        ),
        (
            block(
                "    t: i64[4]\n    z: f32[4, 5]\n",
                "t",
                "    a = z + z\n    l = cross_entropy(a, t)\n",
            ),
            ["t", "value 5", "position 3", "[0, 5)"],
            "7:5",
        ),
        (
            block("    x: f32[1, 3]\n", "x", "    i = cast(x, i32)\n"),
            ["x", "3000000000", "position 1", "i32"],
            "5:5",
        ),
    ];
    for (src, parts, span) in &cases {
        for path in ["ref", "fast"] {
            let out = outcome(command(&dir, src, &[]).env("MLL_KERNEL_PATH", path));
            expect_error(&out, "D-0401", parts, Some(span));
        }
    }
}

const TOK_TRAIN: &str = "dataset C {\n    source: \"c.tok\"\n    format: \"tok\"\n    input: i64[seq <= 4]\n    target: i64[seq <= 4]\n}\ntrain M on C {\n    can_fail: true\n    optimizer: AdamW { lr: 0.01 }\n    epochs: 1\n    input: i64[4]\n    target: i64[4]\n    w: f32[8, 8] = normal(0.1, 1)\n    x = embedding(input, w)\n    loss = cross_entropy(x, target)\n    backward(loss)\n}\n";

/// Token sai nằm ở khối thứ ba của dữ liệu: báo trước bước đầu, không phải khi
/// huấn luyện chạm tới. Token cuối file chỉ được đọc làm nhãn, cũng được kiểm.
#[test]
fn dataset_token_outside_the_vocab_is_found_before_training() {
    let dir = CaseDir::new("dataset_oov");
    let mut tokens: Vec<i64> = (0..13).map(|i| i % 8).collect();
    tokens[10] = 57;
    write_tok(&dir.path("c.tok"), &tokens).expect("ghi tok");
    let out = run(&dir, TOK_TRAIN, &[]);
    expect_error(&out, "D-0401", &["c.tok", "token 10", "57", "[0, 8)"], None);
    assert!(!out.1.contains("step 1"), "{}", out.1);

    let mut tokens: Vec<i64> = (0..13).map(|i| i % 8).collect();
    tokens[12] = -1;
    write_tok(&dir.path("c.tok"), &tokens).expect("ghi tok");
    let out = run(&dir, TOK_TRAIN, &[]);
    expect_error(&out, "D-0401", &["c.tok", "token 12", "-1", "[0, 8)"], None);
}

// ---- Ngôn ngữ ----

/// `3e-4` cho đúng kết quả của `0.0003`.
#[test]
fn learning_rate_may_use_an_exponent() {
    let dir = CaseDir::new("exponent");
    write_tok(
        &dir.path("c.tok"),
        &(0..13).map(|i| i % 8).collect::<Vec<_>>(),
    )
    .expect("ghi tok");
    let plain = run(&dir, &TOK_TRAIN.replace("0.01", "0.0003"), &[]);
    let exponent = run(&dir, &TOK_TRAIN.replace("0.01", "3e-4"), &[]);
    assert_eq!(plain.0, 0, "{}", plain.2);
    assert_eq!(exponent, plain);
}

/// Có optimizer mà không dataset hay checkpoint nào nạp token và nhãn: cảnh báo.
#[test]
fn stand_in_tokens_and_labels_are_warned_about_when_training() {
    let dir = CaseDir::new("standin");
    let src = "train T on D {\n    can_fail: true\n    optimizer: AdamW { lr: 0.001 }\n    idx: i64[4]\n    t: i64[4]\n    w: f32[5, 5] = normal(0.1, 1)\n    x = embedding(idx, w)\n    loss = cross_entropy(x, t)\n    backward(loss)\n}\n";
    let (code, _, stderr) = run(&dir, src, &[]);
    assert_eq!(code, 0, "{stderr}");
    assert!(
        stderr
            .lines()
            .any(|l| l.starts_with("warning:") && l.contains("idx, t")),
        "{stderr}"
    );
}

/// `h` cuối cùng là hằng (không có trong đồ thị đạo hàm) thì không in `grad h` của
/// giá trị cũ.
#[test]
fn no_grad_line_for_an_overwritten_value() {
    let dir = CaseDir::new("grad");
    let src = "train T on D {\n    can_fail: true\n    a: f32[2, 2]\n    k: i32[2, 2]\n    h = a * a\n    loss = sum(h)\n    h = cast(k, f32)\n    backward(loss)\n}\n";
    let (code, stdout, stderr) = run(&dir, src, &[]);
    assert_eq!(code, 0, "{stderr}");
    assert!(stdout.contains("grad a: "), "{stdout}");
    assert!(!stdout.contains("grad h"), "{stdout}");
}

// ---- Môi trường ----

/// stderr đã đóng: chạy như thường, báo cáo vẫn ra stdout.
#[test]
fn closed_stderr_does_not_lose_the_report() {
    let dir = CaseDir::new("stderr");
    let src = "train T on D {\n    can_fail: true\n    a: f32[2, 2]\n    b = a * a\n}\n";
    let full = std::fs::OpenOptions::new()
        .write(true)
        .open("/dev/full")
        .expect("mở /dev/full");
    let out = command(&dir, src, &[])
        .stderr(Stdio::from(full))
        .output()
        .expect("chạy mll");
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert_eq!(out.status.code(), Some(0), "{stdout}");
    assert!(
        stdout.contains("b = a * a: [1.0 4.0; 9.0 16.0]"),
        "{stdout}"
    );
}

/// Không gian địa chỉ không đủ cho arena: lỗi có mã, không phải abort.
#[test]
fn address_space_limit_is_a_coded_error() {
    let dir = CaseDir::new("vlimit");
    // Arena khoảng 800 MB trong giới hạn 512 MB.
    let src =
        "train T on D {\n    can_fail: true\n    a: f32[10000, 10000]\n    b = scale(a, 2.0)\n}\n";
    let out = run_limited(&dir, src, "ulimit -v 512000");
    assert_eq!(out.0, 1, "{}", out.2);
    expect_error(&out, "R-0111", &["cannot be allocated"], None);
}

/// Không tạo được luồng nào: tính tuần tự, cùng kết quả.
#[test]
fn thread_limit_falls_back_to_sequential() {
    let dir = CaseDir::new("nproc");
    let src = "train T on D {\n    can_fail: true\n    a: f32[600, 600]\n    b = a + a\n    s = sum(b)\n}\n";
    let (code, _, stderr) = run_limited(&dir, src, "ulimit -u 1");
    assert_eq!(code, 0, "{stderr}");
    assert!(!stderr.contains("panicked"), "{stderr}");
}

// ---- Lời thông báo ----

/// Lỗi đọc file `.mll` có mã riêng; không còn chữ nội bộ.
#[test]
fn missing_program_file_has_its_own_code() {
    let dir = CaseDir::new("missing");
    let out = outcome(
        Command::new(env!("CARGO_BIN_EXE_mll"))
            .arg("run")
            .arg(dir.path("none.mll")),
    );
    assert_eq!(out.0, 2);
    expect_error(&out, "D-0407", &["cannot read", "none.mll"], None);
    assert!(!out.2.contains("pending"), "{}", out.2);
}

/// Mỗi thông báo nói đúng chỗ sai và cách viết đúng.
#[test]
fn messages_point_at_the_actual_mistake() {
    let dir = CaseDir::new("messages");
    let tail = "            y = attend(x, kv, 1.0)\n            n = argmax(y)\n            out.append(keep n)\n";
    let paged = |hq: &str, hkv: &str| {
        format!(
            "train M on C {{\n    can_fail: true\n    k: f32[2, 4]\n    v: f32[2, 4]\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    tp: i32[2, 1]\n    cl: i32[2, 1]\n    paged_kv_write(k, v, bt, ts, tp, {hkv}, 2)\n    y = paged_attention(q, bt, ts, cl, 0, {hq}, 1, 2)\n}}\n"
        )
    };
    for (src, parts, span) in [
        (
            cached_decode(&format!(
                "            r = kv.append(keep x, keep x)\n{tail}"
            )),
            &["`kv.append(...)`", "statement"][..],
            "10:17",
        ),
        (
            cached_decode(&format!(
                "            kv.append(keep softmax(x), keep x)\n{tail}"
            )),
            &["tensor name", "on its own line"][..],
            "10:13",
        ),
        (
            cached_decode(&format!(
                "            kv.append(keep x, keep x)\n            z = keep softmax(x)\n{tail}"
            )),
            &["`keep`", "z = "][..],
            "11:13",
        ),
        (paged("-1", "1"), &["h_q", "found -1"][..], "11:5"),
        (paged("1", "-3"), &["h_kv", "found -3"][..], "10:5"),
    ] {
        let out = run(&dir, &src, &[]);
        assert!(
            out.2.starts_with("U-") || out.2.starts_with("N-0043"),
            "{}",
            out.2
        );
        expect_error(&out, "", parts, Some(span));
    }
}

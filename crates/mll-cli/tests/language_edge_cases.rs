//! Kiểm thử hồi quy của `mll run`:
//! embedding idx hai chiều, trạng thái qua vòng decode, autocast và checkpoint
//! không danh sách tên, tên trùng giữa các khối, cấu hình trang khác nhau,
//! NaN f32 sang bf16, biểu thức quá sâu, bảng trang nạp từ checkpoint,
//! `load_checkpoint` không danh sách trong decode, và các ca biên khác.
//! Kỳ vọng tính tay từ ngữ nghĩa của ngôn ngữ, không lấy từ đầu ra của cài đặt.
//! Ca đỏ nghĩa là lỗi còn đó, không nới assert để xanh.
//! Chỉ chạy binary `mll` qua `CARGO_BIN_EXE_mll`.

use std::ffi::OsString;
use std::os::unix::ffi::OsStringExt;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use mll_core::checkpoint::{CheckpointTensor, read_checkpoint, write_checkpoint};
use mll_core::dtype::DType;

/// (mã thoát, stdout, stderr).
type Outcome = (i32, String, String);

/// Thư mục tạm riêng của một ca. Rơi khỏi phạm vi là xóa, nên không rò file.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "mll_cli_fixes1224d_{}_{tag}_{n}",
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

/// Chạy `mll` với đối số đã dựng sẵn trong thư mục ca, kèm biến môi trường tùy chọn.
fn run_args(dir: &CaseDir, args: &[OsString], envs: &[(&str, &str)]) -> Outcome {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mll"));
    cmd.current_dir(&dir.0).args(args);
    for (key, value) in envs {
        cmd.env(key, value);
    }
    let out = cmd.output().expect("chạy binary mll");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Ghi `source` thành `name` rồi chạy `mll run [flags] <name>`. Cwd là thư mục ca.
/// `envs` đặt biến môi trường, ví dụ `MLL_KERNEL_PATH` để chọn lane `ref` hoặc `fast`.
fn run_in(
    dir: &CaseDir,
    name: &str,
    source: &str,
    flags: &[&str],
    envs: &[(&str, &str)],
) -> Outcome {
    let program = dir.path(name);
    std::fs::write(&program, source).expect("ghi chương trình");
    let mut args: Vec<OsString> = vec![OsString::from("run")];
    args.extend(flags.iter().map(|f| OsString::from(*f)));
    args.push(program.into_os_string());
    run_args(dir, &args, envs)
}

/// Chạy như `run_in` nhưng không đợi vô hạn: spawn, hỏi `try_wait` mỗi 20 ms, quá 30 giây thì
/// kill và panic. Dùng cho ca có thể treo khi lỗi còn đó.
fn run_limited(dir: &CaseDir, name: &str, source: &str, flags: &[&str]) -> Outcome {
    let program = dir.path(name);
    std::fs::write(&program, source).expect("ghi chương trình");
    let out_path = dir.path("limited.stdout");
    let err_path = dir.path("limited.stderr");
    let mut child = Command::new(env!("CARGO_BIN_EXE_mll"))
        .current_dir(&dir.0)
        .arg("run")
        .args(flags)
        .arg(&program)
        .stdout(Stdio::from(
            std::fs::File::create(&out_path).expect("tạo file stdout của ca"),
        ))
        .stderr(Stdio::from(
            std::fs::File::create(&err_path).expect("tạo file stderr của ca"),
        ))
        .spawn()
        .expect("khởi chạy binary mll");
    let deadline = Instant::now() + Duration::from_secs(30);
    let status = loop {
        match child.try_wait().expect("hỏi trạng thái tiến trình") {
            Some(status) => break status,
            None => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    panic!(
                        "mll run treo quá 30 giây với chương trình {}",
                        program.display()
                    );
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    };
    let stdout = std::fs::read_to_string(&out_path).unwrap_or_default();
    let stderr = std::fs::read_to_string(&err_path).unwrap_or_default();
    (status.code().unwrap_or(-1), stdout, stderr)
}

/// Tensor f32 của checkpoint, giá trị little-endian.
fn f32_tensor(name: &str, shape: &[i64], vals: &[f32]) -> CheckpointTensor {
    CheckpointTensor {
        name: name.to_string(),
        dtype: DType::F32,
        shape: shape.to_vec(),
        data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// Tensor f32 của checkpoint từ mẫu bit thô, để nạp đúng các mẫu NaN.
fn f32_bits_tensor(name: &str, shape: &[i64], bits: &[u32]) -> CheckpointTensor {
    CheckpointTensor {
        name: name.to_string(),
        dtype: DType::F32,
        shape: shape.to_vec(),
        data: bits.iter().flat_map(|b| b.to_le_bytes()).collect(),
    }
}

/// Tensor i32 của checkpoint, giá trị little-endian.
fn i32_tensor(name: &str, shape: &[i64], vals: &[i32]) -> CheckpointTensor {
    CheckpointTensor {
        name: name.to_string(),
        dtype: DType::I32,
        shape: shape.to_vec(),
        data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// Ghi checkpoint `name` trong thư mục ca.
fn write_ckpt(dir: &CaseDir, name: &str, tensors: &[CheckpointTensor]) {
    write_checkpoint(&dir.path(name), tensors).expect("ghi checkpoint");
}

/// Ghi file token `name` trong thư mục ca.
fn write_tok(dir: &CaseDir, name: &str, tokens: &[i64]) {
    mll_core::data::write_tok(&dir.path(name), tokens).expect("ghi tok");
}

/// wte = I (8x8), w_out hoán vị vòng t -> t+1 mod 8 (như decode của paged_limits_and_warnings.rs).
fn chain_tensors() -> Vec<CheckpointTensor> {
    let wte: Vec<f32> = (0..64)
        .map(|i| if i / 8 == i % 8 { 1.0 } else { 0.0 })
        .collect();
    let w_out: Vec<f32> = (0..64)
        .map(|i| if i % 8 == (i / 8 + 1) % 8 { 1.0 } else { 0.0 })
        .collect();
    vec![
        f32_tensor("wte", &[8, 8], &wte),
        f32_tensor("w_out", &[8, 8], &w_out),
    ]
}

/// Số dòng stdout bắt đầu bằng `prefix`.
fn count_prefix(stdout: &str, prefix: &str) -> usize {
    stdout.lines().filter(|l| l.starts_with(prefix)).count()
}

/// Có dòng bắt đầu bằng `head` và kết thúc bằng `tail`. Dùng khi biểu thức in ra có thể khác
/// chút về cách viết số (ví dụ `-1` và `-1.0`) nhưng giá trị phải đúng.
fn has_line(stdout: &str, head: &str, tail: &str) -> bool {
    stdout
        .lines()
        .any(|l| l.starts_with(head) && l.ends_with(tail))
}

/// Có ký tự nằm trong vùng dùng riêng Unicode (U+E000..=U+F8FF).
fn has_pua(text: &str) -> bool {
    text.chars().any(|c| ('\u{E000}'..='\u{F8FF}').contains(&c))
}

/// Chuỗi mô tả một kết quả, để in khi assert hỏng.
fn dump(out: &Outcome) -> String {
    format!(
        "mã thoát {}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        out.0, out.1, out.2
    )
}

/// Từ chối N-0043: mã thoát 1, stdout rỗng, stderr có N-0043, vị trí và các cụm nêu, không có ICE-,
/// X-0240 hay panicked.
fn assert_refused(out: &Outcome, cues: &[&str]) {
    let (code, stdout, stderr) = out;
    let ctx = dump(out);
    assert_eq!(*code, 1, "phải từ chối với mã thoát 1:\n{ctx}");
    assert!(stdout.is_empty(), "stdout phải rỗng khi từ chối:\n{ctx}");
    assert!(stderr.contains("N-0043"), "stderr phải có N-0043:\n{ctx}");
    assert!(
        stderr.contains("\n  span: "),
        "stderr phải chỉ vị trí trong nguồn:\n{ctx}"
    );
    for cue in cues {
        assert!(stderr.contains(*cue), "stderr phải chứa {cue:?}:\n{ctx}");
    }
    for bad in ["ICE-", "X-0240", "panicked"] {
        assert!(
            !stderr.contains(bad),
            "stderr không được chứa {bad:?}:\n{ctx}"
        );
    }
}

/// Chương trình chạy được: mã thoát 0.
fn assert_ok(out: &Outcome) {
    assert_eq!(out.0, 0, "phải chạy được:\n{}", dump(out));
}

/// Chương trình `train M on D` từ các câu lệnh, mỗi câu một dòng.
fn train_prog(stmts: &[&str]) -> String {
    let mut src = String::from("train M on D {\n    can_fail: true\n");
    for stmt in stmts {
        src.push_str("    ");
        src.push_str(stmt);
        src.push('\n');
    }
    src.push_str("}\n");
    src
}

// ---------------------------------------------------------------------------
// Embedding idx hai chiều
// ---------------------------------------------------------------------------

const EMB_BROADCAST_ROWS: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    idx: i32[2, 2]
    w: f32[3, 2]
    z: f32[2, 1]
    e = embedding(idx, w)
    y = e * z
}
"#;

const EMB_RANK3_LOST: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    idx: i32[2, 1]
    w: f32[3, 2]
    z: f32[2, 2]
    e = embedding(idx, w)
    y = e + z
    s = sum(y)
}
"#;

const FLAT_ONE: &str = r#"train M on D {
    can_fail: true
    idx: i64[2,1]
    wte: f32[4, 3]
    s: f32[2,1]
    e = embedding(idx, wte)
    y = e * s
}
"#;

const FLAT_TOK: &str = r#"train M on D {
    can_fail: true
    idx: i64[3,2]
    wte: f32[4, 3]
    s: f32[2,1]
    e = embedding(idx, wte)
    y = e * s
}
"#;

/// Embedding với idx [2,2] cho e rank 3; `e * z` với z [2,1] không broadcast được nên phải từ chối.
#[test]
fn h1_emb_broadcast_rows_refused() {
    let dir = CaseDir::new("h1_bcast");
    let out = run_in(&dir, "emb_broadcast_rows.mll", EMB_BROADCAST_ROWS, &[], &[]);
    assert_refused(&out, &["[r, c*D]"]);
}

/// Embedding với idx [2,1] cho e rank 3 có hình [2,1,2]; `e + z` với z [2,2] phải bị từ chối.
#[test]
fn h1_emb_rank3_lost_refused() {
    let dir = CaseDir::new("h1_rank3");
    let out = run_in(&dir, "emb_rank3_lost.mll", EMB_RANK3_LOST, &[], &[]);
    assert_refused(&out, &["[r, c*D]"]);
}

/// Cùng lỗi với idx [2,1] và s [2,1]: e rank 3 không được nhận như tensor hai chiều.
#[test]
fn h1_flat_one_refused() {
    let dir = CaseDir::new("h1_flat_one");
    let out = run_in(&dir, "flat_one.mll", FLAT_ONE, &[], &[]);
    assert_refused(&out, &["[r, c*D]"]);
}

/// Cùng lỗi với idx [3,2]. Thông báo phải là N-0043 chứ không phải lỗi hình chung chung.
#[test]
fn h1_flat_tok_refused_without_generic_message() {
    let dir = CaseDir::new("h1_flat_tok");
    let out = run_in(&dir, "flat_tok.mll", FLAT_TOK, &[], &[]);
    assert_refused(&out, &["[r, c*D]"]);
    assert!(
        !out.2.contains("elementwise shape mismatch"),
        "không được dùng thông báo lỗi hình chung:\n{}",
        dump(&out)
    );
}

/// `minimum(e, z)` với e rank 3 từ idx [2,1] phải bị từ chối như các ca embedding khác.
#[test]
fn h1_minimum_on_rank3_embedding_refused() {
    let dir = CaseDir::new("h1_min");
    let src = train_prog(&[
        "idx: i32[2, 1]",
        "w: f32[3, 2]",
        "z: f32[2, 2]",
        "e = embedding(idx, w)",
        "y = minimum(e, z)",
    ]);
    let out = run_in(&dir, "minimum.mll", &src, &[], &[]);
    assert_refused(&out, &["[r, c*D]"]);
}

/// `e < z` với e rank 3 từ idx [2,1] phải bị từ chối như các ca embedding khác.
#[test]
fn h1_less_on_rank3_embedding_refused() {
    let dir = CaseDir::new("h1_lt");
    let src = train_prog(&[
        "idx: i32[2, 1]",
        "w: f32[3, 2]",
        "z: f32[2, 2]",
        "e = embedding(idx, w)",
        "y = e < z",
    ]);
    let out = run_in(&dir, "less.mll", &src, &[], &[]);
    assert_refused(&out, &["[r, c*D]"]);
}

/// `masked_fill` với e rank 3 từ idx [2,1] và mặt nạ bool [2,2] phải bị từ chối.
#[test]
fn h1_masked_fill_on_rank3_embedding_refused() {
    let dir = CaseDir::new("h1_mask");
    let src = train_prog(&[
        "idx: i32[2, 1]",
        "w: f32[3, 2]",
        "m: bool[2, 2]",
        "e = embedding(idx, w)",
        "y = masked_fill(e, m, 0.0)",
    ]);
    let out = run_in(&dir, "masked_fill.mll", &src, &[], &[]);
    assert_refused(&out, &["[r, c*D]"]);
}

/// `dense_attention` với e rank 3 từ idx [2,1] phải bị từ chối.
#[test]
fn h1_dense_attention_on_rank3_embedding_refused() {
    let dir = CaseDir::new("h1_dense");
    let src = train_prog(&[
        "idx: i32[2, 1]",
        "w: f32[3, 2]",
        "e = embedding(idx, w)",
        "y = dense_attention(e, e, e, 1.0, false)",
    ]);
    let out = run_in(&dir, "dense.mll", &src, &[], &[]);
    assert_refused(&out, &["[r, c*D]"]);
}

/// Cùng chương trình `dense_attention` với idx [1,1] thì chạy được: chỉ idx hai chiều bị từ chối.
#[test]
fn h1_dense_attention_idx_1x1_runs() {
    let dir = CaseDir::new("h1_dense_ok");
    let src = train_prog(&[
        "idx: i32[1, 1]",
        "w: f32[3, 2]",
        "e = embedding(idx, w)",
        "y = dense_attention(e, e, e, 1.0, false)",
    ]);
    let out = run_in(&dir, "dense_ok.mll", &src, &[], &[]);
    assert_ok(&out);
}

/// Đối chứng: idx một chiều [2] cho e [2,3]; `e * s` với s [2,1] cho đúng từng hàng.
#[test]
fn h1_ctrl_idx_1d_times_column_runs() {
    let dir = CaseDir::new("h1_ctrl_a");
    let src = train_prog(&[
        "idx: i64[2]",
        "wte: f32[4, 3]",
        "s: f32[2, 1]",
        "e = embedding(idx, wte)",
        "y = e * s",
    ]);
    let out = run_in(&dir, "ctrl_a.mll", &src, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("y = e * s: [1.0 2.0 3.0; 8.0 10.0 12.0]"),
        "{}",
        dump(&out)
    );
}

/// Đối chứng: idx [2,1] cho e [2,1,3]; `e * z` với z [1,3] nhân đúng theo cột.
#[test]
fn h1_ctrl_idx_21_times_row_runs() {
    let dir = CaseDir::new("h1_ctrl_b");
    let src = train_prog(&[
        "idx: i64[2, 1]",
        "wte: f32[4, 3]",
        "z: f32[1, 3]",
        "e = embedding(idx, wte)",
        "y = e * z",
    ]);
    let out = run_in(&dir, "ctrl_b.mll", &src, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("y = e * z: [1.0 4.0 9.0; 4.0 10.0 18.0]"),
        "{}",
        dump(&out)
    );
}

/// Đối chứng: idx [2,2] cho e rank 3 hình [2,2,2]; in theo [r, c*D] và z [1,1] nhân đồng nhất.
#[test]
fn h1_ctrl_idx_22_times_scalar_runs() {
    let dir = CaseDir::new("h1_ctrl_c");
    let src = train_prog(&[
        "idx: i64[2, 2]",
        "w: f32[4, 2]",
        "z: f32[1, 1]",
        "e = embedding(idx, w)",
        "y = e * z",
    ]);
    let out = run_in(&dir, "ctrl_c.mll", &src, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1
            .contains("y = e * z: [1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0]"),
        "{}",
        dump(&out)
    );
}

/// Đối chứng: `e + e` với idx [2,2] cho đúng gấp đôi từng phần tử.
#[test]
fn h1_ctrl_idx_22_plus_self_runs() {
    let dir = CaseDir::new("h1_ctrl_d");
    let src = train_prog(&[
        "idx: i64[2, 2]",
        "w: f32[4, 2]",
        "e = embedding(idx, w)",
        "y = e + e",
    ]);
    let out = run_in(&dir, "ctrl_d.mll", &src, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1
            .contains("y = e + e: [2.0 4.0 6.0 8.0; 10.0 12.0 14.0 16.0]"),
        "{}",
        dump(&out)
    );
}

/// Đối chứng: kết quả `sample` là một chiều, nên làm idx của embedding được và chương trình chạy.
#[test]
fn h1_ctrl_sample_result_as_index_runs() {
    let dir = CaseDir::new("h1_ctrl_sample");
    let src = train_prog(&[
        "lg: f32[2, 4]",
        "w: f32[4, 3]",
        "z: f32[2, 3]",
        "n = sample(lg, 1.0, 4, 42)",
        "e = embedding(n, w)",
        "y = e + z",
    ]);
    let out = run_in(&dir, "ctrl_sample.mll", &src, &[], &[]);
    assert_ok(&out);
}

// ---------------------------------------------------------------------------
// Trạng thái qua vòng decode
// ---------------------------------------------------------------------------

const DEC_STATE3: &str = r#"infer M {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    h0: f32[1, 4]
    acc = copy(h0)
    sequence s from prompt {
        repeat 4 times {
            acc = scale(acc, -1.0)
            next = argmax(acc)
            tokens.append(keep next)
        }
    }
}
"#;

const DEC_AXPY_BODY: &str = r#"infer M {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    h0: f32[1, 4]
    acc = copy(h0)
    sequence s from prompt {
        repeat 4 times {
            acc = axpy(acc, h0, 1.0)
            next = argmax(acc)
            tokens.append(keep next)
        }
    }
}
"#;

/// dec_state3 có thêm `stop when next == 3` cuối thân: dừng sau hai bước.
const DEC_STATE3_STOP: &str = r#"infer M {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    h0: f32[1, 4]
    acc = copy(h0)
    sequence s from prompt {
        repeat 4 times {
            acc = scale(acc, -1.0)
            next = argmax(acc)
            tokens.append(keep next)
            stop when next == 3
        }
    }
}
"#;

const LOOP_CARRY_FRONT: &str = r#"infer TinyDecode {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    wte: f32[4, 3]
    w_out: f32[3, 4]
    a: f32[1, 3]
    x = a + a
    sequence s from prompt {
        repeat 3 times {
            x = x + a
            h = embedding(s.last, wte)
            logits = h @ w_out
            next = argmax(logits)
            tokens.append(keep next)
        }
    }
    y = x + a
}
"#;

const LOOP_LEAK: &str = r#"infer TinyDecode {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    wte: f32[4, 3]
    w_out: f32[3, 4]
    a: f32[1, 3]
    x = a + a
    sequence s from prompt {
        repeat 2 times {
            x = embedding(s.last, wte)
            logits = x @ w_out
            next = argmax(logits)
            tokens.append(keep next)
        }
    }
    y = x + a
}
"#;

const LOOP_CARRY: &str = r#"infer TinyDecode {
    can_fail: true
    input prompt: i64[seq <= 512]
    output tokens: i64[gen <= 64]
    wte: f32[4, 4]
    w_out: f32[4, 4]
    w0: f32[1, 4]
    load_checkpoint("loop.ckpt", wte, w_out, w0)
    acc = w0 + w0
    sequence s from prompt {
        repeat 4 times {
            x = embedding(s.last, wte)
            acc = acc + x
            logits = acc @ w_out
            next = argmax(logits)
            tokens.append(keep next)
        }
    }
}
"#;

const LOOP_COPY: &str = r#"infer TinyDecode {
    can_fail: true
    input prompt: i64[seq <= 512]
    output tokens: i64[gen <= 64]
    wte: f32[4, 4]
    w_out: f32[4, 4]
    w0: f32[1, 4]
    load_checkpoint("loop.ckpt", wte, w_out, w0)
    acc = w0 + w0
    sequence s from prompt {
        repeat 4 times {
            x = embedding(s.last, wte)
            t = acc + x
            acc = copy(t)
            logits = acc @ w_out
            next = argmax(logits)
            tokens.append(keep next)
        }
    }
}
"#;

const LOOP_AXPY: &str = r#"infer TinyDecode {
    can_fail: true
    input prompt: i64[seq <= 512]
    output tokens: i64[gen <= 64]
    wte: f32[4, 4]
    w_out: f32[4, 4]
    w0: f32[1, 4]
    load_checkpoint("loop.ckpt", wte, w_out, w0)
    acc = w0 + w0
    sequence s from prompt {
        repeat 4 times {
            x = embedding(s.last, wte)
            acc = axpy(acc, x, 1.0)
            logits = acc @ w_out
            next = argmax(logits)
            tokens.append(keep next)
        }
    }
}
"#;

const LOOP_COUNT: &str = r#"infer TinyDecode {
    can_fail: true
    input prompt: i64[seq <= 512]
    output tokens: i64[gen <= 64]
    wte: f32[4, 4]
    w_out: f32[4, 4]
    w0: f32[1, 4]
    w1: f32[1, 4]
    load_checkpoint("loop.ckpt", wte, w_out, w0, w1)
    c = w0 + w0
    sequence s from prompt {
        repeat 4 times {
            c = axpy(c, w1, 1.0)
            x = embedding(s.last, wte)
            logits = x @ w_out
            next = argmax(logits)
            tokens.append(keep next)
        }
    }
}
"#;

/// Hai tên mang trạng thái (Fibonacci) qua vòng decode; không đọc s.last nên không cần --input.
const FIBONACCI: &str = r#"infer M {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    h0: f32[1, 4]
    f0 = copy(h0)
    f1 = copy(h0)
    sequence s from prompt {
        repeat 4 times {
            p = copy(f1)
            f1 = f0 + f1
            f0 = copy(p)
            next = argmax(f1)
            tokens.append(keep next)
        }
    }
    d = f1 - f0
}
"#;

/// Gán lại `acc` hai lần trong một thân.
const ACC_TWICE: &str = r#"infer M {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    h0: f32[1, 4]
    acc = copy(h0)
    sequence s from prompt {
        repeat 3 times {
            acc = acc + h0
            acc = acc + h0
            next = argmax(acc)
            tokens.append(keep next)
        }
    }
}
"#;

/// Khối train có sample từ checkpoint toàn 0, chạy một mình hoặc đi kèm khối decode.
const SAMPLE_TRAIN: &str = r#"train M on D {
    can_fail: true
    lg: f32[8, 8]
    load_checkpoint("lg.ckpt", lg)
    n = sample(lg, 1.0, 8, 42)
}
"#;

/// Khối infer decode 4 bước, không đọc s.last.
const DECODE_ACC: &str = r#"infer M {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    h0: f32[1, 4]
    acc = copy(h0)
    sequence s from prompt {
        repeat 4 times {
            next = argmax(acc)
            tokens.append(keep next)
        }
    }
}
"#;

/// Autocast bf16 trong khối train và decode đọc s.last trong cùng một chương trình.
const AUTOCAST_DECODE: &str = r#"train M on D {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        autocast: "bf16"
    }
    u: f32[2, 4]
    v: f32[4, 4]
    g = u @ v
}
infer M {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    wte: f32[8, 8]
    w_out: f32[8, 8]
    h0: f32[1, 8]
    load_checkpoint("chain.ckpt", wte, w_out)
    warm = h0 @ w_out
    sequence s from prompt {
        repeat 4 times {
            x = embedding(s.last, wte)
            logits = x @ w_out
            next = argmax(logits)
            tokens.append(keep next)
        }
    }
}
"#;

/// Checkpoint `loop.ckpt` và prompt [0] theo planner/mk_loop.py: wte = I, w_out có 10 ở [0][1]
/// và hoán vị vòng ở các hàng còn lại, w0 = 0, w1 = 1.
fn write_loop_files(dir: &CaseDir) {
    let eye: Vec<f32> = (0..16)
        .map(|i| if i / 4 == i % 4 { 1.0 } else { 0.0 })
        .collect();
    let mut w_out = vec![0.0f32; 16];
    w_out[1] = 10.0;
    w_out[6] = 1.0;
    w_out[11] = 1.0;
    w_out[12] = 1.0;
    write_ckpt(
        dir,
        "loop.ckpt",
        &[
            f32_tensor("wte", &[4, 4], &eye),
            f32_tensor("w_out", &[4, 4], &w_out),
            f32_tensor("w0", &[1, 4], &[0.0; 4]),
            f32_tensor("w1", &[1, 4], &[1.0; 4]),
        ],
    );
    write_tok(dir, "prompt.tok", &[0]);
}

/// Dòng đầu tiên của stdout bắt đầu bằng `n = sample(`.
fn sample_line(stdout: &str) -> Option<String> {
    stdout
        .lines()
        .find(|l| l.starts_with("n = sample("))
        .map(str::to_string)
}

/// Thân dec_state3 có acc đổi dấu hai lần mỗi vòng: sau bốn bước acc trở lại h0.
#[test]
fn h2_dec_state3_keeps_state_across_rounds() {
    let dir = CaseDir::new("h2_state3");
    let out = run_in(&dir, "dec_state3.mll", DEC_STATE3, &[], &[]);
    assert_ok(&out);
    assert!(out.1.contains("tokens: [0 3 0 3]"), "{}", dump(&out));
    assert!(
        has_line(&out.1, "acc = scale(acc, -1", ": [1.0 2.0 3.0 4.0]"),
        "{}",
        dump(&out)
    );
    assert_eq!(
        count_prefix(&out.1, "acc = copy(h0): "),
        1,
        "{}",
        dump(&out)
    );
    assert_eq!(
        count_prefix(&out.1, "acc = scale(acc, -1"),
        1,
        "{}",
        dump(&out)
    );
    assert_eq!(count_prefix(&out.1, "tokens: "), 1, "{}", dump(&out));
}

/// Thân dec_axpy_body cộng h0 bốn lần vào acc, nên acc thành 5·h0 và token luôn là 3.
#[test]
fn h2_dec_axpy_body_accumulates_state() {
    let dir = CaseDir::new("h2_axpy_body");
    let out = run_in(&dir, "dec_axpy_body.mll", DEC_AXPY_BODY, &[], &[]);
    assert_ok(&out);
    assert!(out.1.contains("tokens: [3 3 3 3]"), "{}", dump(&out));
    assert!(
        has_line(&out.1, "acc = axpy(acc, h0, 1", ": [5.0 10.0 15.0 20.0]"),
        "{}",
        dump(&out)
    );
    assert_eq!(
        count_prefix(&out.1, "acc = copy(h0): "),
        1,
        "{}",
        dump(&out)
    );
    assert_eq!(
        count_prefix(&out.1, "acc = axpy(acc, h0, 1"),
        1,
        "{}",
        dump(&out)
    );
}

/// Trạng thái x của frontend được giữ qua vòng: thân chạy cho hai token
/// đầu của prompt rồi ba bước sinh, x từ 2·a thành 7·a, phần sau vòng là 8·a.
#[test]
fn h2_frontend_loop_carry_with_prompt_tokens() {
    let dir = CaseDir::new("h2_front_carry");
    write_tok(&dir, "prompt.tok", &[1, 2, 3]);
    let out = run_in(
        &dir,
        "loop_carry.mll",
        LOOP_CARRY_FRONT,
        &["--input", "prompt=prompt.tok"],
        &[],
    );
    assert_ok(&out);
    assert!(
        out.1.contains("x = x + a: [7.0 14.0 21.0]"),
        "{}",
        dump(&out)
    );
    assert!(
        out.1.contains("y = x + a: [8.0 16.0 24.0]"),
        "{}",
        dump(&out)
    );
    assert!(out.1.contains("tokens: [3 3 3]"), "{}", dump(&out));
    assert_eq!(count_prefix(&out.1, "x = x + a: "), 1, "{}", dump(&out));
    assert_eq!(count_prefix(&out.1, "y = "), 1, "{}", dump(&out));
}

/// Planner loop_carry: acc giữ qua vòng cộng dồn embedding, token là 1 bốn lần.
#[test]
fn h2_planner_loop_carry_tokens_and_carried_acc() {
    let dir = CaseDir::new("h2_loop_carry");
    write_loop_files(&dir);
    let out = run_in(
        &dir,
        "loop_carry.mll",
        LOOP_CARRY,
        &["--input", "prompt=prompt.tok"],
        &[],
    );
    assert_ok(&out);
    assert!(out.1.contains("tokens: [1 1 1 1]"), "{}", dump(&out));
    assert!(
        out.1.contains("acc = acc + x: [1.0 3.0 0.0 0.0]"),
        "{}",
        dump(&out)
    );
    assert_eq!(count_prefix(&out.1, "acc = acc + x: "), 1, "{}", dump(&out));
}

/// Planner loop_copy: gán lại acc bằng copy(t) cho cùng token như loop_carry.
#[test]
fn h2_planner_loop_copy_tokens() {
    let dir = CaseDir::new("h2_loop_copy");
    write_loop_files(&dir);
    let out = run_in(
        &dir,
        "loop_copy.mll",
        LOOP_COPY,
        &["--input", "prompt=prompt.tok"],
        &[],
    );
    assert_ok(&out);
    assert!(out.1.contains("tokens: [1 1 1 1]"), "{}", dump(&out));
}

/// Planner loop_axpy: acc = axpy(acc, x, 1) cho cùng token như loop_carry.
#[test]
fn h2_planner_loop_axpy_tokens() {
    let dir = CaseDir::new("h2_loop_axpy");
    write_loop_files(&dir);
    let out = run_in(
        &dir,
        "loop_axpy.mll",
        LOOP_AXPY,
        &["--input", "prompt=prompt.tok"],
        &[],
    );
    assert_ok(&out);
    assert!(out.1.contains("tokens: [1 1 1 1]"), "{}", dump(&out));
}

/// Planner loop_count: c cộng w1 mỗi vòng nên thành 4, token đếm 1 2 3 0.
#[test]
fn h2_planner_loop_count_tokens_and_c() {
    let dir = CaseDir::new("h2_loop_count");
    write_loop_files(&dir);
    let out = run_in(
        &dir,
        "loop_count.mll",
        LOOP_COUNT,
        &["--input", "prompt=prompt.tok"],
        &[],
    );
    assert_ok(&out);
    assert!(out.1.contains("tokens: [1 2 3 0]"), "{}", dump(&out));
    assert!(
        has_line(&out.1, "c = axpy(c, w1, 1", ": [4.0 4.0 4.0 4.0]"),
        "{}",
        dump(&out)
    );
}

/// Fibonacci: sau bốn bước f0 = 5·h0 và f1 = 8·h0; mỗi dòng sau vòng chỉ in một lần.
#[test]
fn h2_fibonacci_state_names_keep_values() {
    let dir = CaseDir::new("h2_fib");
    let out = run_in(&dir, "fibonacci.mll", FIBONACCI, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("f1 = f0 + f1: [8.0 16.0 24.0 32.0]"),
        "{}",
        dump(&out)
    );
    assert!(
        out.1.contains("f0 = copy(p): [5.0 10.0 15.0 20.0]"),
        "{}",
        dump(&out)
    );
    assert!(
        out.1.contains("d = f1 - f0: [3.0 6.0 9.0 12.0]"),
        "{}",
        dump(&out)
    );
    assert_eq!(count_prefix(&out.1, "f1 = f0 + f1: "), 1, "{}", dump(&out));
    assert_eq!(count_prefix(&out.1, "f0 = copy(p): "), 1, "{}", dump(&out));
    assert_eq!(count_prefix(&out.1, "d = f1 - f0: "), 1, "{}", dump(&out));
}

/// Mỗi câu gán in một dòng với giá trị sau câu đó ở vòng cuối: copy trước vòng là h0, hai câu
/// trong thân cho 6·h0 rồi 7·h0 (vào vòng cuối với 5·h0).
#[test]
fn h2_reassign_twice_in_body_keeps_state() {
    let dir = CaseDir::new("h2_twice");
    let out = run_in(&dir, "acc_twice.mll", ACC_TWICE, &[], &[]);
    assert_ok(&out);
    let acc_lines: Vec<&str> = out.1.lines().filter(|l| l.starts_with("acc = ")).collect();
    assert_eq!(acc_lines.len(), 3, "phải đúng ba dòng acc:\n{}", dump(&out));
    assert!(
        acc_lines[0].starts_with("acc = copy(h0): ")
            && acc_lines[0].ends_with(": [1.0 2.0 3.0 4.0]"),
        "dòng copy trước vòng phải là h0:\n{}",
        dump(&out)
    );
    assert!(
        acc_lines[1].starts_with("acc = acc + h0: ")
            && acc_lines[1].ends_with(": [6.0 12.0 18.0 24.0]"),
        "dòng thứ nhất của thân phải là 6·h0:\n{}",
        dump(&out)
    );
    assert!(
        acc_lines[2].starts_with("acc = acc + h0: ")
            && acc_lines[2].ends_with(": [7.0 14.0 21.0 28.0]"),
        "dòng thứ hai của thân phải là 7·h0:\n{}",
        dump(&out)
    );
}

/// `stop when next == 3` cuối thân: hai bước rồi dừng, acc đã đổi dấu hai lần nên bằng h0.
#[test]
fn h2_stop_when_next_is_3_ends_after_two_steps() {
    let dir = CaseDir::new("h2_stop");
    let out = run_in(&dir, "dec_state3_stop.mll", DEC_STATE3_STOP, &[], &[]);
    assert_ok(&out);
    assert!(out.1.contains("tokens: [0 3]"), "{}", dump(&out));
    assert!(
        has_line(&out.1, "acc = scale(acc, -1", ": [1.0 2.0 3.0 4.0]"),
        "{}",
        dump(&out)
    );
    assert_eq!(count_prefix(&out.1, "tokens: "), 1, "{}", dump(&out));
}

/// Đối chứng loop_leak: x được gán lại trong thân, y sau vòng vẫn đọc x của phần trước.
#[test]
fn h2_loop_leak_control_prompt_123() {
    let dir = CaseDir::new("h2_leak");
    write_tok(&dir, "prompt.tok", &[1, 2, 3]);
    let out = run_in(
        &dir,
        "loop_leak.mll",
        LOOP_LEAK,
        &["--input", "prompt=prompt.tok"],
        &[],
    );
    assert_ok(&out);
    assert!(
        out.1.contains("y = x + a: [11.0 13.0 15.0]"),
        "{}",
        dump(&out)
    );
    assert!(out.1.contains("tokens: [3 3]"), "{}", dump(&out));
    assert_eq!(count_prefix(&out.1, "y = "), 1, "{}", dump(&out));
}

/// Dòng `n = sample(` không đổi khi có thêm khối decode: RNG không phụ thuộc khối khác.
#[test]
fn h2_sample_line_same_with_and_without_decode_block() {
    let alone = {
        let dir = CaseDir::new("h2_samp_alone");
        write_ckpt(&dir, "lg.ckpt", &[f32_tensor("lg", &[8, 8], &[0.0; 64])]);
        let out = run_in(&dir, "sample_train.mll", SAMPLE_TRAIN, &[], &[]);
        assert_ok(&out);
        out
    };
    let with_decode = {
        let dir = CaseDir::new("h2_samp_decode");
        write_ckpt(&dir, "lg.ckpt", &[f32_tensor("lg", &[8, 8], &[0.0; 64])]);
        let src = format!("{SAMPLE_TRAIN}{DECODE_ACC}");
        let out = run_in(&dir, "sample_and_decode.mll", &src, &[], &[]);
        assert_ok(&out);
        out
    };
    let line_alone = sample_line(&alone.1);
    assert!(line_alone.is_some(), "{}", dump(&alone));
    assert_eq!(count_prefix(&alone.1, "n = sample("), 1, "{}", dump(&alone));
    assert_eq!(
        count_prefix(&with_decode.1, "n = sample("),
        1,
        "{}",
        dump(&with_decode)
    );
    assert_eq!(
        sample_line(&with_decode.1),
        line_alone,
        "dòng n = sample( phải trùng nguyên văn:\n{}",
        dump(&with_decode)
    );
}

/// Autocast bf16 cùng decode đọc s.last: tokens 3 4 5 6 ở cả hai lane, mỗi dòng thân một lần.
#[test]
fn h2_autocast_and_decode_same_program_both_lanes() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new("h2_autocast");
        write_ckpt(&dir, "chain.ckpt", &chain_tensors());
        write_tok(&dir, "prompt.tok", &[0, 2]);
        let out = run_in(
            &dir,
            "autocast_decode.mll",
            AUTOCAST_DECODE,
            &["--input", "prompt=prompt.tok"],
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_ok(&out);
        assert!(
            out.1.contains("tokens: [3 4 5 6]"),
            "lane {lane}:\n{}",
            dump(&out)
        );
        for prefix in ["warm = ", "x = ", "logits = ", "next = "] {
            assert_eq!(
                count_prefix(&out.1, prefix),
                1,
                "lane {lane}, dòng {prefix:?} phải in đúng một lần:\n{}",
                dump(&out)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Autocast và checkpoint không danh sách tên
// ---------------------------------------------------------------------------

const AC_SAVE: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        autocast: "bf16"
    }
    a: f32[4, 4]
    w1: f32[4, 4]
    w2: f32[4, 4]
    y = a @ w1
    z = y @ w2
    save_checkpoint("ck.bin")
}
"#;

const AC_NARROW: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        autocast: "bf16"
    }
    a: f32[4, 4]
    w1: f32[4, 4]
    w2: f32[4, 4]
    y = a @ w1
    z = y @ w2
}
"#;

const READ_CK: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    w2: f32[4, 4]
    load_checkpoint("ck.bin", w2)
    c = copy(w2)
}
"#;

const AC_LOAD_ALL: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        autocast: "bf16"
    }
    a: f32[4, 4]
    w1: f32[4, 4]
    w2: f32[4, 4]
    load_checkpoint("good.bin")
    y = a @ w1
    z = y @ w2
}
"#;

const AC_LOAD_LISTED: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        autocast: "bf16"
    }
    a: f32[4, 4]
    w1: f32[4, 4]
    w2: f32[4, 4]
    load_checkpoint("good.bin", a, w1, w2)
    y = a @ w1
    z = y @ w2
}
"#;

/// Dòng z của ac_save và ac_narrow, làm bằng chứng cho kết quả autocast bf16 (đã làm tròn).
const Z_AUTOCAST: &str = "z = y @ w2: [3136.0 3552.0 3984.0 4416.0; 7264.0 8256.0 9216.0 10176.0; 11392.0 12928.0 14400.0 15936.0; 15552.0 17536.0 19712.0 21760.0]";

/// Dòng c của read_ck sau khi ac_save đã ghi ck.bin không danh sách.
const C_COPY_W2: &str =
    "c = copy(w2): [1.0 2.0 3.0 4.0; 5.0 6.0 7.0 8.0; 9.0 10.0 11.0 12.0; 13.0 14.0 15.0 16.0]";

/// Dòng đầu tiên của stdout bắt đầu bằng `z = `.
fn z_line(stdout: &str) -> Option<String> {
    stdout
        .lines()
        .find(|l| l.starts_with("z = "))
        .map(str::to_string)
}

/// Lưu checkpoint không danh sách không làm đổi kết quả autocast: có và không có save đều cho z đúng.
#[test]
fn h3_autocast_save_matches_narrow_and_constant() {
    let save_dir = CaseDir::new("h3_save");
    let save = run_in(&save_dir, "ac_save.mll", AC_SAVE, &[], &[]);
    assert_ok(&save);
    let narrow_dir = CaseDir::new("h3_narrow");
    let narrow = run_in(&narrow_dir, "ac_narrow.mll", AC_NARROW, &[], &[]);
    assert_ok(&narrow);
    assert!(save.1.contains(Z_AUTOCAST), "{}", dump(&save));
    assert!(narrow.1.contains(Z_AUTOCAST), "{}", dump(&narrow));
    assert_eq!(
        z_line(&save.1),
        z_line(&narrow.1),
        "dòng z phải giống nhau giữa ca có và không có save:\n{}\n{}",
        dump(&save),
        dump(&narrow)
    );
}

/// Sau ac_save, read_ck đọc lại w2 gốc từ ck.bin: c phải là 1..16 theo hàng.
#[test]
fn h3_read_ck_after_autocast_save_gets_w2() {
    let dir = CaseDir::new("h3_read");
    let save = run_in(&dir, "ac_save.mll", AC_SAVE, &[], &[]);
    assert_ok(&save);
    let read = run_in(&dir, "read_ck.mll", READ_CK, &[], &[]);
    assert_ok(&read);
    assert!(read.1.contains(C_COPY_W2), "{}", dump(&read));
}

/// Nạp good.bin không danh sách và có danh sách phải cho cùng dòng z (cùng dữ liệu).
#[test]
fn h3_load_all_and_listed_print_same_z_line() {
    let dir = CaseDir::new("h3_load");
    let a: Vec<f32> = (1..=16).map(|i| i as f32).collect();
    let w1: Vec<f32> = (17..=32).map(|i| i as f32).collect();
    let w2: Vec<f32> = (1..=16).rev().map(|i| i as f32).collect();
    write_ckpt(
        &dir,
        "good.bin",
        &[
            f32_tensor("a", &[4, 4], &a),
            f32_tensor("w1", &[4, 4], &w1),
            f32_tensor("w2", &[4, 4], &w2),
        ],
    );
    let all = run_in(&dir, "ac_load_all.mll", AC_LOAD_ALL, &[], &[]);
    assert_ok(&all);
    let listed = run_in(&dir, "ac_load_listed.mll", AC_LOAD_LISTED, &[], &[]);
    assert_ok(&listed);
    assert!(z_line(&all.1).is_some(), "{}", dump(&all));
    assert_eq!(
        z_line(&all.1),
        z_line(&listed.1),
        "dòng z phải giống nhau:\n{}\n{}",
        dump(&all),
        dump(&listed)
    );
}

// ---------------------------------------------------------------------------
// Tên trùng giữa các khối
// ---------------------------------------------------------------------------

const ALIAS_SAVE: &str = r#"train M on D {
    can_fail: true
    x: f32[2,2]
    w: f32[2,2]
    y = x @ w
    save_checkpoint("alias.ckpt", w)
}
infer M {
    can_fail: true
    a: f32[2,2]
    b: f32[2,2]
    w = a - b
}
"#;

const ALIAS_LOAD: &str = r#"train M on D {
    can_fail: true
    w: f32[2,2]
    load_checkpoint("alias.ckpt", w)
    z = copy(w)
}
"#;

const SCOPE: &str = r#"train M on D {
    can_fail: true
    x: f32[2,2]
    w: f32[2,2]
    y = x @ w
}
infer M {
    can_fail: true
    a: f32[3,3]
    b: f32[3,3]
    y = a @ b
}
"#;

const SCOPE_BW: &str = r#"train M on D {
    can_fail: true
    x: f32[2,2]
    w: f32[2,2]
    y = x @ w
    loss = sum(y)
    backward(loss)
}
infer M {
    can_fail: true
    a: f32[2,2]
    b: f32[2,2]
    y = a @ b
}
"#;

const Y_TRAIN_INFER: &str = r#"train M on D {
    can_fail: true
    x: f32[2,2]
    w: f32[2,2]
    y = x @ w
}
infer M {
    can_fail: true
    y: f32[3,3]
    load_checkpoint("y.ckpt", y)
    z = copy(y)
}
"#;

const PROMPT_TRAIN_DECODE: &str = r#"train M on D {
    can_fail: true
    x: f32[2,2]
    w: f32[2,2]
    prompt = x @ w
}
infer M {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    wte: f32[8, 8]
    w_out: f32[8, 8]
    load_checkpoint("chain.ckpt", wte, w_out)
    sequence s from prompt {
        repeat 4 times {
            x = embedding(s.last, wte)
            logits = x @ w_out
            next = argmax(logits)
            tokens.append(keep next)
        }
    }
}
"#;

const TRAIN_INFER3: &str = r#"train M on D {
    can_fail: true
    optimizer: AdamW { lr: 0.5 }
    x: f32[1,2]
    w: f32[2,1] = ones()
    y = x @ w
    loss = sum(y)
    backward(loss)
}
infer M {
    can_fail: true
    q: f32[1,2]
    w: f32[2,1]
    pred = q @ w
}
"#;

const SAVE_NO_LIST: &str = r#"train M on D {
    can_fail: true
    x: f32[2,2]
    w: f32[2,2]
    y = x @ w
    save_checkpoint("m.ckpt")
}
infer M {
    can_fail: true
    a: f32[2,2]
    b: f32[2,2]
    w = a - b
}
"#;

/// Khối train lưu w, khối infer cùng tên w được chạy trước khi nạp lại: z là bản sao của w 1..4.
#[test]
fn h4_alias_save_then_load_same_name_across_blocks() {
    let dir = CaseDir::new("h4_alias");
    let save = run_in(&dir, "alias_save.mll", ALIAS_SAVE, &[], &[]);
    assert_ok(&save);
    let load = run_in(&dir, "alias_load.mll", ALIAS_LOAD, &[], &[]);
    assert_ok(&load);
    assert!(
        load.1.contains("z = copy(w): [1.0 2.0; 3.0 4.0]"),
        "{}",
        dump(&load)
    );
}

/// Hai khối cùng gán y không đụng nhau: mỗi khối nhân theo kích thước riêng của nó.
#[test]
fn h4_scope_two_blocks_keep_own_y() {
    let dir = CaseDir::new("h4_scope");
    let out = run_in(&dir, "scope.mll", SCOPE, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("y = x @ w: [7.0 10.0; 15.0 22.0]"),
        "{}",
        dump(&out)
    );
    assert!(
        out.1
            .contains("y = a @ b: [30.0 36.0 42.0; 66.0 81.0 96.0; 102.0 126.0 150.0]"),
        "{}",
        dump(&out)
    );
    assert!(!has_pua(&out.1) && !has_pua(&out.2), "{}", dump(&out));
}

/// Có backward ở khối train nhưng khối infer vẫn in riêng y: đúng hai dòng bắt đầu bằng `y = `.
#[test]
fn h4_scope_with_backward_prints_two_y_lines() {
    let dir = CaseDir::new("h4_scope_bw");
    let out = run_in(&dir, "scope_bw.mll", SCOPE_BW, &[], &[]);
    assert_ok(&out);
    assert_eq!(count_prefix(&out.1, "y = "), 2, "{}", dump(&out));
    assert!(!has_pua(&out.1) && !has_pua(&out.2), "{}", dump(&out));
}

/// Khối infer khai báo y 3x3 và nạp y từ checkpoint, dù khối train đã gán y 2x2 trước đó.
#[test]
fn h4_infer_declares_y_3x3_loads_checkpoint() {
    let dir = CaseDir::new("h4_y33");
    let vals: Vec<f32> = (0..9).map(|i| 2.0 * i as f32).collect();
    write_ckpt(&dir, "y.ckpt", &[f32_tensor("y", &[3, 3], &vals)]);
    let out = run_in(&dir, "y_train_infer.mll", Y_TRAIN_INFER, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1
            .contains("z = copy(y): [0.0 2.0 4.0; 6.0 8.0 10.0; 12.0 14.0 16.0]"),
        "{}",
        dump(&out)
    );
    assert!(!has_pua(&out.1) && !has_pua(&out.2), "{}", dump(&out));
}

/// Khối train gán prompt = x @ w trong khi khối infer nhận `input prompt`: decode vẫn ra 3 4 5 6.
#[test]
fn h4_train_assigns_prompt_infer_takes_input_prompt() {
    let dir = CaseDir::new("h4_prompt");
    write_ckpt(&dir, "chain.ckpt", &chain_tensors());
    write_tok(&dir, "prompt.tok", &[0, 2]);
    let out = run_in(
        &dir,
        "prompt_train_decode.mll",
        PROMPT_TRAIN_DECODE,
        &["--input", "prompt=prompt.tok"],
        &[],
    );
    assert_ok(&out);
    assert!(out.1.contains("tokens: [3 4 5 6]"), "{}", dump(&out));
    assert!(!has_pua(&out.1) && !has_pua(&out.2), "{}", dump(&out));
}

/// Đối chứng: field w khai báo ở cả hai khối bị báo U-0205 kèm duplicate tensor name w.
#[test]
fn h4_duplicate_field_across_blocks_refused() {
    let dir = CaseDir::new("h4_dup");
    let out = run_in(&dir, "train_infer3.mll", TRAIN_INFER3, &[], &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.2.contains("U-0205"), "{}", dump(&out));
    assert!(out.2.contains("duplicate tensor name w"), "{}", dump(&out));
}

/// save_checkpoint không danh sách lưu w lúc khối train (1..4), không bị khối infer ghi đè.
#[test]
fn h4_save_without_list_keeps_train_w_and_no_private_names() {
    let dir = CaseDir::new("h4_save_nolist");
    let out = run_in(&dir, "save_no_list.mll", SAVE_NO_LIST, &[], &[]);
    assert_ok(&out);
    let tensors = read_checkpoint(&dir.path("m.ckpt")).expect("đọc m.ckpt");
    let w = tensors
        .iter()
        .find(|t| t.name == "w")
        .expect("m.ckpt phải có tensor w");
    assert!(matches!(w.dtype, DType::F32), "w phải là f32");
    assert_eq!(w.shape, vec![2, 2]);
    assert_eq!(
        w.data,
        f32_tensor("w", &[2, 2], &[1.0, 2.0, 3.0, 4.0]).data,
        "w phải là 1 2 3 4"
    );
    for t in &tensors {
        assert!(
            !has_pua(&t.name),
            "tên tensor {:?} chứa ký tự vùng dùng riêng",
            t.name
        );
    }
}

// ---------------------------------------------------------------------------
// Cấu hình trang khác nhau
// ---------------------------------------------------------------------------

const PG_2_4: &str = r#"train TinyLM on Corpus {
    can_fail: true
    k: f32[2, 4]
    v: f32[2, 4]
    q: f32[2, 4]
    bt: i32[1, 2]
    ts: i32[2, 1]
    tp: i32[2, 1]
    cl: i32[2, 1]
    paged_kv_write(k, v, bt, ts, tp, 1, 2)
    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 4)
}
"#;

const PG_4_2: &str = r#"train TinyLM on Corpus {
    can_fail: true
    k: f32[2, 4]
    v: f32[2, 4]
    q: f32[2, 4]
    bt: i32[1, 2]
    ts: i32[2, 1]
    tp: i32[2, 1]
    cl: i32[2, 1]
    paged_kv_write(k, v, bt, ts, tp, 1, 4)
    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)
}
"#;

const PG_2_8: &str = r#"train TinyLM on Corpus {
    can_fail: true
    k: f32[2, 4]
    v: f32[2, 4]
    q: f32[2, 4]
    bt: i32[1, 2]
    ts: i32[2, 1]
    tp: i32[2, 1]
    cl: i32[2, 1]
    paged_kv_write(k, v, bt, ts, tp, 1, 2)
    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 8)
}
"#;

const PG_D: &str = r#"train TinyLM on Corpus {
    can_fail: true
    k: f32[2, 4]
    v: f32[2, 4]
    q: f32[2, 2]
    bt: i32[1, 2]
    ts: i32[2, 1]
    tp: i32[2, 1]
    cl: i32[2, 1]
    paged_kv_write(k, v, bt, ts, tp, 1, 2)
    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)
}
"#;

const PG_2_2: &str = r#"train TinyLM on Corpus {
    can_fail: true
    k: f32[2, 4]
    v: f32[2, 4]
    q: f32[2, 4]
    bt: i32[1, 2]
    ts: i32[2, 1]
    tp: i32[2, 1]
    cl: i32[2, 1]
    paged_kv_write(k, v, bt, ts, tp, 1, 2)
    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)
}
"#;

/// Trang của KV ghi và đọc khác cấu hình (4 so với 2): không chung một pool, phải từ chối.
#[test]
fn h5_pg_2_4_refused_share_one_kv_pool() {
    let dir = CaseDir::new("h5_24");
    let out = run_in(&dir, "pg_2_4.mll", PG_2_4, &[], &[]);
    assert_refused(&out, &["share one KV pool"]);
}

/// Ghi trang 4 đọc trang 2: cùng lỗi không chung pool, phải từ chối.
#[test]
fn h5_pg_4_2_refused_share_one_kv_pool() {
    let dir = CaseDir::new("h5_42");
    let out = run_in(&dir, "pg_4_2.mll", PG_4_2, &[], &[]);
    assert_refused(&out, &["share one KV pool"]);
}

/// Ghi trang 2 đọc trang 8: không chung pool, phải từ chối.
#[test]
fn h5_pg_2_8_refused_share_one_kv_pool() {
    let dir = CaseDir::new("h5_28");
    let out = run_in(&dir, "pg_2_8.mll", PG_2_8, &[], &[]);
    assert_refused(&out, &["share one KV pool"]);
}

/// Q có chiều d khác với k, v nên không chung pool, phải từ chối.
#[test]
fn h5_pg_d_refused_share_one_kv_pool() {
    let dir = CaseDir::new("h5_d");
    let out = run_in(&dir, "pg_d.mll", PG_D, &[], &[]);
    assert_refused(&out, &["share one KV pool"]);
}

/// Đối chứng: cùng trang 2 và cùng d thì chạy được, đọc ra hai hàng như đặc tả.
#[test]
fn h5_ctrl_pg_2_2_runs_with_expected_rows() {
    let dir = CaseDir::new("h5_22");
    let out = run_in(&dir, "pg_2_2.mll", PG_2_2, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("[1.0 2.0 3.0 4.0; 3.0 4.0 5.0 6.0]"),
        "{}",
        dump(&out)
    );
}

// ---------------------------------------------------------------------------
// NaN f32 sang bf16
// ---------------------------------------------------------------------------

const NAN_SRC: &str = r#"train TinyLM on Corpus {
    can_fail: true
    a: f32[1, 9]
    load_checkpoint("in.ckpt", a)
    y = cast(a, bf16)
    z = cast(y, f32)
    save_checkpoint("out.ckpt", y, z)
}
"#;

/// Mẫu bit của đầu vào: NaN ở nhiều dạng, 1.0 và NaN lặp lại.
const NAN_BITS: [u32; 9] = [
    0x7FFF_FFFF,
    0xFFFF_FFFF,
    0x7FFF_8000,
    0x7FC0_0000,
    0xFFC0_0000,
    0x7FFF_FFFF,
    0x3F80_0000,
    0x7FFF_FFFF,
    0x7FFF_FFFF,
];

/// Cast NaN f32 sang bf16 phải cho cùng stdout và cùng byte out.ckpt ở hai lane ref và fast.
#[test]
fn h6_nan_f32_to_bf16_same_stdout_and_bytes_in_both_lanes() {
    let dir = CaseDir::new("h6_nan");
    write_ckpt(&dir, "in.ckpt", &[f32_bits_tensor("a", &[1, 9], &NAN_BITS)]);
    let mut runs: Vec<(&str, String, Vec<u8>)> = Vec::new();
    for lane in ["ref", "fast"] {
        let _ = std::fs::remove_file(dir.path("out.ckpt"));
        let out = run_in(&dir, "p.mll", NAN_SRC, &[], &[("MLL_KERNEL_PATH", lane)]);
        assert_ok(&out);
        let bytes = std::fs::read(dir.path("out.ckpt")).expect("đọc out.ckpt sau mỗi lần chạy");
        runs.push((lane, out.1, bytes));
    }
    assert_eq!(runs[0].1, runs[1].1, "stdout ref và fast phải trùng nhau");
    assert!(
        runs[0].2 == runs[1].2,
        "out.ckpt ref và fast phải trùng từng byte ({} và {} byte)",
        runs[0].2.len(),
        runs[1].2.len()
    );
}

// ---------------------------------------------------------------------------
// Biểu thức quá sâu
// ---------------------------------------------------------------------------

/// Biểu thức `chain(1)` của frontend/gen_deep.py với 54 tầng, dựng bằng vòng lặp (không đệ quy).
fn deep_chain() -> String {
    // chain(54) = "a" + " + a" * 7; chain(j) = "(" + chain(j+1) + ")" + " + a" * (61 - j).
    let mut expr = String::from("a");
    for _ in 0..7 {
        expr.push_str(" + a");
    }
    for j in (1..54).rev() {
        let mut next = format!("({expr})");
        for _ in 0..(61 - j) {
            next.push_str(" + a");
        }
        expr = next;
    }
    expr
}

/// Biểu thức 54 tầng ngoặc phải bị báo U-0101 với mã thoát 1, không để tiến trình chết do tín hiệu.
#[test]
fn m1_deep_expression_reports_u0101_with_exit_1() {
    let dir = CaseDir::new("m1_deep");
    let expr = deep_chain();
    let y_line = format!("y = {expr}");
    let src = train_prog(&[
        "memory: TrainMemory { budget: 1 GiB }",
        "a: f32[1, 1]",
        y_line.as_str(),
    ]);
    let out = run_in(&dir, "deep_expr.mll", &src, &[], &[]);
    assert_eq!(out.0, 1, "phải là mã thoát 1:\n{}", dump(&out));
    assert!(out.2.contains("U-0101"), "{}", dump(&out));
    assert!(out.1.is_empty(), "stdout phải rỗng:\n{}", dump(&out));
}

// ---------------------------------------------------------------------------
// Bảng trang nạp từ checkpoint
// ---------------------------------------------------------------------------

const KV17_D32: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory { budget: 1 GiB }
    k: f32[68, 32]
    v: f32[68, 32]
    bt: i32[1, 2]
    ts: i32[17, 1]
    tp: i32[17, 1]
    load_checkpoint("bt01.bin", bt)
    paged_kv_write(k, v, bt, ts, tp, 4, 16)
}
"#;

/// Hai tầng dùng hai bảng trang nạp từ checkpoint; các tensor còn lại theo driver.
const TWO_LAYER: &str = r#"train M on D {
    can_fail: true
    k0: f32[2, 4]
    v0: f32[2, 4]
    q: f32[2, 4]
    bt0: i32[1, 2]
    bt1: i32[1, 2]
    ts: i32[2, 1]
    tp: i32[2, 1]
    cl: i32[2, 1]
    load_checkpoint("bt.ckpt", bt0, bt1)
    k1 = k0 * k0
    v1 = v0 * v0
    paged_kv_write(k0, v0, bt0, ts, tp, 1, 2)
    paged_kv_write(k1, v1, bt1, ts, tp, 1, 2)
    y0 = paged_attention(q, bt0, ts, cl, 0, 1, 1, 2)
    y1 = paged_attention(q, bt1, ts, cl, 0, 1, 1, 2)
}
"#;

/// Hai tầng nhưng không nạp gì: chỉ khối 0 được ánh xạ tới trang, khối khác chưa ánh xạ, phải từ chối.
const TWO_LAYER_NO_LOAD: &str = r#"train M on D {
    can_fail: true
    k0: f32[2, 4]
    v0: f32[2, 4]
    q: f32[2, 4]
    bt0: i32[1, 2]
    bt1: i32[1, 2]
    ts: i32[2, 1]
    tp: i32[2, 1]
    cl: i32[2, 1]
    k1 = k0 * k0
    v1 = v0 * v0
    paged_kv_write(k0, v0, bt0, ts, tp, 1, 2)
    paged_kv_write(k1, v1, bt1, ts, tp, 1, 2)
    y0 = paged_attention(q, bt0, ts, cl, 0, 1, 1, 2)
    y1 = paged_attention(q, bt1, ts, cl, 0, 1, 1, 2)
}
"#;

/// Bảng trang hợp lệ (0 1) nạp từ checkpoint thì kv17_d32 chạy được.
#[test]
fn m2_checkpoint_block_table_valid_runs() {
    let dir = CaseDir::new("m2_ok");
    write_ckpt(&dir, "bt01.bin", &[i32_tensor("bt", &[1, 2], &[0, 1])]);
    let out = run_in(&dir, "kv17_d32.mll", KV17_D32, &[], &[]);
    assert_ok(&out);
}

/// Trang 5 không tồn tại trong pool nên bị báo D-0401 kèm tên bt, không phải lỗi X-0240.
#[test]
fn m2_checkpoint_block_table_out_of_range_refused_d0401() {
    let dir = CaseDir::new("m2_oob");
    write_ckpt(&dir, "bt01.bin", &[i32_tensor("bt", &[1, 2], &[0, 5])]);
    let out = run_in(&dir, "kv17_d32.mll", KV17_D32, &[], &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.2.contains("D-0401"), "{}", dump(&out));
    assert!(out.2.contains("bt"), "{}", dump(&out));
    assert!(!out.2.contains("X-0240"), "{}", dump(&out));
}

/// Hai tầng, mỗi tầng có bảng trang riêng: y0 đọc v0 và y1 đọc v0² đã ghi vào bảng của nó.
#[test]
fn m2_two_layers_with_two_loaded_block_tables() {
    let dir = CaseDir::new("m2_two");
    write_ckpt(
        &dir,
        "bt.ckpt",
        &[
            i32_tensor("bt0", &[1, 2], &[0, 1]),
            i32_tensor("bt1", &[1, 2], &[2, 3]),
        ],
    );
    let out = run_in(&dir, "two_layer.mll", TWO_LAYER, &[], &[]);
    assert_ok(&out);
    assert!(
        has_line(&out.1, "y0 = ", ": [1.0 2.0 3.0 4.0; 3.0 4.0 5.0 6.0]"),
        "{}",
        dump(&out)
    );
    assert!(
        has_line(&out.1, "y1 = ", ": [1.0 4.0 9.0 16.0; 13.0 20.0 29.0 40.0]"),
        "{}",
        dump(&out)
    );
}

// ---------------------------------------------------------------------------
// load_checkpoint không danh sách trong khối decode
// ---------------------------------------------------------------------------

/// Checkpoint model.ckpt: wte là I 4x4, w_out hoán vị vòng (w_out[t][(t+1) mod 4] = 1).
fn model_tensors() -> Vec<CheckpointTensor> {
    let eye: Vec<f32> = (0..16)
        .map(|i| if i / 4 == i % 4 { 1.0 } else { 0.0 })
        .collect();
    let w_out: Vec<f32> = (0..16)
        .map(|i| if i % 4 == (i / 4 + 1) % 4 { 1.0 } else { 0.0 })
        .collect();
    vec![
        f32_tensor("wte", &[4, 4], &eye),
        f32_tensor("w_out", &[4, 4], &w_out),
    ]
}

const DEC_NONAME: &str = r#"infer M {
    can_fail: true
    input prompt: i64[seq <= 4]
    output tokens: i64[gen <= 8]
    wte: f32[4, 4]
    w_out: f32[4, 4]
    load_checkpoint("model.ckpt")
    sequence s from prompt {
        repeat 3 times {
            x = embedding(s.last, wte)
            logits = x @ w_out
            next = argmax(logits)
            tokens.append(keep next)
        }
    }
}
"#;

const DEC_NAMED: &str = r#"infer M {
    can_fail: true
    input prompt: i64[seq <= 4]
    output tokens: i64[gen <= 8]
    wte: f32[4, 4]
    w_out: f32[4, 4]
    load_checkpoint("model.ckpt", wte, w_out)
    sequence s from prompt {
        repeat 3 times {
            x = embedding(s.last, wte)
            logits = x @ w_out
            next = argmax(logits)
            tokens.append(keep next)
        }
    }
}
"#;

/// load_checkpoint không danh sách trong decode: báo số tensor đã nạp và decode ra 1 2 3.
#[test]
fn m3_decode_no_name_list_loads_all_and_decodes() {
    let dir = CaseDir::new("m3_noname");
    write_ckpt(&dir, "model.ckpt", &model_tensors());
    write_tok(&dir, "prompt.tok", &[0]);
    let out = run_in(
        &dir,
        "dec_noname.mll",
        DEC_NONAME,
        &["--input", "prompt=prompt.tok"],
        &[],
    );
    assert_ok(&out);
    assert!(
        out.1.contains("checkpoint loaded (model.ckpt, 2 tensors)"),
        "{}",
        dump(&out)
    );
    assert!(out.1.contains("tokens: [1 2 3]"), "{}", dump(&out));
}

/// Cùng checkpoint với danh sách tên tường minh cho cùng dòng tokens.
#[test]
fn m3_decode_named_list_same_tokens() {
    let dir = CaseDir::new("m3_named");
    write_ckpt(&dir, "model.ckpt", &model_tensors());
    write_tok(&dir, "prompt.tok", &[0]);
    let out = run_in(
        &dir,
        "dec_named.mll",
        DEC_NAMED,
        &["--input", "prompt=prompt.tok"],
        &[],
    );
    assert_ok(&out);
    assert!(out.1.contains("tokens: [1 2 3]"), "{}", dump(&out));
}

// ---------------------------------------------------------------------------
// Các ca còn lại
// ---------------------------------------------------------------------------

/// Attention với cl 17 (tải từ cl17.bin); bảng trang chỉ có một khối nên chỉ khối 0 có trang.
const ATTN_CL17: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory { budget: 1 GiB }
    k: f32[16, 4]
    v: f32[16, 4]
    bt: i32[1, 2]
    ts: i32[16, 1]
    tp: i32[16, 1]
    q: f32[1, 4]
    aseq: i32[1, 1]
    cl: i32[1, 1]
    load_checkpoint("cl17.bin", cl)
    paged_kv_write(k, v, bt, ts, tp, 1, 16)
    o = paged_attention(q, bt, aseq, cl, 0.01, 1, 1, 16)
}
"#;

/// Đối chứng: cùng chương trình với cl 16 (tải từ cl16.bin).
const ATTN_CL16: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory { budget: 1 GiB }
    k: f32[16, 4]
    v: f32[16, 4]
    bt: i32[1, 2]
    ts: i32[16, 1]
    tp: i32[16, 1]
    q: f32[1, 4]
    aseq: i32[1, 1]
    cl: i32[1, 1]
    load_checkpoint("cl16.bin", cl)
    paged_kv_write(k, v, bt, ts, tp, 1, 16)
    o = paged_attention(q, bt, aseq, cl, 0.01, 1, 1, 16)
}
"#;

/// Dataset với seq <= 2 và tensor có seq 4.
const DS3: &str = r#"dataset D {
    source: "d_ok.tok"
    format: "tok"
    input: i64[batch <= 512, seq <= 2]
    target: i64[batch <= 512, seq <= 2]
}
train M on D {
    can_fail: true
    input: i64[2,4]
    target: i64[2,4]
    wte: f32[4, 8]
    e = embedding(input, wte)
}
"#;

/// Dataset với seq <= 8 và tensor có seq 4.
const DS4: &str = r#"dataset D {
    source: "d_ok.tok"
    format: "tok"
    input: i64[batch <= 2, seq <= 8]
    target: i64[batch <= 2, seq <= 8]
}
train M on D {
    can_fail: true
    input: i64[2,4]
    target: i64[2,4]
    wte: f32[4, 8]
    e = embedding(input, wte)
}
"#;

/// Chương trình train một khối với câu lệnh `stmt` cho kết quả một dòng.
fn kw_program(stmt: &str) -> String {
    format!(
        "train TinyLM on Corpus {{\n    can_fail: true\n    memory: TrainMemory {{\n        budget: 1 GiB\n    }}\n    a: f32[2, 2]\n    {stmt}\n}}\n"
    )
}

/// Tên `after` không phải từ khóa, chạy được và in đúng a + a.
#[test]
fn l1_keyword_like_name_after_runs() {
    let dir = CaseDir::new("l1_after");
    let out = run_in(&dir, "kw_after.mll", &kw_program("after = a + a"), &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("after = a + a: [2.0 4.0; 6.0 8.0]"),
        "{}",
        dump(&out)
    );
}

/// Tên `repeat` không phải từ khóa trong vị trí gán, chạy được.
#[test]
fn l1_keyword_like_name_repeat_runs() {
    let dir = CaseDir::new("l1_repeat");
    let out = run_in(&dir, "k2.mll", &kw_program("repeat = a + a"), &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("repeat = a + a: [2.0 4.0; 6.0 8.0]"),
        "{}",
        dump(&out)
    );
}

/// Tên `sequence` không phải từ khóa trong vị trí gán, chạy được.
#[test]
fn l1_keyword_like_name_sequence_runs() {
    let dir = CaseDir::new("l1_sequence");
    let out = run_in(&dir, "k3.mll", &kw_program("sequence = a + a"), &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("sequence = a + a: [2.0 4.0; 6.0 8.0]"),
        "{}",
        dump(&out)
    );
}

/// Cast với đích là chuỗi phải báo đúng "cast target must be a dtype name", không báo unknown name.
#[test]
fn l2_cast_string_target_message() {
    let dir = CaseDir::new("l2_cast");
    let out = run_in(
        &dir,
        "cast_msg.mll",
        &kw_program("y = cast(a, \"f16\")"),
        &[],
        &[],
    );
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(
        out.2.contains("cast target must be a dtype name"),
        "{}",
        dump(&out)
    );
    assert!(!out.2.contains("unknown name"), "{}", dump(&out));
}

/// Số 18446744073709551615 (u64 cực đại) trong câu so sánh phải được nêu nguyên văn trong thông báo.
#[test]
fn l2_u64_max_literal_is_quoted_in_message() {
    let dir = CaseDir::new("l2_u2");
    let src = r#"infer TinyDecode {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    wte: f32[4, 3]
    w_out: f32[3, 4]
    sequence s from prompt {
        repeat 2 times {
            h = embedding(s.last, wte)
            logits = h @ w_out
            next = argmax(logits)
            tokens.append(keep next)
            stop when next == 18446744073709551615
        }
    }
}
"#;
    let out = run_in(&dir, "u2.mll", src, &[], &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.2.contains("18446744073709551615"), "{}", dump(&out));
}

/// Chương trình hợp lệ có BOM (U+FEFF) ở đầu tệp vẫn chạy được.
#[test]
fn l3_program_with_leading_bom_runs() {
    let dir = CaseDir::new("l3_bom");
    let body = "train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n    }\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = a + b\n}\n";
    let src = format!("\u{FEFF}{body}");
    let out = run_in(&dir, "bom.mll", &src, &[], &[]);
    assert_ok(&out);
}

/// Thân attention với cl 17 cần hai trang nhưng bảng chỉ ánh xạ khối 0 tới trang: phải từ chối.
#[test]
fn l4_attention_cl17_refused_maps_every_block_to_page_0() {
    let dir = CaseDir::new("l4_cl17");
    write_ckpt(&dir, "cl17.bin", &[i32_tensor("cl", &[1, 1], &[17])]);
    let out = run_in(&dir, "attn_cl17.mll", ATTN_CL17, &[], &[]);
    assert_refused(&out, &["maps only block 0 to a page"]);
}

/// Đối chứng cl 16: cùng chương trình chạy được và in 53 54 55 56.
#[test]
fn l4_ctrl_attention_cl16_runs() {
    let dir = CaseDir::new("l4_cl16");
    write_ckpt(&dir, "cl16.bin", &[i32_tensor("cl", &[1, 1], &[16])]);
    let out = run_in(&dir, "attn_cl16.mll", ATTN_CL16, &[], &[]);
    assert_ok(&out);
    assert!(out.1.contains("[53.0 54.0 55.0 56.0]"), "{}", dump(&out));
}

/// Hai tầng không nạp bảng trang: chỉ khối 0 có trang, khối khác chưa ánh xạ, phải báo và nêu bt0 và bt1.
#[test]
fn l4_two_layer_without_load_refused() {
    let dir = CaseDir::new("l4_two_noload");
    let out = run_in(&dir, "two_layer_no_load.mll", TWO_LAYER_NO_LOAD, &[], &[]);
    assert_refused(&out, &["maps only block 0 to a page", "bt0", "bt1"]);
}

/// `y = axpy(y, y, 2.0)` gán lại chính đầu vào nên phải từ chối và gợi ý copy(.
#[test]
fn l5_axpy_self_refused_suggests_copy() {
    let dir = CaseDir::new("l5_axpy");
    let src = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory { budget: 1 GiB }
    a: f32[2, 2]
    y = a + a
    y = axpy(y, y, 2.0)
}
"#;
    let out = run_in(&dir, "axpy_self.mll", src, &[], &[]);
    assert_refused(&out, &["copy("]);
}

/// Shape [2^62, 0] có 0 phần tử; không được treo, `y = a + a` in rỗng trong 30 giây.
#[test]
fn l6_huge_zero_width_tensor_finishes_within_30_seconds() {
    let dir = CaseDir::new("l6_huge4");
    let src = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory { budget: 1 GiB }
    a: f32[4611686018427387904, 0]
    y = a + a
}
"#;
    let out = run_limited(&dir, "huge_zero_width.mll", src, &[]);
    assert_ok(&out);
    assert!(out.1.contains("y = a + a: []"), "{}", dump(&out));
}

/// Dim 2^64-1 vượt i64 nên phải từ chối N-0043 trong 30 giây, không treo.
#[test]
fn l6_dim_above_i64_max_refused() {
    let dir = CaseDir::new("l6_dim_u64");
    let src = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory { budget: 1 GiB }
    a: f32[18446744073709551615, 0]
    y = a + a
}
"#;
    let out = run_limited(&dir, "huge4.mll", src, &[]);
    assert_refused(&out, &["18446744073709551615"]);
}

/// Dataset có seq 4 vượt chặn seq <= 2 nên báo D-0401 kèm "seq bound 2".
#[test]
fn l8_dataset_seq_over_bound_refused_d0401() {
    let dir = CaseDir::new("l8_ds3");
    write_tok(&dir, "d_ok.tok", &[0, 1, 2, 3, 0, 1, 2, 3, 0]);
    let out = run_in(&dir, "ds3.mll", DS3, &[], &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.2.contains("D-0401"), "{}", dump(&out));
    assert!(out.2.contains("seq bound 2"), "{}", dump(&out));
}

/// Dataset với seq <= 8 và tensor [2,4] chạy được.
#[test]
fn l8_dataset_seq_within_bound_runs() {
    let dir = CaseDir::new("l8_ds4");
    write_tok(&dir, "d_ok.tok", &[0, 1, 2, 3, 0, 1, 2, 3, 0]);
    let out = run_in(&dir, "ds4.mll", DS4, &[], &[]);
    assert_ok(&out);
}

/// Batch <= 2 nhưng tensor có batch 3 với 13 token: báo D-0401 và nêu batch.
#[test]
fn l8_dataset_batch_over_bound_refused_d0401() {
    let dir = CaseDir::new("l8_batch");
    write_tok(&dir, "d13.tok", &[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0]);
    let src = r#"dataset D {
    source: "d13.tok"
    format: "tok"
    input: i64[batch <= 2, seq <= 8]
    target: i64[batch <= 2, seq <= 8]
}
train M on D {
    can_fail: true
    input: i64[3,4]
    target: i64[3,4]
    wte: f32[4, 8]
    e = embedding(input, wte)
}
"#;
    let out = run_in(&dir, "ds_batch.mll", src, &[], &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.2.contains("D-0401"), "{}", dump(&out));
    assert!(out.2.contains("batch"), "{}", dump(&out));
}

/// Tệp chương trình có byte 0xFF trong tên vẫn chạy được.
#[test]
fn l9_program_file_name_with_0xff_byte_runs() {
    let dir = CaseDir::new("l9_name");
    let program = dir.0.join(OsString::from_vec(b"prog_\xff.mll".to_vec()));
    let src = train_prog(&["a: f32[2, 2]", "b: f32[2, 2]", "y = a + b"]);
    std::fs::write(&program, &src).expect("ghi chương trình có tên byte 0xFF");
    let args = vec![OsString::from("run"), program.into_os_string()];
    let out = run_args(&dir, &args, &[]);
    assert_ok(&out);
}

/// Cờ `--x\xff` không hợp lệ thì thoát mã 2 với usage, không panic.
#[test]
fn l9_flag_with_0xff_byte_is_usage_error() {
    let dir = CaseDir::new("l9_flag");
    let program = dir.path("p.mll");
    let src = train_prog(&["a: f32[2, 2]", "b: f32[2, 2]", "y = a + b"]);
    std::fs::write(&program, &src).expect("ghi chương trình");
    let args = vec![
        OsString::from("run"),
        OsString::from_vec(b"--x\xff".to_vec()),
        program.into_os_string(),
    ];
    let out = run_args(&dir, &args, &[]);
    assert_eq!(out.0, 2, "{}", dump(&out));
    assert!(out.2.contains("usage:"), "{}", dump(&out));
    assert!(!out.2.contains("panicked"), "{}", dump(&out));
}

// ---------------------------------------------------------------------------
// Ba khối cùng tên và autocast theo khối train
// ---------------------------------------------------------------------------

const THREE_BLOCKS_DUP: &str = r#"train A on C {
    can_fail: true
    p: f32[1, 2]
    x = p + p
}
train B on C {
    can_fail: true
    x: f32[1, 2]
    q = x + x
}
infer M {
    can_fail: true
    x: f32[1, 2]
    r = x + x
}
"#;

const THREE_BLOCKS_DUP_INFER_FIRST: &str = r#"infer M {
    can_fail: true
    x: f32[1, 2]
    r = x + x
}
train A on C {
    can_fail: true
    p: f32[1, 2]
    x = p + p
}
train B on C {
    can_fail: true
    x: f32[1, 2]
    q = x + x
}
"#;

const N1_TRAIN_FIRST: &str = r#"train T on C {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        autocast: "bf16"
    }
    a: f32[1, 4]
    m: f32[4, 4]
    y = a @ m
    z = y @ m
}
infer M {
    can_fail: true
    b: f32[1, 4]
    n: f32[4, 4]
    u = b @ n
    v = u @ n
}
"#;

const N1_INFER_FIRST: &str = r#"infer M {
    can_fail: true
    b: f32[1, 4]
    n: f32[4, 4]
    u = b @ n
    v = u @ n
}
train T on C {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        autocast: "bf16"
    }
    a: f32[1, 4]
    m: f32[4, 4]
    y = a @ m
    z = y @ m
}
"#;

/// Bốn dòng đúng nguyên văn: hai dòng khối train (có autocast), hai dòng khối infer.
const N1_LINES: [&str; 4] = [
    "y = a @ m: [90.0 100.0 110.0 120.0]",
    "z = y @ m: [3136.0 3552.0 3984.0 4416.0]",
    "u = b @ n: [90.0 100.0 110.0 120.0]",
    "v = u @ n: [3140.0 3560.0 3980.0 4400.0]",
];

/// Chạy chương trình trên ở cả hai lane, mã thoát 0 và có đủ bốn dòng đúng nguyên văn từng dòng.
fn assert_n1_lines(src: &str, tag: &str) {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(tag);
        let out = run_in(&dir, "n1.mll", src, &[], &[("MLL_KERNEL_PATH", lane)]);
        assert_ok(&out);
        for line in N1_LINES {
            assert!(
                out.1.lines().any(|l| l == line),
                "lane {lane}, thiếu dòng {line:?}:\n{}",
                dump(&out)
            );
        }
    }
}

/// Ba khối, `x` khai báo ở khối train B và khối infer M: U-0205 kèm duplicate tensor name x.
#[test]
fn h4_three_blocks_typed_twice_is_duplicate() {
    let dir = CaseDir::new("h4_three_dup");
    let out = run_in(&dir, "three_blocks.mll", THREE_BLOCKS_DUP, &[], &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.2.contains("U-0205"), "{}", dump(&out));
    assert!(out.2.contains("duplicate tensor name x"), "{}", dump(&out));
}

/// Cùng lỗi như trên nhưng khối infer M đứng đầu file: vẫn U-0205 kèm duplicate tensor name x.
#[test]
fn h4_three_blocks_typed_twice_infer_first_is_duplicate() {
    let dir = CaseDir::new("h4_three_dup_if");
    let out = run_in(
        &dir,
        "three_blocks_if.mll",
        THREE_BLOCKS_DUP_INFER_FIRST,
        &[],
        &[],
    );
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.2.contains("U-0205"), "{}", dump(&out));
    assert!(out.2.contains("duplicate tensor name x"), "{}", dump(&out));
}

/// Autocast bf16 của khối train chỉ áp trong khối train, khối infer đứng sau không bị ảnh hưởng.
#[test]
fn n1_autocast_stays_in_train_block() {
    assert_n1_lines(N1_TRAIN_FIRST, "n1_train_first");
}

/// Cùng chương trình với khối infer đứng trước, autocast của khối train vẫn chỉ ở khối train.
#[test]
fn n1_autocast_stays_in_train_block_infer_first() {
    assert_n1_lines(N1_INFER_FIRST, "n1_infer_first");
}

// ---------------------------------------------------------------------------
// ctx_len tính từ cast, slot trùng, bảng nạp đảo trang
// ---------------------------------------------------------------------------

/// ctx_len = cast(scale(cf, SCALE)), bảng `bt` mặc định chỉ ánh xạ khối 0 tới trang.
const L4_CTX_SRC: &str = r#"infer M {
    can_fail: true
    k: f32[4, 2]
    v: f32[4, 2]
    q: f32[1, 2]
    bt: i32[1, 2]
    s: i32[4, 1]
    p: i32[4, 1]
    s1: i32[1, 1]
    cf: f32[1, 1]
    paged_kv_write(k, v, bt, s, p, 1, 4)
    c2 = scale(cf, SCALE)
    ci = cast(c2, i32)
    y = paged_attention(q, bt, s1, ci, 1.0, 1, 1, 4)
}
"#;

/// Hai token ghi cùng một slot; `bt` và `p` nạp từ in.ckpt (bt = 0, p = 0 0).
const M2_DUP_SLOT: &str = r#"infer M {
    can_fail: true
    k: f32[2, 2]
    v: f32[2, 2]
    q: f32[1, 2]
    bt: i32[1, 1]
    s: i32[2, 1]
    p: i32[2, 1]
    s1: i32[1, 1]
    c: i32[1, 1]
    load_checkpoint("in.ckpt", bt, p)
    paged_kv_write(k, v, bt, s, p, 1, 4)
    y = paged_attention(q, bt, s1, c, 1.0, 1, 1, 4)
}
"#;

/// Bảng `bt` nạp [1, 0] (đảo hai trang), ctx_len 6 do cast tính từ cf.
const M2_CTX6: &str = r#"infer M {
    can_fail: true
    k: f32[6, 2]
    v: f32[6, 2]
    q: f32[1, 2]
    bt: i32[1, 2]
    s: i32[6, 1]
    p: i32[6, 1]
    s1: i32[1, 1]
    cf: f32[1, 1]
    load_checkpoint("in.ckpt", bt)
    paged_kv_write(k, v, bt, s, p, 1, 4)
    c2 = scale(cf, 6.0)
    ci = cast(c2, i32)
    y = paged_attention(q, bt, s1, ci, 1.0, 1, 1, 4)
    y1 = scale(y, 1000.0)
}
"#;

/// Số đọc từ dòng stdout bắt đầu bằng `head`, lấy phần `[...]` cuối dòng (một hàng) thành f64.
fn row_values(stdout: &str, head: &str) -> Option<Vec<f64>> {
    let line = stdout.lines().find(|l| l.starts_with(head))?;
    let open = line.rfind('[')?;
    let close = line.rfind(']')?;
    line[open + 1..close]
        .split_whitespace()
        .map(|t| t.parse::<f64>().ok())
        .collect()
}

/// y = softmax(scale·k·q)·v với k, v là ma trận phẳng [n, d] và q là một hàng [d], tính bằng f64.
fn attn_ref(k: &[f64], v: &[f64], q: &[f64], scale: f64, d: usize) -> Vec<f64> {
    let n = k.len() / d;
    let scores: Vec<f64> = (0..n)
        .map(|i| scale * (0..d).map(|j| k[i * d + j] * q[j]).sum::<f64>())
        .collect();
    let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
    let z: f64 = exps.iter().sum();
    (0..d)
        .map(|j| (0..n).map(|i| exps[i] * v[i * d + j]).sum::<f64>() / z)
        .collect()
}

/// So từng số đọc được với giá trị kỳ vọng, dung sai 1e-3.
fn assert_close(got: &[f64], want: &[f64], ctx: &str) {
    assert_eq!(got.len(), want.len(), "{ctx}: số phần tử của y");
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-3, "{ctx}: đọc {g}, kỳ vọng {w}");
    }
}

/// ctx_len 6 từ cast vượt một trang 4 token, bảng mặc định chỉ có khối 0: từ chối ở cả hai lane.
#[test]
fn l4_computed_ctx_len_past_one_page_refused() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new("l4_ctx_past");
        let src = L4_CTX_SRC.replace("SCALE", "6.0");
        let out = run_in(
            &dir,
            "ctx_past.mll",
            &src,
            &[],
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_eq!(out.0, 1, "lane {lane}:\n{}", dump(&out));
        assert!(out.2.contains("N-0043"), "lane {lane}:\n{}", dump(&out));
        assert!(out.2.contains("bt"), "lane {lane}:\n{}", dump(&out));
        assert!(
            out.2.contains("maps only block 0 to a page"),
            "lane {lane}:\n{}",
            dump(&out)
        );
        assert!(!out.2.contains("X-0240"), "lane {lane}:\n{}", dump(&out));
        assert!(
            !out.2.contains("free_list="),
            "lane {lane}:\n{}",
            dump(&out)
        );
        assert_eq!(
            count_prefix(&out.1, "y = "),
            0,
            "lane {lane}:\n{}",
            dump(&out)
        );
    }
}

/// Đối chứng: ctx_len 4 vừa một trang, chạy được và y khớp softmax(k·q)·v ở cả hai lane.
#[test]
fn l4_computed_ctx_len_within_one_page_runs() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new("l4_ctx_within");
        let base = L4_CTX_SRC.replace("SCALE", "4.0");
        let body = base
            .strip_suffix("}\n")
            .expect("L4_CTX_SRC kết thúc bằng }");
        let src = format!("{body}    y1 = scale(y, 1000.0)\n}}\n");
        let out = run_in(
            &dir,
            "ctx_within.mll",
            &src,
            &[],
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_ok(&out);
        // Driver in một chữ số thập phân nên nhân 1000 trong chương trình, chia lại khi đọc.
        let got: Vec<f64> = row_values(&out.1, "y1 = ")
            .unwrap_or_else(|| panic!("thiếu dòng y1:\n{}", dump(&out)))
            .iter()
            .map(|v| v / 1000.0)
            .collect();
        // k và v do driver điền 1..8 (4 hàng [2i+1, 2i+2]), q = [1, 2], scale = 1.0.
        let kv: Vec<f64> = (1..=8).map(|x| x as f64).collect();
        let want = attn_ref(&kv, &kv, &[1.0, 2.0], 1.0, 2);
        assert_close(&got, &want, &format!("lane {lane}"));
    }
}

/// Hai token ghi cùng một slot là lỗi dữ liệu D-0401, không phải X-0240, ở cả hai lane.
#[test]
fn m2_duplicate_slot_is_data_error() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new("m2_dup_slot");
        write_ckpt(
            &dir,
            "in.ckpt",
            &[
                i32_tensor("bt", &[1, 1], &[0]),
                i32_tensor("p", &[2, 1], &[0, 0]),
            ],
        );
        let out = run_in(
            &dir,
            "dup_slot.mll",
            M2_DUP_SLOT,
            &[],
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_eq!(out.0, 1, "lane {lane}:\n{}", dump(&out));
        assert!(out.2.contains("D-0401"), "lane {lane}:\n{}", dump(&out));
        for banned in ["X-0240", "COMPILER", "free_list="] {
            assert!(
                !out.2.contains(banned),
                "lane {lane}, có {banned:?}:\n{}",
                dump(&out)
            );
        }
    }
}

/// Bảng nạp [1, 0] và ctx_len 6 từ cast cho y khớp softmax(k·q)·v theo thứ tự logic, dung sai 1e-3.
#[test]
fn m2_computed_ctx_len_with_loaded_table_runs() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new("m2_ctx6");
        write_ckpt(&dir, "in.ckpt", &[i32_tensor("bt", &[1, 2], &[1, 0])]);
        let out = run_in(&dir, "ctx6.mll", M2_CTX6, &[], &[("MLL_KERNEL_PATH", lane)]);
        assert_ok(&out);
        // Driver in một chữ số thập phân nên đọc y1 = 1000·y rồi chia lại.
        let got: Vec<f64> = row_values(&out.1, "y1 = ")
            .unwrap_or_else(|| panic!("thiếu dòng y1:\n{}", dump(&out)))
            .iter()
            .map(|v| v / 1000.0)
            .collect();
        // k = v do driver điền 1..12: hàng i là [2i+1, 2i+2], q = [1, 2], scale = 1.0.
        let kv: Vec<f64> = (1..=12).map(|x| x as f64).collect();
        let want = attn_ref(&kv, &kv, &[1.0, 2.0], 1.0, 2);
        assert_close(&got, &want, &format!("lane {lane}"));
    }
}

/// Bảng nạp hai mục trỏ trang 9 và 5 (pool có 128 trang), cl = 4 nạp từ checkpoint.
const M2_PAST_ENTRY: &str = r#"infer M {
    can_fail: true
    k: f32[4, 2]
    v: f32[4, 2]
    q: f32[1, 2]
    bt: i32[1, 2]
    s: i32[4, 1]
    p: i32[4, 1]
    s1: i32[1, 1]
    cl: i32[1, 1]
    load_checkpoint("in.ckpt", bt, cl)
    paged_kv_write(k, v, bt, s, p, 1, 2)
    y = paged_attention(q, bt, s1, cl, 1.0, 1, 1, 2)
    y1 = scale(y, 1000.0)
}
"#;

/// Bảng nạp [9, 5] vượt số mục nhưng nằm trong pool: chạy được và y khớp công thức, ở cả hai lane.
#[test]
fn m2_loaded_page_past_entry_count_but_inside_pool_runs() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new("m2_past_entry");
        write_ckpt(
            &dir,
            "in.ckpt",
            &[
                i32_tensor("bt", &[1, 2], &[9, 5]),
                i32_tensor("cl", &[1, 1], &[4]),
            ],
        );
        let out = run_in(
            &dir,
            "past_entry.mll",
            M2_PAST_ENTRY,
            &[],
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_ok(&out);
        // Driver in một chữ số thập phân nên đọc y1 = 1000·y rồi chia lại.
        let got: Vec<f64> = row_values(&out.1, "y1 = ")
            .unwrap_or_else(|| panic!("thiếu dòng y1:\n{}", dump(&out)))
            .iter()
            .map(|v| v / 1000.0)
            .collect();
        // k = v do driver điền 1..8: hàng i là [2i+1, 2i+2], q = [1, 2], scale = 1.0.
        let kv: Vec<f64> = (1..=8).map(|x| x as f64).collect();
        let want = attn_ref(&kv, &kv, &[1.0, 2.0], 1.0, 2);
        assert_close(&got, &want, &format!("lane {lane}"));
    }
}

/// Đối chứng: bảng nạp [9, 128] trỏ trang 128 ngoài pool 128 trang: D-0401 kèm bt[0][1], không X-0240.
#[test]
fn m2_loaded_page_past_pool_is_data_error() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new("m2_past_pool");
        write_ckpt(
            &dir,
            "in.ckpt",
            &[
                i32_tensor("bt", &[1, 2], &[9, 128]),
                i32_tensor("cl", &[1, 1], &[4]),
            ],
        );
        let out = run_in(
            &dir,
            "past_pool.mll",
            M2_PAST_ENTRY,
            &[],
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_eq!(out.0, 1, "lane {lane}:\n{}", dump(&out));
        assert!(out.2.contains("D-0401"), "lane {lane}:\n{}", dump(&out));
        assert!(out.2.contains("bt[0][1]"), "lane {lane}:\n{}", dump(&out));
        assert!(out.2.contains("P = 128"), "lane {lane}:\n{}", dump(&out));
        assert!(!out.2.contains("X-0240"), "lane {lane}:\n{}", dump(&out));
    }
}

// ---------------------------------------------------------------------------
// Embedding ghép trục, phạm vi khối, câu lỗi literal và MLL_KERNEL_PATH
// ---------------------------------------------------------------------------

/// Các số trong cặp `[...]` cuối của dòng, tách theo khoảng trắng và `;`: đọc ma trận in nhiều hàng.
fn grid_nums(line: &str) -> Option<Vec<f64>> {
    let open = line.rfind('[')?;
    let close = line.rfind(']')?;
    line[open + 1..close]
        .split(|c: char| c.is_whitespace() || c == ';')
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<f64>().ok())
        .collect()
}

/// Dòng đầu tiên của stdout bắt đầu bằng `prefix`, hoặc None nếu không có dòng nào.
fn first_line(stdout: &str, prefix: &str) -> Option<String> {
    stdout
        .lines()
        .find(|l| l.starts_with(prefix))
        .map(str::to_string)
}

// Embedding với idx [1, 1] ghép với ma trận nhiều hàng.

const A1_ROWS: &str = r#"train M on D {
    can_fail: true
    idx: i64[1, 1]
    wte: f32[4, 3]
    pos: f32[2, 3]
    e = embedding(idx, wte)
    s = e + pos
    d = pos - e
    m = pos * e
    q = pos / e
    t = s + pos
    p = softmax(s)
}
"#;

const A1_ADD_IDX2: &str = r#"train M on D {
    can_fail: true
    idx: i64[1, 1]
    idx2: i64[2, 1]
    wte: f32[4, 3]
    pos: f32[2, 3]
    e = embedding(idx, wte)
    s = e + pos
    e2 = embedding(idx2, wte)
    y = s + e2
}
"#;

const A1_IDX_1X2: &str = r#"train M on D {
    can_fail: true
    idx: i64[1, 2]
    wte: f32[4, 3]
    pos: f32[2, 3]
    e = embedding(idx, wte)
    y = e + pos
}
"#;

/// Idx [1, 1] ghép với pos nhiều hàng cho đúng sáu dòng kết quả ở cả hai lane.
#[test]
fn a1_embedding_idx_1x1_broadcasts_over_rows_both_lanes() {
    let expected = [
        "s = e + pos: [2.0 4.0 6.0; 5.0 7.0 9.0]",
        "d = pos - e: [0.0 0.0 0.0; 3.0 3.0 3.0]",
        "m = pos * e: [1.0 4.0 9.0; 4.0 10.0 18.0]",
        "q = pos / e: [1.0 1.0 1.0; 4.0 2.5 2.0]",
        "t = s + pos: [3.0 6.0 9.0; 9.0 12.0 15.0]",
        "p = softmax(s): [0.0 0.1 0.9; 0.0 0.1 0.9]",
    ];
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("a1_rows_{lane}"));
        let out = run_in(
            &dir,
            "a1_rows.mll",
            A1_ROWS,
            &[],
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_ok(&out);
        for line in expected {
            assert!(
                out.1.contains(line),
                "lane {lane}: thiếu dòng {line:?}\n{}",
                dump(&out)
            );
        }
    }
}

/// Từ chối: cộng e với e2 từ idx2 [2, 1] lệch trục, kết quả [2, 2, 3] không lưu được nên phải dừng.
#[test]
fn a1_embedding_sum_on_wrong_axes_refused() {
    let dir = CaseDir::new("a1_wrong_axes");
    let out = run_in(&dir, "a1_add_idx2.mll", A1_ADD_IDX2, &[], &[]);
    assert_refused(&out, &["along the wrong axes"]);
}

/// Từ chối: e từ idx [1, 2] cộng với pos [2, 3] lệch trục, phải dừng với thông điệp trục sai.
#[test]
fn a1_embedding_idx_1x2_plus_matrix_refused() {
    let dir = CaseDir::new("a1_1x2");
    let out = run_in(&dir, "a1_idx_1x2.mll", A1_IDX_1X2, &[], &[]);
    assert_refused(&out, &["along the wrong axes"]);
}

// dense_attention với q là embedding [r, 1].

const A2_ATTN: &str = r#"train M on D {
    can_fail: true
    idx: i64[2, 1]
    w: f32[4, 2]
    k: f32[3, 2]
    v: f32[3, 2]
    e = embedding(idx, w)
    y = dense_attention(e, k, v, 0.25, false)
    y1 = scale(y, 1000.0)
}
"#;

const A2_CAUSAL_ONE_KEY: &str = r#"train M on D {
    can_fail: true
    idx: i64[2, 1]
    w: f32[4, 2]
    k: f32[1, 2]
    v: f32[1, 2]
    e = embedding(idx, w)
    y = dense_attention(e, k, v, 0.25, true)
}
"#;

const A2_CAUSAL_THREE_KEYS: &str = r#"train M on D {
    can_fail: true
    idx: i64[2, 1]
    w: f32[4, 2]
    k: f32[3, 2]
    v: f32[3, 2]
    e = embedding(idx, w)
    y = dense_attention(e, k, v, 0.25, true)
}
"#;

const A2_EMB_AS_KV: &str = r#"train M on D {
    can_fail: true
    q: f32[3, 2]
    idx: i64[2, 1]
    w: f32[4, 2]
    e = embedding(idx, w)
    y = dense_attention(q, e, e, 0.25, false)
}
"#;

/// q là embedding [2, 1] cho e = [1 2; 3 4]; mỗi số của y1 khớp tham chiếu f64 trong dung sai 0.1, cả hai lane.
#[test]
fn a2_dense_attention_embedding_query_matches_reference_both_lanes() {
    let k: [f64; 6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let mut want = Vec::new();
    for q in [[1.0_f64, 2.0], [3.0, 4.0]] {
        want.extend(
            attn_ref(&k, &k, &q, 0.25, 2)
                .into_iter()
                .map(|x| x * 1000.0),
        );
    }
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("a2_attn_{lane}"));
        let out = run_in(
            &dir,
            "a2_attn.mll",
            A2_ATTN,
            &[],
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_ok(&out);
        let line = first_line(&out.1, "y1 = ")
            .unwrap_or_else(|| panic!("lane {lane}: thiếu dòng y1\n{}", dump(&out)));
        let got = grid_nums(&line).unwrap_or_else(|| {
            panic!(
                "lane {lane}: không đọc được số trong {line:?}\n{}",
                dump(&out)
            )
        });
        assert_eq!(got.len(), want.len(), "lane {lane}:\n{}", dump(&out));
        for (g, w) in got.iter().zip(&want) {
            assert!(
                (g - w).abs() <= 0.1,
                "lane {lane}: đọc {g}, kỳ vọng {w}\n{}",
                dump(&out)
            );
        }
    }
}

/// Causal với một khóa, mọi hàng của e chỉ thấy v[0] nên dòng y là [1 2; 1 2].
#[test]
fn a2_dense_attention_causal_single_key_copies_value() {
    let dir = CaseDir::new("a2_causal1");
    let out = run_in(&dir, "a2_causal1.mll", A2_CAUSAL_ONE_KEY, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1
            .contains("y = dense_attention(e, k, v, 0.25, true): [1.0 2.0; 1.0 2.0]"),
        "{}",
        dump(&out)
    );
}

/// Từ chối: is_causal với k, v ba hàng trong khi e có hai hàng, phải nêu dense_attention và causal.
#[test]
fn a2_dense_attention_causal_with_three_keys_refused() {
    let dir = CaseDir::new("a2_causal3");
    let out = run_in(&dir, "a2_causal3.mll", A2_CAUSAL_THREE_KEYS, &[], &[]);
    assert_refused(&out, &["`dense_attention`", "causal"]);
}

/// Từ chối: embedding [2, 1] đưa vào làm k và v của dense_attention, phải nêu dense_attention.
#[test]
fn a2_dense_attention_embedding_as_kv_refused() {
    let dir = CaseDir::new("a2_emb_kv");
    let out = run_in(&dir, "a2_emb_kv.mll", A2_EMB_AS_KV, &[], &[]);
    assert_refused(&out, &["`dense_attention`"]);
}

// loss_scale chỉ áp cho khối có nó.

const B1_LOSS_A: &str = r#"train A on D {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        loss_scale: 1024.0
    }
    a: f32[2, 2]
    y = a @ a
}
"#;

const B1_PLAIN_A: &str = r#"train A on D {
    can_fail: true
    a: f32[2, 2]
    y = a @ a
}
"#;

const B1_PLAIN_B: &str = r#"train B on D {
    can_fail: true
    pb: f32[2, 2]
    lb = sum(pb)
    backward(lb)
}
"#;

const B1_LOSS_B: &str = r#"train B on D {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        loss_scale: 1024.0
    }
    pb: f32[2, 2]
    lb = sum(pb)
    backward(lb)
}
"#;

/// Khối A có loss_scale đứng trước khối B không làm grad của B thành 1024.
#[test]
fn b1_loss_scale_in_block_a_does_not_reach_block_b() {
    let dir = CaseDir::new("b1_a_first");
    let src = format!("{}{}", B1_LOSS_A, B1_PLAIN_B);
    let out = run_in(&dir, "b1_a_first.mll", &src, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("grad pb: [1.0 1.0; 1.0 1.0]"),
        "{}",
        dump(&out)
    );
}

/// Cùng kiểm tra với khối B đứng trước khối A có loss_scale.
#[test]
fn b1_loss_scale_in_block_a_does_not_reach_block_b_when_b_first() {
    let dir = CaseDir::new("b1_b_first");
    let src = format!("{}{}", B1_PLAIN_B, B1_LOSS_A);
    let out = run_in(&dir, "b1_b_first.mll", &src, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("grad pb: [1.0 1.0; 1.0 1.0]"),
        "{}",
        dump(&out)
    );
}

/// Đối chứng: khi loss_scale nằm ở khối B, grad pb của chính B là 1024.
#[test]
fn b1_loss_scale_in_block_b_scales_its_own_grad() {
    let dir = CaseDir::new("b1_ctrl");
    let src = format!("{}{}", B1_PLAIN_A, B1_LOSS_B);
    let out = run_in(&dir, "b1_ctrl.mll", &src, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("grad pb: [1024.0 1024.0; 1024.0 1024.0]"),
        "{}",
        dump(&out)
    );
}

// Khối không có backward không đổi đồ thị backward của khối khác.

const B2_SCALE_TWICE_A: &str = r#"train A on D {
    can_fail: true
    pa: f32[2, 2]
    v = scale(pa, 0.5)
    v = scale(pa, 2.0)
}
"#;

const B2_AXPY_INFER_A: &str = r#"infer A {
    can_fail: true
    pa: f32[2, 2]
    v = scale(pa, 0.5)
    v = axpy(v, pa, 2.0)
}
"#;

const B2_TRAIN_B: &str = r#"train B on D {
    can_fail: true
    pb: f32[2, 2]
    lb = sum(pb)
    backward(lb)
}
"#;

const B2_TRAIN_B_ADAM: &str = r#"train B on D {
    can_fail: true
    epochs: 2
    optimizer: AdamW { lr: 0.1 }
    pb: f32[2, 2]
    lb = sum(pb)
    backward(lb)
}
"#;

/// Khối A gán lại v hai lần không làm hỏng backward của khối B, ở cả hai lane.
#[test]
fn b2_scale_twice_in_block_a_keeps_block_b_backward_both_lanes() {
    let src = format!("{}{}", B2_SCALE_TWICE_A, B2_TRAIN_B);
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("b2_scale_{lane}"));
        let out = run_in(
            &dir,
            "b2_scale.mll",
            &src,
            &[],
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_ok(&out);
        assert!(
            out.1.contains("v = scale(pa, 2): [2.0 4.0; 6.0 8.0]"),
            "lane {lane}:\n{}",
            dump(&out)
        );
        assert!(
            out.1.contains("lb = sum(pb): [10.0]"),
            "lane {lane}:\n{}",
            dump(&out)
        );
        assert!(
            out.1.contains("grad pb: [1.0 1.0; 1.0 1.0]"),
            "lane {lane}:\n{}",
            dump(&out)
        );
        assert_eq!(count_prefix(&out.1, "grad "), 1, "{}", dump(&out));
    }
}

/// Khối infer A với axpy không làm đổi backward của khối B: đúng một dòng grad.
#[test]
fn b2_infer_axpy_block_keeps_block_b_backward() {
    let src = format!("{}{}", B2_AXPY_INFER_A, B2_TRAIN_B);
    let dir = CaseDir::new("b2_axpy");
    let out = run_in(&dir, "b2_axpy.mll", &src, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("v = axpy(v, pa, 2): [2.5 5.0; 7.5 10.0]"),
        "{}",
        dump(&out)
    );
    assert!(
        out.1.contains("grad pb: [1.0 1.0; 1.0 1.0]"),
        "{}",
        dump(&out)
    );
    assert_eq!(count_prefix(&out.1, "grad "), 1, "{}", dump(&out));
}

/// Epochs và optimizer của khối B chạy hai bước không cộng dồn sang khối infer, và param pb khớp chương trình chỉ có khối B.
#[test]
fn b2_adamw_epochs_stay_in_block_b() {
    let dir = CaseDir::new("b2_adam");
    let src = format!("{}{}", B2_AXPY_INFER_A, B2_TRAIN_B_ADAM);
    let combined = run_in(&dir, "b2_adam.mll", &src, &[], &[]);
    assert_ok(&combined);
    let alone = run_in(&dir, "b2_adam_alone.mll", B2_TRAIN_B_ADAM, &[], &[]);
    assert_ok(&alone);
    assert!(
        combined
            .1
            .contains("v = axpy(v, pa, 2): [2.5 5.0; 7.5 10.0]"),
        "{}",
        dump(&combined)
    );
    assert_eq!(
        count_prefix(&combined.1, "param "),
        1,
        "{}",
        dump(&combined)
    );
    let want = first_line(&alone.1, "param pb: ")
        .unwrap_or_else(|| panic!("thiếu dòng param pb:\n{}", dump(&alone)));
    let got = first_line(&combined.1, "param pb: ")
        .unwrap_or_else(|| panic!("thiếu dòng param pb:\n{}", dump(&combined)));
    assert_eq!(got, want, "{}", dump(&combined));
}

// `optimizer:` và `epochs:` thuộc khối chứa chúng.

const B3_OPT_NO_BACKWARD: &str = r#"train A on D {
    can_fail: true
    epochs: 2
    optimizer: AdamW { lr: 0.1 }
    pa: f32[2, 2]
    la = sum(pa)
}
train B on D {
    can_fail: true
    pb: f32[2, 2]
    lb = sum(pb)
    backward(lb)
}
"#;

const B3_EPOCHS_NO_OPT: &str = r#"train A on D {
    can_fail: true
    epochs: 3
    pa: f32[2, 2]
    la = sum(pa)
}
train B on D {
    can_fail: true
    optimizer: AdamW { lr: 0.1 }
    pb: f32[2, 2]
    lb = sum(pb)
    backward(lb)
}
"#;

/// Từ chối: optimizer trong khối A không có backward của chính khối A, dù khối B có backward.
#[test]
fn b3_optimizer_in_block_without_backward_refused() {
    let dir = CaseDir::new("b3_opt");
    let out = run_in(&dir, "b3_opt.mll", B3_OPT_NO_BACKWARD, &[], &[]);
    assert_refused(&out, &["`optimizer:` needs `backward(loss)`"]);
}

/// Từ chối: epochs 3 trong khối A không có optimizer của chính khối A, dù khối B có optimizer.
#[test]
fn b3_epochs_in_block_without_optimizer_refused() {
    let dir = CaseDir::new("b3_epochs");
    let out = run_in(&dir, "b3_epochs.mll", B3_EPOCHS_NO_OPT, &[], &[]);
    assert_refused(&out, &["`epochs: 3` needs `optimizer:`"]);
}

// Checkpoint không danh sách tên chỉ gồm tensor của khối chứa lệnh.

const B4_SAVE: &str = r#"train T on D {
    can_fail: true
    a: f32[2, 2]
    w = a @ a
    save_checkpoint("s.ckpt")
}
infer M {
    can_fail: true
    d: f32[2, 2]
    z = d @ d
}
"#;

const B4_LOAD: &str = r#"train T on D {
    can_fail: true
    a: f32[2, 2]
    b: f32[2, 2]
    load_checkpoint("c.ckpt")
    y = a @ b
}
infer M {
    can_fail: true
    d: f32[2, 2]
    z = d @ d
}
"#;

const B4_OPT_SAVE: &str = r#"train A on D {
    can_fail: true
    q: f32[2, 2]
    w = q @ q
    y = w + q
    save_checkpoint("s.ckpt")
}
train B on D {
    can_fail: true
    epochs: 3
    optimizer: AdamW { lr: 0.1 }
    x2: f32[1, 2]
    w: f32[2, 1] = ones()
    y = x2 @ w
    loss = sum(y)
    backward(loss)
}
"#;

const B4_SAVE_EMPTY: &str = r#"train T on D {
    can_fail: true
    save_checkpoint("s.ckpt")
}
infer M {
    can_fail: true
    d: f32[2, 2]
    z = d @ d
}
"#;

/// save_checkpoint không danh sách trong khối train T chỉ ghi a và w của T, không ghi d của khối infer.
#[test]
fn b4_save_without_list_writes_only_own_block_names() {
    let dir = CaseDir::new("b4_save");
    let out = run_in(&dir, "b4_save.mll", B4_SAVE, &[], &[]);
    assert_ok(&out);
    let tensors = read_checkpoint(&dir.path("s.ckpt")).expect("đọc s.ckpt");
    let mut names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    names.sort();
    assert_eq!(names, vec!["a", "w"], "{}", dump(&out));
}

/// load_checkpoint không danh sách trong khối T chỉ nạp a và b, khối infer M vẫn dùng d 1..4 nên z đúng.
#[test]
fn b4_load_without_list_fills_only_own_block() {
    let dir = CaseDir::new("b4_load");
    write_ckpt(
        &dir,
        "c.ckpt",
        &[
            f32_tensor("a", &[2, 2], &[2.0, 0.0, 0.0, 2.0]),
            f32_tensor("b", &[2, 2], &[1.0, 2.0, 3.0, 4.0]),
        ],
    );
    let out = run_in(&dir, "b4_load.mll", B4_LOAD, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("y = a @ b: [2.0 4.0; 6.0 8.0]"),
        "{}",
        dump(&out)
    );
    assert!(
        out.1.contains("z = d @ d: [7.0 10.0; 15.0 22.0]"),
        "{}",
        dump(&out)
    );
}

/// Tensor d có trong file không được nạp vào khối infer M, nên z vẫn là [7 10; 15 22].
#[test]
fn b4_extra_tensor_in_file_not_loaded_into_other_block() {
    let dir = CaseDir::new("b4_extra");
    write_ckpt(
        &dir,
        "c.ckpt",
        &[
            f32_tensor("a", &[2, 2], &[2.0, 0.0, 0.0, 2.0]),
            f32_tensor("b", &[2, 2], &[1.0, 2.0, 3.0, 4.0]),
            f32_tensor("d", &[2, 2], &[9.0, 9.0, 9.0, 9.0]),
        ],
    );
    let out = run_in(&dir, "b4_extra.mll", B4_LOAD, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("z = d @ d: [7.0 10.0; 15.0 22.0]"),
        "{}",
        dump(&out)
    );
}

/// File chỉ có a thì thiếu b của khối T, phải báo D-0406 và nêu b, mã thoát 1.
#[test]
fn b4_missing_tensor_in_file_refused_d0406() {
    let dir = CaseDir::new("b4_missing");
    write_ckpt(
        &dir,
        "c.ckpt",
        &[f32_tensor("a", &[2, 2], &[2.0, 0.0, 0.0, 2.0])],
    );
    let out = run_in(&dir, "b4_missing.mll", B4_LOAD, &[], &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.2.contains("D-0406"), "{}", dump(&out));
    assert!(out.2.contains("tensor: b"), "{}", dump(&out));
}

/// Checkpoint của khối A có optimizer ở khối B chỉ có q, w, y của A, và w là [2, 2] chứ không phải [2, 1] của B.
#[test]
fn b4_optimizer_block_save_names_and_w_shape() {
    let dir = CaseDir::new("b4_opt");
    let out = run_in(&dir, "b4_opt.mll", B4_OPT_SAVE, &[], &[]);
    assert_ok(&out);
    let tensors = read_checkpoint(&dir.path("s.ckpt")).expect("đọc s.ckpt");
    let mut names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    names.sort();
    assert_eq!(names, vec!["q", "w", "y"], "{}", dump(&out));
    let w = tensors
        .iter()
        .find(|t| t.name == "w")
        .expect("s.ckpt phải có tensor w");
    assert_eq!(w.shape, vec![2, 2], "{}", dump(&out));
}

/// Từ chối: save_checkpoint trong khối không có tensor nào, phải nêu save_checkpoint và its own block, không tạo file.
#[test]
fn b4_save_in_block_without_tensors_refused_and_no_file() {
    let dir = CaseDir::new("b4_empty");
    let out = run_in(&dir, "b4_empty.mll", B4_SAVE_EMPTY, &[], &[]);
    assert_refused(&out, &["save_checkpoint", "its own block"]);
    assert!(!dir.path("s.ckpt").exists(), "{}", dump(&out));
}

// Dataset không điền tensor của khối khác.

const B5_PROG: &str = r#"dataset C {
    source: "d.tok"
    format: "tok"
    input: i64[seq <= 16]
    target: i64[seq <= 16]
}
train T on C {
    can_fail: true
    target: i64[1, 4]
    w: f32[8, 2]
    y = embedding(target, w)
}
infer M {
    can_fail: true
    input: i64[1, 4]
    wte: f32[8, 2]
    e = embedding(input, wte)
}
"#;

/// Từ chối: dataset có tensor input, khối T không khai báo input nên không được nhận, phải từ chối.
#[test]
fn b5_dataset_tensor_not_declared_by_block_refused() {
    let dir = CaseDir::new("b5_dataset");
    write_tok(&dir, "d.tok", &[0, 1, 2, 3, 4]);
    let out = run_in(&dir, "b5.mll", B5_PROG, &[], &[]);
    assert_refused(&out, &["has no declared tensor `input`"]);
}

// Dataset nhiều batch của khối khác không làm optimizer chạy thêm bước.

const B6_PROG: &str = r#"dataset C {
    source: "TOKFILE"
    format: "tok"
    input: i64[seq <= 16]
    target: i64[seq <= 16]
}
train A on C {
    can_fail: true
    input: i64[1, 4]
    target: i64[1, 4]
    w: f32[8, 2]
    y = embedding(input, w)
}
train B on D {
    can_fail: true
    optimizer: AdamW { lr: 0.1 }
    pb: f32[2, 2]
    lb = sum(pb)
    backward(lb)
}
"#;

/// Từ chối: khối A có hai batch mà không có optimizer của chính nó, dù khối B có optimizer.
#[test]
fn b6_two_batches_without_own_optimizer_refused() {
    let dir = CaseDir::new("b6_two");
    write_tok(&dir, "d9.tok", &[0, 1, 2, 3, 4, 5, 6, 7, 0]);
    let src = B6_PROG.replace("TOKFILE", "d9.tok");
    let out = run_in(&dir, "b6_two.mll", &src, &[], &[]);
    assert_refused(&out, &["more than one batch needs `optimizer:`"]);
}

/// Đối chứng: khối A một batch không thêm bước cho khối B, nên đúng một dòng step và param pb là [0.9 1.9; 2.9 3.9].
#[test]
fn b6_one_batch_gives_block_b_one_step() {
    let dir = CaseDir::new("b6_one");
    write_tok(&dir, "d.tok", &[0, 1, 2, 3, 4]);
    let src = B6_PROG.replace("TOKFILE", "d.tok");
    let out = run_in(&dir, "b6_one.mll", &src, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("param pb: [0.9 1.9; 2.9 3.9]"),
        "{}",
        dump(&out)
    );
    assert_eq!(count_prefix(&out.1, "step "), 1, "{}", dump(&out));
}

// Câu lỗi literal nêu đúng phép; MLL_KERNEL_PATH không phải UTF-8.

/// Mỗi câu lỗi literal nêu đúng phép; trừ hai ca scale, stderr không nhắc scale/axpy.
#[test]
fn c1_literal_errors_name_their_operation() {
    let cases: [(&str, &str, bool); 10] = [
        (
            "y = masked_fill(a, m, -9007199254740993)",
            "masked_fill value integer literal -9007199254740993 exceeds 2^53",
            false,
        ),
        (
            "y = masked_fill(a, m, 9007199254740993)",
            "masked_fill value integer literal 9007199254740993 exceeds 2^53",
            false,
        ),
        (
            "y = masked_fill(a, m, true)",
            "masked_fill value must be a float, negated float, or integer literal",
            false,
        ),
        (
            "y = dense_attention(a, a, a, 9007199254740993, false)",
            "dense_attention scale integer literal 9007199254740993 exceeds 2^53",
            false,
        ),
        (
            "n = sample(a, 9007199254740993, 1, 7)",
            "sample temperature integer literal 9007199254740993 exceeds 2^53",
            false,
        ),
        (
            "y = rmsnorm(a, w, 9007199254740993)",
            "norm eps integer literal 9007199254740993 exceeds 2^53",
            false,
        ),
        (
            "y = rmsnorm(a, w, true)",
            "norm eps must be a float, negated float, or integer literal",
            false,
        ),
        (
            "y = layernorm(a, w, w, -9007199254740993)",
            "norm eps integer literal -9007199254740993 exceeds 2^53",
            false,
        ),
        (
            "y = scale(a, -9007199254740993)",
            "scale/axpy alpha integer literal -9007199254740993 exceeds 2^53",
            true,
        ),
        (
            "y = scale(a, true)",
            "scale/axpy alpha must be a float, negated float, or integer literal",
            true,
        ),
    ];
    for (i, &(stmt, cue, is_scale)) in cases.iter().enumerate() {
        let dir = CaseDir::new(&format!("c1_{i}"));
        let src = train_prog(&["a: f32[2, 2]", "w: f32[1, 2]", "m: bool[2, 2]", stmt]);
        let out = run_in(&dir, "c1.mll", &src, &[], &[]);
        assert_refused(&out, &[cue]);
        if !is_scale {
            assert!(!out.2.contains("scale/axpy"), "{}", dump(&out));
        }
    }
}

/// paged_attention với scale 9007199254740993 nêu đúng phép và số, lấy từ ATTN_CL16 đã bỏ load_checkpoint.
#[test]
fn c1_paged_attention_scale_literal_names_operation() {
    let dir = CaseDir::new("c1_paged");
    let src = ATTN_CL16
        .replace("    load_checkpoint(\"cl16.bin\", cl)\n", "")
        .replace("0.01", "9007199254740993");
    assert!(
        !src.contains("load_checkpoint"),
        "bỏ load_checkpoint không thành công:\n{src}"
    );
    let out = run_in(&dir, "c1_paged.mll", &src, &[], &[]);
    assert_refused(
        &out,
        &["paged_attention scale integer literal 9007199254740993 exceeds 2^53"],
    );
}

/// MLL_KERNEL_PATH không phải UTF-8 bị từ chối với D-0404 nêu biến môi trường, stdout rỗng.
#[test]
fn c2_kernel_path_not_utf8_refused_d0404() {
    let dir = CaseDir::new("c2_kernel_path");
    let program = dir.path("c2.mll");
    let src = train_prog(&["a: f32[2, 2]", "y = a + a"]);
    std::fs::write(&program, &src).expect("ghi chương trình");
    let child = Command::new(env!("CARGO_BIN_EXE_mll"))
        .current_dir(&dir.0)
        .arg("run")
        .arg(&program)
        .env("MLL_KERNEL_PATH", OsString::from_vec(vec![0xff]))
        .output()
        .expect("chạy binary mll");
    let out: Outcome = (
        child.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&child.stdout).into_owned(),
        String::from_utf8_lossy(&child.stderr).into_owned(),
    );
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.1.is_empty(), "{}", dump(&out));
    assert!(out.2.contains("D-0404"), "{}", dump(&out));
    assert!(out.2.contains("MLL_KERNEL_PATH"), "{}", dump(&out));
}

// load_checkpoint sau save_checkpoint cùng file trong chương trình.

const B7_CHAIN: &str = r#"train T on D {
    can_fail: true
    a: f32[2, 2]
    w = scale(a, 5.0)
    save_checkpoint("m.ckpt", w)
}
infer M {
    can_fail: true
    w: f32[2, 2]
    load_checkpoint("m.ckpt", w)
    z = copy(w)
}
"#;

const B7_CHAIN_DOT_SAVE: &str = r#"train T on D {
    can_fail: true
    a: f32[2, 2]
    w = scale(a, 5.0)
    save_checkpoint("./m.ckpt", w)
}
infer M {
    can_fail: true
    w: f32[2, 2]
    load_checkpoint("m.ckpt", w)
    z = copy(w)
}
"#;

const B7_INFER_FIRST: &str = r#"infer M {
    can_fail: true
    w: f32[2, 2]
    load_checkpoint("m.ckpt", w)
    z = copy(w)
}
train T on D {
    can_fail: true
    a: f32[2, 2]
    w = scale(a, 5.0)
    save_checkpoint("m.ckpt", w)
}
"#;

const B7_SAVE_OTHER: &str = r#"train T on D {
    can_fail: true
    a: f32[2, 2]
    w = scale(a, 5.0)
    save_checkpoint("n.ckpt", w)
}
infer M {
    can_fail: true
    w: f32[2, 2]
    load_checkpoint("m.ckpt", w)
    z = copy(w)
}
"#;

/// Giá trị f32 của tensor `name` trong checkpoint `path`, theo thứ tự lưu.
fn b7_ckpt_f32(path: &std::path::Path, name: &str) -> Vec<f32> {
    let tensors = read_checkpoint(path).expect("đọc checkpoint");
    let t = tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("checkpoint phải có tensor {name}"));
    assert!(matches!(t.dtype, DType::F32), "tensor {name} phải là f32");
    t.data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
}

/// Ghi sẵn m.ckpt trong thư mục ca với w = 1 2 3 4, shape [2, 2].
fn b7_seed_m_ckpt(dir: &CaseDir) {
    write_ckpt(
        dir,
        "m.ckpt",
        &[f32_tensor("w", &[2, 2], &[1.0, 2.0, 3.0, 4.0])],
    );
}

/// Từ chối với hai cụm nêu `load_checkpoint` và khối đã lưu file đó.
fn assert_b7_refused(out: &Outcome) {
    assert_refused(out, &["`load_checkpoint`", "saved by an earlier block"]);
}

/// Lưu m.ckpt ở khối trước rồi nạp m.ckpt ở khối sau bị từ chối, cả khi file chưa có lẫn khi file đã có sẵn; file có sẵn không bị ghi.
#[test]
fn b7_load_after_save_of_same_file_refused() {
    let fresh = CaseDir::new("b7_fresh");
    let out = run_in(&fresh, "b7_chain.mll", B7_CHAIN, &[], &[]);
    assert_b7_refused(&out);
    assert!(!fresh.path("m.ckpt").exists(), "{}", dump(&out));

    let seeded = CaseDir::new("b7_seeded");
    b7_seed_m_ckpt(&seeded);
    let out = run_in(&seeded, "b7_chain.mll", B7_CHAIN, &[], &[]);
    assert_b7_refused(&out);
    assert_eq!(
        b7_ckpt_f32(&seeded.path("m.ckpt"), "w"),
        vec![1.0f32, 2.0, 3.0, 4.0],
        "{}",
        dump(&out)
    );
}

/// "./m.ckpt" và "m.ckpt" là cùng một file, nên lưu rồi nạp vẫn bị từ chối và file có sẵn không bị ghi.
#[test]
fn b7_same_file_written_differently_refused() {
    let dir = CaseDir::new("b7_dot");
    b7_seed_m_ckpt(&dir);
    let out = run_in(&dir, "b7_dot.mll", B7_CHAIN_DOT_SAVE, &[], &[]);
    assert_b7_refused(&out);
    assert_eq!(
        b7_ckpt_f32(&dir.path("m.ckpt"), "w"),
        vec![1.0f32, 2.0, 3.0, 4.0],
        "{}",
        dump(&out)
    );
}

/// Nạp trước khi lưu, hoặc lưu sang n.ckpt khác file, đều chạy được; infer đọc m.ckpt cũ là 1 2 3 4, khối train ghi w = 5 10 15 20.
#[test]
fn b7_load_before_save_and_other_file_run() {
    let before = CaseDir::new("b7_before");
    b7_seed_m_ckpt(&before);
    let out = run_in(&before, "b7_infer_first.mll", B7_INFER_FIRST, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("z = copy(w): [1.0 2.0; 3.0 4.0]"),
        "{}",
        dump(&out)
    );
    assert_eq!(
        b7_ckpt_f32(&before.path("m.ckpt"), "w"),
        vec![5.0f32, 10.0, 15.0, 20.0],
        "{}",
        dump(&out)
    );

    let other = CaseDir::new("b7_other");
    b7_seed_m_ckpt(&other);
    let out = run_in(&other, "b7_save_other.mll", B7_SAVE_OTHER, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("z = copy(w): [1.0 2.0; 3.0 4.0]"),
        "{}",
        dump(&out)
    );
    assert_eq!(
        b7_ckpt_f32(&other.path("n.ckpt"), "w"),
        vec![5.0f32, 10.0, 15.0, 20.0],
        "{}",
        dump(&out)
    );
}

// Khối có optimizer và khối nhận nhiều batch tách bạch: optimizer của khối A không thay cho batch của khối B.

const B6_OPT_PROG: &str = r#"dataset C {
    source: "TOKFILE"
    format: "tok"
    input: i64[seq <= 16]
    target: i64[seq <= 16]
}
train A on C {
    can_fail: true
    optimizer: AdamW { lr: 0.1 }
    pa: f32[2, 2]
    la = sum(pa)
    backward(la)
}
train B on C {
    can_fail: true
    input: i64[1, 4]
    target: i64[1, 4]
    w: f32[8, 2]
    y = embedding(input, w)
}
"#;

/// Khối B nhận hai batch từ dataset C mà không có optimizer của chính nó, dù khối A có optimizer, phải từ chối. Đối chứng một batch: pa là [0.9 1.9; 2.9 3.9] và đúng một dòng step.
#[test]
fn b6_optimizer_block_must_declare_the_batched_data() {
    let two = CaseDir::new("b6_opt_two");
    write_tok(&two, "d9.tok", &[0, 1, 2, 3, 4, 5, 6, 7, 0]);
    let src = B6_OPT_PROG.replace("TOKFILE", "d9.tok");
    let out = run_in(&two, "b6_opt_two.mll", &src, &[], &[]);
    assert_refused(&out, &["more than one batch needs `optimizer:`"]);

    let one = CaseDir::new("b6_opt_one");
    write_tok(&one, "d.tok", &[0, 1, 2, 3, 4]);
    let src = B6_OPT_PROG.replace("TOKFILE", "d.tok");
    let out = run_in(&one, "b6_opt_one.mll", &src, &[], &[]);
    assert_ok(&out);
    assert!(
        out.1.contains("param pa: [0.9 1.9; 2.9 3.9]"),
        "{}",
        dump(&out)
    );
    assert_eq!(count_prefix(&out.1, "step "), 1, "{}", dump(&out));
}

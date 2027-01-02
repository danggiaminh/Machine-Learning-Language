//! Kiểm thử vòng decode của `mll run`.
//!
//! Chạy binary thật qua `CARGO_BIN_EXE_mll`. Mỗi ca có thư mục
//! tạm riêng, xóa khi kết thúc. Không dung sai: token là số nguyên so đúng từng chữ;
//! trọng số là 0, 1 hoặc số dyadic nhỏ nên tích ma trận đúng tuyệt đối.
//!
//! Kỳ vọng tính tay:
//! - Greedy: wte là ma trận đơn vị 8×8, w_out là hoán vị vòng t -> (t+1) mod 8. Logits
//!   của token t là one-hot tại t+1, argmax duy nhất. Prompt [0, 2], 4 bước: [3 4 5 6];
//!   8 bước: [3 4 5 6 7 0 1 2]. Prompt [0, 1], 4 bước: [2 3 4 5].
//! - Luật seed: wte mọi hàng [1, 0] (D = 2), hàng 0 của w_out là L, hàng 1 bằng 0, nên
//!   logits = L ở mọi bước. L không phẳng và argmax của L là 6 (L[6] = 0.875 lớn nhất).
//!   N bước sample bằng N hàng của sample trên [N, 8] cùng hàng L, cùng seed 42: so hai
//!   dãy với nhau, không đặt số kỳ vọng cho sample.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, read_checkpoint, write_checkpoint};
use mll_core::data::write_tok;
use mll_core::dtype::DType;

/// (mã thoát, stdout, stderr).
type Outcome = (i32, String, String);

/// Logits hằng của mô hình lược: không phẳng, argmax duy nhất ở chỉ số 6.
const L: [f32; 8] = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0];

/// Thân greedy: argmax của logits rồi append.
const GREEDY_STEP: &str = "            x = embedding(s.last, wte)\n            logits = x @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n";

/// Thư mục tạm riêng của một ca. Rơi khỏi phạm vi là xóa, nên không rò file.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let base = std::env::temp_dir();
        let dir = base.join(format!("mll_cli_decode_{pid}_{tag}_{n}"));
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

/// Chạy `mll run [flags] <program>` với cwd `cwd`; `program` là đường dẫn tuyệt đối.
fn run_mll(cwd: &Path, program: &Path, flags: &[&str], env: &[(&str, &str)]) -> Outcome {
    let mut command = Command::new(env!("CARGO_BIN_EXE_mll"));
    command.current_dir(cwd);
    command.arg("run").args(flags).arg(program);
    for (key, value) in env {
        command.env(key, value);
    }
    let out = command.output().expect("chạy binary mll");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Ghi `source` thành `name` trong thư mục ca rồi chạy, cwd là thư mục ca.
fn run_in(
    dir: &CaseDir,
    name: &str,
    source: &str,
    flags: &[&str],
    env: &[(&str, &str)],
) -> Outcome {
    let program = dir.path(name);
    std::fs::write(&program, source).expect("ghi chương trình");
    run_mll(&dir.0, &program, flags, env)
}

/// Cờ `--input <cổng>=<đường dẫn>`.
fn input_flag(port: &str, file: &Path) -> String {
    format!("{port}={}", file.display())
}

/// Ghi `prompt` vào `prompt.tok` của ca và trả về đường dẫn của tệp.
fn write_prompt(dir: &CaseDir, prompt: &[i64]) -> PathBuf {
    let tok = dir.path("prompt.tok");
    write_tok(&tok, prompt).expect("ghi prompt");
    tok
}

/// Ghi `prompt` vào `prompt.tok` của ca rồi chạy `name` với `--input prompt=<file>`.
fn run_decode(
    dir: &CaseDir,
    name: &str,
    source: &str,
    prompt: &[i64],
    env: &[(&str, &str)],
) -> Outcome {
    let tok = write_prompt(dir, prompt);
    let input = input_flag("prompt", &tok);
    run_in(dir, name, source, &["--input", input.as_str()], env)
}

/// Tensor f32 của checkpoint với shape và giá trị little-endian.
fn f32_tensor(name: &str, shape: &[i64], vals: &[f32]) -> CheckpointTensor {
    CheckpointTensor {
        name: name.to_string(),
        dtype: DType::F32,
        shape: shape.to_vec(),
        data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// Ghi checkpoint `name` trong thư mục ca.
fn write_ckpt(dir: &CaseDir, name: &str, tensors: &[CheckpointTensor]) {
    write_checkpoint(&dir.path(name), tensors).expect("ghi checkpoint");
}

/// wte là ma trận đơn vị 8×8 và w_out là hoán vị vòng t -> (t+1) mod 8 (D = 8).
fn chain_weights() -> Vec<CheckpointTensor> {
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

/// wte mọi hàng [1, 0] (D = 2), hàng 0 của w_out là L, hàng 1 bằng 0: logits = L mọi bước.
fn const_weights() -> Vec<CheckpointTensor> {
    let wte: Vec<f32> = (0..8).flat_map(|_| [1.0, 0.0]).collect();
    let w_out: Vec<f32> = L.iter().copied().chain([0.0; 8]).collect();
    vec![
        f32_tensor("wte", &[8, 2], &wte),
        f32_tensor("w_out", &[2, 8], &w_out),
    ]
}

/// `rows` hàng giống hệt L, tên `name`, shape [rows, 8].
fn rows_weights(name: &str, rows: usize) -> Vec<CheckpointTensor> {
    let vals: Vec<f32> = (0..rows).flat_map(|_| L).collect();
    vec![f32_tensor(name, &[rows as i64, 8], &vals)]
}

/// Chương trình decode trên `ckpt` (wte f32[8, d], w_out f32[d, 8]): `body` là các câu
/// trong `repeat`, thụt lề 12 cột, mỗi câu một dòng; `cap` là cận sức chứa của tokens.
fn decode_src(ckpt: &str, d: u32, repeat: u32, cap: u32, body: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= {cap}]\n    wte: f32[8, {d}]\n    w_out: f32[{d}, 8]\n    load_checkpoint(\"{ckpt}\", wte, w_out)\n    sequence s from prompt {{\n        repeat {repeat} times {{\n{body}        }}\n    }}\n}}\n"
    )
}

/// Thân sample với nhiệt độ `temp` (nguyên văn), top_k `k`, seed 42.
fn sample_step(temp: &str, k: u32) -> String {
    format!(
        "            x = embedding(s.last, wte)\n            logits = x @ w_out\n            next = sample(logits, {temp}, {k}, 42)\n            tokens.append(keep next)\n"
    )
}

/// Thân greedy kèm `stop when next == eos` đứng sau append.
fn stop_step(eos: u32) -> String {
    format!("{GREEDY_STEP}            stop when next == {eos}\n")
}

/// Chương trình không sequence: `next = <call>` trên `lg` f32[rows, 8] nạp từ rows.ckpt.
fn top_src(rows: u32, call: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n    lg: f32[{rows}, 8]\n    load_checkpoint(\"rows.ckpt\", lg)\n    next = {call}\n}}\n"
    )
}

/// Chương trình có sequence và `next = sample(lg, 1, 0, 42)` rồi append: rows là số
/// hàng của `lg` (rows.ckpt). Hai hàng cho `next` hai phần tử, đó là U-0203.
fn two_row_src(rows: u32) -> String {
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    lg: f32[{rows}, 8]\n    load_checkpoint(\"rows.ckpt\", lg)\n    sequence s from prompt {{\n        repeat 2 times {{\n            next = sample(lg, 1, 0, 42)\n            tokens.append(keep next)\n        }}\n    }}\n}}\n"
    )
}

/// Chương trình có sequence, nạp `mix.ckpt` (wte, w_out, lg); `top` là câu đặt ở đỉnh
/// khối trước sequence (rỗng nếu không có), `body` là các câu trong `repeat` 4 lần,
/// `after` là câu đặt sau sequence.
fn top_sample_src(top: &str, body: &str, after: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, 8]\n    w_out: f32[8, 8]\n    lg: f32[1, 8]\n    load_checkpoint(\"mix.ckpt\", wte, w_out, lg)\n{top}    sequence s from prompt {{\n        repeat 4 times {{\n{body}        }}\n    }}\n{after}}}\n"
    )
}

/// Ghi `mix.ckpt` (trọng số chuỗi vòng và `lg` một hàng L) và `rows.ckpt` (cùng `lg`).
fn write_mix(dir: &CaseDir) {
    let mut mix = chain_weights();
    mix.extend(rows_weights("lg", 1));
    write_ckpt(dir, "mix.ckpt", &mix);
    write_ckpt(dir, "rows.ckpt", &rows_weights("lg", 1));
}

/// Giá trị của `sample(lg, temp, k, seed)` trong chương trình không có sequence.
fn plain_sample(dir: &CaseDir, temp: &str, k: u32, seed: u64) -> Vec<i64> {
    let call = format!("sample(lg, {temp}, {k}, {seed})");
    let (code, stdout, stderr) = run_in(dir, "plain.mll", &top_src(1, &call), &[], &[]);
    assert_eq!(code, 0, "{call}: stdout={stdout:?} stderr={stderr:?}");
    snapshot_ints(&stdout, "next = sample(")
}

/// Các số nguyên trong một chuỗi; dấu '-' đứng ngay trước số được giữ lại.
fn ints_in(text: &str) -> Vec<i64> {
    text.split(|c: char| !(c.is_ascii_digit() || c == '-'))
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<i64>().expect("số nguyên"))
        .collect()
}

/// Số trong `[...]` của dòng đầu tiên bắt đầu bằng `prefix`, ví dụ "tokens: [".
fn bracket_ints(stdout: &str, prefix: &str) -> Vec<i64> {
    let line = stdout
        .lines()
        .find(|line| line.starts_with(prefix))
        .unwrap_or_else(|| panic!("thiếu dòng {prefix:?}: {stdout:?}"));
    let inner = line[prefix.len()..].split(']').next().unwrap_or("");
    ints_in(inner)
}

/// Số trong phần giá trị (sau ": " đầu tiên) của dòng snapshot cuối cùng bắt đầu bằng
/// `head`, ví dụ "next = argmax(logits)".
fn snapshot_ints(stdout: &str, head: &str) -> Vec<i64> {
    let line = stdout
        .lines()
        .rev()
        .find(|line| line.starts_with(head))
        .unwrap_or_else(|| panic!("thiếu dòng snapshot {head:?}: {stdout:?}"));
    let (_, value) = line.split_once(": ").expect("dòng snapshot có ': '");
    ints_in(value)
}

/// Greedy `steps` bước trên `chain.ckpt` với prompt `prompt`; trả về dãy token, và
/// phải chạy được.
fn chain_decode(dir: &CaseDir, prompt: &[i64], steps: u32) -> Vec<i64> {
    write_ckpt(dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, steps, 64, GREEDY_STEP);
    let (code, stdout, stderr) = run_decode(dir, "chain.mll", &src, prompt, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    bracket_ints(&stdout, "tokens: [")
}

// ---------------------------------------------------------------------------
// Greedy: chuỗi cố định; token cuối của prompt quyết định, token đầu thì không.
// ---------------------------------------------------------------------------

#[test]
fn greedy_chain_from_prompt_0_2_gives_3_4_5_6() {
    let dir = CaseDir::new("greedy_base");
    assert_eq!(chain_decode(&dir, &[0, 2], 4), vec![3, 4, 5, 6]);
}

#[test]
fn greedy_last_prompt_token_decides_the_output() {
    let dir = CaseDir::new("greedy_last");
    assert_eq!(chain_decode(&dir, &[0, 1], 4), vec![2, 3, 4, 5]);
    assert_eq!(chain_decode(&dir, &[0, 2], 4), vec![3, 4, 5, 6]);
}

#[test]
fn greedy_first_prompt_token_does_not_affect_output() {
    let dir = CaseDir::new("greedy_first");
    assert_eq!(chain_decode(&dir, &[5, 2], 4), vec![3, 4, 5, 6]);
    assert_eq!(chain_decode(&dir, &[7, 2], 4), vec![3, 4, 5, 6]);
}

#[test]
fn weights_unchanged_after_loop_one_and_eight_steps_agree() {
    let dir = CaseDir::new("greedy_weights");
    let one = chain_decode(&dir, &[0, 2], 1);
    let eight = chain_decode(&dir, &[0, 2], 8);
    assert_eq!(one, vec![3]);
    assert_eq!(eight, vec![3, 4, 5, 6, 7, 0, 1, 2]);
    assert_eq!(one[0], eight[0]);
}

// ---------------------------------------------------------------------------
// stop when: dừng sau khi eos đã append; không có eos thì đủ N bước.
// ---------------------------------------------------------------------------

#[test]
fn stop_when_eos_ends_the_loop_after_appending_eos() {
    let dir = CaseDir::new("stop_hit");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 8, 64, &stop_step(5));
    let (code, stdout, stderr) = run_decode(&dir, "stop.mll", &src, &[0, 2], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(bracket_ints(&stdout, "tokens: ["), vec![3, 4, 5]);
}

#[test]
fn stop_when_eos_absent_runs_all_steps() {
    let dir = CaseDir::new("stop_miss");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, &stop_step(0));
    let (code, stdout, stderr) = run_decode(&dir, "stop.mll", &src, &[0, 2], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(bracket_ints(&stdout, "tokens: ["), vec![3, 4, 5, 6]);
}

// ---------------------------------------------------------------------------
// Luật seed và top_k = 1: logits hằng, N bước sample bằng N hàng của sample [N, 8].
// ---------------------------------------------------------------------------

#[test]
fn sample_decode_steps_equal_rows_of_one_batched_sample_in_both_lanes() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("seed_{lane}"));
        write_ckpt(&dir, "const.ckpt", &const_weights());
        write_ckpt(&dir, "rows.ckpt", &rows_weights("lg", 8));
        let env = [("MLL_KERNEL_PATH", lane)];
        let src = decode_src("const.ckpt", 2, 8, 64, &sample_step("1", 0));
        let (code, stdout, stderr) = run_decode(&dir, "d.mll", &src, &[0], &env);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        let steps = bracket_ints(&stdout, "tokens: [");
        assert!(steps.iter().any(|t| *t != steps[0]), "{lane}: {steps:?}");
        let batch = top_src(8, "sample(lg, 1, 0, 42)");
        let (code, stdout, stderr) = run_in(&dir, "b.mll", &batch, &[], &env);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        let rows = snapshot_ints(&stdout, "next = sample(lg, 1, 0, 42)");
        assert_eq!(steps.len(), 8, "{lane}: {stdout:?}");
        assert_eq!(steps, rows, "{lane}");
    }
}

/// Đích khai `i64[]`, `i64[1]`, `i64[1, 1]` trong thân nhận `sample` với mọi
/// `top_k`; dãy token bằng dãy của đích không khai kiểu.
#[test]
fn sample_into_declared_one_element_dest_equals_undeclared_dest_for_every_top_k() {
    for lane in ["ref", "fast"] {
        let env = [("MLL_KERNEL_PATH", lane)];
        for k in [0, 1, 3] {
            let dir = CaseDir::new("declared_dest");
            write_ckpt(&dir, "const.ckpt", &const_weights());
            let tokens = |field: &str| {
                let body = format!("{field}{}", sample_step("1.0", k));
                let src = decode_src("const.ckpt", 2, 8, 64, &body);
                let (code, stdout, stderr) = run_decode(&dir, "d.mll", &src, &[0], &env);
                assert_eq!(code, 0, "{lane} k={k} {field:?}: {stdout:?} {stderr:?}");
                bracket_ints(&stdout, "tokens: [")
            };
            let want = tokens("");
            assert_eq!(want.len(), 8, "{lane} k={k}: {want:?}");
            for ty in ["i64[]", "i64[1]", "i64[1, 1]"] {
                let got = tokens(&format!("            next: {ty}\n"));
                assert_eq!(got, want, "{lane} k={k} {ty}");
            }
        }
    }
}

/// Đích khai kiểu với `top_k` khác 1 mang cùng giá trị với đích không khai kiểu,
/// và `embedding` đọc được nó; `i64[2]` là hai hàng logits.
#[test]
fn sample_with_top_k_three_into_declared_dest_feeds_embedding() {
    for (rows, ty) in [(1, "i64[]"), (1, "i64[1]"), (2, "i64[2]")] {
        let dir = CaseDir::new("declared_embed");
        write_ckpt(&dir, "rows.ckpt", &rows_weights("lg", rows));
        let src = format!(
            "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 8]\n    output tokens: i64[gen <= 4]\n    lg: f32[{rows}, 8]\n    one: f32[1, 8]\n    w: f32[8, 2]\n    load_checkpoint(\"rows.ckpt\", lg)\n    sequence s from prompt {{\n        repeat 1 times {{\n            t = sample(lg, 1.0, 3, 42)\n            y: {ty}\n            y = sample(lg, 1.0, 3, 42)\n            x = embedding(y, w)\n            next = argmax(one)\n            tokens.append(keep next)\n        }}\n    }}\n}}\n"
        );
        for lane in ["ref", "fast"] {
            let env = [("MLL_KERNEL_PATH", lane)];
            let (code, stdout, stderr) = run_in(&dir, "s.mll", &src, &[], &env);
            assert_eq!(code, 0, "{lane} {ty}: {stdout:?} {stderr:?}");
            let t = snapshot_ints(&stdout, "t = sample(");
            assert_eq!(t.len(), rows, "{lane} {ty}: {stdout:?}");
            assert_eq!(snapshot_ints(&stdout, "y = sample("), t, "{lane} {ty}");
            // `w` không nạp nên hàng i là [2i + 1, 2i + 2].
            let want: Vec<String> = t
                .iter()
                .map(|i| format!("{}.0 {}.0", 2 * i + 1, 2 * i + 2))
                .collect();
            let line = format!("x = embedding(y, w): [{}]", want.join("; "));
            assert!(stdout.contains(&line), "{lane} {ty}: {line:?} {stdout:?}");
        }
    }
}

#[test]
fn sample_top_k_one_inside_sequence_equals_greedy_chain() {
    let dir = CaseDir::new("topk1_seq");
    let greedy = chain_decode(&dir, &[0, 2], 4);
    assert_eq!(greedy, vec![3, 4, 5, 6]);
    let src = decode_src("chain.ckpt", 8, 4, 64, &sample_step("1", 1));
    let (code, stdout, stderr) = run_decode(&dir, "k1.mll", &src, &[0, 2], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(bracket_ints(&stdout, "tokens: ["), greedy);
    assert!(stdout.contains("sample(logits, 1, 1, 42)"), "{stdout:?}");
}

#[test]
fn sample_top_k_one_outside_sequence_equals_argmax() {
    let dir = CaseDir::new("topk1_top");
    write_ckpt(&dir, "rows.ckpt", &rows_weights("lg", 1));
    let sample = top_src(1, "sample(lg, 1, 1, 42)");
    let (code, stdout, stderr) = run_in(&dir, "s.mll", &sample, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("sample(lg, 1, 1, 42)"), "{stdout:?}");
    let sampled = snapshot_ints(&stdout, "next = sample(lg, 1, 1, 42)");
    let arg = top_src(1, "argmax(lg)");
    let (code, stdout, stderr) = run_in(&dir, "a.mll", &arg, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let argmax = snapshot_ints(&stdout, "next = argmax(lg)");
    assert_eq!(argmax, vec![6], "{stdout:?}");
    assert_eq!(sampled, argmax);
}

#[test]
fn sample_top_k_one_then_embedding_runs_in_both_lanes() {
    // lg f32[1,4] mẫu [1,2,3,4] -> argmax phẳng 3; w f32[4,2] mẫu
    // hàng 3 = [7,8]; đích sample top_k=1 là i64 `[1]` và làm idx 1-D
    // cho embedding phải chạy ở cả ref lẫn fast (C-1).
    let src = "infer T {\n    can_fail: true\n    lg: f32[1, 4]\n    w: f32[4, 2]\n    y = sample(lg, 1.0, 1, 42)\n    z = embedding(y, w)\n}\n";
    let mut stdout_ref = String::new();
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("k1_embed_{lane}"));
        let env = [("MLL_KERNEL_PATH", lane)];
        let (code, stdout, stderr) = run_in(&dir, "s.mll", src, &[], &env);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        assert!(!stderr.contains("N-0032"), "{lane}: {stderr:?}");
        assert!(
            stdout.contains("y = sample(lg, 1, 1, 42): [3]"),
            "{lane}: {stdout:?}"
        );
        assert!(
            stdout.contains("z = embedding(y, w): [7.0 8.0]"),
            "{lane}: {stdout:?}"
        );
        if lane == "ref" {
            stdout_ref = stdout;
        } else {
            assert_eq!(stdout, stdout_ref, "fast lane phải giống ref");
        }
    }
}

#[test]
fn sample_top_k_one_dest_checkpoint_is_one_element_vector() {
    // Đích sample top_k=1 trên logits `[1, C]` là i64 `[1]`
    // (`logits.shape[:-1]` như typeck), đích argmax là vô hướng: report in
    // `[3]` và `3`, checkpoint lưu shape [1] và [], cùng byte dữ liệu.
    let dir = CaseDir::new("k1_ckpt");
    let src = "train T on C {\n    can_fail: true\n    lg: f32[1, 4]\n    y = sample(lg, 1.0, 1, 42)\n    a = argmax(lg)\n    save_checkpoint(\"s.ckpt\", y, a)\n}\n";
    let (code, stdout, stderr) = run_in(&dir, "s.mll", src, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = sample(lg, 1, 1, 42): [3]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("a = argmax(lg): 3"), "{stdout:?}");
    assert!(
        stdout.contains("checkpoint saved (s.ckpt, 2 tensors)"),
        "{stdout:?}"
    );
    let tensors = read_checkpoint(&dir.path("s.ckpt")).expect("đọc s.ckpt");
    let y = tensors.iter().find(|t| t.name == "y").expect("tensor y");
    let a = tensors.iter().find(|t| t.name == "a").expect("tensor a");
    for (t, shape) in [(y, &[1_i64][..]), (a, &[][..])] {
        assert_eq!(t.dtype, DType::I64, "{}", t.name);
        assert_eq!(t.shape, shape, "{}", t.name);
        assert_eq!(t.data, 3_i64.to_le_bytes(), "{}", t.name);
    }
}

// ---------------------------------------------------------------------------
// Lỗi và đối chứng: mỗi lỗi có ca đúng đi cặp, chỉ khác đúng một chỗ.
// ---------------------------------------------------------------------------

#[test]
fn missing_input_flag_is_d0401_naming_port_and_flag() {
    let dir = CaseDir::new("no_input");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let (code, stdout, stderr) = run_in(&dir, "g.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(!stdout.contains("tokens:"), "{stdout:?}");
    assert!(stderr.contains("D-0401"), "{stderr:?}");
    assert!(stderr.contains("prompt"), "{stderr:?}");
    assert!(stderr.contains("--input"), "{stderr:?}");
    // Đối chứng: chương trình có sequence nhưng không đọc s.last chạy được, không cần --input.
    write_ckpt(&dir, "rows.ckpt", &rows_weights("lg", 1));
    let (code, stdout, stderr) = run_in(&dir, "t1.mll", &two_row_src(1), &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(bracket_ints(&stdout, "tokens: [").len(), 2);
}

#[test]
fn empty_prompt_is_d0401_and_one_token_prompt_runs() {
    let dir = CaseDir::new("empty_prompt");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let (code, stdout, stderr) = run_decode(&dir, "g.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(!stdout.contains("tokens:"), "{stdout:?}");
    assert!(stderr.contains("D-0401"), "{stderr:?}");
    // Đối chứng: prompt một token chạy được; 0 -> 1 -> 2 -> 3 -> 4.
    assert_eq!(chain_decode(&dir, &[0], 4), vec![1, 2, 3, 4]);
}

#[test]
fn prompt_longer_than_bound_is_d0401_not_truncated() {
    let dir = CaseDir::new("long_prompt");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let too_long = [0_i64; 513];
    let (code, stdout, stderr) = run_decode(&dir, "g.mll", &src, &too_long, &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(!stdout.contains("tokens:"), "{stdout:?}");
    assert!(stderr.contains("D-0401"), "{stderr:?}");
    // Đối chứng: đúng 512 token (bằng cận) chạy được; token cuối là 0.
    let at_bound = [0_i64; 512];
    let (code, stdout, stderr) = run_decode(&dir, "g.mll", &src, &at_bound, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(bracket_ints(&stdout, "tokens: ["), vec![1, 2, 3, 4]);
}

#[test]
fn corrupt_tok_file_is_d0405_and_valid_file_runs() {
    let dir = CaseDir::new("corrupt_tok");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let tok = dir.path("prompt.tok");
    std::fs::write(&tok, b"not a tok file: no magic header here").expect("ghi file hỏng");
    let input = input_flag("prompt", &tok);
    let flags = ["--input", input.as_str()];
    let (code, stdout, stderr) = run_in(&dir, "g.mll", &src, &flags, &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(!stdout.contains("tokens:"), "{stdout:?}");
    assert!(stderr.contains("D-0405"), "{stderr:?}");
    // Đối chứng: cùng chương trình, tệp đúng định dạng.
    assert_eq!(chain_decode(&dir, &[0, 2], 4), vec![3, 4, 5, 6]);
}

#[test]
fn missing_tok_file_is_d0405() {
    let dir = CaseDir::new("missing_tok");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let missing = dir.path("nope.tok");
    let input = input_flag("prompt", &missing);
    let flags = ["--input", input.as_str()];
    let (code, stdout, stderr) = run_in(&dir, "g.mll", &src, &flags, &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(!stdout.contains("tokens:"), "{stdout:?}");
    assert!(stderr.contains("D-0405"), "{stderr:?}");
}

#[test]
fn input_flag_without_equals_is_usage_error_exit_2() {
    let dir = CaseDir::new("usage_form");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let flags = ["--input", "prompt"];
    let (code, stdout, stderr) = run_in(&dir, "g.mll", &src, &flags, &[]);
    assert_eq!(code, 2, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    // Đối chứng: cùng chương trình với cờ đúng dạng.
    assert_eq!(chain_decode(&dir, &[0, 2], 4), vec![3, 4, 5, 6]);
}

#[test]
fn input_flag_unknown_port_is_usage_error_exit_2() {
    let dir = CaseDir::new("usage_port");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let tok = write_prompt(&dir, &[0, 2]);
    let wrong = input_flag("nope", &tok);
    let flags = ["--input", wrong.as_str()];
    let (code, stdout, stderr) = run_in(&dir, "g.mll", &src, &flags, &[]);
    assert_eq!(code, 2, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    // Đối chứng: đúng tên cổng.
    assert_eq!(chain_decode(&dir, &[0, 2], 4), vec![3, 4, 5, 6]);
}

#[test]
fn input_flag_repeated_port_is_usage_error_exit_2() {
    let dir = CaseDir::new("usage_dup");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let tok = write_prompt(&dir, &[0, 2]);
    let once = input_flag("prompt", &tok);
    let flags = ["--input", once.as_str(), "--input", once.as_str()];
    let (code, stdout, stderr) = run_in(&dir, "g.mll", &src, &flags, &[]);
    assert_eq!(code, 2, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    // Đối chứng: một lần truyền cổng.
    assert_eq!(chain_decode(&dir, &[0, 2], 4), vec![3, 4, 5, 6]);
}

#[test]
fn prompt_last_token_outside_vocab_is_d0401_from_embedding() {
    let dir = CaseDir::new("oov");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let (code, stdout, stderr) = run_decode(&dir, "g.mll", &src, &[0, 8], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(!stdout.contains("tokens:"), "{stdout:?}");
    assert!(stderr.contains("D-0401"), "{stderr:?}");
    // Đối chứng: token cuối 7 = V - 1 nằm trong miền: 7 -> 0 -> 1 -> 2 -> 3.
    assert_eq!(chain_decode(&dir, &[0, 7], 4), vec![0, 1, 2, 3]);
}

#[test]
fn sample_over_two_rows_into_append_is_u0203_and_one_row_runs() {
    let dir = CaseDir::new("two_rows");
    write_ckpt(&dir, "rows.ckpt", &rows_weights("lg", 2));
    let (code, stdout, stderr) = run_decode(&dir, "t.mll", &two_row_src(2), &[0], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    // Đối chứng: một hàng chạy được, mỗi bước một token.
    write_ckpt(&dir, "rows.ckpt", &rows_weights("lg", 1));
    let (code, stdout, stderr) = run_decode(&dir, "t1.mll", &two_row_src(1), &[0], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(bracket_ints(&stdout, "tokens: [").len(), 2);
}

#[test]
fn repeat_above_gen_capacity_is_u0304_and_fitting_repeat_runs() {
    let dir = CaseDir::new("capacity");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let over = decode_src("chain.ckpt", 8, 5, 4, GREEDY_STEP);
    let (code, stdout, stderr) = run_decode(&dir, "over.mll", &over, &[0, 2], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0304"), "{stderr:?}");
    // Đối chứng: repeat bằng cận gen chạy được.
    let fit = decode_src("chain.ckpt", 8, 4, 4, GREEDY_STEP);
    let (code, stdout, stderr) = run_decode(&dir, "fit.mll", &fit, &[0, 2], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(bracket_ints(&stdout, "tokens: ["), vec![3, 4, 5, 6]);
}

#[test]
fn backward_in_body_is_u0302_and_without_it_runs() {
    let dir = CaseDir::new("backward_body");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let body = "            x = embedding(s.last, wte)\n            logits = x @ w_out\n            l = sum(logits)\n            backward(l)\n            next = argmax(logits)\n            tokens.append(keep next)\n";
    let src = decode_src("chain.ckpt", 8, 4, 64, body);
    let (code, stdout, stderr) = run_decode(&dir, "bw.mll", &src, &[0, 2], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    // Đối chứng: bỏ hai câu backward thì chạy được.
    assert_eq!(chain_decode(&dir, &[0, 2], 4), vec![3, 4, 5, 6]);
}

/// `sample` trước `sequence` chạy đúng một lần với seed nguồn: cùng giá trị với chương
/// trình không có sequence, và vòng sinh token không đổi.
#[test]
fn sample_before_sequence_matches_the_program_without_sequence() {
    let dir = CaseDir::new("top_sample");
    write_mix(&dir);
    let mut seen = Vec::new();
    let cases = (1..=6).map(|seed| ("1.0", 0, seed));
    for (temp, k, seed) in cases.chain([("1.0", 1, 7), ("0.7", 3, 3), ("1.0", 3, 42)]) {
        let want = plain_sample(&dir, temp, k, seed);
        let top = format!("    first = sample(lg, {temp}, {k}, {seed})\n");
        let src = top_sample_src(&top, GREEDY_STEP, "");
        for lane in ["ref", "fast"] {
            let env = [("MLL_KERNEL_PATH", lane)];
            let (code, stdout, stderr) = run_decode(&dir, "top.mll", &src, &[0, 2], &env);
            assert_eq!(code, 0, "{lane} {top}: stdout={stdout:?} stderr={stderr:?}");
            let got = snapshot_ints(&stdout, "first = sample(");
            assert_eq!(got, want, "{lane} {top}: {stdout:?}");
            assert_eq!(bracket_ints(&stdout, "tokens: ["), vec![3, 4, 5, 6]);
        }
        seen.extend(want);
    }
    // Đối chứng độ nhạy: các ca lấy mẫu không ra cùng một chỉ số.
    seen.sort_unstable();
    seen.dedup();
    assert!(seen.len() > 2, "{seen:?}");
}

/// Token lấy mẫu trước `sequence` đi vào thân và được mang sang từng bước.
#[test]
fn sample_before_sequence_carries_the_token_into_the_repeat_body() {
    let dir = CaseDir::new("top_sample_carry");
    write_mix(&dir);
    let body = "            x = embedding(t, wte)\n            logits = x @ w_out\n            t = argmax(logits)\n            tokens.append(keep t)\n";
    for seed in [1, 3, 4, 5] {
        let first = plain_sample(&dir, "1.0", 0, seed)[0];
        let top = format!("    t = sample(lg, 1.0, 0, {seed})\n");
        let src = top_sample_src(&top, body, "");
        let want: Vec<i64> = (1..=4).map(|step| (first + step) % 8).collect();
        for lane in ["ref", "fast"] {
            let env = [("MLL_KERNEL_PATH", lane)];
            let (code, stdout, stderr) = run_decode(&dir, "carry.mll", &src, &[0, 2], &env);
            assert_eq!(
                code, 0,
                "{lane} {seed}: stdout={stdout:?} stderr={stderr:?}"
            );
            let got = bracket_ints(&stdout, "tokens: [");
            assert_eq!(got, want, "{lane} {seed}: {stdout:?}");
        }
    }
}

/// Đối chứng: cùng câu `sample` đặt sau `sequence` vẫn chưa hạ được.
/// `sample` sau `sequence` chạy đúng một lần với seed nguồn: bằng chương trình không có
/// sequence (seed không bị dịch theo số bước của vòng), kể cả khi vòng dừng sớm.
#[test]
fn sample_after_sequence_matches_the_program_without_sequence() {
    let dir = CaseDir::new("after_sample");
    write_mix(&dir);
    let cases = (1..=6).map(|seed| ("1.0", 0, seed));
    for (temp, k, seed) in cases.chain([("1.0", 1, 7), ("0.7", 3, 3), ("1.0", 3, 42)]) {
        let want = plain_sample(&dir, temp, k, seed);
        let before = format!("    first = sample(lg, {temp}, {k}, {seed})\n");
        let after = format!("    extra = sample(lg, {temp}, {k}, {seed})\n");
        let runs = [
            ("", GREEDY_STEP.to_string(), vec![3, 4, 5, 6]),
            (before.as_str(), stop_step(4), vec![3, 4]),
        ];
        for (top, body, tokens) in runs {
            let src = top_sample_src(top, &body, &after);
            for lane in ["ref", "fast"] {
                let env = [("MLL_KERNEL_PATH", lane)];
                let (code, stdout, stderr) = run_decode(&dir, "after.mll", &src, &[0, 2], &env);
                assert_eq!(code, 0, "{lane} {after}: {stdout:?} {stderr:?}");
                let got = snapshot_ints(&stdout, "extra = sample(");
                assert_eq!(got, want, "{lane} {after}: {stdout:?}");
                assert_eq!(bracket_ints(&stdout, "tokens: ["), tokens);
            }
        }
    }
}

/// `sample` sau `sequence` đọc giá trị của bước cuối: `top_k` 1 trên `logits` của thân
/// ra đúng token cuối, và biến mang sang giữ mọi lần cộng (một token prompt, bốn bước).
#[test]
fn sample_after_sequence_reads_the_values_left_by_the_loop() {
    let dir = CaseDir::new("after_sample_loop");
    write_mix(&dir);
    let last = "    end = sample(logits, 1.0, 1, 5)\n";
    // `logits` khai trước vòng: tên chỉ có trong thân thì sau vòng không còn.
    for (body, want) in [(GREEDY_STEP.to_string(), 6), (stop_step(4), 4)] {
        let src = top_sample_src("    logits = silu(lg)\n", &body, last);
        let (code, stdout, stderr) = run_decode(&dir, "last.mll", &src, &[0, 2], &[]);
        assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
        assert_eq!(
            snapshot_ints(&stdout, "end = sample("),
            vec![want],
            "{stdout:?}"
        );
    }
    let start = "    acc = silu(lg)\n";
    let body = format!("            acc = acc + lg\n{GREEDY_STEP}");
    let adds = "    acc = acc + lg\n".repeat(5);
    for seed in 1..=6 {
        let after = format!("    extra = sample(acc, 1.0, 0, {seed})\n");
        let plain = format!(
            "infer M {{\n    can_fail: true\n    lg: f32[1, 8]\n    load_checkpoint(\"rows.ckpt\", lg)\n{start}{adds}{after}}}\n"
        );
        let (code, stdout, stderr) = run_in(&dir, "acc.mll", &plain, &[], &[]);
        assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
        let want = snapshot_ints(&stdout, "extra = sample(");
        let src = top_sample_src(start, &body, &after);
        let (code, stdout, stderr) = run_decode(&dir, "carried.mll", &src, &[0, 2], &[]);
        assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
        assert_eq!(
            snapshot_ints(&stdout, "extra = sample("),
            want,
            "{stdout:?}"
        );
    }
}

/// Mô hình đếm token cho `KvCache`: wte đơn vị, w_out là hoán vị vòng, `zero` cho Q = K = 0
/// nên attention chia đều, y là tần suất của mọi token đã vào cache. `tilt` = 0.55·I.
fn write_hist(dir: &CaseDir) {
    let eye_times = |scale: f32| -> Vec<f32> {
        (0..64)
            .map(|i| if i / 8 == i % 8 { scale } else { 0.0 })
            .collect()
    };
    let mut tensors = chain_weights();
    tensors.push(f32_tensor("zero", &[8, 8], &[0.0; 64]));
    tensors.push(f32_tensor("tilt", &[8, 8], &eye_times(0.55)));
    tensors.extend(rows_weights("lg", 1));
    write_ckpt(dir, "hist.ckpt", &tensors);
    write_ckpt(dir, "rows.ckpt", &rows_weights("lg", 1));
}

/// Chương trình trên `hist.ckpt`: `top` trước `sequence` (phải gán `nudge`), V của mọi token
/// là `x + nudge`, `stop` cuối thân, `after` sau `sequence`.
fn hist_src(top: &str, steps: usize, stop: &str, after: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 96]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, 8]\n    w_out: f32[8, 8]\n    zero: f32[8, 8]\n    tilt: f32[8, 8]\n    lg: f32[1, 8]\n    load_checkpoint(\"hist.ckpt\", wte, w_out, zero, tilt, lg)\n{top}    sequence s from prompt {{\n        kv: KvCache {{ heads: 1, head_dim: 8, max_tokens: 128 }}\n        repeat {steps} times {{\n            x = embedding(s.last, wte)\n            k = x @ zero\n            v = x + nudge\n            kv.append(keep k, keep v)\n            y = attend(k, kv, 1.0)\n            logits = y @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n{stop}        }}\n    }}\n{after}}}\n"
    )
}

/// Token mong đợi của mô hình đếm, tính bằng số nguyên, không qua `mll`: điểm của t là
/// 20·(số lần t đã vào cache), cộng 11·n cho token `tilted` (0.55 = 11/20); token sinh ra
/// là (t điểm cao nhất + 1) mod 8. Ca hòa điểm cao nhất bị chối để kỳ vọng xác định.
fn hist_tokens(prompt: &[i64], steps: usize, tilted: i64) -> Vec<i64> {
    let mut seen = prompt.to_vec();
    let mut out = Vec::new();
    for _ in 0..steps {
        let score: Vec<usize> = (0..8)
            .map(|t| {
                let count = seen.iter().filter(|&&token| token == t).count();
                20 * count + if tilted == t { 11 * seen.len() } else { 0 }
            })
            .collect();
        let best = *score.iter().max().expect("8 điểm");
        let winners: Vec<usize> = (0..8).filter(|&t| score[t] == best).collect();
        assert_eq!(
            winners.len(),
            1,
            "hòa điểm: {prompt:?} {tilted:?} {score:?}"
        );
        let next = (winners[0] as i64 + 1) % 8;
        out.push(next);
        seen.push(next);
    }
    out
}

/// Prompt từ 3 token (nạp prompt theo khối) với số bước của nó; ca cuối cần hai khối.
fn hist_cases() -> Vec<(Vec<i64>, usize)> {
    // 70 token thành hai khối 35 hàng: khối đầu nghiêng về 5, khối hai toàn 2, và mode của
    // cả prompt là 2, nên mất khối nào hay `nudge` của khối nào cũng đổi token.
    let mut long = vec![5_i64; 34];
    long.extend([2; 36]);
    vec![
        (vec![4, 4, 1], 2),
        (vec![2, 2, 2, 5, 6, 7], 3),
        (vec![2, 2, 2, 2, 2, 2, 5], 4),
        (long, 4),
    ]
}

/// Chạy `src` ở cả hai tuyến, kiểm token và số token trong cache; trả hai stdout.
fn run_hist(dir: &CaseDir, src: &str, prompt: &[i64], want: &[i64]) -> Vec<String> {
    ["ref", "fast"]
        .into_iter()
        .map(|lane| {
            let env = [("MLL_KERNEL_PATH", lane)];
            let (code, stdout, stderr) = run_decode(dir, "hist.mll", src, prompt, &env);
            assert_eq!(code, 0, "{lane}: {src}\n{stdout:?} {stderr:?}");
            let got = bracket_ints(&stdout, "tokens: [");
            assert_eq!(got, want, "{lane} {prompt:?}: {stdout:?}");
            let held = prompt.len() + want.len() - 1;
            let cache = format!("s: prompt {} tokens, cache {held}/128 tokens", prompt.len());
            assert!(stdout.contains(&cache), "{lane} {cache}: {stdout:?}");
            stdout
        })
        .collect()
}

/// `sample` trước `sequence` cùng `KvCache` và prompt từ 3 token: giá trị bằng chương trình
/// không có sequence, và đã có trong V của mọi token prompt (token khớp phép đếm).
#[test]
fn sample_before_sequence_with_kv_cache_feeds_every_prompt_token() {
    let dir = CaseDir::new("top_sample_kv");
    write_hist(&dir);
    let mut seen = Vec::new();
    for seed in 1..=6 {
        let want = plain_sample(&dir, "1.0", 0, seed);
        let top =
            format!("    first = sample(lg, 1.0, 0, {seed})\n    nudge = embedding(first, tilt)\n");
        for (prompt, steps) in hist_cases() {
            let src = hist_src(&top, steps, "", "");
            let tokens = hist_tokens(&prompt, steps, want[0]);
            for stdout in run_hist(&dir, &src, &prompt, &tokens) {
                let got = snapshot_ints(&stdout, "first = sample(");
                assert_eq!(got, want, "seed {seed} {prompt:?}: {stdout:?}");
            }
        }
        seen.extend(want);
    }
    // Đối chứng độ nhạy: các seed không ra cùng một chỉ số.
    seen.sort_unstable();
    seen.dedup();
    assert!(seen.len() > 2, "{seen:?}");
}

/// `sample` sau `sequence` cùng `KvCache` và prompt từ 3 token chạy với seed nguồn và đọc
/// giá trị của bước cuối, dù đủ bước hay dừng sớm.
#[test]
fn sample_after_sequence_with_kv_cache_matches_the_program_without_sequence() {
    let dir = CaseDir::new("after_sample_kv");
    write_hist(&dir);
    for (temp, k, seed) in [("1.0", 0, 1), ("1.0", 0, 4), ("0.7", 3, 3), ("1.0", 1, 7)] {
        let want = plain_sample(&dir, temp, k, seed);
        let after = format!(
            "    extra = sample(lg, {temp}, {k}, {seed})\n    end = sample(logits, 1.0, 1, 5)\n"
        );
        // `logits` khai trước vòng để còn đọc được sau vòng; `first` là argmax của L, tức 6.
        let top = "    logits = silu(lg)\n    first = sample(lg, 1.0, 1, 7)\n    nudge = embedding(first, tilt)\n";
        for (prompt, steps) in hist_cases() {
            let tokens = hist_tokens(&prompt, steps, 6);
            let stop = format!("            stop when next == {}\n", tokens[0]);
            for (stop, tokens) in [("", &tokens[..]), (stop.as_str(), &tokens[..1])] {
                let src = hist_src(top, steps, stop, &after);
                for stdout in run_hist(&dir, &src, &prompt, tokens) {
                    let got = snapshot_ints(&stdout, "extra = sample(");
                    assert_eq!(got, want, "{after} {prompt:?}: {stdout:?}");
                    // Đoạn sau vòng đọc `logits` của bước cuối.
                    let end = snapshot_ints(&stdout, "end = sample(");
                    assert_eq!(end, tokens[tokens.len() - 1..], "{prompt:?}: {stdout:?}");
                }
            }
        }
    }
}

#[test]
fn top_k_one_still_validates_temperature() {
    let dir = CaseDir::new("temp_k1");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let bad = decode_src("chain.ckpt", 8, 4, 64, &sample_step("0", 1));
    let (code, stdout, stderr) = run_decode(&dir, "t0.mll", &bad, &[0, 2], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(!stdout.contains("tokens:"), "{stdout:?}");
    // Đối chứng: nhiệt độ 1 với top_k = 1 chạy được.
    let good = decode_src("chain.ckpt", 8, 4, 64, &sample_step("1", 1));
    let (code, stdout, stderr) = run_decode(&dir, "t1.mll", &good, &[0, 2], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(bracket_ints(&stdout, "tokens: ["), vec![3, 4, 5, 6]);
}

// ---------------------------------------------------------------------------
// Báo cáo: dòng prompt, snapshot bước cuối, nguyên văn lời gọi sample.
// ---------------------------------------------------------------------------

#[test]
fn report_prints_prompt_line_from_input_file() {
    let dir = CaseDir::new("report_prompt");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let (code, stdout, stderr) = run_decode(&dir, "g.mll", &src, &[0, 2], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(bracket_ints(&stdout, "prompt: ["), vec![0, 2]);
}

#[test]
fn report_last_step_snapshot_shows_final_token() {
    let dir = CaseDir::new("report_last");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let (code, stdout, stderr) = run_decode(&dir, "g.mll", &src, &[0, 2], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    // Bước 4 (cuối) có next = 6.
    assert_eq!(snapshot_ints(&stdout, "next = argmax(logits)"), vec![6]);
}

#[test]
fn report_sample_line_keeps_source_call_and_seed() {
    let dir = CaseDir::new("report_sample");
    write_ckpt(&dir, "const.ckpt", &const_weights());
    let src = decode_src("const.ckpt", 2, 2, 64, &sample_step("1", 0));
    let (code, stdout, stderr) = run_decode(&dir, "d.mll", &src, &[0], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("sample(logits, 1, 0, 42)"), "{stdout:?}");
}

// ---------------------------------------------------------------------------
// Hai lane: ref và fast cho cùng byte đầu ra.
// ---------------------------------------------------------------------------

#[test]
fn greedy_decode_fast_lane_matches_ref_byte_for_byte() {
    let dir = CaseDir::new("lanes_greedy");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    let ref_env = [("MLL_KERNEL_PATH", "ref")];
    let (code, stdout, stderr) = run_decode(&dir, "g.mll", &src, &[0, 2], &ref_env);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let fast_env = [("MLL_KERNEL_PATH", "fast")];
    let (fcode, fstdout, fstderr) = run_decode(&dir, "g.mll", &src, &[0, 2], &fast_env);
    assert_eq!(fcode, 0, "stdout={fstdout:?} stderr={fstderr:?}");
    assert_eq!(fstdout, stdout, "fast lane phải byte-identical với ref");
    assert_eq!(bracket_ints(&stdout, "tokens: ["), vec![3, 4, 5, 6]);
}

// ---------------------------------------------------------------------------
// Đường dẫn của --input tương đối theo thư mục hiện hành, không theo thư mục chương trình.
// ---------------------------------------------------------------------------

#[test]
fn input_path_resolves_against_cwd_not_program_dir() {
    let dir = CaseDir::new("relative");
    std::fs::create_dir_all(dir.path("prog")).expect("tạo thư mục chương trình");
    write_ckpt(&dir, "prog/chain.ckpt", &chain_weights());
    write_prompt(&dir, &[0, 2]);
    let src = decode_src("chain.ckpt", 8, 4, 64, GREEDY_STEP);
    std::fs::write(dir.path("prog/rel.mll"), src).expect("ghi chương trình");
    let program = dir.path("prog/rel.mll");
    let flags = ["--input", "prompt=prompt.tok"];
    let (code, stdout, stderr) = run_mll(&dir.0, &program, &flags, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(bracket_ints(&stdout, "tokens: ["), vec![3, 4, 5, 6]);
}

// ---------------------------------------------------------------------------
// Dừng sớm vì eos: snapshot là của bước có eos; stdout bỏ dòng tokens phải
// trùng chương trình repeat đúng số bước đã chạy, không có stop when.
// ---------------------------------------------------------------------------

/// Stdout nguyên văn nhưng bỏ dòng `tokens: [..]`.
fn without_tokens(stdout: &str) -> String {
    stdout
        .lines()
        .filter(|line| !line.starts_with("tokens: ["))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn eos_argmax_snapshots_belong_to_eos_step_and_match_repeat_reference() {
    // Chuỗi từ prompt [0, 2] là 3, 4, 5, 6: eos ở bước 1, 3 và 4.
    let dir = CaseDir::new("eos_argmax");
    write_ckpt(&dir, "chain.ckpt", &chain_weights());
    for (eos, steps) in [(3_u32, 1_u32), (5, 3), (6, 4)] {
        let stop = decode_src("chain.ckpt", 8, 8, 64, &stop_step(eos));
        let (code, stdout, stderr) = run_decode(&dir, "stop.mll", &stop, &[0, 2], &[]);
        assert_eq!(code, 0, "eos={eos} stdout={stdout:?} stderr={stderr:?}");
        let expected: Vec<i64> = [3, 4, 5, 6][..steps as usize].to_vec();
        assert_eq!(bracket_ints(&stdout, "tokens: ["), expected, "eos={eos}");
        assert_eq!(
            snapshot_ints(&stdout, "next = argmax(logits)"),
            vec![i64::from(eos)],
            "eos={eos}: {stdout:?}"
        );
        // Đối chứng: repeat đúng số bước đã chạy, không có stop when.
        let reference = decode_src("chain.ckpt", 8, steps, 64, GREEDY_STEP);
        let (rcode, rstdout, rstderr) = run_decode(&dir, "ref.mll", &reference, &[0, 2], &[]);
        assert_eq!(rcode, 0, "eos={eos} stdout={rstdout:?} stderr={rstderr:?}");
        assert_eq!(
            without_tokens(&stdout),
            without_tokens(&rstdout),
            "eos={eos}"
        );
    }
}

#[test]
fn eos_sample_snapshot_uses_step_seed_and_matches_repeat_reference() {
    // Logits L ở mọi bước; seed bước t là 42 + t·C nên dãy 8 bước khớp hàng của batch
    // sample [8, 8] cùng seed; chạy dừng ở eos là tiền tố của dãy 8 bước.
    let dir = CaseDir::new("eos_sample");
    write_ckpt(&dir, "const.ckpt", &const_weights());
    write_ckpt(&dir, "rows.ckpt", &rows_weights("lg", 8));
    let full = decode_src("const.ckpt", 2, 8, 64, &sample_step("1", 0));
    let (code, stdout, stderr) = run_decode(&dir, "full.mll", &full, &[0], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let tokens = bracket_ints(&stdout, "tokens: [");
    assert_eq!(tokens.len(), 8, "{stdout:?}");
    let batch = top_src(8, "sample(lg, 1, 0, 42)");
    let (bcode, bstdout, bstderr) = run_in(&dir, "batch.mll", &batch, &[], &[]);
    assert_eq!(bcode, 0, "stdout={bstdout:?} stderr={bstderr:?}");
    let rows = snapshot_ints(&bstdout, "next = sample(lg, 1, 0, 42)");
    assert_eq!(tokens, rows, "seed theo bước lệch khỏi luật seed");
    // eos là token mới đầu tiên sau bước 0 (chưa xuất hiện trước đó): chạy dừng ở bước k.
    let k = (1..tokens.len())
        .find(|&i| !tokens[..i].contains(&tokens[i]))
        .expect("có token mới sau bước 0");
    let eos = tokens[k];
    let stop = format!(
        "{}            stop when next == {eos}\n",
        sample_step("1", 0)
    );
    let src = decode_src("const.ckpt", 2, 8, 64, &stop);
    let (code, stdout, stderr) = run_decode(&dir, "stop.mll", &src, &[0], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(
        bracket_ints(&stdout, "tokens: ["),
        tokens[..=k].to_vec(),
        "eos={eos}"
    );
    assert_eq!(
        snapshot_ints(&stdout, "next = sample(logits, 1, 0, 42)"),
        vec![eos],
        "eos={eos}: {stdout:?}"
    );
    // Đối chứng: repeat k+1 bước, không có stop when, cùng mọi dòng trừ tokens.
    let reference = decode_src("const.ckpt", 2, (k + 1) as u32, 64, &sample_step("1", 0));
    let (rcode, rstdout, rstderr) = run_decode(&dir, "ref.mll", &reference, &[0], &[]);
    assert_eq!(rcode, 0, "stdout={rstdout:?} stderr={rstderr:?}");
    assert_eq!(
        without_tokens(&stdout),
        without_tokens(&rstdout),
        "eos={eos}"
    );
}

// ---------------------------------------------------------------------------
// Thân mang trạng thái (`h = h + x`, đọc h trước khi ghi nên đường stateful) có
// `stop when`: định dạng snapshot được hoãn tới bước dừng. Chỉ bước dừng được in;
// stdout bỏ dòng tokens phải trùng chương trình repeat đúng số bước, không có stop when.
// ---------------------------------------------------------------------------

/// Số bước tối đa của chương trình mang trạng thái.
const CARRY_STEPS: u32 = 12;

/// Trọng số của thân mang trạng thái: wte f32[8, 3], w_out f32[3, 8], a f32[1, 3].
fn carry_weights() -> Vec<CheckpointTensor> {
    // Mỗi token một hướng trong R^3, logits = h·dir[t]. wte[v] = -dir[v]: cộng embedding
    // làm logits của token vừa chọn giảm, nên dãy token không đứng yên ở một giá trị.
    const DIRS: [[f32; 3]; 8] = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [-1.0, 2.0, 1.0],
    ];
    let wte: Vec<f32> = (0..24).map(|i| -DIRS[i / 3][i % 3]).collect();
    let w_out: Vec<f32> = (0..24).map(|i| DIRS[i % 8][i / 8]).collect();
    vec![
        f32_tensor("wte", &[8, 3], &wte),
        f32_tensor("w_out", &[3, 8], &w_out),
        f32_tensor("a", &[1, 3], &[0.5, -1.0, 2.0]),
    ]
}

/// Thân mang trạng thái: `h` cộng dồn embedding qua các bước, logits đọc `h`. `topk` thêm
/// `(v, ix) = topk(logits, 2)` (hai dòng snapshot mỗi op); `eos` thêm `stop when` cuối thân.
fn carry_body(topk: bool, eos: Option<u32>) -> String {
    let mut body = String::from(
        "            x = embedding(s.last, wte)\n            h = h + x\n            logits = h @ w_out\n",
    );
    if topk {
        body.push_str("            (v, ix) = topk(logits, 2)\n");
    }
    body.push_str("            next = argmax(logits)\n            tokens.append(keep next)\n");
    if let Some(eos) = eos {
        body.push_str(&format!("            stop when next == {eos}\n"));
    }
    body
}

/// Chương trình mang trạng thái: `h = a + a` trước sequence, thân lặp `repeat` lần, và
/// `after` (rỗng hoặc một câu thụt 4 cột) đứng sau khối sequence.
fn carry_src(repeat: u32, body: &str, after: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, 3]\n    w_out: f32[3, 8]\n    a: f32[1, 3]\n    load_checkpoint(\"carry.ckpt\", wte, w_out, a)\n    h = a + a\n    sequence s from prompt {{\n        repeat {repeat} times {{\n{body}        }}\n    }}\n{after}}}\n"
    )
}

/// Như `run_decode`, thêm các cờ `flags` của `mll run` trước `--input`.
fn run_decode_flags(
    dir: &CaseDir,
    name: &str,
    source: &str,
    prompt: &[i64],
    flags: &[&str],
) -> Outcome {
    let tok = write_prompt(dir, prompt);
    let input = input_flag("prompt", &tok);
    let mut args: Vec<&str> = flags.to_vec();
    args.extend(["--input", input.as_str()]);
    run_in(dir, name, source, &args, &[])
}

/// Một biến thể của ca mang trạng thái.
struct CarryCase {
    /// Thân có `(v, ix) = topk(logits, 2)`.
    topk: bool,
    /// Câu đứng sau khối sequence (rỗng nếu không có).
    after: &'static str,
    /// Cờ thêm cho `mll run`.
    flags: &'static [&'static str],
}

/// Các dòng của `stdout` bắt đầu bằng `head`.
fn lines_with<'a>(stdout: &'a str, head: &str) -> Vec<&'a str> {
    stdout
        .lines()
        .filter(|line| line.starts_with(head))
        .collect()
}

/// Với mỗi token lần đầu xuất hiện trong dãy không dừng, dừng ở token đó phải: in đúng
/// tiền tố tokens, chỉ một dòng snapshot của bước dừng, và phần còn lại trùng chương
/// trình repeat đúng số bước đã chạy, không có stop when.
fn check_carry_stop(tag: &str, case: CarryCase) {
    let dir = CaseDir::new(tag);
    write_ckpt(&dir, "carry.ckpt", &carry_weights());
    let full_src = carry_src(CARRY_STEPS, &carry_body(case.topk, None), case.after);
    let (code, stdout, stderr) = run_decode_flags(&dir, "full.mll", &full_src, &[0, 2], case.flags);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let full = bracket_ints(&stdout, "tokens: [");
    assert_eq!(full.len(), CARRY_STEPS as usize, "{stdout:?}");
    let firsts: Vec<usize> = (0..full.len())
        .filter(|&j| !full[..j].contains(&full[j]))
        .collect();
    assert!(firsts.len() >= 3, "dãy token quá phẳng để kiểm: {full:?}");
    for j in firsts {
        let eos = full[j];
        let stop_src = carry_src(
            CARRY_STEPS,
            &carry_body(case.topk, Some(eos as u32)),
            case.after,
        );
        let (code, stdout, stderr) =
            run_decode_flags(&dir, "stop.mll", &stop_src, &[0, 2], case.flags);
        assert_eq!(code, 0, "eos={eos} stdout={stdout:?} stderr={stderr:?}");
        assert_eq!(
            bracket_ints(&stdout, "tokens: ["),
            full[..=j].to_vec(),
            "eos={eos}"
        );
        // Chỉ bước dừng được in: đúng một dòng argmax và một dòng h.
        for head in ["next = argmax(logits)", "h = h + x"] {
            assert_eq!(
                lines_with(&stdout, head).len(),
                1,
                "eos={eos}, {head}: {stdout:?}"
            );
        }
        if case.topk {
            for head in ["v = topk(logits, 2)", "ix = topk(logits, 2)"] {
                assert_eq!(
                    lines_with(&stdout, head).len(),
                    1,
                    "eos={eos}, {head}: {stdout:?}"
                );
            }
        }
        if case.flags.is_empty() {
            assert_eq!(
                snapshot_ints(&stdout, "next = argmax(logits)"),
                vec![eos],
                "eos={eos}: {stdout:?}"
            );
        } else {
            // `--no-tensors` thay giá trị bằng `...` ngay cả khi định dạng bị hoãn.
            assert_eq!(
                lines_with(&stdout, "h = h + x: [...]").len(),
                1,
                "eos={eos}: {stdout:?}"
            );
        }
        // Đối chứng: repeat đúng số bước đã chạy, không có stop when, cùng cờ.
        let reference = carry_src((j + 1) as u32, &carry_body(case.topk, None), case.after);
        let (rcode, rstdout, rstderr) =
            run_decode_flags(&dir, "ref.mll", &reference, &[0, 2], case.flags);
        assert_eq!(rcode, 0, "eos={eos} stdout={rstdout:?} stderr={rstderr:?}");
        assert_eq!(
            without_tokens(&stdout),
            without_tokens(&rstdout),
            "eos={eos}\nstop={stdout:?}\nref={rstdout:?}"
        );
        if !case.after.is_empty() {
            // Câu sau sequence chạy một lần, nên nằm sau dòng snapshot của bước dừng.
            let argmax_at = stdout
                .lines()
                .position(|line| line.starts_with("next = argmax(logits)"))
                .expect("có dòng argmax");
            let after_at = stdout
                .lines()
                .position(|line| line.starts_with("z = "))
                .unwrap_or_else(|| panic!("thiếu dòng z: {stdout:?}"));
            assert!(after_at > argmax_at, "eos={eos}: {stdout:?}");
        }
    }
}

#[test]
fn stateful_eos_stop_prints_only_the_stop_step_and_matches_repeat() {
    check_carry_stop(
        "carry_base",
        CarryCase {
            topk: false,
            after: "",
            flags: &[],
        },
    );
}

#[test]
fn stateful_eos_stop_with_topk_in_body_prints_both_lines_of_the_stop_step() {
    check_carry_stop(
        "carry_topk",
        CarryCase {
            topk: true,
            after: "",
            flags: &[],
        },
    );
}

#[test]
fn stateful_eos_stop_with_no_tensors_matches_repeat() {
    check_carry_stop(
        "carry_notensors",
        CarryCase {
            topk: true,
            after: "",
            flags: &["--no-tensors"],
        },
    );
}

#[test]
fn stateful_eos_stop_keeps_statement_after_sequence_in_order() {
    check_carry_stop(
        "carry_after",
        CarryCase {
            topk: false,
            after: "    z = a + a\n",
            flags: &[],
        },
    );
}

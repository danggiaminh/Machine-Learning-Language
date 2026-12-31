//! Kiểm thử ba hành vi của `mll run`:
//! A. paged KV quá một trang bị chối trước khi chạy;
//! B. cảnh báo khi driver tự điền input, và dòng `input sample:`;
//! C. tên gán lại in đúng, và cờ `--no-tensors`.
//! Chỉ chạy binary `mll` qua `CARGO_BIN_EXE_mll`. Kỳ vọng không lấy từ cài đặt.
//! Ca đỏ nghĩa là hành vi chưa có trong mã; không nới assert để xanh.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, write_checkpoint};
use mll_core::data::write_tok;
use mll_core::dtype::DType;

/// (mã thoát, stdout, stderr).
type Outcome = (i32, String, String);

/// Khối memory của chương trình paged.
const MEMORY: &str = "    memory: InferMemory {\n        budget: 1 GiB\n        paged_budget: 64 MiB\n        max_sequences: 4\n    }\n";

const HEADER_DRIVER: &str = "input sample: driver-filled deterministic pattern";
const HEADER_NONE: &str = "input sample: none (every input has an initial or loaded value)";

/// Logits hằng của chương trình decode (argmax duy nhất ở chỉ số 6).
const LOGITS: [f32; 8] = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0];

/// Decode không đọc s.last: argmax(lg) cho hai token 6, 6.
const NOREAD: &str = "infer M {\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    lg: f32[1, 8]\n    load_checkpoint(\"rows.ckpt\", lg)\n    sequence s from prompt {\n        repeat 2 times {\n            next = argmax(lg)\n            tokens.append(keep next)\n        }\n    }\n}\n";

/// Train không optimizer, dùng cho ca cờ lạ (cờ sai nên không cần chạy được).
const TRAIN_PLAIN: &str =
    "train M on C {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    out = a + b\n}\n";

/// Thân train có optimizer AdamW và epochs, tensor x nạp từ in.ckpt.
const B5_BODY: &str = "train M on C {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n    }\n    optimizer: AdamW {\n        lr: 0.001\n    }\n    epochs: 2\n    x: f32[2, 2]\n    w: f32[2, 2] = ones()\n    load_checkpoint(\"in.ckpt\", x)\n    y = x @ w\n    l = mean(y)\n    backward(l)\n";

/// Thư mục tạm riêng của một ca. Rơi khỏi phạm vi là xóa, nên không rò file.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "mll_cli_fixes1224c_{}_{tag}_{n}",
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

/// Ghi `source` thành `name` rồi chạy `mll run [flags] <name>`. Cwd là thư mục ca.
fn run_in(dir: &CaseDir, name: &str, source: &str, flags: &[&str]) -> Outcome {
    let program = dir.path(name);
    std::fs::write(&program, source).expect("ghi chương trình");
    let out = Command::new(env!("CARGO_BIN_EXE_mll"))
        .current_dir(&dir.0)
        .arg("run")
        .args(flags)
        .arg(&program)
        .output()
        .expect("chạy binary mll");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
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

/// Tensor i32 của checkpoint, giá trị little-endian.
fn i32_tensor(name: &str, shape: &[i64], vals: &[i32]) -> CheckpointTensor {
    CheckpointTensor {
        name: name.to_string(),
        dtype: DType::I32,
        shape: shape.to_vec(),
        data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

fn write_ckpt(dir: &CaseDir, name: &str, tensors: &[CheckpointTensor]) {
    write_checkpoint(&dir.path(name), tensors).expect("ghi checkpoint");
}

/// Dãy giá trị f32 tăng dần, đủ dùng cho tensor dữ liệu.
fn ramp(len: usize) -> Vec<f32> {
    (0..len).map(|i| 0.01 * i as f32).collect()
}

/// Ba tensor q, k, v shape [n, 4] cho chương trình kv.
fn qkv_tensors(n: i64) -> Vec<CheckpointTensor> {
    let len = (n * 4) as usize;
    vec![
        f32_tensor("q", &[n, 4], &ramp(len)),
        f32_tensor("k", &[n, 4], &ramp(len)),
        f32_tensor("v", &[n, 4], &ramp(len)),
    ]
}

/// Chương trình `kv(n, T)`. `loaded` là danh sách tên nạp trong `load_checkpoint`.
fn kv_src(n: i64, t: i64, loaded: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n{memory}    q: f32[{n}, 4]\n    k: f32[{n}, 4]\n    v: f32[{n}, 4]\n    bt: i32[1, 8]\n    ts: i32[{n}, 1]\n    cl: i32[{n}, 1]\n    tp: i32[{n}, 1]\n    load_checkpoint(\"in.ckpt\", {loaded})\n    paged_kv_write(k, v, bt, ts, tp, 1, {t})\n    y = paged_attention(q, bt, ts, cl, 0.5, 1, 1, {t})\n}}\n",
        memory = MEMORY,
    )
}

/// Chương trình `attn(n)`, T = 16. `loaded` là danh sách tên nạp trong `load_checkpoint`.
fn attn_src(n: i64, loaded: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n{memory}    q: f32[{n}, 4]\n    bt: i32[1, 8]\n    ts: i32[{n}, 1]\n    cl: i32[{n}, 1]\n    load_checkpoint(\"in.ckpt\", {loaded})\n    y = paged_attention(q, bt, ts, cl, 0.5, 1, 1, 16)\n}}\n",
        memory = MEMORY,
    )
}

/// Chương trình infer gồm `body` (có sẵn `can_fail`).
fn infer_program(body: &str) -> String {
    format!("infer M {{\n    can_fail: true\n{body}}}\n")
}

/// Chương trình train có optimizer, thêm `tail` ở cuối thân.
fn b5_program(tail: &str) -> String {
    format!("{B5_BODY}{tail}}}\n")
}

/// Chương trình decode đọc `s.last` (không có trong init_dataset_resume.rs, dựng theo chain của nó).
const DECODE_S_LAST: &str = "infer M {\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, 8]\n    w_out: f32[8, 8]\n    load_checkpoint(\"chain.ckpt\", wte, w_out)\n    sequence s from prompt {\n        repeat 4 times {\n            x = embedding(s.last, wte)\n            logits = x @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n        }\n    }\n}\n";

/// wte = I (8x8), w_out hoán vị vòng t -> t+1 mod 8 (như decode của init_dataset_resume.rs).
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

/// Các dòng được yêu cầu giữ nguyên giữa lần chạy có cờ và không cờ.
fn kept_lines(stdout: &str) -> Vec<&str> {
    stdout
        .lines()
        .filter(|l| {
            l.starts_with("step ")
                || l.starts_with("input sample:")
                || l.starts_with("checkpoint loaded (")
                || l.starts_with("checkpoint saved (")
        })
        .collect()
}

// ---------------------------------------------------------------------------
// A. Paged KV quá một trang bị chối trước khi chạy.
// ---------------------------------------------------------------------------

#[test]
fn a1_kv_one_page_exact_runs() {
    // kv(16, 16): đúng một trang, chạy được.
    let dir = CaseDir::new("a1");
    write_ckpt(&dir, "in.ckpt", &qkv_tensors(16));
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &kv_src(16, 16, "q, k, v"), &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
}

#[test]
fn a2_kv_two_pages_refused_before_run() {
    // kv(17, 16): 17 token vượt một trang 16 token, bị chối trước khi chạy.
    let dir = CaseDir::new("a2");
    write_ckpt(&dir, "in.ckpt", &qkv_tensors(17));
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &kv_src(17, 16, "q, k, v"), &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    for needle in [
        "N-0043",
        "maps only block 0 to a page",
        "page_tokens = 16",
        "17 tokens",
    ] {
        assert!(stderr.contains(needle), "thiếu {needle:?}: {stderr:?}");
    }
    for banned in ["X-0240", "free_list="] {
        assert!(!stderr.contains(banned), "có {banned:?}: {stderr:?}");
    }
}

#[test]
fn a3_kv_small_pages_refused_with_their_size() {
    // kv(5, 4): 5 token vượt một trang 4 token.
    let dir = CaseDir::new("a3");
    write_ckpt(&dir, "in.ckpt", &qkv_tensors(5));
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &kv_src(5, 4, "q, k, v"), &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stderr.contains("page_tokens = 4"), "{stderr:?}");
    assert!(stderr.contains("5 tokens"), "{stderr:?}");
    assert!(!stderr.contains("X-0240"), "{stderr:?}");
}

#[test]
fn a4_kv_loaded_block_table_runs() {
    // kv(24, 16) với bt nạp từ checkpoint, bt = [0, 1, -1, ..., -1]: chạy được.
    // Mục chưa gán phải là -1: lấp 0 thì trang 0 có bảy mục và
    // paged_kv_write chối.
    let dir = CaseDir::new("a4");
    let mut tensors = qkv_tensors(24);
    tensors.push(i32_tensor("bt", &[1, 8], &[0, 1, -1, -1, -1, -1, -1, -1]));
    write_ckpt(&dir, "in.ckpt", &tensors);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &kv_src(24, 16, "q, k, v, bt"), &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
}

#[test]
fn a5_attn_two_pages_refused_before_run() {
    // attn(17), T = 16: 17 token vượt một trang, bị chối trước khi chạy.
    let dir = CaseDir::new("a5");
    write_ckpt(&dir, "in.ckpt", &[f32_tensor("q", &[17, 4], &ramp(68))]);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &attn_src(17, "q"), &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stderr.contains("maps only block 0 to a page"), "{stderr:?}");
    assert!(stderr.contains("page_tokens = 16"), "{stderr:?}");
}

#[test]
fn a6_attn_loaded_lengths_runs() {
    // attn(17) với cl nạp từ checkpoint, mọi phần tử = 5: chạy được.
    let dir = CaseDir::new("a6");
    write_ckpt(
        &dir,
        "in.ckpt",
        &[
            f32_tensor("q", &[17, 4], &ramp(68)),
            i32_tensor("cl", &[17, 1], &[5; 17]),
        ],
    );
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &attn_src(17, "q, cl"), &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
}

// ---------------------------------------------------------------------------
// B. Cảnh báo khi driver tự điền input, và dòng `input sample:`.
// ---------------------------------------------------------------------------

#[test]
fn b1_driver_filled_inputs_warn_and_print_driver_header() {
    // x, w không có giá trị: driver điền, cảnh báo liệt kê cả hai theo thứ tự đọc.
    let dir = CaseDir::new("b1");
    let src = infer_program("    x: f32[1, 2]\n    w: f32[2, 2]\n    y = x @ w\n");
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stderr.contains("input tensor(s) x, w;"), "{stderr:?}");
    assert_eq!(stdout.lines().next(), Some(HEADER_DRIVER), "{stdout:?}");
    assert!(stdout.contains("y = x @ w: [7.0 10.0]"), "{stdout:?}");
}

#[test]
fn b2_all_inputs_loaded_no_warning_and_none_header() {
    // Đủ x và w từ checkpoint: không cảnh báo, header loại "none".
    let dir = CaseDir::new("b2");
    write_ckpt(
        &dir,
        "in.ckpt",
        &[
            f32_tensor("x", &[1, 2], &[1.0, 2.0]),
            f32_tensor("w", &[2, 2], &[1.0, 2.0, 3.0, 4.0]),
        ],
    );
    let src = infer_program(
        "    x: f32[1, 2]\n    w: f32[2, 2]\n    load_checkpoint(\"in.ckpt\", x, w)\n    y = x @ w\n",
    );
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(!stderr.contains("warning:"), "{stderr:?}");
    assert_eq!(stdout.lines().next(), Some(HEADER_NONE), "{stdout:?}");
}

#[test]
fn b3_partly_loaded_inputs_warn_only_for_the_rest() {
    // Chỉ x nạp; cảnh báo chỉ nêu w, header vẫn loại "driver-filled".
    let dir = CaseDir::new("b3");
    write_ckpt(&dir, "in.ckpt", &[f32_tensor("x", &[1, 2], &[1.0, 2.0])]);
    let src = infer_program(
        "    x: f32[1, 2]\n    w: f32[2, 2]\n    load_checkpoint(\"in.ckpt\", x)\n    y = x @ w\n",
    );
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stderr.contains("input tensor(s) w;"), "{stderr:?}");
    assert_eq!(stdout.lines().next(), Some(HEADER_DRIVER), "{stdout:?}");
}

#[test]
fn b4_train_without_optimizer_warns_about_driver_filled_inputs() {
    // Train không optimizer, a và b không có giá trị: cảnh báo nêu cả hai.
    let dir = CaseDir::new("b4");
    let (_code, stdout, stderr) = run_in(&dir, "p.mll", TRAIN_PLAIN, &[]);
    assert!(
        stderr.contains("input tensor(s) a, b;"),
        "{stdout:?} {stderr:?}"
    );
}

#[test]
fn b5_train_with_optimizer_all_loaded_has_no_stand_in_warning_and_none_header() {
    // x nạp từ checkpoint, w = ones(): không còn input do driver điền. Cảnh báo duy
    // nhất là x bị huấn luyện mà không khai `input` (xem `silent_mistake_warnings.rs`).
    let dir = CaseDir::new("b5");
    write_ckpt(
        &dir,
        "in.ckpt",
        &[f32_tensor("x", &[2, 2], &[1.0, 2.0, 3.0, 4.0])],
    );
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &b5_program(""), &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let warnings: Vec<&str> = stderr
        .lines()
        .filter(|l| l.starts_with("warning:"))
        .collect();
    assert_eq!(warnings.len(), 1, "{stderr:?}");
    assert!(
        warnings[0].starts_with("warning: x loaded from the checkpoint"),
        "{stderr:?}"
    );
    assert_eq!(stdout.lines().next(), Some(HEADER_NONE), "{stdout:?}");
}

#[test]
fn b6_decode_with_input_and_weights_loaded_has_no_missing_value_warning() {
    // Decode đọc s.last, --input cấp prompt, wte và w_out nạp từ checkpoint.
    let dir = CaseDir::new("b6");
    write_ckpt(&dir, "chain.ckpt", &chain_tensors());
    let tok = dir.path("pA.tok");
    write_tok(&tok, &[0, 2]).expect("ghi prompt");
    let input = format!("prompt={}", tok.display());
    let (code, stdout, stderr) = run_in(&dir, "d.mll", DECODE_S_LAST, &["--input", input.as_str()]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(!stderr.contains("no value provided"), "{stderr:?}");
}

// ---------------------------------------------------------------------------
// C. Tên gán lại in đúng, và cờ `--no-tensors`.
// ---------------------------------------------------------------------------

#[test]
fn c1_reassigned_names_print_once_per_assignment_with_no_private_glyph() {
    // h1 gán lại 12 lần: mỗi lần một dòng in, không ký tự vùng riêng U+E000.
    let dir = CaseDir::new("c1");
    let mut body = String::from("    x1: f32[1, 2]\n    w: f32[2, 2]\n    h1 = x1 @ w\n");
    for _ in 0..12 {
        body.push_str("    h1 = silu(h1)\n");
    }
    body.push_str("    y2 = h1 * h1\n");
    let src = infer_program(&body);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(count_prefix(&stdout, "h1 = x1 @ w: ["), 1, "{stdout:?}");
    assert_eq!(count_prefix(&stdout, "h1 = silu(h1): ["), 12, "{stdout:?}");
    assert_eq!(count_prefix(&stdout, "y2 = h1 * h1: ["), 1, "{stdout:?}");
    assert!(!stdout.contains('\u{E000}'), "{stdout:?}");
    assert!(!stderr.contains('\u{E000}'), "{stderr:?}");
}

#[test]
fn c2_no_tensors_flag_elides_values_and_keeps_other_lines_and_bytes() {
    // Chạy có save_checkpoint, hai lần: không cờ và --no-tensors.
    let dir = CaseDir::new("c2");
    write_ckpt(
        &dir,
        "in.ckpt",
        &[f32_tensor("x", &[2, 2], &[1.0, 2.0, 3.0, 4.0])],
    );
    let src = b5_program("    save_checkpoint(\"out.ckpt\", w)\n");

    let (code, plain, stderr) = run_in(&dir, "prog.mll", &src, &[]);
    assert_eq!(code, 0, "plain stdout={plain:?} stderr={stderr:?}");
    let ckpt_plain = std::fs::read(dir.path("out.ckpt")).expect("đọc out.ckpt");

    let (code, elided, stderr) = run_in(&dir, "prog.mll", &src, &["--no-tensors"]);
    assert_eq!(code, 0, "elided stdout={elided:?} stderr={stderr:?}");
    let ckpt_elided = std::fs::read(dir.path("out.ckpt")).expect("đọc out.ckpt");

    for line in [
        "y = x @ w: [...]",
        "l = mean(y): [...]",
        "grad w: [...]",
        "param w: [...]",
    ] {
        assert!(
            elided.lines().any(|l| l == line),
            "thiếu {line:?}: {elided:?}"
        );
    }
    let prefix = "y = x @ w: [";
    assert!(
        plain.lines().any(|l| l
            .strip_prefix(prefix)
            .is_some_and(|rest| rest.starts_with(|c: char| c.is_ascii_digit() || c == '-'))),
        "dòng y không cờ phải có số sau `[`: {plain:?}"
    );

    let kept_plain = kept_lines(&plain);
    assert!(!kept_plain.is_empty(), "{plain:?}");
    assert_eq!(kept_plain, kept_lines(&elided), "{plain:?} {elided:?}");
    assert!(ckpt_plain == ckpt_elided, "hai out.ckpt khác byte");
}

#[test]
fn c3_no_tensors_keeps_decoded_tokens_and_elides_argmax_line() {
    // Decode NOREAD với --no-tensors: dòng argmax (không ngoặc vuông) rút gọn thành `...`, tokens giữ nguyên số.
    let dir = CaseDir::new("c3");
    write_ckpt(&dir, "rows.ckpt", &[f32_tensor("lg", &[1, 8], &LOGITS)]);
    let tok = dir.path("pA.tok");
    write_tok(&tok, &[0, 2]).expect("ghi prompt");
    let input = format!("prompt={}", tok.display());
    let (code, stdout, stderr) = run_in(
        &dir,
        "d.mll",
        NOREAD,
        &["--no-tensors", "--input", input.as_str()],
    );
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.lines().any(|l| l == "next = argmax(lg): ..."),
        "{stdout:?}"
    );
    assert!(stdout.lines().any(|l| l == "tokens: [6 6]"), "{stdout:?}");
}

#[test]
fn c4_unknown_flag_prints_usage_naming_no_tensors() {
    // `mll run --bogus`: thoát 2, usage nêu lệnh và cờ --no-tensors.
    let dir = CaseDir::new("c4");
    let (code, stdout, stderr) = run_in(&dir, "p.mll", TRAIN_PLAIN, &["--bogus"]);
    assert_eq!(code, 2, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stderr.contains("usage: mll run"), "{stderr:?}");
    assert!(stderr.contains("--no-tensors"), "{stderr:?}");
}

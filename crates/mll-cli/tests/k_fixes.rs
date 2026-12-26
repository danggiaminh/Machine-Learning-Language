//! Hồi quy K1–K5 của `mll run`.
//! K1: đầu vào copy không dùng lại sau khi nguồn bị ghi (bf16 làm tròn, f16 chính xác).
//! K2: AdamW f32 với beta gần 1 không sinh NaN.
//! K3: backward dense_attention với chiều rỗng không ICE.
//! K5: ngân sách gồm scratch của runner; vượt ngân sách báo R-0110 kèm
//! `(needs at least N bytes, budget M bytes)`.
//! Chạy binary thật qua `CARGO_BIN_EXE_mll`. Hai lane chọn bằng `MLL_KERNEL_PATH` (ref | fast).
//! Không dung sai trên văn bản: số in `{:.1}`, so chuỗi đúng từng dòng.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

/// Thư mục tạm riêng của một ca. Rơi khỏi phạm vi là xóa, nên không rò file.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("mll_cli_kfix_{pid}_{tag}_{n}"));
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

/// (mã thoát, stdout, stderr).
type Outcome = (i32, String, String);

/// Ghi `source` thành `name` trong thư mục ca rồi chạy `mll run [flags] <name>`
/// với các biến môi trường `env`. Cwd là thư mục ca: đường dẫn tương đối của
/// save/load phân giải theo thư mục chương trình, nên mỗi ca tự chứa.
fn run_in(
    dir: &CaseDir,
    name: &str,
    source: &str,
    flags: &[&str],
    env: &[(&str, &str)],
) -> Outcome {
    let program = dir.path(name);
    std::fs::write(&program, source).expect("ghi chương trình");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mll"));
    command
        .current_dir(&dir.0)
        .arg("run")
        .args(flags)
        .arg(&program);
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

/// Đầu thông báo R-0110 mà stderr phải chứa (ca K5).
const R0110_HEAD: &str =
    "R-0110: budget check failed: memory plan exceeds declared budget (needs at least ";

// Chương trình của từng ca. Chỗ ngân sách là `@BUDGET@`, thay bằng `.replace`.

/// K1 ca 1: `x = x @ w` ghi lại `x` dưới autocast bf16.
const K1_INPLACE_BF16: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: @BUDGET@
        autocast: "bf16"
    }
    a: f32[2, 2]
    w: f32[2, 2]
    x = a @ w
    x = x @ w
    y = x @ w
}
"#;

/// K1 ca 2: như ca 1 nhưng autocast f16 (đủ chính xác cho 435 và 634).
const K1_INPLACE_F16: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: @BUDGET@
        autocast: "f16"
    }
    a: f32[2, 2]
    w: f32[2, 2]
    x = a @ w
    x = x @ w
    y = x @ w
}
"#;

/// K1 ca 3: `x` được gán lại bằng `b + a` sau khi `d` đã đọc `x` cũ.
const K1_REDEFINED_BY_ADD: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: @BUDGET@
        autocast: "bf16"
    }
    a: f32[2, 2]
    b: f32[2, 2]
    x = a @ b
    d = x @ a
    x = b + a
    e = x @ b
    f = d + e
}
"#;

/// K1 ca 4: `x` được gán lại bằng `scale(b, 3)` sau khi `c` đã đọc `x = a + b`.
const K1_REDEFINED_BY_SCALE: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: @BUDGET@
        autocast: "bf16"
    }
    a: f32[2, 2]
    b: f32[2, 2]
    x = a + b
    c = x @ b
    x = scale(b, 3)
    d = x @ b
}
"#;

/// K1 ca 5 (đối chứng SSA): hai phép matmul dùng chung toán hạng `w`.
const K1_SSA_SHARED: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: @BUDGET@
        autocast: "bf16"
    }
    a: f32[2, 2]
    b: f32[2, 2]
    w: f32[2, 2]
    c = a @ w
    d = b @ w
}
"#;

/// K2 ca 6: AdamW f32, beta2 = 0.999999999, beta1 để mặc định, không autocast.
const K2_BETA2_NEAR_ONE: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
        beta2: 0.999999999
    }
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

/// K2 ca 7: như ca 6 nhưng beta1 = 0.999999999, beta2 để mặc định.
const K2_BETA1_NEAR_ONE: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
        beta1: 0.999999999
    }
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

/// K3 ca 8: backward dense_attention với D = 0; `@CAUSAL@` là `true` hoặc `false`.
const K3_DENSE_EMPTY: &str = r#"train TinyLM on Corpus {
    can_fail: true
    q: f32[3, 0]
    k: f32[3, 0]
    v: f32[3, 0]
    y = dense_attention(q, k, v, 0.5, @CAUSAL@)
    s = sum(y)
    backward(s)
}
"#;

/// K5 ca 9 và 10: `y = scale(a, 2)` không autocast; sàn scratch bằng 0.
const K5_SCALE: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: @BUDGET@
    }
    a: f32[2, 2]
    y = scale(a, 2)
}
"#;

/// K5 ca 11: matmul 128×96×80 dưới autocast bf16.
const K5_MATMUL_BF16: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: @BUDGET@
        autocast: "bf16"
    }
    a: f32[128, 96]
    b: f32[96, 80]
    c = a @ b
}
"#;

/// K5 ca 12: matmul 2×2 dưới autocast bf16.
const K5_SMALL_MATMUL_BF16: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: @BUDGET@
        autocast: "bf16"
    }
    a: f32[2, 2]
    w: f32[2, 2]
    x = a @ w
}
"#;

/// Chạy `program` (tên `prog.mll`) ở một lane, trong thư mục ca riêng `tag_lane`.
fn run_lane(tag: &str, lane: &str, program: &str) -> Outcome {
    let dir = CaseDir::new(&format!("{tag}_{lane}"));
    run_in(&dir, "prog.mll", program, &[], &[("MLL_KERNEL_PATH", lane)])
}

/// Chạy `program` không đặt `MLL_KERNEL_PATH` (lane mặc định) trong thư mục ca riêng.
fn run_no_env(tag: &str, program: &str) -> Outcome {
    let dir = CaseDir::new(tag);
    run_in(&dir, "prog.mll", program, &[], &[])
}

/// Khối K5 `template` với ngân sách `bytes` B, chạy ở một lane.
fn run_budget(tag: &str, lane: &str, template: &str, bytes: u64) -> Outcome {
    let program = template.replace("@BUDGET@", &format!("{bytes} B"));
    run_lane(tag, lane, &program)
}

/// Hai lane (ref, fast): mỗi lane thoát 0 và stdout chứa từng dòng trong `lines`.
fn expect_lines_both_lanes(tag: &str, program: &str, lines: &[&str]) {
    for lane in ["ref", "fast"] {
        let (code, stdout, stderr) = run_lane(tag, lane, program);
        assert_eq!(code, 0, "lane {lane}: exit phải 0; stderr: {stderr}");
        for &line in lines {
            assert!(
                stdout.contains(line),
                "lane {lane}: stdout thiếu dòng {line:?}; stdout: {stdout}"
            );
        }
    }
}

/// Hai lane (ref, fast) cho K2: thoát 0, stdout có `param w: [0.5 1.5; 2.5 3.5]`, không có NaN.
fn expect_adamw_near_one(tag: &str, program: &str) {
    for lane in ["ref", "fast"] {
        let (code, stdout, stderr) = run_lane(tag, lane, program);
        assert_eq!(code, 0, "lane {lane}: exit phải 0; stderr: {stderr}");
        assert!(
            stdout.contains("param w: [0.5 1.5; 2.5 3.5]"),
            "lane {lane}: thiếu `param w` đúng: {stdout}"
        );
        assert!(
            !stdout.contains("NaN"),
            "lane {lane}: stdout có NaN: {stdout}"
        );
    }
}

/// Kỳ vọng R-0110 của một lần chạy: exit 1, stdout rỗng, stderr có đầu thông báo.
/// Trả (N, M) đọc từ `(needs at least N bytes, budget M bytes)`.
fn expect_r0110(outcome: &Outcome, label: &str) -> (u64, u64) {
    let (code, stdout, stderr) = outcome;
    assert_eq!(*code, 1, "{label}: exit phải 1; stderr: {stderr}");
    assert!(stdout.is_empty(), "{label}: stdout phải rỗng: {stdout}");
    assert!(
        stderr.contains(R0110_HEAD),
        "{label}: thiếu R-0110 trong stderr: {stderr}"
    );
    needs_and_budget(stderr)
}

/// Đọc (N, M) từ `(needs at least N bytes, budget M bytes)` trong stderr; panic kèm stderr
/// nếu thiếu cụm nào.
fn needs_and_budget(stderr: &str) -> (u64, u64) {
    let from = stderr
        .find("(needs at least ")
        .unwrap_or_else(|| panic!("thiếu `(needs at least ` trong stderr: {stderr:?}"));
    let rest = &stderr[from + "(needs at least ".len()..];
    let (needs, rest) = rest
        .split_once(" bytes, budget ")
        .unwrap_or_else(|| panic!("thiếu ` bytes, budget ` trong stderr: {stderr:?}"));
    let (budget, _) = rest
        .split_once(" bytes)")
        .unwrap_or_else(|| panic!("thiếu ` bytes)` trong stderr: {stderr:?}"));
    let needs: u64 = needs
        .parse()
        .unwrap_or_else(|e| panic!("N không phải số nguyên ({e}): {stderr:?}"));
    let budget: u64 = budget
        .parse()
        .unwrap_or_else(|e| panic!("M không phải số nguyên ({e}): {stderr:?}"));
    (needs, budget)
}

// ---------------------------------------------------------------------------------------------
// K1: đầu vào copy không được dùng lại sau khi nguồn bị ghi.
// ---------------------------------------------------------------------------------------------

#[test]
fn k1_inplace_matmul_bf16() {
    let src = K1_INPLACE_BF16.replace("@BUDGET@", "1 GiB");
    expect_lines_both_lanes(
        "k1_inplace_bf16",
        &src,
        &[
            "x = a @ w: [7.0 10.0; 15.0 22.0]",
            "x = x @ w: [37.0 54.0; 81.0 118.0]",
            "y = x @ w: [199.0 290.0; 436.0 632.0]",
        ],
    );
}

#[test]
fn k1_inplace_matmul_f16_exact() {
    let src = K1_INPLACE_F16.replace("@BUDGET@", "1 GiB");
    expect_lines_both_lanes(
        "k1_inplace_f16",
        &src,
        &["y = x @ w: [199.0 290.0; 435.0 634.0]"],
    );
}

#[test]
fn k1_redefined_by_add() {
    let src = K1_REDEFINED_BY_ADD.replace("@BUDGET@", "1 GiB");
    expect_lines_both_lanes(
        "k1_redefined_add",
        &src,
        &[
            "x = a @ b: [7.0 10.0; 15.0 22.0]",
            "d = x @ a: [37.0 54.0; 81.0 118.0]",
            "x = b + a: [2.0 4.0; 6.0 8.0]",
            "e = x @ b: [14.0 20.0; 30.0 44.0]",
            "f = d + e: [51.0 74.0; 111.0 162.0]",
        ],
    );
}

#[test]
fn k1_redefined_by_scale() {
    let src = K1_REDEFINED_BY_SCALE.replace("@BUDGET@", "1 GiB");
    expect_lines_both_lanes(
        "k1_redefined_scale",
        &src,
        &[
            "c = x @ b: [14.0 20.0; 30.0 44.0]",
            "d = x @ b: [21.0 30.0; 45.0 66.0]",
        ],
    );
}

#[test]
fn k1_ssa_shared_operand_control() {
    let src = K1_SSA_SHARED.replace("@BUDGET@", "1 GiB");
    expect_lines_both_lanes(
        "k1_ssa_shared",
        &src,
        &[
            "c = a @ w: [7.0 10.0; 15.0 22.0]",
            "d = b @ w: [7.0 10.0; 15.0 22.0]",
        ],
    );
}

// ---------------------------------------------------------------------------------------------
// K2: AdamW f32 với beta gần 1.
// ---------------------------------------------------------------------------------------------

#[test]
fn k2_beta2_near_one() {
    expect_adamw_near_one("k2_beta2", K2_BETA2_NEAR_ONE);
}

#[test]
fn k2_beta1_near_one() {
    expect_adamw_near_one("k2_beta1", K2_BETA1_NEAR_ONE);
}

// ---------------------------------------------------------------------------------------------
// K3: backward dense_attention với chiều rỗng.
// ---------------------------------------------------------------------------------------------

#[test]
fn k3_dense_attention_backward_empty_dim() {
    for causal in ["true", "false"] {
        let src = K3_DENSE_EMPTY.replace("@CAUSAL@", causal);
        for lane in ["ref", "fast"] {
            let tag = format!("k3_{causal}");
            let (code, stdout, stderr) = run_lane(&tag, lane, &src);
            assert_eq!(
                code, 0,
                "causal={causal} lane {lane}: exit phải 0; stderr: {stderr}"
            );
            assert!(
                !stderr.contains("ICE-"),
                "causal={causal} lane {lane}: ICE trong stderr: {stderr}"
            );
            for want in ["grad q: [", "grad k: [", "grad v: ["] {
                assert!(
                    stdout.contains(want),
                    "causal={causal} lane {lane}: thiếu `{want}` trong stdout: {stdout}"
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// K5: ngân sách gồm scratch của runner (R-0110 và sàn bằng 0).
// ---------------------------------------------------------------------------------------------

#[test]
fn k5_r0110_message_has_needed_and_budget() {
    let src = K5_SCALE.replace("@BUDGET@", "1 B");
    let outcome = run_no_env("k5_msg", &src);
    let (needed, budget) = expect_r0110(&outcome, "không env, 1 B");
    assert!(needed > 1, "N = {needed} phải lớn hơn ngân sách 1 B");
    assert_eq!(budget, 1, "budget báo về phải là 1");
}

#[test]
fn k5_zero_floor_runs_at_exact_budget() {
    for lane in ["ref", "fast"] {
        let tag = format!("k5_floor_{lane}");
        let first = run_budget(&tag, lane, K5_SCALE, 1);
        let (n, budget) = expect_r0110(&first, &format!("lane {lane}, 1 B"));
        assert_eq!(budget, 1, "lane {lane}: lần 1 phải báo budget 1");
        assert!(n > 1, "lane {lane}: N = {n} phải lớn hơn 1");
        let (code, stdout, stderr) = run_budget(&tag, lane, K5_SCALE, n);
        assert_eq!(code, 0, "lane {lane}: N B phải thoát 0; stderr: {stderr}");
        assert!(
            stdout.contains("[2.0 4.0; 6.0 8.0]"),
            "lane {lane}: N B thiếu kết quả scale: {stdout}"
        );
        let short = run_budget(&tag, lane, K5_SCALE, n - 1);
        let got = expect_r0110(&short, &format!("lane {lane}, (N-1) B"));
        assert_eq!(got, (n, n - 1), "lane {lane}: (N-1) B phải báo (N, N-1)");
    }
}

#[test]
fn k5_autocast_scratch_counted_at_prepare() {
    for lane in ["ref", "fast"] {
        let tag = format!("k5_ac_{lane}");
        let first = run_budget(&tag, lane, K5_MATMUL_BF16, 1);
        let (n1, budget1) = expect_r0110(&first, &format!("lane {lane}, 1 B"));
        assert_eq!(budget1, 1, "lane {lane}: lần 1 phải báo budget 1");
        let second = run_budget(&tag, lane, K5_MATMUL_BF16, n1);
        let (n2, budget2) = expect_r0110(&second, &format!("lane {lane}, N1 B"));
        assert_eq!(budget2, n1, "lane {lane}: lần 2 phải báo budget N1");
        assert!(
            n2 >= n1 + 20480,
            "lane {lane}: N2 = {n2} phải ≥ N1 + 20480 (N1 = {n1})"
        );
        let (code, stdout, stderr) = run_budget(&tag, lane, K5_MATMUL_BF16, n2);
        assert_eq!(code, 0, "lane {lane}: N2 B phải thoát 0; stderr: {stderr}");
        assert!(
            stdout.contains("c = a @ b: ["),
            "lane {lane}: thiếu dòng matmul: {stdout}"
        );
        let short = run_budget(&tag, lane, K5_MATMUL_BF16, n2 - 1);
        let got = expect_r0110(&short, &format!("lane {lane}, (N2-1) B"));
        assert_eq!(
            got,
            (n2, n2 - 1),
            "lane {lane}: (N2-1) B phải báo (N2, N2-1)"
        );
    }
}

#[test]
fn k5_autocast_scratch_small_matmul() {
    for lane in ["ref", "fast"] {
        let tag = format!("k5_small_{lane}");
        let first = run_budget(&tag, lane, K5_SMALL_MATMUL_BF16, 1);
        let (n1, budget1) = expect_r0110(&first, &format!("lane {lane}, 1 B"));
        assert_eq!(budget1, 1, "lane {lane}: lần 1 phải báo budget 1");
        let second = run_budget(&tag, lane, K5_SMALL_MATMUL_BF16, n1);
        let (n2, budget2) = expect_r0110(&second, &format!("lane {lane}, N1 B"));
        assert_eq!(budget2, n1, "lane {lane}: lần 2 phải báo budget N1");
        assert!(
            n2 >= n1 + 64,
            "lane {lane}: N2 = {n2} phải ≥ N1 + 64 (N1 = {n1})"
        );
        let (code, stdout, stderr) = run_budget(&tag, lane, K5_SMALL_MATMUL_BF16, n2);
        assert_eq!(code, 0, "lane {lane}: N2 B phải thoát 0; stderr: {stderr}");
        assert!(
            stdout.contains("x = a @ w: [7.0 10.0; 15.0 22.0]"),
            "lane {lane}: thiếu kết quả matmul: {stdout}"
        );
    }
}

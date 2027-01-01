//! Kiểm thử hành vi driver: cú pháp, init, dataset, checkpoint, decode và siêu tham số.
//! Chạy binary `mll` thật qua `CARGO_BIN_EXE_mll`.
//! Kỳ vọng là phép tính tay (ghi ở đầu từng ca).
//! So sánh: loss in `{:?}`, tensor in một chữ số thập phân, nên so chuỗi đúng từng ký tự.
//! Dung sai duy nhất: ca uniform (|v| <= 0.5 trên số đã làm tròn, cộng 1e-9 cho phép parse).
//! Ca checkpoint so byte file.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, read_checkpoint, write_checkpoint};
use mll_core::data::write_tok;
use mll_core::dtype::DType;

/// (mã thoát, stdout, stderr).
type Outcome = (i32, String, String);

/// Khối memory và optimizer AdamW (lr 0.5, weight_decay 0.0) dùng chung.
const ADAMW_BLOCK: &str = "    memory: TrainMemory {\n        budget: 1 GiB\n    }\n    optimizer: AdamW {\n        lr: 0.5\n        weight_decay: 0.0\n    }\n";

/// Dataset tok: `x.tok` nằm cùng thư mục chương trình (đường dẫn tương đối).
const TOK_DATASET: &str = "dataset D {\n    source: \"x.tok\"\n    format: \"tok\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n}\n";

/// Thư mục tạm riêng của một ca. Rơi khỏi phạm vi là xóa, nên không rò file.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "mll_cli_fixes1224_{}_{tag}_{n}",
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

/// Ghi `source` thành `name` trong thư mục ca rồi chạy `mll run [flags] <name>`.
/// Cwd là thư mục ca, nên đường dẫn tương đối của save/load và `source` phân giải ở đó.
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

/// Khối `train T on <data>`. `opt` thêm memory 1 GiB và AdamW (lr 0.5, wd 0.0).
fn train_block(data: &str, opt: bool, body: &str) -> String {
    let mut s = format!("train T on {data} {{\n    can_fail: true\n");
    if opt {
        s.push_str(ADAMW_BLOCK);
    }
    s.push_str(body);
    s.push_str("}\n");
    s
}

/// Phần sau `prefix` của dòng đầu tiên bắt đầu bằng `prefix`.
fn after<'a>(stdout: &'a str, prefix: &str) -> &'a str {
    let line = stdout
        .lines()
        .find(|line| line.starts_with(prefix))
        .unwrap_or_else(|| panic!("thiếu dòng {prefix:?}: {stdout:?}"));
    &line[prefix.len()..]
}

/// Loss của bước `k` (`step k: loss = ...`), bỏ ngoặc vuông bao scalar nếu có.
fn loss(stdout: &str, k: u32) -> &str {
    after(stdout, &format!("step {k}: loss = "))
        .trim_start_matches('[')
        .trim_end_matches(']')
}

/// Chuỗi tensor của dòng `param <name>: ...`, nguyên văn.
fn param<'a>(stdout: &'a str, name: &str) -> &'a str {
    after(stdout, &format!("param {name}: "))
}

/// Các số thực trong chuỗi tensor `[a b; c d]`.
fn floats(text: &str) -> Vec<f64> {
    text.split(|c: char| c == '[' || c == ']' || c == ';' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<f64>().expect("số thực"))
        .collect()
}

/// Các số nguyên trong chuỗi `[3, 4, 5]`.
fn ints(text: &str) -> Vec<i64> {
    text.split(|c: char| !(c.is_ascii_digit() || c == '-'))
        .filter(|t| !t.is_empty())
        .map(|t| t.parse::<i64>().expect("số nguyên"))
        .collect()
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

fn write_ckpt(dir: &CaseDir, name: &str, tensors: &[CheckpointTensor]) {
    write_checkpoint(&dir.path(name), tensors).expect("ghi checkpoint");
}

fn read_ckpt(dir: &CaseDir, name: &str) -> Vec<CheckpointTensor> {
    read_checkpoint(&dir.path(name)).expect("đọc checkpoint")
}

/// Giá trị i64 0-D của tensor `name` trong checkpoint (optim.step và optim.step.<tên>).
fn scalar_i64(tensors: &[CheckpointTensor], name: &str) -> i64 {
    let t = tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name}"));
    let bytes: [u8; 8] = t.data.as_slice().try_into().expect("i64 đúng 8 byte");
    i64::from_le_bytes(bytes)
}

/// Chương trình train không optimizer: `w: f32[8, 8]` khởi tạo bằng `decl`, in `copy(w)`.
fn snapshot_program(decl: &str) -> String {
    train_block(
        "C",
        false,
        &format!("    w: f32[8, 8] = {decl}\n    y = copy(w)\n"),
    )
}

// ---------------------------------------------------------------------------
// Ca 1: lỗi cú pháp có vị trí và mã U-0102.
// ---------------------------------------------------------------------------

#[test]
fn parse_error_reports_line_column_and_u0102() {
    // Dòng 3 `a: f32[2, 2` thiếu `]`. Kỳ vọng từ "parse error at line L,
    // column C (byte B)" và mã U-0102. Exit 1, không in stdout.
    let dir = CaseDir::new("parse");
    let src = "train T on C {\n    can_fail: true\n    a: f32[2, 2\n}\n";
    let (code, stdout, stderr) = run_in(&dir, "p.mll", src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("parse error at line 3, column"),
        "{stderr:?}"
    );
    assert!(stderr.contains("U-0102"), "{stderr:?}");
    assert!(stderr.contains("  span: 3:"), "{stderr:?}");
}

// ---------------------------------------------------------------------------
// Ca 2: loss in {:?} (dạng ngắn nhất).
// ---------------------------------------------------------------------------

#[test]
fn loss_is_printed_as_shortest_debug_form_for_ten() {
    // w mặc định là [[1,2],[3,4]] (điền chỉ số phẳng + 1), nên
    // s = sum(w) = 10 và dòng loss là "10.0" (Debug của f32, không phải "10").
    let dir = CaseDir::new("loss_ten");
    let src = train_block(
        "C",
        true,
        "    w: f32[2, 2]\n    s = sum(w)\n    backward(s)\n",
    );
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(loss(&stdout, 1), "10.0", "{stdout:?}");
}

#[test]
fn loss_is_printed_as_shortest_debug_form_for_small_value() {
    // w = ones() (một phần tử 1), sc = 0.0002 * w, s = sum(sc) = 0.0002.
    // Lr 0.0 nên w không đổi. Debug f32 ngắn nhất là "0.0002".
    let dir = CaseDir::new("loss_small");
    let src = "train T on C {\n    can_fail: true\n    optimizer: AdamW {\n        lr: 0.0\n    }\n    w: f32[1, 1] = ones()\n    sc = scale(w, 0.0002)\n    s = sum(sc)\n    backward(s)\n}\n";
    let (code, stdout, stderr) = run_in(&dir, "p.mll", src, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(loss(&stdout, 1), "0.0002", "{stdout:?}");
}

// ---------------------------------------------------------------------------
// Ca 3: step riêng theo tham số, nạp một phần và nạp không tên.
// ---------------------------------------------------------------------------

#[test]
fn per_parameter_step_count_survives_partial_load_and_nameless_resume() {
    // pa2: w1 chạy 2 bước (silu), lưu (w1) nên t(w1)=2.
    // pB: nạp (w1), thêm w2 (không có state, t(w2)=0). Một bước: t(w1)=3, t(w2)=1.
    //     Hệ quả: b.bin có optim.step=3 và optim.step.w2=1.
    //     Dòng param w2 của pB phải bằng pC (w2 một mình, một bước, cùng loss silu(w2)):
    //     w2 bắt đầu từ t=0 nên bước đầu đúng như chạy từ đầu.
    // pE: nạp không tên b.bin rồi thêm một bước; t(w2)=2 nên e.bin có optim.step.w2=2 và
    //     optim.step=4. Dòng param w2 bằng pC2 (w2 một mình, hai bước).
    let dir = CaseDir::new("per_param_t");
    let pa2 = train_block(
        "C",
        true,
        "    epochs: 2\n    w1: f32[2, 2]\n    a1 = silu(w1)\n    s = sum(a1)\n    backward(s)\n    save_checkpoint(\"a.bin\", w1)\n",
    );
    let (c, o, e) = run_in(&dir, "pa2.mll", &pa2, &[], &[]);
    assert_eq!(c, 0, "pa2 stdout={o:?} stderr={e:?}");

    let pb = train_block(
        "C",
        true,
        "    w1: f32[2, 2]\n    w2: f32[2, 2] = ones()\n    load_checkpoint(\"a.bin\", w1)\n    a1 = silu(w1)\n    a2 = silu(w2)\n    p = a1 + a2\n    s = sum(p)\n    backward(s)\n    save_checkpoint(\"b.bin\", w1, w2)\n",
    );
    let (c, o_b, e) = run_in(&dir, "pB.mll", &pb, &[], &[]);
    assert_eq!(c, 0, "pB stdout={o_b:?} stderr={e:?}");
    let b = read_ckpt(&dir, "b.bin");
    assert_eq!(scalar_i64(&b, "optim.step"), 3, "t(w1)=3 là max");
    assert_eq!(scalar_i64(&b, "optim.step.w2"), 1, "t(w2)=1 riêng");

    let pc = train_block(
        "C",
        true,
        "    w2: f32[2, 2] = ones()\n    a2 = silu(w2)\n    s = sum(a2)\n    backward(s)\n",
    );
    let (c, o_c, e) = run_in(&dir, "pC.mll", &pc, &[], &[]);
    assert_eq!(c, 0, "pC stdout={o_c:?} stderr={e:?}");
    assert_eq!(
        param(&o_b, "w2"),
        param(&o_c, "w2"),
        "w2 trong pB phải bằng pC (bước đầu từ t=0)"
    );

    let pe = train_block(
        "C",
        true,
        "    w1: f32[2, 2]\n    w2: f32[2, 2]\n    load_checkpoint(\"b.bin\")\n    a1 = silu(w1)\n    a2 = silu(w2)\n    p = a1 + a2\n    s = sum(p)\n    backward(s)\n    save_checkpoint(\"e.bin\", w1, w2)\n",
    );
    let (c, o_e, e) = run_in(&dir, "pE.mll", &pe, &[], &[]);
    assert_eq!(c, 0, "pE stdout={o_e:?} stderr={e:?}");
    let ee = read_ckpt(&dir, "e.bin");
    assert_eq!(
        scalar_i64(&ee, "optim.step.w2"),
        2,
        "t(w2) khôi phục 1 rồi +1"
    );
    assert_eq!(scalar_i64(&ee, "optim.step"), 4, "t(w1)=3 +1");

    let pc2 = train_block(
        "C",
        true,
        "    epochs: 2\n    w2: f32[2, 2] = ones()\n    a2 = silu(w2)\n    s = sum(a2)\n    backward(s)\n",
    );
    let (c, o_c2, e) = run_in(&dir, "pC2.mll", &pc2, &[], &[]);
    assert_eq!(c, 0, "pC2 stdout={o_c2:?} stderr={e:?}");
    assert_eq!(
        param(&o_e, "w2"),
        param(&o_c2, "w2"),
        "w2 sau nạp không tên và một bước phải bằng hai bước liền"
    );
}

// ---------------------------------------------------------------------------
// Ca 4: loss_scale và unscale grad của tensor không phải tham số.
// ---------------------------------------------------------------------------

#[test]
fn loss_scale_with_optimizer_prints_unscaled_grads_of_intermediates() {
    // h = copy(w), p = h + w, s = sum(p): dL/dh = 1, dL/dw = 1 (qua p) + 1 (qua h) = 2.
    // Với loss_scale 1024 và optimizer, grad h in giá trị đã unscale: 1.0 và 2.0 cho w.
    let dir = CaseDir::new("ls_opt");
    let src = "train T on C {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        loss_scale: 1024.0\n    }\n    optimizer: AdamW {\n        lr: 0.5\n        weight_decay: 0.0\n    }\n    w: f32[2, 2]\n    h = copy(w)\n    p = h + w\n    s = sum(p)\n    backward(s)\n}\n";
    let (code, stdout, stderr) = run_in(&dir, "ls.mll", src, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("grad h: [1.0 1.0; 1.0 1.0]"), "{stdout:?}");
    assert!(stdout.contains("grad w: [2.0 2.0; 2.0 2.0]"), "{stdout:?}");
}

// ---------------------------------------------------------------------------
// Ca 5: khởi tạo trọng số. Thống kê normal chỉ kiểm bằng nhau/khác nhau.
// ---------------------------------------------------------------------------

#[test]
fn ones_and_zeros_initializers_give_exact_values() {
    // ones(): sum = 4 (loss "4.0"); grad 1 và AdamW lr 0.5 đưa mỗi ô về 1 - 0.5 = 0.5.
    // zeros(): loss "0.0"; mỗi ô về 0 - 0.5 = -0.5.
    let dir = CaseDir::new("ones_zeros");
    let ones = train_block(
        "C",
        true,
        "    w: f32[2, 2] = ones()\n    s = sum(w)\n    backward(s)\n",
    );
    let (c, o, e) = run_in(&dir, "o.mll", &ones, &[], &[]);
    assert_eq!(c, 0, "stdout={o:?} stderr={e:?}");
    assert_eq!(loss(&o, 1), "4.0", "{o:?}");
    assert_eq!(param(&o, "w"), "[0.5 0.5; 0.5 0.5]", "{o:?}");

    let zeros = train_block(
        "C",
        true,
        "    w: f32[2, 2] = zeros()\n    s = sum(w)\n    backward(s)\n",
    );
    let (c, o, e) = run_in(&dir, "z.mll", &zeros, &[], &[]);
    assert_eq!(c, 0, "stdout={o:?} stderr={e:?}");
    assert_eq!(loss(&o, 1), "0.0", "{o:?}");
    assert_eq!(param(&o, "w"), "[-0.5 -0.5; -0.5 -0.5]", "{o:?}");
}

#[test]
fn normal_initializer_repeats_bytes_and_changes_with_seed() {
    // Hai lần cùng (std, seed) ra stdout trùng byte; seed 8 khác seed 7. Dùng std 1.0
    // vì std 0.02 làm tròn một chữ số ra toàn 0.0 nên không phân biệt được seed.
    let dir = CaseDir::new("normal");
    let p7 = snapshot_program("normal(1.0, 7)");
    let (c1, o1, e1) = run_in(&dir, "n1.mll", &p7, &[], &[]);
    let (c2, o2, e2) = run_in(&dir, "n2.mll", &p7, &[], &[]);
    assert_eq!(c1, 0, "stdout={o1:?} stderr={e1:?}");
    assert_eq!(c2, 0, "stdout={o2:?} stderr={e2:?}");
    assert_eq!(o1, o2, "cùng (std, seed) phải trùng byte");
    let p8 = snapshot_program("normal(1.0, 8)");
    let (c3, o3, e3) = run_in(&dir, "n3.mll", &p8, &[], &[]);
    assert_eq!(c3, 0, "stdout={o3:?} stderr={e3:?}");
    assert_ne!(
        after(&o1, "y = copy(w): "),
        after(&o3, "y = copy(w): "),
        "seed khác phải cho kết quả khác"
    );
}

#[test]
fn uniform_initializer_stays_within_limit() {
    // uniform(0.5, 1) cho [-0.5, 0.5). Số in làm tròn một chữ số, nên kiểm
    // |v| <= 0.5 (làm tròn 0.4999… ra 0.5 vẫn nằm trong cận). Có 64 phần tử.
    let dir = CaseDir::new("uniform");
    let src = snapshot_program("uniform(0.5, 1)");
    let (c, o, e) = run_in(&dir, "u.mll", &src, &[], &[]);
    assert_eq!(c, 0, "stdout={o:?} stderr={e:?}");
    let vals = floats(after(&o, "y = copy(w): "));
    assert_eq!(vals.len(), 64, "{o:?}");
    assert!(vals.iter().all(|v| v.abs() <= 0.5 + 1e-9), "{vals:?}");
    assert!(vals.iter().any(|v| v.abs() > 0.0), "{vals:?}");
}

#[test]
fn loaded_checkpoint_wins_over_initializer() {
    // Checkpoint nạp vẫn thắng: ones() bị ghi đè bởi c.ckpt = [[2,3],[4,5]].
    let dir = CaseDir::new("ckpt_wins");
    write_ckpt(
        &dir,
        "c.ckpt",
        &[f32_tensor("w", &[2, 2], &[2.0, 3.0, 4.0, 5.0])],
    );
    let src = train_block(
        "C",
        false,
        "    w: f32[2, 2] = ones()\n    load_checkpoint(\"c.ckpt\", w)\n    y = copy(w)\n",
    );
    let (c, o, e) = run_in(&dir, "l.mll", &src, &[], &[]);
    assert_eq!(c, 0, "stdout={o:?} stderr={e:?}");
    assert_eq!(after(&o, "y = copy(w): "), "[2.0 3.0; 4.0 5.0]", "{o:?}");
}

#[test]
fn initializer_argument_errors_are_u0206() {
    // Đối số sai ra U-0206, exit 1, stdout rỗng. Thông điệp mẫu lấy từ
    // driver (một đoạn đặc trưng mỗi ca; zeros(1) chỉ kiểm mã).
    let dir = CaseDir::new("init_err");
    let cases: [(&str, &str); 5] = [
        ("    w: f32[2, 2] = normal(-1, 1)\n", "needs `std`"),
        ("    w: f32[2, 2] = normal(0.02, 1.5)\n", "needs `seed`"),
        ("    w: f32[2, 2] = normal(0.02)\n", "exactly 2 arguments"),
        ("    w: f32[2, 2] = zeros(1)\n", ""),
        ("    idx: i32[2, 2] = zeros()\n", "floating-point tensor"),
    ];
    for (body, fragment) in cases {
        let src = train_block("C", false, body);
        let (code, stdout, stderr) = run_in(&dir, "bad.mll", &src, &[], &[]);
        assert_eq!(code, 1, "{body:?} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "{body:?} {stdout:?}");
        assert!(stderr.contains("U-0206"), "{body:?} {stderr:?}");
        if !fragment.is_empty() {
            assert!(stderr.contains(fragment), "{body:?} {stderr:?}");
        }
    }
}

#[test]
fn initializer_expression_is_still_not_lowered() {
    // Init khác (literal) giữ lỗi cũ "initializer expressions on tensor fields are
    // not lowered yet". (Biểu thức a + b bị cổng vùng nhớ chối trước bằng U-0301, như bản cũ.)
    let dir = CaseDir::new("init_expr");
    let src = train_block("C", false, "    w: f32[2, 2] = 1.0\n");
    let (code, stdout, stderr) = run_in(&dir, "e.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("initializer expressions on tensor fields are not lowered yet"),
        "{stderr:?}"
    );
}

// ---------------------------------------------------------------------------
// Ca 6: dữ liệu tok nhiều khối.
// ---------------------------------------------------------------------------

/// Thân train trên D: input/target i64[1, 4], w f32[10, 1] nạp từ emb.ckpt (w[v] = v).
const TOK_BODY_LOADED: &str = "    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[10, 1]\n    load_checkpoint(\"emb.ckpt\", w)\n    e = embedding(input, w)\n    tg = embedding(target, w)\n    s = sum(e)\n    backward(s)\n";

/// Thân không nạp, w = ones(): kiểm lỗi dữ liệu và lowering (không cần giá trị).
const TOK_BODY_ONES: &str = "    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[10, 1] = ones()\n    e = embedding(input, w)\n    tg = embedding(target, w)\n    s = sum(e)\n";

/// Dataset tok với cận `seq <= bound` trên input và target.
fn tok_dataset(bound: u32) -> String {
    format!(
        "dataset D {{\n    source: \"x.tok\"\n    format: \"tok\"\n    input: i64[seq <= {bound}]\n    target: i64[seq <= {bound}]\n}}\n"
    )
}

/// Dataset (TOK_DATASET) và khối train trên D.
fn tok_program(optimizer: bool, body: &str) -> String {
    format!("{TOK_DATASET}{}", train_block("D", optimizer, body))
}

#[test]
fn tok_multi_batch_runs_each_block_in_turn() {
    // tokens 1..9 (9 token), input/target [1,4] nên W = 8/4 = 2 khối.
    // Bước 1 dùng khối 0: input [1,2,3,4], loss = 1+2+3+4 = 10.0.
    // Bước 2 dùng khối 1: input [5,6,7,8], loss = 5+6+7+8 = 26.0 (bước 1 chỉ đổi hàng 1..4).
    // Snapshot tg của bước cuối là khối 1: target [6,7,8,9] -> [6.0 7.0 8.0 9.0].
    let dir = CaseDir::new("tok_w2");
    let tokens: Vec<i64> = (1..=9).collect();
    write_tok(&dir.path("x.tok"), &tokens).expect("ghi tok");
    let emb: Vec<f32> = (0..10).map(|v| v as f32).collect();
    write_ckpt(&dir, "emb.ckpt", &[f32_tensor("w", &[10, 1], &emb)]);
    let src = tok_program(true, TOK_BODY_LOADED);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("input sample: tok loader (x.tok, 9 tokens, 2 batches)"),
        "{stdout:?}"
    );
    assert_eq!(loss(&stdout, 1), "10.0", "{stdout:?}");
    assert_eq!(loss(&stdout, 2), "26.0", "{stdout:?}");
    assert!(!stdout.contains("step 3:"), "{stdout:?}");
    assert!(
        stdout.contains("tg = embedding(target, w): [6.0 7.0 8.0 9.0]"),
        "{stdout:?}"
    );
}

#[test]
fn tok_token_count_not_a_whole_number_of_batches_is_d0401() {
    // 8 token cho tokens-1 = 7, không bằng W·numel(input) = W·4.
    let dir = CaseDir::new("tok_bad_count");
    let tokens: Vec<i64> = (1..=8).collect();
    write_tok(&dir.path("x.tok"), &tokens).expect("ghi tok");
    let src = tok_program(false, TOK_BODY_ONES);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("D-0401"), "{stderr:?}");
    assert!(stderr.contains("numel 4 != tokens-1 (7)"), "{stderr:?}");
}

#[test]
fn tok_several_batches_without_optimizer_is_n0043() {
    // W > 1 không có optimizer bị chối, không tự chọn khối 0.
    let dir = CaseDir::new("tok_noopt");
    let tokens: Vec<i64> = (1..=9).collect();
    write_tok(&dir.path("x.tok"), &tokens).expect("ghi tok");
    let src = tok_program(false, TOK_BODY_ONES);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    assert!(
        stderr.contains("more than one batch needs `optimizer:`"),
        "{stderr:?}"
    );
}

#[test]
fn tok_input_and_target_shapes_must_match_is_u0203() {
    // input [1, 4] và target [4] khác shape -> U-0203 (W = 1, 5 token).
    let dir = CaseDir::new("tok_shape");
    let tokens: Vec<i64> = (1..=5).collect();
    write_tok(&dir.path("x.tok"), &tokens).expect("ghi tok");
    let body = "    input: i64[1, 4]\n    target: i64[4]\n    w: f32[10, 1] = ones()\n    e = embedding(input, w)\n    s = sum(e)\n";
    let src = tok_program(false, body);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert!(stderr.contains("must have the same shape"), "{stderr:?}");
}

#[test]
fn tok_seq_bound_applies_to_row_length_not_total_size() {
    // Cận seq <= 2 áp cho độ dài một hàng (cols của [2, 2] là 2).
    // 5 token cho tokens-1 = 4 = 1·numel: W = 1, chạy được (trước đây D-0401).
    let dir = CaseDir::new("tok_bound");
    let tokens: Vec<i64> = (1..=5).collect();
    write_tok(&dir.path("x.tok"), &tokens).expect("ghi tok");
    let body = "    input: i64[2, 2]\n    target: i64[2, 2]\n    w: f32[10, 1] = ones()\n    e = embedding(input, w)\n    tg = embedding(target, w)\n    s = sum(e)\n";
    let src = format!("{}{}", tok_dataset(2), train_block("D", false, body));
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("e = embedding(input, w): [1.0 1.0; 1.0 1.0]"),
        "{stdout:?}"
    );
}

#[test]
fn tok_single_token_is_d0401_needs_at_least_two() {
    // Một token không có cặp input/target -> D-0401.
    let dir = CaseDir::new("tok_one");
    let tokens: &[i64] = &[7];
    write_tok(&dir.path("x.tok"), tokens).expect("ghi tok");
    let src = tok_program(false, TOK_BODY_ONES);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("D-0401"), "{stderr:?}");
    assert!(stderr.contains("needs at least 2"), "{stderr:?}");
}

// ---------------------------------------------------------------------------
// Ca 7: resume trùng bit, W = 1 và W = 3 (ca 7). So dòng param từng ký tự
// và byte checkpoint của hai đường chạy.
// ---------------------------------------------------------------------------

#[test]
fn resume_w1_three_then_two_epochs_matches_five_epochs_bit_for_bit() {
    // a3: 3 epoch rồi lưu không tên (có optimizer state). b: nạp có tên (w), 2 epoch.
    // c5: 5 epoch từ đầu. Phải trùng dòng param và trùng byte b.ckpt / c.ckpt.
    let dir = CaseDir::new("resume_w1");
    let head = "    w: f32[2, 2]\n    a = silu(w)\n    s = sum(a)\n    backward(s)\n";
    let a3 = train_block(
        "C",
        true,
        &format!("    epochs: 3\n{head}    save_checkpoint(\"a3.ckpt\")\n"),
    );
    let (c, o, e) = run_in(&dir, "a3.mll", &a3, &[], &[]);
    assert_eq!(c, 0, "stdout={o:?} stderr={e:?}");
    let b = train_block(
        "C",
        true,
        "    epochs: 2\n    w: f32[2, 2]\n    load_checkpoint(\"a3.ckpt\", w)\n    a = silu(w)\n    s = sum(a)\n    backward(s)\n    save_checkpoint(\"b.ckpt\", w)\n",
    );
    let (c, o_b, e) = run_in(&dir, "b.mll", &b, &[], &[]);
    assert_eq!(c, 0, "stdout={o_b:?} stderr={e:?}");
    let c5 = train_block(
        "C",
        true,
        &format!("    epochs: 5\n{head}    save_checkpoint(\"c.ckpt\", w)\n"),
    );
    let (c, o_c, e) = run_in(&dir, "c5.mll", &c5, &[], &[]);
    assert_eq!(c, 0, "stdout={o_c:?} stderr={e:?}");
    assert_eq!(
        param(&o_b, "w"),
        param(&o_c, "w"),
        "dòng param phải trùng từng ký tự"
    );
    let bytes_b = std::fs::read(dir.path("b.ckpt")).expect("đọc b.ckpt");
    let bytes_c = std::fs::read(dir.path("c.ckpt")).expect("đọc c.ckpt");
    assert!(!bytes_c.is_empty(), "checkpoint 5 epoch rỗng");
    assert!(bytes_b == bytes_c, "2 + 3 epoch khác 5 epoch theo byte");
}

#[test]
fn resume_w3_one_epoch_then_one_matches_two_epochs_bit_for_bit() {
    // Tok 13 token: W = 12/4 = 3 khối. a: 1 epoch rồi lưu không tên (t = 3).
    // b: nạp có tên (w) rồi 1 epoch: bước k bắt đầu từ s = 3, nên khối 0, 1, 2 như c.
    // c: 2 epoch từ đầu (6 bước, khối 0,1,2,0,1,2). Phải trùng param và byte.
    let dir = CaseDir::new("resume_w3");
    let tokens: Vec<i64> = (0..13).collect();
    write_tok(&dir.path("x.tok"), &tokens).expect("ghi tok");
    let body = |extra: &str, tail: &str| {
        format!(
            "    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[13, 1]\n{extra}    e = embedding(input, w)\n    a = silu(e)\n    s = sum(a)\n    backward(s)\n{tail}"
        )
    };
    let a = tok_program(true, &body("", "    save_checkpoint(\"a.ckpt\")\n"));
    let (c, o, e) = run_in(&dir, "a.mll", &a, &[], &[]);
    assert_eq!(c, 0, "stdout={o:?} stderr={e:?}");
    let b = tok_program(
        true,
        &body(
            "    load_checkpoint(\"a.ckpt\", w)\n",
            "    save_checkpoint(\"b.ckpt\", w)\n",
        ),
    );
    let (c, o_b, e) = run_in(&dir, "b.mll", &b, &[], &[]);
    assert_eq!(c, 0, "stdout={o_b:?} stderr={e:?}");
    let c2 = format!(
        "{TOK_DATASET}{}",
        train_block(
            "D",
            true,
            &format!(
                "    epochs: 2\n{}",
                body("", "    save_checkpoint(\"c.ckpt\", w)\n")
            ),
        )
    );
    let (c, o_c, e) = run_in(&dir, "c.mll", &c2, &[], &[]);
    assert_eq!(c, 0, "stdout={o_c:?} stderr={e:?}");
    assert!(
        o_c.contains("input sample: tok loader (x.tok, 13 tokens, 3 batches)"),
        "{o_c:?}"
    );
    assert_eq!(
        param(&o_b, "w"),
        param(&o_c, "w"),
        "dòng param phải trùng từng ký tự"
    );
    let bytes_b = std::fs::read(dir.path("b.ckpt")).expect("đọc b.ckpt");
    let bytes_c = std::fs::read(dir.path("c.ckpt")).expect("đọc c.ckpt");
    assert!(bytes_b == bytes_c, "1 + 1 epoch khác 2 epoch theo byte");
}

// ---------------------------------------------------------------------------
// Ca 8: dataset và load_checkpoint.
// ---------------------------------------------------------------------------

#[test]
fn dataset_program_may_load_a_named_tensor_the_dataset_does_not_fill() {
    // 5 token (W = 1). w nạp có tên từ m.ckpt (w[v] = v); tensor không do dataset điền nên chạy.
    let dir = CaseDir::new("ds_ckpt_ok");
    let tokens: Vec<i64> = (1..=5).collect();
    write_tok(&dir.path("x.tok"), &tokens).expect("ghi tok");
    let emb: Vec<f32> = (0..10).map(|v| v as f32).collect();
    write_ckpt(&dir, "m.ckpt", &[f32_tensor("w", &[10, 1], &emb)]);
    let body = "    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[10, 1]\n    load_checkpoint(\"m.ckpt\", w)\n    e = embedding(input, w)\n    s = sum(e)\n    backward(s)\n";
    let src = tok_program(false, body);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("checkpoint loaded (m.ckpt,"), "{stdout:?}");
}

#[test]
fn dataset_filled_tensor_cannot_be_named_in_load_checkpoint() {
    // load_checkpoint("m.ckpt", input) bị chối vì dataset điền `input`.
    let dir = CaseDir::new("ds_ckpt_input");
    let tokens: Vec<i64> = (1..=5).collect();
    write_tok(&dir.path("x.tok"), &tokens).expect("ghi tok");
    let emb: Vec<f32> = (0..10).map(|v| v as f32).collect();
    write_ckpt(&dir, "m.ckpt", &[f32_tensor("w", &[10, 1], &emb)]);
    let body = "    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[10, 1]\n    load_checkpoint(\"m.ckpt\", input)\n    e = embedding(input, w)\n";
    let src = tok_program(false, body);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    assert!(
        stderr.contains("which the referenced tok dataset fills"),
        "{stderr:?}"
    );
}

#[test]
fn dataset_nameless_checkpoint_load_is_still_rejected_with_hint() {
    // Dạng không tên vẫn bị chối; thông điệp gợi ý liệt kê tên.
    let dir = CaseDir::new("ds_ckpt_noname");
    let tokens: Vec<i64> = (1..=5).collect();
    write_tok(&dir.path("x.tok"), &tokens).expect("ghi tok");
    let emb: Vec<f32> = (0..10).map(|v| v as f32).collect();
    write_ckpt(&dir, "m.ckpt", &[f32_tensor("w", &[10, 1], &emb)]);
    let body = "    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[10, 1]\n    load_checkpoint(\"m.ckpt\")\n    e = embedding(input, w)\n";
    let src = tok_program(false, body);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("list the tensors to load instead"),
        "{stderr:?}"
    );
}

// ---------------------------------------------------------------------------
// Ca 9: field `batch` bị từ chối ở cả dataset và khối train.
// ---------------------------------------------------------------------------

#[test]
fn dataset_batch_field_is_not_supported_by_tok_loader() {
    // Dataset được tham chiếu có `batch: 8`: tok loader chỉ đọc source/format/input/target.
    let dir = CaseDir::new("ds_batch");
    let tokens: Vec<i64> = (1..=5).collect();
    write_tok(&dir.path("x.tok"), &tokens).expect("ghi tok");
    let dataset = "dataset D {\n    source: \"x.tok\"\n    format: \"tok\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n    batch: 8\n}\n";
    let body = "    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[10, 1] = ones()\n    e = embedding(input, w)\n";
    let src = format!("{dataset}{}", train_block("D", false, body));
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    assert!(
        stderr.contains("field `batch` is not supported by the tok loader"),
        "{stderr:?}"
    );
}

#[test]
fn train_batch_field_without_tensor_type_is_not_lowered() {
    // Field cấu hình lạ `batch: 8` trong khối train (không có kiểu tensor) -> N-0043.
    let dir = CaseDir::new("train_batch");
    let src = train_block(
        "C",
        false,
        "    batch: 8\n    w: f32[2, 2] = ones()\n    s = sum(w)\n",
    );
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    assert!(
        stderr.contains("field `batch` without a declared tensor type"),
        "{stderr:?}"
    );
}

// ---------------------------------------------------------------------------
// Ca 10: decode, cổng input và s.last.
// ---------------------------------------------------------------------------

/// Logits hằng L của mô hình lược: argmax duy nhất ở chỉ số 6 (như decode.rs).
const LOGITS: [f32; 8] = [0.5, 0.25, 0.75, 0.125, 0.625, 0.375, 0.875, 0.0];

/// Chương trình không đọc s.last: argmax(lg) với lg = L cho hai token 6, 6.
const NOREAD: &str = "infer M {\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    lg: f32[1, 8]\n    load_checkpoint(\"rows.ckpt\", lg)\n    sequence s from prompt {\n        repeat 2 times {\n            next = argmax(lg)\n            tokens.append(keep next)\n        }\n    }\n}\n";

/// wte = I (8x8), w_out hoán vị vòng t -> t+1 mod 8 (như decode.rs chain_weights).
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

#[test]
fn decode_input_flag_without_s_last_read_warns_and_runs() {
    // --input prompt=... mà không op nào đọc s.last: chạy như không có --input, cảnh báo ở
    // stderr. Hai lần chạy cho cùng hai token 6, 6 (argmax của L).
    let dir = CaseDir::new("dec_noread");
    write_ckpt(&dir, "rows.ckpt", &[f32_tensor("lg", &[1, 8], &LOGITS)]);
    let tok = dir.path("pA.tok");
    write_tok(&tok, &[0, 2]).expect("ghi prompt");
    let input = format!("prompt={}", tok.display());
    let (code, stdout, stderr) = run_in(&dir, "d.mll", NOREAD, &["--input", input.as_str()], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(ints(after(&stdout, "tokens: ")), vec![6, 6], "{stdout:?}");
    assert!(stderr.contains("warning: --input prompt"), "{stderr:?}");
    assert!(stderr.contains("no operation reads `s.last`"), "{stderr:?}");

    let (code, stdout, stderr) = run_in(&dir, "d.mll", NOREAD, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(!stderr.contains("warning"), "{stderr:?}");
    assert_eq!(ints(after(&stdout, "tokens: ")), vec![6, 6], "{stdout:?}");
}

#[test]
fn decode_body_reading_prompt_port_directly_is_rejected() {
    // x = embedding(prompt, wte) đọc cổng input trực tiếp, vòng lặp
    // không ghi prompt vào đó nên bị chối (exit 1). seq <= 1 để embedding không bị kiểm
    // "flattened embedding" chối trước.
    let dir = CaseDir::new("dec_direct");
    write_ckpt(&dir, "chain.ckpt", &chain_tensors());
    let tok = dir.path("pA.tok");
    write_tok(&tok, &[0]).expect("ghi prompt");
    let input = format!("prompt={}", tok.display());
    let src = "infer M {\n    can_fail: true\n    input prompt: i64[seq <= 1]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, 8]\n    w_out: f32[8, 8]\n    load_checkpoint(\"chain.ckpt\", wte, w_out)\n    sequence s from prompt {\n        repeat 4 times {\n            x = embedding(prompt, wte)\n            logits = x @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n        }\n    }\n}\n";
    let (code, stdout, stderr) = run_in(&dir, "d.mll", src, &["--input", input.as_str()], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("reads input port `prompt` directly"),
        "{stderr:?}"
    );
}

// ---------------------------------------------------------------------------
// Ca 11: schema f32.
// ---------------------------------------------------------------------------

#[test]
fn lr_nonzero_but_below_f32_range_is_u0206() {
    // lr = 1e-51 khác 0 nhưng làm tròn về 0.0 f32 -> U-0206.
    let dir = CaseDir::new("lr_tiny");
    let tiny = format!("0.{}1", "0".repeat(50));
    let src = format!(
        "train T on C {{\n    can_fail: true\n    memory: TrainMemory {{\n        budget: 1 GiB\n    }}\n    optimizer: AdamW {{\n        lr: {tiny}\n        weight_decay: 0.0\n    }}\n    w: f32[2, 2]\n    s = sum(w)\n    backward(s)\n}}\n"
    );
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0206"), "{stderr:?}");
    assert!(stderr.contains("too small for f32"), "{stderr:?}");
    assert!(stderr.contains("field `lr` of `AdamW`"), "{stderr:?}");
}

#[test]
fn lr_literal_underflowing_f64_is_u0102_float_too_small() {
    // Thập phân có chữ số khác 0 mà đọc thành 0.0 f64 bị bộ tách từ từ chối
    // (FloatUnderflow, in U-0102). Ca 50 số 0 ở trên vẫn U-0206 vì f64 còn khác 0.
    let dir = CaseDir::new("lr_underflow");
    let tiny = format!("0.{}1", "0".repeat(400));
    let src = format!(
        "train T on C {{\n    can_fail: true\n    memory: TrainMemory {{\n        budget: 1 GiB\n    }}\n    optimizer: AdamW {{\n        lr: {tiny}\n        weight_decay: 0.0\n    }}\n    w: f32[2, 2]\n    s = sum(w)\n    backward(s)\n}}\n"
    );
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0102"), "{stderr:?}");
    assert!(stderr.contains("float literal is too small"), "{stderr:?}");
}

#[test]
fn loss_scale_nonzero_but_below_f32_range_is_u0206() {
    // loss_scale tương tự lr, cũng là field f32 của memory.
    let dir = CaseDir::new("ls_tiny");
    let tiny = format!("0.{}1", "0".repeat(50));
    let src = format!(
        "train T on C {{\n    can_fail: true\n    memory: TrainMemory {{\n        budget: 1 GiB\n        loss_scale: {tiny}\n    }}\n    optimizer: AdamW {{\n        lr: 0.5\n        weight_decay: 0.0\n    }}\n    w: f32[2, 2]\n    s = sum(w)\n    backward(s)\n}}\n"
    );
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0206"), "{stderr:?}");
    assert!(stderr.contains("too small for f32"), "{stderr:?}");
}

#[test]
fn beta2_close_to_one_is_still_accepted_by_schema() {
    // beta2 = 0.999999999 vẫn được nhận (không bị U-0206). Chỉ kiểm
    // chấp nhận và dòng loss bước 1 (10.0 từ w mặc định). Không kiểm exit code vì f32 làm
    // tròn beta2 thành 1.0 nên giá trị cập nhật có thể suy biến.
    let dir = CaseDir::new("beta2");
    let src = "train T on C {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n    }\n    optimizer: AdamW {\n        lr: 0.5\n        beta2: 0.999999999\n        weight_decay: 0.0\n    }\n    w: f32[2, 2]\n    s = sum(w)\n    backward(s)\n}\n";
    let (_code, stdout, stderr) = run_in(&dir, "p.mll", src, &[], &[]);
    assert!(!stderr.contains("U-0206"), "{stderr:?}");
    assert_eq!(loss(&stdout, 1), "10.0", "{stdout:?} {stderr:?}");
}

// ---------------------------------------------------------------------------
// Ca 12: checkpoint tensor 1-D và nạp không tên.
// ---------------------------------------------------------------------------

#[test]
fn one_dimensional_index_checkpoint_saves_and_loads() {
    // idx i64[4] là chỉ số embedding (tensor 1-D có slot nhờ op dùng). Save (idx) rồi load (idx).
    let dir = CaseDir::new("ckpt_1d");
    let save = train_block(
        "C",
        false,
        "    idx: i64[4]\n    w: f32[8, 1] = ones()\n    e = embedding(idx, w)\n    save_checkpoint(\"c\", idx)\n",
    );
    let (code, stdout, stderr) = run_in(&dir, "save.mll", &save, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let load = train_block(
        "C",
        false,
        "    idx: i64[4]\n    w: f32[8, 1] = ones()\n    load_checkpoint(\"c\", idx)\n    e = embedding(idx, w)\n",
    );
    let (code, stdout, stderr) = run_in(&dir, "load.mll", &load, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
}

#[test]
fn nameless_load_skips_computed_tensors_missing_from_file() {
    // File chỉ có a. Chương trình tính y = scale(a, 2) (không có trong file): nạp không tên
    // bỏ qua y và chỉ nạp 1 tensor (a).
    let dir = CaseDir::new("ckpt_skip");
    let save = train_block(
        "C",
        false,
        "    a: f32[2, 2]\n    y0 = copy(a)\n    save_checkpoint(\"only_a.ckpt\", a)\n",
    );
    let (code, stdout, stderr) = run_in(&dir, "save.mll", &save, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let load = train_block(
        "C",
        false,
        "    a: f32[2, 2]\n    y = scale(a, 2)\n    load_checkpoint(\"only_a.ckpt\")\n",
    );
    let (code, stdout, stderr) = run_in(&dir, "load.mll", &load, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("checkpoint loaded (only_a.ckpt, 1 tensors)"),
        "{stdout:?}"
    );
}

#[test]
fn nameless_load_missing_read_tensor_is_d0406() {
    // File chỉ có y. Chương trình đọc a trước khi ghi (scale(a, 2)) mà a không có trong file
    // -> D-0406 (thiếu tensor).
    let dir = CaseDir::new("ckpt_missing_a");
    let save = train_block(
        "C",
        false,
        "    a: f32[2, 2]\n    y = scale(a, 2)\n    save_checkpoint(\"only_y.ckpt\", y)\n",
    );
    let (code, stdout, stderr) = run_in(&dir, "save.mll", &save, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let load = train_block(
        "C",
        false,
        "    a: f32[2, 2]\n    y = scale(a, 2)\n    load_checkpoint(\"only_y.ckpt\")\n",
    );
    let (code, stdout, stderr) = run_in(&dir, "load.mll", &load, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("D-0406"), "{stderr:?}");
    assert!(stderr.contains("missing"), "{stderr:?}");
}

#[test]
fn checkpoint_with_duplicate_tensor_names_is_rejected_on_read() {
    // write_checkpoint chối tên trùng, nên file trùng tên chỉ đến từ công cụ khác: ghi hai
    // tensor `a` và `b` rồi đổi tên `b` trong file thành `a`.
    let dir = CaseDir::new("dup_names");
    let path = dir.path("d.ckpt");
    write_checkpoint(
        &path,
        &[
            f32_tensor("a", &[1, 1], &[1.0]),
            f32_tensor("b", &[1, 1], &[2.0]),
        ],
    )
    .expect("ghi checkpoint");
    let mut bytes = std::fs::read(&path).expect("đọc file");
    let second = bytes
        .windows(3)
        .position(|w| w == [1, 0, b'b'])
        .expect("tên tensor b");
    bytes[second + 2] = b'a';
    std::fs::write(&path, &bytes).expect("ghi file");
    let err = mll_core::checkpoint::read_checkpoint(&path).expect_err("phải chối tên trùng");
    assert_eq!(
        err.kind(),
        mll_core::checkpoint::CheckpointErrorKind::DuplicateName,
        "{err}"
    );
}

/// Tensor được nạp lấy giá trị của file (kể cả khi khai initializer); tensor không nạp
/// giữ initializer hay mẫu 1, 2, 3... và chỉ chúng bị cảnh báo.
#[test]
fn loaded_tensors_take_the_file_and_the_others_keep_their_fill() {
    let dir = CaseDir::new("load_and_fill");
    let file_a = [100.0f32, 200.0, 300.0, 400.0, 500.0, 600.0];
    let file_c = [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
    write_ckpt(
        &dir,
        "m.ckpt",
        &[
            f32_tensor("a", &[2, 3], &file_a),
            f32_tensor("c", &[2, 3], &file_c),
        ],
    );
    let only_b = train_block(
        "C",
        false,
        "    a: f32[2, 3] = zeros()\n    b: f32[2, 3] = uniform(1.0, 4)\n    s = a + b\n",
    );
    let (code, stdout, stderr) = run_in(&dir, "b.mll", &only_b, &[], &[]);
    assert_eq!(code, 0, "{stderr}");
    let b = floats(after(&stdout, "s = a + b: "));
    assert!(b.iter().any(|&v| v != 0.0), "{stdout}");
    let body = "    a: f32[2, 3] = normal(1.0, 3)\n    b: f32[2, 3] = uniform(1.0, 4)\n    c: f32[2, 3]\n    d: f32[2, 3]\n    load_checkpoint(\"m.ckpt\", a, c)\n    s = a + b\n    t = c + d\n";
    let src = train_block("C", false, body);
    let (code, stdout, stderr) = run_in(&dir, "p.mll", &src, &[], &[]);
    assert_eq!(code, 0, "{stderr}");
    let s = floats(after(&stdout, "s = a + b: "));
    for i in 0..6 {
        let want = f64::from(file_a[i]) + b[i];
        assert!((s[i] - want).abs() < 0.11, "{i}: {s:?} {b:?}");
    }
    assert_eq!(
        floats(after(&stdout, "t = c + d: ")),
        [11.0, 22.0, 33.0, 44.0, 55.0, 66.0]
    );
    assert!(stderr.contains("input tensor(s) d;"), "{stderr}");
}

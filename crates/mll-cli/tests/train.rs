//! Kiểm thử `mll run` cho huấn luyện nhiều bước.
//! Phạm vi: AdamW và Adam qua một và nhiều bước, `epochs`, `loss_scale`, bỏ bước
//! khi grad không hữu hạn, tensor không được cập nhật, các từ chối (N-0043,
//! U-0206, R-0110), checkpoint (danh sách tên, D-0406, tiếp tục huấn luyện) và
//! `--inject-fault update-error`. Chạy binary thật qua `CARGO_BIN_EXE_mll`.
//!
//! Kỳ vọng tính tay. Với `s = sum(w)` grad bằng 1 ở mọi ô, nên ở t = 1 Adam đưa
//! mỗi ô đi đúng `lr` (eps không đáng kể so với |g| = 1):
//!   p' = p - lr·wd·p - lr·g/(|g| + eps) = p·(1 - lr·wd) - lr.
//! Đầu vào do driver điền: f32 điền chỉ số phẳng + 1, nên w: f32[2, 2] là
//! [[1,2],[3,4]]. Số in `{:.1}`. Dòng loss của scalar có thể in trong ngoặc
//! vuông như snapshot; `loss_of` bỏ ngoặc đó rồi so đúng văn bản.
//! Không dung sai trên văn bản. Dung sai 1e-5 tuyệt đối chỉ dùng cho f32 đọc lại
//! từ checkpoint. Mỗi ca có thư mục tạm riêng, xóa khi kết thúc kể cả khi lỗi.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::read_checkpoint;

/// Thư mục tạm riêng của một ca. Rơi khỏi phạm vi là xóa, nên không rò file.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("mll_cli_train_{pid}_{tag}_{n}"));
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

#[cfg(feature = "fault-injection")]
fn assert_release_order(text: &str) {
    let scratch = text.find("release scratch").expect("trace scratch");
    let step = text.find("release step").expect("trace step");
    let request = text.find("release request").expect("trace request");
    let session = text.find("release session").expect("trace session");
    assert!(
        scratch < step && step < request && request < session,
        "thứ tự giải phóng sai: {text:?}"
    );
}

/// Văn bản sau `step <k>: loss = ` của dòng loss bước k, bỏ ngoặc vuông bao scalar.
fn loss_of(stdout: &str, k: u32) -> &str {
    let prefix = format!("step {k}: loss = ");
    let line = stdout
        .lines()
        .find(|line| line.starts_with(prefix.as_str()))
        .unwrap_or_else(|| panic!("thiếu dòng loss của bước {k}: {stdout:?}"));
    line[prefix.len()..]
        .trim_start_matches('[')
        .trim_end_matches(']')
}

// Một tham số w: f32[2, 2] = [[1,2],[3,4]], loss s = sum(w), grad 1 ở mọi ô.

const ADAMW_SUM: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

const ADAMW_DECAY: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.2
    }
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

const ADAM_SUM: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: Adam {
        lr: 0.5
    }
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

const ADAM_WD_01: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: Adam {
        lr: 0.5
        weight_decay: 0.1
    }
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

const EPOCHS3: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    epochs: 3
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

const EPOCHS2: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    epochs: 2
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

const EPOCHS1: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    epochs: 1
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

const EPOCHS0: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    epochs: 0
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

const OPT_NO_BACKWARD: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    w: f32[2, 2]
    s = sum(w)
}
"#;

const NOOPT_SUM: &str = r#"train TinyLM on Corpus {
    can_fail: true
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

const NOOPT_SUM_EPOCHS1: &str = r#"train TinyLM on Corpus {
    can_fail: true
    epochs: 1
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

const NOOPT_SUM_EPOCHS2: &str = r#"train TinyLM on Corpus {
    can_fail: true
    epochs: 2
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

const INFER_OPT: &str = r#"infer TinyLM {
    can_fail: true
    optimizer: AdamW {
        lr: 0.5
    }
    a: f32[2, 2]
    y = scale(a, 2.0)
}
"#;

const INFER_PLAIN: &str = r#"infer TinyLM {
    can_fail: true
    a: f32[2, 2]
    y = scale(a, 2.0)
}
"#;

// Không có tham số: idx là i32, cast sang f32 không có grad.
const NO_PARAM: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    idx: i32[2, 2]
    e = cast(idx, f32)
    s = sum(e)
    backward(s)
}
"#;

// Đối chứng của NO_PARAM: thêm w vào đường tới loss.
const NO_PARAM_CONTROL: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    idx: i32[2, 2]
    w: f32[2, 2]
    e = cast(idx, f32)
    p = e + w
    s = sum(p)
    backward(s)
}
"#;

const LOSS_SCALE_1024: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        loss_scale: 1024.0
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    w: f32[2, 2]
    s = sum(w)
    backward(s)
}
"#;

// z = w - w = 0, nên q = w / z = inf và grad không hữu hạn. loss_scale 2.0 đưa
// grad qua đường unscale, nơi có cờ found_inf.
const NONFINITE: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        loss_scale: 2.0
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    w: f32[2, 2]
    z = w - w
    q = w / z
    s = sum(q)
    backward(s)
}
"#;

// Đối chứng của NONFINITE: z = w + w không có số 0 ở mẫu.
const NONFINITE_CONTROL: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        loss_scale: 2.0
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    w: f32[2, 2]
    z = w + w
    q = w / z
    s = sum(q)
    backward(s)
}
"#;

// Chỉ grad của w (khai báo đầu) không hữu hạn; grad của v (khai báo cuối) là 1.
const NONFINITE_FIRST: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        loss_scale: 2.0
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    w: f32[2, 2]
    v: f32[2, 2]
    z = w - w
    q = w / z
    r = q + v
    s = sum(r)
    backward(s)
}
"#;

// Đối chứng của NONFINITE_FIRST: mọi grad hữu hạn.
const NONFINITE_FIRST_CONTROL: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
        loss_scale: 2.0
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    w: f32[2, 2]
    v: f32[2, 2]
    z = w + w
    q = w / z
    r = q + v
    s = sum(r)
    backward(s)
}
"#;

// Dataset tok: input = tok[..4], target = tok[1..]. Chỉ input đi vào loss; idx là
// i32; u chỉ được đọc bởi silu ngoài đường tới loss nên không nhận grad.
const IDX_TOK: &str = r#"dataset CorpusDS {
    source: "ids.tok"
    format: "tok"
    input: i64[seq <= 16]
    target: i64[seq <= 16]
}
train TinyLM on CorpusDS {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    input: i64[1, 4]
    target: i64[1, 4]
    idx: i32[2, 2]
    u: f32[2, 2]
    w: f32[32, 2]
    e = embedding(idx, w)
    k = silu(u)
    y = embedding(input, w)
    y2 = embedding(target, w)
    s = sum(y)
    backward(s)
}
"#;

// w 512x512 là 1 MiB. Step (w, l) cộng grad w ≈ 2 MiB; m và v thêm 2 MiB.
const BUDGET_OPT: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 3 MiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    w: f32[512, 512]
    s = sum(w)
    backward(s)
}
"#;

const BUDGET_NOOPT: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 3 MiB
    }
    w: f32[512, 512]
    s = sum(w)
    backward(s)
}
"#;

// Hai tham số w, v đều vào đồ thị; checkpoint chỉ chọn w.
const CKPT_SAVE_EPOCHS2: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    epochs: 2
    w: f32[2, 2]
    v: f32[2, 2]
    p = w + v
    s = sum(p)
    backward(s)
    save_checkpoint("only_w.ckpt", w)
}
"#;

const CKPT_SAVE_EPOCHS1: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    epochs: 1
    w: f32[2, 2]
    v: f32[2, 2]
    p = w + v
    s = sum(p)
    backward(s)
    save_checkpoint("only_w.ckpt", w)
}
"#;

const INFER_LOAD_W: &str = r#"infer TinyLM {
    can_fail: true
    w: f32[2, 2]
    load_checkpoint("only_w.ckpt", w)
    z = copy(w)
}
"#;

const INFER_LOAD_V: &str = r#"infer TinyLM {
    can_fail: true
    v: f32[2, 2]
    load_checkpoint("only_w.ckpt", v)
    z = copy(v)
}
"#;

// Không danh sách: đúng chương trình của ca checkpoint trong run.rs (ba tensor được lưu).
const N69_SAVE: &str = r#"train TinyLM on Corpus {
    can_fail: true
    a: f32[2, 2]
    y = scale(a, 2)
    z = copy(y)
    save_checkpoint("all.ckpt")
}
"#;

const N69_LOAD: &str = r#"train TinyLM on Corpus {
    can_fail: true
    a: f32[2, 2]
    y: f32[2, 2]
    z = copy(y)
    load_checkpoint("all.ckpt")
}
"#;

// Gradient phụ thuộc w (silu), nên m, v và t đều có ảnh hưởng.
const RESUME_SAVE2: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    epochs: 2
    w: f32[2, 2]
    a = silu(w)
    s = sum(a)
    backward(s)
    save_checkpoint("c2.ckpt", w)
}
"#;

const RESUME_LOAD3: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    epochs: 3
    w: f32[2, 2]
    load_checkpoint("c2.ckpt", w)
    a = silu(w)
    s = sum(a)
    backward(s)
    save_checkpoint("c23.ckpt", w)
}
"#;

const RESUME_SAVE5: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    epochs: 5
    w: f32[2, 2]
    a = silu(w)
    s = sum(a)
    backward(s)
    save_checkpoint("c5.ckpt", w)
}
"#;

#[cfg(feature = "fault-injection")]
const FAULT_TWO_PARAMS: &str = r#"train TinyLM on Corpus {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.5
        weight_decay: 0.0
    }
    w1: f32[2, 2]
    w2: f32[2, 2]
    p = w1 + w2
    s = sum(p)
    backward(s)
    save_checkpoint("fault.ckpt", w1, w2)
}
"#;

#[test]
fn adamw_one_step_without_decay_moves_each_weight_by_lr() {
    // t = 1, g = 1: p' = p - 0.5. Loss trước bước: sum([[1,2],[3,4]]) = 10.
    let dir = CaseDir::new("adamw_wd0");
    let (code, stdout, stderr) = run_in(&dir, "p.mll", ADAMW_SUM, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(loss_of(&stdout, 1), "10.0", "{stdout:?}");
    assert!(stdout.contains("grad w: [1.0 1.0; 1.0 1.0]"), "{stdout:?}");
    assert!(stdout.contains("param w: [0.5 1.5; 2.5 3.5]"), "{stdout:?}");
}

#[test]
fn adamw_one_step_with_decay_shows_decay_at_one_decimal() {
    // lr·wd = 0.1: p' = 0.9p - 0.5 = [0.4 1.3; 2.2 3.1]. Các giá trị cách mốc x.x5
    // ít nhất 0.05 nên làm tròn {:.1} không mơ hồ.
    let dir = CaseDir::new("adamw_wd02");
    let (code, stdout, stderr) = run_in(&dir, "p.mll", ADAMW_DECAY, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("param w: [0.4 1.3; 2.2 3.1]"), "{stdout:?}");
}

#[test]
fn adam_one_step_without_decay_matches_adamw_without_decay() {
    let dir = CaseDir::new("adam_wd0");
    let (code, stdout, stderr) = run_in(&dir, "p.mll", ADAM_SUM, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("param w: [0.5 1.5; 2.5 3.5]"), "{stdout:?}");
}

#[test]
fn adam_with_nonzero_weight_decay_is_u0206_and_zero_decay_runs() {
    let dir = CaseDir::new("adam_wd01");
    let (code, stdout, stderr) = run_in(&dir, "bad.mll", ADAM_WD_01, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0206"), "{stderr:?}");
    let (ok, ok_out, ok_err) = run_in(&dir, "ok.mll", ADAM_SUM, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:?} stderr={ok_err:?}");
    assert!(ok_out.contains("param w: [0.5 1.5; 2.5 3.5]"), "{ok_out:?}");
}

#[test]
fn epochs_three_prints_three_steps_with_decreasing_loss() {
    // Mỗi bước giảm mỗi ô 0.5, bốn ô: loss 10, 8, 6. Sau ba bước w = w0 - 1.5.
    let dir = CaseDir::new("epochs3");
    let (code, stdout, stderr) = run_in(&dir, "p.mll", EPOCHS3, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert_eq!(loss_of(&stdout, 1), "10.0", "{stdout:?}");
    assert_eq!(loss_of(&stdout, 2), "8.0", "{stdout:?}");
    assert_eq!(loss_of(&stdout, 3), "6.0", "{stdout:?}");
    assert!(!stdout.contains("step 4:"), "{stdout:?}");
    assert!(stdout.contains("grad w: [1.0 1.0; 1.0 1.0]"), "{stdout:?}");
    assert!(
        stdout.contains("param w: [-0.5 0.5; 1.5 2.5]"),
        "{stdout:?}"
    );
}

#[test]
fn epochs_one_is_byte_identical_to_omitted_epochs_with_optimizer() {
    let dir = CaseDir::new("epochs1_opt");
    let (c0, o0, e0) = run_in(&dir, "plain.mll", ADAMW_SUM, &[], &[]);
    assert_eq!(c0, 0, "stdout={o0:?} stderr={e0:?}");
    let (c1, o1, e1) = run_in(&dir, "one.mll", EPOCHS1, &[], &[]);
    assert_eq!(c1, 0, "stdout={o1:?} stderr={e1:?}");
    assert_eq!(o1, o0);
    assert_eq!(loss_of(&o0, 1), "10.0", "{o0:?}");
}

#[test]
fn epochs_one_is_byte_identical_to_omitted_epochs_without_optimizer() {
    let dir = CaseDir::new("epochs1_noopt");
    let (c0, o0, e0) = run_in(&dir, "plain.mll", NOOPT_SUM, &[], &[]);
    assert_eq!(c0, 0, "stdout={o0:?} stderr={e0:?}");
    let (c1, o1, e1) = run_in(&dir, "one.mll", NOOPT_SUM_EPOCHS1, &[], &[]);
    assert_eq!(c1, 0, "stdout={o1:?} stderr={e1:?}");
    assert_eq!(o1, o0);
}

#[test]
fn epochs_two_without_optimizer_is_n0043_and_with_optimizer_runs() {
    let dir = CaseDir::new("epochs2");
    let (code, stdout, stderr) = run_in(&dir, "bad.mll", NOOPT_SUM_EPOCHS2, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    let (ok, ok_out, ok_err) = run_in(&dir, "ok.mll", EPOCHS2, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:?} stderr={ok_err:?}");
    assert_eq!(loss_of(&ok_out, 2), "8.0", "{ok_out:?}");
    assert!(ok_out.contains("param w: [0.0 1.0; 2.0 3.0]"), "{ok_out:?}");
}

#[test]
fn epochs_zero_is_rejected_before_run_and_epochs_one_runs() {
    // Mã cho epochs: 0 không được đặc tả nên chỉ kiểm: bị từ chối, không có stdout,
    // chẩn đoán nêu tên field.
    let dir = CaseDir::new("epochs0");
    let (code, stdout, stderr) = run_in(&dir, "bad.mll", EPOCHS0, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("epochs"), "{stderr:?}");
    let (ok, ok_out, ok_err) = run_in(&dir, "ok.mll", EPOCHS1, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:?} stderr={ok_err:?}");
}

#[test]
fn optimizer_without_backward_is_n0043_and_with_backward_runs() {
    let dir = CaseDir::new("opt_nobackward");
    let (code, stdout, stderr) = run_in(&dir, "bad.mll", OPT_NO_BACKWARD, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    let (ok, ok_out, ok_err) = run_in(&dir, "ok.mll", ADAMW_SUM, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:?} stderr={ok_err:?}");
}

#[test]
fn optimizer_in_infer_is_u0206_and_plain_infer_runs() {
    let dir = CaseDir::new("opt_infer");
    let (code, stdout, stderr) = run_in(&dir, "bad.mll", INFER_OPT, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0206"), "{stderr:?}");
    let (ok, ok_out, ok_err) = run_in(&dir, "ok.mll", INFER_PLAIN, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:?} stderr={ok_err:?}");
    assert!(ok_out.contains("[2.0 4.0; 6.0 8.0]"), "{ok_out:?}");
}

#[test]
fn optimizer_without_parameters_is_n0043_and_with_a_weight_runs() {
    let dir = CaseDir::new("opt_noparam");
    let (code, stdout, stderr) = run_in(&dir, "bad.mll", NO_PARAM, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    let (ok, ok_out, ok_err) = run_in(&dir, "ok.mll", NO_PARAM_CONTROL, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:?} stderr={ok_err:?}");
    assert!(ok_out.contains("param w: [0.5 1.5; 2.5 3.5]"), "{ok_out:?}");
}

#[test]
fn loss_scale_1024_leaves_the_whole_stdout_identical() {
    // Adam gần bất biến theo tỉ lệ grad đều, nên dòng param không chứng minh
    // unscale. Bằng chứng là toàn bộ stdout trùng và dòng grad (đã unscale).
    let dir = CaseDir::new("loss_scale");
    let (c0, o0, e0) = run_in(&dir, "plain.mll", ADAMW_SUM, &[], &[]);
    assert_eq!(c0, 0, "stdout={o0:?} stderr={e0:?}");
    let (c1, o1, e1) = run_in(&dir, "scaled.mll", LOSS_SCALE_1024, &[], &[]);
    assert_eq!(c1, 0, "stdout={o1:?} stderr={e1:?}");
    assert_eq!(o1, o0);
    assert!(o1.contains("grad w: [1.0 1.0; 1.0 1.0]"), "{o1:?}");
}

#[test]
fn non_finite_gradients_skip_the_update_and_keep_the_params() {
    let dir = CaseDir::new("nonfinite");
    let (code, stdout, stderr) = run_in(&dir, "p.mll", NONFINITE, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("step 1: update skipped: non-finite gradients"),
        "{stdout:?}"
    );
    assert!(stdout.contains("param w: [1.0 2.0; 3.0 4.0]"), "{stdout:?}");
    let (ok, ok_out, ok_err) = run_in(&dir, "ok.mll", NONFINITE_CONTROL, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:?} stderr={ok_err:?}");
    assert!(!ok_out.contains("update skipped"), "{ok_out:?}");
}

#[test]
fn a_finite_last_gradient_does_not_hide_a_non_finite_first_one() {
    // Cờ không hữu hạn phải gộp qua mọi tham số, không lấy của tham số cuối.
    let dir = CaseDir::new("nonfinite_first");
    let (code, stdout, stderr) = run_in(&dir, "p.mll", NONFINITE_FIRST, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    for line in [
        "grad v: [1.0 1.0; 1.0 1.0]",
        "step 1: update skipped: non-finite gradients",
        "param w: [1.0 2.0; 3.0 4.0]",
        "param v: [1.0 2.0; 3.0 4.0]",
    ] {
        assert!(stdout.contains(line), "thiếu {line:?}: {stdout:?}");
    }
    let (ok, ok_out, ok_err) = run_in(&dir, "ok.mll", NONFINITE_FIRST_CONTROL, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:?} stderr={ok_err:?}");
    assert!(!ok_out.contains("update skipped"), "{ok_out:?}");
    assert!(ok_out.contains("param v: [0.5 1.5; 2.5 3.5]"), "{ok_out:?}");
}

#[test]
fn idx_target_input_and_off_path_tensors_get_no_param_line() {
    // Token [16..20]: input = [16,17,18,19], target = [17,18,19,20]. Hàng 16..19 của
    // w nhận grad 1 và đi xuống 0.5; hàng 15 và 20 giữ nguyên (20 chỉ là target).
    let dir = CaseDir::new("idx_tok");
    let tokens: &[i64] = &[16, 17, 18, 19, 20];
    mll_core::data::write_tok(&dir.path("ids.tok"), tokens).expect("ghi file tok");
    let (code, stdout, stderr) = run_in(&dir, "p.mll", IDX_TOK, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("31.0 32.0; 32.5 33.5; 34.5 35.5; 36.5 37.5; 38.5 39.5; 41.0 42.0"),
        "{stdout:?}"
    );
    for name in ["idx", "input", "target", "u"] {
        let prefix = format!("param {name}:");
        assert!(
            !stdout.contains(prefix.as_str()),
            "{name} không được cập nhật: {stdout:?}"
        );
    }
}

#[test]
fn budget_enough_for_step_and_grad_but_not_moments_is_r0110() {
    // Step và grad cần khoảng 2 MiB, còn m và v thêm 2 MiB: ngân sách 3 MiB đủ
    // cho đối chứng không optimizer và thiếu cho bản có optimizer.
    let dir = CaseDir::new("budget");
    let (code, stdout, stderr) = run_in(&dir, "opt.mll", BUDGET_OPT, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:.200} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:.200}");
    assert!(stderr.contains("R-0110"), "{stderr:?}");
    let (ok, ok_out, ok_err) = run_in(&dir, "plain.mll", BUDGET_NOOPT, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:.200} stderr={ok_err:?}");
    assert!(ok_out.contains("grad w: ["), "{ok_out:.200}");
}

#[test]
fn checkpoint_name_list_saves_only_the_selected_tensor_and_optimizer_state() {
    // Sau 2 bước, w = [0 1; 2 3] và optim.step = 2. Chỉ w được chọn; v không có.
    let dir = CaseDir::new("ckpt_pick");
    let (code, stdout, stderr) = run_in(&dir, "p.mll", CKPT_SAVE_EPOCHS2, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("checkpoint saved (only_w.ckpt,"),
        "{stdout:?}"
    );
    let tensors = read_checkpoint(&dir.path("only_w.ckpt")).expect("đọc lại checkpoint");
    let mut names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    names.sort_unstable();
    assert_eq!(names, ["optim.m.w", "optim.step", "optim.v.w", "w"]);

    let w = tensors
        .iter()
        .find(|t| t.name == "w")
        .expect("w có trong file");
    assert_eq!(w.shape, vec![2, 2]);
    let vals: Vec<f32> = w
        .data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    for (got, want) in vals.iter().zip([0.0f32, 1.0, 2.0, 3.0]) {
        assert!((got - want).abs() <= 1e-5, "w đọc được: {vals:?}");
    }

    let step = tensors
        .iter()
        .find(|t| t.name == "optim.step")
        .expect("optim.step có trong file");
    let bytes: [u8; 8] = step.data.as_slice().try_into().expect("optim.step 8 byte");
    assert_eq!(i64::from_le_bytes(bytes), 2);
}

#[test]
fn checkpoint_saved_by_train_is_loaded_by_another_infer_program() {
    let dir = CaseDir::new("ckpt_infer");
    let (ct, ot, et) = run_in(&dir, "train.mll", CKPT_SAVE_EPOCHS1, &[], &[]);
    assert_eq!(ct, 0, "stdout={ot:?} stderr={et:?}");
    assert!(ot.contains("checkpoint saved (only_w.ckpt,"), "{ot:?}");
    let (ci, oi, ei) = run_in(&dir, "infer.mll", INFER_LOAD_W, &[], &[]);
    assert_eq!(ci, 0, "stdout={oi:?} stderr={ei:?}");
    assert!(oi.contains("checkpoint loaded (only_w.ckpt,"), "{oi:?}");
    // w sau một bước là [0.5 1.5; 2.5 3.5], không phải mẫu điền [1 2; 3 4].
    assert!(oi.contains("z = copy(w): [0.5 1.5; 2.5 3.5]"), "{oi:?}");
    assert!(!oi.contains("z = copy(w): [1.0 2.0; 3.0 4.0]"), "{oi:?}");
}

#[test]
fn checkpoint_load_of_name_missing_from_file_is_d0406() {
    let dir = CaseDir::new("ckpt_missing");
    let (ct, ot, et) = run_in(&dir, "train.mll", CKPT_SAVE_EPOCHS1, &[], &[]);
    assert_eq!(ct, 0, "stdout={ot:?} stderr={et:?}");
    let (code, stdout, stderr) = run_in(&dir, "bad.mll", INFER_LOAD_V, &[], &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("D-0406"), "{stderr:?}");
    let (ok, ok_out, ok_err) = run_in(&dir, "ok.mll", INFER_LOAD_W, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:?} stderr={ok_err:?}");
}

#[test]
fn checkpoint_without_name_list_keeps_the_old_behavior() {
    let dir = CaseDir::new("ckpt_all");
    let (code, stdout, stderr) = run_in(&dir, "save.mll", N69_SAVE, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("checkpoint saved (all.ckpt, 3 tensors)"),
        "{stdout:?}"
    );
    let (ok, ok_out, ok_err) = run_in(&dir, "load.mll", N69_LOAD, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:?} stderr={ok_err:?}");
    assert!(
        ok_out.contains("checkpoint loaded (all.ckpt, 2 tensors)"),
        "{ok_out:?}"
    );
    assert!(
        ok_out.contains("z = copy(y): [2.0 4.0; 6.0 8.0]"),
        "{ok_out:?}"
    );
}

#[test]
fn resume_two_then_three_steps_match_five_steps_byte_for_byte_in_both_lanes() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("resume_{lane}"));
        let env = [("MLL_KERNEL_PATH", lane)];
        let (c2, o2, e2) = run_in(&dir, "q2.mll", RESUME_SAVE2, &[], &env);
        assert_eq!(c2, 0, "{lane}: stdout={o2:?} stderr={e2:?}");
        let (c3, o3, e3) = run_in(&dir, "q3.mll", RESUME_LOAD3, &[], &env);
        assert_eq!(c3, 0, "{lane}: stdout={o3:?} stderr={e3:?}");
        assert!(o3.contains("checkpoint loaded (c2.ckpt,"), "{lane}: {o3:?}");
        let (c5, o5, e5) = run_in(&dir, "q5.mll", RESUME_SAVE5, &[], &env);
        assert_eq!(c5, 0, "{lane}: stdout={o5:?} stderr={e5:?}");
        let resumed = std::fs::read(dir.path("c23.ckpt")).expect("đọc c23.ckpt");
        let direct = std::fs::read(dir.path("c5.ckpt")).expect("đọc c5.ckpt");
        assert!(!direct.is_empty(), "{lane}: checkpoint 5 bước rỗng");
        assert!(
            resumed == direct,
            "{lane}: 2 + 3 bước khác 5 bước theo byte"
        );
    }
}

#[cfg(feature = "fault-injection")]
#[test]
fn inject_fault_update_error_writes_no_checkpoint_and_keeps_release_order() {
    let dir = CaseDir::new("fault");
    let (code, stdout, stderr) = run_in(
        &dir,
        "fault.mll",
        FAULT_TWO_PARAMS,
        &["--inject-fault", "update-error"],
        &[],
    );
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(!stderr.is_empty(), "lỗi gốc phải còn trên stderr");
    assert_release_order(&stderr);
    assert!(
        !dir.path("fault.ckpt").exists(),
        "không được ghi checkpoint"
    );
    let leftovers: Vec<String> = std::fs::read_dir(&dir.0)
        .expect("đọc thư mục ca")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.contains(".tmp") || name.ends_with(".ckpt"))
        .collect();
    assert!(
        leftovers.is_empty(),
        "file checkpoint hoặc tạm sót: {leftovers:?}"
    );
    // Đối chứng: không tiêm lỗi thì cùng chương trình ghi được checkpoint.
    let (ok, ok_out, ok_err) = run_in(&dir, "ok.mll", FAULT_TWO_PARAMS, &[], &[]);
    assert_eq!(ok, 0, "stdout={ok_out:?} stderr={ok_err:?}");
    assert!(
        dir.path("fault.ckpt").exists(),
        "đối chứng phải ghi fault.ckpt"
    );
}

/// Hai tham số cùng nhận grad, nạp cả hai rồi train một bước, lr 0.5, wd 0.
fn load_two_params(file: &str, tail: &str) -> String {
    format!(
        "train T on C {{\n    can_fail: true\n    memory: TrainMemory {{\n        budget: 1 MiB\n    }}\n    optimizer: AdamW {{\n        lr: 0.5\n        weight_decay: 0.0\n    }}\n    w: f32[2, 2]\n    v: f32[2, 2]\n    load_checkpoint(\"{file}\", w, v)\n    p = w + v\n    s = sum(p)\n    backward(s)\n{tail}}}\n"
    )
}

#[test]
fn checkpoint_with_partial_optimizer_state_is_d0406_and_without_any_starts_at_zero() {
    let dir = CaseDir::new("ckpt_partial");
    let bare = "train T on C {\n    can_fail: true\n    w: f32[2, 2]\n    v: f32[2, 2]\n    p = w + v\n    save_checkpoint(\"bare.ckpt\", w, v)\n}\n";
    let (code, stdout, stderr) = run_in(&dir, "bare.mll", bare, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    // Không có optim.*: m = v = 0, t = 0, một bước đi đúng lr như chạy từ đầu.
    let full = load_two_params("bare.ckpt", "    save_checkpoint(\"full.ckpt\", w, v)\n");
    let (code, stdout, stderr) = run_in(&dir, "full.mll", &full, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("param w: [0.5 1.5; 2.5 3.5]"), "{stdout:?}");

    let all = read_checkpoint(&dir.path("full.ckpt")).expect("đọc full.ckpt");
    assert_eq!(all.len(), 7, "w, v, bốn moment và optim.step");
    for missing in ["optim.m.v", "optim.step"] {
        let mut part = read_checkpoint(&dir.path("full.ckpt")).expect("đọc full.ckpt");
        part.retain(|t| t.name != missing);
        assert_eq!(part.len(), 6, "{missing}");
        mll_core::checkpoint::write_checkpoint(&dir.path("part.ckpt"), &part)
            .expect("ghi part.ckpt");
        let program = load_two_params("part.ckpt", "");
        let (code, stdout, stderr) = run_in(&dir, "part.mll", &program, &[], &[]);
        assert_eq!(code, 1, "{missing}: stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "{missing}: {stdout:?}");
        assert!(stderr.contains("D-0406"), "{missing}: {stderr:?}");
        assert!(stderr.contains(missing), "{missing}: {stderr:?}");
    }
}

/// Văn bản sau `head: ` của dòng snapshot cuối bắt đầu bằng `head`, bỏ ngoặc vuông bao scalar.
fn snapshot_text<'a>(stdout: &'a str, head: &str) -> &'a str {
    let line = stdout
        .lines()
        .rev()
        .find(|line| line.starts_with(head))
        .unwrap_or_else(|| panic!("thiếu dòng snapshot {head:?}: {stdout:?}"));
    let (_, value) = line.split_once(": ").expect("dòng snapshot có ': '");
    value.trim_start_matches('[').trim_end_matches(']')
}

#[test]
fn epochs_three_forward_snapshot_is_step_three_not_step_one() {
    // Snapshot forward sau bước cuối là của bước 3: s = sum(w) với w trước bước 3 là
    // [0 1; 2 3], tổng 6. Bước 1 có s = 10, nên giá trị này khác bước 1.
    let dir = CaseDir::new("epochs3_fwd");
    let (code, stdout, stderr) = run_in(&dir, "p.mll", EPOCHS3, &[], &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let count = stdout
        .lines()
        .filter(|line| line.starts_with("s = sum(w)"))
        .count();
    assert_eq!(
        count, 1,
        "snapshot forward chỉ in sau bước cuối: {stdout:?}"
    );
    let forward = snapshot_text(&stdout, "s = sum(w)");
    assert_eq!(forward, "6.0", "{stdout:?}");
    assert_ne!(forward, loss_of(&stdout, 1), "{stdout:?}");
    assert_eq!(forward, loss_of(&stdout, 3), "{stdout:?}");
}

//! Kiểm thử `mll run`:
//! bảng trang trùng trong một lời gọi, bảng trang trùng giữa các bảng được
//! ghi, câu cảnh báo stand-in theo kiểu điền, xung đột vocab vẫn N-0043,
//! thứ tự lỗi tok và decode, số thập phân quá nhỏ qua CLI, đường dẫn và lỗi hệ
//! điều hành khi đọc tok và checkpoint.
//! Kỳ vọng tính tay từ đặc tả, không lấy từ đầu ra của cài đặt. Ca đỏ nghĩa là lỗi còn đó,
//! không nới assert để xanh. Chỉ chạy binary `mll` qua `CARGO_BIN_EXE_mll`.
//! Ca kernel chạy cả hai lane `ref` và `fast` qua `MLL_KERNEL_PATH`.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, write_checkpoint};
use mll_core::dtype::DType;

/// (mã thoát, stdout, stderr).
type Outcome = (i32, String, String);

/// Khối memory của chương trình paged (giống paged_limits_and_warnings.rs).
const MEMORY: &str = "    memory: InferMemory {\n        budget: 1 GiB\n        paged_budget: 64 MiB\n        max_sequences: 4\n    }\n";

/// Thư mục tạm riêng của một ca. Rơi khỏi phạm vi là xóa, nên không rò file.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "mll_cli_fixes1225_{}_{tag}_{n}",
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

/// Ghi `source` thành `name` rồi chạy `mll run <name>`. Cwd là thư mục ca.
/// `envs` đặt biến môi trường, ví dụ `MLL_KERNEL_PATH` để chọn lane `ref` hoặc `fast`.
fn run_in(dir: &CaseDir, name: &str, source: &str, envs: &[(&str, &str)]) -> Outcome {
    let program = dir.path(name);
    std::fs::write(&program, source).expect("ghi chương trình");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mll"));
    cmd.current_dir(&dir.0).arg("run").arg(&program);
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

/// Ghi checkpoint `name` trong thư mục ca.
fn write_ckpt(dir: &CaseDir, name: &str, tensors: &[CheckpointTensor]) {
    write_checkpoint(&dir.path(name), tensors).expect("ghi checkpoint");
}

/// Ghi file token `name` trong thư mục ca.
fn write_tok(dir: &CaseDir, name: &str, tokens: &[i64]) {
    mll_core::data::write_tok(&dir.path(name), tokens).expect("ghi tok");
}

/// Dãy giá trị f32 tăng dần 0, 0.01, 0.02, ...
fn ramp(len: usize) -> Vec<f32> {
    (0..len).map(|i| 0.01 * i as f32).collect()
}

/// Ba tensor q, k, v shape [n, 4] cho chương trình kv (giống paged_limits_and_warnings.rs).
fn qkv_tensors(n: i64) -> Vec<CheckpointTensor> {
    let len = (n * 4) as usize;
    vec![
        f32_tensor("q", &[n, 4], &ramp(len)),
        f32_tensor("k", &[n, 4], &ramp(len)),
        f32_tensor("v", &[n, 4], &ramp(len)),
    ]
}

/// Chương trình `kv(n, T)` (giống paged_limits_and_warnings.rs). `loaded` là danh sách tên nạp từ checkpoint.
fn kv_src(n: i64, t: i64, loaded: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n{memory}    q: f32[{n}, 4]\n    k: f32[{n}, 4]\n    v: f32[{n}, 4]\n    bt: i32[1, 8]\n    ts: i32[{n}, 1]\n    cl: i32[{n}, 1]\n    tp: i32[{n}, 1]\n    load_checkpoint(\"in.ckpt\", {loaded})\n    paged_kv_write(k, v, bt, ts, tp, 1, {t})\n    y = paged_attention(q, bt, ts, cl, 0.5, 1, 1, {t})\n}}\n",
        memory = MEMORY,
    )
}

/// Ghi hai bảng `bt0`, `bt1` (hình [1, 2]) vào `bt.ckpt` trong thư mục ca.
fn write_two_tables(dir: &CaseDir, bt0: &[i32], bt1: &[i32]) {
    write_ckpt(
        dir,
        "bt.ckpt",
        &[
            i32_tensor("bt0", &[1, 2], bt0),
            i32_tensor("bt1", &[1, 2], bt1),
        ],
    );
}

/// Số dòng stdout bắt đầu bằng `head` và kết thúc bằng `tail`. Dùng để khớp giá trị in ra.
fn has_line(stdout: &str, head: &str, tail: &str) -> bool {
    stdout
        .lines()
        .any(|l| l.starts_with(head) && l.ends_with(tail))
}

/// Chuỗi mô tả một kết quả, để in khi assert hỏng.
fn dump(out: &Outcome) -> String {
    format!(
        "mã thoát {}\n--- stdout ---\n{}\n--- stderr ---\n{}",
        out.0, out.1, out.2
    )
}

/// Từ chối vì bảng trang trùng (D-0401): mã thoát 1, stdout rỗng, stderr có D-0401 và các
/// chuỗi nêu, không có X-0240, ICE-, free_list= hay panicked.
fn assert_refused_d0401(out: &Outcome, cues: &[&str]) {
    let (code, stdout, stderr) = out;
    let ctx = dump(out);
    assert_eq!(*code, 1, "phải từ chối với mã thoát 1:\n{ctx}");
    assert!(stdout.is_empty(), "stdout phải rỗng khi từ chối:\n{ctx}");
    assert!(stderr.contains("D-0401"), "stderr phải có D-0401:\n{ctx}");
    for cue in cues {
        assert!(stderr.contains(*cue), "stderr phải chứa {cue:?}:\n{ctx}");
    }
    for bad in ["X-0240", "ICE-", "free_list=", "panicked"] {
        assert!(
            !stderr.contains(bad),
            "stderr không được chứa {bad:?}:\n{ctx}"
        );
    }
}

/// Chương trình chạy được (mã thoát 0) và stderr chứa đủ các chuỗi cảnh báo.
fn assert_ok_warns(out: &Outcome, cues: &[&str]) {
    assert_eq!(out.0, 0, "phải chạy được:\n{}", dump(out));
    for cue in cues {
        assert!(
            out.2.contains(*cue),
            "stderr phải chứa {cue:?}:\n{}",
            dump(out)
        );
    }
}

// ---------------------------------------------------------------------------
// Chương trình: bảng trang trùng trong một lời gọi
// ---------------------------------------------------------------------------

/// `bt` = `z - z` đổi kiểu, nên là [0, 0]. Lời gọi một ghi vị trí 0, 1; lời gọi hai
/// ghi vị trí 2, 3 (tp2 = t + t/t = [2, 3]). Cả hai vị trí của lời gọi đều trỏ trang 0 qua
/// hai mục của `bt`.
const M1_B1: &str = r#"infer M {
    can_fail: true
    z: f32[1, 2]
    k0: f32[2, 4]
    v0: f32[2, 4]
    q: f32[1, 4]
    ts: i32[2, 1]
    tp: i32[2, 1]
    t: f32[2, 1]
    s1: i32[1, 1]
    c: i32[1, 1]
    zz = z - z
    bt = cast(zz, i32)
    k1 = k0 + k0
    v1 = v0 + v0
    paged_kv_write(k0, v0, bt, ts, tp, 1, 2)
    one = t / t
    s = t + one
    tp2 = cast(s, i32)
    paged_kv_write(k1, v1, bt, ts, tp2, 1, 2)
    y = paged_attention(q, bt, s1, c, 1.0, 1, 1, 2)
}
"#;

/// `bt` = [1, 1] nạp từ checkpoint; hai lời gọi ghi vị trí 0, 1 rồi 2, 3
/// (tp và tp2 cũng nạp từ checkpoint).
const M1_B2: &str = r#"infer M {
    can_fail: true
    k0: f32[2, 4]
    v0: f32[2, 4]
    q: f32[1, 4]
    bt: i32[1, 2]
    ts: i32[2, 1]
    tp: i32[2, 1]
    tp2: i32[2, 1]
    s1: i32[1, 1]
    c: i32[1, 1]
    load_checkpoint("bt.ckpt", bt, tp, tp2)
    paged_kv_write(k0, v0, bt, ts, tp, 1, 2)
    paged_kv_write(k0, v0, bt, ts, tp2, 1, 2)
    y = paged_attention(q, bt, s1, c, 1.0, 1, 1, 2)
}
"#;

// ---------------------------------------------------------------------------
// Chương trình: bảng trang trùng giữa các bảng được ghi
// ---------------------------------------------------------------------------

/// Bảng do op tính. d0 = w - w/w = [0, 1]; `bt0` và `bt1` đều cast từ d0.
const M1B_P1: &str = r#"infer M {
    can_fail: true
    w: f32[1, 2]
    k0: f32[2, 4]
    v0: f32[2, 4]
    q: f32[1, 4]
    ts: i32[2, 1]
    tp: i32[2, 1]
    s1: i32[1, 1]
    c: i32[1, 1]
    one = w / w
    d0 = w - one
    bt0 = cast(d0, i32)
    bt1 = cast(d0, i32)
    k1 = k0 + k0
    v1 = v0 + v0
    paged_kv_write(k0, v0, bt0, ts, tp, 1, 2)
    paged_kv_write(k1, v1, bt1, ts, tp, 1, 2)
    y0 = paged_attention(q, bt0, s1, c, 1.0, 1, 1, 2)
    y1 = paged_attention(q, bt1, s1, c, 1.0, 1, 1, 2)
}
"#;

/// Hai bảng nạp từ bt.ckpt, mỗi bảng ghi một lớp.
/// `scale` là 0 nên softmax đều: y là trung bình của các hàng v được đọc.
const M1B_TWO_LAYER: &str = r#"train M on D {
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

/// Như `M1B_TWO_LAYER`, thêm `save_checkpoint("out.ckpt", k1)` cuối thân.
const M1B_TWO_LAYER_SAVE: &str = r#"train M on D {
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
    save_checkpoint("out.ckpt", k1)
}
"#;

/// Một bảng `bt` được ghi hai lần ở cùng vị trí.
const M1B_ONE_TABLE: &str = r#"train M on D {
    can_fail: true
    k0: f32[2, 4]
    v0: f32[2, 4]
    q: f32[2, 4]
    bt: i32[1, 2]
    ts: i32[2, 1]
    tp: i32[2, 1]
    cl: i32[2, 1]
    load_checkpoint("bt.ckpt", bt)
    k1 = k0 * k0
    v1 = v0 * v0
    paged_kv_write(k0, v0, bt, ts, tp, 1, 2)
    paged_kv_write(k1, v1, bt, ts, tp, 1, 2)
    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)
}
"#;

/// Ba bảng nạp từ checkpoint; bt0 và bt1 cùng giá trị nhưng chỉ bt0 được ghi.
const M1B_THREE_TABLES: &str = r#"train M on D {
    can_fail: true
    k0: f32[2, 4]
    v0: f32[2, 4]
    q: f32[2, 4]
    bt0: i32[1, 2]
    bt1: i32[1, 2]
    bt2: i32[1, 2]
    ts: i32[2, 1]
    tp: i32[2, 1]
    cl: i32[2, 1]
    load_checkpoint("bt.ckpt", bt0, bt1, bt2)
    k1 = k0 * k0
    v1 = v0 * v0
    paged_kv_write(k0, v0, bt0, ts, tp, 1, 2)
    paged_kv_write(k1, v1, bt2, ts, tp, 1, 2)
    y0 = paged_attention(q, bt0, ts, cl, 0, 1, 1, 2)
    y1 = paged_attention(q, bt1, ts, cl, 0, 1, 1, 2)
    y2 = paged_attention(q, bt2, ts, cl, 0, 1, 1, 2)
}
"#;

/// Gán lại `bt0` và ghi lại trong khối có backward. Vẫn một bảng; `bt1` (= [2, 3]) là
/// bảng khác với trang riêng.
const M1B_REASSIGN: &str = r#"train M on D {
    can_fail: true
    w: f32[1, 2]
    k0: f32[2, 4]
    v0: f32[2, 4]
    ts: i32[2, 1]
    tp: i32[2, 1]
    one = w / w
    d0 = w - one
    d2 = d0 + one
    d3 = d2 + one
    bt0 = cast(d0, i32)
    paged_kv_write(k0, v0, bt0, ts, tp, 1, 2)
    bt0 = cast(d0, i32)
    paged_kv_write(k0, v0, bt0, ts, tp, 1, 2)
    bt1 = cast(d3, i32)
    paged_kv_write(k0, v0, bt1, ts, tp, 1, 2)
    loss = sum(w)
    backward(loss)
}
"#;

/// Hai khối infer cùng đặt tên `bt`, cả hai ghi trang 0.
const M1B_TWO_BLOCKS: &str = r#"infer A {
    can_fail: true
    w: f32[1, 2]
    k0: f32[2, 4]
    v0: f32[2, 4]
    ts: i32[2, 1]
    tp: i32[2, 1]
    one = w / w
    d0 = w - one
    bt = cast(d0, i32)
    paged_kv_write(k0, v0, bt, ts, tp, 1, 2)
}
infer B {
    can_fail: true
    w2: f32[1, 2]
    k2: f32[2, 4]
    v2: f32[2, 4]
    ts2: i32[2, 1]
    tp2: i32[2, 1]
    one2 = w2 / w2
    e0 = w2 - one2
    bt = cast(e0, i32)
    paged_kv_write(k2, v2, bt, ts2, tp2, 1, 2)
}
"#;

/// Vòng huấn luyện có optimizer, `bt0` và `bt1` nạp cùng giá trị [0, 1].
const M1B_TRAIN_LOOP: &str = r#"train M on D {
    can_fail: true
    optimizer: AdamW { lr: 0.5 }
    x: f32[1, 2]
    w: f32[2, 1] = ones()
    k0: f32[2, 4]
    v0: f32[2, 4]
    bt0: i32[1, 2]
    bt1: i32[1, 2]
    ts: i32[2, 1]
    tp: i32[2, 1]
    load_checkpoint("bt.ckpt", bt0, bt1)
    paged_kv_write(k0, v0, bt0, ts, tp, 1, 2)
    paged_kv_write(k0, v0, bt1, ts, tp, 1, 2)
    y = x @ w
    loss = sum(y)
    backward(loss)
}
"#;

// ---------------------------------------------------------------------------
// Bảng nạp trong kv(24, 16) và bảng trang trùng
// ---------------------------------------------------------------------------

/// kv(24, 16) với `bt` = [0, 1, -1, ..., -1] (mục chưa gán là -1). Chạy được.
#[test]
fn m1_b3_kv_loaded_table_with_unassigned_minus_one_runs() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1_b3_{lane}"));
        let mut tensors = qkv_tensors(24);
        tensors.push(i32_tensor("bt", &[1, 8], &[0, 1, -1, -1, -1, -1, -1, -1]));
        write_ckpt(&dir, "in.ckpt", &tensors);
        let src = kv_src(24, 16, "q, k, v, bt");
        let out = run_in(&dir, "kv_b3.mll", &src, &[("MLL_KERNEL_PATH", lane)]);
        assert_eq!(out.0, 0, "lane {lane}:\n{}", dump(&out));
        assert!(
            out.1.lines().any(|l| l.starts_with("y = ")),
            "lane {lane}: thiếu dòng y:\n{}",
            dump(&out)
        );
        assert!(
            !out.2.contains("D-0401"),
            "lane {lane}: không được có D-0401:\n{}",
            dump(&out)
        );
    }
}

/// Cùng chương trình với `bt` = [0, 1, 0, 0, 0, 0, 0, 0]. Trang 0 có bảy mục và được
/// ghi, nên phải báo D-0401.
#[test]
fn m1_b4_kv_loaded_table_seven_entries_on_page0_refused_d0401() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1_b4_{lane}"));
        let mut tensors = qkv_tensors(24);
        tensors.push(i32_tensor("bt", &[1, 8], &[0, 1, 0, 0, 0, 0, 0, 0]));
        write_ckpt(&dir, "in.ckpt", &tensors);
        let src = kv_src(24, 16, "q, k, v, bt");
        let out = run_in(&dir, "kv_b4.mll", &src, &[("MLL_KERNEL_PATH", lane)]);
        assert_eq!(out.0, 1, "lane {lane}:\n{}", dump(&out));
        assert!(
            out.2.contains("D-0401"),
            "lane {lane}: thiếu D-0401:\n{}",
            dump(&out)
        );
    }
}

/// `bt` = [0, 0] tính bằng op (ghi trang 0 qua hai lời gọi). Phải báo D-0401
/// kèm "mapped by more than one entry", không in dòng `y = ` ở cả hai lane.
#[test]
fn m1_b1_duplicate_entries_in_one_table_refused_d0401() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1_b1_{lane}"));
        let out = run_in(&dir, "m1_b1.mll", M1_B1, &[("MLL_KERNEL_PATH", lane)]);
        assert_eq!(out.0, 1, "lane {lane}:\n{}", dump(&out));
        assert!(
            out.2.contains("D-0401"),
            "lane {lane}: thiếu D-0401:\n{}",
            dump(&out)
        );
        assert!(
            out.2.contains("mapped by more than one entry"),
            "lane {lane}: thiếu chuỗi nêu:\n{}",
            dump(&out)
        );
        assert!(
            !out.1.lines().any(|l| l.starts_with("y = ")),
            "lane {lane}: không được có dòng y = :\n{}",
            dump(&out)
        );
    }
}

/// `bt` = [1, 1] nạp từ checkpoint, hai lời gọi ghi vị trí 0, 1 rồi 2, 3. Phải báo D-0401.
#[test]
fn m1_b2_loaded_duplicate_table_two_writes_refused_d0401() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1_b2_{lane}"));
        write_ckpt(
            &dir,
            "bt.ckpt",
            &[
                i32_tensor("bt", &[1, 2], &[1, 1]),
                i32_tensor("tp", &[2, 1], &[0, 1]),
                i32_tensor("tp2", &[2, 1], &[2, 3]),
            ],
        );
        let out = run_in(&dir, "m1_b2.mll", M1_B2, &[("MLL_KERNEL_PATH", lane)]);
        assert_eq!(out.0, 1, "lane {lane}:\n{}", dump(&out));
        assert!(
            out.2.contains("D-0401"),
            "lane {lane}: thiếu D-0401:\n{}",
            dump(&out)
        );
    }
}

// ---------------------------------------------------------------------------
// Bảng trang trùng giữa các bảng được ghi
// ---------------------------------------------------------------------------

/// Hai bảng tính từ cùng d0 = [0, 1]: lời gọi thứ hai ghi trang 0 đã thuộc bt0.
#[test]
fn m1b_c1_computed_tables_both_map_page0_refused() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1b_c1_{lane}"));
        let out = run_in(&dir, "p1.mll", M1B_P1, &[("MLL_KERNEL_PATH", lane)]);
        assert_refused_d0401(&out, &["block tables bt0 and bt1 both map page 0"]);
    }
}

/// bt0 = [0, 1] và bt1 = [1, 2] cùng trỏ trang 1; lời gọi của bt1 ghi trang 1 đã thuộc bt0.
#[test]
fn m1b_c2_tables_sharing_page1_refused() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1b_c2_{lane}"));
        write_two_tables(&dir, &[0, 1], &[1, 2]);
        let out = run_in(
            &dir,
            "two_layer.mll",
            M1B_TWO_LAYER,
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_refused_d0401(&out, &["bt0 and bt1 both map page 1"]);
    }
}

/// bt1 = [2, 1] chỉ chung trang 1 ở mục không dùng tới; vẫn phải từ chối.
#[test]
fn m1b_c3_shared_page_only_in_unused_entry_refused() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1b_c3_{lane}"));
        write_two_tables(&dir, &[0, 1], &[2, 1]);
        let out = run_in(
            &dir,
            "two_layer.mll",
            M1B_TWO_LAYER,
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_refused_d0401(&out, &["bt0 and bt1", "page 1"]);
    }
}

/// Hai bảng rời nhau, mỗi bảng có một trang và mục -1. Chạy được và cho hai giá trị.
/// y0 đọc v0 (hàng 1 là [1 2 3 4], trung bình hai hàng là [3 4 5 6]); y1 đọc v1 = v0 * v0
/// ([1 4 9 16] và trung bình [13 20 29 40]).
#[test]
fn m1b_c4_disjoint_tables_both_written_runs_with_values() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1b_c4_{lane}"));
        write_two_tables(&dir, &[0, -1], &[1, -1]);
        let out = run_in(
            &dir,
            "two_layer.mll",
            M1B_TWO_LAYER,
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_eq!(out.0, 0, "lane {lane}:\n{}", dump(&out));
        assert!(
            has_line(&out.1, "y0 = ", ": [1.0 2.0 3.0 4.0; 3.0 4.0 5.0 6.0]"),
            "lane {lane}:\n{}",
            dump(&out)
        );
        assert!(
            has_line(&out.1, "y1 = ", ": [1.0 4.0 9.0 16.0; 13.0 20.0 29.0 40.0]"),
            "lane {lane}:\n{}",
            dump(&out)
        );
    }
}

/// bt1[0][0] = 100000 ngoài pool, kiểm cũ chạy trước nên báo D-0401 nêu giá trị đó,
/// không tới kiểm trùng trang.
#[test]
fn m1b_c5_out_of_pool_entry_reported_before_sharing_check() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1b_c5_{lane}"));
        write_two_tables(&dir, &[0, 1], &[100000, 1]);
        let out = run_in(
            &dir,
            "two_layer.mll",
            M1B_TWO_LAYER,
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_refused_d0401(&out, &["bt1[0][0] = 100000"]);
        assert!(
            !out.2.contains("both map page"),
            "lane {lane}: không được tới kiểm trùng trang:\n{}",
            dump(&out)
        );
    }
}

/// Một bảng `bt` = [0, 1] được ghi hai lần ở cùng vị trí. Không có hai bảng khác biến
/// nên không bị chối. Đầu ra y là [1 4 9 16; 13 20 29 40] (đọc v1).
#[test]
fn m1b_c6_one_table_written_twice_runs() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1b_c6_{lane}"));
        write_ckpt(&dir, "bt.ckpt", &[i32_tensor("bt", &[1, 2], &[0, 1])]);
        let out = run_in(
            &dir,
            "one_table.mll",
            M1B_ONE_TABLE,
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_eq!(out.0, 0, "lane {lane}:\n{}", dump(&out));
        assert!(
            has_line(&out.1, "y = ", ": [1.0 4.0 9.0 16.0; 13.0 20.0 29.0 40.0]"),
            "lane {lane}:\n{}",
            dump(&out)
        );
    }
}

/// bt0 và bt1 cùng giá trị [0, 1] nhưng chỉ đọc; bt2 = [2, 3] được ghi. Chạy được,
/// y0 và y1 đều là [1 2 3 4; 3 4 5 6], y2 là [1 4 9 16; 13 20 29 40].
#[test]
fn m1b_c7_read_only_shared_page_runs_with_values() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1b_c7_{lane}"));
        write_ckpt(
            &dir,
            "bt.ckpt",
            &[
                i32_tensor("bt0", &[1, 2], &[0, 1]),
                i32_tensor("bt1", &[1, 2], &[0, 1]),
                i32_tensor("bt2", &[1, 2], &[2, 3]),
            ],
        );
        let out = run_in(
            &dir,
            "three.mll",
            M1B_THREE_TABLES,
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_eq!(out.0, 0, "lane {lane}:\n{}", dump(&out));
        assert!(
            has_line(&out.1, "y0 = ", ": [1.0 2.0 3.0 4.0; 3.0 4.0 5.0 6.0]"),
            "lane {lane}:\n{}",
            dump(&out)
        );
        assert!(
            has_line(&out.1, "y1 = ", ": [1.0 2.0 3.0 4.0; 3.0 4.0 5.0 6.0]"),
            "lane {lane}:\n{}",
            dump(&out)
        );
        assert!(
            has_line(&out.1, "y2 = ", ": [1.0 4.0 9.0 16.0; 13.0 20.0 29.0 40.0]"),
            "lane {lane}:\n{}",
            dump(&out)
        );
    }
}

/// Gán lại `bt0` trong khối có backward vẫn là một bảng; bảng `bt1` riêng nên chạy được.
#[test]
fn m1b_c8_reassigned_same_name_is_one_table_runs() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1b_c8_{lane}"));
        let out = run_in(
            &dir,
            "reassign.mll",
            M1B_REASSIGN,
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_eq!(out.0, 0, "lane {lane}:\n{}", dump(&out));
    }
}

/// Hai khối cùng đặt tên `bt` và cùng ghi trang 0: chối với "two block tables named bt".
#[test]
fn m1b_c9_same_table_name_in_two_blocks_refused() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1b_c9_{lane}"));
        let out = run_in(
            &dir,
            "two_blocks.mll",
            M1B_TWO_BLOCKS,
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_refused_d0401(&out, &["two block tables named bt", "page 0"]);
    }
}

/// Vòng huấn luyện, bt0 và bt1 cùng [0, 1]: chối ở bước 1, không in "step 1".
#[test]
fn m1b_c10_training_loop_shared_table_refused_before_step1() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1b_c10_{lane}"));
        write_two_tables(&dir, &[0, 1], &[0, 1]);
        let out = run_in(
            &dir,
            "train_loop.mll",
            M1B_TRAIN_LOOP,
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_refused_d0401(&out, &["page 0"]);
        assert!(
            !out.1.contains("step 1"),
            "lane {lane}: không được in step 1:\n{}",
            dump(&out)
        );
    }
}

/// Hai bảng nạp với `bt0` = `bt1` = [0, 1] bị chối nên không được ghi out.ckpt.
#[test]
fn m1b_c11_refused_program_writes_no_checkpoint() {
    for lane in ["ref", "fast"] {
        let dir = CaseDir::new(&format!("m1b_c11_{lane}"));
        write_two_tables(&dir, &[0, 1], &[0, 1]);
        let out = run_in(
            &dir,
            "save.mll",
            M1B_TWO_LAYER_SAVE,
            &[("MLL_KERNEL_PATH", lane)],
        );
        assert_refused_d0401(&out, &["bt0 and bt1", "page 0"]);
        assert!(
            !dir.path("out.ckpt").exists(),
            "lane {lane}: không được có out.ckpt"
        );
    }
}

// ---------------------------------------------------------------------------
// Câu cảnh báo stand-in theo kiểu điền
// ---------------------------------------------------------------------------

/// `c` (i32) và `h` (f16) do driver điền bằng số không; câu cảnh báo nêu đúng hai tên,
/// và z in toàn 0.0.
#[test]
fn n1_a_integer_and_f16_inputs_warn_with_zeros() {
    let dir = CaseDir::new("n1_a");
    let src = r#"train M on D {
    can_fail: true
    c: i32[2, 2]
    h: f16[2, 2]
    zc = cast(c, f32)
    zh = cast(h, f32)
    z = zc + zh
}
"#;
    let out = run_in(&dir, "n1_a.mll", src, &[]);
    assert_ok_warns(
        &out,
        &["input tensor(s) c, h; the driver filled them with stand-in data (zeros); load them"],
    );
    assert!(
        has_line(&out.1, "z = ", ": [0.0 0.0; 0.0 0.0]"),
        "{}",
        dump(&out)
    );
}

/// `c` i32 là zeros, `x` f32 là 1, 2, 3, 4; z = x + 0 = [1 2; 3 4].
#[test]
fn n1_b_zeros_for_i32_and_ramp_for_f32_warn_by_group() {
    let dir = CaseDir::new("n1_b");
    let src = r#"train M on D {
    can_fail: true
    c: i32[2, 2]
    x: f32[2, 2]
    y = cast(c, f32)
    z = x + y
}
"#;
    let out = run_in(&dir, "n1_b.mll", src, &[]);
    assert_ok_warns(&out, &["(zeros for c; f32: 1, 2, 3, ... for x)"]);
    assert!(
        has_line(&out.1, "z = ", ": [1.0 2.0; 3.0 4.0]"),
        "{}",
        dump(&out)
    );
}

/// Chỉ số của embedding là `i mod V` với V = 4 (số hàng của w); w điền 1, 2, 3, ...
#[test]
fn n1_c_embedding_indices_warn_with_mod_vocab() {
    let dir = CaseDir::new("n1_c");
    let src = r#"train M on D {
    can_fail: true
    idx: i64[2, 2]
    w: f32[4, 3]
    e = embedding(idx, w)
}
"#;
    let out = run_in(&dir, "n1_c.mll", src, &[]);
    assert_ok_warns(
        &out,
        &["(indices: i mod 4 for idx; f32: 1, 2, 3, ... for w)"],
    );
}

/// x điền 1, 2, 3, 4; m bool điền 1, 0, 1, 0. masked_fill cho [-1 2; -1 4].
#[test]
fn n1_d_masked_fill_warns_with_f32_and_bool_patterns_and_values() {
    let dir = CaseDir::new("n1_d");
    let src = r#"train M on D {
    can_fail: true
    x: f32[2, 2]
    m: bool[2, 2]
    y = masked_fill(x, m, -1.0)
}
"#;
    let out = run_in(&dir, "n1_d.mll", src, &[]);
    assert_ok_warns(
        &out,
        &["(f32: 1, 2, 3, ... for x; bool: 1, 0, 1, 0, ... for m)"],
    );
    assert!(
        has_line(&out.1, "y = masked_fill(", ": [-1.0 2.0; -1.0 4.0]"),
        "{}",
        dump(&out)
    );
}

/// kv(4, 16) với q, k, v nạp từ checkpoint; bt, ts, tp, cl do driver điền theo mẫu riêng.
#[test]
fn n1_e_kv_stand_in_groups_per_role() {
    let dir = CaseDir::new("n1_e");
    write_ckpt(&dir, "in.ckpt", &qkv_tensors(4));
    let src = kv_src(4, 16, "q, k, v");
    let out = run_in(&dir, "n1_e.mll", &src, &[]);
    assert_ok_warns(
        &out,
        &[
            "input tensor(s) bt, ts, tp, cl;",
            "(block table: 0 then -1 for bt; zeros for ts; positions: 0, 1, 2, ... for tp; lengths: 1, 2, 3, ... for cl)",
        ],
    );
}

/// Tham số bf16 không có giá trị đầu được nói đúng là zeros khi có optimizer.
#[test]
fn n1_f_bf16_parameter_without_initial_value_warns_zeros() {
    let dir = CaseDir::new("n1_f");
    let src = r#"train M on D {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.001
    }
    w: bf16[2, 2]
    y = cast(w, f32)
    l = sum(y)
    backward(l)
}
"#;
    let out = run_in(&dir, "n1_f.mll", src, &[]);
    assert_ok_warns(
        &out,
        &["no initial value for parameter(s) w; they start from stand-in data (zeros)"],
    );
}

/// Như ca trên nhưng w là f32 và bỏ cast: câu cảnh báo nêu mẫu 1, 2, 3, ... của f32.
#[test]
fn n1_g_f32_parameter_without_initial_value_warns_pattern() {
    let dir = CaseDir::new("n1_g");
    let src = r#"train M on D {
    can_fail: true
    memory: TrainMemory {
        budget: 1 GiB
    }
    optimizer: AdamW {
        lr: 0.001
    }
    w: f32[2, 2]
    l = sum(w)
    backward(l)
}
"#;
    let out = run_in(&dir, "n1_g.mll", src, &[]);
    assert_ok_warns(
        &out,
        &["no initial value for parameter(s) w", "(f32: 1, 2, 3, ...)"],
    );
}

// ---------------------------------------------------------------------------
// Xung đột vocab vẫn là N-0043
// ---------------------------------------------------------------------------

/// `t` (i64) làm idx của embedding với V = 8 rồi làm target của cross_entropy với C = 4:
/// N-0043 "cross_entropy target t already used with vocab 8".
#[test]
fn i3_cross_entropy_target_reusing_idx_with_other_vocab_refused_n0043() {
    let dir = CaseDir::new("i3_ce");
    let src = r#"train M on D {
    can_fail: true
    t: i64[4]
    wte: f32[8, 3]
    h: f32[4, 4]
    e = embedding(t, wte)
    l = cross_entropy(h, t)
}
"#;
    let out = run_in(&dir, "i3_ce.mll", src, &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.1.is_empty(), "stdout phải rỗng:\n{}", dump(&out));
    assert!(out.2.contains("N-0043"), "{}", dump(&out));
    assert!(
        out.2
            .contains("cross_entropy target t already used with vocab 8"),
        "{}",
        dump(&out)
    );
}

/// Đối chứng: cùng idx dùng cho hai embedding cùng V = 3 thì chạy được; y in đúng giá trị
/// [1 2 3 4; 5 6 1 2] (idx i mod 3 = [[0, 1], [2, 0]]).
#[test]
fn i3_same_idx_same_vocab_runs_with_values() {
    let dir = CaseDir::new("i3_same");
    let src = r#"train M on D {
    can_fail: true
    idx: i32[2, 2]
    w1: f32[3, 2]
    w2: f32[3, 2]
    y = embedding(idx, w1)
    z = embedding(idx, w2)
}
"#;
    let out = run_in(&dir, "i3_same.mll", src, &[]);
    assert_eq!(out.0, 0, "{}", dump(&out));
    assert!(
        has_line(&out.1, "y = ", ": [1.0 2.0 3.0 4.0; 5.0 6.0 1.0 2.0]"),
        "{}",
        dump(&out)
    );
    assert!(!out.2.contains("N-0043"), "{}", dump(&out));
}

/// Cùng idx với hai V khác nhau (3 và 2) bị từ chối N-0043 "already used with vocab 3".
#[test]
fn i3_same_idx_different_vocab_refused_n0043() {
    let dir = CaseDir::new("i3_diff");
    let src = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w1: f32[3, 2]\n    w2: f32[2, 2]\n    y = embedding(idx, w1)\n    z = embedding(idx, w2)\n}\n";
    let out = run_in(&dir, "i3_diff.mll", src, &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.1.is_empty(), "stdout phải rỗng:\n{}", dump(&out));
    assert!(out.2.contains("N-0043"), "{}", dump(&out));
    assert!(
        out.2.contains("already used with vocab 3"),
        "{}",
        dump(&out)
    );
}

// ---------------------------------------------------------------------------
// Thứ tự lỗi của tok và decode
// ---------------------------------------------------------------------------

/// Field input vượt cận seq <= 2 và khối train không khai tensor target. Lỗi phải là
/// D-0401 của input ("seq bound 2"), không phải lỗi target.
#[test]
fn d1c_tok_input_bound_reported_before_missing_target() {
    let dir = CaseDir::new("d1c_input");
    write_tok(&dir, "d_ok.tok", &[0, 1, 2, 3, 0, 1, 2, 3, 0]);
    let src = r#"dataset D {
    source: "d_ok.tok"
    format: "tok"
    input: i64[batch <= 512, seq <= 2]
    target: i64[batch <= 512, seq <= 2]
}
train M on D {
    can_fail: true
    input: i64[2,4]
    wte: f32[4, 8]
    e = embedding(input, wte)
}
"#;
    let out = run_in(&dir, "d1c_input.mll", src, &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.1.is_empty(), "stdout phải rỗng:\n{}", dump(&out));
    assert!(out.2.contains("D-0401"), "{}", dump(&out));
    assert!(out.2.contains("seq bound 2"), "{}", dump(&out));
}

/// Dataset thiếu source và có field lạ `batch`: lỗi "field `batch` is not supported".
#[test]
fn d1c_tok_batch_field_with_missing_source_reports_batch() {
    let dir = CaseDir::new("d1c_batch");
    let src = r#"dataset D {
    format: "tok"
    input: i64[seq <= 16]
    target: i64[seq <= 16]
    batch: 8
}
train M on D {
    can_fail: true
    input: i64[1, 4]
    target: i64[1, 4]
    w: f32[10, 1] = ones()
    e = embedding(input, w)
}
"#;
    let out = run_in(&dir, "d1c_batch.mll", src, &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(
        out.2.contains("field `batch` is not supported"),
        "{}",
        dump(&out)
    );
}

/// Tensor được append (`n0`) không do argmax/sample của thân sinh ra, và thân
/// có op đọc thẳng cổng input `prompt`. Kiểm "append" chạy trước: lỗi là "must be the dest of".
#[test]
fn d1c_decode_appended_name_not_argmax_refused_must_be_dest() {
    let dir = CaseDir::new("d1c_decode");
    let src = r#"infer M {
    can_fail: true
    input prompt: i64[seq <= 8]
    output tokens: i64[gen <= 8]
    wte: f32[4, 4]
    h0: f32[1, 4]
    n0: i64[1, 1]
    sequence s from prompt {
        repeat 2 times {
            x = embedding(prompt, wte)
            a = argmax(h0)
            tokens.append(keep n0)
        }
    }
}
"#;
    let out = run_in(&dir, "d1c_decode.mll", src, &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(
        out.2.contains("appended tensor n0 must be the dest of"),
        "{}",
        dump(&out)
    );
}

// ---------------------------------------------------------------------------
// Số thập phân có chữ số khác 0 mà đọc thành 0.0 f64
// ---------------------------------------------------------------------------

/// Chương trình train với `lr` đặt bằng `lr_text` (có memory và backward).
fn adam_lr_program(lr_text: &str) -> String {
    format!(
        "train T on C {{\n    can_fail: true\n    memory: TrainMemory {{\n        budget: 1 GiB\n    }}\n    optimizer: AdamW {{\n        lr: {lr_text}\n        weight_decay: 0.0\n    }}\n    w: f32[2, 2]\n    s = sum(w)\n    backward(s)\n}}\n"
    )
}

/// `lr: 0.` + 400 số 0 + `1` làm tròn về 0.0 f64, có chữ số khác 0: U-0102 "float literal
/// is too small", mã thoát 1, không in gì.
#[test]
fn a1_lr_literal_400_zeros_refused_u0102_float_too_small() {
    let dir = CaseDir::new("a1_400");
    let tiny = format!("0.{}1", "0".repeat(400));
    let src = adam_lr_program(&tiny);
    let out = run_in(&dir, "a1_400.mll", &src, &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.1.is_empty(), "stdout phải rỗng:\n{}", dump(&out));
    assert!(out.2.contains("U-0102"), "{}", dump(&out));
    assert!(
        out.2.contains("float literal is too small"),
        "{}",
        dump(&out)
    );
}

/// Đối chứng: 50 số 0 vẫn khác 0 ở f64 nên không bị U-0102; f32 làm tròn về 0 nên U-0206.
#[test]
fn a1_lr_literal_50_zeros_still_u0206() {
    let dir = CaseDir::new("a1_50");
    let tiny = format!("0.{}1", "0".repeat(50));
    let src = adam_lr_program(&tiny);
    let out = run_in(&dir, "a1_50.mll", &src, &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.1.is_empty(), "stdout phải rỗng:\n{}", dump(&out));
    assert!(out.2.contains("U-0206"), "{}", dump(&out));
    assert!(out.2.contains("too small for f32"), "{}", dump(&out));
    assert!(!out.2.contains("U-0102"), "{}", dump(&out));
}

// ---------------------------------------------------------------------------
// Đường dẫn và lỗi hệ điều hành khi đọc tok và checkpoint
// ---------------------------------------------------------------------------

/// File tok không có. D-0405 nêu đường dẫn và lỗi ENOENT của hệ điều hành.
#[test]
fn i1_missing_tok_file_names_path_and_os_cause() {
    let dir = CaseDir::new("i1_tok");
    let src = "dataset CorpusDS {\n    source: \"i1_missing_1225.tok\"\n    format: \"tok\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n}\ntrain TinyLM on CorpusDS {\n    can_fail: true\n    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[32, 2]\n    y = embedding(input, w)\n}\n";
    let out = run_in(&dir, "i1_tok.mll", src, &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.1.is_empty(), "stdout phải rỗng:\n{}", dump(&out));
    assert!(out.2.contains("D-0405"), "{}", dump(&out));
    assert!(
        out.2.contains("cannot read or write tok file "),
        "{}",
        dump(&out)
    );
    assert!(out.2.contains("i1_missing_1225.tok"), "{}", dump(&out));
    assert!(
        out.2.contains("No such file or directory"),
        "{}",
        dump(&out)
    );
}

/// File checkpoint không có. D-0406 nêu đường dẫn và lỗi ENOENT của hệ điều hành.
#[test]
fn i1_missing_checkpoint_file_names_path_and_os_cause() {
    let dir = CaseDir::new("i1_ckpt");
    let src = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: f32[2, 2]\n    z = copy(y)\n    load_checkpoint(\"i1_missing_1225.ckpt\")\n}\n";
    let out = run_in(&dir, "i1_ckpt.mll", src, &[]);
    assert_eq!(out.0, 1, "{}", dump(&out));
    assert!(out.1.is_empty(), "stdout phải rỗng:\n{}", dump(&out));
    assert!(out.2.contains("D-0406"), "{}", dump(&out));
    assert!(
        out.2.contains("cannot read or write checkpoint file "),
        "{}",
        dump(&out)
    );
    assert!(out.2.contains("i1_missing_1225.ckpt"), "{}", dump(&out));
    assert!(
        out.2.contains("No such file or directory"),
        "{}",
        dump(&out)
    );
}

//! Khoá cho năm lỗi đã sửa qua binary `mll run`:
//! A1 (đích khai `i64` giữ hạng khi gán `sample`), A2 (chỉ số vector của
//! `embedding` và `cross_entropy`), B1 (paged với D = 0 báo N-0043, không ICE),
//! B2 (embedding backward khi c·D = 0), B3 (`sample` với temperature rất nhỏ).
//! C1 nằm ở `crates/mll-backend-cpu/tests/gpu_matmul.rs`.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, read_checkpoint, write_checkpoint};
use mll_core::data::write_tok;
use mll_core::dtype::DType;

const LANES: [&str; 2] = ["ref", "fast"];

/// Thư mục tạm riêng của một ca; cwd của `mll` là thư mục này.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "mll_cli_fixes1230_{}_{tag}_{n}",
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

/// (mã thoát, stdout, stderr) của `mll run` trên chương trình `source`.
fn run_lane(dir: &CaseDir, source: &str, lane: &str) -> (i32, String, String) {
    run_lane_args(dir, source, lane, &[])
}

fn run_lane_args(dir: &CaseDir, source: &str, lane: &str, args: &[&str]) -> (i32, String, String) {
    let program = dir.path("prog.mll");
    std::fs::write(&program, source).expect("ghi chương trình");
    let out = Command::new(env!("CARGO_BIN_EXE_mll"))
        .current_dir(&dir.0)
        .arg("run")
        .args(args)
        .arg(&program)
        .env("MLL_KERNEL_PATH", lane)
        .output()
        .expect("chạy mll");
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

fn find<'a>(tensors: &'a [CheckpointTensor], name: &str) -> &'a CheckpointTensor {
    tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name}"))
}

fn i64_at(t: &CheckpointTensor, idx: usize) -> i64 {
    let bytes: [u8; 8] = t.data[idx * 8..idx * 8 + 8].try_into().expect("8 byte");
    i64::from_le_bytes(bytes)
}

/// A1: trong `repeat`, biến khai `i64[]`, `i64[1]`, `i64[1, 1]` gán lại từ `sample` (logits
/// `[1, 8]`) giữ hạng đã khai, không báo U-0203.
#[test]
fn declared_i64_destinations_keep_their_rank_when_sample_is_assigned() {
    let src = "infer M {\n    can_fail: true\n    input prompt: i64[seq <= 8]\n    output tokens: i64[gen <= 4]\n    wte: f32[8, 8]\n    lg: f32[1, 8]\n    load_checkpoint(\"w.ckpt\", wte, lg)\n    sequence s from prompt {\n        repeat 2 times {\n            x = embedding(s.last, wte)\n            s0: i64[]\n            s0 = sample(x, 1.0, 1, 0)\n            s1: i64[1]\n            s1 = sample(lg, 1.0, 1, 0)\n            s2: i64[1, 1]\n            s2 = sample(lg, 1.0, 1, 0)\n            tokens.append(keep s0)\n        }\n    }\n}\n";
    let mut eye = Vec::new();
    for r in 0..8 {
        for c in 0..8 {
            eye.push(if r == c { 1.0f32 } else { 0.0 });
        }
    }
    let lg = [0.5f32, -1.0, 2.0, 0.25, 0.0, -0.5, 1.5, -2.0];
    for lane in LANES {
        let dir = CaseDir::new(&format!("a1_{lane}"));
        write_checkpoint(
            &dir.path("w.ckpt"),
            &[
                f32_tensor("wte", &[8, 8], &eye),
                f32_tensor("lg", &[1, 8], &lg),
            ],
        )
        .expect("ghi w.ckpt");
        write_tok(&dir.path("prompt.tok"), &[1, 2, 3]).expect("ghi prompt");
        let prompt = format!("prompt={}", dir.path("prompt.tok").display());
        let (code, stdout, stderr) = run_lane_args(&dir, src, lane, &["--input", &prompt]);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        assert!(!stderr.contains("U-0203"), "{lane}: {stderr}");
    }
}

/// A2: chỉ số `topk` trên vector là chỉ số 1-D: `embedding` cho `[n, D]`, và
/// `cross_entropy` nhận đích 1-D đó.
#[test]
fn vector_index_gives_rows_and_feeds_cross_entropy() {
    let src = "train T on C {\n    can_fail: true\n    lg: f32[1, 4]\n    w: f32[4, 4]\n    y = argmax(lg)\n    z = embedding(y, w)\n    (v, i) = topk(z, 2)\n    u = embedding(i, w)\n    l = cross_entropy(u, i)\n    backward(l)\n    save_checkpoint(\"u.ckpt\", u)\n}\n";
    for lane in LANES {
        let dir = CaseDir::new(&format!("a2_{lane}"));
        let (code, stdout, stderr) = run_lane(&dir, src, lane);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        let tensors = read_checkpoint(&dir.path("u.ckpt")).expect("đọc u.ckpt");
        let u = find(&tensors, "u");
        assert_eq!(u.shape.as_slice(), &[2, 4], "{lane}: u phải là [n, D]");
    }
}

/// B1: paged với D = 0 báo lỗi shape N-0043, không còn ICE-0502.
#[test]
fn paged_zero_head_dim_is_a_shape_error_not_an_internal_error() {
    let attn = "train T on C {\n    can_fail: true\n    q: f32[2, 0]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    cl: i32[2, 1]\n    y = paged_attention(q, bt, ts, cl, 1.0, 1, 1, 4)\n}\n";
    let kvw = "train T on C {\n    can_fail: true\n    k: f32[2, 0]\n    v: f32[2, 0]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    tp: i32[2, 1]\n    paged_kv_write(k, v, bt, ts, tp, 1, 4)\n}\n";
    for (tag, src) in [("attn", attn), ("kvw", kvw)] {
        for lane in LANES {
            let dir = CaseDir::new(&format!("b1_{tag}_{lane}"));
            let (code, stdout, stderr) = run_lane(&dir, src, lane);
            let all = format!("{stdout}{stderr}");
            assert_eq!(code, 1, "{tag}/{lane}: {all}");
            assert!(all.contains("N-0043"), "{tag}/{lane}: {all}");
            assert!(!all.contains("ICE-0502"), "{tag}/{lane}: {all}");
        }
    }
}

/// B2: embedding backward khi c·D = 0 chạy được (không ICE-0502).
#[test]
fn embedding_backward_with_empty_rows_or_width_runs() {
    let empty_idx = "train T on C {\n    can_fail: true\n    idx: i64[2, 0]\n    wt: f32[5, 3]\n    y = embedding(idx, wt)\n    l = sum(y)\n    backward(l)\n}\n";
    let empty_width = "train T on C {\n    can_fail: true\n    idx: i64[2, 0]\n    wt: f32[5, 0]\n    y = embedding(idx, wt)\n    l = sum(y)\n    backward(l)\n}\n";
    for (tag, src) in [("c0", empty_idx), ("d0", empty_width)] {
        for lane in LANES {
            let dir = CaseDir::new(&format!("b2_{tag}_{lane}"));
            let (code, stdout, stderr) = run_lane(&dir, src, lane);
            assert_eq!(code, 0, "{tag}/{lane}: stdout={stdout:?} stderr={stderr:?}");
            assert!(!stderr.contains("ICE-0502"), "{tag}/{lane}: {stderr}");
        }
    }
}

/// B3: `sample` với temperature dương rất nhỏ (cả dưới chuẩn f32) không báo D-0401 và
/// chọn đúng chỉ số lớn nhất (chỉ số 1 của `[0.1, 3.0, -1.0, 0.5]`).
#[test]
fn sample_with_tiny_temperature_picks_the_maximum() {
    let x = [0.1f32, 3.0, -1.0, 0.5];
    for temp in ["1e-30", "1e-46", "4.9e-324"] {
        for top_k in ["0", "1"] {
            let src = format!(
                "train T on C {{\n    can_fail: true\n    x: f32[1, 4]\n    load_checkpoint(\"in.ckpt\", x)\n    y = sample(x, {temp}, {top_k}, 7)\n    save_checkpoint(\"s.ckpt\", y)\n}}\n"
            );
            for lane in LANES {
                let dir = CaseDir::new(&format!("b3_{temp}_{top_k}_{lane}"));
                write_checkpoint(&dir.path("in.ckpt"), &[f32_tensor("x", &[1, 4], &x)])
                    .expect("ghi đầu vào");
                let (code, stdout, stderr) = run_lane(&dir, &src, lane);
                let tag = format!("temp={temp} top_k={top_k} {lane}");
                assert_eq!(code, 0, "{tag}: stdout={stdout:?} stderr={stderr:?}");
                assert!(!stderr.contains("D-0401"), "{tag}: {stderr}");
                let tensors = read_checkpoint(&dir.path("s.ckpt")).expect("đọc s.ckpt");
                let y = find(&tensors, "y");
                assert_eq!(i64_at(y, 0), 1, "{tag}");
            }
        }
    }
}

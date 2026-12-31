//! Kiểm thử `mll run` cho hai cách viết chạy được mà rất dễ sai ý: dữ liệu thực nạp
//! từ checkpoint quên khai `input` nên bị huấn luyện, và `rope` thiếu số head trước
//! một `KvCache` nhiều head. Cả hai giữ kết quả cũ và có cảnh báo trên stderr.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, write_checkpoint};
use mll_core::data::write_tok;
use mll_core::dtype::DType;

/// Thư mục tạm riêng của một ca, xóa khi rơi khỏi phạm vi.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "mll_cli_fixes1226c_{}_{tag}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("tạo thư mục tạm của ca");
        CaseDir(dir)
    }

    /// stderr của `source`, chạy phải thành công.
    fn stderr_of(&self, source: &str, args: &[&str]) -> String {
        let program = self.0.join("p.mll");
        std::fs::write(&program, source).expect("ghi chương trình");
        let out = Command::new(env!("CARGO_BIN_EXE_mll"))
            .current_dir(&self.0)
            .arg("run")
            .args(args)
            .arg(&program)
            .output()
            .expect("chạy mll");
        let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
        assert!(out.status.success(), "{stderr}");
        stderr
    }
}

impl Drop for CaseDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tensor(name: &str, shape: [i64; 2], values: &[f32]) -> CheckpointTensor {
    CheckpointTensor {
        name: name.to_string(),
        dtype: DType::F32,
        shape: shape.to_vec(),
        data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// Hồi quy `t = x @ w`, cả ba tensor nằm trong `d.ckpt`.
fn regression(x: &str, t: &str, w: &str) -> (CaseDir, String) {
    let dir = CaseDir::new("trained");
    let tensors = [
        tensor("x", [2, 2], &[1.0, 2.0, -1.0, 0.5]),
        tensor("t", [2, 1], &[0.0, -2.5]),
        tensor("w", [2, 1], &[0.5, 0.25]),
    ];
    write_checkpoint(&dir.0.join("d.ckpt"), &tensors).expect("ghi checkpoint");
    let source = format!(
        "train R on C {{\n    can_fail: true\n    optimizer: AdamW {{ lr: 0.1 }}\n    epochs: 2\n    {x}: f32[2, 2]\n    {t}: f32[2, 1]\n    {w}\n    load_checkpoint(\"d.ckpt\")\n    y = x @ w\n    e = y - t\n    s = e * e\n    l = mean(s)\n    backward(l)\n}}\n"
    );
    (dir, source)
}

/// Dòng cảnh báo về tensor nạp từ file mà bị huấn luyện.
fn trained_warning(stderr: &str) -> Option<&str> {
    stderr
        .lines()
        .find(|l| l.starts_with("warning: ") && l.contains("will be changed by training"))
}

#[test]
fn loaded_data_without_input_is_warned_about_before_training() {
    let (dir, source) = regression("x", "t", "w: f32[2, 1]");
    let stderr = dir.stderr_of(&source, &[]);
    let warning = trained_warning(&stderr).unwrap_or_else(|| panic!("thiếu cảnh báo: {stderr}"));
    assert!(warning.starts_with("warning: x, t, w "), "{warning}");
    assert!(warning.contains("`input x: ...`"), "{warning}");

    // Lỗi ở bước đầu cũng không nuốt cảnh báo: nó ra trước vòng huấn luyện.
    let at = stderr.find(warning).expect("vị trí");
    assert!(
        at < stderr.find("release scratch").expect("trace"),
        "{stderr}"
    );
}

#[test]
fn only_the_forgotten_tensor_is_named() {
    let (dir, source) = regression("input x", "t", "w: f32[2, 1] = zeros()");
    let stderr = dir.stderr_of(&source, &[]);
    let warning = trained_warning(&stderr).unwrap_or_else(|| panic!("thiếu cảnh báo: {stderr}"));
    assert!(warning.starts_with("warning: t "), "{warning}");
}

#[test]
fn declared_data_and_initialized_parameters_are_not_warned_about() {
    let (dir, source) = regression("input x", "input t", "w: f32[2, 1] = zeros()");
    let stderr = dir.stderr_of(&source, &[]);
    assert_eq!(trained_warning(&stderr), None, "{stderr}");
}

/// Vòng sinh token có `KvCache` `heads` head; `rope` là đối số cuối của hai lời gọi.
fn rope_warning(cache_heads: u32, rope_heads: &str, table: u32) -> Vec<String> {
    let dir = CaseDir::new("rope");
    write_tok(&dir.0.join("p.tok"), &[1, 2, 3]).expect("ghi prompt");
    let head_dim = 8 / cache_heads;
    let source = format!(
        "infer G {{\n    can_fail: true\n    input prompt: i64[seq <= 3]\n    output tokens: i64[gen <= 2]\n    wte: f32[8, 8]\n    ct: f32[8, {table}]\n    st: f32[8, {table}]\n    sequence s from prompt {{\n        kv: KvCache {{ heads: {cache_heads}, head_dim: {head_dim}, max_tokens: 4 }}\n        repeat 2 times {{\n            x = embedding(s.last, wte)\n            c = embedding(s.pos, ct)\n            d = embedding(s.pos, st)\n            q = rope(x, c, d{rope_heads})\n            k = rope(x, c, d{rope_heads})\n            kv.append(keep k, keep x)\n            y = attend(q, kv, 0.5)\n            next = argmax(y)\n            tokens.append(keep next)\n        }}\n    }}\n}}\n"
    );
    dir.stderr_of(&source, &["--input", "prompt=p.tok"])
        .lines()
        .filter(|l| l.starts_with("warning: ") && l.contains("rope"))
        .map(str::to_string)
        .collect()
}

#[test]
fn rope_without_heads_before_a_multi_head_cache_is_warned_about() {
    let warnings = rope_warning(2, "", 4);
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    for part in [
        "q, k",
        "KvCache has 2 heads",
        "rope(x, cos, sin, 2)",
        "14:13",
    ] {
        assert!(warnings[0].contains(part), "thiếu {part:?}: {warnings:?}");
    }
}

#[test]
fn matching_rope_heads_are_not_warned_about() {
    assert_eq!(rope_warning(2, ", 2", 2), Vec::<String>::new());
    assert_eq!(rope_warning(1, "", 4), Vec::<String>::new());
}

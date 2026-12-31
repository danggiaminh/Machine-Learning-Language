//! Sinh mã tùy chọn qua binary `mll run` (`MLL_CODEGEN`, D-0404).
//!
//! - Không cần feature: `MLL_CODEGEN` sai giá trị báo D-0404; `cranelift`/`llvm`
//!   trên bản build thiếu feature báo D-0404 kèm `--features`.
//! - `jit-cranelift`: chuỗi element-wise f32 và AdamW với `fast` nằm trong dung sai
//!   so với `off`; làn `ref` trùng bit với `ref` không sinh mã.
//! - `jit-llvm`: cùng các ca như trên, cho LLVM 22.
//!
//! Kết quả đo được được in ra `eprintln!` (chạy với `--nocapture` để thấy).

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, read_checkpoint};
use mll_core::dtype::DType;

/// Thư mục tạm riêng của một ca; cwd của `mll` là thư mục này.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir =
            std::env::temp_dir().join(format!("mll_cli_codegen_{}_{tag}_{n}", std::process::id()));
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

/// Chạy `mll run` trên `source` với làn `kernel` và `MLL_CODEGEN` = `codegen`
/// (`None` nghĩa là không đặt biến). Trả về (mã thoát, stdout, stderr).
fn run_mll(
    dir: &CaseDir,
    source: &str,
    kernel: &str,
    codegen: Option<&str>,
) -> (i32, String, String) {
    let program = dir.path("prog.mll");
    std::fs::write(&program, source).expect("ghi chương trình");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mll"));
    command
        .current_dir(&dir.0)
        .arg("run")
        .arg(&program)
        .env("MLL_KERNEL_PATH", kernel)
        .env_remove("MLL_CODEGEN");
    if let Some(mode) = codegen {
        command.env("MLL_CODEGEN", mode);
    }
    let out = command.output().expect("chạy mll");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Chạy và yêu cầu thành công; trả về stderr để tiện in chẩn đoán.
fn run_ok(dir: &CaseDir, source: &str, kernel: &str, codegen: Option<&str>) {
    let (code, stdout, stderr) = run_mll(dir, source, kernel, codegen);
    assert_eq!(
        code, 0,
        "mll run thất bại ({kernel}, {codegen:?})\nstdout:\n{stdout}\nstderr:\n{stderr}"
    );
}

fn f32_values(dir: &CaseDir, file: &str, name: &str) -> Vec<f32> {
    let tensors: Vec<CheckpointTensor> =
        read_checkpoint(&dir.path(file)).unwrap_or_else(|e| panic!("đọc {file}: {e:?}"));
    let t = tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("{file} thiếu tensor {name}"));
    assert_eq!(t.dtype, DType::F32, "{name} phải là f32");
    t.data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

fn bits_equal(a: &[f32], b: &[f32]) -> Option<usize> {
    if a.len() != b.len() {
        return Some(a.len().min(b.len()));
    }
    a.iter()
        .zip(b)
        .position(|(x, y)| x.to_bits() != y.to_bits())
}

/// Sai số lớn nhất theo `|g - r| / max(1, |r|)`; trả về (sai số, chỉ số).
#[cfg(any(feature = "jit-cranelift", feature = "jit-llvm"))]
fn max_rel_err(got: &[f32], want: &[f32]) -> (f64, usize) {
    assert_eq!(got.len(), want.len(), "khác số phần tử");
    let mut worst = (0.0f64, 0usize);
    for (i, (g, r)) in got.iter().zip(want).enumerate() {
        assert!(
            g.is_finite() && r.is_finite(),
            "giá trị không hữu hạn tại {i}"
        );
        let err = (f64::from(*g) - f64::from(*r)).abs() / f64::from(r.abs()).max(1.0);
        if err > worst.0 {
            worst = (err, i);
        }
    }
    worst
}

/// Chuỗi element-wise f32 cỡ 8192 phần tử (≥ 4096), có tensor trung gian `y`
/// được đọc lại sau chuỗi (`q = z * y`, `z = y - b`) và được lưu cùng `q`.
const EW_CHAIN: &str = r#"train Ew on Corpus {
    can_fail: true
    a: f32[64, 128] = normal(1.0, 11)
    b: f32[64, 128] = normal(1.0, 12)
    c: f32[64, 128] = normal(0.25, 13)
    m = a * b
    n = m + c
    r = relu(n)
    y = scale(r, 0.5)
    z = y - b
    q = z * y
    save_checkpoint("ew.ckpt", y, q)
}
"#;

/// Huấn luyện nhỏ có AdamW: 20 bước trên một tham số 8192 phần tử.
#[cfg(any(feature = "jit-cranelift", feature = "jit-llvm"))]
const ADAMW_TRAIN: &str = r#"train Fit on Corpus {
    can_fail: true
    optimizer: AdamW { lr: 0.01, weight_decay: 0.1 }
    epochs: 20
    w: f32[64, 128] = normal(1.0, 14)
    h = w * w
    g = scale(h, 0.5)
    l = mean(g)
    backward(l)
    save_checkpoint("w.ckpt", w)
}
"#;

/// Kiểm chuỗi element-wise: `codegen` so với `off`, cùng làn `fast`, dung sai `tol`.
#[cfg(any(feature = "jit-cranelift", feature = "jit-llvm"))]
fn check_elementwise_within(codegen: &str, tol: f64) {
    let off = CaseDir::new("ew_off");
    run_ok(&off, EW_CHAIN, "fast", None);
    let on = CaseDir::new(&format!("ew_{codegen}"));
    run_ok(&on, EW_CHAIN, "fast", Some(codegen));
    for name in ["y", "q"] {
        let want = f32_values(&off, "ew.ckpt", name);
        let got = f32_values(&on, "ew.ckpt", name);
        let (err, at) = max_rel_err(&got, &want);
        eprintln!("[{codegen}] ew {name}: sai số tối đa {err:e} tại {at}");
        assert!(
            err <= tol,
            "[{codegen}] ew {name}: sai số {err:e} > {tol:e} tại {at}"
        );
    }
}

/// Làn `ref` không chịu tác động của sinh mã: phải trùng bit với `ref` không sinh mã.
#[cfg(any(feature = "jit-cranelift", feature = "jit-llvm"))]
fn check_ref_bit_identical(codegen: &str) {
    let off = CaseDir::new("ref_off");
    run_ok(&off, EW_CHAIN, "ref", None);
    let on = CaseDir::new(&format!("ref_{codegen}"));
    run_ok(&on, EW_CHAIN, "ref", Some(codegen));
    for name in ["y", "q"] {
        let want = f32_values(&off, "ew.ckpt", name);
        let got = f32_values(&on, "ew.ckpt", name);
        assert_eq!(
            bits_equal(&got, &want),
            None,
            "[{codegen}] ref {name} khác bit"
        );
    }
}

/// AdamW sau 20 bước: sai số của tham số và checkpoint so với `off`.
#[cfg(any(feature = "jit-cranelift", feature = "jit-llvm"))]
fn check_adamw_within(codegen: &str, tol: f64) {
    let off = CaseDir::new("adamw_off");
    run_ok(&off, ADAMW_TRAIN, "fast", None);
    let on = CaseDir::new(&format!("adamw_{codegen}"));
    run_ok(&on, ADAMW_TRAIN, "fast", Some(codegen));
    let want = f32_values(&off, "w.ckpt", "w");
    let got = f32_values(&on, "w.ckpt", "w");
    let (err, at) = max_rel_err(&got, &want);
    eprintln!("[{codegen}] adamw checkpoint w sau 20 bước: sai số tối đa {err:e} tại {at}");
    assert!(
        err <= tol,
        "[{codegen}] adamw: sai số {err:e} > {tol:e} tại {at}"
    );
}

/// Giá trị `key=N` trong dòng `codegen: ...` cuối stderr.
#[cfg(any(feature = "jit-cranelift", feature = "jit-llvm"))]
fn codegen_field(stderr: &str, key: &str) -> Option<u64> {
    let line = stderr.lines().rev().find(|l| l.starts_with("codegen: "))?;
    line.split_whitespace()
        .find_map(|tok| tok.strip_prefix(key)?.strip_prefix('=')?.parse().ok())
}

/// Dòng trạng thái: đúng một dòng `codegen: ...`; làn fast gộp được chuỗi
/// element-wise, làn ref thì không gộp.
#[cfg(any(feature = "jit-cranelift", feature = "jit-llvm"))]
fn check_status_line(codegen: &str) {
    let fast = CaseDir::new(&format!("status_fast_{codegen}"));
    let (code, _out, err) = run_mll(&fast, EW_CHAIN, "fast", Some(codegen));
    assert_eq!(code, 0, "mll run thất bại:\n{err}");
    let lines = err.lines().filter(|l| l.starts_with("codegen: ")).count();
    assert_eq!(lines, 1, "phải có đúng một dòng codegen:\n{err}");
    let tag = format!("codegen: backend={codegen} lane=fast ");
    assert!(err.contains(&tag), "thiếu dòng trạng thái:\n{err}");
    let groups = codegen_field(&err, "fused_groups").expect("thiếu fused_groups");
    let ops = codegen_field(&err, "fused_ops").expect("thiếu fused_ops");
    assert!(groups >= 1, "chuỗi element-wise không được gộp:\n{err}");
    assert!(
        ops >= groups,
        "fused_ops {ops} < fused_groups {groups}:\n{err}"
    );

    let rf = CaseDir::new(&format!("status_ref_{codegen}"));
    let (code, _out, err_ref) = run_mll(&rf, EW_CHAIN, "ref", Some(codegen));
    assert_eq!(code, 0, "mll run thất bại (ref):\n{err_ref}");
    let tag_ref = format!("codegen: backend={codegen} lane=ref fused_groups=0 fused_ops=0 ");
    assert!(
        err_ref.contains(&tag_ref),
        "làn ref không được gộp:\n{err_ref}"
    );
}

// ---------- Không cần feature ----------

#[test]
fn unknown_codegen_value_is_d0404() {
    let dir = CaseDir::new("bad_value");
    let (code, _out, err) = run_mll(&dir, EW_CHAIN, "fast", Some("foo"));
    assert_ne!(code, 0, "MLL_CODEGEN=foo phải lỗi");
    assert!(err.contains("D-0404"), "thiếu D-0404:\n{err}");
    assert!(
        err.contains("MLL_CODEGEN"),
        "thông báo không nêu biến:\n{err}"
    );
}

#[cfg(not(feature = "jit-cranelift"))]
#[test]
fn cranelift_without_feature_is_d0404_with_hint() {
    let dir = CaseDir::new("cl_nofeat");
    let (code, _out, err) = run_mll(&dir, EW_CHAIN, "fast", Some("cranelift"));
    assert_ne!(code, 0, "cranelift không có feature phải lỗi");
    assert!(err.contains("D-0404"), "thiếu D-0404:\n{err}");
    assert!(
        err.contains("--features jit-cranelift"),
        "thiếu gợi ý feature:\n{err}"
    );
}

#[cfg(not(feature = "jit-llvm"))]
#[test]
fn llvm_without_feature_is_d0404_with_hint() {
    let dir = CaseDir::new("llvm_nofeat");
    let (code, _out, err) = run_mll(&dir, EW_CHAIN, "fast", Some("llvm"));
    assert_ne!(code, 0, "llvm không có feature phải lỗi");
    assert!(err.contains("D-0404"), "thiếu D-0404:\n{err}");
    assert!(
        err.contains("--features jit-llvm"),
        "thiếu gợi ý feature:\n{err}"
    );
}

#[test]
fn codegen_off_is_the_default() {
    let a = CaseDir::new("def");
    let b = CaseDir::new("off");
    run_ok(&a, EW_CHAIN, "fast", None);
    run_ok(&b, EW_CHAIN, "fast", Some("off"));
    let x = f32_values(&a, "ew.ckpt", "q");
    let y = f32_values(&b, "ew.ckpt", "q");
    assert_eq!(
        bits_equal(&x, &y),
        None,
        "MLL_CODEGEN không đặt phải trùng bit với off"
    );
}

#[test]
fn codegen_off_prints_no_status_line() {
    let dir = CaseDir::new("status_off");
    let (code, _out, err) = run_mll(&dir, EW_CHAIN, "fast", Some("off"));
    assert_eq!(code, 0, "mll run thất bại:\n{err}");
    assert!(
        !err.contains("codegen:"),
        "off không được in dòng codegen:\n{err}"
    );
}

// ---------- jit-cranelift ----------

#[cfg(feature = "jit-cranelift")]
#[test]
fn cranelift_elementwise_within_tolerance() {
    check_elementwise_within("cranelift", 1e-6);
}

#[cfg(feature = "jit-cranelift")]
#[test]
fn cranelift_ref_lane_bit_identical() {
    check_ref_bit_identical("cranelift");
}

#[cfg(feature = "jit-cranelift")]
#[test]
fn cranelift_adamw_training_within_tolerance() {
    check_adamw_within("cranelift", 1e-5);
}

#[cfg(feature = "jit-cranelift")]
#[test]
fn cranelift_status_line_reports_fusion() {
    check_status_line("cranelift");
}

// ---------- jit-llvm ----------

#[cfg(feature = "jit-llvm")]
#[test]
fn llvm_elementwise_within_tolerance() {
    check_elementwise_within("llvm", 1e-6);
}

#[cfg(feature = "jit-llvm")]
#[test]
fn llvm_ref_lane_bit_identical() {
    check_ref_bit_identical("llvm");
}

#[cfg(feature = "jit-llvm")]
#[test]
fn llvm_adamw_training_within_tolerance() {
    check_adamw_within("llvm", 1e-5);
}

#[cfg(feature = "jit-llvm")]
#[test]
fn llvm_status_line_reports_fusion() {
    check_status_line("llvm");
}

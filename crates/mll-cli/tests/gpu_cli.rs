//! `MLL_KERNEL_PATH=gpu` qua binary `mll`: lỗi N-0044 khi không dùng được GPU (không lùi về CPU),
//! và một chương trình có matmul đủ lớn chạy trên GPU thật khi máy có.
//!
//! Máy không có GPU: ca chạy thật in `SKIP`; đặt `MLL_REQUIRE_GPU=1` để thiếu GPU là lỗi.

use std::path::PathBuf;
use std::process::Command;

use mll_core::checkpoint::{CheckpointTensor, write_checkpoint};
use mll_core::dtype::DType;

struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        let dir = std::env::temp_dir().join(format!("mll-gpu-cli-{tag}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create case dir");
        CaseDir(dir)
    }
}

impl Drop for CaseDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Matmul 512^3: trên ngưỡng lên GPU.
const BIG: &str = "train Big on Corpus {
    can_fail: true
    a: f32[512, 512]
    b: f32[512, 512]
    c = a @ b
}
";

struct Outcome {
    code: Option<i32>,
    stdout: String,
    stderr: String,
}

fn run(dir: &CaseDir, envs: &[(&str, &str)]) -> Outcome {
    let file = dir.0.join("big.mll");
    std::fs::write(&file, BIG).expect("write program");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mll"));
    cmd.args(["run", "--no-tensors"])
        .arg(&file)
        .env_remove("MLL_KERNEL_PATH")
        .env_remove("VK_DRIVER_FILES")
        .env_remove("VK_ADD_DRIVER_FILES")
        .env_remove("VK_ICD_FILENAMES");
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("spawn mll");
    Outcome {
        code: out.status.code(),
        stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
    }
}

/// Lỗi có mã, nêu cách chạy trên CPU, không in kết quả nào.
fn assert_unavailable(o: &Outcome) {
    assert_eq!(o.code, Some(1), "{}\n{}", o.stdout, o.stderr);
    assert!(o.stderr.contains("N-0044"), "{}", o.stderr);
    assert!(o.stderr.contains("MLL_KERNEL_PATH=ref"), "{}", o.stderr);
    assert!(o.stdout.is_empty(), "không được có kết quả: {}", o.stdout);
}

fn with_icd(icd: &str) -> [(&str, &str); 3] {
    [
        ("MLL_KERNEL_PATH", "gpu"),
        ("VK_ICD_FILENAMES", icd),
        ("VK_DRIVER_FILES", icd),
    ]
}

#[test]
fn gpu_without_driver_is_n0044() {
    let dir = CaseDir::new("nodriver");
    let empty = dir.0.join("empty-icd.json");
    std::fs::write(&empty, "").expect("write icd");
    let icd = empty.to_str().expect("utf-8 temp path");
    assert_unavailable(&run(&dir, &with_icd(icd)));
}

#[test]
fn gpu_with_only_llvmpipe_is_n0044() {
    let lvp = "/usr/share/vulkan/icd.d/lvp_icd.x86_64.json";
    if !std::path::Path::new(lvp).is_file() {
        eprintln!("SKIP: không có {lvp}");
        return;
    }
    let dir = CaseDir::new("lvp");
    assert_unavailable(&run(&dir, &with_icd(lvp)));
}

#[test]
fn gpu_runs_a_large_matmul() {
    let dir = CaseDir::new("real");
    let o = run(&dir, &[("MLL_KERNEL_PATH", "gpu")]);
    if o.code != Some(0) && std::env::var_os("MLL_REQUIRE_GPU").is_none() {
        assert_unavailable(&o);
        // Chỉ bỏ qua khi máy không có GPU; lane hỏng trên máy có GPU phải làm test đỏ.
        let absent = [
            "built without Vulkan",
            "no Vulkan driver installed or visible) (VkResult -9)",
            "no Vulkan compute GPU found",
        ];
        assert!(
            absent.iter().any(|m| o.stderr.contains(m)),
            "lane gpu hỏng: {}",
            o.stderr
        );
        eprintln!("SKIP: máy không có GPU dùng được:\n{}", o.stderr);
        return;
    }
    assert_eq!(o.code, Some(0), "{}", o.stderr);
    assert!(
        o.stderr.contains("gpu: 1 matmul call(s) on "),
        "matmul phải chạy trên GPU: {}",
        o.stderr
    );
}

/// Số dưới chuẩn nạp từ checkpoint giữ nguyên bit trong bộ nhớ. CPU đọc chúng là 0 (DAZ), nên
/// làn gpu cũng phải vậy: nếu shader giữ chúng thì tích với 1e30 thành số thường, lệch hẳn `ref`.
#[test]
fn gpu_reads_denormal_inputs_as_zero_like_the_cpu() {
    let dir = CaseDir::new("denormal");
    let n = 512usize;
    let tensor = |name: &str, bits: u32| CheckpointTensor {
        name: name.to_string(),
        dtype: DType::F32,
        shape: vec![n as i64, n as i64],
        data: bits.to_le_bytes().repeat(n * n),
    };
    write_checkpoint(
        &dir.0.join("in.ckpt"),
        &[tensor("a", 0x0040_0000), tensor("b", 1.0e30f32.to_bits())],
    )
    .expect("write checkpoint");
    let program = "train T on C {\n    can_fail: true\n    a: f32[512, 512]\n    b: f32[512, 512]\n    load_checkpoint(\"in.ckpt\", a, b)\n    c = a @ b\n    s = sum(c)\n}\n";
    let file = dir.0.join("denormal.mll");
    std::fs::write(&file, program).expect("write program");
    for lane in ["ref", "gpu"] {
        let out = Command::new(env!("CARGO_BIN_EXE_mll"))
            .arg("run")
            .arg(&file)
            .env("MLL_KERNEL_PATH", lane)
            .output()
            .expect("spawn mll");
        let stdout = String::from_utf8_lossy(&out.stdout);
        let stderr = String::from_utf8_lossy(&out.stderr);
        if lane == "gpu" && !out.status.success() && std::env::var_os("MLL_REQUIRE_GPU").is_none() {
            assert!(stderr.contains("N-0044"), "{stderr}");
            eprintln!("SKIP: máy không có GPU dùng được:\n{stderr}");
            return;
        }
        assert!(out.status.success(), "{lane}: {stderr}");
        if lane == "gpu" {
            assert!(stderr.contains("gpu: 1 matmul call(s) on "), "{stderr}");
        }
        let sum = stdout.lines().find(|l| l.starts_with("s = sum(c): "));
        assert_eq!(sum, Some("s = sum(c): [0.0]"), "{lane}");
    }
}

#[test]
fn unknown_kernel_path_names_gpu() {
    let dir = CaseDir::new("unknown");
    let o = run(&dir, &[("MLL_KERNEL_PATH", "cuda")]);
    assert_eq!(o.code, Some(1), "{}", o.stderr);
    assert!(o.stderr.contains("D-0404"), "{}", o.stderr);
    assert!(
        o.stderr.contains("expected ref, fast or gpu"),
        "{}",
        o.stderr
    );
}

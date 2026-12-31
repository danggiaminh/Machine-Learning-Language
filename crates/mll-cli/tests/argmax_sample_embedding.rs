//! Kiểm thử `argmax` và `sample` khi kết quả đi vào `embedding`, và các lỗi
//! hình dạng của chúng (mục 3 của đợt sửa).
//!
//! Chạy binary thật qua `CARGO_BIN_EXE_mll`. Mỗi ca chạy cả hai làn
//! (`MLL_KERNEL_PATH=ref` và `fast`). Đầu vào mặc định của driver: f32 điền
//! chỉ số phẳng + 1, nên `lg = [1, 2, 3, 4]` và `w f32[4, 2]` là
//! `[[1, 2], [3, 4], [5, 6], [7, 8]]`; argmax(lg) = 3 và `z = embedding(3, w) = [7, 8]`.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, read_checkpoint, write_checkpoint};
use mll_core::dtype::DType;

const LANES: [&str; 2] = ["ref", "fast"];

/// Thư mục tạm riêng của một ca; cwd của `mll` là thư mục này.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "mll_cli_argmax_sample_{}_{tag}_{n}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("tạo thư mục tạm của ca");
        CaseDir(dir)
    }
}

impl Drop for CaseDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Ghi `source` thành `prog.mll` rồi chạy `mll run` với làn `lane`.
/// Trả về (mã thoát, stdout, stderr).
fn run_lane(dir: &CaseDir, source: &str, lane: &str) -> (i32, String, String) {
    let program = dir.0.join("prog.mll");
    std::fs::write(&program, source).expect("ghi chương trình");
    let out = Command::new(env!("CARGO_BIN_EXE_mll"))
        .current_dir(&dir.0)
        .arg("run")
        .arg(&program)
        .env("MLL_KERNEL_PATH", lane)
        .output()
        .expect("chạy binary mll");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn tensor<'a>(tensors: &'a [CheckpointTensor], name: &str) -> &'a CheckpointTensor {
    tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name} trong checkpoint"))
}

fn f32s(t: &CheckpointTensor) -> Vec<f32> {
    let (chunks, rest) = t.data.as_chunks::<4>();
    assert!(
        rest.is_empty(),
        "{}: độ dài dữ liệu không chia hết cho 4",
        t.name
    );
    chunks.iter().map(|c| f32::from_le_bytes(*c)).collect()
}

fn i64s(t: &CheckpointTensor) -> Vec<i64> {
    let (chunks, rest) = t.data.as_chunks::<8>();
    assert!(
        rest.is_empty(),
        "{}: độ dài dữ liệu không chia hết cho 8",
        t.name
    );
    chunks.iter().map(|c| i64::from_le_bytes(*c)).collect()
}

/// Kiểm tensor f32 có shape và giá trị gần đúng (sai số tuyệt đối `tol`).
fn assert_f32_close(t: &CheckpointTensor, shape: &[i64], want: &[f32], tol: f32) {
    assert_eq!(t.dtype, DType::F32, "{}", t.name);
    assert_eq!(t.shape, shape, "{}", t.name);
    let got = f32s(t);
    assert_eq!(got.len(), want.len(), "{}", t.name);
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() <= tol, "{}: {got:?} khác {want:?}", t.name);
    }
}

/// Kiểm tensor f32 khớp đúng từng giá trị (giá trị dyadic nhỏ nên không sai số).
fn assert_f32_exact(t: &CheckpointTensor, shape: &[i64], want: &[f32]) {
    assert_f32_close(t, shape, want, 0.0);
}

fn assert_i64_exact(t: &CheckpointTensor, shape: &[i64], want: &[i64]) {
    assert_eq!(t.dtype, DType::I64, "{}", t.name);
    assert_eq!(t.shape, shape, "{}", t.name);
    assert_eq!(i64s(t), want, "{}", t.name);
}

/// `wte` là hoán vị t -> t+1 (một ô 1000 mỗi hàng) và `lg` one-hot tại 2, nên
/// chuỗi token sinh ra là 3 4 5 6, với mọi `top_k`.
fn permutation_weights() -> Vec<CheckpointTensor> {
    let mut wte = vec![0.0f32; 64];
    for t in 0..8 {
        wte[t * 8 + (t + 1) % 8] = 1000.0;
    }
    let mut lg = vec![0.0f32; 8];
    lg[2] = 1000.0;
    [
        ("wte", vec![8, 8], wte),
        ("lg", vec![1, 8], lg),
        ("zz", vec![1, 8], vec![0.0; 8]),
    ]
    .into_iter()
    .map(|(name, shape, vals)| CheckpointTensor {
        name: name.to_string(),
        dtype: DType::F32,
        shape,
        data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    })
    .collect()
}

const ARGMAX_EMBED_SAVE: &str = "train T on C {\n    can_fail: true\n    lg: f32[1, 4]\n    w: f32[4, 2]\n    y = argmax(lg)\n    z = embedding(y, w)\n    z2 = z + z\n    s = softmax(z)\n    save_checkpoint(\"a.ckpt\", y, z, z2, s)\n}\n";

#[test]
fn argmax_index_feeds_embedding_and_checkpoint_keeps_shapes() {
    for lane in LANES {
        let dir = CaseDir::new(&format!("c1_{lane}"));
        let (code, stdout, stderr) = run_lane(&dir, ARGMAX_EMBED_SAVE, lane);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        assert!(
            stdout.contains("checkpoint saved (a.ckpt, 4 tensors)"),
            "{lane}: {stdout:?}"
        );
        let tensors = read_checkpoint(&dir.0.join("a.ckpt")).expect("đọc a.ckpt");
        assert_i64_exact(tensor(&tensors, "y"), &[], &[3]);
        assert_f32_exact(tensor(&tensors, "z"), &[2], &[7.0, 8.0]);
        assert_f32_exact(tensor(&tensors, "z2"), &[2], &[14.0, 16.0]);
        assert_f32_close(
            tensor(&tensors, "s"),
            &[2],
            &[0.268_941_4, 0.731_058_6],
            1e-5,
        );
    }
}

#[test]
fn argmax_checkpoint_loads_back_with_same_four_tensors() {
    for lane in LANES {
        let dir = CaseDir::new(&format!("c1_load_{lane}"));
        let (code, stdout, stderr) = run_lane(&dir, ARGMAX_EMBED_SAVE, lane);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        let load = ARGMAX_EMBED_SAVE.replace(
            "save_checkpoint(\"a.ckpt\", y, z, z2, s)",
            "load_checkpoint(\"a.ckpt\", y, z, z2, s)",
        );
        let (code, stdout, stderr) = run_lane(&dir, &load, lane);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        assert!(
            stdout.contains("checkpoint loaded (a.ckpt, 4 tensors)"),
            "{lane}: {stdout:?}"
        );
    }
}

#[test]
fn sample_top_one_index_feeds_second_embedding() {
    let src = "train T on C {\n    can_fail: true\n    lg: f32[1, 4]\n    w: f32[4, 2]\n    y = argmax(lg)\n    z = embedding(y, w)\n    s = sample(z, 1.0, 1, 0)\n    u = embedding(s, w)\n    save_checkpoint(\"b.ckpt\", z, s, u)\n}\n";
    for lane in LANES {
        let dir = CaseDir::new(&format!("c2_{lane}"));
        let (code, stdout, stderr) = run_lane(&dir, src, lane);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        assert!(
            stdout.contains("s = sample(z, 1, 1, 0): [1]"),
            "{lane}: {stdout:?}"
        );
        let tensors = read_checkpoint(&dir.0.join("b.ckpt")).expect("đọc b.ckpt");
        assert_f32_exact(tensor(&tensors, "z"), &[2], &[7.0, 8.0]);
        assert_i64_exact(tensor(&tensors, "s"), &[], &[1]);
        assert_f32_exact(tensor(&tensors, "u"), &[2], &[3.0, 4.0]);
    }
}

#[test]
fn stacked_embedding_sample_gives_rank_two_index() {
    let src = "train T on C {\n    can_fail: true\n    idx: i64[1, 1]\n    w: f32[4, 3]\n    z = embedding(idx, w)\n    s = sample(z, 1.0, 1, 0)\n    save_checkpoint(\"e.ckpt\", s)\n}\n";
    for lane in LANES {
        let dir = CaseDir::new(&format!("c3_{lane}"));
        let (code, stdout, stderr) = run_lane(&dir, src, lane);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        let tensors = read_checkpoint(&dir.0.join("e.ckpt")).expect("đọc e.ckpt");
        assert_i64_exact(tensor(&tensors, "s"), &[1, 1], &[2]);
    }
}

#[test]
fn sample_top_one_feeds_cross_entropy_in_infer() {
    let src = "infer M {\n    can_fail: true\n    lg: f32[1, 4]\n    logits2: f32[1, 4]\n    y = sample(lg, 1.0, 1, 0)\n    loss = cross_entropy(logits2, y)\n}\n";
    for lane in LANES {
        let dir = CaseDir::new(&format!("c4_{lane}"));
        let (code, stdout, stderr) = run_lane(&dir, src, lane);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        assert!(
            stdout.contains("y = sample(lg, 1, 1, 0): [3]"),
            "{lane}: {stdout:?}"
        );
        assert!(
            stdout.contains("loss = cross_entropy(logits2, y): [0.4]"),
            "{lane}: {stdout:?}"
        );
    }
}

#[test]
fn argmax_index_out_of_declared_rows_is_d0401_without_internal_names() {
    let src = "train T on C {\n    can_fail: true\n    lg: f32[1, 4]\n    w: f32[2, 2]\n    y = argmax(lg)\n    z = embedding(y, w)\n}\n";
    for lane in LANES {
        let dir = CaseDir::new(&format!("c5_{lane}"));
        let (code, stdout, stderr) = run_lane(&dir, src, lane);
        assert_eq!(code, 1, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "{lane}: {stdout:?}");
        assert!(
            stderr.contains(
                "D-0401: runtime data outside declared bounds: embedding: `y` has value 3 at position 0, outside [0, 2)"
            ),
            "{lane}: {stderr:?}"
        );
        assert!(stderr.contains("span: 6:5"), "{lane}: {stderr:?}");
    }
}

#[test]
fn argmax_embedding_matmul_with_rank_one_operand_is_u0203() {
    let src = "train T on C {\n    can_fail: true\n    lg: f32[1, 4]\n    w: f32[4, 2]\n    v: f32[2, 4]\n    y = argmax(lg)\n    z = embedding(y, w)\n    out = z @ v\n}\n";
    let dir = CaseDir::new("c6_matmul");
    let (code, stdout, stderr) = run_lane(&dir, src, "ref");
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains(
            "U-0203: shape mismatch: matmul operands must be 2-D tensors, found f32[2] @ f32[2, 4]"
        ),
        "{stderr:?}"
    );
    assert!(stderr.contains("span: 8:11"), "{stderr:?}");
}

/// `y` từ `argmax` là vô hướng; `sample` một hàng gán lại `y` giữ hạng đó, với
/// mọi `top_k`, cả khi `backward` tách mỗi lần gán thành một phiên bản.
#[test]
fn reassigning_sample_over_argmax_name_keeps_the_scalar_shape() {
    for (k, tail) in [
        (1, ""),
        (3, ""),
        (1, "    loss = sum(z)\n    backward(loss)\n"),
        (3, "    loss = sum(z)\n    backward(loss)\n"),
    ] {
        // Tên khác (`t`, cùng seed) cho giá trị đối chiếu của lần lấy mẫu.
        let src = format!(
            "train T on C {{\n    can_fail: true\n    lg: f32[1, 4]\n    w: f32[4, 2]\n    t = sample(lg, 1.0, {k}, 7)\n    y = argmax(lg)\n    y = sample(lg, 1.0, {k}, 7)\n    z = embedding(y, w)\n{tail}    save_checkpoint(\"y.ckpt\", t, y, z)\n}}\n"
        );
        for lane in LANES {
            let dir = CaseDir::new(&format!("c7_rank_{lane}"));
            let (code, stdout, stderr) = run_lane(&dir, &src, lane);
            assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
            assert!(stdout.contains("y = argmax(lg): 3"), "{lane}: {stdout:?}");
            let tensors = read_checkpoint(&dir.0.join("y.ckpt")).expect("đọc y.ckpt");
            let want = i64s(tensor(&tensors, "t"))[0];
            assert_i64_exact(tensor(&tensors, "y"), &[], &[want]);
            let row = want as f32 * 2.0;
            assert_f32_exact(tensor(&tensors, "z"), &[2], &[row + 1.0, row + 2.0]);
        }
    }
}

/// Đối chứng: `sample` hai hàng cho hai phần tử, không ghi được vào `y` vô hướng.
#[test]
fn reassigning_two_row_sample_over_argmax_name_is_u0203() {
    let src = "infer T {\n    can_fail: true\n    lg: f32[1, 4]\n    lg2: f32[2, 4]\n    y = argmax(lg)\n    y = sample(lg2, 1.0, 3, 0)\n}\n";
    let dir = CaseDir::new("c7_two_rows");
    let (code, stdout, stderr) = run_lane(&dir, src, "ref");
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("U-0203: tensor y already has shape 1x1"),
        "{stderr:?}"
    );
    assert!(stderr.contains("span: 6:5"), "{stderr:?}");
}

/// `y` từ `argmax` trước vòng, gán lại bằng `sample` trong `repeat` và mang sang
/// bước sau. `wte` là hoán vị t -> t+1 và lg one-hot tại 2, nên token là 3 4 5 6;
/// logits cách nhau 1000 nên `top_k` khác 1 cũng chọn đúng token đó.
#[test]
fn reassigning_sample_over_argmax_name_inside_repeat_carries_the_token() {
    let weights = permutation_weights();
    for k in [1, 3] {
        let src = format!(
            "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, 8]\n    lg: f32[1, 8]\n    zz: f32[1, 8]\n    load_checkpoint(\"perm.ckpt\", wte, lg, zz)\n    y = argmax(lg)\n    sequence s from prompt {{\n        repeat 4 times {{\n            x = embedding(y, wte)\n            logits = x + zz\n            y = sample(logits, 1.0, {k}, 0)\n            tokens.append(keep y)\n        }}\n    }}\n}}\n"
        );
        for lane in LANES {
            let dir = CaseDir::new(&format!("c7_repeat_{lane}"));
            write_checkpoint(&dir.0.join("perm.ckpt"), &weights).expect("ghi perm.ckpt");
            let (code, stdout, stderr) = run_lane(&dir, &src, lane);
            assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
            assert!(stdout.contains("[3 4 5 6]"), "{lane} k={k}: {stdout:?}");
        }
    }
}

/// Chiều ngược lại: `y` từ `sample` một hàng, gán lại bằng `argmax`, giữ hạng mà
/// `sample` đã cho (`[1]` với `top_k` = 1, lưu `[1, 1]` với `top_k` khác), nên
/// `embedding` cho một hàng `[1, D]`. Cả khi `backward` tách thành phiên bản.
#[test]
fn reassigning_argmax_over_sample_name_keeps_the_sample_shape() {
    for (k, shape) in [(1, &[1][..]), (3, &[1, 1][..])] {
        for tail in ["", "    loss = sum(r)\n    backward(loss)\n"] {
            let src = format!(
                "train T on C {{\n    can_fail: true\n    lg: f32[1, 4]\n    w: f32[4, 2]\n    v: f32[2, 2]\n    y = sample(lg, 1.0, {k}, 7)\n    y = argmax(lg)\n    y = sample(lg, 1.0, 3, 7)\n    y = argmax(lg)\n    z = embedding(y, w)\n    r = z @ v\n{tail}    save_checkpoint(\"y.ckpt\", y, z, r)\n}}\n"
            );
            for lane in LANES {
                let dir = CaseDir::new(&format!("c10_rank_{lane}"));
                let (code, stdout, stderr) = run_lane(&dir, &src, lane);
                assert_eq!(code, 0, "{lane} k={k}: stdout={stdout:?} stderr={stderr:?}");
                assert!(stdout.contains("y = argmax(lg): 3"), "{lane}: {stdout:?}");
                let tensors = read_checkpoint(&dir.0.join("y.ckpt")).expect("đọc y.ckpt");
                assert_i64_exact(tensor(&tensors, "y"), shape, &[3]);
                assert_f32_exact(tensor(&tensors, "z"), &[1, 2], &[7.0, 8.0]);
                // [7, 8] @ [[1, 2], [3, 4]]
                assert_f32_exact(tensor(&tensors, "r"), &[1, 2], &[31.0, 46.0]);
                if !tail.is_empty() {
                    assert!(
                        stdout.contains("grad w: [0.0 0.0; 0.0 0.0; 0.0 0.0; 3.0 7.0]"),
                        "{lane} k={k}: {stdout:?}"
                    );
                }
            }
        }
    }
}

/// `sample` trên embedding xếp chồng `[1, 1, D]` cho `[1, 1]`; `argmax` giữ hạng đó.
#[test]
fn reassigning_argmax_over_stacked_sample_name_keeps_rank_two() {
    let src = "train T on C {\n    can_fail: true\n    idx: i64[1, 1]\n    w: f32[4, 3]\n    z = embedding(idx, w)\n    s = sample(z, 1.0, 1, 0)\n    s = argmax(z)\n    save_checkpoint(\"e.ckpt\", s)\n}\n";
    for lane in LANES {
        let dir = CaseDir::new(&format!("c10_stacked_{lane}"));
        let (code, stdout, stderr) = run_lane(&dir, src, lane);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        let tensors = read_checkpoint(&dir.0.join("e.ckpt")).expect("đọc e.ckpt");
        assert_i64_exact(tensor(&tensors, "s"), &[1, 1], &[2]);
    }
}

/// Với `backward`, `argmax` nhận hạng của phiên bản liền trước, không phải của
/// phiên bản đầu: `s` đầu là `[1, 1]`, `s` thứ hai là vector `[1]`, nên
/// `embedding` sau `argmax` là ma trận `[1, D]` và nhân được.
#[test]
fn argmax_takes_the_rank_of_the_previous_version() {
    let src = "train T on C {\n    can_fail: true\n    idx: i64[1, 1]\n    lg: f32[1, 4]\n    w: f32[4, 2]\n    v: f32[2, 2]\n    x = embedding(idx, w)\n    s = sample(x, 1.0, 1, 0)\n    s = sample(lg, 1.0, 3, 0)\n    s = argmax(lg)\n    z = embedding(s, w)\n    r = z @ v\n    loss = sum(r)\n    backward(loss)\n    save_checkpoint(\"p.ckpt\", r)\n}\n";
    for lane in LANES {
        let dir = CaseDir::new(&format!("c10_previous_{lane}"));
        let (code, stdout, stderr) = run_lane(&dir, src, lane);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        let tensors = read_checkpoint(&dir.0.join("p.ckpt")).expect("đọc p.ckpt");
        assert_f32_exact(tensor(&tensors, "r"), &[1, 2], &[31.0, 46.0]);
    }
}

/// Đối chứng: `argmax` cho một phần tử, không ghi được vào `y` hai phần tử của
/// `sample` hai hàng, cũng không ghi được vào field khai kiểu `i64[1]` dù `sample`
/// vừa ghi vào đó.
#[test]
fn argmax_over_two_row_sample_or_declared_vector_is_u0203() {
    let rows = "infer T {\n    can_fail: true\n    lg: f32[1, 4]\n    lg2: f32[2, 4]\n    y = sample(lg2, 1.0, 3, 0)\n    y = argmax(lg)\n}\n";
    let declared = "infer M {\n    can_fail: true\n    input prompt: i64[seq <= 8]\n    output tokens: i64[gen <= 4]\n    lg: f32[1, 8]\n    sequence s from prompt {\n        repeat 1 times {\n            y: i64[1]\n            y = sample(lg, 1.0, 1, 0)\n            y = argmax(lg)\n            tokens.append(keep y)\n        }\n    }\n}\n";
    for (tag, src, message, span) in [
        (
            "rows",
            rows,
            "U-0203: tensor y already has shape 2x1",
            "span: 6:5",
        ),
        (
            "declared",
            declared,
            "U-0203: shape mismatch: cannot assign i64 to i64[1]",
            "span: 10:13",
        ),
    ] {
        let dir = CaseDir::new(&format!("c10_{tag}"));
        let (code, stdout, stderr) = run_lane(&dir, src, "ref");
        assert_eq!(code, 1, "{tag}: stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "{tag}: {stdout:?}");
        assert!(stderr.contains(message), "{tag}: {stderr:?}");
        assert!(stderr.contains(span), "{tag}: {stderr:?}");
    }
}

/// `sample` rồi `argmax` cùng tên trong thân `repeat`: `y` giữ hạng của `sample` ở
/// mọi bước, nên `embedding(y, wte)` là ma trận `[1, 8]` và nhân được. (`sample`
/// trước `sequence` chưa hạ được nên tên mang sang bước sau là `t`.)
#[test]
fn reassigning_argmax_over_sample_name_inside_repeat_keeps_the_rank() {
    for k in [1, 3] {
        let src = format!(
            "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, 8]\n    lg: f32[1, 8]\n    zz: f32[1, 8]\n    load_checkpoint(\"perm.ckpt\", wte, lg, zz)\n    t = argmax(lg)\n    sequence s from prompt {{\n        repeat 4 times {{\n            x = embedding(t, wte)\n            logits = x + zz\n            y = sample(logits, 1.0, {k}, 0)\n            y = argmax(logits)\n            e = embedding(y, wte)\n            q = e @ wte\n            t = argmax(logits)\n            tokens.append(keep y)\n        }}\n    }}\n}}\n"
        );
        for lane in LANES {
            let dir = CaseDir::new(&format!("c10_repeat_{lane}"));
            write_checkpoint(&dir.0.join("perm.ckpt"), &permutation_weights())
                .expect("ghi perm.ckpt");
            let (code, stdout, stderr) = run_lane(&dir, &src, lane);
            assert_eq!(code, 0, "{lane} k={k}: stdout={stdout:?} stderr={stderr:?}");
            assert!(stdout.contains("[3 4 5 6]"), "{lane} k={k}: {stdout:?}");
        }
    }
}

#[test]
fn backward_through_argmax_embedding_gives_row_gradient() {
    let src = "train T on C {\n    can_fail: true\n    lg: f32[1, 4]\n    w: f32[4, 2]\n    y = argmax(lg)\n    z = embedding(y, w)\n    z2 = z * z\n    loss = sum(z2)\n    backward(loss)\n    save_checkpoint(\"g.ckpt\", w, z, z2)\n}\n";
    for lane in LANES {
        let dir = CaseDir::new(&format!("c8_{lane}"));
        let (code, stdout, stderr) = run_lane(&dir, src, lane);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        assert!(
            stdout.contains("grad w: [0.0 0.0; 0.0 0.0; 0.0 0.0; 14.0 16.0]"),
            "{lane}: {stdout:?}"
        );
        assert!(stdout.contains("grad z: [14.0 16.0]"), "{lane}: {stdout:?}");
        assert!(stdout.contains("grad z2: [1.0 1.0]"), "{lane}: {stdout:?}");
        let tensors = read_checkpoint(&dir.0.join("g.ckpt")).expect("đọc g.ckpt");
        assert_f32_exact(
            tensor(&tensors, "w"),
            &[4, 2],
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
        );
        assert_f32_exact(tensor(&tensors, "z"), &[2], &[7.0, 8.0]);
        assert_f32_exact(tensor(&tensors, "z2"), &[2], &[49.0, 64.0]);
    }
}

#[test]
fn argmax_embedding_train_loss_steps_match_hand_values() {
    let src = "train T on C {\n    can_fail: true\n    lg: f32[1, 4]\n    w: f32[4, 2]\n    y = argmax(lg)\n    z = embedding(y, w)\n    loss = sum(z)\n    backward(loss)\n    optimizer: AdamW { lr: 0.1 }\n    epochs: 3\n}\n";
    for lane in LANES {
        let dir = CaseDir::new(&format!("c9_{lane}"));
        let (code, stdout, stderr) = run_lane(&dir, src, lane);
        assert_eq!(code, 0, "{lane}: stdout={stdout:?} stderr={stderr:?}");
        for line in [
            "step 1: loss = 15.0",
            "step 2: loss = 14.785",
            "step 3: loss = 14.570215",
            "z = embedding(y, w): [6.8 7.8]",
        ] {
            assert!(
                stdout.contains(line),
                "{lane}: thiếu {line:?} trong {stdout:?}"
            );
        }
    }
}

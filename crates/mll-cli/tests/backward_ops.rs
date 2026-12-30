//! Kiểm thử `mll run` cho backward của các op mới.
//! Chạy binary thật như `tests/run.rs` (`CARGO_BIN_EXE_mll`). Mỗi chương
//! trình có kỳ vọng tính tay, phép tính ghi ngay tại từng ca. Luật một phần
//! tử: `backward(loss)` đòi loss đúng một phần tử; các ca
//! cuối file kiểm luật này. Mọi loss ở các ca trên đều là sum/mean/max (vô hướng).
//!
//! Đầu vào do driver điền (quy ước đã dùng trong `tests/run.rs`): f32 điền
//! chỉ số phẳng + 1 (2x2 là [[1,2],[3,4]]); i32 điền chỉ số phẳng % V; bool
//! điền 1,0,1,0 theo chỉ số phẳng. Dòng `grad <tên>` in `{:.1}`. Loss vô
//! hướng (sum, mean, max) có seed 1 nên grad của input là đạo hàm của loss.

use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

/// Chạy `mll run` trên `source` (ghi vào file tạm riêng) với biến môi trường.
fn run_program(source: &str, env: &[(&str, &str)]) -> (i32, String, String) {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let name = format!("mll_cli_backward_ops_{}_{n}.mll", std::process::id());
    let path = std::env::temp_dir().join(name);
    std::fs::write(&path, source).expect("write temp program");
    let mut command = Command::new(env!("CARGO_BIN_EXE_mll"));
    command.arg("run").arg(&path);
    for (key, value) in env {
        command.env(key, value);
    }
    let out = command.output().expect("run mll binary");
    let _ = std::fs::remove_file(&path);
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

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

const GELU_SUM: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = gelu(a)\n    s = sum(y)\n    backward(s)\n}\n";

const CAST_INT_OFF_PATH: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    k = cast(a, i32)\n    y = gelu(a)\n    s = sum(y)\n    backward(s)\n}\n";

const ARGMAX_OFF_PATH: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    k = argmax(a)\n    y = gelu(a)\n    s = sum(y)\n    backward(s)\n}\n";

const LAYERNORM_SUM: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    w: f32[1, 4]\n    b: f32[1, 4]\n    y = layernorm(a, w, b, 0.001)\n    s = sum(y)\n    backward(s)\n}\n";

const EMBEDDING_SUM: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[3, 2]\n    e = embedding(idx, w)\n    s = sum(e)\n    backward(s)\n}\n";

const MASKED_FILL_MEAN: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 3]\n    m: bool[2, 3]\n    y = masked_fill(a, m, -1.5)\n    l = mean(y)\n    backward(l)\n}\n";

const ROPE_MEAN: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    c: f32[2, 1]\n    s: f32[2, 1]\n    y = rope(a, c, s)\n    l = mean(y)\n    backward(l)\n}\n";

const DENSE_CAUSAL_SUM: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    y = dense_attention(q, k, v, 0, true)\n    s = sum(y)\n    backward(s)\n}\n";

const DENSE_SCALE_MEAN: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    y = dense_attention(q, k, v, 0.1, false)\n    l = mean(y)\n    backward(l)\n}\n";

const CAST_ROUND_TRIP_SUM: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = cast(a, bf16)\n    z = cast(y, f32)\n    s = sum(z)\n    backward(s)\n}\n";

const SCALE_SUM: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, -1.5)\n    s = sum(y)\n    backward(s)\n}\n";

const COPY_SUM: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = copy(a)\n    s = sum(y)\n    backward(s)\n}\n";

const REDUCE_MAX_LOSS: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = max(a)\n    backward(y)\n}\n";

const TOPK_ON_PATH: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    (m, i) = topk(a, 1)\n    s = sum(m)\n    backward(s)\n}\n";

// a = axpy(a, b, 0.5) ghi lên field khai báo là U-0302 ở cổng; đổi sang
// bản sao t = copy(a), t = axpy(t, b, 0.5). Axpy tại chỗ trên đường tới loss vẫn bị
// driver chối (axpy_inplace), nên giới hạn được kiểm như cũ.
const AXPY_ON_PATH: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    t = copy(a)\n    t = axpy(t, b, 0.5)\n    s = sum(t)\n    backward(s)\n}\n";

// Như AXPY_ON_PATH, ghi lên field khai báo đổi sang bản sao t = copy(a),
// t = axpy(t, b, 0.5); axpy vẫn bị chối dù nằm ngoài đường tới loss.
const AXPY_OFF_PATH: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    t = copy(a)\n    t = axpy(t, b, 0.5)\n    g = gelu(b)\n    s = sum(g)\n    backward(s)\n}\n";

#[test]
fn gelu_sum_loss_grad_matches_hand_values() {
    // gelu'(x) = Φ(x) + x·φ(x), gelu theo erf (approximate='none'):
    //   x=1: 0.8413447 + 1·0.2419707 = 1.0833154 -> {:.1} 1.1
    //   x=2: 0.9772499 + 2·0.0539910 = 1.0852319 -> 1.1
    //   x=3: 0.9986501 + 3·0.0044318 = 1.0119456 -> 1.0
    //   x=4: 0.9999683 + 4·0.0001338 = 1.0005036 -> 1.0
    // a = [[1,2],[3,4]], loss = sum(gelu(a)) nên grad a = gelu'(a) từng ô.
    let (code, stdout, stderr) = run_program(GELU_SUM, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = gelu(a): [0.8 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("grad a: [1.1 1.1; 1.0 1.0]"), "{stdout:?}");
    assert!(!stdout.contains("grad s:"), "{stdout:?}");
}

#[test]
fn layernorm_sum_loss_grad_weight_and_bias_match_hand_values() {
    // Hai hàng [1,2,3,4] và [5,6,7,8] có cùng độ lệch [-1.5,-0.5,0.5,1.5]:
    // var = 5/4 = 1.25, σ = √(1.25 + 0.001) = 1.1184809,
    // x̂ = [-1.341105, -0.447035, 0.447035, 1.341105] ở cả hai hàng.
    // loss = sum(y), g = 1: grad_b_j = Σ_hàng 1 = 2;
    // grad_w_j = Σ_hàng x̂_j = 2·x̂_j = [-2.682210, -0.894070, 0.894070, 2.682210]
    //   -> {:.1}: [-2.7 -0.9 0.9 2.7].
    // grad a gần 0 (w affine theo chỉ số, eps nhỏ) nên chỉ kiểm sự có mặt.
    let (code, stdout, stderr) = run_program(LAYERNORM_SUM, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("grad w: [-2.7 -0.9 0.9 2.7]"), "{stdout:?}");
    assert!(stdout.contains("grad b: [2.0 2.0 2.0 2.0]"), "{stdout:?}");
    assert!(stdout.contains("grad a: ["), "{stdout:?}");
}

#[test]
fn embedding_sum_loss_counts_rows_and_prints_no_idx_grad() {
    // idx = [[0,1],[2,0]] (chỉ số phẳng % 3). grad_out = 1 nên grad_w[v][d] là
    // số lần v xuất hiện trong idx: v=0 hai lần, v=1 và v=2 mỗi lần một lần.
    let (code, stdout, stderr) = run_program(EMBEDDING_SUM, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("grad w: [2.0 2.0; 1.0 1.0; 1.0 1.0]"),
        "{stdout:?}"
    );
    assert!(!stdout.contains("grad idx:"), "{stdout:?}");
}

#[test]
fn masked_fill_mean_loss_zeroes_masked_cells_and_prints_no_mask_grad() {
    // a = [[1,2,3],[4,5,6]], m = [[1,0,1],[0,1,0]] (chỉ số phẳng chẵn là 1).
    // loss = mean(y), N = 6: grad y = 1/6 mỗi ô. Ô mask = 0 nhận 1/6, ô mask = 1
    // nhận 0: grad a = [[0, 1/6, 0], [1/6, 0, 1/6]] -> {:.1}: [0.0 0.2 0.0; 0.2 0.0 0.2].
    let (code, stdout, stderr) = run_program(MASKED_FILL_MEAN, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("grad a: [0.0 0.2 0.0; 0.2 0.0 0.2]"),
        "{stdout:?}"
    );
    assert!(!stdout.contains("grad m:"), "{stdout:?}");
}

#[test]
fn rope_mean_loss_grad_inverts_rotation_and_prints_no_cos_sin_grad() {
    // c = s = [[1],[2]] (pattern theo hàng). y0 = x0·c - x1·s, y1 = x1·c + x0·s.
    // Forward: a = [[1,2],[3,4]] cho y = [[-1, 3], [-2, 14]] (xem test rope).
    // grad y = 1/4 mỗi ô (N = 4). Hàng 0 (c = s = 1): grad x0 = g0·c + g1·s =
    // 0.25 + 0.25 = 0.5, grad x1 = -g0·s + g1·c = -0.25 + 0.25 = 0. Hàng 1
    // (c = s = 2): grad x0 = 0.5 + 0.5 = 1.0, grad x1 = -0.5 + 0.5 = 0.
    let (code, stdout, stderr) = run_program(ROPE_MEAN, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = rope(a, c, s): [-1.0 3.0; -2.0 14.0]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("grad a: [0.5 0.0; 1.0 0.0]"), "{stdout:?}");
    assert!(!stdout.contains("grad c:"), "{stdout:?}");
    assert!(!stdout.contains("grad s:"), "{stdout:?}");
}

#[test]
fn dense_attention_causal_scale_zero_sum_loss_grad_v() {
    // scale 0 nên điểm đều 0, P đều trên các khoá được phép. causal: hàng 0 chỉ
    // thấy khoá 0, hàng 1 thấy khoá 0 và 1: P = [[1, 0], [0.5, 0.5]].
    // loss = sum(y), g = 1: grad v_j = Σ_i P[i][j]: v0 = 1 + 0.5 = 1.5,
    // v1 = 0 + 0.5 = 0.5. Không kiểm grad q, k: scale 0 làm dS·0 (có thể -0.0).
    let (code, stdout, stderr) = run_program(DENSE_CAUSAL_SUM, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("grad v: [1.5 1.5; 0.5 0.5]"), "{stdout:?}");
}

#[test]
fn dense_attention_scale_point_one_mean_loss_grad_v() {
    // scale 0.1, không causal: điểm = 0.1·QKᵀ = [[0.5, 1.1], [1.1, 2.5]].
    // P00 = 1/(1+e^0.6) = 0.3543457, P01 = 0.6456543; P10 = 1/(1+e^1.4) = 0.1978234,
    // P11 = 0.8021766. loss = mean(y), N = 4, g = 1/4: grad v_j = (Σ_i P[i][j])/4:
    //   v0 = (0.3543457 + 0.1978234)/4 = 0.1380423 -> 0.1
    //   v1 = (0.6456543 + 0.8021766)/4 = 0.3619577 -> 0.4
    let (code, stdout, stderr) = run_program(DENSE_SCALE_MEAN, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("grad v: [0.1 0.1; 0.4 0.4]"), "{stdout:?}");
}

#[test]
fn cast_bf16_round_trip_sum_loss_grad_is_ones() {
    // 1..4 nằm trọn trong bf16 nên z = a về giá trị; grad a = 1 mỗi ô.
    let (code, stdout, stderr) = run_program(CAST_ROUND_TRIP_SUM, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("grad a: [1.0 1.0; 1.0 1.0]"), "{stdout:?}");
}

#[test]
fn cast_to_int_off_loss_path_has_no_grad_line() {
    // k = cast(a, i32) là hằng (đích không phải số thực): không có dòng grad k.
    // grad a chỉ đến từ gelu(a), như gelu_sum_loss_grad_matches_hand_values.
    let (code, stdout, stderr) = run_program(CAST_INT_OFF_PATH, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("grad a: [1.1 1.1; 1.0 1.0]"), "{stdout:?}");
    assert!(!stdout.contains("grad k:"), "{stdout:?}");
}

#[test]
fn scale_negative_alpha_sum_loss_grad_is_alpha() {
    // grad a = alpha · grad y = -1.5 · 1 mỗi ô.
    let (code, stdout, stderr) = run_program(SCALE_SUM, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("grad a: [-1.5 -1.5; -1.5 -1.5]"),
        "{stdout:?}"
    );
}

#[test]
fn copy_sum_loss_grad_passes_through() {
    // copy là đồng nhất: grad a = grad y = 1 mỗi ô.
    let (code, stdout, stderr) = run_program(COPY_SUM, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("grad a: [1.0 1.0; 1.0 1.0]"), "{stdout:?}");
}

#[test]
fn reduce_max_loss_grad_is_one_at_argmax() {
    // a = [[1,2],[3,4]], y = max(a) = 4 ở chỉ số phẳng 3 (duy nhất); loss = y
    // với seed 1 nên grad a = [[0,0],[0,1]].
    let (code, stdout, stderr) = run_program(REDUCE_MAX_LOSS, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("grad a: [0.0 0.0; 0.0 1.0]"), "{stdout:?}");
    assert!(!stdout.contains("grad y:"), "{stdout:?}");
}

#[test]
fn argmax_off_loss_path_does_not_break_backward() {
    // argmax(a) = 3 là hằng, không nằm trên đường tới loss; grad a vẫn từ gelu(a).
    let (code, stdout, stderr) = run_program(ARGMAX_OFF_PATH, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("k = argmax(a): 3"), "{stdout:?}");
    assert!(stdout.contains("grad a: [1.1 1.1; 1.0 1.0]"), "{stdout:?}");
    assert!(!stdout.contains("grad k:"), "{stdout:?}");
}

#[test]
fn topk_on_loss_path_is_unsupported_backward_by_name() {
    // topk trên đường tới loss là Opaque: lỗi mang tên đầu ra của op.
    let (code, stdout, stderr) = run_program(TOPK_ON_PATH, &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("unsupported backward op topk_values"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn axpy_on_loss_path_is_rejected_as_axpy_inplace() {
    // axpy ghi đè tại chỗ làm sai giá trị forward nên luôn bị chối.
    let (code, stdout, stderr) = run_program(AXPY_ON_PATH, &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("unsupported backward op axpy_inplace"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn axpy_off_loss_path_is_still_rejected() {
    // "luôn chối": axpy bị chối cả khi không nằm trên đường tới loss.
    let (code, stdout, stderr) = run_program(AXPY_OFF_PATH, &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("unsupported backward op axpy_inplace"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn backward_programs_fast_lane_matches_ref_byte_for_byte() {
    let programs = [
        GELU_SUM,
        LAYERNORM_SUM,
        EMBEDDING_SUM,
        MASKED_FILL_MEAN,
        ROPE_MEAN,
        DENSE_CAUSAL_SUM,
        DENSE_SCALE_MEAN,
        CAST_ROUND_TRIP_SUM,
        SCALE_SUM,
        COPY_SUM,
        REDUCE_MAX_LOSS,
    ];
    for program in programs {
        let (rcode, rstdout, rstderr) = run_program(program, &[("MLL_KERNEL_PATH", "ref")]);
        assert_eq!(rcode, 0, "ref: stdout={rstdout:?} stderr={rstderr:?}");
        let (fcode, fstdout, fstderr) = run_program(program, &[("MLL_KERNEL_PATH", "fast")]);
        assert_eq!(fcode, 0, "fast: stdout={fstdout:?} stderr={fstderr:?}");
        assert_eq!(fstdout, rstdout, "fast khác ref: {program:?}");
    }
}

const LOSS_GELU_2X2: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = gelu(a)\n    backward(y)\n}\n";

const LOSS_INPUT_2X2: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = silu(a)\n    backward(a)\n}\n";

const LOSS_COMPARE_2X2: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = a == b\n    backward(y)\n}\n";

const LOSS_GELU_1X1: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[1, 1]\n    y = gelu(a)\n    backward(y)\n}\n";

#[test]
fn backward_multi_element_loss_is_rejected_before_run() {
    // y = gelu(a) có shape [2, 2] (4 phần tử): backward(y) bị từ chối khi hạ với
    // thông điệp của luật một phần tử; exit 1, stdout rỗng (không có dòng forward).
    let (code, stdout, stderr) = run_program(LOSS_GELU_2X2, &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains(
            "backward(...) needs a loss with exactly one element, but `y` has shape [2, 2]; reduce it with `sum` or `mean` first"
        ),
        "{stderr:?}"
    );
}

#[test]
fn backward_input_loss_with_several_elements_is_rejected() {
    // Loss là đầu vào a: f32[2, 2] (tensor thật, không phải hằng) nhưng có 4 phần
    // tử: luật một phần tử vẫn áp dụng và cho cùng kiểu chẩn đoán.
    let (code, stdout, stderr) = run_program(LOSS_INPUT_2X2, &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains(
            "backward(...) needs a loss with exactly one element, but `a` has shape [2, 2]; reduce it with `sum` or `mean` first"
        ),
        "{stderr:?}"
    );
}

#[test]
fn backward_constant_multi_element_loss_keeps_dtype_error() {
    // Tên cũ ..._keeps_non_differentiable_error; mã cũ non_differentiable_loss
    // (driver) -> U-0202 (cổng: backward cần loss số thực, bool không hỗ trợ).
    // Loss là bool [2, 2] (so sánh): lỗi dtype đứng trước luật một phần tử.
    let (code, stdout, stderr) = run_program(LOSS_COMPARE_2X2, &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0202"), "{stderr:?}");
    assert!(!stderr.contains("exactly one element"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn backward_one_element_loss_of_shape_1x1_runs() {
    // a = [[1]] (chỉ số phẳng + 1). y = gelu(a) shape [1, 1] có đúng một phần tử
    // nên hợp lệ: gelu(1) = 0.8413447 -> {:.1} 0.8; gelu'(1) = 1.0833154 -> 1.1.
    // Loss không in grad, nên chỉ có grad a.
    let (code, stdout, stderr) = run_program(LOSS_GELU_1X1, &[]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = gelu(a): [0.8]"), "{stdout:?}");
    assert!(stdout.contains("grad a: [1.1]"), "{stdout:?}");
    assert!(!stdout.contains("grad y:"), "{stdout:?}");
    assert_release_order(&stderr);
}

// Ngân sách tính cả vùng backward.
// Tính tay: mỗi tensor 512x512 f32 là 1 MiB (bội của 64 B); a, t, y mỗi tensor 1 MiB,
// l 4 B căn lên 64 B. Backward nới khoảng sống nên step cộng đủ a + t + y + l ≈ 3 MiB.
// Arena grad có ít nhất grad của a (1 MiB). Workspace: t + t cộng dồn một ô 1 MiB .
// Vậy backward cần ≥ 5 MiB; forward một mình ≈ 3 MiB cộng scratch nhỏ. Ngân sách 4 MiB
// nằm giữa, cách mỗi phía ít nhất 1 MiB.
#[test]
fn dot5_backward_ngan_sach_thieu_cho_vung_backward_la_r0110() {
    // Cùng chương trình diamond của run_backward_diamond_512_workspace (run.rs), chạy được
    // với ngân sách mặc định; ở đây chỉ đổi ngân sách.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 4 MiB\n        alignment: 64 B\n    }\n    a: f32[512, 512]\n    t = silu(a)\n    y = t + t\n    l = sum(y)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_program(program, &[]);
    assert_eq!(code, 1, "stdout={stdout:.200} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:.200}");
    assert!(stderr.contains("R-0110"), "{stderr:?}");
}

#[test]
fn dot5_bo_backward_cung_ngan_sach_chay() {
    // Cùng ngân sách 4 MiB, bỏ `backward(l)`: chỉ forward, phải chạy và in dòng y.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 4 MiB\n        alignment: 64 B\n    }\n    a: f32[512, 512]\n    t = silu(a)\n    y = t + t\n    l = sum(y)\n}\n";
    let (code, stdout, stderr) = run_program(program, &[]);
    assert_eq!(code, 0, "stdout={stdout:.200} stderr={stderr:?}");
    assert!(stdout.contains("y = t + t: ["), "{stdout:.200}");
    assert!(!stderr.contains("R-0110"), "{stderr:?}");
}

// Loss là đầu vào (không op nào sinh ra): N-0042 tại dòng backward, không chạy.
const BWD_INPUT_LOSS: &str =
    "train T on C {\n    can_fail: true\n    l: f32[1, 1]\n    y = l * l\n    backward(l)\n}\n";

// Biến thể có optimizer: cùng lỗi với tên `a`, span dòng 8.
const BWD_INPUT_OPT: &str = "train T on C {\n    can_fail: true\n    optimizer: AdamW { lr: 0.1, weight_decay: 0.0 }\n    a: f32[1, 1]\n    w: f32[2, 2] = ones()\n    x = w * a\n    s = sum(x)\n    backward(a)\n}\n";

#[test]
fn backward_on_input_loss_is_n0042_at_backward_span() {
    let (code, stdout, stderr) = run_program(BWD_INPUT_LOSS, &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(
        stderr.contains("N-0042: planner failed: backward loss tensor l is not computed by any operation (it is an input, a parameter or a constant), so there is nothing to differentiate"),
        "{stderr:?}"
    );
    assert!(stderr.contains("span: 5:5"), "{stderr:?}");
}

#[test]
fn backward_on_input_with_optimizer_names_the_input_at_span_8_5() {
    let (code, stdout, stderr) = run_program(BWD_INPUT_OPT, &[]);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(
        stderr.contains(
            "N-0042: planner failed: backward loss tensor a is not computed by any operation"
        ),
        "{stderr:?}"
    );
    assert!(stderr.contains("span: 8:5"), "{stderr:?}");
}

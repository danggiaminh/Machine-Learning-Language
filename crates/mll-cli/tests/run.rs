//! Kiểm thử driver `mll run`:
//! X-0240/X-0230 dừng cả session kèm dump và không trả output;
//! tiêm lỗi giữa bước vẫn trả vùng đúng thứ tự, đúng một thông báo có tiền
//! tố; đường thành công chạy matmul thật qua planning/dispatch.
//! Test chạy binary thật qua `CARGO_BIN_EXE_mll`.

use std::path::PathBuf;
use std::process::Command;

fn run_case(args: &[&str], source: Option<&str>) -> (i32, String, String) {
    run_case_env(args, source, &[])
}

/// Như [`run_case`] nhưng gắn thêm cặp biến môi trường cho tiến trình con.
fn run_case_env(
    args: &[&str],
    source: Option<&str>,
    env: &[(&str, &str)],
) -> (i32, String, String) {
    let mut argv: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let owned_path: Option<PathBuf> = source.map(|src| {
        let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let path =
            std::env::temp_dir().join(format!("mll_cli_run_test_{}_{}.mll", std::process::id(), n));
        std::fs::write(&path, src).expect("write temp program");
        path
    });
    if let Some(path) = &owned_path {
        argv.push(path.to_string_lossy().into_owned());
    }
    let mut command = Command::new(env!("CARGO_BIN_EXE_mll"));
    command.args(&argv);
    for (key, value) in env {
        command.env(key, value);
    }
    let out = command.output().expect("run mll binary");
    if let Some(path) = &owned_path {
        let _ = std::fs::remove_file(path);
    }
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Như [`run_case`] nhưng ghi thêm file `.tok` (bằng chính
/// `mll_core::data::write_tok`) vào CÙNG thư mục với file chương trình
/// tạm và chạy chương trình có `source` là tên file tương đối đó.
/// `tokens: None` không tạo file (ca
/// thiếu file). Tên file tok phải duy nhất theo từng test vì thư mục
/// tạm dùng chung giữa các test chạy song song.
fn run_tok_case(source: &str, tok_name: &str, tokens: Option<&[i64]>) -> (i32, String, String) {
    static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let program_path =
        std::env::temp_dir().join(format!("mll_cli_run_test_{}_{}.mll", std::process::id(), n));
    let tok_path = std::env::temp_dir().join(tok_name);
    let _ = std::fs::remove_file(&tok_path);
    if let Some(tokens) = tokens {
        mll_core::data::write_tok(&tok_path, tokens).expect("write temp tok file");
    }
    std::fs::write(&program_path, source).expect("write temp program");
    let out = Command::new(env!("CARGO_BIN_EXE_mll"))
        .args(["run", &program_path.to_string_lossy()])
        .output()
        .expect("run mll binary");
    let _ = std::fs::remove_file(&program_path);
    let _ = std::fs::remove_file(&tok_path);
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Như [`run_tok_case`] nhưng cho checkpoint: tạo MỘT thư mục tạm
/// RIÊNG cho ca test, ghi `preset` bytes (nếu có) thành file checkpoint
/// `<ckpt_name>` trong thư mục đó, rồi chạy lần lượt các chương trình
/// (ghi cạnh nhau trong cùng thư mục để đường dẫn tương đối của
/// save/load phân giải theo thư mục chương trình, và file do chương
/// trình trước ghi ra được chương trình sau đọc). Thư mục tạm được
/// dọn sau khi thu đủ kết quả nên assert ở thân test không rò file.
/// Tên thư mục duy nhất theo từng test vì temp dir dùng chung giữa các
/// test chạy song song.
fn run_checkpoint_case(
    programs: &[&str],
    ckpt_name: &str,
    preset: Option<&[u8]>,
) -> Vec<(i32, String, String)> {
    static COUNTER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    let dir = std::env::temp_dir().join(format!("mll_cli_ckpt_test_{}_{}", std::process::id(), n));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp checkpoint dir");
    if let Some(bytes) = preset {
        std::fs::write(dir.join(ckpt_name), bytes).expect("write temp checkpoint file");
    }
    let mut results: Vec<(i32, String, String)> = Vec::new();
    for (i, src) in programs.iter().enumerate() {
        let program_path = dir.join(format!("prog{i}.mll"));
        std::fs::write(&program_path, src).expect("write temp program");
        let out = Command::new(env!("CARGO_BIN_EXE_mll"))
            .args(["run", &program_path.to_string_lossy()])
            .output()
            .expect("run mll binary");
        let _ = std::fs::remove_file(&program_path);
        results.push((
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ));
    }
    let _ = std::fs::remove_dir_all(&dir);
    results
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

const MATMUL_PROGRAM: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 3]\n    b: f32[3, 2]\n    out = a @ b\n}\n";

#[test]
fn run_matmul_executes_through_planning_and_dispatch() {
    let (code, stdout, stderr) = run_case(&["run"], Some(MATMUL_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    // a = [[1,2,3],[4,5,6]] (pattern theo vị trí), b = [[1,2],[3,4],[5,6]]:
    // out = [[22, 28], [49, 64]] (hàng hai: 4+15+30=49, 8+20+36=64).
    assert!(
        stdout.contains("out = a @ b: [22.0 28.0; 49.0 64.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_unsupported_program_stops_without_output() {
    let (code, stdout, stderr) = run_case(
        &["run"],
        Some("train TinyLM on Corpus {\n    can_fail: true\n    x: f32[4]\n}\n"),
    );
    assert_eq!(code, 1, "stdout={stdout:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(
        stderr.contains("N-0043") && stderr.contains("  span: 3:5"),
        "{stderr:?}"
    );
    assert!(stderr.contains("responsibility: UNSUPPORTED"), "{stderr:?}");
    assert!(stderr.contains("phase: compile"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[cfg(feature = "fault-injection")]
#[test]
fn run_release_twice_stops_session_with_dump_and_no_output() {
    let (code, stdout, stderr) = run_case(
        &["run", "--inject-fault", "release-twice"],
        Some(MATMUL_PROGRAM),
    );
    assert_eq!(code, 1, "stdout={stdout:?}");
    assert!(stdout.is_empty(), "X-0240 không trả output: {stdout:?}");
    assert!(stderr.contains("X-0240"), "{stderr:?}");
    assert!(
        stderr.contains("block_table="),
        "dump bảng trang: {stderr:?}"
    );
    assert!(stderr.contains("tags="), "dump tags: {stderr:?}");
    assert!(stderr.contains("free_list="), "dump free list: {stderr:?}");
    assert_release_order(&stderr);
}

#[cfg(feature = "fault-injection")]
#[test]
fn run_ws_alias_kv_cache_stops_session_via_dispatcher_pool() {
    let (code, stdout, stderr) =
        run_case(&["run", "--inject-fault", "alias-ws"], Some(MATMUL_PROGRAM));
    assert_eq!(code, 1, "stdout={stdout:?}");
    assert!(stdout.is_empty(), "X-0230 không trả output: {stdout:?}");
    assert!(stderr.contains("X-0230"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[cfg(feature = "fault-injection")]
#[test]
fn run_mid_step_kernel_error_releases_regions_in_order() {
    let (code, stdout, stderr) = run_case(
        &["run", "--inject-fault", "kernel-error"],
        Some(MATMUL_PROGRAM),
    );
    assert_eq!(code, 1, "stdout={stdout:?}");
    assert!(
        stdout.is_empty(),
        "không trả output khi lỗi giữa bước: {stdout:?}"
    );
    // out/a dùng chung buffer: kernel trả MLL_E_ALIAS -> X-0231.
    assert!(stderr.contains("X-0231"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_parse_error_is_prefixed_and_releases() {
    let (code, stdout, stderr) = run_case(&["run"], Some("train {\n"));
    assert_eq!(code, 1, "stdout={stdout:?}");
    assert!(stdout.is_empty());
    assert!(
        stderr.contains("U-0102") && stderr.contains("  span: 1:7"),
        "{stderr:?}"
    );
    assert!(stderr.contains("responsibility: USER"), "{stderr:?}");
    assert!(!stderr.contains("responsibility: HARDWARE"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_rejects_bad_cli_arguments() {
    let (code, _stdout, stderr) = run_case(&["bogus"], None);
    assert_eq!(code, 2);
    assert!(stderr.contains("usage: mll run"), "{stderr:?}");
    let (code, _stdout, stderr) = run_case(&["run"], None);
    assert_eq!(code, 2);
    assert!(stderr.contains("usage: mll run"), "{stderr:?}");
}
#[test]
fn run_missing_file_is_d0407_without_trace() {
    let missing =
        std::env::temp_dir().join(format!("mll_cli_run_missing_{}.mll", std::process::id()));
    let _ = std::fs::remove_file(&missing);
    let out = Command::new(env!("CARGO_BIN_EXE_mll"))
        .args(["run", &missing.to_string_lossy()])
        .output()
        .expect("run mll binary");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(2), "{stderr:?}");
    assert!(stderr.starts_with("D-0407: cannot read "), "{stderr:?}");
    // Session chưa mở nên không có trace trả vùng ở đường này.
    assert!(!stderr.contains("release scratch"), "{stderr:?}");
}

#[test]
fn run_two_independent_binary_outputs_both_reported() {
    // Hồi quy tích hợp lát binary: hai đích độc lập không được dùng chung
    // offset — CLI đọc mọi đích sau khi chạy xong. a=b=c=[[1,2,3],[4,5,6]]
    // (pattern theo vị trí); x=a+b=[[2,4,6],[8,10,12]], y=a*c (elementwise,
    // 2x3 không thỏa a.cols==b.rows) =[[1,4,9],[16,25,36]].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 3]\n    b: f32[2, 3]\n    c: f32[2, 3]\n    x = a + b\n    y = a * c\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("x = a + b: [2.0 4.0 6.0; 8.0 10.0 12.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = a * c: [1.0 4.0 9.0; 16.0 25.0 36.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_redefined_dest_reports_each_assignment_at_its_completion() {
    // Báo cáo phải snapshot sau từng phép gán; nếu đọc arena ở cuối,
    // dòng đầu (s=silu(a)) sẽ hiển thị nhầm giá trị của dòng sau (s=gelu(b)).
    // a=[[1,2],[3,4]], b=[[1,2],[3,4]] (pattern theo vị trí như nhau nên hai
    // dòng khác nhau chỉ bởi hàm): silu -> [0.7 1.8; 2.9 3.9], gelu -> [0.8 2.0; 3.0 4.0].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    s = silu(a)\n    s = gelu(b)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("s = silu(a): [0.7 1.8; 2.9 3.9]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("s = gelu(b): [0.8 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_chained_matmul_two_steps_matches_hand_arithmetic() {
    // x = a@b với a=[[1,2,3],[4,5,6]], b=[[1,2],[3,4],[5,6]] -> x=[[22,28],[49,64]]
    // y = x@c với c=[[1,2],[3,4]] (pattern vị trí) -> y hàng 1: [22+84, 44+112]=[106,156];
    // hàng 2: [49+192, 98+256]=[241,354].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 3]\n    b: f32[3, 2]\n    c: f32[2, 2]\n    x = a @ b\n    y = x @ c\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("x = a @ b: [22.0 28.0; 49.0 64.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = x @ c: [106.0 156.0; 241.0 354.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_elementwise_add_executes() {
    // a = b = [[1,2],[3,4]] (pattern vị trí) -> c = a+b = [[2,4],[6,8]].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c = a + b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("c = a + b: [2.0 4.0; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_elementwise_sub_executes() {
    // a = [[1,2],[3,4]], b = [[1,2],[3,4]] -> a-b = [[0,0],[0,0]].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c = a - b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("c = a - b: [0.0 0.0; 0.0 0.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_elementwise_div_executes() {
    // a = [[1,2],[3,4]], b = [[1,2],[3,4]] -> a/b = [[1,1],[1,1]].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c = a / b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("c = a / b: [1.0 1.0; 1.0 1.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_elementwise_mul_equal_shapes_is_not_matmul() {
    // a 2x3 = [[1,2,3],[4,5,6]], b 2x3 = [[1,2,3],[4,5,6]]: `*` luôn là
    // nhân elementwise (matmul viết `a @ b`) nên ra
    // [[1,4,9],[16,25,36]].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 3]\n    b: f32[2, 3]\n    c = a * b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("c = a * b: [1.0 4.0 9.0; 16.0 25.0 36.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_mixed_binary_then_matmul_chain_matches_hand_arithmetic() {
    // s = a+b với a=[[1,2],[3,4]], b=[[1,2],[3,4]] -> s=[[2,4],[6,8]];
    // y = s@c (matmul, khác shape) với c=[[1,2],[3,4]] -> hàng 1:
    // [2+12, 4+16]=[14,20]; hàng 2: [6+24, 12+32]=[30,44].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c: f32[2, 2]\n    s = a + b\n    y = s @ c\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("s = a + b: [2.0 4.0; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = s @ c: [14.0 20.0; 30.0 44.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_elementwise_shape_mismatch_stops_without_output() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[3, 2]\n    c = a + b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_silu_executes_function_form_report() {
    // a = [[1,2],[3,4]] theo mẫu vị trí; silu(1)=0.7310586, silu(2)=1.7615942,
    // silu(3)=2.8577224, silu(4)=3.92805516 -> in %.1f: 0.7 1.8; 2.9 3.9.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = silu(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = silu(a): [0.7 1.8; 2.9 3.9]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_gelu_executes_function_form_report() {
    // erf gelu(1)=0.8413447, gelu(2)=1.9544997, gelu(3)=2.9959503,
    // gelu(4)=3.9999366 -> in %.1f: 0.8 2.0; 3.0 4.0.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = gelu(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = gelu(a): [0.8 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_unary_after_binary_chain_matches_hand_arithmetic() {
    // s = a+b = [[2,4],[6,8]] (a=b=[[1,2],[3,4]]); silu(2)=1.7616->1.8,
    // silu(4)=3.928->3.9, silu(6)=5.9852->6.0, silu(8)=7.9973->8.0.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    s = a + b\n    y = silu(s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("s = a + b: [2.0 4.0; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = silu(s): [1.8 3.9; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_silu_fast_lane_matches_ref() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = silu(a)\n}\n";
    let (code, stdout, stderr) =
        run_case_env(&["run"], Some(program), &[("MLL_KERNEL_PATH", "fast")]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = silu(a): [0.7 1.8; 2.9 3.9]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_unary_unknown_callee_stops_without_output() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = tanh(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.is_empty(),
        "kh\u{00f4}ng \u{0111}\u{01b0}\u{1ee3}c in output: {stdout:?}"
    );
    assert!(stderr.contains("tanh"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_unary_wrong_arity_stops_without_output() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = silu(a, b)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_unary_unknown_tensor_stops_without_output() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    y = silu(ghost)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_unary_in_place_gives_new_value() {
    // Đích trùng toán hạng: t mang giá trị mới, không còn ICE-0501.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    t = copy(a)\n    t = silu(t)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = silu(t): [0.7 1.8; 2.9 3.9]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_elementwise_add_fast_lane_matches_ref() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c = a + b\n}\n";
    let (code, stdout, stderr) =
        run_case_env(&["run"], Some(program), &[("MLL_KERNEL_PATH", "fast")]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("c = a + b: [2.0 4.0; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_compare_eq_identical_patterns_all_ones() {
    // Driver fill is positional: same-shape a and b hold identical values.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = a == b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = a == b: [1 1; 1 1]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_compare_lt_silu_chain_all_ones() {
    // s = silu(a) = [0.7 1.8; 2.9 3.9]; a = [1 2; 3 4], so s < a is all 1.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    s = silu(a)\n    y = s < a\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("s = silu(a): [0.7 1.8; 2.9 3.9]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("y = s < a: [1 1; 1 1]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_compare_lt_identical_patterns_all_zeros() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = a < b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = a < b: [0 0; 0 0]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_compare_minimum_maximum_calls() {
    // s = silu(a) < a elementwise for positive a, so minimum(s, a) = s and
    // maximum(s, a) = a.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    s = silu(a)\n    lo = minimum(s, a)\n    hi = maximum(s, a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("lo = minimum(s, a): [0.7 1.8; 2.9 3.9]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("hi = maximum(s, a): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_compare_eq_fast_lane_matches_ref() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = a == b\n}\n";
    let (code, stdout, stderr) =
        run_case_env(&["run"], Some(program), &[("MLL_KERNEL_PATH", "fast")]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = a == b: [1 1; 1 1]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_compare_bool_dest_on_fresh_name_executes() {
    // Đích khai báo y: bool[2, 2] là field (U-0302); ca dùng đích mới.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = a == b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = a == b: [1 1; 1 1]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_compare_broadcast_requiring_program_rejected_v1() {
    // 1x3 vs 2x3 would broadcast to 2x3, but v1 CLI lowering requires
    // equal operand shapes (bindings are per-tensor global).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[1, 3]\n    b: f32[2, 3]\n    y = a == b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("equal shapes"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_compare_eq_f32_declared_dest_is_u0302() {
    // Ghi field khai báo y: f32[2, 2] là U-0302 (cổng vùng nhớ).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y: f32[2, 2]\n    y = a == b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_compare_bool_operand_rejected() {
    // a f32 với m bool lệch dtype giữa toán hạng (U-0201 của cổng);
    // dùng hai toán hạng bool để chạm giới hạn driver "operands must be f32".
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    m: bool[2, 2]\n    n: bool[2, 2]\n    y = m == n\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("operands must be f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_compare_unsupported_operator_message_lists_comparisons() {
    // `!=` chưa hạ nhưng `==`/`<` thì có: thông điệp N-0043 phải nêu đúng
    // các toán tử được hạ, không chỉ `+ - * / @` (F6).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = a != b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains(
            "only `name = a <op> b` assignments with `+`, `-`, `*`, `/`, `@` and comparisons `==`, `<` are lowered"
        ),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_cast_f32_to_bf16_executes() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = cast(a, bf16)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = cast(a, bf16): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_cast_f32_to_i32_executes() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = cast(a, i32)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = cast(a, i32): [1 2; 3 4]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_cast_f32_to_bool_executes() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = cast(a, bool)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = cast(a, bool): [1 1; 1 1]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_cast_chain_bf16_back_to_f32_matches_source() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = cast(a, bf16)\n    z = cast(y, f32)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = cast(a, bf16): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("z = cast(y, f32): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_cast_f32_to_f16_executes() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = cast(a, f16)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = cast(a, f16): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_cast_bf16_fast_lane_matches_ref() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = cast(a, bf16)\n}\n";
    let (code, stdout, stderr) =
        run_case_env(&["run"], Some(program), &[("MLL_KERNEL_PATH", "fast")]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = cast(a, bf16): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_cast_f64_target_rejected() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = cast(a, f64)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("not supported"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_cast_wrong_arity_rejected() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = cast(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_cast_unknown_source_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    y = cast(ghost, bf16)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_cast_declared_dest_dtype_mismatch_is_u0302() {
    // Ghi field khai báo y: f32[2, 2] là U-0302.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: f32[2, 2]\n    y = cast(a, bf16)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_cast_in_place_keeps_dtype_rule() {
    // Đích trùng nguồn: cast cùng dtype chạy được; đổi dtype thì
    // bị chối như mọi phép gán lại đổi kiểu (U-0203), không còn ICE-0501.
    let program = |target: &str| {
        format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 2]\n    t = copy(a)\n    t = cast(t, {target})\n}}\n"
        )
    };
    let (code, stdout, stderr) = run_case(&["run"], Some(&program("f32")));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = cast(t, f32): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
    let (code, stdout, stderr) = run_case(&["run"], Some(&program("bf16")));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_bf16_tensor_binary_operand_still_rejected() {
    // Trường bf16 hợp lệ ở lowering, nhưng binary vẫn đòi f32.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: bf16[2, 2]\n    b: bf16[2, 2]\n    y = a + b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("operands must be f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_minimum_wrong_arity_rejected() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = minimum(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_scale_float_alpha_executes() {
    // a = [[1,2],[3,4]] theo mẫu vị trí; scale(a, 2.5) = [[2.5,5],[7.5,10]].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = scale(a, 2.5): [2.5 5.0; 7.5 10.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_scale_negative_alpha_executes() {
    // Neg(Float) literal: scale(a, -1.5) = [[-1.5,-3],[-4.5,-6]].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, -1.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = scale(a, -1.5): [-1.5 -3.0; -4.5 -6.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_scale_negative_int_alpha_executes() {
    // Neg(Int) là signed literal hợp lệ (như Neg(Float) ở test trên);
    // scale(a, -2) = [[-2,-4],[-6,-8]], alpha in dạng -2.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, -2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = scale(a, -2): [-2.0 -4.0; -6.0 -8.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_scale_int_alpha_executes() {
    // Int literal đổi sang f64; Rust Display in `2` (không phải `2.0`).
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = scale(a, 2): [2.0 4.0; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_axpy_accumulates_in_place() {
    // Cộng tại chỗ viết trên bản sao t = copy(a) (ghi lên a khai báo
    // là U-0302). a và b cùng mẫu [[1,2],[3,4]]; t = axpy(t, b, 0.5) -> a + 0.5*b =
    // 1.5*mẫu = [[1.5,3],[4.5,6]].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    t = copy(a)\n    t = axpy(t, b, 0.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = copy(a): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("t = axpy(t, b, 0.5): [1.5 3.0; 4.5 6.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_scale_after_silu_chain_matches() {
    // s = silu(a) = [[0.7,1.8],[2.9,3.9]] (in %.1f); y = scale(s, 2.0):
    // giá trị thật 2*silu -> [1.4621 3.5232; 5.7154 7.8561] -> in 1.5 3.5; 5.7 7.9.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    s = silu(a)\n    y = scale(s, 2.0)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("s = silu(a): [0.7 1.8; 2.9 3.9]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = scale(s, 2): [1.5 3.5; 5.7 7.9]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_scale_fast_lane_matches_ref() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2.5)\n}\n";
    let (code, stdout, stderr) =
        run_case_env(&["run"], Some(program), &[("MLL_KERNEL_PATH", "fast")]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = scale(a, 2.5): [2.5 5.0; 7.5 10.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_scale_wrong_arity_rejected() {
    for call in ["scale(a)", "scale(a, 2.0, 3.0)"] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 2]\n    y = {call}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "call={call} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "call={call} {stdout:?}");
        assert!(stderr.contains("U-0205"), "call={call} {stderr:?}");
        assert_release_order(&stderr);
    }
}

#[test]
fn run_axpy_wrong_arity_rejected() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    t = axpy(a, b)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_axpy_dest_not_y_rejected() {
    // Đích của axpy phải là chính tensor y đang tích lũy (inout) ở phiên bản này.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = axpy(a, b, 0.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("axpy dest must be its y tensor"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_axpy_shape_mismatch_is_u0203() {
    // CLI v1 đòi x và y cùng shape đúng bằng nhau (broadcast là planner-only).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[3, 2]\n    t = copy(a)\n    t = axpy(t, b, 0.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_scale_scalar_operand_rejected_at_lowering() {
    // Scalar x (kết quả reduce) không được lọt qua cổng dtype rồi
    // chết muộn ICE-0511 ở runtime; require_2d_f32 chặn ở lowering.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    s = sum(a)\n    y = scale(s, 2.0)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("must be a 2-D tensor"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_axpy_scalar_x_operand_is_u0203() {
    // Phía axpy: x scalar cũng bị chặn bởi cùng require_2d_f32.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    s: f32[]\n    t = copy(a)\n    t = axpy(t, s, 0.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert!(
        stderr.contains("axpy operands must have equal shapes"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_scale_in_place_gives_new_value() {
    // Đích trùng toán hạng: t mang giá trị mới, không còn ICE-0501.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    t = copy(a)\n    t = scale(t, 2.0)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = scale(t, 2): [2.0 4.0; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_scale_alpha_too_large_is_u0204() {
    // Lexer hiện tại không nhận exponent (1e39 thành 1 rồi lỗi cú pháp),
    // nên dùng literal thập phân đầy đủ vượt f32::MAX: type checker chặn
    // ở biên dịch (exit 1, không output).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 1000000000000000000000000000000000000000.0)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0204"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_softmax_executes_function_form_report() {
    // a = [[1,2],[3,4]] theo mẫu vị trí; softmax mỗi hàng =
    // [e/(e+e^2), e^2/(e+e^2)] = [0.2689, 0.7311] -> %.1f: 0.3 0.7 cả hai hàng.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = softmax(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = softmax(a): [0.3 0.7; 0.3 0.7]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_softmax_single_column_is_all_ones() {
    // cols == 1: softmax của một phần tử là 1.0 cho mọi hàng.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[3, 1]\n    y = softmax(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = softmax(a): [1.0; 1.0; 1.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_softmax_after_scale_chain_matches() {
    // s = scale(a, 2.0) = [[2,4],[6,8]]; hiệu mỗi hàng là 2 nên
    // softmax(s) = [0.1192, 0.8808] mỗi hàng, in %.1f thành [0.1 0.9].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    s = scale(a, 2.0)\n    y = softmax(s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("s = scale(a, 2): [2.0 4.0; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = softmax(s): [0.1 0.9; 0.1 0.9]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_softmax_fast_lane_matches_ref() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = softmax(a)\n}\n";
    let (code, stdout, stderr) =
        run_case_env(&["run"], Some(program), &[("MLL_KERNEL_PATH", "fast")]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = softmax(a): [0.3 0.7; 0.3 0.7]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_softmax_wrong_arity_rejected() {
    for call in ["softmax()", "softmax(a, a)"] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 2]\n    y = {call}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "call={call} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "call={call} {stdout:?}");
        assert!(stderr.contains("U-0205"), "call={call} {stderr:?}");
        assert_release_order(&stderr);
    }
}

#[test]
fn run_softmax_unknown_tensor_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    y = softmax(ghost)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_softmax_non_f32_source_rejected() {
    // Trường bf16 hợp lệ ở lowering, nhưng softmax CLI
    // chỉ nhận nguồn f32.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: bf16[2, 2]\n    y = softmax(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("softmax operand a must be f32"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_softmax_in_place_gives_new_value() {
    // Đích trùng toán hạng: t mang giá trị mới, không còn ICE-0501.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    t = copy(a)\n    t = softmax(t)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = softmax(t): [0.3 0.7; 0.3 0.7]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_norm_weight_reused_as_2d_source_still_executes() {
    // Cùng một tensor vừa làm weight [1,2] cho rmsnorm vừa làm nguồn
    // 2-D cho silu phải chạy được — descriptor 1-D chỉ dùng tại điểm gọi
    // norm, binding toàn cục giữ [1,2]. w điền mẫu [[1,2]]; silu(w) =
    // [0.7 1.8] (một hàng); y = rmsnorm(a, w, 0.001) như test dưới.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[1, 2]\n    s = silu(w)\n    y = rmsnorm(a, w, 0.001)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("s = silu(w): [0.7 1.8]"), "{stdout:?}");
    assert!(
        stdout.contains("y = rmsnorm(a, w, 0.001): [0.6 2.5; 0.8 2.3]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_rmsnorm_executes_function_form_report() {
    // a = [[1,2],[3,4]] theo mẫu vị trí, w (f32[1,2]) điền mẫu [[1,2]],
    // eps=0.001: hàng 0 rms=sqrt(2.5+0.001)=1.58145 -> [0.6, 2.5]; hàng 1
    // rms=sqrt(12.5+0.001)=3.53569 -> [0.8, 2.3] (%.1f, ghim từ lần chạy thật).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[1, 2]\n    y = rmsnorm(a, w, 0.001)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = rmsnorm(a, w, 0.001): [0.6 2.5; 0.8 2.3]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_layernorm_executes_function_form_report() {
    // a = [[1,2],[3,4]], w/b (f32[1,2]) điền mẫu [[1,2]], eps=0.001:
    // mỗi hàng mu lệch ±0.5, var=0.25, denom=sqrt(0.251)=0.5010 ->
    // y0 = (-0.5/0.5010)*1 + 1 = 0.002 -> 0.0; y1 = (0.5/0.5010)*2 + 2
    // = 3.996 -> 4.0 (%.1f cả hai hàng, ghim từ lần chạy thật). Bias phải
    // được điền mẫu tường minh: nếu bias giữ 0 thì cột 1 sẽ ra 2.0.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[1, 2]\n    b: f32[1, 2]\n    y = layernorm(a, w, b, 0.001)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = layernorm(a, w, b, 0.001): [0.0 4.0; 0.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_rmsnorm_after_silu_chain_matches_ref_and_fast() {
    // s = silu(a) = [[0.7,1.8],[2.9,3.9]] (in %.1f); y = rmsnorm(s, w,
    // 0.001) với w=[[1,2]]: hàng 0 -> [0.5, 2.6], hàng 1 -> [0.8, 2.3]
    // (ghim từ lần chạy thật, ref và fast cùng stdout).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[1, 2]\n    s = silu(a)\n    y = rmsnorm(s, w, 0.001)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("s = silu(a): [0.7 1.8; 2.9 3.9]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = rmsnorm(s, w, 0.001): [0.5 2.6; 0.8 2.3]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
    let (fcode, fstdout, fstderr) =
        run_case_env(&["run"], Some(program), &[("MLL_KERNEL_PATH", "fast")]);
    assert_eq!(fcode, 0, "stdout={fstdout:?} stderr={fstderr:?}");
    assert_eq!(fstdout, stdout, "fast lane must be byte-identical to ref");
    assert_release_order(&fstderr);
}

#[test]
fn run_rmsnorm_wrong_arity_rejected() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[1, 2]\n    y = rmsnorm(a, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_rmsnorm_unknown_weight_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = rmsnorm(a, ghost, 0.001)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_rmsnorm_weight_shape_wrong_is_u0203() {
    // w f32[1,3] vs x cols=2: weight phải là [1, D] với D == x.cols.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[1, 3]\n    y = rmsnorm(a, w, 0.001)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_rmsnorm_negative_eps_rejected_by_planner() {
    // eps âm qua lowering (literal hợp lệ) và bị planner từ chối:
    // exit 1, không output, bề mặt tạm của đường planner.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[1, 2]\n    y = rmsnorm(a, w, -0.001)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("planner failed") && stderr.contains("eps"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_rmsnorm_in_place_gives_new_value() {
    // Đích trùng toán hạng: t mang giá trị mới, không còn ICE-0501.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[1, 2]\n    t = copy(a)\n    t = rmsnorm(t, w, 0.001)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = rmsnorm(t, w, 0.001): [0.6 2.5; 0.8 2.3]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_rmsnorm_bf16_source_rejected() {
    // Trường bf16 hợp lệ ở lowering, nhưng rmsnorm CLI
    // chỉ nhận toán hạng f32.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: bf16[2, 2]\n    w: bf16[1, 2]\n    y = rmsnorm(a, w, 0.001)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("rmsnorm operand a must be f32"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_layernorm_wrong_arity_rejected() {
    // layernorm cần đúng 4 đối số (x, weight, bias, eps); thiếu bias/eps
    // bị từ chối tường minh ở lowering.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[1, 2]\n    y = layernorm(a, w, 0.001)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_reduce_sum_executes_scalar_report() {
    // a = [[1,2],[3,4]] theo mẫu vị trí -> sum = 10.0, in một giá trị scalar.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = sum(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = sum(a): [10.0]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_reduce_mean_executes_scalar_report() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = mean(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = mean(a): [2.5]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_reduce_max_executes_scalar_report() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = max(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = max(a): [4.0]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_reduce_after_scale_chain_matches() {
    // s = scale(a, 2.0) = [[2,4],[6,8]] -> sum = 20.0.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    s = scale(a, 2.0)\n    y = sum(s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("s = scale(a, 2): [2.0 4.0; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("y = sum(s): [20.0]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_reduce_fast_lane_matches_ref() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = sum(a)\n}\n";
    let (code, stdout, stderr) =
        run_case_env(&["run"], Some(program), &[("MLL_KERNEL_PATH", "fast")]);
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = sum(a): [10.0]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_scalar_reduce_dest_as_binary_operand_rejected() {
    // y là scalar f32 (ndim 0) từ reduce; binary đòi toán hạng 2-D f32
    // nên `z = y + y` bị từ chối ngay tại lowering, không
    // hạ thành binary 1x1 lệch binding ndim 0.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = sum(a)\n    z = y + y\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("must be a 2-D tensor") && stderr.contains("ndim 0"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_reduce_fresh_scalar_dest_executes() {
    // Đích khai báo y: f32[] là field (U-0302); ca dùng đích mới.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = sum(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = sum(a): [10.0]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_reduce_wrong_arity_rejected() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = sum(a, b)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_reduce_unknown_tensor_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    y = sum(ghost)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_reduce_bf16_source_rejected() {
    // Trường bf16 hợp lệ ở lowering, nhưng reduce CLI
    // chỉ nhận nguồn f32.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: bf16[2, 2]\n    y = sum(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("sum operand a must be f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_reduce_declared_2d_dest_is_u0302() {
    // Ghi field y: f32[2, 2] là U-0302.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: f32[2, 2]\n    y = sum(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_reduce_scalar_source_rejected() {
    // Nguồn đã khai báo scalar `f32[]`: reduce của scalar là identity,
    // bị từ chối tường minh ở phiên bản này.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    s: f32[]\n    y = sum(s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("must be a 2-D tensor"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_scalar_bool_field_rejected() {
    // Scalar field: chỉ `f32[]`/`i64[]` được hạ; `bool[]` bị từ chối.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    s: bool[]\n    y = sum(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("scalar tensor fields must be f32 or i64"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

const EMBEDDING_PROGRAM: &str = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[3, 2]\n    y = embedding(idx, w)\n}\n";

#[test]
fn run_embedding_executes_function_form_report() {
    // idx i32 điền flat % V (V=3): [[0,1],[2,0]]; w mẫu f32 [[1,2],[3,4],[5,6]]
    // -> y [2,4] = [[1,2,3,4],[5,6,1,2]] (một hàng dài cho mỗi idx_row).
    let (code, stdout, stderr) = run_case(&["run"], Some(EMBEDDING_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = embedding(idx, w): [1.0 2.0 3.0 4.0; 5.0 6.0 1.0 2.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_shared_idx_different_vocab_rejected() {
    // Cùng idx dùng với hai weight khác V bị từ chối ở lowering
    // (mẫu flat%V theo lời gọi đầu sẽ vượt cận ở lời gọi sau và đổ lỗi
    // dữ liệu D-0401 gây hiểu nhầm).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w1: f32[3, 2]\n    w2: f32[2, 2]\n    y = embedding(idx, w1)\n    z = embedding(idx, w2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("already used with vocab 3"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_fast_lane_matches_ref() {
    let (code, stdout, stderr) = run_case(&["run"], Some(EMBEDDING_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let (fcode, fstdout, fstderr) = run_case_env(
        &["run"],
        Some(EMBEDDING_PROGRAM),
        &[("MLL_KERNEL_PATH", "fast")],
    );
    assert_eq!(fcode, 0, "stdout={fstdout:?} stderr={fstderr:?}");
    assert_eq!(fstdout, stdout, "fast lane must be byte-identical to ref");
    assert!(
        fstdout.contains("y = embedding(idx, w): [1.0 2.0 3.0 4.0; 5.0 6.0 1.0 2.0]"),
        "{fstdout:?}"
    );
    assert_release_order(&stderr);
    assert_release_order(&fstderr);
}

#[test]
fn run_embedding_output_reused_as_2d_operand_executes() {
    // Xung đột binding được gỡ ở backend: runner chuyển descriptor out
    // của embedding thành 3-D tại điểm gọi kernel, binding toàn cục giữ
    // phẳng 2-D nên scale phía sau đọc đúng.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[3, 2]\n    e = embedding(idx, w)\n    s = scale(e, 2.0)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("e = embedding(idx, w): [1.0 2.0 3.0 4.0; 5.0 6.0 1.0 2.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("s = scale(e, 2): [2.0 4.0 6.0 8.0; 10.0 12.0 2.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_then_scale_chain_matches() {
    // Chuỗi embedding->scale chạy trọn vẹn sau khi runner tự chuyển
    // descriptor out thành 3-D tại điểm gọi kernel (xem test phía trên).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[3, 2]\n    e = embedding(idx, w)\n    s = scale(e, 2.0)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("e = embedding(idx, w): [1.0 2.0 3.0 4.0; 5.0 6.0 1.0 2.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("s = scale(e, 2): [2.0 4.0 6.0 8.0; 10.0 12.0 2.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_fresh_dest_again_executes() {
    // Đích khai báo f32[2,4] là field (U-0302); ca dùng đích mới.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[3, 2]\n    y = embedding(idx, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = embedding(idx, w): [1.0 2.0 3.0 4.0; 5.0 6.0 1.0 2.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_wrong_arity_rejected() {
    for call in ["embedding(idx)", "embedding(idx, w, w)", "embedding()"] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[3, 2]\n    y = {call}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "call={call} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "call={call} {stdout:?}");
        assert!(stderr.contains("U-0205"), "call={call} {stderr:?}");
        assert_release_order(&stderr);
    }
}

#[test]
fn run_embedding_unknown_idx_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    w: f32[3, 2]\n    y = embedding(ghost, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_unknown_weight_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    y = embedding(idx, ghost)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_f32_idx_rejected() {
    // idx f32 không phải tensor chỉ số: từ chối tường minh ở lowering
    // (CLI v1 chỉ nhận idx i32 đã khai báo).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: f32[2, 2]\n    w: f32[3, 2]\n    y = embedding(idx, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0201"), "{stderr:?}");
    assert!(stderr.contains("found f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_scalar_idx_rejected_at_field() {
    // Trường scalar i32[] đã bị từ chối ở field lowering (field scalar
    // chỉ nhận f32[]/i64[]), nên idx scalar không bao giờ tới được cổng 2-D
    // của embedding: exit 1, không output, bề mặt lỗi của field lowering.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[]\n    w: f32[3, 2]\n    y = embedding(idx, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("scalar tensor fields must be f32 or i64"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_scalar_weight_rejected() {
    // Weight scalar f32[] (ndim 0) bị từ chối ở cổng 2-D của lowering.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[]\n    y = embedding(idx, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert!(stderr.contains("embedding weight must be 2D"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_non_f32_weight_rejected() {
    // Weight bf16 hợp lệ ở field lowering, nhưng embedding
    // CLI chỉ nhận weight f32.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: bf16[3, 2]\n    y = embedding(idx, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("must be f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_declared_dest_wrong_shape_is_u0302() {
    // Đích khai báo f32[2,2] lệch shape [2, 4], nhưng
    // ghi field y là U-0302 ở cổng vùng nhớ.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[3, 2]\n    y: f32[2, 2]\n    y = embedding(idx, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_scalar_declared_dest_is_u0302() {
    // Ghi field y: f32[] là U-0302.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[3, 2]\n    y: f32[]\n    y = embedding(idx, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_in_place_dest_equals_idx_rejected() {
    // idx = embedding(idx, w): idx i32 khác dtype đích f32 nên bị chối;
    // chặn U-0203 ở lowering trước khi verifier xét chồng lấn. Chốt
    // surface ngoài: exit 1, không output.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[3, 2]\n    idx = embedding(idx, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    // Ghi lên idx khai báo là U-0302 ở cổng (báo trước U-0203).
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

const MASKED_FILL_PROGRAM: &str = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    m: bool[2, 2]\n    y = masked_fill(a, m, -1.5)\n}\n";

#[test]
fn run_masked_fill_executes_function_form_report() {
    // a điền mẫu f32 [[1,2],[3,4]]; mask điền pattern 1,0,1,0 theo flat
    // index (chẵn -> 1) nên vị trí (0,0) và (1,0) nhận value -1.5, còn
    // lại giữ nguyên x: [[-1.5, 2.0], [-1.5, 4.0]] (kiểm chứng lần đầu
    // bằng output thật của binary).
    let (code, stdout, stderr) = run_case(&["run"], Some(MASKED_FILL_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = masked_fill(a, m, -1.5): [-1.5 2.0; -1.5 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_masked_fill_fast_lane_matches_ref() {
    let (code, stdout, stderr) = run_case(&["run"], Some(MASKED_FILL_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let (fcode, fstdout, fstderr) = run_case_env(
        &["run"],
        Some(MASKED_FILL_PROGRAM),
        &[("MLL_KERNEL_PATH", "fast")],
    );
    assert_eq!(fcode, 0, "stdout={fstdout:?} stderr={fstderr:?}");
    assert_eq!(fstdout, stdout, "fast lane must be byte-identical to ref");
    assert!(
        fstdout.contains("y = masked_fill(a, m, -1.5): [-1.5 2.0; -1.5 4.0]"),
        "{fstdout:?}"
    );
    assert_release_order(&stderr);
    assert_release_order(&fstderr);
}

#[test]
fn run_silu_then_masked_fill_chain_matches_actual_values() {
    // silu trên mẫu 1,2,3,4 cho x*sigma(x) rồi masked_fill ghi -1.5 vào
    // flat index chẵn (0,0) và (1,0). Giá trị silu làm tròn 1 chữ số thập
    // phân ghim từ output thật lần chạy đầu.
    //
    // Đích silu được masked_fill đọc trực tiếp ở op kế tiếp: live range
    // của mọi tensor được mở rộng tới op cuối ở prepare_plan nên planner
    // không tái sử dụng vùng của s cho đích masked_fill (hồi quy:
    // trước đây snapshot silu đọc ra 0.0 ở (0,0) do vùng bị ghi đè).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    m: bool[2, 2]\n    s = silu(a)\n    y = masked_fill(s, m, -1.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("s = silu(a): [0.7 1.8; 2.9 3.9]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = masked_fill(s, m, -1.5): [-1.5 1.8; -1.5 3.9]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_masked_fill_fresh_dest_again_executes() {
    // Đích khai báo f32[2,2] là field (U-0302); ca dùng đích mới.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    m: bool[2, 2]\n    y = masked_fill(a, m, -1.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = masked_fill(a, m, -1.5): [-1.5 2.0; -1.5 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_masked_fill_wrong_arity_rejected() {
    for call in ["masked_fill(a, m)", "masked_fill(a, m, -1.5, a)"] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 2]\n    m: bool[2, 2]\n    y = {call}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "call={call} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "call={call} {stdout:?}");
        assert!(stderr.contains("U-0205"), "call={call} {stderr:?}");
        assert_release_order(&stderr);
    }
}

#[test]
fn run_masked_fill_unknown_mask_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = masked_fill(a, ghost, -1.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_masked_fill_f32_mask_rejected() {
    // Mask f32 không phải bool: từ chối tường minh ở lowering.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    m: f32[2, 2]\n    y = masked_fill(a, m, -1.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("must be bool"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_masked_fill_mask_shape_mismatch_is_u0203_equal_shape() {
    // CLI v1 equal-shape: mask 1x2 vào x 2x2 bị từ chối U-0203 ở lowering
    // dù planner chấp nhận broadcast mask đó ở mức API.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    m: bool[1, 2]\n    y = masked_fill(a, m, -1.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert!(stderr.contains("equal shapes required"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_masked_fill_bf16_x_rejected() {
    // x bf16 hợp lệ ở field lowering, nhưng masked_fill
    // CLI chỉ nhận x f32.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: bf16[2, 2]\n    m: bool[2, 2]\n    y = masked_fill(a, m, -1.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("must be f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_masked_fill_declared_dest_wrong_shape_is_u0302() {
    // Đích khai báo f32[2,3] lệch shape x, nhưng ghi
    // field y là U-0302 ở cổng vùng nhớ.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    m: bool[2, 2]\n    y: f32[2, 3]\n    y = masked_fill(a, m, -1.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_masked_fill_in_place_dest_equals_x() {
    // Đích trùng toán hạng: t mang giá trị mới, không còn ICE-0501.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    m: bool[2, 2]\n    t = copy(a)\n    t = masked_fill(t, m, -1.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = masked_fill(t, m, -1.5): [-1.5 2.0; -1.5 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_masked_fill_value_too_large_is_u0204() {
    // Giá trị thập phân dài > f32::MAX (elem f32 4 byte): type checker
    // chặn, exit 1 không output. Literal dùng
    // dạng thập phân dài vì lexer không nhận ký pháp mũ (1e39 là lỗi
    // parse, không phải lỗi miền giá trị).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    m: bool[2, 2]\n    y = masked_fill(a, m, 340282400000000000000000000000000000000.0)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0204"), "{stderr:?}");
    assert_release_order(&stderr);
}

const ROPE_PROGRAM: &str = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    c: f32[1, 1]\n    s: f32[1, 1]\n    y = rope(a, c, s)\n}\n";

#[test]
fn run_rope_executes_broadcast_cos_sin_report() {
    // a điền mẫu f32 [[1,2],[3,4]]; c/s [1,1] điền pattern [[1.0]] nên
    // row0: [1-2, 2+1] = [-1.0 3.0], row1: [3-4, 4+3] = [-1.0 7.0]
    // (kiểm chứng lần đầu bằng output thật của binary).
    let (code, stdout, stderr) = run_case(&["run"], Some(ROPE_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = rope(a, c, s): [-1.0 3.0; -1.0 7.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_rope_per_row_cos_sin_executes() {
    // c/s [2,1] điền pattern [[1.0],[2.0]]: row0 c=s=1 giữ nguyên kết
    // quả broadcast; row1 c=s=2: out0 = 3*2-4*2 = -2, out1 = 4*2+3*2 = 14.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    c: f32[2, 1]\n    s: f32[2, 1]\n    y = rope(a, c, s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = rope(a, c, s): [-1.0 3.0; -2.0 14.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_rope_fast_lane_matches_ref() {
    let (code, stdout, stderr) = run_case(&["run"], Some(ROPE_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let (fcode, fstdout, fstderr) =
        run_case_env(&["run"], Some(ROPE_PROGRAM), &[("MLL_KERNEL_PATH", "fast")]);
    assert_eq!(fcode, 0, "stdout={fstdout:?} stderr={fstderr:?}");
    assert_eq!(fstdout, stdout, "fast lane must be byte-identical to ref");
    assert!(
        fstdout.contains("y = rope(a, c, s): [-1.0 3.0; -1.0 7.0]"),
        "{fstdout:?}"
    );
    assert_release_order(&stderr);
    assert_release_order(&fstderr);
}

#[test]
fn run_masked_fill_then_rope_chain_matches_actual_values() {
    // masked_fill ghi -1.5 vào flat index chẵn (0,0) và (1,0) cho
    // [[-1.5, 2.0], [-1.5, 4.0]]; rope với c=s=1: row0 [-1.5-2, 2-1.5]
    // = [-3.5 0.5], row1 [-1.5-4, 4-1.5] = [-5.5 2.5] (ghim từ output
    // thật lần chạy đầu; đích masked_fill được rope đọc ngay ở op sau
    // — live range mở rộng tới op cuối giữ vùng không bị ghi đè).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    m: bool[2, 2]\n    c: f32[1, 1]\n    s: f32[1, 1]\n    t = masked_fill(a, m, -1.5)\n    y = rope(t, c, s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = masked_fill(a, m, -1.5): [-1.5 2.0; -1.5 4.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = rope(t, c, s): [-3.5 0.5; -5.5 2.5]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_rope_wrong_arity_rejected() {
    for call in ["rope(a, c)", "rope(a, c, s, 1, a)"] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 2]\n    c: f32[1, 1]\n    s: f32[1, 1]\n    y = {call}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "call={call} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "call={call} {stdout:?}");
        assert!(stderr.contains("U-0205"), "call={call} {stderr:?}");
        assert_release_order(&stderr);
    }
}

#[test]
fn run_rope_unknown_cos_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    s: f32[1, 1]\n    y = rope(a, ghost, s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_rope_bf16_x_rejected() {
    // x bf16 hợp lệ ở field lowering, nhưng rope CLI
    // chỉ nhận x f32.
    // c, s cũng là bf16 để không lệch dtype giữa toán hạng (U-0201
    // của cổng); giới hạn driver "must be f32" của x vẫn chạm.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: bf16[2, 2]\n    c: bf16[1, 1]\n    s: bf16[1, 1]\n    y = rope(a, c, s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("must be f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_rope_odd_cols_x_is_u0203() {
    // x cols lẻ (3): D phải chẵn cho half-split -> U-0203 ở lowering.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 3]\n    c: f32[1, 1]\n    s: f32[1, 1]\n    y = rope(a, c, s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_rope_cos_cols_wrong_is_u0203() {
    // D = 2 cần cos cols = 1; cos khai báo cols 2 -> U-0203 ở lowering.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    c: f32[1, 2]\n    s: f32[1, 1]\n    y = rope(a, c, s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_rope_in_place_gives_new_value() {
    // Đích trùng toán hạng: t mang giá trị mới, không còn ICE-0501. c = s = 1: mỗi cặp (x0, x1) thành (x0 - x1, x0 + x1).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    c: f32[1, 1]\n    s: f32[1, 1]\n    t = copy(a)\n    t = rope(t, c, s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = rope(t, c, s): [-1.0 3.0; -1.0 7.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

const ARGMAX_PROGRAM: &str =
    "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = argmax(a)\n}\n";

#[test]
fn run_argmax_fresh_dest_executes_scalar_report() {
    // a điền mẫu f32 [[1,2],[3,4]] -> phần tử lớn nhất 4 ở flat index 3;
    // dest mới là scalar i64 không bị pattern-fill (dest-only).
    let (code, stdout, stderr) = run_case(&["run"], Some(ARGMAX_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = argmax(a): 3"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_argmax_fresh_i64_scalar_dest_executes() {
    // Đích `y: i64[]` khai báo bị cổng coi là field (U-0302), nên
    // ca dùng đích mới không khai báo; kỳ vọng số giữ nguyên.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = argmax(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = argmax(a): 3"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_argmax_fast_lane_matches_ref() {
    let (code, stdout, stderr) = run_case(&["run"], Some(ARGMAX_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let (fcode, fstdout, fstderr) = run_case_env(
        &["run"],
        Some(ARGMAX_PROGRAM),
        &[("MLL_KERNEL_PATH", "fast")],
    );
    assert_eq!(fcode, 0, "stdout={fstdout:?} stderr={fstderr:?}");
    assert_eq!(fstdout, stdout, "fast lane must be byte-identical to ref");
    assert!(fstdout.contains("y = argmax(a): 3"), "{fstdout:?}");
    assert_release_order(&stderr);
    assert_release_order(&fstderr);
}

#[test]
fn run_rope_then_argmax_chain_matches() {
    // t = rope(a,c,s) = [-1,3;-1,7] (xem test rope): flat max 7 ở index 3.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    c: f32[1, 1]\n    s: f32[1, 1]\n    t = rope(a, c, s)\n    y = argmax(t)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = rope(a, c, s): [-1.0 3.0; -1.0 7.0]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("y = argmax(t): 3"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_argmax_wider_tensor_executes() {
    // a f32[2,4] điền mẫu 1..8 -> flat max 8 ở index 7.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = argmax(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = argmax(a): 7"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_argmax_wrong_arity_rejected() {
    for call in ["argmax()", "argmax(a, b)"] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = {call}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "call={call} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "call={call} {stdout:?}");
        assert!(stderr.contains("U-0205"), "call={call} {stderr:?}");
        assert_release_order(&stderr);
    }
}

#[test]
fn run_argmax_unknown_x_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    y = argmax(ghost)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_argmax_bf16_x_rejected() {
    // x bf16 hợp lệ ở field lowering, nhưng argmax CLI
    // chỉ nhận x f32.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: bf16[2, 2]\n    y = argmax(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("must be f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_argmax_scalar_x_rejected() {
    // Nguồn scalar `f32[]`: argmax đòi nguồn 2-D như mẫu reduce.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    s: f32[]\n    y = argmax(s)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("must be a 2-D tensor"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_argmax_declared_f32_scalar_dest_is_u0302() {
    // Ghi field
    // `y: f32[]` bị U-0302 tại cổng vùng nhớ, báo trước lỗi kiểu.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: f32[]\n    y = argmax(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_argmax_declared_2d_dest_is_u0302() {
    // Ghi field khai báo `y` là U-0302 (cổng vùng nhớ).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: f32[2, 2]\n    y = argmax(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_argmax_dest_equals_x_rejected() {
    // dest == x khai báo `a`: ghi
    // field `a` bị U-0302 ở cổng vùng nhớ. Không có dòng argmax nào trong stdout.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    a = argmax(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(!stdout.contains("argmax(a)"), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_argmax_empty_x_is_typed_kernel_error() {
    // x rỗng [0,2] qua lowering/planner (mọi rows/cols kể cả 0); kernel
    // trả E_INDEX ở execute, map typed D-0401 (ghim từ output thật của
    // binary: "D-0401: runtime data outside declared bounds").
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[0, 2]\n    y = argmax(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(!stdout.contains("y = argmax"), "{stdout:?}");
    assert!(
        stderr.contains("D-0401: runtime data outside declared bounds"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_argmax_bool_scalar_field_rejected() {
    // Field scalar (i64 2-D được nhận cho đích của sample):
    // `bool[]` vẫn bị chốt scalar ngay cổng field.
    let cases: [(&str, &str); 1] = [(
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    bad: bool[]\n    y = sum(a)\n}\n",
        "scalar tensor fields must be f32 or i64",
    )];
    for (program, needle) in cases {
        let (code, stdout, stderr) = run_case(&["run"], Some(program));
        assert_eq!(
            code, 1,
            "program={program:?} stdout={stdout:?} stderr={stderr:?}"
        );
        assert!(stdout.is_empty(), "program={program:?} {stdout:?}");
        assert!(stderr.contains(needle), "program={program:?} {stderr:?}");
        assert_release_order(&stderr);
    }
}

const DENSE_ATTN_PROGRAM: &str = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    y = dense_attention(q, k, v, 0, true)\n}\n";

#[test]
fn run_dense_attention_causal_scale_zero_executes() {
    // q=k=v cùng pattern điền mẫu [[1,2],[3,4]] (ba tensor riêng cùng
    // shape). scale=0 nên mọi score được nhìn đều 0: hàng 0 causal chỉ
    // thấy khóa 0 -> v[0] = [1.0, 2.0]; hàng 1 softmax đều trên hai khóa
    // -> ([1,2]+[3,4])/2 = [2.0, 3.0] (ghim từ output thật lần chạy đầu).
    let (code, stdout, stderr) = run_case(&["run"], Some(DENSE_ATTN_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = dense_attention(q, k, v, 0, true): [1.0 2.0; 2.0 3.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_non_causal_scale_zero_executes() {
    // Cùng input, causal=false: cả hai hàng đều softmax đều -> [2.0, 3.0].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    y = dense_attention(q, k, v, 0, false)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = dense_attention(q, k, v, 0, false): [2.0 3.0; 2.0 3.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_fast_lane_matches_ref() {
    // Case (a) causal scale0: fast (online softmax + GEMM shims) phải
    // byte-identical với ref trên shape nhỏ này (xác nhận bằng chạy thử).
    let (code, stdout, stderr) = run_case(&["run"], Some(DENSE_ATTN_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let (fcode, fstdout, fstderr) = run_case_env(
        &["run"],
        Some(DENSE_ATTN_PROGRAM),
        &[("MLL_KERNEL_PATH", "fast")],
    );
    assert_eq!(fcode, 0, "stdout={fstdout:?} stderr={fstderr:?}");
    assert_eq!(fstdout, stdout, "fast lane must be byte-identical to ref");
    assert!(
        fstdout.contains("y = dense_attention(q, k, v, 0, true): [1.0 2.0; 2.0 3.0]"),
        "{fstdout:?}"
    );
    assert_release_order(&stderr);
    assert_release_order(&fstderr);
}

#[test]
fn run_dense_attention_scale_half_echoed_in_report() {
    // Scale literal 0.5 echo raw f64 Display trong report, causal false.
    // Giá trị (ghim từ output thật): hàng 0 scores 0.5*[5,11] -> softmax
    // ~[0.047, 0.953] trộn v -> [2.9, 3.9]; hàng 1 scores 0.5*[11,22] ->
    // ~v[1] -> [3.0, 4.0] ở độ chính xác in 1 chữ số thập phân.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    y = dense_attention(q, k, v, 0.5, false)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = dense_attention(q, k, v, 0.5, false): [2.9 3.9; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_empty_keys_writes_zeros() {
    // S=0: k/v f32[0,2] qua lowering/planner, kernel ghi +0 cho mọi hàng.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[0, 2]\n    v: f32[0, 2]\n    y = dense_attention(q, k, v, 0, false)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = dense_attention(q, k, v, 0, false): [0.0 0.0; 0.0 0.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_masked_fill_then_dense_attention_chain_matches() {
    // Chain wiring thật qua snapshot/planner: t = masked_fill(a,m,9.0)
    // điền 9.0 vào flat index chẵn -> [[9,2],[9,4]]; y đọc t làm q với
    // k=v=a=[[1,2],[3,4]], scale=0 non-causal nên giá trị t không ảnh
    // hưởng — cả hai hàng đều trộn đều v -> [2.0, 3.0].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    m: bool[2, 2]\n    t = masked_fill(a, m, 9.0)\n    y = dense_attention(t, a, a, 0, false)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = masked_fill(a, m, 9): [9.0 2.0; 9.0 4.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = dense_attention(t, a, a, 0, false): [2.0 3.0; 2.0 3.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_wrong_arity_rejected() {
    for call in [
        "dense_attention(q, k, v, 0)",
        "dense_attention(q, k, v, 0, true, q)",
    ] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    y = {call}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "call={call} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "call={call} {stdout:?}");
        assert!(stderr.contains("U-0205"), "call={call} {stderr:?}");
        assert_release_order(&stderr);
    }
}

#[test]
fn run_dense_attention_unknown_k_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    v: f32[2, 2]\n    y = dense_attention(q, ghost, v, 0, true)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_bf16_q_rejected() {
    // q bf16 hợp lệ ở field lowering, nhưng dense CLI
    // chỉ nhận q/k/v f32.
    // k, v cũng là bf16 để không lệch dtype giữa toán hạng (U-0201 của cổng).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: bf16[2, 2]\n    k: bf16[2, 2]\n    v: bf16[2, 2]\n    y = dense_attention(q, k, v, 0, true)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("must be f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_scalar_q_rejected() {
    // q scalar `f32[]`: dense đòi q 2-D như mẫu rope. k, v cũng
    // scalar để không lệch shape giữa toán hạng (U-0203 của cổng).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[]\n    k: f32[]\n    v: f32[]\n    y = dense_attention(q, k, v, 0, true)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert!(stderr.contains("needs ndim >= 1"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_d_mismatch_is_u0203() {
    // D lệch: k cols 3 khác q/v cols 2 -> U-0203 ở lowering.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 3]\n    v: f32[2, 2]\n    y = dense_attention(q, k, v, 0, true)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    // Cổng bắt trước lowering nên chỉ kiểm mã U-0203.
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_kv_rows_mismatch_is_u0203() {
    // k.rows (3) != v.rows (2) dù D chung bằng nhau -> U-0203 ở lowering.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[3, 2]\n    v: f32[2, 2]\n    y = dense_attention(q, k, v, 0, true)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    // Cổng bắt trước lowering nên chỉ kiểm mã U-0203.
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_declared_dest_wrong_shape_is_u0302() {
    // Đích khai báo f32[3,2] khác [L, D], nhưng ghi
    // field `y` bị U-0302 ở cổng vùng nhớ.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    y: f32[3, 2]\n    y = dense_attention(q, k, v, 0, true)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_scale_name_rejected() {
    // SCALE là tên tensor thuần (không phải literal) -> helper
    // `parse_scalar_alpha` chối unsupported.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    y = dense_attention(q, k, v, q, false)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("dense_attention scale must be a float"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_scale_bool_rejected() {
    // SCALE là Bool literal -> cùng helper chối unsupported.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    y = dense_attention(q, k, v, true, false)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("dense_attention scale must be a float"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_causal_int_rejected() {
    // CAUSAL là Int(1) -> chối tường minh ở lowering (không
    // mở overload int cho is_causal).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    y = dense_attention(q, k, v, 0, 1)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("is_causal must be a bool literal"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_causal_name_rejected() {
    // CAUSAL là tên tensor thuần -> cũng chối tường minh như Int.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    y = dense_attention(q, k, v, 0, q)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("is_causal must be a bool literal"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_dense_attention_in_place_dest_equals_q() {
    // Đích trùng toán hạng: t mang giá trị mới, không còn ICE-0501. Scale 0: mỗi hàng là trung bình các hàng của v.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n    t = copy(q)\n    t = dense_attention(t, k, v, 0, false)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = dense_attention(t, k, v, 0, false): [2.0 3.0; 2.0 3.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

const SAMPLE_PROGRAM: &str = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, 1, 0, 42)\n}\n";

#[test]
fn run_sample_fresh_dest_executes() {
    // Logits pattern [[1,2,3,4],[5,6,7,8]], temp=1, top_k=0, seed=42.
    // Phép tính độc lập (SplitMix64 của sample.h, script ngoài repo):
    // u = [0.7415648787718233, 0.1599103928769201]; exp tương đối mỗi
    // hàng [0.04978707, 0.13533528, 0.36787945, 1.0], tổng 1.55300179;
    // ngưỡng u*tổng = [1.15165159, 0.24834113]; tích lũy vượt ngưỡng
    // lần đầu tại chỉ số 3 và 2 -> [3; 2]. Đích fresh không bị
    // pattern-fill (dest-only + dtype i64) nên giá trị này nguyên vẹn.
    let (code, stdout, stderr) = run_case(&["run"], Some(SAMPLE_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = sample(a, 1, 0, 42): [3; 2]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_fresh_i64_2x1_dest_executes() {
    // Đích khai báo i64[2,1] là field (U-0302); ca dùng đích
    // mới, kết quả [R, 1] giữ nguyên như fresh.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, 1, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = sample(a, 1, 0, 42): [3; 2]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_fast_lane_matches_ref() {
    // Sample chỉ có lane ref (không có mll_sample_avx2, wrapper không
    // nhận KernelPath): MLL_KERNEL_PATH=fast vẫn chạy kernel ref nên
    // stdout byte-identical với ref.
    let (code, stdout, stderr) = run_case(&["run"], Some(SAMPLE_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let (fcode, fstdout, fstderr) = run_case_env(
        &["run"],
        Some(SAMPLE_PROGRAM),
        &[("MLL_KERNEL_PATH", "fast")],
    );
    assert_eq!(fcode, 0, "stdout={fstdout:?} stderr={fstderr:?}");
    assert_eq!(fstdout, stdout, "sample runs the ref lane on both paths");
    assert!(
        fstdout.contains("y = sample(a, 1, 0, 42): [3; 2]"),
        "{fstdout:?}"
    );
    assert_release_order(&stderr);
    assert_release_order(&fstderr);
}

#[test]
fn run_sample_top_k_two_executes() {
    // top_k=2 giữ {2,3} cả hai hàng: exp [0.36787945, 1.0], tổng
    // 1.36787944; ngưỡng [1.01437135, 0.21873814] -> [3; 2] (phép tính
    // độc lập như case (a)).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, 1, 2, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = sample(a, 1, 2, 42): [3; 2]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_temperature_half_executes() {
    // Temperature 0.5 (f32 kind): logit/temp nhân đôi khoảng cách,
    // exp tương đối [0.00247875, 0.01831564, 0.13533528, 1.0], tổng
    // 1.15612979; ngưỡng [0.85734519, 0.18487716] -> cả hai hàng đều
    // chọn chỉ số 3 -> [3; 3] (phép tính độc lập SplitMix64+softmax).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, 0.5, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = sample(a, 0.5, 0, 42): [3; 3]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_softmax_then_sample_chain_matches() {
    // Chain wiring thật: t = softmax(a) (xác suất
    // [0.0321, 0.0871, 0.2369, 0.6439] mỗi hàng) rồi sample(t, 1, 0, 42)
    // áp exp LẦN HAI lên xác suất: exp tương đối
    // [0.5423, 0.5731, 0.6656, 1.0], tổng 2.7810; ngưỡng
    // [2.0623, 0.4447] -> [3; 0] (phép tính độc lập, khớp output thật;
    // KHÔNG phải shift-invariance như logits gốc vì khoảng cách đã đổi).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    t = softmax(a)\n    y = sample(t, 1, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = softmax(a): [0.0 0.1 0.2 0.6; 0.0 0.1 0.2 0.6]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = sample(t, 1, 0, 42): [3; 0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_empty_rows_executes() {
    // R=0: logits f32[0,4] qua lowering/planner, kernel ghi 0 phần tử,
    // report rỗng `[]`.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[0, 4]\n    y = sample(a, 1, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = sample(a, 1, 0, 42): []"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_sample_wrong_arity_rejected() {
    for call in ["sample(a, 1, 0)", "sample(a, 1, 0, 42, a)"] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 4]\n    y = {call}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "call={call} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "call={call} {stdout:?}");
        assert!(stderr.contains("U-0205"), "call={call} {stderr:?}");
        assert_release_order(&stderr);
    }
}

#[test]
fn run_sample_unknown_logits_is_u0205() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    y = sample(ghost, 1, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_sample_bf16_logits_rejected() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: bf16[2, 4]\n    y = sample(a, 1, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("must be f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_sample_scalar_logits_rejected() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[]\n    y = sample(a, 1, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert!(stderr.contains("needs ndim >= 1"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_sample_declared_scalar_dest_is_u0302() {
    // Ghi field khai báo
    // `y: i64[]` là U-0302 ở cổng vùng nhớ.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y: i64[]\n    y = sample(a, 1, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_sample_declared_f32_dest_is_u0302() {
    // Ghi field khai báo `y: f32[2, 1]` là U-0302.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y: f32[2, 1]\n    y = sample(a, 1, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_sample_dest_equals_logits_is_u0203() {
    // dest == logits khai báo `a`:
    // ghi field `a` là U-0302 ở cổng vùng nhớ.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    a = sample(a, 1, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(!stdout.contains("sample("), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_sample_temperature_name_rejected() {
    // Temperature là tên thuần: helper parse_scalar_alpha chối.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, a, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("sample temperature must be a float"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_temperature_bool_rejected() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, true, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("sample temperature must be a float"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_temperature_zero_is_planner_error() {
    // Temperature 0 qua lowering (Int literal), planner chặn miền —
    // ghim từ output thật: N-0043 qua bề mặt `planner failed:`.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, 0, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(!stdout.contains("sample("), "{stdout:?}");
    assert!(
        stderr.contains(
            "planner failed: sample sp0 shape mismatch: sample temperature 0 must be finite and > 0"
        ),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_temperature_negative_is_planner_error() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, -1, 0, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(!stdout.contains("sample("), "{stdout:?}");
    assert!(
        stderr.contains(
            "planner failed: sample sp0 shape mismatch: sample temperature -1 must be finite and > 0"
        ),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_negative_top_k_is_planner_error() {
    // top_k âm literal được giữ nguyên ở lowering, planner chặn typed.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, 1, -1, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(!stdout.contains("sample("), "{stdout:?}");
    assert!(
        stderr.contains("planner failed: sample sp0 shape mismatch: sample top_k -1 must be >= 0"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_float_top_k_rejected() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, 1, 1.5, 42)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("sample top_k must be an integer literal"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_negative_seed_rejected() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, 1, 0, -1)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("sample seed must be an unsigned integer literal"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_float_seed_rejected() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, 1, 0, 4.2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("sample seed must be an unsigned integer literal"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_sample_name_seed_rejected() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = sample(a, 1, 0, a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("sample seed must be an unsigned integer literal"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

const COPY_PROGRAM: &str =
    "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = copy(a)\n}\n";

#[test]
fn run_copy_fresh_dest_executes() {
    // Đích fresh f32 cùng shape src; pattern-fill theo vị trí
    // [[1,2],[3,4]] nên copy in nguyên mẫu. Đích copy là dest-only
    // (lhs()=src, rhs() rỗng như argmax/sample) nên không bị fill ghi đè.
    let (code, stdout, stderr) = run_case(&["run"], Some(COPY_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = copy(a): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_copy_dest_on_fresh_name_executes() {
    // Đích khai báo f32[2,2] là field (U-0302); ca dùng đích
    // mới, kết quả giữ nguyên.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = copy(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = copy(a): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_copy_fast_lane_matches_ref() {
    // Copy chỉ có lane ref (không có lane fast AVX2, wrapper
    // dispatch_copy_checked không nhận KernelPath): MLL_KERNEL_PATH=fast
    // vẫn chạy kernel ref nên stdout byte-identical với ref (parity
    // hiển nhiên vì cùng một đường ref).
    let (code, stdout, stderr) = run_case(&["run"], Some(COPY_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let (fcode, fstdout, fstderr) =
        run_case_env(&["run"], Some(COPY_PROGRAM), &[("MLL_KERNEL_PATH", "fast")]);
    assert_eq!(fcode, 0, "stdout={fstdout:?} stderr={fstderr:?}");
    assert_eq!(fstdout, stdout, "copy runs the ref lane on both paths");
    assert!(
        fstdout.contains("y = copy(a): [1.0 2.0; 3.0 4.0]"),
        "{fstdout:?}"
    );
    assert_release_order(&stderr);
    assert_release_order(&fstderr);
}

#[test]
fn run_copy_then_matmul_same_step_chain() {
    // Chain cùng bước: c = copy(a) chạy xong ở segment copy trước
    // matmul cùng bước để matmul đọc được đích copy. a và b cùng
    // pattern [[1,2],[3,4]] nên y = c @ b = [[7,10],[15,22]] (`@`
    // là matmul).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c = copy(a)\n    y = c @ b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("c = copy(a): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = c @ b: [7.0 10.0; 15.0 22.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_copy_then_argmax_chain() {
    // Chain copy -> argmax: argmax đọc đích copy [[1,2],[3,4]] -> 3
    // tại vị trí phẳng 3 (hàng 1, cột 1).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = copy(a)\n    z = argmax(y)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = copy(a): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("z = argmax(y): 3"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_copy_empty_rows_executes() {
    // R=0: src f32[0,2] qua lowering/planner, kernel numel=0 ghi 0
    // phần tử, report rỗng `[]`.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[0, 2]\n    y = copy(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("y = copy(a): []"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_copy_wrong_arity_rejected() {
    for call in ["copy()", "copy(a, a)"] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 2]\n    y = {call}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "call={call} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "call={call} {stdout:?}");
        assert!(stderr.contains("U-0205"), "call={call} {stderr:?}");
        assert_release_order(&stderr);
    }
}

#[test]
fn run_copy_unknown_src_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    y = copy(ghost)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_copy_bf16_src_rejected() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: bf16[2, 2]\n    y = copy(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("copy src a must be f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_copy_scalar_src_rejected() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[]\n    y = copy(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("must be a 2-D tensor"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_copy_declared_wrong_shape_dest_is_u0302() {
    // Đích khai báo f32[3,2] lệch shape src, nhưng
    // ghi field `y` là U-0302 ở cổng vùng nhớ.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: f32[3, 2]\n    y = copy(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_copy_declared_i64_dest_is_u0302() {
    // Ghi field `y: i64[2, 2]`
    // là U-0302 ở cổng vùng nhớ.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: i64[2, 2]\n    y = copy(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_copy_in_place_gives_same_value() {
    // Đích trùng toán hạng: t mang giá trị mới, không còn ICE-0501.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    t = copy(a)\n    t = copy(t)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = copy(t): [1.0 2.0; 3.0 4.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

const TOPK_PROGRAM: &str =
    "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    (v, ix) = topk(a, 2)\n}\n";

#[test]
fn run_topk_fresh_pair_dest_executes() {
    // Pattern a = [[1,2,3,4],[5,6,7,8]]; top-2 mỗi hàng theo kernel
    // (giá trị giảm dần, tie-break chỉ số tăng dần): values [[4,3],[8,7]],
    // indices [[3,2],[3,2]]. Runner gọi snapshot hai lần cho cùng op nên
    // in hai dòng: values qua report_line, indices là dòng thứ hai.
    let (code, stdout, stderr) = run_case(&["run"], Some(TOPK_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("v = topk(a, 2): [4.0 3.0; 8.0 7.0]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("ix = topk(a, 2): [3 2; 3 2]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_topk_renamed_pair_dests_execute() {
    // Đích khai báo v, ix là field (U-0302); ca dùng cặp đích
    // mới vals, idx; số kỳ vọng giữ nguyên.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    (vals, idx) = topk(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("vals = topk(a, 2): [4.0 3.0; 8.0 7.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("idx = topk(a, 2): [3 2; 3 2]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_topk_fast_lane_matches_ref() {
    // Lane fast có symbol riêng `mll_topk_avx2` (thân scalar như ref):
    // MLL_KERNEL_PATH=fast cho stdout byte-identical với ref trên case (a)
    // (ghim từ chạy thật cả hai lane).
    let (code, stdout, stderr) = run_case(&["run"], Some(TOPK_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let (fcode, fstdout, fstderr) =
        run_case_env(&["run"], Some(TOPK_PROGRAM), &[("MLL_KERNEL_PATH", "fast")]);
    assert_eq!(fcode, 0, "stdout={fstdout:?} stderr={fstderr:?}");
    assert_eq!(fstdout, stdout, "topk fast lane matches ref");
    assert!(
        fstdout.contains("v = topk(a, 2): [4.0 3.0; 8.0 7.0]"),
        "{fstdout:?}"
    );
    assert!(
        fstdout.contains("ix = topk(a, 2): [3 2; 3 2]"),
        "{fstdout:?}"
    );
    assert_release_order(&stderr);
    assert_release_order(&fstderr);
}

#[test]
fn run_topk_k_zero_executes() {
    // k=0: values/indices [2,0] hợp lệ; decoder snapshot cho rows_text
    // rỗng mỗi hàng, nối bằng "; " nên hai hàng cho đúng `[; ]` cho cả
    // hai dòng báo cáo (quan sát thật, ghim nguyên văn).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    (v, ix) = topk(a, 0)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("v = topk(a, 0): [; ]"), "{stdout:?}");
    assert!(stdout.contains("ix = topk(a, 0): [; ]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_topk_k_equals_cols_executes() {
    // k=C=4: kernel trả values đã sắp giảm dần theo giá trị
    // [[4,3,2,1],[8,7,6,5]] (KHÔNG phải thứ tự pattern gốc của a) và
    // indices [3 2 1 0] mỗi hàng (quan sát thật).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    (v, ix) = topk(a, 4)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("v = topk(a, 4): [4.0 3.0 2.0 1.0; 8.0 7.0 6.0 5.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("ix = topk(a, 4): [3 2 1 0; 3 2 1 0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_topk_then_argmax_chain() {
    // Chain topk -> argmax: argmax đọc values [[4,3],[8,7]] -> phần tử
    // lớn nhất 8.0 tại vị trí phẳng 2.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    (v, ix) = topk(a, 2)\n    z = argmax(v)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("v = topk(a, 2): [4.0 3.0; 8.0 7.0]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("ix = topk(a, 2): [3 2; 3 2]"), "{stdout:?}");
    assert!(stdout.contains("z = argmax(v): 2"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_topk_single_dest_rejected() {
    // `y = topk(a, 2)` một đích: đường Assign cũ không hạ callee topk
    // (topk chỉ có ngữ nghĩa pair-dest) -> unsupported tường minh.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    y = topk(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert!(stderr.contains("unknown name `topk`"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_topk_wrong_arity_rejected() {
    for call in ["topk(a)", "topk(a, 2, 3)"] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 4]\n    (v, ix) = {call}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "call={call} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "call={call} {stdout:?}");
        assert!(stderr.contains("U-0205"), "call={call} {stderr:?}");
        assert_release_order(&stderr);
    }
}

#[test]
fn run_topk_unknown_x_is_u0205() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    (v, ix) = topk(ghost, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_topk_bf16_x_rejected() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: bf16[2, 4]\n    (v, ix) = topk(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("topk x a must be f32"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_topk_scalar_x_rejected() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[]\n    (v, ix) = topk(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert!(stderr.contains("needs ndim >= 1"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_topk_non_integer_k_rejected() {
    // Float và tên tensor không phải literal nguyên: type checker chặn k.
    for kexpr in ["1.5", "a"] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 4]\n    (v, ix) = topk(a, {kexpr})\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "k={kexpr} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "k={kexpr} {stdout:?}");
        assert!(stderr.contains("U-0205"), "{stderr:?}");
        assert!(
            stderr.contains("topk k must be a non-negative integer literal"),
            "{stderr:?}"
        );
        assert_release_order(&stderr);
    }
}

#[test]
fn run_topk_negative_k_is_u0205() {
    // k âm là `Neg(Int)`, không phải literal nguyên không âm: type checker
    // chặn, exit 1, stdout rỗng.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    (v, ix) = topk(a, -1)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(!stdout.contains("topk("), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert!(
        stderr.contains("topk k must be a non-negative integer literal"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_topk_k_greater_than_cols_is_planner_error() {
    // k=5 > C=4: planner chặn miền k typed (TopkShape) ở prepare, như
    // case âm; chuỗi thật ghim từ chạy thử.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    (v, ix) = topk(a, 5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(!stdout.contains("topk("), "{stdout:?}");
    assert!(
        stderr.contains(
            "planner failed: topk tk0 shape mismatch: topk k 5 must satisfy 0 <= k <= cols 4"
        ),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_topk_declared_values_wrong_shape_is_u0302() {
    // Values khai báo f32[2,3] lệch [R,k], nhưng ghi
    // field `v` là U-0302 ở cổng vùng nhớ.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    v: f32[2, 3]\n    (v, ix) = topk(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_topk_declared_indices_f32_is_u0302() {
    // Ghi field `ix` khai báo là
    // U-0302 ở cổng vùng nhớ.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    ix: f32[2, 2]\n    (v, ix) = topk(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_topk_duplicate_dests_rejected() {
    // Hai đích trùng tên bị chối ngay tại lowering bằng U-0205 như mẫu
    // duplicate tensor name của field (ghim chuỗi thật).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    (v, v) = topk(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("U-0205: duplicate tensor name v"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_topk_values_dest_equals_x() {
    // Đích trùng toán hạng: t mang giá trị mới, không còn ICE-0501.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 4]\n    t = copy(a)\n    (t, ix) = topk(t, 4)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = topk(t, 4): [4.0 3.0 2.0 1.0; 8.0 7.0 6.0 5.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("ix = topk(t, 4): [3 2 1 0; 3 2 1 0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

// ---------------------------------------------------------------------------
// Paged attention / paged KV write. Các fill chỉ số ở đây là MẪU
// CỦA DRIVER (không phải data loader / ngữ nghĩa ngôn ngữ đầy đủ):
// block_table := 0 (trang 0), tok_seq := 0 (sequence 0), tok_pos :=
// 0,1,... theo chỉ số phẳng, ctx_len := 1,2,... theo chỉ số phẳng;
// q/k_new/v_new f32 giữ pattern theo vị trí cũ của driver. Cache là
// PoolMemory thật do runner dựng descriptor kv_cache từ view của nó.
// ---------------------------------------------------------------------------

const PAGED_PROGRAM: &str = "\
train TinyLM on Corpus {\n    can_fail: true\n    k: f32[2, 4]\n    v: f32[2, 4]\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    tp: i32[2, 1]\n    cl: i32[2, 1]\n    paged_kv_write(k, v, bt, ts, tp, 1, 2)\n    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n}\n";

#[test]
fn run_paged_kv_write_then_paged_attention_executes() {
    // (a) Pattern f32 theo vị trí: k=v=q=[[1,2,3,4],[5,6,7,8]].
    // kv_write ghi slot 0 (tok_pos 0) K=V=[1,2,3,4] và slot 1
    // (tok_pos 1) K=V=[5,6,7,8] vào trang 0 (block_table mẫu = 0).
    // attn scale=0: hàng 0 ctx_len=1 chỉ thấy V0 -> [1,2,3,4]; hàng 1
    // ctx_len=2 với softmax đều -> trung bình (V0+V1)/2 = [3,4,5,6].
    let (code, stdout, stderr) = run_case(&["run"], Some(PAGED_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("kv_cache = paged_kv_write(k, v, bt, ts, tp, 1, 2): []"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains(
            "y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2): [1.0 2.0 3.0 4.0; 3.0 4.0 5.0 6.0]"
        ),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("input sample: driver-filled deterministic pattern"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_dest_named_kv_cache_keeps_its_snapshot_line() {
    // Tensor THẬT tên "kv_cache" là dest của op
    // khác (scale, khác op_index với paged_kv_write — hoặc không có
    // paged_kv_write nào) vẫn phải in dòng báo cáo của nó, không bị
    // closure snapshot của kv_write nuốt mất.
    let scale_program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    kv_cache = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(scale_program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("kv_cache = scale(a, 2): [2.0 4.0; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);

    let attn_program = "\
train TinyLM on Corpus {\n    can_fail: true\n    k: f32[2, 4]\n    v: f32[2, 4]\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    tp: i32[2, 1]\n    cl: i32[2, 1]\n    paged_kv_write(k, v, bt, ts, tp, 1, 2)\n    kv_cache = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(attn_program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("kv_cache = paged_kv_write(k, v, bt, ts, tp, 1, 2): []"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("kv_cache = paged_attention(q, bt, ts, cl, 0, 1, 1, 2): [1.0 2.0 3.0 4.0; 3.0 4.0 5.0 6.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attention_fresh_dest_again_executes() {
    // (b) Đích khai báo y: f32[2,4] là field (U-0302); ca dùng
    // đích mới, cùng kết quả như fresh.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    k: f32[2, 4]\n    v: f32[2, 4]\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    tp: i32[2, 1]\n    cl: i32[2, 1]\n    paged_kv_write(k, v, bt, ts, tp, 1, 2)\n    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("kv_cache = paged_kv_write(k, v, bt, ts, tp, 1, 2): []"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains(
            "y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2): [1.0 2.0 3.0 4.0; 3.0 4.0 5.0 6.0]"
        ),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_paged_fast_lane_matches_ref() {
    // (c) Paged ở lane này chỉ có ref kernel (fast lane chưa có):
    // MLL_KERNEL_PATH=fast cho stdout byte-identical với ref trên (a).
    let (code, stdout, stderr) = run_case(&["run"], Some(PAGED_PROGRAM));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let (fcode, fstdout, fstderr) = run_case_env(
        &["run"],
        Some(PAGED_PROGRAM),
        &[("MLL_KERNEL_PATH", "fast")],
    );
    assert_eq!(fcode, 0, "stdout={fstdout:?} stderr={fstderr:?}");
    assert_eq!(
        fstdout, stdout,
        "paged fast lane must be byte-identical to ref"
    );
    assert!(
        fstdout.contains(
            "y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2): [1.0 2.0 3.0 4.0; 3.0 4.0 5.0 6.0]"
        ),
        "{fstdout:?}"
    );
    assert_release_order(&stderr);
    assert_release_order(&fstderr);
}

#[test]
fn run_paged_attention_then_argmax_chain() {
    // (d) Chain attn -> argmax: y phẳng [1,2,3,4,3,4,5,6], max=6 ở
    // chỉ số phẳng 7 (ghim từ chạy thật).
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    k: f32[2, 4]\n    v: f32[2, 4]\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    tp: i32[2, 1]\n    cl: i32[2, 1]\n    paged_kv_write(k, v, bt, ts, tp, 1, 2)\n    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n    z = argmax(y)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains(
            "y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2): [1.0 2.0 3.0 4.0; 3.0 4.0 5.0 6.0]"
        ),
        "{stdout:?}"
    );
    assert!(stdout.contains("z = argmax(y): 7"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_paged_and_topk_snapshots_count_together() {
    // Đếm dòng snapshot khi paged và topk cùng chương trình: 3 calls
    // (kv_write, attn, topk) -> 4 dòng = calls + số topk calls (mỗi
    // topk hai dòng, kv_write đúng một dòng qua callback kv_cache);
    // debug_assert ở execute ghim công thức này (chạy debug ở đây).
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    k: f32[2, 4]\n    v: f32[2, 4]\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    tp: i32[2, 1]\n    cl: i32[2, 1]\n    paged_kv_write(k, v, bt, ts, tp, 1, 2)\n    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n    (vv, ix) = topk(q, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("kv_cache = paged_kv_write(k, v, bt, ts, tp, 1, 2): []"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains(
            "y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2): [1.0 2.0 3.0 4.0; 3.0 4.0 5.0 6.0]"
        ),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("vv = topk(q, 2): [4.0 3.0; 8.0 7.0]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("ix = topk(q, 2): [3 2; 3 2]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attn_wrong_arity_rejected() {
    // Thiếu PAGE_TOKENS (7/8 đối số) -> unsupported tường minh.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    cl: i32[2, 1]\n    y = paged_attention(q, bt, ts, cl, 0, 1, 1)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_paged_kv_write_wrong_arity_rejected() {
    // Thiếu PAGE_TOKENS (6/7 đối số) -> unsupported tường minh.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    k: f32[2, 4]\n    v: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    tp: i32[2, 1]\n    paged_kv_write(k, v, bt, ts, tp, 1)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_paged_kv_write_assign_dest_rejected() {
    // Gán vào dest là lỗi: paged_kv_write chỉ là Expr-statement,
    // đường Assign cũ không có callee này -> unsupported như callee lạ.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    k: f32[2, 4]\n    v: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    tp: i32[2, 1]\n    y = paged_kv_write(k, v, bt, ts, tp, 1, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert!(
        stderr.contains("`paged_kv_write(...)` is a statement and has no value"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attn_unknown_q_is_u0205() {
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    cl: i32[2, 1]\n    y = paged_attention(ghost, bt, ts, cl, 0, 1, 1, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attn_bf16_q_rejected() {
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: bf16[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    cl: i32[2, 1]\n    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("paged_attention q q must be f32"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attn_block_table_f32_rejected() {
    // block_table phải i32 (không phải f32) ở lowering.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 4]\n    bt: f32[1, 2]\n    ts: i32[2, 1]\n    cl: i32[2, 1]\n    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("paged_attention block_table bt must be i32"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attn_tok_seq_f32_rejected() {
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: f32[2, 1]\n    cl: i32[2, 1]\n    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("paged_attention tok_seq ts must be i32"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attn_block_table_rows2_is_u0203() {
    // Chỉ hỗ trợ một sequence: block_table rows=2 -> U-0203 tường minh.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 4]\n    bt: i32[2, 2]\n    ts: i32[2, 1]\n    cl: i32[2, 1]\n    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert!(
        stderr.contains("paged_attention block_table bt must have rows == 1"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attn_hq_zero_is_planner_error() {
    // H_Q=0 literal giữ nguyên ở lowering, planner chặn typed ở
    // prepare (ghim chuỗi thật từ chạy thử).
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    cl: i32[2, 1]\n    y = paged_attention(q, bt, ts, cl, 0, 0, 1, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(!stdout.contains("paged_attention("), "{stdout:?}");
    assert!(
        stderr.contains(
            "planner failed: paged_attention pa0 shape mismatch: paged_attention requires h_q>=1, h_kv>=1 and page_tokens>=1, got h_q=0, h_kv=1, page_tokens=2"
        ),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attn_hq_not_multiple_hkv_is_planner_error() {
    // H_Q % H_KV != 0 (2, 3) -> planner typed ở prepare.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    cl: i32[2, 1]\n    y = paged_attention(q, bt, ts, cl, 0, 2, 3, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains(
            "planner failed: paged_attention pa0 shape mismatch: paged_attention h_q 2 must be a multiple of h_kv 3 (h_q % h_kv == 0)"
        ),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attn_page_tokens_zero_is_planner_error() {
    // PAGE_TOKENS=0 -> planner typed ở prepare.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    cl: i32[2, 1]\n    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 0)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains(
            "planner failed: paged_attention pa0 shape mismatch: paged_attention requires h_q>=1, h_kv>=1 and page_tokens>=1, got h_q=1, h_kv=1, page_tokens=0"
        ),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attn_scale_tensor_name_rejected() {
    // SCALE là tên tensor (không phải literal) -> helper
    // parse_scalar_alpha chối unsupported.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    cl: i32[2, 1]\n    y = paged_attention(q, bt, ts, cl, q, 1, 1, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("paged_attention scale must be a float, negated float, or integer literal"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_paged_attn_tok_rows_mismatch_ctx_is_u0203() {
    // tok_seq.rows != ctx_len.rows -> U-0203 ngay tại lowering.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    cl: i32[3, 1]\n    y = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    // Lệch rows giữa toán hạng do cổng báo U-0203 trước lowering.
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

// --- Loader tok -> tensor i64 input/target ---

#[test]
fn run_tok_loader_happy_embedding_i64_input_target() {
    // Tokens [16,17,18,19,20] (V=32): input = tok[..4] = [16,17,18,19],
    // target = tok[1..] = [17,18,19,20], cả hai i64[1, 4] với bound
    // seq <= 16. w là mẫu f32 theo vị trí: hàng r của w = [2r+1, 2r+2].
    // y nhìn input: hàng 16..19 -> [[33,34],[35,36],[37,38],[39,40]] phẳng
    // một hàng [33.0 ... 40.0]. target được nạp đúng chứng minh qua
    // embedding(target, w): hàng 17..20 -> [35.0 ... 42.0] (cast từ i64
    // chưa được hỗ trợ nên không quan sát target trực tiếp được).
    let program = "\
dataset CorpusDS {\n    source: \"n61_happy.tok\"\n    format: \"tok\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n}\ntrain TinyLM on CorpusDS {\n    can_fail: true\n    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[32, 2]\n    y = embedding(input, w)\n    y2 = embedding(target, w)\n}\n";
    let (code, stdout, stderr) =
        run_tok_case(program, "n61_happy.tok", Some(&[16, 17, 18, 19, 20]));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("input sample: tok loader (n61_happy.tok, 5 tokens)"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y = embedding(input, w): [33.0 34.0 35.0 36.0 37.0 38.0 39.0 40.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("y2 = embedding(target, w): [35.0 36.0 37.0 38.0 39.0 40.0 41.0 42.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_tok_loader_bound_exceeded_is_d0401_without_loader_line() {
    // 5 tokens -> độ dài chuỗi 4 > bound seq <= 2: D-0401, không cắt ngầm,
    // stdout không có dòng input sample của loader.
    let program = "\
dataset CorpusDS {\n    source: \"n61_bound.tok\"\n    format: \"tok\"\n    input: i64[seq <= 2]\n    target: i64[seq <= 2]\n}\ntrain TinyLM on CorpusDS {\n    can_fail: true\n    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[32, 2]\n    y = embedding(input, w)\n}\n";
    let (code, stdout, stderr) =
        run_tok_case(program, "n61_bound.tok", Some(&[16, 17, 18, 19, 20]));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(!stdout.contains("tok loader"), "{stdout:?}");
    assert!(stderr.contains("D-0401"), "{stderr:?}");
    assert!(
        stderr.contains("exceeds seq bound 2 on field `input`"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_tok_loader_numel_mismatch_is_d0401() {
    // 5 tokens -> cần numel 4 nhưng tensor khai báo numel 3: D-0401 typed.
    let program = "\
dataset CorpusDS {\n    source: \"n61_numel.tok\"\n    format: \"tok\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n}\ntrain TinyLM on CorpusDS {\n    can_fail: true\n    input: i64[1, 3]\n    target: i64[1, 3]\n    w: f32[32, 2]\n    y = embedding(input, w)\n}\n";
    let (code, stdout, stderr) =
        run_tok_case(program, "n61_numel.tok", Some(&[16, 17, 18, 19, 20]));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(stderr.contains("D-0401"), "{stderr:?}");
    assert!(
        stderr.contains("tok loader tensor `input` numel 3 != tokens-1 (4)"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_tok_loader_missing_file_is_d0405() {
    // File tok không tồn tại: TokError::Io mang diagnostic D-0405.
    let program = "\
dataset CorpusDS {\n    source: \"n61_missing.tok\"\n    format: \"tok\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n}\ntrain TinyLM on CorpusDS {\n    can_fail: true\n    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[32, 2]\n    y = embedding(input, w)\n}\n";
    let (code, stdout, stderr) = run_tok_case(program, "n61_missing.tok", None);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(stderr.contains("D-0405"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_tok_loader_missing_file_names_path_and_os_cause() {
    // Headline D-0405 nêu đường dẫn file và lỗi của hệ điều hành (ENOENT).
    let program = "\
dataset CorpusDS {\n    source: \"n61_missing_os.tok\"\n    format: \"tok\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n}\ntrain TinyLM on CorpusDS {\n    can_fail: true\n    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[32, 2]\n    y = embedding(input, w)\n}\n";
    let (code, stdout, stderr) = run_tok_case(program, "n61_missing_os.tok", None);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(stderr.contains("D-0405"), "{stderr:?}");
    assert!(
        stderr.contains("cannot read or write tok file "),
        "{stderr:?}"
    );
    assert!(stderr.contains("n61_missing_os.tok"), "{stderr:?}");
    assert!(stderr.contains("No such file or directory"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_tok_loader_format_txt_is_unsupported() {
    // format khác "tok" trên dataset được tham chiếu: unsupported tường minh
    // kèm tên dataset + format trong headline (chặn trước khi đọc file).
    let program = "\
dataset CorpusDS {\n    source: \"n61_txt.tok\"\n    format: \"txt\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n}\ntrain TinyLM on CorpusDS {\n    can_fail: true\n    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[32, 2]\n    y = embedding(input, w)\n}\n";
    let (code, stdout, stderr) = run_tok_case(program, "n61_txt.tok", Some(&[16, 17, 18, 19, 20]));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(stderr.contains("dataset CorpusDS"), "{stderr:?}");
    assert!(
        stderr.contains("format \"txt\" is not supported"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_tok_loader_missing_format_is_unsupported() {
    // Dataset được tham chiếu nhưng thiếu field format: unsupported kèm tên.
    let program = "\
dataset CorpusDS {\n    source: \"n61_noformat.tok\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n}\ntrain TinyLM on CorpusDS {\n    can_fail: true\n    input: i64[1, 4]\n    target: i64[1, 4]\n    w: f32[32, 2]\n    y = embedding(input, w)\n}\n";
    let (code, stdout, stderr) =
        run_tok_case(program, "n61_noformat.tok", Some(&[16, 17, 18, 19, 20]));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(
        stderr.contains("dataset CorpusDS") && stderr.contains("no `format` string field"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_unreferenced_dataset_keeps_pattern_fill_behavior() {
    // Hồi quy: dataset đã khai báo nhưng không được train block nào tham
    // chiếu (và train tham chiếu tên chưa khai báo như chương trình cũ)
    // giữ nguyên hành vi cũ — bỏ qua dataset, điền mẫu tất định, dòng
    // báo cáo pattern cũ từng byte — kể cả khi dataset đó khai format lạ.
    let program = "\
dataset Unused {\n    source: \"n61_never_read.tok\"\n    format: \"txt\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n}\ntrain TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    out = a + b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("input sample: driver-filled deterministic pattern"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("out = a + b: [2.0 4.0; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_embedding_i64_idx_pattern_fill_executes() {
    // idx i64 (không nạp tok): mẫu flat % V ghi 8 byte/phần tử; kết quả
    // trùng chương trình idx i32 sẵn có (idx [[0,1],[2,0]], w [[1,2],[3,4],[5,6]]).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i64[2, 2]\n    w: f32[3, 2]\n    y = embedding(idx, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = embedding(idx, w): [1.0 2.0 3.0 4.0; 5.0 6.0 1.0 2.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

// --- Tensor 1-D trong driver và cross_entropy ---

/// Các hàng số trong `[a b; c d]` của dòng bắt đầu bằng `prefix` (`;` ngăn hàng).
fn dot6a_rows(stdout: &str, prefix: &str) -> Vec<Vec<f64>> {
    let line = stdout
        .lines()
        .find(|l| l.starts_with(prefix))
        .unwrap_or_else(|| panic!("thiếu dòng {prefix:?} trong {stdout:?}"));
    let body = line
        .split_once('[')
        .and_then(|(_, rest)| rest.rsplit_once(']'))
        .map(|(body, _)| body)
        .unwrap_or_else(|| panic!("dòng không có [..]: {line:?}"));
    body.split(';')
        .map(|row| {
            row.split_whitespace()
                .map(|v| {
                    v.parse::<f64>()
                        .unwrap_or_else(|e| panic!("số lạ {v:?}: {e}"))
                })
                .collect::<Vec<f64>>()
        })
        .collect()
}

fn dot6a_assert_rows(got: &[Vec<f64>], want: &[Vec<f64>], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: số hàng sai: {got:?}");
    for (g, w) in got.iter().zip(want) {
        assert_eq!(g.len(), w.len(), "{what}: số cột sai: {got:?}");
        for (a, b) in g.iter().zip(w) {
            assert!(
                (a - b).abs() <= tol,
                "{what}: {a} lệch {b} quá {tol}: {got:?}"
            );
        }
    }
}

const DOT6A_CE_CHAIN: &str = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i64[3]\n    w: f32[3, 2]\n    m: f32[2, 3]\n    target: i64[3]\n    e = embedding(idx, w)\n    h = e @ m\n    l = cross_entropy(h, target)\n    backward(l)\n}\n";

/// Kỳ vọng tính tay cho `DOT6A_CE_CHAIN`. Đầu vào điền theo driver: w = [[1,2],[3,4],[5,6]]
/// (flat + 1), m = [[1,2,3],[4,5,6]] (flat + 1), idx và target là i64 điền flat % V = [0,1,2]
/// (V >= 3 đều cho [0,1,2]). Khi đó e = w, h = e @ m = [[9,12,15],[19,26,33],[29,40,51]].
/// Loss trung bình: hàng 0 = 6 + ln(1 + e^-3 + e^-6) = 6.0509458; hàng 1 = 7 + ln(1 + e^-7 +
/// e^-14) = 7.0009123; hàng 2 = ln(1 + e^-11 + e^-22) = 0.0000167; loss = 4.3506249.
/// Grad: dL/dh = (p - onehot)/3 với p = softmax(h) theo hàng, p0 = [0.0023556, 0.0473142,
/// 0.9503302], p1 = [0.0000008, 0.0009110, 0.9990881], p2 = [0.0, 0.0000167, 0.9999833].
/// Khi đó dL/dh = [[-0.3325481, 0.0157714, 0.3167767], [0.0000003, -0.3330297, 0.3330294],
/// [0.0, 0.0000056, -0.0000056]]; grad_e = dL/dh @ m^T; grad_w[r] = grad_e[i] với idx_i = r;
/// grad_m = e^T @ dL/dh. Hai ma trận grad cuối: grad_w = [[0.6493248, 0.6493248],
/// [0.3330291, 0.3330291], [-0.0000056, -0.0000056]], grad_m = [[-0.3325473, -0.9832896,
/// 1.3158368], [-0.6650951, -1.3005422, 1.9656373]]. In {:.1} sai tối đa 0.05; dung sai 0.06.
fn dot6a_check_ce_chain(lane: &str) {
    let (code, stdout, stderr) =
        run_case_env(&["run"], Some(DOT6A_CE_CHAIN), &[("MLL_KERNEL_PATH", lane)]);
    assert_eq!(code, 0, "[{lane}] stdout={stdout:?} stderr={stderr:?}");
    assert!(
        !stdout.contains("grad idx:") && !stdout.contains("grad target:"),
        "[{lane}] idx và target là i64, không được có dòng grad: {stdout:?}"
    );
    dot6a_assert_rows(
        &dot6a_rows(&stdout, "h = e @ m: "),
        &[
            vec![9.0, 12.0, 15.0],
            vec![19.0, 26.0, 33.0],
            vec![29.0, 40.0, 51.0],
        ],
        0.05,
        "h",
    );
    dot6a_assert_rows(
        &dot6a_rows(&stdout, "l = cross_entropy(h, target): "),
        &[vec![4.3506249]],
        0.06,
        "loss",
    );
    dot6a_assert_rows(
        &dot6a_rows(&stdout, "grad w: "),
        &[
            vec![0.6493248, 0.6493248],
            vec![0.3330291, 0.3330291],
            vec![-0.0000056, -0.0000056],
        ],
        0.06,
        "grad w",
    );
    dot6a_assert_rows(
        &dot6a_rows(&stdout, "grad m: "),
        &[
            vec![-0.3325473, -0.9832896, 1.3158368],
            vec![-0.6650951, -1.3005422, 1.9656373],
        ],
        0.06,
        "grad m",
    );
    assert_release_order(&stderr);
}

#[test]
fn dot6a_cross_entropy_chain_ref_lane_matches_hand_values() {
    dot6a_check_ce_chain("ref");
}

#[test]
fn dot6a_cross_entropy_chain_fast_lane_matches_hand_values() {
    dot6a_check_ce_chain("fast");
}

#[test]
fn dot6a_embedding_1d_idx_executes_without_flattened_error() {
    // idx i64[3] là tensor 1-D: embedding nhận, kết quả 2-D [3,2] không bị coi là phẳng.
    // idx điền flat % V với V = 3 nên idx = [0,1,2] và y = [[1,2],[3,4],[5,6]].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i64[3]\n    w: f32[3, 2]\n    y = embedding(idx, w)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(!stderr.contains("flattened embedding"), "{stderr:?}");
    dot6a_assert_rows(
        &dot6a_rows(&stdout, "y = embedding(idx, w): "),
        &[vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]],
        1e-9,
        "y",
    );
    assert_release_order(&stderr);
}

#[test]
fn dot6a_cast_reading_1d_tensor_is_n0043() {
    // Op khác (cast) đọc tensor 1-D là N-0043 ở driver, dù typeck nhận mọi cặp cast.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i64[3]\n    c = cast(idx, f32)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn dot6a_f32_1d_tensor_is_n0043() {
    // Tensor số thực 1-D chưa được driver nhận: N-0043.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[3]\n    y = sum(a)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn dot6a_tok_loader_fills_1d_input_and_target() {
    // tok [16..20]: input = tokens[0..4] = [16,17,18,19], target = tokens[1..5] = [17,18,19,20]
    // (cùng quy ước với ca tok 2-D). w hàng r = [2r+1, 2r+2] (flat + 1), nên
    // y = embedding(input, w) = [[33,34],[35,36],[37,38],[39,40]] và
    // y2 = embedding(target, w) = [[35,36],[37,38],[39,40],[41,42]].
    let program = "\
dataset CorpusDS {\n    source: \"dot6a_1d.tok\"\n    format: \"tok\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n}\ntrain TinyLM on CorpusDS {\n    can_fail: true\n    input: i64[4]\n    target: i64[4]\n    w: f32[32, 2]\n    y = embedding(input, w)\n    y2 = embedding(target, w)\n}\n";
    let (code, stdout, stderr) = run_tok_case(program, "dot6a_1d.tok", Some(&[16, 17, 18, 19, 20]));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("input sample: tok loader (dot6a_1d.tok, 5 tokens)"),
        "{stdout:?}"
    );
    dot6a_assert_rows(
        &dot6a_rows(&stdout, "y = embedding(input, w): "),
        &[
            vec![33.0, 34.0],
            vec![35.0, 36.0],
            vec![37.0, 38.0],
            vec![39.0, 40.0],
        ],
        1e-9,
        "y",
    );
    dot6a_assert_rows(
        &dot6a_rows(&stdout, "y2 = embedding(target, w): "),
        &[
            vec![35.0, 36.0],
            vec![37.0, 38.0],
            vec![39.0, 40.0],
            vec![41.0, 42.0],
        ],
        1e-9,
        "y2",
    );
    assert_release_order(&stderr);
}

// --- `backward(loss)` qua driver ---

#[test]
fn run_backward_matmul_softmax_chain_grad_lines() {
    // Loss l = sum(t), t = masked_fill(s, m, -1.5), m điền pattern 1,0,1,0 theo
    // chỉ số phẳng: ô 0 và 2 bị che, ô 1 và 3 giữ nguyên, nên grad_s = [[0,1],[0,1]].
    // Không dùng sum(s) trực tiếp: tổng mỗi hàng softmax bằng 1 nên grad_s toàn 0.
    // loss_scale 16.0 (lũy thừa 2, chính xác) nhân mọi grad lên 16 để không bị
    // {:.1} làm tròn về 0. Các số dưới đây đã nhân 16.
    // a = b = [[1,2],[3,4]] (pattern vị trí của driver);
    // c = a@b = [[7,10],[15,22]];
    // s = softmax(c): hàng 0 = softmax([7,10]): p0 = 1/(1+e^3) = 0.04742587,
    // p1 = 0.95257413; hàng 1 = softmax([15,22]): p0 = 1/(1+e^7) = 0.00091105,
    // p1 = 0.99908895 (in {:.1}: [0.0 1.0; 0.0 1.0]).
    // Softmax backward grad_c = p*(g - Σ_k p_k g_k), g = 16*[0,1] mỗi hàng:
    //   hàng 0: grad_c = [-16*d, 16*d], d = p0*p1 = 0.04517666
    //     -> [-0.72282656, 0.72282656] -> in {:.1}: [-0.7 0.7].
    //   hàng 1: e = p0*p1 = 0.00091022; grad_c = [-16*e, 16*e]
    //     = [-0.01456352, 0.01456352] -> in {:.1}: [-0.0 0.0].
    // grad_a = grad_c @ b^T, b^T = [[1,3],[2,4]], hàng i = [g_i0*1 + g_i1*2, g_i0*3 + g_i1*4]:
    //   hàng 0: [-16d + 32d, -48d + 64d] = [16d, 16d] = [0.72282656, 0.72282656] -> [0.7 0.7]
    //   hàng 1: [16e, 16e] = [0.01456352, 0.01456352] -> [0.0 0.0]
    // grad_b = a^T @ grad_c, grad_b[k][j] = Σ_i a[i][k]*grad_c[i][j]:
    //   k=0 (hàng [1,3] của a^T): [-16d - 48e, 16d + 48e] = [-0.76651712, 0.76651712] -> [-0.8 0.8]
    //   k=1 (hàng [2,4] của a^T): [-32d - 64e, 32d + 64e] = [-1.5039072, 1.5039072] -> [-1.5 1.5]
    // grad_s = [[0,16],[0,16]] -> [0.0 16.0; 0.0 16.0]. Loss l không in grad.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        loss_scale: 16.0\n    }\n    a: f32[2, 2]\n    b: f32[2, 2]\n    m: bool[2, 2]\n    c = a @ b\n    s = softmax(c)\n    t = masked_fill(s, m, -1.5)\n    l = sum(t)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("c = a @ b: [7.0 10.0; 15.0 22.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("s = softmax(c): [0.0 1.0; 0.0 1.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("t = masked_fill(s, m, -1.5): [-1.5 1.0; -1.5 1.0]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("grad a: [0.7 0.7; 0.0 0.0]"), "{stdout:?}");
    assert!(
        stdout.contains("grad b: [-0.8 0.8; -1.5 1.5]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("grad c: [-0.7 0.7; -0.0 0.0]"),
        "{stdout:?}"
    );
    assert!(
        stdout.contains("grad s: [0.0 16.0; 0.0 16.0]"),
        "{stdout:?}"
    );
    assert!(!stdout.contains("grad l:"), "{stdout:?}");
    let ga = stdout.find("grad a:").expect("grad a");
    let gb = stdout.find("grad b:").expect("grad b");
    let gc = stdout.find("grad c:").expect("grad c");
    let fs = stdout.find("s = softmax(c):").expect("forward s");
    assert!(
        fs < ga && ga < gb && gb < gc,
        "thứ tự dòng grad sai: {stdout:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_backward_silu_loss_grad_x() {
    // (b) Tính tay: x = [[1,2],[3,4]], a = silu(x), l = sum(a): seed 1 ở mọi ô
    // của a nên grad_x = silu'(x) từng ô, với silu'(x) = σ(x)·(1 + x·(1-σ(x))):
    //   x=1: σ = 0.73105858, silu' = 0.73105858·1.26894142 = 0.92767047 -> 0.9
    //   x=2: σ = 0.88079708, silu' = 0.88079708·1.23840584 = 1.09078427 -> 1.1
    //   x=3: σ = 0.95257413, silu' = 0.95257413·1.14227761 = 1.08810397 -> 1.1
    //   x=4: σ = 0.98201379, silu' = 0.98201379·1.07194484 = 1.05266462 -> 1.1
    // grad x -> [0.9 1.1; 1.1 1.1].
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    x: f32[2, 2]\n    a = silu(x)\n    l = sum(a)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("a = silu(x): [0.7 1.8; 2.9 3.9]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("grad x: [0.9 1.1; 1.1 1.1]"), "{stdout:?}");
    assert!(!stdout.contains("grad l:"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_backward_wrong_arity_rejected() {
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = silu(a)\n    backward()\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_backward_unknown_loss_is_u0205() {
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = silu(a)\n    backward(ghost)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_backward_twice_is_unsupported() {
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = silu(a)\n    l = sum(y)\n    backward(l)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("only one backward per program"),
        "{stderr:?}"
    );
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_backward_binary_op_now_supported() {
    // Autodiff hỗ trợ binary backward: builder không chối
    // phép cộng; CLI cấp workspace thật cho đường cộng dồn của
    // run_backward_chain. Loss l = sum(c) (vô hướng): seed 1 ở mọi ô của c,
    // c = a + b nên grad a = grad b = [[1,1],[1,1]] (đạo hàm của cộng bằng 1).
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c = a + b\n    l = sum(c)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("grad a: [1.0 1.0; 1.0 1.0]"), "{stdout:?}");
    assert!(stdout.contains("grad b: [1.0 1.0; 1.0 1.0]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_backward_untouched_loss_is_loss_not_computed() {
    // `unused` đã khai báo (qua kiểm U-0205) nhưng không op nào của khối sinh
    // ra nó: không có gì để lấy đạo hàm, nên backward bị chối (N-0042) thay vì
    // chạy với đồ thị rỗng.
    // Loss khai báo f32[1, 1] (một phần tử) để luật một phần tử không chen vào
    // trước lỗi planner này.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    unused: f32[1, 1]\n    y = silu(a)\n    backward(unused)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains(
            "N-0042: planner failed: backward loss tensor unused is not computed by any operation"
        ),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

#[test]
fn run_backward_assign_form_still_rejected() {
    // Dạng gán giữ nguyên hành vi chối hiện hành của đường Assign:
    // callee "backward" không đặc biệt hoá ở đó. Loss là sum(a) (vô hướng) để
    // luật một phần tử không chen vào trước lỗi này.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    l = sum(a)\n    y = backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0205"), "{stderr:?}");
    assert!(
        stderr.contains("`backward(...)` is a statement and has no value"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

// --- loss_scale trong TrainMemory làm seed backward ---

#[test]
fn run_backward_loss_scale_two_doubles_silu_grad() {
    // Tính tay: như test silu ở trên (x = [[1,2],[3,4]], l = sum(silu(x)),
    // seed 1 ở mọi ô): grad x = silu'(x) -> [0.9 1.1; 1.1 1.1]. Với loss_scale: 2,
    // seed là 2 nên grad x = 2·silu'(x): 2·0.92767047 = 1.85534094 -> 1.9;
    // 2·1.09078427 = 2.18156854 -> 2.2; 2·1.08810397 = 2.17620794 -> 2.2;
    // 2·1.05266462 = 2.10532924 -> 2.1 (làm tròn từ giá trị thật gấp đôi, không
    // phải gấp đôi số đã làm tròn). Forward không đổi; định dạng dòng grad giữ nguyên.
    let unscaled = "\
train TinyLM on Corpus {\n    can_fail: true\n    x: f32[2, 2]\n    a = silu(x)\n    l = sum(a)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(unscaled));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("grad x: [0.9 1.1; 1.1 1.1]"), "{stdout:?}");
    assert_release_order(&stderr);

    let scaled = "\
train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        loss_scale: 2\n    }\n    x: f32[2, 2]\n    a = silu(x)\n    l = sum(a)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(scaled));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("a = silu(x): [0.7 1.8; 2.9 3.9]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("grad x: [1.9 2.2; 2.2 2.1]"), "{stdout:?}");
    assert!(!stdout.contains("grad l:"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_backward_loss_scale_zero_rejected_by_schema() {
    // loss_scale: 0 (<= 0) là U-0206 ở cổng `resolve`, lỗi đứng trước hạ.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        loss_scale: 0\n    }\n    x: f32[2, 2]\n    a = silu(x)\n    l = sum(a)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0206"), "{stderr:?}");
    assert!(stderr.contains("loss_scale"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_backward_loss_scale_tensor_name_rejected() {
    // loss_scale không phải literal số (tên tensor x) là U-0206 ở cổng: sai loại giá trị
    // (số cho f32), thông điệp nêu tên field.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    x: f32[2, 2]\n    memory: TrainMemory {\n        budget: 1 GiB\n        loss_scale: x\n    }\n    a = silu(x)\n    l = sum(a)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0206"), "{stderr:?}");
    assert!(stderr.contains("loss_scale"), "{stderr:?}");
    assert_release_order(&stderr);
}

// --- save/load_checkpoint qua driver ---

#[test]
fn run_checkpoint_roundtrip_save_then_load() {
    // (a) Chương trình A tính y = scale(a, 2) (a mẫu vị trí [[1,2],[3,4]]
    // -> y [[2,4],[6,8]]) rồi save_checkpoint; chương trình B khai báo
    // a,y cùng shape/dtype, load_checkpoint rồi quan sát qua a = copy(y):
    // nếu load đúng, a nhận đúng y của A. Dòng loaded đứng ngay sau dòng
    // input sample và trước dòng snapshot; dòng saved đứng cuối báo cáo.
    // Nạp đòi mọi tensor của B có trong file, nên A cũng sinh z;
    // B không dùng a nên a không vào plan và không được nạp.
    let prog_a = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2)\n    z = copy(y)\n    save_checkpoint(\"n69_roundtrip.ckpt\")\n}\n";
    let prog_b = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: f32[2, 2]\n    z = copy(y)\n    load_checkpoint(\"n69_roundtrip.ckpt\")\n}\n";
    let results = run_checkpoint_case(&[prog_a, prog_b], "n69_roundtrip.ckpt", None);
    let (code_a, stdout_a, stderr_a) = &results[0];
    assert_eq!(*code_a, 0, "stdout={stdout_a:?} stderr={stderr_a:?}");
    assert!(
        stdout_a.contains("y = scale(a, 2): [2.0 4.0; 6.0 8.0]"),
        "{stdout_a:?}"
    );
    assert!(
        stdout_a.contains("checkpoint saved (n69_roundtrip.ckpt, 3 tensors)"),
        "{stdout_a:?}"
    );
    let fs_a = stdout_a.find("y = scale(a, 2):").expect("snapshot A");
    let saved_a = stdout_a
        .find("checkpoint saved (n69_roundtrip.ckpt, 3 tensors)")
        .expect("saved line A");
    assert!(fs_a < saved_a, "dòng saved phải sau snapshot: {stdout_a:?}");
    assert_release_order(stderr_a);
    let (code_b, stdout_b, stderr_b) = &results[1];
    assert_eq!(*code_b, 0, "stdout={stdout_b:?} stderr={stderr_b:?}");
    assert!(
        stdout_b.contains("checkpoint loaded (n69_roundtrip.ckpt, 2 tensors)"),
        "{stdout_b:?}"
    );
    assert!(
        stdout_b.contains("z = copy(y): [2.0 4.0; 6.0 8.0]"),
        "giá trị nạp phải đúng kết quả của A: {stdout_b:?}"
    );
    let input_b = stdout_b.find("input sample:").expect("input sample B");
    let loaded_b = stdout_b
        .find("checkpoint loaded (n69_roundtrip.ckpt, 2 tensors)")
        .expect("loaded line B");
    let snap_b = stdout_b.find("z = copy(y):").expect("snapshot B");
    assert!(
        input_b < loaded_b && loaded_b < snap_b,
        "dòng loaded phải sau input sample và trước snapshot: {stdout_b:?}"
    );
    assert_release_order(stderr_b);
}

#[test]
fn run_checkpoint_load_overwrites_pattern_fill() {
    // (b) A lưu y = scale(a, 3) = [[3,6],[9,12]]; B không có load thì
    // y bị điền mẫu vị trí [[1,2],[3,4]] và a = copy(y) sẽ cho đúng mẫu
    // đó. Giá trị quan sát được khác mẫu chứng minh dòng nạp thắng
    // pattern fill của tensor nguồn.
    let prog_a = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 3)\n    z = copy(y)\n    save_checkpoint(\"n69_overwrite.ckpt\")\n}\n";
    let prog_b = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: f32[2, 2]\n    z = copy(y)\n    load_checkpoint(\"n69_overwrite.ckpt\")\n}\n";
    let results = run_checkpoint_case(&[prog_a, prog_b], "n69_overwrite.ckpt", None);
    let (code_b, stdout_b, stderr_b) = &results[1];
    assert_eq!(*code_b, 0, "stdout={stdout_b:?} stderr={stderr_b:?}");
    assert!(
        stdout_b.contains("z = copy(y): [3.0 6.0; 9.0 12.0]"),
        "giá trị nạp phải thắng pattern fill: {stdout_b:?}"
    );
    assert!(
        !stdout_b.contains("z = copy(y): [1.0 2.0; 3.0 4.0]"),
        "không được giữ pattern fill [[1,2],[3,4]]: {stdout_b:?}"
    );
    assert_release_order(stderr_b);
}

#[test]
fn run_checkpoint_load_and_save_both_lines_order() {
    // Cả hai lệnh cùng có mặt trong một chương trình: dòng loaded sau
    // input sample (trước snapshot), dòng saved ở cuối báo cáo sau
    // snapshot — thứ tự cố định.
    let prog_a = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2)\n    z = copy(y)\n    save_checkpoint(\"n69_both_in.ckpt\")\n}\n";
    let prog_b = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: f32[2, 2]\n    z = copy(y)\n    load_checkpoint(\"n69_both_in.ckpt\")\n    save_checkpoint(\"n69_both_out.ckpt\")\n}\n";
    let results = run_checkpoint_case(&[prog_a, prog_b], "n69_both_in.ckpt", None);
    let (code_b, stdout_b, stderr_b) = &results[1];
    assert_eq!(*code_b, 0, "stdout={stdout_b:?} stderr={stderr_b:?}");
    let input_b = stdout_b.find("input sample:").expect("input sample B");
    let loaded_b = stdout_b
        .find("checkpoint loaded (n69_both_in.ckpt, 2 tensors)")
        .expect("loaded line B");
    let snap_b = stdout_b.find("z = copy(y):").expect("snapshot B");
    let saved_b = stdout_b
        .find("checkpoint saved (n69_both_out.ckpt, 2 tensors)")
        .expect("saved line B");
    assert!(
        input_b < loaded_b && loaded_b < snap_b && snap_b < saved_b,
        "thứ tự dòng checkpoint sai: {stdout_b:?}"
    );
    assert_release_order(stderr_b);
}

#[test]
fn run_checkpoint_load_missing_file_is_d0406() {
    // (c) File checkpoint không tồn tại: CheckpointError::Io mang
    // diagnostic D-0406 (kind io), stdout không có dòng kết quả.
    let prog_b = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: f32[2, 2]\n    z = copy(y)\n    load_checkpoint(\"n69_missing.ckpt\")\n}\n";
    let results = run_checkpoint_case(&[prog_b], "n69_missing.ckpt", None);
    let (code, stdout, stderr) = &results[0];
    assert_eq!(*code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(stderr.contains("D-0406"), "{stderr:?}");
    assert!(
        stderr.contains("cannot read or write checkpoint file"),
        "{stderr:?}"
    );
    assert!(stderr.contains("kind: io"), "{stderr:?}");
    assert_release_order(stderr);
}

#[test]
fn run_checkpoint_load_bad_magic_is_d0406() {
    // (c) File sai định dạng (bytes rác >= header do helper test ghi):
    // CheckpointError::BadMagic mang diagnostic D-0406 (kind bad_magic).
    let prog_b = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y: f32[2, 2]\n    z = copy(y)\n    load_checkpoint(\"n69_bad.ckpt\")\n}\n";
    let results = run_checkpoint_case(&[prog_b], "n69_bad.ckpt", Some(b"garbage-bytes-123456"));
    let (code, stdout, stderr) = &results[0];
    assert_eq!(*code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(stderr.contains("D-0406"), "{stderr:?}");
    assert!(
        stderr.contains("checkpoint file has wrong magic"),
        "{stderr:?}"
    );
    assert!(stderr.contains("kind: bad_magic"), "{stderr:?}");
    assert_release_order(stderr);
}

#[test]
fn run_checkpoint_load_missing_tensor_is_d0406() {
    // (d) File của A chỉ có {a, y}; B chạm thêm tensor w (và đích z do
    // lowering chèn) nên expected qua load_matching thiếu w trước:
    // MissingTensor mang diagnostic D-0406 (kind missing_tensor).
    let prog_a = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2)\n    save_checkpoint(\"n69_mt.ckpt\")\n}\n";
    let prog_b = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[2, 2]\n    z = scale(w, 2)\n    load_checkpoint(\"n69_mt.ckpt\")\n}\n";
    let results = run_checkpoint_case(&[prog_a, prog_b], "n69_mt.ckpt", None);
    let (code_b, stdout_b, stderr_b) = &results[1];
    assert_eq!(*code_b, 1, "stdout={stdout_b:?} stderr={stderr_b:?}");
    assert!(stdout_b.is_empty(), "không được in output: {stdout_b:?}");
    assert!(stderr_b.contains("D-0406"), "{stderr_b:?}");
    assert!(
        stderr_b.contains("checkpoint is missing a required tensor"),
        "{stderr_b:?}"
    );
    assert!(stderr_b.contains("kind: missing_tensor"), "{stderr_b:?}");
    assert!(stderr_b.contains("tensor: w"), "{stderr_b:?}");
    assert_release_order(stderr_b);
}

#[test]
fn run_checkpoint_save_twice_is_unsupported() {
    // (d) Lệnh save thứ hai cùng loại trong một chương trình bị chối
    // tường minh ở lowering (như backward thứ hai).
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2)\n    save_checkpoint(\"n69_twice.ckpt\")\n    save_checkpoint(\"n69_twice.ckpt\")\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains(
            "a second `save_checkpoint(...)` in one program is not lowered yet (only one save_checkpoint per program)"
        ),
        "{stderr:?}"
    );
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_checkpoint_load_twice_is_unsupported() {
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2)\n    load_checkpoint(\"n69_x.ckpt\")\n    load_checkpoint(\"n69_x.ckpt\")\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains(
            "a second `load_checkpoint(...)` in one program is not lowered yet (only one load_checkpoint per program)"
        ),
        "{stderr:?}"
    );
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_checkpoint_wrong_arity_is_unsupported() {
    // (d) Sai arity của cả load lẫn save đều bị chối tường minh.
    // Arity của load/save_checkpoint do cổng báo U-0205, không phải
    // thông điệp lowering "takes exactly 1 argument".
    for (stmt, needle) in [
        ("load_checkpoint()", "U-0205"),
        ("load_checkpoint(\"n69_x.ckpt\", \"n69_y.ckpt\")", "U-0205"),
        ("save_checkpoint()", "U-0205"),
    ] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2)\n    {stmt}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "stmt={stmt} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "stmt={stmt} {stdout:?}");
        assert!(stderr.contains(needle), "stmt={stmt} {stderr:?}");
        assert_release_order(&stderr);
    }
}

#[test]
fn run_checkpoint_non_string_arg_is_unsupported() {
    // (d) Đối số không phải Str literal (tên tensor thuần, số nguyên)
    // bị chối tường minh ở lowering cho cả load lẫn save.
    for (stmt, needle) in [
        (
            "load_checkpoint(a)",
            "load_checkpoint argument must be a string literal",
        ),
        (
            "save_checkpoint(a)",
            "save_checkpoint argument must be a string literal",
        ),
        (
            "save_checkpoint(3)",
            "save_checkpoint argument must be a string literal",
        ),
    ] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2)\n    {stmt}\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "stmt={stmt} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "stmt={stmt} {stdout:?}");
        assert!(stderr.contains(needle), "stmt={stmt} {stderr:?}");
        assert_release_order(&stderr);
    }
}

/// Chương trình decode cho các ca lỗi hình: `logits` là field
/// f32[rows, 8] được điền mẫu ở execute, `body` là các câu trong `repeat` (thụt lề
/// 12 cột, mỗi câu một dòng, đã kèm ký tự dòng mới).
fn infer_decode_program(
    rows: u32,
    repeat: u32,
    gen_bound: u32,
    from_name: &str,
    body: &str,
) -> String {
    format!(
        "infer TinyLM {{\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= {gen_bound}]\n    logits: f32[{rows}, 8]\n    sequence s from {from_name} {{\n        repeat {repeat} times {{\n{body}        }}\n    }}\n}}\n"
    )
}

#[test]
fn run_infer_decode_without_stop_sample_rows_is_u0203() {
    // Mẫu cũ "sample một lần rồi chép hàng" bị bỏ: `next` có bốn
    // phần tử nên append là U-0203 lúc biên dịch. Stdout rỗng, không có dòng tokens.
    let body =
        "            next = sample(logits, 1, 0, 42)\n            tokens.append(keep next)\n";
    let program = infer_decode_program(4, 4, 64, "prompt", body);
    let (code, stdout, stderr) = run_case(&["run"], Some(&program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_infer_decode_stop_when_sample_rows_is_u0203() {
    // Mẫu cũ có stop when vẫn bị chối U-0203: `next` có nhiều hơn một phần tử, và
    // stop when không đổi điều đó.
    let body = "            next = sample(logits, 1, 0, 5)\n            tokens.append(keep next)\n            stop when next == 6\n";
    let program = infer_decode_program(4, 4, 64, "prompt", body);
    let (code, stdout, stderr) = run_case(&["run"], Some(&program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_infer_decode_form_and_shape_errors_are_typed() {
    // Các ca lỗi hình (stdout rỗng, không dòng tokens, mã 1):
    // from sai tên cổng, cận gen, cổng input thiếu cận trên, append sai đích,
    // stop-when so với tensor thay vì Int literal. Mỗi ca dùng thân đúng ngoài lỗi
    // đang thử để không lỗi nào che lỗi khác. Hai ca cũ bị bỏ: "repeat vượt số hàng
    // logits" và "câu gán lạ trong repeat" (thân được
    // phép gán theo đường hạ Assign).
    let argmax_body = "            next = argmax(logits)\n            tokens.append(keep next)\n";
    let without_bound = infer_decode_program(1, 4, 64, "prompt", argmax_body)
        .replace("i64[seq <= 512]", "i64[seq]");
    let cases: Vec<(&str, String, Vec<&str>)> = vec![
        (
            "sequence from wrong name",
            infer_decode_program(1, 4, 64, "other", argmax_body),
            vec!["N-0043", "does not match input port \"prompt\""],
        ),
        (
            "repeat count exceeds gen bound",
            infer_decode_program(1, 4, 2, "prompt", argmax_body),
            vec!["U-0304"],
        ),
        (
            "append wrong target",
            infer_decode_program(
                1,
                4,
                64,
                "prompt",
                "            next = argmax(logits)\n            other.append(keep next)\n",
            ),
            vec!["U-0205", "unknown name `other`"],
        ),
        (
            "stop eos is a tensor name",
            infer_decode_program(
                1,
                4,
                64,
                "prompt",
                "            next = argmax(logits)\n            tokens.append(keep next)\n            stop when next == logits\n",
            ),
            vec!["U-0201", "expected i64, found f32"],
        ),
        (
            "input port without upper bound",
            without_bound,
            vec!["U-0304", "has no declared upper bound"],
        ),
    ];
    for (name, program, needles) in cases {
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(code, 1, "case={name} stdout={stdout:?} stderr={stderr:?}");
        assert!(stdout.is_empty(), "case={name} {stdout:?}");
        assert!(!stdout.contains("tokens:"), "case={name} {stdout:?}");
        for needle in needles {
            assert!(
                stderr.contains(needle),
                "case={name} needle={needle:?} stderr={stderr:?}"
            );
        }
        assert_release_order(&stderr);
    }
}

#[test]
fn run_infer_without_sequence_keeps_old_path() {
    // Khối infer không chứa `sequence` giữ nguyên đường hạ cũ: field và
    // gán matmul thuần vẫn chạy và in dòng snapshot như train.
    let program = "infer TinyLM {\n    can_fail: true\n    a: f32[2, 3]\n    b: f32[3, 2]\n    out = a @ b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("out = a @ b: [22.0 28.0; 49.0 64.0]"),
        "{stdout:?}"
    );
    assert!(!stdout.contains("tokens:"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_checkpoint_assign_form_still_rejected() {
    // Dạng gán giữ nguyên hành vi chối hiện hành của đường Assign:
    // save/load không đặc biệt hoá ở đó (như paged_kv_write/backward).
    for callee in ["save_checkpoint", "load_checkpoint"] {
        let program = format!(
            "train TinyLM on Corpus {{\n    can_fail: true\n    a: f32[2, 2]\n    y = {callee}(\"n69_x.ckpt\")\n}}\n"
        );
        let (code, stdout, stderr) = run_case(&["run"], Some(&program));
        assert_eq!(
            code, 1,
            "callee={callee} stdout={stdout:?} stderr={stderr:?}"
        );
        assert!(stdout.is_empty(), "callee={callee} {stdout:?}");
        assert!(stderr.contains("U-0205"), "{stderr:?}");
        assert!(
            stderr.contains(&format!("`{callee}(...)` is a statement and has no value")),
            "{stderr:?}"
        );
        assert_release_order(&stderr);
    }
}

#[test]
fn run_memory_autocast_bf16_changes_matmul_rounding() {
    // Autocast qua memory block: với scale 3.7,
    // matmul f32 thuần in [... 81.4] trong khi autocast bf16 (cast a2,
    // b sang bf16 RNE, out tạm bf16 rồi cast ngược f32) in [... 81.5]
    // — tính độc lập bằng Python mô phỏng bf16 RNE.
    // Thiếu field autocast giữ đường cũ.
    let base = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    a2 = scale(a, 3.7)\n    y = a2 @ b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(base));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = a2 @ b: [25.9 37.0; 55.5 81.4]"),
        "{stdout:?}"
    );
    let with_autocast = "train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        autocast: \"bf16\"\n    }\n    a: f32[2, 2]\n    b: f32[2, 2]\n    a2 = scale(a, 3.7)\n    y = a2 @ b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(with_autocast));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = a2 @ b: [25.9 37.0; 55.5 81.5]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
    // Giá trị autocast lạ là U-0206 ở cổng (off, bf16, f16).
    let bad = "train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        autocast: \"f32\"\n    }\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(bad));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0206"), "{stderr:?}");
    assert!(stderr.contains("autocast"), "{stderr:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_large_binary_uses_thread_pool_path_correctly() {
    // Binary đủ lớn (>= 65536 phần tử) qua đường runner có thread pool:
    // kết quả phải đúng như tuần tự.
    // a[i,j] pattern theo vị trí = i*256+j+1; y = a + a nên phần tử
    // cuối = 2 * 65536 = 131072, phần tử đầu = 2.
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[256, 256]\n    y = a + a\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("131072.0"),
        "thiếu giá trị cuối: {stdout:.200}..."
    );
    assert_release_order(&stderr);
}

#[test]
fn run_rmsnorm_backward_through_cli() {
    // Weight [1,2] của CLI phải được chuyển 1-D
    // tại điểm gọi rmsnorm_backward (kernel đòi ndim==1) như forward.
    // a=[[1,2],[3,4]], w=[[1,2]], eps=0.001, loss l = sum(y): seed 1 ở mọi ô y.
    // Công thức đối chiếu với ca seed e00 (grad_x=[0.5059,-0.2528],
    // grad_w=0.6323): r = sqrt(mean(x²)+eps), D = 2, S = Σ_j w_j x_j, và
    //   grad_x_i = (1/r)·(w_i - x_i·S/(D·r²)),  grad_w_j = Σ_hàng x_j/r.
    // hàng 0: r² = 2.501, 1/r = 0.6323291, S = 1+4 = 5, D·r² = 5.002:
    //   grad_x = 0.6323291·[1-5/5.002, 2-10/5.002] = 0.6323291·[0.00039984, 0.00079968]
    //   = [0.00025281, 0.00050566] -> {:.1}: 0.0 0.0.
    // hàng 1: r² = 12.501, 1/r = 0.2828313, S = 3+8 = 11, D·r² = 25.002:
    //   grad_x = 0.2828313·[1-33/25.002, 2-44/25.002] = 0.2828313·[-0.31990, 0.24014]
    //   = [-0.09048, 0.06792] -> {:.1}: -0.1 0.1.
    // grad_x -> [0.0 0.0; -0.1 0.1].
    // grad_w_0 = 1/r0 + 3/r1 = 0.6323291 + 0.8484939 = 1.4808230 -> 1.5;
    // grad_w_1 = 2/r0 + 4/r1 = 1.2646582 + 1.1313252 = 2.3959834 -> 2.4.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    w: f32[1, 2]\n    y = rmsnorm(a, w, 0.001)\n    l = sum(y)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.contains("grad a: [0.0 0.0; -0.1 0.1]"), "{stdout:?}");
    assert!(stdout.contains("grad w: [1.5 2.4]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_backward_diamond_large_workspace() {
    // Diamond silu→(t+t) trên tensor 300×300 cần
    // workspace cộng dồn 4*align64(360000B) ≈ 1.44MB — vượt sàn cũ
    // 1 MiB. grad a[0,0] = 2*silu'(1) = 1.855... in [1.9 ...].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[300, 300]\n    t = silu(a)\n    y = t + t\n    l = sum(y)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:.200} stderr={stderr:?}");
    assert!(stdout.contains("grad a: [1.9 "), "{stdout:.200}");
    assert_release_order(&stderr);
}

#[test]
fn run_backward_diamond_512_workspace() {
    // Phản ví dụ: diamond [512,512] cần
    // temp 4*1MiB + kernel binary-backward 2*1MiB = 6MiB workspace;
    // CLI cấp theo công thức đó (không còn sàn cố định 1MiB).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[512, 512]\n    t = silu(a)\n    y = t + t\n    l = sum(y)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:.200} stderr={stderr:?}");
    assert!(stdout.contains("grad a: [1.9 "), "{stdout:.200}");
    assert_release_order(&stderr);
}

#[test]
fn run_autocast_matmul_backward_grads() {
    // Backward qua matmul có autocast bf16
    // cho grad đúng. a = b = [[1,2],[3,4]] (bf16 biểu diễn đúng các số này);
    // y = a @ b = [[7,10],[15,22]] (bf16 giữ đúng). l = sum(y): grad_y = 1 ở mọi
    // ô (exact trong bf16); grad lá là f32 sau khi cast ngược:
    //   grad_a = grad_y @ b^T: mỗi hàng [1+2, 3+4] = [3, 7] -> [3.0 7.0; 3.0 7.0];
    //   grad_b = a^T @ grad_y: hàng k là tổng cột k của a, [1+3, 2+4] = [4, 6],
    //     mỗi hàng lặp 2 lần -> [4.0 4.0; 6.0 6.0].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        autocast: \"bf16\"\n    }\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = a @ b\n    l = sum(y)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = a @ b: [7.0 10.0; 15.0 22.0]"),
        "{stdout:?}"
    );
    assert!(stdout.contains("grad a: [3.0 7.0; 3.0 7.0]"), "{stdout:?}");
    assert!(stdout.contains("grad b: [4.0 4.0; 6.0 6.0]"), "{stdout:?}");
    assert_release_order(&stderr);
}

#[test]
fn run_large_autocast_matmul_fits_workspace() {
    // Scratch tự cấp của runner phải tính theo
    // nhu cầu thật (temp-out bf16 512KiB + workspace kernel) thay vì
    // cố định 1 MiB — matmul 512x512 autocast qua CLI phải chạy được
    // và khác đường không autocast ở các chữ số đã làm tròn.
    let plain = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[512, 512]\n    b: f32[512, 512]\n    y = a @ b\n}\n";
    let (code1, stdout1, stderr1) = run_case(&["run"], Some(plain));
    assert_eq!(code1, 0, "stdout={stdout1:.200} stderr={stderr1:?}");
    let autocast = "train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        autocast: \"bf16\"\n    }\n    a: f32[512, 512]\n    b: f32[512, 512]\n    y = a @ b\n}\n";
    let (code2, stdout2, stderr2) = run_case(&["run"], Some(autocast));
    assert_eq!(code2, 0, "stdout={stdout2:.200} stderr={stderr2:?}");
    assert!(stdout2.contains("y = a @ b: ["), "{stdout2:.200}");
    assert_ne!(stdout1, stdout2, "autocast phải đổi làm tròn ở cỡ này");
    assert_release_order(&stderr2);
}

#[test]
fn run_tok_loader_and_load_checkpoint_combo_rejected() {
    // load_checkpoint chạy sau fill sẽ lặng lẽ ghi đè
    // input/target vừa nạp từ tok trong khi báo cáo vẫn in
    // "tok loader" — tổ hợp này bị chối tường minh ở lowering.
    let program = "\
dataset Corpus {\n    source: \"x.tok\"\n    format: \"tok\"\n    input: i64[seq <= 16]\n    target: i64[seq <= 16]\n}\ntrain TinyLM on Corpus {\n    can_fail: true\n    input: i64[1, 4]\n    target: i64[1, 4]\n    load_checkpoint(\"m.ckpt\")\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(
        stderr.contains("`load_checkpoint` combined with a referenced tok dataset"),
        "{stderr:?}"
    );
    assert_release_order(&stderr);
}

// Embedding có n_idx × n_w tràn u64 phải là lỗi typed (exit 1), không panic.
#[test]
fn run_embedding_out_cols_overflow_is_typed_error_not_panic() {
    // Không dùng đích khai báo (ghi field là U-0302 trước khi tới tràn); tràn
    // kích thước đầu ra vẫn là lỗi typed.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i64[1, 3]\n    w: f32[0, 6148914691236517206]\n    y = embedding(idx, w)\n}\n";
    let (code, _stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stderr={stderr:?}");
    assert!(!stderr.contains("panicked"), "stderr={stderr:?}");
    assert!(stderr.contains("embedding"), "stderr={stderr:?}");
    assert!(stderr.contains("overflow"), "stderr={stderr:?}");
}

// Không khai báo đích, tràn kích thước đầu ra vẫn là lỗi typed, không panic.
#[test]
fn run_embedding_out_size_overflow_guard_without_declared_dest_no_panic() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i64[1, 2]\n    w: f32[0, 6148914691236517206]\n    y = embedding(idx, w)\n}\n";
    let (code, _stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stderr={stderr:?}");
    assert!(!stderr.contains("panicked"), "stderr={stderr:?}");
}

// ---------------------------------------------------------------------------
// Infer từ chối backward/save_checkpoint ở lowering.
// ---------------------------------------------------------------------------

// Infer chứa backward phải lỗi typed (mã 1) trước khi chạy, không in grad.
#[test]
fn r2_1_infer_backward_is_rejected_before_run() {
    let program = "infer M {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c = a + b\n    s = softmax(c)\n    l = sum(s)\n    backward(l)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert!(stderr.contains("backward"), "{stderr:?}");
    assert!(stderr.contains("infer"), "{stderr:?}");
    assert!(!stdout.contains("grad"), "{stdout:?}");
}

// Infer chứa save_checkpoint (không backward) phải lỗi typed (mã 1) và không ghi file.
// Tên checkpoint duy nhất theo test; đường dẫn tương đối phân giải theo thư mục tạm của
// chương trình (temp_dir), nên file không rơi vào repo.
#[test]
fn r2_1_infer_save_checkpoint_is_rejected_and_writes_no_file() {
    let ckpt_name = "r2_1_infer_save_checkpoint_no_write.ckpt";
    let ckpt_path = std::env::temp_dir().join(ckpt_name);
    let _ = std::fs::remove_file(&ckpt_path);
    let program = format!(
        "infer TinyLM {{\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2)\n    save_checkpoint(\"{ckpt_name}\")\n}}\n"
    );
    let (code, stdout, stderr) = run_case(&["run"], Some(program.as_str()));
    let written = ckpt_path.exists();
    let _ = std::fs::remove_file(&ckpt_path);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert!(stderr.contains("save_checkpoint"), "{stderr:?}");
    assert!(stderr.contains("infer"), "{stderr:?}");
    assert!(!written, "infer bị từ chối nhưng vẫn ghi checkpoint");
}

// Infer không chứa backward/save_checkpoint vẫn chạy mã 0 (đã pass trước sửa).
#[test]
fn r2_1_guard_infer_without_backward_or_save_still_runs() {
    let program =
        "infer M {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c = a + b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
}

// ---------------------------------------------------------------------------
// `a @ b` là matmul, `a * b` là nhân từng phần tử (CLI).
// ---------------------------------------------------------------------------

// `a * b` cùng shape là nhân từng phần tử, không còn là matmul.
#[test]
fn r2_2_star_equal_shapes_is_elementwise() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c = a * b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("c = a * b: [1.0 4.0; 9.0 16.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

// `a @ b` là matmul, báo cáo in ký hiệu `@`: [[1,2],[3,4]] @ [[1,2],[3,4]] = [[7,10],[15,22]].
#[test]
fn r2_2_at_is_matmul_reported_with_at_symbol() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    c = a @ b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("c = a @ b: [7.0 10.0; 15.0 22.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

// `a * b` khác shape (2x3 * 3x4) là U-0203; không còn tự suy ra matmul.
#[test]
fn r2_2_star_unequal_shapes_is_u0203() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 3]\n    b: f32[3, 4]\n    c = a * b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

// `a @ b` với a.cols (3) != b.rows (2) là U-0203.
#[test]
fn r2_2_at_inner_dim_mismatch_is_u0203() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 3]\n    b: f32[2, 3]\n    c = a @ b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(stderr.contains("U-0203"), "{stderr:?}");
    assert_release_order(&stderr);
}

// ---------------------------------------------------------------------------------------------
// Khoảng sống hẹp: văn bản báo cáo không phụ thuộc offset.
// Mẫu điền: f32 theo chỉ số phẳng + 1 (giả định);
// bool đúng ở chỉ số phẳng chẵn (như test masked_fill sẵn có).
// ---------------------------------------------------------------------------------------------

/// Mỗi dòng mong đợi phải có mặt trong stdout và xuất hiện đúng thứ tự chương trình.
fn assert_report_lines_in_order(stdout: &str, expected: &[String]) {
    let mut from = 0usize;
    for line in expected {
        match stdout[from..].find(line.as_str()) {
            Some(pos) => from += pos + line.len(),
            None => panic!("thiếu hoặc sai thứ tự dòng {line:?} trong stdout={stdout:?}"),
        }
    }
}

#[test]
fn run_khoang_song_input_tru_som_khac_dtype() {
    // a: f32 dùng ở op đầu (silu); m: bool chỉ dùng ở op cuối (masked_fill).
    // Mọi tensor 2x2 cùng kích thước căn lề, để vùng nhớ bị tái dùng nếu khoảng sống sai.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    m: bool[2, 2]\n    s = silu(a)\n    t = s + a\n    u = t * a\n    w = masked_fill(u, m, -1.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    // silu(1..4) = 0.7310586, 1.7615942, 2.8577225, 3.9280552 -> 0.7 1.8; 2.9 3.9.
    // t = s + a = 1.7310586, 3.7615942, 5.8577225, 7.9280552 -> 1.7 3.8; 5.9 7.9.
    // u = t * a = 1.7310586, 7.5231884, 17.5731675, 31.7122208 -> 1.7 7.5; 17.6 31.7.
    // w: chỉ số phẳng chẵn (0 và 2, tức (0,0) và (1,0)) nhận -1.5.
    let expected = vec![
        "s = silu(a): [0.7 1.8; 2.9 3.9]".to_string(),
        "t = s + a: [1.7 3.8; 5.9 7.9]".to_string(),
        "u = t * a: [1.7 7.5; 17.6 31.7]".to_string(),
        "w = masked_fill(u, m, -1.5): [-1.5 7.5; -1.5 31.7]".to_string(),
    ];
    assert_report_lines_in_order(&stdout, &expected);
    assert_release_order(&stderr);
}

#[test]
fn run_khoang_song_hai_input_kich_thuoc_khac_op_khac() {
    // p (2x3) chỉ dùng ở op 0; q (2x2) chỉ dùng ở op 2. x, k, y, z là trung gian
    // cùng kích thước căn lề; k và z chỉ được ghi, không đọc lại.
    // p = [[1,2,3],[4,5,6]], q = [[1,2],[3,4]] (mẫu theo chỉ số phẳng).
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    p: f32[2, 3]\n    q: f32[2, 2]\n    x = p * p\n    k = x + x\n    y = q * q\n    z = y + y\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let expected = vec![
        "x = p * p: [1.0 4.0 9.0; 16.0 25.0 36.0]".to_string(),
        "k = x + x: [2.0 8.0 18.0; 32.0 50.0 72.0]".to_string(),
        "y = q * q: [1.0 4.0; 9.0 16.0]".to_string(),
        "z = y + y: [2.0 8.0; 18.0 32.0]".to_string(),
    ];
    assert_report_lines_in_order(&stdout, &expected);
    assert_release_order(&stderr);
}

#[test]
fn run_khoang_song_chuoi_ghi_roi_doc_dai_12_phep_cong() {
    // a = b = [[1,2],[3,4]]. t1 = a + b, t_n = t_{n-1} + b, nên t_n = (n+1) * [[1,2],[3,4]].
    // Dòng mong đợi là cả dòng (kể cả vế phải và ma trận), nên không nhầm t1 với t11 hay t12.
    let mut src = String::from(
        "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    t1 = a + b\n",
    );
    for n in 2..=12 {
        src.push_str(&format!("    t{n} = t{} + b\n", n - 1));
    }
    src.push_str("}\n");
    let (code, stdout, stderr) = run_case(&["run"], Some(src.as_str()));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let mut expected: Vec<String> = Vec::new();
    for n in 1..=12i64 {
        let lhs = if n == 1 {
            "a".to_string()
        } else {
            format!("t{}", n - 1)
        };
        let f = n + 1;
        let cells = [f, 2 * f, 3 * f, 4 * f].map(|v| format!("{:.1}", v as f32));
        expected.push(format!(
            "t{n} = {lhs} + b: [{} {}; {} {}]",
            cells[0], cells[1], cells[2], cells[3]
        ));
    }
    assert_report_lines_in_order(&stdout, &expected);
    assert_release_order(&stderr);
}

#[test]
fn run_khoang_song_matmul_8x64_64x8_van_ban_so() {
    // a[i][k] = 64i + k + 1, b[k][j] = 8k + j + 1 (mẫu theo chỉ số phẳng).
    // Mọi tổng riêng < 2^24 nên f32 đúng tuyệt đối. Kỳ vọng tính bằng i64 rồi
    // định dạng `{:.1}` của f32. Chỉ chạy lane mặc định: test matmul sẵn có không dùng fast lane.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[8, 64]\n    b: f32[64, 8]\n    out = a @ b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let mut rows: Vec<String> = Vec::new();
    for i in 0..8i64 {
        let mut cells: Vec<String> = Vec::new();
        for j in 0..8i64 {
            let mut acc: i64 = 0;
            for k in 0..64i64 {
                acc += (64 * i + k + 1) * (8 * k + j + 1);
            }
            cells.push(format!("{:.1}", acc as f32));
        }
        rows.push(cells.join(" "));
    }
    let expected = vec![format!("out = a @ b: [{}]", rows.join("; "))];
    assert_report_lines_in_order(&stdout, &expected);
    assert_release_order(&stderr);
}

#[test]
fn run_khoang_song_gan_lai_ten_xen_giua_op_ca_hai_dong() {
    // s được gán hai lần, xen giữa có op t = a + b. Cả hai dòng s phải đúng tại thời điểm hoàn thành.
    // a = b = [[1,2],[3,4]].
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    s = silu(a)\n    t = a + b\n    s = gelu(b)\n    u = t * t\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let expected = vec![
        "s = silu(a): [0.7 1.8; 2.9 3.9]".to_string(),
        "t = a + b: [2.0 4.0; 6.0 8.0]".to_string(),
        "s = gelu(b): [0.8 2.0; 3.0 4.0]".to_string(),
        "u = t * t: [4.0 16.0; 36.0 64.0]".to_string(),
    ];
    assert_report_lines_in_order(&stdout, &expected);
    assert_release_order(&stderr);
}

#[test]
fn matmul_in_place_gives_new_value() {
    // Đích trùng toán hạng: t mang giá trị mới, không còn ICE-0501.
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    t = copy(a)\n    t = t @ b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("t = t @ b: [7.0 10.0; 15.0 22.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

// ---------------------------------------------------------------------------
// Cổng can_fail, quyền ghi vùng nhớ theo pha,
// lệch dtype, bản sao cộng tại chỗ, embedding nhiều cột.
// ---------------------------------------------------------------------------

// Thiếu `can_fail` là U-0303, stdout rỗng.
#[test]
fn dot4_thieu_can_fail_la_u0303_stdout_rong() {
    let program = "train TinyLM on Corpus {\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0303"), "{stderr:?}");
    assert_release_order(&stderr);
}

// `can_fail: false` khác `true` nên là U-0303.
#[test]
fn dot4_can_fail_false_la_u0303() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: false\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0303"), "{stderr:?}");
    assert_release_order(&stderr);
}

// Infer đọc field (không initializer, tức Weights) chạy được.
#[test]
fn dot4_infer_doc_field_chay_duoc() {
    let program = "infer TinyLM {\n    can_fail: true\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    assert!(
        stdout.contains("y = scale(a, 2): [2.0 4.0; 6.0 8.0]"),
        "{stdout:?}"
    );
    assert_release_order(&stderr);
}

// Ghi field trong infer là U-0302.
#[test]
fn dot4_infer_ghi_field_la_u0302() {
    let program = "infer TinyLM {\n    can_fail: true\n    w: f32[2, 2]\n    w = scale(w, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

// Ghi field trong train là U-0302.
#[test]
fn dot4_train_ghi_field_la_u0302() {
    let program =
        "train TinyLM on Corpus {\n    can_fail: true\n    w: f32[2, 2]\n    w = scale(w, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0302"), "{stderr:?}");
    assert_release_order(&stderr);
}

// f32 + bf16 là lệch dtype giữa toán hạng, U-0201.
#[test]
fn dot4_f32_cong_bf16_la_u0201() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: bf16[2, 2]\n    y = a + b\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0201"), "{stderr:?}");
    assert_release_order(&stderr);
}

// Cộng tại chỗ trên bản sao chạy đúng số, hai lần axpy liên tiếp.
// a = b = [[1,2],[3,4]]: t = a; t + 0.5b = [[1.5,3],[4.5,6]]; rồi t - 0.5b = [[1,2],[3,4]].
#[test]
fn dot4_copy_roi_axpy_tai_cho_dung_so() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    t = copy(a)\n    t = axpy(t, b, 0.5)\n    t = axpy(t, b, -0.5)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let expected = vec![
        "t = copy(a): [1.0 2.0; 3.0 4.0]".to_string(),
        "t = axpy(t, b, 0.5): [1.5 3.0; 4.5 6.0]".to_string(),
        "t = axpy(t, b, -0.5): [1.0 2.0; 3.0 4.0]".to_string(),
    ];
    assert_report_lines_in_order(&stdout, &expected);
    assert_release_order(&stderr);
}

// softmax trên embedding nhiều cột (phẳng [r, c·D]) bị từ chối N-0043.
#[test]
fn dot4_softmax_tren_embedding_nhieu_cot_bi_tu_choi() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[3, 2]\n    e = embedding(idx, w)\n    s = softmax(e)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    assert!(stderr.contains("flattened embedding"), "{stderr:?}");
    assert_release_order(&stderr);
}

// Cùng embedding nhiều cột, scale/copy/sum vẫn chạy.
#[test]
fn dot4_scale_copy_sum_tren_embedding_nhieu_cot_van_chay() {
    let program = "train TinyLM on Corpus {\n    can_fail: true\n    idx: i32[2, 2]\n    w: f32[3, 2]\n    e = embedding(idx, w)\n    c = copy(e)\n    s = scale(e, 2.0)\n    r = sum(e)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 0, "stdout={stdout:?} stderr={stderr:?}");
    let expected = vec![
        "e = embedding(idx, w): [1.0 2.0 3.0 4.0; 5.0 6.0 1.0 2.0]".to_string(),
        "c = copy(e): [1.0 2.0 3.0 4.0; 5.0 6.0 1.0 2.0]".to_string(),
        "s = scale(e, 2): [2.0 4.0 6.0 8.0; 10.0 12.0 2.0 4.0]".to_string(),
        "r = sum(e): [24.0]".to_string(),
    ];
    assert_report_lines_in_order(&stdout, &expected);
    assert_release_order(&stderr);
}

// Khối memory và optimizer qua cổng resolve.
const DOT5_INFER_FULL_8: &str = "\
infer TinyLM {\n    can_fail: true\n    memory: InferMemory {\n        budget: 1 GiB\n        paged_budget: 512 MiB\n        max_sequences: 8\n        page_tokens: 16\n        admission: Admission.reserve_max\n        on_paged_full: PagedFull.fail_sequence\n        on_over_budget: OverBudget.fail\n        alignment: 256 B\n        debug_poison: false\n    }\n    a: f32[2, 3]\n    b: f32[3, 2]\n    out = a @ b\n}\n";

const DOT5_INFER_FULL_9: &str = "\
infer TinyLM {\n    can_fail: true\n    memory: InferMemory {\n        budget: 1 GiB\n        paged_budget: 512 MiB\n        max_sequences: 9\n        page_tokens: 16\n        admission: Admission.reserve_max\n        on_paged_full: PagedFull.fail_sequence\n        on_over_budget: OverBudget.fail\n        alignment: 256 B\n        debug_poison: false\n    }\n    a: f32[2, 3]\n    b: f32[3, 2]\n    out = a @ b\n}\n";

#[test]
fn dot5_budget_1_byte_la_r0110_stdout_rong() {
    // Mọi kế hoạch có tensor khác 0 byte nên vượt 1 B: R-0110 lúc biên dịch.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 B\n    }\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("R-0110"), "{stderr:?}");
}

#[test]
fn dot5_thieu_budget_la_u0206() {
    // budget là field bắt buộc, không có mặc định: thiếu thì U-0206 nêu tên field.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory { loss_scale: 1.0 }\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0206"), "{stderr:?}");
    assert!(stderr.contains("budget"), "{stderr:?}");
}

#[test]
fn dot5_field_la_u0206() {
    // Field không khai báo trong TrainMemory: U-0206 và tên field trong thông điệp.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        unknown_knob: 3\n    }\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0206"), "{stderr:?}");
    assert!(stderr.contains("unknown_knob"), "{stderr:?}");
}

#[test]
fn dot5_loss_scale_1_cho_stdout_trung_ban_khong_khai_bao() {
    // loss_scale: 1.0 là seed 1 như khi không khai báo memory: stdout trùng byte.
    // Kỳ vọng grad x lấy từ ca silu ở run_backward_loss_scale_two_doubles_silu_grad.
    let plain = "\
train TinyLM on Corpus {\n    can_fail: true\n    x: f32[2, 2]\n    a = silu(x)\n    l = sum(a)\n    backward(l)\n}\n";
    let declared = "\
train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        loss_scale: 1.0\n    }\n    x: f32[2, 2]\n    a = silu(x)\n    l = sum(a)\n    backward(l)\n}\n";
    let (code1, stdout1, stderr1) = run_case(&["run"], Some(plain));
    assert_eq!(code1, 0, "stdout={stdout1:?} stderr={stderr1:?}");
    assert!(
        stdout1.contains("grad x: [0.9 1.1; 1.1 1.1]"),
        "{stdout1:?}"
    );
    let (code2, stdout2, stderr2) = run_case(&["run"], Some(declared));
    assert_eq!(code2, 0, "stdout={stdout2:?} stderr={stderr2:?}");
    assert_eq!(stdout1, stdout2);
}

#[test]
fn dot5_alignment_khong_luy_thua_2_la_u0206() {
    // alignment phải là lũy thừa của 2: 100 B là U-0206 nêu tên field.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        alignment: 100 B\n    }\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0206"), "{stderr:?}");
    assert!(stderr.contains("alignment"), "{stderr:?}");
}

#[test]
fn dot5_debug_poison_true_la_n0043() {
    // true qua được cổng nhưng driver chưa thi hành: N-0043, không im lặng bỏ qua.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n        debug_poison: true\n    }\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
}

#[test]
fn dot5_optimizer_adamw_qua_cong_roi_n0043() {
    // Tên và field hợp lệ qua cổng resolve; driver từ chối N-0043.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    optimizer: AdamW { lr: 0.01 }\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
    assert!(!stderr.contains("U-0206"), "{stderr:?}");
}

#[test]
fn dot5_optimizer_adamw_sai_ten_field_la_u0206() {
    // `rl` không phải field của AdamW (stdlib/optimizer/adam.mll): U-0206 nêu tên field.
    let program = "\
train TinyLM on Corpus {\n    can_fail: true\n    optimizer: AdamW { rl: 0.01 }\n    a: f32[2, 2]\n    y = scale(a, 2)\n}\n";
    let (code, stdout, stderr) = run_case(&["run"], Some(program));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("U-0206"), "{stderr:?}");
    let has_rl = stderr
        .split(|c: char| !c.is_alphanumeric() && c != '_')
        .any(|w| w == "rl");
    assert!(has_rl, "{stderr:?}");
    assert!(!stderr.contains("N-0043"), "{stderr:?}");
}

#[test]
fn dot5_infer_memory_du_field_chay_nhu_khong_khai_bao() {
    // Mọi trường InferMemory đặt đúng mặc định: chạy như không khai báo, stdout trùng.
    let plain = "\
infer TinyLM {\n    can_fail: true\n    a: f32[2, 3]\n    b: f32[3, 2]\n    out = a @ b\n}\n";
    let (code1, stdout1, stderr1) = run_case(&["run"], Some(plain));
    assert_eq!(code1, 0, "stdout={stdout1:?} stderr={stderr1:?}");
    assert!(
        stdout1.contains("out = a @ b: [22.0 28.0; 49.0 64.0]"),
        "{stdout1:?}"
    );
    let (code2, stdout2, stderr2) = run_case(&["run"], Some(DOT5_INFER_FULL_8));
    assert_eq!(code2, 0, "stdout={stdout2:?} stderr={stderr2:?}");
    assert_eq!(stdout1, stdout2);
}

#[test]
fn dot5_infer_max_sequences_9_la_n0043() {
    // Pool của driver cố định ở phiên bản này: 9 sequence bị N-0043 nói rõ giới hạn.
    let (code, stdout, stderr) = run_case(&["run"], Some(DOT5_INFER_FULL_9));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "{stdout:?}");
    assert!(stderr.contains("N-0043"), "{stderr:?}");
}

// ---------------------------------------------------------------------------
// Đường lưu và lỗi infer (mục 1, 4): chạy trong thư mục tạm riêng để đường
// tương đối trong chương trình rơi vào đó.
// ---------------------------------------------------------------------------

struct RunDir(PathBuf);

impl RunDir {
    fn new(tag: &str) -> RunDir {
        let dir =
            std::env::temp_dir().join(format!("mll_cli_run_dir_{}_{tag}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("tạo thư mục tạm");
        RunDir(dir)
    }
}

impl Drop for RunDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `mll run prog.mll` với cwd là `dir`; trả về (mã thoát, stdout, stderr).
fn run_in_dir(dir: &RunDir, source: &str) -> (i32, String, String) {
    std::fs::write(dir.0.join("prog.mll"), source).expect("ghi chương trình");
    let out = Command::new(env!("CARGO_BIN_EXE_mll"))
        .current_dir(&dir.0)
        .args(["run", "prog.mll"])
        .output()
        .expect("chạy binary mll");
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

/// Train 3 hoặc 600 epoch hồi quy tuyến tính nhỏ, lưu checkpoint bằng `save`.
fn fit_program(epochs: u32, save: &str) -> String {
    format!(
        "train Fit on Corpus {{\n    can_fail: true\n    optimizer: AdamW {{ lr: 0.05, weight_decay: 0.0 }}\n    epochs: {epochs}\n    input x: f32[4, 2]\n    input t: f32[4, 1]\n    w: f32[2, 1] = zeros()\n    y = x @ w\n    e = y - t\n    s = e * e\n    l = mean(s)\n    backward(l)\n    {save}\n}}\n"
    )
}

#[test]
fn save_path_ending_in_slash_is_d0406_before_any_output() {
    let dir = RunDir::new("save_slash");
    let (code, stdout, stderr) =
        run_in_dir(&dir, &fit_program(600, "save_checkpoint(\"ckpt_out/\", w)"));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    let block = "D-0406: cannot read or write checkpoint file ckpt_out/\n  responsibility: DATA\n  phase: runtime\n  kind: io\n  io: checkpoint path ends with `/` or `/.`, which names a directory, not a file\n  file: ckpt_out/";
    assert!(stderr.contains(block), "{stderr:?}");
    assert!(
        !dir.0.join("ckpt_out").exists(),
        "không được tạo thư mục đích"
    );
}

#[test]
fn save_path_ending_in_slash_dot_is_d0406() {
    let dir = RunDir::new("save_dot");
    let (code, stdout, stderr) =
        run_in_dir(&dir, &fit_program(3, "save_checkpoint(\"ckpt_out/.\", w)"));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(
        stderr.contains("D-0406: cannot read or write checkpoint file ckpt_out/."),
        "{stderr:?}"
    );
    assert!(
        stderr.contains(
            "io: checkpoint path ends with `/` or `/.`, which names a directory, not a file"
        ),
        "{stderr:?}"
    );
}

#[test]
fn save_to_existing_directory_is_d0406_is_a_directory() {
    let dir = RunDir::new("save_isdir");
    std::fs::create_dir(dir.0.join("isdir")).expect("tạo thư mục đích");
    let (code, stdout, stderr) =
        run_in_dir(&dir, &fit_program(600, "save_checkpoint(\"isdir\", w)"));
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(stderr.contains("D-0406"), "{stderr:?}");
    assert!(stderr.contains("  io: is a directory"), "{stderr:?}");
}

#[test]
fn save_checkpoint_in_infer_after_is_u0302_span_5_9() {
    let dir = RunDir::new("infer_after");
    let src = "infer T {\n    can_fail: true\n    w: f32[2, 2]\n    after whatever {\n        save_checkpoint(\"x.ckpt\", w)\n    }\n}\n";
    let (code, stdout, stderr) = run_in_dir(&dir, src);
    assert_eq!(code, 1, "stdout={stdout:?} stderr={stderr:?}");
    assert!(stdout.is_empty(), "không được in output: {stdout:?}");
    assert!(
        stderr.contains(
            "U-0302: `save_checkpoint(...)` is not permitted in an infer block (train only)"
        ),
        "{stderr:?}"
    );
    assert!(stderr.contains("span: 5:9"), "{stderr:?}");
    assert!(!dir.0.join("x.ckpt").exists(), "không được ghi checkpoint");
}

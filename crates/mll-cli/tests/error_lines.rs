//! Lỗi cú pháp (U-0102), lỗi hạ mã (N-0043) và op chưa có đạo hàm (N-0042) có mã
//! riêng và chỉ đúng dòng trong nguồn, qua binary thật.
//!
//! Dòng mong đợi là dòng có dấu `@@` trong nguồn của ca (dấu bị bỏ trước khi chạy).

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

/// Chạy `marked` (đã bỏ dấu) trong thư mục tạm riêng; trả stderr và số dòng có dấu.
fn run(marked: &str) -> (String, usize) {
    static COUNTER: AtomicU32 = AtomicU32::new(0);
    let at = marked
        .lines()
        .position(|l| l.contains("@@"))
        .expect("ca phải có dấu @@")
        + 1;
    let n = COUNTER.fetch_add(1, Ordering::SeqCst);
    let dir: PathBuf =
        std::env::temp_dir().join(format!("mll_cli_error_lines_{}_{n}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("tạo thư mục tạm");
    let file = dir.join("p.mll");
    std::fs::write(&file, marked.replace("@@", "")).expect("ghi chương trình");
    let out = Command::new(env!("CARGO_BIN_EXE_mll"))
        .arg("run")
        .arg(&file)
        .output()
        .expect("chạy mll");
    std::fs::remove_dir_all(&dir).expect("xóa thư mục tạm");
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert_eq!(out.status.code(), Some(1), "{marked}\n{stderr}");
    assert!(out.stdout.is_empty(), "{marked}");
    (stderr, at)
}

/// stderr mở đầu bằng `code`, chứa `text`, và có đúng một trường `span` ở dòng đánh dấu.
fn check(marked: &str, code: &str, text: &str) {
    let (stderr, line) = run(marked);
    assert!(
        stderr.starts_with(&format!("{code}: ")) && stderr.contains(text),
        "cần {code} và {text:?}\n{marked}\n{stderr}"
    );
    let spans: Vec<&str> = stderr
        .lines()
        .filter_map(|l| l.strip_prefix("  span: "))
        .collect();
    assert_eq!(spans.len(), 1, "{marked}\n{stderr}");
    assert!(
        spans[0].starts_with(&format!("{line}:")),
        "cần dòng {line}\n{marked}\n{stderr}"
    );
    assert!(!stderr.contains("S10"), "{stderr}");
}

fn train(body: &str) -> String {
    format!(
        "train M on D {{\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    t: i64[2, 1]\n{body}}}\n"
    )
}

#[test]
fn syntax_errors_are_u0102_with_the_line() {
    for (source, text) in [
        ("train M on D {\n@@    a: f32[2, 2\n}\n", "expected"),
        (
            "train M on D {\n    can_fail: true\n@@    x = = a\n}\n",
            "expected",
        ),
        ("\n@@model X {\n}\n", "expected"),
        // Lỗi của bộ tách từ.
        (
            "train M on D {\n    can_fail: true\n@@    x = a $ b\n}\n",
            "",
        ),
    ] {
        check(source, "U-0102", "parse error at line");
        check(source, "U-0102", text);
        assert!(run(source).0.contains("responsibility: USER"));
    }
    // Lồng quá sâu giữ mã U-0101, nay cũng có trường `span`.
    let deep = format!("train M on D {{\n@@    x = {}a\n}}\n", "(".repeat(100));
    check(&deep, "U-0101", "nesting is deeper");
}

#[test]
fn lowering_errors_in_a_statement_are_n0043_with_its_line() {
    for (body, text) in [
        ("@@    x = a + b * a\n", "not lowered"),
        ("    y = a + b\n@@    x: f32[4]\n", "one-dimensional"),
        ("    y = a + b\n@@    x: f32[2, 2] = 1.0\n", "initializer"),
        ("@@    batch: 8\n    y = a + b\n", "field `batch`"),
        ("    y = a + b\n@@    z = cast(t, f32)\n", "cast source"),
    ] {
        let source = train(body);
        check(&source, "N-0043", text);
        assert!(run(&source).0.contains("responsibility: UNSUPPORTED"));
    }
}

/// Lỗi chỉ biết khi đã hạ xong cả khối hay khi lập kế hoạch.
#[test]
fn errors_found_after_the_statement_loop_still_name_the_line() {
    for (body, code, text) in [
        (
            "    y = a + b\n    l = sum(y)\n@@    optimizer: AdamW { lr: 0.1 }\n",
            "N-0043",
            "needs `backward(loss)`",
        ),
        (
            "@@    epochs: 3\n    y = a + b\n    l = sum(y)\n",
            "N-0043",
            "`epochs: 3` needs `optimizer:`",
        ),
        (
            "    l = sum(a)\n    backward(l)\n@@    backward(l)\n",
            "N-0043",
            "second `backward",
        ),
        (
            "    y = a + b\n@@    save_checkpoint(\"m.ckpt\", t)\n",
            "N-0043",
            "has no arena slot",
        ),
        // Planner chối tham số của một lời gọi.
        (
            "    y = a + b\n@@    s = sample(y, 0, 0, 42)\n    z = y + b\n",
            "N-0043",
            "temperature 0 must be finite",
        ),
        (
            "    g: f32[1, 2]\n    y = a + b\n@@    s = rmsnorm(y, g, -1.0)\n    z = y + b\n",
            "N-0043",
            "planner failed",
        ),
        // Đạo hàm.
        (
            "    y = a + b\n@@    (v, i) = topk(y, 1)\n    l = sum(v)\n    backward(l)\n",
            "N-0042",
            "",
        ),
    ] {
        check(&train(body), code, text);
    }
    check(
        "@@train M on D {\n    can_fail: true\n    a: f32[2, 2]\n}\n",
        "N-0043",
        "no lowerable operation",
    );
}

/// Gán lại một tên với shape khác là U-0203 ở câu gán lại.
#[test]
fn driver_errors_with_their_own_code_also_get_the_line() {
    check(
        &train("    x = a + b\n    y = sum(x)\n@@    x = sum(a)\n    z = a + b\n"),
        "U-0203",
        "",
    );
}

#[test]
fn decode_errors_name_the_line_inside_the_sequence() {
    let program = |ports: &str, caches: &str, body: &str| {
        format!(
            "infer M {{\n    can_fail: true\n{ports}    w: f32[8, 8]\n    e: i64[]\n    sequence s from prompt {{\n{caches}{body}    }}\n}}\n"
        )
    };
    let ports = "    input prompt: i64[seq <= 4]\n    output out: i64[gen <= 4]\n";
    let kv = "        kv: KvCache { heads: 2, head_dim: 4, max_tokens: 16 }\n";
    let steps = "        repeat 2 times {\n            x = embedding(s.last, w)\n";
    let end = "            n = argmax(x)\n            out.append(keep n)\n        }\n";
    for (source, text) in [
        (
            program(
                "@@    input prompt: i64[4]\n    output out: i64[gen <= 4]\n",
                "",
                &format!("{steps}{end}"),
            ),
            "must declare one named dimension",
        ),
        (
            program(ports, &format!("@@{kv}"), &format!("{steps}{end}")),
            "never written",
        ),
        (
            program(
                ports,
                kv,
                &format!(
                    "{steps}@@            y = attend(x, kv, 1.0)\n            kv.append(keep x, keep x)\n{end}"
                ),
            ),
            "stands before",
        ),
        (
            program(
                ports,
                "",
                &format!("{steps}@@            z = x + w * w\n{end}"),
            ),
            "not lowered",
        ),
        (
            program(
                ports,
                "",
                &format!("{steps}@@            out.append(keep e)\n        }}\n"),
            ),
            "must be the dest of `argmax",
        ),
        (
            program(
                ports,
                "",
                &format!("{steps}@@            y = embedding(prompt, w)\n{end}"),
            ),
            "reads input port",
        ),
        (
            program(ports, "", &format!("{steps}{end}")).replace("repeat 2", "@@repeat 0"),
            "found 0",
        ),
    ] {
        check(&source, "N-0043", text);
    }
}

//! Kiểm thử `KvCache` trong vòng decode của `mll run`, qua binary thật.
//!
//! Kỳ vọng của phép attention không tính tay mà lấy từ `dense_attention`: một
//! chương trình không `sequence` nhận cả dãy token (prompt nối các token cache đã
//! sinh, trừ token cuối), tính attention nhân quả trên cả dãy một lần, và hàng i
//! của nó cho đúng token mà bước ứng với vị trí i phải sinh ra. Nhiều đầu thì
//! chương trình đó có một `dense_attention` cho mỗi đầu, với các cột trọng số
//! tương ứng.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

use mll_core::checkpoint::{CheckpointTensor, write_checkpoint};
use mll_core::data::write_tok;
use mll_core::dtype::DType;

/// (mã thoát, stdout, stderr).
type Outcome = (i32, String, String);

/// Thư mục tạm riêng của một ca. Rơi khỏi phạm vi là xóa, nên không rò file.
struct CaseDir(PathBuf);

impl CaseDir {
    fn new(tag: &str) -> CaseDir {
        static COUNTER: AtomicU32 = AtomicU32::new(0);
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let pid = std::process::id();
        let dir = std::env::temp_dir().join(format!("mll_cli_kv_cache_{pid}_{tag}_{n}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("tạo thư mục tạm của ca");
        CaseDir(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    /// Chạy `source`; có `prompt` thì ghi nó thành file tok và truyền `--input`.
    fn run(&self, source: &str, prompt: Option<&[i64]>, kernel: &str) -> Outcome {
        let program = self.path("program.mll");
        std::fs::write(&program, source).expect("ghi chương trình");
        let mut command = Command::new(env!("CARGO_BIN_EXE_mll"));
        command.arg("run").env("MLL_KERNEL_PATH", kernel);
        if let Some(prompt) = prompt {
            let tok = self.path("prompt.tok");
            write_tok(&tok, prompt).expect("ghi prompt");
            command
                .arg("--input")
                .arg(format!("prompt={}", tok.display()));
        }
        let out = command.arg(&program).output().expect("chạy binary mll");
        (
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    /// Như [`CaseDir::run`] nhưng phải chạy được; trả stdout.
    fn run_ok(&self, source: &str, prompt: Option<&[i64]>, kernel: &str) -> String {
        let (code, stdout, stderr) = self.run(source, prompt, kernel);
        assert_eq!(code, 0, "{source}\nstdout={stdout}\nstderr={stderr}");
        stdout
    }

    /// Chương trình phải lỗi với mã `code` và thông báo có `text`.
    fn fails(&self, source: &str, prompt: Option<&[i64]>, code: &str, text: &str) {
        let (exit, stdout, stderr) = self.run(source, prompt, "ref");
        assert_eq!(exit, 1, "{source}\nstdout={stdout}\nstderr={stderr}");
        assert!(
            stderr.contains(code) && stderr.contains(text),
            "cần {code} và {text:?}: {stderr}"
        );
        assert_eq!(stdout, "", "lỗi thì không in báo cáo");
    }

    fn checkpoint(&self, name: &str, tensors: &[CheckpointTensor]) {
        write_checkpoint(&self.path(name), tensors).expect("ghi checkpoint");
    }
}

impl Drop for CaseDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn f32_tensor(name: &str, rows: usize, cols: usize, vals: &[f32]) -> CheckpointTensor {
    assert_eq!(vals.len(), rows * cols);
    CheckpointTensor {
        name: name.to_string(),
        dtype: DType::F32,
        shape: vec![rows as i64, cols as i64],
        data: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
    }
}

/// Dãy giả ngẫu nhiên cố định (xorshift64).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// `n` số trong [-scale, scale).
    fn floats(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n)
            .map(|_| ((self.next() >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale)
            .collect()
    }

    fn tokens(&mut self, n: usize, vocab: usize) -> Vec<i64> {
        (0..n)
            .map(|_| (self.next() >> 33) as i64 % vocab as i64)
            .collect()
    }
}

const VOCAB: usize = 23;

/// Mô hình attention có phần dư, mỗi lớp một cache: `x = x + attend(...) @ wo`.
struct Model {
    layers: usize,
    heads: usize,
    head_dim: usize,
    /// Trọng số theo hàng: wte [VOCAB, W], w_out [W, VOCAB], mỗi lớp wq, wk, wv
    /// [W, W] và wo [W, W] với W = heads * head_dim.
    wte: Vec<f32>,
    w_out: Vec<f32>,
    layer: Vec<[Vec<f32>; 4]>,
}

/// Thang của attention trong mọi ca.
const SCALE: &str = "0.7";

impl Model {
    fn new(seed: u64, layers: usize, heads: usize, head_dim: usize) -> Model {
        let mut rng = Rng(seed);
        let w = heads * head_dim;
        Model {
            layers,
            heads,
            head_dim,
            wte: rng.floats(VOCAB * w, 1.0),
            // Logits cỡ hàng chục: dòng báo cáo in một chữ số thập phân vẫn so được.
            w_out: rng.floats(w * VOCAB, 20.0),
            layer: (0..layers)
                .map(|_| std::array::from_fn(|_| rng.floats(w * w, 0.8)))
                .collect(),
        }
    }

    fn width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// Thân `repeat` tới `logits`, dùng cache kv0, kv1...
    fn cached_body(&self) -> String {
        let mut body = String::from("            x0 = embedding(s.last, wte)\n");
        for l in 0..self.layers {
            let next = l + 1;
            write!(
                body,
                "            q{l} = x{l} @ wq{l}\n            k{l} = x{l} @ wk{l}\n            v{l} = x{l} @ wv{l}\n            kv{l}.append(keep k{l}, keep v{l})\n            y{l} = attend(q{l}, kv{l}, {SCALE})\n            o{l} = y{l} @ wo{l}\n            x{next} = x{l} + o{l}\n"
            )
            .unwrap();
        }
        writeln!(body, "            logits = x{} @ w_out", self.layers).unwrap();
        body
    }

    fn weights_decl(&self) -> String {
        let w = self.width();
        let mut decl = format!("    wte: f32[{VOCAB}, {w}]\n    w_out: f32[{w}, {VOCAB}]\n");
        for l in 0..self.layers {
            for name in ["wq", "wk", "wv", "wo"] {
                writeln!(decl, "    {name}{l}: f32[{w}, {w}]").unwrap();
            }
        }
        decl
    }

    /// Chương trình decode có cache; `tail` là các câu sau `append` của output.
    fn cached(&self, bound: usize, steps: usize, max_tokens: usize, tail: &str) -> String {
        let caches: String = (0..self.layers)
            .map(|l| {
                format!(
                    "        kv{l}: KvCache {{ heads: {}, head_dim: {}, max_tokens: {max_tokens} }}\n",
                    self.heads, self.head_dim
                )
            })
            .collect();
        format!(
            "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= {bound}]\n    output tokens: i64[gen <= 64]\n{}    load_checkpoint(\"m.ckpt\")\n    sequence s from prompt {{\n{caches}        repeat {steps} times {{\n{}            next = argmax(logits)\n            tokens.append(keep next)\n{tail}        }}\n    }}\n}}\n",
            self.weights_decl(),
            self.cached_body(),
        )
    }

    fn cached_tensors(&self) -> Vec<CheckpointTensor> {
        let w = self.width();
        let mut out = vec![
            f32_tensor("wte", VOCAB, w, &self.wte),
            f32_tensor("w_out", w, VOCAB, &self.w_out),
        ];
        for (l, weights) in self.layer.iter().enumerate() {
            for (name, vals) in ["wq", "wk", "wv", "wo"].iter().zip(weights) {
                out.push(f32_tensor(&format!("{name}{l}"), w, w, vals));
            }
        }
        out
    }

    /// Chương trình tính lại cả dãy `n` token bằng `dense_attention` nhân quả.
    fn dense(&self, n: usize) -> String {
        let (w, d) = (self.width(), self.head_dim);
        let mut decl = format!(
            "    ids: i64[{n}]\n    wte: f32[{VOCAB}, {w}]\n    w_out: f32[{w}, {VOCAB}]\n"
        );
        let mut body = String::from("    x0 = embedding(ids, wte)\n");
        for l in 0..self.layers {
            for h in 0..self.heads {
                for name in ["wq", "wk", "wv"] {
                    writeln!(decl, "    {name}{l}_{h}: f32[{w}, {d}]").unwrap();
                }
                writeln!(decl, "    wo{l}_{h}: f32[{d}, {w}]").unwrap();
                let acc = match h {
                    0 => format!("x{l}"),
                    _ => format!("a{l}_{}", h - 1),
                };
                write!(
                    body,
                    "    q{l}_{h} = x{l} @ wq{l}_{h}\n    k{l}_{h} = x{l} @ wk{l}_{h}\n    v{l}_{h} = x{l} @ wv{l}_{h}\n    y{l}_{h} = dense_attention(q{l}_{h}, k{l}_{h}, v{l}_{h}, {SCALE}, true)\n    o{l}_{h} = y{l}_{h} @ wo{l}_{h}\n    a{l}_{h} = {acc} + o{l}_{h}\n"
                )
                .unwrap();
            }
            writeln!(body, "    x{} = copy(a{l}_{})", l + 1, self.heads - 1).unwrap();
        }
        format!(
            "infer D {{\n    can_fail: true\n{decl}    load_checkpoint(\"d.ckpt\")\n{body}    logits = x{} @ w_out\n    (top, next) = topk(logits, 1)\n}}\n",
            self.layers
        )
    }

    fn dense_tensors(&self, ids: &[i64]) -> Vec<CheckpointTensor> {
        let (w, d) = (self.width(), self.head_dim);
        let mut out = vec![
            CheckpointTensor {
                name: "ids".to_string(),
                dtype: DType::I64,
                shape: vec![ids.len() as i64],
                data: ids.iter().flat_map(|v| v.to_le_bytes()).collect(),
            },
            f32_tensor("wte", VOCAB, w, &self.wte),
            f32_tensor("w_out", w, VOCAB, &self.w_out),
        ];
        for (l, [wq, wk, wv, wo]) in self.layer.iter().enumerate() {
            for h in 0..self.heads {
                for (name, vals) in [("wq", wq), ("wk", wk), ("wv", wv)] {
                    let cols: Vec<f32> = (0..w * d)
                        .map(|i| vals[(i / d) * w + h * d + i % d])
                        .collect();
                    out.push(f32_tensor(&format!("{name}{l}_{h}"), w, d, &cols));
                }
                let rows = &wo[h * d * w..(h + 1) * d * w];
                out.push(f32_tensor(&format!("wo{l}_{h}"), d, w, rows));
            }
        }
        out
    }

    /// Chạy decode có cache rồi đối chiếu mọi token và logits của bước cuối với
    /// `dense_attention` trên cả dãy; trả các token.
    fn check(&self, dir: &CaseDir, prompt: &[i64], steps: usize, kernel: &str) -> Vec<i64> {
        dir.checkpoint("m.ckpt", &self.cached_tensors());
        let held = prompt.len() + steps - 1;
        let source = self.cached(prompt.len(), steps, held, "");
        let stdout = dir.run_ok(&source, Some(prompt), kernel);
        let tokens = ints(line(&stdout, "tokens: "));
        assert_eq!(tokens.len(), steps);
        assert_eq!(
            line(&stdout, "s: "),
            format!("prompt {} tokens, cache {held}/{held} tokens", prompt.len())
        );

        let mut ids = prompt.to_vec();
        ids.extend(&tokens[..steps - 1]);
        dir.checkpoint("d.ckpt", &self.dense_tensors(&ids));
        let dense = dir.run_ok(&self.dense(ids.len()), None, kernel);
        let all = ints(line(&dense, "next = topk(logits, 1): "));
        assert_eq!(all[prompt.len() - 1..], tokens, "prompt {prompt:?}");
        let head = format!("logits = x{} @ w_out: ", self.layers);
        let got = floats(line(&stdout, &head));
        let rows = line(&dense, &head).split(';').next_back().unwrap();
        let want = floats(rows);
        assert_eq!(got.len(), VOCAB);
        for (g, w) in got.iter().zip(&want) {
            assert!((g - w).abs() < 0.11, "{got:?}\n{want:?}");
        }
        tokens
    }
}

/// Phần sau `prefix` của dòng cuối cùng bắt đầu bằng nó.
fn line<'a>(stdout: &'a str, prefix: &str) -> &'a str {
    stdout
        .lines()
        .rev()
        .find_map(|l| l.strip_prefix(prefix))
        .unwrap_or_else(|| panic!("thiếu dòng {prefix:?}: {stdout}"))
}

fn numbers<T: std::str::FromStr>(text: &str) -> Vec<T> {
    text.split(|c: char| !(c.is_ascii_digit() || c == '-' || c == '.'))
        .filter(|t| !t.is_empty())
        .map(|t| t.parse().unwrap_or_else(|_| panic!("số: {t:?}")))
        .collect()
}

fn ints(text: &str) -> Vec<i64> {
    numbers(text)
}

fn floats(text: &str) -> Vec<f64> {
    numbers(text)
}

/// Chương trình nhỏ trên trọng số tính được bằng tay của [`small_dir`] (chỉ khai và
/// nạp những tên mà `body` đọc); `decl` là các dòng ở đỉnh khối, `caches` là các
/// dòng `KvCache`, `body` là thân `repeat`.
fn small(steps: usize, decl: &str, caches: &str, body: &str) -> String {
    let used: Vec<(&str, u32)> = [("zero", 8), ("one", 8), ("eye", 8), ("acc", 1)]
        .into_iter()
        .filter(|(name, _)| body.contains(name) || decl.contains(name))
        .collect();
    let fields: String = used
        .iter()
        .map(|(name, rows)| format!("    {name}: f32[{rows}, 8]\n"))
        .collect();
    let names: Vec<&str> = used.iter().map(|(name, _)| *name).collect();
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 32]\n    output tokens: i64[gen <= 64]\n{fields}    load_checkpoint(\"small.ckpt\", {})\n{decl}    sequence s from prompt {{\n{caches}        repeat {steps} times {{\n{body}        }}\n    }}\n}}\n",
        names.join(", ")
    )
}

/// Thư mục ca có sẵn `small.ckpt`: `zero` toàn 0, `one` toàn 1, `eye` là ma trận
/// đơn vị, `acc` toàn 0.
fn small_dir(tag: &str) -> CaseDir {
    let dir = CaseDir::new(tag);
    let eye: Vec<f32> = (0..64)
        .map(|i| f32::from(u8::from(i / 8 == i % 8)))
        .collect();
    dir.checkpoint(
        "small.ckpt",
        &[
            f32_tensor("zero", 8, 8, &[0.0; 64]),
            f32_tensor("one", 8, 8, &[1.0; 64]),
            f32_tensor("eye", 8, 8, &eye),
            f32_tensor("acc", 1, 8, &[0.0; 8]),
        ],
    );
    dir
}

const KV: &str = "        kv: KvCache { heads: 2, head_dim: 4, max_tokens: 64 }\n";
const STEP: &str = "            x = embedding(s.last, zero)\n            kv.append(keep x, keep x)\n            y = attend(x, kv, 1.0)\n            next = argmax(y)\n            tokens.append(keep next)\n";

// ---------------------------------------------------------------------------
// Cùng kết quả với tính lại cả dãy.
// ---------------------------------------------------------------------------

/// 1 và 2 lớp, 1 và nhiều đầu, prompt 1 token, trong một trang (16 token), đúng
/// một trang, vừa sang trang hai, đúng hai trang; ở cả hai tuyến kernel.
#[test]
fn cached_decode_equals_full_dense_recomputation() {
    let shapes = [(1, 1, 8), (1, 4, 4), (2, 1, 8), (2, 3, 4)];
    for (case, (layers, heads, head_dim)) in shapes.into_iter().enumerate() {
        let model = Model::new(0x9E37 + case as u64, layers, heads, head_dim);
        let mut rng = Rng(77 + case as u64);
        for (prompt, steps) in [(1, 20), (5, 6), (16, 3), (17, 18), (32, 1), (40, 12)] {
            let dir = CaseDir::new("dense");
            let prompt = rng.tokens(prompt, VOCAB);
            let tokens = model.check(&dir, &prompt, steps, "ref");
            assert_eq!(model.check(&dir, &prompt, steps, "fast"), tokens);
        }
    }
}

/// Prompt nạp theo khối 64 token: ngay dưới, đúng, ngay trên một và hai khối.
#[test]
fn long_prompts_equal_full_dense_recomputation() {
    let model = Model::new(0x51, 2, 3, 4);
    let mut rng = Rng(401);
    for (n, steps) in [
        (3, 2),
        (64, 2),
        (65, 3),
        (66, 2),
        (129, 4),
        (130, 1),
        (200, 5),
    ] {
        let dir = CaseDir::new("blocks");
        let prompt = rng.tokens(n, VOCAB);
        let tokens = model.check(&dir, &prompt, steps, "ref");
        assert_eq!(model.check(&dir, &prompt, steps, "fast"), tokens);
    }
}

/// Cùng mô hình viết hai cách: `s.pos` tra bảng cos/sin và chuẩn hóa theo hàng (nạp
/// theo khối được), rồi thêm một `sum` không ảnh hưởng gì trước `append` (buộc nạp
/// từng token). Mọi token phải như nhau.
#[test]
fn block_prefill_equals_token_by_token() {
    let dir = CaseDir::new("rope");
    let mut rng = Rng(91);
    let (w, half, cap) = (16, 4, 160);
    let angle = |i: usize| (i / half) as f32 / 10f32.powi((i % half) as i32);
    let table = |f: fn(f32) -> f32| (0..cap * half).map(|i| f(angle(i))).collect::<Vec<_>>();
    let mut tensors = vec![
        f32_tensor("wte", VOCAB, w, &rng.floats(VOCAB * w, 1.0)),
        f32_tensor("w_out", w, VOCAB, &rng.floats(w * VOCAB, 20.0)),
        f32_tensor("gain", 1, w, &rng.floats(w, 1.0)),
        f32_tensor("cos_t", cap, half, &table(f32::cos)),
        f32_tensor("sin_t", cap, half, &table(f32::sin)),
    ];
    for name in ["wq", "wk", "wv", "wo"] {
        tensors.push(f32_tensor(name, w, w, &rng.floats(w * w, 0.8)));
    }
    dir.checkpoint("m.ckpt", &tensors);
    let source = |extra: &str| {
        let layer = |l: usize| {
            format!(
                "            n{l} = rmsnorm(x{l}, gain, 0.00001)\n            q{l} = n{l} @ wq\n            k{l} = n{l} @ wk\n            u{l} = n{l} @ wv\n            v{l} = silu(u{l})\n            qr{l} = rope(q{l}, c, d, 2)\n            kr{l} = rope(k{l}, c, d, 2)\n{extra}            kv{l}.append(keep kr{l}, keep v{l})\n            y{l} = attend(qr{l}, kv{l}, 0.6)\n            o{l} = y{l} @ wo\n            x{} = x{l} + o{l}\n",
                l + 1
            )
        };
        format!(
            "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 150]\n    output tokens: i64[gen <= 8]\n    wte: f32[{VOCAB}, {w}]\n    w_out: f32[{w}, {VOCAB}]\n    gain: f32[1, {w}]\n    cos_t: f32[{cap}, {half}]\n    sin_t: f32[{cap}, {half}]\n    wq: f32[{w}, {w}]\n    wk: f32[{w}, {w}]\n    wv: f32[{w}, {w}]\n    wo: f32[{w}, {w}]\n    load_checkpoint(\"m.ckpt\")\n    sequence s from prompt {{\n        kv0: KvCache {{ heads: 2, head_dim: 8, max_tokens: 160 }}\n        kv1: KvCache {{ heads: 2, head_dim: 8, max_tokens: 160 }}\n        repeat 8 times {{\n            x0 = embedding(s.last, wte)\n            c = embedding(s.pos, cos_t)\n            d = embedding(s.pos, sin_t)\n{}{}            logits = x2 @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n        }}\n    }}\n}}\n",
            layer(0),
            layer(1).replace(extra, "")
        )
    };
    for n in [2, 3, 17, 65, 66, 150] {
        let prompt = rng.tokens(n, VOCAB);
        for kernel in ["ref", "fast"] {
            let block = dir.run_ok(&source(""), Some(&prompt), kernel);
            let extra = "            unused = sum(q0)\n";
            let single = dir.run_ok(&source(extra), Some(&prompt), kernel);
            assert_eq!(line(&block, "tokens: "), line(&single, "tokens: "), "{n}");
        }
    }
}

/// Nạp theo khối cần thêm bộ nhớ nhưng không được đòi thêm ngân sách: ngân sách nhỏ
/// nhất đủ cho prompt 2 token (không có khối) phải đủ cho prompt dài với cùng cận.
#[test]
fn block_prefill_never_needs_a_larger_budget() {
    let dir = CaseDir::new("budget");
    let model = Model::new(0xB06, 2, 4, 16);
    dir.checkpoint("m.ckpt", &model.cached_tensors());
    let source = |kib: u64| {
        let memory = format!(
            "    can_fail: true\n    memory: InferMemory {{\n        budget: {kib} KiB\n        paged_budget: {kib} KiB\n        max_sequences: 1\n    }}\n"
        );
        let plain = model.cached(150, 4, 160, "");
        plain.replacen("    can_fail: true\n", &memory, 1)
    };
    let prompt = Rng(12).tokens(150, VOCAB);
    for kernel in ["ref", "fast"] {
        let fits = |kib| dir.run(&source(kib), Some(&prompt[..2]), kernel).0 == 0;
        let (mut low, mut high) = (1, 64 << 10);
        assert!(fits(high) && !fits(low));
        while high - low > 1 {
            let mid = (low + high) / 2;
            if fits(mid) {
                high = mid;
            } else {
                low = mid;
            }
        }
        let tight = dir.run_ok(&source(high), Some(&prompt), kernel);
        let roomy = dir.run_ok(&source(64 << 10), Some(&prompt), kernel);
        assert_eq!(line(&tight, "tokens: "), line(&roomy, "tokens: "));
    }
}

/// Hai lớp dùng lại cùng các tên `x`, `q`, `k`, `v`, `y`, `o` thay vì đánh số.
#[test]
fn layers_may_reuse_the_same_variable_names() {
    let dir = CaseDir::new("reuse");
    let model = Model::new(31, 2, 2, 4);
    let prompt = [5, 6, 7, 5, 6];
    let tokens = model.check(&dir, &prompt, 15, "ref");
    let mut source = model.cached(8, 15, 32, "");
    for name in ["x", "q", "k", "v", "y", "o"] {
        for layer in 0..3 {
            // Tên đứng riêng: ngay trước nó không phải chữ (giữ `wq0`, `wo1`).
            for before in [" ", "("] {
                let numbered = format!("{before}{name}{layer}");
                source = source.replace(&numbered, &format!("{before}{name}"));
            }
        }
    }
    assert!(source.contains("x = x + o\n") && source.contains("q = x @ wq1\n"));
    assert!(source.contains("kv1.append(keep k, keep v)\n"), "{source}");
    let stdout = dir.run_ok(&source, Some(&prompt), "ref");
    assert_eq!(ints(line(&stdout, "tokens: ")), tokens);
}

/// Token đầu của prompt chỉ tới được output qua cache.
#[test]
fn an_earlier_prompt_token_changes_the_output() {
    let dir = CaseDir::new("earlier");
    let model = Model::new(5, 1, 2, 4);
    let outputs: std::collections::HashSet<Vec<i64>> = (0..VOCAB as i64)
        .map(|first| model.check(&dir, &[first, 4, 9], 6, "ref"))
        .collect();
    assert!(outputs.len() > 1, "{outputs:?}");
}

/// Prompt ngắn hơn cận, `max_tokens` không tròn trang.
#[test]
fn a_prompt_shorter_than_its_bound_uses_only_its_own_tokens() {
    let dir = CaseDir::new("short");
    let model = Model::new(11, 1, 2, 4);
    let tokens = model.check(&dir, &[3, 1, 4], 9, "ref");
    let source = model.cached(500, 9, 511, "");
    let stdout = dir.run_ok(&source, Some(&[3, 1, 4]), "ref");
    assert_eq!(ints(line(&stdout, "tokens: ")), tokens);
    assert_eq!(line(&stdout, "s: "), "prompt 3 tokens, cache 11/511 tokens");
}

// ---------------------------------------------------------------------------
// Vòng decode: stop when, carry, seed, s.pos, báo cáo.
// ---------------------------------------------------------------------------

/// `stop when` xét token sinh ra, không xét token của prompt; cache đếm đúng số
/// token đã đưa vào khi vòng dừng sớm.
#[test]
fn stop_when_ignores_prompt_tokens_and_reports_what_the_cache_holds() {
    let dir = CaseDir::new("stop");
    let model = Model::new(21, 2, 2, 4);
    let prompt = [2, 7, 1, 8];
    let tokens = model.check(&dir, &prompt, 12, "ref");
    // Token có lần xuất hiện đầu muộn nhất: dừng ở giữa dãy.
    let (at, eos) = tokens
        .iter()
        .enumerate()
        .rfind(|(i, t)| !tokens[..*i].contains(t))
        .unwrap();
    assert!(at > 0 && at < 11, "{tokens:?}");
    // eos cũng nằm trong prompt, trước token cuối.
    let mut with_eos = vec![*eos];
    with_eos.extend(prompt);
    let full = model.check(&dir, &with_eos, 12, "ref");
    let stop = |eos: i64| format!("            stop when next == {eos}\n");
    let stdout = dir.run_ok(&model.cached(8, 12, 32, &stop(*eos)), Some(&prompt), "ref");
    assert_eq!(ints(line(&stdout, "tokens: ")), tokens[..=at]);
    assert_eq!(
        line(&stdout, "s: "),
        format!("prompt 4 tokens, cache {}/32 tokens", 4 + at)
    );
    let stdout = dir.run_ok(
        &model.cached(8, 12, 32, &stop(*eos)),
        Some(&with_eos),
        "ref",
    );
    let end = full.iter().position(|t| t == eos).map_or(12, |i| i + 1);
    assert_eq!(ints(line(&stdout, "tokens: ")), full[..end]);
}

/// Biến mang sang bước sau cũng cộng qua từng token của prompt.
#[test]
fn a_carried_variable_runs_over_every_prompt_token() {
    let dir = small_dir("carry");
    let start = "    sum = copy(acc)\n";
    let body = "            x = embedding(s.last, one)\n            kv.append(keep x, keep x)\n            sum = sum + x\n            next = argmax(sum)\n            tokens.append(keep next)\n";
    for (prompt, steps) in [(1usize, 1usize), (4, 1), (4, 3), (20, 5)] {
        let stdout = dir.run_ok(
            &small(steps, start, KV, body),
            Some(&vec![2; prompt]),
            "ref",
        );
        let total = floats(line(&stdout, "sum = sum + x: "));
        assert_eq!(total, vec![(prompt + steps - 1) as f64; 8]);
    }
}

/// Seed của `sample` đếm từ token sinh ra đầu tiên: có hay không có cache thì cùng
/// logits cho cùng token.
#[test]
fn sample_seeds_count_generated_tokens_only() {
    let dir = small_dir("seed");
    let body = |append: &str| {
        format!(
            "            x = embedding(s.last, zero)\n{append}            next = sample(x, 1.0, 0, 42)\n            tokens.append(keep next)\n"
        )
    };
    let prompt = [1, 2, 3, 4, 5];
    let plain = dir.run_ok(&small(12, "", "", &body("")), Some(&prompt), "ref");
    let cached = body("            kv.append(keep x, keep x)\n");
    let cached = dir.run_ok(&small(12, "", KV, &cached), Some(&prompt), "ref");
    let tokens = ints(line(&plain, "tokens: "));
    assert_eq!(ints(line(&cached, "tokens: ")), tokens);
    assert!(tokens.iter().any(|t| *t != tokens[0]), "{tokens:?}");
}

/// `s.pos` là vị trí của `s.last`: prompt 3 token, bốn bước đọc vị trí 2, 3, 4, 5.
/// Hàng i của `eye` là one-hot tại i nên argmax trả lại vị trí.
#[test]
fn s_pos_is_the_position_of_the_last_token() {
    let dir = small_dir("pos");
    let read = "            p = embedding(s.pos, eye)\n            next = argmax(p)\n            tokens.append(keep next)\n";
    let stdout = dir.run_ok(&small(4, "", "", read), Some(&[0, 0, 0]), "ref");
    assert_eq!(ints(line(&stdout, "tokens: ")), [2, 3, 4, 5]);

    // Có cache: Q = K = 0 nên trọng số đều, V là one-hot của vị trí; bốn token đã
    // đưa vào (3 của prompt, 1 sinh ra) cho 1/4 ở vị trí 0..4, in là 0.2.
    let body = "            x = embedding(s.last, zero)\n            p = embedding(s.pos, eye)\n            kv.append(keep x, keep p)\n            y = attend(x, kv, 1.0)\n            next = argmax(p)\n            tokens.append(keep next)\n";
    let stdout = dir.run_ok(&small(2, "", KV, body), Some(&[0, 0, 0]), "ref");
    assert_eq!(ints(line(&stdout, "tokens: ")), [2, 3]);
    let mean = floats(line(&stdout, "y = attend(x, kv, 1): "));
    assert_eq!(mean, [0.2, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0]);
}

/// Báo cáo in câu của nguồn, không in tên hay tham số nội bộ.
#[test]
fn the_report_prints_source_statements_and_the_cache_line_before_the_output() {
    let dir = small_dir("report");
    let stdout = dir.run_ok(&small(3, "", KV, STEP), Some(&[1, 2]), "ref");
    for want in ["kv.append(x, x): []\n", "y = attend(x, kv, 1): ["] {
        assert_eq!(stdout.matches(want).count(), 1, "{stdout}");
    }
    assert!(
        stdout.ends_with("s: prompt 2 tokens, cache 4/64 tokens\ntokens: [0 0 0]\n"),
        "{stdout}"
    );
    for hidden in [
        "paged",
        "kv.pages",
        "write_pos",
        "ctx_len",
        "kv_cache",
        "driver",
    ] {
        assert!(!stdout.contains(hidden), "{hidden}: {stdout}");
    }
}

/// Khối khác của cùng chương trình: `train` không optimizer, lưu checkpoint không
/// danh sách tên.
const TRAIN: &str = "train T on Corpus {\n    can_fail: true\n    a: f32[1, 2] = ones()\n    b = a + a\n    save_checkpoint(\"out.ckpt\")\n}\n";

/// Tensor nội bộ không thuộc checkpoint: nạp ở khối này và lưu ở khối khác đều
/// không cần danh sách tên, và không có cảnh báo tensor do driver điền.
#[test]
fn internal_tensors_stay_out_of_checkpoints_and_warnings() {
    let dir = CaseDir::new("ckpt");
    let model = Model::new(3, 1, 2, 4);
    dir.checkpoint("m.ckpt", &model.cached_tensors());
    let source = format!("{TRAIN}{}", model.cached(8, 2, 9, ""));
    let (code, _, stderr) = dir.run(&source, Some(&[1, 2]), "ref");
    assert_eq!(code, 0, "{stderr}");
    assert!(!stderr.contains("warning"), "{stderr}");
    let saved = mll_core::checkpoint::read_checkpoint(&dir.path("out.ckpt")).expect("đọc lại");
    let names: Vec<&str> = saved.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(names, ["a", "b"]);
}

// ---------------------------------------------------------------------------
// Chương trình bị từ chối.
// ---------------------------------------------------------------------------

#[test]
fn max_tokens_below_what_the_loop_can_reach_is_u0304() {
    let dir = small_dir("capacity");
    // Cận prompt 32, 34 bước: tới 32 + 34 - 1 = 65 > 64.
    let text = "raise max_tokens to at least 65";
    dir.fails(&small(34, "", KV, STEP), Some(&[1]), "U-0304", text);
    dir.run_ok(&small(33, "", KV, STEP), Some(&[1]), "ref");
}

#[test]
fn misplaced_or_missing_cache_statements_are_rejected_with_the_fix() {
    let dir = small_dir("reject");
    let append = "            kv.append(keep x, keep x)\n";
    let attend = "            y = attend(x, kv, 1.0)\n";
    let swapped = STEP.replace(&format!("{append}{attend}"), &format!("{attend}{append}"));
    assert_ne!(swapped, STEP);
    let prompt = Some(&[1i64, 2][..]);
    let cases = [
        (swapped, "append the K and V of the current token first"),
        (STEP.replace(append, &append.repeat(2)), "appended twice"),
        (
            STEP.replace(append, "")
                .replace(attend, "            y = x\n"),
            "never written",
        ),
        (
            STEP.replace("embedding(s.last, zero)", "embedding(s.pos, zero)"),
            "never reads `s.last`",
        ),
    ];
    for (body, text) in cases {
        dir.fails(&small(2, "", KV, &body), prompt, "not lowered", text);
    }
    dir.fails(&small(2, "", KV, STEP), None, "D-0401", "has no prompt");
}

/// Bảng trang do vòng decode cấp nên không dùng chung pool với `paged_*` viết tay,
/// kể cả ở khối khác.
#[test]
fn a_cache_cannot_share_a_program_with_raw_paged_calls() {
    let dir = small_dir("mixed");
    let prompt = Some(&[1i64, 2][..]);
    let call = "paged_attention(q, bt, ts, cl, 1.0, 1, 1, 16)";
    let other = format!(
        "infer P {{\n    can_fail: true\n    q: f32[1, 8]\n    bt: i32[1, 4]\n    ts: i32[1, 1]\n    cl: i32[1, 1]\n    z = {call}\n}}\n"
    );
    let text = "cannot also call `paged_attention` or `paged_kv_write`";
    let source = format!("{other}{}", small(2, "", KV, STEP));
    dir.fails(&source, prompt, "not lowered", text);
    // Trong `repeat` thì lỗi chỉ sang `KvCache`.
    let raw = STEP.replace(
        "attend(x, kv, 1.0)",
        "paged_attention(x, bt, ts, cl, 1.0, 1, 1, 16)",
    );
    let decl = "    bt: i32[1, 4]\n    ts: i32[1, 1]\n    cl: i32[1, 1]\n";
    dir.fails(
        &small(2, decl, KV, &raw),
        prompt,
        "not lowered",
        "declare a `KvCache`",
    );
}

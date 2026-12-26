//! Kiểm thử bộ phân tích cú pháp mll.
//!
//! Chỉ dùng API công khai: `parse`, `ParseErrorKind`, `LexErrorKind`, `Span`
//! và các kiểu trong `ast`. Kỳ vọng lấy từ chương trình mẫu
//! và doc comment của crates/mll-core/src/parser.rs.
//!
//! Span (byte offset, line, col) không thuộc kỳ vọng, nên mọi so sánh cây
//! xóa span trước bằng `strip_program`, rồi so bằng `==`.

use mll_core::ast::*;
use mll_core::lexer::{LexErrorKind, Span};
use mll_core::parser::{MAX_DEPTH, NESTING_TOO_DEEP_NUMBER, ParseErrorKind, parse};

/// Span cố định của cây kỳ vọng. Sau `strip_program`, mọi span đều bằng giá trị này.
const Z: Span = Span {
    start: 0,
    end: 0,
    line: 0,
    col: 0,
};

// ---------------------------------------------------------------------------
// Hàm dựng cây kỳ vọng (mọi span = Z)
// ---------------------------------------------------------------------------

fn id(s: &str) -> Ident {
    Ident {
        name: s.to_string(),
        span: Z,
    }
}

fn ex(kind: ExprKind) -> Expr {
    Expr { kind, span: Z }
}

fn nm(s: &str) -> Expr {
    ex(ExprKind::Name(s.to_string()))
}

fn int(v: u64) -> Expr {
    ex(ExprKind::Int(v))
}

fn float(v: f64) -> Expr {
    ex(ExprKind::Float(v))
}

fn text(s: &str) -> Expr {
    ex(ExprKind::Str(s.to_string()))
}

fn boolean(b: bool) -> Expr {
    ex(ExprKind::Bool(b))
}

fn qty(v: u64, unit: &str) -> Expr {
    ex(ExprKind::Quantity {
        value: Box::new(int(v)),
        unit: id(unit),
    })
}

fn member(base: Expr, m: &str) -> Expr {
    ex(ExprKind::Member {
        base: Box::new(base),
        member: id(m),
    })
}

fn call(callee: Expr, args: Vec<Expr>) -> Expr {
    ex(ExprKind::Call {
        callee: Box::new(callee),
        args,
    })
}

fn keep(e: Expr) -> Expr {
    ex(ExprKind::Keep(Box::new(e)))
}

fn eq_expr(lhs: Expr, rhs: Expr) -> Expr {
    bin_expr(BinOp::Eq, lhs, rhs)
}

fn bin_expr(op: BinOp, lhs: Expr, rhs: Expr) -> Expr {
    ex(ExprKind::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    })
}

fn neg(e: Expr) -> Expr {
    ex(ExprKind::Neg(Box::new(e)))
}

fn struct_lit(name: &str, fields: Vec<Field>) -> Expr {
    ex(ExprKind::StructLit {
        name: id(name),
        fields,
    })
}

fn texpr(dtype: &str, dims: Option<Vec<Dim>>) -> TypeExpr {
    TypeExpr {
        dtype: id(dtype),
        dims,
        span: Z,
    }
}

fn named(n: &str, max: Option<u64>) -> Dim {
    Dim::Named {
        name: id(n),
        max,
        span: Z,
    }
}

fn fixed(v: u64) -> Dim {
    Dim::Fixed { value: v, span: Z }
}

/// `tên: giá trị` (ty None, value Some).
fn vf(name: &str, value: Expr) -> Field {
    Field {
        name: id(name),
        ty: None,
        value: Some(value),
        span: Z,
    }
}

/// `tên: kiểu` (ty Some, value None).
fn tf(name: &str, ty: TypeExpr) -> Field {
    Field {
        name: id(name),
        ty: Some(ty),
        value: None,
        span: Z,
    }
}

/// `tên: kiểu = giá trị` (cả hai).
fn tvf(name: &str, ty: TypeExpr, value: Expr) -> Field {
    Field {
        name: id(name),
        ty: Some(ty),
        value: Some(value),
        span: Z,
    }
}

fn port(dir: PortDir, name: &str, ty: TypeExpr) -> Stmt {
    Stmt::Port {
        dir,
        name: id(name),
        ty,
        span: Z,
    }
}

fn expr_stmt(e: Expr) -> Stmt {
    Stmt::Expr(e)
}

fn stop_when(cond: Expr) -> Stmt {
    Stmt::StopWhen { cond, span: Z }
}

fn assign(target: Expr, value: Expr) -> Stmt {
    Stmt::Assign {
        target,
        value,
        span: Z,
    }
}

fn assign_pair(names: [&str; 2], value: Expr) -> Stmt {
    Stmt::AssignPair {
        targets: vec![id(names[0]), id(names[1])],
        value,
        span: Z,
    }
}

fn repeat_stmt(count: Expr, body: Vec<Stmt>) -> Stmt {
    Stmt::Repeat {
        count,
        body,
        span: Z,
    }
}

fn seq_stmt(name: &str, from: Expr, body: Vec<Stmt>) -> Stmt {
    Stmt::Sequence {
        name: id(name),
        from,
        body,
        span: Z,
    }
}

fn after_stmt(event: &str, body: Vec<Stmt>) -> Stmt {
    Stmt::After {
        event: id(event),
        body,
        span: Z,
    }
}

fn dataset(name: &str, fields: Vec<Field>) -> Program {
    Program {
        items: vec![Item::Dataset(DatasetDecl {
            name: id(name),
            fields,
            span: Z,
        })],
    }
}

fn train(model: &str, data: &str, body: Vec<Stmt>) -> Program {
    Program {
        items: vec![Item::Train(TrainDecl {
            model: id(model),
            data: id(data),
            body,
            span: Z,
        })],
    }
}

fn infer(model: &str, body: Vec<Stmt>) -> Program {
    Program {
        items: vec![Item::Infer(InferDecl {
            model: id(model),
            body,
            span: Z,
        })],
    }
}

// ---------------------------------------------------------------------------
// Xóa span khỏi cây để so sánh bằng ==
// ---------------------------------------------------------------------------

fn strip_program(mut p: Program) -> Program {
    for item in p.items.iter_mut() {
        strip_item(item);
    }
    p
}

fn strip_item(item: &mut Item) {
    match item {
        Item::Dataset(d) => {
            strip_ident(&mut d.name);
            for f in d.fields.iter_mut() {
                strip_field(f);
            }
            d.span = Z;
        }
        Item::Train(t) => {
            strip_ident(&mut t.model);
            strip_ident(&mut t.data);
            strip_body(&mut t.body);
            t.span = Z;
        }
        Item::Infer(n) => {
            strip_ident(&mut n.model);
            strip_body(&mut n.body);
            n.span = Z;
        }
        // Item (memory, enum, optimizer): kiểm bằng trường riêng, không so cây.
        Item::Memory { .. } | Item::Enum { .. } | Item::Optimizer { .. } => {}
    }
}

fn strip_ident(i: &mut Ident) {
    i.span = Z;
}

fn strip_field(f: &mut Field) {
    strip_ident(&mut f.name);
    if let Some(t) = f.ty.as_mut() {
        strip_texpr(t);
    }
    if let Some(v) = f.value.as_mut() {
        strip_expr(v);
    }
    f.span = Z;
}

fn strip_texpr(t: &mut TypeExpr) {
    strip_ident(&mut t.dtype);
    if let Some(dims) = t.dims.as_mut() {
        for d in dims.iter_mut() {
            strip_dim(d);
        }
    }
    t.span = Z;
}

fn strip_dim(d: &mut Dim) {
    match d {
        Dim::Fixed { span, .. } => *span = Z,
        Dim::Named { name, span, .. } => {
            strip_ident(name);
            *span = Z;
        }
    }
}

fn strip_expr(e: &mut Expr) {
    e.span = Z;
    match &mut e.kind {
        ExprKind::Int(_)
        | ExprKind::Float(_)
        | ExprKind::Str(_)
        | ExprKind::Bool(_)
        | ExprKind::Name(_) => {}
        ExprKind::Member { base, member: m } => {
            strip_expr(base);
            strip_ident(m);
        }
        ExprKind::Call { callee, args } => {
            strip_expr(callee);
            for a in args.iter_mut() {
                strip_expr(a);
            }
        }
        ExprKind::Keep(inner) => strip_expr(inner),
        ExprKind::Neg(inner) => strip_expr(inner),
        ExprKind::Quantity { value, unit } => {
            strip_expr(value);
            strip_ident(unit);
        }
        ExprKind::Named { name, value } => {
            strip_ident(name);
            strip_expr(value);
        }
        ExprKind::StructLit { name, fields } => {
            strip_ident(name);
            for f in fields.iter_mut() {
                strip_field(f);
            }
        }
        ExprKind::Binary { lhs, rhs, .. } => {
            strip_expr(lhs);
            strip_expr(rhs);
        }
    }
}

fn strip_stmt(s: &mut Stmt) {
    match s {
        Stmt::Field(f) => strip_field(f),
        Stmt::Port { name, ty, span, .. } => {
            strip_ident(name);
            strip_texpr(ty);
            *span = Z;
        }
        Stmt::Assign {
            target,
            value,
            span,
        } => {
            strip_expr(target);
            strip_expr(value);
            *span = Z;
        }
        Stmt::AssignPair {
            targets,
            value,
            span,
        } => {
            for t in targets.iter_mut() {
                strip_ident(t);
            }
            strip_expr(value);
            *span = Z;
        }
        Stmt::Expr(e) => strip_expr(e),
        Stmt::StopWhen { cond, span } => {
            strip_expr(cond);
            *span = Z;
        }
        Stmt::Repeat { count, body, span } => {
            strip_expr(count);
            strip_body(body);
            *span = Z;
        }
        Stmt::Sequence {
            name,
            from,
            body,
            span,
        } => {
            strip_ident(name);
            strip_expr(from);
            strip_body(body);
            *span = Z;
        }
        Stmt::After { event, body, span } => {
            strip_ident(event);
            strip_body(body);
            *span = Z;
        }
    }
}

fn strip_body(body: &mut [Stmt]) {
    for s in body.iter_mut() {
        strip_stmt(s);
    }
}

// ---------------------------------------------------------------------------
// Đọc fixture và tiện ích
// ---------------------------------------------------------------------------

fn fixture(name: &str) -> String {
    let path = format!(
        "{}/../../tests/fixtures/mll/{}",
        env!("CARGO_MANIFEST_DIR"),
        name
    );
    match std::fs::read_to_string(&path) {
        Ok(s) => s,
        Err(e) => panic!("không đọc được {path}: {e}"),
    }
}

fn parse_stripped(src: &str) -> Program {
    match parse(src) {
        Ok(p) => strip_program(p),
        Err(e) => panic!("parse lỗi: {e:?}\nnguồn:\n{src}"),
    }
}

fn expected_err(src: &str) -> ParseErrorKind {
    match parse(src) {
        Ok(p) => panic!("nguồn phải bị từ chối, nhận {p:?}"),
        Err(e) => e.kind,
    }
}

fn expected_parts(src: &str) -> (String, String) {
    match expected_err(src) {
        ParseErrorKind::Expected { expected, found } => (expected, found),
        other => panic!("cần ParseErrorKind::Expected, nhận {other:?}"),
    }
}

fn first_field_span(p: &Program) -> Span {
    match &p.items[0] {
        Item::Dataset(d) => d.fields[0].span,
        other => panic!("cần Item::Dataset, nhận {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// (a) Ba fixture parse thành công
// ---------------------------------------------------------------------------

#[test]
fn fixture_dataset_corpus_parses() {
    parse(&fixture("dataset_corpus.mll")).expect("dataset_corpus.mll phải parse Ok");
}

#[test]
fn fixture_train_tinylm_parses() {
    parse(&fixture("train_tinylm.mll")).expect("train_tinylm.mll phải parse Ok");
}

#[test]
fn fixture_infer_tinylm_parses() {
    parse(&fixture("infer_tinylm.mll")).expect("infer_tinylm.mll phải parse Ok");
}

// ---------------------------------------------------------------------------
// (b), (c), (d) Cấu trúc của ba fixture
// ---------------------------------------------------------------------------

#[test]
fn dataset_corpus_structure() {
    let seq_i64 = || texpr("i64", Some(vec![named("seq", Some(512))]));
    let expected = dataset(
        "Corpus",
        vec![
            vf("source", text("data/corpus/train.tok")),
            vf("format", text("tok")),
            tf("input", seq_i64()),
            tf("target", seq_i64()),
        ],
    );
    assert_eq!(parse_stripped(&fixture("dataset_corpus.mll")), expected);
}

#[test]
fn train_tinylm_structure() {
    let after_body = vec![assign(
        nm("best_loss"),
        keep(call(
            nm("min"),
            vec![nm("best_loss"), member(nm("step"), "loss")],
        )),
    )];
    let body = vec![
        Stmt::Field(vf(
            "optimizer",
            struct_lit("Adam", vec![vf("lr", float(0.0003))]),
        )),
        Stmt::Field(vf("epochs", int(1))),
        Stmt::Field(vf("batch", int(8))),
        Stmt::Field(vf(
            "memory",
            struct_lit("TrainMemory", vec![vf("budget", qty(4, "GiB"))]),
        )),
        Stmt::Field(vf("can_fail", boolean(true))),
        Stmt::Field(tvf("best_loss", texpr("f32", Some(vec![])), float(1000.0))),
        after_stmt("update", after_body),
    ];
    assert_eq!(
        parse_stripped(&fixture("train_tinylm.mll")),
        train("TinyLM", "Corpus", body)
    );
}

#[test]
fn infer_tinylm_structure() {
    let next_field = tvf(
        "next",
        texpr("i64", Some(vec![])),
        call(member(nm("TinyLM"), "next_token"), vec![nm("s")]),
    );
    let loop_body = vec![
        Stmt::Field(next_field),
        expr_stmt(call(member(nm("tokens"), "append"), vec![keep(nm("next"))])),
        stop_when(eq_expr(nm("next"), member(nm("TinyLM"), "eos"))),
    ];
    let body = vec![
        port(
            PortDir::Input,
            "prompt",
            texpr("i64", Some(vec![named("seq", Some(512))])),
        ),
        port(
            PortDir::Output,
            "tokens",
            texpr("i64", Some(vec![named("gen", Some(1536))])),
        ),
        Stmt::Field(vf(
            "memory",
            struct_lit(
                "InferMemory",
                vec![
                    vf("budget", qty(768, "MiB")),
                    vf("paged_budget", qty(512, "MiB")),
                    vf("max_sequences", int(8)),
                ],
            ),
        )),
        Stmt::Field(vf("can_fail", boolean(true))),
        seq_stmt("s", nm("prompt"), vec![repeat_stmt(int(1536), loop_body)]),
    ];
    assert_eq!(
        parse_stripped(&fixture("infer_tinylm.mll")),
        infer("TinyLM", body)
    );
}

// ---------------------------------------------------------------------------
// (e) Kiểu tensor
// ---------------------------------------------------------------------------

#[test]
fn type_fixed_dims_8_512_in_dataset_field() {
    let got = parse_stripped("dataset D {\n    x: f32[8, 512]\n}\n");
    let expected = dataset(
        "D",
        vec![tf("x", texpr("f32", Some(vec![fixed(8), fixed(512)])))],
    );
    assert_eq!(got, expected);
}

#[test]
fn type_empty_brackets_gives_some_empty_dims() {
    let got = parse_stripped("dataset D {\n    e: f32[]\n}\n");
    assert_eq!(got, dataset("D", vec![tf("e", texpr("f32", Some(vec![])))]));
}

#[test]
fn type_without_brackets_gives_none_dims() {
    let got = parse_stripped("infer T {\n    input x: f32\n}\n");
    assert_eq!(
        got,
        infer("T", vec![port(PortDir::Input, "x", texpr("f32", None))])
    );
}

// ---------------------------------------------------------------------------
// (f) Quantity, và Int của repeat
// ---------------------------------------------------------------------------

#[test]
fn quantity_256_b() {
    let got = parse_stripped("train M on D {\n    size: 256 B\n}\n");
    assert_eq!(
        got,
        train("M", "D", vec![Stmt::Field(vf("size", qty(256, "B")))])
    );
}

#[test]
fn quantity_4_gib() {
    let got = parse_stripped("train M on D {\n    size: 4 GiB\n}\n");
    assert_eq!(
        got,
        train("M", "D", vec![Stmt::Field(vf("size", qty(4, "GiB")))])
    );
}

#[test]
fn repeat_count_is_int_not_quantity() {
    let got = parse_stripped(
        "infer T {\n    sequence s from p {\n        repeat 1536 times {\n            stop when a == b\n        }\n    }\n}\n",
    );
    let loop_body = vec![stop_when(eq_expr(nm("a"), nm("b")))];
    let expected = infer(
        "T",
        vec![seq_stmt(
            "s",
            nm("p"),
            vec![repeat_stmt(int(1536), loop_body)],
        )],
    );
    assert_eq!(got, expected);
}

// ---------------------------------------------------------------------------
// (g) `from` của sequence là Name, không phải StructLit
// ---------------------------------------------------------------------------

#[test]
fn sequence_from_is_name_not_struct_literal() {
    let got = parse_stripped(
        "infer T {\n    sequence s from prompt {\n        stop when a == b\n    }\n}\n",
    );
    let body = vec![stop_when(eq_expr(nm("a"), nm("b")))];
    let expected = infer("T", vec![seq_stmt("s", nm("prompt"), body)]);
    assert_eq!(got, expected);
}

// ---------------------------------------------------------------------------
// (h) Lỗi
// ---------------------------------------------------------------------------

#[test]
fn error_train_without_on_points_at_corpus_token() {
    let err = parse("train TinyLM Corpus {\n}\n").expect_err("phải lỗi");
    match &err.kind {
        ParseErrorKind::Expected { expected, .. } => {
            assert!(expected.contains("on"), "expected = {expected:?}");
        }
        other => panic!("cần ParseErrorKind::Expected, nhận {other:?}"),
    }
    assert_eq!(err.span.line, 1);
    assert_eq!(err.span.col, 14);
}

#[test]
fn error_missing_closing_brace_reports_end_of_input() {
    let (_, found) = expected_parts("dataset Corpus {\n source: \"a\"\n");
    assert!(found.contains("end of input"), "found = {found:?}");
}

#[test]
fn error_unterminated_string_is_lex_error() {
    assert_eq!(
        expected_err("dataset Corpus {\n x: \"abc\n}\n"),
        ParseErrorKind::Lex(LexErrorKind::UnterminatedString),
    );
}

#[test]
fn error_model_declaration_is_rejected() {
    let _ = expected_parts("model X {\n}\n");
}

#[test]
fn port_is_allowed_in_infer() {
    parse("infer T {\n input x: f32\n}\n").expect("port hợp lệ trong infer");
}

#[test]
fn train_accepts_input_port_but_rejects_output() {
    parse("train T on C {\n input x: f32\n}\n").expect("input khai dữ liệu của train");
    let _ = expected_parts("train T on C {\n output x: f32\n}\n");
}

#[test]
fn missing_expression_is_expected_error() {
    let _ = expected_parts("infer T {\n x = \n}\n");
}

// ---------------------------------------------------------------------------
// (i) Dòng trống và comment giữa các trường không làm đổi Program
// ---------------------------------------------------------------------------

#[test]
fn blank_lines_and_comments_between_fields_are_ignored() {
    let plain = "dataset Corpus {\n    source: \"data/a.tok\"\n    format: \"tok\"\n}\n";
    let noisy = "dataset Corpus {\n\n    source: \"data/a.tok\"\n\n    // chú thích giữa các trường\n\n    format: \"tok\" // ghi chú cuối dòng\n}\n";
    let expected = dataset(
        "Corpus",
        vec![vf("source", text("data/a.tok")), vf("format", text("tok"))],
    );
    assert_eq!(parse_stripped(plain), expected);
    assert_eq!(parse_stripped(noisy), parse_stripped(plain));
}

// ---------------------------------------------------------------------------
// (j) Nguồn rỗng
// ---------------------------------------------------------------------------

#[test]
fn empty_and_blank_sources_give_no_items() {
    assert_eq!(
        parse("").expect("nguồn rỗng phải Ok"),
        Program { items: vec![] }
    );
    assert_eq!(
        parse("\n\n").expect("chỉ có dòng trống phải Ok"),
        Program { items: vec![] }
    );
}

// ---------------------------------------------------------------------------
// (k) Span của trường
// ---------------------------------------------------------------------------

#[test]
fn field_span_is_line_2_col_1_when_unindented() {
    let p = parse("dataset Corpus {\nsource: \"a\"\n}\n").expect("phải parse Ok");
    let s = first_field_span(&p);
    assert_eq!((s.line, s.col), (2, 1));
}

#[test]
fn field_span_is_line_2_col_2_when_indented_by_one_space() {
    let p = parse("dataset Corpus {\n source: \"a\"\n}\n").expect("phải parse Ok");
    let s = first_field_span(&p);
    assert_eq!((s.line, s.col), (2, 2));
}

// ---------------------------------------------------------------------------
// (l) Độ lồng tối đa MAX_DEPTH = 64; vượt thì NestingTooDeep, mã U-0101
// ---------------------------------------------------------------------------

fn suffix_chain_src(m: usize) -> String {
    format!("dataset d {{\n  x: a{}\n}}\n", ".b".repeat(m))
}

fn struct_nest_src(n: usize) -> String {
    format!(
        "dataset d {{\n  x: {}1{}\n}}\n",
        "A { f: ".repeat(n),
        " }".repeat(n)
    )
}

fn repeat_nest_src(k: usize) -> String {
    format!(
        "train m on d {{\n{}{}",
        "repeat 1 times {\n".repeat(k),
        "}\n".repeat(k + 1)
    )
}

fn call_nest_src(c: usize) -> String {
    format!(
        "dataset d {{\n  x: {}1{}\n}}\n",
        "f(".repeat(c),
        ")".repeat(c)
    )
}

/// Chạy `f` trong luồng có stack cố định 2 MiB, để kết quả không phụ thuộc RUST_MIN_STACK.
/// Assert nằm trong `f`; panic lan ra qua `join().unwrap()`.
fn on_fixed_stack<F: FnOnce() + Send + 'static>(f: F) {
    std::thread::Builder::new()
        .stack_size(2 * 1024 * 1024)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap();
}

fn assert_parses(src: &str, label: &str) {
    let (src, label) = (src.to_owned(), label.to_owned());
    on_fixed_stack(move || {
        if let Err(e) = parse(&src) {
            panic!("{label}: phải Ok, nhận lỗi {e:?}");
        }
    });
}

fn assert_nesting_too_deep(src: &str, label: &str) {
    let (src, label) = (src.to_owned(), label.to_owned());
    on_fixed_stack(move || match parse(&src) {
        Ok(p) => panic!("{label}: phải lỗi NestingTooDeep, nhận {p:?}"),
        Err(e) => {
            assert!(
                matches!(e.kind, ParseErrorKind::NestingTooDeep { limit } if limit == MAX_DEPTH),
                "{label}: nhận {:?}",
                e.kind
            );
            assert_eq!(e.code().to_string(), "U-0101", "{label}");
        }
    });
}

#[test]
fn max_depth_is_64_and_nesting_code_is_101() {
    assert_eq!(MAX_DEPTH, 64);
    assert_eq!(NESTING_TOO_DEEP_NUMBER, 101);
}

// Chuỗi hậu tố: M = MAX_DEPTH - 1 parse được; M = MAX_DEPTH ra NestingTooDeep.
#[test]
fn suffix_chain_at_limit_parses() {
    let m = MAX_DEPTH - 1;
    assert_parses(&suffix_chain_src(m), &format!("chuỗi hậu tố, M = {m}"));
}

#[test]
fn suffix_chain_over_limit_is_nesting_too_deep() {
    let m = MAX_DEPTH;
    assert_nesting_too_deep(&suffix_chain_src(m), &format!("chuỗi hậu tố, M = {m}"));
}

// Struct lồng: N = (MAX_DEPTH - 1) / 2 parse được; N + 1 ra NestingTooDeep.
#[test]
fn struct_nest_at_limit_parses() {
    let n = (MAX_DEPTH - 1) / 2;
    assert_parses(&struct_nest_src(n), &format!("struct lồng, N = {n}"));
}

#[test]
fn struct_nest_over_limit_is_nesting_too_deep() {
    let n = (MAX_DEPTH - 1) / 2 + 1;
    assert_nesting_too_deep(&struct_nest_src(n), &format!("struct lồng, N = {n}"));
}

// Repeat lồng: K = MAX_DEPTH - 1 parse được; K = MAX_DEPTH ra NestingTooDeep.
#[test]
fn repeat_nest_at_limit_parses() {
    let k = MAX_DEPTH - 1;
    assert_parses(&repeat_nest_src(k), &format!("repeat lồng, K = {k}"));
}

#[test]
fn repeat_nest_over_limit_is_nesting_too_deep() {
    let k = MAX_DEPTH;
    assert_nesting_too_deep(&repeat_nest_src(k), &format!("repeat lồng, K = {k}"));
}

// Lời gọi lồng: C = (MAX_DEPTH - 1) / 2 parse được; C + 1 ra NestingTooDeep.
#[test]
fn call_nest_at_limit_parses() {
    let c = (MAX_DEPTH - 1) / 2;
    assert_parses(&call_nest_src(c), &format!("lời gọi lồng, C = {c}"));
}

#[test]
fn call_nest_over_limit_is_nesting_too_deep() {
    let c = (MAX_DEPTH - 1) / 2 + 1;
    assert_nesting_too_deep(&call_nest_src(c), &format!("lời gọi lồng, C = {c}"));
}

#[test]
fn expected_error_is_u0102() {
    match parse("model X {\n}\n") {
        Ok(p) => panic!("nguồn phải bị từ chối, nhận {p:?}"),
        Err(e) => {
            assert!(
                matches!(e.kind, ParseErrorKind::Expected { .. }),
                "nhận {:?}",
                e.kind
            );
            assert_eq!(e.code().to_string(), "U-0102");
        }
    }
}

// ---------------------------------------------------------------------------
// (m) Repeat, stop, sequence, after, input, output là Stmt::Field trong train và infer
// ---------------------------------------------------------------------------

#[test]
fn train_keyword_lines_are_fields() {
    let src = "train m on d {\n  repeat: 3\n  stop: 1\n  sequence: 2\n  after: 4\n  input: 5\n  output: 6\n}\n";
    let want = train(
        "m",
        "d",
        vec![
            Stmt::Field(vf("repeat", int(3))),
            Stmt::Field(vf("stop", int(1))),
            Stmt::Field(vf("sequence", int(2))),
            Stmt::Field(vf("after", int(4))),
            Stmt::Field(vf("input", int(5))),
            Stmt::Field(vf("output", int(6))),
        ],
    );
    assert_eq!(parse_stripped(src), want);
}

#[test]
fn infer_repeat_line_is_field() {
    let want = infer("m", vec![Stmt::Field(vf("repeat", int(3)))]);
    assert_eq!(parse_stripped("infer m {\n  repeat: 3\n}\n"), want);
}

// ---------------------------------------------------------------------------
// (r) Biểu thức số học, ngoặc nhóm, Neg, tên dtype dành riêng
// ---------------------------------------------------------------------------

fn field_expr(e: Expr) -> Program {
    dataset("d", vec![vf("x", e)])
}

#[test]
fn r11r_add_is_left_associative() {
    let got = parse_stripped("dataset d {\n  x: a + b - c\n}\n");
    let want = field_expr(bin_expr(
        BinOp::Sub,
        bin_expr(BinOp::Add, nm("a"), nm("b")),
        nm("c"),
    ));
    assert_eq!(got, want);
}

#[test]
fn r11r_mul_binds_tighter_than_add() {
    let got = parse_stripped("dataset d {\n  x: a + b * c / d\n}\n");
    let want = field_expr(bin_expr(
        BinOp::Add,
        nm("a"),
        bin_expr(BinOp::Div, bin_expr(BinOp::Mul, nm("b"), nm("c")), nm("d")),
    ));
    assert_eq!(got, want);
}

#[test]
fn r11r_comparison_wraps_sum() {
    let got = parse_stripped("dataset d {\n  x: a + 1 == b * 2\n}\n");
    let want = field_expr(bin_expr(
        BinOp::Eq,
        bin_expr(BinOp::Add, nm("a"), int(1)),
        bin_expr(BinOp::Mul, nm("b"), int(2)),
    ));
    assert_eq!(got, want);
}

#[test]
fn r11r_unary_minus_and_neg_int_max() {
    assert_eq!(
        parse_stripped("dataset d {\n  x: -1\n}\n"),
        field_expr(neg(int(1)))
    );
    assert_eq!(
        parse_stripped("dataset d {\n  x: -9223372036854775808\n}\n"),
        field_expr(neg(int(9223372036854775808)))
    );
    assert_eq!(
        parse_stripped("dataset d {\n  x: --x\n}\n"),
        field_expr(neg(neg(nm("x"))))
    );
}

#[test]
fn r11r_grouping_changes_tree_and_has_no_paren_node() {
    let got = parse_stripped("dataset d {\n  x: (a + b) * c\n}\n");
    let want = field_expr(bin_expr(
        BinOp::Mul,
        bin_expr(BinOp::Add, nm("a"), nm("b")),
        nm("c"),
    ));
    assert_eq!(got, want);
    assert_eq!(
        parse_stripped("dataset d {\n  x: (a)\n}\n"),
        field_expr(nm("a"))
    );
}

#[test]
fn r11r_group_span_covers_parentheses() {
    let src = "dataset d {\n  x: (a + b) * c\n}\n";
    let p = parse(src).expect("phải parse Ok");
    let Item::Dataset(d) = &p.items[0] else {
        panic!("cần dataset")
    };
    let value = d.fields[0].value.as_ref().expect("cần giá trị");
    let ExprKind::Binary {
        op: BinOp::Mul,
        lhs,
        ..
    } = &value.kind
    else {
        panic!("cần Mul ở gốc")
    };
    assert_eq!(&src[lhs.span.start..lhs.span.end], "(a + b)");
}

#[test]
fn r11r_keep_binds_to_postfix_only() {
    // `keep a + b` là `(keep a) + b`.
    assert_eq!(
        parse_stripped("dataset d {\n  x: keep a + b\n}\n"),
        field_expr(bin_expr(BinOp::Add, keep(nm("a")), nm("b")))
    );
    // `keep -x` là lỗi; viết `keep (-x)`.
    let _ = expected_parts("dataset d {\n  x: keep -a\n}\n");
    assert_eq!(
        parse_stripped("dataset d {\n  x: keep (-a)\n}\n"),
        field_expr(keep(neg(nm("a"))))
    );
}

#[test]
fn r11r_dtype_name_in_expression_is_rejected() {
    // Vị trí biểu thức: toán hạng, trong ngoặc, toán hạng của keep.
    // (`x: f32` là khai báo kiểu hợp lệ, không nằm ở ca này.)
    let _ = expected_parts("dataset d {\n  x: a + bool\n}\n");
    let _ = expected_parts("dataset d {\n  x: (f32)\n}\n");
    let _ = expected_parts("dataset d {\n  x: keep f32\n}\n");
    let _ = expected_parts("dataset d {\n  x: -f32\n}\n");
}

#[test]
fn r11r_dtype_name_in_name_positions_is_rejected() {
    // Mọi vị trí tên: field, dataset, model, port, sequence, chiều.
    let _ = expected_parts("dataset d {\n  f32: 1\n}\n");
    let _ = expected_parts("dataset f32 {\n  x: 1\n}\n");
    let _ = expected_parts("train f32 on d {\n}\n");
    let _ = expected_parts("infer m {\n  input f32: i64[]\n}\n");
    let _ = expected_parts("infer m {\n  sequence f32 from p {\n  }\n}\n");
    let _ = expected_parts("dataset d {\n  x: f32[f64]\n}\n");
}

#[test]
fn r11r_chained_comparison_is_rejected() {
    let _ = expected_parts("dataset d {\n  x: a == b == c\n}\n");
}

#[test]
fn r11r_newline_does_not_join_continuation() {
    // Dòng mới bắt đầu bằng `-` là câu mới: `x: a` xong, `-b` không tiếp nối.
    let _ = expected_parts("dataset d {\n  x: a\n  -b\n}\n");
}

fn plus_chain_src(ops: usize) -> String {
    format!("dataset d {{\n  x: a{}\n}}\n", " + a".repeat(ops))
}

fn unary_chain_src(minuses: usize) -> String {
    format!("dataset d {{\n  x: {}a\n}}\n", "-".repeat(minuses))
}

fn paren_nest_src(levels: usize) -> String {
    format!(
        "dataset d {{\n  x: {}a{}\n}}\n",
        "(".repeat(levels),
        ")".repeat(levels)
    )
}

// Ca độ sâu: biểu thức đặt làm giá trị field trong `dataset d { x: ... }`;
// N tầng qua, N + 1 tầng ra U-0101. Cách đếm thực tế của parser:
// - chuỗi `+`: nền 0 (field value không qua `block`); chính `expr` giữ 1 mức
//   trong lúc parse chuỗi, mỗi toán tử thêm 1 mức tới hết chuỗi → tối đa
//   MAX_DEPTH - 1 toán tử qua, MAX_DEPTH toán tử thì lỗi.
// - chuỗi `-` một ngôi: nền 1 (chính `expr`), mỗi `-` thêm 1 mức đè nhau →
//   tối đa MAX_DEPTH - 1 dấu qua, MAX_DEPTH dấu thì lỗi.
// - ngoặc lồng: mỗi ngoặc đúng 1 mức; nền của field value là 1 mức
//   `expr` ngoài cùng, nên tối đa MAX_DEPTH - 1 ngoặc qua, MAX_DEPTH ngoặc lỗi.
#[test]
fn r11r_plus_chain_at_limit_parses() {
    assert_parses(&plus_chain_src(MAX_DEPTH - 1), "chuỗi +, tại giới hạn");
}

#[test]
fn r11r_plus_chain_over_limit_is_nesting_too_deep() {
    assert_nesting_too_deep(&plus_chain_src(MAX_DEPTH), "chuỗi +, quá giới hạn");
}

#[test]
fn r11r_unary_chain_at_limit_parses() {
    assert_parses(&unary_chain_src(MAX_DEPTH - 1), "chuỗi -, tại giới hạn");
}

#[test]
fn r11r_unary_chain_over_limit_is_nesting_too_deep() {
    assert_nesting_too_deep(&unary_chain_src(MAX_DEPTH), "chuỗi -, quá giới hạn");
}

#[test]
fn r11r_paren_nest_at_limit_parses() {
    assert_parses(&paren_nest_src(MAX_DEPTH - 1), "ngoặc lồng, tại giới hạn");
}

#[test]
fn r11r_paren_nest_over_limit_is_nesting_too_deep() {
    assert_nesting_too_deep(&paren_nest_src(MAX_DEPTH), "ngoặc lồng, quá giới hạn");
}

#[test]
fn r11r_cast_dtype_target_parses_but_dtype_elsewhere_is_rejected() {
    // Chỉ đích thứ hai của cast nhận token dtype (thành Name cho typeck).
    assert_parses("dataset d {\n  x: cast(a, bf16)\n}\n", "cast đích dtype");
    let _ = expected_parts("dataset d {\n  x: foo(a, bf16)\n}\n");
    let _ = expected_parts("dataset d {\n  x: a + bf16\n}\n");
}

// ---------------------------------------------------------------------------
// (n) topk pair-dest `(a, b) = ...`: commit tại dấu phẩy, chưa commit thì
// khôi phục checkpoint và giữ nguyên đường cũ; lỗi sau commit lan truyền.
// ---------------------------------------------------------------------------

#[test]
fn topk_pair_dest_parses_with_targets_value_and_span() {
    let src = "train m on d {\n  (a, b) = topk(x, 2)\n}\n";
    let want = train(
        "m",
        "d",
        vec![assign_pair(
            ["a", "b"],
            call(nm("topk"), vec![nm("x"), int(2)]),
        )],
    );
    assert_eq!(parse_stripped(src), want);

    // Span cơ bản (không strip): từ `(` của pair-dest tới hết lời gọi topk.
    let program = parse(src).expect("pair-dest phải parse Ok");
    let Item::Train(t) = &program.items[0] else {
        panic!("cần train");
    };
    let Stmt::AssignPair { targets, span, .. } = &t.body[0] else {
        panic!("cần AssignPair, nhận {:?}", t.body[0]);
    };
    assert_eq!(span.start, src.find("(a, b)").expect("có `(a, b)`"));
    assert_eq!(
        span.end,
        src.find("topk(x, 2)").expect("có lời gọi topk") + "topk(x, 2)".len()
    );
    assert_eq!(targets.len(), 2);
    assert_eq!(targets[0].name, "a");
    assert_eq!(
        targets[0].span.start,
        src.find("(a, b)").expect("có `(a, b)`") + 1
    );
    assert_eq!(targets[1].name, "b");
}

#[test]
fn topk_pair_dest_single_paren_stays_plain_assign() {
    // `(a) = x`: không thấy phẩy sau tên đầu nên checkpoint được khôi phục;
    // đích vẫn là biểu thức tên trong ngoặc của đường Assign cũ.
    let src = "train m on d {\n  (a) = x\n}\n";
    assert_eq!(
        parse_stripped(src),
        train("m", "d", vec![assign(nm("a"), nm("x"))])
    );
}

#[test]
fn topk_pair_dest_parenthesized_expr_is_not_swallowed() {
    // Biểu thức ngoặc thường, kể cả trong phép gán một đích, không đổi.
    let src = "train m on d {\n  c = (a + b) * d\n  (a + b) * e\n}\n";
    let want = train(
        "m",
        "d",
        vec![
            assign(
                nm("c"),
                bin_expr(BinOp::Mul, bin_expr(BinOp::Add, nm("a"), nm("b")), nm("d")),
            ),
            expr_stmt(bin_expr(
                BinOp::Mul,
                bin_expr(BinOp::Add, nm("a"), nm("b")),
                nm("e"),
            )),
        ],
    );
    assert_eq!(parse_stripped(src), want);
}

#[test]
fn topk_pair_dest_committed_errors_propagate() {
    // Đã thấy phẩy (đã commit): thiếu tên thứ hai, thừa đích thứ ba và
    // thiếu `=` đều là lỗi thật, không fallback đường cũ.
    let _ = expected_parts("train m on d {\n  (a, ) = topk(x, 2)\n}\n");
    let _ = expected_parts("train m on d {\n  (a, b, c) = topk(x, 2)\n}\n");
    let _ = expected_parts("train m on d {\n  (a, b)\n}\n");
}

#[test]
fn topk_pair_dest_inside_repeat_block_parses() {
    let src = "train m on d {\n  repeat 2 times {\n    (a, b) = topk(x, 2)\n  }\n}\n";
    let want = train(
        "m",
        "d",
        vec![repeat_stmt(
            int(2),
            vec![assign_pair(
                ["a", "b"],
                call(nm("topk"), vec![nm("x"), int(2)]),
            )],
        )],
    );
    assert_eq!(parse_stripped(src), want);
}

fn pair_dest_deep_src(k: usize) -> String {
    format!(
        "train m on d {{\n{}(a, b) = x\n{}",
        "repeat 1 times {\n".repeat(k),
        "}\n".repeat(k + 1)
    )
}

// Độ sâu pair-dest: nền train = 1 mức, mỗi repeat = 1 mức; ngoặc pair-dest
// đúng một mức như `atom` và thả sau `)` (nên giá trị `x` chỉ cộng mức
// `expr` của chính nó, không cộng dồn ngoặc). K = MAX_DEPTH - 2 repeat nên
// qua (đỉnh chạm 64), K = MAX_DEPTH - 1 thì `enter` của ngoặc chạm trần
// và đường cũ cũng báo NestingTooDeep như cũ.
#[test]
fn topk_pair_dest_depth_at_limit_parses() {
    let k = MAX_DEPTH - 2;
    assert_parses(
        &pair_dest_deep_src(k),
        &format!("pair-dest trong repeat lồng, K = {k}"),
    );
}

#[test]
fn topk_pair_dest_depth_over_limit_is_nesting_too_deep() {
    let k = MAX_DEPTH - 1;
    assert_nesting_too_deep(
        &pair_dest_deep_src(k),
        &format!("pair-dest trong repeat lồng, K = {k}"),
    );
}

// ---------------------------------------------------------------------------
// (r2) `@` là BinOp::MatMul, cùng bậc với `*` và `/`, kết hợp trái.
// ---------------------------------------------------------------------------

// `c = a @ b` trong khối train là Assign với BinOp::MatMul.
#[test]
fn r2_2_at_assignment_is_matmul() {
    let src = "train TinyLM on Corpus {\n  c = a @ b\n}\n";
    let want = train(
        "TinyLM",
        "Corpus",
        vec![assign(nm("c"), bin_expr(BinOp::MatMul, nm("a"), nm("b")))],
    );
    assert_eq!(parse_stripped(src), want);
}

// `a + b @ c` là `a + (b @ c)`: @ gắn chặt hơn +.
#[test]
fn r2_2_at_binds_tighter_than_add() {
    assert_eq!(
        parse_stripped("dataset d {\n  x: a + b @ c\n}\n"),
        field_expr(bin_expr(
            BinOp::Add,
            nm("a"),
            bin_expr(BinOp::MatMul, nm("b"), nm("c")),
        ))
    );
}

// `a @ b * c` là `(a @ b) * c`: cùng bậc với *, kết hợp trái.
#[test]
fn r2_2_at_and_mul_same_level_left_assoc() {
    assert_eq!(
        parse_stripped("dataset d {\n  x: a @ b * c\n}\n"),
        field_expr(bin_expr(
            BinOp::Mul,
            bin_expr(BinOp::MatMul, nm("a"), nm("b")),
            nm("c"),
        ))
    );
}

// `a @ b @ c` là `(a @ b) @ c`: kết hợp trái.
#[test]
fn r2_2_at_chain_is_left_associative() {
    assert_eq!(
        parse_stripped("dataset d {\n  x: a @ b @ c\n}\n"),
        field_expr(bin_expr(
            BinOp::MatMul,
            bin_expr(BinOp::MatMul, nm("a"), nm("b")),
            nm("c"),
        ))
    );
}

// ---------------------------------------------------------------------------
// (s) Item memory, enum, optimizer; từ khóa theo ngữ cảnh; lỗi có span
// ---------------------------------------------------------------------------

/// Field của item `memory` hoặc `optimizer` (payload đặt tên `fields`).
fn decl_fields(item: &Item) -> &[DeclField] {
    match item {
        Item::Memory(m) => m.fields.as_slice(),
        Item::Optimizer(o) => o.fields.as_slice(),
        _ => panic!("cần Item::Memory hoặc Item::Optimizer"),
    }
}

/// Field có tên `name`; thiếu thì panic.
fn decl_field<'a>(fields: &'a [DeclField], name: &str) -> &'a DeclField {
    match fields.iter().find(|f| f.name.name == name) {
        Some(f) => f,
        None => panic!("thiếu field {name}"),
    }
}

/// Biểu thức mặc định của field (không kèm span).
fn default_kind(f: &DeclField) -> Option<&ExprKind> {
    f.default.as_ref().map(|e| &e.kind)
}

/// Nhãn của `DeclType`: `Enum` kèm tên enum; các kiểu khác là một từ.
fn ty_label(ty: &DeclType) -> String {
    match ty {
        DeclType::DType { .. } => "DType".to_string(),
        DeclType::Bytes { .. } => "Bytes".to_string(),
        DeclType::U32 { .. } => "U32".to_string(),
        DeclType::Str { .. } => "Str".to_string(),
        DeclType::Enum(name) => format!("Enum({})", name.name),
    }
}

/// Nhãn loại item cấp cao nhất.
fn item_kind(item: &Item) -> &'static str {
    match item {
        Item::Dataset(_) => "dataset",
        Item::Memory { .. } => "memory",
        Item::Enum { .. } => "enum",
        Item::Optimizer { .. } => "optimizer",
        Item::Train(_) => "train",
        Item::Infer(_) => "infer",
    }
}

/// Các khối enum, memory và optimizer mẫu, chép nguyên văn kèm chú thích.
const SPEC_M2_4: &str = r#"enum OverBudget {
    fail                                       // báo R-0110 lúc biên dịch; không sinh chương trình
}
enum Admission {
    reserve_max                                // giữ chỗ đủ trang cho độ dài tối đa của sequence ngay khi nhận
    on_demand                                  // chỉ cấp trang khi cần; có thể hết trang giữa chừng
}
enum PagedFull {
    fail_sequence                              // chỉ dừng sequence không xin được trang, báo R-0121
}
memory TrainMemory {                           // Đề xuất: từ khóa memory khai báo một cấu hình bộ nhớ
    budget: bytes                              // bắt buộc; không có mặc định
    on_over_budget: OverBudget = OverBudget.fail
    alignment: bytes = 256 B                   // Đề xuất: căn lề mọi tensor theo 256 byte
    debug_poison: bool = false                 // true: ghi NaN vào vùng step sau mỗi bước, chỉ để debug
}

memory InferMemory {
    budget: bytes                              // bắt buộc: tổng mọi vùng
    paged_budget: bytes                        // bắt buộc: phần dành cho trang, nằm trong budget
    max_sequences: u32                         // bắt buộc: số request chạy cùng lúc
    page_tokens: u32 = 16                      // số token mỗi trang
    admission: Admission = Admission.reserve_max
    on_paged_full: PagedFull = PagedFull.fail_sequence
    on_over_budget: OverBudget = OverBudget.fail
    alignment: bytes = 256 B
    debug_poison: bool = false                 // true: ghi NaN vào trang khi trả về
}
optimizer Adam {
    lr: f32 = 0.001
    state m: like param = 0.0                  // Đề xuất: mỗi tham số có một m cùng shape, cùng dtype, khởi tạo 0
    state v: like param = 0.0                  // planner cộng 2 lần kích thước weights vào vùng session
}
"#;

#[test]
fn spec_m2_4_blocks_parse_verbatim() {
    let p = parse(SPEC_M2_4).expect("khối phải parse Ok");
    let kinds: Vec<&str> = p.items.iter().map(item_kind).collect();
    assert_eq!(
        kinds,
        ["enum", "enum", "enum", "memory", "memory", "optimizer"]
    );
    let Item::Memory(train) = &p.items[3] else {
        panic!("cần Item::Memory cho TrainMemory");
    };
    assert_eq!(train.name.name, "TrainMemory");
    assert_eq!(train.fields.len(), 4);
    let Item::Memory(infer) = &p.items[4] else {
        panic!("cần Item::Memory cho InferMemory");
    };
    assert_eq!(infer.fields.len(), 9);
    let Item::Optimizer(adam) = &p.items[5] else {
        panic!("cần Item::Optimizer cho Adam");
    };
    assert_eq!(adam.fields.len(), 1);
    assert_eq!(adam.states.len(), 2);
}

#[test]
fn memory_fields_cover_every_decl_type() {
    let src = concat!(
        "memory M {\n",
        "    a: f32\n",
        "    b: bool\n",
        "    c: bytes\n",
        "    d: u32\n",
        "    e: str\n",
        "    f: OverBudget\n",
        "}\n",
    );
    let p = parse(src).expect("parse Ok");
    let fields = decl_fields(&p.items[0]);
    let labels: Vec<String> = fields.iter().map(|f| ty_label(&f.ty)).collect();
    assert_eq!(
        labels,
        ["DType", "DType", "Bytes", "U32", "Str", "Enum(OverBudget)"]
    );
}

#[test]
fn memory_field_default_is_present_only_when_written() {
    let src = concat!(
        "memory M {\n",
        "    budget: bytes\n",
        "    alignment: bytes = 256 B\n",
        "    page_tokens: u32 = 16\n",
        "    max_sequences: u32\n",
        "}\n",
    );
    let p = parse(src).expect("parse Ok");
    let fields = decl_fields(&p.items[0]);
    assert!(default_kind(decl_field(fields, "budget")).is_none());
    assert!(default_kind(decl_field(fields, "max_sequences")).is_none());
    assert!(matches!(
        default_kind(decl_field(fields, "page_tokens")),
        Some(ExprKind::Int(16))
    ));
    let align = default_kind(decl_field(fields, "alignment"));
    assert!(
        matches!(
            align,
            Some(ExprKind::Quantity { value, unit })
                if unit.name == "B" && matches!(value.kind, ExprKind::Int(256))
        ),
        "alignment: {align:?}"
    );
}

#[test]
fn decl_field_span_points_at_its_own_line() {
    let src = "memory M {\n    budget: bytes\n    alignment: bytes = 256 B\n}\n";
    let p = parse(src).expect("parse Ok");
    let fields = decl_fields(&p.items[0]);
    assert_eq!(decl_field(fields, "budget").span.line, 2);
    assert_eq!(decl_field(fields, "alignment").span.line, 3);
}

#[test]
fn enum_item_has_name_and_members_in_source_order() {
    let src = "enum Admission {\n    reserve_max\n    on_demand\n}\n";
    let p = parse(src).expect("parse Ok");
    let Item::Enum(e) = &p.items[0] else {
        panic!("cần Item::Enum");
    };
    assert_eq!(e.name.name, "Admission");
    let members: Vec<&str> = e.members.iter().map(|m| m.name.as_str()).collect();
    assert_eq!(members, ["reserve_max", "on_demand"]);
}

#[test]
fn optimizer_item_has_fields_then_states_with_optional_init() {
    let src = concat!(
        "optimizer Adam {\n",
        "    lr: f32 = 0.001\n",
        "    state m: like param = 0.0\n",
        "    state v: like param\n",
        "}\n",
    );
    let p = parse(src).expect("parse Ok");
    let Item::Optimizer(o) = &p.items[0] else {
        panic!("cần Item::Optimizer");
    };
    assert_eq!(o.name.name, "Adam");
    assert_eq!(o.fields.len(), 1);
    assert!(matches!(
        default_kind(decl_field(&o.fields, "lr")),
        Some(ExprKind::Float(v)) if *v == 0.001
    ));
    assert_eq!(o.states.len(), 2);
    assert_eq!(o.states[0].name.name, "m");
    assert!(o.states[0].init.is_some());
    assert_eq!(o.states[1].name.name, "v");
    assert!(o.states[1].init.is_none());
}

#[test]
fn new_items_sit_beside_existing_items_in_source_order() {
    let src = concat!(
        "dataset Corpus {\n",
        "    source: \"a\"\n",
        "}\n",
        "\n",
        "memory M {\n",
        "    budget: bytes\n",
        "}\n",
        "\n",
        "enum E {\n",
        "    x\n",
        "}\n",
        "\n",
        "optimizer O {\n",
        "    lr: f32 = 0.1\n",
        "}\n",
        "\n",
        "train m on Corpus {\n",
        "    can_fail: true\n",
        "}\n",
    );
    let p = parse(src).expect("parse Ok");
    let kinds: Vec<&str> = p.items.iter().map(item_kind).collect();
    assert_eq!(kinds, ["dataset", "memory", "enum", "optimizer", "train"]);
}

#[test]
fn memory_is_a_plain_field_name_inside_train_block() {
    let src = "train m on d {\n    memory: TrainMemory {\n        budget: 4 GiB\n    }\n}\n";
    let want = train(
        "m",
        "d",
        vec![Stmt::Field(vf(
            "memory",
            struct_lit("TrainMemory", vec![vf("budget", qty(4, "GiB"))]),
        ))],
    );
    assert_eq!(parse_stripped(src), want);
}

#[test]
fn top_level_memory_item_and_memory_field_coexist() {
    let src = concat!(
        "memory M {\n",
        "    budget: bytes\n",
        "}\n",
        "\n",
        "train m on d {\n",
        "    memory: M {\n",
        "        budget: 4 GiB\n",
        "    }\n",
        "}\n",
    );
    let mut p = parse(src).expect("parse Ok");
    assert_eq!(p.items.len(), 2);
    assert_eq!(item_kind(&p.items[0]), "memory");
    let Item::Train(t) = &mut p.items[1] else {
        panic!("cần Item::Train");
    };
    strip_body(&mut t.body);
    let want = vec![Stmt::Field(vf(
        "memory",
        struct_lit("M", vec![vf("budget", qty(4, "GiB"))]),
    ))];
    assert_eq!(t.body, want);
}

#[test]
fn state_param_like_enum_are_tensor_names_in_train_block() {
    let src = concat!(
        "train m on d {\n",
        "    state: f32[2]\n",
        "    param: f32[2]\n",
        "    like = param\n",
        "    enum = state\n",
        "}\n",
    );
    let want = train(
        "m",
        "d",
        vec![
            Stmt::Field(tf("state", texpr("f32", Some(vec![fixed(2)])))),
            Stmt::Field(tf("param", texpr("f32", Some(vec![fixed(2)])))),
            assign(nm("like"), nm("param")),
            assign(nm("enum"), nm("state")),
        ],
    );
    assert_eq!(parse_stripped(src), want);
}

#[test]
fn contextual_keywords_are_plain_field_names_in_dataset() {
    let src = concat!(
        "dataset Corpus {\n",
        "    memory: \"a\"\n",
        "    state: \"b\"\n",
        "    param: \"c\"\n",
        "    like: \"d\"\n",
        "    enum: \"e\"\n",
        "}\n",
    );
    let want = dataset(
        "Corpus",
        vec![
            vf("memory", text("a")),
            vf("state", text("b")),
            vf("param", text("c")),
            vf("like", text("d")),
            vf("enum", text("e")),
        ],
    );
    assert_eq!(parse_stripped(src), want);
}

#[test]
fn state_name_in_infer_expression_is_plain_name() {
    let src = "infer m {\n    state: f32[2]\n    y = state\n}\n";
    let want = infer(
        "m",
        vec![
            Stmt::Field(tf("state", texpr("f32", Some(vec![fixed(2)])))),
            assign(nm("y"), nm("state")),
        ],
    );
    assert_eq!(parse_stripped(src), want);
}

#[test]
fn syntax_error_in_memory_field_points_at_offending_token() {
    let err = parse("memory M {\n    budget bytes\n}\n").expect_err("phải lỗi");
    assert!(
        matches!(err.kind, ParseErrorKind::Expected { .. }),
        "nhận {:?}",
        err.kind
    );
    assert_eq!(err.span.line, 2);
    assert_eq!(err.span.col, 12);
}

#[test]
fn field_without_type_after_colon_is_syntax_error() {
    let err = parse("memory M {\n    budget:\n}\n").expect_err("phải lỗi");
    assert!(
        matches!(err.kind, ParseErrorKind::Expected { .. }),
        "nhận {:?}",
        err.kind
    );
    assert_eq!(err.span.line, 3);
    assert_eq!(err.span.col, 1);
}

#[test]
fn default_without_expression_is_syntax_error() {
    let err = parse("memory M {\n    budget: bytes =\n}\n").expect_err("phải lỗi");
    assert!(
        matches!(err.kind, ParseErrorKind::Expected { .. }),
        "nhận {:?}",
        err.kind
    );
    assert_eq!(err.span.line, 3);
    assert_eq!(err.span.col, 1);
}

#[test]
fn state_decl_without_like_is_syntax_error_at_param() {
    let err = parse("optimizer O {\n    state m: param\n}\n").expect_err("phải lỗi");
    assert!(
        matches!(err.kind, ParseErrorKind::Expected { .. }),
        "nhận {:?}",
        err.kind
    );
    assert_eq!(err.span.line, 2);
    assert_eq!(err.span.col, 14);
}

// ---------------------------------------------------------------------------
// (t) Chiều cao cây biểu thức, MAX_EXPR_HEIGHT = 256; vượt thì ExprTooDeep, mã U-0101.
// Một tên cao 1; mỗi toán tử hai ngôi cộng 1 vào nhánh cao hơn; ngoặc không cộng.
// ---------------------------------------------------------------------------

/// Từ trong ra ngoài: nhóm i là `(<bên trong>)` theo sau bởi `ops[i]` lần ` + a`;
/// nhóm trong cùng bắt đầu bằng `a` không ngoặc. Tổng toán tử S thì cây cao S + 1.
fn grouped_sum(ops: &[usize]) -> String {
    let mut s = String::from("a");
    for (i, &n) in ops.iter().enumerate() {
        if i > 0 {
            s = format!("({s})");
        }
        for _ in 0..n {
            s.push_str(" + a");
        }
    }
    s
}

fn expr_field_src(expr: &str) -> String {
    format!("dataset d {{\n  x: {expr}\n}}\n")
}

/// Phải lỗi ExprTooDeep { limit: 256 }, mã U-0101.
fn assert_expr_too_deep(src: &str, label: &str) {
    let (src, label) = (src.to_owned(), label.to_owned());
    on_fixed_stack(move || match parse(&src) {
        Ok(p) => panic!("{label}: phải lỗi ExprTooDeep, nhận {p:?}"),
        Err(e) => {
            assert!(
                matches!(e.kind, ParseErrorKind::ExprTooDeep { limit: 256 }),
                "{label}: nhận {:?}",
                e.kind
            );
            assert_eq!(e.code().to_string(), "U-0101", "{label}");
        }
    });
}

/// Phải lỗi, mã U-0101; chấp nhận ExprTooDeep hoặc NestingTooDeep (cùng mã U-0101).
fn assert_u0101_error(src: &str, label: &str) {
    let (src, label) = (src.to_owned(), label.to_owned());
    on_fixed_stack(move || match parse(&src) {
        Ok(p) => panic!("{label}: phải lỗi, nhận {p:?}"),
        Err(e) => {
            assert!(
                matches!(e.kind, ParseErrorKind::ExprTooDeep { limit: 256 })
                    || matches!(e.kind, ParseErrorKind::NestingTooDeep { limit } if limit == MAX_DEPTH),
                "{label}: nhận {:?}",
                e.kind
            );
            assert_eq!(e.code().to_string(), "U-0101", "{label}");
        }
    });
}

#[test]
fn m1_max_expr_height_is_256() {
    assert_eq!(mll_core::parser::MAX_EXPR_HEIGHT, 256);
}

// Cao đúng 256 (S = 255): parse được.
#[test]
fn m1_grouped_sum_at_height_256_parses() {
    let src = expr_field_src(&grouped_sum(&[51, 51, 51, 51, 51]));
    assert_parses(&src, "nhóm [51,51,51,51,51], cao 256");
}

// Cao 257 (S = 256, nhóm ngoài cùng là 52): ExprTooDeep { limit: 256 }, mã U-0101.
#[test]
fn m1_grouped_sum_at_height_257_is_expr_too_deep() {
    let src = expr_field_src(&grouped_sum(&[51, 51, 51, 51, 52]));
    assert_expr_too_deep(&src, "nhóm [51,51,51,51,52], cao 257");
}

// Thông điệp của lỗi cao: chứa 256 và "several assignments".
#[test]
fn m1_expr_too_deep_message_mentions_limit() {
    let src = expr_field_src(&grouped_sum(&[51, 51, 51, 51, 52]));
    let err = parse(&src).expect_err("cao 257 phải lỗi");
    assert!(
        matches!(err.kind, ParseErrorKind::ExprTooDeep { limit: 256 }),
        "nhận {:?}",
        err.kind
    );
    let msg = err.kind.to_string();
    assert!(msg.contains("256"), "thông điệp = {msg:?}");
    assert!(msg.contains("several assignments"), "thông điệp = {msg:?}");
}

// 54 nhóm (nhóm j từ ngoài có 61 - j toán tử, nhóm trong cùng 7 toán tử):
// lỗi U-0101, không tràn stack (chạy trên stack cố định 2 MiB).
#[test]
fn m1_fifty_four_groups_is_u0101_without_stack_overflow() {
    // ops từ trong ra ngoài: j = 54 (trong cùng) → 7, ..., j = 1 (ngoài cùng) → 60.
    let ops: Vec<usize> = (1..=54).rev().map(|j| 61 - j).collect();
    let src = expr_field_src(&grouped_sum(&ops));
    assert_u0101_error(&src, "54 nhóm");
}

// Lời gọi và ngoặc xen kẽ vẫn cộng chiều cao: silu( cao 256 ) là 257, lỗi.
#[test]
fn m1_call_wrapping_height_256_is_expr_too_deep() {
    let inner = grouped_sum(&[51, 51, 51, 51, 51]);
    let src = expr_field_src(&format!("silu({inner})"));
    assert_expr_too_deep(&src, "silu(nhóm [51,51,51,51,51]), cao 257");
}

// ---------------------------------------------------------------------------
// (u) Từ khóa ngữ cảnh after, repeat, sequence là tên đích gán trong train.
// ---------------------------------------------------------------------------

#[test]
fn l1_context_keywords_are_assign_targets_in_train() {
    let src = "train m on d {\n  after = a + a\n  repeat = a + a\n  sequence = a + a\n}\n";
    let sum = || bin_expr(BinOp::Add, nm("a"), nm("a"));
    let want = train(
        "m",
        "d",
        vec![
            assign(nm("after"), sum()),
            assign(nm("repeat"), sum()),
            assign(nm("sequence"), sum()),
        ],
    );
    assert_eq!(parse_stripped(src), want);
}

// Ba dạng khối vẫn parse như cũ: repeat N times, after update trong train; sequence trong infer.
#[test]
fn l1_block_forms_still_parse_beside_assign_keywords() {
    let src =
        "train m on d {\n  repeat 2 times {\n    c = a\n  }\n  after update {\n    d = b\n  }\n}\n";
    let want = train(
        "m",
        "d",
        vec![
            repeat_stmt(int(2), vec![assign(nm("c"), nm("a"))]),
            after_stmt("update", vec![assign(nm("d"), nm("b"))]),
        ],
    );
    assert_eq!(parse_stripped(src), want);
}

#[test]
fn l1_sequence_block_in_infer_still_parses() {
    let src = "infer m {\n  sequence s from p {\n    repeat 2 times {\n      stop when a == b\n    }\n  }\n}\n";
    let body = vec![repeat_stmt(
        int(2),
        vec![stop_when(eq_expr(nm("a"), nm("b")))],
    )];
    let want = infer("m", vec![seq_stmt("s", nm("p"), body)]);
    assert_eq!(parse_stripped(src), want);
}

// `keep` là tên thường khi không đứng đầu biểu thức: đích, toán hạng trái, đối số.
#[test]
fn l1_keep_is_plain_name_when_not_a_prefix_operator() {
    let src = "train m on d {\n  keep = a + a\n  b = keep + a\n  c = copy(keep)\n}\n";
    let want = train(
        "m",
        "d",
        vec![
            assign(nm("keep"), bin_expr(BinOp::Add, nm("a"), nm("a"))),
            assign(nm("b"), bin_expr(BinOp::Add, nm("keep"), nm("a"))),
            assign(nm("c"), call(nm("copy"), vec![nm("keep")])),
        ],
    );
    assert_eq!(parse_stripped(src), want);
}

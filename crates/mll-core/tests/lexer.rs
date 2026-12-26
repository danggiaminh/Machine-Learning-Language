//! Kiểm bộ tách từ `mll_core::lexer::lex`
//! và các mẫu cú pháp thật
//! (sao chép nguyên văn phần nội dung khối).
//!
//! Chỉ dùng API công khai: `lex`, `Token`, `TokenKind`, `Span`, `LexError`,
//! `LexErrorKind`. Kỳ vọng lấy từ đặc tả, không suy từ cài đặt. Không dùng sai số:
//! mọi so sánh là enum, chuỗi, số nguyên, f64 đúng bằng literal, hoặc `Span`.
//! Với lỗi chỉ so `kind`, vì đặc tả không quy định `span` của `LexError`.

use mll_core::lexer::{LexError, LexErrorKind, Span, Token, TokenKind, lex};

// ---------------------------------------------------------------------------
// Trợ giúp
// ---------------------------------------------------------------------------

fn lex_ok(src: &str) -> Vec<Token> {
    match lex(src) {
        Ok(tokens) => tokens,
        Err(err) => panic!("lex({:?}) phải thành công, nhưng lỗi: {:?}", src, err),
    }
}

fn lex_err(src: &str) -> LexError {
    match lex(src) {
        Ok(tokens) => panic!("lex({:?}) phải lỗi, nhưng thành công: {:?}", src, tokens),
        Err(err) => err,
    }
}

fn kinds_of(src: &str) -> Vec<TokenKind> {
    lex_ok(src).into_iter().map(|t| t.kind).collect()
}

fn err_kind(src: &str) -> LexErrorKind {
    lex_err(src).kind
}

fn ident(name: &str) -> TokenKind {
    TokenKind::Ident(name.to_string())
}

fn dtype(name: &str) -> TokenKind {
    TokenKind::Dtype(name.to_string())
}

fn str_lit(value: &str) -> TokenKind {
    TokenKind::Str(value.to_string())
}

fn assert_single_eof_at_end(ks: &[TokenKind], ctx: &str) {
    assert_eq!(
        ks.last(),
        Some(&TokenKind::Eof),
        "{}: phải kết thúc bằng Eof",
        ctx
    );
    let eof_count = ks.iter().filter(|k| **k == TokenKind::Eof).count();
    assert_eq!(eof_count, 1, "{}: phải có đúng một Eof", ctx);
}

// ---------------------------------------------------------------------------
// Mẫu thật: nội dung khối sao chép nguyên văn.
// ---------------------------------------------------------------------------

/// Dòng 266–271: khối dataset.
const DATASET_BLOCK: &str = r#"dataset Corpus {
    source: "data/corpus/train.tok"            // Đề xuất: file token id đã tách sẵn
    format: "tok"                              // Đề xuất
    input: i64[seq <= 512]                     // Đề xuất: chiều động có cận trên; mẫu dài hơn 512 báo D-0401, không cắt ngầm
    target: i64[seq <= 512]                    // token đích, cùng độ dài với input
}"#;

/// Dòng 266–284: khối dataset và khối train.
const DATASET_TRAIN_BLOCK: &str = r#"dataset Corpus {
    source: "data/corpus/train.tok"            // Đề xuất: file token id đã tách sẵn
    format: "tok"                              // Đề xuất
    input: i64[seq <= 512]                     // Đề xuất: chiều động có cận trên; mẫu dài hơn 512 báo D-0401, không cắt ngầm
    target: i64[seq <= 512]                    // token đích, cùng độ dài với input
}

train TinyLM on Corpus {
    optimizer: Adam { lr: 0.0003 }             // on_oom không ghi: lấy OomPolicy.fail của stdlib
    epochs: 1
    batch: 8
    memory: TrainMemory { budget: 4 GiB }      // các trường khác lấy mặc định ở spec core (2.4)
    can_fail: true                             // bắt buộc vì khối này giữ bộ nhớ (I-12)

    best_loss: f32[] = 1000.0                  // Đề xuất: f32[] là tensor 0 chiều; biến này ở vùng session
    after update {                             // Đề xuất: chạy sau pha update của mỗi bước
        best_loss = keep min(best_loss, step.loss)   // Đề xuất: step.loss là loss của bước hiện tại; min(...) nằm ở vùng step; keep chép 4 byte về session
    }
}"#;

/// Khối infer.
const INFER_BLOCK: &str = r#"infer TinyLM {
    input prompt: i64[seq <= 512]              // Đề xuất: chiều động có cận trên; dài hơn báo D-0401
    output tokens: i64[gen <= 1536]            // Đề xuất: sức chứa 1,536; append quá báo U-0304
    memory: InferMemory {
        budget: 768 MiB
        paged_budget: 512 MiB                  // 1,024 trang × 512 KiB
        max_sequences: 8
    }                                          // page_tokens, admission, on_paged_full: lấy mặc định ở 2.4
    can_fail: true

    sequence s from prompt {                   // Đề xuất: vào khối thì admit rồi prefill; ra khối thì release
        repeat 1536 times {                    // Đề xuất: vòng lặp có cận cố định
            next: i64[] = TinyLM.next_token(s) // Đề xuất: decode một token; next ở vùng step; K, V mới ghi vào trang của s
            tokens.append(keep next)           // keep chép 8 byte từ step sang request
            stop when next == TinyLM.eos       // Đề xuất: thoát vòng lặp, vẫn đi qua release
        }
    }                                          // release chạy ở đây với mọi lối ra, kể cả khi có lỗi
}"#;

/// Dòng 150–167: hai khối memory.
const MEMORY_BLOCK: &str = r#"memory TrainMemory {                           // Đề xuất: từ khóa memory khai báo một cấu hình bộ nhớ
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
}"#;

// ---------------------------------------------------------------------------
// Ca a: từ khóa và định danh
// ---------------------------------------------------------------------------

#[test]
fn a_train_line_is_idents_then_eof() {
    // Từ khóa không có kiểu riêng: train, on đều là Ident.
    assert_eq!(
        kinds_of("train TinyLM on Corpus"),
        vec![
            ident("train"),
            ident("TinyLM"),
            ident("on"),
            ident("Corpus"),
            TokenKind::Eof,
        ]
    );
}

#[test]
fn a_every_keyword_is_plain_ident() {
    // Mọi từ dạng định danh phát Ident, kể cả các từ khóa.
    let words = [
        "train", "dataset", "memory", "keep", "on", "from", "true", "false", "infer", "sequence",
        "repeat", "times", "stop", "when", "after", "update",
    ];
    for word in words {
        assert_eq!(
            kinds_of(word),
            vec![ident(word), TokenKind::Eof],
            "từ {:?} phải phát Ident",
            word
        );
    }
}

#[test]
fn a_identifier_ascii_letters_digits_underscore() {
    // Định danh: [A-Za-z_][A-Za-z0-9_]*.
    assert_eq!(kinds_of("_"), vec![ident("_"), TokenKind::Eof]);
    assert_eq!(kinds_of("_x1"), vec![ident("_x1"), TokenKind::Eof]);
    assert_eq!(kinds_of("x_y2Z"), vec![ident("x_y2Z"), TokenKind::Eof]);
}

// ---------------------------------------------------------------------------
// Ca b: số nguyên và số thực
// ---------------------------------------------------------------------------

#[test]
fn b_int_512() {
    assert_eq!(kinds_of("512"), vec![TokenKind::Int(512), TokenKind::Eof]);
}

#[test]
fn b_float_0_0003() {
    assert_eq!(
        kinds_of("0.0003"),
        vec![TokenKind::Float(0.0003), TokenKind::Eof]
    );
}

#[test]
fn b_float_1000_0() {
    assert_eq!(
        kinds_of("1000.0"),
        vec![TokenKind::Float(1000.0), TokenKind::Eof]
    );
}

#[test]
fn b_int_then_ident_4_gib() {
    assert_eq!(
        kinds_of("4 GiB"),
        vec![TokenKind::Int(4), ident("GiB"), TokenKind::Eof]
    );
}

#[test]
fn b_digits_then_dot_without_digit_is_int_then_dot() {
    assert_eq!(
        kinds_of("1."),
        vec![TokenKind::Int(1), TokenKind::Dot, TokenKind::Eof]
    );
    assert_eq!(
        kinds_of("1.x"),
        vec![
            TokenKind::Int(1),
            TokenKind::Dot,
            ident("x"),
            TokenKind::Eof
        ]
    );
}

#[test]
fn b_int_u64_max() {
    assert_eq!(
        kinds_of("18446744073709551615"),
        vec![TokenKind::Int(u64::MAX), TokenKind::Eof]
    );
}

#[test]
fn b_int_above_u64_max_is_int_overflow() {
    assert_eq!(err_kind("18446744073709551616"), LexErrorKind::IntOverflow);
}

/// Số mũ: `e`/`E`, dấu tùy chọn, ít nhất một chữ số; kết quả luôn là số thực.
#[test]
fn b_exponent_literals_are_floats() {
    for (src, want) in [
        ("3e-4", 3e-4),
        ("1e5", 1e5),
        ("1E+5", 1e5),
        ("2.5e3", 2.5e3),
        ("0e9", 0.0),
        ("1e-0", 1.0),
    ] {
        assert_eq!(
            kinds_of(src),
            vec![TokenKind::Float(want), TokenKind::Eof],
            "{src}"
        );
    }
}

/// `e` không có chữ số theo sau không thuộc số đó.
#[test]
fn b_letter_without_exponent_digits_stays_an_identifier() {
    assert_eq!(
        kinds_of("1abc"),
        vec![TokenKind::Int(1), ident("abc"), TokenKind::Eof]
    );
    assert_eq!(
        kinds_of("1em"),
        vec![TokenKind::Int(1), ident("em"), TokenKind::Eof]
    );
    assert_eq!(
        kinds_of("1e-x"),
        vec![
            TokenKind::Int(1),
            ident("e"),
            TokenKind::Minus,
            ident("x"),
            TokenKind::Eof,
        ]
    );
}

/// Ngoài miền f64 vẫn là lỗi; chữ số của số mũ không tính là phần định trị.
#[test]
fn b_exponent_out_of_range() {
    assert_eq!(err_kind("1e400"), LexErrorKind::FloatOverflow);
    assert_eq!(err_kind("1e-400"), LexErrorKind::FloatUnderflow);
    assert_eq!(float_of("0.0e-400"), 0.0);
}

#[test]
fn b_float_chain_1_5_2() {
    // "1.5" là Float; ".2" còn lại: Dot rồi Int(2).
    assert_eq!(
        kinds_of("1.5.2"),
        vec![
            TokenKind::Float(1.5),
            TokenKind::Dot,
            TokenKind::Int(2),
            TokenKind::Eof,
        ]
    );
}

#[test]
fn b_float_needs_adjacent_digits_dot_digits() {
    // Float là [0-9]+ '.' [0-9]+ liền nhau; có khoảng trắng thì không phải Float.
    assert_eq!(
        kinds_of("1 .5"),
        vec![
            TokenKind::Int(1),
            TokenKind::Dot,
            TokenKind::Int(5),
            TokenKind::Eof,
        ]
    );
}

#[test]
fn b_float_finite_boundary_1e308() {
    // 10^308 < f64::MAX: kết quả hữu hạn, phải là Float.
    let src = format!("1{}.0", "0".repeat(308));
    assert_eq!(
        kinds_of(&src),
        vec![TokenKind::Float(1e308), TokenKind::Eof]
    );
}

#[test]
fn b_float_10_pow_309_is_float_overflow() {
    // 10^309 > f64::MAX: kết quả không hữu hạn. Token là Float nên lỗi là FloatOverflow.
    let src = format!("1{}.0", "0".repeat(309));
    assert_eq!(err_kind(&src), LexErrorKind::FloatOverflow);
}

#[test]
fn b_no_sign_in_number_minus_is_minus_token() {
    // '-' là token Minus riêng; không có literal âm.
    assert_eq!(
        kinds_of("-1"),
        vec![TokenKind::Minus, TokenKind::Int(1), TokenKind::Eof]
    );
}

// ---------------------------------------------------------------------------
// Ca c: chuỗi, không có escape
// ---------------------------------------------------------------------------

#[test]
fn c_path_string() {
    assert_eq!(
        kinds_of("\"data/corpus/train.tok\""),
        vec![str_lit("data/corpus/train.tok"), TokenKind::Eof]
    );
}

#[test]
fn c_backslash_kept_verbatim() {
    // Nguồn có đúng một dấu \ thật; nội dung giữ nguyên \.
    assert_eq!(kinds_of("\"a\\b\""), vec![str_lit("a\\b"), TokenKind::Eof]);
}

#[test]
fn c_backslash_before_quote_does_not_escape() {
    // Nguồn: "a\"  -> không escape, dấu " thứ hai đóng chuỗi; nội dung là a\ .
    assert_eq!(kinds_of("\"a\\\""), vec![str_lit("a\\"), TokenKind::Eof]);
}

#[test]
fn c_string_keeps_comment_marks_hash_and_unicode() {
    // Trong chuỗi, // và # không có ý nghĩa đặc biệt: mọi ký tự giữ nguyên.
    assert_eq!(
        kinds_of("\"http://x # @ tiếng Việt\""),
        vec![str_lit("http://x # @ tiếng Việt"), TokenKind::Eof]
    );
}

#[test]
fn c_empty_string() {
    assert_eq!(kinds_of("\"\""), vec![str_lit(""), TokenKind::Eof]);
}

#[test]
fn c_unterminated_at_end_of_source() {
    assert_eq!(err_kind("\"abc"), LexErrorKind::UnterminatedString);
}

#[test]
fn c_unterminated_by_newline_before_closing_quote() {
    assert_eq!(err_kind("\"ab\ncd\""), LexErrorKind::UnterminatedString);
}

// ---------------------------------------------------------------------------
// Ca d: comment // (bỏ đi, không phát token)
// ---------------------------------------------------------------------------

#[test]
fn d_comment_dropped_and_newline_kept() {
    assert_eq!(
        kinds_of("x // ghi chú tiếng Việt\ny"),
        vec![ident("x"), TokenKind::Newline, ident("y"), TokenKind::Eof]
    );
}

#[test]
fn d_comment_only_source_is_eof_only() {
    assert_eq!(kinds_of("// chỉ comment"), vec![TokenKind::Eof]);
}

#[test]
fn d_comment_at_end_without_newline_is_no_error() {
    assert_eq!(kinds_of("x // cuối"), vec![ident("x"), TokenKind::Eof]);
}

#[test]
fn d_cr_inside_line_comment_gives_single_newline() {
    // \r là khoảng trắng; dù \r thuộc comment hay không, chỉ có đúng một Newline.
    assert_eq!(
        kinds_of("x // a\r\ny"),
        vec![ident("x"), TokenKind::Newline, ident("y"), TokenKind::Eof]
    );
}

#[test]
fn d_block_comment_markers_are_slash_and_star_tokens() {
    // Không có comment khối; `/*` lex thành Slash + Star:
    // `/` đơn là phép chia, `//` mới mở chú thích. Parser từ chối ở vị trí
    // biểu thức; ở lexer chỉ có hai token.
    assert_eq!(
        kinds_of("/* x */"),
        vec![
            TokenKind::Slash,
            TokenKind::Star,
            ident("x"),
            TokenKind::Star,
            TokenKind::Slash,
            TokenKind::Eof,
        ]
    );
}

// ---------------------------------------------------------------------------
// Ca e: dấu câu và toán tử
// ---------------------------------------------------------------------------

#[test]
fn e_punctuation_and_operators_in_order() {
    assert_eq!(
        kinds_of("{ } [ ] ( ) : , . = == != < <= > >="),
        vec![
            TokenKind::LBrace,
            TokenKind::RBrace,
            TokenKind::LBracket,
            TokenKind::RBracket,
            TokenKind::LParen,
            TokenKind::RParen,
            TokenKind::Colon,
            TokenKind::Comma,
            TokenKind::Dot,
            TokenKind::Eq,
            TokenKind::EqEq,
            TokenKind::NotEq,
            TokenKind::Lt,
            TokenKind::Le,
            TokenKind::Gt,
            TokenKind::Ge,
            TokenKind::Eof,
        ]
    );
}

#[test]
fn e_operators_without_spaces() {
    assert_eq!(
        kinds_of("a<=b>=c!=d==e"),
        vec![
            ident("a"),
            TokenKind::Le,
            ident("b"),
            TokenKind::Ge,
            ident("c"),
            TokenKind::NotEq,
            ident("d"),
            TokenKind::EqEq,
            ident("e"),
            TokenKind::Eof,
        ]
    );
}

#[test]
fn e_adjacent_double_colon_is_double_colon_error() {
    assert_eq!(err_kind("::"), LexErrorKind::DoubleColon);
    assert_eq!(err_kind("a::b"), LexErrorKind::DoubleColon);
}

#[test]
fn e_spaced_colons_are_two_colon_tokens() {
    assert_eq!(
        kinds_of("a : : b"),
        vec![
            ident("a"),
            TokenKind::Colon,
            TokenKind::Colon,
            ident("b"),
            TokenKind::Eof,
        ]
    );
}

// ---------------------------------------------------------------------------
// Ca g: ký tự không hỗ trợ, mỗi ký tự một ca
// ---------------------------------------------------------------------------

#[test]
fn g_ampersand_in_mut_x() {
    assert_eq!(err_kind("&mut x"), LexErrorKind::UnexpectedChar('&'));
}

#[test]
fn g_hash() {
    assert_eq!(err_kind("#"), LexErrorKind::UnexpectedChar('#'));
}

#[test]
fn g_at_is_token() {
    // '@' là token At (matmul `a @ b`), không còn là ký
    // tự không hỗ trợ.
    assert_eq!(kinds_of("@"), vec![TokenKind::At, TokenKind::Eof]);
}

#[test]
fn g_plus_is_token() {
    // '+' là token Plus, không còn là ký tự không hỗ trợ.
    assert_eq!(kinds_of("+"), vec![TokenKind::Plus, TokenKind::Eof]);
}

#[test]
fn g_minus_is_token() {
    assert_eq!(kinds_of("-"), vec![TokenKind::Minus, TokenKind::Eof]);
}

#[test]
fn g_star_is_token() {
    assert_eq!(kinds_of("*"), vec![TokenKind::Star, TokenKind::Eof]);
}

#[test]
fn g_slash_alone_is_token() {
    // '/' đơn là Slash; '//' vẫn mở chú thích (ca d).
    assert_eq!(kinds_of("/"), vec![TokenKind::Slash, TokenKind::Eof]);
}

#[test]
fn g_arithmetic_operators_without_spaces() {
    assert_eq!(
        kinds_of("a+b-c*d/e"),
        vec![
            ident("a"),
            TokenKind::Plus,
            ident("b"),
            TokenKind::Minus,
            ident("c"),
            TokenKind::Star,
            ident("d"),
            TokenKind::Slash,
            ident("e"),
            TokenKind::Eof,
        ]
    );
}

#[test]
fn g_percent() {
    assert_eq!(err_kind("%"), LexErrorKind::UnexpectedChar('%'));
}

#[test]
fn g_semicolon() {
    assert_eq!(err_kind(";"), LexErrorKind::UnexpectedChar(';'));
}

#[test]
fn g_bang_alone() {
    assert_eq!(err_kind("!"), LexErrorKind::UnexpectedChar('!'));
}

#[test]
fn g_pipe() {
    assert_eq!(err_kind("|"), LexErrorKind::UnexpectedChar('|'));
}

#[test]
fn g_question() {
    assert_eq!(err_kind("?"), LexErrorKind::UnexpectedChar('?'));
}

#[test]
fn g_non_ascii_letter_outside_string_is_unexpected_char() {
    // Định danh chỉ ASCII: é (U+00E9) ngoài chuỗi và comment là ký tự không hỗ trợ.
    assert_eq!(
        err_kind("caf\u{e9}"),
        LexErrorKind::UnexpectedChar('\u{e9}')
    );
}

#[test]
fn g_backslash_outside_string_is_unexpected_char() {
    assert_eq!(err_kind("\\"), LexErrorKind::UnexpectedChar('\\'));
}

// ---------------------------------------------------------------------------
// Ca h: xuống dòng và khoảng trắng
// ---------------------------------------------------------------------------

#[test]
fn h_each_newline_is_one_token() {
    assert_eq!(
        kinds_of("a\nb\n"),
        vec![
            ident("a"),
            TokenKind::Newline,
            ident("b"),
            TokenKind::Newline,
            TokenKind::Eof,
        ]
    );
}

#[test]
fn h_crlf_is_single_newline() {
    assert_eq!(
        kinds_of("a\r\nb"),
        vec![ident("a"), TokenKind::Newline, ident("b"), TokenKind::Eof]
    );
}

#[test]
fn h_blank_line_newlines_are_kept() {
    assert_eq!(
        kinds_of("a\n\nb"),
        vec![
            ident("a"),
            TokenKind::Newline,
            TokenKind::Newline,
            ident("b"),
            TokenKind::Eof,
        ]
    );
}

#[test]
fn h_lone_newline_source() {
    assert_eq!(kinds_of("\n"), vec![TokenKind::Newline, TokenKind::Eof]);
}

#[test]
fn h_lone_cr_is_whitespace() {
    assert_eq!(kinds_of("\r"), vec![TokenKind::Eof]);
    assert_eq!(
        kinds_of("a\rb"),
        vec![ident("a"), ident("b"), TokenKind::Eof]
    );
}

#[test]
fn h_space_and_tab_are_skipped() {
    assert_eq!(
        kinds_of("a \t b"),
        vec![ident("a"), ident("b"), TokenKind::Eof]
    );
}

#[test]
fn h_empty_and_whitespace_only_sources_give_eof() {
    assert_eq!(kinds_of(""), vec![TokenKind::Eof]);
    assert_eq!(kinds_of("  \t "), vec![TokenKind::Eof]);
}

// ---------------------------------------------------------------------------
// Ca i: vị trí (line, col từ 1 theo char; start, end theo byte, end exclusive)
// ---------------------------------------------------------------------------

#[test]
fn i_positions_across_two_lines() {
    let tokens = lex_ok("a\n  b");
    assert_eq!(tokens.len(), 4, "phải có a, Newline, b, Eof");
    assert_eq!(tokens[0].kind, ident("a"));
    assert_eq!(
        tokens[0].span,
        Span {
            start: 0,
            end: 1,
            line: 1,
            col: 1
        }
    );
    assert_eq!(tokens[1].kind, TokenKind::Newline);
    assert_eq!(
        tokens[1].span,
        Span {
            start: 1,
            end: 2,
            line: 1,
            col: 2
        }
    );
    assert_eq!(tokens[2].kind, ident("b"));
    assert_eq!(
        tokens[2].span,
        Span {
            start: 4,
            end: 5,
            line: 2,
            col: 3
        }
    );
    assert_eq!(tokens[3].kind, TokenKind::Eof);
}

#[test]
fn i_position_after_multibyte_comment_line() {
    // Comment có chữ nhiều byte. Newline ở cột 11 (10 char trước đó), x ở dòng 2 cột 1.
    let comment = "// Đề xuất";
    let src = format!("{}\nx", comment);
    let tokens = lex_ok(&src);
    assert_eq!(tokens.len(), 3, "phải có Newline, x, Eof");
    assert_eq!(tokens[0].kind, TokenKind::Newline);
    assert_eq!(
        tokens[0].span,
        Span {
            start: comment.len(),
            end: comment.len() + 1,
            line: 1,
            col: (comment.chars().count() + 1) as u32,
        }
    );
    assert_eq!(tokens[1].kind, ident("x"));
    assert_eq!(tokens[1].span.line, 2);
    assert_eq!(tokens[1].span.col, 1);
    assert_eq!(&src[tokens[1].span.start..tokens[1].span.end], "x");
    assert_eq!(tokens[1].span.end, src.len());
    assert_eq!(tokens[2].kind, TokenKind::Eof);
}

#[test]
fn i_column_counts_chars_not_bytes() {
    // Đ (U+0110) là 2 byte, ề (U+1EC1) là 3 byte. Cột của x là 6 (đếm theo char),
    // còn start, end của x tính theo byte.
    let prefix = "\"\u{110}\u{1EC1}\"";
    let src = format!("{} x", prefix);
    let tokens = lex_ok(&src);
    assert_eq!(tokens.len(), 3, "phải có Str, x, Eof");
    assert_eq!(tokens[0].kind, str_lit("\u{110}\u{1EC1}"));
    assert_eq!(tokens[1].kind, ident("x"));
    assert_eq!(
        tokens[1].span,
        Span {
            start: prefix.len() + 1,
            end: prefix.len() + 2,
            line: 1,
            col: 6,
        }
    );
    assert_eq!(tokens[2].kind, TokenKind::Eof);
}

#[test]
fn i_blank_line_advances_line_and_resets_col() {
    let tokens = lex_ok("a\n\nb");
    assert_eq!(tokens.len(), 5, "phải có a, Newline, Newline, b, Eof");
    assert_eq!(tokens[1].kind, TokenKind::Newline);
    assert_eq!(
        tokens[1].span,
        Span {
            start: 1,
            end: 2,
            line: 1,
            col: 2
        }
    );
    assert_eq!(tokens[2].kind, TokenKind::Newline);
    assert_eq!(
        tokens[2].span,
        Span {
            start: 2,
            end: 3,
            line: 2,
            col: 1
        }
    );
    assert_eq!(tokens[3].kind, ident("b"));
    assert_eq!(
        tokens[3].span,
        Span {
            start: 3,
            end: 4,
            line: 3,
            col: 1
        }
    );
}

// ---------------------------------------------------------------------------
// Ca j: mẫu thật
// ---------------------------------------------------------------------------

#[test]
fn j_dataset_block_lines_266_271() {
    let ks = kinds_of(DATASET_BLOCK);
    assert_single_eof_at_end(&ks, "khối dataset");
    assert_eq!(
        ks[..3].to_vec(),
        vec![ident("dataset"), ident("Corpus"), TokenKind::LBrace],
        "khối dataset phải bắt đầu bằng dataset Corpus và dấu mở ngoặc"
    );
    assert!(
        ks.contains(&str_lit("data/corpus/train.tok")),
        "thiếu Str của source"
    );
    let le = ks
        .iter()
        .position(|k| *k == TokenKind::Le)
        .expect("thiếu Le trong khối dataset");
    assert_eq!(
        ks[le - 1..=le + 1].to_vec(),
        vec![ident("seq"), TokenKind::Le, TokenKind::Int(512)],
        "phải có seq <= 512 liền nhau"
    );
}

#[test]
fn j_dataset_and_train_blocks_lines_266_284() {
    let ks = kinds_of(DATASET_TRAIN_BLOCK);
    assert_single_eof_at_end(&ks, "khối dataset và train");
    assert!(
        ks.contains(&str_lit("data/corpus/train.tok")),
        "thiếu Str của source"
    );
    let lr = ks
        .iter()
        .position(|k| *k == TokenKind::Float(0.0003))
        .expect("thiếu Float(0.0003) trong khối train");
    assert_eq!(
        ks[lr - 2..=lr].to_vec(),
        vec![ident("lr"), TokenKind::Colon, TokenKind::Float(0.0003)],
        "phải có lr: 0.0003 liền nhau"
    );
    assert!(
        ks.contains(&TokenKind::Float(1000.0)),
        "thiếu Float(1000.0) ở best_loss"
    );
    assert!(ks.contains(&TokenKind::Le), "thiếu Le trong khối dataset");
}

#[test]
fn j_infer_block_m_s3() {
    let ks = kinds_of(INFER_BLOCK);
    assert_single_eof_at_end(&ks, "khối infer");
    let le = ks
        .iter()
        .position(|k| *k == TokenKind::Le)
        .expect("thiếu Le trong khối infer");
    assert_eq!(
        ks[le - 1..=le + 1].to_vec(),
        vec![ident("seq"), TokenKind::Le, TokenKind::Int(512)],
        "phải có seq <= 512 liền nhau"
    );
    let eq = ks
        .iter()
        .position(|k| *k == TokenKind::EqEq)
        .expect("thiếu EqEq trong khối infer");
    assert_eq!(
        ks[eq - 1..=eq + 3].to_vec(),
        vec![
            ident("next"),
            TokenKind::EqEq,
            ident("TinyLM"),
            TokenKind::Dot,
            ident("eos"),
        ],
        "phải có next == TinyLM.eos liền nhau"
    );
    assert!(ks.contains(&TokenKind::Int(1536)), "thiếu Int(1536)");
    assert!(ks.contains(&TokenKind::Int(768)), "thiếu Int(768)");
    assert!(ks.contains(&ident("MiB")), "thiếu Ident(MiB)");
}

#[test]
fn j_memory_block_lines_150_167() {
    let ks = kinds_of(MEMORY_BLOCK);
    assert_single_eof_at_end(&ks, "khối memory");
    assert_eq!(
        ks[..3].to_vec(),
        vec![ident("memory"), ident("TrainMemory"), TokenKind::LBrace],
        "khối memory phải bắt đầu bằng memory TrainMemory và dấu mở ngoặc"
    );
    let align = ks
        .iter()
        .position(|k| *k == TokenKind::Int(256))
        .expect("thiếu Int(256) trong alignment");
    assert_eq!(
        ks[align..=align + 1].to_vec(),
        vec![TokenKind::Int(256), ident("B")],
        "phải có 256 B liền nhau"
    );
    assert!(
        ks.contains(&TokenKind::Int(16)),
        "thiếu Int(16) ở page_tokens"
    );
    assert!(ks.contains(&ident("false")), "false phải là Ident");
    assert!(
        ks.contains(&dtype("bool")),
        "bool ở vị trí kiểu phải là Dtype"
    );
}

// ---------------------------------------------------------------------------
// (m) repeat đứng trước dấu hai chấm là Ident, không phải từ khóa
// ---------------------------------------------------------------------------

#[test]
fn m_s3_repeat_colon_int_tokens() {
    assert_eq!(
        kinds_of("repeat: 3"),
        vec![
            ident("repeat"),
            TokenKind::Colon,
            TokenKind::Int(3),
            TokenKind::Eof
        ]
    );
}

// ---------------------------------------------------------------------------
// (r) 8 tên dtype dành riêng phát Dtype; toán tử số học
// ---------------------------------------------------------------------------

#[test]
fn r_all_eight_dtype_names_are_dtype_tokens() {
    for name in ["f64", "f32", "bf16", "f16", "i64", "i32", "i8", "bool"] {
        assert_eq!(
            kinds_of(name),
            vec![dtype(name), TokenKind::Eof],
            "tên dtype {name:?} phải phát Dtype"
        );
    }
}

#[test]
fn r_non_reserved_names_stay_ident() {
    // `u32`, `bytes` không dành riêng; tên gần giống dtype cũng là Ident.
    for name in ["u32", "bytes", "f32x", "i64_"] {
        assert_eq!(
            kinds_of(name),
            vec![ident(name), TokenKind::Eof],
            "tên {name:?} phải phát Ident"
        );
    }
}

// ---------------------------------------------------------------------------
// (r2) `@` là token At (toán tử matmul).
// ---------------------------------------------------------------------------

// `a @ b` phải lex thành Ident, At, Ident (không còn là ký tự không hỗ trợ).
#[test]
fn r2_2_at_lexes_as_at_token_between_idents() {
    assert_eq!(
        kinds_of("a @ b"),
        vec![ident("a"), TokenKind::At, ident("b"), TokenKind::Eof]
    );
}

// ---------------------------------------------------------------------------
// Số thực khác 0 nhưng đọc thành 0.0 là FloatUnderflow, phủ cả literal.
// 0.0, 000.000 và subnormal dương vẫn nhận.

/// Giá trị của đúng một Float rồi Eof.
fn float_of(src: &str) -> f64 {
    let ks = kinds_of(src);
    match ks.as_slice() {
        [TokenKind::Float(v), TokenKind::Eof] => *v,
        other => panic!("lex({src:?}) phải là Float rồi Eof, được {other:?}"),
    }
}

// 0.(400 số 0)1 làm tròn về 0.0 trong f64: lỗi, span phải phủ cả literal.
#[test]
fn a1_underflow_400_zeros_then_one_is_float_underflow_covering_literal() {
    let src = format!("0.{}1", "0".repeat(400));
    let err = lex_err(&src);
    assert_eq!(err.kind, LexErrorKind::FloatUnderflow);
    assert!(
        err.span.start == 0 && err.span.end >= src.len(),
        "span {:?} phải phủ cả literal dài {} byte",
        err.span,
        src.len()
    );
}

// 2e-324 nhỏ hơn nửa subnormal nhỏ nhất (4.94e-324): làm tròn về 0.0, lỗi.
#[test]
fn a1_underflow_323_zeros_then_two_is_float_underflow() {
    let src = format!("0.{}2", "0".repeat(323));
    assert_eq!(err_kind(&src), LexErrorKind::FloatUnderflow);
}

// 5e-324 là subnormal nhỏ nhất (4.94e-324) nên vẫn dương, nhận được.
#[test]
fn a1_323_zeros_then_five_is_positive_subnormal() {
    let src = format!("0.{}5", "0".repeat(323));
    let v = float_of(&src);
    assert!(v > 0.0, "5e-324 là subnormal dương, được {v}");
}

// 1e-321 là subnormal dương, nhận được.
#[test]
fn a1_320_zeros_then_one_is_positive_subnormal() {
    let src = format!("0.{}1", "0".repeat(320));
    let v = float_of(&src);
    assert!(v > 0.0, "1e-321 là subnormal dương, được {v}");
}

// Literal không có chữ số 1-9 là 0.0 đúng nghĩa, không phải underflow.
#[test]
fn a1_zero_literals_are_float_zero() {
    assert_eq!(float_of("0.0"), 0.0);
    assert_eq!(float_of("000.000"), 0.0);
    assert_eq!(float_of(&format!("0.{}", "0".repeat(400))), 0.0);
}

// ---------------------------------------------------------------------------
// BOM ở đầu nguồn: bỏ qua, span tính từ sau BOM; BOM ở vị trí khác là ký tự lạ.
// ---------------------------------------------------------------------------

// BOM đầu nguồn được bỏ qua: `a` ở byte 3 (BOM dài 3 byte), dòng 1, cột 1.
#[test]
fn l3_leading_bom_is_skipped_and_span_starts_after_it() {
    let tokens = lex_ok("\u{FEFF}a = b");
    assert_eq!(tokens[0].kind, ident("a"));
    assert_eq!(
        tokens[0].span,
        Span {
            start: 3,
            end: 4,
            line: 1,
            col: 1
        }
    );
}

// BOM ở giữa hoặc cuối nguồn là ký tự lạ như trước.
#[test]
fn l3_bom_after_identifier_is_unexpected_char() {
    assert_eq!(
        err_kind("a\u{FEFF}"),
        LexErrorKind::UnexpectedChar('\u{FEFF}')
    );
}

// Chỉ BOM đầu nguồn được bỏ qua; BOM thứ hai là ký tự lạ.
#[test]
fn l3_second_bom_at_start_is_unexpected_char() {
    assert_eq!(
        err_kind("\u{FEFF}\u{FEFF}a"),
        LexErrorKind::UnexpectedChar('\u{FEFF}')
    );
}

// Nguồn không có BOM: span không đổi.
#[test]
fn l3_source_without_bom_keeps_span_at_byte_0() {
    let tokens = lex_ok("a = b");
    assert_eq!(tokens[0].kind, ident("a"));
    assert_eq!(
        tokens[0].span,
        Span {
            start: 0,
            end: 1,
            line: 1,
            col: 1
        }
    );
}

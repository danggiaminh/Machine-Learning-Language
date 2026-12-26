//! Test tràn vị trí của bộ tách. Module con của `lexer`, chỉ biên dịch khi test.
//! Dùng `lex_from` để bắt đầu sát `u32::MAX` mà không cần nguồn 4 GiB.

use super::{LexErrorKind, Span, TokenKind, lex_from};

fn span(start: usize, end: usize, line: u32, col: u32) -> Span {
    Span {
        start,
        end,
        line,
        col,
    }
}

#[test]
fn col_reaches_max_without_overflow() {
    let toks = lex_from("a", 1, u32::MAX - 1).expect("phải Ok");
    let eof = toks.last().expect("có Eof");
    assert_eq!(eof.kind, TokenKind::Eof);
    assert_eq!(eof.span.col, u32::MAX);
}

#[test]
fn col_overflow_single_char() {
    let e = lex_from("a", 1, u32::MAX).expect_err("phải Err");
    assert_eq!(e.kind, LexErrorKind::PositionOverflow);
    assert_eq!(e.span, span(0, 1, 1, u32::MAX));
}

#[test]
fn col_overflow_inside_ident() {
    let e = lex_from("ab", 1, u32::MAX - 1).expect_err("phải Err");
    assert_eq!(e.kind, LexErrorKind::PositionOverflow);
    assert_eq!(e.span, span(0, 2, 1, u32::MAX - 1));
}

#[test]
fn line_reaches_max_without_overflow() {
    let toks = lex_from("\n", u32::MAX - 1, 5).expect("phải Ok");
    assert_eq!(toks.len(), 2);
    assert_eq!(toks[0].kind, TokenKind::Newline);
    assert_eq!(toks[0].span.line, u32::MAX - 1);
    assert_eq!(toks[0].span.col, 5);
    assert_eq!(toks[1].kind, TokenKind::Eof);
    assert_eq!(toks[1].span.line, u32::MAX);
    assert_eq!(toks[1].span.col, 1);
}

#[test]
fn line_overflow_newline() {
    let e = lex_from("\n", u32::MAX, 5).expect_err("phải Err");
    assert_eq!(e.kind, LexErrorKind::PositionOverflow);
    assert_eq!(e.span, span(0, 1, u32::MAX, 5));
}

#[test]
fn col_overflow_in_whitespace_and_comment() {
    let e = lex_from(" ", 1, u32::MAX).expect_err("khoảng trắng phải Err");
    assert_eq!(e.kind, LexErrorKind::PositionOverflow);
    let e = lex_from("//x", 1, u32::MAX - 1).expect_err("comment phải Err");
    assert_eq!(e.kind, LexErrorKind::PositionOverflow);
}

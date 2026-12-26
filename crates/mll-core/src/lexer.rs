//! Bộ tách từ của mll.
//!
//! Token `+`/`-`/`*`/`/`/`@` là `Plus`/`Minus`/`Star`/`Slash`/`At` (`//` vẫn
//! mở chú thích; `@` là toán tử matmul `a @ b`, ngoài ra không mang
//! nghĩa nào khác: trong chuỗi hay chú thích vẫn là ký tự thường). 8 tên
//! dtype (`f64 f32 bf16 f16 i64 i32 i8 bool`) là từ dành riêng, phát
//! `Dtype` thay vì `Ident`; parser cấm chúng ở mọi vị trí tên/biểu thức.
//! Mọi từ dạng định danh còn lại đều là `Ident`; từ khóa ngữ cảnh vẫn do
//! parser quyết định theo ngữ cảnh. Một BOM UTF-8 ở đầu nguồn được bỏ qua.
//! Lỗi của bộ tách chỉ là giá trị cấu trúc `LexError`, chưa có mã diag (tiền tố
//! U, D...).

#[cfg(test)]
#[path = "lexer_overflow_tests.rs"]
mod overflow_tests;

/// Vị trí token. `line`, `col` từ 1 (`col` đếm theo char);
/// `start`, `end` là chỉ số byte trong nguồn, `end` exclusive.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub line: u32,
    pub col: u32,
}

/// Loại token.
#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Ident(String),
    /// 8 tên dtype dành riêng : `f64`, `f32`, `bf16`, `f16`, `i64`,
    /// `i32`, `i8`, `bool`. Chỉ dùng ở vị trí kiểu.
    Dtype(String),
    Int(u64),
    Float(f64),
    Str(String),
    Newline,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    LParen,
    RParen,
    Colon,
    Comma,
    Dot,
    Plus,
    Minus,
    Star,
    Slash,
    /// `@`: matmul 2-D `a @ b`.
    At,
    Eq,
    EqEq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
    Eof,
}

/// Một token kèm vị trí.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

/// Loại lỗi của bộ tách. Chưa có mã diag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LexErrorKind {
    UnexpectedChar(char),
    UnterminatedString,
    DoubleColon,
    IntOverflow,
    FloatOverflow,
    /// Literal số thực có chữ số khác 0 mà đọc thành `f64` ra `0.0` (dưới nửa subnormal nhỏ
    /// nhất). Đối xứng với `FloatOverflow`.
    FloatUnderflow,
    /// `line` hoặc `col` vượt `u32::MAX`. Span là token đang tách khi tràn
    /// (`line`/`col` của span là vị trí đầu token, chưa tràn).
    PositionOverflow,
}

impl std::fmt::Display for LexErrorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnexpectedChar(c) => write!(f, "unexpected character {c:?}"),
            Self::UnterminatedString => f.write_str("unterminated string"),
            Self::DoubleColon => f.write_str("unexpected `::`"),
            Self::IntOverflow => f.write_str("integer literal is out of range"),
            Self::FloatOverflow => f.write_str("float literal is out of range"),
            Self::FloatUnderflow => {
                f.write_str("float literal is too small: a nonzero value rounds to 0.0")
            }
            Self::PositionOverflow => f.write_str("source position is out of range"),
        }
    }
}

/// Lỗi của bộ tách kèm vị trí. Chưa có mã diag.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexError {
    pub kind: LexErrorKind,
    pub span: Span,
}

struct Lexer<'a> {
    src: &'a str,
    pos: usize,
    line: u32,
    col: u32,
    /// Đặt khi `line` hoặc `col` sắp tràn; từ đó `line`, `col` giữ nguyên (không quấn số)
    /// và `lex` trả `PositionOverflow` ngay sau token hiện tại.
    overflow: bool,
}

impl<'a> Lexer<'a> {
    fn peek(&self) -> Option<char> {
        self.src[self.pos..].chars().next()
    }

    fn peek2(&self) -> Option<char> {
        let mut it = self.src[self.pos..].chars();
        it.next();
        it.next()
    }

    /// Tiến một char; `\n` tăng dòng và đặt lại cột.
    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += c.len_utf8();
        if c == '\n' {
            match self.line.checked_add(1) {
                Some(l) => {
                    self.line = l;
                    self.col = 1;
                }
                None => self.overflow = true,
            }
        } else {
            match self.col.checked_add(1) {
                Some(k) => self.col = k,
                None => self.overflow = true,
            }
        }
        Some(c)
    }

    /// Lỗi `PositionOverflow` cho token bắt đầu ở (`start`, `line`, `col`) nếu đã tràn.
    fn check_overflow(&self, start: usize, line: u32, col: u32) -> Result<(), LexError> {
        if self.overflow {
            Err(LexError {
                kind: LexErrorKind::PositionOverflow,
                span: self.span_from(start, line, col),
            })
        } else {
            Ok(())
        }
    }

    fn span_from(&self, start: usize, line: u32, col: u32) -> Span {
        Span {
            start,
            end: self.pos,
            line,
            col,
        }
    }
}

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_continue(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// 8 tên dtype dành riêng ở vị trí kiểu .
pub fn is_dtype_name(word: &str) -> bool {
    matches!(
        word,
        "f64" | "f32" | "bf16" | "f16" | "i64" | "i32" | "i8" | "bool"
    )
}

/// Tách `src` thành token; lỗi đầu tiên dừng ngay. Kết quả luôn kết thúc bằng Eof.
/// `line`, `col` tràn u32 thì trả `PositionOverflow`, không panic, không quấn số.
pub fn lex(src: &str) -> Result<Vec<Token>, LexError> {
    lex_at(src, 1, 1)
}

/// Như `lex` nhưng bắt đầu ở `line`, `col` cho trước. Riêng để test chạm ngưỡng tràn
/// mà không cần nguồn 4 GiB.
#[cfg(test)]
pub(crate) fn lex_from(src: &str, line: u32, col: u32) -> Result<Vec<Token>, LexError> {
    lex_at(src, line, col)
}

fn lex_at(src: &str, line: u32, col: u32) -> Result<Vec<Token>, LexError> {
    // Một BOM UTF-8 ở byte 0 được nhảy qua: không thành token, không chiếm cột, `start`/`end`
    // vẫn là offset trong nguồn gốc. BOM ở chỗ khác là ký tự lạ.
    const BOM: char = '\u{FEFF}';
    let pos = if src.starts_with(BOM) {
        BOM.len_utf8()
    } else {
        0
    };
    let mut lx = Lexer {
        src,
        pos,
        line,
        col,
        overflow: false,
    };
    let mut out = Vec::new();

    while let Some(c) = lx.peek() {
        let start = lx.pos;
        let line = lx.line;
        let col = lx.col;

        // Khoảng trắng (kể cả \r) bị bỏ.
        if c == ' ' || c == '\t' || c == '\r' {
            lx.bump();
            lx.check_overflow(start, line, col)?;
            continue;
        }

        // Comment `//` đến hết dòng (không ăn `\n`).
        if c == '/' && lx.peek2() == Some('/') {
            while let Some(d) = lx.peek() {
                if d == '\n' {
                    break;
                }
                lx.bump();
            }
            lx.check_overflow(start, line, col)?;
            continue;
        }

        // Thứ tự thử cố định: xuống dòng, từ, số, chuỗi, cuối cùng là dấu câu và toán tử.
        let kind = if c == '\n' {
            lx.bump();
            TokenKind::Newline
        } else if is_ident_start(c) {
            lex_word(&mut lx, start)
        } else if c.is_ascii_digit() {
            lex_number(&mut lx, start, line, col)?
        } else if c == '"' {
            lex_string(&mut lx, start, line, col)?
        } else {
            lex_operator(&mut lx, c, start, line, col)?
        };

        lx.check_overflow(start, line, col)?;
        out.push(Token {
            kind,
            span: lx.span_from(start, line, col),
        });
    }

    let end = Span {
        start: lx.pos,
        end: lx.pos,
        line: lx.line,
        col: lx.col,
    };
    out.push(Token {
        kind: TokenKind::Eof,
        span: end,
    });
    Ok(out)
}

/// Từ dạng định danh: 8 tên dtype thành `Dtype`, còn lại (kể cả từ khóa ngữ cảnh) là `Ident`.
fn lex_word(lx: &mut Lexer, start: usize) -> TokenKind {
    while let Some(d) = lx.peek() {
        if !is_ident_continue(d) {
            break;
        }
        lx.bump();
    }
    let word = &lx.src[start..lx.pos];
    if is_dtype_name(word) {
        TokenKind::Dtype(word.to_string())
    } else {
        TokenKind::Ident(word.to_string())
    }
}

fn skip_digits(lx: &mut Lexer) {
    while lx.peek().is_some_and(|d| d.is_ascii_digit()) {
        lx.bump();
    }
}

/// Số nguyên `[0-9]+`, hoặc số thực: có phần lẻ `'.' [0-9]+`, có số mũ `[eE] [+-]? [0-9]+`, hay
/// cả hai. Không có dấu âm. `e` không có chữ số theo sau không thuộc số.
/// Số thực đọc thành vô hạn là `FloatOverflow`; có chữ số khác 0 mà đọc thành `0.0` là
/// `FloatUnderflow`. `0.0` viết bằng toàn chữ số 0 và giá trị subnormal vẫn nhận.
fn lex_number(lx: &mut Lexer, start: usize, line: u32, col: u32) -> Result<TokenKind, LexError> {
    skip_digits(lx);
    let int_end = lx.pos;

    if lx.peek() == Some('.') && lx.peek2().is_some_and(|d| d.is_ascii_digit()) {
        lx.bump(); // '.'
        skip_digits(lx);
    }
    let mantissa_end = lx.pos;
    let exponent = lx.src[mantissa_end..]
        .strip_prefix(['e', 'E'])
        .map(|rest| rest.strip_prefix(['+', '-']).unwrap_or(rest));
    if let Some(digits) = exponent
        && digits.starts_with(|c: char| c.is_ascii_digit())
    {
        while lx.src.len() - lx.pos > digits.len() {
            lx.bump(); // 'e' và dấu
        }
        skip_digits(lx);
    }
    if lx.pos > int_end {
        let text = &lx.src[start..lx.pos];
        let v: f64 = match text.parse::<f64>() {
            Ok(v) if v.is_finite() => v,
            _ => {
                return Err(LexError {
                    kind: LexErrorKind::FloatOverflow,
                    span: lx.span_from(start, line, col),
                });
            }
        };
        // Nhận im lặng thì một `lr` hay `eps` cực nhỏ thành 0; kiểm U-0206 của schema không thể
        // thấy vì giá trị đã là 0.0 từ đây.
        let mantissa = &lx.src[start..mantissa_end];
        if v == 0.0 && mantissa.bytes().any(|b| matches!(b, b'1'..=b'9')) {
            return Err(LexError {
                kind: LexErrorKind::FloatUnderflow,
                span: lx.span_from(start, line, col),
            });
        }
        return Ok(TokenKind::Float(v));
    }

    let mut v: u64 = 0;
    for b in lx.src[start..int_end].bytes() {
        let digit = u64::from(b - b'0');
        v = match v.checked_mul(10).and_then(|x| x.checked_add(digit)) {
            Some(x) => x,
            None => {
                return Err(LexError {
                    kind: LexErrorKind::IntOverflow,
                    span: lx.span_from(start, line, col),
                });
            }
        };
    }
    Ok(TokenKind::Int(v))
}

/// Chuỗi `"..."` trong một dòng, không có escape. Gặp `\n` hoặc hết nguồn trước dấu nháy đóng
/// là `UnterminatedString`.
fn lex_string(lx: &mut Lexer, start: usize, line: u32, col: u32) -> Result<TokenKind, LexError> {
    lx.bump(); // dấu nháy mở
    let body_start = lx.pos;
    loop {
        match lx.peek() {
            None | Some('\n') => {
                return Err(LexError {
                    kind: LexErrorKind::UnterminatedString,
                    span: lx.span_from(start, line, col),
                });
            }
            Some('"') => break,
            Some(_) => {
                lx.bump();
            }
        }
    }
    let body = lx.src[body_start..lx.pos].to_string();
    lx.bump(); // dấu nháy đóng
    Ok(TokenKind::Str(body))
}

/// Dấu câu và toán tử bắt đầu bằng `c`; nhìn thêm một char để nhận `==`, `!=`, `<=`, `>=`.
/// `::` là `DoubleColon`; ký tự lạ (kể cả `!` không có `=` theo sau) là `UnexpectedChar`.
fn lex_operator(
    lx: &mut Lexer,
    c: char,
    start: usize,
    line: u32,
    col: u32,
) -> Result<TokenKind, LexError> {
    lx.bump();
    let next = lx.peek();
    let kind = match c {
        '{' => TokenKind::LBrace,
        '}' => TokenKind::RBrace,
        '[' => TokenKind::LBracket,
        ']' => TokenKind::RBracket,
        '(' => TokenKind::LParen,
        ')' => TokenKind::RParen,
        ',' => TokenKind::Comma,
        '.' => TokenKind::Dot,
        '+' => TokenKind::Plus,
        '-' => TokenKind::Minus,
        '*' => TokenKind::Star,
        '/' => TokenKind::Slash,
        '@' => TokenKind::At,
        ':' => {
            if next == Some(':') {
                lx.bump();
                return Err(LexError {
                    kind: LexErrorKind::DoubleColon,
                    span: lx.span_from(start, line, col),
                });
            }
            TokenKind::Colon
        }
        '=' => {
            if next == Some('=') {
                lx.bump();
                TokenKind::EqEq
            } else {
                TokenKind::Eq
            }
        }
        '!' if next == Some('=') => {
            lx.bump();
            TokenKind::NotEq
        }
        '<' => {
            if next == Some('=') {
                lx.bump();
                TokenKind::Le
            } else {
                TokenKind::Lt
            }
        }
        '>' => {
            if next == Some('=') {
                lx.bump();
                TokenKind::Ge
            } else {
                TokenKind::Gt
            }
        }
        other => {
            return Err(LexError {
                kind: LexErrorKind::UnexpectedChar(other),
                span: lx.span_from(start, line, col),
            });
        }
    };
    Ok(kind)
}

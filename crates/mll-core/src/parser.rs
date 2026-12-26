//! Bộ phân tích cú pháp của mll.
//!
//! Cấu trúc khối (`dataset`, `train ... on ...`, `infer`);
//! biểu thức: `expr`/`sum`/`term`/
//! `unary`/`postfix`/`atom` với `+ - * / @` (`@` là matmul, cùng bậc `*` và
//! `/`), `-` một ngôi và nhóm ngoặc. 8 tên
//! dtype là token `Dtype`, chỉ ở vị trí kiểu; dùng ở vị trí tên hay biểu thức
//! là lỗi cú pháp, trừ đích của `cast(x, <dtype>)` được parse riêng cho typeck. Từ khóa ngữ cảnh là `Ident` nhận diện theo ngữ cảnh; ở đầu
//! câu, `tên:` luôn là field, kể cả khi tên trùng từ khóa ngữ cảnh (`repeat`,
//! `stop`, `sequence`, `after`, `input`, `output`, `memory`, `state`, ...).
//! Tên trùng `repeat`, `sequence`, `after` cũng gán được (xem `stmt`); `keep`
//! không đứng trước toán hạng là tên thường (xem `unary`).
//! Ở cấp cao nhất, `memory`, `enum`, `optimizer` mở khai báo cấu hình của
//! chương trình; trong khai báo, vế sau `:` luôn là kiểu (`DeclType`), và trong
//! `optimizer`, `state tên: like param` là state_decl đứng sau mọi field.
//! Dừng ở lỗi đầu tiên. Lỗi là giá trị cấu trúc `ParseError`; chỉ hai lỗi quá
//! sâu (`NestingTooDeep`, `ExprTooDeep`) có mã diag (U-0101), các lỗi khác chưa
//! có mã.
use crate::ast::*;
use crate::diag::Code;
use crate::lexer::{LexErrorKind, Span, Token, TokenKind, lex};

/// Độ sâu lồng tối đa. Mỗi thứ sau đang mở tính là một mức: khối câu
/// `{ ... }`, biểu thức (kể cả giá trị field và đối số lời gọi), struct literal
/// `Tên { ... }`, hậu tố `.tên` hoặc `(...)`. Mở mức thứ `MAX_DEPTH + 1` là lỗi.
///
/// Hiệu chỉnh: số đo trên bản debug, đo bằng
/// `RUST_MIN_STACK`. Ở 256 mức: lồng `repeat` cần khoảng 3745 KiB stack (khoảng 14,4 KiB mỗi
/// mức), lồng struct 128 tầng cần khoảng 2135 KiB, lồng lời gọi 128 tầng cần khoảng 940 KiB.
/// Luồng tạo bằng `std::thread` mặc định có 2 MiB stack (luồng test cũng vậy), nên 256 làm tràn
/// stack trước khi kịp báo `NestingTooDeep`. Với 64, trường hợp xấu nhất cần khoảng 0,9 MiB,
/// dưới một nửa của 2 MiB.
pub const MAX_DEPTH: usize = 64;

/// Chiều cao tối đa của một cây biểu thức. Tên và literal cao 1; mỗi nút bọc (`-`,
/// `keep`, `.tên`, lời gọi, struct literal, phép hai ngôi, đại lượng) cao hơn con cao nhất 1;
/// nhóm ngoặc không tạo nút. Vượt là lỗi `ExprTooDeep`.
///
/// `MAX_DEPTH` không chặn được chiều cao: nó đếm số mức ĐANG MỞ và trả mức ở cuối mỗi chuỗi,
/// còn `((a + a) + a) + ...` cộng dồn chiều cao qua các nhóm. Type checker và phép hủy cây đệ
/// quy theo chiều cao. Số đo trên bản debug: type checker tốn
/// khoảng 4,6 KiB stack mỗi mức; cây cao 234 chạy được với stack 2 MiB, cao 1794 chạy được
/// với 8 MiB, cao 1809 thì tràn. 256 mức cần khoảng 1,2 MiB.
pub const MAX_EXPR_HEIGHT: usize = 256;

/// Số mã của lỗi lồng quá sâu: U-0101
/// (họ U-01xx cho lỗi cú pháp). Không dùng U-03xx vì họ đó là mã của
/// mô hình bộ nhớ. `ExprTooDeep` dùng chung mã này.
pub const NESTING_TOO_DEEP_NUMBER: u16 = crate::codes::consts::U_0101.number();

/// Lỗi phân tích kèm vị trí token gây lỗi.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub kind: ParseErrorKind,
    pub span: Span,
}

impl ParseError {
    /// Mã diag của lỗi: `NestingTooDeep` và `ExprTooDeep` là U-0101, loại khác là U-0102.
    pub fn code(&self) -> Code {
        match self.kind {
            ParseErrorKind::NestingTooDeep { .. } | ParseErrorKind::ExprTooDeep { .. } => {
                crate::codes::consts::U_0101
            }
            ParseErrorKind::Lex(_) | ParseErrorKind::Expected { .. } => {
                crate::codes::consts::U_0102
            }
        }
    }
}

/// Loại lỗi phân tích.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseErrorKind {
    /// Lỗi của bộ tách từ, bọc lại.
    Lex(LexErrorKind),
    /// Gặp token không mong đợi. `found` là mô tả ngắn, ví dụ "end of input".
    Expected { expected: String, found: String },
    /// Lồng sâu hơn `limit` mức (`MAX_DEPTH`); mã U-0101.
    NestingTooDeep { limit: usize },
    /// Cây biểu thức cao hơn `limit` tầng (`MAX_EXPR_HEIGHT`); mã U-0101.
    ExprTooDeep { limit: usize },
}

impl std::fmt::Display for ParseErrorKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Lex(kind) => kind.fmt(f),
            Self::Expected { expected, found } => write!(f, "expected {expected}, found {found}"),
            Self::NestingTooDeep { limit } => write!(f, "nesting is deeper than {limit} levels"),
            Self::ExprTooDeep { limit } => write!(
                f,
                "expression tree is deeper than {limit} levels; split it into several assignments"
            ),
        }
    }
}

/// Phân tích toàn bộ nguồn thành `Program`.
pub fn parse(src: &str) -> Result<Program, ParseError> {
    let toks = lex(src).map_err(|e| ParseError {
        kind: ParseErrorKind::Lex(e.kind),
        span: e.span,
    })?;
    let mut p = Parser {
        toks,
        pos: 0,
        prev: Span {
            start: 0,
            end: 0,
            line: 1,
            col: 1,
        },
        depth: 0,
        height: 0,
    };
    p.program()
}

const UNITS: &[&str] = &["B", "KiB", "MiB", "GiB"];

#[derive(Clone, Copy, PartialEq)]
enum Ctx {
    Train,
    Infer,
}

type PResult<T> = Result<T, ParseError>;

/// Ghép span từ đầu `a` đến hết `b`.
fn join(a: Span, b: Span) -> Span {
    Span {
        start: a.start,
        end: b.end,
        line: a.line,
        col: a.col,
    }
}

/// Mô tả ngắn một token cho thông báo lỗi.
fn describe(k: &TokenKind) -> String {
    use TokenKind::*;
    match k {
        Ident(s) => format!("identifier `{s}`"),
        Dtype(s) => format!("type `{s}`"),
        Int(v) => format!("integer `{v}`"),
        Float(v) => format!("number `{v}`"),
        Str(s) => format!("string \"{s}\""),
        Newline => "end of line".to_string(),
        Eof => "end of input".to_string(),
        LBrace => "`{`".to_string(),
        RBrace => "`}`".to_string(),
        LBracket => "`[`".to_string(),
        RBracket => "`]`".to_string(),
        LParen => "`(`".to_string(),
        RParen => "`)`".to_string(),
        Colon => "`:`".to_string(),
        Comma => "`,`".to_string(),
        Dot => "`.`".to_string(),
        Plus => "`+`".to_string(),
        Minus => "`-`".to_string(),
        Star => "`*`".to_string(),
        Slash => "`/`".to_string(),
        At => "`@`".to_string(),
        Eq => "`=`".to_string(),
        EqEq => "`==`".to_string(),
        NotEq => "`!=`".to_string(),
        Lt => "`<`".to_string(),
        Le => "`<=`".to_string(),
        Gt => "`>`".to_string(),
        Ge => "`>=`".to_string(),
    }
}

struct Parser {
    toks: Vec<Token>,
    pos: usize,
    /// Span của token vừa tiêu thụ.
    prev: Span,
    /// Số mức lồng đang mở (xem `MAX_DEPTH`).
    depth: usize,
    /// Chiều cao cây của biểu thức vừa trả về (xem `MAX_EXPR_HEIGHT`); hàm dựng nút đọc
    /// ngay sau mỗi lần gọi hàm phân tích con.
    height: usize,
}

impl Parser {
    fn peek(&self) -> &TokenKind {
        &self.toks[self.pos].kind
    }

    fn peek_at(&self, n: usize) -> &TokenKind {
        let i = (self.pos + n).min(self.toks.len() - 1);
        &self.toks[i].kind
    }

    fn span(&self) -> Span {
        self.toks[self.pos].span
    }

    fn bump(&mut self) -> Token {
        let t = self.toks[self.pos].clone();
        if t.kind != TokenKind::Eof {
            self.pos += 1;
        }
        self.prev = t.span;
        t
    }

    fn err<T>(&self, expected: &str) -> PResult<T> {
        Err(ParseError {
            kind: ParseErrorKind::Expected {
                expected: expected.to_string(),
                found: describe(self.peek()),
            },
            span: self.span(),
        })
    }

    fn word_at(&self, n: usize, w: &str) -> bool {
        matches!(self.peek_at(n), TokenKind::Ident(s) if s == w)
    }

    fn is_word(&self, w: &str) -> bool {
        self.word_at(0, w)
    }

    fn skip_newlines(&mut self) {
        while *self.peek() == TokenKind::Newline {
            self.bump();
        }
    }

    fn expect(&mut self, kind: TokenKind, desc: &str) -> PResult<Span> {
        if *self.peek() == kind {
            Ok(self.bump().span)
        } else {
            self.err(desc)
        }
    }

    fn expect_word(&mut self, w: &str) -> PResult<Span> {
        if self.is_word(w) {
            Ok(self.bump().span)
        } else {
            self.err(&format!("`{w}`"))
        }
    }

    fn expect_ident(&mut self, desc: &str) -> PResult<Ident> {
        if let TokenKind::Ident(s) = self.peek().clone() {
            let span = self.bump().span;
            Ok(Ident { name: s, span })
        } else {
            self.err(desc)
        }
    }

    fn at_field_start(&self) -> bool {
        matches!(self.peek(), TokenKind::Ident(_)) && *self.peek_at(1) == TokenKind::Colon
    }

    /// Sau một câu phải là Newline hoặc `}` (không tiêu thụ).
    fn end_stmt(&self) -> PResult<()> {
        match self.peek() {
            TokenKind::Newline | TokenKind::RBrace => Ok(()),
            _ => self.err("end of line or `}`"),
        }
    }

    fn program(&mut self) -> PResult<Program> {
        let mut items = Vec::new();
        loop {
            self.skip_newlines();
            if *self.peek() == TokenKind::Eof {
                break;
            }
            items.push(self.item()?);
            match self.peek() {
                TokenKind::Newline | TokenKind::Eof => {}
                _ => return self.err("end of line"),
            }
        }
        Ok(Program { items })
    }

    fn item(&mut self) -> PResult<Item> {
        if self.is_word("dataset") {
            let start = self.bump().span;
            let name = self.expect_ident("dataset name")?;
            self.expect(TokenKind::LBrace, "`{`")?;
            let mut fields = Vec::new();
            let end = loop {
                self.skip_newlines();
                if *self.peek() == TokenKind::RBrace {
                    break self.bump().span;
                }
                if !self.at_field_start() {
                    return self.err("field or `}`");
                }
                fields.push(self.field()?);
                self.end_stmt()?;
            };
            Ok(Item::Dataset(DatasetDecl {
                name,
                fields,
                span: join(start, end),
            }))
        } else if self.is_word("train") {
            let start = self.bump().span;
            let model = self.expect_ident("model name")?;
            self.expect_word("on")?;
            let data = self.expect_ident("dataset name")?;
            let (body, end) = self.block(Ctx::Train)?;
            Ok(Item::Train(TrainDecl {
                model,
                data,
                body,
                span: join(start, end),
            }))
        } else if self.is_word("infer") {
            let start = self.bump().span;
            let model = self.expect_ident("model name")?;
            let (body, end) = self.block(Ctx::Infer)?;
            Ok(Item::Infer(InferDecl {
                model,
                body,
                span: join(start, end),
            }))
        } else if self.is_word("memory") {
            let start = self.bump().span;
            let name = self.expect_ident("memory name")?;
            self.enter()?;
            self.expect(TokenKind::LBrace, "`{`")?;
            let mut fields = Vec::new();
            let end = loop {
                self.skip_newlines();
                if *self.peek() == TokenKind::RBrace {
                    break self.bump().span;
                }
                if !matches!(self.peek(), TokenKind::Ident(_)) {
                    return self.err("field or `}`");
                }
                fields.push(self.decl_field()?);
                self.end_stmt()?;
            };
            self.depth -= 1;
            Ok(Item::Memory(MemoryDecl {
                name,
                fields,
                span: join(start, end),
            }))
        } else if self.is_word("enum") {
            let start = self.bump().span;
            let name = self.expect_ident("enum name")?;
            self.enter()?;
            self.expect(TokenKind::LBrace, "`{`")?;
            let mut members = Vec::new();
            let end = loop {
                self.skip_newlines();
                if *self.peek() == TokenKind::RBrace {
                    break self.bump().span;
                }
                members.push(self.expect_ident("enum member or `}`")?);
                self.end_stmt()?;
            };
            self.depth -= 1;
            Ok(Item::Enum(EnumDecl {
                name,
                members,
                span: join(start, end),
            }))
        } else if self.is_word("optimizer") {
            let start = self.bump().span;
            let name = self.expect_ident("optimizer name")?;
            self.enter()?;
            self.expect(TokenKind::LBrace, "`{`")?;
            let mut fields = Vec::new();
            let mut states = Vec::new();
            let end = loop {
                self.skip_newlines();
                if *self.peek() == TokenKind::RBrace {
                    break self.bump().span;
                }
                // `state tên` mở một state_decl; `state:` vẫn là field tên `state`.
                if self.is_word("state") && matches!(self.peek_at(1), TokenKind::Ident(_)) {
                    states.push(self.state_decl()?);
                } else if !states.is_empty() {
                    return self.err("`state` or `}`");
                } else if matches!(self.peek(), TokenKind::Ident(_)) {
                    fields.push(self.decl_field()?);
                } else {
                    return self.err("field, `state` or `}`");
                }
                self.end_stmt()?;
            };
            self.depth -= 1;
            Ok(Item::Optimizer(OptimizerDecl {
                name,
                fields,
                states,
                span: join(start, end),
            }))
        } else {
            self.err("`dataset`, `train`, `infer`, `memory`, `enum` or `optimizer`")
        }
    }

    /// Lỗi `Expected` tại token đầu tiên không phải Newline kể từ vị trí hiện tại:
    /// thiếu kiểu hay biểu thức ở cuối dòng được báo ở token đứng sau.
    fn err_past_newlines<T>(&self, expected: &str) -> PResult<T> {
        let mut i = self.pos;
        while i + 1 < self.toks.len() && self.toks[i].kind == TokenKind::Newline {
            i += 1;
        }
        let tok = &self.toks[i];
        Err(ParseError {
            kind: ParseErrorKind::Expected {
                expected: expected.to_string(),
                found: describe(&tok.kind),
            },
            span: tok.span,
        })
    }

    /// `= expr` tùy chọn sau kiểu của `decl_field` hoặc `state_decl`.
    fn decl_default(&mut self) -> PResult<Option<Expr>> {
        if *self.peek() != TokenKind::Eq {
            return Ok(None);
        }
        self.bump();
        if *self.peek() == TokenKind::Newline {
            return self.err_past_newlines("expression");
        }
        Ok(Some(self.expr(false)?))
    }

    /// `decl_field := tên ":" Kiểu ("=" expr)?` trong `memory` và `optimizer`.
    fn decl_field(&mut self) -> PResult<DeclField> {
        let name = self.expect_ident("field name")?;
        self.expect(TokenKind::Colon, "`:`")?;
        let ty = match self.peek().clone() {
            TokenKind::Dtype(s) => {
                let span = self.bump().span;
                DeclType::DType(Ident { name: s, span })
            }
            TokenKind::Ident(s) => {
                let span = self.bump().span;
                match s.as_str() {
                    "bytes" => DeclType::Bytes(span),
                    "u32" => DeclType::U32(span),
                    "str" => DeclType::Str(span),
                    _ => DeclType::Enum(Ident { name: s, span }),
                }
            }
            TokenKind::Newline => return self.err_past_newlines("type"),
            _ => return self.err("type"),
        };
        let default = self.decl_default()?;
        Ok(DeclField {
            span: join(name.span, self.prev),
            name,
            ty,
            default,
        })
    }

    /// `state_decl := "state" tên ":" "like" "param" ("=" expr)?`.
    fn state_decl(&mut self) -> PResult<StateDecl> {
        let start = self.bump().span;
        let name = self.expect_ident("state name")?;
        self.expect(TokenKind::Colon, "`:`")?;
        self.expect_word("like")?;
        self.expect_word("param")?;
        let init = self.decl_default()?;
        Ok(StateDecl {
            name,
            init,
            span: join(start, self.prev),
        })
    }

    /// Mở một mức lồng; vượt `MAX_DEPTH` thì lỗi `NestingTooDeep` tại token hiện tại.
    /// Lỗi dừng cả lượt phân tích, nên đường lỗi không cần trả mức.
    fn enter(&mut self) -> PResult<()> {
        if self.depth >= MAX_DEPTH {
            return Err(ParseError {
                kind: ParseErrorKind::NestingTooDeep { limit: MAX_DEPTH },
                span: self.span(),
            });
        }
        self.depth += 1;
        Ok(())
    }

    /// Gọi trước khi dựng một nút có con cao nhất `tallest_child`: ghi chiều cao của nút vào
    /// `height`; vượt `MAX_EXPR_HEIGHT` thì lỗi `ExprTooDeep` tại token hiện tại. Kiểm lúc
    /// dựng nút nên cây dang dở khi báo lỗi cũng không cao.
    fn node(&mut self, tallest_child: usize) -> PResult<()> {
        if tallest_child >= MAX_EXPR_HEIGHT {
            return Err(ParseError {
                kind: ParseErrorKind::ExprTooDeep {
                    limit: MAX_EXPR_HEIGHT,
                },
                span: self.span(),
            });
        }
        self.height = tallest_child + 1;
        Ok(())
    }

    /// `{ câu* }`; trả về các câu và span của `}`. Một mức lồng.
    fn block(&mut self, ctx: Ctx) -> PResult<(Vec<Stmt>, Span)> {
        self.enter()?;
        let r = self.block_body(ctx)?;
        self.depth -= 1;
        Ok(r)
    }

    fn block_body(&mut self, ctx: Ctx) -> PResult<(Vec<Stmt>, Span)> {
        self.expect(TokenKind::LBrace, "`{`")?;
        let mut body = Vec::new();
        loop {
            self.skip_newlines();
            if *self.peek() == TokenKind::RBrace {
                return Ok((body, self.bump().span));
            }
            if *self.peek() == TokenKind::Eof {
                return self.err("statement or `}`");
            }
            body.push(self.stmt(ctx)?);
            self.end_stmt()?;
        }
    }

    fn stmt(&mut self, ctx: Ctx) -> PResult<Stmt> {
        let start = self.span();
        // `tên:` trước mọi từ khóa ngữ cảnh: không câu nào có dạng `từ_khóa :` nên không mơ hồ.
        if self.at_field_start() {
            return Ok(Stmt::Field(self.field()?));
        }
        if (self.is_word("input") || self.is_word("output"))
            && matches!(self.peek_at(1), TokenKind::Ident(_))
            && *self.peek_at(2) == TokenKind::Colon
        {
            // Khối `train` chỉ có cổng `input`: dữ liệu, không phải tham số.
            if ctx != Ctx::Infer && !(ctx == Ctx::Train && self.is_word("input")) {
                return self.err(
                    "statement (`output` is only allowed in `infer`, `input` in `infer` and `train`)",
                );
            }
            let dir = if self.is_word("input") {
                PortDir::Input
            } else {
                PortDir::Output
            };
            self.bump();
            let name = self.expect_ident("port name")?;
            self.expect(TokenKind::Colon, "`:`")?;
            let ty = self.type_expr()?;
            return Ok(Stmt::Port {
                dir,
                name,
                ty,
                span: join(start, self.prev),
            });
        }
        // `repeat`, `sequence`, `after` chỉ là từ khóa khi token sau không biến câu thành phép
        // gán vào tên đó (`after = a`): `repeat` trừ khi theo sau là `=`; hai từ kia phải
        // đứng trước một tên.
        if self.is_word("repeat") && *self.peek_at(1) != TokenKind::Eq {
            self.bump();
            let count = self.expr(true)?;
            self.expect_word("times")?;
            let (body, end) = self.block(ctx)?;
            return Ok(Stmt::Repeat {
                count,
                body,
                span: join(start, end),
            });
        }
        if self.is_word("stop") && self.word_at(1, "when") {
            self.bump();
            self.bump();
            let cond = self.expr(false)?;
            return Ok(Stmt::StopWhen {
                cond,
                span: join(start, self.prev),
            });
        }
        if self.is_word("sequence") && matches!(self.peek_at(1), TokenKind::Ident(_)) {
            self.bump();
            let name = self.expect_ident("sequence name")?;
            self.expect_word("from")?;
            let from = self.expr(true)?;
            let (body, end) = self.block(ctx)?;
            return Ok(Stmt::Sequence {
                name,
                from,
                body,
                span: join(start, end),
            });
        }
        if self.is_word("after") && matches!(self.peek_at(1), TokenKind::Ident(_)) {
            self.bump();
            let event = self.expect_ident("event name")?;
            let (body, end) = self.block(ctx)?;
            return Ok(Stmt::After {
                event,
                body,
                span: join(start, end),
            });
        }
        // Pair-dest `(a, b) = ...` (chỉ topk dùng, đúng 2 đích): thử đoán
        // trước đường biểu thức thường. Checkpoint gồm đúng các field của
        // Parser (`pos`/`prev`/`depth`/`height`); chỉ commit khi thấy `,` sau tên
        // đầu — chưa commit (tên đầu không phải Ident, lỗi `enter`, hay
        // sau tên đầu không có `,`) thì khôi phục nguyên vẹn và đi đường
        // cũ, kể cả lỗi cú pháp cũ. Sau commit mọi lỗi lan truyền thật.
        // Mở ngoặc pair-dest tính một mức lồng như nhóm ngoặc trong `atom`,
        // thả mức sau `)` trước `=`/giá trị (như `atom` thả trước hậu tố).
        if *self.peek() == TokenKind::LParen {
            let checkpoint = (self.pos, self.prev, self.depth, self.height);
            self.bump();
            if self.enter().is_ok()
                && let Ok(first) = self.expect_ident("identifier")
                && *self.peek() == TokenKind::Comma
            {
                self.bump();
                let second = self.expect_ident("identifier")?;
                self.expect(TokenKind::RParen, "`)`")?;
                self.depth -= 1;
                self.expect(TokenKind::Eq, "`=`")?;
                let value = self.expr(false)?;
                return Ok(Stmt::AssignPair {
                    targets: vec![first, second],
                    value,
                    span: join(start, self.prev),
                });
            }
            self.pos = checkpoint.0;
            self.prev = checkpoint.1;
            self.depth = checkpoint.2;
            self.height = checkpoint.3;
        }
        let e = self.expr(false)?;
        if *self.peek() == TokenKind::Eq {
            if !matches!(e.kind, ExprKind::Name(_) | ExprKind::Member { .. }) {
                return Err(ParseError {
                    kind: ParseErrorKind::Expected {
                        expected: "name or member before `=`".to_string(),
                        found: "expression".to_string(),
                    },
                    span: e.span,
                });
            }
            self.bump();
            let value = self.expr(false)?;
            return Ok(Stmt::Assign {
                target: e,
                value,
                span: join(start, self.prev),
            });
        }
        Ok(Stmt::Expr(e))
    }

    /// `tên: kiểu`, `tên: kiểu = giá trị` hoặc `tên: giá trị`.
    fn field(&mut self) -> PResult<Field> {
        let name = self.expect_ident("field name")?;
        self.expect(TokenKind::Colon, "`:`")?;
        let is_type = matches!(self.peek(), TokenKind::Dtype(_));
        let (ty, value) = if is_type {
            let ty = self.type_expr()?;
            let value = if *self.peek() == TokenKind::Eq {
                self.bump();
                Some(self.expr(false)?)
            } else {
                None
            };
            (Some(ty), value)
        } else {
            (None, Some(self.expr(false)?))
        };
        Ok(Field {
            span: join(name.span, self.prev),
            name,
            ty,
            value,
        })
    }

    /// Tên kiểu rồi `[ chiều, ... ]` tùy chọn.
    fn type_expr(&mut self) -> PResult<TypeExpr> {
        let dtype = match self.peek().clone() {
            TokenKind::Dtype(s) => {
                let span = self.bump().span;
                Ident { name: s, span }
            }
            _ => return self.err("type"),
        };
        let mut dims = None;
        if *self.peek() == TokenKind::LBracket {
            self.bump();
            let mut ds = Vec::new();
            if *self.peek() == TokenKind::RBracket {
                self.bump();
            } else {
                loop {
                    ds.push(self.dim()?);
                    match self.peek() {
                        TokenKind::Comma => {
                            self.bump();
                        }
                        TokenKind::RBracket => {
                            self.bump();
                            break;
                        }
                        _ => return self.err("`,` or `]`"),
                    }
                }
            }
            dims = Some(ds);
        }
        Ok(TypeExpr {
            span: join(dtype.span, self.prev),
            dtype,
            dims,
        })
    }

    fn dim(&mut self) -> PResult<Dim> {
        match self.peek().clone() {
            TokenKind::Int(v) => {
                let span = self.bump().span;
                Ok(Dim::Fixed { value: v, span })
            }
            TokenKind::Ident(_) => {
                let name = self.expect_ident("dimension")?;
                let mut max = None;
                if *self.peek() == TokenKind::Le {
                    self.bump();
                    match self.peek().clone() {
                        TokenKind::Int(v) => {
                            self.bump();
                            max = Some(v);
                        }
                        _ => return self.err("integer bound"),
                    }
                }
                Ok(Dim::Named {
                    span: join(name.span, self.prev),
                    name,
                    max,
                })
            }
            _ => self.err("dimension"),
        }
    }

    /// `expr := sum (cmp_op sum)?`. `ns`: cấm cấu trúc `Tên { ... }`.
    /// Một mức lồng cho chính biểu thức; các mức của toán tử số học và ngoặc
    /// nằm trong `sum`/`term`/`unary`/`atom`.
    fn expr(&mut self, ns: bool) -> PResult<Expr> {
        self.enter()?;
        let e = self.expr_body(ns)?;
        self.depth -= 1;
        Ok(e)
    }

    fn expr_body(&mut self, ns: bool) -> PResult<Expr> {
        let lhs = self.sum(ns)?;
        let op = match self.peek() {
            TokenKind::EqEq => BinOp::Eq,
            TokenKind::NotEq => BinOp::NotEq,
            TokenKind::Lt => BinOp::Lt,
            TokenKind::Le => BinOp::Le,
            TokenKind::Gt => BinOp::Gt,
            TokenKind::Ge => BinOp::Ge,
            _ => return Ok(lhs),
        };
        self.bump();
        let left = self.height;
        let rhs = self.sum(ns)?;
        self.node(left.max(self.height))?;
        let span = join(lhs.span, rhs.span);
        Ok(Expr {
            kind: ExprKind::Binary {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            },
            span,
        })
    }

    /// `sum := term (("+" | "-") term)*`, kết hợp trái.
    /// Mỗi toán tử trong chuỗi chiếm một mức lồng tới hết chuỗi:
    /// cây lồng trái sâu bằng số toán tử.
    fn sum(&mut self, ns: bool) -> PResult<Expr> {
        let mut lhs = self.term(ns)?;
        let mut opened = 0usize;
        loop {
            let op = match self.peek() {
                TokenKind::Plus => BinOp::Add,
                TokenKind::Minus => BinOp::Sub,
                _ => break,
            };
            self.enter()?;
            opened += 1;
            self.bump();
            let left = self.height;
            let rhs = match self.term(ns) {
                Ok(r) => r,
                Err(e) => {
                    self.depth -= opened;
                    return Err(e);
                }
            };
            self.node(left.max(self.height))?;
            let span = join(lhs.span, rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        self.depth -= opened;
        Ok(lhs)
    }

    /// `term := unary (("*" | "/" | "@") unary)*`, kết hợp trái;
    /// đếm mức như `sum`. `@` là `BinOp::MatMul`, cùng bậc với `*`
    /// và `/`: `a @ b * c` là `(a @ b) * c`, `a + b @ c` là `a + (b @ c)`.
    fn term(&mut self, ns: bool) -> PResult<Expr> {
        let mut lhs = self.unary(ns)?;
        let mut opened = 0usize;
        loop {
            let op = match self.peek() {
                TokenKind::Star => BinOp::Mul,
                TokenKind::Slash => BinOp::Div,
                TokenKind::At => BinOp::MatMul,
                _ => break,
            };
            self.enter()?;
            opened += 1;
            self.bump();
            let left = self.height;
            let rhs = match self.unary(ns) {
                Ok(r) => r,
                Err(e) => {
                    self.depth -= opened;
                    return Err(e);
                }
            };
            self.node(left.max(self.height))?;
            let span = join(lhs.span, rhs.span);
            lhs = Expr {
                kind: ExprKind::Binary {
                    op,
                    lhs: Box::new(lhs),
                    rhs: Box::new(rhs),
                },
                span,
            };
        }
        self.depth -= opened;
        Ok(lhs)
    }

    /// `unary := "-" unary | "keep" postfix | postfix`.
    /// Mỗi `-` một mức. `keep a + b` là `(keep a) + b`; `keep -x` là lỗi
    /// vì toán hạng của `keep` chỉ là `postfix`. `keep` không đứng trước một
    /// `postfix` hay `-` là tên thường: `keep = a`, `b = keep + a`, `copy(keep)`.
    fn unary(&mut self, ns: bool) -> PResult<Expr> {
        if *self.peek() == TokenKind::Minus {
            let start = self.bump().span;
            self.enter()?;
            let inner = match self.unary(ns) {
                Ok(e) => e,
                Err(e) => {
                    self.depth -= 1;
                    return Err(e);
                }
            };
            self.depth -= 1;
            self.node(self.height)?;
            let span = join(start, inner.span);
            return Ok(Expr {
                kind: ExprKind::Neg(Box::new(inner)),
                span,
            });
        }
        // `keep` là toán tử khi token sau mở được một `postfix` (đúng các nhánh của `atom`).
        // `-` cũng đi đường này để `keep -x` vẫn là lỗi, không thành phép trừ.
        if self.is_word("keep")
            && matches!(
                self.peek_at(1),
                TokenKind::Ident(_)
                    | TokenKind::Int(_)
                    | TokenKind::Float(_)
                    | TokenKind::Str(_)
                    | TokenKind::LParen
                    | TokenKind::Minus
            )
        {
            let start = self.bump().span;
            let inner = self.postfix(ns)?;
            self.node(self.height)?;
            let span = join(start, inner.span);
            return Ok(Expr {
                kind: ExprKind::Keep(Box::new(inner)),
                span,
            });
        }
        self.postfix(ns)
    }

    /// Mỗi hậu tố bọc `e` thêm một tầng Box (Drop đệ quy theo tầng), nên mỗi hậu tố
    /// là một mức lồng cho tới hết chuỗi.
    fn postfix(&mut self, ns: bool) -> PResult<Expr> {
        let mut e = self.atom(ns)?;
        let mut opened = 0usize;
        loop {
            if matches!(self.peek(), TokenKind::Dot | TokenKind::LParen) {
                self.enter()?;
                opened += 1;
            }
            match self.peek() {
                TokenKind::Dot => {
                    self.bump();
                    let member = self.expect_ident("member name")?;
                    self.node(self.height)?;
                    let span = join(e.span, member.span);
                    e = Expr {
                        kind: ExprKind::Member {
                            base: Box::new(e),
                            member,
                        },
                        span,
                    };
                }
                TokenKind::LParen => {
                    self.bump();
                    let is_cast = matches!(&e.kind, ExprKind::Name(n) if n == "cast");
                    let is_save = matches!(&e.kind, ExprKind::Name(n) if n == "save_checkpoint");
                    // Nút lời gọi cao hơn cả callee lẫn mọi đối số.
                    let mut tallest = self.height;
                    let mut args = Vec::new();
                    if *self.peek() == TokenKind::RParen {
                        self.bump();
                    } else {
                        loop {
                            // Đích của cast là
                            // tên dtype, parse riêng ở đối số thứ hai thành Name cho
                            // typeck; token Dtype vẫn bị cấm ở mọi vị trí biểu thức khác.
                            if is_cast && args.len() == 1 {
                                if let TokenKind::Dtype(s) = self.peek().clone() {
                                    let span = self.bump().span;
                                    self.node(0)?;
                                    args.push(Expr {
                                        kind: ExprKind::Name(s),
                                        span,
                                    });
                                } else {
                                    args.push(self.expr(false)?);
                                }
                            } else if is_save && !args.is_empty() && self.at_named_arg() {
                                args.push(self.named_arg()?);
                            } else {
                                args.push(self.expr(false)?);
                            }
                            tallest = tallest.max(self.height);
                            match self.peek() {
                                TokenKind::Comma => {
                                    self.bump();
                                }
                                TokenKind::RParen => {
                                    self.bump();
                                    break;
                                }
                                _ => return self.err("`,` or `)`"),
                            }
                        }
                    }
                    self.node(tallest)?;
                    let span = join(e.span, self.prev);
                    e = Expr {
                        kind: ExprKind::Call {
                            callee: Box::new(e),
                            args,
                        },
                        span,
                    };
                }
                _ => {
                    self.depth -= opened;
                    return Ok(e);
                }
            }
        }
    }

    fn at_named_arg(&self) -> bool {
        matches!(self.peek(), TokenKind::Ident(_)) && *self.peek_at(1) == TokenKind::Colon
    }

    /// `tên: biểu thức` ở vị trí đối số.
    fn named_arg(&mut self) -> PResult<Expr> {
        let name = self.expect_ident("argument name")?;
        self.expect(TokenKind::Colon, "`:`")?;
        let value = self.expr(false)?;
        self.node(self.height)?;
        let span = join(name.span, value.span);
        Ok(Expr {
            kind: ExprKind::Named {
                name,
                value: Box::new(value),
            },
            span,
        })
    }

    fn atom(&mut self, ns: bool) -> PResult<Expr> {
        // Lá (literal, tên) cao 1; nhóm ngoặc, đại lượng và struct literal ghi lại bên dưới.
        self.height = 1;
        match self.peek().clone() {
            TokenKind::LParen => {
                // Nhóm ngoặc: đúng một mức lồng cho cả nhóm; không có nút
                // `Paren`; biểu thức trong ngoặc được trả nguyên, span từ `(` đến `)`.
                // Dùng expr_body để không cộng thêm mức của chính `expr` bên trong.
                // Trong ngoặc cho phép lại struct literal (đối số lời gọi).
                let start = self.bump().span;
                self.enter()?;
                let inner = match self.expr_body(false) {
                    Ok(e) => e,
                    Err(e) => {
                        self.depth -= 1;
                        return Err(e);
                    }
                };
                let end = match self.expect(TokenKind::RParen, "`)`") {
                    Ok(s) => s,
                    Err(e) => {
                        self.depth -= 1;
                        return Err(e);
                    }
                };
                self.depth -= 1;
                let mut inner = inner;
                inner.span = join(start, end);
                Ok(inner)
            }
            TokenKind::Int(v) => {
                let span = self.bump().span;
                let int = Expr {
                    kind: ExprKind::Int(v),
                    span,
                };
                if let TokenKind::Ident(u) = self.peek().clone()
                    && UNITS.contains(&u.as_str())
                {
                    let uspan = self.bump().span;
                    self.node(self.height)?;
                    let unit = Ident {
                        name: u,
                        span: uspan,
                    };
                    return Ok(Expr {
                        kind: ExprKind::Quantity {
                            value: Box::new(int),
                            unit,
                        },
                        span: join(span, uspan),
                    });
                }
                Ok(int)
            }
            TokenKind::Float(v) => {
                let span = self.bump().span;
                Ok(Expr {
                    kind: ExprKind::Float(v),
                    span,
                })
            }
            TokenKind::Str(s) => {
                let span = self.bump().span;
                Ok(Expr {
                    kind: ExprKind::Str(s),
                    span,
                })
            }
            TokenKind::Ident(s) => {
                let span = self.bump().span;
                if s == "true" || s == "false" {
                    return Ok(Expr {
                        kind: ExprKind::Bool(s == "true"),
                        span,
                    });
                }
                if !ns && *self.peek() == TokenKind::LBrace {
                    return self.struct_lit(Ident { name: s, span });
                }
                Ok(Expr {
                    kind: ExprKind::Name(s),
                    span,
                })
            }
            // Tên dtype ở vị trí biểu thức là lỗi cú pháp: token
            // `Dtype` không có nhánh ở đây nên rơi vào `err` bên dưới.
            _ => self.err("expression"),
        }
    }

    /// `Tên { trường (, | Newline) ... }`; Newline trong ngoặc bị bỏ qua.
    fn struct_lit(&mut self, name: Ident) -> PResult<Expr> {
        self.enter()?;
        let e = self.struct_lit_body(name)?;
        self.depth -= 1;
        Ok(e)
    }

    fn struct_lit_body(&mut self, name: Ident) -> PResult<Expr> {
        self.expect(TokenKind::LBrace, "`{`")?;
        let mut fields = Vec::new();
        // Nút struct literal cao hơn giá trị field cao nhất.
        let mut tallest = 0usize;
        let end = loop {
            self.skip_newlines();
            if *self.peek() == TokenKind::RBrace {
                break self.bump().span;
            }
            if !self.at_field_start() {
                return self.err("field or `}`");
            }
            let field = self.field()?;
            // Field chỉ có kiểu không dựng biểu thức nên `height` còn là giá trị cũ.
            if field.value.is_some() {
                tallest = tallest.max(self.height);
            }
            fields.push(field);
            match self.peek() {
                TokenKind::Comma => {
                    self.bump();
                }
                TokenKind::Newline | TokenKind::RBrace => {}
                _ => return self.err("`,`, end of line or `}`"),
            }
        };
        self.node(tallest)?;
        let span = join(name.span, end);
        Ok(Expr {
            kind: ExprKind::StructLit { name, fields },
            span,
        })
    }
}

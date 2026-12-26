//! Khung chẩn đoán: tiền tố, trục trách nhiệm, trục thời điểm, và định dạng khối lỗi.
//!
//! Kiểu `Code`, hằng mã và bảng `REGISTERED` nằm ở [`crate::codes`] (nguồn
//! duy nhất); module này re-export với đường dẫn cũ `diag::codes`,
//! `diag::REGISTERED`, `diag::lookup`. Ánh xạ tiền tố -> trách nhiệm là cố định:
//! U->USER, D->DATA, H->HARDWARE, R->HARDWARE, N->UNSUPPORTED,
//! X->COMPILER, ICE->COMPILER (xem `Prefix::responsibility`).

use std::fmt;

pub use crate::codes::consts as codes;

/// Bảy tiền tố mã lỗi theo nguyên nhân.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Prefix {
    U,
    D,
    H,
    R,
    N,
    X,
    Ice,
}

impl Prefix {
    pub const ALL: [Prefix; 7] = [
        Prefix::U,
        Prefix::D,
        Prefix::H,
        Prefix::R,
        Prefix::N,
        Prefix::X,
        Prefix::Ice,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Prefix::U => "U",
            Prefix::D => "D",
            Prefix::H => "H",
            Prefix::R => "R",
            Prefix::N => "N",
            Prefix::X => "X",
            Prefix::Ice => "ICE",
        }
    }

    /// Trách nhiệm cố định theo tiền tố: không ngoại lệ.
    pub const fn responsibility(self) -> Responsibility {
        match self {
            Prefix::U => Responsibility::User,
            Prefix::D => Responsibility::Data,
            Prefix::H | Prefix::R => Responsibility::Hardware,
            Prefix::N => Responsibility::Unsupported,
            Prefix::X | Prefix::Ice => Responsibility::Compiler,
        }
    }
}

impl fmt::Display for Prefix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Trục trách nhiệm (LOCK-4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Responsibility {
    User,
    Data,
    Hardware,
    Compiler,
    Unsupported,
}

impl Responsibility {
    pub const ALL: [Responsibility; 5] = [
        Responsibility::User,
        Responsibility::Data,
        Responsibility::Hardware,
        Responsibility::Compiler,
        Responsibility::Unsupported,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Responsibility::User => "USER",
            Responsibility::Data => "DATA",
            Responsibility::Hardware => "HARDWARE",
            Responsibility::Compiler => "COMPILER",
            Responsibility::Unsupported => "UNSUPPORTED",
        }
    }
}

impl fmt::Display for Responsibility {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Trục thời điểm phát hiện (LOCK-4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Phase {
    Compile,
    Runtime,
}

impl Phase {
    pub const ALL: [Phase; 2] = [Phase::Compile, Phase::Runtime];

    pub const fn as_str(self) -> &'static str {
        match self {
            Phase::Compile => "compile",
            Phase::Runtime => "runtime",
        }
    }
}

impl fmt::Display for Phase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Mã lỗi (định nghĩa ở `crate::codes`).
pub use crate::codes::Code;

/// Một mã đã đăng ký (định nghĩa ở `crate::codes`).
pub use crate::codes::Registered;

/// Bảng mã đã đăng ký (nguồn ở `crate::codes`).
pub use crate::codes::REGISTERED;

/// Một chẩn đoán: mã, hai trục, tiêu đề và các trường theo thứ tự thêm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    code: Code,
    responsibility: Responsibility,
    phase: Phase,
    headline: String,
    fields: Vec<(String, String)>,
}

impl Diagnostic {
    pub fn new(
        code: Code,
        responsibility: Responsibility,
        phase: Phase,
        headline: impl Into<String>,
    ) -> Diagnostic {
        Diagnostic {
            code,
            responsibility,
            phase,
            headline: headline.into(),
            fields: Vec::new(),
        }
    }

    /// Thêm trường theo đúng thứ tự gọi.
    pub fn with_field(mut self, name: impl Into<String>, value: impl Into<String>) -> Diagnostic {
        self.fields.push((name.into(), value.into()));
        self
    }

    pub fn code(&self) -> Code {
        self.code
    }

    pub fn responsibility(&self) -> Responsibility {
        self.responsibility
    }

    pub fn phase(&self) -> Phase {
        self.phase
    }

    pub fn headline(&self) -> &str {
        &self.headline
    }

    pub fn fields(&self) -> &[(String, String)] {
        &self.fields
    }

    /// Khối hiển thị: dòng đầu "MÃ: tiêu đề"; kế đó "  responsibility: X", "  phase: Y";
    /// rồi mỗi trường "  tên: giá trị" theo thứ tự. Các dòng nối bằng '\n', KHÔNG có '\n' cuối.
    pub fn render(&self) -> String {
        let mut out = format!(
            "{}: {}\n  responsibility: {}\n  phase: {}",
            self.code,
            self.headline,
            self.responsibility.as_str(),
            self.phase.as_str()
        );
        for (name, value) in &self.fields {
            out.push_str("\n  ");
            out.push_str(name);
            out.push_str(": ");
            out.push_str(value);
        }
        out
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render())
    }
}

/// Hàng đăng ký của `code`, hoặc None nếu chưa đăng ký (nguồn ở `crate::codes`).
pub use crate::codes::lookup;

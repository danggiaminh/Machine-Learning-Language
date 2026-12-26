//! Định dạng file token `.tok`.
//!
//! Byte layout (mọi số nguyên little-endian):
//! - byte 0..8: magic `MLLTOK01`
//! - byte 8..12: version `u32` LE, hiện là 1
//! - byte 12..16: reserved `u32` LE, hiện là 0
//! - byte 16..: payload, dãy `i64` little-endian (rỗng hợp lệ)
//!
//! Ghi trực tiếp bằng `fs::write` trên toàn bộ bytes đã dựng trong bộ nhớ:
//! **không atomic** (trùng tên bị ghi đè, ghi dở có thể để lại
//! file cắt cụt). Checkpoint ở [`crate::checkpoint`] mới ghi nguyên tử.
//!
//! Mọi lỗi định dạng/I/O mang mã `D-0405` (đăng ký trong [`crate::codes`],
//! họ D-04xx): loại lỗi
//! cụ thể phân biệt qua [`TokErrorKind`], mã chẩn đoán chỉ cho nhóm.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::codes;
use crate::diag::{Code, Diagnostic, Responsibility};

/// Magic 8 byte ở đầu file `.tok`.
pub const TOK_MAGIC: [u8; 8] = *b"MLLTOK01";
/// Version định dạng hiện hành.
pub const TOK_VERSION: u32 = 1;
/// Kích thước header: magic + version + reserved.
pub const TOK_HEADER_LEN: usize = 16;

/// Loại lỗi của [`read_tok`]/[`write_tok`], không mang dữ liệu kèm theo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TokErrorKind {
    /// Không đọc/ghi được file, gồm hết bộ nhớ khi đọc (kèm đường dẫn và `io::Error` trong
    /// [`TokError::Io`]).
    Io,
    /// 8 byte đầu khác [`TOK_MAGIC`].
    BadMagic,
    /// Version khác [`TOK_VERSION`].
    UnsupportedVersion,
    /// Trường reserved khác 0.
    NonZeroReserved,
    /// File ngắn hơn [`TOK_HEADER_LEN`] byte.
    TruncatedHeader,
    /// Payload không chia hết 8 byte (cắt giữa một `i64`).
    TruncatedPayload,
}

impl TokErrorKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            TokErrorKind::Io => "io",
            TokErrorKind::BadMagic => "bad_magic",
            TokErrorKind::UnsupportedVersion => "unsupported_version",
            TokErrorKind::NonZeroReserved => "nonzero_reserved",
            TokErrorKind::TruncatedHeader => "truncated_header",
            TokErrorKind::TruncatedPayload => "truncated_payload",
        }
    }
}

/// Lỗi đọc/ghi file `.tok`; phân biệt nguyên nhân bằng [`TokError::kind`].
#[derive(Debug)]
pub enum TokError {
    Io {
        path: PathBuf,
        error: std::io::Error,
    },
    BadMagic {
        found: [u8; 8],
    },
    UnsupportedVersion {
        found: u32,
    },
    NonZeroReserved {
        found: u32,
    },
    TruncatedHeader {
        actual_len: usize,
    },
    TruncatedPayload {
        payload_len: usize,
    },
}

impl TokError {
    pub const fn kind(&self) -> TokErrorKind {
        match self {
            TokError::Io { .. } => TokErrorKind::Io,
            TokError::BadMagic { .. } => TokErrorKind::BadMagic,
            TokError::UnsupportedVersion { .. } => TokErrorKind::UnsupportedVersion,
            TokError::NonZeroReserved { .. } => TokErrorKind::NonZeroReserved,
            TokError::TruncatedHeader { .. } => TokErrorKind::TruncatedHeader,
            TokError::TruncatedPayload { .. } => TokErrorKind::TruncatedPayload,
        }
    }

    fn io(path: &Path, error: std::io::Error) -> TokError {
        TokError::Io {
            path: path.to_path_buf(),
            error,
        }
    }

    /// Mã chẩn đoán của mọi lỗi tok: `D-0405` (xem [`crate::codes`]).
    pub fn code(&self) -> Code {
        codes::consts::D_0405
    }

    /// Ánh xạ duy nhất lỗi -> mã, khuôn với `PagedCode::to_code` của paged.
    pub fn to_code(&self) -> Code {
        self.code()
    }

    pub fn headline(&self) -> &'static str {
        match self.kind() {
            TokErrorKind::Io => "cannot read or write tok file",
            TokErrorKind::BadMagic => "tok file has wrong magic",
            TokErrorKind::UnsupportedVersion => "tok file version is not supported",
            TokErrorKind::NonZeroReserved => "tok file reserved field is not zero",
            TokErrorKind::TruncatedHeader => "tok file header is truncated",
            TokErrorKind::TruncatedPayload => "tok file payload ends mid-token",
        }
    }

    /// Chẩn đoán qua bảng đăng ký [`codes::lookup`] như mẫu layout.rs. Lỗi I/O nêu đường dẫn
    /// trong headline; nguyên nhân hệ điều hành ở trường `io`.
    pub fn diagnostic(&self) -> Diagnostic {
        let entry =
            codes::lookup(self.code()).expect("D-0405 must be registered in codes::REGISTERED");
        let headline = match self {
            TokError::Io { path, .. } => format!("{} {}", self.headline(), path.display()),
            _ => self.headline().to_string(),
        };
        let mut d = Diagnostic::new(entry.code, Responsibility::Data, entry.phase, headline)
            .with_field("kind", self.kind().as_str());
        d = match self {
            TokError::Io { error, .. } => d.with_field("io", error.to_string()),
            TokError::BadMagic { found } => d.with_field("found_magic", hex8(found)),
            TokError::UnsupportedVersion { found } => {
                d.with_field("found_version", found.to_string())
            }
            TokError::NonZeroReserved { found } => {
                d.with_field("found_reserved", found.to_string())
            }
            TokError::TruncatedHeader { actual_len } => d
                .with_field("actual_len", actual_len.to_string())
                .with_field("expected_at_least", TOK_HEADER_LEN.to_string()),
            TokError::TruncatedPayload { payload_len } => {
                d.with_field("payload_len", payload_len.to_string())
            }
        };
        d
    }
}

fn hex8(bytes: &[u8; 8]) -> String {
    let mut s = String::with_capacity(16);
    for b in bytes.iter() {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

impl fmt::Display for TokError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code(), self.headline())?;
        match self {
            TokError::Io { path, error } => write!(f, " {}: {error}", path.display()),
            TokError::BadMagic { found } => write!(f, ": found magic {}", hex8(found)),
            TokError::UnsupportedVersion { found } => write!(f, ": found version {found}"),
            TokError::NonZeroReserved { found } => write!(f, ": found reserved {found}"),
            TokError::TruncatedHeader { actual_len } => {
                write!(
                    f,
                    ": file has {actual_len} bytes, header needs {TOK_HEADER_LEN}"
                )
            }
            TokError::TruncatedPayload { payload_len } => {
                write!(f, ": payload has {payload_len} bytes, not a multiple of 8")
            }
        }
    }
}

impl std::error::Error for TokError {}

/// Ghi `tokens` ra `path` theo định dạng `.tok` trong doc module.
///
/// Ghi **trực tiếp, không atomic**: dựng toàn bộ bytes (header + payload
/// `i64` LE) trong bộ nhớ rồi `fs::write` một lần, tạo file mới hoặc ghi đè
/// như `fs::write`. Lỗi I/O trả [`TokError::Io`].
pub fn write_tok(path: &Path, tokens: &[i64]) -> Result<(), TokError> {
    let mut bytes = Vec::with_capacity(TOK_HEADER_LEN + tokens.len() * 8);
    bytes.extend_from_slice(&TOK_MAGIC);
    bytes.extend_from_slice(&TOK_VERSION.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    for &t in tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    std::fs::write(path, &bytes).map_err(|e| TokError::io(path, e))
}

/// Đọc file `.tok` ở `path`.
///
/// Kiểm tra theo thứ tự: file tối thiểu [`TOK_HEADER_LEN`] byte
/// ([`TokErrorKind::TruncatedHeader`]), magic ([`TokErrorKind::BadMagic`]),
/// version == 1 ([`TokErrorKind::UnsupportedVersion`]), reserved == 0
/// ([`TokErrorKind::NonZeroReserved`]), payload chia hết 8
/// ([`TokErrorKind::TruncatedPayload`]). Payload rỗng hợp lệ, trả `vec![]`.
/// Cả file được đọc trước mọi phép kiểm; lỗi đọc hay hết bộ nhớ là
/// [`TokErrorKind::Io`], nêu đường dẫn và nguyên nhân.
pub fn read_tok(path: &Path) -> Result<Vec<i64>, TokError> {
    let bytes = std::fs::read(path).map_err(|e| TokError::io(path, e))?;
    if bytes.len() < TOK_HEADER_LEN {
        return Err(TokError::TruncatedHeader {
            actual_len: bytes.len(),
        });
    }
    let mut found = [0u8; 8];
    found.copy_from_slice(&bytes[0..8]);
    if found != TOK_MAGIC {
        return Err(TokError::BadMagic { found });
    }
    let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if version != TOK_VERSION {
        return Err(TokError::UnsupportedVersion { found: version });
    }
    let reserved = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    if reserved != 0 {
        return Err(TokError::NonZeroReserved { found: reserved });
    }
    let payload = &bytes[TOK_HEADER_LEN..];
    if payload.len() % 8 != 0 {
        return Err(TokError::TruncatedPayload {
            payload_len: payload.len(),
        });
    }
    // `with_capacity` hủy cả tiến trình khi hết bộ nhớ; bản sao thứ hai của payload có thể
    // lớn bằng file nên phải cấp phát được phép lỗi.
    let mut tokens: Vec<i64> = Vec::new();
    tokens
        .try_reserve_exact(payload.len() / 8)
        .map_err(|_| TokError::io(path, std::io::ErrorKind::OutOfMemory.into()))?;
    for chunk in payload.as_chunks::<8>().0 {
        tokens.push(i64::from_le_bytes(*chunk));
    }
    Ok(tokens)
}

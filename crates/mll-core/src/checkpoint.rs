//! Định dạng checkpoint `.ckpt`: các tensor đặt tên cùng dtype/shape/data thô.
//!
//! Byte layout (mọi số nguyên little-endian):
//! - byte 0..8: magic `MLLCKP01`
//! - byte 8..12: version `u32` LE, hiện là 1
//! - byte 12..16: tensor_count `u32` LE
//! - mỗi tensor, lần lượt:
//!   - name_len `u16` LE, rồi name UTF-8 đúng name_len byte (không rỗng)
//!   - dtype_code `i32` LE (mã ABI của [`DType`], xem `DType::code`)
//!   - ndim `u32` LE (≤ 8), rồi shape `i64` LE × ndim (mỗi phần tử ≥ 0;
//!     shape rỗng là scalar, đúng 1 phần tử)
//!   - nbytes `u64` LE, phải bằng tích shape × `DType::size_bytes`
//!   - data thô đúng nbytes
//!
//! File kết thúc đúng sau tensor cuối: còn byte dư là lỗi. Tên tensor phải
//! không rỗng và không trùng ở cả hai phía: `write_checkpoint` từ chối tên
//! trùng khi ghi, còn `read_checkpoint` từ chối file có tên trùng bằng
//! [`CheckpointErrorKind::DuplicateName`] (nên `load_matching` cũng không
//! bao giờ nhận file trùng tên).
//!
//! Mọi lỗi mang mã `D-0406` (đăng ký trong [`crate::codes`], tách khỏi
//! `D-0405` của tok nhưng cùng họ D-04xx): nguyên nhân cụ thể ở
//! [`CheckpointErrorKind`]. Ghi là **nguyên tử** (xem [`write_checkpoint`]).
//!
//! Định dạng KHÔNG có checksum: payload bị sửa một byte sẽ
//! đọc thành dữ liệu sai im lặng miễn là cấu trúc vẫn hợp lệ — tính
//! toàn vẹn do bên ngoài file (đường dẫn tin cậy/kiểm ngoài) bảo đảm,
//! không phải nghĩa vụ của reader.

use std::borrow::Cow;
use std::collections::HashSet;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::codes;
use crate::diag::{Code, Diagnostic, Responsibility};
use crate::dtype::DType;

/// Magic 8 byte ở đầu file `.ckpt`.
pub const CKPT_MAGIC: [u8; 8] = *b"MLLCKP01";
/// Version định dạng hiện hành.
pub const CKPT_VERSION: u32 = 1;
/// Kích thước header: magic + version + tensor_count.
pub const CKPT_HEADER_LEN: usize = 16;
/// Số chiều tối đa của một tensor (khớp `layout::MAX_DIMS`).
pub const CKPT_MAX_DIMS: usize = 8;

/// Một tensor trong checkpoint: tên, dtype, shape và data thô đúng
/// `shape` tích × `dtype.size_bytes()` byte.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointTensor {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<i64>,
    pub data: Vec<u8>,
}

/// Tensor để ghi, mượn được từ nơi đang giữ dữ liệu: lưu checkpoint không cần thêm bộ
/// nhớ cỡ checkpoint.
#[derive(Debug, Clone)]
pub struct CheckpointView<'a> {
    pub name: Cow<'a, str>,
    pub dtype: DType,
    pub shape: Cow<'a, [i64]>,
    pub data: Cow<'a, [u8]>,
}

impl<'a> From<&'a CheckpointTensor> for CheckpointView<'a> {
    fn from(t: &'a CheckpointTensor) -> Self {
        CheckpointView {
            name: Cow::Borrowed(&t.name),
            dtype: t.dtype,
            shape: Cow::Borrowed(&t.shape),
            data: Cow::Borrowed(&t.data),
        }
    }
}

/// Loại lỗi checkpoint, không mang dữ liệu kèm theo.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CheckpointErrorKind {
    Io,
    BadMagic,
    UnsupportedVersion,
    TruncatedHeader,
    /// Một trường của tensor (kể cả data) chạy quá cuối file.
    TruncatedTensor,
    InvalidUtf8Name,
    InvalidDtypeCode,
    InvalidName,
    DuplicateName,
    TooManyDims,
    NegativeShape,
    ShapeOverflow,
    SizeMismatch,
    TrailingBytes,
    TooManyTensors,
    MissingTensor,
    DtypeMismatch,
    ShapeMismatch,
}

impl CheckpointErrorKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            CheckpointErrorKind::Io => "io",
            CheckpointErrorKind::BadMagic => "bad_magic",
            CheckpointErrorKind::UnsupportedVersion => "unsupported_version",
            CheckpointErrorKind::TruncatedHeader => "truncated_header",
            CheckpointErrorKind::TruncatedTensor => "truncated_tensor",
            CheckpointErrorKind::InvalidUtf8Name => "invalid_utf8_name",
            CheckpointErrorKind::InvalidDtypeCode => "invalid_dtype_code",
            CheckpointErrorKind::InvalidName => "invalid_name",
            CheckpointErrorKind::DuplicateName => "duplicate_name",
            CheckpointErrorKind::TooManyDims => "too_many_dims",
            CheckpointErrorKind::NegativeShape => "negative_shape",
            CheckpointErrorKind::ShapeOverflow => "shape_overflow",
            CheckpointErrorKind::SizeMismatch => "size_mismatch",
            CheckpointErrorKind::TrailingBytes => "trailing_bytes",
            CheckpointErrorKind::TooManyTensors => "too_many_tensors",
            CheckpointErrorKind::MissingTensor => "missing_tensor",
            CheckpointErrorKind::DtypeMismatch => "dtype_mismatch",
            CheckpointErrorKind::ShapeMismatch => "shape_mismatch",
        }
    }
}

/// Lỗi đọc/ghi/khớp checkpoint; phân biệt nguyên nhân bằng
/// [`CheckpointError::kind`].
#[derive(Debug)]
pub enum CheckpointError {
    /// Lỗi hệ điều hành (gồm hết bộ nhớ) khi đọc/ghi `path`.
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
    TruncatedHeader {
        actual_len: usize,
    },
    TruncatedTensor {
        tensor_index: usize,
        tensor: Option<String>,
        field: &'static str,
        needed: usize,
        remaining: usize,
    },
    InvalidUtf8Name {
        tensor_index: usize,
    },
    InvalidDtypeCode {
        tensor: String,
        code: i32,
    },
    InvalidName {
        tensor_index: usize,
        reason: &'static str,
    },
    DuplicateName {
        name: String,
    },
    TooManyDims {
        tensor: String,
        ndim: usize,
    },
    NegativeShape {
        tensor: String,
        dim: usize,
        value: i64,
    },
    ShapeOverflow {
        tensor: String,
    },
    /// `expected` là tích shape × elem_size (đã kiểm tràn), `actual` là
    /// nbytes trong file (khi đọc) hoặc `data.len()` (khi ghi).
    SizeMismatch {
        tensor: String,
        expected: u128,
        actual: u128,
    },
    TrailingBytes {
        extra: usize,
    },
    TooManyTensors {
        count: usize,
    },
    MissingTensor {
        name: String,
    },
    DtypeMismatch {
        name: String,
        expected: DType,
        found: DType,
    },
    ShapeMismatch {
        name: String,
        expected: Vec<i64>,
        found: Vec<i64>,
    },
}

impl CheckpointError {
    pub const fn kind(&self) -> CheckpointErrorKind {
        match self {
            CheckpointError::Io { .. } => CheckpointErrorKind::Io,
            CheckpointError::BadMagic { .. } => CheckpointErrorKind::BadMagic,
            CheckpointError::UnsupportedVersion { .. } => CheckpointErrorKind::UnsupportedVersion,
            CheckpointError::TruncatedHeader { .. } => CheckpointErrorKind::TruncatedHeader,
            CheckpointError::TruncatedTensor { .. } => CheckpointErrorKind::TruncatedTensor,
            CheckpointError::InvalidUtf8Name { .. } => CheckpointErrorKind::InvalidUtf8Name,
            CheckpointError::InvalidDtypeCode { .. } => CheckpointErrorKind::InvalidDtypeCode,
            CheckpointError::InvalidName { .. } => CheckpointErrorKind::InvalidName,
            CheckpointError::DuplicateName { .. } => CheckpointErrorKind::DuplicateName,
            CheckpointError::TooManyDims { .. } => CheckpointErrorKind::TooManyDims,
            CheckpointError::NegativeShape { .. } => CheckpointErrorKind::NegativeShape,
            CheckpointError::ShapeOverflow { .. } => CheckpointErrorKind::ShapeOverflow,
            CheckpointError::SizeMismatch { .. } => CheckpointErrorKind::SizeMismatch,
            CheckpointError::TrailingBytes { .. } => CheckpointErrorKind::TrailingBytes,
            CheckpointError::TooManyTensors { .. } => CheckpointErrorKind::TooManyTensors,
            CheckpointError::MissingTensor { .. } => CheckpointErrorKind::MissingTensor,
            CheckpointError::DtypeMismatch { .. } => CheckpointErrorKind::DtypeMismatch,
            CheckpointError::ShapeMismatch { .. } => CheckpointErrorKind::ShapeMismatch,
        }
    }

    fn io(path: &Path, error: std::io::Error) -> CheckpointError {
        CheckpointError::Io {
            path: path.to_path_buf(),
            error,
        }
    }

    /// Mã chẩn đoán của mọi lỗi checkpoint: `D-0406` (xem [`crate::codes`]).
    pub fn code(&self) -> Code {
        codes::consts::D_0406
    }

    /// Ánh xạ duy nhất lỗi -> mã, khuôn với `PagedCode::to_code` của paged.
    pub fn to_code(&self) -> Code {
        self.code()
    }

    pub fn headline(&self) -> &'static str {
        match self.kind() {
            CheckpointErrorKind::Io => "cannot read or write checkpoint file",
            CheckpointErrorKind::BadMagic => "checkpoint file has wrong magic",
            CheckpointErrorKind::UnsupportedVersion => "checkpoint file version is not supported",
            CheckpointErrorKind::TruncatedHeader => "checkpoint file header is truncated",
            CheckpointErrorKind::TruncatedTensor => "checkpoint tensor is truncated",
            CheckpointErrorKind::InvalidUtf8Name => "checkpoint tensor name is not valid UTF-8",
            CheckpointErrorKind::InvalidDtypeCode => "checkpoint tensor has unknown dtype code",
            CheckpointErrorKind::InvalidName => "checkpoint tensor name is invalid",
            CheckpointErrorKind::DuplicateName => "duplicate checkpoint tensor name",
            CheckpointErrorKind::TooManyDims => "checkpoint tensor has too many dimensions",
            CheckpointErrorKind::NegativeShape => "checkpoint tensor shape has a negative entry",
            CheckpointErrorKind::ShapeOverflow => "checkpoint tensor size overflows",
            CheckpointErrorKind::SizeMismatch => {
                "checkpoint tensor byte size does not match shape and dtype"
            }
            CheckpointErrorKind::TrailingBytes => "checkpoint file has trailing bytes",
            CheckpointErrorKind::TooManyTensors => "too many checkpoint tensors",
            CheckpointErrorKind::MissingTensor => "checkpoint is missing a required tensor",
            CheckpointErrorKind::DtypeMismatch => "checkpoint tensor dtype does not match",
            CheckpointErrorKind::ShapeMismatch => "checkpoint tensor shape does not match",
        }
    }

    /// Chẩn đoán qua bảng đăng ký [`codes::lookup`] như mẫu layout.rs. Lỗi I/O nêu đường dẫn
    /// trong headline; nguyên nhân hệ điều hành ở trường `io`.
    pub fn diagnostic(&self) -> Diagnostic {
        let entry =
            codes::lookup(self.code()).expect("D-0406 must be registered in codes::REGISTERED");
        let headline = match self {
            CheckpointError::Io { path, .. } => {
                format!("{} {}", self.headline(), path.display())
            }
            _ => self.headline().to_string(),
        };
        let mut d = Diagnostic::new(entry.code, Responsibility::Data, entry.phase, headline)
            .with_field("kind", self.kind().as_str());
        d = match self {
            CheckpointError::Io { error, .. } => d.with_field("io", error.to_string()),
            CheckpointError::BadMagic { found } => d.with_field("found_magic", hex8(found)),
            CheckpointError::UnsupportedVersion { found } => {
                d.with_field("found_version", found.to_string())
            }
            CheckpointError::TruncatedHeader { actual_len } => d
                .with_field("actual_len", actual_len.to_string())
                .with_field("expected_at_least", CKPT_HEADER_LEN.to_string()),
            CheckpointError::TruncatedTensor {
                tensor_index,
                tensor,
                field,
                needed,
                remaining,
            } => {
                d = d
                    .with_field("tensor_index", tensor_index.to_string())
                    .with_field("field", *field)
                    .with_field("needed", needed.to_string())
                    .with_field("remaining", remaining.to_string());
                match tensor {
                    Some(name) => d.with_field("tensor", name.as_str()),
                    None => d,
                }
            }
            CheckpointError::InvalidUtf8Name { tensor_index } => {
                d.with_field("tensor_index", tensor_index.to_string())
            }
            CheckpointError::InvalidDtypeCode { tensor, code } => d
                .with_field("tensor", tensor.as_str())
                .with_field("dtype_code", code.to_string()),
            CheckpointError::InvalidName {
                tensor_index,
                reason,
            } => d
                .with_field("tensor_index", tensor_index.to_string())
                .with_field("reason", *reason),
            CheckpointError::DuplicateName { name } => d.with_field("tensor", name.as_str()),
            CheckpointError::TooManyDims { tensor, ndim } => d
                .with_field("tensor", tensor.as_str())
                .with_field("ndim", ndim.to_string())
                .with_field("max_ndim", CKPT_MAX_DIMS.to_string()),
            CheckpointError::NegativeShape { tensor, dim, value } => d
                .with_field("tensor", tensor.as_str())
                .with_field("dim", dim.to_string())
                .with_field("value", value.to_string()),
            CheckpointError::ShapeOverflow { tensor } => d.with_field("tensor", tensor.as_str()),
            CheckpointError::SizeMismatch {
                tensor,
                expected,
                actual,
            } => d
                .with_field("tensor", tensor.as_str())
                .with_field("expected_bytes", expected.to_string())
                .with_field("actual_bytes", actual.to_string()),
            CheckpointError::TrailingBytes { extra } => {
                d.with_field("extra_bytes", extra.to_string())
            }
            CheckpointError::TooManyTensors { count } => {
                d.with_field("tensor_count", count.to_string())
            }
            CheckpointError::MissingTensor { name } => d.with_field("tensor", name.as_str()),
            CheckpointError::DtypeMismatch {
                name,
                expected,
                found,
            } => d
                .with_field("tensor", name.as_str())
                .with_field("expected_dtype", expected.name())
                .with_field("found_dtype", found.name()),
            CheckpointError::ShapeMismatch {
                name,
                expected,
                found,
            } => d
                .with_field("tensor", name.as_str())
                .with_field("expected_shape", format_shape(expected))
                .with_field("found_shape", format_shape(found)),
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

fn format_shape(shape: &[i64]) -> String {
    let parts: Vec<String> = shape.iter().map(|n| n.to_string()).collect();
    format!("[{}]", parts.join(", "))
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code(), self.headline())?;
        match self {
            CheckpointError::Io { path, error } => write!(f, " {}: {error}", path.display()),
            CheckpointError::BadMagic { found } => write!(f, ": found magic {}", hex8(found)),
            CheckpointError::UnsupportedVersion { found } => {
                write!(f, ": found version {found}")
            }
            CheckpointError::TruncatedHeader { actual_len } => {
                write!(
                    f,
                    ": file has {actual_len} bytes, header needs {CKPT_HEADER_LEN}"
                )
            }
            CheckpointError::TruncatedTensor {
                tensor_index,
                field,
                needed,
                remaining,
                ..
            } => write!(
                f,
                ": tensor {tensor_index} field {field} needs {needed} bytes, {remaining} left"
            ),
            CheckpointError::InvalidUtf8Name { tensor_index } => {
                write!(f, ": tensor {tensor_index}")
            }
            CheckpointError::InvalidDtypeCode { tensor, code } => {
                write!(f, ": tensor {tensor} has dtype code {code}")
            }
            CheckpointError::InvalidName {
                tensor_index,
                reason,
            } => write!(f, ": tensor {tensor_index}: {reason}"),
            CheckpointError::DuplicateName { name } => write!(f, ": {name}"),
            CheckpointError::TooManyDims { tensor, ndim } => {
                write!(
                    f,
                    ": tensor {tensor} has ndim {ndim}, max is {CKPT_MAX_DIMS}"
                )
            }
            CheckpointError::NegativeShape { tensor, dim, value } => {
                write!(f, ": tensor {tensor} dim {dim} is {value}")
            }
            CheckpointError::ShapeOverflow { tensor } => write!(f, ": tensor {tensor}"),
            CheckpointError::SizeMismatch {
                tensor,
                expected,
                actual,
            } => write!(f, ": tensor {tensor} needs {expected} bytes, has {actual}"),
            CheckpointError::TrailingBytes { extra } => {
                write!(f, ": {extra} bytes after the last tensor")
            }
            CheckpointError::TooManyTensors { count } => write!(f, ": {count} tensors"),
            CheckpointError::MissingTensor { name } => write!(f, ": {name}"),
            CheckpointError::DtypeMismatch {
                name,
                expected,
                found,
            } => write!(
                f,
                ": tensor {name} is {}, expected {}",
                found.name(),
                expected.name()
            ),
            CheckpointError::ShapeMismatch {
                name,
                expected,
                found,
            } => write!(
                f,
                ": tensor {name} is {}, expected {}",
                format_shape(found),
                format_shape(expected)
            ),
        }
    }
}

impl std::error::Error for CheckpointError {}

/// Số byte kỳ vọng của một tensor: tích shape (scalar = 1, có chiều 0 = 0)
/// nhân elem_size, có kiểm tràn qua `u128`. `None` khi tràn.
fn expected_bytes(shape: &[i64], dtype: DType) -> Option<u128> {
    let mut numel: u128 = 1;
    for &n in shape {
        // Người gọi đã loại phần tử âm; n >= 0 nên chuyển đổi giữ nguyên giá trị.
        numel = numel.checked_mul(n as u128)?;
    }
    numel.checked_mul(dtype.size_bytes() as u128)
}

/// Kiểm một tensor trước khi ghi (và, qua các kiểm tương đương, khi đọc):
/// tên không rỗng, ndim ≤ 8, shape không âm, không tràn, data đúng cỡ.
fn validate_tensor(t: &CheckpointView<'_>, tensor_index: usize) -> Result<u128, CheckpointError> {
    if t.name.is_empty() {
        return Err(CheckpointError::InvalidName {
            tensor_index,
            reason: "tensor name is empty",
        });
    }
    if t.name.len() > u16::MAX as usize {
        return Err(CheckpointError::InvalidName {
            tensor_index,
            reason: "tensor name exceeds u16 length field",
        });
    }
    if t.shape.len() > CKPT_MAX_DIMS {
        return Err(CheckpointError::TooManyDims {
            tensor: t.name.to_string(),
            ndim: t.shape.len(),
        });
    }
    for (dim, &value) in t.shape.iter().enumerate() {
        if value < 0 {
            return Err(CheckpointError::NegativeShape {
                tensor: t.name.to_string(),
                dim,
                value,
            });
        }
    }
    let expected =
        expected_bytes(&t.shape, t.dtype).ok_or_else(|| CheckpointError::ShapeOverflow {
            tensor: t.name.to_string(),
        })?;
    if expected != t.data.len() as u128 {
        return Err(CheckpointError::SizeMismatch {
            tensor: t.name.to_string(),
            expected,
            actual: t.data.len() as u128,
        });
    }
    Ok(expected)
}

/// [`write_checkpoint_views`] cho tensor giữ sẵn dữ liệu.
pub fn write_checkpoint(path: &Path, tensors: &[CheckpointTensor]) -> Result<(), CheckpointError> {
    let views: Vec<CheckpointView<'_>> = tensors.iter().map(CheckpointView::from).collect();
    write_checkpoint_views(path, &views)
}

/// Ghi `tensors` ra `path` **nguyên tử**: validate mọi tensor trước, ghi thẳng từng
/// tensor vào file tạm cùng thư mục (tên file đích cộng `.tmp<pid>`; nếu tên đó đã
/// tồn tại thì thử thêm hậu tố `.1`, `.2`… thay vì đụng vào nó), rồi `rename`
/// đè lên đích. File tạm luôn được tạo bằng `create_new` nên không đi theo symlink
/// đặt sẵn. Lỗi giữa chừng dọn file tạm và để file đích cũ nguyên vẹn. Đích là
/// symlink thì ghi vào file nó trỏ tới; ghi đè giữ quyền (mode) của file cũ.
pub fn write_checkpoint_views(
    path: &Path,
    tensors: &[CheckpointView<'_>],
) -> Result<(), CheckpointError> {
    let tensor_count =
        u32::try_from(tensors.len()).map_err(|_| CheckpointError::TooManyTensors {
            count: tensors.len(),
        })?;

    // Validate từng tensor trước khi chạm filesystem.
    let mut seen: HashSet<&str> = HashSet::with_capacity(tensors.len());
    for (i, t) in tensors.iter().enumerate() {
        validate_tensor(t, i)?;
        if !seen.insert(&t.name) {
            return Err(CheckpointError::DuplicateName {
                name: t.name.to_string(),
            });
        }
    }

    // Ghi nguyên tử qua file tạm cùng thư mục rồi rename thay thế.
    let target = resolve_links(path)?;
    let (tmp_path, file) = create_temp_sibling(path, &target)?;
    if let Err(e) = write_replacement(&tmp_path, file, &target, tensor_count, tensors) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(CheckpointError::io(path, e));
    }
    Ok(())
}

/// Tạo file tạm cùng thư mục với `target` bằng `create_new` (`O_CREAT|O_EXCL`):
/// không mở theo symlink đặt sẵn và không ghi đè file tạm cũ. Tên dự phòng
/// `.tmp<pid>.<n>` được thử lần lượt nếu tên trước đã tồn tại.
fn create_temp_sibling(
    path: &Path,
    target: &Path,
) -> Result<(std::path::PathBuf, std::fs::File), CheckpointError> {
    const MAX_ATTEMPTS: u32 = 1024;
    for attempt in 0..MAX_ATTEMPTS {
        let tmp_path = tmp_sibling_path(target, attempt)?;
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
        {
            Ok(file) => return Ok((tmp_path, file)),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(CheckpointError::io(path, e)),
        }
    }
    Err(CheckpointError::io(
        path,
        std::io::Error::new(
            std::io::ErrorKind::AlreadyExists,
            "cannot create unique temporary checkpoint file",
        ),
    ))
}

/// Ghi checkpoint ra `tmp` (đã mở an toàn bằng [`create_temp_sibling`]) với
/// quyền của `target` (nếu đã có), rồi đổi tên thành `target`. Quyền đặt trước
/// khi ghi nên nội dung không lúc nào mở rộng hơn file cũ.
fn write_replacement(
    tmp: &Path,
    file: std::fs::File,
    target: &Path,
    tensor_count: u32,
    tensors: &[CheckpointView<'_>],
) -> std::io::Result<()> {
    use std::io::Write as _;
    if let Ok(old) = std::fs::metadata(target) {
        file.set_permissions(old.permissions())?;
    }
    // Data lớn hơn bộ đệm đi thẳng xuống file.
    let mut out = std::io::BufWriter::new(file);
    out.write_all(&CKPT_MAGIC)?;
    out.write_all(&CKPT_VERSION.to_le_bytes())?;
    out.write_all(&tensor_count.to_le_bytes())?;
    for t in tensors {
        out.write_all(&(t.name.len() as u16).to_le_bytes())?;
        out.write_all(t.name.as_bytes())?;
        out.write_all(&t.dtype.code().to_le_bytes())?;
        out.write_all(&(t.shape.len() as u32).to_le_bytes())?;
        for n in t.shape.iter() {
            out.write_all(&n.to_le_bytes())?;
        }
        out.write_all(&(t.data.len() as u64).to_le_bytes())?;
        out.write_all(&t.data)?;
    }
    // Xuống đĩa trước khi thay file cũ: mất điện ngay sau `rename` không để lại file rỗng.
    out.into_inner()?.sync_all()?;
    std::fs::rename(tmp, target)?;
    // Để chính lần đổi tên cũng bền. Filesystem không hỗ trợ thì file vẫn đúng.
    let dir = match target.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let _ = std::fs::File::open(dir).and_then(|dir| dir.sync_all());
    Ok(())
}

/// File thật mà `path` chỉ tới, đi theo symlink kể cả khi file cuối chưa có. Vượt
/// `MAX_LINKS` lần (vòng symlink) là lỗi.
fn resolve_links(path: &Path) -> Result<std::path::PathBuf, CheckpointError> {
    const MAX_LINKS: usize = 40;
    let mut target = path.to_path_buf();
    for _ in 0..MAX_LINKS {
        // Không phải symlink, hoặc chưa có gì ở đó.
        let Ok(next) = std::fs::read_link(&target) else {
            return Ok(target);
        };
        // `join` với đường tuyệt đối trả chính đường đó.
        target = match target.parent() {
            Some(dir) => dir.join(next),
            None => next,
        };
    }
    Err(CheckpointError::io(
        path,
        std::io::Error::other("too many levels of symbolic links"),
    ))
}

/// Kiểm trước rằng [`write_checkpoint`] ghi được ra `path`: tạo an toàn rồi xoá
/// một file tạm cùng thư mục, không đụng file đích hay symlink đã có. Không bắt
/// được lỗi chỉ có lúc ghi thật, như hết chỗ trên đĩa.
pub fn check_checkpoint_path(path: &Path) -> Result<(), CheckpointError> {
    let target = resolve_links(path)?;
    if path.is_dir() {
        return Err(CheckpointError::io(
            path,
            std::io::Error::from(std::io::ErrorKind::IsADirectory),
        ));
    }
    // Đường kết thúc bằng `/` hay `/.` chỉ một thư mục. Tên file tạm lại bỏ đuôi đó
    // nên tạo được, còn lúc ghi thật thì `rename` mới chối, sau khi đã train.
    let bytes = target.as_os_str().as_encoded_bytes();
    if bytes.ends_with(b"/") || bytes.ends_with(b"/.") {
        return Err(CheckpointError::io(
            path,
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "checkpoint path ends with `/` or `/.`, which names a directory, not a file",
            ),
        ));
    }
    let (tmp_path, file) = create_temp_sibling(path, &target)?;
    drop(file);
    std::fs::remove_file(&tmp_path).map_err(|e| CheckpointError::io(path, e))
}

/// Tên file tạm: tên file đích cộng `.tmp<pid>`, hoặc `.tmp<pid>.<attempt>`
/// khi cần tên dự phòng; cùng thư mục với đích để `rename` là thay thế nguyên
/// tử trên cùng filesystem.
fn tmp_sibling_path(path: &Path, attempt: u32) -> Result<std::path::PathBuf, CheckpointError> {
    let file_name = path.file_name().ok_or_else(|| {
        CheckpointError::io(
            path,
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "checkpoint path has no file name",
            ),
        )
    })?;
    let mut tmp_name = file_name.to_os_string();
    if attempt == 0 {
        tmp_name.push(format!(".tmp{}", std::process::id()));
    } else {
        tmp_name.push(format!(".tmp{}.{}", std::process::id(), attempt));
    }
    Ok(path.with_file_name(tmp_name))
}

/// Cursor đọc bytes với kiểm tràn; mọi lần lấy đều qua `take` có kiểm
/// độ dài nên không panic ở mọi độ dài cắt cụt.
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.bytes.len() - self.pos
    }

    fn take(
        &mut self,
        n: usize,
        tensor_index: usize,
        tensor: Option<&str>,
        field: &'static str,
    ) -> Result<&'a [u8], CheckpointError> {
        if n > self.remaining() {
            return Err(CheckpointError::TruncatedTensor {
                tensor_index,
                tensor: tensor.map(str::to_string),
                field,
                needed: n,
                remaining: self.remaining(),
            });
        }
        let start = self.pos;
        self.pos += n;
        Ok(&self.bytes[start..self.pos])
    }

    fn u16(&mut self, tensor_index: usize, field: &'static str) -> Result<u16, CheckpointError> {
        let b = self.take(2, tensor_index, None, field)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self, tensor_index: usize, field: &'static str) -> Result<u32, CheckpointError> {
        let b = self.take(4, tensor_index, None, field)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i32(&mut self, tensor_index: usize, field: &'static str) -> Result<i32, CheckpointError> {
        let b = self.take(4, tensor_index, None, field)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn i64(&mut self, tensor_index: usize, tensor: &str) -> Result<i64, CheckpointError> {
        let b = self.take(8, tensor_index, Some(tensor), "shape")?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn u64(&mut self, tensor_index: usize, tensor: &str) -> Result<u64, CheckpointError> {
        let b = self.take(8, tensor_index, Some(tensor), "nbytes")?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

/// Đọc toàn bộ checkpoint ở `path`.
///
/// Kiểm tra: file tối thiểu [`CKPT_HEADER_LEN`] byte
/// ([`CheckpointErrorKind::TruncatedHeader`]), magic, version == 1; từng
/// tensor: name_len vừa file, tên UTF-8 không rỗng và không trùng tên trước
/// ([`CheckpointErrorKind::DuplicateName`]), dtype_code hợp lệ qua
/// `DType::from_code`, ndim ≤ 8, shape không âm, nbytes khớp tích shape ×
/// elem (kiểm tràn qua `u128`), data không tràn file; cuối file đúng sau
/// tensor cuối (dư byte → [`CheckpointErrorKind::TrailingBytes`]).
/// Không cắt nào panic: mọi lần đọc đều kiểm độ dài còn lại trước.
/// Cả file được đọc trước mọi phép kiểm; lỗi đọc hay hết bộ nhớ là
/// [`CheckpointErrorKind::Io`], nêu đường dẫn và nguyên nhân.
pub fn read_checkpoint(path: &Path) -> Result<Vec<CheckpointTensor>, CheckpointError> {
    let bytes = read_checkpoint_bytes(path)?;
    parse_checkpoint(&bytes)?
        .into_iter()
        .map(|view| {
            // `to_vec` hủy cả tiến trình khi hết bộ nhớ; data có thể lớn gần bằng file nên bản
            // sao phải cấp phát được phép lỗi.
            let mut data: Vec<u8> = Vec::new();
            data.try_reserve_exact(view.data.len())
                .map_err(|_| CheckpointError::io(path, std::io::ErrorKind::OutOfMemory.into()))?;
            data.extend_from_slice(&view.data);
            Ok(CheckpointTensor {
                name: view.name.into_owned(),
                dtype: view.dtype,
                shape: view.shape.into_owned(),
                data,
            })
        })
        .collect()
}

/// Đọc cả file vào bộ nhớ cho [`parse_checkpoint`]; lỗi đọc hay hết bộ nhớ là
/// [`CheckpointErrorKind::Io`].
pub fn read_checkpoint_bytes(path: &Path) -> Result<Vec<u8>, CheckpointError> {
    std::fs::read(path).map_err(|e| CheckpointError::io(path, e))
}

/// Các phép kiểm của [`read_checkpoint`] trên nội dung file đã đọc; tên và data của mỗi
/// tensor mượn thẳng từ `bytes`, không sao chép.
pub fn parse_checkpoint(bytes: &[u8]) -> Result<Vec<CheckpointView<'_>>, CheckpointError> {
    if bytes.len() < CKPT_HEADER_LEN {
        return Err(CheckpointError::TruncatedHeader {
            actual_len: bytes.len(),
        });
    }
    let mut found = [0u8; 8];
    found.copy_from_slice(&bytes[0..8]);
    if found != CKPT_MAGIC {
        return Err(CheckpointError::BadMagic { found });
    }
    let version = u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]);
    if version != CKPT_VERSION {
        return Err(CheckpointError::UnsupportedVersion { found: version });
    }
    let tensor_count = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);

    let mut reader = Reader {
        bytes,
        pos: CKPT_HEADER_LEN,
    };
    // Không reserve theo tensor_count chưa kiểm: file giả có thể khai số
    // lượng khổng lồ trong header 16 byte. Vec tự lớn dần theo tensor thật.
    let mut tensors: Vec<CheckpointView<'_>> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    for tensor_index in 0..tensor_count as usize {
        let name_len = reader.u16(tensor_index, "name_len")? as usize;
        let name_bytes = reader.take(name_len, tensor_index, None, "name")?;
        let name = std::str::from_utf8(name_bytes)
            .map_err(|_| CheckpointError::InvalidUtf8Name { tensor_index })?;
        if name.is_empty() {
            return Err(CheckpointError::InvalidName {
                tensor_index,
                reason: "tensor name is empty",
            });
        }
        // Tên trùng trong file bị chối như ở `write_checkpoint` (không lấy
        // ngầm bản đầu).
        if !seen.insert(name) {
            return Err(CheckpointError::DuplicateName {
                name: name.to_string(),
            });
        }
        let dtype_code = reader.i32(tensor_index, "dtype_code")?;
        let dtype =
            DType::from_code(dtype_code).ok_or_else(|| CheckpointError::InvalidDtypeCode {
                tensor: name.to_string(),
                code: dtype_code,
            })?;
        let ndim = reader.u32(tensor_index, "ndim")? as usize;
        if ndim > CKPT_MAX_DIMS {
            return Err(CheckpointError::TooManyDims {
                tensor: name.to_string(),
                ndim,
            });
        }
        let mut shape: Vec<i64> = Vec::with_capacity(ndim);
        for dim in 0..ndim {
            let value = reader.i64(tensor_index, name)?;
            if value < 0 {
                return Err(CheckpointError::NegativeShape {
                    tensor: name.to_string(),
                    dim,
                    value,
                });
            }
            shape.push(value);
        }
        let nbytes = reader.u64(tensor_index, name)?;
        let expected =
            expected_bytes(&shape, dtype).ok_or_else(|| CheckpointError::ShapeOverflow {
                tensor: name.to_string(),
            })?;
        if expected != u128::from(nbytes) {
            return Err(CheckpointError::SizeMismatch {
                tensor: name.to_string(),
                expected,
                actual: u128::from(nbytes),
            });
        }
        let data_len = usize::try_from(nbytes).map_err(|_| CheckpointError::ShapeOverflow {
            tensor: name.to_string(),
        })?;
        let data = reader.take(data_len, tensor_index, Some(name), "data")?;
        tensors.push(CheckpointView {
            name: Cow::Borrowed(name),
            dtype,
            shape: Cow::Owned(shape),
            data: Cow::Borrowed(data),
        });
    }
    if reader.remaining() != 0 {
        return Err(CheckpointError::TrailingBytes {
            extra: reader.remaining(),
        });
    }
    Ok(tensors)
}

/// Đọc checkpoint ở `path` rồi trả đúng các tensor trong `expected`, theo
/// thứ tự `expected`, mỗi tensor kiểm đúng dtype và shape.
///
/// Thiếu tên → [`CheckpointErrorKind::MissingTensor`]; có nhưng dtype khác
/// → [`CheckpointErrorKind::DtypeMismatch`]; shape khác →
/// [`CheckpointErrorKind::ShapeMismatch`]. Tensor có trong file nhưng
/// không có trong `expected` được bỏ qua. Tên trùng trong file bị
/// [`read_checkpoint`] chối ([`CheckpointErrorKind::DuplicateName`]).
pub fn load_matching(
    path: &Path,
    expected: &[(String, DType, Vec<i64>)],
) -> Result<Vec<CheckpointTensor>, CheckpointError> {
    let tensors = read_checkpoint(path)?;
    select_matching(&tensors, expected)
}

/// Như [`load_matching`] nhưng trên các tensor đã đọc bằng
/// [`read_checkpoint`]: trả đúng các tensor trong `expected`, theo thứ tự
/// `expected`, cùng các mã lỗi thiếu tên, dtype khác, shape khác.
pub fn select_matching(
    tensors: &[CheckpointTensor],
    expected: &[(String, DType, Vec<i64>)],
) -> Result<Vec<CheckpointTensor>, CheckpointError> {
    Ok(find_matching(tensors, expected)?
        .into_iter()
        .cloned()
        .collect())
}

/// Như [`select_matching`] trên kết quả của [`parse_checkpoint`]: trả tham chiếu, không
/// sao chép data.
pub fn select_views<'s, 'a>(
    views: &'s [CheckpointView<'a>],
    expected: &[(String, DType, Vec<i64>)],
) -> Result<Vec<&'s CheckpointView<'a>>, CheckpointError> {
    find_matching(views, expected)
}

/// Tên, dtype, shape của một tensor đã đọc, sở hữu hay mượn.
trait Entry {
    fn entry(&self) -> (&str, DType, &[i64]);
}

impl Entry for CheckpointTensor {
    fn entry(&self) -> (&str, DType, &[i64]) {
        (&self.name, self.dtype, &self.shape)
    }
}

impl Entry for CheckpointView<'_> {
    fn entry(&self) -> (&str, DType, &[i64]) {
        (&self.name, self.dtype, &self.shape)
    }
}

fn find_matching<'s, T: Entry>(
    tensors: &'s [T],
    expected: &[(String, DType, Vec<i64>)],
) -> Result<Vec<&'s T>, CheckpointError> {
    let mut out: Vec<&T> = Vec::with_capacity(expected.len());
    for (name, dtype, shape) in expected {
        let found = tensors
            .iter()
            .find(|t| t.entry().0 == name)
            .ok_or_else(|| CheckpointError::MissingTensor { name: name.clone() })?;
        let (_, found_dtype, found_shape) = found.entry();
        if found_dtype != *dtype {
            return Err(CheckpointError::DtypeMismatch {
                name: name.clone(),
                expected: *dtype,
                found: found_dtype,
            });
        }
        if found_shape != shape.as_slice() {
            return Err(CheckpointError::ShapeMismatch {
                name: name.clone(),
                expected: shape.clone(),
                found: found_shape.to_vec(),
            });
        }
        out.push(found);
    }
    Ok(out)
}

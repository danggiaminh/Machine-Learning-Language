//! Kiểm định dạng `.tok`: header 16 byte `MLLTOK01` + version 1 +
//! reserved 0, payload `i64` little-endian. Kỳ vọng byte là hằng số chép từ
//! hợp đồng định dạng, không suy từ helper của cài đặt.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use mll_core::codes;
use mll_core::data::{TokErrorKind, read_tok, write_tok};
use mll_core::diag::{Phase, Responsibility};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mll_core_data_test_{}_{}_{}",
            std::process::id(),
            tag,
            n
        ));
        std::fs::create_dir_all(&dir).expect("tạo thư mục tạm");
        TempDir(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Header hợp lệ dựng tay theo hợp đồng (không gọi code của data.rs).
fn valid_header() -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"MLLTOK01");
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&0u32.to_le_bytes());
    b
}

fn kind_of(path: &Path) -> TokErrorKind {
    read_tok(path).expect_err("file hỏng phải trả lỗi").kind()
}

#[test]
fn roundtrip_empty_payload_is_valid() {
    let dir = TempDir::new("empty");
    let path = dir.path("a.tok");
    write_tok(&path, &[]).expect("ghi tok rỗng");
    let raw = std::fs::read(&path).expect("đọc raw");
    assert_eq!(raw.len(), 16, "chỉ header");
    assert_eq!(&raw[0..8], b"MLLTOK01");
    assert_eq!(read_tok(&path).expect("đọc tok rỗng"), Vec::<i64>::new());
}

#[test]
fn roundtrip_many_tokens_including_i64_bounds() {
    let dir = TempDir::new("bounds");
    let path = dir.path("a.tok");
    let tokens: Vec<i64> = vec![
        0,
        1,
        -1,
        42,
        -42,
        i64::MIN,
        i64::MAX,
        i64::MIN + 1,
        i64::MAX - 1,
        1_000_000_000_000,
    ];
    write_tok(&path, &tokens).expect("ghi tok");
    let raw = std::fs::read(&path).expect("đọc raw");
    assert_eq!(raw.len(), 16 + tokens.len() * 8);
    assert_eq!(&raw[0..8], b"MLLTOK01", "magic");
    assert_eq!(
        u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
        1,
        "version"
    );
    assert_eq!(
        u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        0,
        "reserved"
    );
    // Token đầu payload ở LE tường minh.
    assert_eq!(&raw[16..24], &0i64.to_le_bytes());
    assert_eq!(&raw[16 + 5 * 8..16 + 6 * 8], &i64::MIN.to_le_bytes());
    assert_eq!(&raw[16 + 6 * 8..16 + 7 * 8], &i64::MAX.to_le_bytes());
    assert_eq!(read_tok(&path).expect("đọc tok"), tokens);
}

#[test]
fn write_overwrites_existing_file_not_atomic() {
    let dir = TempDir::new("overwrite");
    let path = dir.path("a.tok");
    write_tok(&path, &[1, 2, 3]).expect("ghi lần một");
    write_tok(&path, &[9]).expect("ghi đè");
    assert_eq!(read_tok(&path).expect("đọc lại"), vec![9]);
    assert_eq!(std::fs::read(&path).expect("raw").len(), 24);
}

#[test]
fn error_truncated_header_below_16_bytes() {
    let dir = TempDir::new("trunchead");
    for (name, bytes) in [
        ("empty.tok", Vec::new()),
        ("short.tok", b"MLLTOK".to_vec()),
        ("fifteen.tok", valid_header()[..15].to_vec()),
    ] {
        let path = dir.path(name);
        std::fs::write(&path, &bytes).expect("ghi fixture");
        assert_eq!(
            kind_of(&path),
            TokErrorKind::TruncatedHeader,
            "{name}: dưới 16 byte là TruncatedHeader"
        );
    }
}

#[test]
fn error_bad_magic() {
    let dir = TempDir::new("badmagic");
    let path = dir.path("a.tok");
    let mut bytes = valid_header();
    bytes[0] = b'X';
    std::fs::write(&path, &bytes).expect("ghi fixture");
    let err = read_tok(&path).expect_err("sai magic phải lỗi");
    assert_eq!(err.kind(), TokErrorKind::BadMagic);
    // Chẩn đoán: mã đăng ký D-0405, DATA/runtime, tra được qua codes::lookup.
    let d = err.diagnostic();
    assert_eq!(d.code(), codes::consts::D_0405);
    assert_eq!(d.code().to_string(), "D-0405");
    assert_eq!(d.responsibility(), Responsibility::Data);
    assert_eq!(d.phase(), Phase::Runtime);
    assert!(codes::lookup(d.code()).is_some());
}

#[test]
fn error_unsupported_version() {
    let dir = TempDir::new("version");
    let path = dir.path("a.tok");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"MLLTOK01");
    bytes.extend_from_slice(&2u32.to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    std::fs::write(&path, &bytes).expect("ghi fixture");
    assert_eq!(kind_of(&path), TokErrorKind::UnsupportedVersion);
}

#[test]
fn error_nonzero_reserved() {
    let dir = TempDir::new("reserved");
    let path = dir.path("a.tok");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"MLLTOK01");
    bytes.extend_from_slice(&1u32.to_le_bytes());
    bytes.extend_from_slice(&7u32.to_le_bytes());
    std::fs::write(&path, &bytes).expect("ghi fixture");
    assert_eq!(kind_of(&path), TokErrorKind::NonZeroReserved);
}

#[test]
fn error_truncated_payload_odd_bytes() {
    let dir = TempDir::new("truncpay");
    let path = dir.path("a.tok");
    let mut bytes = valid_header();
    bytes.extend_from_slice(&7i64.to_le_bytes()[..3]);
    std::fs::write(&path, &bytes).expect("ghi fixture");
    assert_eq!(kind_of(&path), TokErrorKind::TruncatedPayload);
}

#[test]
fn error_io_missing_file_and_unwritable_path() {
    let dir = TempDir::new("io");
    assert_eq!(
        kind_of(&dir.path("nope.tok")),
        TokErrorKind::Io,
        "thiếu file là Io"
    );
    let bad = dir.path("missing-dir/a.tok");
    assert_eq!(
        write_tok(&bad, &[1])
            .expect_err("ghi vào thư mục vắng phải lỗi")
            .kind(),
        TokErrorKind::Io
    );
}

// Lỗi Io của tok mang đường dẫn và lỗi OS, cả trong render lẫn to_string.
#[test]
fn i1_missing_file_headline_names_path_and_os_cause() {
    let dir = TempDir::new("i1_missing");
    let path = dir.path("nope.tok");
    let err = read_tok(&path).expect_err("thiếu file phải lỗi");
    assert_eq!(err.kind(), TokErrorKind::Io);
    let shown = path.display().to_string();
    let rendered = err.diagnostic().render();
    assert!(
        rendered.contains("cannot read or write tok file "),
        "render: {rendered}"
    );
    assert!(
        rendered.contains(&shown),
        "render thiếu đường dẫn: {rendered}"
    );
    assert!(
        rendered.contains("No such file or directory"),
        "render thiếu lỗi OS: {rendered}"
    );
    let text = err.to_string();
    assert!(
        text.contains("cannot read or write tok file "),
        "to_string: {text}"
    );
    assert!(text.contains(&shown), "to_string thiếu đường dẫn: {text}");
    assert!(
        text.contains("No such file or directory"),
        "to_string thiếu lỗi OS: {text}"
    );
}

// Đọc một thư mục là lỗi Io với lỗi OS "Is a directory", không panic.
#[test]
fn i1_directory_as_tok_is_io_with_os_cause() {
    let dir = TempDir::new("i1_dir");
    let sub = dir.path("sub.tok");
    std::fs::create_dir_all(&sub).expect("tạo thư mục con");
    let err = read_tok(&sub).expect_err("đọc thư mục phải lỗi");
    assert_eq!(err.kind(), TokErrorKind::Io);
    assert!(err.to_string().contains("Is a directory"), "{err}");
}

#[test]
fn fuzz_every_prefix_of_small_tok_file_never_panics() {
    let dir = TempDir::new("fuzz");
    let path = dir.path("a.tok");
    write_tok(&path, &[5, -6]).expect("ghi fixture");
    let full = std::fs::read(&path).expect("đọc fixture");
    let cut = dir.path("cut.tok");
    for len in 0..=full.len() {
        std::fs::write(&cut, &full[..len]).expect("ghi prefix");
        let result = read_tok(&cut);
        if len >= 16 && len % 8 == 0 {
            // Prefix căn 8 byte sau header trọn vẹn là tok hợp lệ ngắn hơn.
            let expected: Vec<i64> = if len == 16 {
                Vec::new()
            } else if len == 24 {
                vec![5]
            } else {
                vec![5, -6]
            };
            assert_eq!(result.expect("prefix căn 8 phải ok"), expected, "len {len}");
        } else {
            assert!(result.is_err(), "prefix {len} byte phải lỗi, không panic");
        }
    }
}

//! Kiểm định dạng `.ckpt`: magic `MLLCKP01`, version, từng tensor
//! name/dtype/shape/nbytes/data; ghi nguyên tử qua file tạm + rename;
//! `load_matching` theo thứ tự expected. Fixture hỏng dựng tay theo byte
//! layout của hợp đồng.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use mll_core::checkpoint::{
    CheckpointErrorKind, CheckpointTensor, check_checkpoint_path, load_matching, parse_checkpoint,
    read_checkpoint, select_views, write_checkpoint,
};
use mll_core::codes;
use mll_core::diag::{Phase, Responsibility};
use mll_core::dtype::DType;

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> TempDir {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mll_core_ckpt_test_{}_{}_{}",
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

    fn has_tmp_file(&self) -> bool {
        std::fs::read_dir(&self.0)
            .expect("đọc thư mục tạm")
            .filter_map(|e| e.ok())
            .any(|e| e.file_name().to_string_lossy().contains(".tmp"))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn tensor(name: &str, dtype: DType, shape: &[i64], data: Vec<u8>) -> CheckpointTensor {
    CheckpointTensor {
        name: name.to_string(),
        dtype,
        shape: shape.to_vec(),
        data,
    }
}

/// Nhiều tensor đa dtype/shape: scalar (shape rỗng), 3-D, chiều 0, và
/// tensor thường.
fn sample_tensors() -> Vec<CheckpointTensor> {
    vec![
        // scalar f64: 1 phần tử × 8 byte
        tensor("scale", DType::F64, &[], 1.5f64.to_le_bytes().to_vec()),
        // 2-D f32 [2,3]: 6 × 4 = 24 byte
        tensor(
            "weight",
            DType::F32,
            &[2, 3],
            (0..24u8).map(|i| i * 7).collect(),
        ),
        // 3-D i16-bit f16 [2,2,2]: 8 × 2 = 16 byte
        tensor("cube", DType::F16, &[2, 2, 2], (0..16u8).collect()),
        // 1-D i64 [3]
        tensor(
            "ids",
            DType::I64,
            &[3],
            [-1i64, 0, i64::MAX]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect(),
        ),
        // chiều 0 [2,0,3]: 0 phần tử, 0 byte, hợp lệ
        tensor("empty", DType::I8, &[2, 0, 3], Vec::new()),
        // bool [4]
        tensor("mask", DType::Bool, &[4], vec![0, 1, 1, 0]),
    ]
}

#[test]
fn roundtrip_many_tensors_multi_dtype_and_shape() {
    let dir = TempDir::new("roundtrip");
    let path = dir.path("m.ckpt");
    let tensors = sample_tensors();
    write_checkpoint(&path, &tensors).expect("ghi checkpoint");
    // Byte layout đầu file: magic/version/count tường minh.
    let raw = std::fs::read(&path).expect("đọc raw");
    assert_eq!(&raw[0..8], b"MLLCKP01");
    assert_eq!(u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]), 1);
    assert_eq!(u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]), 6);
    assert_eq!(read_checkpoint(&path).expect("đọc lại"), tensors);
    assert!(!dir.has_tmp_file(), "không còn file tạm");
}

#[test]
fn roundtrip_zero_tensors() {
    let dir = TempDir::new("zero");
    let path = dir.path("z.ckpt");
    write_checkpoint(&path, &[]).expect("ghi checkpoint rỗng");
    assert_eq!(std::fs::read(&path).expect("raw").len(), 16);
    assert_eq!(
        read_checkpoint(&path).expect("đọc lại"),
        Vec::<CheckpointTensor>::new()
    );
}

#[test]
fn atomic_overwrite_replaces_old_file_wholly() {
    let dir = TempDir::new("atomic");
    let path = dir.path("m.ckpt");
    write_checkpoint(&path, &sample_tensors()).expect("ghi lần một");
    let other = dir.path("other.ckpt");
    let replacement = vec![tensor("only", DType::I32, &[1], vec![9, 0, 0, 0])];
    write_checkpoint(&other, &replacement).expect("ghi mẫu thay thế");
    write_checkpoint(&path, &replacement).expect("ghi đè nguyên tử");
    assert_eq!(read_checkpoint(&path).expect("đọc lại"), replacement);
    assert_eq!(
        std::fs::read(&path).expect("raw đích"),
        std::fs::read(&other).expect("raw mẫu"),
        "file bị thay thế trọn vẹn"
    );
    assert!(!dir.has_tmp_file(), "không còn file .tmp sau ghi nguyên tử");
}

#[test]
fn failed_write_keeps_old_file_and_leaves_no_tmp() {
    let dir = TempDir::new("keepold");
    let path = dir.path("m.ckpt");
    let good = vec![tensor("w", DType::F32, &[2], vec![0u8; 8])];
    write_checkpoint(&path, &good).expect("ghi tốt");
    // Tensor sai cỡ: F32 [2] cần 8 byte, đưa 4.
    let bad = vec![tensor("w", DType::F32, &[2], vec![0u8; 4])];
    let err = write_checkpoint(&path, &bad).expect_err("sai cỡ phải lỗi trước khi ghi");
    assert_eq!(err.kind(), CheckpointErrorKind::SizeMismatch);
    assert_eq!(read_checkpoint(&path).expect("file cũ nguyên vẹn"), good);
    assert!(!dir.has_tmp_file(), "không còn file .tmp sau ghi lỗi");
}

/// Dựng bytes checkpoint tay, cho phép sai từng trường để làm fixture hỏng.
struct RawTensor {
    name: Vec<u8>,
    dtype_code: i32,
    shape: Vec<i64>,
    nbytes: u64,
    data: Vec<u8>,
}

fn raw_ckpt(tensors: &[RawTensor]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"MLLCKP01");
    b.extend_from_slice(&1u32.to_le_bytes());
    b.extend_from_slice(&(tensors.len() as u32).to_le_bytes());
    for t in tensors {
        b.extend_from_slice(&(t.name.len() as u16).to_le_bytes());
        b.extend_from_slice(&t.name);
        b.extend_from_slice(&t.dtype_code.to_le_bytes());
        b.extend_from_slice(&(t.shape.len() as u32).to_le_bytes());
        for &n in &t.shape {
            b.extend_from_slice(&n.to_le_bytes());
        }
        b.extend_from_slice(&t.nbytes.to_le_bytes());
        b.extend_from_slice(&t.data);
    }
    b
}

fn kind_of_bytes(dir: &TempDir, name: &str, bytes: &[u8]) -> CheckpointErrorKind {
    let path = dir.path(name);
    std::fs::write(&path, bytes).expect("ghi fixture");
    read_checkpoint(&path)
        .expect_err("file hỏng phải trả lỗi")
        .kind()
}

fn good_raw() -> RawTensor {
    RawTensor {
        name: b"w".to_vec(),
        dtype_code: DType::F32.code(),
        shape: vec![2],
        nbytes: 8,
        data: vec![1u8; 8],
    }
}

#[test]
fn error_bad_magic_and_unsupported_version_and_truncated_header() {
    let dir = TempDir::new("header");
    let mut bad_magic = raw_ckpt(&[good_raw()]);
    bad_magic[0] = b'X';
    assert_eq!(
        kind_of_bytes(&dir, "a.ckpt", &bad_magic),
        CheckpointErrorKind::BadMagic
    );

    let mut bad_version = raw_ckpt(&[good_raw()]);
    bad_version[8] = 9;
    assert_eq!(
        kind_of_bytes(&dir, "b.ckpt", &bad_version),
        CheckpointErrorKind::UnsupportedVersion
    );

    assert_eq!(
        kind_of_bytes(&dir, "c.ckpt", &raw_ckpt(&[good_raw()])[..10]),
        CheckpointErrorKind::TruncatedHeader
    );
    assert_eq!(
        kind_of_bytes(&dir, "d.ckpt", &[]),
        CheckpointErrorKind::TruncatedHeader
    );
}

#[test]
fn error_truncated_mid_tensor() {
    let dir = TempDir::new("midtensor");
    let full = raw_ckpt(&[good_raw()]);
    // Cắt giữa vùng data của tensor duy nhất.
    let cut = &full[..full.len() - 3];
    assert_eq!(
        kind_of_bytes(&dir, "a.ckpt", cut),
        CheckpointErrorKind::TruncatedTensor
    );
    // Cắt ngay sau header khi còn khai 1 tensor.
    assert_eq!(
        kind_of_bytes(&dir, "b.ckpt", &full[..16]),
        CheckpointErrorKind::TruncatedTensor
    );
}

#[test]
fn error_nbytes_mismatch_against_shape() {
    let dir = TempDir::new("nbytes");
    // F32 [2] cần 8 byte; khai nbytes=12 và đưa đủ 12 byte -> lệch shape.
    let t = RawTensor {
        nbytes: 12,
        data: vec![0u8; 12],
        ..good_raw()
    };
    assert_eq!(
        kind_of_bytes(&dir, "a.ckpt", &raw_ckpt(&[t])),
        CheckpointErrorKind::SizeMismatch
    );
}

#[test]
fn error_invalid_utf8_name_bad_dtype_ndim_and_negative_shape() {
    let dir = TempDir::new("fields");
    let bad_utf8 = RawTensor {
        name: vec![0xff, 0xfe],
        ..good_raw()
    };
    assert_eq!(
        kind_of_bytes(&dir, "a.ckpt", &raw_ckpt(&[bad_utf8])),
        CheckpointErrorKind::InvalidUtf8Name
    );

    let bad_dtype = RawTensor {
        dtype_code: 99,
        ..good_raw()
    };
    let err_path = dir.path("b.ckpt");
    std::fs::write(&err_path, raw_ckpt(&[bad_dtype])).expect("ghi fixture");
    let err = read_checkpoint(&err_path).expect_err("mã dtype lạ phải lỗi");
    assert_eq!(err.kind(), CheckpointErrorKind::InvalidDtypeCode);
    // Chẩn đoán checkpoint: D-0406 DATA/runtime qua codes::lookup.
    let d = err.diagnostic();
    assert_eq!(d.code(), codes::consts::D_0406);
    assert_eq!(d.code().to_string(), "D-0406");
    assert_eq!(d.responsibility(), Responsibility::Data);
    assert_eq!(d.phase(), Phase::Runtime);
    assert!(codes::lookup(d.code()).is_some());

    let too_many_dims = RawTensor {
        shape: vec![1; 9],
        nbytes: 36,
        data: vec![0u8; 36],
        ..good_raw()
    };
    assert_eq!(
        kind_of_bytes(&dir, "c.ckpt", &raw_ckpt(&[too_many_dims])),
        CheckpointErrorKind::TooManyDims
    );

    let negative = RawTensor {
        shape: vec![-1],
        ..good_raw()
    };
    assert_eq!(
        kind_of_bytes(&dir, "d.ckpt", &raw_ckpt(&[negative])),
        CheckpointErrorKind::NegativeShape
    );
}

#[test]
fn error_shape_overflow_and_trailing_bytes() {
    let dir = TempDir::new("overflow");
    // (i64::MAX)^2 × 8 (f64) tràn u128 -> ShapeOverflow trước cả SizeMismatch.
    let huge = RawTensor {
        dtype_code: DType::F64.code(),
        shape: vec![i64::MAX, i64::MAX],
        nbytes: 0,
        data: Vec::new(),
        ..good_raw()
    };
    assert_eq!(
        kind_of_bytes(&dir, "a.ckpt", &raw_ckpt(&[huge])),
        CheckpointErrorKind::ShapeOverflow
    );

    let mut trailing = raw_ckpt(&[good_raw()]);
    trailing.push(0xAB);
    assert_eq!(
        kind_of_bytes(&dir, "b.ckpt", &trailing),
        CheckpointErrorKind::TrailingBytes
    );
}

#[test]
fn load_matching_ok_subset_in_expected_order_extra_ignored() {
    let dir = TempDir::new("matching");
    let path = dir.path("m.ckpt");
    let tensors = sample_tensors();
    write_checkpoint(&path, &tensors).expect("ghi checkpoint");
    // Thứ tự expected khác thứ tự file; "weight"/"ids" dư trong file bị bỏ qua.
    let expected: Vec<(String, DType, Vec<i64>)> = vec![
        ("cube".to_string(), DType::F16, vec![2, 2, 2]),
        ("scale".to_string(), DType::F64, Vec::new()),
        ("empty".to_string(), DType::I8, vec![2, 0, 3]),
    ];
    let got = load_matching(&path, &expected).expect("khớp");
    assert_eq!(
        got,
        vec![tensors[2].clone(), tensors[0].clone(), tensors[4].clone()],
        "chỉ expected, theo thứ tự expected"
    );
}

#[test]
fn load_matching_missing_dtype_and_shape_mismatch_kinds() {
    let dir = TempDir::new("mismatch");
    let path = dir.path("m.ckpt");
    write_checkpoint(&path, &sample_tensors()).expect("ghi checkpoint");

    let missing: Vec<(String, DType, Vec<i64>)> =
        vec![("ghost".to_string(), DType::F32, vec![2, 3])];
    let err = load_matching(&path, &missing).expect_err("thiếu tensor phải lỗi");
    assert_eq!(err.kind(), CheckpointErrorKind::MissingTensor);
    assert_eq!(err.diagnostic().code(), codes::consts::D_0406);

    let wrong_dtype: Vec<(String, DType, Vec<i64>)> =
        vec![("weight".to_string(), DType::F64, vec![2, 3])];
    assert_eq!(
        load_matching(&path, &wrong_dtype)
            .expect_err("sai dtype phải lỗi")
            .kind(),
        CheckpointErrorKind::DtypeMismatch
    );

    let wrong_shape: Vec<(String, DType, Vec<i64>)> =
        vec![("weight".to_string(), DType::F32, vec![3, 2])];
    assert_eq!(
        load_matching(&path, &wrong_shape)
            .expect_err("sai shape phải lỗi")
            .kind(),
        CheckpointErrorKind::ShapeMismatch
    );
}

#[test]
fn write_validation_empty_name_duplicate_dims_negative_name_too_long() {
    let dir = TempDir::new("validate");
    let path = dir.path("m.ckpt");

    assert_eq!(
        write_checkpoint(&path, &[tensor("", DType::I8, &[1], vec![0])])
            .expect_err("tên rỗng phải lỗi")
            .kind(),
        CheckpointErrorKind::InvalidName
    );

    let dup = vec![
        tensor("w", DType::I8, &[1], vec![0]),
        tensor("w", DType::I8, &[1], vec![1]),
    ];
    assert_eq!(
        write_checkpoint(&path, &dup)
            .expect_err("tên trùng phải lỗi")
            .kind(),
        CheckpointErrorKind::DuplicateName
    );

    assert_eq!(
        write_checkpoint(&path, &[tensor("w", DType::I8, &[1; 9], vec![0])])
            .expect_err("ndim 9 phải lỗi")
            .kind(),
        CheckpointErrorKind::TooManyDims
    );

    assert_eq!(
        write_checkpoint(&path, &[tensor("w", DType::I8, &[-2], Vec::new())])
            .expect_err("shape âm phải lỗi")
            .kind(),
        CheckpointErrorKind::NegativeShape
    );

    let long_name = "x".repeat(65_536);
    assert_eq!(
        write_checkpoint(&path, &[tensor(&long_name, DType::I8, &[1], vec![0])])
            .expect_err("tên quá dài cho u16 phải lỗi")
            .kind(),
        CheckpointErrorKind::InvalidName
    );

    assert!(!path.exists(), "validate lỗi thì không tạo file đích");
    assert!(!dir.has_tmp_file());
}

#[test]
fn fuzz_every_prefix_of_small_checkpoint_never_panics() {
    let dir = TempDir::new("fuzz");
    let path = dir.path("m.ckpt");
    let tensors = vec![
        tensor("a", DType::I32, &[2], vec![1, 0, 0, 0, 2, 0, 0, 0]),
        tensor("bb", DType::Bool, &[], vec![1]),
    ];
    write_checkpoint(&path, &tensors).expect("ghi fixture");
    let full = std::fs::read(&path).expect("đọc fixture");
    let cut = dir.path("cut.ckpt");
    for len in 0..=full.len() {
        std::fs::write(&cut, &full[..len]).expect("ghi prefix");
        let result = read_checkpoint(&cut);
        if len == full.len() {
            assert_eq!(result.expect("full phải ok"), tensors);
        } else {
            assert!(result.is_err(), "prefix {len} byte phải lỗi, không panic");
        }
    }
    assert_eq!(kind_of(&dir.path("nope.ckpt")), CheckpointErrorKind::Io);
}

// Lỗi Io của checkpoint mang đường dẫn và lỗi OS, cả trong render lẫn
// to_string.
#[test]
fn i1_missing_file_headline_names_path_and_os_cause() {
    let dir = TempDir::new("i1_missing");
    let path = dir.path("nope.ckpt");
    let err = read_checkpoint(&path).expect_err("thiếu file phải lỗi");
    assert_eq!(err.kind(), CheckpointErrorKind::Io);
    let shown = path.display().to_string();
    let rendered = err.diagnostic().render();
    assert!(
        rendered.contains("cannot read or write checkpoint file "),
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
        text.contains("cannot read or write checkpoint file "),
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
fn i1_directory_as_checkpoint_is_io_with_os_cause() {
    let dir = TempDir::new("i1_dir");
    let sub = dir.path("sub.ckpt");
    std::fs::create_dir_all(&sub).expect("tạo thư mục con");
    let err = read_checkpoint(&sub).expect_err("đọc thư mục phải lỗi");
    assert_eq!(err.kind(), CheckpointErrorKind::Io);
    assert!(err.to_string().contains("Is a directory"), "{err}");
}

fn kind_of(path: &Path) -> CheckpointErrorKind {
    read_checkpoint(path)
        .expect_err("thiếu file phải lỗi")
        .kind()
}

/// Đích là symlink: ghi vào file mà nó trỏ tới, symlink còn nguyên. Symlink trỏ
/// tới file chưa có thì file đó được tạo.
#[cfg(unix)]
#[test]
fn writing_through_a_symlink_keeps_the_link() {
    let dir = TempDir::new("symlink");
    std::fs::create_dir(dir.path("store")).expect("tạo thư mục đích");
    let link = dir.path("m.ckpt");
    std::os::unix::fs::symlink("store/real.ckpt", &link).expect("tạo symlink");
    for byte in [1u8, 2] {
        let tensors = vec![tensor("w", DType::I32, &[1], vec![byte, 0, 0, 0])];
        check_checkpoint_path(&link).expect("đích ghi được");
        write_checkpoint(&link, &tensors).expect("ghi qua symlink");
        let meta = std::fs::symlink_metadata(&link).expect("đọc symlink");
        assert!(meta.file_type().is_symlink(), "lần {byte}");
        let real = dir.path("store/real.ckpt");
        assert_eq!(read_checkpoint(&real).expect("đọc đích"), tensors);
    }
    assert!(!dir.has_tmp_file());
}

/// Vòng symlink là lỗi, không phải lặp vô hạn.
#[cfg(unix)]
#[test]
fn symlink_loop_is_an_error() {
    let dir = TempDir::new("loop");
    let (a, b) = (dir.path("a.ckpt"), dir.path("b.ckpt"));
    std::os::unix::fs::symlink(&b, &a).expect("symlink a");
    std::os::unix::fs::symlink(&a, &b).expect("symlink b");
    assert!(check_checkpoint_path(&a).is_err());
    assert!(write_checkpoint(&a, &[]).is_err());
}

/// Symlink đặt sẵn ở tên file tạm dự đoán không bị đi theo/cắt nội dung:
/// ghi dùng tên tạm khác, victim nguyên vẹn, save/load vẫn bình thường.
#[cfg(unix)]
#[test]
fn preexisting_temp_symlink_does_not_truncate_victim() {
    let dir = TempDir::new("tmp_symlink");
    let victim = dir.path("victim.txt");
    let content = b"victim content must stay intact";
    std::fs::write(&victim, content).expect("tạo victim");
    let path = dir.path("m.ckpt");
    let expected_tmp = dir.path(&format!("m.ckpt.tmp{}", std::process::id()));
    std::os::unix::fs::symlink(&victim, &expected_tmp).expect("symlink file tạm");

    check_checkpoint_path(&path).expect("kiểm đường ghi qua tên tạm khác");
    assert_eq!(std::fs::read(&victim).expect("đọc victim"), content);

    let tensors = sample_tensors();
    write_checkpoint(&path, &tensors).expect("ghi qua tên tạm khác");
    assert_eq!(std::fs::read(&victim).expect("đọc victim"), content);
    assert_eq!(read_checkpoint(&path).expect("đọc lại"), tensors);
    assert!(
        std::fs::symlink_metadata(&expected_tmp)
            .expect("symlink đặt sẵn còn nguyên")
            .file_type()
            .is_symlink()
    );
    std::fs::remove_file(&expected_tmp).expect("dọn symlink thử");
    assert!(!dir.has_tmp_file(), "không còn file tạm mới");
}

/// Ghi đè giữ quyền của file cũ.
#[cfg(unix)]
#[test]
fn overwriting_keeps_the_file_mode() {
    use std::os::unix::fs::PermissionsExt as _;
    let dir = TempDir::new("mode");
    let path = dir.path("m.ckpt");
    write_checkpoint(&path, &sample_tensors()).expect("ghi lần một");
    for mode in [0o600, 0o640] {
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).expect("đổi quyền");
        write_checkpoint(&path, &sample_tensors()).expect("ghi đè");
        let now = std::fs::metadata(&path).expect("đọc quyền").permissions();
        assert_eq!(now.mode() & 0o777, mode);
    }
}

// Đường ghi kết thúc bằng `/` hay `/.` là tên thư mục: kiểm trước phải chối,
// không để lỗi `rename` hiện ra sau khi đã train xong.
#[test]
fn check_path_rejects_trailing_slash_and_dot_suffix() {
    let dir = TempDir::new("slash_path");
    for name in ["out/", "out/."] {
        let path = dir.path(name);
        let err = check_checkpoint_path(&path).expect_err("đường kết thúc bằng / phải lỗi");
        assert_eq!(err.kind(), CheckpointErrorKind::Io, "{name}");
        let text = err.to_string();
        assert!(
            text.contains("names a directory, not a file"),
            "{name}: {text}"
        );
    }
    assert!(
        !dir.path("out").exists(),
        "kiểm đường không được tạo thư mục"
    );
}

// Đích đã là thư mục: lỗi Io với lý do "is a directory".
#[test]
fn check_path_rejects_existing_directory_as_is_a_directory() {
    let dir = TempDir::new("isdir_check");
    std::fs::create_dir(dir.path("isdir")).expect("tạo thư mục đích");
    let err = check_checkpoint_path(&dir.path("isdir")).expect_err("đích là thư mục phải lỗi");
    assert_eq!(err.kind(), CheckpointErrorKind::Io);
    assert!(err.to_string().contains("is a directory"), "{err}");
}

/// Symlink có đích `x/` cũng là đường tên thư mục: phải lỗi, không tạo `x`.
#[cfg(unix)]
#[test]
fn check_path_rejects_symlink_whose_target_ends_with_slash() {
    let dir = TempDir::new("link_slash");
    let link = dir.path("m.ckpt");
    std::os::unix::fs::symlink("x/", &link).expect("tạo symlink tới x/");
    let err = check_checkpoint_path(&link).expect_err("symlink tới x/ phải lỗi");
    assert_eq!(err.kind(), CheckpointErrorKind::Io);
    assert!(
        err.to_string().contains("names a directory, not a file"),
        "{err}"
    );
    assert!(!dir.path("x").exists(), "kiểm đường không được tạo x");
}

/// Đọc từ buffer không sao chép data: mỗi view trỏ vào chính buffer, nội dung khớp
/// `read_checkpoint`, và `select_views` kiểm dtype, shape như `select_matching`.
#[test]
fn parse_borrows_tensor_data_from_the_buffer_and_matches_read() {
    let dir = TempDir::new("parse_borrow");
    let path = dir.path("p.ckpt");
    write_checkpoint(&path, &sample_tensors()).expect("ghi checkpoint");
    let bytes = std::fs::read(&path).expect("đọc file");
    let views = parse_checkpoint(&bytes).expect("parse");
    let owned = read_checkpoint(&path).expect("đọc checkpoint");
    assert_eq!(views.len(), owned.len());
    let buffer = bytes.as_ptr_range();
    for (v, t) in views.iter().zip(&owned) {
        assert_eq!(v.name, t.name.as_str());
        assert_eq!((v.dtype, &v.shape[..]), (t.dtype, &t.shape[..]));
        assert_eq!(&v.data[..], &t.data[..]);
        assert!(
            v.data.is_empty() || buffer.contains(&v.data.as_ptr()),
            "{}",
            t.name
        );
    }
    let want = [("ids".to_string(), DType::I64, vec![3])];
    let picked = select_views(&views, &want).expect("chọn ids");
    assert_eq!(picked.len(), 1);
    assert_eq!(picked[0].name, "ids");
    let bad = [("ids".to_string(), DType::I64, vec![4])];
    let err = select_views(&views, &bad).expect_err("shape lệch phải lỗi");
    assert_eq!(err.kind(), CheckpointErrorKind::ShapeMismatch);
}

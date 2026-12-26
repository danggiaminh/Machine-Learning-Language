//! Test đơn vị của init OpenBLAS, ca U1–U13 (harness mặc định).
//! Chỉ gọi hàm thuần và hằng công khai của `mll_backend_cpu::blas_init`; không gọi `init`.
//! Kỳ vọng là hằng số viết tay ("Điều N" là các điều kiện init nêu ở đầu `src/blas_init.rs`),
//! không suy từ thân hàm.
//! Chạy: cargo test -p mll-backend-cpu --offline --locked -j 2 --test blas_init_unit

use mll_backend_cpu::blas_init::{
    ALLOW_OPENBLAS_MULTITHREADED, CONFIG_FORBIDDEN, CONFIG_REQUIRED, CONFIG_SINGLE_THREADED,
    DELTA_MAX_KB, DELTA_MIN_KB, Detail, Form, H_REQ_KB, Headroom, InitCode, InitError, InitState,
    PROBE_BYTES, ProcFile, R0115_NOTE, RLIM_INFINITY, SIGALRM, STEP_COUNT, StatusField,
    StatusLines, StatusParseError, TIMER_SECS, WARMUP_STEPS, WarmupBuffer, WarmupStep,
    check_config, check_config_with, check_ready, classify_delta, delta_kb, headroom_kb,
    parse_overcommit, parse_status, probe_errno_code, proc_errno_code, state,
    supervisor_code_for_signal,
};
use mll_core::diag::Prefix;
use mll_core::dtype::DType;

/// Mẫu /proc/self/status theo định dạng Linux: tab sau khóa, đệm bằng khoảng trắng.
const STATUS_SAMPLE: &str = "Name:\tmll\n\
Umask:\t0022\n\
State:\tS (sleeping)\n\
Tgid:\t4242\n\
Pid:\t4242\n\
PPid:\t4000\n\
Uid:\t1000\t1000\t1000\t1000\n\
VmPeak:\t  300000 kB\n\
VmSize:\t  290816 kB\n\
VmLck:\t       0 kB\n\
VmHWM:\t    3200 kB\n\
VmRSS:\t    3100 kB\n\
VmData:\t   16384 kB\n\
VmStk:\t     132 kB\n\
Threads:\t1\n\
SigQ:\t0/63000\n";

const FULL_CONFIG: &[u8] = b"OpenBLAS 0.3.29 (USE_OPENMP=0 DYNAMIC_ARCH=0) Haswell SINGLE_THREADED";
/// Bản đa luồng cùng họ: đủ version + corename, không có SINGLE_THREADED.
const MULTI_CONFIG: &[u8] = b"OpenBLAS 0.3.29 (USE_OPENMP=0 DYNAMIC_ARCH=0) Haswell";

/// Bản mẫu nhưng bỏ mọi dòng bắt đầu bằng `prefix`.
fn status_without(prefix: &str) -> String {
    STATUS_SAMPLE
        .lines()
        .filter(|l| !l.starts_with(prefix))
        .map(|l| format!("{l}\n"))
        .collect()
}

/// Bản mẫu nhưng thay dòng bắt đầu bằng `prefix` bởi `new_line`.
fn status_replacing(prefix: &str, new_line: &str) -> String {
    STATUS_SAMPLE
        .lines()
        .map(|l| {
            if l.starts_with(prefix) {
                format!("{new_line}\n")
            } else {
                format!("{l}\n")
            }
        })
        .collect()
}

/// Bản mẫu, thêm một dòng ở cuối.
fn status_plus(extra: &str) -> String {
    format!("{}{}\n", STATUS_SAMPLE, extra)
}

// U1 ------------------------------------------------------------------------------------------

#[test]
fn u01_check_config_du_token_va_thieu_tung_token() {
    // Nguồn: điều 1 + quyết định mở đa luồng có điều kiện: hai token bắt
    // buộc trong cả hai trạng thái (OpenBLAS 0.3.29, Haswell); SINGLE_THREADED là nhãn trạng
    // thái (a) — qua ở cả hai giá trị cờ, còn trạng thái (b) không nhãn chỉ qua khi cờ bật.
    // USE64BITINT cấm trong cả hai trạng thái. Ngữ nghĩa cổng mới: CONFIG_REQUIRED gồm đúng
    // hai token bắt buộc; SINGLE_THREADED tách thành CONFIG_SINGLE_THREADED; mặc định
    // ALLOW_OPENBLAS_MULTITHREADED = false (build ghim hiện tại vẫn phải khởi động bình thường).
    assert_eq!(CONFIG_REQUIRED, [&b"OpenBLAS 0.3.29"[..], &b"Haswell"[..]]);
    assert_eq!(CONFIG_SINGLE_THREADED, &b"SINGLE_THREADED"[..]);
    assert_eq!(CONFIG_FORBIDDEN, &b"USE64BITINT"[..]);
    // Cờ là hằng biên dịch: kiểm ngay lúc build.
    const {
        assert!(
            !ALLOW_OPENBLAS_MULTITHREADED,
            "mặc định an toàn cho bản ghim hiện tại (SINGLE_THREADED): đa luồng mặc định tắt"
        )
    };

    // Trạng thái (a) có SINGLE_THREADED: qua ở cả hai giá trị cờ.
    let ok = check_config(FULL_CONFIG);
    assert!(
        ok.ok(),
        "đủ hai token bắt buộc + SINGLE_THREADED thì phải ok()"
    );
    assert_eq!(ok.missing, 0);
    assert!(!ok.forbidden);
    assert!(check_config_with(FULL_CONFIG, true).ok());
    assert!(check_config_with(FULL_CONFIG, false).ok());

    // Trạng thái (b) đa luồng: không có SINGLE_THREADED, chỉ qua khi bật cờ.
    assert!(
        check_config_with(MULTI_CONFIG, true).ok(),
        "đa luồng + bật cờ: qua"
    );
    assert_eq!(
        check_config_with(MULTI_CONFIG, true).missing,
        0,
        "đa luồng + bật cờ: không thiếu token nào"
    );
    assert_eq!(
        check_config_with(MULTI_CONFIG, false).missing,
        0b100,
        "đa luồng + tắt cờ: thiếu SINGLE_THREADED (bit 2)"
    );
    assert!(
        !check_config_with(MULTI_CONFIG, false).ok(),
        "đa luồng + tắt cờ: không ok"
    );
    assert_eq!(
        check_config(MULTI_CONFIG).missing,
        0b100,
        "check_config mặc định (cờ tắt, build hiện tại): bản đa luồng bị từ chối"
    );

    // Thiếu version/corename: vẫn fail trong cả hai cấu hình cờ.
    for allow in [false, true] {
        assert_eq!(
            check_config_with(b"Haswell SINGLE_THREADED", allow).missing,
            0b001,
            "thiếu OpenBLAS 0.3.29: bit 0 (allow={allow})"
        );
        assert_eq!(
            check_config_with(b"OpenBLAS 0.3.29 SINGLE_THREADED", allow).missing,
            0b010,
            "thiếu Haswell: bit 1 (allow={allow})"
        );
        // Thiếu cả version lẫn corename nhưng có nhãn một luồng: chỉ hai bit bắt buộc.
        assert_eq!(
            check_config_with(b"SINGLE_THREADED", allow).missing,
            0b011,
            "thiếu version + corename: bit 0 và 1 (allow={allow})"
        );
    }
    // Cờ bật không cứu được bản thiếu version/corename.
    assert!(!check_config_with(b"Haswell", true).ok());
    assert!(!check_config_with(b"OpenBLAS 0.3.29", true).ok());

    // USE64BITINT vẫn forbidden ở cả hai trạng thái.
    let forbidden_a = check_config(b"OpenBLAS 0.3.29 Haswell SINGLE_THREADED USE64BITINT");
    assert!(
        forbidden_a.forbidden,
        "trạng thái (a) + USE64BITINT: forbidden"
    );
    assert_eq!(forbidden_a.missing, 0);
    assert!(!forbidden_a.ok());
    let forbidden_b = check_config_with(b"OpenBLAS 0.3.29 Haswell USE64BITINT", true);
    assert!(
        forbidden_b.forbidden,
        "trạng thái (b) + USE64BITINT: forbidden"
    );
    assert_eq!(forbidden_b.missing, 0);
    assert!(!forbidden_b.ok());

    // Chuỗi rỗng: mặc định (cờ tắt) thiếu cả hai token bắt buộc lẫn nhãn một luồng;
    // cờ bật chỉ thiếu hai token bắt buộc.
    let empty = check_config(b"");
    assert_eq!(empty.missing, 0b111, "chuỗi rỗng, cờ tắt: thiếu cả ba nhóm");
    assert!(!empty.forbidden);
    assert!(!empty.ok());
    assert_eq!(
        check_config_with(b"", true).missing,
        0b011,
        "chuỗi rỗng, cờ bật: chỉ thiếu hai token bắt buộc"
    );
}

// U2 ------------------------------------------------------------------------------------------

#[test]
fn u02_parse_overcommit_chi_nhan_0_va_1() {
    // Nguồn: điều 2(a): chỉ 0 hoặc 1; khác, rỗng, rác, thiếu file là không áp dụng.
    assert_eq!(parse_overcommit(b"0\n"), Some(0));
    assert_eq!(parse_overcommit(b"1\n"), Some(1));
    let bad: [&[u8]; 6] = [b"2\n", b"", b"0", b"01\n", b" 0\n", b"0\n\n"];
    for b in bad {
        assert_eq!(parse_overcommit(b), None, "phải từ chối {b:?}");
    }
}

// U3 ------------------------------------------------------------------------------------------

#[test]
fn u03a_parse_status_mau_that() {
    // Nguồn: điều 2(b) và 5(b) (đọc Threads, VmLck, VmSize, VmData).
    let st = parse_status(STATUS_SAMPLE.as_bytes()).expect("mẫu thật phải parse được");
    assert_eq!(st.threads, 1);
    assert_eq!(st.vmlck_kb, 0);
    assert_eq!(st.vmsize_kb, 290_816);
    assert_eq!(st.vmdata_kb, 16_384);
}

#[test]
fn u03b_parse_status_thieu_va_trung_truong() {
    // Nguồn: điều 2(b); mã N-0037 (parse lỗi).
    let missing = [
        ("Threads:", StatusField::Threads),
        ("VmLck:", StatusField::VmLck),
        ("VmSize:", StatusField::VmSize),
        ("VmData:", StatusField::VmData),
    ];
    for (prefix, field) in missing {
        let text = status_without(prefix);
        assert_eq!(
            parse_status(text.as_bytes()),
            Err(StatusParseError::Missing(field)),
            "thiếu {prefix}"
        );
    }
    let dup = status_plus("VmSize:\t  1 kB");
    assert_eq!(
        parse_status(dup.as_bytes()),
        Err(StatusParseError::Duplicate(StatusField::VmSize)),
        "VmSize xuất hiện hai lần"
    );
}

#[test]
fn u03c_parse_status_sai_dang() {
    // Nguồn: điều 2(b) (parse chặt); 21 chữ số, thiếu ký tự trắng sau ':',
    // thiếu " kB", Threads có " kB".
    let bad: [(String, StatusParseError); 7] = [
        (
            status_replacing("VmSize:", "VmSize:\t 123456789012345678901 kB"),
            StatusParseError::Malformed(StatusField::VmSize),
        ),
        (
            status_replacing("VmSize:", "VmSize:\t 99999999999999999999 kB"),
            StatusParseError::Malformed(StatusField::VmSize),
        ),
        (
            status_replacing("VmSize:", "VmSize:\t 18446744073709551616 kB"),
            StatusParseError::Malformed(StatusField::VmSize),
        ),
        (
            status_replacing("VmSize:", "VmSize:290816 kB"),
            StatusParseError::Malformed(StatusField::VmSize),
        ),
        (
            status_replacing("VmSize:", "VmSize:\t  290816"),
            StatusParseError::Malformed(StatusField::VmSize),
        ),
        (
            status_replacing("Threads:", "Threads:\t1 kB"),
            StatusParseError::Malformed(StatusField::Threads),
        ),
        (
            status_replacing("Threads:", "Threads:1"),
            StatusParseError::Malformed(StatusField::Threads),
        ),
    ];
    for (text, want) in bad {
        assert_eq!(parse_status(text.as_bytes()), Err(want), "{text:?}");
    }
}

#[test]
fn u03d_parse_status_bien_u64() {
    // Nguồn: 20 chữ số, tràn u64 là lỗi; u64::MAX là 20 chữ số và còn trong phạm vi.
    let max = status_replacing("VmSize:", "VmSize:\t 18446744073709551615 kB");
    let st = parse_status(max.as_bytes()).expect("u64::MAX là 20 chữ số, phải parse được");
    assert_eq!(st.vmsize_kb, u64::MAX);
}

#[test]
fn u03e_parse_status_khong_co_newline_cuoi() {
    // Nguồn: điều 2(b) (bị cụt); không '\n' cuối → Unterminated.
    let cut = STATUS_SAMPLE.trim_end_matches('\n');
    assert_eq!(
        parse_status(cut.as_bytes()),
        Err(StatusParseError::Unterminated)
    );
}

// U4 ------------------------------------------------------------------------------------------

#[test]
fn u04a_headroom_dat_va_thieu_mot_trang() {
    // Nguồn: điều 3(a), (b): RLIM_INFINITY là đạt; ⌊rlim/4096⌋×4 − VmSize ≥ H_req.
    assert_eq!(headroom_kb(RLIM_INFINITY, 0), Headroom::Unlimited);
    assert_eq!(headroom_kb(RLIM_INFINITY, 290_816), Headroom::Unlimited);

    // Biên đúng: rlim = (vm + H_REQ_KB) × 1024 byte, vm là bội của 4 kB (VmSize đo theo trang).
    let vm = 290_816u64;
    let exact = (vm + H_REQ_KB) * 1024;
    assert_eq!(headroom_kb(exact, vm), Headroom::Kb(H_REQ_KB));
    assert!(headroom_kb(exact, vm).meets_req(), "biên đúng phải đạt");
    assert_eq!(
        headroom_kb(exact + 4095, vm),
        Headroom::Kb(H_REQ_KB),
        "rlim = 4096k + 4095 cho cùng kết quả với 4096k"
    );

    // Thiếu một trang (4 kB): không đạt.
    let short = (vm + H_REQ_KB - 4) * 1024;
    assert_eq!(headroom_kb(short, vm), Headroom::Kb(H_REQ_KB - 4));
    assert!(
        !headroom_kb(short, vm).meets_req(),
        "thiếu một trang không đạt"
    );
}

#[test]
fn u04b_headroom_am_va_khong_tran() {
    // Nguồn: điều 3: kết quả âm hoặc tràn là không đạt, không được quấn.
    assert_eq!(
        headroom_kb(100 * 4096, 1000),
        Headroom::Negative,
        "limit 400 kB < VmSize 1000 kB"
    );
    // (2^64 − 2) / 4096 = 2^52 − 1; × 4 = 2^54 − 4; không tràn u64.
    let big = headroom_kb(u64::MAX - 1, 0);
    assert_eq!(big, Headroom::Kb(18_014_398_509_481_980));
    assert!(big.meets_req());
}

// U5 ------------------------------------------------------------------------------------------

#[test]
fn u05_delta_kb_co_dau_va_tran() {
    // Nguồn: điều 5(b): Δ có dấu 64 bit; số vượt i64 là không xác định.
    let max_i64 = i64::MAX as u64;
    assert_eq!(delta_kb(0, max_i64 + 1), None, "after vượt i64::MAX");
    assert_eq!(delta_kb(max_i64 + 1, 0), None, "before vượt i64::MAX");
    assert_eq!(delta_kb(10, 5), Some(-5), "Δ âm");
    assert_eq!(delta_kb(5, 10), Some(5));
    assert_eq!(delta_kb(7, 7), Some(0));
    assert_eq!(delta_kb(0, max_i64), Some(i64::MAX));
}

// U6 ------------------------------------------------------------------------------------------

#[test]
fn u06_classify_delta_thu_tu_uu_tien_va_bien() {
    // Nguồn: điều 5(b) (cận [131072, 139264]); bảng mã: N-0038 (Δ = 0), X-0212, X-0213;
    // (thứ tự ưu tiên: cả hai 0 → N-0038; một số > cận trên → X-0212; còn lại ngoài khoảng → X-0213).
    assert_eq!(classify_delta(Some(0), Some(0)), Some(InitCode::N0038));
    assert_eq!(
        classify_delta(Some(131_072), Some(131_072)),
        None,
        "biên dưới đạt"
    );
    assert_eq!(
        classify_delta(Some(139_264), Some(139_264)),
        None,
        "biên trên đạt"
    );
    assert_eq!(
        classify_delta(Some(139_265), Some(131_072)),
        Some(InitCode::X0212),
        "vượt cận trên"
    );
    assert_eq!(
        classify_delta(Some(262_144), Some(0)),
        Some(InitCode::X0212),
        "X-0212 ưu tiên trước mốc 0"
    );
    assert_eq!(
        classify_delta(Some(131_071), Some(131_072)),
        Some(InitCode::X0213),
        "dưới cận dưới"
    );
    assert_eq!(
        classify_delta(Some(0), Some(131_072)),
        Some(InitCode::X0213),
        "chỉ một số bằng 0"
    );
    assert_eq!(
        classify_delta(Some(-1), Some(131_072)),
        Some(InitCode::X0213),
        "Δ âm"
    );
    assert_eq!(
        classify_delta(None, Some(131_072)),
        Some(InitCode::X0213),
        "tràn ở VmSize"
    );
    assert_eq!(
        classify_delta(Some(131_072), None),
        Some(InitCode::X0213),
        "tràn ở VmData"
    );
    assert_eq!(classify_delta(None, None), Some(InitCode::X0213));
    assert_eq!(classify_delta(Some(0), None), Some(InitCode::X0213));
}

// U7 ------------------------------------------------------------------------------------------

/// Stride kỳ vọng: a [M,K], b [K,N], out [M,N] hàng-chính.
/// Nn: a [K,1], b [N,1]. Nt: a [K,1], b [1,K]. Tn: a [1,M], b [N,1]. Tt: a [1,M], b [1,K].
/// Dot (1,1,512): a [512,1], b [1,1]. out luôn [N,1].
fn expected_strides(st: &WarmupStep) -> ([i64; 2], [i64; 2], [i64; 2]) {
    let (m, n, k) = (st.m, st.n, st.k);
    let out = [n, 1];
    match st.form {
        Form::Nn => ([k, 1], [n, 1], out),
        Form::Nt => ([k, 1], [1, k], out),
        Form::Tn => ([1, m], [n, 1], out),
        Form::Tt => ([1, m], [1, k], out),
        Form::Dot => ([k, 1], [n, 1], out),
    }
}

#[test]
fn u07_warmup_steps_dung_thu_tu_va_stride() {
    // Nguồn: điều 4 (cỡ lớn 128): 17 bước theo đúng thứ tự, gồm 9 bước f64 (liệt kê ở điều 4); stride.
    let want = [
        WarmupStep {
            dtype: DType::F32,
            form: Form::Nn,
            m: 4,
            n: 4,
            k: 4,
        },
        WarmupStep {
            dtype: DType::F32,
            form: Form::Nt,
            m: 4,
            n: 4,
            k: 4,
        },
        WarmupStep {
            dtype: DType::F32,
            form: Form::Nt,
            m: 128,
            n: 128,
            k: 128,
        },
        WarmupStep {
            dtype: DType::F32,
            form: Form::Tn,
            m: 4,
            n: 4,
            k: 4,
        },
        WarmupStep {
            dtype: DType::F32,
            form: Form::Tn,
            m: 128,
            n: 128,
            k: 128,
        },
        WarmupStep {
            dtype: DType::F32,
            form: Form::Tt,
            m: 4,
            n: 4,
            k: 4,
        },
        WarmupStep {
            dtype: DType::F32,
            form: Form::Tt,
            m: 128,
            n: 128,
            k: 128,
        },
        WarmupStep {
            dtype: DType::F32,
            form: Form::Dot,
            m: 1,
            n: 1,
            k: 512,
        },
        WarmupStep {
            dtype: DType::F64,
            form: Form::Nn,
            m: 4,
            n: 4,
            k: 4,
        },
        WarmupStep {
            dtype: DType::F64,
            form: Form::Nn,
            m: 128,
            n: 128,
            k: 128,
        },
        WarmupStep {
            dtype: DType::F64,
            form: Form::Nt,
            m: 4,
            n: 4,
            k: 4,
        },
        WarmupStep {
            dtype: DType::F64,
            form: Form::Nt,
            m: 128,
            n: 128,
            k: 128,
        },
        WarmupStep {
            dtype: DType::F64,
            form: Form::Tn,
            m: 4,
            n: 4,
            k: 4,
        },
        WarmupStep {
            dtype: DType::F64,
            form: Form::Tn,
            m: 128,
            n: 128,
            k: 128,
        },
        WarmupStep {
            dtype: DType::F64,
            form: Form::Tt,
            m: 4,
            n: 4,
            k: 4,
        },
        WarmupStep {
            dtype: DType::F64,
            form: Form::Tt,
            m: 128,
            n: 128,
            k: 128,
        },
        WarmupStep {
            dtype: DType::F64,
            form: Form::Dot,
            m: 1,
            n: 1,
            k: 512,
        },
    ];
    assert_eq!(STEP_COUNT, 17);
    assert_eq!(WARMUP_STEPS.len(), 17);
    assert_eq!(WARMUP_STEPS, want, "thứ tự và tham số 17 bước");
    for st in WARMUP_STEPS.iter() {
        let got = st.strides();
        let exp = expected_strides(st);
        assert_eq!(got, exp, "stride của {st:?}");
    }
    assert_eq!(
        WARMUP_STEPS[7].strides(),
        ([512, 1], [1, 1], [1, 1]),
        "Dot f32: a [512,1], b [1,1], out [1,1]"
    );
    assert_eq!(
        WARMUP_STEPS[16].strides(),
        ([512, 1], [1, 1], [1, 1]),
        "Dot f64: a [512,1], b [1,1], out [1,1]"
    );
}

// U8 ------------------------------------------------------------------------------------------

fn prefix_letter(p: Prefix) -> char {
    match p {
        Prefix::N => 'N',
        Prefix::R => 'R',
        Prefix::X => 'X',
        _ => '?',
    }
}

#[test]
fn u08_initcode_as_str_to_code_prefix_number() {
    // Nguồn: bảng mã (N-0034…X-0214); Display của Code là "{prefix}-{:04}" (mll_core::diag).
    let table: [(InitCode, &str, char, u16); 12] = [
        (InitCode::N0034, "N-0034", 'N', 34),
        (InitCode::N0035, "N-0035", 'N', 35),
        (InitCode::N0036, "N-0036", 'N', 36),
        (InitCode::N0037, "N-0037", 'N', 37),
        (InitCode::N0038, "N-0038", 'N', 38),
        (InitCode::R0113, "R-0113", 'R', 113),
        (InitCode::R0114, "R-0114", 'R', 114),
        (InitCode::R0115, "R-0115", 'R', 115),
        (InitCode::R0116, "R-0116", 'R', 116),
        (InitCode::X0212, "X-0212", 'X', 212),
        (InitCode::X0213, "X-0213", 'X', 213),
        (InitCode::X0214, "X-0214", 'X', 214),
    ];
    assert_eq!(InitCode::ALL.len(), 12, "InitCode::ALL phải có 12 mã");
    for entry in table.iter() {
        assert!(
            InitCode::ALL.contains(&entry.0),
            "{:?} phải có trong InitCode::ALL",
            entry.0
        );
    }
    for (code, text, letter, num) in table {
        assert_eq!(code.as_str(), text);
        assert_eq!(code.number(), num, "số của {text}");
        assert_eq!(prefix_letter(code.prefix()), letter, "tiền tố của {text}");
        let c = code.to_code().expect("số ≤ 9999 nên luôn Some");
        assert_eq!(c.to_string(), text, "Display của Code bằng as_str()");
    }
}

// U9 ------------------------------------------------------------------------------------------

#[test]
fn u09_hang_so() {
    // Nguồn: điều 3 (k = 2: 2 × 131072 + 8192 = 270336 kB); 3(c) (276824064 B);
    // điều 5(b) ([131072, 139264] kB); điều 4 (T = 10 s; SIGALRM = 14); điều 4 (cỡ bộ đệm 6–9 MiB).
    assert_eq!(H_REQ_KB, 270_336);
    assert_eq!(H_REQ_KB, 2 * 131_072 + 8_192);
    assert_eq!(PROBE_BYTES, 276_824_064);
    assert_eq!(PROBE_BYTES as u64, H_REQ_KB * 1024);
    assert_eq!(DELTA_MIN_KB, 131_072);
    assert_eq!(DELTA_MAX_KB, 139_264);
    assert_eq!(TIMER_SECS, 10);
    assert_eq!(SIGALRM, 14);
    assert_eq!(WarmupBuffer::BYTES, 6_291_456);
    assert!(
        (6 * 1024 * 1024..=9 * 1024 * 1024).contains(&WarmupBuffer::BYTES),
        "bộ đệm ấm phải nằm trong 6–9 MiB (contract điều 4)"
    );
}

// U10 -----------------------------------------------------------------------------------------

#[test]
fn u10_supervisor_code_va_r0115_note() {
    // Nguồn: điều 4 (hết giờ là SIGALRM; R-0115 chưa xác nhận nguyên nhân).
    assert_eq!(supervisor_code_for_signal(14), Some(InitCode::R0115));
    for signo in [1, 2, 6, 9, 11, 13, 15] {
        assert_eq!(
            supervisor_code_for_signal(signo),
            None,
            "signal {signo} không phải SIGALRM"
        );
    }
    assert!(
        R0115_NOTE.contains("chưa xác nhận"),
        "ghi chú R-0115 phải nói chưa xác nhận"
    );
    assert!(
        R0115_NOTE.contains("kill -ALRM"),
        "ghi chú R-0115 phải nêu khả năng kill -ALRM từ ngoài"
    );
}

// U11 -----------------------------------------------------------------------------------------

#[test]
fn u11_trang_thai_ban_dau_va_cong_check_ready() {
    // Cổng trước session: init chưa chạy là không sẵn sàng, mã X-0214.
    assert_eq!(state(), InitState::NotRun, "trạng thái ban đầu");
    assert_eq!(
        check_ready(),
        Err(InitError {
            code: InitCode::X0214,
            detail: Detail::NotReady { running: false },
        })
    );
}

// U12 -----------------------------------------------------------------------------------------

#[test]
fn u12_proc_errno_code() {
    // Nguồn: bảng mã (R-0116 cho cạn tài nguyên; N-0036, N-0037 cho lỗi đọc /proc).
    assert_eq!(proc_errno_code(ProcFile::Overcommit, 24), InitCode::R0116);
    assert_eq!(proc_errno_code(ProcFile::Status, 24), InitCode::R0116);
    assert_eq!(proc_errno_code(ProcFile::Overcommit, 23), InitCode::R0116);
    assert_eq!(proc_errno_code(ProcFile::Status, 12), InitCode::R0116);
    assert_eq!(proc_errno_code(ProcFile::Overcommit, 2), InitCode::N0036);
    assert_eq!(proc_errno_code(ProcFile::Status, 2), InitCode::N0037);
    assert_eq!(proc_errno_code(ProcFile::Status, 13), InitCode::N0037);
    assert_eq!(proc_errno_code(ProcFile::Overcommit, 0), InitCode::N0036);
    assert_eq!(proc_errno_code(ProcFile::Status, -1), InitCode::N0037);
}

// U13 -----------------------------------------------------------------------------------------

#[test]
fn u13_probe_errno_code() {
    // Nguồn: bảng mã (R-0114 thu hẹp: chỉ errno 12; N-0037, N-0038, X-0214).
    assert_eq!(probe_errno_code(12), InitCode::R0114);
    assert_eq!(probe_errno_code(1), InitCode::N0037);
    assert_eq!(probe_errno_code(13), InitCode::N0037);
    assert_eq!(probe_errno_code(11), InitCode::N0038);
    for e in [22, 23, 24, 0, -1] {
        assert_eq!(probe_errno_code(e), InitCode::X0214, "errno {e}");
    }
    for e in -1..=200 {
        assert_eq!(
            probe_errno_code(e) == InitCode::R0114,
            e == 12,
            "errno {e}: chỉ errno 12 cho R-0114"
        );
    }
}

/// Máy có rất nhiều nhóm phụ (dòng `Groups:` dài hàng chục KB) vẫn đọc được; kết quả không
/// phụ thuộc cách chia khúc.
#[test]
fn status_lines_skip_a_huge_groups_line() {
    let groups = "1234567 ".repeat(20_000);
    let text = STATUS_SAMPLE.replace("VmPeak:", &format!("Groups:\t{groups}\nVmPeak:"));
    let want = parse_status(STATUS_SAMPLE.as_bytes());
    assert!(want.is_ok());
    let read = |text: &str, size: usize| {
        let mut lines = StatusLines::new();
        assert!(text.as_bytes().chunks(size).all(|c| lines.push(c)));
        lines.parse()
    };
    for size in [1, 7, 4096] {
        assert_eq!(read(&text, size), want, "khúc {size}");
        // Vẫn chặt như `parse_status`: cụt, thiếu, lặp trường.
        for bad in [
            text.trim_end().to_string(),
            status_without("VmLck:"),
            status_plus("Threads:\t1"),
            String::new(),
        ] {
            assert_eq!(
                read(&bad, size),
                parse_status(bad.as_bytes()),
                "khúc {size}"
            );
        }
    }
    // Không có dòng nào cần: thiếu trường, không phải cụt.
    assert_eq!(read("Name:\tx\n", 3), parse_status(b"Name:\tx\n"));
    // Các dòng cần giữ lặp tới tràn bộ đệm: báo, không ghi quá.
    let mut lines = StatusLines::new();
    assert!(!lines.push("Threads:\t1\n".repeat(200).as_bytes()));
}

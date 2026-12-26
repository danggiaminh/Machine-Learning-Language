//! Kiểm thử bộ định dạng `{:.1}` riêng của CLI (`crates/mll-cli/src/fmt1.rs`).
//!
//! Kỳ vọng là chính `format!("{v:.1}")` của std, không tự tính chuỗi kỳ vọng.
//! Mỗi ca bắt đầu từ tiền tố "x" để kiểm cả việc nối thêm vào `out`.
//! Dung sai: không có. So sánh chuỗi chính xác từng byte.
//!
//! mll-cli là crate nhị phân nên module được nạp bằng `#[path]`.
//! Ca `fmt1_f32_day_du_2_32` đánh dấu `#[ignore]`, chạy tay bằng:
//! `cargo test --release -p mll-cli --test fmt1 -- --ignored`

#[path = "../src/fmt1.rs"]
mod fmt1;

/// LCG tự viết, seed cố định (không thêm crate). Mỗi lượt lấy 32 bit cao.
struct Lcg(u64);

impl Lcg {
    fn step(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 32
    }

    /// 64 bit ngẫu nhiên từ hai lượt, mỗi lượt lấy 32 bit cao của trạng thái.
    fn next_u64(&mut self) -> u64 {
        let hi = self.step();
        let lo = self.step();
        (hi << 32) | lo
    }
}

fn check_f32(v: f32) {
    let mut s = String::from("x");
    fmt1::fmt_f32_1(&mut s, v);
    assert_eq!(s, format!("x{v:.1}"), "f32 bits={:#010x}", v.to_bits());
}

fn check_f64(v: f64) {
    let mut s = String::from("x");
    fmt1::fmt_f64_1(&mut s, v);
    assert_eq!(s, format!("x{v:.1}"), "f64 bits={:#018x}", v.to_bits());
}

#[test]
fn fmt1_bien_f32() {
    // ±0, NaN (âm và có payload), ±inf, số chuẩn nhỏ nhất, số dưới chuẩn nhỏ nhất
    // và lớn nhất, MAX, MIN, cùng danh sách thập phân biên và hoà.
    let mut vals: Vec<f32> = vec![
        0.0,
        -0.0,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7FC0_0001),
        f32::from_bits(0xFFC1_2345),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        -f32::from_bits(1),
        f32::from_bits(0x007F_FFFF),
        -f32::from_bits(0x007F_FFFF),
        f32::MAX,
        f32::MIN,
        16_777_216.0,
        1e10,
        1e20,
        1e30,
        1e38,
    ];
    for d in [
        0.05f32, 0.15, 0.25, 0.35, 0.45, 0.95, 9.95, 99.95, 2.5, 1e-45,
    ] {
        vals.push(d);
        vals.push(-d);
    }
    for v in vals {
        check_f32(v);
    }
}

#[test]
fn fmt1_bien_f64() {
    // Như f32, thêm 16777217.0 (không biểu diễn được ở f32) và các mốc lũy thừa lớn/nhỏ.
    let mut vals: Vec<f64> = vec![
        0.0,
        -0.0,
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7FF8_0000_0000_0001),
        f64::from_bits(0xFFF8_1234_5678_9ABC),
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::MIN_POSITIVE,
        -f64::MIN_POSITIVE,
        f64::from_bits(1),
        -f64::from_bits(1),
        f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        -f64::from_bits(0x000F_FFFF_FFFF_FFFF),
        f64::MAX,
        f64::MIN,
        16_777_216.0,
        16_777_217.0,
        1e10,
        1e20,
        1e30,
        1e38,
        1e300,
        1e-300,
        2f64.powi(63),
        2f64.powi(64),
        2f64.powi(127),
        2f64.powi(128),
    ];
    for d in [
        0.05f64, 0.15, 0.25, 0.35, 0.45, 0.95, 9.95, 99.95, 2.5, 1e-45,
    ] {
        vals.push(d);
        vals.push(-d);
    }
    for v in vals {
        check_f64(v);
    }
}

#[test]
fn fmt1_quet_f32_buoc_4099() {
    for bits in (0..=u32::MAX).step_by(4099) {
        check_f32(f32::from_bits(bits));
    }
}

#[test]
fn fmt1_quet_f32_lech_65537() {
    for bits in (17..=u32::MAX).step_by(65537) {
        check_f32(f32::from_bits(bits));
    }
}

#[test]
fn fmt1_luoi_hoa_f32_chia_20_hai_dau() {
    // n/20 với n ∈ [0, 200000): nhiều ca hoà như 0.25, 0.75; kiểm cả dấu âm.
    for n in 0..200_000u32 {
        let v = n as f32 / 20.0;
        check_f32(v);
        check_f32(-v);
    }
}

#[test]
fn fmt1_luoi_hoa_f64_chia_20_hai_dau() {
    for n in 0..200_000u32 {
        let v = n as f64 / 20.0;
        check_f64(v);
        check_f64(-v);
    }
}

#[test]
fn fmt1_luoi_hoa_f32_chia_100() {
    for n in 0..100_000u32 {
        let v = n as f32 / 100.0;
        check_f32(v);
        check_f32(-v);
    }
}

#[test]
fn fmt1_f64_bit_ngau_nhien_200000() {
    let mut rng = Lcg(0x9E37_79B9_7F4A_7C15);
    for _ in 0..200_000 {
        check_f64(f64::from_bits(rng.next_u64()));
    }
}

#[test]
fn fmt1_f64_trong_pm_1e4_200000() {
    let mut rng = Lcg(0x1234_5678_9ABC_DEF1);
    for _ in 0..200_000 {
        let u = (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        check_f64((2.0 * u - 1.0) * 1e4);
    }
}

#[test]
fn fmt1_noi_nhieu_gia_tri_lien_tiep() {
    // Nhiều lần nối liên tiếp vào cùng `out`: không được mất hay đổi nội dung cũ.
    let mut s = String::from("[");
    fmt1::fmt_f32_1(&mut s, 1.25);
    s.push_str(", ");
    fmt1::fmt_f64_1(&mut s, -0.05);
    s.push_str(", ");
    fmt1::fmt_f32_1(&mut s, f32::NAN);
    s.push(']');
    assert_eq!(
        s,
        format!("[{:.1}, {:.1}, {:.1}]", 1.25f32, -0.05f64, f32::NAN)
    );
}

/// Kiểm đủ: mọi 2^32 mẫu bit f32, chia 4 luồng bằng `std::thread::scope`.
/// Chạy tay: `cargo test --release -p mll-cli --test fmt1 -- --ignored`.
#[test]
#[ignore]
fn fmt1_f32_day_du_2_32() {
    const THREADS: u64 = 4;
    const PER_THREAD: u64 = (1u64 << 32) / THREADS;
    std::thread::scope(|scope| {
        for t in 0..THREADS {
            scope.spawn(move || {
                let lo = t * PER_THREAD;
                for bits in lo..lo + PER_THREAD {
                    check_f32(f32::from_bits(bits as u32));
                }
            });
        }
    });
}

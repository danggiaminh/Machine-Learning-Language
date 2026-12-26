//! Định dạng `{:.1}` riêng cho f32/f64 của báo cáo CLI, ra đúng từng byte
//! như `format!("{v:.1}")` của std nhưng không đi qua chế độ exact
//! (Grisu/Dragon) của std.
//!
//! Thuật toán: mọi giá trị hữu hạn viết được thành v = m·2^e với m nguyên.
//! - e ≥ 0: v là số nguyên, in qua u64 (hoặc u128 khi vượt u64) rồi `.0`.
//! - e < 0: đặt k = −e, chữ số cần in là `m·10 / 2^k` làm tròn nửa về chẵn
//!   theo đúng giá trị nhị phân (như std), rồi in phần nguyên và một chữ số
//!   thập phân. k ≥ 120 thì v·10 < 1/2 nên in `0.0` (không thể hoà).
//! - NaN/±inf và số nguyên vượt u128 nhường lại cho std.
//!
//! Lõi số học chép nguyên văn từ bản đã kiểm:
//! trùng byte với
//! std trên toàn bộ 2^32 mẫu f32 và 212 triệu mẫu f64. Không sửa phép tính
//! nào ở đây mà không kiểm đủ lại. Khác bản gốc duy nhất ở cách nối chữ số
//! ASCII vào `String` (không dùng `unsafe`).
//!
//! Module chỉ dùng std và không tham chiếu `crate::`, vì test nạp nó bằng
//! `#[path = "../src/fmt1.rs"] mod fmt1;`.

use std::fmt::Write as _;

const DIGITS: &[u8; 200] = b"0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

/// Nối các byte ASCII (chỉ chữ số) vào `out`.
#[inline]
fn push_ascii(out: &mut String, bytes: &[u8]) {
    out.extend(bytes.iter().map(|&b| char::from(b)));
}

#[inline]
fn push_u64(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut i = 20;
    while n >= 100 {
        let r = (n % 100) as usize;
        n /= 100;
        i -= 2;
        buf[i..i + 2].copy_from_slice(&DIGITS[r * 2..r * 2 + 2]);
    }
    if n >= 10 {
        let r = n as usize;
        i -= 2;
        buf[i..i + 2].copy_from_slice(&DIGITS[r * 2..r * 2 + 2]);
    } else {
        i -= 1;
        buf[i] = b'0' + n as u8;
    }
    push_ascii(out, &buf[i..]);
}

fn push_u128(out: &mut String, n: u128) {
    if n <= u64::MAX as u128 {
        push_u64(out, n as u64);
        return;
    }
    const E19: u128 = 10_000_000_000_000_000_000;
    push_u128(out, n / E19);
    let mut lo = (n % E19) as u64;
    let mut buf = [b'0'; 19];
    let mut i = 19;
    while lo > 0 {
        i -= 1;
        buf[i] = b'0' + (lo % 10) as u8;
        lo /= 10;
    }
    push_ascii(out, &buf);
}

/// v = m · 2^e, m > 0 hoặc = 0. In phần nguyên và 1 chữ số thập phân, làm tròn
/// chính xác nửa-về-chẵn (giống cách std làm tròn giá trị nhị phân đúng).
/// Trả `false` (chưa ghi gì) khi số nguyên vượt u128: caller nhường std.
#[inline]
fn push_scaled(out: &mut String, m: u64, e: i32) -> bool {
    if e >= 0 {
        if (64 - m.leading_zeros()) as i32 + e <= 64 {
            push_u64(out, m << e);
            out.push_str(".0");
            return true;
        }
        if (64 - m.leading_zeros()) as i32 + e > 128 {
            return false; // ngoài u128: để std lo
        }
        push_u128(out, (m as u128) << e);
        out.push_str(".0");
        return true;
    }
    let k = (-e) as u32;
    if k >= 120 {
        // m·10 < 2^58 nên v·10 < 2^-62 < 1/2: tròn về 0, không thể hoà.
        out.push_str("0.0");
        return true;
    }
    if k <= 63 {
        // m < 2^53 nên m·10 < 2^57: vừa u64.
        let t = m * 10;
        let q = t >> k;
        let r = t & ((1u64 << k) - 1);
        let half = 1u64 << (k - 1);
        let d = if r > half || (r == half && (q & 1) == 1) {
            q + 1
        } else {
            q
        };
        push_u64(out, d / 10);
        out.push('.');
        out.push((b'0' + (d % 10) as u8) as char);
        return true;
    }
    let t = (m as u128) * 10;
    let q = t >> k;
    let r = t & ((1u128 << k) - 1);
    let half = 1u128 << (k - 1);
    let d = if r > half || (r == half && (q & 1) == 1) {
        q + 1
    } else {
        q
    };
    push_u128(out, d / 10);
    out.push('.');
    out.push((b'0' + (d % 10) as u8) as char);
    true
}

/// Nối vào `out` đúng các byte của `format!("{v:.1}")` cho f32.
#[inline]
pub(crate) fn fmt_f32_1(out: &mut String, v: f32) {
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    if exp == 0xff {
        let _ = write!(out, "{v:.1}");
        return;
    }
    let frac = (bits & 0x7f_ffff) as u64;
    let (m, e) = if exp == 0 {
        (frac, -149)
    } else {
        (frac | 0x80_0000, exp - 150)
    };
    let mark = out.len();
    if bits >> 31 != 0 {
        out.push('-');
    }
    if !push_scaled(out, m, e) {
        out.truncate(mark);
        let _ = write!(out, "{v:.1}");
    }
}

/// Nối vào `out` đúng các byte của `format!("{v:.1}")` cho f64.
#[inline]
pub(crate) fn fmt_f64_1(out: &mut String, v: f64) {
    let bits = v.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    if exp == 0x7ff {
        let _ = write!(out, "{v:.1}");
        return;
    }
    let frac = bits & 0x000f_ffff_ffff_ffff;
    let (m, e) = if exp == 0 {
        (frac, -1074)
    } else {
        (frac | 0x0010_0000_0000_0000, exp - 1075)
    };
    let mark = out.len();
    if bits >> 63 != 0 {
        out.push('-');
    }
    if !push_scaled(out, m, e) {
        out.truncate(mark);
        let _ = write!(out, "{v:.1}");
    }
}

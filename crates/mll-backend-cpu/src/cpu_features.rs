//! Cổng tính năng CPU của lane fast (: N-0039).
//!
//! Mọi file dưới `csrc/fast/` biên dịch với `-mavx2 -mfma -mf16c`
//! (`csrc/cflags-fast.txt`): chạy lane fast trên CPU thiếu một trong ba cờ là
//! SIGILL. Driver gọi [`check_fast_cpu`] trước khi nhận
//! `MLL_KERNEL_PATH=fast`.
//!
//! Trạng thái YMM của OS không kiểm riêng: std chỉ báo `avx2` và `fma` khi
//! OSXSAVE bật và XCR0 giữ trạng thái SSE + AVX. Với `f16c` std chỉ đọc bit
//! CPUID, nên điều kiện OS của nó đi theo hai cờ kia.

/// Hàm thuần: `Ok` khi đủ cả ba cờ, không thì `Err` mang tên các cờ thiếu.
pub fn check_fast_features(avx2: bool, fma: bool, f16c: bool) -> Result<(), Vec<&'static str>> {
    let missing: Vec<&'static str> = [("avx2", avx2), ("fma", fma), ("f16c", f16c)]
        .into_iter()
        .filter(|&(_, present)| !present)
        .map(|(name, _)| name)
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(missing)
    }
}

/// [`check_fast_features`] với các cờ dò được trên máy đang chạy.
#[cfg(target_arch = "x86_64")]
pub fn check_fast_cpu() -> Result<(), Vec<&'static str>> {
    check_fast_features(
        std::arch::is_x86_feature_detected!("avx2"),
        std::arch::is_x86_feature_detected!("fma"),
        std::arch::is_x86_feature_detected!("f16c"),
    )
}

/// Ngoài x86_64 lane fast không được build (`build.rs`), nên luôn từ chối.
#[cfg(not(target_arch = "x86_64"))]
pub fn check_fast_cpu() -> Result<(), Vec<&'static str>> {
    check_fast_features(false, false, false)
}

#[cfg(test)]
mod tests {
    use super::check_fast_features;

    #[test]
    fn every_combination_reports_exactly_the_missing_features() {
        let cases: [(bool, bool, bool, &[&str]); 8] = [
            (true, true, true, &[]),
            (false, true, true, &["avx2"]),
            (true, false, true, &["fma"]),
            (true, true, false, &["f16c"]),
            (false, false, true, &["avx2", "fma"]),
            (false, true, false, &["avx2", "f16c"]),
            (true, false, false, &["fma", "f16c"]),
            (false, false, false, &["avx2", "fma", "f16c"]),
        ];
        for (avx2, fma, f16c, missing) in cases {
            let want = if missing.is_empty() {
                Ok(())
            } else {
                Err(missing.to_vec())
            };
            assert_eq!(
                check_fast_features(avx2, fma, f16c),
                want,
                "avx2={avx2} fma={fma} f16c={f16c}"
            );
        }
    }
}

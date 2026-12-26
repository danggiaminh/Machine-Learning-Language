//! Kiểm thử `MemoryQuery` CPU (S5c-03) trên hàm thuần.
//!
//! Không đọc `/proc` hay cgroup thật trong các ca chính: parse và phân loại
//! lỗi được kiểm trực tiếp. Một ca cuối chỉ khẳng định `CpuMemoryQuery`
//! trả `Ok` với khối liền `None` trên máy chạy test (nếu đọc được).

use mll_backend_cpu::mem_query::{
    CgroupLimit, CpuMemoryQuery, cgroup_ancestors, cgroup_min_free_from, classify_io_error,
    parse_cgroup_limit, parse_memavailable_kb, parse_self_cgroup,
};
use mll_core::plan::{MemoryQuery, QueryError};
use std::io;

#[test]
fn memavailable_parses_kib_and_trims_unit() {
    let content = "MemTotal: 16384000 kB\nMemAvailable:    1532028 kB\nMemFree: 1 kB\n";
    assert_eq!(
        parse_memavailable_kb(content).expect("parse Ok"),
        1532028 * 1024
    );
}

#[test]
fn memavailable_missing_garbage_and_overflow_are_unavailable() {
    assert!(matches!(
        parse_memavailable_kb("MemTotal: 1 kB\n"),
        Err(QueryError::Unavailable { .. })
    ));
    assert!(matches!(
        parse_memavailable_kb("MemAvailable: nope kB\n"),
        Err(QueryError::Unavailable { .. })
    ));
    assert!(matches!(
        parse_memavailable_kb("MemAvailable:\n"),
        Err(QueryError::Unavailable { .. })
    ));
    let huge = format!("MemAvailable: {} kB\n", u64::MAX);
    assert!(matches!(
        parse_memavailable_kb(&huge),
        Err(QueryError::Unavailable { .. })
    ));
}

#[test]
fn cgroup_limit_max_is_unlimited_and_finite_subtracts_saturating() {
    assert_eq!(
        parse_cgroup_limit("max\n", "123\n").expect("max parse Ok"),
        CgroupLimit::Unlimited
    );
    assert_eq!(
        parse_cgroup_limit("2147483648\n", "1073741824\n").expect("finite Ok"),
        CgroupLimit::Limited(1073741824)
    );
    // current vượt max -> bão hòa về 0, không âm/thiếu.
    assert_eq!(
        parse_cgroup_limit("100\n", "250\n").expect("saturating Ok"),
        CgroupLimit::Limited(0)
    );
}

#[test]
fn cgroup_limit_truncated_or_garbage_is_unavailable() {
    for (max, current) in [
        ("", "1"),
        ("100", ""),
        ("100 200", "1"),
        ("100", "1 2"),
        ("nope", "1"),
        ("100", "nope"),
    ] {
        assert!(
            matches!(
                parse_cgroup_limit(max, current),
                Err(QueryError::Unavailable { .. })
            ),
            "max={max:?} current={current:?} phải Unavailable"
        );
    }
}

#[test]
fn self_cgroup_parses_v2_line_and_ancestors_stop_at_root() {
    let content = "0::/user.slice/user-1000.slice/session.scope\n";
    let leaf = parse_self_cgroup(content).expect("v2 Ok");
    assert_eq!(leaf, "/user.slice/user-1000.slice/session.scope");
    let ancestors = cgroup_ancestors(&leaf).expect("ancestors Ok");
    assert_eq!(ancestors.len(), 4);
    assert_eq!(
        ancestors.last().unwrap().to_string_lossy(),
        "/sys/fs/cgroup"
    );
    assert_eq!(
        ancestors.first().unwrap().to_string_lossy(),
        "/sys/fs/cgroup/user.slice/user-1000.slice/session.scope"
    );

    assert!(matches!(
        parse_self_cgroup("12:memory:/docker/abc\n"),
        Err(QueryError::Unavailable { .. })
    ));
    assert!(matches!(
        cgroup_ancestors("/../escape"),
        Err(QueryError::Unavailable { .. })
    ));
    let inside = cgroup_ancestors("/sys/fs/cgroup/absolute-inside")
        .expect("đường tuyệt đối dưới root phải Ok");
    assert_eq!(
        inside.first().unwrap().to_string_lossy(),
        "/sys/fs/cgroup/absolute-inside"
    );
    assert_eq!(inside.last().unwrap().to_string_lossy(), "/sys/fs/cgroup");
}

#[test]
fn errno_classification_matches_c4() {
    for (code, is_resources) in [(24, true), (23, true), (12, true), (2, false), (13, false)] {
        let error = io::Error::from_raw_os_error(code);
        let classified = classify_io_error("/proc/meminfo", &error);
        if is_resources {
            assert!(
                matches!(classified, QueryError::OutOfProcessResources { .. }),
                "errno {code} phải hết-tài-nguyên: {classified:?}"
            );
        } else {
            assert!(
                matches!(classified, QueryError::Unavailable { .. }),
                "errno {code} phải Unavailable: {classified:?}"
            );
        }
    }
}

#[test]
fn cpu_query_reports_ok_with_none_contiguous_on_this_host() {
    // Ca máy thật duy nhất: chỉ khẳng định hợp đồng trả về (khối liền None),
    // không khẳng định giá trị trống vì máy test thay đổi.
    match CpuMemoryQuery.query_memory() {
        Ok(memory) => {
            assert_eq!(memory.largest_contiguous_bytes, None);
            assert_eq!(memory.largest_contiguous(), memory.free_bytes);
        }
        Err(QueryError::Unavailable { .. }) => {
            // Máy không có /proc đầy đủ vẫn là kết quả hợp lệ của hợp đồng.
        }
        Err(QueryError::OutOfProcessResources { .. }) => {
            panic!("máy test không nên hết tài nguyên tiến trình khi đọc /proc")
        }
    }
}
#[test]
fn cgroup_leaf_missing_and_missing_current_are_unavailable() {
    // Major 1/2: thư mục lá thiếu và thiếu memory.current đều là N-0040 (Unavailable),
    // còn hệ không có cgroup v2 (root vắng) là Ok(None) nhất quán.
    let base = std::env::temp_dir().join(format!("mll-cg-test-{}", std::process::id()));
    let root = base.join("root");
    let leaf_dir = root.join("a/b");
    std::fs::create_dir_all(&leaf_dir).expect("tạo cây cgroup tạm");
    let self_cgroup = base.join("self_cgroup");
    std::fs::write(&self_cgroup, "0::/a/b\n").expect("ghi self cgroup");

    // Lá có thư mục nhưng không có memory.max/current ở nút gốc -> Ok(None) khi mọi mức bỏ qua.
    let result = cgroup_min_free_from(&root, &self_cgroup);
    assert_eq!(result.expect("thư mục có mặt, không file max"), None);

    // Có memory.max ở gốc nhưng thiếu memory.current -> Unavailable.
    std::fs::write(root.join("memory.max"), "1000000\n").expect("ghi max gốc");
    let result = cgroup_min_free_from(&root, &self_cgroup);
    assert!(
        matches!(result, Err(QueryError::Unavailable { .. })),
        "thiếu current phải N-0040: {result:?}"
    );

    // Thư mục lá bị xóa -> cùng một luật N-0040 (không fail-open).
    let _ = std::fs::remove_dir_all(&leaf_dir);
    let result = cgroup_min_free_from(&root, &self_cgroup);
    assert!(
        matches!(result, Err(QueryError::Unavailable { .. })),
        "lá thiếu phải N-0040: {result:?}"
    );

    // Root vắng hẳn -> không có cgroup v2 -> Ok(None) nhất quán.
    let missing_root = base.join("no-such-root");
    assert_eq!(
        cgroup_min_free_from(&missing_root, &self_cgroup).expect("không root"),
        None
    );

    let _ = std::fs::remove_dir_all(&base);
}

/// Page cache thu hồi được (`memory.stat`) không phải phần đã dùng: trống =
/// max - (current - (file sạch)). Thiếu hay hỏng `memory.stat` thì tính như trước.
#[test]
fn cgroup_free_counts_reclaimable_page_cache() {
    let base = std::env::temp_dir().join(format!("mll-cg-cache-{}", std::process::id()));
    let root = base.join("root");
    std::fs::create_dir_all(&root).expect("tạo cây cgroup tạm");
    let self_cgroup = base.join("self_cgroup");
    std::fs::write(&self_cgroup, "0::/\n").expect("ghi self cgroup");
    std::fs::write(root.join("memory.max"), "1000\n").expect("ghi max");
    std::fs::write(root.join("memory.current"), "900\n").expect("ghi current");
    let free = || cgroup_min_free_from(&root, &self_cgroup).expect("đọc được");
    assert_eq!(free(), Some(100));
    for (stat, want) in [
        (
            "anon 200\nfile 700\ninactive_file 500\nactive_file 200\nfile_dirty 30\nfile_writeback 20\n",
            750,
        ),
        // Bẩn nhiều hơn cache, hay cache nhiều hơn current: bão hòa.
        ("inactive_file 10\nactive_file 0\nfile_dirty 50\n", 100),
        ("inactive_file 5000\nactive_file 0\n", 1000),
        ("inactive_file x\nactive_file 10\n", 100),
        ("", 100),
    ] {
        std::fs::write(root.join("memory.stat"), stat).expect("ghi stat");
        assert_eq!(free(), Some(want), "{stat:?}");
    }
    let _ = std::fs::remove_dir_all(&base);
}

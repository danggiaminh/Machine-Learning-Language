//! `MemoryQuery` cho backend CPU.
//!
//! Đọc `MemAvailable` trong `/proc/meminfo`; trong cgroup v2 đọc thêm
//! `memory.max - memory.current` ở cgroup của tiến trình và mọi cgroup cha
//! tới gốc mount, bão hòa về 0, `max` là không giới hạn; mức có thư mục mà
//! không có `memory.max` bỏ qua; đường dẫn ngoài root, thư mục lá thiếu,
//! đọc cụt → N-0040; lấy số nhỏ hơn. Không cộng biên an toàn ngầm.
//!
//! Phần đọc/gán nhãn lỗi được tách thành hàm thuần trên chuỗi để kiểm thử
//! không phụ thuộc máy hiện tại: `parse_memavailable_kb`,
//! `parse_cgroup_limit`, `classify_io_error`. CPU không có phân mảnh mức
//! thiết bị theo nghĩa khối liền nên luôn trả `None` cho khối liền lớn nhất
//! (core coi bằng tổng trống).

use mll_core::plan::{DeviceMemory, MemoryQuery, QueryError};
use std::io;
use std::path::{Path, PathBuf};

const CGROUP_V2_ROOT: &str = "/sys/fs/cgroup";
const MEMINFO_PATH: &str = "/proc/meminfo";
const SELF_CGROUP_PATH: &str = "/proc/self/cgroup";

fn unavailable(detail: impl Into<String>) -> QueryError {
    QueryError::Unavailable {
        detail: detail.into(),
    }
}

fn out_of_resources(detail: impl Into<String>) -> QueryError {
    QueryError::OutOfProcessResources {
        detail: detail.into(),
    }
}

/// Phân loại lỗi đọc số liệu: EMFILE/ENFILE/ENOMEM -> hết tài nguyên tiến
/// trình (R-0111 ở tầng trên); mọi lỗi khác -> không kiểm được (N-0040).
pub fn classify_io_error(path: &str, error: &io::Error) -> QueryError {
    let detail = format!("{path}: {error}");
    match error.raw_os_error() {
        Some(code)
            if code == libc_errno::EMFILE
                || code == libc_errno::ENFILE
                || code == libc_errno::ENOMEM =>
        {
            out_of_resources(detail)
        }
        _ => unavailable(detail),
    }
}

// Chỉ đúng trên Linux (asm-generic/errno-base.h): ENOMEM=12, ENFILE=23, EMFILE=24.
// Backend CPU hiện chỉ chạy trên linux x86_64 gnu; target khác phải kiểm lại.
mod libc_errno {
    pub const EMFILE: i32 = 24;
    pub const ENFILE: i32 = 23;
    pub const ENOMEM: i32 = 12;
}

fn read_required(path: &Path) -> Result<String, QueryError> {
    std::fs::read_to_string(path).map_err(|e| classify_io_error(&path.display().to_string(), &e))
}

/// Parse giá trị KiB của `MemAvailable` trong nội dung `/proc/meminfo`.
pub fn parse_memavailable_kb(content: &str) -> Result<u64, QueryError> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let trimmed = rest.trim();
            let number = trimmed
                .split_whitespace()
                .next()
                .ok_or_else(|| unavailable("MemAvailable without a value"))?;
            let kb: u64 = number
                .parse()
                .map_err(|_| unavailable("MemAvailable is not a number"))?;
            return kb
                .checked_mul(1024)
                .ok_or_else(|| unavailable("MemAvailable overflows byte conversion"));
        }
    }
    Err(unavailable("MemAvailable missing from /proc/meminfo"))
}

/// Giới hạn cgroup đã parse từ một mức: `None` nghĩa là không giới hạn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CgroupLimit {
    Limited(u64),
    Unlimited,
}

/// Parse `memory.max` + `memory.current` của một mức cgroup.
pub fn parse_cgroup_limit(
    max_content: &str,
    current_content: &str,
) -> Result<CgroupLimit, QueryError> {
    let max_text = max_content.trim();
    let current_text = current_content.trim();
    if current_text.is_empty() || current_text.split_whitespace().count() != 1 {
        return Err(unavailable("memory.current is empty or truncated"));
    }
    let current: u64 = current_text
        .parse()
        .map_err(|_| unavailable("memory.current is not a number"))?;
    if max_text == "max" {
        return Ok(CgroupLimit::Unlimited);
    }
    if max_text.is_empty() || max_text.split_whitespace().count() != 1 {
        return Err(unavailable("memory.max is empty or truncated"));
    }
    let max: u64 = max_text
        .parse()
        .map_err(|_| unavailable("memory.max is not a number"))?;
    Ok(CgroupLimit::Limited(max.saturating_sub(current)))
}

/// Page cache mà nhân thu hồi được ngay khi cgroup cần bộ nhớ, theo `memory.stat`:
/// trang file sạch (`inactive_file + active_file - file_dirty - file_writeback`).
/// Không đọc được hai dòng đầu thì trả 0.
pub fn parse_reclaimable_cache(stat_content: &str) -> u64 {
    let field = |key: &str| {
        stat_content
            .lines()
            .find_map(|line| line.strip_prefix(key)?.strip_prefix(' '))
            .map(|value| value.trim().parse::<u64>())
    };
    let [Some(Ok(inactive)), Some(Ok(active))] = ["inactive_file", "active_file"].map(field) else {
        return 0;
    };
    // Dòng bẩn có mà hỏng thì không biết trừ bao nhiêu: coi như bẩn hết.
    let busy = |key| field(key).map_or(0, |v| v.unwrap_or(u64::MAX));
    inactive
        .saturating_add(active)
        .saturating_sub(busy("file_dirty"))
        .saturating_sub(busy("file_writeback"))
}

/// Đọc đường cgroup của tiến trình từ `/proc/self/cgroup` (dòng `0::...`).
pub fn parse_self_cgroup(content: &str) -> Result<String, QueryError> {
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("0::") {
            let path = rest.trim();
            if path.is_empty() {
                return Err(unavailable("cgroup path in /proc/self/cgroup is empty"));
            }
            return Ok(path.to_string());
        }
    }
    Err(unavailable("no cgroup v2 entry in /proc/self/cgroup"))
}

/// Chuỗi thư mục cgroup từ lá tới gốc mount (không gồm chính root hai lần).
pub fn cgroup_ancestors(leaf: &str) -> Result<Vec<PathBuf>, QueryError> {
    cgroup_ancestors_under(Path::new(CGROUP_V2_ROOT), leaf)
}

pub fn cgroup_min_free_from(
    root: &Path,
    self_cgroup_path: &Path,
) -> Result<Option<u64>, QueryError> {
    // Luật nhất quán: chỉ khi hệ thống chắc chắn không có cgroup v2
    // (không có thư mục gốc mount) mới coi như không có giới hạn cgroup.
    // Mọi ca còn lại không đọc được số liệu đều là N-0040.
    if !root.exists() {
        return Ok(None);
    }
    let self_cgroup_content = std::fs::read_to_string(self_cgroup_path)
        .map_err(|e| classify_io_error(&self_cgroup_path.display().to_string(), &e))?;
    let leaf = parse_self_cgroup(&self_cgroup_content)?;
    let ancestors = cgroup_ancestors_under(root, &leaf)?;
    let mut best: Option<u64> = None;
    for dir in &ancestors {
        // Thư mục (kể cả lá) không tồn tại là N-0040, không bỏ qua.
        let metadata = std::fs::metadata(dir)
            .map_err(|e| classify_io_error(&dir.display().to_string(), &e))?;
        if !metadata.is_dir() {
            return Err(unavailable(format!(
                "cgroup directory {} is not a directory",
                dir.display()
            )));
        }
        let max_path = dir.join("memory.max");
        let max_content = match std::fs::read_to_string(&max_path) {
            Ok(content) => content,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(classify_io_error(&max_path.display().to_string(), &e)),
        };
        let current_path = dir.join("memory.current");
        let current_content = read_required(&current_path)?;
        match parse_cgroup_limit(&max_content, &current_content)? {
            CgroupLimit::Unlimited => {}
            CgroupLimit::Limited(free) => {
                // `memory.current` gồm cả page cache. `memory.stat` không đọc được thì
                // coi như không có gì để thu hồi.
                let stat = std::fs::read_to_string(dir.join("memory.stat")).unwrap_or_default();
                let current = current_content.trim().parse().unwrap_or(0);
                let max = max_content.trim().parse().unwrap_or(u64::MAX);
                let free = free
                    .saturating_add(parse_reclaimable_cache(&stat).min(current))
                    .min(max);
                best = Some(best.map_or(free, |current_best: u64| current_best.min(free)));
            }
        }
    }
    Ok(best)
}

fn cgroup_ancestors_under(root: &Path, leaf: &str) -> Result<Vec<PathBuf>, QueryError> {
    let leaf_path = Path::new(leaf);
    let relative = if let Ok(rel) = leaf_path.strip_prefix(root) {
        rel.to_path_buf()
    } else if leaf_path.is_absolute() {
        match leaf_path.strip_prefix("/") {
            Ok(rel) => rel.to_path_buf(),
            Err(_) => {
                return Err(unavailable(format!(
                    "cgroup path {leaf} is outside the cgroup root"
                )));
            }
        }
    } else {
        leaf_path.to_path_buf()
    };
    let mut dirs = Vec::new();
    let mut current = root.to_path_buf();
    dirs.push(current.clone());
    for component in relative.components() {
        use std::path::Component;
        match component {
            Component::Normal(part) => {
                current.push(part);
                dirs.push(current.clone());
            }
            Component::CurDir => {}
            _ => {
                return Err(unavailable(format!(
                    "cgroup path {leaf} is outside the cgroup root"
                )));
            }
        }
    }
    dirs.reverse();
    Ok(dirs)
}

fn cgroup_min_free() -> Result<Option<u64>, QueryError> {
    cgroup_min_free_from(Path::new(CGROUP_V2_ROOT), Path::new(SELF_CGROUP_PATH))
}

/// Backend CPU đọc số liệu bộ nhớ thật của tiến trình hiện tại.
#[derive(Debug, Clone, Copy, Default)]
pub struct CpuMemoryQuery;

impl MemoryQuery for CpuMemoryQuery {
    fn query_memory(&self) -> Result<DeviceMemory, QueryError> {
        let meminfo = read_required(Path::new(MEMINFO_PATH))?;
        let mem_available = parse_memavailable_kb(&meminfo)?;
        let cgroup_free = cgroup_min_free()?;
        let free_bytes = match cgroup_free {
            Some(limit) => mem_available.min(limit),
            None => mem_available,
        };
        Ok(DeviceMemory {
            free_bytes,
            largest_contiguous_bytes: None,
        })
    }
}

/// Đỉnh RSS (KiB) lớn nhất trong các tiến trình con đã kết thúc và đã được chờ.
#[cfg(all(target_os = "linux", target_pointer_width = "64"))]
// Ranh giới: `getrusage` của libc.
#[allow(unsafe_code)]
pub fn children_peak_rss_kib() -> io::Result<i64> {
    // `struct rusage` của Linux 64-bit: hai timeval (4 từ) rồi 14 long; `ru_maxrss` là từ thứ 4.
    // SAFETY: đúng chữ ký `getrusage(2)` của libc Linux 64-bit.
    unsafe extern "C" {
        fn getrusage(who: i32, usage: *mut [i64; 18]) -> i32;
    }
    const RUSAGE_CHILDREN: i32 = -1;
    let mut usage = [0i64; 18];
    // SAFETY: `usage` ghi được, dài 144 byte đúng cỡ `struct rusage` ở trên và căn 8.
    if unsafe { getrusage(RUSAGE_CHILDREN, &mut usage) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(usage[4])
}

/// Bố cục `struct rusage` ở hệ khác chưa kiểm nên không hỏi.
#[cfg(not(all(target_os = "linux", target_pointer_width = "64")))]
pub fn children_peak_rss_kib() -> io::Result<i64> {
    Err(io::ErrorKind::Unsupported.into())
}

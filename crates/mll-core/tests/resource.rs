//! Kiểm thử kiểm tài nguyên.
//!
//! Backend giả đếm số lần `query_memory` để ghim "đúng một lần". Ca
//! phân mảnh: tổng trống 4 GiB, khối liền lớn nhất
//! 2 GiB, step cần 2,552 MiB -> R-0112. Không đọc
//! `/proc` thật.

use mll_core::plan::{
    CPU_FIXED_OVERHEAD_BYTES, DeviceMemory, MemoryQuery, QueryError, RegionBlocks,
    ResourceErrorKind, check_resources, check_resources_cpu,
};
use std::cell::Cell;

struct FakeBackend {
    result: Result<DeviceMemory, QueryError>,
    calls: Cell<usize>,
}

impl FakeBackend {
    fn ok(free: u64, largest: Option<u64>) -> Self {
        FakeBackend {
            result: Ok(DeviceMemory {
                free_bytes: free,
                largest_contiguous_bytes: largest,
            }),
            calls: Cell::new(0),
        }
    }
    fn err(result: QueryError) -> Self {
        FakeBackend {
            result: Err(result),
            calls: Cell::new(0),
        }
    }
}

impl MemoryQuery for FakeBackend {
    fn query_memory(&self) -> Result<DeviceMemory, QueryError> {
        self.calls.set(self.calls.get() + 1);
        self.result.clone()
    }
}

fn blocks(weights: u64, step: u64) -> RegionBlocks {
    RegionBlocks {
        weights_bytes: weights,
        step_bytes: step,
        ..Default::default()
    }
}

#[test]
fn sufficient_total_and_contiguous_passes_and_queries_once() {
    let backend = FakeBackend::ok(4096, Some(2048));
    check_resources(&backend, &blocks(512, 1024), 128).expect("đủ tổng và khối liền");
    assert_eq!(backend.calls.get(), 1, "query_memory đúng một lần");
}

#[test]
fn insufficient_total_is_r0111_including_overhead() {
    // Tổng kế hoạch 1536 + overhead 128 = 1664 > 1600 trống.
    let backend = FakeBackend::ok(1600, Some(1600));
    let err = check_resources(&backend, &blocks(512, 1024), 128).expect_err("thiếu tổng");
    assert_eq!(err.code_number(), Some(111));
    assert!(matches!(
        err.kind,
        ResourceErrorKind::InsufficientTotal {
            needed_bytes: 1664,
            free_bytes: 1600
        }
    ));
    assert_eq!(backend.calls.get(), 1);
    let diag = err
        .diagnostic(&blocks(512, 1024), "session start")
        .expect("phải có diagnostic");
    assert_eq!(diag.code().to_string(), "R-0111");
}

#[test]
fn fragmentation_spec_example_is_r0112() {
    // trống 4 GiB, liền lớn nhất 2 GiB, step 2,675,965,952 B (2,552 MiB).
    let backend = FakeBackend::ok(4 * 1024 * 1024 * 1024, Some(2 * 1024 * 1024 * 1024));
    let spec_blocks = RegionBlocks {
        weights_bytes: 166_234_112,
        grads_bytes: 166_234_112,
        optimizer_state_bytes: 332_468_224,
        staging_bytes: 131_072,
        step_bytes: 2_675_965_952,
        scratch_bytes: 0,
        paged_metadata_bytes: 0,
        paged_pool_bytes: 0,
    };
    let err = check_resources(&backend, &spec_blocks, 0).expect_err("phân mảnh phải lỗi");
    assert_eq!(err.code_number(), Some(112));
    assert!(matches!(
        err.kind,
        ResourceErrorKind::InsufficientContiguous {
            needed_block_bytes: 2_675_965_952,
            ..
        }
    ));
    assert_eq!(backend.calls.get(), 1);
}

#[test]
fn none_largest_contiguous_means_free_bytes() {
    // Backend không phân mảnh mức thiết bị: None coi bằng tổng trống.
    let backend = FakeBackend::ok(2048, None);
    check_resources(&backend, &blocks(512, 1024), 0).expect("None -> dùng free_bytes");
    let tight = FakeBackend::ok(1024, None);
    let err = check_resources(&tight, &blocks(512, 1024), 0)
        .expect_err("khối 1024 bằng liền 1024 nhưng tổng 1536 thiếu");
    assert!(matches!(
        err.kind,
        ResourceErrorKind::InsufficientTotal { .. }
    ));
}

#[test]
fn query_errors_map_to_r0111_and_n0040() {
    let exhausted = FakeBackend::err(QueryError::OutOfProcessResources {
        detail: "EMFILE".to_string(),
    });
    let err = check_resources(&exhausted, &blocks(1, 1), 0).expect_err("EMFILE -> R-0111");
    assert_eq!(err.code_number(), Some(111));
    assert_eq!(exhausted.calls.get(), 1);

    let unavailable = FakeBackend::err(QueryError::Unavailable {
        detail: "missing MemAvailable".to_string(),
    });
    let err = check_resources(&unavailable, &blocks(1, 1), 0).expect_err("thiếu số liệu -> N-0040");
    assert_eq!(err.code_number(), Some(40));
    let diag = err
        .diagnostic(&blocks(1, 1), "session start")
        .expect("N-0040 phải có diagnostic");
    assert_eq!(diag.code().to_string(), "N-0040");
    assert_eq!(
        diag.responsibility(),
        mll_core::diag::Responsibility::Unsupported
    );
}

#[test]
fn exact_total_boundary_passes_and_one_byte_short_fails() {
    let backend = FakeBackend::ok(1536, Some(1024));
    check_resources(&backend, &blocks(512, 1024), 0).expect("vừa đúng tổng");

    let short = FakeBackend::ok(1535, Some(1024));
    assert!(check_resources(&short, &blocks(512, 1024), 0).is_err());
}

#[test]
fn cpu_default_overhead_is_131072_kib() {
    assert_eq!(CPU_FIXED_OVERHEAD_BYTES, 131_072 * 1024);
    let backend = FakeBackend::ok(CPU_FIXED_OVERHEAD_BYTES + 100, Some(4096));
    check_resources_cpu(&backend, &blocks(60, 40)).expect("đủ với overhead CPU");
    assert_eq!(backend.calls.get(), 1);
}

#[test]
fn overhead_overflow_is_structured_not_wrap() {
    // total() vừa (u64::MAX-10) nhưng cộng overhead 1000 tràn -> đúng nhánh
    // TotalOverflow ở resource (mang R-0110 như tràn tổng), không phải Budget
    // từ total().
    let backend = FakeBackend::ok(u64::MAX, Some(u64::MAX));
    let only_weights = RegionBlocks {
        weights_bytes: u64::MAX - 10,
        ..Default::default()
    };
    let err = check_resources(&backend, &only_weights, 1000)
        .expect_err("cộng overhead tràn phải lỗi cấu trúc");
    assert!(
        matches!(
            &err.kind,
            ResourceErrorKind::TotalOverflow {
                field: "fixed overhead"
            }
        ),
        "phải đúng nhánh cộng overhead: {err:?}"
    );
    assert_eq!(err.code_number(), Some(110));
    assert_eq!(backend.calls.get(), 1);
}

#[test]
fn blocks_total_overflow_is_r0110_before_querying_backend() {
    let backend = FakeBackend::ok(u64::MAX, Some(u64::MAX));
    let overflow_blocks = RegionBlocks {
        weights_bytes: u64::MAX,
        grads_bytes: 1,
        ..Default::default()
    };
    let err = check_resources(&backend, &overflow_blocks, 0)
        .expect_err("tổng kế hoạch tràn phải lỗi trước backend");
    assert!(
        matches!(
            &err.kind,
            ResourceErrorKind::Budget(mll_core::plan::budget::BudgetError {
                kind: mll_core::plan::budget::BudgetErrorKind::TotalOverflow { .. }
            })
        ),
        "phải là Budget(TotalOverflow): {err:?}"
    );
    assert_eq!(err.code_number(), Some(110));
    assert_eq!(backend.calls.get(), 0, "không được chạm backend");
}

#[test]
fn zero_blocks_pass_with_zero_free_after_query_once() {
    let backend = FakeBackend::ok(0, Some(0));
    check_resources(&backend, &RegionBlocks::default(), 0).expect("kế hoạch rỗng qua");
    assert_eq!(backend.calls.get(), 1);
}

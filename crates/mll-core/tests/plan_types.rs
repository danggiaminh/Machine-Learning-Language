//! Kiểm thử hợp đồng kế hoạch.
//!
//! Tiêu chí căn lề (áp cho hàm thuần):
//! khai báo 64 B với backend 256 B cho căn lề thực 256; khai báo
//! 512 B với backend 64 B cho 512; alignment 0 hay 96 là lỗi U. Không có
//! thuật toán planner ở đợt này.

use mll_core::plan::{KernelPath, PlanConfig, SessionPlanInput, validate_alignment};

#[test]
fn effective_alignment_is_max_of_declared_and_backend() {
    assert_eq!(validate_alignment(64, 256).expect("64/256 hợp lệ"), 256);
    assert_eq!(validate_alignment(512, 64).expect("512/64 hợp lệ"), 512);
    assert_eq!(validate_alignment(256, 64).expect("mặc định hợp lệ"), 256);
}

#[test]
fn zero_or_non_power_of_two_alignment_is_error() {
    assert!(validate_alignment(0, 64).is_err());
    assert!(validate_alignment(96, 64).is_err());
    assert!(validate_alignment(64, 0).is_err());
    assert!(validate_alignment(64, 96).is_err());
}

#[test]
fn plan_config_defaults_match_spec_core() {
    let train = PlanConfig::train(4 * 1024 * 1024 * 1024);
    assert_eq!(train.effective_alignment().expect("train hợp lệ"), 256);
    assert_eq!(train.backend_alignment, 64);
    assert_eq!(train.page_tokens, 16);
    assert!(!train.debug_poison);

    let infer = PlanConfig::infer(768 * 1024 * 1024, 512 * 1024 * 1024, 8);
    assert_eq!(infer.paged_budget_bytes, Some(512 * 1024 * 1024));
    assert_eq!(infer.max_sequences, Some(8));
}

#[test]
fn session_input_is_fixed_before_planning() {
    let input = SessionPlanInput {
        config: PlanConfig::infer(1 << 20, 1 << 19, 2),
        kernel_path: KernelPath::Fast,
        thread_count: 4,
    };
    assert_eq!(input.ws_slice_count(), 4);
    assert!(input.packed_weights_enabled());

    let reference = SessionPlanInput {
        kernel_path: KernelPath::Ref,
        thread_count: 0,
        ..input
    };
    assert_eq!(reference.ws_slice_count(), 1);
    assert!(!reference.packed_weights_enabled());
}

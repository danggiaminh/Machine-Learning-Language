//! Thang loss cho mixed precision: cấu hình
//! `PlanConfig.loss_scale` và kiểm miền ở `validate_plan_config`.
//!
//! Mẫu assert lỗi theo `tests/budget.rs` / `tests/plan_mixed_precision.rs`:
//! lỗi là `BudgetErrorKind::InvalidConfig` tường minh, không mượn mã
//! R-0110 của vượt ngân sách. Giá trị này không thuộc `StepPlan` (planner
//! không mang nó); driver runtime dùng làm seed backward — đường đó
//! được pin ở `mll-cli/tests/run.rs`.

use mll_core::plan::{BudgetErrorKind, PlanConfig, validate_plan_config};

#[test]
fn loss_scale_defaults_to_none_in_every_constructor() {
    assert_eq!(PlanConfig::train(1 << 20).loss_scale, None);
    assert_eq!(PlanConfig::infer(1 << 20, 1 << 19, 2).loss_scale, None);
    // None luôn hợp lệ (tắt thang = hành vi cũ).
    assert!(validate_plan_config(&PlanConfig::train(1 << 20)).is_ok());
    assert!(validate_plan_config(&PlanConfig::infer(1 << 20, 1 << 19, 2)).is_ok());
}

#[test]
fn validate_accepts_positive_finite_loss_scale() {
    let mut config = PlanConfig::train(1 << 20);
    config.loss_scale = Some(1024.0);
    assert!(
        validate_plan_config(&config).is_ok(),
        "loss_scale 1024.0 hữu hạn dương phải hợp lệ"
    );
}

#[test]
fn validate_rejects_zero_negative_nan_and_infinite_loss_scale() {
    for scale in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut config = PlanConfig::train(1 << 20);
        config.loss_scale = Some(scale);
        let err =
            validate_plan_config(&config).expect_err("loss_scale 0/âm/NaN/vô hạn phải bị từ chối");
        assert!(
            matches!(&err.kind, BudgetErrorKind::InvalidConfig { .. }),
            "loss_scale {scale} phải là InvalidConfig, được: {:?}",
            err.kind
        );
        assert!(
            err.to_string().contains("loss_scale"),
            "lỗi phải nêu tên field loss_scale: {err}"
        );
    }
}

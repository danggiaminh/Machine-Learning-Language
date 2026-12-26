//! Kiểm thử budget checker.
//!
//! Số liệu đối chiếu: tổng kế hoạch TinyLM train là 3,341,033,472 byte;
//! với budget 3 GiB phải ra R-0110 vượt 119,808,000 byte, còn
//! 4 GiB thì vừa. Không chạy backend/resource thật.

use mll_core::plan::{
    BudgetErrorKind, KernelPath, PlanConfig, RegionBlocks, StepPlan, check_budget,
    check_session_budget, validate_plan_config,
};

fn tinylm_blocks() -> RegionBlocks {
    // Bảng ngân sách: weights/grads/state/staging/step/scratch.
    RegionBlocks {
        weights_bytes: 166_234_112,
        grads_bytes: 166_234_112,
        optimizer_state_bytes: 332_468_224,
        staging_bytes: 131_072,
        step_bytes: 2_675_965_952,
        scratch_bytes: 0,
        paged_metadata_bytes: 0,
        paged_pool_bytes: 0,
    }
}

fn step_plan(s_step_bytes: u64) -> StepPlan {
    StepPlan {
        alignment_bytes: 256,
        tensors: Vec::new(),
        s_step_bytes,
        lower_bound_bytes: 0,
        separate_bytes: 0,
        copies: Vec::new(),
        matmuls: Vec::new(),
        binary_ops: Vec::new(),
        unary_ops: Vec::new(),
        compare_ops: Vec::new(),
        cast_ops: Vec::new(),
        scale_ops: Vec::new(),
        softmax_ops: Vec::new(),
        norm_ops: Vec::new(),
        reduce_ops: Vec::new(),
        embedding_ops: Vec::new(),
        cross_entropy_ops: Vec::new(),
        masked_fill_ops: Vec::new(),
        rope_ops: Vec::new(),
        argmax_ops: Vec::new(),
        dense_attn_ops: Vec::new(),
        sample_ops: Vec::new(),
        copy_ops: Vec::new(),
        topk_ops: Vec::new(),
        paged_attn_ops: Vec::new(),
        paged_kv_write_ops: Vec::new(),
        autocast_dtype: None,
        kernel_path: KernelPath::Ref,
    }
}

#[test]
fn spec_total_and_budget_4gib_passes() {
    let blocks = tinylm_blocks();
    assert_eq!(blocks.total().expect("tổng không tràn"), 3_341_033_472);

    let config = PlanConfig::train(4 * 1024 * 1024 * 1024);
    let total = check_budget(&config, &blocks).expect("4 GiB phải vừa");
    assert_eq!(total, 3_341_033_472);
    assert_eq!(
        check_session_budget(&config, &blocks).expect("cùng đường"),
        total
    );
}

#[test]
fn spec_budget_3gib_is_r0110_with_exact_overage() {
    let blocks = tinylm_blocks();
    let config = PlanConfig::train(3 * 1024 * 1024 * 1024);
    let err = check_budget(&config, &blocks).expect_err("3 GiB phải vượt");
    match &err.kind {
        BudgetErrorKind::ExceedsBudget {
            needed_bytes,
            budget_bytes,
        } => {
            assert_eq!(*needed_bytes, 3_341_033_472);
            assert_eq!(*budget_bytes, 3_221_225_472);
            assert_eq!(needed_bytes - budget_bytes, 119_808_000);
        }
        other => panic!("cần ExceedsBudget, nhận {other:?}"),
    }
    assert_eq!(err.code_number(), Some(110));
    let diag = err
        .diagnostic(
            &config,
            &blocks,
            "train \"TinyLM\" on \"Corpus\", field memory",
        )
        .expect("ExceedsBudget có R-0110");
    assert_eq!(diag.code().to_string(), "R-0110");
    assert_eq!(
        diag.responsibility(),
        mll_core::diag::Responsibility::Hardware
    );
    assert_eq!(diag.phase(), mll_core::diag::Phase::Compile);
    let rendered = diag.render();
    assert!(
        rendered.contains("memory plan exceeds declared budget"),
        "{rendered}"
    );
    assert!(
        rendered.contains("plan needs 3,341,033,472 bytes (3.11 GiB)"),
        "{rendered}"
    );
    assert!(rendered.contains("over by 119,808,000 bytes"), "{rendered}");
    assert!(rendered.contains("weights 166,234,112"), "{rendered}");
    assert!(
        rendered
            .contains("origin: memory planner of core; weights 166,234,112, grads 166,234,112,"),
        "{rendered}"
    );
    assert!(
        !rendered.contains("scratch 0, paged metadata 0, paged pool 0"),
        "origin khớp M-E1 khi ba khối phụ bằng 0: {rendered}"
    );
    assert!(
        rendered.contains("raise budget to at least 3.12 GiB"),
        "{rendered}"
    );
    assert!(
        rendered.contains("on_over_budget = fail (default of TrainMemory)"),
        "{rendered}"
    );
    assert!(mll_core::diag::lookup(diag.code()).is_some());
}

#[test]
fn exact_budget_boundary_passes_and_one_byte_over_fails() {
    let blocks = RegionBlocks {
        weights_bytes: 100,
        ..Default::default()
    };
    let exact = PlanConfig::train(100);
    assert_eq!(check_budget(&exact, &blocks).expect("vừa đúng"), 100);

    let under = PlanConfig::train(99);
    let err = check_budget(&under, &blocks).expect_err("thiếu 1 byte phải lỗi");
    assert!(matches!(err.kind, BudgetErrorKind::ExceedsBudget { .. }));
}

#[test]
fn paged_metadata_counts_toward_budget() {
    // Metadata pool tính vào ngân sách, kiểm trước resize.
    let mut blocks = RegionBlocks {
        weights_bytes: 900,
        ..Default::default()
    };
    let config = PlanConfig::train(1000);
    assert_eq!(check_budget(&config, &blocks).expect("chưa metadata"), 900);
    blocks.paged_metadata_bytes = 200;
    let err = check_budget(&config, &blocks).expect_err("kèm metadata phải vượt");
    assert!(matches!(err.kind, BudgetErrorKind::ExceedsBudget { .. }));
    let diag = err
        .diagnostic(&config, &blocks, "infer \"T\", field memory")
        .expect("ExceedsBudget có R-0110");
    assert!(diag.render().contains("paged metadata 200"));
    assert!(
        diag.render()
            .contains("on_over_budget = fail (default of TrainMemory)")
    );
}

#[test]
fn invalid_configs_are_rejected_before_budget_compare() {
    let blocks = RegionBlocks::default();

    let zero_budget = PlanConfig::train(0);
    assert!(matches!(
        validate_plan_config(&zero_budget),
        Err(mll_core::plan::BudgetError {
            kind: BudgetErrorKind::InvalidConfig { .. }
        })
    ));

    let mut zero_pages = PlanConfig::infer(1024, 512, 2);
    zero_pages.page_tokens = 0;
    assert!(validate_plan_config(&zero_pages).is_err());

    let paged_over = PlanConfig::infer(100, 200, 1);
    assert!(validate_plan_config(&paged_over).is_err());

    let mut missing_seq = PlanConfig::infer(1024, 512, 2);
    missing_seq.max_sequences = None;
    assert!(validate_plan_config(&missing_seq).is_err());

    let mut orphan_seq = PlanConfig::train(1024);
    orphan_seq.max_sequences = Some(1);
    assert!(validate_plan_config(&orphan_seq).is_err());

    let zero_paged = PlanConfig::infer(1024, 0, 1);
    assert!(validate_plan_config(&zero_paged).is_err());

    let mut blank_type = PlanConfig::train(1024);
    blank_type.memory_type_name = " ";
    assert!(validate_plan_config(&blank_type).is_err());

    let zero_seq = PlanConfig::infer(1024, 512, 0);
    assert!(validate_plan_config(&zero_seq).is_err());

    let mut bad_align = PlanConfig::train(1024);
    bad_align.declared_alignment = 96;
    assert!(validate_plan_config(&bad_align).is_err());
    assert!(check_budget(&bad_align, &blocks).is_err());

    let invalid = validate_plan_config(&PlanConfig::train(0)).expect_err("0 budget phải lỗi");
    assert_eq!(
        invalid.code_number(),
        None,
        "kind chưa có mã không được mượn R-0110"
    );
    assert!(
        invalid
            .diagnostic(&PlanConfig::train(0), &RegionBlocks::default(), "test")
            .is_none(),
        "kind chưa có mã không sinh diagnostic và không panic"
    );
    assert!(validate_plan_config(&PlanConfig::train(1024)).is_ok());
    assert!(validate_plan_config(&PlanConfig::infer(1024, 512, 2)).is_ok());
}

#[test]
fn total_overflow_is_structured_error_not_wrap() {
    let mut blocks = RegionBlocks {
        weights_bytes: u64::MAX - 6,
        grads_bytes: 1,
        optimizer_state_bytes: 1,
        staging_bytes: 1,
        step_bytes: 1,
        scratch_bytes: 1,
        paged_metadata_bytes: 1,
        paged_pool_bytes: 0,
    };
    assert_eq!(blocks.total().expect("đạt đúng MAX"), u64::MAX);
    blocks.paged_pool_bytes = 1;
    let err = blocks.total().expect_err("tràn ở field cuối phải lỗi");
    assert!(matches!(
        err.kind,
        BudgetErrorKind::TotalOverflow {
            field: "paged pool"
        }
    ));
    // Tổng tràn u64 vượt mọi ngân sách: cùng mã với vượt ngân sách, không có số để
    // dựng chẩn đoán chi tiết.
    assert_eq!(err.code_number(), Some(110));
    assert!(
        err.diagnostic(&PlanConfig::train(1024), &blocks, "test")
            .is_none()
    );
}

#[test]
fn paged_pool_and_metadata_must_fit_paged_subbudget() {
    let config = PlanConfig::infer(1024, 100, 1);
    let mut blocks = RegionBlocks {
        paged_pool_bytes: 101,
        ..Default::default()
    };
    assert!(matches!(
        check_budget(&config, &blocks).expect_err("pool vượt sub-budget"),
        mll_core::plan::BudgetError {
            kind: BudgetErrorKind::ExceedsPagedBudget {
                needed_bytes: 101,
                budget_bytes: 100,
                ..
            }
        }
    ));
    blocks.paged_pool_bytes = 100;
    blocks.paged_metadata_bytes = 101;
    assert!(check_budget(&config, &blocks).is_err());
    blocks.paged_metadata_bytes = 100;
    assert!(check_budget(&config, &blocks).is_ok());
}

#[test]
fn infer_diagnostic_uses_infer_memory_and_exact_action() {
    let config = PlanConfig::infer(128, 64, 1);
    let blocks = RegionBlocks {
        weights_bytes: 200,
        ..Default::default()
    };
    let err = check_budget(&config, &blocks).expect_err("200 > 128");
    let diag = err
        .diagnostic(&config, &blocks, "infer \"T\", field memory")
        .expect("có R-0110");
    let rendered = diag.render();
    assert!(rendered.contains("(default of InferMemory)"), "{rendered}");
    assert!(
        rendered.contains("raise budget to at least 0.01 GiB"),
        "{rendered}"
    );
    assert!(
        rendered.contains("origin: memory planner of core; weights 200"),
        "{rendered}"
    );
    assert!(!rendered.contains("scratch 0"), "{rendered}");
}

#[test]
fn from_step_plan_uses_s_step_and_copies_count_in_step() {
    // Tensor copy do planner chèn nằm trong StepPlan.tensors nên đã gồm trong
    // s_step_bytes; budget chỉ cộng khối step một lần, không cộng copies rời.
    let plan = step_plan(1024);
    let blocks = RegionBlocks::from_step_plan(
        &plan,
        RegionBlocks {
            weights_bytes: 100,
            grads_bytes: 100,
            optimizer_state_bytes: 200,
            staging_bytes: 8,
            step_bytes: 999_999,
            scratch_bytes: 64,
            paged_metadata_bytes: 16,
            paged_pool_bytes: 32,
        },
    );
    assert_eq!(blocks.step_bytes, 1024);
    assert_eq!(
        blocks.total().expect("không tràn"),
        100 + 100 + 200 + 8 + 1024 + 64 + 16 + 32
    );
    let config = PlanConfig::train(2000);
    assert!(check_budget(&config, &blocks).is_ok());
}

#[test]
fn zero_blocks_with_valid_config_pass() {
    let config = PlanConfig::train(1);
    assert_eq!(
        check_budget(&config, &RegionBlocks::default()).expect("tổng 0"),
        0
    );
}

//! Kiểm thử tích hợp `plan/verify`.
//!
//! Chạy verifier độc lập, budget
//! checker theo ngân sách đã khai báo và resource checker với backend
//! giả trên cùng một kế hoạch do planner sinh ra. Thứ tự chặn phần
//! cứng/Bước 5 là verifier trước (ICE), rồi budget (R-0110), rồi resource
//! thật (R-0111/R-0112/N-0040) — mỗi lỗi được báo trước khi tải thêm lỗi sau.
//! backend giả cho resource.

use mll_core::plan::{
    BudgetErrorKind, DeviceMemory, KernelPath, MemoryQuery, PlanConfig, QueryError, RegionBlocks,
    ResourceErrorKind, SessionPlanInput, TensorSpec, VerifyErrorKind, check_budget,
    check_resources, plan_step, verify_step,
};

struct FakeBackend {
    result: Result<DeviceMemory, QueryError>,
    calls: std::cell::Cell<usize>,
}

impl FakeBackend {
    fn new(result: Result<DeviceMemory, QueryError>) -> Self {
        FakeBackend {
            result,
            calls: std::cell::Cell::new(0),
        }
    }
}

impl MemoryQuery for FakeBackend {
    fn query_memory(&self) -> Result<DeviceMemory, QueryError> {
        self.calls.set(self.calls.get() + 1);
        self.result.clone()
    }
}

fn tinylm_tensors() -> Vec<TensorSpec> {
    vec![
        TensorSpec::new("x", 1024 * 1024, 0, 7),
        TensorSpec::new("h", 1024 * 1024, 1, 2),
        TensorSpec::new("qkv", 3 * 1024 * 1024, 2, 4),
        TensorSpec::new("s", 8 * 1024 * 1024, 4, 5),
        TensorSpec::new("o", 1024 * 1024, 5, 6),
        TensorSpec::new("a", 1024 * 1024, 6, 7),
        TensorSpec::new("x2", 1024 * 1024, 7, 12),
        TensorSpec::new("h2", 1024 * 1024, 8, 9),
        TensorSpec::new("u", 4 * 1024 * 1024, 9, 10),
        TensorSpec::new("g", 4 * 1024 * 1024, 10, 11),
        TensorSpec::new("f", 1024 * 1024, 11, 12),
        TensorSpec::new("y", 1024 * 1024, 12, 13),
    ]
}

fn run_pipeline(
    config: &PlanConfig,
    tensors: &[TensorSpec],
    backend: &dyn MemoryQuery,
) -> Result<u64, String> {
    let input = SessionPlanInput {
        config: config.clone(),
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step(&input, tensors, &[]).map_err(|e| e.to_string())?;
    let verify_errors = verify_step(&plan);
    if !verify_errors.is_empty() {
        return Err(format!("ICE-0501: {}", verify_errors[0].headline()));
    }
    let blocks = RegionBlocks::from_step_plan(
        &plan,
        RegionBlocks {
            weights_bytes: 166_234_112,
            grads_bytes: 166_234_112,
            optimizer_state_bytes: 332_468_224,
            staging_bytes: 131_072,
            step_bytes: 0,
            scratch_bytes: 0,
            paged_metadata_bytes: 0,
            paged_pool_bytes: 0,
        },
    );
    let total = check_budget(config, &blocks).map_err(|e| e.to_string())?;
    check_resources(backend, &blocks, 0).map_err(|e| e.to_string())?;
    Ok(total)
}

#[test]
fn pipeline_passes_with_adequate_budget_and_backend() {
    let config = PlanConfig::train(4 * 1024 * 1024 * 1024);
    let backend = FakeBackend::new(Ok(DeviceMemory {
        free_bytes: 8 * 1024 * 1024 * 1024,
        largest_contiguous_bytes: None,
    }));
    let total = run_pipeline(&config, &tinylm_tensors(), &backend).expect("đủ mọi cửa");
    // Khối session (weights+grads+state+staging = 664,940,544) cộng
    // S_step một layer 12 MiB từ planner = 677,650,432.
    assert_eq!(total, 677_650_432);
    assert_eq!(backend.calls.get(), 1);
}

#[test]
fn pipeline_budget_r0110_blocks_before_resource_query_effect() {
    // Budget phải dừng ở R-0110 trước khi resource được xét tới; FakeBackend
    // đếm số lần query để ghim thứ tự này (assert calls == 0 bên dưới).
    // Tổng một layer là 677,650,432 B; budget 600 MiB nhỏ hơn nên phải bị chặn.
    let config = PlanConfig::train(600 * 1024 * 1024);
    let backend = FakeBackend::new(Err(QueryError::Unavailable {
        detail: "must not surface".to_string(),
    }));
    let err =
        run_pipeline(&config, &tinylm_tensors(), &backend).expect_err("budget phải chặn trước");
    assert!(err.contains("exceeds declared budget"), "{err}");
    assert_eq!(
        backend.calls.get(),
        0,
        "budget lỗi thì chưa được query tài nguyên"
    );
}

#[test]
fn pipeline_resource_fragmentation_is_reported_after_budget() {
    let config = PlanConfig::train(4 * 1024 * 1024 * 1024);
    let backend = FakeBackend::new(Ok(DeviceMemory {
        free_bytes: 8 * 1024 * 1024 * 1024,
        largest_contiguous_bytes: Some(1024),
    }));
    let err = run_pipeline(&config, &tinylm_tensors(), &backend)
        .expect_err("khối liền 1 KiB không chứa step");
    assert!(err.contains("contiguous"), "{err}");
}

#[test]
fn pipeline_error_kinds_remain_distinguishable() {
    // Ba cửa độc lập: verifier (ICE), budget (R-0110), resource (R-0111/N-0040).
    let config = PlanConfig::train(4 * 1024 * 1024 * 1024);
    let input = SessionPlanInput {
        config: config.clone(),
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step(&input, &tinylm_tensors(), &[]).expect("plan Ok");
    assert!(verify_step(&plan).is_empty());

    let small_budget = PlanConfig::train(1024);
    let blocks = RegionBlocks::from_step_plan(&plan, RegionBlocks::default());
    let budget_err = check_budget(&small_budget, &blocks).expect_err("budget nhỏ");
    assert!(matches!(
        budget_err.kind,
        BudgetErrorKind::ExceedsBudget { .. }
    ));

    let backend = FakeBackend::new(Err(QueryError::Unavailable {
        detail: "no data".to_string(),
    }));
    let resource_err = check_resources(&backend, &blocks, 0).expect_err("query hỏng");
    assert!(matches!(
        resource_err.kind,
        ResourceErrorKind::Query(QueryError::Unavailable { .. })
    ));
    assert_eq!(resource_err.code_number(), Some(40));
    let _ = VerifyErrorKind::OverlappingLiveTensors {
        a: "a".to_string(),
        b: "b".to_string(),
        op_index: 0,
    };
}

// ---------------------------------------------------------------------------------------------
// Khoá hành vi kiểm chồng, trước khi viết lại verifier.
// Quy tắc cần giữ: mỗi op lấy tensor sống có size > 0, xếp theo offset tăng, rồi size giảm,
// rồi tên tăng; với mỗi cặp KỀ NHAU mà tensor trước (offset nhỏ hơn, `a`) tràn sang tensor
// sau (`b`) thì báo OverlappingLiveTensors { a, b, op_index }; cùng cặp chồng ở nhiều op thì
// báo ở mỗi op. Mọi StepPlan dựng tay đều hợp lệ ngoài lỗi đang kiểm: căn 64, offset và size
// là bội 64, raw_size = size, s_step = max(offset + size), tên duy nhất.
// ---------------------------------------------------------------------------------------------

fn chong_planned(
    name: &str,
    offset: u64,
    size: u64,
    def: u32,
    last: u32,
) -> mll_core::plan::PlannedTensor {
    mll_core::plan::PlannedTensor {
        name: name.to_string(),
        offset_bytes: offset,
        size_bytes: size,
        raw_size_bytes: size,
        def,
        last,
        placement_index: 0,
    }
}

/// Dựng StepPlan bằng tay theo đúng khuôn `hand_plan` của tests/plan_binary.rs (mọi trường).
fn chong_plan(tensors: Vec<mll_core::plan::PlannedTensor>) -> mll_core::plan::StepPlan {
    let s_step = tensors
        .iter()
        .map(|t| t.offset_bytes + t.size_bytes)
        .max()
        .unwrap_or(0);
    mll_core::plan::StepPlan {
        alignment_bytes: 64,
        tensors,
        s_step_bytes: s_step,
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

fn chong_cap(a: &str, b: &str, op: u64) -> (String, String, u64) {
    (a.to_string(), b.to_string(), op)
}

/// Toàn bộ danh sách lỗi của verify_step, theo đúng thứ tự trả về. Mọi lỗi phải là
/// OverlappingLiveTensors, nếu không thì panic.
fn chong_danh_sach(plan: &mll_core::plan::StepPlan) -> Vec<(String, String, u64)> {
    mll_core::plan::verify_step(plan)
        .iter()
        .map(|e| match &e.kind {
            VerifyErrorKind::OverlappingLiveTensors { a, b, op_index } => {
                (a.clone(), b.clone(), *op_index as u64)
            }
            _ => panic!("chỉ mong lỗi OverlappingLiveTensors"),
        })
        .collect()
}

#[test]
fn verify_chong_mot_cap_song_qua_ba_op_bao_ba_lan_theo_thu_tu_op() {
    let plan = chong_plan(vec![
        chong_planned("A", 0, 128, 0, 2),
        chong_planned("B", 64, 128, 0, 2),
    ]);
    assert_eq!(
        chong_danh_sach(&plan),
        vec![
            chong_cap("A", "B", 0),
            chong_cap("A", "B", 1),
            chong_cap("A", "B", 2),
        ]
    );
}

#[test]
fn verify_chong_hai_cap_cung_op_theo_offset_khong_theo_ten() {
    // Tên "b","c" đứng trước "p","q" theo bảng chữ cái, nhưng cặp (p,q) có offset nhỏ hơn
    // nên được báo trước.
    let plan = chong_plan(vec![
        chong_planned("p", 0, 128, 0, 0),
        chong_planned("q", 64, 128, 0, 0),
        chong_planned("b", 512, 128, 0, 0),
        chong_planned("c", 576, 128, 0, 0),
    ]);
    assert_eq!(
        chong_danh_sach(&plan),
        vec![chong_cap("p", "q", 0), chong_cap("b", "c", 0)]
    );
}

#[test]
fn verify_chong_size_0_trung_offset_khong_gay_loi() {
    let plan = chong_plan(vec![
        chong_planned("z0", 0, 0, 0, 1),
        chong_planned("n", 0, 128, 0, 1),
        chong_planned("z1", 64, 0, 0, 1),
    ]);
    assert!(chong_danh_sach(&plan).is_empty());
}

#[test]
fn verify_chong_het_song_op_k_va_bat_dau_op_k1_cung_offset_khong_loi() {
    let plan = chong_plan(vec![
        chong_planned("x", 0, 128, 0, 1),
        chong_planned("y", 0, 128, 2, 3),
    ]);
    assert!(chong_danh_sach(&plan).is_empty());
}

#[test]
fn verify_chong_chi_bao_cap_ke_nhau_theo_offset() {
    // A [0,256) bao trùm C [128,192), nhưng trong thứ tự offset (A,B,C) chỉ (A,B) là cặp kề nhau
    // và chồng; (B,C) không chồng vì B kết thúc đúng tại 128. Chỉ (A,B) được báo.
    let plan = chong_plan(vec![
        chong_planned("A", 0, 256, 0, 0),
        chong_planned("B", 64, 64, 0, 0),
        chong_planned("C", 128, 64, 0, 0),
    ]);
    assert_eq!(chong_danh_sach(&plan), vec![chong_cap("A", "B", 0)]);
}

#[test]
fn verify_chong_cung_offset_cung_size_tie_break_theo_ten() {
    // Cùng offset và size: xếp theo tên tăng, nên "alpha" là tensor trước.
    let plan = chong_plan(vec![
        chong_planned("zeta", 0, 128, 0, 0),
        chong_planned("alpha", 0, 128, 0, 0),
    ]);
    assert_eq!(chong_danh_sach(&plan), vec![chong_cap("alpha", "zeta", 0)]);
}

#[test]
fn verify_chong_dau_mut_cuoi_bao_gom() {
    // [0,2] và [2,5] cùng offset: cùng sống tại op 2 (đầu mút bao gồm), báo đúng một lỗi.
    let plan = chong_plan(vec![
        chong_planned("m", 0, 128, 0, 2),
        chong_planned("n", 0, 128, 2, 5),
    ]);
    assert_eq!(chong_danh_sach(&plan), vec![chong_cap("m", "n", 2)]);
    // [0,2] và [3,5] cùng offset: không bao giờ cùng sống, không lỗi.
    let plan = chong_plan(vec![
        chong_planned("m", 0, 128, 0, 2),
        chong_planned("n", 0, 128, 3, 5),
    ]);
    assert!(chong_danh_sach(&plan).is_empty());
}

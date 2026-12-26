//! Kiểm thử verifier độc lập.
//!
//! Pseudocode đối chiếu nằm ở đầu `plan/verifier.rs`. Test kỹ gồm: từng bất biến
//! bị phá một cách, ca biên tensor 0-byte/đầu mút/tràn số, brute-force trên
//! nhiều đồ thị nhỏ (planner sinh ra phải luôn qua verifier), và đối chiếu
//! phân loại layout của planner với công thức `mm_row_major` trong matmul.c.
//! Không chạy kernel/backend.

use mll_core::plan::{
    CopyDestLayout, CopyInsertion, CopyOperand, CopyTiming, EffectiveMatmul, KernelPath,
    MatmulCallSpec, MatmulOperandSpec, PlanConfig, PlannedTensor, PlannerError, SessionPlanInput,
    StepPlan, TensorSpec, VerifyErrorKind, plan_step, verify_step,
};

const MIB: u64 = 1024 * 1024;

fn input(declared: u64, backend: u64) -> SessionPlanInput {
    let mut config = PlanConfig::train(4 << 30);
    config.declared_alignment = declared;
    config.backend_alignment = backend;
    SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    }
}

fn planned(name: &str, offset: u64, size: u64, def: u32, last: u32) -> PlannedTensor {
    PlannedTensor {
        name: name.to_string(),
        offset_bytes: offset,
        size_bytes: size,
        raw_size_bytes: size,
        def,
        last,
        placement_index: 0,
    }
}

fn step(alignment: u64, s_step: u64, tensors: Vec<PlannedTensor>) -> StepPlan {
    StepPlan {
        alignment_bytes: alignment,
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

fn has_kind(
    errors: &[mll_core::plan::VerifyError],
    pred: impl Fn(&VerifyErrorKind) -> bool,
) -> bool {
    errors.iter().any(|e| pred(&e.kind))
}

#[test]
fn valid_plan_passes_and_diagnostic_shape_is_ice_compile() {
    let plan = step(
        64,
        128,
        vec![planned("a", 0, 64, 0, 1), planned("b", 64, 64, 1, 2)],
    );
    let errors = verify_step(&plan);
    assert!(errors.is_empty(), "kế hoạch hợp lệ phải qua: {errors:?}");

    let bad = step(64, 64, vec![planned("a", 0, 128, 0, 0)]);
    let errors = verify_step(&bad);
    let err = errors.first().expect("phải có lỗi vượt S_step");
    assert_eq!(err.diagnostic().code().to_string(), "ICE-0501");
    assert_eq!(
        err.diagnostic().responsibility(),
        mll_core::diag::Responsibility::Compiler
    );
    assert_eq!(err.diagnostic().phase(), mll_core::diag::Phase::Compile);
}

#[test]
fn overlap_at_shared_endpoint_is_caught_but_disjoint_reuse_passes() {
    // a sống [0,1], b sống [1,1] cùng offset 0 -> chồng tại op 1 (đầu mút).
    let overlapping = step(
        64,
        128,
        vec![planned("a", 0, 128, 0, 1), planned("b", 0, 64, 1, 1)],
    );
    let errors = verify_step(&overlapping);
    assert!(
        has_kind(&errors, |k| matches!(
            k,
            VerifyErrorKind::OverlappingLiveTensors { op_index: 1, .. }
        )),
        "phải bắt chồng tại op đầu mút 1: {errors:?}"
    );

    // b sống [2,2] không giao a -> dùng lại offset 0 hợp lệ.
    let disjoint = step(
        64,
        128,
        vec![planned("a", 0, 128, 0, 1), planned("b", 0, 64, 2, 2)],
    );
    assert!(verify_step(&disjoint).is_empty());
}

#[test]
fn unaligned_offset_and_unrounded_size_are_caught() {
    let plan = step(256, 512, vec![planned("a", 64, 100, 0, 0)]);
    let errors = verify_step(&plan);
    assert!(has_kind(&errors, |k| matches!(
        k,
        VerifyErrorKind::OffsetNotAligned { .. }
    )));
    assert!(has_kind(&errors, |k| matches!(
        k,
        VerifyErrorKind::SizeNotRounded { .. }
    )));
}

#[test]
fn exceeds_step_size_mismatch_duplicate_and_bad_range_are_caught() {
    let exceeds = step(64, 64, vec![planned("a", 0, 128, 0, 0)]);
    let errors = verify_step(&exceeds);
    assert!(has_kind(&errors, |k| matches!(
        k,
        VerifyErrorKind::ExceedsStep { .. }
    )));
    assert!(has_kind(&errors, |k| matches!(
        k,
        VerifyErrorKind::StepSizeMismatch { .. }
    )));

    let dup = step(
        64,
        128,
        vec![planned("a", 0, 64, 0, 0), planned("a", 64, 64, 1, 1)],
    );
    assert!(
        verify_step(&dup)
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::DuplicateTensor { .. }))
    );

    let bad_range = step(64, 64, vec![planned("a", 0, 64, 3, 1)]);
    assert!(
        verify_step(&bad_range)
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::InvalidLiveRange { .. }))
    );
}

#[test]
fn zero_byte_tensors_at_zero_are_accepted() {
    let plan = step(
        64,
        64,
        vec![
            planned("empty1", 0, 0, 0, 2),
            planned("empty2", 0, 0, 1, 1),
            planned("real", 0, 64, 0, 2),
        ],
    );
    let errors = verify_step(&plan);
    assert!(
        errors.is_empty(),
        "tensor 0-byte không tạo chồng byte: {errors:?}"
    );
}

#[test]
fn overflow_and_invalid_alignment_are_caught_without_panic() {
    let overflow = step(
        64,
        u64::MAX,
        vec![PlannedTensor {
            name: "huge".to_string(),
            offset_bytes: u64::MAX - 32,
            size_bytes: 64,
            raw_size_bytes: 64,
            def: 0,
            last: 0,
            placement_index: 0,
        }],
    );
    let errors = verify_step(&overflow);
    assert!(has_kind(&errors, |k| matches!(
        k,
        VerifyErrorKind::SizeOverflow { .. }
    )));

    let bad_align = step(96, 0, vec![]);
    assert!(
        verify_step(&bad_align)
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::InvalidAlignment { .. }))
    );
    let zero_align = step(0, 0, vec![]);
    assert!(
        verify_step(&zero_align)
            .iter()
            .any(|e| matches!(e.kind, VerifyErrorKind::InvalidAlignment { .. }))
    );
}

fn operand(name: &str, rows: u64, cols: u64, s0: i64, s1: i64) -> MatmulOperandSpec {
    MatmulOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: s0,
        stride1: s1,
        element_size_bytes: 4,
    }
}

#[test]
fn planner_output_always_verifies_on_grid() {
    // Brute-force nhỏ: mọi tổ hợp khoảng sống/size/căn lề trong lưới cố định.
    // Bất biến: cứ planner sinh ra (Ok) thì verifier độc lập phải nhận.
    let sizes = [0u64, 1, 63, 64, 100, 256, 1024];
    let mut checked = 0usize;
    for &align in &[64u64, 256, 512] {
        for a in 0..4u32 {
            for b in a..4u32 {
                for c in 0..4u32 {
                    for d in c..4u32 {
                        for &sa in &sizes {
                            for &sb in &sizes {
                                let tensors = vec![
                                    TensorSpec::new("t0", sa, a, b),
                                    TensorSpec::new("t1", sb, c, d),
                                ];
                                if let Ok(plan) = plan_step(&input(align, 64), &tensors, &[]) {
                                    let errors = verify_step(&plan);
                                    assert!(
                                        errors.is_empty(),
                                        "plan phải qua verifier (align={align}, sizes={sa}/{sb}, ranges=[{a},{b}]/[{c},{d}]): {errors:?}"
                                    );
                                    checked += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(checked > 1000, "phải kiểm đủ lưới, đã kiểm {checked}");
}

#[test]
fn planner_matmul_copies_always_verify_and_have_no_bad_input_layout() {
    // Đối chiếu phân loại layout của planner với công thức mm_row_major trong
    // matmul.c: với kết quả không rỗng, operand hiệu dụng mà dispatcher dùng
    // phải luôn thuộc tập kernel nhận (hoặc là tensor copy hàng-chính).
    // Toán hạng có view vượt lát rows*cols (hoặc stride âm ở chiều dài > 1) bị planner
    // từ chối bằng InvalidMatmulOperand, không chèn copy để cứu nên đòi Err.
    let layouts: [(i64, i64); 8] = [
        (3, 1),  // hàng-chính
        (1, 3),  // cột-chính (chuyển vị)
        (0, 1),  // broadcast stride 0 ở chiều >1
        (9, 2),  // xen kẽ
        (1, 2),  // chuyển vị dùng làm out -> không hàng-chính
        (-1, 1), // âm ở chiều dài 1
        (2, -1), // âm ở chiều cột
        (1, 1),  // cả hai dạng khi một chiều = 1
    ];
    for &(as0, as1) in &layouts {
        for &(bs0, bs1) in &layouts {
            for &(os0, os1) in &layouts {
                let tensors = vec![
                    TensorSpec::new("a", 24, 0, 1),
                    TensorSpec::new("b", 48, 0, 1),
                    TensorSpec::new("out", 32, 1, 2),
                ];
                let call = MatmulCallSpec {
                    id: "mm".to_string(),
                    op_index: 1,
                    a: operand("a", 2, 3, as0, as1),
                    b: operand("b", 3, 4, bs0, bs1),
                    out: operand("out", 2, 4, os0, os1),
                };
                let bad_a = [(1, 3), (9, 2), (-1, 1), (2, -1)].contains(&(as0, as1));
                let bad_b = [(9, 2), (-1, 1), (2, -1)].contains(&(bs0, bs1));
                let bad_out = [(1, 3), (9, 2), (-1, 1), (2, -1)].contains(&(os0, os1));
                let result = plan_step(&input(64, 64), &tensors, &[call]);
                if bad_a || bad_b || bad_out {
                    assert!(
                        matches!(&result, Err(PlannerError::InvalidMatmulOperand { .. })),
                        "layout a={:?} b={:?} out={:?} phải bị từ chối InvalidMatmulOperand",
                        (as0, as1),
                        (bs0, bs1),
                        (os0, os1)
                    );
                    continue;
                }
                let plan = result.expect("layout hợp lệ trong lưới phải lập kế hoạch kèm copy");
                let errors = verify_step(&plan);
                assert!(
                    errors.is_empty(),
                    "kế hoạch kèm copy phải qua verifier: {errors:?}"
                );

                let eff = &plan.matmuls[0];
                // Tên hiệu dụng phải tồn tại trong plan.tensors và đúng mẫu copy.
                let names: std::collections::HashSet<&str> =
                    plan.tensors.iter().map(|t| t.name.as_str()).collect();
                for eff_name in [&eff.a, &eff.b, &eff.out] {
                    assert!(
                        names.contains(eff_name.as_str()),
                        "tensor hiệu dụng {eff_name} phải tồn tại trong plan"
                    );
                }
                let a_ok = eff.a == "a" || eff.a == "mm:copy:a";
                let b_ok = eff.b == "b" || eff.b == "mm:copy:b";
                let o_ok = eff.out == "out" || eff.out == "mm:copy:out";
                assert!(a_ok && b_ok && o_ok, "effective operand lạ: {eff:?}");
                let has_before = |op_name: &str| {
                    plan.copies.iter().any(|c| {
                        c.dest == op_name
                            && matches!(c.timing, mll_core::plan::CopyTiming::BeforeMatmul)
                    })
                };
                if eff.a == "mm:copy:a" {
                    assert!(has_before("mm:copy:a"));
                }
                if eff.b == "mm:copy:b" {
                    assert!(has_before("mm:copy:b"));
                }
                if eff.out == "mm:copy:out" {
                    let out_copy = plan
                        .copies
                        .iter()
                        .find(|c| c.dest == "out")
                        .expect("phải có copy ngược cho out");
                    assert!(matches!(
                        out_copy.timing,
                        mll_core::plan::CopyTiming::AfterMatmul
                    ));
                    assert_eq!(out_copy.source, "mm:copy:out");
                }
                if eff.out == "out" {
                    assert!(
                        !plan.copies.iter().any(|c| c.dest == "out"),
                        "out đã đúng layout thì không copy ngược"
                    );
                }
            }
        }
    }
}

#[test]
fn tinylm_example_plan_verifies() {
    let tensors = vec![
        TensorSpec::new("x", MIB, 0, 7),
        TensorSpec::new("s", 8 * MIB, 4, 5),
        TensorSpec::new("y", MIB, 12, 13),
    ];
    let plan = plan_step(&input(64, 64), &tensors, &[]).expect("phải Ok");
    assert!(verify_step(&plan).is_empty());
}

// ---------------------------------------------------------------------------
// Verifier matmul và bản copy quanh matmul.
//
// Tên kind mới được so khớp theo tên biến thể (phần đầu của Debug) thay vì
// đường dẫn `VerifyErrorKind::X { .. }`, để file này vẫn biên dịch khi các
// biến thể mới chưa tồn tại: khi đó ca đỏ vì thiếu đúng tên lỗi, còn ca xanh
// vẫn chạy được. Giả định: `VerifyErrorKind` derive Debug.
// ---------------------------------------------------------------------------

/// Tên biến thể của một kind: phần identifier đầu của Debug.
fn kind_name(kind: &VerifyErrorKind) -> String {
    let text = format!("{kind:?}");
    text.chars()
        .take_while(|c| c.is_alphanumeric() || *c == '_')
        .collect()
}

fn has_kind_named(errors: &[mll_core::plan::VerifyError], name: &str) -> bool {
    errors.iter().any(|e| kind_name(&e.kind) == name)
}

/// Kiểm `verify_step` báo ít nhất một lỗi tên `name`; in đủ danh sách lỗi khi thất bại.
fn expect_kind(plan: &StepPlan, name: &str) {
    let errors = verify_step(plan);
    assert!(
        has_kind_named(&errors, name),
        "phải báo {name}, lỗi thực tế: {errors:?}"
    );
}

/// Plan nền phải không có lỗi, để lỗi của ca sau chỉ đến từ đúng một lần làm hỏng.
fn assert_green(plan: &StepPlan) {
    let errors = verify_step(plan);
    assert!(errors.is_empty(), "plan nền phải qua verifier: {errors:?}");
}

fn eff_matmul(call_id: &str, op_index: u32, a: &str, b: &str, out: &str) -> EffectiveMatmul {
    EffectiveMatmul {
        call_id: call_id.to_string(),
        op_index,
        a: a.to_string(),
        b: b.to_string(),
        out: out.to_string(),
        route: mll_core::plan::types::MatmulRoute::Blas,
    }
}

fn copy_ins(
    call_id: &str,
    operand: CopyOperand,
    source: &str,
    dest: &str,
    timing: CopyTiming,
) -> CopyInsertion {
    CopyInsertion {
        call_id: call_id.to_string(),
        operand,
        source: source.to_string(),
        dest: dest.to_string(),
        dest_layout: CopyDestLayout::RowMajor,
        timing,
    }
}

fn tensor_mut<'a>(plan: &'a mut StepPlan, name: &str) -> &'a mut PlannedTensor {
    plan.tensors
        .iter_mut()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name}"))
}

fn copy_a_mut(plan: &mut StepPlan) -> &mut CopyInsertion {
    plan.copies
        .iter_mut()
        .find(|c| c.operand == CopyOperand::A)
        .expect("phải có bản copy của a")
}

/// Đặt lại S_step bằng đỉnh offset + size (điều kiện của `StepSizeMismatch`).
fn refit_s_step(plan: &mut StepPlan) {
    plan.s_step_bytes = plan
        .tensors
        .iter()
        .map(|t| t.offset_bytes + t.size_bytes)
        .max()
        .unwrap_or(0);
}

/// Plan matmul nền: `out = a @ b` tại op 1, ba tensor rời nhau, không copy.
fn mm_base_plan() -> StepPlan {
    let mut plan = step(
        64,
        192,
        vec![
            planned("a", 0, 64, 0, 1),
            planned("b", 64, 64, 0, 1),
            planned("out", 128, 64, 1, 2),
        ],
    );
    plan.matmuls.push(eff_matmul("mm", 1, "a", "b", "out"));
    plan
}

/// Plan matmul do planner lập: `a` có stride0=0 nên planner chèn `mm:copy:a`
/// (BeforeMatmul); `b` và `out` hàng-chính, không copy.
fn planner_copy_plan() -> StepPlan {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 0, 1),
        b: operand("b", 3, 4, 4, 1),
        out: operand("out", 2, 4, 4, 1),
    };
    plan_step(&input(64, 64), &tensors, &[call]).expect("kế hoạch nền phải Ok")
}

/// Hai call cùng đọc bản copy `shared` của `src`: `early` (op 2) và `late` (op 5).
/// `owner` là call gắn bản copy đó.
fn shared_copy_plan(owner: &str) -> StepPlan {
    let mut plan = step(
        64,
        384,
        vec![
            planned("src", 0, 64, 0, 5),
            planned("shared", 64, 64, 0, 5),
            planned("b1", 128, 64, 0, 2),
            planned("out1", 192, 64, 2, 2),
            planned("b2", 256, 64, 0, 5),
            planned("out2", 320, 64, 5, 5),
        ],
    );
    plan.matmuls
        .push(eff_matmul("early", 2, "shared", "b1", "out1"));
    plan.matmuls
        .push(eff_matmul("late", 5, "shared", "b2", "out2"));
    plan.copies.push(copy_ins(
        owner,
        CopyOperand::A,
        "src",
        "shared",
        CopyTiming::BeforeMatmul,
    ));
    plan
}

#[test]
fn matmul_unknown_operand() {
    let mut plan = mm_base_plan();
    assert_green(&plan);
    plan.matmuls[0].a = "ghost".to_string();
    expect_kind(&plan, "UnknownMatmulTensor");
}

#[test]
fn matmul_operand_not_live() {
    let mut plan = mm_base_plan();
    assert_green(&plan);
    // a hết sống trước op 1 của matmul.
    tensor_mut(&mut plan, "a").last = 0;
    expect_kind(&plan, "MatmulLiveRange");
}

#[test]
fn matmul_out_same_as_a() {
    let mut plan = mm_base_plan();
    assert_green(&plan);
    plan.matmuls[0].out = "a".to_string();
    expect_kind(&plan, "MatmulOperandOverlap");
}

#[test]
fn matmul_out_overlaps_b_bytes() {
    // out khác tên, cùng offset với b, cùng sống tại op 1. Kiểm toàn cục cũng
    // báo OverlappingLiveTensors cho plan này; ca chỉ khẳng định kiểm toán hạng matmul báo đúng kind.
    let mut plan = mm_base_plan();
    assert_green(&plan);
    tensor_mut(&mut plan, "out").offset_bytes = 64;
    refit_s_step(&mut plan);
    expect_kind(&plan, "MatmulOperandOverlap");
}

#[test]
fn matmul_duplicate_id() {
    let mut plan = mm_base_plan();
    assert_green(&plan);
    plan.matmuls.push(eff_matmul("mm", 1, "a", "b", "out"));
    expect_kind(&plan, "DuplicateMatmulCall");
}

#[test]
fn matmul_copy_unknown_dest() {
    let mut plan = planner_copy_plan();
    assert_green(&plan);
    let dest = copy_a_mut(&mut plan).dest.clone();
    plan.tensors.retain(|t| t.name != dest);
    refit_s_step(&mut plan);
    expect_kind(&plan, "UnknownMatmulCopyTensor");
}

#[test]
fn matmul_copy_dest_not_live() {
    let mut plan = planner_copy_plan();
    assert_green(&plan);
    let dest = copy_a_mut(&mut plan).dest.clone();
    let copy_tensor = tensor_mut(&mut plan, &dest);
    copy_tensor.def = 0;
    copy_tensor.last = 0;
    expect_kind(&plan, "MatmulCopyLiveRange");
}

#[test]
fn matmul_copy_overlap() {
    // source khác tên, dest đặt đè lên đúng offset của a.
    let mut plan = planner_copy_plan();
    assert_green(&plan);
    let a_offset = tensor_mut(&mut plan, "a").offset_bytes;
    let dest = copy_a_mut(&mut plan).dest.clone();
    tensor_mut(&mut plan, &dest).offset_bytes = a_offset;
    refit_s_step(&mut plan);
    expect_kind(&plan, "MatmulCopyOverlap");
}

#[test]
fn matmul_copy_overlap_same_tensor() {
    // source và dest là cùng một tensor: chồng byte theo tên (cùng quy ước với
    // ca "copy cp0 operands a and a overlap" trong run.rs).
    let mut plan = planner_copy_plan();
    assert_green(&plan);
    let copy = copy_a_mut(&mut plan);
    copy.source = copy.dest.clone();
    expect_kind(&plan, "MatmulCopyOverlap");
}

#[test]
fn matmul_copy_orphan_call() {
    let mut plan = planner_copy_plan();
    assert_green(&plan);
    copy_a_mut(&mut plan).call_id = "ghost".to_string();
    expect_kind(&plan, "OrphanMatmulCopy");
}

#[test]
fn matmul_copy_role_mismatch() {
    let mut plan = planner_copy_plan();
    assert_green(&plan);
    // Bản copy BeforeMatmul vẫn nạp mm:copy:a, nhưng call giờ đọc a gốc.
    plan.matmuls[0].a = "a".to_string();
    expect_kind(&plan, "MatmulCopyMismatch");
}

#[test]
fn matmul_shared_copy_owner_not_earliest() {
    let ok = shared_copy_plan("early");
    assert_green(&ok);
    let bad = shared_copy_plan("late");
    expect_kind(&bad, "MatmulCopyOwnerNotEarliest");
}

#[test]
fn matmul_a_equals_b_ok() {
    // x @ x: a giao b được phép, chỉ out không được giao đầu vào.
    let mut plan = step(
        64,
        128,
        vec![planned("a", 0, 64, 0, 1), planned("out", 64, 64, 1, 2)],
    );
    plan.matmuls.push(eff_matmul("mm", 1, "a", "a", "out"));
    assert_green(&plan);
}

#[test]
fn matmul_zero_size_out_ok() {
    // out size 0 đặt cùng offset với a: không chồng byte, kiểm chồng của matmul không áp dụng.
    let mut plan = step(
        64,
        128,
        vec![
            planned("a", 0, 64, 0, 1),
            planned("b", 64, 64, 0, 1),
            planned("out", 0, 0, 1, 2),
        ],
    );
    plan.matmuls.push(eff_matmul("mm", 1, "a", "b", "out"));
    assert_green(&plan);
}

#[test]
fn matmul_planner_copy_plan_verifies() {
    let plan = planner_copy_plan();
    assert!(
        !plan.copies.is_empty(),
        "a stride0=0 phải được copy: {:?}",
        plan.copies
    );
    assert_green(&plan);
}

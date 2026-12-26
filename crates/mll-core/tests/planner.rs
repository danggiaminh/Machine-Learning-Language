//! Kiểm thử planner greedy.
//!
//! Dữ liệu là bảng TinyLM một layer: kỳ vọng S_step = 12 MiB và
//! offset theo cột cuối của bảng. Kiểm cả căn lề và layout.
//! Không chạy kernel/backend.

use mll_core::plan::{
    CopyOperand, CopyTiming, KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanConfig,
    PlannerError, SessionPlanInput, TensorSpec, plan_step, verify_step,
};

const MIB: u64 = 1024 * 1024;

fn input(declared_alignment: u64, backend_alignment: u64) -> SessionPlanInput {
    let mut config = PlanConfig::train(4 << 30);
    config.declared_alignment = declared_alignment;
    config.backend_alignment = backend_alignment;
    SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    }
}

fn offset_of(plan: &mll_core::plan::StepPlan, name: &str) -> u64 {
    plan.tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("thiếu tensor {name}"))
        .offset_bytes
}

#[test]
fn tinylm_layer_example_matches_spec_table() {
    // name, size MiB, def, last, offset MiB kỳ vọng.
    let rows: [(&str, u64, u32, u32, u64); 12] = [
        ("x", 1, 0, 7, 11),
        ("h", 1, 1, 2, 0),
        ("qkv", 3, 2, 4, 8),
        ("s", 8, 4, 5, 0),
        ("o", 1, 5, 6, 8),
        ("a", 1, 6, 7, 0),
        ("x2", 1, 7, 12, 8),
        ("h2", 1, 8, 9, 4),
        ("u", 4, 9, 10, 0),
        ("g", 4, 10, 11, 4),
        ("f", 1, 11, 12, 0),
        ("y", 1, 12, 13, 1),
    ];
    let tensors: Vec<TensorSpec> = rows
        .iter()
        .map(|r| TensorSpec::new(r.0, r.1 * MIB, r.2, r.3))
        .collect();
    let plan = plan_step(&input(64, 64), &tensors, &[]).expect("ví dụ phải lập kế hoạch Ok");

    assert_eq!(plan.s_step_bytes, 12 * MIB, "S_step phải là 12 MiB");
    assert_eq!(
        plan.separate_bytes,
        27 * MIB,
        "tổng cấp riêng phải là 27 MiB"
    );
    assert!(plan.lower_bound_bytes <= plan.s_step_bytes);
    assert_eq!(
        plan.lower_bound_bytes,
        12 * MIB,
        "cận dưới tại op 4/5 là x+qkv+s / x+s+o"
    );
    for row in &rows {
        assert_eq!(offset_of(&plan, row.0), row.4 * MIB, "offset của {}", row.0);
        let planned = plan.tensors.iter().find(|t| t.name == row.0).unwrap();
        assert_eq!(planned.raw_size_bytes, row.1 * MIB);
        assert_eq!(
            planned.size_bytes,
            row.1 * MIB,
            "size đã làm tròn của {}",
            row.0
        );
    }
}

#[test]
fn effective_alignment_256_and_512_from_f24() {
    let tensors = vec![
        TensorSpec::new("big", 300, 0, 2),
        TensorSpec::new("small", 10, 1, 2),
    ];
    let plan256 = plan_step(&input(64, 256), &tensors, &[]).expect("alignment 256 phải Ok");
    assert_eq!(plan256.alignment_bytes, 256);
    for t in &plan256.tensors {
        assert_eq!(t.offset_bytes % 256, 0, "{} phải lệch bội 256", t.name);
        assert_eq!(t.size_bytes % 256, 0);
    }
    let plan512 = plan_step(&input(512, 64), &tensors, &[]).expect("alignment 512 phải Ok");
    assert_eq!(plan512.alignment_bytes, 512);
    for t in &plan512.tensors {
        assert_eq!(t.offset_bytes % 512, 0, "{} phải lệch bội 512", t.name);
    }
}

#[test]
fn zero_and_96_alignment_are_planner_errors() {
    let tensors = vec![TensorSpec::new("x", 64, 0, 0)];
    assert!(plan_step(&input(0, 64), &tensors, &[]).is_err());
    assert!(plan_step(&input(96, 64), &tensors, &[]).is_err());
}

#[test]
fn endpoint_conflict_prevents_sharing_io_of_same_op() {
    // a=[0,1], b=[1,2]: tại op 1 cả hai cùng sống, phải offset khác nhau.
    let tensors = vec![
        TensorSpec::new("a", 256, 0, 1),
        TensorSpec::new("b", 256, 1, 2),
        TensorSpec::new("c", 256, 2, 2),
    ];
    let plan = plan_step(&input(256, 64), &tensors, &[]).expect("phải Ok");
    assert_ne!(offset_of(&plan, "a"), offset_of(&plan, "b"));
    assert_ne!(offset_of(&plan, "b"), offset_of(&plan, "c"));
    // c=[2,2] chỉ xung đột b, đặt được vào khe của a.
    assert_eq!(offset_of(&plan, "c"), offset_of(&plan, "a"));
}

#[test]
fn rejects_invalid_live_range_and_duplicate_tensor() {
    let bad = vec![TensorSpec::new("x", 64, 3, 1)];
    assert!(plan_step(&input(64, 64), &bad, &[]).is_err());
    let dup = vec![
        TensorSpec::new("x", 64, 0, 0),
        TensorSpec::new("x", 64, 1, 1),
    ];
    assert!(plan_step(&input(64, 64), &dup, &[]).is_err());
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

/// Kế hoạch phải bị từ chối bằng `PlannerError::InvalidMatmulOperand`.
fn expect_invalid_operand<T>(result: Result<T, PlannerError>) {
    match result {
        Err(PlannerError::InvalidMatmulOperand { .. }) => {}
        other => panic!(
            "phải Err(InvalidMatmulOperand), được {:?}",
            other.map(|_| ())
        ),
    }
}

#[test]
fn row_and_col_major_inputs_and_row_major_out_need_no_copy() {
    // a hàng-chính [2,3] s=(3,1); b chuyển vị cột-chính [3,4] s=(1,3); out [2,4] s=(4,1).
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 3, 1),
        b: operand("b", 3, 4, 1, 3),
        out: operand("out", 2, 4, 4, 1),
    };
    let plan = plan_step(&input(64, 64), &tensors, &[call]).expect("phải Ok không copy");
    assert!(
        plan.copies.is_empty(),
        "không được chèn copy: {:?}",
        plan.copies
    );
    assert_eq!(plan.matmuls[0].a, "a");
    assert_eq!(plan.matmuls[0].b, "b");
    assert_eq!(plan.matmuls[0].out, "out");
}

#[test]
fn interleaved_b_outside_slice_is_invalid_operand() {
    // b xen kẽ stride (9,2) với 3x4: view chạm 25 phần tử, vượt lát 12 phần tử,
    // nên planner từ chối bằng InvalidMatmulOperand thay vì chèn copy.
    // a stride0=0 (broadcast) và out cột-chính [2,4] s=(1,2) đều nằm trọn trong lát.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 2),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 0, 1),
        b: operand("b", 3, 4, 9, 2),
        out: operand("out", 2, 4, 1, 2),
    };
    expect_invalid_operand(plan_step(&input(64, 64), &tensors, &[call]));
}

#[test]
fn empty_result_matmul_still_checks_operand_span() {
    // M = 0 không miễn kiểm toán hạng: kết quả rỗng vẫn không bỏ qua layout.
    // b [3,4] s=(9,2) vượt lát 12 phần tử nên bị từ chối InvalidMatmulOperand dù M = 0.
    let tensors = vec![
        TensorSpec::new("a", 0, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm0".to_string(),
        op_index: 1,
        a: operand("a", 0, 3, 0, 1),
        b: operand("b", 3, 4, 9, 2),
        out: operand("out", 0, 4, 1, 2),
    };
    expect_invalid_operand(plan_step(&input(64, 64), &tensors, &[call]));
}

#[test]
fn a_view_stride_overrunning_slice_is_invalid_operand() {
    // (a) a [2,2] s=(40,1): view chạm 42 phần tử, vượt lát 2x2 = 4 phần tử.
    let tensors = vec![
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mma".to_string(),
        op_index: 1,
        a: operand("a", 2, 2, 40, 1),
        b: operand("b", 2, 2, 2, 1),
        out: operand("out", 2, 2, 2, 1),
    };
    expect_invalid_operand(plan_step(&input(64, 64), &tensors, &[call]));
}

#[test]
fn out_view_stride_overrunning_slice_is_invalid_operand() {
    // (b) out [2,2] s=(40,1): ghi ra ngoài lát 2x2 nên bị từ chối dù a, b hợp lệ.
    let tensors = vec![
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mmo".to_string(),
        op_index: 1,
        a: operand("a", 2, 2, 2, 1),
        b: operand("b", 2, 2, 2, 1),
        out: operand("out", 2, 2, 40, 1),
    };
    expect_invalid_operand(plan_step(&input(64, 64), &tensors, &[call]));
}

#[test]
fn a_long_dim_stride_overrun_is_invalid_operand() {
    // (c) a [1,4] s=(4,40): stride 4 ở chiều dài 1 vô hại, nhưng stride 40 ở chiều dài 4
    // đẩy view tới 121 phần tử, vượt lát 4 phần tử.
    let tensors = vec![
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 32, 0, 1),
        TensorSpec::new("out", 8, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mmc".to_string(),
        op_index: 1,
        a: operand("a", 1, 4, 4, 40),
        b: operand("b", 4, 2, 2, 1),
        out: operand("out", 1, 2, 2, 1),
    };
    expect_invalid_operand(plan_step(&input(64, 64), &tensors, &[call]));
}

#[test]
fn a_transposed_dense_view_is_accepted() {
    // (d) a [2,3] s=(1,2) là chuyển vị đặc: chạm đúng 6 phần tử, khớp trọn lát 2x3.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mmd".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 1, 2),
        b: operand("b", 3, 4, 4, 1),
        out: operand("out", 2, 4, 4, 1),
    };
    plan_step(&input(64, 64), &tensors, &[call])
        .expect("chuyển vị đặc [2,3] s=(1,2) nằm trọn lát phải Ok");
}

#[test]
fn a_broadcast_stride_zero_view_is_accepted() {
    // (e) a [2,3] s=(0,1): broadcast ở chiều dài 2 chỉ chạm 3 phần tử, nằm trong lát, phải Ok.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mme".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 0, 1),
        b: operand("b", 3, 4, 4, 1),
        out: operand("out", 2, 4, 4, 1),
    };
    plan_step(&input(64, 64), &tensors, &[call]).expect("a broadcast s=(0,1) trong lát phải Ok");
}

#[test]
fn empty_result_dense_operands_are_accepted() {
    // (f) M = 0 với a, b, out đều dày đặc: không toán hạng nào vượt lát, phải Ok.
    let tensors = vec![
        TensorSpec::new("a", 0, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 0, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mmf".to_string(),
        op_index: 1,
        a: operand("a", 0, 3, 3, 1),
        b: operand("b", 3, 4, 4, 1),
        out: operand("out", 0, 4, 4, 1),
    };
    plan_step(&input(64, 64), &tensors, &[call]).expect("M = 0 với layout dày đặc phải Ok");
}

#[test]
fn matmul_shape_mismatch_is_error() {
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "bad".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 3, 1),
        b: operand("b", 5, 4, 4, 1),
        out: operand("out", 2, 4, 4, 1),
    };
    assert!(plan_step(&input(64, 64), &tensors, &[call]).is_err());
}
#[test]
fn unknown_or_mismatched_operand_is_planner_error() {
    // Operand thiếu trong tensors hoặc sai size phải lỗi ở planner.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let missing_b = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 3, 1),
        b: operand("b", 3, 4, 4, 1),
        out: operand("out", 2, 4, 4, 1),
    };
    assert!(plan_step(&input(64, 64), &tensors, &[missing_b]).is_err());

    let wrong_size = vec![
        TensorSpec::new("a", 999, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 3, 1),
        b: operand("b", 3, 4, 4, 1),
        out: operand("out", 2, 4, 4, 1),
    };
    assert!(plan_step(&input(64, 64), &wrong_size, &[call]).is_err());
}

#[test]
fn zero_inner_dim_col_major_out_needs_no_copy() {
    // K = 0. out [2,4] s=(1,2) là cột-chính nên hợp lệ kể cả khi K=0: không
    // copy out. a [2,0] s=(0,1) thỏa hàng-chính và b [0,4] s=(9,2) thỏa cột-chính
    // nhờ chiều dài 0, nên cũng không copy a/b.
    let tensors = vec![
        TensorSpec::new("a", 0, 0, 1),
        TensorSpec::new("b", 0, 0, 1),
        TensorSpec::new("out", 32, 1, 2),
    ];
    let call = MatmulCallSpec {
        id: "mmk".to_string(),
        op_index: 1,
        a: operand("a", 2, 0, 0, 1),
        b: operand("b", 0, 4, 9, 2),
        out: operand("out", 2, 4, 1, 2),
    };
    let plan = plan_step(&input(64, 64), &tensors, &[call]).expect("K=0 phải Ok không copy");
    assert!(
        plan.copies.is_empty(),
        "không được chèn copy nào: {:?}",
        plan.copies
    );
    assert_eq!(plan.matmuls[0].out, "out");
}

#[test]
fn negative_stride_at_unit_dim_still_needs_copy() {
    // Stride âm ở chiều dài 1 vẫn ngoài tập kernel nhận (bước kiểm 1).
    let tensors = vec![
        TensorSpec::new("a", 8, 0, 1),
        TensorSpec::new("b", 8, 0, 1),
        TensorSpec::new("out", 4, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mmn".to_string(),
        op_index: 1,
        a: operand("a", 1, 2, -1, 1),
        b: operand("b", 2, 1, 1, 1),
        out: operand("out", 1, 1, 1, -1),
    };
    let plan = plan_step(&input(64, 64), &tensors, &[call]).expect("phải Ok kèm copy");
    assert!(plan.copies.iter().any(|c| c.operand == CopyOperand::A));
    assert!(plan.copies.iter().any(|c| c.operand == CopyOperand::Out));
}

#[test]
fn copy_paths_reject_out_operand_with_typed_error_not_panic() {
    // Trước đây ba điểm trong `expand_matmul_copies` dùng `unreachable!()`
    // khi role `Out` lọt vào đường copy đầu vào. Hôm nay các vòng lặp đó
    // chỉ duyệt `A`/`B` nên không chạm được từ ngoài; thay bằng lỗi typed
    // và pin lại hợp đồng "không panic" bằng một input hợp lệ đi trọn
    // đường input-copy + output-copy: phải Ok, không panic.
    let tensors = vec![
        TensorSpec::new("a", 16, 0, 1),
        TensorSpec::new("b", 16, 0, 1),
        TensorSpec::new("out", 16, 1, 1),
    ];
    let call = MatmulCallSpec {
        id: "mmg".to_string(),
        op_index: 1,
        // a/b ngoài tập layout đầu vào (stride 0 ở chiều >1) -> input copy;
        // out ngoài tập đầu ra -> output copy riêng.
        a: operand("a", 2, 2, 0, 1),
        b: operand("b", 2, 2, 1, 0),
        out: operand("out", 2, 2, 0, 1),
    };
    let plan = plan_step(&input(64, 64), &tensors, &[call])
        .expect("đường copy hợp lệ phải Ok, không panic");
    assert!(plan.copies.iter().any(|c| c.operand == CopyOperand::A));
    assert!(plan.copies.iter().any(|c| c.operand == CopyOperand::B));
    assert!(plan.copies.iter().any(|c| c.operand == CopyOperand::Out));
}

// ---------------------------------------------------------------------------------------------
// Khoá hành vi planner trước khi tối ưu: ca cố định và ca ngẫu nhiên có seed.
// ---------------------------------------------------------------------------------------------

#[test]
fn planner_200_tensor_1kib_khong_loi_va_dung_lai_vung() {
    let tensors: Vec<TensorSpec> = (0..200u32)
        .map(|i| TensorSpec::new(format!("t{i}"), 1024, i, i + 1))
        .collect();
    let plan =
        plan_step(&input(64, 64), &tensors, &[]).expect("200 tensor 1 KiB phải lập kế hoạch Ok");
    let errors = mll_core::plan::verify_step(&plan);
    assert!(
        errors.is_empty(),
        "verify không được báo lỗi, số lỗi = {}",
        errors.len()
    );
    for t in &plan.tensors {
        assert_eq!(t.offset_bytes % 64, 0, "offset của {} phải căn 64", t.name);
        assert_eq!(t.size_bytes % 64, 0, "size của {} phải căn 64", t.name);
    }
    assert!(
        plan.s_step_bytes <= 3 * 1024,
        "s_step = {} vượt 3 × 1024 (vùng nhớ phải được dùng lại)",
        plan.s_step_bytes
    );
}

/// LCG tự viết, seed cố định (không thêm crate). Lấy 32 bit cao của trạng thái.
struct Lcg(u64);

impl Lcg {
    fn below(&mut self, n: u64) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 32) % n
    }
}

#[test]
fn planner_ngau_nhien_50_luot_verify_sach_va_khong_chong_byte() {
    let mut rng = Lcg(0x5EED_0000_0000_0001);
    for round in 0..50u32 {
        // 1..=300 tensor, size 1..=4096 byte, def ∈ [0, 64), last ∈ [def, def + 16).
        let count = 1 + rng.below(300) as u32;
        let tensors: Vec<TensorSpec> = (0..count)
            .map(|i| {
                let size = 1 + rng.below(4096);
                let def = rng.below(64) as u32;
                let last = def + rng.below(16) as u32;
                TensorSpec::new(format!("r{round}_{i}"), size, def, last)
            })
            .collect();
        let plan = plan_step(&input(64, 64), &tensors, &[])
            .unwrap_or_else(|e| panic!("lượt {round}: plan lỗi: {e:?}"));
        assert_eq!(plan.tensors.len(), tensors.len(), "lượt {round}: số tensor");

        let errors = mll_core::plan::verify_step(&plan);
        assert!(
            errors.is_empty(),
            "lượt {round}: verify báo {} lỗi",
            errors.len()
        );

        let max_end = plan
            .tensors
            .iter()
            .map(|t| t.offset_bytes + t.size_bytes)
            .max()
            .unwrap_or(0);
        assert_eq!(
            plan.s_step_bytes, max_end,
            "lượt {round}: s_step phải bằng max(offset + size)"
        );
        for t in &plan.tensors {
            assert_eq!(
                t.offset_bytes % 64,
                0,
                "lượt {round}: offset của {}",
                t.name
            );
            assert_eq!(t.size_bytes % 64, 0, "lượt {round}: size của {}", t.name);
        }

        // Kiểm O(n²): mọi cặp có khoảng sống giao nhau và size > 0 thì không chồng byte.
        let n = plan.tensors.len();
        for i in 0..n {
            for j in (i + 1)..n {
                let (x, y) = (&plan.tensors[i], &plan.tensors[j]);
                if x.size_bytes == 0 || y.size_bytes == 0 {
                    continue;
                }
                let live_together = x.def <= y.last && y.def <= x.last;
                if !live_together {
                    continue;
                }
                let disjoint = x.offset_bytes + x.size_bytes <= y.offset_bytes
                    || y.offset_bytes + y.size_bytes <= x.offset_bytes;
                assert!(
                    disjoint,
                    "lượt {round}: {} và {} cùng sống nhưng chồng byte",
                    x.name, y.name
                );
            }
        }
    }
}

#[test]
fn planner_shared_copy_owned_by_earliest_call() {
    // Hai call dùng chung toán hạng a (stride0=0, không hàng-chính) nên planner dùng
    // chung một bản copy. Danh sách đặt call op 5 trước call op 2: bản copy phải gắn
    // với call có op_index nhỏ nhất (op 2).
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 5),
        TensorSpec::new("b1", 48, 0, 2),
        TensorSpec::new("out1", 32, 2, 2),
        TensorSpec::new("b2", 48, 0, 5),
        TensorSpec::new("out2", 32, 5, 5),
    ];
    let late = MatmulCallSpec {
        id: "late".to_string(),
        op_index: 5,
        a: operand("a", 2, 3, 0, 1),
        b: operand("b2", 3, 4, 4, 1),
        out: operand("out2", 2, 4, 4, 1),
    };
    let early = MatmulCallSpec {
        id: "early".to_string(),
        op_index: 2,
        a: operand("a", 2, 3, 0, 1),
        b: operand("b1", 3, 4, 4, 1),
        out: operand("out1", 2, 4, 4, 1),
    };
    let plan = plan_step(&input(64, 64), &tensors, &[late, early])
        .expect("hai call dùng chung a phải lập kế hoạch Ok");

    // Tra theo call_id, không theo vị trí trong `matmuls`.
    let eff_early = plan
        .matmuls
        .iter()
        .find(|m| m.call_id == "early")
        .expect("thiếu matmul early");
    let eff_late = plan
        .matmuls
        .iter()
        .find(|m| m.call_id == "late")
        .expect("thiếu matmul late");
    assert_ne!(eff_early.a, "a", "a không hàng-chính phải được copy");
    assert_eq!(
        eff_early.a, eff_late.a,
        "hai call phải cùng đọc một bản copy dùng chung: {:?}",
        plan.matmuls
    );

    let shared: Vec<_> = plan
        .copies
        .iter()
        .filter(|c| c.dest == eff_early.a && c.timing == CopyTiming::BeforeMatmul)
        .collect();
    assert_eq!(
        shared.len(),
        1,
        "bản copy dùng chung chỉ được chèn một lần: {:?}",
        plan.copies
    );
    assert_eq!(
        shared[0].call_id, "early",
        "bản copy dùng chung phải thuộc call có op_index nhỏ nhất: {:?}",
        plan.copies
    );
    assert_eq!(shared[0].source, "a");
    let errors = verify_step(&plan);
    assert!(errors.is_empty(), "kế hoạch phải qua verifier: {errors:?}");
}

// ---------------------------------------------------------------------------------------------
// `PlanConfig::retain_matmul_copies`. Bật thì `last` của mọi copy BeforeMatmul
// (riêng hoặc dùng chung) là op_index lớn nhất của step; tắt thì bố trí không đổi.
// ---------------------------------------------------------------------------------------------

/// Phiên plan với cờ retain tùy chọn: `None` là không đặt trường (plan "không đặt cờ").
fn retain_input(retain: Option<bool>) -> SessionPlanInput {
    let mut config = PlanConfig::train(4 << 30);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    if let Some(flag) = retain {
        config.retain_matmul_copies = flag;
    }
    SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    }
}

/// Matmul hàng-chính [2,3] x [3,4] -> [2,4] ở `op_index`, các toán hạng mang tên `a`, `b`, `out` cho trước.
fn row_major_call(id: &str, op_index: u32, a: &str, b: &str, out: &str) -> MatmulCallSpec {
    MatmulCallSpec {
        id: id.to_string(),
        op_index,
        a: operand(a, 2, 3, 3, 1),
        b: operand(b, 3, 4, 4, 1),
        out: operand(out, 2, 4, 4, 1),
    }
}

/// Đếm byte chồng nhau giữa các tensor cùng sống (khoảng sống giao, size > 0) của plan.
fn assert_no_live_overlap(plan: &mll_core::plan::StepPlan) {
    for i in 0..plan.tensors.len() {
        for j in (i + 1)..plan.tensors.len() {
            let (x, y) = (&plan.tensors[i], &plan.tensors[j]);
            if x.size_bytes == 0 || y.size_bytes == 0 {
                continue;
            }
            let live_together = x.def <= y.last && y.def <= x.last;
            if !live_together {
                continue;
            }
            let disjoint = x.offset_bytes + x.size_bytes <= y.offset_bytes
                || y.offset_bytes + y.size_bytes <= x.offset_bytes;
            assert!(
                disjoint,
                "{} và {} cùng sống nhưng chồng byte: offset {} size {} / offset {} size {}",
                x.name, y.name, x.offset_bytes, x.size_bytes, y.offset_bytes, y.size_bytes
            );
        }
    }
}

fn copy_last(plan: &mll_core::plan::StepPlan, dest: &str) -> u32 {
    plan.tensors
        .iter()
        .find(|t| t.name == dest)
        .unwrap_or_else(|| panic!("thiếu tensor copy {dest}"))
        .last
}

#[test]
fn retain_flag_default_is_false_in_train_constructor() {
    // Đặc tả: mặc định false ở mọi constructor.
    assert!(!PlanConfig::train(4 << 30).retain_matmul_copies);
}

#[test]
fn retain_on_extends_separate_copy_last_to_step_max_op() {
    // Copy riêng: a broadcast (stride0 = 0) ở matmul "mm" op 1 nên có copy `mm:copy:a`;
    // matmul "tail" op 3 hàng-chính đặt op lớn nhất của step là 3. Kỳ vọng: last của copy = 3.
    // Tensor `mid` sống [2,3] nằm sau last gốc 1 của copy, phải không chồng byte sau khi kéo.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
        TensorSpec::new("a2", 24, 0, 3),
        TensorSpec::new("b2", 48, 0, 3),
        TensorSpec::new("out2", 32, 3, 3),
        TensorSpec::new("mid", 64, 2, 3),
    ];
    let mm = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: operand("a", 2, 3, 0, 1),
        b: operand("b", 3, 4, 4, 1),
        out: operand("out", 2, 4, 4, 1),
    };
    let tail = row_major_call("tail", 3, "a2", "b2", "out2");
    let plan = plan_step(&retain_input(Some(true)), &tensors, &[mm, tail])
        .expect("plan có copy riêng và retain phải Ok");
    assert_eq!(plan.copies.len(), 1, "chỉ copy a: {:?}", plan.copies);
    assert_eq!(plan.matmuls[0].a, "mm:copy:a");
    assert_eq!(
        copy_last(&plan, "mm:copy:a"),
        3,
        "last của copy riêng = op lớn nhất 3"
    );
    assert!(
        verify_step(&plan).is_empty(),
        "plan retain phải qua verifier"
    );
    assert_no_live_overlap(&plan);
}

#[test]
fn retain_on_extends_shared_copy_last_to_step_max_op() {
    // Copy dùng chung: early (op 2) và late (op 5) cùng đọc a broadcast. Matmul "tail" op 7
    // hàng-chính đặt op lớn nhất là 7. Kỳ vọng: bản dùng chung có last = 7, cả hai call đọc cùng id.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 7),
        TensorSpec::new("b1", 48, 0, 2),
        TensorSpec::new("out1", 32, 2, 2),
        TensorSpec::new("b2", 48, 0, 5),
        TensorSpec::new("out2", 32, 5, 5),
        TensorSpec::new("a3", 24, 0, 7),
        TensorSpec::new("b3", 48, 0, 7),
        TensorSpec::new("out3", 32, 7, 7),
        TensorSpec::new("mid", 128, 3, 6),
    ];
    let early = MatmulCallSpec {
        id: "early".to_string(),
        op_index: 2,
        a: operand("a", 2, 3, 0, 1),
        b: operand("b1", 3, 4, 4, 1),
        out: operand("out1", 2, 4, 4, 1),
    };
    let late = MatmulCallSpec {
        id: "late".to_string(),
        op_index: 5,
        a: operand("a", 2, 3, 0, 1),
        b: operand("b2", 3, 4, 4, 1),
        out: operand("out2", 2, 4, 4, 1),
    };
    let tail = row_major_call("tail", 7, "a3", "b3", "out3");
    let plan = plan_step(&retain_input(Some(true)), &tensors, &[early, late, tail])
        .expect("plan copy dùng chung và retain phải Ok");
    let shared_dest = plan
        .matmuls
        .iter()
        .find(|m| m.call_id == "early")
        .expect("thiếu matmul early")
        .a
        .clone();
    assert_ne!(shared_dest, "a", "a broadcast phải được copy");
    let late_dest = plan
        .matmuls
        .iter()
        .find(|m| m.call_id == "late")
        .expect("thiếu matmul late")
        .a
        .clone();
    assert_eq!(shared_dest, late_dest, "hai call phải đọc cùng bản copy");
    let shared: Vec<_> = plan
        .copies
        .iter()
        .filter(|c| c.dest == shared_dest && c.timing == CopyTiming::BeforeMatmul)
        .collect();
    assert_eq!(
        shared.len(),
        1,
        "bản dùng chung chỉ một copy: {:?}",
        plan.copies
    );
    assert_eq!(
        copy_last(&plan, &shared_dest),
        7,
        "last của bản dùng chung = op lớn nhất 7"
    );
    assert!(
        verify_step(&plan).is_empty(),
        "plan retain phải qua verifier"
    );
    assert_no_live_overlap(&plan);
}

#[test]
fn retain_off_is_identical_to_plan_without_flag() {
    // Tắt cờ (đặt false tường minh) phải bằng hệt plan không đặt cờ: cùng tensor, offset, copy, matmul.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
        TensorSpec::new("a2", 24, 0, 3),
        TensorSpec::new("b2", 48, 0, 3),
        TensorSpec::new("out2", 32, 3, 3),
        TensorSpec::new("mid", 64, 2, 3),
    ];
    let build = |retain: Option<bool>| {
        let mm = MatmulCallSpec {
            id: "mm".to_string(),
            op_index: 1,
            a: operand("a", 2, 3, 0, 1),
            b: operand("b", 3, 4, 4, 1),
            out: operand("out", 2, 4, 4, 1),
        };
        let tail = row_major_call("tail", 3, "a2", "b2", "out2");
        plan_step(&retain_input(retain), &tensors, &[mm, tail]).expect("plan tắt cờ phải Ok")
    };
    let unset = build(None);
    let off = build(Some(false));
    assert_eq!(unset.s_step_bytes, off.s_step_bytes);
    assert_eq!(unset.separate_bytes, off.separate_bytes);
    assert_eq!(unset.lower_bound_bytes, off.lower_bound_bytes);
    assert_eq!(unset.alignment_bytes, off.alignment_bytes);
    assert_eq!(unset.tensors.len(), off.tensors.len());
    for (u, o) in unset.tensors.iter().zip(off.tensors.iter()) {
        assert_eq!(u.name, o.name);
        assert_eq!(u.offset_bytes, o.offset_bytes, "offset của {}", u.name);
        assert_eq!(u.size_bytes, o.size_bytes, "size của {}", u.name);
        assert_eq!(
            u.raw_size_bytes, o.raw_size_bytes,
            "raw size của {}",
            u.name
        );
        assert_eq!(u.def, o.def, "def của {}", u.name);
        assert_eq!(u.last, o.last, "last của {}", u.name);
    }
    assert_eq!(format!("{:?}", unset.copies), format!("{:?}", off.copies));
    assert_eq!(format!("{:?}", unset.matmuls), format!("{:?}", off.matmuls));
}

#[test]
fn retain_on_without_copies_keeps_layout_identical() {
    // Không có copy BeforeMatmul (cả a, b, out hàng-chính) thì bật cờ không đổi bố trí.
    let tensors = vec![
        TensorSpec::new("a", 24, 0, 1),
        TensorSpec::new("b", 48, 0, 1),
        TensorSpec::new("out", 32, 1, 1),
    ];
    let call = || row_major_call("mm", 1, "a", "b", "out");
    let off = plan_step(&retain_input(Some(false)), &tensors, &[call()]).expect("tắt phải Ok");
    let on = plan_step(&retain_input(Some(true)), &tensors, &[call()]).expect("bật phải Ok");
    assert!(on.copies.is_empty(), "không được có copy: {:?}", on.copies);
    assert_eq!(on.s_step_bytes, off.s_step_bytes);
    for (u, o) in on.tensors.iter().zip(off.tensors.iter()) {
        assert_eq!(u.offset_bytes, o.offset_bytes, "offset của {}", u.name);
        assert_eq!(u.last, o.last, "last của {}", u.name);
    }
}

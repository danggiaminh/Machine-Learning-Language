//! Kiểm thử type checker.
//!
//! Chỉ dùng API công khai của `mll_core::typeck`, `ast`, `dtype`, `lexer`.
//! Kỳ vọng theo quy tắc không ép kiểu ngầm:
//! div i32, sum bool, add f32+bf16
//! bị từ chối; embedding(idx i64, weight f32) được nhận; cast f32->bf16
//! được nhận. Tensor trong test đều
//! nhỏ.

use mll_core::ast::{BinOp, Expr, ExprKind, Ident, InferDecl, Item, Program, Stmt};
use mll_core::diag::{Phase, Responsibility, lookup};
use mll_core::dtype::DType;
use mll_core::lexer::Span;
use mll_core::parser::parse;
use mll_core::typeck::{
    DimType, TYPE_SCALAR_RANGE_NUMBER, TensorType, TypeEnv, TypeError, TypeErrorKind,
    broadcast_shapes, check_binary_op_type, check_float_scalar_constant, check_program,
    check_sample, check_topk, infer_expr,
};

const Z: Span = Span {
    start: 0,
    end: 0,
    line: 1,
    col: 1,
};

fn ex(kind: ExprKind) -> Expr {
    Expr { kind, span: Z }
}

fn nm(s: &str) -> Expr {
    ex(ExprKind::Name(s.to_string()))
}

fn bin(op: BinOp, lhs: Expr, rhs: Expr) -> Expr {
    ex(ExprKind::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    })
}

fn call(name: &str, args: Vec<Expr>) -> Expr {
    ex(ExprKind::Call {
        callee: Box::new(nm(name)),
        args,
    })
}

fn tensor(dtype: DType, shape: &[u64]) -> TensorType {
    TensorType::new(dtype, shape.iter().map(|n| DimType::Static(*n)).collect())
}

fn env_with_fixtures() -> TypeEnv {
    let mut env = TypeEnv::new();
    env.insert("x_f32", tensor(DType::F32, &[2, 3]));
    env.insert("x_bf16", tensor(DType::BF16, &[2, 3]));
    env.insert("x_i32", tensor(DType::I32, &[4]));
    env.insert("mask", tensor(DType::Bool, &[4]));
    env.insert("idx_i64", tensor(DType::I64, &[5]));
    env.insert("weight_f32", tensor(DType::F32, &[32000, 512]));
    env
}

fn err_kind<T: std::fmt::Debug>(r: Result<T, mll_core::typeck::TypeError>) -> TypeErrorKind {
    match r {
        Ok(v) => panic!("phải lỗi, nhận Ok: {v:?}"),
        Err(e) => e.kind,
    }
}

#[test]
fn s1_13_div_i32_rejected() {
    let env = env_with_fixtures();
    let e = bin(BinOp::Div, nm("x_i32"), nm("x_i32"));
    assert_eq!(
        err_kind(infer_expr(&env, &e)),
        TypeErrorKind::UnsupportedCombination {
            op: "div",
            dtype: DType::I32
        }
    );
}

#[test]
fn s1_13_sum_bool_rejected() {
    let env = env_with_fixtures();
    let e = call("sum", vec![nm("mask")]);
    assert_eq!(
        err_kind(infer_expr(&env, &e)),
        TypeErrorKind::UnsupportedCombination {
            op: "sum",
            dtype: DType::Bool
        }
    );
}

#[test]
fn s1_13_add_f32_bf16_rejected() {
    let env = env_with_fixtures();
    let e = bin(BinOp::Add, nm("x_f32"), nm("x_bf16"));
    assert_eq!(
        err_kind(infer_expr(&env, &e)),
        TypeErrorKind::DtypeMismatch {
            expected: DType::F32,
            found: DType::BF16
        }
    );
}

#[test]
fn s1_13_embedding_i64_f32_accepted() {
    let env = env_with_fixtures();
    let e = call("embedding", vec![nm("idx_i64"), nm("weight_f32")]);
    let ty = infer_expr(&env, &e).expect("embedding hợp lệ phải Ok");
    assert_eq!(ty.dtype, DType::F32);
    assert_eq!(ty.shape, vec![DimType::Static(5), DimType::Static(512)]);
}

#[test]
fn s1_13_cast_f32_to_bf16_accepted() {
    let env = env_with_fixtures();
    let e = call("cast", vec![nm("x_f32"), nm("bf16")]);
    let ty = infer_expr(&env, &e).expect("cast hợp lệ phải Ok");
    assert_eq!(ty.dtype, DType::BF16);
    assert_eq!(ty.shape, vec![DimType::Static(2), DimType::Static(3)]);
}

#[test]
fn binary_bool_add_mul_ok_sub_div_rejected() {
    let env = env_with_fixtures();
    let add = bin(BinOp::Add, nm("mask"), nm("mask"));
    assert_eq!(
        infer_expr(&env, &add).expect("bool add = OR phải Ok").dtype,
        DType::Bool
    );
    let mul = bin(BinOp::Mul, nm("mask"), nm("mask"));
    assert_eq!(
        infer_expr(&env, &mul)
            .expect("bool mul = AND phải Ok")
            .dtype,
        DType::Bool
    );
    let sub = bin(BinOp::Sub, nm("mask"), nm("mask"));
    assert!(matches!(
        err_kind(infer_expr(&env, &sub)),
        TypeErrorKind::UnsupportedCombination { op: "sub", .. }
    ));
    let div = bin(BinOp::Div, nm("mask"), nm("mask"));
    assert!(matches!(
        err_kind(infer_expr(&env, &div)),
        TypeErrorKind::UnsupportedCombination { op: "div", .. }
    ));
}

#[test]
fn broadcast_right_aligned_and_scalar() {
    let a = vec![DimType::Static(3), DimType::Static(1)];
    let b = vec![DimType::Static(4)];
    let got = broadcast_shapes(&a, &b, Z).expect("broadcast hợp lệ");
    assert_eq!(got, vec![DimType::Static(3), DimType::Static(4)]);

    let scalar: Vec<DimType> = vec![];
    let got = broadcast_shapes(&scalar, &b, Z).expect("scalar broadcast");
    assert_eq!(got, b);
}

#[test]
fn broadcast_rejects_conflicting_static_dims() {
    let a = vec![DimType::Static(3)];
    let b = vec![DimType::Static(4)];
    assert!(matches!(
        err_kind(broadcast_shapes(&a, &b, Z)),
        TypeErrorKind::ShapeMismatch { .. }
    ));
}

#[test]
fn binary_shape_uses_broadcast() {
    let env = env_with_fixtures();
    // x_f32 [2,3] + scalar literal giữ shape [2,3], dtype f32.
    let e = bin(BinOp::Add, nm("x_f32"), ex(ExprKind::Float(1.5)));
    let ty = infer_expr(&env, &e).expect("tensor + scalar literal phải Ok");
    assert_eq!(ty, tensor(DType::F32, &[2, 3]));

    // [2,3] + [3] broadcast căn phải -> [2,3].
    let mut env2 = env_with_fixtures();
    env2.insert("row", tensor(DType::F32, &[3]));
    let e = bin(BinOp::Add, nm("x_f32"), nm("row"));
    assert_eq!(
        infer_expr(&env2, &e).expect("broadcast phải Ok"),
        tensor(DType::F32, &[2, 3])
    );
}

#[test]
fn comparison_result_is_bool_same_shape() {
    let env = env_with_fixtures();
    let e = bin(BinOp::Eq, nm("x_f32"), nm("x_f32"));
    let ty = infer_expr(&env, &e).expect("so sánh cùng dtype phải Ok");
    assert_eq!(ty.dtype, DType::Bool);
    assert_eq!(ty.shape, vec![DimType::Static(2), DimType::Static(3)]);
}

// Luật typeck của `cross_entropy(logits, target)`. Target phải i64 có
// shape đúng `logits.shape[:-1]`; kết quả là 0-D cùng dtype logits (f32 ở đây). Đặc tả không
// ghi loại lỗi nên ca từ chối chỉ kiểm `Err`.

#[test]
fn s1_6a_cross_entropy_f32_logits_i64_target_gives_scalar_f32() {
    // logits f32 [3,4], target i64 [3] = logits.shape[:-1]: kết quả f32 0-D (shape rỗng).
    let mut env = env_with_fixtures();
    env.insert("ce_logits", tensor(DType::F32, &[3, 4]));
    env.insert("ce_target", tensor(DType::I64, &[3]));
    let e = call("cross_entropy", vec![nm("ce_logits"), nm("ce_target")]);
    let ty = infer_expr(&env, &e).expect("cross_entropy hợp lệ phải Ok");
    assert_eq!(ty.dtype, DType::F32);
    assert!(ty.shape.is_empty(), "kết quả phải 0-D: {:?}", ty.shape);
}

#[test]
fn s1_6a_cross_entropy_3d_logits_takes_leading_target_shape() {
    // logits f32 [2,3,4], target i64 [2,3] = logits.shape[:-1]; kết quả vẫn 0-D f32.
    let mut env = env_with_fixtures();
    env.insert("ce_logits3", tensor(DType::F32, &[2, 3, 4]));
    env.insert("ce_target2", tensor(DType::I64, &[2, 3]));
    let e = call("cross_entropy", vec![nm("ce_logits3"), nm("ce_target2")]);
    let ty = infer_expr(&env, &e).expect("cross_entropy 3-D hợp lệ phải Ok");
    assert_eq!(ty.dtype, DType::F32);
    assert!(ty.shape.is_empty(), "kết quả phải 0-D: {:?}", ty.shape);
}

#[test]
fn s1_6a_cross_entropy_rejects_non_i64_target() {
    // target i32 với shape đúng [3] vẫn không phải i64: phải Err.
    let mut env = env_with_fixtures();
    env.insert("ce_logits", tensor(DType::F32, &[3, 4]));
    env.insert("ce_target_i32", tensor(DType::I32, &[3]));
    let e = call("cross_entropy", vec![nm("ce_logits"), nm("ce_target_i32")]);
    assert!(infer_expr(&env, &e).is_err(), "target i32 phải Err");
}

#[test]
fn s1_6a_cross_entropy_rejects_target_shape_not_logits_leading_dims() {
    // logits.shape[:-1] = [3]; target [4] và [3,1] đều lệch shape, phải Err.
    let mut env = env_with_fixtures();
    env.insert("ce_logits", tensor(DType::F32, &[3, 4]));
    env.insert("ce_target_bad", tensor(DType::I64, &[4]));
    env.insert("ce_target_col", tensor(DType::I64, &[3, 1]));
    for name in ["ce_target_bad", "ce_target_col"] {
        let e = call("cross_entropy", vec![nm("ce_logits"), nm(name)]);
        assert!(infer_expr(&env, &e).is_err(), "target {name} phải Err");
    }
}

#[test]
fn s1_6a_cross_entropy_rejects_scalar_logits() {
    // logits 0-D không có trục lớp C nên không có shape[:-1] hợp lệ: phải Err.
    let mut env = env_with_fixtures();
    env.insert("ce_logits_0d", tensor(DType::F32, &[]));
    env.insert("ce_target", tensor(DType::I64, &[3]));
    let e = call("cross_entropy", vec![nm("ce_logits_0d"), nm("ce_target")]);
    assert!(infer_expr(&env, &e).is_err(), "logits 0-D phải Err");
}

#[test]
fn embedding_rejects_i8_idx_and_non_2d_weight() {
    let mut env = env_with_fixtures();
    env.insert("idx_i8", tensor(DType::I8, &[5]));
    let e = call("embedding", vec![nm("idx_i8"), nm("weight_f32")]);
    assert!(matches!(
        err_kind(infer_expr(&env, &e)),
        TypeErrorKind::DtypeMismatch { .. }
    ));

    env.insert("flat_weight", tensor(DType::F32, &[32000]));
    let e = call("embedding", vec![nm("idx_i64"), nm("flat_weight")]);
    assert!(matches!(
        err_kind(infer_expr(&env, &e)),
        TypeErrorKind::ShapeMismatch { .. }
    ));
}

#[test]
fn cast_all_64_dtype_pairs_accepted() {
    // cast.h: mọi 64 cặp dtype đều hợp lệ, shape giữ nguyên.
    let mut env = TypeEnv::new();
    for src in DType::ALL {
        env.insert("src", TensorType::new(src, vec![DimType::Static(7)]));
        for dst in DType::ALL {
            let e = call("cast", vec![nm("src"), nm(dst.name())]);
            let ty = infer_expr(&env, &e).expect("cast mọi cặp phải Ok");
            assert_eq!(ty.dtype, dst);
            assert_eq!(ty.shape, vec![DimType::Static(7)]);
        }
    }
}

#[test]
fn sum_mean_max_argmax_rules() {
    let mut env = env_with_fixtures();
    assert_eq!(
        infer_expr(&env, &call("sum", vec![nm("x_f32")]))
            .expect("sum f32 phải Ok")
            .dtype,
        DType::F32
    );
    assert!(matches!(
        err_kind(infer_expr(&env, &call("sum", vec![nm("x_i32")]))),
        TypeErrorKind::UnsupportedCombination { op: "sum", .. }
    ));
    assert!(matches!(
        err_kind(infer_expr(&env, &call("mean", vec![nm("x_i32")]))),
        TypeErrorKind::UnsupportedCombination { op: "mean", .. }
    ));
    assert_eq!(
        infer_expr(&env, &call("argmax", vec![nm("x_f32")]))
            .expect("argmax phải Ok")
            .dtype,
        DType::I64
    );
    env.insert("x_bool", tensor(DType::Bool, &[4]));
    // m3: chưa có header S7 để cấm riêng; max giữ dtype nguồn kể cả bool.
    assert_eq!(
        infer_expr(&env, &call("max", vec![nm("x_bool")]))
            .expect("max bool phải Ok")
            .dtype,
        DType::Bool
    );
    // sum(i64) không qua phép nâng, phải nhận và ra scalar i64.
    env.insert("x_i64", tensor(DType::I64, &[4]));
    assert_eq!(
        infer_expr(&env, &call("sum", vec![nm("x_i64")]))
            .expect("sum i64 phải Ok")
            .dtype,
        DType::I64
    );
}

#[test]
fn scalar_literal_is_checked_against_target_dtype() {
    // Literal được hoãn tới khi biết dtype đích của tensor.
    let mut env = env_with_fixtures();
    env.insert("x_f64", tensor(DType::F64, &[2]));
    env.insert("x_i8", tensor(DType::I8, &[2]));
    let big = f64::from(f32::MAX) * 2.0;

    let ok_f64 = bin(BinOp::Mul, nm("x_f64"), ex(ExprKind::Float(big)));
    assert_eq!(
        infer_expr(&env, &ok_f64)
            .expect("hằng > FLT_MAX vào f64 phải Ok")
            .dtype,
        DType::F64
    );
    let bad_f32 = bin(BinOp::Mul, nm("x_f32"), ex(ExprKind::Float(big)));
    assert!(matches!(
        err_kind(infer_expr(&env, &bad_f32)),
        TypeErrorKind::ScalarOutOfRange { .. }
    ));
    let float_into_i8 = bin(BinOp::Add, nm("x_i8"), ex(ExprKind::Float(1.5)));
    assert!(matches!(
        err_kind(infer_expr(&env, &float_into_i8)),
        TypeErrorKind::ScalarLiteralMismatch { .. }
    ));
    let huge_into_i8 = bin(BinOp::Add, nm("x_i8"), ex(ExprKind::Int(128)));
    assert!(matches!(
        err_kind(infer_expr(&env, &huge_into_i8)),
        TypeErrorKind::ScalarOutOfRange { .. }
    ));
    let ok_neg_i8 = bin(
        BinOp::Add,
        nm("x_i8"),
        ex(ExprKind::Neg(Box::new(ex(ExprKind::Int(128))))),
    );
    assert_eq!(
        infer_expr(&env, &ok_neg_i8)
            .expect("-128 vào i8 phải Ok")
            .dtype,
        DType::I8
    );
}

#[test]
fn scalar_literal_left_side_and_low_precision_float_targets() {
    // Cùng đường code với phía phải nhưng ghim riêng phía trái và f16/bf16.
    let mut env = env_with_fixtures();
    env.insert("x_f64", tensor(DType::F64, &[2]));
    env.insert("x_bf16_small", tensor(DType::BF16, &[2]));
    env.insert("x_f16_small", tensor(DType::F16, &[2]));
    env.insert("x_i8", tensor(DType::I8, &[2]));
    let big = f64::from(f32::MAX) * 2.0;

    let left_f64 = bin(BinOp::Mul, ex(ExprKind::Float(big)), nm("x_f64"));
    assert_eq!(
        infer_expr(&env, &left_f64)
            .expect("hằng lớn phía trái vào f64 phải Ok")
            .dtype,
        DType::F64
    );
    let left_i8 = bin(BinOp::Add, ex(ExprKind::Float(1.5)), nm("x_i8"));
    assert!(matches!(
        err_kind(infer_expr(&env, &left_i8)),
        TypeErrorKind::ScalarLiteralMismatch { .. }
    ));
    for name in ["x_bf16_small", "x_f16_small"] {
        let e = bin(BinOp::Mul, nm(name), ex(ExprKind::Float(big)));
        assert!(matches!(
            err_kind(infer_expr(&env, &e)),
            TypeErrorKind::ScalarOutOfRange { .. }
        ));
    }
    // Literal nguyên vào tensor float/bool bị từ chối (chưa có chữ spec).
    let int_to_f32 = bin(BinOp::Add, nm("x_f32"), ex(ExprKind::Int(1)));
    assert!(matches!(
        err_kind(infer_expr(&env, &int_to_f32)),
        TypeErrorKind::ScalarLiteralMismatch { .. }
    ));
    let int_to_bool = bin(BinOp::Add, nm("mask"), ex(ExprKind::Int(1)));
    assert!(matches!(
        err_kind(infer_expr(&env, &int_to_bool)),
        TypeErrorKind::ScalarLiteralMismatch { .. }
    ));
    let float_to_bool = bin(BinOp::Add, nm("mask"), ex(ExprKind::Float(1.5)));
    assert!(matches!(
        err_kind(infer_expr(&env, &float_to_bool)),
        TypeErrorKind::ScalarLiteralMismatch { .. }
    ));
    // Keep(literal) vẫn được kiểm miền theo dtype đích.
    let keep_big = bin(
        BinOp::Mul,
        nm("x_f32"),
        ex(ExprKind::Keep(Box::new(ex(ExprKind::Float(big))))),
    );
    assert!(matches!(
        err_kind(infer_expr(&env, &keep_big)),
        TypeErrorKind::ScalarOutOfRange { .. }
    ));
}

#[test]
fn scalar_range_only_rejects_finite_above_f32_max_for_float_compute() {
    assert!(check_float_scalar_constant(Z, f32::MAX as f64, DType::BF16).is_ok());
    assert!(matches!(
        err_kind(check_float_scalar_constant(
            Z,
            f64::from(f32::MAX) * 2.0,
            DType::F32
        )),
        TypeErrorKind::ScalarOutOfRange { .. }
    ));
    assert!(check_float_scalar_constant(Z, f64::from(f32::MAX) * 2.0, DType::F64).is_ok());
    assert!(check_float_scalar_constant(Z, f64::INFINITY, DType::F32).is_ok());
    assert!(check_float_scalar_constant(Z, f64::from(f32::MAX) * 2.0, DType::I32).is_ok());
}

#[test]
fn standalone_float_literal_is_domain_checked() {
    // Độc lập (không nằm trong binary op): hằng hữu hạn vượt FLT_MAX vẫn
    // bị chặn với cùng mã U-0204 như đường binary-op; hằng trong miền
    // và ±inf (hợp lệ ở miền kernel) vẫn qua.
    let env = TypeEnv::new();
    let big = f64::from(f32::MAX) * 2.0;
    let err = infer_expr(&env, &ex(ExprKind::Float(big)))
        .expect_err("hằng vượt FLT_MAX đứng một mình phải Err");
    assert!(matches!(err.kind, TypeErrorKind::ScalarOutOfRange { .. }));
    assert_eq!(err.number(), TYPE_SCALAR_RANGE_NUMBER);
    let neg_err = infer_expr(&env, &ex(ExprKind::Neg(Box::new(ex(ExprKind::Float(big))))))
        .expect_err("-hằng vượt FLT_MAX đứng một mình phải Err");
    assert!(matches!(
        neg_err.kind,
        TypeErrorKind::ScalarOutOfRange { .. }
    ));
    assert_eq!(neg_err.number(), TYPE_SCALAR_RANGE_NUMBER);
    assert!(infer_expr(&env, &ex(ExprKind::Float(1.5))).is_ok());
    assert!(infer_expr(&env, &ex(ExprKind::Float(f64::INFINITY))).is_ok());
}

#[test]
fn nested_neg_and_keep_scalar_literals_are_domain_checked() {
    // scalar_literal phải gấp đệ quy qua mọi lớp Neg/Keep —
    // Neg(Neg(Float(big))) và Neg(Keep(Float(big))) từng lọt kiểm miền ở vị
    // trí độc lập/binary/cast vì chỉ gấp một lớp.
    let mut env = env_with_fixtures();
    env.insert("x_f64", tensor(DType::F64, &[2]));
    let big = f64::from(f32::MAX) * 2.0;
    let dbl_neg = ex(ExprKind::Neg(Box::new(ex(ExprKind::Neg(Box::new(ex(
        ExprKind::Float(big),
    )))))));
    let err = infer_expr(&env, &dbl_neg).expect_err("Neg(Neg(big)) đứng một mình phải Err");
    assert!(matches!(err.kind, TypeErrorKind::ScalarOutOfRange { .. }));
    assert_eq!(err.number(), TYPE_SCALAR_RANGE_NUMBER);
    let neg_keep = ex(ExprKind::Neg(Box::new(ex(ExprKind::Keep(Box::new(ex(
        ExprKind::Float(big),
    )))))));
    let err = infer_expr(&env, &neg_keep).expect_err("Neg(Keep(big)) đứng một mình phải Err");
    assert!(matches!(err.kind, TypeErrorKind::ScalarOutOfRange { .. }));
    // Trong binary với f32 cũng phải Err (đích f32), với f64 phải Ok.
    let bad = bin(BinOp::Mul, nm("x_f32"), dbl_neg.clone());
    assert!(matches!(
        err_kind(infer_expr(&env, &bad)),
        TypeErrorKind::ScalarOutOfRange { .. }
    ));
    let ok = bin(BinOp::Mul, nm("x_f64"), dbl_neg);
    assert_eq!(
        infer_expr(&env, &ok)
            .expect("Neg(Neg(big)) vào f64 phải Ok")
            .dtype,
        DType::F64
    );
}

#[test]
fn cast_literal_is_checked_against_cast_target() {
    // cast(Float(big), f64) hợp lệ (đích f64 nhận mọi
    // giá trị hữu hạn); cast(Float(big), f32) vẫn Err U-0204. Trước đây
    // wrapper infer_expr ép kiểm F32 cứng cho cả hai.
    let env = TypeEnv::new();
    let big = f64::from(f32::MAX) * 2.0;
    let to_f64 = call("cast", vec![ex(ExprKind::Float(big)), nm("f64")]);
    assert_eq!(
        infer_expr(&env, &to_f64)
            .expect("cast(big, f64) phải Ok")
            .dtype,
        DType::F64
    );
    let to_f32 = call("cast", vec![ex(ExprKind::Float(big)), nm("f32")]);
    let err = infer_expr(&env, &to_f32).expect_err("cast(big, f32) phải Err");
    assert!(matches!(err.kind, TypeErrorKind::ScalarOutOfRange { .. }));
    assert_eq!(err.number(), TYPE_SCALAR_RANGE_NUMBER);
}

#[test]
fn check_binary_op_type_is_independent_of_ast_literals() {
    let lhs = tensor(DType::F32, &[2, 3]);
    let rhs = tensor(DType::BF16, &[2, 3]);
    assert!(matches!(
        err_kind(check_binary_op_type(Z, BinOp::Add, &lhs, &rhs)),
        TypeErrorKind::DtypeMismatch { .. }
    ));
}

#[test]
fn parser_arithmetic_flows_into_typeck() {
    // End-to-end nhẹ trong mll-core: parse field value rồi infer.
    let program = parse("dataset d {\n    v: x_f32 + x_bf16\n}\n").expect("phải parse Ok");
    let mll_core::ast::Item::Dataset(d) = &program.items[0] else {
        panic!("cần dataset");
    };
    let value = d.fields[0].value.as_ref().expect("cần value");
    let env = env_with_fixtures();
    assert!(matches!(
        err_kind(infer_expr(&env, value)),
        TypeErrorKind::DtypeMismatch { .. }
    ));

    let ok_program = parse("dataset d {\n    v: x_f32 + 1.5\n}\n").expect("phải parse Ok");
    let mll_core::ast::Item::Dataset(d) = &ok_program.items[0] else {
        panic!("cần dataset");
    };
    let value = d.fields[0].value.as_ref().expect("cần value");
    assert_eq!(
        infer_expr(&env, value).expect("phải Ok"),
        tensor(DType::F32, &[2, 3])
    );

    // End-to-end: cast(x, bf16) parse được từ nguồn rồi typeck nhận.
    let cast_program =
        parse("dataset d {\n    v: cast(x_f32, bf16)\n}\n").expect("cast phải parse Ok");
    let mll_core::ast::Item::Dataset(d) = &cast_program.items[0] else {
        panic!("cần dataset");
    };
    let value = d.fields[0].value.as_ref().expect("cần value");
    assert_eq!(
        infer_expr(&env, value)
            .expect("cast từ nguồn phải Ok")
            .dtype,
        DType::BF16
    );
    let _ = Ident {
        name: "x".to_string(),
        span: Z,
    };
}
#[test]
fn diagnostic_codes_are_registered_and_kinds_are_distinct() {
    // Mọi đường lỗi typeck phát mã đã đăng ký trong bảng duy nhất.
    let env = env_with_fixtures();
    let cases: Vec<(Expr, &str)> = vec![
        (bin(BinOp::Div, nm("x_i32"), nm("x_i32")), "U-0202"),
        (call("sum", vec![nm("mask")]), "U-0202"),
        (bin(BinOp::Add, nm("x_f32"), nm("x_bf16")), "U-0201"),
        (nm("missing_var"), "U-0205"),
        (call("cast", vec![nm("x_f32")]), "U-0205"),
    ];
    for (e, code_text) in cases {
        let err = infer_expr(&env, &e).expect_err("ca này phải lỗi");
        let diag = err.diagnostic();
        assert_eq!(diag.code().to_string(), code_text);
        assert_eq!(diag.responsibility(), Responsibility::User);
        assert_eq!(diag.phase(), Phase::Compile);
        assert!(lookup(diag.code()).is_some(), "{code_text} phải đã đăng ký");
    }
    // Member là dạng chưa có schema, kind riêng chứ không phải UnknownName.
    let member = ex(ExprKind::Member {
        base: Box::new(nm("x_f32")),
        member: Ident {
            name: "foo".to_string(),
            span: Z,
        },
    });
    assert_eq!(
        err_kind(infer_expr(&env, &member)),
        TypeErrorKind::UnsupportedExpression
    );
    let unknown = err_kind(infer_expr(&env, &nm("missing_var")));
    assert!(matches!(unknown, TypeErrorKind::UnknownName { .. }));
    let arity = err_kind(infer_expr(&env, &call("cast", vec![nm("x_f32")])));
    assert!(matches!(arity, TypeErrorKind::Arity { .. }));
}

#[test]
fn check_topk_values_and_indices_types() {
    let mut env = TypeEnv::new();
    env.insert("x", tensor(DType::F32, &[2, 4]));
    let (values, indices) =
        check_topk(&env, Z, &[nm("x"), ex(ExprKind::Int(2))]).expect("topk hợp lệ phải Ok");
    assert_eq!(values, tensor(DType::F32, &[2, 2]));
    assert_eq!(indices, tensor(DType::I64, &[2, 2]));
}

#[test]
fn check_topk_scalar_input_is_rejected() {
    // op cuối chiều (topk) nhận ndim >= 1; scalar không có chiều cuối.
    let mut env = TypeEnv::new();
    env.insert("x", TensorType::scalar(DType::F32));
    assert!(check_topk(&env, Z, &[nm("x"), ex(ExprKind::Int(3))]).is_err());
}

#[test]
fn check_topk_rejects_bad_arity_k_form_and_propagates_infer_error() {
    let mut env = TypeEnv::new();
    env.insert("x", tensor(DType::F32, &[2, 4]));

    // Arity sai: theo mẫu expect_arity.
    assert!(matches!(
        err_kind(check_topk(&env, Z, &[nm("x")])),
        TypeErrorKind::Arity {
            expected: 2,
            found: 1
        }
    ));
    assert!(matches!(
        err_kind(check_topk(
            &env,
            Z,
            &[nm("x"), ex(ExprKind::Int(2)), ex(ExprKind::Int(1))]
        )),
        TypeErrorKind::Arity {
            expected: 2,
            found: 3
        }
    ));

    // k không phải Int literal (Float, Neg(Int), Name, Bool).
    for bad_k in [
        ex(ExprKind::Float(2.0)),
        ex(ExprKind::Neg(Box::new(ex(ExprKind::Int(2))))),
        nm("k"),
        ex(ExprKind::Bool(true)),
    ] {
        assert_eq!(
            err_kind(check_topk(&env, Z, &[nm("x"), bad_k])),
            TypeErrorKind::InvalidTopkK
        );
    }

    // Lỗi infer của x lan truyền nguyên vẹn.
    assert!(matches!(
        err_kind(check_topk(&env, Z, &[nm("missing"), ex(ExprKind::Int(2))])),
        TypeErrorKind::UnknownName { .. }
    ));
}

#[test]
fn topk_in_plain_expr_position_stays_unknown_op() {
    // check_topk không đăng ký vào infer_expr_inner: lời gọi topk thường
    // giữ đường mặc định cho callee lạ (UnknownName), không đổi hành vi.
    let mut env = TypeEnv::new();
    env.insert("x", tensor(DType::F32, &[2, 4]));
    let e = call("topk", vec![nm("x"), ex(ExprKind::Int(2))]);
    assert!(matches!(
        err_kind(infer_expr(&env, &e)),
        TypeErrorKind::UnknownName { .. }
    ));
}

fn sample_args(logits_name: &str) -> Vec<Expr> {
    vec![
        nm(logits_name),
        ex(ExprKind::Float(1.0)),
        ex(ExprKind::Int(0)),
        ex(ExprKind::Int(42)),
    ]
}

#[test]
fn check_sample_float_logits_drops_last_dim_to_i64() {
    // sample trả logits.shape[:-1], i64. [2, 3] -> [2].
    let mut env = TypeEnv::new();
    for dtype in [DType::F32, DType::F64, DType::BF16, DType::F16] {
        env.insert("logits", tensor(dtype, &[2, 3]));
        let ty = check_sample(&env, Z, &sample_args("logits"))
            .expect("sample trên logits float phải Ok");
        assert_eq!(ty, tensor(DType::I64, &[2]));
    }
    // Logits 1-D không còn chiều để giữ: ra scalar i64.
    env.insert("logits", tensor(DType::F32, &[5]));
    let ty = check_sample(&env, Z, &sample_args("logits")).expect("sample 1-D phải Ok");
    assert_eq!(ty, TensorType::scalar(DType::I64));
}

#[test]
fn check_sample_rejects_non_float_logits_and_bad_arity() {
    let mut env = TypeEnv::new();
    env.insert("logits", tensor(DType::I64, &[2, 3]));
    assert_eq!(
        err_kind(check_sample(&env, Z, &sample_args("logits"))),
        TypeErrorKind::UnsupportedCombination {
            op: "sample",
            dtype: DType::I64
        }
    );
    env.insert("logits", tensor(DType::I32, &[2, 3]));
    assert_eq!(
        err_kind(check_sample(&env, Z, &sample_args("logits"))),
        TypeErrorKind::UnsupportedCombination {
            op: "sample",
            dtype: DType::I32
        }
    );
    env.insert("logits", tensor(DType::Bool, &[2, 3]));
    assert_eq!(
        err_kind(check_sample(&env, Z, &sample_args("logits"))),
        TypeErrorKind::UnsupportedCombination {
            op: "sample",
            dtype: DType::Bool
        }
    );

    // Arity sai: 3 và 5 đối số, theo mẫu expect_arity.
    env.insert("logits", tensor(DType::F32, &[2, 3]));
    assert_eq!(
        err_kind(check_sample(&env, Z, &sample_args("logits")[..3])),
        TypeErrorKind::Arity {
            expected: 4,
            found: 3
        }
    );
    let mut five = sample_args("logits");
    five.push(ex(ExprKind::Int(1)));
    assert_eq!(
        err_kind(check_sample(&env, Z, &five)),
        TypeErrorKind::Arity {
            expected: 4,
            found: 5
        }
    );
}

#[test]
fn check_sample_propagates_logits_infer_error() {
    let env = TypeEnv::new();
    assert!(matches!(
        err_kind(check_sample(&env, Z, &sample_args("missing"))),
        TypeErrorKind::UnknownName { .. }
    ));
}

#[test]
fn sample_in_plain_expr_position_drops_last_dim() {
    // sample là biểu thức một output nên đăng ký vào infer_call như argmax:
    // gọi qua infer_expr với callee "sample"; [2, 3] -> [2] i64.
    let mut env = TypeEnv::new();
    env.insert("logits", tensor(DType::F32, &[2, 3]));
    let e = call("sample", sample_args("logits"));
    assert_eq!(
        infer_expr(&env, &e).expect("sample qua infer_expr phải Ok"),
        tensor(DType::I64, &[2])
    );
}

// `-5` đứng một mình phải có kiểu I64 và cùng shape với `5`, không phải F32.
#[test]
fn neg_int_literal_alone_is_i64_scalar_like_plain_int() {
    let env = TypeEnv::new();
    let neg = infer_expr(&env, &ex(ExprKind::Neg(Box::new(ex(ExprKind::Int(5))))))
        .expect("-5 đứng một mình phải Ok");
    let plain = infer_expr(&env, &ex(ExprKind::Int(5))).expect("5 đứng một mình phải Ok");
    assert_eq!(neg.dtype, DType::I64, "-5 phải có kiểu I64 như 5");
    assert_eq!(neg.shape, plain.shape, "-5 phải cùng shape scalar với 5");
}

// Literal float âm vẫn F32 như trước.
#[test]
fn guard_neg_float_literal_stays_f32() {
    let env = TypeEnv::new();
    let e = ex(ExprKind::Neg(Box::new(ex(ExprKind::Float(2.5)))));
    assert_eq!(
        infer_expr(&env, &e).expect("-2.5 phải Ok").dtype,
        DType::F32
    );
}

// Literal nguyên 5 vẫn I64.
#[test]
fn guard_int_literal_stays_i64() {
    let env = TypeEnv::new();
    let e = ex(ExprKind::Int(5));
    assert_eq!(infer_expr(&env, &e).expect("5 phải Ok").dtype, DType::I64);
}

// ---------------------------------------------------------------------------
// (r2) BinOp::MatMul trong typeck. Env: x f32[2,3], w f32[3,4], y f64[3,4].
// ---------------------------------------------------------------------------

fn matmul_env() -> TypeEnv {
    let mut env = TypeEnv::new();
    env.insert("x", tensor(DType::F32, &[2, 3]));
    env.insert("w", tensor(DType::F32, &[3, 4]));
    env.insert("y", tensor(DType::F64, &[3, 4]));
    env
}

// x @ w (2x3 @ 3x4) có kiểu F32 shape [2, 4].
#[test]
fn r2_2_matmul_f32_2x3_by_3x4_is_f32_2x4() {
    let env = matmul_env();
    let e = bin(BinOp::MatMul, nm("x"), nm("w"));
    let ty = infer_expr(&env, &e).expect("x @ w phải Ok");
    assert_eq!(ty.dtype, DType::F32, "dtype của x @ w phải F32");
    assert_eq!(ty, tensor(DType::F32, &[2, 4]));
}

// x @ x (cols của trái 3 != rows của phải 2) là lỗi.
#[test]
fn r2_2_matmul_inner_dim_mismatch_is_err() {
    let env = matmul_env();
    let e = bin(BinOp::MatMul, nm("x"), nm("x"));
    assert!(infer_expr(&env, &e).is_err(), "x @ x (3 != 2) phải Err");
}

// x @ y (lệch dtype f32 và f64, shape 2x3 @ 3x4 hợp lệ) là lỗi.
#[test]
fn r2_2_matmul_dtype_mismatch_is_err() {
    let env = matmul_env();
    let e = bin(BinOp::MatMul, nm("x"), nm("y"));
    assert!(infer_expr(&env, &e).is_err(), "x @ y (lệch dtype) phải Err");
}

// x * x vẫn là nhân từng phần tử, F32 [2, 3].
#[test]
fn r2_2_guard_mul_same_shape_stays_elementwise() {
    let env = matmul_env();
    let e = bin(BinOp::Mul, nm("x"), nm("x"));
    let ty = infer_expr(&env, &e).expect("x * x phải Ok");
    assert_eq!(ty, tensor(DType::F32, &[2, 3]));
}

// ---------------------------------------------------------------------------
// check_program. Chương trình MLL đi qua parse rồi check_program. Phép
// gán có chú thích kiểu (`y: T = e`) nằm trong thân `after update`; ở đỉnh
// `train` cùng cú pháp là khai báo field.
// ---------------------------------------------------------------------------

/// Chương trình `train` tối thiểu. `fields` là dòng khai báo đã thụt lề, kết
/// thúc bằng xuống dòng; `body` là các câu trong thân `after update`.
fn train_src(fields: &str, body: &str) -> String {
    format!("train T on C {{\n    can_fail: true\n{fields}    after update {{\n{body}    }}\n}}\n")
}

fn errors_of(src: &str) -> Vec<TypeError> {
    let program = parse(src).expect("chương trình phải parse Ok");
    check_program(&program)
}

fn only_error(src: &str) -> TypeError {
    let mut errors = errors_of(src);
    assert_eq!(errors.len(), 1, "phải đúng một lỗi: {errors:?}\n{src}");
    errors.remove(0)
}

fn assert_clean(src: &str) {
    let errors = errors_of(src);
    assert!(errors.is_empty(), "không được báo lỗi: {errors:?}\n{src}");
}

fn code_of(err: &TypeError) -> String {
    err.diagnostic().code().to_string()
}

fn assert_only_code(src: &str, code: &str) {
    let err = only_error(src);
    assert_eq!(code_of(&err), code, "{err:?}\n{src}");
}

fn assert_arity(src: &str, want_expected: usize, want_found: usize) {
    match only_error(src).kind {
        TypeErrorKind::Arity { expected, found } => {
            assert_eq!((expected, found), (want_expected, want_found), "{src}");
        }
        other => panic!("phải là Arity, nhận {other:?}\n{src}"),
    }
}

fn is_unknown_name(err: &TypeError, want: &str) -> bool {
    matches!(&err.kind, TypeErrorKind::UnknownName { name } if name.as_str() == want)
}

#[test]
fn check_program_binds_assign_target_for_later_use() {
    let fields = "    a: f32[2, 3]\n";
    // Đích gán mới giữ kiểu suy ra: y là f32[2, 3], nên chú thích đúng qua.
    assert_clean(&train_src(
        fields,
        "        y = silu(a)\n        z: f32[2, 3] = silu(y)\n",
    ));
    assert_only_code(
        &train_src(
            fields,
            "        y = silu(a)\n        z: bf16[2, 3] = silu(y)\n",
        ),
        "U-0201",
    );
    assert_only_code(
        &train_src(
            fields,
            "        y = silu(a)\n        z: f32[3, 2] = silu(y)\n",
        ),
        "U-0203",
    );
}

#[test]
fn check_program_reassigned_step_name_takes_the_new_type() {
    let fields = "    a: f32[2, 3]\n";
    // Gán lại tên step thay kiểu, không lỗi: sau cast bf16, chú thích bf16 qua.
    let head = "        y = silu(a)\n        y = cast(a, bf16)\n";
    assert_clean(&train_src(
        fields,
        &format!("{head}        z: bf16[2, 3] = silu(y)\n"),
    ));
    assert_only_code(
        &train_src(fields, &format!("{head}        z: f32[2, 3] = silu(y)\n")),
        "U-0201",
    );
}

#[test]
fn check_program_unknown_name_does_not_cascade() {
    let fields = "    a: f32[2, 3]\n";
    let body =
        "        y = silu(missing)\n        z = scale(y, 2.0)\n        w: f32[2, 3] = softmax(z)\n";
    let err = only_error(&train_src(fields, body));
    assert!(is_unknown_name(&err, "missing"), "{err:?}");
}

#[test]
fn check_program_dtype_error_does_not_cascade() {
    let fields = "    a: f32[2, 3]\n    c: bf16[2, 3]\n";
    let body = "        y = minimum(a, c)\n        z = scale(y, 2.0)\n        w = softmax(z)\n        v: f32[2, 3] = softmax(w)\n";
    assert_only_code(&train_src(fields, body), "U-0201");
}

#[test]
fn check_program_annotated_unknown_target_does_not_cascade() {
    let fields = "    a: f32[2, 3]\n";
    let body = "        y: f32[2, 3] = silu(missing)\n        z = silu(y)\n        w: f32[3, 2] = silu(z)\n";
    let err = only_error(&train_src(fields, body));
    assert!(is_unknown_name(&err, "missing"), "{err:?}");
}

#[test]
fn check_program_body_names_stay_in_their_body() {
    // Tên gán trong `after update` ở lại env của thân đó; ngoài thân là tên lạ.
    let src = "train T on C {\n    can_fail: true\n    a: f32[2, 3]\n    after update {\n        r = silu(a)\n    }\n    t = silu(r)\n}\n";
    let err = only_error(src);
    assert!(is_unknown_name(&err, "r"), "{err:?}");
}

#[test]
fn check_program_assign_to_declared_field_checks_dtype_and_shape() {
    let fields = "    v: f32[2, 3]\n    a: f32[2, 3]\n    b: f32[3, 2]\n";
    assert_clean(&train_src(fields, "        v = silu(a)\n"));
    assert_only_code(&train_src(fields, "        v = cast(a, bf16)\n"), "U-0201");
    assert_only_code(&train_src(fields, "        v = silu(b)\n"), "U-0203");
}

#[test]
fn check_program_assign_pair_topk_checks_each_target() {
    let fields = "    x: f32[2, 4]\n    v: f32[2, 2]\n    ix: i64[2, 2]\n";
    let body = "        (v, ix) = topk(x, 2)\n";
    assert_clean(&train_src(fields, body));
    let bad_index = "    x: f32[2, 4]\n    v: f32[2, 2]\n    ix: f32[2, 2]\n";
    assert_only_code(&train_src(bad_index, body), "U-0201");
    let bad_values = "    x: f32[2, 4]\n    v: f32[2, 3]\n    ix: i64[2, 2]\n";
    assert_only_code(&train_src(bad_values, body), "U-0203");
    assert_arity(&train_src(fields, "        (v, ix) = topk(x)\n"), 2, 1);
}

#[test]
fn check_program_config_fields_are_not_checked() {
    // memory, can_fail, epochs, batch, optimizer không có kiểu: không kiểm giá trị.
    let src = "train T on C {\n    can_fail: false\n    memory: TrainMemory { budget: 4 GiB }\n    epochs: 1\n    batch: 8\n    optimizer: Adam { lr: 0.0003 }\n}\n";
    assert_clean(src);
}

#[test]
fn check_program_dynamic_dim_is_not_concluded_wrong() {
    // Chiều động seq không đủ dữ liệu để kết luận lệch với 4: không báo.
    let src = "infer T {\n    can_fail: true\n    input x: f32[seq <= 8, 3]\n    sequence s from x {\n        repeat 2 times {\n            y: f32[4, 3] = silu(x)\n        }\n    }\n}\n";
    assert_clean(src);
}

#[test]
fn op_silu_contract() {
    let fields = "    a: f32[2, 3]\n";
    assert_clean(&train_src(fields, "        y: f32[2, 3] = silu(a)\n"));
    assert_only_code(
        &train_src(fields, "        y: f32[3, 2] = silu(a)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 3] = silu(a, a)\n"),
        1,
        2,
    );
}

#[test]
fn op_gelu_contract() {
    let fields = "    a: f32[2, 3]\n";
    assert_clean(&train_src(fields, "        y: f32[2, 3] = gelu(a)\n"));
    assert_only_code(
        &train_src(fields, "        y: f32[3, 2] = gelu(a)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 3] = gelu(a, a)\n"),
        1,
        2,
    );
}

#[test]
fn op_minimum_contract() {
    let fields = "    a: f32[2, 3]\n    b: f32[2, 3]\n";
    assert_clean(&train_src(fields, "        y: f32[2, 3] = minimum(a, b)\n"));
    assert_only_code(
        &train_src(fields, "        y: f32[3, 2] = minimum(a, b)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 3] = minimum(a)\n"),
        2,
        1,
    );
    let mixed = "    a: f32[2, 3]\n    c: bf16[2, 3]\n";
    assert_only_code(&train_src(mixed, "        y = minimum(a, c)\n"), "U-0201");
    let wide = "    a: f32[2, 3]\n    d: f32[2, 4]\n";
    assert_only_code(&train_src(wide, "        y = minimum(a, d)\n"), "U-0203");
}

#[test]
fn op_maximum_contract() {
    let fields = "    a: f32[2, 3]\n    b: f32[2, 3]\n";
    assert_clean(&train_src(fields, "        y: f32[2, 3] = maximum(a, b)\n"));
    assert_only_code(
        &train_src(fields, "        y: f32[3, 2] = maximum(a, b)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 3] = maximum(a)\n"),
        2,
        1,
    );
    let mixed = "    a: f32[2, 3]\n    c: bf16[2, 3]\n";
    assert_only_code(&train_src(mixed, "        y = maximum(a, c)\n"), "U-0201");
    let wide = "    a: f32[2, 3]\n    d: f32[2, 4]\n";
    assert_only_code(&train_src(wide, "        y = maximum(a, d)\n"), "U-0203");
}

#[test]
fn op_softmax_contract() {
    let fields = "    a: f32[2, 3]\n";
    assert_clean(&train_src(fields, "        y: f32[2, 3] = softmax(a)\n"));
    assert_only_code(
        &train_src(fields, "        y: f32[3, 2] = softmax(a)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 3] = softmax(a, a)\n"),
        1,
        2,
    );
}

#[test]
fn op_scale_contract() {
    let fields = "    a: f32[2, 3]\n";
    assert_clean(&train_src(fields, "        y: f32[2, 3] = scale(a, 2.0)\n"));
    assert_only_code(
        &train_src(fields, "        y: f32[3, 2] = scale(a, 2.0)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 3] = scale(a)\n"),
        2,
        1,
    );
}

#[test]
fn op_axpy_contract() {
    let fields = "    a: f32[2, 3]\n    b: f32[2, 3]\n";
    assert_clean(&train_src(
        fields,
        "        y: f32[2, 3] = axpy(a, b, 0.5)\n",
    ));
    assert_only_code(
        &train_src(fields, "        y: f32[3, 2] = axpy(a, b, 0.5)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 3] = axpy(a, b)\n"),
        3,
        2,
    );
    let mixed = "    a: f32[2, 3]\n    c: bf16[2, 3]\n";
    assert_only_code(&train_src(mixed, "        y = axpy(a, c, 0.5)\n"), "U-0201");
    let wide = "    a: f32[2, 3]\n    d: f32[2, 4]\n";
    assert_only_code(&train_src(wide, "        y = axpy(a, d, 0.5)\n"), "U-0203");
}

#[test]
fn op_rmsnorm_contract() {
    // Weight của norm: [D] hoặc [1, D], D là chiều cuối của x.
    let fields = "    a: f32[2, 3]\n    w: f32[3]\n";
    assert_clean(&train_src(
        fields,
        "        y: f32[2, 3] = rmsnorm(a, w, 0.001)\n",
    ));
    let row = "    a: f32[2, 3]\n    w: f32[1, 3]\n";
    assert_clean(&train_src(
        row,
        "        y: f32[2, 3] = rmsnorm(a, w, 0.001)\n",
    ));
    assert_only_code(
        &train_src(fields, "        y: f32[3, 2] = rmsnorm(a, w, 0.001)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 3] = rmsnorm(a, w)\n"),
        3,
        2,
    );
    let mixed = "    a: f32[2, 3]\n    w: bf16[3]\n";
    assert_only_code(
        &train_src(mixed, "        y = rmsnorm(a, w, 0.001)\n"),
        "U-0201",
    );
    let wide = "    a: f32[2, 3]\n    w: f32[4]\n";
    assert_only_code(
        &train_src(wide, "        y = rmsnorm(a, w, 0.001)\n"),
        "U-0203",
    );
}

#[test]
fn op_layernorm_contract() {
    let fields = "    a: f32[2, 3]\n    w: f32[3]\n    b: f32[3]\n";
    assert_clean(&train_src(
        fields,
        "        y: f32[2, 3] = layernorm(a, w, b, 0.001)\n",
    ));
    assert_only_code(
        &train_src(fields, "        y: f32[3, 2] = layernorm(a, w, b, 0.001)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 3] = layernorm(a, w, 0.001)\n"),
        4,
        3,
    );
    let mixed = "    a: f32[2, 3]\n    w: f32[3]\n    b: bf16[3]\n";
    assert_only_code(
        &train_src(mixed, "        y = layernorm(a, w, b, 0.001)\n"),
        "U-0201",
    );
    let wide = "    a: f32[2, 3]\n    w: f32[4]\n    b: f32[3]\n";
    assert_only_code(
        &train_src(wide, "        y = layernorm(a, w, b, 0.001)\n"),
        "U-0203",
    );
}

#[test]
fn op_masked_fill_contract() {
    // Luật dtype và shape của mask không được đặc tả ở đây: chỉ kiểm đầu ra và arity.
    let fields = "    a: f32[2, 3]\n    m: bool[2, 3]\n";
    assert_clean(&train_src(
        fields,
        "        y: f32[2, 3] = masked_fill(a, m, -1.5)\n",
    ));
    assert_only_code(
        &train_src(fields, "        y: f32[3, 2] = masked_fill(a, m, -1.5)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 3] = masked_fill(a, m)\n"),
        3,
        2,
    );
}

#[test]
fn op_rope_contract() {
    let fields = "    a: f32[2, 2]\n    c: f32[1, 1]\n    s: f32[1, 1]\n";
    assert_clean(&train_src(fields, "        y: f32[2, 2] = rope(a, c, s)\n"));
    assert_only_code(
        &train_src(fields, "        y: f32[2, 3] = rope(a, c, s)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 2] = rope(a, c)\n"),
        3,
        2,
    );
    let mixed = "    a: f32[2, 2]\n    c: bf16[1, 1]\n    s: f32[1, 1]\n";
    assert_only_code(&train_src(mixed, "        y = rope(a, c, s)\n"), "U-0201");
    let tall = "    a: f32[2, 2]\n    c: f32[3, 1]\n    s: f32[1, 1]\n";
    assert_only_code(&train_src(tall, "        y = rope(a, c, s)\n"), "U-0203");
}

#[test]
fn op_dense_attention_contract() {
    let fields = "    q: f32[2, 2]\n    k: f32[2, 2]\n    v: f32[2, 2]\n";
    assert_clean(&train_src(
        fields,
        "        y: f32[2, 2] = dense_attention(q, k, v, 0.0, true)\n",
    ));
    assert_only_code(
        &train_src(
            fields,
            "        y: f32[2, 3] = dense_attention(q, k, v, 0.0, true)\n",
        ),
        "U-0203",
    );
    assert_arity(
        &train_src(
            fields,
            "        y: f32[2, 2] = dense_attention(q, k, v, 0.0)\n",
        ),
        5,
        4,
    );
    let mixed = "    q: f32[2, 2]\n    k: f32[2, 2]\n    v: bf16[2, 2]\n";
    assert_only_code(
        &train_src(mixed, "        y = dense_attention(q, k, v, 0.0, true)\n"),
        "U-0201",
    );
    let deep = "    q: f32[2, 2]\n    k: f32[2, 3]\n    v: f32[2, 2]\n";
    assert_only_code(
        &train_src(deep, "        y = dense_attention(q, k, v, 0.0, true)\n"),
        "U-0203",
    );
}

#[test]
fn op_copy_contract() {
    let fields = "    a: f32[2, 3]\n";
    assert_clean(&train_src(fields, "        y: f32[2, 3] = copy(a)\n"));
    assert_only_code(
        &train_src(fields, "        y: f32[3, 2] = copy(a)\n"),
        "U-0203",
    );
    assert_arity(
        &train_src(fields, "        y: f32[2, 3] = copy(a, a)\n"),
        1,
        2,
    );
}

#[test]
fn op_paged_attention_contract() {
    // Đầu ra có shape và dtype của q (f32[2, 4]); luật riêng của bt/ts/cl không kiểm ở đây.
    let fields = "    q: f32[2, 4]\n    bt: i32[1, 2]\n    ts: i32[2, 1]\n    cl: i32[2, 1]\n";
    assert_clean(&train_src(
        fields,
        "        y: f32[2, 4] = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n",
    ));
    assert_only_code(
        &train_src(
            fields,
            "        y: f32[2, 3] = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n",
        ),
        "U-0203",
    );
    assert_only_code(
        &train_src(
            fields,
            "        y: bf16[2, 4] = paged_attention(q, bt, ts, cl, 0, 1, 1, 2)\n",
        ),
        "U-0201",
    );
    assert_arity(
        &train_src(
            fields,
            "        y: f32[2, 4] = paged_attention(q, bt, ts, cl, 0, 1, 1)\n",
        ),
        8,
        7,
    );
}

const PAGED_IDX: &str = "    bt: i32[1, 2]\n    ts: i32[2, 1]\n    tp: i32[2, 1]\n";
const PAGED_CALL: &str = "        paged_kv_write(k, v, bt, ts, tp, 1, 2)\n";

#[test]
fn op_paged_kv_write_contract() {
    // k và v phải cùng dtype và shape (ghi vào cùng một cache).
    let fields = format!("    k: f32[2, 4]\n    v: f32[2, 4]\n{PAGED_IDX}");
    assert_clean(&train_src(&fields, PAGED_CALL));
    assert_arity(
        &train_src(&fields, "        paged_kv_write(k, v, bt, ts, tp, 1)\n"),
        7,
        6,
    );
    let mixed = format!("    k: f32[2, 4]\n    v: bf16[2, 4]\n{PAGED_IDX}");
    assert_only_code(&train_src(&mixed, PAGED_CALL), "U-0201");
    let wide = format!("    k: f32[2, 4]\n    v: f32[2, 3]\n{PAGED_IDX}");
    assert_only_code(&train_src(&wide, PAGED_CALL), "U-0203");
}

#[test]
fn op_backward_contract() {
    let fields = "    a: f32[2, 3]\n    i: i64[2]\n";
    assert_clean(&train_src(
        fields,
        "        l = sum(a)\n        backward(l)\n",
    ));
    // Luật một phần tử của loss nằm ở CLI, không ở typeck: loss nhiều phần tử qua.
    assert_clean(&train_src(fields, "        backward(a)\n"));
    assert_arity(
        &train_src(fields, "        l = sum(a)\n        backward(l, l)\n"),
        1,
        2,
    );
    // Loss phải là số thực. Mã lỗi không được đặc tả: chỉ kiểm là có lỗi.
    assert!(
        !errors_of(&train_src(fields, "        backward(i)\n")).is_empty(),
        "backward trên i64 phải có lỗi"
    );
}

#[test]
fn op_save_checkpoint_contract() {
    assert_clean(&train_src("", "        save_checkpoint(\"w.ckpt\")\n"));
    assert_arity(&train_src("", "        save_checkpoint()\n"), 1, 0);
}

#[test]
fn op_load_checkpoint_contract() {
    assert_clean(&train_src("", "        load_checkpoint(\"w.ckpt\")\n"));
    assert_arity(&train_src("", "        load_checkpoint()\n"), 1, 0);
}

#[test]
fn op_sample_drops_last_dim_and_checks_element_count() {
    // [3, 16] -> [3] i64. i64[3] và i64[3, 1] cùng số phần tử: hợp lệ.
    let fields = "    logits: f32[3, 16]\n";
    assert_clean(&train_src(
        fields,
        "        r: i64[3] = sample(logits, 1.0, 0, 42)\n",
    ));
    assert_clean(&train_src(
        fields,
        "        r: i64[3, 1] = sample(logits, 1.0, 0, 42)\n",
    ));
    assert_only_code(
        &train_src(fields, "        r: i64[4] = sample(logits, 1.0, 0, 42)\n"),
        "U-0203",
    );
    assert_only_code(
        &train_src(fields, "        r: f32[3] = sample(logits, 1.0, 0, 42)\n"),
        "U-0201",
    );
    assert_arity(
        &train_src(fields, "        r: i64[3] = sample(logits, 1.0, 0)\n"),
        4,
        3,
    );
}

/// `y` không khai kiểu mà đã là vô hướng i64 (từ `argmax`) giữ hạng đó khi gán lại
/// bằng `sample` một phần tử: `embedding(y, w)` cho `[D]`, không phải `[1, D]`.
#[test]
fn one_element_sample_over_a_scalar_name_keeps_the_scalar_rank() {
    let fields = "        row: f32[1, 4]\n        two: f32[2, 4]\n        w: f32[4, 2]\n        v: f32[2, 4]\n";
    let over = "        y = argmax(row)\n        y = sample(row, 1.0, 0, 42)\n        z = embedding(y, w)\n";
    assert_clean(&train_src(fields, over));
    let matmul = format!("{over}        o = z @ v\n");
    assert_only_code(&train_src(fields, &matmul), "U-0203");
    // Đối chứng: tên mới, và `sample` nhiều hàng, nhận hạng của `sample`.
    let fresh = matmul.replace("        y = argmax(row)\n", "");
    assert_clean(&train_src(fields, &fresh));
    let rows = matmul.replace("sample(row", "sample(two");
    assert_clean(&train_src(fields, &rows));
}

/// Chiều ngược lại: `argmax` gán lại tên đang là i64 một phần tử giữ hạng của tên,
/// nên `embedding(y, w)` cho `[1, D]` và `@` nhận được; field khai kiểu thì không nới.
#[test]
fn argmax_over_a_one_element_name_keeps_its_rank() {
    let fields = "        row: f32[1, 4]\n        two: f32[2, 4]\n        w: f32[4, 2]\n        v: f32[2, 4]\n";
    let over = "        y = sample(row, 1.0, 0, 42)\n        y = argmax(row)\n        z = embedding(y, w)\n        o = z @ v\n";
    assert_clean(&train_src(fields, over));
    // Đối chứng: tên mới, tên hai phần tử và tên khác dtype nhận vô hướng của `argmax`.
    let fresh = over.replace("        y = sample(row, 1.0, 0, 42)\n", "");
    assert_only_code(&train_src(fields, &fresh), "U-0203");
    let rows = over.replace("sample(row", "sample(two");
    assert_only_code(&train_src(fields, &rows), "U-0203");
    let float = over.replace("sample(row, 1.0, 0, 42)", "sum(row)");
    assert_only_code(&train_src(fields, &float), "U-0203");
    let typed = format!("{fields}        y: i64[1]\n");
    let assign = "        y = argmax(row)\n";
    assert_only_code(&train_src(&typed, assign), "U-0203");
}

#[test]
fn op_sample_from_1d_and_single_row_gives_scalar() {
    let vec_fields = "    v: f32[5]\n";
    assert_clean(&train_src(
        vec_fields,
        "        r: i64[] = sample(v, 1.0, 0, 42)\n",
    ));
    // [1, 3] -> [1] i64, khớp i64[] vì cùng một phần tử.
    let row_fields = "    row: f32[1, 3]\n";
    assert_clean(&train_src(
        row_fields,
        "        r: i64[] = sample(row, 1.0, 0, 42)\n",
    ));
}

#[test]
fn op_last_dim_ops_reject_scalar_input() {
    // Softmax, topk, sample nhận ndim >= 1: scalar bị từ chối.
    let fields = "    s: f32[]\n    v: f32[1]\n    ix: i64[1]\n";
    assert!(!errors_of(&train_src(fields, "        y = softmax(s)\n")).is_empty());
    assert!(!errors_of(&train_src(fields, "        (v, ix) = topk(s, 2)\n")).is_empty());
    assert!(!errors_of(&train_src(fields, "        r = sample(s, 1.0, 0, 42)\n")).is_empty());
}

#[test]
fn op_embedding_keeps_index_shape_plus_dim() {
    // Giữ: idx.shape + [D], kể cả idx hai chiều.
    let fields = "    idx: i64[2, 3]\n    w: f32[10, 4]\n";
    assert_clean(&train_src(
        fields,
        "        e: f32[2, 3, 4] = embedding(idx, w)\n",
    ));
    assert_only_code(
        &train_src(fields, "        e: f32[2, 4] = embedding(idx, w)\n"),
        "U-0203",
    );
}

#[test]
fn op_port_append_checks_the_kept_value_dtype() {
    let ok = "infer T {\n    can_fail: true\n    output tokens: i64[gen <= 8]\n    tok: i64[]\n    tokens.append(keep tok)\n}\n";
    assert_clean(ok);
    let bad = "infer T {\n    can_fail: true\n    output tokens: i64[gen <= 8]\n    f: f32[]\n    tokens.append(keep f)\n}\n";
    assert_only_code(bad, "U-0201");
}

#[test]
fn fixture_train_tinylm_reports_unknown_min() {
    // Thân `after update` gọi `min(...)`: typeck chưa có luật cho tên này (U-0205).
    let errors = errors_of(include_str!("../../../tests/fixtures/mll/train_tinylm.mll"));
    assert!(
        errors
            .iter()
            .any(|e| is_unknown_name(e, "min") && code_of(e) == "U-0205"),
        "fixture train phải báo min chưa biết: {errors:?}"
    );
}

#[test]
fn fixture_infer_tinylm_reports_unknown_next_token() {
    // Callee dạng member `TinyLM.next_token` không có luật typeck (U-0205).
    let errors = errors_of(include_str!("../../../tests/fixtures/mll/infer_tinylm.mll"));
    let hit = errors.iter().any(|e| {
        matches!(&e.kind, TypeErrorKind::UnknownName { name } if name.contains("next_token"))
            && code_of(e) == "U-0205"
    });
    assert!(
        hit,
        "fixture infer phải báo next_token chưa biết: {errors:?}"
    );
}

// ---------------------------------------------------------------------------
// Danh sách tên của save/load_checkpoint, cấu hình
// optimizer và epochs. Đối số từ thứ hai là tên tensor; tên lạ là U-0205.
// ---------------------------------------------------------------------------

#[test]
fn ckpt_name_list_of_declared_tensors_typechecks_clean() {
    let fields = "    w1: f32[2, 2]\n    w2: f32[2, 2]\n";
    assert_clean(&train_src(
        fields,
        "        save_checkpoint(\"p.ckpt\", w1, w2)\n",
    ));
    assert_clean(&train_src(
        fields,
        "        load_checkpoint(\"p.ckpt\", w1, w2)\n",
    ));
}

#[test]
fn ckpt_name_list_non_name_argument_is_an_error() {
    // Mã không được đặc tả ở đây: chỉ kiểm là có lỗi.
    let fields = "    w1: f32[2, 2]\n";
    let save = train_src(fields, "        save_checkpoint(\"p.ckpt\", 3)\n");
    assert!(
        !errors_of(&save).is_empty(),
        "số không phải tên phải có lỗi"
    );
    let load = train_src(fields, "        load_checkpoint(\"p.ckpt\", \"w1\")\n");
    assert!(
        !errors_of(&load).is_empty(),
        "chuỗi không phải tên phải có lỗi"
    );
}

#[test]
fn ckpt_name_list_unknown_name_is_u0205() {
    let fields = "    w1: f32[2, 2]\n";
    for call in [
        "        save_checkpoint(\"p.ckpt\", w1, zz)\n",
        "        load_checkpoint(\"p.ckpt\", zz)\n",
    ] {
        let err = only_error(&train_src(fields, call));
        assert!(is_unknown_name(&err, "zz"), "{err:?}");
        assert_eq!(code_of(&err), "U-0205", "{err:?}");
    }
}

#[test]
fn ckpt_load_named_option_is_rejected_direct_ast() {
    // Parser nguồn hiện chỉ sinh `ExprKind::Named` cho save_checkpoint, nên
    // dựng AST trực tiếp để khóa hợp đồng typeck: load_checkpoint không
    // nhận đối số có tên nào (kể cả `every`), U-0206; save_checkpoint cùng
    // cấu trúc thì sạch.
    let checkpoint_ast = |callee: &str, option: &str| {
        let call = Expr {
            kind: ExprKind::Call {
                callee: Box::new(nm(callee)),
                args: vec![
                    ex(ExprKind::Str("p.ckpt".to_string())),
                    ex(ExprKind::Named {
                        name: Ident {
                            name: option.to_string(),
                            span: Z,
                        },
                        value: Box::new(ex(ExprKind::Int(5))),
                    }),
                ],
            },
            span: Z,
        };
        Program {
            items: vec![Item::Infer(InferDecl {
                model: Ident {
                    name: "M".to_string(),
                    span: Z,
                },
                body: vec![Stmt::Expr(call)],
                span: Z,
            })],
        }
    };
    for option in ["every", "other"] {
        let errors = check_program(&checkpoint_ast("load_checkpoint", option));
        assert_eq!(errors.len(), 1, "{option}: {errors:?}");
        assert_eq!(code_of(&errors[0]), "U-0206", "{option}: {errors:?}");
        assert!(
            matches!(errors[0].kind, TypeErrorKind::CheckpointOption { .. }),
            "{option}: {errors:?}"
        );
    }
    let errors = check_program(&checkpoint_ast("save_checkpoint", "every"));
    assert!(
        errors.is_empty(),
        "save_checkpoint every phải sạch: {errors:?}"
    );
}

// ---------------------------------------------------------------------------
// s.last là i64[1] trong thân sequence; append kiểm số
// phần tử và dtype. Mỗi lỗi có ca đúng đi cặp, chỉ khác đúng một chỗ.
// ---------------------------------------------------------------------------

/// Chương trình decode tối thiểu: `wte` f32[8, d], `w_out` f32[w_rows, 8]; `body` là các
/// câu trong `repeat 8 times` (thụt lề 12 cột, mỗi câu một dòng, có ký tự dòng mới).
fn decode_src(d: u32, w_rows: u32, body: &str) -> String {
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, {d}]\n    w_out: f32[{w_rows}, 8]\n    sequence s from prompt {{\n        repeat 8 times {{\n{body}        }}\n    }}\n}}\n"
    )
}

/// Thân greedy đúng: embedding của s.last, nhân w_out, argmax, append.
const GREEDY_BODY: &str = "            x = embedding(s.last, wte)\n            logits = x @ w_out\n            next = argmax(logits)\n            tokens.append(keep next)\n";

/// `lg` f32[rows, 8], `next = sample(lg, 1.0, 0, 42)` rồi append: rows = 1 cho `next` một
/// phần tử, rows = 2 cho `next` hai phần tử.
fn sample_rows_src(rows: u32) -> String {
    format!(
        "infer M {{\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    lg: f32[{rows}, 8]\n    sequence s from prompt {{\n        repeat 2 times {{\n            next = sample(lg, 1.0, 0, 42)\n            tokens.append(keep next)\n        }}\n    }}\n}}\n"
    )
}

#[test]
fn s_last_is_readable_in_sequence_body_of_infer() {
    assert_clean(&decode_src(4, 4, GREEDY_BODY));
}

#[test]
fn s_last_outside_sequence_is_unknown_name_u0205() {
    let outside = "infer M {\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    wte: f32[8, 4]\n    x = embedding(s.last, wte)\n}\n";
    assert_only_code(outside, "U-0205");
    // Đối chứng: cùng câu đặt trong thân sequence thì sạch.
    assert_clean(&decode_src(
        4,
        4,
        "            x = embedding(s.last, wte)\n",
    ));
}

#[test]
fn s_last_after_sequence_block_is_unknown_name_u0205() {
    let after = "infer M {\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, 4]\n    sequence s from prompt {\n        repeat 2 times {\n            x = embedding(s.last, wte)\n        }\n    }\n    y = embedding(s.last, wte)\n}\n";
    assert_only_code(after, "U-0205");
    let inside = "infer M {\n    can_fail: true\n    input prompt: i64[seq <= 512]\n    output tokens: i64[gen <= 64]\n    wte: f32[8, 4]\n    sequence s from prompt {\n        repeat 2 times {\n            x = embedding(s.last, wte)\n            y = embedding(s.last, wte)\n        }\n    }\n}\n";
    assert_clean(inside);
}

#[test]
fn s_last_on_a_tensor_name_is_unknown_name_u0205() {
    let src = "infer M {\n    can_fail: true\n    s: f32[1]\n    wte: f32[8, 4]\n    x = embedding(s.last, wte)\n}\n";
    assert_only_code(src, "U-0205");
}

#[test]
fn append_of_two_element_i64_is_u0203_and_one_element_is_clean() {
    assert_clean(&sample_rows_src(1));
    assert_only_code(&sample_rows_src(2), "U-0203");
}

#[test]
fn append_of_one_element_f32_is_u0201_and_its_i64_twin_is_clean() {
    let f32_append = "            x = embedding(s.last, wte)\n            tokens.append(keep x)\n";
    assert_only_code(&decode_src(1, 1, f32_append), "U-0201");
    let i64_append = "            x = embedding(s.last, wte)\n            next = argmax(x)\n            tokens.append(keep next)\n";
    assert_clean(&decode_src(1, 1, i64_append));
}

#[test]
fn matmul_of_s_last_row_needs_w_out_rows_equal_to_d() {
    // x = embedding(s.last, wte) là [1, D]: w_out có D hàng thì sạch, khác D thì lỗi.
    assert_clean(&decode_src(4, 4, GREEDY_BODY));
    let bad = decode_src(4, 5, GREEDY_BODY);
    assert!(
        !errors_of(&bad).is_empty(),
        "w_out 5 hàng với x [1, 4] phải lỗi"
    );
}

#[test]
fn sample_top_k_one_inside_sequence_typechecks_clean() {
    let body = "            x = embedding(s.last, wte)\n            logits = x @ w_out\n            next = sample(logits, 1.0, 1, 42)\n            tokens.append(keep next)\n";
    assert_clean(&decode_src(4, 4, body));
}

#[test]
fn optimizer_epochs_and_backward_typecheck_clean() {
    let src = "train T on C {\n    can_fail: true\n    memory: TrainMemory {\n        budget: 1 GiB\n    }\n    optimizer: AdamW {\n        lr: 0.5\n        weight_decay: 0.0\n    }\n    epochs: 3\n    w1: f32[2, 2]\n    y = scale(w1, 2.0)\n    l = sum(y)\n    backward(l)\n}\n";
    assert_clean(src);
}

// ---------------------------------------------------------------------------
// Thông điệp lỗi: đích cast không phải tên dtype; literal nguyên ngoài miền i64.
// Thông điệp lấy qua `diagnostic().render()`, mã qua `diagnostic().code()`.
// ---------------------------------------------------------------------------

// Đích cast là chuỗi "f16": U-0205, thông điệp nói rõ đích phải là tên dtype.
#[test]
fn l2_cast_string_target_is_u0205_with_dtype_name_message() {
    let env = env_with_fixtures();
    let e = call(
        "cast",
        vec![nm("x_f32"), ex(ExprKind::Str("f16".to_string()))],
    );
    let err = infer_expr(&env, &e).expect_err("cast(a, \"f16\") phải lỗi");
    assert_eq!(err.diagnostic().code().to_string(), "U-0205");
    let msg = err.diagnostic().render();
    assert!(
        msg.contains("cast target must be a dtype name"),
        "thông điệp = {msg:?}"
    );
    assert!(!msg.contains("unknown name"), "thông điệp = {msg:?}");
}

// Đích cast là tên chưa biết `foo`: thông điệp vẫn là unknown name.
#[test]
fn l2_cast_unknown_name_target_keeps_unknown_name_message() {
    let env = env_with_fixtures();
    let e = call("cast", vec![nm("x_f32"), nm("foo")]);
    let err = infer_expr(&env, &e).expect_err("cast(a, foo) phải lỗi");
    assert_eq!(err.diagnostic().code().to_string(), "U-0205");
    let msg = err.diagnostic().render();
    assert!(msg.contains("unknown name `foo`"), "thông điệp = {msg:?}");
}

// Literal 18446744073709551615 vào i64: U-0204, thông điệp chứa đúng các chữ số.
#[test]
fn l2_i64_literal_above_i64_max_is_u0204_with_digits_in_message() {
    let env = env_with_fixtures();
    let e = bin(
        BinOp::Add,
        nm("idx_i64"),
        ex(ExprKind::Int(18446744073709551615)),
    );
    let err = infer_expr(&env, &e).expect_err("literal ngoài miền i64 phải lỗi");
    assert_eq!(err.diagnostic().code().to_string(), "U-0204");
    let msg = err.diagnostic().render();
    assert!(msg.contains("18446744073709551615"), "thông điệp = {msg:?}");
}

// Literal -9223372036854775809 vào i64: U-0204, thông điệp chứa đúng các chữ số.
#[test]
fn l2_i64_literal_below_i64_min_is_u0204_with_digits_in_message() {
    let env = env_with_fixtures();
    let e = bin(
        BinOp::Add,
        nm("idx_i64"),
        ex(ExprKind::Neg(Box::new(ex(ExprKind::Int(
            9223372036854775809,
        ))))),
    );
    let err = infer_expr(&env, &e).expect_err("literal âm ngoài miền i64 phải lỗi");
    assert_eq!(err.diagnostic().code().to_string(), "U-0204");
    let msg = err.diagnostic().render();
    assert!(msg.contains("9223372036854775809"), "thông điệp = {msg:?}");
}

/// Tensor khai hai lần ở đỉnh khối: chỉ một lỗi, ở lần khai thứ hai, kể cả khi
/// một câu đứng trước dùng tên đó với shape của lần khai kia.
#[test]
fn tensor_declared_twice_is_reported_at_the_second_declaration() {
    for (src, line) in [
        (
            "train M on C {\n    can_fail: true\n    a: f32[2, 2]\n    a: f32[2, 3]\n    b: f32[2, 2]\n    y = a + b\n}\n",
            4,
        ),
        (
            "train M on C {\n    can_fail: true\n    a: f32[2, 2]\n    b: f32[2, 2]\n    y = a + b\n    a: f32[2, 3]\n}\n",
            6,
        ),
        (
            "infer M {\n    can_fail: true\n    input a: i64[seq <= 4]\n    a: f32[2, 2]\n}\n",
            4,
        ),
    ] {
        let errors = check_program(&parse(src).expect("parse"));
        assert_eq!(errors.len(), 1, "{src}\n{errors:?}");
        assert_eq!(errors[0].span.line, line, "{src}");
        let text = errors[0].diagnostic().render();
        assert!(text.starts_with("U-0206"), "{text}");
        assert!(text.contains("`a` is declared more than once"), "{text}");
    }
}

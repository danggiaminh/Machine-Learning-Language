//! Cổng kiểm chương trình trước khi hạ: vùng nhớ (`regions`), khai báo cấu
//! hình (`schema`) và kiểu (`typeck`).
//!
//! Khởi tạo trọng số: field tensor ở đỉnh khối `train` có
//! initializer là lời gọi `normal`/`uniform`/`zeros`/`ones`
//! (`schema::weight_init_callee`) là tham số như field không initializer. Đối
//! số của chúng kiểm ở `schema::check_weight_inits` (U-0206, xếp cùng lỗi
//! schema); kiểm vùng nhớ chạy trên bản chương trình đã bỏ các initializer
//! đó, nên field vẫn là ô `Weights` (không phải biến session người dùng).
//! Typeck không kiểm initializer ở đỉnh khối. Initializer khác giữ nguyên.

use crate::ast::{Item, Program, Stmt};
use crate::diag::Diagnostic;
use crate::lexer::Span;
use crate::regions::check_program_regions;
use crate::schema;
use crate::typeck;

fn position(span: &Span) -> (u32, u32) {
    (span.line, span.col)
}

/// Bản chương trình đã bỏ initializer khởi tạo trọng số ở đỉnh các khối
/// `train`; `None` khi không có initializer nào như vậy.
fn without_weight_inits(program: &Program) -> Option<Program> {
    let is_init = |stmt: &Stmt| {
        matches!(stmt, Stmt::Field(f) if f.ty.is_some()
            && f.value.as_ref().and_then(schema::weight_init_callee).is_some())
    };
    let any = program
        .items
        .iter()
        .any(|item| matches!(item, Item::Train(t) if t.body.iter().any(is_init)));
    if !any {
        return None;
    }
    let mut stripped = program.clone();
    for item in &mut stripped.items {
        let Item::Train(train) = item else { continue };
        for stmt in &mut train.body {
            if is_init(&*stmt)
                && let Stmt::Field(field) = stmt
            {
                field.value = None;
            }
        }
    }
    Some(stripped)
}

/// Chạy `check_program_regions`, `schema::resolve` và `typeck::check_program`,
/// trả lỗi đứng đầu theo span; cùng vị trí thì lỗi vùng nhớ trước, rồi lỗi
/// schema, rồi lỗi kiểu. `Diagnostic` trả về là diagnostic của chính lỗi
/// nguồn nên giữ mã U và span.
pub fn check_program(program: &Program) -> Result<(), Diagnostic> {
    let stripped = without_weight_inits(program);
    let region = check_program_regions(stripped.as_ref().unwrap_or(program))
        .into_iter()
        .min_by_key(|e| position(&e.span))
        .map(|e| (position(&e.span), e.diagnostic()));
    let schema = schema::resolve(program)
        .and_then(|_| schema::check_weight_inits(program))
        .and_then(|_| schema::check_kv_caches(program))
        .err()
        .map(|e| (position(&e.span), e.diagnostic()));
    let types = typeck::check_program(program)
        .into_iter()
        .min_by_key(|e| position(&e.span))
        .map(|e| (position(&e.span), e.diagnostic()));
    // `min_by_key` giữ phần tử đầu khi hòa, nên thứ tự mảng là thứ tự ưu tiên.
    match [region, schema, types]
        .into_iter()
        .flatten()
        .min_by_key(|(pos, _)| *pos)
    {
        Some((_, d)) => Err(d),
        None => Ok(()),
    }
}

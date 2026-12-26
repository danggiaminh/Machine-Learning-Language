//! Prelude chuẩn: khai báo cấu hình của spec core và stdlib, nhúng
//! vào bản dựng bằng `include_str!` và parse một lần.
//!
//! Nguồn: `stdlib/core/memory.mll` (enum `OverBudget`, `Admission`,
//! `PagedFull`; memory `TrainMemory`, `InferMemory`) và
//! `stdlib/optimizer/adam.mll` (optimizer `Adam`, `AdamW`). Mỗi file được
//! parse riêng nên span trỏ vào dòng của chính file đó; các item nối theo thứ
//! tự trên. Prelude không parse được là lỗi của bản dựng (một test bắt nó).

use std::sync::OnceLock;

use crate::ast::Program;
use crate::parser::parse;

/// Nguồn `stdlib/core/memory.mll`.
pub const CORE_MEMORY_SRC: &str = include_str!("../../../stdlib/core/memory.mll");

/// Nguồn `stdlib/optimizer/adam.mll`.
pub const OPTIMIZER_ADAM_SRC: &str = include_str!("../../../stdlib/optimizer/adam.mll");

/// Chương trình prelude, parse ở lần gọi đầu và dùng chung sau đó.
pub fn prelude() -> &'static Program {
    static PRELUDE: OnceLock<Program> = OnceLock::new();
    PRELUDE.get_or_init(|| {
        let mut items = Vec::new();
        for (path, src) in [
            ("stdlib/core/memory.mll", CORE_MEMORY_SRC),
            ("stdlib/optimizer/adam.mll", OPTIMIZER_ADAM_SRC),
        ] {
            match parse(src) {
                Ok(program) => items.extend(program.items),
                Err(e) => panic!("stdlib prelude {path} does not parse: {e:?}"),
            }
        }
        Program { items }
    })
}

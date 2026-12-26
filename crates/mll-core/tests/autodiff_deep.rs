//! Test hồi quy #13: `build_backward` không đệ quy theo độ sâu của graph.
//!
//! Nằm trong file riêng vì trên mã lỗi, chuỗi dài làm tràn stack của thread
//! test và hạ cả binary test. Chỉ dùng API công khai của `mll_core::autodiff`.

use mll_core::autodiff::{ForwardOp, Graph, build_backward};

/// Số op đơn ngôi nối tiếp; đủ sâu để đệ quy theo độ sâu tràn stack 512 KiB.
const CHAIN_LEN: usize = 50_000;

/// Dựng `silu(silu(...silu(x)))` với `CHAIN_LEN` op rồi gọi `build_backward`.
/// Toàn bộ graph được tạo và hủy trong thread chạy hàm này.
fn build_long_silu_chain_backward() -> Result<(), String> {
    let mut g = Graph::new();
    let mut cur = g.leaf();
    for _ in 0..CHAIN_LEN {
        cur = g.push(ForwardOp::Silu { x: cur });
    }
    build_backward(&g, cur)
        .map(|_| ())
        .map_err(|e| format!("{e:?}"))
}

// #13: chuỗi 50.000 op đơn ngôi không được làm tràn stack; build_backward phải trả Ok.
#[test]
fn build_backward_long_unary_chain_fits_512_kib_stack() {
    let handle = std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(build_long_silu_chain_backward)
        .expect("tạo thread stack 512 KiB");
    let inner = handle
        .join()
        .expect("thread không được tràn stack hay panic");
    inner.expect("build_backward chuỗi 50.000 op phải Ok");
}

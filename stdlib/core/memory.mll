// Spec core: cấu hình bộ nhớ. Đây là nơi duy nhất
// đặt mặc định cho cấu hình bộ nhớ; field không có `=` là bắt buộc.

enum OverBudget {
    fail                                       // báo R-0110 lúc biên dịch; không sinh chương trình
}

enum Admission {
    reserve_max                                // giữ chỗ đủ trang cho độ dài tối đa của sequence ngay khi nhận
    on_demand                                  // chỉ cấp trang khi cần; có thể hết trang giữa chừng
}

enum PagedFull {
    fail_sequence                              // chỉ dừng sequence không xin được trang, báo R-0121
}

memory TrainMemory {
    budget: bytes                              // bắt buộc; không có mặc định
    on_over_budget: OverBudget = OverBudget.fail
    alignment: bytes = 256 B                   // căn lề mọi tensor theo 256 byte
    debug_poison: bool = false                 // true: ghi NaN vào vùng step sau mỗi bước, chỉ để debug
    loss_scale: f32 = 1.0                      // thang nhân seed của backward
    autocast: str = "off"                      // "off", "bf16" hoặc "f16"
}

memory InferMemory {
    budget: bytes                              // bắt buộc: tổng mọi vùng
    paged_budget: bytes                        // bắt buộc: phần dành cho trang, nằm trong budget
    max_sequences: u32                         // bắt buộc: số request chạy cùng lúc
    page_tokens: u32 = 16                      // số token mỗi trang
    admission: Admission = Admission.reserve_max
    on_paged_full: PagedFull = PagedFull.fail_sequence
    on_over_budget: OverBudget = OverBudget.fail
    alignment: bytes = 256 B
    debug_poison: bool = false                 // true: ghi NaN vào trang khi trả về
}

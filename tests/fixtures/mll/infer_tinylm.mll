infer TinyLM {
    input prompt: i64[seq <= 512]              // Đề xuất: chiều động có cận trên; dài hơn báo D-0401
    output tokens: i64[gen <= 1536]            // Đề xuất: sức chứa 1,536; append quá báo U-0304
    memory: InferMemory {
        budget: 768 MiB
        paged_budget: 512 MiB                  // 1,024 trang × 512 KiB
        max_sequences: 8
    }                                          // page_tokens, admission, on_paged_full: lấy mặc định ở 2.4
    can_fail: true

    sequence s from prompt {                   // Đề xuất: vào khối thì admit rồi prefill; ra khối thì release
        repeat 1536 times {                    // Đề xuất: vòng lặp có cận cố định
            next: i64[] = TinyLM.next_token(s) // Đề xuất: decode một token; next ở vùng step; K, V mới ghi vào trang của s
            tokens.append(keep next)           // keep chép 8 byte từ step sang request
            stop when next == TinyLM.eos       // Đề xuất: thoát vòng lặp, vẫn đi qua release
        }
    }                                          // release chạy ở đây với mọi lối ra, kể cả khi có lỗi
}

train TinyLM on Corpus {
    optimizer: Adam { lr: 0.0003 }             // on_oom không ghi: lấy OomPolicy.fail của stdlib
    epochs: 1
    batch: 8
    memory: TrainMemory { budget: 4 GiB }      // các trường khác lấy mặc định ở spec core (2.4)
    can_fail: true                             // bắt buộc vì khối này giữ bộ nhớ (I-12)

    best_loss: f32[] = 1000.0                  // Đề xuất: f32[] là tensor 0 chiều; biến này ở vùng session
    after update {                             // Đề xuất: chạy sau pha update của mỗi bước
        best_loss = keep min(best_loss, step.loss)   // Đề xuất: step.loss là loss của bước hiện tại; min(...) nằm ở vùng step; keep chép 4 byte về session
    }
}

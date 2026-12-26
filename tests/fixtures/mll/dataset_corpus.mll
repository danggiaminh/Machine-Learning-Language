dataset Corpus {
    source: "data/corpus/train.tok"            // Đề xuất: file token id đã tách sẵn
    format: "tok"                              // Đề xuất
    input: i64[seq <= 512]                     // Đề xuất: chiều động có cận trên; mẫu dài hơn 512 báo D-0401, không cắt ngầm
    target: i64[seq <= 512]                    // token đích, cùng độ dài với input
}

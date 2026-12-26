// Stdlib: optimizer Adam và AdamW. Mỗi tham số có một m và
// một v cùng shape, cùng dtype; hai optimizer chỉ khác mặc định weight_decay.

optimizer Adam {
    lr: f32 = 0.001
    beta1: f32 = 0.9
    beta2: f32 = 0.999
    eps: f32 = 0.00000001
    weight_decay: f32 = 0.0
    state m: like param = 0.0
    state v: like param = 0.0
}

optimizer AdamW {
    lr: f32 = 0.001
    beta1: f32 = 0.9
    beta2: f32 = 0.999
    eps: f32 = 0.00000001
    weight_decay: f32 = 0.01
    state m: like param = 0.0
    state v: like param = 0.0
}

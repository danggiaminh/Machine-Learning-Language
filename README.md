# mll — Machine Learning Language

mll là ngôn ngữ dành cho huấn luyện và suy luận mô hình. Compiler viết bằng Rust. Kernel viết bằng C theo kiểu destination-passing: kernel không cấp phát bộ nhớ, và kiểm tham số trước khi ghi byte đầu tiên.

Dự án đang trong giai đoạn phát triển.

## Ví dụ

Cần cài OpenBLAS theo mục [Cài đặt](#cài-đặt) trước khi chạy.

Lưu đoạn sau thành `chain.mll`:

```mll
train Chain on Corpus {
    can_fail: true
    a: f32[2, 2]
    b: f32[2, 2]
    t1 = a @ b
    t2 = t1 @ b
}
```

Chạy:

```sh
cargo run --bin mll -- run chain.mll
```

Với `a = b = [[1, 2], [3, 4]]` (các giá trị mà driver tự điền), kết quả là:

```
t1 = a @ b: [7.0 10.0; 15.0 22.0]
t2 = t1 @ b: [37.0 54.0; 81.0 118.0]
```

Khi tensor đầu vào chưa có giá trị, driver tự điền dữ liệu mẫu và in cảnh báo ra stderr. Để dùng giá trị thật, nạp chúng bằng `load_checkpoint`.

## Ngôn ngữ, ngắn gọn

- Mọi khối `train` và `infer` phải có `can_fail: true`.
- `@` là nhân ma trận. `*` luôn là nhân từng phần tử. `+`, `-`, `*`, `/` broadcast theo quy tắc NumPy.
- Khối `train` có thể khai báo `optimizer: AdamW { lr: ... }` (hoặc `Adam`) và `epochs: N`.
- Trong khối `train`, khai dữ liệu bằng `input x: f32[...]`. Optimizer cập nhật mọi tensor số thực khác nhận gradient, kể cả tensor nạp từ checkpoint.
- Số thực viết `0.0003` hoặc `3e-4`.
- Mỗi tensor, cổng, dataset và field chỉ khai một lần trong khối của nó. Gán lại tên bằng `=` thì được.
- Khối `infer` không được gọi `backward` hay `save_checkpoint`.
- `save_checkpoint("file", w)` và `load_checkpoint("file", w)` ghi và đọc tensor theo tên. Mỗi chương trình một lệnh lưu và một lệnh nạp.
- `save_checkpoint("file", w, every: 100)` lưu thêm sau mỗi 100 bước huấn luyện, đè lên cùng một file.
- Khi chạy, mll đưa số dưới chuẩn về 0 (FTZ/DAZ của x86) trên mọi luồng, cho cả `ref` và `fast`: kết quả hay toán hạng có |x| < 2⁻¹²⁶ (f32), 2⁻¹⁰²² (f64) được tính là 0. Nhờ vậy huấn luyện dài không chậm đi vì số dưới chuẩn, nhưng kết quả có thể khác bit với bản chưa bật. Hằng viết trong mã nguồn vẫn được đọc đúng; giá trị nạp từ checkpoint và chỉ được chép lại thì giữ nguyên bit.

### Hàm có sẵn

| Nhóm | Hàm |
|---|---|
| Kích hoạt | `relu(x)`, `silu(x)`, `gelu(x)`, `softmax(x)` |
| Từng phần tử | `minimum(a, b)`, `maximum(a, b)`, `scale(x, 0.5)`, `masked_fill(x, mask, 0.0)`, `copy(x)`, `cast(x, f32)`, `t = axpy(t, b, 0.5)` (cộng `0.5 * b` vào `t`) |
| Rút gọn | `sum(x)`, `mean(x)`, `max(x)`, `argmax(x)` |
| Mạng nơ-ron | `embedding(idx, w)`, `cross_entropy(logits, target)`, `rmsnorm(x, w, 0.00001)`, `layernorm(x, w, b, 0.00001)`, `rope(x, cos, sin, heads)`, `dense_attention(q, k, v, scale, causal)` |
| Lấy mẫu | `sample(logits, temperature, top_k, seed)`, `(v, i) = topk(x, k)` |

Đối số của hàm là tên tensor hoặc hằng số; biểu thức thì gán vào một tên ở dòng riêng trước. Đi ngược (`backward`) chưa qua được `topk`, `axpy` và attention dùng cache (báo `N-0042`); `argmax`, `sample`, `==`, `<` không có đạo hàm. `backward(l)` đòi `l` do một phép tính sinh ra; gọi trên đầu vào, tham số hay hằng thì báo `N-0042`.

Tên chưa khai kiểu đang giữ một phần tử `i64` mà được gán lại bằng `argmax` hay `sample` thì giữ shape đang có: sau `y = argmax(x)`, `y = sample(x, ...)` vẫn là vô hướng; sau `y = sample(x, ...)`, `y = argmax(x)` vẫn là vector `[1]`.

## Huấn luyện

Hồi quy tuyến tính `t = x @ w`, đáp số là `w = [2, -1]`. Tạo dữ liệu:

```bash
# x = [1 2; -1 0.5; 0.25 -2; 3 1], t = [0; -2.5; 2.5; 5]
{
  printf 'MLLCKP01\x01\0\0\0\x02\0\0\0'
  printf '\x01\0x\x02\0\0\0\x02\0\0\0\x04\0\0\0\0\0\0\0\x02\0\0\0\0\0\0\0\x20\0\0\0\0\0\0\0'
  printf '\0\0\x80\x3f\0\0\0\x40\0\0\x80\xbf\0\0\0\x3f\0\0\x80\x3e\0\0\0\xc0\0\0\x40\x40\0\0\x80\x3f'
  printf '\x01\0t\x02\0\0\0\x02\0\0\0\x04\0\0\0\0\0\0\0\x01\0\0\0\0\0\0\0\x10\0\0\0\0\0\0\0'
  printf '\0\0\0\0\0\0\x20\xc0\0\0\x20\x40\0\0\xa0\x40'
} > data.ckpt
```

Lưu thành `fit.mll`:

```mll
train Fit on Corpus {
    can_fail: true
    optimizer: AdamW { lr: 0.05, weight_decay: 0.0 }
    epochs: 600
    input x: f32[4, 2]
    input t: f32[4, 1]
    w: f32[2, 1] = zeros()
    load_checkpoint("data.ckpt", x, t)
    y = x @ w
    e = y - t
    s = e * e
    l = mean(s)
    backward(l)
    save_checkpoint("fit.ckpt", w)
}
```

```sh
cargo run --bin mll -- run fit.mll
```

Dòng `trained parameters: w` trên stderr liệt kê đúng những tensor mà optimizer sẽ sửa. Thấy tên dữ liệu ở đó nghĩa là thiếu từ `input`: loss vẫn giảm, nhưng do optimizer sửa dữ liệu, còn `w` học ra sai. mll in thêm cảnh báo khi một tensor nạp từ checkpoint bị huấn luyện mà không có giá trị đầu trong nguồn. Muốn tắt cảnh báo cho tham số thật thì viết giá trị đầu như `= zeros()`; `load_checkpoint` vẫn ghi đè nó. Các dòng `step k: loss = ...` hiện ngay trong lúc chạy, và `param w: [2.0; -1.0]` ở cuối là kết quả. Đường dẫn của `save_checkpoint` được kiểm trước khi huấn luyện.

### Lưu định kỳ và chạy tiếp

Với lượt chạy dài, thêm `every: N` để bị ngắt giữa chừng thì chỉ mất nhiều nhất N bước:

```mll
    save_checkpoint("fit.ckpt", x, t, w, every: 100)
```

- Cứ 100 bước mll ghi đè `fit.ckpt` và in `step 100: checkpoint saved (...)`. Sau bước cuối vẫn lưu như thường. Một bước là một khối dữ liệu, nên dataset có W khối thì mỗi epoch là W bước; chọn N là bội của W để checkpoint rơi đúng vào cuối epoch.
- File cũ chỉ bị thay khi file mới đã ghi xong, nên ngắt lúc nào cũng còn một checkpoint dùng được. Bị giết đúng lúc đang ghi thì có thể sót lại file `fit.ckpt.tmp<số>`; xóa được.
- Không ghi được giữa chừng (đĩa đầy chẳng hạn) thì mll cảnh báo rồi huấn luyện tiếp. Lần lưu cuối không ghi được mới là lỗi D-0406.
- `every` cần `optimizer:` trong khối `train`.

Để chạy tiếp, nạp lại chính file đó và đặt `epochs` là số epoch còn lại. Trạng thái của optimizer và vị trí trong dữ liệu nằm sẵn trong file, nên kết quả trùng từng byte với lượt không bị ngắt:

```mll
    load_checkpoint("fit.ckpt", x, t, w)
```

Ví dụ trên lưu cả `x` và `t` vì chương trình chỉ có một lệnh nạp. Dữ liệu lấy từ `dataset` thì chỉ cần lưu và nạp tham số.

## Sinh token với KV-cache

Khối `sequence` sinh token từng bước. Khai `KvCache` để attention nhìn thấy cả prompt lẫn các token đã sinh, mà mỗi bước chỉ tính token mới. Lưu thành `gen.mll`:

```mll
infer TinyLM {
    can_fail: true
    input prompt: i64[seq <= 512]
    output tokens: i64[gen <= 64]
    wte: f32[256, 64]
    wq: f32[64, 64]
    wk: f32[64, 64]
    wv: f32[64, 64]
    w_out: f32[64, 256]
    sequence s from prompt {
        kv: KvCache { heads: 4, head_dim: 16, max_tokens: 576 }
        repeat 64 times {
            x = embedding(s.last, wte)
            q = x @ wq
            k = x @ wk
            v = x @ wv
            kv.append(keep k, keep v)
            y = attend(q, kv, 0.25)
            logits = y @ w_out
            next = argmax(logits)
            tokens.append(keep next)
            stop when next == 3
        }
    }
}
```

Prompt là file `.tok`: 8 byte `MLLTOK01`, hai số u32 `1` và `0`, rồi các token i64, tất cả little-endian.

```bash
printf 'MLLTOK01\x01\0\0\0\0\0\0\0\x01\0\0\0\0\0\0\0\x02\0\0\0\0\0\0\0\x05\0\0\0\0\0\0\0' > prompt.tok
cargo run --bin mll -- run --no-tensors --input prompt=prompt.tok gen.mll
```

`--input <cổng>=<file.tok>` phân giải đường dẫn tương đối theo thư mục hiện hành; còn `source` của `dataset` và đường dẫn trong `save_checkpoint`/`load_checkpoint` phân giải tương đối theo thư mục chứa file `.mll` (đường dẫn tuyệt đối giữ nguyên).

Dòng `s: prompt 3 tokens, cache N/576 tokens` cho biết prompt dài bao nhiêu và cache đang giữ bao nhiêu token lúc dừng. Ví dụ này chưa nạp trọng số nên token sinh ra không có nghĩa; thêm `load_checkpoint("model.ckpt")` để dùng trọng số thật.

- `kv.append(keep k, keep v)` ghi K, V của token hiện tại; `attend(q, kv, SCALE)` chạy attention trên mọi token trong cache. Cả `q`, `k`, `v` là `f32[1, heads * head_dim]`.
- Mỗi lớp attention khai một `KvCache` riêng, cùng cấu hình.
- Prompt được nạp theo khối tối đa 64 token. Phần thân tới `append` cuối có op trộn các token (như `sum`), hay ngân sách không đủ chỗ cho khối, thì prompt nạp từng token: kết quả tương đương, chỉ chậm hơn.
- `max_tokens` phải ít nhất bằng cận của prompt cộng số bước trừ 1, không thì báo lỗi lúc biên dịch.
- `s.last` là token cuối, `s.pos` là vị trí của nó, tính từ 0.
- RoPE kiểu Llama: `q = rope(q, c, sn, 4)`, số cuối là số head, bằng `heads` của `KvCache`. `c`, `sn` là hàng cos, sin của vị trí hiện tại, rộng `head_dim / 2`: khai hai bảng `f32[max_tokens, head_dim / 2]` rồi lấy bằng `embedding(s.pos, bảng)`. Bỏ số head thì `rope` coi cả vector là một head, kết quả sẽ khác Llama khi có từ 2 head; mll in cảnh báo khi gặp cách viết này.
- Thân `repeat` mang giá trị từ bước này sang bước sau (kiểu RNN, `h = f(h, x)`) cũng chạy qua mọi token của prompt trước khi sinh, không cần `KvCache`. Biến cộng dồn trong thân vì thế tính cả các token của prompt.

## Cài đặt

Cần có:

- Linux x86_64 với glibc, CPU có AVX2, FMA và F16C
- Rust 1.101.0 (`rust-toolchain.toml` ghim bản này; rustup tự tải)
- GCC, make, git
- OpenBLAS 0.3.29, bản một luồng dùng lõi Haswell
- Không bắt buộc: Vulkan loader (`libvulkan.so.1`) và driver GPU, nếu muốn chạy [matmul trên GPU](#matmul-trên-gpu-vulkan-compute)

mll kiểm đúng bản OpenBLAS này lúc khởi động và từ chối chạy với bản khác. Gói OpenBLAS của bản phân phối thường không khớp, nên hãy tự build theo hai bước dưới đây.

### 1. Build OpenBLAS

Chạy ở một thư mục nằm ngoài repo mll. Lệnh `make` đầu tiên mất vài phút.

```sh
git clone --depth 1 --branch v0.3.29 https://github.com/OpenMathLib/OpenBLAS.git
cd OpenBLAS
make -j"$(nproc)" TARGET=HASWELL DYNAMIC_ARCH=1 DYNAMIC_LIST=HASWELL \
    USE_THREAD=0 USE_LOCKING=1 NO_AFFINITY=1 NO_LAPACK=1 NOFORTRAN=1 \
    libs netlib shared
make TARGET=HASWELL DYNAMIC_ARCH=1 DYNAMIC_LIST=HASWELL \
    USE_THREAD=0 USE_LOCKING=1 NO_AFFINITY=1 NO_LAPACK=1 NOFORTRAN=1 \
    PREFIX="$HOME/.local/openblas-mll" install
```

Giữ nguyên các cờ. Ba cờ dễ bị bỏ sót:

- `TARGET=HASWELL`: thiếu cờ này, OpenBLAS tự chọn theo máy build và có thể nhân ma trận sai.
- `DYNAMIC_ARCH=1`: thiếu cờ này, OpenBLAS ghi tên lõi là `HASWELL` thay vì `Haswell`, và mll từ chối chạy.
- `USE_LOCKING=1`: thiếu cờ này, mll vẫn chạy nhưng không chia phép nhân ma trận lớn cho hai luồng, và test `blas_parallel` không đạt.

### 2. Trỏ mll tới bản vừa build

```sh
export MLL_OPENBLAS_DIR="$HOME/.local/openblas-mll/lib"
export LD_LIBRARY_PATH="$MLL_OPENBLAS_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

`MLL_OPENBLAS_DIR` dùng lúc build mll, `LD_LIBRARY_PATH` dùng lúc chạy. Đặt cả hai trong mọi shell chạy mll, hoặc thêm vào `~/.bashrc`.

Để kiểm tra, chạy ví dụ `chain.mll` ở đầu trang.

### 3. Build bản phát hành

Các ví dụ dùng `cargo run` cho gọn, đó là bản dev. Để chạy việc thật, build bản phát hành (tối ưu toàn chương trình, lâu hơn):

```sh
cargo build --release --locked -p mll-cli
./target/release/mll run chain.mll
```

### Lỗi thường gặp

| Thông báo | Nguyên nhân |
|---|---|
| `cannot locate libopenblas.so.0` hoặc `does not contain libopenblas.so.0` khi build | `MLL_OPENBLAS_DIR` chưa đặt hoặc trỏ sai thư mục |
| `error while loading shared libraries: libopenblas.so.0` | `LD_LIBRARY_PATH` chưa đặt |
| `N-0035: backend init failed` | Đang nạp một bản OpenBLAS khác. Số `missing` là tổng của: 1 (không phải 0.3.29), 2 (lõi không phải Haswell), 4 (không phải bản một luồng) |

Lỗi trong chương trình `.mll` in mã ở dòng đầu và vị trí ở trường `span: dòng:cột`. `U-0102` là lỗi cú pháp. `N-0043` là chương trình đúng nhưng `mll run` chưa chạy được dạng đó. `N-0042` là phép tính chưa có đạo hàm. `D-0401` là chỉ số hay token nằm ngoài miền; thông báo nêu tensor, vị trí và giá trị. `D-0407` là không đọc được file `.mll` hoặc không ghi được báo cáo.

### Biến môi trường

- `MLL_THREADS=N`: số luồng (1 là đơn luồng). Không đặt thì nhân ma trận ở làn `fast` dùng mọi lõi vật lý, các phép `+ - * /` trên tensor từ 65536 phần tử dùng mọi luồng logic.
- `MLL_KERNEL_PATH=ref|fast|gpu`: chọn làn kernel. Không đặt thì chạy `fast`, hoặc `ref` nếu CPU thiếu AVX2, FMA hay F16C. `ref` là làn chuẩn bit. `fast` dùng AVX2, FMA và F16C, `gpu` đưa matmul lớn lên GPU; kết quả của hai làn này chỉ nằm trong dung sai so với `ref`. Cần kết quả trùng bit giữa các máy thì đặt `MLL_KERNEL_PATH=ref` và dùng cùng bản glibc, vì làn `ref` gọi hàm toán của libm.
- `MLL_VULKAN_DIR`: thư mục chứa `libvulkan.so.1`, dùng lúc build. Không đặt thì hỏi `ldconfig`.
- `MLL_CODEGEN=off|cranelift|llvm`: sinh mã lúc chạy cho làn `fast`, xem [Sinh mã (tùy chọn)](#sinh-mã-tùy-chọn). Không đặt thì `off`.
- `mll run --no-tensors`: in `...` thay cho giá trị tensor.

## Matmul trên GPU (Vulkan compute)

```sh
MLL_KERNEL_PATH=gpu cargo run --release --bin mll -- run fit.mll
```

mll gọi thẳng `libvulkan.so.1` qua FFI. Lúc build chỉ cần thư viện đó, không cần SDK; không tìm thấy thì build vẫn xong (kèm cảnh báo) và chọn `gpu` sẽ báo lỗi. Lúc chạy cần driver Vulkan của một GPU thật; bản Vulkan chạy trên CPU (llvmpipe) bị từ chối. Trên Fedora và RHEL, gói cần có là `vulkan-loader` và `mesa-vulkan-drivers`.

Làn `gpu` giống `ref`, trừ một điểm: matmul `@` f32 hai chiều chạy trên GPU khi M, K, N đều từ 128 trở lên và M·K·N từ 2²⁶ (khoảng 67 triệu). Matmul nhỏ hơn, matmul mỏng, kiểu khác f32, matmul trong `backward` và mọi phép tính khác chạy trên CPU. Matmul vượt giới hạn bộ nhớ của thiết bị (`maxStorageBufferRange` cho từng ma trận; `maxBufferSize`, `maxMemoryAllocationSize`, cỡ heap cho cả ba ma trận gộp lại) cũng chạy trên CPU, không báo lỗi; trên HD 520 cả ba phải vừa 4 GiB. Cuối lượt chạy, stderr cho biết bao nhiêu matmul đã lên GPU:

```
gpu: 2 matmul call(s) on Intel(R) HD Graphics 520 (SKL GT2) (driver 26.1.1); other matmuls (small, thin, over a device limit, non-f32, backward) ran on the CPU
```

Không dùng được GPU thì mll dừng với `N-0044` (nêu thiếu gì) và không tự chuyển sang CPU; hãy chạy lại với `MLL_KERNEL_PATH=ref` hoặc `fast`. Không đủ bộ nhớ thì báo `R-0111`.

Kết quả GPU không trùng bit với `ref`. Mỗi phần tử lệch không quá `2·K·2⁻²⁴·(|A|·|B|) + K·2⁻¹²⁶` (số hạng sau dành cho số dưới chuẩn, được đưa về 0).

`mll` tính số dưới chuẩn (|x| < 2⁻¹²⁶) là 0, nên GPU chạy bản shader không yêu cầu giữ chúng. Ở bản này Vulkan để driver tự chọn; HD 520 nói trên đưa chúng về 0. Driver nào vẫn giữ thì đầu vào dưới chuẩn có thể làm GPU lệch CPU quá cận trên.

### Tốc độ đã đo

Intel HD Graphics 520, Mesa 26.1.1, CPU 2 lõi vật lý, bản release, lấy lượt nhanh nhất trong 5 lượt. Một matmul f32 vuông, so với OpenBLAS một luồng:

| M = K = N | CPU | GPU |
|---|---|---|
| 256 | 0,38 ms | 0,9 ms (dưới ngưỡng, `gpu` chạy CPU) |
| 512 | 3,0 ms | 4,7 ms |
| 1024 | 25 ms | 14 ms |
| 2048 | 194 ms | 101 ms |

Ở cỡ 512, matmul đã vượt ngưỡng nên chạy trên GPU dù GPU chậm hơn CPU.

GPU tích hợp này **không nhanh hơn CPU dùng cả hai lõi**. Cả lượt `mll run` với 4 matmul 2048×2048: `ref` một luồng 0,81 s; `ref` với `MLL_THREADS=2` 0,46 s; `fast` 0,46 s; `gpu` 0,52 s. Ngưỡng 128 và 2²⁶ cũng chỉ đo trên máy này. GPU rời chưa được thử.

### Sửa shader

Shader ở `crates/mll-backend-cpu/csrc/gpu/shaders/matmul.comp`, hai bản SPIR-V đã biên dịch nằm trong `matmul_spv.h` (yêu cầu giữ số dưới chuẩn; chỉ dùng khi tiến trình không bật DAZ, như ở test kernel) và `matmul_ftz_spv.h` (không yêu cầu; `mll` luôn dùng bản này) nên build mll không cần trình biên dịch shader. Sửa shader thì sinh lại cả hai header (cần `glslangValidator`):

```sh
cd crates/mll-backend-cpu/csrc/gpu/shaders
glslangValidator -V matmul.comp -DMLL_DENORM_PRESERVE --vn mll_matmul_spv -o matmul_spv.h
glslangValidator -V matmul.comp --vn mll_matmul_ftz_spv -o matmul_ftz_spv.h
```

## Sinh mã (tùy chọn)

Bản build mặc định chỉ dùng kernel C và OpenBLAS, không biên dịch crate ngoài nào. Hai Cargo feature tùy chọn thêm đường sinh mã máy lúc chạy cho làn `fast`:

| Feature | Trình sinh mã | Cần thêm |
|---|---|---|
| `jit-cranelift` | Cranelift, SIMD 128 bit | — |
| `jit-llvm` | LLVM 22, AVX2 | LLVM 22 kèm gói phát triển (`llvm-config`) |

```sh
cargo fetch --locked
cargo build --release --locked -p mll-cli --features jit-cranelift
MLL_CODEGEN=cranelift ./target/release/mll run chain.mll
```

Với LLVM, thay bằng `--features jit-llvm` và `MLL_CODEGEN=llvm`. Nếu `llvm-config` của LLVM 22 không có trong `PATH`, đặt `LLVM_SYS_221_PREFIX` tới thư mục cài LLVM 22 (ví dụ `/usr/lib64/llvm22`). Bản build này nạp `libLLVM` của hệ thống lúc chạy. Có thể bật cả hai feature cùng lúc.

- `MLL_CODEGEN=off|cranelift|llvm` chọn đường chạy, mặc định `off`. Giá trị khác, hoặc chọn trình sinh mã mà bản build không có feature tương ứng, thì báo `D-0404`.
- Chỉ làn `fast` dùng mã sinh ra; `ref` và `gpu` không đổi. Kết quả nằm trong cùng dung sai với làn `fast`.
- Khi `MLL_CODEGEN` khác `off`, cuối lượt chạy in một dòng ra stderr, ví dụ `codegen: backend=cranelift lane=fast fused_groups=3 fused_ops=12 adamw_steps=0`: số nhóm đã gộp, số phép nằm trong các nhóm đó, và số bước AdamW chạy bằng mã sinh ra. `off` không in dòng này.
- Gộp phép: các phép từng phần tử liên tiếp (`+ - * /`, `relu`, `scale`, `axpy`, `cast(x, f32)`) trên tensor f32 cùng shape, từ 4096 phần tử, chạy chung một vòng lặp thay vì mỗi phép một lượt. Kết quả trung gian vẫn được ghi ra bộ nhớ, trừ khi không còn gì đọc lại (chẳng hạn chạy `--no-tensors` mà không `backward`).
- Cập nhật `AdamW`/`Adam` của tham số f32 từ 4096 phần tử cũng chạy bằng mã sinh ra.
- `Cargo.lock` liệt kê cả crate của hai feature, nên trên máy mới, build `--offline` (kể cả không bật feature nào, như `tools/build_all.sh`) cần `cargo fetch --locked` một lần, có mạng.

## Backend

| Backend | Trạng thái | Đã kiểm với |
|---|---|---|
| CPU: OpenBLAS và kernel C (`ref`, `fast`) | Đã hỗ trợ | OpenBLAS 0.3.29 |
| Vulkan compute (`gpu`, chỉ matmul f32) | Đã hỗ trợ | Intel HD Graphics 520, driver ANV của Mesa 26.1.1 |
| NVIDIA: CUDA Toolkit, CUDA Runtime, CUDA Driver API, cuBLAS, cuBLASLt, CUB, Thrust, cuDNN, cuFFT, cuRAND, cuSPARSE, cuSOLVER, NCCL, NVRTC, CUTLASS, Triton, FlashAttention | Chưa hiện thực, chưa kiểm | — |
| AMD: ROCm, HIP, rocBLAS, hipBLASLt, MIOpen, hipCUB, rocPRIM, rocFFT, hipFFT, rocRAND, hipRAND, rocSPARSE, rocSOLVER, RCCL, Composable Kernel, hipRTC | Chưa hiện thực, chưa kiểm | — |
| Intel: oneAPI, oneMKL, oneDNN, SYCL, Level Zero, Intel Compute Runtime, oneCCL, Intel MPI, Intel MKL, OpenCL | Chưa hiện thực, chưa kiểm | — |
| Khác: XNNPACK, QNNPACK, FBGEMM, SLEEF, NNPACK, Eigen, OpenMP, Gloo | Chưa hiện thực, chưa kiểm | — |
| Apple: Metal, Metal Performance Shaders, Accelerate | Chưa hiện thực, chưa kiểm | — |

Backend chưa hiện thực thì không chọn được: `MLL_KERNEL_PATH` chỉ nhận `ref`, `fast`, `gpu`, giá trị khác báo `D-0404`. Thứ tự dự kiến làm tiếp là OpenCL, oneMKL/oneDNN, CUDA rồi ROCm; một dòng chỉ đổi thành "Đã hỗ trợ" sau khi đã chạy kiểm trên phần cứng thật.

## Build và test

`MLL_BUILD_DIR` phải là một thư mục nằm ngoài repo. `MLL_OPENBLAS_DIR` và `LD_LIBRARY_PATH` đặt như ở mục Cài đặt. Test cần thêm `strace` trên `PATH` (thiếu thì một ca trong `blas_init` báo lỗi).

```sh
export MLL_BUILD_DIR="$HOME/.cache/mll-build"
cargo fetch --locked
tools/build_all.sh
tools/test_all.sh
```

- `tools/build_all.sh` build workspace, biên dịch từng file C và kiểm symbol cấm.
- `tools/test_all.sh` chạy toàn bộ test cargo.
- Test GPU tự bỏ qua khi máy không có GPU. Đặt `MLL_REQUIRE_GPU=1` để thiếu GPU thành lỗi.

Chạy test trực tiếp:

```sh
cargo test --workspace --features fault-injection --locked --no-fail-fast
```

## Giới hạn đã biết

- Type checker nhận `!=`, `<=`, `>`, `>=`, mask của `masked_fill` không phải bool và `causal` không phải bool, nhưng `mll run` chưa chạy được (`N-0043`).
- Tham số hằng sai (`temperature` ≤ 0, `top_k` âm, `topk` với k lớn hơn số cột) báo `N-0043: planner failed` thay vì một lỗi kiểu.
- Trong `infer`, field có giá trị khởi tạo báo `U-0302`, câu báo không nói rõ nguyên nhân.
- `paged_budget` so riêng phần pool và phần metadata, không so tổng hai phần. Tổng bộ nhớ vẫn bị chặn bởi ngân sách chung.
- Với đầu vào hữu hạn gần giới hạn của f32 (cỡ 1e38 trở lên), khi tổng dở dang của `ref` bị tràn thì `ref` ra NaN hoặc inf, còn `fast` vẫn ra số hữu hạn. Áp dụng cho `dense_attention` (chiều xuôi và ngược) và `paged_attention`.

## Cấu trúc

- `crates/mll-core`: lexer, parser, type checker, planner, verifier, budget, autodiff, chẩn đoán, kế toán trang.
- `crates/mll-backend-cpu`: kernel C trong `csrc/` (`ref/`: làn chuẩn bit, `fast/`: làn AVX2, `backward/`: đạo hàm), FFI, dispatcher, khởi tạo OpenBLAS, pool KV-cache, matmul Vulkan (`csrc/gpu/`, `src/gpu.rs`), sinh mã tùy chọn (`src/codegen/`).
- `crates/mll-cli`: driver `mll`.
- `stdlib/`: khai báo mẫu cho bộ nhớ và optimizer.
- `tools/`: script build và test.

Luồng xử lý: lexer và parser dựng AST, type checker kiểm kiểu, planner tạo kế hoạch, verifier và budget kiểm kế hoạch, dispatcher gọi kernel C.

## Lưu ý khi nhúng vào ứng dụng khác

Khởi tạo OpenBLAS (`crates/mll-backend-cpu/src/blas_init.rs`) thay đổi trạng thái của cả tiến trình:

- Gọi `blas_init::init` đúng một lần, trên luồng chính, khi tiến trình còn một luồng.
- Trong lúc khởi tạo, SIGALRM được đặt về mặc định và có `alarm(10)`. Sau đó action cũ được khôi phục.
- Sau khởi tạo, OpenBLAS giữ một vùng đệm khoảng 128 MiB.
- `gpu::init` (chỉ cần khi dùng GPU) phải gọi sau `blas_init::init`, vì driver Vulkan sinh thêm luồng.

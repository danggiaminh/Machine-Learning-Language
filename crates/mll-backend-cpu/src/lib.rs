//! Backend CPU của mll: khai báo các module của backend.
//!
//! `unsafe` chỉ có ở các module ranh giới, mỗi module được mở bằng `allow(unsafe_code)` kèm lý do.
//! Ngoài chúng, `cpu_features`, `mem_query` và test của `dispatch` mở cho từng hàm.
#![deny(unsafe_code)]

// Gọi libc và OpenBLAS để khởi tạo, và chia việc cho luồng `mll-blas-1` qua con trỏ thô.
#[allow(unsafe_code)]
pub mod blas_init;
pub mod codegen;
pub mod cpu_features;
pub mod dispatch;
// Khai báo ABI C và `MllTensor` mang con trỏ thô.
#[allow(unsafe_code)]
pub mod ffi;
// Gọi Vulkan và ánh xạ bộ nhớ GPU.
#[allow(unsafe_code)]
pub mod gpu;
// Mọi lời gọi kernel C sau khi kiểm descriptor và workspace.
#[allow(unsafe_code)]
mod kernel_call;
// Khai báo `extern "C"` của các kernel.
#[allow(unsafe_code)]
pub mod kernels;
pub mod mem_query;
pub mod optim;
// Vùng nhớ của pool KV: mmap, memfd và view vật lý.
#[allow(unsafe_code)]
pub mod paged_pool;
// Dựng view có kiểm khoảng trên arena, pool và workspace từ con trỏ thô.
#[allow(unsafe_code)]
pub mod region;
pub mod status_map;
pub mod thread_pool;

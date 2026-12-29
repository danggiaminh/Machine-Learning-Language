//! Hồi quy cho hai lỗi của làn `fast` (AVX2):
//!
//! - `mll_embedding_avx2`: gather của hàng weight có stride cuối bằng 4 phần tử
//!   lấy sai hàng từ khối 8 phần tử thứ hai trở đi (gốc gather phải là `w + v*sw`).
//! - `mll_masked_fill_avx2`: đường vectơ hoá cho phần tử 8 byte đọc 8 byte mask cho
//!   mỗi nhóm 4 phần tử, nên đọc quá mask. Ca dưới đây đặt mask sát cuối trang và
//!   trang sau là PROT_NONE: bản lỗi sẽ dính SIGSEGV.
//!
//! Đáp số của cả hai làn được so với giá trị tính trực tiếp từ đầu vào.

use std::ffi::{c_int, c_void};

use mll_backend_cpu::ffi::MllTensor;
use mll_backend_cpu::kernels::{
    mll_embedding, mll_embedding_avx2, mll_embedding_avx2_workspace, mll_embedding_workspace,
    mll_masked_fill, mll_masked_fill_avx2, mll_masked_fill_avx2_workspace,
    mll_masked_fill_workspace,
};

const F64: i32 = 1;
const F32: i32 = 2;
const I32: i32 = 6;
const BOOL: i32 = 8;

fn strided<T>(data: *const T, dtype: i32, shape: &[usize], stride: &[i64]) -> MllTensor {
    let mut t = MllTensor {
        data: data.cast_mut().cast::<c_void>(),
        dtype,
        ndim: i32::try_from(shape.len()).unwrap(),
        shape: [0; 8],
        stride: [0; 8],
    };
    for (d, (&n, &s)) in shape.iter().zip(stride).enumerate() {
        t.shape[d] = n as i64;
        t.stride[d] = s;
    }
    t
}

fn contiguous_stride(shape: &[usize]) -> Vec<i64> {
    let mut stride = vec![0i64; shape.len()];
    let mut acc = 1i64;
    for (d, &n) in shape.iter().enumerate().rev() {
        stride[d] = acc;
        acc *= n as i64;
    }
    stride
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u8; 64]);

fn workspace(bytes: usize) -> Vec<Line> {
    vec![Line([0; 64]); bytes.div_ceil(64).max(1)]
}

/// Weight `[V, D]` với stride `[sw0, sw1]` (đơn vị phần tử f32), idx `[n]` i32,
/// out `[n, D]` liên tục. Trả về `(ref, fast)` và giá trị mong đợi.
fn embed(v: usize, d: usize, sw0: i64, sw1: i64, idx: &[i32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let len = (v - 1) * sw0 as usize + (d - 1) * sw1 as usize + 1;
    let weight: Vec<f32> = (0..len).map(|i| i as f32 + 0.5).collect();
    let n = idx.len();
    let out_shape = [n, d];
    let out_stride = contiguous_stride(&out_shape);
    let idx_shape = [n];
    let idx_stride = contiguous_stride(&idx_shape);
    let w_shape = [v, d];
    let w_stride = [sw0, sw1];

    let mut expected = vec![0.0f32; n * d];
    for (i, &r) in idx.iter().enumerate() {
        for j in 0..d {
            expected[i * d + j] = weight[r as usize * sw0 as usize + j * sw1 as usize];
        }
    }

    let run = |fast: bool| {
        let mut out = vec![0.0f32; n * d];
        let to = strided(out.as_mut_ptr(), F32, &out_shape, &out_stride);
        let ti = strided(idx.as_ptr(), I32, &idx_shape, &idx_stride);
        let tw = strided(weight.as_ptr(), F32, &w_shape, &w_stride);
        // SAFETY: các tensor trỏ vào Vec sống suốt lời gọi, không giao nhau; ws đủ
        // `need` byte và căn 64.
        let status = unsafe {
            if fast {
                let need = mll_embedding_avx2_workspace(&to, &ti, &tw);
                let mut ws = workspace(need);
                mll_embedding_avx2(&to, &ti, &tw, ws.as_mut_ptr().cast(), need)
            } else {
                let need = mll_embedding_workspace(&to, &ti, &tw);
                let mut ws = workspace(need);
                mll_embedding(&to, &ti, &tw, ws.as_mut_ptr().cast(), need)
            }
        };
        assert_eq!(
            status, 0,
            "embedding fast={fast} v={v} d={d} sw=({sw0},{sw1})"
        );
        out
    };
    (run(false), run(true), expected)
}

fn assert_bits_eq(got: &[f32], want: &[f32], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert_eq!(g.to_bits(), w.to_bits(), "{what} [{i}]: got {g}, want {w}");
    }
}

/// Stride cuối bằng 4, out liên tục, D từ 8 đến 33: gồm cả khối 8 phần tử lẫn đuôi
/// scalar, và nhiều hàng để gốc gather của từng hàng bị kiểm.
#[test]
fn embedding_fast_matches_ref_and_values_with_stride_4_weight() {
    for d in [8usize, 16, 17, 33] {
        let (v, sw0, sw1) = (3usize, 64i64, 4i64);
        let idx = [2i32, 0, 1, 2];
        let (reference, fast, expected) = embed(v, d, sw0, sw1, &idx);
        assert_bits_eq(&reference, &expected, &format!("ref d={d}"));
        assert_bits_eq(&fast, &expected, &format!("fast d={d}"));
    }
}

// ---- masked_fill ----

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        off: i64,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
}

const PAGE: usize = 4096;
const PROT_NONE: c_int = 0;
const PROT_RW: c_int = 0x1 | 0x2;
const MAP_PRIVATE_ANON: c_int = 0x02 | 0x20;

/// Mask 4 byte nằm sát cuối một trang; trang kế tiếp là PROT_NONE. Đọc quá 4 byte
/// mask (lỗi cũ đọc 8) sẽ dính SIGSEGV.
#[test]
fn masked_fill_fast_does_not_read_past_a_four_byte_mask_at_page_end() {
    // SAFETY: mmap ẩn danh hai trang; trang thứ hai được đổi PROT_NONE trước khi dùng
    // và được trả lại bằng munmap cuối test.
    let base = unsafe {
        mmap(
            std::ptr::null_mut(),
            2 * PAGE,
            PROT_RW,
            MAP_PRIVATE_ANON,
            -1,
            0,
        )
    };
    assert_ne!(base as isize, -1, "mmap thất bại");
    let base = base.cast::<u8>();
    let guard = unsafe { base.add(PAGE).cast::<c_void>() };
    assert_eq!(
        unsafe { mprotect(guard, PAGE, PROT_NONE) },
        0,
        "mprotect thất bại"
    );

    let mask_bytes = [1u8, 0, 1, 0];
    // SAFETY: bốn byte cuối của trang thứ nhất, nằm trong vùng mmap đã RW.
    let mask_ptr = unsafe { base.add(PAGE - 4) };
    unsafe { std::slice::from_raw_parts_mut(mask_ptr, 4).copy_from_slice(&mask_bytes) };

    let x = [1.0f64, 2.0, 3.0, 4.0];
    let value = 7.5f64;
    let shape = [4usize];
    let stride = contiguous_stride(&shape);
    let want = [7.5f64, 2.0, 7.5, 4.0];

    let run = |fast: bool| {
        let mut out = [0.0f64; 4];
        let to = strided(out.as_mut_ptr(), F64, &shape, &stride);
        let tx = strided(x.as_ptr(), F64, &shape, &stride);
        let tm = strided(mask_ptr.cast_const(), BOOL, &shape, &stride);
        // SAFETY: out và x là Vec/mảng sống suốt lời gọi; mask là bốn byte đã ghi ở trên.
        let status = unsafe {
            if fast {
                let need = mll_masked_fill_avx2_workspace(&to, &tx, &tm, value);
                let mut ws = workspace(need);
                mll_masked_fill_avx2(&to, &tx, &tm, value, ws.as_mut_ptr().cast(), need)
            } else {
                let need = mll_masked_fill_workspace(&to, &tx, &tm, value);
                let mut ws = workspace(need);
                mll_masked_fill(&to, &tx, &tm, value, ws.as_mut_ptr().cast(), need)
            }
        };
        assert_eq!(status, 0, "masked_fill fast={fast}");
        out
    };

    let reference = run(false);
    let fast = run(true);
    assert_eq!(reference, want);
    assert_eq!(fast, want);

    // SAFETY: trả lại đúng vùng đã mmap ở trên.
    assert_eq!(unsafe { munmap(base.cast(), 2 * PAGE) }, 0);
}

/// So làn fast với ref trên nhiều độ dài và mẫu mask, mỗi mask khác 0 là true.
#[test]
fn masked_fill_fast_matches_ref_for_many_lengths_and_masks() {
    for n in [1usize, 3, 4, 5, 7, 8, 9, 13, 16, 17, 31] {
        let x: Vec<f64> = (0..n).map(|i| i as f64 * 0.25 - 1.0).collect();
        let mask: Vec<u8> = (0..n).map(|i| [0u8, 1, 0x80, 0, 2][i % 5]).collect();
        let shape = [n];
        let stride = contiguous_stride(&shape);
        let value = -3.0f64;
        let want: Vec<f64> = (0..n)
            .map(|i| if mask[i] != 0 { value } else { x[i] })
            .collect();

        let run = |fast: bool| {
            let mut out = vec![0.0f64; n];
            let to = strided(out.as_mut_ptr(), F64, &shape, &stride);
            let tx = strided(x.as_ptr(), F64, &shape, &stride);
            let tm = strided(mask.as_ptr(), BOOL, &shape, &stride);
            // SAFETY: các buffer là Vec sống suốt lời gọi, không giao nhau; ws đủ và căn 64.
            let status = unsafe {
                if fast {
                    let need = mll_masked_fill_avx2_workspace(&to, &tx, &tm, value);
                    let mut ws = workspace(need);
                    mll_masked_fill_avx2(&to, &tx, &tm, value, ws.as_mut_ptr().cast(), need)
                } else {
                    let need = mll_masked_fill_workspace(&to, &tx, &tm, value);
                    let mut ws = workspace(need);
                    mll_masked_fill(&to, &tx, &tm, value, ws.as_mut_ptr().cast(), need)
                }
            };
            assert_eq!(status, 0, "n={n} fast={fast}");
            out
        };
        let reference = run(false);
        let fast = run(true);
        assert_eq!(reference, want, "ref n={n}");
        assert_eq!(fast, want, "fast n={n}");
    }
}

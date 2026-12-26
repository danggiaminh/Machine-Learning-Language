//! Đường nhanh của một bước sinh token: matmul một hàng và `paged_attention`.

use std::ffi::c_void;

use mll_backend_cpu::ffi::MllTensor;
use mll_backend_cpu::kernels::{
    mll_matmul_avx2, mll_matmul_avx2_workspace, mll_paged_attention, mll_paged_attention_avx2,
    mll_paged_attention_workspace,
};

const F32: i32 = 2;
const I32: i32 = 6;

fn tensor<T>(data: &[T], dtype: i32, shape: &[usize], stride: &[usize]) -> MllTensor {
    let mut t = MllTensor {
        data: data.as_ptr().cast_mut().cast::<c_void>(),
        dtype,
        ndim: i32::try_from(shape.len()).unwrap(),
        shape: [0; 8],
        stride: [0; 8],
    };
    for (d, (&n, &s)) in shape.iter().zip(stride).enumerate() {
        t.shape[d] = n as i64;
        t.stride[d] = s as i64;
    }
    t
}

/// Dãy giả ngẫu nhiên cố định trong [-1, 1).
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| (self.next() >> 40) as f32 / (1u32 << 23) as f32 - 1.0)
            .collect()
    }
}

/// Vùng đệm căn 64 byte.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u8; 64]);

fn workspace(bytes: usize) -> Vec<Line> {
    vec![Line([0; 64]); bytes.div_ceil(64).max(1)]
}

fn matmul(a: &[f32], m: usize, b: &[f32], k: usize, n: usize, ldb: usize) -> Vec<f32> {
    let out = vec![7.0f32; m * n];
    let to = tensor(&out, F32, &[m, n], &[n, 1]);
    let ta = tensor(a, F32, &[m, k], &[k, 1]);
    let tb = tensor(b, F32, &[k, n], &[ldb, 1]);
    // SAFETY: ba tensor nằm trọn trong Vec tương ứng và không giao nhau.
    let need = unsafe { mll_matmul_avx2_workspace(&to, &ta, &tb) };
    let mut ws = workspace(need);
    // SAFETY: như trên; ws đủ `need` byte, căn 64.
    let status = unsafe { mll_matmul_avx2(&to, &ta, &tb, ws.as_mut_ptr().cast(), need) };
    assert_eq!(status, 0);
    out
}

/// Một hàng tính riêng phải trùng bit với chính hàng đó trong tích hai hàng (lưới tile).
#[test]
fn one_row_matmul_matches_the_tiled_path_bit_for_bit() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for k in [1, 7, 8, 9, 127, 128, 129, 300] {
        for n in [2, 64, 65, 72, 79, 128, 257, 1000] {
            let ldb = n + 3;
            let b = rng.floats(k * ldb);
            let a = rng.floats(2 * k);
            let both = matmul(&a, 2, &b, k, n, ldb);
            for r in 0..2 {
                let one = matmul(&a[r * k..][..k], 1, &b, k, n, ldb);
                let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                assert_eq!(bits(&one), bits(&both[r * n..][..n]), "k={k} n={n} r={r}");
            }
        }
    }
}

/// `[P, 2, T, Hkv, D]`, bảng một sequence, N token.
struct Attn {
    pages: usize,
    page_tokens: usize,
    h_kv: usize,
    group: usize,
    d: usize,
    q: Vec<f32>,
    kv: Vec<f32>,
    table: Vec<i32>,
    ctx_len: Vec<i32>,
    scale: f64,
}

impl Attn {
    fn random(rng: &mut Rng, shape: [usize; 5], ctx_len: &[i32]) -> Self {
        let [pages, page_tokens, h_kv, group, d] = shape;
        let mut table: Vec<i32> = (0..pages as i32).collect();
        for i in (1..pages).rev() {
            table.swap(i, (rng.next() % (i as u64 + 1)) as usize);
        }
        Attn {
            pages,
            page_tokens,
            h_kv,
            group,
            d,
            q: rng.floats(ctx_len.len() * h_kv * group * d),
            kv: rng.floats(pages * 2 * page_tokens * h_kv * d),
            table,
            ctx_len: ctx_len.to_vec(),
            scale: 1.7,
        }
    }

    /// Vị trí phần tử (K: 0, V: 1) của token `pos` trong `kv`.
    fn at(&self, part: usize, pos: usize, head: usize, d: usize) -> usize {
        let page = self.table[pos / self.page_tokens] as usize;
        let slot = pos % self.page_tokens;
        (((page * 2 + part) * self.page_tokens + slot) * self.h_kv + head) * self.d + d
    }

    fn run(&self, fast: bool) -> (i32, Vec<f32>) {
        let n = self.ctx_len.len();
        let (h_q, d) = (self.h_kv * self.group, self.d);
        let (p, t, h) = (self.pages, self.page_tokens, self.h_kv);
        let out = vec![7.0f32; n * h_q * d];
        let seq = vec![0i32; n];
        let q3 = [n, h_q, d];
        let s3 = [h_q * d, d, 1];
        let to = tensor(&out, F32, &q3, &s3);
        let tq = tensor(&self.q, F32, &q3, &s3);
        let kv_stride = [2 * t * h * d, t * h * d, h * d, d, 1];
        let tkv = tensor(&self.kv, F32, &[p, 2, t, h, d], &kv_stride);
        let tb = tensor(&self.table, I32, &[1, p], &[p, 1]);
        let ts = tensor(&seq, I32, &[n], &[1]);
        let tc = tensor(&self.ctx_len, I32, &[n], &[1]);
        // SAFETY: mọi tensor nằm trọn trong Vec tương ứng, out không giao input.
        let need = unsafe { mll_paged_attention_workspace(&to, &tq, &tkv, &tb, &ts, &tc) };
        let mut ws = workspace(need);
        let kernel = if fast {
            mll_paged_attention_avx2
        } else {
            mll_paged_attention
        };
        let ws_ptr = ws.as_mut_ptr().cast();
        // SAFETY: như trên; ws đủ `need` byte, căn 64.
        let status = unsafe { kernel(&to, &tq, &tkv, &tb, &ts, &tc, self.scale, ws_ptr, need) };
        (status, out)
    }

    /// Công thức tính bằng f64.
    fn exact(&self) -> Vec<f32> {
        let h_q = self.h_kv * self.group;
        let mut out = Vec::new();
        for (i, &len) in self.ctx_len.iter().enumerate() {
            for h in 0..h_q {
                let q = &self.q[(i * h_q + h) * self.d..][..self.d];
                let row = |part, j| &self.kv[self.at(part, j, h / self.group, 0)..][..self.d];
                let score = |j| {
                    let dot = q
                        .iter()
                        .zip(row(0, j))
                        .map(|(&a, &b)| f64::from(a) * f64::from(b));
                    f64::from(self.scale as f32) * dot.sum::<f64>()
                };
                let scores: Vec<f64> = (0..len as usize).map(score).collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let z: f64 = weights.iter().sum();
                for d in 0..self.d {
                    let value = |(j, w): (usize, &f64)| w * f64::from(row(1, j)[d]);
                    let sum: f64 = weights.iter().enumerate().map(value).sum();
                    out.push((sum / z) as f32);
                }
            }
        }
        out
    }

    /// Sai số lớn nhất của một làn so với [`Attn::exact`].
    fn error(&self, fast: bool) -> f32 {
        let (status, got) = self.run(fast);
        assert_eq!(status, 0);
        let pairs = got.iter().zip(self.exact());
        pairs.map(|(g, w)| (g - w).abs()).fold(0.0, f32::max)
    }

    /// Hai làn cùng mã trả về, cùng chỗ NaN/inf, giá trị hữu hạn lệch không quá `tol`.
    fn check(&self, tol: f32, what: &str) -> Vec<f32> {
        let (ref_status, want) = self.run(false);
        let (status, got) = self.run(true);
        assert_eq!(status, ref_status, "{what}");
        for (i, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let same = g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan());
            assert!(same || (g - w).abs() <= tol, "{what} [{i}]: {g} vs {w}");
        }
        got
    }
}

#[test]
fn fast_paged_attention_is_accurate() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    for d in [1, 3, 8, 13, 32, 64, 67, 130] {
        for (h_kv, group) in [(1, 1), (4, 1), (2, 3)] {
            let lens = [1, 2, 7, 8, 9, 16, 17, 31, 80];
            let case = Attn::random(&mut rng, [5, 16, h_kv, group, d], &lens);
            let (fast, scalar) = (case.error(true), case.error(false));
            println!("d={d} h_kv={h_kv} group={group}: fast {fast:e}, ref {scalar:e}");
            assert!(fast <= 2e-6, "d={d} h_kv={h_kv} group={group}: {fast:e}");
        }
    }
}

/// Điểm chênh nhau hàng trăm đơn vị: trọng số nhỏ về 0, không sinh NaN hay số lạ.
#[test]
fn fast_paged_attention_handles_wide_scores() {
    let mut rng = Rng(77);
    let mut case = Attn::random(&mut rng, [3, 16, 2, 1, 24], &[40, 48]);
    for scale in [-60.0, 0.0, 25.0, 90.0] {
        case.scale = scale;
        case.check(3e-5, &format!("scale={scale}"));
    }
}

#[test]
fn fast_paged_attention_keeps_special_values() {
    let mut rng = Rng(5);
    let base = [3, 16, 2, 1, 20];
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for part in [0, 1] {
            for pos in [0, 5, 33] {
                let mut case = Attn::random(&mut rng, base, &[4, 34, 41]);
                let at = case.at(part, pos, 1, 17);
                case.kv[at] = bad;
                let got = case.check(3e-6, &format!("{bad} part={part} pos={pos}"));
                assert!(got[..20].iter().all(|x| x.is_finite()), "đầu 0 không đổi");
            }
        }
    }
    let mut case = Attn::random(&mut rng, base, &[41]);
    case.scale = f64::NAN;
    assert!(case.check(0.0, "scale NaN").iter().all(|x| x.is_nan()));
}

#[test]
fn fast_paged_attention_rejects_like_ref() {
    let mut rng = Rng(9);
    let base = [3, 16, 1, 1, 8];
    for len in [0, -1, 49] {
        let case = Attn::random(&mut rng, base, &[3, len]);
        assert!(case.check(0.0, "ctx_len").iter().all(|&x| x == 7.0));
        assert_ne!(case.run(true).0, 0);
    }
    let mut case = Attn::random(&mut rng, base, &[20]);
    case.table[1] = -1;
    assert!(case.check(0.0, "page").iter().all(|&x| x == 7.0));
    assert_ne!(case.run(true).0, 0);
}

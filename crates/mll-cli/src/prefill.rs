//! Nạp prompt theo khối cho vòng decode có `KvCache`.
//!
//! Đoạn nạp prompt của thân `repeat` (tới `append` cuối) chạy cho mọi token trước
//! token cuối của prompt. Chạy từng token thì mỗi matmul chỉ có một hàng. Khi mọi
//! op của đoạn tính từng hàng độc lập, prepare thêm vào cuối plan một bản của đoạn
//! đó trên K token: mỗi tensor `[1, C]` phụ thuộc token thành `[K, C]` tên
//! `<tên>.block`, trọng số và bảng trang dùng chung. Token chỉ thấy nhau qua cache:
//! `append` của cả khối đứng trước `attend`, và `ctx_len` của từng hàng dừng ở
//! chính token đó.
//!
//! Op của bản khối có `op_index` sau mọi op của chương trình nên báo cáo,
//! checkpoint và snapshot không thấy chúng.

use std::collections::HashSet;
use std::ops::Range;

use mll_core::plan::ScaleAxpyKind;

use crate::{InferDecode, LoweredCall};

/// Số token tối đa của một khối.
const MAX_ROWS: usize = 64;

/// Tên bản khối của tensor `name` (lexer không cho dấu chấm trong tên người dùng).
pub(crate) fn block_name(name: &str) -> String {
    format!("{name}.block")
}

/// Bản khối của đoạn nạp prompt trong plan.
#[derive(Debug, Clone)]
pub(crate) struct PromptBlock {
    /// Khoảng `op_index` trong plan.
    pub(crate) ops: Range<u32>,
    /// K: số token mỗi lượt.
    pub(crate) rows: usize,
    /// Ô có một phần tử mỗi token (`s.last`, `s.pos`, chỉ số của cache) mà bản khối
    /// đọc, theo tên gốc. Đoạn nạp prompt có thể không đọc hết các ô của thân.
    pub(crate) inputs: HashSet<String>,
}

impl PromptBlock {
    /// Vị trí token đầu của từng lượt để phủ `0..tokens`. Lượt cuối lùi lại cho đủ
    /// K hàng; token chung với lượt trước được tính lại và ghi vào đúng chỗ cũ.
    pub(crate) fn starts(&self, tokens: usize) -> impl Iterator<Item = usize> {
        let rows = self.rows;
        let last = tokens.saturating_sub(rows);
        (0..tokens.div_ceil(rows)).map(move |i| (i * rows).min(last))
    }
}

/// Lời gọi của bản khối, với `op_index` từ `calls.len()`; `None` khi phải nạp từng token: không có
/// cache, prompt quá ngắn, thân mang trạng thái, hay có op không tách được theo hàng.
pub(crate) fn block_calls(
    decode: &InferDecode,
    calls: &[LoweredCall],
) -> Option<(Vec<LoweredCall>, PromptBlock)> {
    let cache = decode.cache.as_ref().filter(|_| !decode.stateful)?;
    let tokens = decode.prompt.as_ref()?.len().checked_sub(1)?;
    if tokens < 2 {
        return None;
    }
    // Chia đều nên hai lượt cuối chỉ trùng nhau vài token.
    let rows = tokens.div_ceil(tokens.div_ceil(MAX_ROWS));
    let body = calls.get(decode.body.clone())?;
    let is_write = |c: &LoweredCall| matches!(c, LoweredCall::PagedKvWrite { .. });
    let stop = body.iter().rposition(is_write)? + 1;
    let members = [&decode.last_name, &decode.pos_name].into_iter().flatten();
    let per_token: HashSet<String> = members
        .map(String::as_str)
        .chain(cache.indices())
        .map(str::to_string)
        .collect();
    let mut inputs = per_token.clone();
    let widened = widen_all(&body[..stop], per_token, rows as u64)?;
    let read: HashSet<&str> = body[..stop]
        .iter()
        .flat_map(|c| c.operand_names())
        .collect();
    inputs.retain(|name| read.contains(name.as_str()));
    let start = u32::try_from(calls.len()).ok()?;
    let block = PromptBlock {
        ops: start..start.checked_add(u32::try_from(stop).ok()?)?,
        rows,
        inputs,
    };
    Some((widened, block))
}

/// Bản K hàng của `calls`; `per_token` là các tensor một hàng mỗi token có sẵn.
fn widen_all(
    calls: &[LoweredCall],
    mut per_token: HashSet<String>,
    rows: u64,
) -> Option<Vec<LoweredCall>> {
    let mut out = Vec::with_capacity(calls.len());
    for call in calls {
        let wide = widen(call, &per_token, rows)?;
        // Đích ghi hai lần thì không rõ op sau đọc bản nào.
        if !matches!(call, LoweredCall::PagedKvWrite { .. })
            && !per_token.insert(call.dest().to_string())
        {
            return None;
        }
        out.push(wide);
    }
    Some(out)
}

/// `call` trên `k` hàng, hoặc `None` khi kết quả của một hàng không chỉ phụ thuộc
/// hàng đó.
fn widen(call: &LoweredCall, per_token: &HashSet<String>, k: u64) -> Option<LoweredCall> {
    let varies = |name: &String| per_token.contains(name);
    let mut wide = call.clone();
    // Đổi tên các tensor phụ thuộc token và số hàng của lời gọi.
    let rename = |names: &mut [&mut String]| {
        for name in names {
            **name = block_name(name);
        }
    };
    match &mut wide {
        LoweredCall::Matmul {
            dest,
            lhs,
            rhs,
            rows: rows @ 1,
            ..
        } if varies(lhs) && !varies(rhs) => {
            rename(&mut [dest, lhs]);
            *rows = k;
        }
        LoweredCall::Binary {
            dest,
            lhs,
            rhs,
            rows: rows @ 1,
            lhs_shape,
            rhs_shape,
            ..
        } if varies(lhs) || varies(rhs) => {
            for (name, shape) in [(lhs, lhs_shape), (rhs, rhs_shape)] {
                if varies(name) {
                    rename(&mut [name]);
                    shape.0 = k;
                }
            }
            rename(&mut [dest]);
            *rows = k;
        }
        LoweredCall::Unary {
            dest,
            src,
            rows: rows @ 1,
            ..
        }
        | LoweredCall::Cast {
            dest,
            src,
            rows: rows @ 1,
            ..
        }
        | LoweredCall::Softmax {
            dest,
            src,
            rows: rows @ 1,
            ..
        }
        | LoweredCall::Copy {
            dest,
            src,
            rows: rows @ 1,
            ..
        }
        | LoweredCall::Scalar {
            kind: ScaleAxpyKind::Scale,
            dest,
            x: src,
            rows: rows @ 1,
            ..
        } if varies(src) => {
            rename(&mut [dest, src]);
            *rows = k;
        }
        LoweredCall::Compare {
            dest,
            lhs,
            rhs,
            rows: rows @ 1,
            ..
        }
        | LoweredCall::MaskedFill {
            dest,
            x: lhs,
            mask: rhs,
            rows: rows @ 1,
            ..
        } if varies(lhs) && varies(rhs) => {
            rename(&mut [dest, lhs, rhs]);
            *rows = k;
        }
        LoweredCall::Norm {
            dest,
            x,
            weight,
            bias,
            rows: rows @ 1,
            ..
        } if varies(x) && !varies(weight) && !bias.as_ref().is_some_and(varies) => {
            rename(&mut [dest, x]);
            *rows = k;
        }
        LoweredCall::Rope {
            dest,
            x,
            cos,
            sin,
            cos_rows: cos_rows @ 1,
            sin_rows: sin_rows @ 1,
            rows: rows @ 1,
            ..
        } if varies(x) => {
            for (name, table_rows) in [(cos, cos_rows), (sin, sin_rows)] {
                if varies(name) {
                    rename(&mut [name]);
                    *table_rows = k;
                }
            }
            rename(&mut [dest, x]);
            *rows = k;
        }
        LoweredCall::Embedding {
            dest,
            idx,
            weight,
            idx_rows: idx_rows @ 1,
            idx_cols: 1,
            ..
        } if varies(idx) && !varies(weight) => {
            rename(&mut [dest, idx]);
            *idx_rows = k;
        }
        LoweredCall::PagedKvWrite {
            k_new,
            v_new,
            tok_seq,
            tok_pos,
            rows,
            tok_rows: tok_rows @ 1,
            cache: Some(_),
            ..
        } if [&*k_new, v_new, tok_seq, tok_pos].into_iter().all(varies) => {
            rename(&mut [k_new, v_new, tok_seq, tok_pos]);
            *rows = rows.checked_mul(k)?;
            *tok_rows = k;
        }
        LoweredCall::PagedAttn {
            dest,
            q,
            tok_seq,
            ctx_len,
            rows,
            tok_rows: tok_rows @ 1,
            cache: Some(_),
            ..
        } if [&*q, tok_seq, ctx_len].into_iter().all(varies) => {
            rename(&mut [dest, q, tok_seq, ctx_len]);
            *rows = rows.checked_mul(k)?;
            *tok_rows = k;
        }
        _ => return None,
    }
    Some(wide)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn matmul(dest: &str, lhs: &str, rhs: &str) -> LoweredCall {
        LoweredCall::Matmul {
            dest: dest.to_string(),
            lhs: lhs.to_string(),
            rhs: rhs.to_string(),
            rows: 1,
            inner: 8,
            cols: 8,
        }
    }

    fn token() -> HashSet<String> {
        HashSet::from(["x".to_string()])
    }

    #[test]
    fn starts_cover_every_token_with_full_blocks() {
        for (rows, tokens) in [(2, 2), (64, 64), (33, 65), (43, 127), (50, 200), (10, 19)] {
            let block = PromptBlock {
                ops: 0..1,
                rows,
                inputs: token(),
            };
            let mut seen = vec![0; tokens];
            for at in block.starts(tokens) {
                seen[at..at + rows].iter_mut().for_each(|n| *n += 1);
            }
            assert!(seen.iter().all(|&n| n >= 1), "{rows} {tokens}: {seen:?}");
        }
    }

    #[test]
    fn a_chain_of_row_wise_ops_is_widened_and_weights_are_shared() {
        let calls = [matmul("q", "x", "wq"), matmul("o", "q", "wo")];
        let wide = widen_all(&calls, token(), 5).expect("tách được theo hàng");
        let names: Vec<_> = wide.iter().map(|c| (c.dest(), c.lhs(), c.rhs())).collect();
        assert_eq!(
            names,
            [("q.block", "x.block", "wq"), ("o.block", "q.block", "wo")]
        );
        assert!(wide.iter().all(|c| c.out_rows() == 5));
    }

    #[test]
    fn ops_that_mix_tokens_or_ignore_them_fall_back() {
        let reduce = LoweredCall::Reduce {
            kind: mll_core::plan::ReduceKind::Sum,
            dest: "t".to_string(),
            src: "x".to_string(),
            rows: 1,
            cols: 8,
        };
        assert!(widen_all(&[reduce], token(), 5).is_none());
        assert!(widen_all(&[matmul("q", "w", "x")], token(), 5).is_none());
        assert!(widen_all(&[matmul("q", "w", "w2")], token(), 5).is_none());
        let twice = [matmul("q", "x", "w"), matmul("q", "x", "w")];
        assert!(widen_all(&twice, token(), 5).is_none());
    }
}

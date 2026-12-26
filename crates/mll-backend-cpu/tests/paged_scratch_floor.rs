//! Runner paged tự cấp scratch khi caller không
//! cấp ws (`ws` NULL, `ws_bytes` 0) phải đủ workspace cho paged_attention.
//!
//! Test `harness = false`: init BLAS trên luồng chính của tiến trình một
//! luồng như `matmul_runtime_shapes` (libtest có >1 thread nên
//! `blas_init::init` luôn bị từ chối ở điều 2(b) và cổng `require_blas_ready`
//! đóng — một `#[test]` thường sẽ dừng ở cổng và pass rỗng).

use std::ffi::c_void;
use std::panic::{AssertUnwindSafe, catch_unwind};

use mll_backend_cpu::blas_init::{WarmupBuffer, init as blas_init};
use mll_backend_cpu::dispatch::{StepRunOptions, TensorBinding, require_blas_ready, run_step};

fn paged_attn_runner_auto_scratch_large_n_tok_ok_r2_6() {
    // ws NULL, ws_bytes 0 -> runner tự cấp scratch max(1 MiB, scratch_floor_for_plan(..)),
    // mà floor hiện không tính paged_attention. Với n_tok = 140000, nhu cầu ~ 8 * n_tok > 1 MiB nên
    // trước khi sửa runner trả WorkspaceTooSmall. Hành vi đúng: Ok, mọi hàng của out = V của token 0.
    // Quy ước N > 1 theo doc của PagedOperandSpec (planner.rs): q/out [N*Hq, D], tok_seq/ctx_len
    // [N, 1], block_table [B, M], kv_write tok_seq/tok_pos [Ntok, 1]. kv_write dùng tensor riêng
    // "tok_seq_w" vì tensor "tok_seq" của attn có N hàng.
    use mll_backend_cpu::paged_pool::PoolMemory;
    use mll_core::plan::{
        KernelPath, PagedAttnCallSpec, PagedKvWriteCallSpec, PagedOperandSpec, PlanCalls,
        PlanConfig, SessionPlanInput, TensorSpec, plan_step_calls,
    };
    const N: u64 = 140_000;
    const D: u64 = 4;
    let spec = |name: &str, rows: u64, cols: u64| PagedOperandSpec {
        tensor: name.to_string(),
        rows,
        cols,
        stride0: cols as i64,
        stride1: 1,
        element_size_bytes: 4,
    };
    let kv_write = PagedKvWriteCallSpec {
        id: "pkw0".to_string(),
        op_index: 1,
        k_new: spec("k_new", 1, D),
        v_new: spec("v_new", 1, D),
        block_table: spec("block_table", 1, 2),
        tok_seq: spec("tok_seq_w", 1, 1),
        tok_pos: spec("tok_pos", 1, 1),
        h_kv: 1,
        page_tokens: 2,
    };
    let attn = PagedAttnCallSpec {
        id: "pa0".to_string(),
        op_index: 2,
        q: spec("q", N, D),
        out: spec("out", N, D),
        block_table: spec("block_table", 1, 2),
        tok_seq: spec("tok_seq", N, 1),
        ctx_len: spec("ctx_len", N, 1),
        scale: 1.0,
        h_q: 1,
        h_kv: 1,
        page_tokens: 2,
    };
    let tensors = vec![
        TensorSpec::new("k_new", 4 * D, 0, 1),
        TensorSpec::new("v_new", 4 * D, 0, 1),
        TensorSpec::new("block_table", 8, 0, 2),
        TensorSpec::new("tok_seq_w", 4, 0, 1),
        TensorSpec::new("tok_pos", 4, 0, 1),
        TensorSpec::new("q", 4 * N * D, 0, 2),
        TensorSpec::new("out", 4 * N * D, 2, 2),
        TensorSpec::new("tok_seq", 4 * N, 0, 2),
        TensorSpec::new("ctx_len", 4 * N, 0, 2),
    ];
    // Budget 64 MiB: arena khoảng 5.6 MB ở N = 140000 (q và out mỗi tensor khoảng 2.24 MB).
    let mut config = PlanConfig::train(1 << 26);
    config.declared_alignment = 64;
    config.backend_alignment = 64;
    let input = SessionPlanInput {
        config,
        kernel_path: KernelPath::Ref,
        thread_count: 1,
    };
    let plan = plan_step_calls(
        &input,
        &tensors,
        &PlanCalls {
            attns: &[attn],
            kv_writes: &[kv_write],
            ..Default::default()
        },
    )
    .expect("plan paged với n_tok = 140000 phải Ok");
    assert_eq!(plan.paged_attn_ops.len(), 1);
    assert_eq!(plan.paged_kv_write_ops.len(), 1);

    let put_f32 = |buf: &mut [u8], off: usize, vals: &[f32]| {
        for (i, v) in vals.iter().enumerate() {
            buf[off + 4 * i..off + 4 * i + 4].copy_from_slice(&v.to_ne_bytes());
        }
    };
    let put_i32 = |buf: &mut [u8], off: usize, vals: &[i32]| {
        for (i, v) in vals.iter().enumerate() {
            buf[off + 4 * i..off + 4 * i + 4].copy_from_slice(&v.to_ne_bytes());
        }
    };
    let offset_of = |name: &str| -> usize {
        plan.tensors
            .iter()
            .find(|t| t.name == name)
            .unwrap()
            .offset_bytes as usize
    };
    let mut arena = vec![0xFFu8; plan.s_step_bytes as usize];
    put_f32(&mut arena, offset_of("k_new"), &[1.0, 2.0, 3.0, 4.0]);
    put_f32(&mut arena, offset_of("v_new"), &[5.0, 6.0, 7.0, 8.0]);
    put_i32(&mut arena, offset_of("block_table"), &[0, -1]);
    put_i32(&mut arena, offset_of("tok_seq_w"), &[0]);
    put_i32(&mut arena, offset_of("tok_pos"), &[0]);
    // Mọi hàng query: q = [1,0,0,0] (tránh NaN từ sentinel 0xFF), seq 0, L = 1.
    let q_vals: Vec<f32> = (0..N).flat_map(|_| [1.0f32, 0.0, 0.0, 0.0]).collect();
    put_f32(&mut arena, offset_of("q"), &q_vals);
    put_i32(&mut arena, offset_of("tok_seq"), &vec![0i32; N as usize]);
    put_i32(&mut arena, offset_of("ctx_len"), &vec![1i32; N as usize]);

    let pool = PoolMemory::create(4096).expect("PoolMemory::create(4096) phải Ok");
    let (pool_base, pool_len) = {
        let view0 = &pool.views()[0];
        (view0.vaddr, view0.len)
    };
    // Forbidden gồm cả arena lẫn khoảng pool, như lời gọi ở ca paged_with_snapshot.
    let forbidden = vec![
        (arena.as_ptr() as usize, arena.len()),
        (pool_base, pool_len),
    ];
    let bind = |name: &str, dtype_code: i32, shape: Vec<i64>, stride: Vec<i64>| TensorBinding {
        name: name.into(),
        dtype_code,
        shape,
        stride,
    };
    let bindings = vec![
        bind("k_new", 2, vec![1, 4], vec![4, 1]),
        bind("v_new", 2, vec![1, 4], vec![4, 1]),
        bind("block_table", 6, vec![1, 2], vec![2, 1]),
        bind("tok_seq_w", 6, vec![1, 1], vec![1, 1]),
        bind("tok_pos", 6, vec![1, 1], vec![1, 1]),
        bind("q", 2, vec![N as i64, 4], vec![4, 1]),
        bind("out", 2, vec![N as i64, 4], vec![4, 1]),
        bind("tok_seq", 6, vec![N as i64, 1], vec![1, 1]),
        bind("ctx_len", 6, vec![N as i64, 1], vec![1, 1]),
    ];
    let result = unsafe {
        run_step(
            &plan,
            &bindings,
            arena.as_mut_ptr() as *mut c_void,
            &forbidden,
            std::ptr::null_mut(),
            0,
            StepRunOptions {
                pool: Some(&pool),
                ..Default::default()
            },
        )
    };
    result.expect("run_step với ws NULL phải Ok khi n_tok = 140000 (R2-6)");
    let out_off = offset_of("out");
    let read_row = |buf: &[u8], r: usize| -> [f32; 4] {
        let mut row = [0f32; 4];
        for (c, slot) in row.iter_mut().enumerate() {
            let o = out_off + (r * 4 + c) * 4;
            *slot = f32::from_ne_bytes(buf[o..o + 4].try_into().unwrap());
        }
        row
    };
    // Softmax trên một token cho trọng số 1.0 nên out = V của token 0 ở mọi hàng.
    let last = N as usize - 1;
    for r in [0, 1, last - 1, last] {
        assert_eq!(
            read_row(&arena, r),
            [5.0, 6.0, 7.0, 8.0],
            "out hàng {r} phải bằng V của token 0 (R2-6)"
        );
    }
}

fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        s.to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "panic không rõ thông điệp".to_string()
    }
}

fn main() {
    // Init BLAS trên luồng chính của tiến trình 1 luồng, trước mọi kernel.
    let mut warm = WarmupBuffer::new();
    match blas_init(&mut warm) {
        Ok(outcome) => println!("INIT blas_init Ok ({outcome:?})"),
        Err(e) => {
            println!("FAIL init_blas: init OpenBLAS lỗi: {e:?} (không skip lặng)");
            std::process::exit(2);
        }
    }
    if let Err(e) = require_blas_ready() {
        println!("FAIL init_blas: require_blas_ready sau init lỗi: {e:?}");
        std::process::exit(2);
    }
    let name = "paged_attn_runner_auto_scratch_large_n_tok_ok_r2_6";
    match catch_unwind(AssertUnwindSafe(
        paged_attn_runner_auto_scratch_large_n_tok_ok_r2_6,
    )) {
        Ok(()) => println!("PASS {name}"),
        Err(payload) => {
            println!(
                "FAIL {name}: {}",
                panic_message(&payload).replace('\n', " ")
            );
            std::process::exit(1);
        }
    }
}

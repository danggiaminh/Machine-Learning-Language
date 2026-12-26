//! Harness đo end-to-end cho phép AB affinity.
//! Đây là binary ĐO,
//! không phải test phán quyết: nó chạy đúng đường gọi thật của runtime rồi
//! in MỘT dòng JSON ở stdout với thời gian từng lần gọi để tester độc lập
//! đo lại và phán quyết.
//!
//! Quan trọng — mỗi cấu hình affinity là MỘT TIẾN TRÌNH RIÊNG: executor
//! đường fast được chốt đúng một lần mỗi tiến trình bằng `Once` phía
//! dispatch (số luồng = số lõi trong affinity tại lúc init), nên đổi
//! affinity/threads giữa chừng trong tiến trình là vô hiệu. Harness này
//! KHÔNG tự đổi affinity hay số luồng trong tiến trình; nó chỉ đọc
//! affinity hiện tại để ghi vào JSON. Tester phải chạy mỗi cấu hình bằng
//! tiến trình riêng (ví dụ `taskset -c ... ./affinity_e2e ...`).
//!
//! Đường gọi (sao chép CLI thật, tự dựng plan thay vì parse `.mll`):
//! `blas_init::init(&mut WarmupBuffer::new())` đúng một lần trên luồng
//! chính -> `plan_step` với `KernelPath` khóa theo `--route` ->
//! `verify_step` -> `open_session` với `CpuMemoryQuery` thật (callback giữ
//! chỗ cấp arena `plan.s_step_bytes.max(64)` byte) -> điền arena theo
//! `plan.tensors[].offset_bytes` -> vòng lặp `run_step` (không pool) trên
//! cùng plan/bindings/arena/ws. Vòng đo không in gì giữa chừng.
//!
//! Dữ liệu vào tất định theo `--seed`, không đọc file ngoài: với chỉ số
//! phần tử `i` và hằng muối riêng cho từng toán hạng (a: `0xA5A5...`,
//! b: `0x5A5A...`), `z0 = seed + salt + i * 0x9E3779B97F4A7C15`, trộn
//! splitmix64 (`z ^= z>>30; z *= 0xBF58476D1CE4E5B9; z ^= z>>27;
//! z *= 0x94D049BB133111EB; z ^= z>>31`), rồi `u = (z >> 11) / 2^53`
//! thuộc `[0,1)` và giá trị ghi là `2u - 1` thuộc `[-1,1)`.
//!
//! Workspace: buffer căn 64 cấp một lần trước vòng đo. Dung lượng đầu
//! 1 MiB; nếu một lời gọi đo báo `WorkspaceTooSmall` thì tăng lên lũy
//! thừa hai kế tiếp vừa đủ `needed` rồi thử lại trong chính lời gọi đó.
//! Chỉ các lần thử lại do thiếu workspace trước lần thành công đầu của
//! từng lời gọi đo mới đếm vào `ws_probe_attempts` (trần
//! `WS_MAX_PROBE_RETRIES_PER_CALL` tính theo từng lời gọi, không tính
//! tổng số lời gọi); khi workspace đã đủ, mọi lời gọi sau đi thẳng
//! không đếm thêm.
//!
//! `executor_threads`: FFI thô `mll_matmul_avx2_executor_threads` cần
//! con trỏ executor, nhưng con trỏ đó (`matmul_avx2_executor` và
//! `AVX2_EXECUTOR_ADDR`) là private phía dispatch, không lộ qua API pub
//! nào. Harness ghi `null` kèm lý do thay vì đoán số luồng thật.

use mll_backend_cpu::blas_init::{self, WarmupBuffer};
use mll_backend_cpu::dispatch::{
    DispatchError, StepRunOptions, TensorBinding, open_session, run_step,
};
use mll_backend_cpu::kernels;
use mll_backend_cpu::mem_query::CpuMemoryQuery;
use mll_core::plan::types::MatmulRoute;
use mll_core::plan::{
    CPU_FIXED_OVERHEAD_BYTES, KernelPath, MatmulCallSpec, MatmulOperandSpec, PlanConfig,
    RegionBlocks, SessionPlanInput, StepPlan, TensorSpec, plan_step, verify_step,
};
use std::env;
use std::ffi::c_void;
use std::process::ExitCode;
use std::ptr::NonNull;
use std::time::Instant;

/// Mã dtype theo `mll_common.h` (F64=1, F32=2), khớp `TensorBinding.dtype_code`
/// ở `tests/dispatch.rs`.
const DTYPE_CODE_F64: i32 = 1;
const DTYPE_CODE_F32: i32 = 2;
const WS_ALIGN: usize = 64;
const WS_MIN_CAPACITY: usize = 1 << 20;
const WS_MAX_CAPACITY: usize = 1 << 31;
const WS_MAX_PROBE_RETRIES_PER_CALL: usize = 32;
const DEFAULT_SEED: u64 = 20261213;
const EXIT_USAGE: u8 = 2;
const EXIT_ROUTE_ASSERT: u8 = 3;
const EXIT_ERROR: u8 = 1;

#[derive(Debug, Clone)]
struct Config {
    m: u64,
    n: u64,
    k: u64,
    dtype: String,
    route: String,
    iters: u64,
    prime: u64,
    seed: u64,
}

struct Fail {
    exit_code: u8,
    message: String,
}

impl Fail {
    fn error(message: String) -> Fail {
        Fail {
            exit_code: EXIT_ERROR,
            message,
        }
    }
}

impl From<String> for Fail {
    fn from(message: String) -> Fail {
        Fail::error(message)
    }
}

/// Trạng thái tích lũy cho dòng JSON kết quả (in đúng một lần ở cuối).
#[derive(Debug)]
struct Reporter {
    m: u64,
    n: u64,
    k: u64,
    dtype: String,
    route_requested: String,
    route_actual: Option<String>,
    /// `None` (JSON `null`) khi `check_route` chưa chạy tới kết luận; `true` chỉ khi nó đã đạt.
    route_assert_ok: Option<bool>,
    affinity_cores: Option<i32>,
    executor_threads: Option<i32>,
    executor_threads_note: Option<String>,
    seed: u64,
    prime: u64,
    iters: u64,
    prime_ns: Vec<u64>,
    measured_ns: Vec<u64>,
    ws_needed_bytes: Option<usize>,
    ws_capacity_bytes: Option<usize>,
    ws_probe_attempts: usize,
    planned_tensors: usize,
    s_step_bytes: u64,
    copies: usize,
    out_elements: u64,
    checksum_xor_bits: u64,
    checksum_sum_first_8: f64,
    checksum_sum_last_8: f64,
    checksum_first_value: f64,
    checksum_last_value: f64,
    error: Option<String>,
}

impl Default for Reporter {
    fn default() -> Reporter {
        Reporter {
            m: 0,
            n: 0,
            k: 0,
            dtype: "f32".to_string(),
            route_requested: "fast".to_string(),
            route_actual: None,
            route_assert_ok: None,
            affinity_cores: None,
            executor_threads: None,
            executor_threads_note: Some(
                "executor pointer khong lo qua API pub (dispatch::matmul_avx2_executor la private); FFI mll_matmul_avx2_executor_threads can con tro do nen khong goi duoc tu harness"
                    .to_string(),
            ),
            seed: DEFAULT_SEED,
            prime: 3,
            iters: 0,
            prime_ns: Vec::new(),
            measured_ns: Vec::new(),
            ws_needed_bytes: None,
            ws_capacity_bytes: None,
            ws_probe_attempts: 0,
            planned_tensors: 0,
            s_step_bytes: 0,
            copies: 0,
            out_elements: 0,
            checksum_xor_bits: 0,
            checksum_sum_first_8: 0.0,
            checksum_sum_last_8: 0.0,
            checksum_first_value: 0.0,
            checksum_last_value: 0.0,
            error: None,
        }
    }
}

impl Reporter {
    /// Dựng dòng JSON một dòng. Mọi lỗi/quyết định bất thường đều nằm ở đây
    /// hoặc `error`, stdout không chứa dòng nào khác.
    fn line(&self, ok: bool) -> String {
        let mut s = String::with_capacity(1024);
        s.push('{');
        s.push_str(&format!(
            "\"status\":{}",
            json_string(if ok { "ok" } else { "error" })
        ));
        s.push_str(&format!(
            ",\"shape\":{{\"m\":{},\"n\":{},\"k\":{}}}",
            self.m, self.n, self.k
        ));
        s.push_str(&format!(",\"dtype\":{}", json_string(&self.dtype)));
        s.push_str(&format!(
            ",\"route_requested\":{}",
            json_string(&self.route_requested)
        ));
        match &self.route_actual {
            Some(route) => {
                s.push_str(&format!(",\"route_actual\":{}", json_string(route)));
            }
            None => s.push_str(",\"route_actual\":null"),
        }
        s.push_str(&format!(
            ",\"route_assert_ok\":{}",
            match self.route_assert_ok {
                Some(true) => "true",
                Some(false) => "false",
                None => "null",
            }
        ));
        push_opt_i64(&mut s, "affinity_cores", self.affinity_cores.map(i64::from));
        push_opt_i64(
            &mut s,
            "executor_threads",
            self.executor_threads.map(i64::from),
        );
        match &self.executor_threads_note {
            Some(note) => {
                s.push_str(&format!(",\"executor_threads_note\":{}", json_string(note)));
            }
            None => s.push_str(",\"executor_threads_note\":null"),
        }
        s.push_str(&format!(",\"seed\":{}", self.seed));
        s.push_str(&format!(",\"prime\":{}", self.prime));
        s.push_str(&format!(",\"iters\":{}", self.iters));
        s.push_str(&format!(",\"prime_ns\":{}", json_u64_array(&self.prime_ns)));
        s.push_str(&format!(
            ",\"measured_ns\":{}",
            json_u64_array(&self.measured_ns)
        ));
        push_opt_i64(
            &mut s,
            "ws_needed_bytes",
            self.ws_needed_bytes.map(|v| v as i64),
        );
        push_opt_i64(
            &mut s,
            "ws_capacity_bytes",
            self.ws_capacity_bytes.map(|v| v as i64),
        );
        s.push_str(&format!(
            ",\"ws_probe_attempts\":{}",
            self.ws_probe_attempts
        ));
        s.push_str(&format!(",\"planned_tensors\":{}", self.planned_tensors));
        s.push_str(&format!(",\"s_step_bytes\":{}", self.s_step_bytes));
        s.push_str(&format!(",\"copies\":{}", self.copies));
        s.push_str(&format!(",\"out_elements\":{}", self.out_elements));
        s.push_str(&format!(
            ",\"checksum_xor_bits\":{}",
            self.checksum_xor_bits
        ));
        s.push_str(&format!(
            ",\"checksum_sum_first_8\":{}",
            json_f64(self.checksum_sum_first_8)
        ));
        s.push_str(&format!(
            ",\"checksum_sum_last_8\":{}",
            json_f64(self.checksum_sum_last_8)
        ));
        s.push_str(&format!(
            ",\"checksum_first_value\":{}",
            json_f64(self.checksum_first_value)
        ));
        s.push_str(&format!(
            ",\"checksum_last_value\":{}",
            json_f64(self.checksum_last_value)
        ));
        match &self.error {
            Some(message) => {
                s.push_str(&format!(",\"error\":{}", json_string(message)));
            }
            None => s.push_str(",\"error\":null"),
        }
        s.push('}');
        s
    }
}

fn push_opt_i64(out: &mut String, key: &str, value: Option<i64>) {
    match value {
        Some(v) => out.push_str(&format!(",\"{key}\":{v}")),
        None => out.push_str(&format!(",\"{key}\":null")),
    }
}

fn json_u64_array(values: &[u64]) -> String {
    let mut s = String::from("[");
    for (i, value) in values.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&value.to_string());
    }
    s.push(']');
    s
}

/// Số JSON hợp lệ cho mọi f64 hữu hạn; NaN/vô hạn (chỉ xảy ra nếu dữ liệu
/// tràn miền) ghi `null` thay vì làm hỏng cấu trúc JSON.
fn json_f64(value: f64) -> String {
    if value.is_finite() {
        value.to_string()
    } else {
        "null".to_string()
    }
}

fn json_string(value: &str) -> String {
    let mut s = String::with_capacity(value.len() + 2);
    s.push('"');
    for ch in value.chars() {
        match ch {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                s.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => s.push(c),
        }
    }
    s.push('"');
    s
}

fn parse_u64_flag(raw: &str, flag: &str) -> Result<u64, String> {
    raw.parse::<u64>()
        .map_err(|_| format!("gia tri cua {flag} khong phai so nguyen khong dau hop le: {raw:?}"))
}

fn parse_args(args: &[String]) -> Result<Config, String> {
    let mut m: Option<u64> = None;
    let mut n: Option<u64> = None;
    let mut k: Option<u64> = None;
    let mut dtype = "f32".to_string();
    let mut route = "fast".to_string();
    let mut iters: u64 = 1;
    let mut prime: u64 = 3;
    let mut seed: u64 = DEFAULT_SEED;
    let mut seen_dtype = false;
    let mut seen_route = false;
    let mut seen_iters = false;
    let mut seen_prime = false;
    let mut seen_seed = false;

    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        let (flag, inline_value): (&str, Option<String>) = match arg.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value.to_string())),
            _ => (arg.as_str(), None),
        };
        let take_value = |i: &mut usize, inline: Option<String>| -> Result<String, String> {
            if let Some(value) = inline {
                if value.is_empty() {
                    return Err(format!("thieu gia tri cho {flag}"));
                }
                return Ok(value);
            }
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("thieu gia tri cho {flag}"))
        };
        match flag {
            "--m" | "--n" | "--k" => {
                let value = take_value(&mut i, inline_value)?;
                let parsed = parse_u64_flag(&value, flag)?;
                let slot = match flag {
                    "--m" => &mut m,
                    "--n" => &mut n,
                    _ => &mut k,
                };
                if slot.is_some() {
                    return Err(format!("{flag} xuat hien nhieu hon mot lan"));
                }
                *slot = Some(parsed);
            }
            "--dtype" => {
                if seen_dtype {
                    return Err("--dtype xuat hien nhieu hon mot lan".to_string());
                }
                seen_dtype = true;
                dtype = take_value(&mut i, inline_value)?.to_ascii_lowercase();
            }
            "--route" => {
                if seen_route {
                    return Err("--route xuat hien nhieu hon mot lan".to_string());
                }
                seen_route = true;
                route = take_value(&mut i, inline_value)?.to_ascii_lowercase();
            }
            "--iters" => {
                if seen_iters {
                    return Err("--iters xuat hien nhieu hon mot lan".to_string());
                }
                seen_iters = true;
                iters = parse_u64_flag(&take_value(&mut i, inline_value)?, "--iters")?;
            }
            "--prime" => {
                if seen_prime {
                    return Err("--prime xuat hien nhieu hon mot lan".to_string());
                }
                seen_prime = true;
                prime = parse_u64_flag(&take_value(&mut i, inline_value)?, "--prime")?;
            }
            "--seed" => {
                if seen_seed {
                    return Err("--seed xuat hien nhieu hon mot lan".to_string());
                }
                seen_seed = true;
                seed = parse_u64_flag(&take_value(&mut i, inline_value)?, "--seed")?;
            }
            _ => {
                return Err(format!(
                    "tham so khong ro: {arg:?} (mong doi --m --n --k [--dtype f32|f64] [--route fast|ref] [--iters N] [--prime P] [--seed S])"
                ));
            }
        }
        i += 1;
    }

    let m = m.ok_or_else(|| "thieu --m".to_string())?;
    let n = n.ok_or_else(|| "thieu --n".to_string())?;
    let k = k.ok_or_else(|| "thieu --k".to_string())?;
    if m == 0 || n == 0 || k == 0 {
        return Err("--m/--n/--k phai >= 1".to_string());
    }
    if dtype != "f32" && dtype != "f64" {
        return Err(format!("--dtype chi nhan f32|f64, nhan duoc {dtype:?}"));
    }
    if route != "fast" && route != "ref" {
        return Err(format!("--route chi nhan fast|ref, nhan duoc {route:?}"));
    }
    if iters == 0 {
        return Err("--iters phai >= 1 (checksum doc out sau vong do)".to_string());
    }
    Ok(Config {
        m,
        n,
        k,
        dtype,
        route,
        iters,
        prime,
        seed,
    })
}

/// Buffer workspace căn 64 byte, cấp bằng `alloc_zeroed` với layout tường
/// minh (Vec<u8> thường không đảm bảo căn 64).
struct AlignedBuffer {
    ptr: NonNull<u8>,
    layout: std::alloc::Layout,
    len: usize,
}

impl AlignedBuffer {
    fn new(capacity_bytes: usize) -> Result<AlignedBuffer, String> {
        let rounded = capacity_bytes
            .max(WS_ALIGN)
            .div_ceil(WS_ALIGN)
            .checked_mul(WS_ALIGN)
            .ok_or_else(|| format!("workspace capacity tran so: {capacity_bytes}"))?;
        let layout = std::alloc::Layout::from_size_align(rounded, WS_ALIGN).map_err(|e| {
            format!("layout workspace khong hop le ({rounded} bytes, align {WS_ALIGN}): {e}")
        })?;
        // SAFETY: layout vừa kiểm hợp lệ; alloc_zeroed trả null hoặc vùng
        // đủ `rounded` byte đã zero và căn `WS_ALIGN`.
        let raw = unsafe { std::alloc::alloc_zeroed(layout) };
        if raw.is_null() {
            return Err(format!(
                "cap phat workspace that bai ({rounded} bytes align {WS_ALIGN})"
            ));
        }
        let ptr =
            NonNull::new(raw).ok_or_else(|| "alloc_zeroed tra null sau khi da kiem".to_string())?;
        Ok(AlignedBuffer {
            ptr,
            layout,
            len: rounded,
        })
    }

    fn as_mut_ptr(&mut self) -> *mut c_void {
        self.ptr.as_ptr() as *mut c_void
    }

    fn len(&self) -> usize {
        self.len
    }
}

impl Drop for AlignedBuffer {
    fn drop(&mut self) {
        // SAFETY: ptr/layout từ cấp phát ở `new`, chưa giải phóng lần nào.
        unsafe { std::alloc::dealloc(self.ptr.as_ptr(), self.layout) };
    }
}

/// Nhân đã kiểm tràn cho kích thước tensor (u64), kèm nhãn để báo rõ.
fn checked_mul(a: u64, b: u64, what: &str) -> Result<u64, String> {
    a.checked_mul(b)
        .ok_or_else(|| format!("kich thuoc {what} tran u64: {a} * {b}"))
}

fn to_usize(value: u64, what: &str) -> Result<usize, String> {
    usize::try_from(value).map_err(|_| format!("{what} vuot kha nang dia chi usize: {value}"))
}

fn to_i64(value: u64, what: &str) -> Result<i64, String> {
    i64::try_from(value).map_err(|_| format!("{what} vuot i64 cho shape/stride binding: {value}"))
}

fn offset_in_plan(plan: &StepPlan, name: &str) -> Result<usize, String> {
    let tensor = plan
        .tensors
        .iter()
        .find(|t| t.name == name)
        .ok_or_else(|| format!("plan thieu tensor {name}"))?;
    to_usize(tensor.offset_bytes, &format!("offset cua tensor {name}"))
}

/// Mẫu tất định theo seed (xem chú thích đầu file). Salt tách a/b để hai
/// toán hạng không trùng mẫu số.
fn pattern_value(seed: u64, salt: u64, index: u64) -> f64 {
    let mut z = seed
        .wrapping_add(salt)
        .wrapping_add(index.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    z ^= z >> 30;
    z = z.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z ^= z >> 27;
    z = z.wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    let unit = ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0);
    unit * 2.0 - 1.0
}

fn fill_pattern(
    arena: &mut [u8],
    offset: usize,
    count: usize,
    dtype_code: i32,
    seed: u64,
    salt: u64,
) -> Result<(), String> {
    let elem = if dtype_code == DTYPE_CODE_F64 { 8 } else { 4 };
    for index in 0..count {
        let at = offset
            + index
                .checked_mul(elem)
                .ok_or_else(|| "offset phan tu tran usize khi dien arena".to_string())?;
        let slice = arena
            .get_mut(at..at + elem)
            .ok_or_else(|| format!("dien arena vuot vung: byte {at}..{}", at + elem))?;
        let value = pattern_value(seed, salt, index as u64);
        if dtype_code == DTYPE_CODE_F64 {
            slice.copy_from_slice(&value.to_ne_bytes());
        } else {
            slice.copy_from_slice(&(value as f32).to_ne_bytes());
        }
    }
    Ok(())
}

fn read_value(arena: &[u8], offset: usize, index: usize, dtype_code: i32) -> Result<f64, String> {
    let elem = if dtype_code == DTYPE_CODE_F64 { 8 } else { 4 };
    let at = offset
        + index
            .checked_mul(elem)
            .ok_or_else(|| "offset phan tu tran usize khi doc out".to_string())?;
    let slice = arena
        .get(at..at + elem)
        .ok_or_else(|| format!("doc out vuot vung: byte {at}..{}", at + elem))?;
    if dtype_code == DTYPE_CODE_F64 {
        Ok(f64::from_ne_bytes(
            slice.try_into().expect("slice dung 8 byte"),
        ))
    } else {
        Ok(f64::from(f32::from_ne_bytes(
            slice.try_into().expect("slice dung 4 byte"),
        )))
    }
}

fn raw_bits(value: f64, dtype_code: i32) -> u64 {
    if dtype_code == DTYPE_CODE_F64 {
        value.to_bits()
    } else {
        (value as f32).to_bits() as u64
    }
}

/// Đọc số lõi trong affinity hiện tại của tiến trình, đúng đường dispatch
/// dùng lúc chốt executor: buffer `Vec<u64>` do caller cấp, gấp đôi số từ
/// khi C trả -1 (tối đa 8 lần), hỏng nữa thì rơi về số lõi vật lý.
/// SAFETY ở điểm gọi: con trỏ + độ dài byte là vùng mask vừa cấp; hàm C chỉ
/// đọc histogram bit trong lúc gọi, không lưu con trỏ.
fn read_affinity_cores() -> i32 {
    const WORD_BYTES: usize = core::mem::size_of::<u64>();
    // SAFETY: hàm C không tham số, chỉ trả kích thước mask khuyến nghị.
    let asked = unsafe { kernels::mll_matmul_avx2_affinity_mask_bytes() };
    let asked = if asked == 0 { 128 } else { asked };
    let mut words = asked.div_ceil(WORD_BYTES).max(1);
    let mut cores = -1;
    for _ in 0..=8 {
        let mut mask = vec![0u64; words];
        cores = unsafe {
            kernels::mll_matmul_avx2_affinity_cores(
                mask.as_mut_ptr() as *mut c_void,
                mask.len() * WORD_BYTES,
            )
        };
        if cores != -1 {
            break;
        }
        words = words.saturating_mul(2);
    }
    if cores == -1 {
        // SAFETY: hàm C không tham số, chỉ trả số lõi vật lý của máy.
        cores = unsafe { kernels::mll_matmul_avx2_physical_cores() };
    }
    cores
}

/// Gọi `run_step` một lần kèm probe workspace: nếu dispatcher
/// báo `WorkspaceTooSmall` thì tăng buffer lên lũy thừa hai vừa đủ rồi
/// gọi lại. Chỉ lần gọi THÀNH CÔNG mới trả thời gian; chỉ các lần thử lại
/// do thiếu workspace trước lần thành công đầu của lời gọi này mới đếm vào
/// `ws_probe_attempts` (bộ đếm retry là cục bộ theo lời gọi, trần
/// `WS_MAX_PROBE_RETRIES_PER_CALL` không áp lên tổng số lời gọi), `needed`
/// (khi biết) và dung lượng hiện tại đều ghi vào reporter. Lần gọi thất bại
/// không lọt vào mảng thời gian.
fn call_timed(
    plan: &StepPlan,
    bindings: &[TensorBinding],
    arena_ptr: *mut c_void,
    forbidden: &[(usize, usize)],
    ws: &mut AlignedBuffer,
    reporter: &mut Reporter,
) -> Result<u64, Fail> {
    // Bộ đếm retry cục bộ theo từng lời gọi đo: chỉ các lần báo
    // WorkspaceTooSmall trước lần thành công đầu của lời gọi này mới đếm.
    // Lời gọi thành công ngay (workspace đã đủ) không đếm, nên không có
    // trần cứng lên tổng số lời gọi prime+measured.
    let mut probe_retries = 0usize;
    loop {
        if probe_retries >= WS_MAX_PROBE_RETRIES_PER_CALL {
            return Err(Fail::error(format!(
                "probe workspace vuot {WS_MAX_PROBE_RETRIES_PER_CALL} lan thu lai do thieu ws trong mot lan goi van chua du (needed={:?}, capacity={:?}); dung do",
                reporter.ws_needed_bytes, reporter.ws_capacity_bytes
            )));
        }
        reporter.ws_capacity_bytes = Some(ws.len());
        let start = Instant::now();
        // SAFETY: plan/bindings/arena/forbidden/ws do caller giữ sống trong
        // suốt lời gọi; arena đủ `plan.s_step_bytes`, ws căn 64 và không giao
        // arena (buffer riêng); không tác nhân khác ghi vào các vùng này;
        // chạy trên luồng chính đã init BLAS.
        let result = unsafe {
            run_step(
                plan,
                bindings,
                arena_ptr,
                forbidden,
                ws.as_mut_ptr(),
                ws.len(),
                StepRunOptions::default(),
            )
        };
        let elapsed = start.elapsed();
        match result {
            Ok(()) => {
                return Ok(u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX));
            }
            Err(DispatchError::WorkspaceTooSmall { needed, .. }) => {
                probe_retries += 1;
                reporter.ws_probe_attempts += 1;
                reporter.ws_needed_bytes = Some(needed);
                if needed > WS_MAX_CAPACITY {
                    return Err(Fail::error(format!(
                        "workspace can {needed} bytes vuot tran harness {WS_MAX_CAPACITY}; dung do"
                    )));
                }
                // Lũy thừa hai kế tiếp >= needed (và >= hiện tại, để chắc tiến triển).
                let mut capacity = ws.len().max(WS_MIN_CAPACITY);
                while capacity < needed {
                    capacity = capacity.saturating_mul(2);
                }
                let mut grown = AlignedBuffer::new(capacity).map_err(|e| {
                    Fail::error(format!("cap lai workspace sau WorkspaceTooSmall: {e}"))
                })?;
                std::mem::swap(ws, &mut grown);
                reporter.ws_capacity_bytes = Some(ws.len());
            }
            Err(e) => {
                return Err(Fail::error(format!(
                    "run_step loi o lan thu {}: {e}",
                    probe_retries + 1
                )));
            }
        }
    }
}

fn route_name(route: MatmulRoute) -> &'static str {
    match route {
        MatmulRoute::Blas => "Blas",
        MatmulRoute::Own => "Own",
        MatmulRoute::OwnBatched => "OwnBatched",
    }
}

/// Dựng plan cho một matmul 2D lặp lại, theo mẫu tests/dispatch.rs:
/// a/b sống ở op 0..=1 (đọc tại chính lời gọi), out tạo ở op 1. Plan trả về
/// đã qua `verify_step`.
fn build_plan(
    cfg: &Config,
    kernel_path: KernelPath,
    elem_u64: u64,
    a_bytes: u64,
    b_bytes: u64,
    out_bytes: u64,
) -> Result<StepPlan, Fail> {
    let operand = |tensor: &str, rows: u64, cols: u64, s0: i64, s1: i64| MatmulOperandSpec {
        tensor: tensor.to_string(),
        rows,
        cols,
        stride0: s0,
        stride1: s1,
        element_size_bytes: elem_u64,
    };
    let tensors = vec![
        TensorSpec::new("a", a_bytes, 0, 1),
        TensorSpec::new("b", b_bytes, 0, 1),
        TensorSpec::new("out", out_bytes, 1, 1),
    ];
    let (n_i64, k_i64) = (
        to_i64(cfg.n, "shape cua b/out").map_err(Fail::error)?,
        to_i64(cfg.k, "shape cua a/b").map_err(Fail::error)?,
    );
    let call = MatmulCallSpec {
        id: "mm".to_string(),
        op_index: 1,
        a: operand("a", cfg.m, cfg.k, k_i64, 1),
        b: operand("b", cfg.k, cfg.n, n_i64, 1),
        out: operand("out", cfg.m, cfg.n, n_i64, 1),
    };
    let budget = a_bytes
        .saturating_add(b_bytes)
        .saturating_add(out_bytes)
        .saturating_mul(4)
        .saturating_add(1 << 32);
    let mut plan_config = PlanConfig::train(budget);
    plan_config.declared_alignment = 64;
    plan_config.backend_alignment = 64;
    let input = SessionPlanInput {
        config: plan_config,
        kernel_path,
        thread_count: 1,
    };
    let plan = plan_step(&input, &tensors, &[call])
        .map_err(|e| Fail::error(format!("plan_step that bai: {e}")))?;
    let verify_errors = verify_step(&plan);
    if let Some(first) = verify_errors.first() {
        return Err(Fail::error(format!(
            "verify_step phat hien {} loi, dau tien: {}",
            verify_errors.len(),
            first.headline()
        )));
    }
    Ok(plan)
}

/// Route thật từ plan. Khi --route fast mà planner không chốt Own (thiếu
/// điều kiện shape) thì phép đo vô nghĩa: exit khác 0, in rõ, cấm đo tiếp.
fn check_route(cfg: &Config, plan: &StepPlan, reporter: &mut Reporter) -> Result<(), Fail> {
    let effective = plan
        .matmuls
        .first()
        .ok_or_else(|| Fail::error("plan khong co matmul hieu dung nao; dung do".to_string()))?;
    reporter.route_actual = Some(route_name(effective.route).to_string());
    if cfg.route == "fast" && effective.route != MatmulRoute::Own {
        reporter.route_assert_ok = Some(false);
        return Err(Fail {
            exit_code: EXIT_ROUTE_ASSERT,
            message: format!(
                "route assert that bai: --route fast nhung plan chot route {} thay vi Own \
                 (shape M={} N={} K={}; planner chi suy Own khi min(M,N)<=64 hoac M==1 hoac N==1); dung do, khong chay matmul nao",
                route_name(effective.route),
                cfg.m,
                cfg.n,
                cfg.k
            ),
        });
    }
    reporter.route_assert_ok = Some(true);
    Ok(())
}

/// Mở session bằng query thật; callback giữ chỗ cấp arena một lần.
fn reserve_arena(plan: &StepPlan) -> Result<Vec<u8>, Fail> {
    let blocks = RegionBlocks::from_step_plan(
        plan,
        RegionBlocks {
            step_bytes: 0,
            ..Default::default()
        },
    );
    let arena_len =
        to_usize(plan.s_step_bytes.max(64), "arena_len (s_step_bytes)").map_err(Fail::error)?;
    let mut reserved_arena: Option<Vec<u8>> = None;
    open_session(&CpuMemoryQuery, &blocks, CPU_FIXED_OVERHEAD_BYTES, || {
        reserved_arena = Some(vec![0u8; arena_len]);
        Ok(())
    })
    .map_err(|e| Fail::error(format!("open_session that bai: {e}")))?;
    reserved_arena.ok_or_else(|| {
        Fail::error("reserve callback khong chay du open_session thanh cong; dung do".to_string())
    })
}

/// Điền arena theo offset planner đã chốt; out không điền (kernel ghi).
/// Trả offset của out để `record_checksum` đọc kết quả.
fn fill_inputs(
    cfg: &Config,
    plan: &StepPlan,
    arena: &mut [u8],
    dtype_code: i32,
    a_elems: u64,
    b_elems: u64,
) -> Result<usize, Fail> {
    let a_off = offset_in_plan(plan, "a").map_err(Fail::error)?;
    let b_off = offset_in_plan(plan, "b").map_err(Fail::error)?;
    let out_off = offset_in_plan(plan, "out").map_err(Fail::error)?;
    let a_count = to_usize(a_elems, "so phan tu a").map_err(Fail::error)?;
    let b_count = to_usize(b_elems, "so phan tu b").map_err(Fail::error)?;
    fill_pattern(
        arena,
        a_off,
        a_count,
        dtype_code,
        cfg.seed,
        0xA5A5_A5A5_A5A5_A5A5,
    )
    .map_err(Fail::error)?;
    fill_pattern(
        arena,
        b_off,
        b_count,
        dtype_code,
        cfg.seed,
        0x5A5A_5A5A_5A5A_5A5A,
    )
    .map_err(Fail::error)?;
    Ok(out_off)
}

/// Binding của a/b/out cho `run_step`, shape/stride lấy từ cfg.
fn matmul_bindings(cfg: &Config, dtype_code: i32) -> Result<Vec<TensorBinding>, Fail> {
    Ok(vec![
        TensorBinding {
            name: "a".to_string(),
            dtype_code,
            shape: vec![
                to_i64(cfg.m, "shape[0] cua a")?,
                to_i64(cfg.k, "shape[1] cua a")?,
            ],
            stride: vec![to_i64(cfg.k, "stride cua a")?, 1],
        },
        TensorBinding {
            name: "b".to_string(),
            dtype_code,
            shape: vec![
                to_i64(cfg.k, "shape[0] cua b")?,
                to_i64(cfg.n, "shape[1] cua b")?,
            ],
            stride: vec![to_i64(cfg.n, "stride cua b")?, 1],
        },
        TensorBinding {
            name: "out".to_string(),
            dtype_code,
            shape: vec![
                to_i64(cfg.m, "shape[0] cua out")?,
                to_i64(cfg.n, "shape[1] cua out")?,
            ],
            stride: vec![to_i64(cfg.n, "stride cua out")?, 1],
        },
    ])
}

/// Workspace cấp một lần, rồi prime và đo trên cùng plan/bindings/arena/ws.
/// Không in gì trong các vòng này. `arena` phải là vùng `reserve_arena` cấp
/// cho chính `plan`.
fn measure(
    cfg: &Config,
    plan: &StepPlan,
    bindings: &[TensorBinding],
    arena: &mut [u8],
    reporter: &mut Reporter,
) -> Result<(), Fail> {
    let forbidden = [(arena.as_ptr() as usize, arena.len())];
    let arena_ptr = arena.as_mut_ptr() as *mut c_void;

    let mut ws = AlignedBuffer::new(WS_MIN_CAPACITY)
        .map_err(|e| Fail::error(format!("cap workspace khoi dau that bai: {e}")))?;
    reporter.ws_capacity_bytes = Some(ws.len());

    for _ in 0..cfg.prime {
        let ns = call_timed(plan, bindings, arena_ptr, &forbidden, &mut ws, reporter)?;
        reporter.prime_ns.push(ns);
    }
    for _ in 0..cfg.iters {
        let ns = call_timed(plan, bindings, arena_ptr, &forbidden, &mut ws, reporter)?;
        reporter.measured_ns.push(ns);
    }
    Ok(())
}

/// Checksum của out để tester đối chiếu đúng-đắn mà không cần đọc
/// arena: XOR bit thô của các mẫu phân biệt thuộc cửa sổ đầu/cuối 8
/// phần tử, cộng tổng f64 của từng cửa sổ, mẫu phần tử đầu/cuối.
fn record_checksum(
    arena: &[u8],
    out_off: usize,
    out_elems: u64,
    dtype_code: i32,
    reporter: &mut Reporter,
) -> Result<(), Fail> {
    let out_count = to_usize(out_elems, "so phan tu out").map_err(Fail::error)?;
    if out_count == 0 {
        return Err(Fail::error(
            "out khong co phan tu nao de lay checksum".to_string(),
        ));
    }
    let window = out_count.min(8);
    let last_start = out_count - window;
    let mut sum_first = 0.0f64;
    for index in 0..window {
        sum_first += read_value(arena, out_off, index, dtype_code).map_err(Fail::error)?;
    }
    let mut sum_last = 0.0f64;
    for index in last_start..out_count {
        sum_last += read_value(arena, out_off, index, dtype_code).map_err(Fail::error)?;
    }
    let mut xor_bits: u64 = 0;
    for index in 0..window {
        xor_bits ^= raw_bits(
            read_value(arena, out_off, index, dtype_code).map_err(Fail::error)?,
            dtype_code,
        );
    }
    for index in last_start..out_count {
        if index >= window {
            xor_bits ^= raw_bits(
                read_value(arena, out_off, index, dtype_code).map_err(Fail::error)?,
                dtype_code,
            );
        }
    }
    reporter.checksum_xor_bits = xor_bits;
    reporter.checksum_sum_first_8 = sum_first;
    reporter.checksum_sum_last_8 = sum_last;
    reporter.checksum_first_value =
        read_value(arena, out_off, 0, dtype_code).map_err(Fail::error)?;
    reporter.checksum_last_value =
        read_value(arena, out_off, out_count - 1, dtype_code).map_err(Fail::error)?;
    Ok(())
}

fn run(cfg: &Config, reporter: &mut Reporter) -> Result<(), Fail> {
    let (dtype_code, elem_u64): (i32, u64) = if cfg.dtype == "f64" {
        (DTYPE_CODE_F64, 8)
    } else {
        (DTYPE_CODE_F32, 4)
    };
    let kernel_path = if cfg.route == "ref" {
        KernelPath::Ref
    } else {
        KernelPath::Fast
    };

    // Kích thước tensor thô (chưa làm tròn bởi planner), kiểm tràn u64.
    let a_elems = checked_mul(cfg.m, cfg.k, "a (M*K)").map_err(Fail::error)?;
    let b_elems = checked_mul(cfg.k, cfg.n, "b (K*N)").map_err(Fail::error)?;
    let out_elems = checked_mul(cfg.m, cfg.n, "out (M*N)").map_err(Fail::error)?;
    let a_bytes = checked_mul(a_elems, elem_u64, "a bytes").map_err(Fail::error)?;
    let b_bytes = checked_mul(b_elems, elem_u64, "b bytes").map_err(Fail::error)?;
    let out_bytes = checked_mul(out_elems, elem_u64, "out bytes").map_err(Fail::error)?;
    reporter.out_elements = out_elems;

    // 1) Init backend đúng một lần, trên luồng chính, trước mọi cấp phát
    //    của session (đúng thứ tự CLI `main.rs`).
    let mut warmup = WarmupBuffer::new();
    blas_init::init(&mut warmup)
        .map_err(|e| Fail::error(format!("blas_init::init that bai: {e:?}")))?;
    drop(warmup);

    // 2) Dựng và kiểm plan, rồi xác nhận route thật trước khi cấp arena.
    let plan = build_plan(cfg, kernel_path, elem_u64, a_bytes, b_bytes, out_bytes)?;
    reporter.planned_tensors = plan.tensors.len();
    reporter.s_step_bytes = plan.s_step_bytes;
    reporter.copies = plan.copies.len();
    check_route(cfg, &plan, reporter)?;

    // 3) Mở session và giữ chỗ arena.
    let mut arena = reserve_arena(&plan)?;

    // Affinity đọc được của tiến trình hiện tại (chỉ đọc, không đổi).
    // require_blas_ready trong open_session không còn tạo executor đường
    // fast; executor được tạo lười đúng một lần (Once) ở lần matmul route
    // Own đầu tiên, khi run_step gọi
    // dispatch_matmul_fast_checked. Bin không đổi affinity giữa chừng nên
    // executor đó dùng cùng affinity đọc ở đây.
    let affinity = read_affinity_cores();
    reporter.affinity_cores = if affinity > 0 { Some(affinity) } else { None };

    // 4) Điền a/b vào arena và dựng binding.
    let out_off = fill_inputs(cfg, &plan, &mut arena, dtype_code, a_elems, b_elems)?;
    let bindings = matmul_bindings(cfg, dtype_code)?;

    // 5) Cấp workspace, prime rồi đo.
    measure(cfg, &plan, &bindings, &mut arena, reporter)?;

    // 6) Checksum của out.
    record_checksum(&arena, out_off, out_elems, dtype_code, reporter)
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut reporter = Reporter::default();
    let cfg = match parse_args(&args) {
        Ok(cfg) => cfg,
        Err(message) => {
            reporter.error = Some(message);
            println!("{}", reporter.line(false));
            return ExitCode::from(EXIT_USAGE);
        }
    };
    reporter.m = cfg.m;
    reporter.n = cfg.n;
    reporter.k = cfg.k;
    reporter.dtype = cfg.dtype.clone();
    reporter.route_requested = cfg.route.clone();
    reporter.seed = cfg.seed;
    reporter.prime = cfg.prime;
    reporter.iters = cfg.iters;

    match run(&cfg, &mut reporter) {
        Ok(()) => {
            println!("{}", reporter.line(true));
            ExitCode::SUCCESS
        }
        Err(fail) => {
            reporter.error = Some(fail.message);
            println!("{}", reporter.line(false));
            ExitCode::from(fail.exit_code)
        }
    }
}

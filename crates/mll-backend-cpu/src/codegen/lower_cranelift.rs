//! Hạ [`Program`] xuống Cranelift thành hàm `(bufs, scalars, n)`.
//!
//! Khi CPU có AVX2, thân chính xử lý 8 phần tử mỗi vòng bằng hai vector
//! F32X4 (backend x64 của Cranelift 0.139 không hạ được giá trị vector 256
//! bit như F32X8), phần dư vô hướng. Không có AVX2 thì chỉ vô hướng.

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::immediates::Ieee32;
use cranelift_codegen::ir::{AbiParam, BlockArg, InstBuilder, MemFlagsData, Type, Value, types};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{Linkage, Module, default_libcall_names};

use super::{KernelFn, Node, Program};

/// Phần tử mỗi vector và số vector mỗi vòng của thân chính.
const LANES: i64 = 4;
const UNROLL: i64 = 2;

pub(super) fn compile(program: &Program) -> Result<KernelFn, String> {
    let fail = |e: &dyn std::fmt::Display| format!("cranelift: {e}");
    let mut flags = settings::builder();
    for (name, value) in [
        ("opt_level", "speed"),
        ("use_colocated_libcalls", "false"),
        ("is_pic", "false"),
    ] {
        flags.set(name, value).map_err(|e| fail(&e))?;
    }
    let isa = cranelift_native::builder()
        .map_err(|e| fail(&e))?
        .finish(settings::Flags::new(flags))
        .map_err(|e| fail(&e))?;
    let vector = isa
        .isa_flags()
        .iter()
        .any(|f| f.name == "has_avx2" && f.as_bool() == Some(true));
    let mut module = JITModule::new(JITBuilder::with_isa(isa, default_libcall_names()));
    let mut context = module.make_context();
    let pointer = module.target_config().pointer_type();
    for _ in 0..3 {
        context.func.signature.params.push(AbiParam::new(pointer));
    }
    let mut builder_context = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut context.func, &mut builder_context);
    emit_function(&mut b, program, pointer, vector);
    b.finalize(module.target_config());
    let id = module
        .declare_function("kernel", Linkage::Local, &context.func.signature)
        .map_err(|e| fail(&e))?;
    module
        .define_function(id, &mut context)
        .map_err(|e| fail(&e))?;
    module.finalize_definitions().map_err(|e| fail(&e))?;
    let code = module.get_finalized_function(id);
    // Giữ mã sống tới hết tiến trình: con trỏ hàm nằm trong cache toàn cục.
    std::mem::forget(module);
    // SAFETY: `code` là hàm vừa dịch với chữ ký ba tham số cỡ con trỏ, không
    // trả về, theo quy ước gọi mặc định của máy này: đúng `KernelFn`.
    Ok(unsafe { std::mem::transmute::<*const u8, KernelFn>(code) })
}

/// Giá trị dùng chung của một hàm.
struct Frame<'p> {
    program: &'p Program,
    /// Con trỏ từng buffer.
    bases: Vec<Value>,
}

impl Frame<'_> {
    /// Tính mọi nút tại offset byte `at + shift`. `scalars` và `zero` cùng kiểu
    /// `ty` (F32 hoặc F32X4).
    fn nodes(
        &self,
        b: &mut FunctionBuilder,
        scalars: &[Value],
        zero: Value,
        ty: Type,
        at: Value,
        shift: i32,
    ) -> Vec<Value> {
        let flags = MemFlagsData::new().with_notrap();
        let mut values: Vec<Value> = Vec::with_capacity(self.program.nodes.len());
        for node in &self.program.nodes {
            let value = match *node {
                Node::Load(buffer) => {
                    let address = b.ins().iadd(self.bases[buffer], at);
                    b.ins().load(ty, flags, address, shift)
                }
                Node::Scalar(k) => scalars[k],
                Node::Add(x, y) => b.ins().fadd(values[x], values[y]),
                Node::Sub(x, y) => b.ins().fsub(values[x], values[y]),
                Node::Mul(x, y) => b.ins().fmul(values[x], values[y]),
                Node::Div(x, y) => b.ins().fdiv(values[x], values[y]),
                Node::Sqrt(x) => b.ins().sqrt(values[x]),
                Node::Relu(x) => {
                    let x = values[x];
                    let below = b.ins().fcmp(FloatCC::LessThan, x, zero);
                    if ty.is_vector() {
                        let mask = b.ins().bitcast(ty, MemFlagsData::new(), below);
                        b.ins().bitselect(mask, zero, x)
                    } else {
                        b.ins().select(below, zero, x)
                    }
                }
            };
            values.push(value);
        }
        values
    }

    fn stores(&self, b: &mut FunctionBuilder, values: &[Value], at: Value, shift: i32) {
        let flags = MemFlagsData::new().with_notrap();
        for &(buffer, node) in &self.program.stores {
            let address = b.ins().iadd(self.bases[buffer], at);
            b.ins().store(flags, values[node], address, shift);
        }
    }
}

/// Offset byte của phần tử `i`.
fn byte_offset(b: &mut FunctionBuilder, i: Value) -> Value {
    let two = b.ins().iconst(types::I64, 2);
    b.ins().ishl(i, two)
}

fn emit_function(b: &mut FunctionBuilder, program: &Program, pointer: Type, vector: bool) {
    let flags = MemFlagsData::new().with_notrap();
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let [bufs, scalar_ptr, n] = [0, 1, 2].map(|k| b.block_params(entry)[k]);
    let bases = (0..program.buffers)
        .map(|k| b.ins().load(pointer, flags, bufs, (k * 8) as i32))
        .collect();
    let scalars: Vec<Value> = (0..program.scalars)
        .map(|k| b.ins().load(types::F32, flags, scalar_ptr, (k * 4) as i32))
        .collect();
    let zero = b.ins().f32const(Ieee32::with_float(0.0));
    let frame = Frame { program, bases };

    let tail = b.create_block();
    let tail_i = b.append_block_param(tail, types::I64);
    let start = b.ins().iconst(types::I64, 0);
    if vector {
        let splats: Vec<Value> = scalars
            .iter()
            .map(|&s| b.ins().splat(types::F32X4, s))
            .collect();
        let vector_zero = b.ins().splat(types::F32X4, zero);
        let step = LANES * UNROLL;
        let mask = b.ins().iconst(types::I64, -step);
        let bulk = b.ins().band(n, mask);
        let head = b.create_block();
        let i = b.append_block_param(head, types::I64);
        let body = b.create_block();
        b.ins().jump(head, &[BlockArg::Value(start)]);
        b.switch_to_block(head);
        let more = b.ins().icmp(IntCC::UnsignedLessThan, i, bulk);
        b.ins().brif(more, body, &[], tail, &[BlockArg::Value(i)]);
        b.switch_to_block(body);
        let at = byte_offset(b, i);
        let shifts = [0, (LANES * 4) as i32];
        // Đọc cả khối trước khi ghi nửa đầu.
        let halves =
            shifts.map(|shift| frame.nodes(b, &splats, vector_zero, types::F32X4, at, shift));
        for (values, shift) in halves.iter().zip(shifts) {
            frame.stores(b, values, at, shift);
        }
        let step = b.ins().iconst(types::I64, step);
        let next = b.ins().iadd(i, step);
        b.ins().jump(head, &[BlockArg::Value(next)]);
    } else {
        b.ins().jump(tail, &[BlockArg::Value(start)]);
    }

    b.switch_to_block(tail);
    let more = b.ins().icmp(IntCC::UnsignedLessThan, tail_i, n);
    let body = b.create_block();
    let exit = b.create_block();
    b.ins().brif(more, body, &[], exit, &[]);
    b.switch_to_block(body);
    let at = byte_offset(b, tail_i);
    let values = frame.nodes(b, &scalars, zero, types::F32, at, 0);
    frame.stores(b, &values, at, 0);
    let one = b.ins().iconst(types::I64, 1);
    let next = b.ins().iadd(tail_i, one);
    b.ins().jump(tail, &[BlockArg::Value(next)]);
    b.switch_to_block(exit);
    b.ins().return_(&[]);
    b.seal_all_blocks();
}

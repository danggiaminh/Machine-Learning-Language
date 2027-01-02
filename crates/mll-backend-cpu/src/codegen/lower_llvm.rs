//! Hạ [`Program`] xuống LLVM IR (C API) rồi dịch bằng ORC LLJIT: thân chính
//! dùng `<8 x float>`, chạy `default<O3>`, CPU haswell với AVX2 và FMA. Không
//! lệnh nào mang cờ `contract` nên không có phép nào bị gộp thành FMA.

use std::ffi::{CStr, CString, c_char};
use std::ptr;
use std::sync::{Mutex, OnceLock, PoisonError};

use llvm_sys::analysis::{LLVMVerifierFailureAction, LLVMVerifyModule};
use llvm_sys::core::*;
use llvm_sys::error::{LLVMDisposeErrorMessage, LLVMErrorRef, LLVMGetErrorMessage};
use llvm_sys::orc2::lljit::*;
use llvm_sys::orc2::*;
use llvm_sys::prelude::*;
use llvm_sys::target::{LLVM_InitializeNativeAsmPrinter, LLVM_InitializeNativeTarget};
use llvm_sys::target_machine::*;
use llvm_sys::transforms::pass_builder::*;
use llvm_sys::{LLVMIntPredicate, LLVMRealPredicate};

use super::{KernelFn, Node, Program};

/// Phần tử mỗi vector của thân chính.
const WIDTH: u32 = 8;
const EMPTY: *const c_char = c"".as_ptr();

struct Jit {
    lljit: LLVMOrcLLJITRef,
    /// Target machine cho pipeline tối ưu.
    machine: LLVMTargetMachineRef,
    triple: CString,
    layout: CString,
    symbols: u64,
}

// SAFETY: các con trỏ LLVM chỉ được dùng khi giữ `Mutex` của `JIT`.
unsafe impl Send for Jit {}

static JIT: OnceLock<Result<Mutex<Jit>, String>> = OnceLock::new();

pub(super) fn compile(program: &Program) -> Result<KernelFn, String> {
    let jit = JIT
        .get_or_init(|| start().map(Mutex::new))
        .as_ref()
        .map_err(Clone::clone)?;
    let mut jit = jit.lock().unwrap_or_else(PoisonError::into_inner);
    jit.symbols += 1;
    let name = CString::new(format!("mll_kernel_{}", jit.symbols)).map_err(|e| e.to_string())?;
    // SAFETY: context và module mới, chỉ luồng này dùng; `jit` đang khóa.
    unsafe {
        let context = LLVMContextCreate();
        let module = LLVMModuleCreateWithNameInContext(c"mll_codegen".as_ptr(), context);
        LLVMSetTarget(module, jit.triple.as_ptr());
        LLVMSetDataLayout(module, jit.layout.as_ptr());
        emit_function(context, module, &name, program);
        if let Err(why) = optimise(module, jit.machine) {
            LLVMDisposeModule(module);
            LLVMContextDispose(context);
            return Err(why);
        }
        // Module an toàn luồng sở hữu module và context từ đây.
        let shared = LLVMOrcCreateNewThreadSafeContextFromLLVMContext(context);
        let owned = LLVMOrcCreateNewThreadSafeModule(module, shared);
        LLVMOrcDisposeThreadSafeContext(shared);
        let dylib = LLVMOrcLLJITGetMainJITDylib(jit.lljit);
        check(LLVMOrcLLJITAddLLVMIRModule(jit.lljit, dylib, owned))?;
        let mut address: LLVMOrcExecutorAddress = 0;
        check(LLVMOrcLLJITLookup(jit.lljit, &mut address, name.as_ptr()))?;
        if address == 0 {
            return Err("llvm: symbol has no address".to_string());
        }
        // `address` là hàm vừa dịch với chữ ký (ptr, ptr, i64) không trả về,
        // đúng `KernelFn`; LLJIT sống hết tiến trình nên mã không bị giải phóng.
        Ok(std::mem::transmute::<usize, KernelFn>(address as usize))
    }
}

fn haswell_host() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("popcnt")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

fn start() -> Result<Jit, String> {
    if !haswell_host() {
        return Err("llvm: needs a CPU with AVX2 and FMA".to_string());
    }
    // SAFETY: khởi tạo target chạy một lần (trong `OnceLock`); mỗi đối tượng
    // LLVM được giao đúng một lần cho chủ mới theo C API.
    unsafe {
        if LLVM_InitializeNativeTarget() != 0 || LLVM_InitializeNativeAsmPrinter() != 0 {
            return Err("llvm: cannot initialise the native target".to_string());
        }
        let builder = LLVMOrcCreateLLJITBuilder();
        let machine_builder =
            LLVMOrcJITTargetMachineBuilderCreateFromTargetMachine(target_machine()?);
        LLVMOrcLLJITBuilderSetJITTargetMachineBuilder(builder, machine_builder);
        let mut lljit = ptr::null_mut();
        check(LLVMOrcCreateLLJIT(&mut lljit, builder))?;
        // Ký hiệu của tiến trình, nếu tầng dịch sinh lời gọi thư viện C.
        let mut generator = ptr::null_mut();
        check(LLVMOrcCreateDynamicLibrarySearchGeneratorForProcess(
            &mut generator,
            LLVMOrcLLJITGetGlobalPrefix(lljit),
            None,
            ptr::null_mut(),
        ))?;
        LLVMOrcJITDylibAddGenerator(LLVMOrcLLJITGetMainJITDylib(lljit), generator);
        let triple = CStr::from_ptr(LLVMOrcLLJITGetTripleString(lljit)).to_owned();
        let layout = CStr::from_ptr(LLVMOrcLLJITGetDataLayoutStr(lljit)).to_owned();
        Ok(Jit {
            lljit,
            machine: target_machine()?,
            triple,
            layout,
            symbols: 0,
        })
    }
}

/// # Safety
/// Target x86 của LLVM đã khởi tạo.
unsafe fn target_machine() -> Result<LLVMTargetMachineRef, String> {
    // SAFETY: chuỗi do LLVM cấp được giải phóng bằng `LLVMDisposeMessage`.
    unsafe {
        let triple = LLVMGetDefaultTargetTriple();
        let mut target = ptr::null_mut();
        let mut message = ptr::null_mut();
        let machine = if LLVMGetTargetFromTriple(triple, &mut target, &mut message) != 0 {
            Err(format!("llvm: {}", take_message(message)))
        } else {
            let machine = LLVMCreateTargetMachine(
                target,
                triple,
                c"haswell".as_ptr(),
                c"+avx2,+fma".as_ptr(),
                LLVMCodeGenOptLevel::LLVMCodeGenLevelAggressive,
                LLVMRelocMode::LLVMRelocDefault,
                LLVMCodeModel::LLVMCodeModelJITDefault,
            );
            if machine.is_null() {
                Err("llvm: cannot create the target machine".to_string())
            } else {
                Ok(machine)
            }
        };
        LLVMDisposeMessage(triple);
        machine
    }
}

/// # Safety
/// `message` là null hoặc chuỗi do LLVM cấp, chưa giải phóng; hàm giải phóng nó.
unsafe fn take_message(message: *mut c_char) -> String {
    if message.is_null() {
        return String::new();
    }
    // SAFETY: chuỗi kết thúc 0 do LLVM cấp, giải phóng đúng một lần.
    unsafe {
        let text = CStr::from_ptr(message).to_string_lossy().into_owned();
        LLVMDisposeMessage(message);
        text
    }
}

/// # Safety
/// `error` là null hoặc lỗi LLVM chưa dùng; hàm tiêu thụ nó.
unsafe fn check(error: LLVMErrorRef) -> Result<(), String> {
    if error.is_null() {
        return Ok(());
    }
    // SAFETY: `LLVMGetErrorMessage` tiêu thụ lỗi; chuỗi giải phóng một lần.
    unsafe {
        let message = LLVMGetErrorMessage(error);
        let text = CStr::from_ptr(message).to_string_lossy().into_owned();
        LLVMDisposeErrorMessage(message);
        Err(format!("llvm: {text}"))
    }
}

/// # Safety
/// `module` và `machine` còn sống và không luồng nào khác dùng.
unsafe fn optimise(module: LLVMModuleRef, machine: LLVMTargetMachineRef) -> Result<(), String> {
    // SAFETY: module và target machine còn sống; chuỗi và tùy chọn được giải phóng.
    unsafe {
        let mut message = ptr::null_mut();
        let broken = LLVMVerifyModule(
            module,
            LLVMVerifierFailureAction::LLVMReturnStatusAction,
            &mut message,
        );
        let detail = take_message(message);
        if broken != 0 {
            return Err(format!("llvm: invalid IR: {detail}"));
        }
        let options = LLVMCreatePassBuilderOptions();
        let result = check(LLVMRunPasses(
            module,
            c"default<O3>".as_ptr(),
            machine,
            options,
        ));
        LLVMDisposePassBuilderOptions(options);
        result
    }
}

/// Kiểu, builder và giá trị dùng chung của một hàm.
struct Emit<'p> {
    context: LLVMContextRef,
    module: LLVMModuleRef,
    builder: LLVMBuilderRef,
    program: &'p Program,
    f32_type: LLVMTypeRef,
    /// Con trỏ từng buffer.
    bases: Vec<LLVMValueRef>,
}

impl Emit<'_> {
    /// Địa chỉ phần tử `i` của buffer.
    ///
    /// # Safety
    /// Builder đang đứng ở một khối lệnh của hàm đang dựng; mọi giá trị LLVM thuộc cùng context còn sống.
    unsafe fn address(&self, buffer: usize, i: LLVMValueRef) -> LLVMValueRef {
        let mut index = [i];
        // SAFETY: builder đang ở một block của hàm.
        unsafe {
            LLVMBuildInBoundsGEP2(
                self.builder,
                self.f32_type,
                self.bases[buffer],
                index.as_mut_ptr(),
                1,
                EMPTY,
            )
        }
    }

    /// # Safety
    /// Builder đang đứng ở một khối lệnh của hàm đang dựng; mọi giá trị LLVM thuộc cùng context còn sống.
    unsafe fn sqrt(&self, value: LLVMValueRef) -> LLVMValueRef {
        // SAFETY: intrinsic `llvm.sqrt` nhận đúng kiểu của toán hạng.
        unsafe {
            let id = LLVMLookupIntrinsicID(c"llvm.sqrt".as_ptr(), "llvm.sqrt".len());
            let mut types = [LLVMTypeOf(value)];
            let declaration = LLVMGetIntrinsicDeclaration(self.module, id, types.as_mut_ptr(), 1);
            let signature = LLVMIntrinsicGetType(self.context, id, types.as_mut_ptr(), 1);
            let mut args = [value];
            LLVMBuildCall2(
                self.builder,
                signature,
                declaration,
                args.as_mut_ptr(),
                1,
                EMPTY,
            )
        }
    }

    /// Tính mọi nút tại phần tử `i`; `scalars` và `zero` cùng kiểu `ty`.
    ///
    /// # Safety
    /// Builder đang đứng ở một khối lệnh của hàm đang dựng; mọi giá trị LLVM thuộc cùng context còn sống.
    unsafe fn nodes(
        &self,
        scalars: &[LLVMValueRef],
        zero: LLVMValueRef,
        ty: LLVMTypeRef,
        i: LLVMValueRef,
    ) -> Vec<LLVMValueRef> {
        let b = self.builder;
        let mut values: Vec<LLVMValueRef> = Vec::with_capacity(self.program.nodes.len());
        for node in &self.program.nodes {
            // SAFETY: toán hạng là giá trị đã phát trước trong cùng block.
            let value = unsafe {
                match *node {
                    Node::Load(buffer) => {
                        let load = LLVMBuildLoad2(b, ty, self.address(buffer, i), EMPTY);
                        LLVMSetAlignment(load, 4);
                        load
                    }
                    Node::Scalar(k) => scalars[k],
                    Node::Add(x, y) => LLVMBuildFAdd(b, values[x], values[y], EMPTY),
                    Node::Sub(x, y) => LLVMBuildFSub(b, values[x], values[y], EMPTY),
                    Node::Mul(x, y) => LLVMBuildFMul(b, values[x], values[y], EMPTY),
                    Node::Div(x, y) => LLVMBuildFDiv(b, values[x], values[y], EMPTY),
                    Node::Sqrt(x) => self.sqrt(values[x]),
                    Node::Relu(x) => {
                        let below = LLVMBuildFCmp(
                            b,
                            LLVMRealPredicate::LLVMRealOLT,
                            values[x],
                            zero,
                            EMPTY,
                        );
                        LLVMBuildSelect(b, below, zero, values[x], EMPTY)
                    }
                }
            };
            values.push(value);
        }
        values
    }

    /// # Safety
    /// Builder đang đứng ở một khối lệnh của hàm đang dựng; mọi giá trị LLVM thuộc cùng context còn sống.
    unsafe fn stores(&self, values: &[LLVMValueRef], i: LLVMValueRef) {
        for &(buffer, node) in &self.program.stores {
            // SAFETY: builder đang ở block đã phát `values`.
            unsafe {
                let store = LLVMBuildStore(self.builder, values[node], self.address(buffer, i));
                LLVMSetAlignment(store, 4);
            }
        }
    }
}

/// # Safety
/// `context` và module còn sống và không luồng nào khác dùng.
unsafe fn emit_function(
    context: LLVMContextRef,
    module: LLVMModuleRef,
    name: &CStr,
    program: &Program,
) {
    // SAFETY: mọi kiểu, giá trị và block thuộc `context`/`module` này; builder
    // được giải phóng ở cuối.
    unsafe {
        let pointer = LLVMPointerTypeInContext(context, 0);
        let f32_type = LLVMFloatTypeInContext(context);
        let i32_type = LLVMInt32TypeInContext(context);
        let i64_type = LLVMInt64TypeInContext(context);
        let vector = LLVMVectorType(f32_type, WIDTH);
        let mut params = [pointer, pointer, i64_type];
        let signature = LLVMFunctionType(LLVMVoidTypeInContext(context), params.as_mut_ptr(), 3, 0);
        let function = LLVMAddFunction(module, name.as_ptr(), signature);
        let block = |label: &CStr| LLVMAppendBasicBlockInContext(context, function, label.as_ptr());
        let entry = block(c"entry");
        let bulk_head = block(c"bulk_head");
        let bulk_body = block(c"bulk_body");
        let tail_head = block(c"tail_head");
        let tail_body = block(c"tail_body");
        let exit = block(c"exit");

        let builder = LLVMCreateBuilderInContext(context);
        LLVMPositionBuilderAtEnd(builder, entry);
        let constant = |v: u64| LLVMConstInt(i64_type, v, 0);
        let bufs = LLVMGetParam(function, 0);
        let scalar_pointer = LLVMGetParam(function, 1);
        let n = LLVMGetParam(function, 2);
        let element = |ty, base, k: usize| {
            let mut index = [constant(k as u64)];
            let address = LLVMBuildInBoundsGEP2(builder, ty, base, index.as_mut_ptr(), 1, EMPTY);
            LLVMBuildLoad2(builder, ty, address, EMPTY)
        };
        let bases = (0..program.buffers)
            .map(|k| element(pointer, bufs, k))
            .collect();
        let scalars: Vec<LLVMValueRef> = (0..program.scalars)
            .map(|k| element(f32_type, scalar_pointer, k))
            .collect();
        let lane_zero = LLVMConstNull(LLVMVectorType(i32_type, WIDTH));
        let splats: Vec<LLVMValueRef> = scalars
            .iter()
            .map(|&s| {
                let poison = LLVMGetPoison(vector);
                let first =
                    LLVMBuildInsertElement(builder, poison, s, LLVMConstInt(i32_type, 0, 0), EMPTY);
                LLVMBuildShuffleVector(builder, first, poison, lane_zero, EMPTY)
            })
            .collect();
        let bulk = LLVMBuildAnd(builder, n, constant(!u64::from(WIDTH - 1)), EMPTY);
        LLVMBuildBr(builder, bulk_head);
        let emit = Emit {
            context,
            module,
            builder,
            program,
            f32_type,
            bases,
        };

        LLVMPositionBuilderAtEnd(builder, bulk_head);
        let i = LLVMBuildPhi(builder, i64_type, EMPTY);
        let more = LLVMBuildICmp(builder, LLVMIntPredicate::LLVMIntULT, i, bulk, EMPTY);
        LLVMBuildCondBr(builder, more, bulk_body, tail_head);

        LLVMPositionBuilderAtEnd(builder, bulk_body);
        // Đọc và tính cả vector trước khi ghi.
        let values = emit.nodes(&splats, LLVMConstNull(vector), vector, i);
        emit.stores(&values, i);
        let next = LLVMBuildAdd(builder, i, constant(u64::from(WIDTH)), EMPTY);
        LLVMBuildBr(builder, bulk_head);
        let mut values = [constant(0), next];
        let mut blocks = [entry, bulk_body];
        LLVMAddIncoming(i, values.as_mut_ptr(), blocks.as_mut_ptr(), 2);

        LLVMPositionBuilderAtEnd(builder, tail_head);
        let j = LLVMBuildPhi(builder, i64_type, EMPTY);
        let more = LLVMBuildICmp(builder, LLVMIntPredicate::LLVMIntULT, j, n, EMPTY);
        LLVMBuildCondBr(builder, more, tail_body, exit);

        LLVMPositionBuilderAtEnd(builder, tail_body);
        let values = emit.nodes(&scalars, LLVMConstNull(f32_type), f32_type, j);
        emit.stores(&values, j);
        let next = LLVMBuildAdd(builder, j, constant(1), EMPTY);
        LLVMBuildBr(builder, tail_head);
        let mut values = [i, next];
        let mut blocks = [bulk_head, tail_body];
        LLVMAddIncoming(j, values.as_mut_ptr(), blocks.as_mut_ptr(), 2);

        LLVMPositionBuilderAtEnd(builder, exit);
        LLVMBuildRetVoid(builder);
        LLVMDisposeBuilder(builder);
    }
}

//! Ranh giới vùng nhớ: cấp vùng căn lề, view tensor đã kiểm trên một arena mượn độc quyền,
//! descriptor kv_cache trên pool KV, và tham số chung của một lời gọi kernel.
//!
//! Ngoài module này không mã nào phải tự cộng con trỏ vào arena: [`TensorView`] chỉ dựng được
//! qua [`ArenaMut::view`], nơi kiểm khoảng byte và căn lề ở mọi build.
//!
//! Hai view cùng arena được phép chồng nhau. Kernel C tự so khoảng byte và trả `MLL_E_ALIAS`
//! trước khi ghi; kiểm thêm ở đây sẽ đổi thứ tự và mã lỗi.

use crate::cpu_features::check_fast_cpu;
use crate::dispatch::{DispatchError, debug_check_in_region, view_overrun};
use crate::ffi::{MLL_MAX_DIMS, MLL_WS_ALIGN, MllTensor};
use crate::paged_pool::{PoolMemory, tensor_byte_range};
use mll_core::dtype::DType;
use mll_core::plan::KernelPath;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::ops::{Deref, DerefMut};
use std::sync::OnceLock;

fn invalid(detail: String) -> DispatchError {
    DispatchError::DescriptorInsideArena { detail }
}

/// Vùng byte khởi tạo 0, địa chỉ đầu là bội của căn lề đã xin.
///
/// `Vec<u8>` chỉ bảo đảm căn 1 byte nên vùng xin thêm tối đa `align - 1` byte rồi bắt đầu ở
/// địa chỉ căn đầu tiên. Vùng xin với căn 1 vì khi đó hệ điều hành cấp trang 0 khi chạm tới;
/// `alloc_zeroed` với căn lề lớn thì ghi 0 cả vùng. Hết bộ nhớ (kể cả giới hạn `ulimit -v`)
/// trả `None`, không abort như `vec![0; n]`.
pub struct AlignedArena {
    buf: Vec<u8>,
    start: usize,
    len: usize,
}

impl AlignedArena {
    /// `None` khi `align` không phải lũy thừa của 2, cỡ vượt miền cấp phát, hay hệ
    /// thống không cấp được.
    pub fn zeroed(len: usize, align: u64) -> Option<AlignedArena> {
        let align = usize::try_from(align).ok()?;
        if !align.is_power_of_two() {
            return None;
        }
        let total = len.checked_add(align - 1)?;
        let layout = std::alloc::Layout::array::<u8>(total).ok()?;
        let buf = if total == 0 {
            Vec::new()
        } else {
            // SAFETY: layout có cỡ khác 0. Con trỏ khác null trỏ `total` byte 0 vừa cấp
            // bằng bộ cấp phát toàn cục với đúng layout của `Vec<u8>` sức chứa `total`.
            unsafe {
                let ptr = std::alloc::alloc_zeroed(layout);
                if ptr.is_null() {
                    return None;
                }
                Vec::from_raw_parts(ptr, total, total)
            }
        };
        let start = (buf.as_ptr() as usize).wrapping_neg() & (align - 1);
        Some(AlignedArena { buf, start, len })
    }
}

impl Deref for AlignedArena {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        &self.buf[self.start..self.start + self.len]
    }
}

impl DerefMut for AlignedArena {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.buf[self.start..self.start + self.len]
    }
}

/// Vùng căn 64 CHƯA khởi tạo, chỉ để dựng descriptor khi hỏi cỡ workspace lúc arena thật
/// chưa tồn tại; không byte nào được đọc hay ghi. Vì vậy kiểu này không cho lát `&[u8]` và
/// không dựng được [`ArenaMut`] từ nó.
pub struct ProbeRegion {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

impl ProbeRegion {
    /// Vùng dài ít nhất `len` byte (tối thiểu 64). `None` khi layout không hợp lệ hay cấp
    /// phát thất bại.
    pub fn new(len: u64) -> Option<ProbeRegion> {
        let len = usize::try_from(len.max(64)).ok()?;
        let layout = std::alloc::Layout::from_size_align(len, 64).ok()?;
        // SAFETY: layout hợp lệ, cỡ khác 0; null được kiểm ngay dưới.
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            return None;
        }
        Some(ProbeRegion { ptr, layout })
    }

    pub fn base(&self) -> *mut c_void {
        self.ptr.cast()
    }

    /// Số byte đã cấp kể từ [`ProbeRegion::base`]; không bao giờ là 0.
    pub fn size_bytes(&self) -> usize {
        self.layout.size()
    }
}

impl Drop for ProbeRegion {
    fn drop(&mut self) {
        // SAFETY: ptr từ alloc với đúng layout này, chưa thu hồi.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

/// Arena mượn độc quyền trong `'a`. `!Send`, `!Sync` (giữ con trỏ thô).
///
/// View mượn `&self`, còn lát byte cần `&mut self`: không lát nào sống cùng lúc với một view
/// mà kernel có thể ghi qua.
///
/// ```compile_fail,E0502
/// use mll_backend_cpu::region::ArenaMut;
/// let mut buf = [0u8; 8];
/// let mut arena = ArenaMut::new(&mut buf);
/// let view = arena.view("x", 0, 8, 7, &[8], &[1]).unwrap();
/// let bytes = arena.bytes();
/// let _ = (view.desc(), bytes);
/// ```
pub struct ArenaMut<'a> {
    base: *mut u8,
    len: usize,
    _arena: PhantomData<&'a mut [u8]>,
}

/// Arena mà runner nhận bằng con trỏ thô: dựng view, xóa 0 và ghi byte có kiểm khoảng. Sao chép
/// được, `!Send`, `!Sync`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ArenaPtr<'v> {
    base: *mut u8,
    len: usize,
    _arena: PhantomData<&'v ()>,
}

impl<'v> ArenaPtr<'v> {
    /// # Safety
    /// `base` trỏ vùng hợp lệ dài ít nhất `len` byte suốt `'v`. Mỗi khi một kernel chạy qua
    /// view của arena này, vùng đó phải ghi được, đã khởi tạo, không có tác nhân khác ghi
    /// vào và không có tham chiếu Rust nào sống trên nó. Lúc gọi [`ArenaPtr::zero`] và
    /// [`ArenaPtr::write_bytes`] cũng vậy, trừ việc vùng có thể chưa khởi tạo.
    pub(crate) unsafe fn from_raw(base: *mut c_void, len: u64) -> ArenaPtr<'v> {
        // Vùng hợp lệ không thể dài hơn `usize::MAX`.
        ArenaPtr::new(base.cast(), usize::try_from(len).unwrap_or(usize::MAX))
    }

    /// Bên gọi trong module bảo đảm điều kiện của [`ArenaPtr::from_raw`].
    fn new(base: *mut u8, len: usize) -> ArenaPtr<'v> {
        // Arena 0 byte không có địa chỉ nào để giữ (lát rỗng của Rust trỏ địa chỉ 1), nên đưa
        // về địa chỉ căn sẵn: plan toàn tensor rỗng vẫn chạy. Null giữ nguyên.
        let base = if len == 0 {
            base.wrapping_add(base.addr().wrapping_neg() % MLL_WS_ALIGN)
        } else {
            base
        };
        ArenaPtr {
            base,
            len,
            _arena: PhantomData,
        }
    }

    pub(crate) fn is_null(&self) -> bool {
        self.base.is_null()
    }

    /// Con trỏ tới `[offset, offset + len)`; khoảng vượt arena là lỗi.
    fn range(&self, offset: usize, len: usize) -> Result<*mut u8, DispatchError> {
        if offset.checked_add(len).is_none_or(|end| end > self.len) {
            return Err(invalid(format!(
                "byte range {offset} + {len} exceeds the {} byte arena",
                self.len
            )));
        }
        // SAFETY: `offset <= offset + len <= self.len` vừa kiểm, nên con trỏ nằm trong arena
        // hoặc ngay sau byte cuối của nó.
        Ok(unsafe { self.base.add(offset) })
    }

    /// Ghi 0 vào `[offset, offset + len)`.
    pub(crate) fn zero(&self, offset: usize, len: usize) -> Result<(), DispatchError> {
        let ptr = self.range(offset, len)?;
        // SAFETY: `range` đã kiểm khoảng nằm trong arena; vùng ghi được và không ai khác dùng
        // theo cam kết của `from_raw`.
        unsafe { ptr.write_bytes(0, len) };
        Ok(())
    }

    /// Chép `bytes` vào arena từ `offset`.
    pub(crate) fn write_bytes(&self, offset: usize, bytes: &[u8]) -> Result<(), DispatchError> {
        let ptr = self.range(offset, bytes.len())?;
        // SAFETY: như `zero`; không tham chiếu Rust nào sống trên arena nên `bytes` rời nó.
        unsafe { ptr.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len()) };
        Ok(())
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Như [`ArenaMut::view`].
    pub(crate) fn view(
        &self,
        name: &str,
        offset: u64,
        size: u64,
        dtype_code: i32,
        shape: &[i64],
        stride: &[i64],
    ) -> Result<TensorView<'v>, DispatchError> {
        let arena_len = self.len as u64;
        let slot = ViewSlot::new(name, arena_len, offset, size, dtype_code, shape, stride)?;
        self.bind(name, &slot)
    }

    /// View của `slot` trên arena này. Kiểm lại khoảng byte và căn lề phần tử, vì `slot` có thể
    /// đã dựng cho một arena khác.
    #[inline]
    pub(crate) fn bind(
        &self,
        name: &str,
        slot: &ViewSlot,
    ) -> Result<TensorView<'v>, DispatchError> {
        if slot.end > self.len || (self.base.addr() + slot.offset) & slot.align_mask != 0 {
            return Err(slot.refusal(name, self.len as u64));
        }
        Ok(TensorView {
            desc: MllTensor {
                // SAFETY: `offset <= end <= len` (bất biến của `ViewSlot` và phép so trên), nên
                // con trỏ nằm trong arena hoặc ngay sau byte cuối của nó.
                data: unsafe { self.base.add(slot.offset) }.cast(),
                ..slot.desc
            },
            _arena: PhantomData,
        })
    }

    /// Vị trí của `view`, một view của chính arena này, để gắn lại bằng [`ArenaPtr::bind`].
    /// View của arena khác cho vị trí vô nghĩa nhưng không nguy hiểm: `bind` kiểm khoảng.
    pub(crate) fn slot_of(
        &self,
        name: &str,
        view: &TensorView<'v>,
    ) -> Result<ViewSlot, DispatchError> {
        let (lo, hi) = check_structure(&view.desc, name)?;
        let offset = lo.wrapping_sub(self.base.addr());
        ViewSlot::checked(name, offset as u64, (hi - lo) as u64, view.desc)
    }
}

/// Cuối lát `[offset, offset + size)` trong arena `arena_len` byte; lát vượt arena là lỗi.
fn slice_end(name: &str, arena_len: u64, offset: u64, size: u64) -> Result<usize, DispatchError> {
    offset
        .checked_add(size)
        .filter(|&end| end <= arena_len)
        .and_then(|end| usize::try_from(end).ok())
        .ok_or_else(|| {
            invalid(format!(
                "tensor {name}: planned slice {offset} + {size} exceeds the {arena_len} byte step arena"
            ))
        })
}

/// Vị trí đã kiểm của một tensor trong arena: offset và descriptor không có con trỏ. Giữ được
/// qua nhiều lượt chạy mà không mượn arena; [`ArenaMut::bind`] gắn nó vào arena của từng lượt.
///
/// Bất biến: khoảng byte của `desc` tính từ data không quá `end - offset`, `offset <= end`,
/// `desc.data` là null, `align_mask` là cỡ phần tử của dtype (lũy thừa hai) trừ 1.
#[derive(Debug, Clone, Copy)]
pub struct ViewSlot {
    offset: usize,
    end: usize,
    align_mask: usize,
    desc: MllTensor,
}

impl ViewSlot {
    /// Kiểm như [`ArenaMut::view`], trừ căn lề, trên arena dài `arena_len` byte.
    pub fn new(
        name: &str,
        arena_len: u64,
        offset: u64,
        size: u64,
        dtype_code: i32,
        shape: &[i64],
        stride: &[i64],
    ) -> Result<ViewSlot, DispatchError> {
        let (Some((ndim, shape)), Some((_, stride)), true) =
            (pack(shape), pack(stride), shape.len() == stride.len())
        else {
            return Err(invalid(format!(
                "binding {name} has invalid shape/stride rank"
            )));
        };
        slice_end(name, arena_len, offset, size)?;
        let desc = MllTensor {
            data: std::ptr::null_mut(),
            dtype: dtype_code,
            ndim,
            shape,
            stride,
        };
        ViewSlot::checked(name, offset, size, desc)
    }

    fn checked(
        name: &str,
        offset: u64,
        size: u64,
        mut desc: MllTensor,
    ) -> Result<ViewSlot, DispatchError> {
        desc.data = std::ptr::null_mut();
        check_structure(&desc, name)?;
        if let Some(span) = view_overrun(&desc, size) {
            return Err(invalid(format!(
                "tensor {name}: view spans {span} bytes, planned slice holds {size}"
            )));
        }
        let end = slice_end(name, u64::MAX, offset, size)?;
        // `check_structure` đã chối dtype lạ.
        let elem = DType::from_code(desc.dtype).map_or(1, |d| d.size_bytes());
        debug_assert!(elem.is_power_of_two());
        Ok(ViewSlot {
            offset: end - size as usize,
            end,
            align_mask: elem - 1,
            desc,
        })
    }

    pub(crate) fn shape(&self) -> &[i64] {
        &self.desc.shape[..self.desc.ndim as usize]
    }

    pub(crate) fn dtype_code(&self) -> i32 {
        self.desc.dtype
    }

    /// Vì sao [`ArenaPtr::bind`] chối vị trí này trên arena `arena_len` byte.
    #[cold]
    fn refusal(&self, name: &str, arena_len: u64) -> DispatchError {
        let (offset, size) = (self.offset as u64, (self.end - self.offset) as u64);
        match slice_end(name, arena_len, offset, size) {
            Err(error) => error,
            Ok(_) => invalid(format!(
                "tensor {name}: address is not aligned to its {} byte element",
                self.align_mask + 1
            )),
        }
    }
}

/// Arena dài ít nhất `needed` byte và, khi cần byte nào, bắt đầu ở bội của [`MLL_WS_ALIGN`].
fn check_region(what: &str, addr: usize, len: usize, needed: u64) -> Result<usize, DispatchError> {
    let needed = usize::try_from(needed)
        .ok()
        .filter(|&needed| needed <= len)
        .ok_or_else(|| invalid(format!("{what} holds {len} bytes, the plan needs {needed}")))?;
    if needed > 0 && !addr.is_multiple_of(MLL_WS_ALIGN) {
        return Err(invalid(format!(
            "{what} is not aligned to {MLL_WS_ALIGN} bytes"
        )));
    }
    Ok(needed)
}

/// Vùng chỉ dùng để hỏi cỡ workspace: lát byte có thật, hay [`ProbeRegion`] khi arena chưa cấp.
/// Không byte nào của nó được đọc hay ghi.
#[derive(Debug, Clone, Copy)]
pub struct QueryArena<'a>(ArenaPtr<'a>);

impl<'a> QueryArena<'a> {
    pub(crate) fn len(&self) -> usize {
        self.0.len
    }

    /// `bytes` byte đầu, sau khi kiểm độ dài và căn 64.
    ///
    /// # Safety
    /// Không đọc hay ghi byte nào qua kết quả: không kernel nào chạy trên view của nó, không gọi
    /// [`ArenaPtr::zero`] và [`ArenaPtr::write_bytes`]. Chỉ dựng view và gọi hàm `*_workspace`.
    pub(crate) unsafe fn prefix(
        &self,
        what: &str,
        bytes: u64,
    ) -> Result<ArenaPtr<'a>, DispatchError> {
        let len = check_region(what, self.0.base.addr(), self.0.len, bytes)?;
        Ok(ArenaPtr::new(self.0.base, len))
    }
}

impl<'a> From<&'a [u8]> for QueryArena<'a> {
    fn from(arena: &'a [u8]) -> QueryArena<'a> {
        QueryArena(ArenaPtr::new(arena.as_ptr().cast_mut(), arena.len()))
    }
}

impl<'a> From<&'a ProbeRegion> for QueryArena<'a> {
    fn from(region: &'a ProbeRegion) -> QueryArena<'a> {
        QueryArena(ArenaPtr::new(region.ptr, region.size_bytes()))
    }
}

impl<'a> ArenaMut<'a> {
    pub fn new(arena: &'a mut [u8]) -> ArenaMut<'a> {
        ArenaMut {
            base: arena.as_mut_ptr(),
            len: arena.len(),
            _arena: PhantomData,
        }
    }

    /// `(địa chỉ đầu, số byte)`, đúng dạng một mục của danh sách `forbidden`.
    pub fn addr_range(&self) -> (usize, usize) {
        (self.base.addr(), self.len)
    }

    /// `bytes` byte đầu của arena cho runner, sau khi kiểm độ dài và căn 64. Kết quả mượn `&self`
    /// nên không lát byte nào của arena sống cùng lúc với nó.
    pub(crate) fn prefix(&self, what: &str, bytes: u64) -> Result<ArenaPtr<'_>, DispatchError> {
        let len = check_region(what, self.base.addr(), self.len, bytes)?;
        Ok(ArenaPtr::new(self.base, len))
    }

    /// Đổi callback đọc cả arena sang dạng `(op_index, tên)` của runner.
    pub(crate) fn op_callback<'c>(
        &'c self,
        callback: &'c mut dyn FnMut(u32, &str, &[u8]),
    ) -> impl FnMut(u32, &str) + 'c {
        move |op_index, name| {
            // SAFETY: arena mượn độc quyền suốt `'a` và đã khởi tạo. Runner gọi callback trên
            // luồng này, giữa hai op, khi mọi kernel (kể cả luồng phụ của nó) đã xong, nên không
            // ai ghi arena trong lời gọi; lát không sống quá lời gọi, và callback không với tới
            // `ArenaPtr` nào của arena này.
            let bytes = unsafe { std::slice::from_raw_parts(self.base, self.len) };
            callback(op_index, name, bytes);
        }
    }

    pub fn bytes(&mut self) -> &[u8] {
        self.bytes_mut()
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        // SAFETY: `base`, `len` lấy từ `&'a mut [u8]` còn được mượn suốt `'a`. `&mut self`
        // nghĩa là không còn `TensorView` nào (chúng mượn `&self`) và không lát nào khác.
        unsafe { std::slice::from_raw_parts_mut(self.base, self.len) }
    }

    /// View của tensor `name` trong lát `[offset, offset + size)` byte của arena.
    ///
    /// Thứ tự kiểm: hạng; lát nằm trong arena; cấu trúc descriptor (`tensor_byte_range`: shape
    /// âm, stride âm, dtype lạ, tràn số); view nằm trong lát; địa chỉ đầu căn theo phần tử.
    /// Sai bước nào cũng là [`DispatchError::DescriptorInsideArena`]. Căn lề kiểm cả với view
    /// rỗng, để kernel không bao giờ nhận con trỏ lệch căn.
    pub fn view<'v>(
        &'v self,
        name: &str,
        offset: u64,
        size: u64,
        dtype_code: i32,
        shape: &[i64],
        stride: &[i64],
    ) -> Result<TensorView<'v>, DispatchError> {
        ArenaPtr::<'v>::new(self.base, self.len).view(name, offset, size, dtype_code, shape, stride)
    }

    /// View của một vị trí đã kiểm, cho vòng lặp dựng lại cùng view ở mỗi bước. Chỉ còn so khoảng
    /// byte với độ dài arena này và căn lề phần tử, nên `slot` dựng cho arena khác là lỗi chứ
    /// không trỏ ra ngoài. `name` chỉ dùng trong lỗi.
    #[inline]
    pub fn bind<'v>(
        &'v self,
        name: &str,
        slot: &ViewSlot,
    ) -> Result<TensorView<'v>, DispatchError> {
        ArenaPtr::<'v>::new(self.base, self.len).bind(name, slot)
    }
}

/// Hạng và mảng cố định đệm 0; `None` khi quá [`MLL_MAX_DIMS`] chiều.
fn pack(values: &[i64]) -> Option<(i32, [i64; MLL_MAX_DIMS])> {
    let mut packed = [0i64; MLL_MAX_DIMS];
    packed.get_mut(..values.len())?.copy_from_slice(values);
    Some((values.len() as i32, packed))
}

fn check_structure(desc: &MllTensor, name: &str) -> Result<(usize, usize), DispatchError> {
    tensor_byte_range(desc).map_err(|status| {
        invalid(format!(
            "tensor {name}: malformed descriptor (kernel status {status})"
        ))
    })
}

/// Stride hàng-chính liền; chiều 0 tính như 1, tích bão hòa.
pub(crate) fn contiguous_stride(shape: &[i64]) -> [i64; MLL_MAX_DIMS] {
    let mut stride = [0i64; MLL_MAX_DIMS];
    let mut acc = 1i64;
    for (slot, &dim) in stride.iter_mut().zip(shape).rev() {
        *slot = acc;
        acc = acc.saturating_mul(dim.max(1));
    }
    stride
}

/// Descriptor đã kiểm của một tensor trong arena: khoảng byte nằm trong lát của nó và địa chỉ
/// đầu căn theo phần tử. `!Send`, `!Sync` (descriptor giữ con trỏ thô).
///
/// Sao chép được: các bản sao và các view khác có thể trỏ cùng byte, không kiểu nào ở đây cho
/// tham chiếu Rust vào những byte đó.
#[derive(Debug, Clone, Copy)]
pub struct TensorView<'v> {
    desc: MllTensor,
    _arena: PhantomData<&'v ()>,
}

impl<'v> TensorView<'v> {
    pub fn desc(&self) -> &MllTensor {
        &self.desc
    }

    pub fn shape(&self) -> &[i64] {
        &self.desc.shape[..self.desc.ndim as usize]
    }

    pub fn stride(&self) -> &[i64] {
        &self.desc.stride[..self.desc.ndim as usize]
    }

    /// Cùng data và dtype với shape, stride khác. Khoảng byte mới phải nằm trong khoảng cũ;
    /// kiểm ở mọi build.
    pub fn reshaped(
        &self,
        shape: &[i64],
        stride: &[i64],
        what: &str,
    ) -> Result<TensorView<'v>, DispatchError> {
        let (Some((ndim, shape)), Some((_, stride)), true) =
            (pack(shape), pack(stride), shape.len() == stride.len())
        else {
            return Err(invalid(format!("{what}: invalid shape/stride rank")));
        };
        let desc = MllTensor {
            ndim,
            shape,
            stride,
            ..self.desc
        };
        let (_, old_hi) = check_structure(&self.desc, what)?;
        // Hai khoảng cùng bắt đầu ở `data`, nên chỉ cần so đầu cuối.
        let (lo, hi) = check_structure(&desc, what)?;
        if hi > old_hi {
            return Err(invalid(format!(
                "{what}: reshaped view spans {} bytes, original spans {}",
                hi - lo,
                old_hi - lo
            )));
        }
        Ok(TensorView {
            desc,
            _arena: PhantomData,
        })
    }

    /// Về 1-D `[numel]`; view nhiều chiều phải liền hàng-chính. View rỗng không có địa chỉ nào
    /// để giữ thứ tự nên luôn phẳng hóa được, bất kể stride.
    pub fn flatten_contiguous(&self, what: &str) -> Result<TensorView<'v>, DispatchError> {
        let shape = self.shape();
        if shape.len() == 1 {
            return Ok(*self);
        }
        let numel = shape
            .iter()
            .try_fold(1i64, |acc, &dim| acc.checked_mul(dim))
            .ok_or_else(|| invalid(format!("{what} numel overflow")))?;
        if numel != 0 && contiguous_stride(shape) != self.desc.stride {
            return Err(invalid(format!(
                "{what} binding must be contiguous to flatten to 1-D"
            )));
        }
        self.reshaped(&[numel], &[1], what)
    }

    /// Chiều cuối `D` thành vector liền `[D]` bắt đầu ở cùng data: kernel norm đòi weight, bias
    /// 1-D còn binding giữ shape khai báo `[1, D]`. View 1-D hay 0-D giữ nguyên.
    pub fn last_dim_vector(&self, what: &str) -> Result<TensorView<'v>, DispatchError> {
        match self.shape() {
            &[_, .., d] => self.reshaped(&[d], &[1], what),
            _ => Ok(*self),
        }
    }

    /// `[1, n]` thành `[n]` cùng stride cột; dạng khác giữ nguyên để kernel chối.
    pub fn squeeze_unit_row(&self) -> Result<TensorView<'v>, DispatchError> {
        match (self.shape(), self.stride()) {
            (&[1, n], &[_, step]) => self.reshaped(&[n], &[step], "squeeze unit row"),
            _ => Ok(*self),
        }
    }

    /// Tách chiều cuối `C` của view 2-D thành `[parts, C / parts]` cho kernel rope; `heads == 1`
    /// giữ nguyên. Bảng cos, sin có `parts = 1`: kernel phát nó cho mọi head.
    pub fn rope_head_view(&self, heads: u64, parts: u64) -> Result<TensorView<'v>, DispatchError> {
        if heads == 1 {
            return Ok(*self);
        }
        let parts = i64::try_from(parts).unwrap_or(0);
        let (rows, width, row_step, step) = match (self.shape(), self.stride()) {
            (&[rows, cols], &[row_step, step]) if parts >= 1 && cols % parts == 0 => {
                (rows, cols / parts, row_step, step)
            }
            _ => {
                return Err(invalid(format!(
                    "rope: cannot split a {}-D tensor with last dimension {} into {parts} heads",
                    self.desc.ndim, self.desc.shape[1]
                )));
            }
        };
        let head_step = width
            .checked_mul(step)
            .ok_or_else(|| invalid("rope: head stride overflows i64".to_string()))?;
        self.reshaped(
            &[rows, parts, width],
            &[row_step, head_step, step],
            "rope heads",
        )
    }

    /// View phẳng liền `[N * heads, D]`, hoặc `[N, heads * D]` khi `rows == tokens`, thành
    /// `[N, heads, D]` cho kernel paged. Trả kèm `(N, D)`.
    pub fn paged_heads(
        &self,
        heads: i64,
        tokens: i64,
        expected_d: Option<i64>,
        call_id: &str,
        role: &str,
    ) -> Result<(TensorView<'v>, i64, i64), DispatchError> {
        let bad = |detail: String| invalid(format!("paged call {call_id}: {role} {detail}"));
        if heads < 1 {
            return Err(bad(format!("heads must be >= 1, got {heads}")));
        }
        let &[rows, cols] = self.shape() else {
            return Err(bad(format!(
                "binding must be 2-D for flat-to-3-D conversion (ndim {})",
                self.desc.ndim
            )));
        };
        // `rows` của dạng `[N * heads, D]` khác N khi heads > 1 nên hai dạng không lẫn.
        let row_per_token = heads > 1 && tokens > 0 && rows == tokens && cols % heads == 0;
        let d = if row_per_token { cols / heads } else { cols };
        if d < 1 {
            return Err(bad(format!("binding D must be >= 1, got {d}")));
        }
        if let Some(expected) = expected_d
            && d != expected
        {
            return Err(bad(format!(
                "binding D {d} differs from D {expected} of the first operand"
            )));
        }
        if self.stride() != [cols, 1] {
            return Err(bad(format!(
                "binding must be contiguous [rows, {cols}] stride [{cols}, 1], got stride {:?}",
                self.desc.stride
            )));
        }
        if !row_per_token && rows % heads != 0 {
            return Err(bad(format!(
                "rows {rows} is not a multiple of heads {heads}"
            )));
        }
        let token_step = heads.checked_mul(d).ok_or_else(|| {
            bad(format!(
                "stride heads*D overflows i64 (heads {heads}, D {d})"
            ))
        })?;
        let n = if row_per_token { rows } else { rows / heads };
        let view = self.reshaped(&[n, heads, d], &[token_step, d, 1], role)?;
        Ok((view, n, d))
    }

    /// Cột liền `[N, 1]` stride `[1, 1]` thành `[N]` cho các toán hạng theo token của kernel
    /// paged; `N` phải bằng `expected_n` (số token tính từ toán hạng đầu).
    pub fn paged_column(
        &self,
        expected_n: i64,
        call_id: &str,
        role: &str,
    ) -> Result<TensorView<'v>, DispatchError> {
        let bad = |detail: String| invalid(format!("paged call {call_id}: {role} {detail}"));
        let (&[rows, 1], &[1, 1]) = (self.shape(), self.stride()) else {
            return Err(bad(format!(
                "binding must be contiguous [N, 1] stride [1, 1] for 2-D-to-1-D conversion (ndim {}, shape {:?}, stride {:?})",
                self.desc.ndim, self.desc.shape, self.desc.stride
            )));
        };
        if rows != expected_n {
            return Err(bad(format!(
                "rows {rows} differ from token count {expected_n} computed from the first operand"
            )));
        }
        self.reshaped(&[rows], &[1], role)
    }
}

/// Pool KV của một lượt chạy: quyền cho kernel đọc và ghi vùng của pool. `!Send`, `!Sync`.
///
/// [`PoolMemory`] chia sẻ được giữa các luồng, nên mượn `&PoolMemory` không đủ để loại hai kernel
/// chạy cùng lúc trên một pool: dựng từ đó là hàm unsafe, còn từ `&mut PoolMemory` thì an toàn.
#[derive(Clone, Copy)]
pub(crate) struct KvPool<'p> {
    pool: &'p PoolMemory,
    _not_send: PhantomData<*const ()>,
}

impl<'p> KvPool<'p> {
    /// # Safety
    /// Mỗi khi một kernel chạy qua [`KvCacheView`] của pool này, không tác nhân khác (luồng
    /// khác, tiến trình khác giữ cùng memfd) ghi vào vùng của pool, và không có tham chiếu Rust
    /// nào sống trên nó.
    pub(crate) unsafe fn from_shared(pool: &'p PoolMemory) -> KvPool<'p> {
        KvPool {
            pool,
            _not_send: PhantomData,
        }
    }

    /// Mượn độc quyền cả pool suốt `'p`: không luồng nào khác của tiến trình chạy kernel trên nó,
    /// và lát Rust chỉ dựng được từ con trỏ view bằng mã unsafe của bên khác. Bản sao fd
    /// ([`PoolMemory::memfd`]) ghi được vào file, nhưng nội dung pool không quyết định địa chỉ
    /// nào mà kernel chạm tới.
    pub(crate) fn from_exclusive(pool: &'p mut PoolMemory) -> KvPool<'p> {
        KvPool {
            pool,
            _not_send: PhantomData,
        }
    }

    /// Descriptor `kv_cache [P, 2, T, Hkv, D]` liền trên view 0 của pool (view mặc định phủ cả
    /// file), không phải tensor trong arena. `T` là `page_tokens`; `P` là số trang
    /// `2*T*Hkv*D*elem` byte nằm trọn trong view, phần dư ở cuối không thuộc trang nào.
    ///
    /// Tham số ngoài miền, tràn số, pool không có view hay không đủ một trang đều là
    /// [`DispatchError::DescriptorInsideArena`]; view hết hạn là [`DispatchError::Pool`].
    pub(crate) fn cache_view(
        &self,
        dtype_code: i32,
        h_kv: u64,
        page_tokens: u64,
        d: i64,
        call_id: &str,
        op_name: &str,
    ) -> Result<KvCacheView<'p>, DispatchError> {
        let bad = |detail: String| invalid(format!("{op_name} {call_id}: {detail}"));
        let h_kv_i =
            i64::try_from(h_kv).map_err(|_| bad(format!("h_kv {h_kv} does not fit i64")))?;
        let t_i = i64::try_from(page_tokens)
            .map_err(|_| bad(format!("page_tokens {page_tokens} does not fit i64")))?;
        if h_kv_i < 1 || t_i < 1 || d < 1 {
            return Err(bad(format!(
                "h_kv/page_tokens/D must be >= 1, got h_kv {h_kv_i}, T {t_i}, D {d}"
            )));
        }
        let elem_bytes = DType::from_code(dtype_code)
            .map(|dtype| dtype.size_bytes() as u64)
            .ok_or_else(|| bad(format!("unknown dtype code {dtype_code} for kv_cache")))?;
        let step = |value: i64, times: i64, what: &str| {
            value.checked_mul(times).ok_or_else(|| {
                bad(format!(
                    "kv_cache stride for {what} overflows i64 (h_kv {h_kv_i}, T {t_i}, D {d})"
                ))
            })
        };
        let stride_t = step(h_kv_i, d, "T")?;
        let stride_kv = step(t_i, stride_t, "K/V (dim 1)")?;
        let stride_p = step(2, stride_kv, "P")?;
        // Tích của các số dương nên đổi sang u64 không đổi giá trị.
        let page_elems = stride_p.unsigned_abs();
        let page_bytes = page_elems.checked_mul(elem_bytes).ok_or_else(|| {
            bad(format!(
                "kv_cache page byte size overflows u64 (elements {page_elems}, elem {elem_bytes})"
            ))
        })?;
        let Some(view0) = self.pool.views().first() else {
            return Err(bad("pool has no views to build kv_cache from".to_string()));
        };
        let view_len = view0.len as u64;
        let pages = view_len / page_bytes;
        if pages == 0 {
            return Err(bad(format!(
                "kv_cache P=0 (pool view {view_len} bytes holds no page of {page_bytes} bytes for T {t_i}, h_kv {h_kv_i}, D {d}, elem {elem_bytes})"
            )));
        }
        let p_i = i64::try_from(pages)
            .map_err(|_| bad(format!("kv_cache page count {pages} does not fit i64")))?;
        let desc = MllTensor {
            data: self.pool.view_ptr(view0)?.cast(),
            dtype: dtype_code,
            ndim: 5,
            shape: [p_i, 2, t_i, h_kv_i, d, 0, 0, 0],
            stride: [stride_p, stride_kv, stride_t, d, 1, 0, 0, 0],
        };
        // `P * page_bytes <= view0.len` theo phép chia ở trên.
        let base = view0.vaddr as *const c_void;
        debug_check_in_region(&desc, base, 0, view0.len, format_args!("kv_cache"));
        Ok(KvCacheView {
            pool: self.pool,
            desc,
        })
    }
}

/// Descriptor kv_cache đã kiểm, đi kèm đúng pool nó trỏ vào: kiểm alias vật lý của kernel
/// không thể nhận nhầm pool khác.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KvCacheView<'p> {
    pool: &'p PoolMemory,
    desc: MllTensor,
}

impl<'p> KvCacheView<'p> {
    pub(crate) fn desc(&self) -> &MllTensor {
        &self.desc
    }

    pub(crate) fn pool(&self) -> &'p PoolMemory {
        self.pool
    }
}

/// Workspace của một lượt chạy; `len` là 0 thì runner tự cấp.
pub(crate) struct Workspace<'a> {
    ptr: *mut c_void,
    len: usize,
    _ws: PhantomData<&'a mut [u8]>,
}

impl<'a> Workspace<'a> {
    pub(crate) fn new(ws: &'a mut [u8]) -> Workspace<'a> {
        Workspace {
            ptr: ws.as_mut_ptr().cast(),
            len: ws.len(),
            _ws: PhantomData,
        }
    }

    /// Như [`Workspace::new`], chối lát khác rỗng lệch căn 64.
    pub(crate) fn aligned(ws: &'a mut [u8]) -> Result<Workspace<'a>, DispatchError> {
        check_region("workspace", ws.as_ptr().addr(), ws.len(), ws.len() as u64)?;
        Ok(Workspace::new(ws))
    }

    /// # Safety
    /// Suốt `'a`, `ptr` null hoặc trỏ vùng ghi được dài ít nhất `len` byte, không giao arena của
    /// view nào truyền vào lời gọi kernel, và không tác nhân khác đọc hay ghi nó khi một kernel
    /// đang chạy.
    pub(crate) unsafe fn from_raw(ptr: *mut c_void, len: usize) -> Workspace<'a> {
        Workspace {
            ptr,
            len,
            _ws: PhantomData,
        }
    }

    pub(crate) fn is_absent(&self) -> bool {
        self.ptr.is_null() || self.len == 0
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    /// Đủ `needed` byte ở địa chỉ căn 64.
    pub(crate) fn fits(&self, needed: usize) -> bool {
        needed == 0
            || (!self.ptr.is_null()
                && self.len >= needed
                && self.ptr.addr().is_multiple_of(MLL_WS_ALIGN))
    }

    pub(crate) fn addr_range(&self) -> (usize, usize) {
        (self.ptr.addr(), self.len)
    }
}

/// Tham số chung của một lời gọi kernel: làn, các khoảng cấm đặt descriptor, và workspace.
///
/// Workspace mượn độc quyền nên không thể giao với arena của [`TensorView`] nào còn sống. Độ
/// dài và căn 64 của nó do `workspace_ptr_and_needed` kiểm theo từng kernel, như trước.
///
/// Phương thức gọi kernel (một phương thức mỗi kernel) nằm ở `kernel_call.rs`.
pub struct CallEnv<'a> {
    path: KernelPath,
    forbidden: &'a [(usize, usize)],
    /// Con trỏ thô thay vì lát: workspace của runner có thể chưa khởi tạo.
    ws: *mut c_void,
    ws_bytes: usize,
    _ws: PhantomData<&'a mut [u8]>,
}

impl<'a> CallEnv<'a> {
    /// Làn fast bị chối (N-0039) khi CPU thiếu AVX2, FMA hay F16C: kernel của nó sẽ SIGILL.
    pub fn new(
        path: KernelPath,
        forbidden: &'a [(usize, usize)],
        ws: &'a mut [u8],
    ) -> Result<CallEnv<'a>, DispatchError> {
        CallEnv::with_workspace(path, forbidden, Workspace::new(ws))
    }

    /// Như [`CallEnv::new`] với workspace của runner.
    pub(crate) fn with_workspace(
        path: KernelPath,
        forbidden: &'a [(usize, usize)],
        ws: Workspace<'a>,
    ) -> Result<CallEnv<'a>, DispatchError> {
        check_path(path)?;
        Ok(CallEnv {
            path,
            forbidden,
            ws: ws.ptr,
            ws_bytes: if ws.ptr.is_null() { 0 } else { ws.len },
            _ws: PhantomData,
        })
    }

    pub fn path(&self) -> KernelPath {
        self.path
    }

    pub fn forbidden(&self) -> &'a [(usize, usize)] {
        self.forbidden
    }

    /// Tách `bytes` byte đầu của workspace làm arena tạm; phần còn lại là workspace của các lời
    /// gọi kernel sau đó, nên hai phần rời nhau. Workspace ngắn hơn là
    /// [`DispatchError::WorkspaceTooSmall`].
    ///
    /// Arena tạm có thể chưa khởi tạo: bên gọi phải để một kernel ghi đủ một ô rồi mới cho
    /// kernel khác đọc ô đó.
    pub(crate) fn split_arena(
        self,
        bytes: usize,
    ) -> Result<(ArenaPtr<'a>, CallEnv<'a>), DispatchError> {
        let Some(rest) = self.ws_bytes.checked_sub(bytes) else {
            return Err(DispatchError::WorkspaceTooSmall {
                needed: bytes,
                provided: self.ws_bytes,
            });
        };
        let arena = ArenaPtr::new(self.ws.cast(), bytes);
        // SAFETY: `bytes <= ws_bytes` vừa kiểm, nên con trỏ nằm trong workspace hoặc ngay sau
        // byte cuối của nó.
        let ws = unsafe { self.ws.cast::<u8>().add(bytes) }.cast();
        let env = CallEnv {
            ws,
            ws_bytes: rest,
            ..self
        };
        Ok((arena, env))
    }

    /// Con trỏ và độ dài workspace để truyền cho `dispatch_*_checked`.
    pub fn workspace(&mut self) -> (*mut c_void, usize) {
        (self.ws, self.ws_bytes)
    }

    /// `(làn, khoảng cấm, workspace, số byte workspace)`, đúng thứ tự tham số cuối của
    /// `dispatch_*_checked`.
    pub(crate) fn parts(&mut self) -> (KernelPath, &'a [(usize, usize)], *mut c_void, usize) {
        (self.path, self.forbidden, self.ws, self.ws_bytes)
    }
}

/// Làn fast cần đủ cờ CPU; làn ref luôn chạy được.
pub(crate) fn check_path(path: KernelPath) -> Result<(), DispatchError> {
    match path {
        KernelPath::Ref => Ok(()),
        KernelPath::Fast => {
            // Cờ CPU không đổi trong một tiến trình: dò một lần, lỗi vẫn dựng đủ tên cờ thiếu.
            static FAST_OK: OnceLock<bool> = OnceLock::new();
            #[cfg(test)]
            if let Some(probe) = tests::CPU_PROBE.get() {
                return check_fast_cached(&OnceLock::new(), probe);
            }
            check_fast_cached(&FAST_OK, check_fast_cpu)
        }
    }
}

#[inline]
fn check_fast_cached(
    ok: &OnceLock<bool>,
    probe: impl Fn() -> Result<(), Vec<&'static str>>,
) -> Result<(), DispatchError> {
    if *ok.get_or_init(|| probe().is_ok()) {
        return Ok(());
    }
    check_fast(probe())
}

fn check_fast(features: Result<(), Vec<&'static str>>) -> Result<(), DispatchError> {
    features.map_err(|missing| DispatchError::InitNotReady {
        code: mll_core::codes::consts::N_0039,
        headline: format!(
            "the fast kernel path needs AVX2, FMA, F16C and OS YMM state; missing: {}",
            missing.join(", ")
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::{AlignedArena, ArenaPtr, CallEnv, DispatchError, check_fast};
    use crate::ffi::MLL_WS_ALIGN;
    use mll_core::dtype::DType;
    use mll_core::plan::KernelPath;
    use std::cell::Cell;

    type CpuProbe = fn() -> Result<(), Vec<&'static str>>;

    thread_local! {
        /// Thay phép dò cờ CPU của `check_path` trên luồng này; `None` là dò thật.
        pub(super) static CPU_PROBE: Cell<Option<CpuProbe>> = const { Cell::new(None) };
    }

    /// Ghi thẳng vào arena thô phải dừng đúng ở biên, kể cả khi `offset + len` tràn.
    #[test]
    fn raw_arena_writes_stay_inside_the_arena() {
        let mut buf = AlignedArena::zeroed(128, 64).expect("cấp được");
        buf.fill(0xFF);
        // SAFETY: 64 byte đầu của `buf` sống và không có tham chiếu nào khác trong khối này.
        let arena = unsafe { ArenaPtr::from_raw(buf.as_mut_ptr().cast(), 64) };
        arena.zero(8, 8).expect("trong arena");
        arena.write_bytes(56, &[7; 8]).expect("vừa khít cuối arena");
        arena.zero(64, 0).expect("khoảng rỗng ở cuối arena");
        for result in [
            arena.zero(60, 8),
            arena.write_bytes(57, &[1; 8]),
            arena.zero(usize::MAX, 2),
        ] {
            assert!(
                matches!(&result, Err(DispatchError::DescriptorInsideArena { detail })
                    if detail.contains("exceeds the 64 byte arena")),
                "{result:?}"
            );
        }
        let mut want = [0xFFu8; 128];
        want[8..16].fill(0);
        want[56..64].fill(7);
        assert_eq!(buf[..], want);
    }

    /// Ô tạm và workspace còn lại rời nhau; workspace thiếu bị chối.
    #[test]
    fn split_arena_keeps_temp_cells_out_of_the_kernel_workspace() {
        let mut ws = AlignedArena::zeroed(192, MLL_WS_ALIGN as u64).expect("cấp được");
        let start = ws.as_ptr().addr();
        let env = CallEnv::new(KernelPath::Ref, &[], &mut ws).expect("làn ref");
        let (temp, mut rest) = env.split_arena(128).expect("đủ byte");
        let (ptr, len) = rest.workspace();
        assert_eq!((ptr.addr(), len), (start + 128, 64));
        let code = DType::F32.code();
        let cell = temp.view("t", 64, 64, code, &[16], &[1]).expect("ô cuối");
        assert_eq!(cell.desc().data.addr(), start + 64);
        assert!(temp.view("t", 128, 64, code, &[16], &[1]).is_err());
        assert_eq!(
            rest.split_arena(65).err(),
            Some(DispatchError::WorkspaceTooSmall {
                needed: 65,
                provided: 64
            })
        );
    }

    #[test]
    fn missing_cpu_features_are_refused_with_n_0039() {
        assert_eq!(check_fast(Ok(())), Ok(()));
        match check_fast(Err(vec!["fma", "f16c"])) {
            Err(DispatchError::InitNotReady { code, headline }) => {
                assert_eq!(code, mll_core::codes::consts::N_0039);
                assert!(headline.ends_with("missing: fma, f16c"), "{headline}");
            }
            other => panic!("{other:?}"),
        }
    }

    /// Dựng `CallEnv` làn fast phải hỏi cờ CPU; làn ref thì không.
    #[test]
    fn call_env_on_the_fast_path_checks_the_cpu_features() {
        let build = |path, probe: CpuProbe| {
            CPU_PROBE.set(Some(probe));
            let result = CallEnv::new(path, &[], &mut []).map(|env| env.path());
            CPU_PROBE.set(None);
            result
        };
        let missing: CpuProbe = || Err(vec!["avx2", "f16c"]);
        match build(KernelPath::Fast, missing) {
            Err(DispatchError::InitNotReady { code, headline }) => {
                assert_eq!(code, mll_core::codes::consts::N_0039);
                assert!(headline.ends_with("missing: avx2, f16c"), "{headline}");
            }
            other => panic!("{other:?}"),
        }
        assert_eq!(build(KernelPath::Ref, missing), Ok(KernelPath::Ref));
        assert_eq!(build(KernelPath::Fast, || Ok(())), Ok(KernelPath::Fast));
    }
}

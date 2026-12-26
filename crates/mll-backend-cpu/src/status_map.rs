//! Ánh xạ mã trạng thái kernel sang chẩn đoán mll.
//!
//! Chỉ các trạng thái kernel của mll do dispatcher gọi trên lời gọi do
//! compiler sinh mới được ánh xạ ở đây; lỗi runtime không qua kernel
//! (alias pool X-0230, kế toán trang X-0240) đã có đường riêng ở
//! `paged_pool`/`paged` và không đi qua hàm này.

use crate::ffi::{
    MLL_E_ALIAS, MLL_E_ALIAS_PHYS, MLL_E_ARG, MLL_E_DTYPE, MLL_E_INDEX, MLL_E_INTERNAL,
    MLL_E_INVARIANT, MLL_E_LAYOUT, MLL_E_PAGE, MLL_E_SHAPE, MLL_E_UNSUPPORTED, MLL_E_WORKSPACE,
    MLL_OK, MllStatus,
};
use mll_core::diag::{Diagnostic, Phase, Responsibility};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MappedStatus {
    pub diagnostic: Diagnostic,
    pub stops_session: bool,
}

/// Ánh xạ một mã trạng thái kernel (có thể gọi với descriptor NULL để lấy
/// tiền tố) sang chẩn đoán. Trả None cho MLL_OK và mã lạ không nằm trong bảng
/// mã trạng thái; bên gọi giữ nguyên mã lạ để surface sau.
pub fn map_kernel_status(status: MllStatus) -> Option<MappedStatus> {
    let (code, responsibility, phase, headline, stops_session) = match status {
        MLL_E_DTYPE => (
            mll_core::codes::consts::ICE_0510,
            Responsibility::Compiler,
            Phase::Runtime,
            "mll kernel returned MLL_E_DTYPE on a compiler-generated call",
            false,
        ),
        MLL_E_SHAPE => (
            mll_core::codes::consts::ICE_0511,
            Responsibility::Compiler,
            Phase::Runtime,
            "mll kernel returned MLL_E_SHAPE on a compiler-generated call",
            false,
        ),
        MLL_E_LAYOUT => (
            mll_core::codes::consts::ICE_0512,
            Responsibility::Compiler,
            Phase::Runtime,
            "mll kernel returned MLL_E_LAYOUT on a compiler-generated call",
            false,
        ),
        MLL_E_WORKSPACE => (
            mll_core::codes::consts::ICE_0513,
            Responsibility::Compiler,
            Phase::Runtime,
            "mll kernel returned MLL_E_WORKSPACE on a compiler-generated call",
            false,
        ),
        MLL_E_ARG => (
            mll_core::codes::consts::ICE_0514,
            Responsibility::Compiler,
            Phase::Runtime,
            "mll kernel returned MLL_E_ARG on a compiler-generated call",
            false,
        ),
        MLL_E_ALIAS => (
            mll_core::codes::consts::X_0231,
            Responsibility::Compiler,
            Phase::Runtime,
            "output or workspace overlaps an input descriptor in kernel call",
            false,
        ),
        MLL_E_INDEX => (
            mll_core::codes::consts::D_0401,
            Responsibility::Data,
            Phase::Runtime,
            "runtime data outside declared bounds",
            false,
        ),
        MLL_E_PAGE => (
            mll_core::codes::consts::X_0240,
            Responsibility::Compiler,
            Phase::Runtime,
            "page table or page accounting incorrect",
            true,
        ),
        MLL_E_ALIAS_PHYS => (
            mll_core::codes::consts::X_0230,
            Responsibility::Compiler,
            Phase::Runtime,
            "physical alias between kernel operands",
            true,
        ),
        MLL_E_UNSUPPORTED => (
            // N-0041 (đăng ký ở mll-core codes.rs). Tổ hợp hợp lệ
            // mà backend chưa triển khai — không dừng phiên, cho phép hạ cấp đường.
            mll_core::codes::consts::N_0041,
            Responsibility::Unsupported,
            Phase::Runtime,
            "mll kernel returned MLL_E_UNSUPPORTED: (op,dtype) combination not implemented by this backend",
            false,
        ),
        MLL_E_INVARIANT => (
            // X-0241 — bất biến nội bộ của kernel hỏng là lỗi backend,
            // dừng phiên như các mã X nghiêm trọng khác.
            mll_core::codes::consts::X_0241,
            Responsibility::Compiler,
            Phase::Runtime,
            "mll kernel returned MLL_E_INVARIANT: backend internal invariant failed",
            true,
        ),
        MLL_E_INTERNAL => (
            // X-0242 — hiện không kernel nào trả mã này (mã dự trữ);
            // đăng ký trước để không bao giờ rơi về UnmappedStatus im lặng.
            mll_core::codes::consts::X_0242,
            Responsibility::Compiler,
            Phase::Runtime,
            "mll kernel returned MLL_E_INTERNAL: reserved internal error",
            true,
        ),
        _ => return None,
    };
    let _ = MLL_OK;
    Some(MappedStatus {
        diagnostic: Diagnostic::new(code, responsibility, phase, headline),
        stops_session,
    })
}

/// Kiểm nhanh một trạng thái: Ok chỉ khi MLL_OK.
pub fn is_ok(status: MllStatus) -> bool {
    status == MLL_OK
}

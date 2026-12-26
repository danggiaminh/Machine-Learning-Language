/* mll_abi.c: hàm xuất để Rust và Python kiểm bố cục ABI  và mã trạng thái . */
#include "mll_common.h"

MLL_API int32_t mll_abi_version(void);
MLL_API void mll_abi_tensor_layout(int64_t out[6]);
MLL_API int64_t mll_abi_dtype_size(int32_t dtype);
MLL_API uint16_t mll_abi_f32_to_f16(float x);
MLL_API float mll_abi_f16_to_f32(uint16_t h);
MLL_API uint16_t mll_abi_f32_to_bf16(float x);
MLL_API float mll_abi_bf16_to_f32(uint16_t b);
MLL_API int32_t mll_abi_status_count(void);
MLL_API int32_t mll_abi_status_value(int32_t idx);

MLL_API int32_t mll_abi_version(void) {
    return 1;
}

MLL_API void mll_abi_tensor_layout(int64_t out[6]) {
    out[0] = (int64_t)sizeof(mll_tensor);
    out[1] = (int64_t)offsetof(mll_tensor, data);
    out[2] = (int64_t)offsetof(mll_tensor, dtype);
    out[3] = (int64_t)offsetof(mll_tensor, ndim);
    out[4] = (int64_t)offsetof(mll_tensor, shape);
    out[5] = (int64_t)offsetof(mll_tensor, stride);
}

MLL_API int64_t mll_abi_dtype_size(int32_t dtype) {
    size_t n = mll_dtype_size(dtype);
    return n == 0 ? -1 : (int64_t)n;
}

MLL_API uint16_t mll_abi_f32_to_f16(float x) {
    return mll_f32_to_f16(x);
}

MLL_API float mll_abi_f16_to_f32(uint16_t h) {
    return mll_f16_to_f32(h);
}

MLL_API uint16_t mll_abi_f32_to_bf16(float x) {
    return mll_f32_to_bf16(x);
}

MLL_API float mll_abi_bf16_to_f32(uint16_t b) {
    return mll_bf16_to_f32(b);
}

/*
 * Mã trạng thái: cho test Rust so từng hằng MLL_* của ffi.rs với hằng C thật
 * của mll_common.h, thay vì chỉ so với số chép tay.
 * - idx là số thứ tự trong bảng, cũng là thứ tự khai báo trong mll_common.h:
 *   0 MLL_OK, 1 MLL_E_DTYPE, 2 MLL_E_SHAPE, 3 MLL_E_LAYOUT, 4 MLL_E_ALIAS, 5 MLL_E_WORKSPACE,
 *   6 MLL_E_INDEX, 7 MLL_E_PAGE, 8 MLL_E_ARG, 9 MLL_E_UNSUPPORTED, 10 MLL_E_INTERNAL,
 *   11 MLL_E_ALIAS_PHYS, 12 MLL_E_INVARIANT.
 * - Một nguồn: MLL_ABI_STATUS_LIST sinh cả chỉ số, số mục lẫn các nhánh switch. Giá trị lấy thẳng
 *   từ enum của mll_common.h, không chép số. Tên lặp trong danh sách thì không biên dịch (khai báo
 *   lại enumerator).
 * - idx ngoài [0, count) trả -1, không phải mã hợp lệ (mọi mã >= 0). Không có phép tính trên idx.
 * - Hàm thuần: không cấp phát, không đối tượng tĩnh, không dữ liệu ghi được, không con trỏ.
 * - Mã thêm vào enum mà quên danh sách: build hỏng (_Static_assert nếu ngay trước MLL_STATUS_COUNT;
 *   -Wswitch ở mọi vị trí khác). Giới hạn còn lại: mã trùng giá trị với mã đã có không bắt được;
 *   chặn bằng quy trình.
 */
#define MLL_ABI_STATUS_LIST(X) \
    X(MLL_OK)                  \
    X(MLL_E_DTYPE)             \
    X(MLL_E_SHAPE)             \
    X(MLL_E_LAYOUT)            \
    X(MLL_E_ALIAS)             \
    X(MLL_E_WORKSPACE)         \
    X(MLL_E_INDEX)             \
    X(MLL_E_PAGE)              \
    X(MLL_E_ARG)               \
    X(MLL_E_UNSUPPORTED)       \
    X(MLL_E_INTERNAL)          \
    X(MLL_E_ALIAS_PHYS)        \
    X(MLL_E_INVARIANT)

/* Chỉ số theo thứ tự danh sách: MLL_ABI_IDX_MLL_OK = 0, ...; MLL_ABI_STATUS_COUNT = số mục. */
#define MLL_ABI_STATUS_IDX(name) MLL_ABI_IDX_##name,
enum { MLL_ABI_STATUS_LIST(MLL_ABI_STATUS_IDX) MLL_ABI_STATUS_COUNT };
#undef MLL_ABI_STATUS_IDX

/*
 * Danh sách phải khớp enum mll_status_code.
 * - Số mục bằng MLL_STATUS_COUNT: bắt mã thêm ngay trước enumerator canh.
 * - Mỗi giá trị bằng thứ tự trong danh sách.
 * Ép (int) để so hai enum khác kiểu mà không bị -Wenum-compare.
 */
_Static_assert((int)MLL_ABI_STATUS_COUNT == (int)MLL_STATUS_COUNT,
               "MLL_ABI_STATUS_LIST out of sync with mll_common.h");

#define MLL_ABI_STATUS_ORDER(name) \
    _Static_assert((int)(name) == (int)MLL_ABI_IDX_##name, #name ": value differs from list order");
MLL_ABI_STATUS_LIST(MLL_ABI_STATUS_ORDER)
#undef MLL_ABI_STATUS_ORDER

/*
 * Switch trên enum mll_status_code, không default. -Wswitch (trong -Wall) cùng -Werror
 * (cflags.txt) làm build hỏng khi enum có enumerator chưa vào danh sách, ở mọi vị trí.
 * Trả 1 với mọi mã trong danh sách, 0 với MLL_STATUS_COUNT (không phải mã trạng thái).
 */
#define MLL_ABI_STATUS_LISTED_CASE(name) \
    case name:                           \
        return 1;

static int mll_abi_status_listed(enum mll_status_code c) {
    switch (c) {
    MLL_ABI_STATUS_LIST(MLL_ABI_STATUS_LISTED_CASE)
    case MLL_STATUS_COUNT:
        return 0;
    }
    return 0;
}

#undef MLL_ABI_STATUS_LISTED_CASE

MLL_API int32_t mll_abi_status_count(void) {
    return MLL_ABI_STATUS_COUNT;
}

/* mll_abi_status_listed luôn trả 1 ở đây (mọi tên đều thuộc danh sách), nên giá trị trả về không
   đổi; lời gọi giữ hàm trên được biên dịch và kiểm. */
#define MLL_ABI_STATUS_CASE(name) \
    case MLL_ABI_IDX_##name:      \
        return mll_abi_status_listed((enum mll_status_code)(name)) ? (int32_t)(name) : -1;

MLL_API int32_t mll_abi_status_value(int32_t idx) {
    switch (idx) {
    MLL_ABI_STATUS_LIST(MLL_ABI_STATUS_CASE)
    default:
        return -1;
    }
}

#undef MLL_ABI_STATUS_CASE
#undef MLL_ABI_STATUS_LIST

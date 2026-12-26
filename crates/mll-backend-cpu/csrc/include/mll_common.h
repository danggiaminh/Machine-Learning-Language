/*
 * mll_common.h: ABI C chung cho mọi kernel CPU của mll.
 * - Kernel theo DPS: nhận out đã cấp sẵn, không cấp phát động, không biến toàn cục.
 * - Stride tính theo PHẦN TỬ, không âm. ndim 0..MLL_MAX_DIMS.
 * - bf16/f16 lưu dạng mẫu bit uint16_t; đổi kiểu bằng thao tác bit (RNE).
 * - Mọi helper ở đây là static inline, thuần, không trạng thái.
 * File này đã đóng băng; muốn đổi ABI phải được duyệt.
 */
#ifndef MLL_COMMON_H
#define MLL_COMMON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Số thực được đọc, ghi như số nguyên không dấu cùng độ rộng (memcpy) ở helper dưới
   đây và ở kernel (cast, masked_fill), nên thứ tự byte của số thực phải trùng của số nguyên.
   Trình biên dịch không định nghĩa hai macro này thì kiểm không có tác dụng. */
#if defined(__BYTE_ORDER__) && defined(__FLOAT_WORD_ORDER__) && \
    __BYTE_ORDER__ != __FLOAT_WORD_ORDER__
#error "mll reads floating point data as same-width integers: float word order must match byte order"
#endif

#define MLL_MAX_DIMS 8
#define MLL_WS_ALIGN 64
#define MLL_API __attribute__((visibility("default")))

/* Mã dtype. Mã 0 không hợp lệ để bắt descriptor chưa khởi tạo. */
enum {
    MLL_F64 = 1,
    MLL_F32 = 2,
    MLL_BF16 = 3,
    MLL_F16 = 4,
    MLL_I64 = 5,
    MLL_I32 = 6,
    MLL_I8 = 7,
    MLL_BOOL = 8
};

/* Mã trạng thái. */
typedef int32_t mll_status;
enum mll_status_code {
    MLL_OK = 0,
    MLL_E_DTYPE = 1,
    MLL_E_SHAPE = 2,
    MLL_E_LAYOUT = 3,
    MLL_E_ALIAS = 4,
    MLL_E_WORKSPACE = 5,
    MLL_E_INDEX = 6,
    MLL_E_PAGE = 7,
    MLL_E_ARG = 8,
    MLL_E_UNSUPPORTED = 9,
    MLL_E_INTERNAL = 10,
    /* Alias vật lý (X-0230): bên gọi vi phạm tiền điều kiện về alias vật lý hoặc ghi đồng thời; kernel chỉ phát hiện tình cờ. */
    MLL_E_ALIAS_PHYS = 11,
    /* Bất biến nội bộ không do compiler đảm bảo, có thể kích hoạt qua runtime/caller; nhãn X (kernel tự kiểm thất bại). */
    MLL_E_INVARIANT = 12,
    /* Số mã trạng thái (13), không phải mã trạng thái: kernel không bao giờ trả giá trị này.
       Luôn là enumerator cuối. Mã mới thêm ngay trước dòng này, giá trị liên tiếp, không trùng
       giá trị đã có. mll_abi.c kiểm bằng _Static_assert và switch dưới -Wswitch. */
    MLL_STATUS_COUNT
};

/* Descriptor tensor. data trỏ phần tử [0,...,0]. */
typedef struct mll_tensor {
    void *data;
    int32_t dtype;
    int32_t ndim;
    int64_t shape[MLL_MAX_DIMS];
    int64_t stride[MLL_MAX_DIMS];
} mll_tensor;

_Static_assert(sizeof(mll_tensor) == 144, "mll_tensor size");
_Static_assert(offsetof(mll_tensor, data) == 0, "mll_tensor.data offset");
_Static_assert(offsetof(mll_tensor, dtype) == 8, "mll_tensor.dtype offset");
_Static_assert(offsetof(mll_tensor, ndim) == 12, "mll_tensor.ndim offset");
_Static_assert(offsetof(mll_tensor, shape) == 16, "mll_tensor.shape offset");
_Static_assert(offsetof(mll_tensor, stride) == 80, "mll_tensor.stride offset");
_Static_assert(sizeof(float) == 4, "float must be binary32");

/* Số byte của một phần tử; 0 khi mã không hợp lệ. */
static inline size_t mll_dtype_size(int32_t dtype) {
    switch (dtype) {
    case MLL_F64: return 8;
    case MLL_F32: return 4;
    case MLL_BF16: return 2;
    case MLL_F16: return 2;
    case MLL_I64: return 8;
    case MLL_I32: return 4;
    case MLL_I8: return 1;
    case MLL_BOOL: return 1;
    default: return 0;
    }
}

/* ---- Đổi kiểu f32 <-> bf16/f16 bằng thao tác bit ---- */

static inline uint32_t mll_f32_bits(float x) {
    uint32_t b;
    memcpy(&b, &x, sizeof b);
    return b;
}

static inline float mll_f32_from_bits(uint32_t b) {
    float x;
    memcpy(&x, &b, sizeof x);
    return x;
}

/* f32 -> bf16, RNE. NaN: giữ dấu, ép quiet. */
static inline uint16_t mll_f32_to_bf16(float x) {
    uint32_t b = mll_f32_bits(x);
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((b >> 16) | 0x40u);
    }
    return (uint16_t)((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

/* bf16 -> f32, chính xác. NaN thành NaN quiet. */
static inline float mll_bf16_to_f32(uint16_t h) {
    uint32_t b = (uint32_t)h << 16;
    if ((b & 0x7FFFFFFFu) > 0x7F800000u) {
        b |= 0x400000u;
    }
    return mll_f32_from_bits(b);
}

/* f32 -> f16, RNE. Tràn thành inf; nhỏ hơn nửa subnormal nhỏ nhất thành ±0. */
static inline uint16_t mll_f32_to_f16(float x) {
    uint32_t b = mll_f32_bits(x);
    uint32_t sign = (b >> 16) & 0x8000u;
    uint32_t e = (b >> 23) & 0xFFu;
    uint32_t m = b & 0x7FFFFFu;
    int32_t ue;

    if (e == 0xFFu) {
        if (m != 0u) {
            return (uint16_t)(sign | 0x7C00u | 0x200u | (m >> 13));
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    ue = (int32_t)e - 127;
    if (e == 0u || ue < -25) {
        return (uint16_t)sign; /* f32 subnormal hoặc < 2^-25 */
    }
    if (ue > 15) {
        return (uint16_t)(sign | 0x7C00u);
    }
    if (ue >= -14) {
        /* f16 chuẩn; tràn mantissa tự tăng mũ, tới 0x7C00 là inf. */
        uint32_t hm = m >> 13;
        uint32_t rem = m & 0x1FFFu;
        uint32_t h = ((uint32_t)(ue + 15) << 10) | hm;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) {
            h += 1u;
        }
        return (uint16_t)(sign | h);
    } else {
        /* f16 subnormal: ue trong -25..-15, dịch 14..24 bit. */
        uint32_t full = m | 0x800000u;
        uint32_t shift = (uint32_t)(-ue - 1);
        uint32_t hm = full >> shift;
        uint32_t rem = full & ((1u << shift) - 1u);
        uint32_t half = 1u << (shift - 1u);
        if (rem > half || (rem == half && (hm & 1u))) {
            hm += 1u; /* có thể thành 0x400: số chuẩn nhỏ nhất, vẫn đúng */
        }
        return (uint16_t)(sign | hm);
    }
}

/* f16 -> f32, chính xác. Subnormal f16 thành số f32 chuẩn; NaN thành NaN quiet. */
static inline float mll_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    uint32_t e = ((uint32_t)h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x3FFu;
    uint32_t b;

    if (e == 0x1Fu) {
        b = sign | 0x7F800000u | (m << 13);
        if (m != 0u) {
            b |= 0x400000u;
        }
    } else if (e == 0u) {
        if (m == 0u) {
            b = sign;
        } else {
            int32_t ex = -14;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                ex -= 1;
            }
            m &= 0x3FFu;
            b = sign | ((uint32_t)(ex + 127) << 23) | (m << 13);
        }
    } else {
        b = sign | ((e - 15u + 127u) << 23) | (m << 13);
    }
    return mll_f32_from_bits(b);
}

/* ---- Kiểm descriptor ---- */

/* Kiểm cấu trúc descriptor; không đọc data. */
static inline mll_status mll_tensor_check(const mll_tensor *t) {
    int32_t i;
    if (t == NULL) {
        return MLL_E_ARG;
    }
    if (t->ndim < 0 || t->ndim > MLL_MAX_DIMS) {
        return MLL_E_SHAPE;
    }
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] < 0) {
            return MLL_E_SHAPE;
        }
    }
    for (i = 0; i < t->ndim; ++i) {
        if (t->stride[i] < 0) {
            return MLL_E_LAYOUT;
        }
    }
    if (t->dtype < MLL_F64 || t->dtype > MLL_BOOL) {
        return MLL_E_DTYPE;
    }
    return MLL_OK;
}

/* Số phần tử tensor có 0 ở một chiều nào đó. Giả định descriptor đã qua check. */
static inline bool mll_tensor_is_empty(const mll_tensor *t) {
    int32_t i;
    for (i = 0; i < t->ndim; ++i) {
        if (t->shape[i] == 0) {
            return true;
        }
    }
    return false;
}

/*
 * Khoảng byte [lo, hi) descriptor có thể chạm (bảo thủ).
 * numel = 0: lo = hi = data. Tràn số: MLL_E_SHAPE.
 */
static inline mll_status mll_tensor_byte_range(const mll_tensor *t, uintptr_t *lo, uintptr_t *hi) {
    mll_status st = mll_tensor_check(t);
    uintptr_t base;
    int64_t span = 1;
    int64_t elem;
    int32_t i;

    if (st != MLL_OK) {
        return st;
    }
    if (lo == NULL || hi == NULL) {
        return MLL_E_ARG;
    }
    base = (uintptr_t)t->data;
    if (mll_tensor_is_empty(t)) {
        *lo = base;
        *hi = base;
        return MLL_OK;
    }
    for (i = 0; i < t->ndim; ++i) {
        int64_t n1 = t->shape[i] - 1;
        int64_t s = t->stride[i];
        if (n1 == 0 || s == 0) {
            continue;
        }
        if (s > (INT64_MAX - span) / n1) {
            return MLL_E_SHAPE;
        }
        span += n1 * s;
    }
    elem = (int64_t)mll_dtype_size(t->dtype);
    if (span > INT64_MAX / elem) {
        return MLL_E_SHAPE;
    }
    if ((uint64_t)(span * elem) > (uint64_t)(UINTPTR_MAX - base)) {
        return MLL_E_SHAPE;
    }
    *lo = base;
    *hi = base + (uintptr_t)(span * elem);
    return MLL_OK;
}

/* 1 nếu hai khoảng [lo, hi) giao nhau; khoảng rỗng không giao gì. */
static inline int mll_ranges_overlap(uintptr_t lo1, uintptr_t hi1, uintptr_t lo2, uintptr_t hi2) {
    if (lo1 >= hi1 || lo2 >= hi2) {
        return 0;
    }
    return (lo1 < hi2 && lo2 < hi1) ? 1 : 0;
}

#endif /* MLL_COMMON_H */

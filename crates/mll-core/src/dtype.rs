//! Kiểu phần tử của tensor: đúng 8 kiểu chốt (contract).

/// Kiểu phần tử. Giá trị discriminant là mã ABI trong contract; mã 0 không hợp lệ.
#[repr(i32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    /// IEEE 754 binary64.
    F64 = 1,
    /// IEEE 754 binary32.
    F32 = 2,
    /// 16 bit cao của binary32, lưu dạng `u16`.
    BF16 = 3,
    /// IEEE 754 binary16, lưu dạng `u16`.
    F16 = 4,
    /// Số nguyên có dấu 64 bit.
    I64 = 5,
    /// Số nguyên có dấu 32 bit.
    I32 = 6,
    /// Số nguyên có dấu 8 bit.
    I8 = 7,
    /// `u8`, chỉ nhận 0 hoặc 1.
    Bool = 8,
}

impl DType {
    /// Cả 8 kiểu, theo đúng thứ tự mã 1..=8.
    pub const ALL: [DType; 8] = [
        DType::F64,
        DType::F32,
        DType::BF16,
        DType::F16,
        DType::I64,
        DType::I32,
        DType::I8,
        DType::Bool,
    ];

    /// Mã ABI, lấy trực tiếp từ discriminant (không chép số lần hai).
    pub const fn code(self) -> i32 {
        self as i32
    }

    /// Đổi mã ABI về kiểu; mã ngoài 1..=8 trả về `None`.
    pub fn from_code(code: i32) -> Option<DType> {
        DType::ALL.iter().copied().find(|d| d.code() == code)
    }

    /// Số byte của một phần tử.
    pub const fn size_bytes(self) -> usize {
        match self {
            DType::F64 | DType::I64 => 8,
            DType::F32 | DType::I32 => 4,
            DType::BF16 | DType::F16 => 2,
            DType::I8 | DType::Bool => 1,
        }
    }

    /// Tên viết thường của kiểu.
    pub const fn name(self) -> &'static str {
        match self {
            DType::F64 => "f64",
            DType::F32 => "f32",
            DType::BF16 => "bf16",
            DType::F16 => "f16",
            DType::I64 => "i64",
            DType::I32 => "i32",
            DType::I8 => "i8",
            DType::Bool => "bool",
        }
    }

    /// Đổi tên kiểu đã chốt (`f64`, `f32`, ...) về `DType`; tên ngoài 8 kiểu trả None.
    pub fn from_name(name: &str) -> Option<DType> {
        DType::ALL.iter().copied().find(|d| d.name() == name)
    }
}

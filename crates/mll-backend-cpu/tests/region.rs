//! Ca biên của `region.rs` (view, đổi hình, arena, môi trường gọi) và các hàm an toàn nhỏ của
//! `cpu_features`, `mem_query`.

use mll_backend_cpu::cpu_features::{check_fast_cpu, f32_to_bf16, f32_to_f16, set_ftz_daz};
use mll_backend_cpu::dispatch::{DispatchError, dispatch_scale_checked};
use mll_backend_cpu::ffi::{MLL_E_ALIAS, MLL_E_DTYPE, MLL_E_LAYOUT, MLL_E_SHAPE};
use mll_backend_cpu::mem_query::children_peak_rss_kib;
use mll_backend_cpu::region::{AlignedArena, ArenaMut, CallEnv, ProbeRegion, TensorView, ViewSlot};
use mll_core::dtype::DType;
use mll_core::plan::KernelPath;
use std::hint::black_box;

const F32: i32 = DType::F32 as i32;

fn arena(len: usize) -> AlignedArena {
    AlignedArena::zeroed(len, 64).expect("cấp được")
}

/// Chi tiết lỗi; mọi lỗi dựng view phải cùng một biến thể.
fn detail<T>(result: Result<T, DispatchError>) -> String {
    match result {
        Err(DispatchError::DescriptorInsideArena { detail }) => detail,
        Err(other) => panic!("sai biến thể: {other:?}"),
        Ok(_) => panic!("phải bị chối"),
    }
}

fn refused(result: Result<TensorView<'_>, DispatchError>, want: &str) {
    let got = detail(result);
    assert!(got.contains(want), "{got:?} không chứa {want:?}");
}

/// Kiểu không được là `Send` hay `Sync`: nếu có, `marker` thành mơ hồ và không biên dịch.
#[test]
fn views_and_arena_stay_on_one_thread() {
    trait NotSend<A> {
        fn marker() {}
    }
    impl<T: ?Sized> NotSend<()> for T {}
    impl<T: ?Sized + Send> NotSend<u8> for T {}
    trait NotSync<A> {
        fn marker() {}
    }
    impl<T: ?Sized> NotSync<()> for T {}
    impl<T: ?Sized + Sync> NotSync<u8> for T {}
    <ArenaMut<'static> as NotSend<_>>::marker();
    <ArenaMut<'static> as NotSync<_>>::marker();
    <TensorView<'static> as NotSend<_>>::marker();
    <TensorView<'static> as NotSync<_>>::marker();
}

#[test]
fn view_points_at_its_offset_and_keeps_shape() {
    let mut buf = arena(256);
    let a = ArenaMut::new(&mut buf);
    let v = a.view("x", 64, 24, F32, &[2, 3], &[3, 1]).expect("hợp lệ");
    assert_eq!(v.desc().data.addr(), a.addr_range().0 + 64);
    assert_eq!((v.shape(), v.stride()), (&[2, 3][..], &[3, 1][..]));
    assert_eq!(v.desc().shape[2..], [0; 6]);
    // Vô hướng, và view vừa khít cuối arena.
    a.view("s", 252, 4, F32, &[], &[]).expect("vô hướng");
    a.view("x", 0, 256, F32, &[64], &[1]).expect("vừa khít");
}

#[test]
fn rank_errors_are_refused() {
    let mut buf = arena(64);
    let a = ArenaMut::new(&mut buf);
    refused(a.view("x", 0, 64, F32, &[1; 9], &[1; 9]), "rank");
    refused(a.view("x", 0, 64, F32, &[2, 2], &[1]), "rank");
    refused(a.view("x", 0, 64, F32, &[2], &[2, 1]), "rank");
    refused(a.view("x", 0, 64, F32, &[1], &[1; 9]), "rank");
}

#[test]
fn slice_outside_a_short_arena_is_refused() {
    let mut buf = arena(64);
    let a = ArenaMut::new(&mut buf);
    for (offset, size) in [
        (0, 65),
        (64, 4),
        (60, 8),
        (65, 0),
        (u64::MAX, 4),
        (u64::MAX - 3, 4),
        (4, u64::MAX),
    ] {
        refused(
            a.view("x", offset, size, F32, &[1], &[1]),
            "exceeds the 64 byte step arena",
        );
    }
    let empty = ArenaMut::new(&mut []);
    refused(empty.view("x", 0, 4, F32, &[1], &[1]), "exceeds the 0 byte");
    // Lát rỗng trỏ địa chỉ 1; tensor rỗng trên arena 0 byte vẫn hợp lệ.
    let none = empty.view("x", 0, 0, DType::F64 as i32, &[0, 4], &[4, 1]);
    assert!(none.expect("rỗng").desc().data.addr().is_multiple_of(8));
}

#[test]
fn malformed_descriptors_are_refused_with_the_kernel_status() {
    let mut buf = arena(64);
    let a = ArenaMut::new(&mut buf);
    let max = i64::MAX;
    for (dtype, shape, stride, status) in [
        (F32, [2, 2], [-2, 1], MLL_E_LAYOUT),
        (F32, [0, 2], [-2, 1], MLL_E_LAYOUT),
        (F32, [-1, 2], [2, 1], MLL_E_SHAPE),
        (F32, [3, 2], [max, 1], MLL_E_SHAPE),
        (F32, [2, 2], [max, 1], MLL_E_SHAPE),
        (F32, [2, 1], [max / 4, 1], MLL_E_SHAPE),
        (0, [2, 2], [2, 1], MLL_E_DTYPE),
        (9, [2, 2], [2, 1], MLL_E_DTYPE),
    ] {
        refused(
            a.view("x", 0, 64, dtype, &shape, &stride),
            &format!("malformed descriptor (kernel status {status})"),
        );
    }
}

/// View vượt lát dù vẫn nằm trong arena: kernel sẽ chạm tensor khác.
#[test]
fn view_past_its_slice_is_refused() {
    let mut buf = arena(256);
    let a = ArenaMut::new(&mut buf);
    refused(
        a.view("x", 0, 12, F32, &[4], &[1]),
        "view spans 16 bytes, planned slice holds 12",
    );
    refused(
        a.view("x", 0, 16, F32, &[2, 2], &[3, 1]),
        "view spans 20 bytes, planned slice holds 16",
    );
    refused(a.view("x", 0, 0, F32, &[], &[]), "view spans 4 bytes");
}

/// Lệch căn do offset và do chính base của arena; kiểu 1 byte thì offset nào cũng được.
#[test]
fn misaligned_views_are_refused() {
    let mut buf = arena(64);
    {
        let a = ArenaMut::new(&mut buf);
        for dtype in (1..=8).filter_map(DType::from_code) {
            let elem = dtype.size_bytes() as u64;
            let code = dtype as i32;
            a.view("x", elem, elem, code, &[1], &[1]).expect("căn đúng");
            for offset in 1..elem {
                refused(a.view("x", offset, elem, code, &[1], &[1]), "not aligned");
                refused(a.view("x", offset, 0, code, &[0], &[1]), "not aligned");
            }
        }
    }
    let shifted = ArenaMut::new(&mut buf[1..]);
    refused(shifted.view("x", 0, 4, F32, &[1], &[1]), "not aligned");
    shifted.view("x", 3, 4, F32, &[1], &[1]).expect("căn lại");
}

/// Vị trí đã kiểm trên một arena: gắn vào arena khác vẫn phải so lại độ dài và căn lề.
#[test]
fn a_slot_is_rechecked_against_every_arena_it_is_bound_to() {
    let slot = |len, offset, size, shape: &[i64]| {
        ViewSlot::new("x", len, offset, size, F32, shape, &[3, 1])
    };
    let good = slot(256, 64, 24, &[2, 3]).expect("hợp lệ");
    let mut buf = arena(256);
    let mut a = ArenaMut::new(&mut buf);
    for _ in 0..2 {
        let v = a.bind("x", &good).expect("gắn lại được");
        let w = a.view("x", 64, 24, F32, &[2, 3], &[3, 1]).expect("hợp lệ");
        assert_eq!(v.desc().data, w.desc().data);
        assert_eq!((v.shape(), v.stride()), (w.shape(), w.stride()));
        assert_eq!(v.desc().dtype, F32);
        a.bytes_mut()[64] = 1;
    }
    let base = a.addr_range().0;
    assert_eq!(
        a.bind("x", &good).expect("gắn được").desc().data.addr(),
        base + 64
    );

    refused(
        ArenaMut::new(&mut buf[..87]).bind("x", &good),
        "exceeds the 87 byte",
    );
    refused(
        ArenaMut::new(&mut []).bind("x", &good),
        "exceeds the 0 byte",
    );
    ArenaMut::new(&mut buf[..88])
        .bind("x", &good)
        .expect("vừa khít");
    refused(ArenaMut::new(&mut buf[2..]).bind("x", &good), "not aligned");
    // Arena dài nhất có thể cũng không cứu được lát tràn số hay view dài hơn lát.
    for (offset, size, rows) in [(u64::MAX, 24, 2), (u64::MAX - 8, 24, 2), (0, 24, 3)] {
        detail(slot(u64::MAX, offset, size, &[rows, 3]));
    }
    detail(slot(256, 64, 24, &[i64::MAX, 3]));
    detail(slot(256, 240, 24, &[2, 3]));
}

#[test]
fn empty_views_are_accepted_even_at_the_end() {
    let mut buf = arena(64);
    let a = ArenaMut::new(&mut buf);
    for (shape, stride) in [([0, 4], [4, 1]), ([4, 0], [0, 1]), ([0, 2], [i64::MAX, 1])] {
        let v = a.view("x", 64, 0, F32, &shape, &stride).expect("rỗng");
        assert_eq!(v.desc().data.addr(), a.addr_range().0 + 64);
    }
}

#[test]
fn reshape_must_stay_inside_the_original_range() {
    let mut buf = arena(256);
    let a = ArenaMut::new(&mut buf);
    let v = a.view("x", 0, 48, F32, &[3, 4], &[4, 1]).expect("hợp lệ");
    v.reshaped(&[12], &[1], "r").expect("vừa khít");
    v.reshaped(&[2, 2], &[4, 1], "r").expect("hẹp hơn");
    // Lát kế tiếp còn trong arena, nhưng không thuộc view này.
    refused(
        v.reshaped(&[13], &[1], "r"),
        "reshaped view spans 52 bytes, original spans 48",
    );
    refused(v.reshaped(&[2, 4], &[9, 1], "r"), "spans 52 bytes");
    refused(v.reshaped(&[2], &[-1], "r"), "malformed");
    refused(v.reshaped(&[3], &[i64::MAX], "r"), "malformed");
    refused(v.reshaped(&[1; 9], &[1; 9], "r"), "rank");
    refused(v.reshaped(&[2, 2], &[1], "r"), "rank");
    // Từ rỗng sang khác rỗng: bản cũ chỉ bắt được ở build debug.
    let empty = a.view("e", 0, 0, F32, &[0, 4], &[4, 1]).expect("rỗng");
    refused(empty.reshaped(&[4], &[1], "r"), "original spans 0");
    empty.reshaped(&[4, 0], &[1, 1], "r").expect("vẫn rỗng");
}

#[test]
fn flatten_and_squeeze() {
    let mut buf = arena(256);
    let a = ArenaMut::new(&mut buf);
    let dense = a.view("x", 0, 48, F32, &[3, 4], &[4, 1]).expect("hợp lệ");
    let flat = dense.flatten_contiguous("t").expect("liền");
    assert_eq!((flat.shape(), flat.stride()), (&[12][..], &[1][..]));
    let scalar = a.view("s", 0, 4, F32, &[], &[]).expect("hợp lệ");
    assert_eq!(scalar.flatten_contiguous("t").expect("liền").shape(), [1]);
    let gap = a.view("x", 0, 64, F32, &[3, 4], &[5, 1]).expect("hợp lệ");
    refused(gap.flatten_contiguous("t"), "must be contiguous");
    let empty = a.view("e", 0, 0, F32, &[4, 0], &[0, 1]).expect("rỗng");
    assert_eq!(empty.flatten_contiguous("t").expect("rỗng").shape(), [0]);
    // 1-D có bước giữ nguyên.
    let step = a.view("x", 0, 28, F32, &[4], &[2]).expect("hợp lệ");
    assert_eq!(step.flatten_contiguous("t").expect("1-D").stride(), [2]);

    let row = a.view("x", 0, 28, F32, &[1, 4], &[9, 2]).expect("hợp lệ");
    let row = row.squeeze_unit_row().expect("một hàng");
    assert_eq!((row.shape(), row.stride()), (&[4][..], &[2][..]));
    assert_eq!(dense.squeeze_unit_row().expect("giữ").shape(), [3, 4]);
}

#[test]
fn rope_heads_split_the_last_dimension() {
    let mut buf = arena(256);
    let a = ArenaMut::new(&mut buf);
    let x = a.view("x", 0, 72, F32, &[2, 8], &[10, 1]).expect("hợp lệ");
    let split = x.rope_head_view(2, 2).expect("chia hết");
    assert_eq!(split.shape(), [2, 2, 4]);
    assert_eq!(split.stride(), [10, 4, 1]);
    let table = x.rope_head_view(2, 1).expect("bảng");
    assert_eq!(table.shape(), [2, 1, 8]);
    assert_eq!(x.rope_head_view(1, 1).expect("giữ").shape(), [2, 8]);
    for parts in [0, 3, u64::MAX] {
        refused(x.rope_head_view(2, parts), "rope: cannot split a 2-D");
    }
    refused(
        x.reshaped(&[8], &[1], "r").unwrap().rope_head_view(2, 2),
        "rope: cannot split a 1-D",
    );
    // Chiều cuối rỗng với stride cực lớn: nhân stride không được tràn.
    let wide = a.view("w", 0, 0, F32, &[0, 8], &[1, i64::MAX]);
    refused(wide.expect("rỗng").rope_head_view(2, 2), "overflows");
}

/// Kernel norm đọc `[D]` liền: view phát (stride 0) không có đủ `D` phần tử phải bị chối ở mọi
/// build, không chỉ debug.
#[test]
fn last_dim_vector_stays_inside_the_original_view() {
    let mut buf = arena(64);
    let a = ArenaMut::new(&mut buf);
    let row = a.view("w", 0, 16, F32, &[1, 4], &[4, 1]).expect("hợp lệ");
    let v = row.last_dim_vector("norm weight").expect("liền");
    assert_eq!((v.shape(), v.stride()), (&[4][..], &[1][..]));
    assert_eq!(v.desc().data, row.desc().data);
    let wide = a.view("w", 0, 4, F32, &[1, 4], &[4, 0]).expect("phát");
    refused(
        wide.last_dim_vector("norm weight"),
        "norm weight: reshaped view spans 16",
    );
    // 1-D và 0-D giữ nguyên để kernel tự kiểm.
    let gap = a.view("w", 0, 28, F32, &[4], &[2]).expect("hợp lệ");
    assert_eq!(gap.last_dim_vector("w").expect("1-D").stride(), [2]);
    let scalar = a.view("w", 0, 4, F32, &[], &[]).expect("hợp lệ");
    assert!(scalar.last_dim_vector("w").expect("0-D").shape().is_empty());
}

#[test]
fn paged_heads_accept_both_flat_layouts() {
    let mut buf = arena(256);
    let a = ArenaMut::new(&mut buf);
    let by_head = a.view("q", 0, 96, F32, &[6, 4], &[4, 1]).expect("hợp lệ");
    let (v, n, d) = by_head.paged_heads(2, 3, None, "c", "q").expect("N*H hàng");
    assert_eq!((n, d), (3, 4));
    assert_eq!((v.shape(), v.stride()), (&[3, 2, 4][..], &[8, 4, 1][..]));
    let by_token = a.view("q", 0, 96, F32, &[3, 8], &[8, 1]).expect("hợp lệ");
    let (v, n, d) = by_token
        .paged_heads(2, 3, Some(4), "c", "q")
        .expect("N hàng");
    assert_eq!((n, d), (3, 4));
    assert_eq!((v.shape(), v.stride()), (&[3, 2, 4][..], &[8, 4, 1][..]));

    let refuse = |v: &TensorView<'_>, heads, want_d, want: &str| {
        let got = detail(v.paged_heads(heads, 3, want_d, "c", "q"));
        assert!(got.starts_with("paged call c: q "), "{got}");
        assert!(got.contains(want), "{got:?} không chứa {want:?}");
    };
    refuse(&by_head, 0, None, "heads must be >= 1");
    refuse(&by_head, 4, None, "not a multiple");
    refuse(&by_head, 2, Some(5), "differs from D 5");
    let flat = by_head.flatten_contiguous("t").expect("liền");
    refuse(&flat, 2, None, "must be 2-D");
    let gap = a.view("q", 0, 116, F32, &[6, 4], &[5, 1]).expect("hợp lệ");
    refuse(&gap, 2, None, "must be contiguous");
    let none = a.view("q", 0, 0, F32, &[6, 0], &[0, 1]).expect("rỗng");
    refuse(&none, 2, None, "D must be >= 1");
}

/// Kernel thật chạy qua view và `CallEnv`; hai view chồng nhau dựng được và tới kernel, kernel
/// trả ALIAS mà không ghi byte nào.
#[test]
fn kernels_run_through_views_and_report_overlap() {
    let mut paths = vec![KernelPath::Ref];
    if check_fast_cpu().is_ok() {
        paths.push(KernelPath::Fast);
    }
    for path in paths {
        let mut buf = arena(128);
        for (i, chunk) in buf[..32].as_chunks_mut::<4>().0.iter_mut().enumerate() {
            *chunk = (i as f32).to_ne_bytes();
        }
        let mut ws = arena(4096);
        let mut a = ArenaMut::new(&mut buf);
        let forbidden = [a.addr_range()];
        let mut env = CallEnv::new(path, &forbidden, &mut ws).expect("đủ cờ CPU");
        let mut scale = |out: &TensorView<'_>, x: &TensorView<'_>| {
            let (path, forbidden) = (env.path(), env.forbidden());
            let (ws, ws_bytes) = env.workspace();
            // SAFETY: hai view đã kiểm trên arena còn được mượn; workspace là vùng khác, không
            // luồng nào khác chạm các vùng này.
            unsafe {
                dispatch_scale_checked(out.desc(), x.desc(), 2.0, path, forbidden, ws, ws_bytes)
            }
        };
        let before = a.bytes().to_vec();
        {
            let x = a.view("x", 0, 32, F32, &[8], &[1]).expect("hợp lệ");
            let over = a.view("o", 16, 32, F32, &[8], &[1]).expect("chồng nhau");
            match scale(&over, &x) {
                Err(DispatchError::KernelStatus { status, .. }) => assert_eq!(status, MLL_E_ALIAS),
                other => panic!("{path:?}: {other:?}"),
            }
        }
        assert_eq!(a.bytes(), before, "{path:?}: đã ghi trước khi báo ALIAS");
        {
            let x = a.view("x", 0, 32, F32, &[8], &[1]).expect("hợp lệ");
            let out = a.view("o", 64, 32, F32, &[8], &[1]).expect("hợp lệ");
            scale(&out, &x).expect("rời nhau");
        }
        for (i, chunk) in a.bytes()[64..96].as_chunks::<4>().0.iter().enumerate() {
            assert_eq!(f32::from_ne_bytes(*chunk), 2.0 * i as f32, "{path:?}");
        }
        a.bytes_mut().fill(7);
        assert!(buf.iter().all(|&b| b == 7));
    }
}

#[test]
fn aligned_arena_is_zeroed_aligned_and_refuses_bad_requests() {
    for align in [1u64, 64, 4096, 1 << 21] {
        for len in [0usize, 1, 1000, 5_000_000] {
            let a = AlignedArena::zeroed(len, align).expect("cấp được");
            assert!(a.as_ptr().addr().is_multiple_of(align as usize));
            assert_eq!(a.len(), len);
            assert!(a.iter().all(|&b| b == 0));
        }
    }
    assert!(AlignedArena::zeroed(8, 0).is_none());
    assert!(AlignedArena::zeroed(8, 48).is_none());
    assert!(AlignedArena::zeroed(usize::MAX, 64).is_none());
    // Quá không gian địa chỉ 47 bit: hệ thống từ chối, không abort.
    assert!(AlignedArena::zeroed(1 << 60, 64).is_none());
}

#[test]
fn probe_region_is_aligned_and_refuses_impossible_sizes() {
    for (len, want) in [(0, 64), (64, 64), (1000, 1000)] {
        let p = ProbeRegion::new(len).expect("cấp được");
        assert!(p.base().addr().is_multiple_of(64));
        assert_eq!(p.size_bytes(), want);
    }
    assert!(ProbeRegion::new(u64::MAX).is_none());
    assert!(ProbeRegion::new(1 << 60).is_none());
}

/// Chạy trên luồng riêng: MXCSR thuộc từng luồng nên các test khác không bị đổi.
#[cfg(target_arch = "x86_64")]
#[test]
fn ftz_daz_affects_only_the_calling_thread() {
    fn halved() -> f32 {
        black_box(black_box(f32::MIN_POSITIVE) * black_box(0.5))
    }
    assert!(halved() > 0.0);
    std::thread::spawn(|| {
        set_ftz_daz();
        assert_eq!(halved(), 0.0);
    })
    .join()
    .expect("luồng con");
    assert!(halved() > 0.0);
}

#[test]
fn half_conversions_round_to_nearest_even() {
    for (x, bf16, f16) in [
        (0.0f32, 0x0000u16, 0x0000u16),
        (-0.0, 0x8000, 0x8000),
        (1.0, 0x3f80, 0x3c00),
        (-2.0, 0xc000, 0xc000),
        (f32::INFINITY, 0x7f80, 0x7c00),
        (65504.0, 0x4780, 0x7bff),
        (65520.0, 0x4780, 0x7c00),
        // Nửa đường: bf16 xuống số chẵn, rồi lên số chẵn.
        (f32::from_bits(0x3f80_8000), 0x3f80, 0x3c04),
        (f32::from_bits(0x3f81_8000), 0x3f82, 0x3c0c),
    ] {
        assert_eq!(f32_to_bf16(x), bf16, "bf16({x})");
        assert_eq!(f32_to_f16(x), f16, "f16({x})");
    }
}

#[test]
fn children_peak_rss_is_reported_after_a_child_exits() {
    let status = std::process::Command::new("true").status().expect("chạy");
    assert!(status.success());
    let peak = children_peak_rss_kib().expect("getrusage");
    // Tiến trình nào cũng chạm vài trang; quá 1 TiB là đọc sai trường.
    assert!((64..1 << 30).contains(&peak), "{peak} KiB");
}

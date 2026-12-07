use super::*;

/// Typed buffer views of integer formats are marked in the table of
/// strides; float, normalized, raw and structured ones are not, and the
/// mark leaves the stride as it was. (After cool_fox 9a6c829d6.)
#[test]
fn integer_typed_buffer_views_are_marked_in_the_table_of_strides() {
    use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS};
    // Format, dimension (buffer), first element, count, stride, counter, flags.
    let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
    let srv = |format| View::Shader(0, Some([format, 1, 0x1688, 0, 0, 0, 64, 0, 0, 0]));
    assert_eq!(view_kind(&uav(12, 0, 0)), VIEW_INTEGER, "R16G16B16A16_UINT");
    assert_eq!(view_kind(&uav(57, 0, 0)), VIEW_INTEGER, "R16_UINT");
    assert_eq!(view_kind(&uav(59, 0, 0)), VIEW_INTEGER | VIEW_SIGNED, "R16_SINT");
    assert_eq!(view_kind(&uav(10, 0, 0)), 0, "R16G16B16A16_FLOAT");
    assert_eq!(view_kind(&uav(58, 0, 0)), 0, "R16_SNORM");
    assert_eq!(view_kind(&uav(39, 0, 1)), 0, "raw");
    assert_eq!(view_kind(&uav(0, 16, 0)), 0, "structured");
    assert_eq!(view_kind(&View::Constant(0, 256)), 0, "constant");
    assert_eq!(view_stride(&uav(12, 0, 0)), Some(8));
    assert_eq!(view_kind(&srv(12)), VIEW_INTEGER, "an SRV of R16G16B16A16_UINT");
    assert_eq!(view_stride(&srv(12)), Some(8));
    // What a shader reads of the stride.
    let word = view_stride(&uav(59, 0, 0)).unwrap_or(0) | view_kind(&uav(59, 0, 0));
    assert_eq!(word & VIEW_STRIDE_BITS, 2, "R16_SINT's stride under the marks");
    assert_eq!(VIEW_STRIDE_BITS & (VIEW_INTEGER | VIEW_SIGNED), 0);
}

/// A null unordered buffer view is of the kind the view it stands for
/// would have been made: raw for a raw or structured view (made raw on
/// the host, and read through raw handles), typed for a typed one. A
/// typed null under a raw handle is what GPU-based validation reports
/// as "UAV Dimension Expected: RawBuffer, In Descriptor: TypedBuffer".
#[test]
fn a_null_unordered_buffer_view_is_raw_where_its_view_is() {
    // Format, dimension (buffer), first element, count, stride, counter, flags.
    let uav = |format, stride, flags| View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
    let placed = |format, stride, flags| {
        let mut d = [0u32; 16];
        d[..10].copy_from_slice(&[format, 1, 0, 0, 64, stride, 0, 0, flags, 0]);
        let mut resource = [0u32; 14];
        resource[0] = 1;
        View::Placed(true, resource, d)
    };
    let is_raw = |d: D3D12_UNORDERED_ACCESS_VIEW_DESC| {
        assert_eq!(d.ViewDimension, D3D12_UAV_DIMENSION_BUFFER);
        // SAFETY: a buffer view's union member.
        let b = unsafe { d.Anonymous.Buffer };
        let raw = b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0;
        if raw {
            assert_eq!(d.Format, DXGI_FORMAT_R32_TYPELESS, "a raw view is R32_TYPELESS");
            assert!(b.NumElements > 0);
        } else {
            assert_ne!(d.Format, DXGI_FORMAT_UNKNOWN, "a typed view has a format");
        }
        raw
    };
    assert!(is_raw(null_uav_buffer_desc(&uav(39, 0, 1))), "raw (R32_TYPELESS, RAW)");
    assert!(is_raw(null_uav_buffer_desc(&uav(0, 16, 0))), "structured");
    assert!(is_raw(null_uav_buffer_desc(&placed(39, 0, 1))), "placed raw");
    assert!(is_raw(null_uav_buffer_desc(&placed(0, 8, 0))), "placed structured");
    assert!(!is_raw(null_uav_buffer_desc(&uav(42, 0, 0))), "typed R32_UINT");
    assert!(!is_raw(null_uav_buffer_desc(&uav(2, 0, 0))), "typed R32G32B32A32_FLOAT");
    // The slot's null kind tells raw and typed apart, so a slot holding
    // one is made again when the title writes the other there.
    assert_ne!(null_kind_for(&uav(39, 0, 1)), null_kind_for(&uav(42, 0, 0)));
    assert_eq!(null_kind_for(&uav(0, 16, 0)), null_kind_for(&uav(39, 0, 1)));
    assert_eq!(null_kind_for(&uav(12, 0, 0)), null_kind_for(&uav(42, 0, 0)));
    // A view with no description (`View::Unordered(.., None)` over a
    // buffer) is taken as raw, its null and its slot's null kind both.
    let bare = View::Unordered(0, 0, None);
    assert!(is_raw(null_uav_buffer_desc(&bare)), "no description");
    assert_eq!(null_kind_buf_uav(&bare), NULL_KIND_BUF_UAV_RAW);
    assert_eq!(null_kind_buf_uav(&uav(39, 0, 1)), NULL_KIND_BUF_UAV_RAW);
    assert_eq!(null_kind_buf_uav(&uav(42, 0, 0)), NULL_KIND_BUF_UAV);
}

/// An unordered view of the title's: format, dimension, then zeros (a
/// typed buffer view, or a texture view of mip 0).
fn unordered(format: u32, dimension: u32) -> View {
    View::Unordered(0, 0, Some([format, dimension, 0, 0, 0, 0, 0, 0, 0, 0]))
}

/// The null unordered view standing for `view`, as `null_for` makes it.
fn null_unordered(view: &View) -> D3D12_UNORDERED_ACCESS_VIEW_DESC {
    let (buffer, dimension) = match view {
        View::Unordered(_, _, desc) => (desc.is_some_and(|d| d[1] == 1), desc.map(|d| d[1])),
        View::Placed(true, resource, desc) => (resource[0] == 1, Some(desc[1])),
        _ => panic!("not an unordered view"),
    };
    if buffer { null_uav_buffer_desc(view) } else { null_uav_desc(dimension, unordered_format(view)) }
}

/// An unordered view's description as dwords, without the last, which
/// no member of its union reaches.
fn words(desc: &D3D12_UNORDERED_ACCESS_VIEW_DESC) -> [u32; 9] {
    let mut words = [0; 9];
    words.copy_from_slice(&view_words(desc)[..9]);
    words
}

/// The raw null unordered buffer view: R32_TYPELESS, a buffer, one
/// element, raw.
const RAW_NULL: [u32; 9] = [39, 1, 0, 0, 1, 0, 0, 0, 1];

/// The channel class of each view format: float for the float,
/// normalized, depth and typeless ones, unsigned and signed for the
/// integer ones, none for no format and for the formats no unordered
/// view has (block-compressed, video, numbers that are no format).
#[test]
fn a_view_format_has_the_channel_class_shaders_take_it_in() {
    use Channels::{Float, Signed, Unsigned};
    use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    let all = |formats: &[u32], class| {
        for &f in formats {
            assert_eq!(channels(f), class, "format {f}");
        }
    };
    // FLOAT: R32G32B32A32, R32G32B32, R16G16B16A16, R32G32, R11G11B10,
    // R16G16, R32, R16, R9G9B9E5, the console's 10-bit float colours.
    all(&[2, 6, 10, 16, 26, 34, 41, 54, 67, 116, 117], Some(Float));
    // UNORM: R16G16B16A16, R10G10B10A2, R8G8B8A8, R16G16, R8G8, R16, R8,
    // A8, B5G6R5, B5G5R5A1, B8G8R8A8, B8G8R8X8, B4G4R4A4.
    all(&[11, 24, 28, 35, 49, 56, 61, 65, 85, 86, 87, 88, 115], Some(Float));
    // SNORM, then sRGB.
    all(&[13, 31, 37, 51, 58, 63], Some(Float));
    all(&[29, 91, 93], Some(Float));
    // UINT, then SINT.
    all(&[3, 7, 12, 17, 25, 30, 36, 42, 50, 57, 62], Some(Unsigned));
    all(&[4, 8, 14, 18, 32, 38, 43, 52, 59, 64], Some(Signed));
    // Depth, as the colour a shader reads it as (D32_FLOAT_S8X24_UINT,
    // R32_FLOAT_X8X24, D32_FLOAT, D24_UNORM_S8_UINT, R24_UNORM_X8,
    // D16_UNORM, the console's D16_UNORM_S8_UINT and R16_UNORM_X8);
    // the stencil planes (X32_G8X24_UINT, X24_G8_UINT, the console's
    // X16_G8_UINT).
    all(&[20, 21, 40, 45, 46, 55, 118, 119], Some(Float));
    all(&[22, 47, 120], Some(Unsigned));
    // Typeless: read as floats.
    all(&[1, 5, 9, 15, 19, 23, 27, 33, 39, 44, 48, 53, 60, 90, 92], Some(Float));
    // None, R1, the packed 4:2:2 pair, block-compressed (BC1 to BC5,
    // BC6H, BC7), video, and numbers past the formats.
    all(&[0, 66, 68, 69], None);
    all(&(70..=84).chain(94..=114).chain(121..=300).collect::<Vec<_>>(), None);
    // The integer formats are those the table of strides marks, but for
    // the stencil planes, which no buffer view has.
    for f in (0..=255).filter(|f| ![22, 47, 120].contains(f)) {
        let marks = match channels(f) {
            Some(Unsigned) => VIEW_INTEGER,
            Some(Signed) => VIEW_INTEGER | VIEW_SIGNED,
            _ => 0,
        };
        assert_eq!(view_kind(&unordered(f, 1)), marks, "format {f}");
    }
}

/// The null standing for an unordered view has the dimension of the
/// view and channels of its format's class, for a typed buffer view and
/// for a texture view of every dimension (1D, 1D array, 2D, 2D array,
/// 3D): float where the view's are float or normalized, unsigned where
/// they are integers. Nothing else of the description moves with the
/// format.
#[test]
fn a_null_unordered_view_has_the_dimension_and_channel_class_of_its_view() {
    // The description's words past the format, by dimension: a typed
    // buffer of no elements; one slice of an array; every slice of a 3D
    // texture.
    let rest = |dimension: u32| -> [u32; 8] {
        match dimension {
            3 | 5 => [dimension, 0, 0, 1, 0, 0, 0, 0],
            8 => [dimension, 0, 0, u32::MAX, 0, 0, 0, 0],
            _ => [dimension, 0, 0, 0, 0, 0, 0, 0],
        }
    };
    for dimension in [1, 2, 3, 4, 5, 8] {
        // R16G16B16A16_FLOAT, R11G11B10_FLOAT, R8G8B8A8_UNORM, sRGB,
        // R16_SNORM, B5G5R5A1_UNORM, D32_FLOAT, R32_TYPELESS (not raw),
        // R8G8B8A8_TYPELESS: R32_FLOAT. R32_UINT, R16G16B16A16_UINT,
        // R8_UINT, a stencil plane, and the signed R32_SINT and
        // R16G16B16A16_SINT (no handle is signed): R32_UINT.
        let float = [10, 26, 28, 29, 58, 86, 40, 39, 27].map(|f| (f, DXGI_FORMAT_R32_FLOAT));
        let unsigned = [42, 12, 62, 47, 43, 14].map(|f| (f, DXGI_FORMAT_R32_UINT));
        for (format, null) in float.into_iter().chain(unsigned) {
            let desc = null_unordered(&unordered(format, dimension));
            assert_eq!(desc.Format, null, "format {format}, dimension {dimension}");
            assert_eq!(words(&desc)[1..], rest(dimension), "format {format}, dimension {dimension}");
        }
    }
    // A view the title placed: its description's format, or the
    // resource description's where it names none.
    let placed = |resource_dimension: u32, resource_format: u32, format: u32, dimension: u32| {
        let mut resource = [0u32; 14];
        (resource[0], resource[8]) = (resource_dimension, resource_format);
        let mut desc = [0u32; 16];
        (desc[0], desc[1]) = (format, dimension);
        View::Placed(true, resource, desc)
    };
    // (Resource dimensions: 1 a buffer, 3 a 2D texture, 4 a 3D one.)
    let (float, unsigned) = (DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R32_UINT);
    assert_eq!(null_unordered(&placed(3, 10, 0, 4)).Format, float, "the resource's R16G16B16A16_FLOAT");
    assert_eq!(null_unordered(&placed(3, 10, 42, 4)).Format, unsigned, "the view's R32_UINT");
    assert_eq!(null_unordered(&placed(4, 42, 10, 8)).Format, float, "the view's R16G16B16A16_FLOAT");
    assert_eq!(null_unordered(&placed(4, 42, 10, 8)).ViewDimension, D3D12_UAV_DIMENSION_TEXTURE3D);
    assert_eq!(null_unordered(&placed(1, 0, 2, 1)).Format, float, "a typed buffer view, R32G32B32A32_FLOAT");
    assert_eq!(null_unordered(&placed(1, 0, 2, 1)).ViewDimension, D3D12_UAV_DIMENSION_BUFFER);
}

/// Where the title's view names no format, or one of no known class,
/// the null is the one made before the class was looked at: R32_UINT in
/// the view's dimension, 2D if it names none, and a raw buffer view for
/// a buffer view with no description.
#[test]
fn a_null_unordered_view_of_no_known_channel_class_is_unsigned_as_before() {
    const R32_UINT: u32 = 42;
    // No description: of a texture, of a buffer.
    assert_eq!(unordered_format(&View::Unordered(0, 0, None)), None);
    assert_eq!(words(&null_uav_desc(None, None)), [R32_UINT, 4, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(words(&null_uav_buffer_desc(&View::Unordered(0, 0, None))), RAW_NULL);
    // A description that names no format, in every dimension.
    assert_eq!(words(&null_unordered(&unordered(0, 2))), [R32_UINT, 2, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(words(&null_unordered(&unordered(0, 3))), [R32_UINT, 3, 0, 0, 1, 0, 0, 0, 0]);
    assert_eq!(words(&null_unordered(&unordered(0, 4))), [R32_UINT, 4, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(words(&null_unordered(&unordered(0, 5))), [R32_UINT, 5, 0, 0, 1, 0, 0, 0, 0]);
    assert_eq!(words(&null_unordered(&unordered(0, 8))), [R32_UINT, 8, 0, 0, u32::MAX, 0, 0, 0, 0]);
    // A dimension that is none of a texture's: 2D.
    assert_eq!(words(&null_unordered(&unordered(0, 0))), [R32_UINT, 4, 0, 0, 0, 0, 0, 0, 0]);
    // Block-compressed (BC1, BC3, BC6H, BC7), video (NV12) and numbers
    // that are no format: no class, the unsigned null.
    for format in [71, 77, 95, 98, 103, 200, u32::MAX] {
        for dimension in [1, 2, 3, 4, 5, 8] {
            let desc = null_unordered(&unordered(format, dimension));
            assert_eq!(desc.Format, DXGI_FORMAT_R32_UINT, "format {format}, dimension {dimension}");
        }
        assert_eq!(null_kind_buf_uav(&unordered(format, 1)), NULL_KIND_BUF_UAV, "format {format}");
    }
    // Raw and structured buffer views: raw, whatever is looked at.
    let raw = View::Unordered(0, 0, Some([39, 1, 0, 0, 64, 0, 0, 0, 1, 0]));
    let structured = View::Unordered(0, 0, Some([0, 1, 0, 0, 64, 16, 0, 0, 0, 0]));
    assert_eq!(words(&null_unordered(&raw)), RAW_NULL);
    assert_eq!(words(&null_unordered(&structured)), RAW_NULL);
}

/// No null description is in the title's own format: the host refuses a
/// null view in a typeless, depth, sRGB or block-compressed format, or
/// one it cannot store, and removes the device. Whatever number the
/// title's description holds, in whatever dimension, the null is in
/// R32_FLOAT or R32_UINT, or raw in R32_TYPELESS.
#[test]
fn a_null_unordered_view_is_in_no_format_the_host_refuses() {
    for format in (0..=300).chain([u32::MAX]) {
        for dimension in 0..=12 {
            let desc = null_unordered(&unordered(format, dimension));
            // (A buffer view that names no format is no typed one.)
            let raw = dimension == 1 && words(&desc) == RAW_NULL;
            assert!(
                raw || matches!(desc.Format, DXGI_FORMAT_R32_FLOAT | DXGI_FORMAT_R32_UINT),
                "format {format}, dimension {dimension}: {:?}",
                desc.Format
            );
        }
        for (stride, flags) in [(0, 1), (16, 0), (16, 1)] {
            let view = View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
            assert_eq!(words(&null_unordered(&view)), RAW_NULL, "format {format}");
        }
    }
}

/// The slot's null kind tells the nulls apart: every kind has a code of
/// its own, and a typed buffer view of float channels has another than
/// one of integers, so a slot that holds the null of one is made again
/// when the title writes the other there. The kind is the null's.
#[test]
fn null_kinds_are_distinct_and_tell_float_channels_from_unsigned() {
    let kinds = [
        NULL_KIND_OTHER,
        NULL_KIND_CBV,
        NULL_KIND_BUF_SRV,
        NULL_KIND_BUF_UAV,
        NULL_KIND_DEFAULT_SRV,
        NULL_KIND_BUF_UAV_RAW,
        NULL_KIND_BUF_UAV_FLOAT,
    ];
    for (i, a) in kinds.iter().enumerate() {
        assert!(kinds[i + 1..].iter().all(|b| a != b), "kind {a} twice");
    }
    // R16G16B16A16_FLOAT, R8G8B8A8_UNORM; R16G16B16A16_UINT, R32_SINT;
    // raw.
    let raw = View::Unordered(0, 0, Some([39, 1, 0, 0, 64, 0, 0, 0, 1, 0]));
    assert_eq!(null_kind_for(&unordered(10, 1)), NULL_KIND_BUF_UAV_FLOAT);
    assert_eq!(null_kind_for(&unordered(28, 1)), NULL_KIND_BUF_UAV_FLOAT);
    assert_eq!(null_kind_for(&unordered(12, 1)), NULL_KIND_BUF_UAV);
    assert_eq!(null_kind_for(&unordered(43, 1)), NULL_KIND_BUF_UAV);
    assert_eq!(null_kind_for(&raw), NULL_KIND_BUF_UAV_RAW);
    // A placed view's likewise.
    let mut resource = [0u32; 14];
    resource[0] = 1;
    let placed = |format: u32| {
        let mut desc = [0u32; 16];
        (desc[0], desc[1]) = (format, 1);
        View::Placed(true, resource, desc)
    };
    assert_eq!(null_kind_for(&placed(10)), NULL_KIND_BUF_UAV_FLOAT);
    assert_eq!(null_kind_for(&placed(12)), NULL_KIND_BUF_UAV);
    // Every buffer view's kind names the null made for it.
    for format in 0..=300 {
        for (stride, flags) in [(0, 0), (0, 1), (16, 0)] {
            let view = View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
            let desc = null_uav_buffer_desc(&view);
            let kind = match desc.Format {
                DXGI_FORMAT_R32_TYPELESS => NULL_KIND_BUF_UAV_RAW,
                DXGI_FORMAT_R32_FLOAT => NULL_KIND_BUF_UAV_FLOAT,
                _ => NULL_KIND_BUF_UAV,
            };
            assert_eq!(null_kind_for(&view), kind, "format {format}, stride {stride}, flags {flags}");
        }
    }
    // A texture view's null is made at every making: no kind is kept.
    assert_eq!(null_kind_for(&unordered(10, 4)), NULL_KIND_OTHER);
}

/// GPU-based validation, #819: "UAV resource format channel class
/// differs from that expected by shader: Component Type Expected:
/// FLOAT/UNORM/SNORM, Component Type In Descriptor: UINT". Translated
/// shaders store to float and normalized views through float handles;
/// the null under one was R32_UINT, for a typed buffer view and for a
/// texture view of any dimension.
#[test]
fn gbv_uav_channel_class_float_expected_uint_in_descriptor() {
    let class = |view: &View| channels(null_unordered(view).Format.0 as u32);
    // A typed buffer view (R32G32B32A32_FLOAT, R16G16B16A16_FLOAT,
    // R32_FLOAT), as the title's own null buffer view where a pass
    // binds nothing.
    for format in [2, 10, 41] {
        assert_eq!(class(&unordered(format, 1)), Some(Channels::Float), "format {format}");
    }
    // 2D targets a dispatch writes (R16G16B16A16_FLOAT, R11G11B10_FLOAT,
    // R8G8B8A8_UNORM, and B5G5R5A1_UNORM, which a host that cannot
    // store it leaves null), their arrays, and a 3D one (the wind
    // field).
    for format in [10, 26, 28, 86] {
        for dimension in [4, 5, 8] {
            assert_eq!(class(&unordered(format, dimension)), Some(Channels::Float), "format {format}");
        }
    }
    // A depth texture's unordered view is its colour twin's, of floats
    // (`twin_uav`): the null too.
    assert_eq!(class(&unordered(40, 4)), Some(Channels::Float));
}

/// GPU-based validation's other pair, "Component Type Expected: UINT,
/// Component Type In Descriptor: SINT" (or FLOAT), is not made in its
/// place: the integer handles of translated shaders (atomics, halves)
/// are unsigned, and the null of an integer view, signed or not, stays
/// unsigned.
#[test]
fn gbv_uav_channel_class_uint_expected_meets_an_unsigned_null() {
    // R32_UINT and R32G32_UINT (atomics), R16G16B16A16_UINT and R16_UINT
    // (halves), then the signed R32_SINT and R16G16B16A16_SINT.
    for format in [42, 17, 12, 57, 43, 14] {
        for dimension in [1, 2, 3, 4, 5, 8] {
            let desc = null_unordered(&unordered(format, dimension));
            assert_eq!(channels(desc.Format.0 as u32), Some(Channels::Unsigned), "format {format}");
        }
    }
}

/// GPU-based validation, #819: "SRV resource format channel class
/// differs ... Component Type Expected: FLOAT/UNORM/SNORM, Component
/// Type In Descriptor: UINT" names no null view. A null shader view is
/// a texture view of normalized channels in the title's dimension, or a
/// raw buffer view, whatever the title's format: none has integer
/// channels.
#[test]
fn gbv_srv_channel_class_uint_in_descriptor_is_no_null_view() {
    let float = |desc: D3D12_SHADER_RESOURCE_VIEW_DESC| channels(desc.Format.0 as u32) == Some(Channels::Float);
    assert!(float(null_view_desc()));
    // R8G8B8A8_UNORM, R32_UINT, R16G16B16A16_SINT, R8_UINT, none, BC7.
    for format in [28, 42, 14, 62, 0, 98] {
        // Texture1D to a cube's array.
        for dimension in 2..=10 {
            let desc = null_like_desc(&[format, dimension, 0, 0, 0, 0, 0, 0, 0, 0]).unwrap();
            assert!(float(desc), "format {format}, dimension {dimension}");
            assert_eq!(desc.ViewDimension.0 as u32, dimension);
        }
        // No dimension, a buffer, a structure: the 2D null of `null_view`.
        for dimension in [0, 1, 11] {
            assert!(null_like_desc(&[format, dimension, 0, 0, 0, 0, 0, 0, 0, 0]).is_none());
        }
    }
    // (The buffer view is raw: validation takes it as of another
    // dimension than a typed handle's, not as of another class.)
    let buffer = null_buffer_view_desc();
    assert_eq!(buffer.Format, DXGI_FORMAT_R32_TYPELESS);
    // SAFETY: a buffer view's union member.
    assert_ne!(unsafe { buffer.Anonymous.Buffer }.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0, 0);
}

/// The host takes every null view the layer makes: with the debug layer
/// on it says nothing of any, for every format number and dimension a
/// title's description may hold, and the device stays.
#[test]
#[ignore = "requires D3D12 with the debug layer (Graphics Tools)"]
fn the_host_takes_every_null_view_description() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::core::Interface;
    // SAFETY: plain D3D12 calls on objects made here; slot 0 of the heap.
    unsafe {
        let mut debug: Option<ID3D12Debug> = None;
        D3D12GetDebugInterface(&mut debug).expect("the debug layer");
        debug.expect("the debug layer").EnableDebugLayer();
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).expect("a device");
        let device = device.expect("a device");
        let queue: ID3D12InfoQueue = device.cast().expect("the debug layer's messages");
        let heap: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 1,
                ..Default::default()
            })
            .expect("a view heap");
        let at = heap.GetCPUDescriptorHandleForHeapStart();
        let said = |what: std::fmt::Arguments| {
            let n = queue.GetNumStoredMessages();
            assert!(n == 0 && device.GetDeviceRemovedReason().is_ok(), "{what}: {n} messages");
        };
        queue.ClearStoredMessages();
        let shader = |desc: &D3D12_SHADER_RESOURCE_VIEW_DESC| {
            device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(desc), at)
        };
        shader(&null_view_desc());
        shader(&null_buffer_view_desc());
        said(format_args!("the null views of no description"));
        for format in (0..=300).chain([u32::MAX]) {
            for dimension in 0..=12 {
                let desc = null_unordered(&unordered(format, dimension));
                device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&desc), at);
                said(format_args!("the null of an unordered view, format {format}, dimension {dimension}"));
                if let Some(desc) = null_like_desc(&[format, dimension, 0, 0, 0, 0, 0, 0, 0, 0]) {
                    shader(&desc);
                    said(format_args!("the null of a shader view, format {format}, dimension {dimension}"));
                }
            }
            for (stride, flags) in [(0, 1), (16, 0)] {
                let view = View::Unordered(0, 0, Some([format, 1, 0, 0, 64, stride, 0, 0, flags, 0]));
                let desc = null_unordered(&view);
                device.CreateUnorderedAccessView(None::<&ID3D12Resource>, None::<&ID3D12Resource>, Some(&desc), at);
                said(format_args!("the null of an untyped unordered buffer view, format {format}"));
            }
        }
    }
}

#[test]
fn copy_memo_defaults_off_and_honors_enable_values() {
    assert!(!parse_copy_memo(None));
    assert!(!parse_copy_memo(Some("")));
    assert!(!parse_copy_memo(Some("0")));
    assert!(!parse_copy_memo(Some("off")));
    assert!(!parse_copy_memo(Some("FALSE")));
    assert!(!parse_copy_memo(Some(" no ")));
    assert!(!parse_copy_memo(Some("invalid")));

    assert!(parse_copy_memo(Some("1")));
    assert!(parse_copy_memo(Some("on")));
    assert!(parse_copy_memo(Some("TRUE")));
    assert!(parse_copy_memo(Some(" yes ")));
}

#[test]
fn copy_memo_weak_does_not_pin_strong_count_and_falls_back_after_eviction() {
    use std::sync::Arc;

    let mut memo: CopyMemo<u64> = CopyMemo::default();
    let owner = Arc::new(42u64);
    assert_eq!(Arc::strong_count(&owner), 1);

    let mut misses = 0u32;
    let mut hits = 0u32;

    // First lookup caches Weak<u64>; once the caller drops its Arc, strong_count stays 1.
    {
        let v1 = memo
            .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                misses += 1;
                Some(owner.clone())
            })
            .expect("cached entry");
        assert_eq!(*v1, 42);
        assert_eq!(Arc::strong_count(&owner), 2);
    }
    assert_eq!(Arc::strong_count(&owner), 1, "CopyMemo must not pin Arc strong_count above 1");
    assert_eq!((misses, hits), (1, 0));

    // Hit upgrades Weak<u64>, runs on_hit, and again leaves strong_count == 1 after drop.
    {
        let v2 = memo
            .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                misses += 1;
                Some(Arc::new(999))
            })
            .expect("cache hit");
        assert_eq!(*v2, 42);
        assert!(Arc::ptr_eq(&v2, &owner));
    }
    assert_eq!(Arc::strong_count(&owner), 1, "CopyMemo hit must leave Arc strong_count at 1");
    assert_eq!((misses, hits), (1, 1));

    // Evict the backing Arc (simulating shadow.rs reclaiming an idle window on another thread).
    drop(owner);

    // Lookup sees dead Weak, clears the stale slot, and falls back to fresh lookup.
    let replacement = Arc::new(99u64);
    {
        let v3 = memo
            .get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
                misses += 1;
                Some(replacement.clone())
            })
            .expect("fallback after eviction");
        assert_eq!(*v3, 99);
        assert!(Arc::ptr_eq(&v3, &replacement));
    }
    assert_eq!(Arc::strong_count(&replacement), 1);
    assert_eq!((misses, hits), (2, 1));
    assert_eq!(memo.filled, 1);

    // If replacement is evicted and lookup returns None, the dead slot stays cleared.
    drop(replacement);
    let gone = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
        misses += 1;
        None
    });
    assert!(gone.is_none());
    assert_eq!(memo.filled, 0);
    assert_eq!((misses, hits), (3, 1));
}

#[test]
fn copy_memo_invalidates_on_list_seq_frame_clear_and_nested_scope() {
    use std::sync::Arc;

    let mut memo: CopyMemo<u64> = CopyMemo::default();
    let a = Arc::new(10u64);
    let b = Arc::new(20u64);
    let c = Arc::new(30u64);
    let d = Arc::new(40u64);
    let mut misses = 0u32;
    let mut hits = 0u32;

    let v1 = memo.get_or_insert_with(0x1000, 1, 10, 0xA000, 64, || 1, || 10, |_| hits += 1, |_, _| {
        misses += 1;
        Some(a.clone())
    });
    assert_eq!(v1.as_deref(), Some(&10));

    // None is never cached.
    let none = memo.get_or_insert_with(0x1000, 1, 10, 0xB000, 64, || 1, || 10, |_| hits += 1, |_, _| {
        misses += 1;
        None
    });
    assert!(none.is_none());

    // Stage seq change invalidates cache.
    let v2 = memo.get_or_insert_with(0x1000, 2, 10, 0xA000, 64, || 2, || 10, |_| hits += 1, |_, _| {
        misses += 1;
        Some(b.clone())
    });
    assert_eq!(v2.as_deref(), Some(&20));

    // Frame change invalidates cache.
    let v3 = memo.get_or_insert_with(0x1000, 2, 11, 0xA000, 64, || 2, || 11, |_| hits += 1, |_, _| {
        misses += 1;
        Some(c.clone())
    });
    assert_eq!(v3.as_deref(), Some(&30));

    // Switching list invalidates cache.
    let v4 = memo.get_or_insert_with(0x2000, 2, 11, 0xA000, 64, || 2, || 11, |_| hits += 1, |_, _| {
        misses += 1;
        Some(d.clone())
    });
    assert_eq!(v4.as_deref(), Some(&40));
    assert_eq!((misses, hits), (5, 0));

    // Targeted clear_for ignores other lists and clears the matching list.
    memo.clear_for(0x1000);
    assert_eq!(memo.filled, 1);
    memo.clear_for(0x2000);
    assert_eq!(memo.filled, 0);

    // Disabled memo_scope_with must not touch MEMO_LIST TLS.
    assert_eq!(MEMO_LIST.get(), 0);
    {
        let _off = memo_scope_with(0x9999, false);
        assert_eq!(MEMO_LIST.get(), 0);
    }
    assert_eq!(MEMO_LIST.get(), 0);

    // Nested enabled MemoScope restores previous list id on drop.
    {
        let _outer = memo_scope_with(0x1111, true);
        assert_eq!(MEMO_LIST.get(), 0x1111);
        {
            let _inner = memo_scope_with(0x2222, true);
            assert_eq!(MEMO_LIST.get(), 0x2222);
        }
        assert_eq!(MEMO_LIST.get(), 0x1111);
    }
    assert_eq!(MEMO_LIST.get(), 0);
}

#[test]
fn copy_memo_rejects_stale_hit_after_concurrent_stage_change() {
    use std::sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicU64, Ordering},
    };

    // Sanity-check that live stage::changed() advances stage::seq() (SeqCst).
    let live_before = crate::descriptor::stage::seq();
    crate::descriptor::stage::changed(0xA000, 0xA040);
    assert!(crate::descriptor::stage::seq() > live_before);

    let seq = Arc::new(AtomicU64::new(1));
    let old_arc = Arc::new(100u64);
    let new_arc = Arc::new(200u64);
    // External holder simulates another command list keeping the old Shadow
    // alive so Weak::upgrade() succeeds despite the concurrent remap.
    let pinned_old = old_arc.clone();
    let mapping = Arc::new(Mutex::new(old_arc));

    let mut memo: CopyMemo<u64> = CopyMemo::default();
    let mut hits = 0u32;
    let mut misses = 0u32;

    // Prime the memo at seq == 1.
    {
        let s0 = seq.load(Ordering::SeqCst);
        let primed = memo
            .get_or_insert_with(
                0x1000,
                s0,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    Some(mapping.lock().unwrap().clone())
                },
            )
            .expect("primed entry");
        assert!(Arc::ptr_eq(&primed, &pinned_old));
    }
    assert_eq!((misses, hits, memo.filled), (1, 0, 1));

    let sampled_seq = Arc::new(Barrier::new(2));
    let remapped = Arc::new(Barrier::new(2));

    std::thread::scope(|scope| {
        let seq_w = seq.clone();
        let map_w = mapping.clone();
        let new_w = new_arc.clone();
        let b_sampled = sampled_seq.clone();
        let b_remapped = remapped.clone();
        let writer = scope.spawn(move || {
            b_sampled.wait();
            {
                let mut guard = map_w.lock().unwrap();
                *guard = new_w;
                seq_w.fetch_add(1, Ordering::SeqCst);
            }
            b_remapped.wait();
        });

        // Reader samples seq_before == 1 and pauses before hitting the memo.
        let seq_before = seq.load(Ordering::SeqCst);
        assert_eq!(seq_before, 1);
        sampled_seq.wait();
        remapped.wait();

        // Old Arc is still live (Weak::upgrade() succeeds), yet the post-hit
        // sequence check must detect seq == 2, discard the stale Arc, clear
        // the memo, and fall back to a fresh lookup returning new_arc.
        assert_eq!(Arc::strong_count(&pinned_old), 1);
        let got = memo
            .get_or_insert_with(
                0x1000,
                seq_before,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    Some(mapping.lock().unwrap().clone())
                },
            )
            .expect("fallback lookup");
        assert!(Arc::ptr_eq(&got, &new_arc), "must return remapped shadow, not stale cached Arc");
        assert_eq!(*got, 200);
        assert_eq!(hits, 0, "stale hit must not run on_hit");
        assert_eq!(misses, 2, "stale hit must fall back to lookup");
        assert_eq!(memo.filled, 0, "stale cache must be cleared on sequence mismatch");
        assert_eq!(Arc::strong_count(&pinned_old), 1, "stale Arc must not remain referenced");

        writer.join().unwrap();
    });

    // Subsequent lookups at the new sequence populate cleanly and hit.
    let s_now = seq.load(Ordering::SeqCst);
    assert_eq!(s_now, 2);
    let fresh = memo
        .get_or_insert_with(
            0x1000,
            s_now,
            10,
            0xA000,
            64,
            || seq.load(Ordering::SeqCst),
            || 10,
            |_| hits += 1,
            |_, _| {
                misses += 1;
                Some(mapping.lock().unwrap().clone())
            },
        )
        .expect("populate at new seq");
    assert!(Arc::ptr_eq(&fresh, &new_arc));
    let cached = memo
        .get_or_insert_with(
            0x1000,
            s_now,
            10,
            0xA000,
            64,
            || seq.load(Ordering::SeqCst),
            || 10,
            |_| hits += 1,
            |_, _| {
                misses += 1;
                None
            },
        )
        .expect("hit at new seq");
    assert!(Arc::ptr_eq(&cached, &new_arc));
    assert_eq!((misses, hits, memo.filled), (3, 1, 1));
}

#[test]
fn copy_memo_does_not_cache_stale_miss_after_concurrent_stage_change() {
    use std::sync::{
        Arc, Barrier, Mutex,
        atomic::{AtomicU64, Ordering},
    };

    let seq = Arc::new(AtomicU64::new(1));
    let old_arc = Arc::new(10u64);
    let new_arc = Arc::new(20u64);
    let pinned_old = old_arc.clone();
    let mapping = Arc::new(Mutex::new(old_arc));

    let mut memo: CopyMemo<u64> = CopyMemo::default();
    let mut hits = 0u32;
    let mut misses = 0u32;

    let entered_lookup = Arc::new(Barrier::new(2));
    let remapped = Arc::new(Barrier::new(2));

    std::thread::scope(|scope| {
        let seq_w = seq.clone();
        let map_w = mapping.clone();
        let new_w = new_arc.clone();
        let b_entered = entered_lookup.clone();
        let b_remapped = remapped.clone();
        let writer = scope.spawn(move || {
            b_entered.wait();
            {
                let mut guard = map_w.lock().unwrap();
                *guard = new_w;
                seq_w.fetch_add(1, Ordering::SeqCst);
            }
            b_remapped.wait();
        });

        // Reader misses at seq == 1; writer advances seq to 2 while lookup runs.
        let seq_before = seq.load(Ordering::SeqCst);
        let got = memo
            .get_or_insert_with(
                0x1000,
                seq_before,
                10,
                0xA000,
                64,
                || seq.load(Ordering::SeqCst),
                || 10,
                |_| hits += 1,
                |_, _| {
                    misses += 1;
                    let snapshot = mapping.lock().unwrap().clone();
                    entered_lookup.wait();
                    remapped.wait();
                    Some(snapshot)
                },
            )
            .expect("in-flight lookup result");
        assert!(Arc::ptr_eq(&got, &pinned_old));
        assert_eq!(
            memo.filled, 0,
            "must not insert lookup result when stage sequence advanced mid-lookup"
        );

        writer.join().unwrap();
    });

    // Next lookup at seq == 2 must miss and return new_arc rather than stale old_arc.
    let s_now = seq.load(Ordering::SeqCst);
    assert_eq!(s_now, 2);
    let next = memo
        .get_or_insert_with(
            0x1000,
            s_now,
            10,
            0xA000,
            64,
            || seq.load(Ordering::SeqCst),
            || 10,
            |_| hits += 1,
            |_, _| {
                misses += 1;
                Some(mapping.lock().unwrap().clone())
            },
        )
        .expect("fresh lookup at seq 2");
    assert!(Arc::ptr_eq(&next, &new_arc));
    assert_eq!((misses, hits, memo.filled), (2, 0, 1));
}

/// A slot given back and taken again at once keeps what its new taker
/// put there: the release takes the old resource before the slot reads
/// free, never the new one after (one slot, two threads, many rounds).
#[test]
fn a_released_slot_taken_again_keeps_the_new_takers_resource() {
    use std::sync::{Arc, Barrier};
    const ROUNDS: usize = 20_000;
    let next = Arc::new(Mutex::new((0u32, vec![true])));
    let kept: Arc<Vec<Mutex<Option<usize>>>> = Arc::new(vec![Mutex::new(None)]);
    let barrier = Arc::new(Barrier::new(2));
    let releaser = {
        let (next, kept, barrier) = (Arc::clone(&next), Arc::clone(&kept), Arc::clone(&barrier));
        std::thread::spawn(move || {
            let mut retired = Vec::new();
            for round in 0..ROUNDS {
                // The slot is taken and keeps this round's old resource.
                *kept[0].lock().unwrap() = Some(2 * round);
                next.lock().unwrap().1[0] = true;
                barrier.wait();
                let mut count = 0;
                retired.extend(give_back(&next, &kept, 0, 1, 0, 1, |given| count = given));
                assert_eq!(count, 1);
                barrier.wait();
                // The taker looks at the slot before the next round.
                barrier.wait();
            }
            retired
        })
    };
    let mut lost = 0;
    for round in 0..ROUNDS {
        barrier.wait();
        // Take the slot as soon as it reads free, and keep a new resource.
        loop {
            let mut guard = next.lock().unwrap();
            if !guard.1[0] {
                guard.1[0] = true;
                break;
            }
            drop(guard);
            std::hint::spin_loop();
        }
        let old = kept[0].lock().unwrap().replace(2 * round + 1);
        assert_ne!(old, Some(2 * round + 1));
        barrier.wait();
        if *kept[0].lock().unwrap() != Some(2 * round + 1) {
            lost += 1;
        }
        barrier.wait();
    }
    let retired = releaser.join().unwrap();
    assert_eq!(lost, 0, "the new taker's resource was taken from it");
    assert!(retired.iter().all(|r| r % 2 == 0), "a new taker's resource was retired");
    // Every old resource went exactly once: by the release, or (when the
    // new taker came first, which the slot's lock orders) never kept.
    assert!(retired.len() <= ROUNDS);
}

/// Only slots that were taken are emptied and counted, and a range past
/// the dynamic slots or one that overflows is cut where they end.
#[test]
fn give_back_counts_and_empties_only_taken_slots() {
    let next = Mutex::new((0u32, vec![true, false, true, true]));
    let kept: Vec<Mutex<Option<u32>>> = (0..6).map(|i| Mutex::new(Some(i))).collect();
    let mut count = 0;
    let old = give_back(&next, &kept, 2, 4, 0, 3, |given| count = given);
    assert_eq!((count, old), (2, vec![2, 4]));
    assert_eq!(*kept[3].lock().unwrap(), Some(3), "a free slot keeps what it had");
    assert_eq!(next.lock().unwrap().1, [false, false, false, true]);
    let old = give_back(&next, &kept, 2, 4, 3, u32::MAX, |given| count = given);
    assert_eq!((count, old), (1, vec![5]));
    let old = give_back(&next, &kept, 2, 4, 9, 1, |_| panic!("nothing to give back"));
    assert!(old.is_empty());
}

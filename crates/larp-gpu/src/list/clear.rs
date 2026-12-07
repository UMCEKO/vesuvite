#[allow(unused_imports)]
use super::*;

pub(super) extern "win64" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    let _zone = larp_tracy::zone_fine!("list: resolve");
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        if unlike(dst, src) {
            return;
        }
        uses(list, dst, RESOLVE_DEST);
        uses(list, src, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        #[cfg(windows)]
        {
            use windows::Win32::Foundation::RECT;
            use windows::Win32::Graphics::Direct3D12::{
                D3D12_RESOLVE_MODE_AVERAGE, ID3D12GraphicsCommandList1,
            };
            use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
            use windows::core::Interface;
            unsafe {
                let (a, b) = (to.GetDesc(), from.GetDesc());
                let format = if crate::resource::stands_in(dst) { a.Format } else { DXGI_FORMAT(format as i32) };
                if (a.Width, a.Height) == (b.Width, b.Height) {
                    list.list
                        .ResolveSubresource(to, dst_sub, from, src_sub, format);
                } else if let Ok(list1) = list.list.cast::<ID3D12GraphicsCommandList1>() {
                    let rect = RECT {
                        left: 0,
                        top: 0,
                        right: a.Width.min(b.Width) as i32,
                        bottom: a.Height.min(b.Height) as i32,
                    };
                    list1.ResolveSubresourceRegion(
                        to,
                        dst_sub,
                        0,
                        0,
                        from,
                        src_sub,
                        Some(&rect),
                        format,
                        D3D12_RESOLVE_MODE_AVERAGE,
                    );
                }
            }
        }
        #[cfg(target_os = "linux")]
        if let Some(backend) = crate::backend::backend() {
            let desc = backend.image_desc(to);
            let fmt = if crate::resource::stands_in(dst) { desc.format } else { larp_gpu_abi::DxgiFormat(format) };
            backend.cmd_resolve_subresource(list.list, to, dst_sub, from, src_sub, fmt);
        }
    }
}

#[repr(C)]
pub(crate) struct Rect {
    pub(super) left: i32,
    pub(super) top: i32,
    pub(super) right: i32,
    pub(super) bottom: i32,
}

pub(super) extern "win64" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    let _zone = larp_tracy::zone_fine!("list: clear");
    let Some(color) = (unsafe { color.as_ref() }) else {
        return;
    };
    #[cfg(windows)]
    {
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::rtv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        #[cfg(feature = "diagnostics")]
        crate::capture::op(std::ptr::from_ref(list) as usize, || {
            let d = unsafe { texture.GetDesc() };
            format!(
                "clear colour of {:#x} {}x{} f{} to {color:?}, {count} rectangles",
                record.resource as usize, d.Width, d.Height, d.Format.0
            )
        });
        #[cfg(feature = "diagnostics")]
        crate::passrec::clear(list, record.resource as usize, || format!("colour to {color:?}, {count} rectangles"));
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(0, Some(texture), record.desc().as_ref());
        unsafe {
            uses(list, record.resource, RENDER_TARGET);
            list.list.ClearRenderTargetView(rtv, color, rects);
        }
    }
    #[cfg(target_os = "linux")]
    if let (Some(list), Some(backend), Some((img, desc))) =
        (host_list(this), crate::backend::backend(), crate::descriptor::host_rtv(handle))
    {
        let rects_slice: &[larp_gpu_abi::Rect] = if count > 0 && !rects.is_null() {
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        } else {
            &[]
        };
        if let Some(record) = crate::descriptor::rtv_record(handle) {
            const RENDER_TARGET: u32 = 0x4;
            uses(list, record.resource, RENDER_TARGET);
        }
        backend.cmd_clear_rtv(list.list, img, &desc, *color, rects_slice);
    }
}

pub(super) extern "win64" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    let _zone = larp_tracy::zone_fine!("list: clear");
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let (Some(list), Some(record)) = (host_list(this), crate::descriptor::dsv_record(handle))
        else {
            return;
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        #[cfg(feature = "diagnostics")]
        crate::capture::op(std::ptr::from_ref(list) as usize, || {
            let d = unsafe { texture.GetDesc() };
            format!(
                "clear depth of {:#x} {}x{} f{} flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles",
                record.resource as usize, d.Width, d.Height, d.Format.0
            )
        });
        #[cfg(feature = "diagnostics")]
        crate::passrec::clear(list, record.resource as usize, || {
            format!("depth flags {flags:#x} to {depth} stencil {stencil}, {count} rectangles")
        });
        const DEPTH_WRITE: u32 = 0x10;
        uses(list, record.resource, DEPTH_WRITE);
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(texture, record.depth_desc().as_ref());
        unsafe {
            list.list
                .ClearDepthStencilView(dsv, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects)
        };
    }
    #[cfg(target_os = "linux")]
    if let (Some(list), Some(backend), Some((img, desc))) =
        (host_list(this), crate::backend::backend(), crate::descriptor::host_dsv(handle))
    {
        let rects_slice: &[larp_gpu_abi::Rect] = if count > 0 && !rects.is_null() {
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        } else {
            &[]
        };
        if let Some(record) = crate::descriptor::dsv_record(handle) {
            const DEPTH_WRITE: u32 = 0x10;
            uses(list, record.resource, DEPTH_WRITE);
            if crate::resource::depth_and_unordered(record.resource) {
                crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        backend.cmd_clear_dsv(list.list, img, &desc, flags & 3, depth, stencil, rects_slice);
    }
}

/// `CopyMemoryToMemoryX(destination, source, size, flags)`: GPU addresses
/// are title memory, copied at submission like buffer copies (if mapped).
pub(super) extern "win64" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    let _zone = larp_tracy::zone_fine!("list: copy memory");
    if let Some(list) = host_list(this)
        && dst != 0
        && src != 0
        && !copy_owned(list, dst, src, len)
    {
        let len = len as usize;
        list.defer(move || {
            if crate::texture::committed(src as *const u8, len)
                && crate::texture::committed(dst as *const u8, len)
            {
                // SAFETY: both ranges are committed title memory.
                unsafe { std::ptr::copy(src as *const u8, dst as *mut u8, len) };
            }
        });
    }
}

/// `DriverHintX(feature, value)`: no hints for the host.
pub(super) extern "win64" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

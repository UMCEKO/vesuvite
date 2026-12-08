#[allow(unused_imports)]
use super::*;

/// The host GPU's copy of a title resource, if it has one: made now if
/// this is the texture's first use ([`Hosted`]). Asking is a use; what must
/// not count as one asks `host_made`.
#[cfg(windows)]
pub(crate) fn host_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    Some(unsafe { &*std::ptr::from_ref(&host.texture) })
}

#[cfg(target_os = "linux")]
pub(crate) fn host_resource(this: This) -> Option<larp_gpu_abi::ImageId> {
    if this.is_null() {
        return None;
    }
    let (host, _) = hosted(this, true)?;
    Some(host.image)
}

/// A title texture's host copy, shared, for a list to hold.
pub(crate) fn host_copy(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, true).map(|made| made.0)
}

/// A title texture's host copy and twin, made now if this is its first use,
/// in one ask ([`hosted`]): what a use passes down to the steps that need
/// either. Asking is a use.
pub(crate) fn host_side(this: This) -> Option<Made> {
    if this.is_null() {
        return None;
    }
    hosted(this, true)
}

#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub(crate) fn host_exists(this: This) -> bool {
    use std::sync::atomic::Ordering::{Acquire, Relaxed};
    if this.is_null() {
        return false;
    }
    let r = resource(this);
    if r.desc.dimension == BUFFER {
        return false;
    }
    if r.host.made_ready.load(Acquire) {
        return true;
    }
    if r.host.refused.load(Relaxed) {
        return false;
    }
    hosted(this, true).is_some()
}

/// Whether the host wrote texture `this` by a copy or resolve
/// ([`Hosted::host_written`]). `this` is a live resource.
pub(crate) fn host_wrote(this: This) -> bool {
    !this.is_null() && resource(this).host.host_written.load(std::sync::atomic::Ordering::Relaxed)
}

/// The host writes texture `this` by a copy or resolve: whether it had not
/// before.
pub(crate) fn note_host_written(this: This) -> bool {
    !this.is_null() && !resource(this).host.host_written.swap(true, std::sync::atomic::Ordering::Relaxed)
}

/// Diagnostics: whether a title texture's host copy is fed by the title's
/// events (`None`: no host copy), asked without counting as a use.
#[cfg(feature = "diagnostics")]
pub(crate) fn host_copy_fed(this: This) -> Option<bool> {
    if this.is_null() {
        return None;
    }
    resource(this).host.made.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|(h, _)| h.fed())
}

/// A title texture's host copy if it is made, without making it.
pub(crate) fn host_copy_made(this: This) -> Option<std::sync::Arc<HostTexture>> {
    if this.is_null() {
        return None;
    }
    hosted(this, false).map(|made| made.0)
}

/// Whether `this` is one of our resources (a pointer the title hands back).
pub(crate) fn is_resource(this: This) -> bool {
    // SAFETY: the caller's pointer is an object of ours or null.
    !this.is_null() && unsafe { (*this).table() } == RESOURCE_FUNCTIONS.0.as_ptr()
}

/// The host's description of the texture the title describes with `desc`:
/// what [`host_texture`] makes it with.
pub(super) fn host_desc(desc: &ResourceDesc) -> ResourceDesc {
    const PC_FLAGS: u32 = 0xf; // render target, depth, UAV, no shader access
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags &= PC_FLAGS;
    // PC refuses depth targets that are also unordered-access (the console
    // allows both; the title's shadow maps ask for it).
    // The host copy loses the unordered access: shaders write a colour
    // twin instead ([`Twin`]).
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if d.flags & DEPTH != 0 {
        d.flags &= !UNORDERED;
    }
    d.format = pc_format(d.format);
    const TARGET: u32 = 1;
    if d.flags & (TARGET | UNORDERED) != 0 {
        d.format = target_format(d.format);
    }
    const DENY_SHADER_RESOURCE: u32 = 8;
    if d.flags & DENY_SHADER_RESOURCE == 0
        && let Some(&(_, typeless)) = DEPTH_FORMATS.iter().find(|&&(f, _)| f == d.format)
    {
        d.format = typeless;
    }
    // The host has no sRGB unordered access: such textures are typeless,
    // their unordered access views plain UNORM.
    if d.flags & UNORDERED != 0 && SRGB.iter().any(|&(srgb, _)| srgb == d.format) {
        d.format = family(d.format);
    }
    d
}

/// A host texture like the title's: same description, in GPU memory,
/// without the console's layout and flags. With the formats outside its
/// family it is castable to (`crate::formatviews::casts_for`; `title`: the
/// title's own castable list, none for a texture that is never castable: one
/// made for views placed in memory). A title texture's is made through
/// `ID3D12Device10` in host layout `state` (the title's barriers name it,
/// `crate::barriers`), with that list where the host casts, and without it
/// (and none) where it does not or refuses it; one made for views placed in
/// memory is the layer's own, placed in a heap in legacy state `state`.
/// `at`: the address of a title's object at an address (0: none): one in
/// the alias pool is placed in the pool's heap where its host copies share
/// memory (`crate::poolheap`), else and otherwise committed.
#[cfg(windows)]
pub(super) fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title: Option<&[u32]>,
    at: usize,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, Box<[u32]>)> {
    // (The description it is made with: [`host_desc`].)
    use windows::Win32::Graphics::Direct3D12::*;
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let d = host_desc(desc);
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0 {
        DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    // The clear value names the format too: format, then color or depth
    // and stencil (5 words).
    let clear_value = (!clear.is_null()).then(|| {
        // SAFETY: the title passes a whole clear value.
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        value
    });
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    // For `crate::host::note_texture`: a title's texture object, or one made
    // for a texture the title placed in memory itself.
    let what = if title.is_some() { "texture" } else { "placed texture" };
    let name = |t: &ID3D12Resource, castable: bool| {
        crate::host::name(t, || {
            format!(
                "texture {}x{} f{} flags {:#x}{}",
                d.width,
                d.height,
                d.format,
                d.flags,
                if castable { " castable" } else { "" }
            )
        });
    };
    // A texture the title placed ([`placed_host_texture`]): a piece of a
    // heap that stays (`crate::texheap`), not a committed texture of its
    // own, which the title's streaming would make by the thousand a second.
    let Some(title) = title else {
        let _zone = larp_tracy::zone!("host texture: placed in a heap");
        let state = D3D12_RESOURCE_STATES(crate::host::legal_for(d.flags, crate::host::texture_state(state)) as i32);
        let texture = crate::texheap::texture(host, (&raw const d).cast(), state)?;
        name(&texture, false);
        crate::host::note_texture(what, &texture);
        return Some((texture, Box::default()));
    };
    let device = host.device10()?;
    let mut casts = crate::formatviews::casts_for(d.format, d.flags, d.sample_count, title);
    if !casts.is_empty() && crate::formatviews::casting().is_none() {
        crate::formatviews::add(crate::formatviews::N::NoCap, 1);
        casts.clear();
    }
    // SAFETY: the description has the host layout (checked size, same
    // fields).
    let plain = unsafe { std::ptr::from_ref(&d).cast::<D3D12_RESOURCE_DESC>().read() };
    let desc1 = D3D12_RESOURCE_DESC1 {
        Dimension: plain.Dimension,
        Alignment: plain.Alignment,
        Width: plain.Width,
        Height: plain.Height,
        DepthOrArraySize: plain.DepthOrArraySize,
        MipLevels: plain.MipLevels,
        Format: plain.Format,
        SampleDesc: plain.SampleDesc,
        Layout: plain.Layout,
        Flags: plain.Flags,
        SamplerFeedbackMipRegion: D3D12_MIP_REGION::default(),
    };
    let pooled = std::cell::Cell::new(false);
    let in_pool = if at != 0 { crate::poolheap::texture(at, &plain) } else { None };
    let make = |casts: &[u32]| {
        let formats: Vec<windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT> =
            casts.iter().map(|&f| windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT(f as i32)).collect();
        let mut texture: Option<ID3D12Resource> = None;
        if let Some((pool_heap, offset)) = &in_pool {
            let _zone = larp_tracy::zone!("host texture: CreatePlacedResource2");
            // SAFETY: as the committed creation below, in a live heap at
            // an offset of its layout's.
            let made = unsafe {
                device.CreatePlacedResource2(
                    pool_heap,
                    *offset,
                    &desc1,
                    D3D12_BARRIER_LAYOUT(state as i32),
                    clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                    (!formats.is_empty()).then_some(formats.as_slice()),
                    &mut texture,
                )
            };
            match (made, texture.take()) {
                (Ok(()), Some(t)) if crate::poolheap::hold(&t, pool_heap) => {
                    pooled.set(true);
                    return Ok(Some(t));
                }
                (made, _) => {
                    crate::poolheap::refused();
                    static SAID: std::sync::Once = std::sync::Once::new();
                    SAID.call_once(|| {
                        tracing::warn!(
                            error = ?made.err(),
                            desc = ?d,
                            offset,
                            "a texture of the alias pool could not be placed in the pool's heap: committed instead (said \
                             once; counted)"
                        );
                    });
                }
            }
        }
        let _zone = larp_tracy::zone!("host texture: CreateCommittedResource3");
        // SAFETY: a description of the host's layout, a clear value of the
        // same (format, then color or depth and stencil), the formats as
        // many as given; the out pointer is ours.
        let made = unsafe {
            device.CreateCommittedResource3(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc1,
                D3D12_BARRIER_LAYOUT(state as i32),
                clear_value.as_ref().map(|v| std::ptr::from_ref(v).cast()),
                None::<&ID3D12ProtectedResourceSession>,
                (!formats.is_empty()).then_some(formats.as_slice()),
                &mut texture,
            )
        };
        made.map(|()| texture)
    };
    let mut made = make(&casts);
    if !casts.is_empty() && !matches!(made, Ok(Some(_))) {
        crate::formatviews::add(crate::formatviews::N::Failed, 1);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?made.as_ref().err(),
                desc = ?d,
                ?casts,
                "format views: the host refused a castable texture; made without the list, its views in another \
                 format copied into (said once; counted)"
            );
        });
        casts.clear();
        made = make(&casts);
    }
    match made {
        Ok(Some(t)) => {
            // (One placed in the alias pool's heap is counted with the heap.)
            if !pooled.get() {
                crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &t);
            }
            name(&t, !casts.is_empty());
            crate::host::note_texture(what, &t);
            Some((t, casts.into_boxed_slice()))
        }
        made => {
            tracing::warn!(error = ?made.err(), desc = ?d, layout = state, "no host texture");
            None
        }
    }
}

/// The account's count a streamed placement of kind `how` is in, and whether it was placed on 4 KiB.
#[cfg(target_os = "linux")]
fn streamed_counts(how: u32, saved: u64) -> (Option<usize>, bool) {
    let kind = match how {
        1 => Some(crate::cardmem::PAST_TARGET),
        3 => Some(crate::cardmem::OWN_HEAP),
        _ => None,
    };
    (kind, how == 2 || saved > 0)
}

#[cfg(target_os = "linux")]
fn count_streamed(how: u32, saved: u64) {
    let (kind, small) = streamed_counts(how, saved);
    if let Some(kind) = kind {
        crate::cardmem::add(kind, 1);
    }
    crate::cardmem::add(crate::cardmem::PLACED, 1);
    if small {
        crate::cardmem::add(crate::cardmem::PLACED_SMALL, 1);
        crate::cardmem::add(crate::cardmem::PLACED_SMALL_SAVED, saved);
    }
}

#[cfg(target_os = "linux")]
pub(super) fn host_texture(
    desc: &ResourceDesc,
    state: u32,
    clear: *const c_void,
    title: Option<&[u32]>,
    _at: usize,
) -> Option<(larp_gpu_abi::ImageId, Box<[u32]>)> {
    if desc.dimension == BUFFER {
        return None;
    }
    let host = crate::host::host()?;
    let backend = host.backend();
    let d = host_desc(desc);
    const TARGET: u32 = 1;
    const DEPTH: u32 = 2;
    const UNORDERED: u32 = 4;
    if desc.flags & DEPTH != 0 && desc.flags & UNORDERED != 0 {
        DEPTH_UNORDERED[0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    let clear_value = (!clear.is_null()).then(|| {
        let mut value = unsafe { clear.cast::<[u32; 5]>().read_unaligned() };
        value[0] = pc_format(value[0]);
        if d.flags & (TARGET | UNORDERED) != 0 {
            value[0] = target_format(value[0]);
        }
        let fmt = larp_gpu_abi::DxgiFormat(value[0]);
        if d.flags & DEPTH != 0 {
            larp_gpu_abi::ClearValue::DepthStencil {
                format: fmt,
                depth: f32::from_bits(value[1]),
                stencil: (value[2] & 0xff) as u8,
            }
        } else {
            larp_gpu_abi::ClearValue::Color {
                format: fmt,
                rgba: [
                    f32::from_bits(value[1]),
                    f32::from_bits(value[2]),
                    f32::from_bits(value[3]),
                    f32::from_bits(value[4]),
                ],
            }
        }
    });
    let abi_d = to_abi_desc(&d);
    let Some(title) = title else {
        const STREAMED_BLOCK: u64 = 64 << 20;
        let grow = crate::cardmem::may_grow(STREAMED_BLOCK);
        let (image, info) = backend.alloc_streamed_image(&abi_d, state, grow).ok()?;
        count_streamed(info.how, info.saved);
        backend.set_image_debug_name(image, &format!("placed texture {}x{} f{}", d.width, d.height, d.format));
        return Some((image, Box::default()));
    };
    let mut casts = crate::formatviews::casts_for(d.format, d.flags, d.sample_count, title);
    if !casts.is_empty() && !crate::formatviews::casting() {
        crate::formatviews::add(crate::formatviews::N::NoCap, 1);
        casts.clear();
    }
    let castable: Vec<larp_gpu_abi::DxgiFormat> = casts.iter().map(|&f| larp_gpu_abi::DxgiFormat(f)).collect();
    let mut made = backend.create_image(larp_gpu_abi::MemoryPool::Textures, &abi_d, state, &castable, clear_value);
    if !casts.is_empty() && made.is_err() {
        crate::formatviews::add(crate::formatviews::N::Failed, 1);
        casts.clear();
        made = backend.create_image(larp_gpu_abi::MemoryPool::Textures, &abi_d, state, &[], clear_value);
    }
    match made {
        Ok(image) => {
            backend.set_image_debug_name(image, &format!("texture {}x{} f{} flags {:#x}", d.width, d.height, d.format, d.flags));
            Some((image, casts.into_boxed_slice()))
        }
        Err(e) => {
            tracing::warn!(error = %e, desc = ?d, layout = state, "no host texture");
            None
        }
    }
}

/// A texture's console memory and description; `None` for buffers and for
/// an object at a loaded handle, which has no memory.
pub(crate) fn texture_memory(this: This) -> Option<(*const u8, ResourceDesc)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension != BUFFER && !matches!(r.backing, Backing::Handle(_))).then(|| (r.data().cast_const(), r.desc))
}

/// A buffer's host memory and size; `None` for textures.
pub(crate) fn buffer_bytes(this: This) -> Option<(*mut u8, u64)> {
    if this.is_null() {
        return None;
    }
    let r = resource(this);
    (r.desc.dimension == BUFFER).then(|| (r.data(), r.desc.width))
}

#[cfg(all(test, target_os = "linux"))]
mod streamed_count_tests {
    use super::streamed_counts;
    use crate::cardmem::{OWN_HEAP, PAST_TARGET};

    #[test]
    fn streamed_kinds_and_small_pages() {
        assert_eq!(streamed_counts(0, 0), (None, false));
        assert_eq!(streamed_counts(1, 0), (Some(PAST_TARGET), false));
        assert_eq!(streamed_counts(1, 4096), (Some(PAST_TARGET), true));
        assert_eq!(streamed_counts(2, 61440), (None, true));
        assert_eq!(streamed_counts(3, 0), (Some(OWN_HEAP), false));
    }
}

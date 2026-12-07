#[allow(unused_imports)]
use super::*;

/// The colour twin of a depth texture the title also writes as unordered
/// access. The console allows both on one texture; the host gives a depth
/// texture no unordered access, so shaders write a colour texture of the
/// same size and format family instead, and one is copied into the other
/// where the title's barriers take the depth texture into the unordered
/// access layout and out of it (`crate::barriers`, `HostList::twin_in`,
/// `twin_out`). Its textures are the layer's own: they rest in the
/// unordered access state, and each copy brackets them in its list.
/// A depth texture with a stencil plane gets a twin for each plane (
/// the title's tiled lighting writes each pixel's material class into
/// the depth plane and masks into the stencil plane, then draws each class
/// with the depth test "equal"): the stencil plane's is copied through a
/// buffer, the depth plane's is drawn into the plane by a pass of ours
/// (`HostList::twin_out`). Unordered access views of a multisampled
/// texture stay null.
pub(crate) struct Twin {
    pub(crate) colour: std::sync::Arc<HostTexture>,
    #[cfg(windows)]
    pub(crate) through: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// Cached copyable footprints for the stencil plane's mips and slices
    /// in [`Twin::through`], computed once at twin creation.
    #[cfg(windows)]
    pub(crate) through_rows: Box<[windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT]>,
    #[cfg(target_os = "linux")]
    pub(crate) through: Option<larp_gpu_abi::BufferId>,
    /// For a depth texture with a stencil plane: the twin of its depth
    /// plane, 16 bits a texel for the console's 16-bit depth-stencil
    /// formats and a 32-bit float otherwise. No host colour format holds
    /// the bits of a 24-bit depth plane, so the two are not copied: a pass
    /// draws the twin into the plane.
    pub(crate) plane: Option<std::sync::Arc<HostTexture>>,
    #[allow(dead_code)]
    pub(crate) colour_written: std::sync::atomic::AtomicBool,
    #[allow(dead_code)]
    pub(crate) plane_written: std::sync::atomic::AtomicBool,
    #[cfg(feature = "diagnostics")]
    pub(super) asked: [std::sync::atomic::AtomicBool; 2],
}

impl Drop for Twin {
    fn drop(&mut self) {
        TWINS[0].fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
        #[cfg(target_os = "linux")]
        if let (Some(buf), Some(host)) = (self.through.take(), crate::host::host()) {
            host.retire_buffer(buf);
        }
    }
}

/// Colour twins alive, depth textures with unordered access left without
/// one, and the copies recorded into depth textures and into twins since
/// the last frame-rate line.
pub(crate) static TWINS: [std::sync::atomic::AtomicU64; 4] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Depth planes drawn from their twins by the pass since the last
/// frame-rate line; and since the start, how often a depth plane's twin
/// lacked what was written to the plane (not given to it).
pub(crate) static PLANES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The twin's texture, for the unordered access views of `this`.
#[cfg(windows)]
pub(crate) fn twin_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    #[cfg(feature = "diagnostics")]
    if let Some(t) = &twin {
        t.asked[0].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    twin.map(|t| unsafe { &*std::ptr::from_ref(&t.colour.texture) })
}

#[cfg(target_os = "linux")]
pub(crate) fn twin_resource(this: This) -> Option<larp_gpu_abi::ImageId> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    #[cfg(feature = "diagnostics")]
    if let Some(t) = &twin {
        t.asked[0].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    twin.map(|t| t.colour.image)
}

#[cfg(windows)]
pub(crate) fn twin_plane_resource<'a>(
    this: This,
) -> Option<&'a windows::Win32::Graphics::Direct3D12::ID3D12Resource> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    #[cfg(feature = "diagnostics")]
    if twin.plane.is_some() {
        twin.asked[1].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    twin.plane
        .as_ref()
        .map(|p| unsafe { &*std::ptr::from_ref(&p.texture) })
}

#[cfg(target_os = "linux")]
pub(crate) fn twin_plane_resource(this: This) -> Option<larp_gpu_abi::ImageId> {
    if this.is_null() {
        return None;
    }
    let (_, twin) = hosted(this, true)?;
    let twin = twin?;
    #[cfg(feature = "diagnostics")]
    if twin.plane.is_some() {
        twin.asked[1].store(true, std::sync::atomic::Ordering::Relaxed);
    }
    twin.plane.as_ref().map(|p| p.image)
}

#[cfg(target_os = "linux")]
pub(crate) fn mark_twin_written(this: This, plane: bool) {
    if this.is_null() {
        return;
    }
    if let Some((_, Some(twin))) = hosted(this, true) {
        if plane {
            twin.plane_written.store(true, std::sync::atomic::Ordering::Release);
        } else {
            twin.colour_written.store(true, std::sync::atomic::Ordering::Release);
        }
    }
}

#[cfg(windows)]
pub(super) fn twin_texture(
    desc: &ResourceDesc,
    depth: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    // R32 and R16 typeless: the families of the depth formats of one plane.
    const ONE_PLANE: [u32; 2] = [39, 53];
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    // R32G8X24 and R24G8 typeless: depth with a stencil plane, whose twin
    // is R8 typeless.
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: the description has the host layout, as in `host_texture`;
    // the out pointer is ours.
    let made = unsafe {
        host.device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            (&raw const d).cast(),
            D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
            None,
            &mut texture,
        )
    };
    if let Err(e) = made {
        tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
    }
    let Some(texture) = texture else {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    };
    crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
    crate::host::name(&texture, || {
        format!("depth twin {}x{} f{}", d.width, d.height, d.format)
    });
    crate::host::note_texture("depth twin", &texture);
    // The buffer a stencil plane and its twin are copied through: as big
    // as the plane's mips and slices laid out for a copy (they follow the
    // depth plane's in the texture's subresources).
    let (through, through_rows) = if stencil {
        // SAFETY: a live texture.
        let of = unsafe { depth.GetDesc() };
        let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
        let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
        let mut bytes = 0;
        // SAFETY: a plain query; `rows` has `planes` entries and `bytes` is ours.
        unsafe {
            host.device.GetCopyableFootprints(
                &of,
                planes,
                planes,
                0,
                Some(rows.as_mut_ptr()),
                None,
                None,
                Some(&mut bytes),
            );
        }
        let Some(buffer) = host.uav_buffer(crate::hostmem::Pool::Textures, bytes) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        (Some(buffer), rows.into_boxed_slice())
    } else {
        (None, Vec::new().into_boxed_slice())
    };
    // The twin of the depth plane of a format with a stencil plane: R16
    // typeless (53) for the console's 16-bit depth-stencil formats (118 to
    // 120), whose shaders write 16-bit steps, R32 typeless (39) otherwise.
    let plane = if stencil {
        d.format = if (118..=120).contains(&desc.format) {
            53
        } else {
            39
        };
        let mut texture: Option<ID3D12Resource> = None;
        // SAFETY: as for the first twin.
        let made = unsafe {
            host.device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                (&raw const d).cast(),
                D3D12_RESOURCE_STATES(UNORDERED_ACCESS as i32),
                None,
                &mut texture,
            )
        };
        if let Err(e) = made {
            tracing::warn!(error = %e, desc = ?d, "no twin for a depth plane");
        }
        texture.map(|texture| {
            crate::hostmem::committed(crate::hostmem::Pool::Textures, &heap, &texture);
            crate::host::name(&texture, || {
                format!("depth plane twin {}x{} f{}", d.width, d.height, d.format)
            });
            std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS))
        })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::own(texture, UNORDERED_ACCESS)),
        through,
        through_rows,
        plane,
        colour_written: std::sync::atomic::AtomicBool::new(false),
        plane_written: std::sync::atomic::AtomicBool::new(false),
        #[cfg(feature = "diagnostics")]
        asked: Default::default(),
    }))
}

#[cfg(target_os = "linux")]
pub(super) fn to_abi_desc(d: &ResourceDesc) -> larp_gpu_abi::ResourceDesc {
    larp_gpu_abi::ResourceDesc {
        dimension: d.dimension,
        alignment: d.alignment,
        width: d.width,
        height: d.height,
        depth_or_array_size: d.depth_or_array_size,
        mip_levels: d.mip_levels,
        format: larp_gpu_abi::DxgiFormat(d.format),
        sample_desc: larp_gpu_abi::SampleDesc {
            count: d.sample_count,
            quality: d.sample_quality,
        },
        layout: d.layout,
        flags: d.flags,
    }
}

#[cfg(target_os = "linux")]
pub(super) fn twin_texture(desc: &ResourceDesc, depth: larp_gpu_abi::ImageId) -> Option<std::sync::Arc<Twin>> {
    use std::sync::atomic::Ordering::Relaxed;
    const DEPTH_AND_UNORDERED: u32 = 6;
    const UNORDERED: u32 = 4;
    const UNORDERED_ACCESS: u32 = 0x8;
    const ONE_PLANE: [u32; 2] = [39, 53];
    const WITH_STENCIL: [u32; 2] = [19, 44];
    const R8_TYPELESS: u32 = 60;
    if desc.dimension == BUFFER || desc.flags & DEPTH_AND_UNORDERED != DEPTH_AND_UNORDERED {
        return None;
    }
    let typeless = family(pc_format(desc.format));
    let stencil = WITH_STENCIL.contains(&typeless);
    if !(stencil || ONE_PLANE.contains(&typeless)) || desc.sample_count > 1 {
        TWINS[1].fetch_add(1, Relaxed);
        return None;
    }
    let host = crate::host::host()?;
    let backend = host.backend();
    let mut d = *desc;
    d.layout = 0;
    d.alignment = 0;
    d.flags = UNORDERED;
    d.format = if stencil { R8_TYPELESS } else { typeless };
    let abi_d = to_abi_desc(&d);
    let image = match backend.create_image(
        larp_gpu_abi::MemoryPool::Textures,
        &abi_d,
        crate::barriers::LAYOUT_UNORDERED_ACCESS,
        &[],
        None,
    ) {
        Ok(img) => img,
        Err(e) => {
            tracing::warn!(error = %e, desc = ?d, "no colour twin for a depth texture");
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        }
    };
    backend.set_image_debug_name(image, &format!("depth twin {}x{} f{}", d.width, d.height, d.format));
    let through = if stencil {
        let of = backend.image_desc(depth);
        let mips = if of.mip_levels == 0 {
            of.width.max(u64::from(of.height)).max(1).ilog2() + 1
        } else {
            u32::from(of.mip_levels)
        };
        let planes = mips * u32::from(of.depth_or_array_size.max(1));
        let mut scratch = vec![larp_gpu_abi::PlacedSubresourceFootprint::default(); planes as usize];
        let bytes = backend.copyable_footprints(&of, planes, planes, 0, &mut scratch);
        let Some(buffer) = host.uav_buffer(larp_gpu_abi::MemoryPool::Textures, bytes.max(256)) else {
            TWINS[1].fetch_add(1, Relaxed);
            return None;
        };
        Some(buffer)
    } else {
        None
    };
    let plane = if stencil {
        d.format = if (118..=120).contains(&desc.format) { 53 } else { 39 };
        let abi_p = to_abi_desc(&d);
        backend
            .create_image(
                larp_gpu_abi::MemoryPool::Textures,
                &abi_p,
                crate::barriers::LAYOUT_UNORDERED_ACCESS,
                &[],
                None,
            )
            .ok()
            .map(|img| {
                backend.set_image_debug_name(img, &format!("depth plane twin {}x{} f{}", d.width, d.height, d.format));
                std::sync::Arc::new(HostTexture::own(img, UNORDERED_ACCESS))
            })
    } else {
        None
    };
    TWINS[0].fetch_add(1, Relaxed);
    Some(std::sync::Arc::new(Twin {
        colour: std::sync::Arc::new(HostTexture::own(image, UNORDERED_ACCESS)),
        through,
        plane,
        colour_written: std::sync::atomic::AtomicBool::new(false),
        plane_written: std::sync::atomic::AtomicBool::new(false),
        #[cfg(feature = "diagnostics")]
        asked: Default::default(),
    }))
}

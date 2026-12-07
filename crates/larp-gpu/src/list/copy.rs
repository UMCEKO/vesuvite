#[allow(unused_imports)]
use super::*;

pub(super) const COPY_DEST: u32 = 0x400;
pub(super) const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
pub(super) fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copies: a range reaches outside its buffer");
        return None;
    }
    // SAFETY: inside the buffer, checked above.
    Some(unsafe { data.add(offset as usize) })
}

/// A GPU copy of the title's, `len` bytes from title address `src` to
/// `dst`, of which a side is memory the GPU owns
/// (`crate::regions::owned`), or whose source lies in a buffer object of
/// `crate::bufobj`'s class: recorded where the list stands, on the card,
/// from the source's host copy into the destination's. A side the GPU does
/// not own is handled as a shader's read or write of its copy: the source
/// brought up to date from title memory before the lists, the destination
/// declared written and put back into title memory after the submission. A
/// buffer object's copy holds the object's bytes as they were at the
/// recording (its first use uploads them; `tex_cmd_copy`'s staging buffer
/// is released right after the copy is recorded). False otherwise: the copy
/// is done in title memory at submission, as before.
pub(super) fn copy_owned(list: &crate::host::HostList, dst: u64, src: u64, len: u64) -> bool {
    let n = len as usize;
    // A buffer object of the class as the destination leaves it first: the
    // copy then finds its mirrored copy.
    crate::bufobj::destination(dst as usize, n);
    // The fed heap (`crate::heapfeed`) as either side: its card buffer holds
    // what the card wrote there, and a copy into it made in title memory
    // would not reach it.
    // A piece (`crate::pieces`) as either side: its bytes are on the card
    // only.
    let owned_side = crate::regions::owned(dst as usize, n)
        || crate::regions::owned(src as usize, n)
        || crate::heapfeed::holds(dst, len)
        || crate::heapfeed::holds(src, len)
        || crate::pieces::holds(dst, len)
        || crate::pieces::holds(src, len);
    if len == 0 || !(owned_side || crate::bufobj::in_one(src as usize, n)) {
        // Partly over a taken buffer (`crate::wcheap`): made in title
        // memory, whose bytes there are not the GPU's (counted).
        if len > 0 && (crate::regions::touches_taken(dst as usize, n) || crate::regions::touches_taken(src as usize, n)) {
            crate::regions::refused(crate::regions::Refused::CopyPart, dst as usize, n);
        }
        return false;
    }
    let (Some(from), Some(to), Some(host)) =
        (crate::shadow::find(src, len), crate::shadow::find(dst, len), crate::host::host())
    else {
        // Only a buffer object's source: done in title memory, which holds
        // its bytes.
        if !owned_side {
            return false;
        }
        crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
        return true;
    };
    if from.left(src) < len || to.left(dst) < len {
        if !owned_side {
            return false;
        }
        crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
        return true;
    }
    from.refresh(list, src, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, len));
    to.refresh(list, dst, len, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, len));
    to.gpu_writes(list, dst, len);
    let (at, into) = (from.offset(src), to.offset(dst));
    #[cfg(feature = "diagnostics")]
    if owned_side {
        crate::regions::on_card(dst as usize, src as usize, n);
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, memory the GPU owns"));
    } else {
        list.note_op(|| format!("title copy {src:#x} -> {dst:#x} ({len:#x} bytes) on the card, from a buffer object's copy"));
    }
    crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    #[cfg(windows)]
    unsafe {
        if std::sync::Arc::ptr_eq(&from, &to) {
            use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE};
            let Some(through) = host.uav_buffer(crate::hostmem::Pool::Bind, len) else {
                crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
                return true;
            };
            list.list.CopyBufferRegion(&through, 0, &from.buffer, at, len);
            list.list.ResourceBarrier(&[crate::host::transition(
                &through,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            crate::barriers::wait(list, crate::barriers::Wait::CopyBetween);
            list.list.CopyBufferRegion(&to.buffer, into, &through, 0, len);
            list.keep(&through);
        } else {
            list.list.CopyBufferRegion(&to.buffer, into, &from.buffer, at, len);
        }
    }
    #[cfg(target_os = "linux")]
    if let Some(backend) = crate::backend::backend() {
        let _ = host;
        if std::sync::Arc::ptr_eq(&from, &to) {
            let Ok(through) = backend.create_buffer(
                larp_gpu_abi::MemoryKind::Card,
                larp_gpu_abi::MemoryPool::Bind,
                len,
                true,
                false,
            ) else {
                crate::regions::refused(crate::regions::Refused::Copy, dst as usize, n);
                return true;
            };
            backend.cmd_copy_buffer_region(list.list, through, 0, from.buffer, at, len);
            backend.cmd_legacy_barriers(
                list.list,
                &[larp_gpu_abi::LegacyBarrier::BufferTransition {
                    buffer: through,
                    before: COPY_DEST,
                    after: COPY_SOURCE,
                }],
            );
            crate::barriers::wait(list, crate::barriers::Wait::CopyBetween);
            backend.cmd_copy_buffer_region(list.list, to.buffer, into, through, 0, len);
            struct TempBuf(larp_gpu_abi::BufferId);
            impl Drop for TempBuf {
                fn drop(&mut self) {
                    if let Some(b) = crate::backend::backend() {
                        b.destroy_buffer(self.0);
                    }
                }
            }
            list.hold(Box::new(TempBuf(through)));
        } else {
            backend.cmd_copy_buffer_region(list.list, to.buffer, into, from.buffer, at, len);
        }
    }
    crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
    true
}

/// Buffer to buffer: both are host memory, copied at submission (on the
/// card where a side is memory the GPU owns, [`copy_owned`]).
pub(super) extern "win64" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    let _zone = larp_tracy::zone_fine!("list: copy buffer region");
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
        && !crate::rt::size_copied(list, to as usize, from as usize, len)
        && !copy_owned(list, to as u64, from as u64, len)
    {
        list.defer_copy(to, from, len as usize, crate::host::StepFrom::CopyRegion);
    }
}

/// Whether one of two resources is a target in a stand-in format and the
/// other is not ([`crate::resource::target_format`]): their texels differ
/// in size, so the host cannot copy between them (logged once).
pub(super) fn unlike(dst: This, src: This) -> bool {
    let unlike = crate::resource::stands_in(dst) != crate::resource::stands_in(src);
    if unlike {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::warn!(?dst, ?src, "copies: a copy between a stand-in target and title-format texels skipped (said once)")
        });
    }
    unlike
}

pub(super) extern "win64" fn copy_resource(this: This, dst: This, src: This) {
    let _zone = larp_tracy::zone_fine!("list: copy resource");
    let Some(list) = host_list(this) else {
        return;
    };
    if let (Some(to), Some(from)) = (
        crate::resource::host_resource(dst),
        crate::resource::host_resource(src),
    ) {
        if unlike(dst, src) {
            return;
        }
        // A source the title fills holds what its statements put there
        // (diagnostics: a use before any, counted).
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(from) {
            crate::texture::used(src);
        }
        uses(list, dst, COPY_DEST);
        uses(list, src, COPY_SOURCE);
        crate::texture::host_written(dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
        #[cfg(windows)]
        unsafe {
            list.list.CopyResource(to, from)
        };
        #[cfg(target_os = "linux")]
        if let Some(backend) = crate::backend::backend() {
            backend.cmd_copy_image_whole(list.list, to, from);
        }
    } else if let (Some((to, a)), Some((from, b))) = (
        crate::resource::buffer_bytes(dst),
        crate::resource::buffer_bytes(src),
    ) && !copy_owned(list, to as u64, from as u64, a.min(b))
    {
        list.defer_copy(to, from, a.min(b) as usize, crate::host::StepFrom::CopyResource);
    }
}

pub(super) extern "win64" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    pub(super) resource: This,
    pub(super) kind: u32,
    pub(super) footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
#[cfg(windows)]
pub(super) extern "win64" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    let _zone = larp_tracy::zone_fine!("list: copy texture region");
    use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    // SAFETY: the title passes both locations (null is tolerated).
    let (Some(list), Some(&dst), Some(&src)) = (host_list(this), unsafe { dst.as_ref() }, unsafe {
        src.as_ref()
    }) else {
        return;
    };
    let Some(to) = crate::resource::host_resource(dst.resource) else {
        // Texture to buffer: a read back. The list copies the texels
        // into a host buffer of ours; once it has run they go to the
        // title's buffer (`HostList::defer_read_back`).
        // The title reads two tiny float targets back every frame (5x1
        // and 1x1 RGBA32F, 80 and 16 bytes: one run), and read a buffer
        // nobody wrote.
        static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        let made = read_back(list, dst, x, y, z, src, source_box);
        if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
            static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                return;
            }
            let source = crate::resource::host_resource(src.resource).map(|r| {
                // SAFETY: a live resource.
                let d = unsafe { r.GetDesc() };
                format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
            });
            tracing::debug!(
                copies = n,
                made = ?made,
                source = ?source,
                source_kind = src.kind,
                destination_kind = dst.kind,
                destination_offset = dst.footprint.offset,
                destination_bytes = ?dst.footprint.bytes(),
                "copies: a texture to buffer copy (a read back)"
            );
        }
        return;
    };
    if unlike(dst.resource, src.resource) {
        return;
    }
    let mut from = src;
    let _upload; // keeps the source alive while this call records it
    #[cfg(feature = "diagnostics")]
    let mut read = None;
    if src.kind == FOOTPRINT {
        let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
            return;
        };
        let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
            return;
        };
        // Memory the GPU owns: from its host copy, on the card.
        let (buffer, offset) = if crate::regions::owned(data as usize, bytes as usize) {
            let Some(placed) = owned_footprint_source(list, host, data as u64, bytes) else {
                return;
            };
            placed
        } else {
            let Some((buffer, staging)) = list.upload(host, bytes) else {
                return;
            };
            // The list owns this mapped D3D12 upload buffer. Wine can report
            // its address as MEM_FREE, so use the host-upload path.
            list.defer_fill(staging, data, bytes as usize, crate::host::StepFrom::FillFootprint);
            (buffer, 0)
        };
        from.resource = buffer.as_raw().cast_const().cast();
        from.footprint.offset = offset;
        #[cfg(feature = "diagnostics")]
        {
            // SAFETY: a live buffer.
            read = Some((unsafe { buffer.GetGPUVirtualAddress() } + offset, bytes));
        }
        _upload = buffer;
    } else {
        let Some(texture) = crate::resource::host_resource(src.resource) else {
            return;
        };
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(texture) {
            crate::texture::used(src.resource);
        }
        uses(list, src.resource, COPY_SOURCE);
        from.resource = texture.as_raw().cast_const().cast();
    }
    uses(list, dst.resource, COPY_DEST);
    crate::texture::host_written(dst.resource);
    let mut to_location = dst;
    to_location.resource = to.as_raw().cast_const().cast();
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    {
        let text = || {
            // SAFETY: a live texture; the box is the title's or null.
            let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
            format!(
                "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                dst.resource,
                d.Width,
                d.Height,
                d.Format.0,
                dst.kind,
                src.resource,
                src.kind,
                (src.kind == FOOTPRINT).then_some(src.footprint)
            )
        };
        match read {
            Some(range) => list.note_read(text, range),
            None => list.note_op(text),
        }
    }
    const _: () = assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
    // SAFETY: an open list; both locations in the host's layout, naming
    // live resources; the box is the title's (same layout).
    unsafe {
        list.list.CopyTextureRegion(
            (&raw const to_location).cast(),
            x,
            y,
            z,
            (&raw const from).cast(),
            host_box,
        )
    };
}

/// The buffer and offset a buffer-to-texture copy reads `bytes` of title
/// memory at `data` from, memory the GPU owns: its host copy, where the
/// offset suits a placed footprint (512 bytes); else a buffer of the list's
/// own the bytes are first copied into on the card. `None` (said once) if
/// there is no host copy.
#[cfg(windows)]
pub(super) fn owned_footprint_source(
    list: &crate::host::HostList,
    host: &crate::host::Host,
    data: u64,
    bytes: u64,
) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT,
    };
    let Some(shadow) = crate::shadow::find(data, bytes).filter(|s| s.left(data) >= bytes) else {
        crate::regions::refused(crate::regions::Refused::Copy, data as usize, bytes as usize);
        return None;
    };
    shadow.refresh(list, data, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, bytes));
    #[cfg(feature = "diagnostics")]
    crate::regions::on_card(0, data as usize, bytes as usize);
    let at = shadow.offset(data);
    crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
    if at.is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT)) {
        return Some((shadow.buffer.clone(), at));
    }
    let Some(through) = host.uav_buffer(crate::hostmem::Pool::Bind, bytes) else {
        crate::regions::refused(crate::regions::Refused::Copy, data as usize, bytes as usize);
        return None;
    };
    // SAFETY: an open list; the range lies in the live copy (checked
    // above); `through` is fresh, so in the common state until this copy.
    unsafe {
        list.list.CopyBufferRegion(&through, 0, &shadow.buffer, at, bytes);
        list.list.ResourceBarrier(&[crate::host::transition(
            &through,
            D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_COPY_SOURCE,
        )]);
    }
    list.keep(&through);
    Some((through, 0))
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)]
pub(super) fn read_back(
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    const FOOTPRINT: u32 = 1;
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    // A buffer object of `crate::bufobj`'s class there leaves it: the texels
    // go to title memory.
    crate::bufobj::destination(data as usize, bytes as usize);
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    // Memory the GPU owns: straight into its host copy, on the card, where
    // the title's rows are pitched as the host's and the offset suits a
    // placed footprint; else not made (said once).
    let owned = if crate::regions::owned(data as usize, bytes as usize) {
        use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
        let mut title = dst.footprint;
        title.offset = 0;
        let copy = crate::shadow::find(data as u64, bytes).filter(|s| s.left(data as u64) >= bytes);
        let Some(copy) = copy.filter(|c| {
            title == footprint && c.offset(data as u64).is_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT))
        }) else {
            crate::regions::refused(crate::regions::Refused::ReadBack, data as usize, bytes as usize);
            return Err("into memory the GPU owns, with rows or an offset the host cannot copy to");
        };
        copy.refresh(list, data as u64, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopyDest, bytes as u64));
        copy.gpu_writes(list, data as u64, bytes);
        #[cfg(feature = "diagnostics")]
        crate::regions::on_card(data as usize, 0, bytes as usize);
        title.offset = copy.offset(data as u64);
        Some((copy.buffer.clone(), title))
    } else {
        None
    };
    if let Some((buffer, placed)) = owned {
        #[cfg(feature = "diagnostics")]
        if crate::texture::title_written(texture) {
            crate::texture::used(src.resource);
        }
        uses(list, src.resource, COPY_SOURCE);
        let mut from = src;
        from.resource = texture.as_raw().cast_const().cast();
        let mut to = dst;
        to.resource = buffer.as_raw().cast_const().cast();
        to.footprint = placed;
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
        // SAFETY: an open list; both locations in the host's layout, naming
        // a live texture and the live host copy, which the list keeps; the
        // footprint lies in the copy (checked above); the box is the
        // title's.
        unsafe {
            list.list
                .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
        };
        crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
        return Ok(());
    }
    let buffer = host.read_back_buffer(crate::hostmem::Pool::ReadBack, size).ok_or("no read-back buffer")?;
    #[cfg(feature = "diagnostics")]
    if crate::texture::title_written(texture) {
        crate::texture::used(src.resource);
    }
    uses(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.resource = buffer.as_raw().cast_const().cast();
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe {
        list.list
            .CopyTextureRegion((&raw const to).cast(), 0, 0, 0, (&raw const from).cast(), host_box)
    };
    list.defer_read_back(buffer, data, [row as usize, rows as usize, pitch as usize]);
    Ok(())
}

/// The title's copy of a readback item's level, where it states it
/// (`gctx_copy_from_texture_memory_q`, `crate::copyback::buffers`
/// `item_copy`): subresource `subresource` of title texture `resource` into
/// the item's block `buffer` at `footprint`, recorded in title list `this`
/// where it stands, as a read back of [`copy_texture_region`]'s.
/// False if there is no list or host copy.
#[cfg(windows)]
pub(crate) fn copy_into_block(
    this: This,
    resource: This,
    subresource: u32,
    buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    footprint: windows::Win32::Graphics::Direct3D12::D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
) -> bool {
    use windows::Win32::Graphics::Direct3D12::*;
    let (Some(list), Some(texture)) = (host_list(this), crate::resource::host_resource(resource)) else {
        return false;
    };
    #[cfg(feature = "diagnostics")]
    if crate::texture::title_written(texture) {
        crate::texture::used(resource);
    }
    uses(list, resource, COPY_SOURCE);
    #[cfg(feature = "diagnostics")]
    list.note_op(|| format!("copy of {resource:?} sub {subresource} into a readback item's block"));
    // SAFETY: an open list; a live texture and our buffer, which the list
    // keeps until it is reset; the footprint lies in the buffer.
    unsafe {
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
        };
        list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
    }
    list.keep(buffer);
    true
}

#[cfg(target_os = "linux")]
pub(super) fn to_abi_footprint(f: crate::resource::PlacedFootprint, offset: u64) -> larp_gpu_abi::PlacedSubresourceFootprint {
    let raw = unsafe { std::mem::transmute_copy::<crate::resource::PlacedFootprint, larp_gpu_abi::PlacedSubresourceFootprint>(&f) };
    larp_gpu_abi::PlacedSubresourceFootprint { offset, footprint: raw.footprint }
}

#[cfg(target_os = "linux")]
pub(super) extern "win64" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    let _zone = larp_tracy::zone_fine!("list: copy texture region");
    const FOOTPRINT: u32 = 1;
    let Some(backend) = crate::backend::backend() else { return };
    let (Some(list), Some(&dst), Some(&src)) = (host_list(this), unsafe { dst.as_ref() }, unsafe { src.as_ref() }) else {
        return;
    };
    let src_box = (!source_box.is_null()).then(|| {
        let b = unsafe { *source_box };
        larp_gpu_abi::Box3d { left: b[0], top: b[1], front: b[2], right: b[3], bottom: b[4], back: b[5] }
    });
    let Some(to) = crate::resource::host_resource(dst.resource) else {
        let Some(from_img) = crate::resource::host_resource(src.resource) else { return };
        if dst.kind != FOOTPRINT || src.kind == FOOTPRINT || (x, y, z) != (0, 0, 0) {
            return;
        }
        let Some((footprint, [size, row, rows, pitch])) = dst.footprint.host_rows() else { return };
        let bytes = pitch * (rows - 1) + row;
        let Some(data) = buffer_range(dst.resource, dst.footprint.offset, bytes) else { return };
        crate::bufobj::destination(data as usize, bytes as usize);
        if let Some(shadow) = crate::shadow::find(data as u64, size).filter(|s| s.owned()) {
            let off = shadow.offset(data as u64);
            uses(list, src.resource, COPY_SOURCE);
            let src_loc = larp_gpu_abi::TextureCopyLocation::SubresourceIndex {
                image: from_img,
                subresource: src.footprint.offset as u32,
            };
            list.hold_copy(&shadow);
            crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
            if off.is_multiple_of(512) {
                let dst_loc = larp_gpu_abi::TextureCopyLocation::PlacedFootprint {
                    buffer: shadow.buffer,
                    footprint: to_abi_footprint(footprint, off),
                };
                backend.cmd_copy_texture_region(list.list, &dst_loc, [0, 0, 0], &src_loc, src_box);
            } else if let Ok(tmp) = backend.create_buffer(
                larp_gpu_abi::MemoryKind::Card,
                larp_gpu_abi::MemoryPool::Copies,
                size,
                false,
                false,
            ) {
                let dst_loc = larp_gpu_abi::TextureCopyLocation::PlacedFootprint {
                    buffer: tmp,
                    footprint: to_abi_footprint(footprint, 0),
                };
                backend.cmd_copy_texture_region(list.list, &dst_loc, [0, 0, 0], &src_loc, src_box);
                let barrier = larp_gpu_abi::GlobalBarrier {
                    sync: [larp_gpu_abi::BarrierSync::COPY.0, larp_gpu_abi::BarrierSync::COPY.0],
                    access: [larp_gpu_abi::BarrierAccess::COPY_DEST.0, larp_gpu_abi::BarrierAccess::COPY_SOURCE.0],
                };
                backend.cmd_barrier(list.list, &[barrier], &[], &[]);
                backend.cmd_copy_buffer_region(list.list, shadow.buffer, off, tmp, 0, size);
                list.hold(Box::new(crate::host::OwnedBuffer::new(tmp)));
            }
            crate::barriers::wait(list, crate::barriers::Wait::CopyAfter);
            if !shadow.only_held() {
                shadow.gpu_writes(list, data as u64, size);
            }
            return;
        }
        let Ok(buf) = backend.create_buffer(
            larp_gpu_abi::MemoryKind::ReadBack,
            larp_gpu_abi::MemoryPool::ReadBack,
            size,
            false,
            false,
        ) else {
            return;
        };
        uses(list, src.resource, COPY_SOURCE);
        let dst_loc = larp_gpu_abi::TextureCopyLocation::PlacedFootprint {
            buffer: buf,
            footprint: to_abi_footprint(footprint, 0),
        };
        let src_loc = larp_gpu_abi::TextureCopyLocation::SubresourceIndex {
            image: from_img,
            subresource: src.footprint.offset as u32,
        };
        backend.cmd_copy_texture_region(list.list, &dst_loc, [0, 0, 0], &src_loc, src_box);
        list.defer_read_back(buf, data, [row as usize, rows as usize, pitch as usize]);
        return;
    };
    if unlike(dst.resource, src.resource) {
        return;
    }
    let src_loc = if src.kind == FOOTPRINT {
        let Some(bytes) = src.footprint.bytes() else { return };
        let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else { return };
        if let Some(shadow) = crate::shadow::find(data as u64, bytes).filter(|s| s.owned()) {
            let off = shadow.offset(data as u64);
            shadow.owned_use(list, data as u64, bytes, crate::askwhy::Ask::sized(crate::askwhy::Who::CopySource, bytes));
            crate::barriers::wait(list, crate::barriers::Wait::CopyBefore);
            if off.is_multiple_of(512) {
                larp_gpu_abi::TextureCopyLocation::PlacedFootprint {
                    buffer: shadow.buffer,
                    footprint: to_abi_footprint(src.footprint, off),
                }
            } else {
                let Ok(tmp) = backend.create_buffer(
                    larp_gpu_abi::MemoryKind::Card,
                    larp_gpu_abi::MemoryPool::Copies,
                    bytes,
                    false,
                    false,
                ) else {
                    return;
                };
                backend.cmd_copy_buffer_region(list.list, tmp, 0, shadow.buffer, off, bytes);
                let barrier = larp_gpu_abi::GlobalBarrier {
                    sync: [larp_gpu_abi::BarrierSync::COPY.0, larp_gpu_abi::BarrierSync::COPY.0],
                    access: [larp_gpu_abi::BarrierAccess::COPY_DEST.0, larp_gpu_abi::BarrierAccess::COPY_SOURCE.0],
                };
                backend.cmd_barrier(list.list, &[barrier], &[], &[]);
                list.hold(Box::new(crate::host::OwnedBuffer::new(tmp)));
                larp_gpu_abi::TextureCopyLocation::PlacedFootprint {
                    buffer: tmp,
                    footprint: to_abi_footprint(src.footprint, 0),
                }
            }
        } else {
            let Ok(buf) = backend.create_buffer(
                larp_gpu_abi::MemoryKind::Upload,
                larp_gpu_abi::MemoryPool::Upload,
                bytes,
                false,
                false,
            ) else {
                return;
            };
            let Some(staging) = backend.buffer_mapped_ptr(buf) else {
                backend.destroy_buffer(buf);
                return;
            };
            list.defer_fill(staging, data, bytes as usize, crate::host::StepFrom::FillFootprint);
            list.hold(Box::new(crate::host::OwnedBuffer::new(buf)));
            larp_gpu_abi::TextureCopyLocation::PlacedFootprint {
                buffer: buf,
                footprint: to_abi_footprint(src.footprint, 0),
            }
        }
    } else {
        let Some(from_img) = crate::resource::host_resource(src.resource) else { return };
        uses(list, src.resource, COPY_SOURCE);
        larp_gpu_abi::TextureCopyLocation::SubresourceIndex {
            image: from_img,
            subresource: src.footprint.offset as u32,
        }
    };
    uses(list, dst.resource, COPY_DEST);
    crate::texture::host_written(dst.resource);
    let dst_loc = larp_gpu_abi::TextureCopyLocation::SubresourceIndex {
        image: to,
        subresource: dst.footprint.offset as u32,
    };
    backend.cmd_copy_texture_region(list.list, &dst_loc, [x, y, z], &src_loc, src_box);
}

#[cfg(target_os = "linux")]
pub(crate) fn copy_into_block(
    this: This,
    resource: This,
    subresource: u32,
    buffer: larp_gpu_abi::BufferId,
    footprint: larp_gpu_abi::PlacedSubresourceFootprint,
) -> bool {
    let Some(backend) = crate::backend::backend() else { return false };
    let (Some(list), Some(texture)) = (host_list(this), crate::resource::host_resource(resource)) else {
        return false;
    };
    uses(list, resource, COPY_SOURCE);
    let dst_loc = larp_gpu_abi::TextureCopyLocation::PlacedFootprint { buffer, footprint };
    let src_loc = larp_gpu_abi::TextureCopyLocation::SubresourceIndex { image: texture, subresource };
    backend.cmd_copy_texture_region(list.list, &dst_loc, [0, 0, 0], &src_loc, None);
    true
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
pub(super) extern "win64" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

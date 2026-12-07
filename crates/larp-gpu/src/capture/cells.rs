#[allow(unused_imports)]
use super::*;

/// The grid [`probe_cells`] reads: cells across and down. Cell `i` is the
/// pixel at ((2 (i mod 8) + 1) width / 16, (2 (i / 8) + 1) height / 12).
#[cfg(feature = "diagnostics")]
pub(super) const CELLS: (u32, u32) = (8, 6);
/// Pixels the readback buffer of [`probe_cells`] holds (512 bytes each).
#[cfg(feature = "diagnostics")]
pub(super) const CELL_SLOTS: u64 = 1 << 20;

/// What the draws of the dumped frames did to a grid of pixels of their
/// first target.
#[cfg(feature = "diagnostics")]
pub(super) struct Cells {
    #[cfg(windows)]
    pub(super) buffer: ID3D12Resource,
    #[cfg(target_os = "linux")]
    pub(super) buffer: larp_gpu_abi::BufferId,
    /// Slots handed out.
    pub(super) next: u64,
    /// Per draw: frame, its line in the frame's operations, the target,
    /// the grid's first slot before the draw and after it.
    pub(super) draws: Vec<(u64, u64, usize, u64, u64)>,
    /// Draws not read for want of slots.
    pub(super) full: u64,
}

#[cfg(feature = "diagnostics")]
pub(super) static CELL_READS: std::sync::Mutex<Option<Cells>> = std::sync::Mutex::new(None);

/// With `LARP_DUMP_TARGETS`, in a listed frame: records copies of a grid
/// of pixels of `texture` (a bound render target of 8-bit colour, level 0)
/// into the readback buffer, and gives the grid's first slot. Called before
/// and after a draw, the two say which of the grid's pixels the draw
/// changed ([`cells_of_draw`]): the draw that put something where nothing
/// should be is then named in `frame-<n>-cells.txt`.
#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn probe_cells(list: &ID3D12GraphicsCommandList, texture: &ID3D12Resource) -> Option<u64> {
    if !dumped(crate::queue::presented() + 1) {
        return None;
    }
    // SAFETY: a live resource.
    let d = unsafe { texture.GetDesc() };
    if !matches!(d.Format.0, 27..=29 | 87 | 90 | 91)
        || d.SampleDesc.Count != 1
        || d.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D
        || d.Width < 64
        || d.Height < 64
    {
        return None;
    }
    let n = u64::from(CELLS.0 * CELLS.1);
    let (buffer, base) = {
        let mut cells = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
        if cells.is_none() {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: SLOT * CELL_SLOTS,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
            let mut buffer: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                crate::host::host()?
                    .device
                    .CreateCommittedResource(
                        &heap,
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut buffer,
                    )
                    .ok()?;
            }
            crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, buffer.as_ref()?);
            *cells = Some(Cells { buffer: buffer?, next: 0, draws: Vec::new(), full: 0 });
        }
        let cells = cells.as_mut()?;
        if cells.next + n > CELL_SLOTS {
            cells.full += 1;
            return None;
        }
        cells.next += n;
        (cells.buffer.clone(), cells.next - n)
    };
    const RENDER_TARGET: u32 = 0x4;
    // The target is bound, so in the render target layout.
    let [read, back] = crate::barriers::read_first(texture, RENDER_TARGET, false)?;
    // SAFETY: an open list; locations naming live resources.
    unsafe {
        crate::barriers::record_textures(list, &[read]);
        for i in 0..CELLS.0 * CELLS.1 {
            let (x, y) = (
                (2 * (i % CELLS.0) + 1) * d.Width as u32 / (2 * CELLS.0),
                (2 * (i / CELLS.0) + 1) * d.Height / (2 * CELLS.1),
            );
            let to = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: SLOT * (base + u64::from(i)),
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: d.Format,
                            Width: 1,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let from = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let pixel = D3D12_BOX { left: x, top: y, front: 0, right: x + 1, bottom: y + 1, back: 1 };
            list.CopyTextureRegion(&to, 0, 0, 0, &from, Some(&pixel));
        }
        crate::barriers::record_textures(list, &[back]);
    }
    Some(base)
}

/// Notes a draw (line `op` of the frame's operations) into `target` whose
/// grid was read into the slots from `before` and, after it, from `after`.
#[cfg(feature = "diagnostics")]
pub(crate) fn cells_of_draw(op: u64, target: usize, before: u64, after: u64) {
    let window = crate::queue::presented() + 1;
    let frame = recorded(window).unwrap_or(window);
    if let Some(cells) = CELL_READS.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        cells.draws.push((frame, op, target, before, after));
    }
}

/// At the present of frame `frame`, every submission having run: writes
/// `frame-<n>-cells.txt`, one line per draw that changed a pixel of the
/// grid (its line in `frame-<n>-ops.txt`, the target, each changed cell as
/// `cell:before>after`, bytes in memory order).
#[cfg(all(windows, feature = "diagnostics"))]
pub(super) fn dump_cells(frame: u64) {
    use std::io::Write;
    let mut guard = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(cells), Some(folder)) = (guard.as_mut(), folder()) else { return };
    let (mine, later): (Vec<_>, Vec<_>) = cells.draws.drain(..).partition(|d| d.0 <= frame);
    cells.draws = later;
    let full = std::mem::take(&mut cells.full);
    let used = cells.next;
    if cells.draws.is_empty() {
        cells.next = 0;
    }
    if mine.is_empty() {
        return;
    }
    let Ok(mut file) = std::fs::File::create(folder.join(format!("frame-{frame}-cells.txt"))) else { return };
    let mut data = std::ptr::null_mut();
    // SAFETY: the copies finished; the mapping spans the slots handed out.
    unsafe {
        if cells.buffer.Map(0, None, Some(&mut data)).is_err() {
            return;
        }
        let bytes = std::slice::from_raw_parts(data.cast::<u8>(), (SLOT * used) as usize);
        let at = |slot: u64| {
            let o = (SLOT * slot) as usize;
            u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
        };
        let _ = writeln!(
            file,
            "grid {}x{} of each draw's first target; {} draws read, {} not for want of slots",
            CELLS.0,
            CELLS.1,
            mine.len(),
            full
        );
        for &(_, op, target, before, after) in &mine {
            let changed: Vec<String> = (0..u64::from(CELLS.0 * CELLS.1))
                .filter(|&i| at(before + i) != at(after + i))
                .map(|i| format!("{i}:{:08x}>{:08x}", at(before + i), at(after + i)))
                .collect();
            if !changed.is_empty() {
                let _ = writeln!(file, "{op} {target:#x} {}", changed.join(" "));
            }
        }
        cells.buffer.Unmap(0, None);
    }
}

#[cfg(all(target_os = "linux", feature = "diagnostics"))]
pub(crate) fn probe_cells(cmd: larp_gpu_abi::CmdListHandle, image: larp_gpu_abi::ImageId) -> Option<u64> {
    use larp_gpu_abi::{
        BarrierAccess, BarrierLayout, BarrierSync, Box3d, MemoryKind, MemoryPool, PlacedSubresourceFootprint,
        SubresourceFootprint, TextureBarrier, TextureCopyLocation,
    };
    if !dumped(crate::queue::presented() + 1) {
        return None;
    }
    let backend = crate::backend::backend()?;
    let d = backend.image_desc(image);
    if !matches!(d.format.0, 27..=29 | 87 | 90 | 91)
        || d.sample_desc.count != 1
        || d.dimension != 3
        || d.width < 64
        || d.height < 64
    {
        return None;
    }
    let n = u64::from(CELLS.0 * CELLS.1);
    let (buffer, base) = {
        let mut cells = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
        if cells.is_none() {
            let buffer = backend
                .create_buffer(MemoryKind::ReadBack, MemoryPool::Diagnostics, SLOT * CELL_SLOTS, false, false)
                .ok()?;
            *cells = Some(Cells { buffer, next: 0, draws: Vec::new(), full: 0 });
        }
        let cells = cells.as_mut()?;
        if cells.next + n > CELL_SLOTS {
            cells.full += 1;
            return None;
        }
        cells.next += n;
        (cells.buffer, cells.next - n)
    };
    let read = TextureBarrier {
        sync: [BarrierSync::RENDER_TARGET.0, BarrierSync::COPY.0],
        access: [BarrierAccess::RENDER_TARGET.0, BarrierAccess::COPY_SOURCE.0],
        layout: [BarrierLayout::RENDER_TARGET.0, BarrierLayout::COPY_SOURCE.0],
        image,
        sub: [0; 6],
        discard: false,
    };
    let back = TextureBarrier {
        sync: [BarrierSync::COPY.0, BarrierSync::RENDER_TARGET.0],
        access: [BarrierAccess::COPY_SOURCE.0, BarrierAccess::RENDER_TARGET.0],
        layout: [BarrierLayout::COPY_SOURCE.0, BarrierLayout::RENDER_TARGET.0],
        image,
        sub: [0; 6],
        discard: false,
    };
    backend.cmd_barrier(cmd, &[], &[read], &[]);
    for i in 0..CELLS.0 * CELLS.1 {
        let (x, y) = (
            (2 * (i % CELLS.0) + 1) * d.width as u32 / (2 * CELLS.0),
            (2 * (i / CELLS.0) + 1) * d.height / (2 * CELLS.1),
        );
        let to = TextureCopyLocation::PlacedFootprint {
            buffer,
            footprint: PlacedSubresourceFootprint {
                offset: SLOT * (base + u64::from(i)),
                footprint: SubresourceFootprint { format: d.format, width: 1, height: 1, depth: 1, row_pitch: 256 },
            },
        };
        let from = TextureCopyLocation::SubresourceIndex { image, subresource: 0 };
        let pixel = Box3d { left: x, top: y, front: 0, right: x + 1, bottom: y + 1, back: 1 };
        backend.cmd_copy_texture_region(cmd, &to, [0, 0, 0], &from, Some(pixel));
    }
    backend.cmd_barrier(cmd, &[], &[back], &[]);
    Some(base)
}

#[cfg(all(target_os = "linux", feature = "diagnostics"))]
pub(super) fn dump_cells(frame: u64) {
    use std::io::Write;
    let Some(backend) = crate::backend::backend() else { return };
    let mut guard = CELL_READS.lock().unwrap_or_else(|e| e.into_inner());
    let (Some(cells), Some(folder)) = (guard.as_mut(), folder()) else { return };
    let (mine, later): (Vec<_>, Vec<_>) = cells.draws.drain(..).partition(|d| d.0 <= frame);
    cells.draws = later;
    let full = std::mem::take(&mut cells.full);
    let used = cells.next;
    if cells.draws.is_empty() {
        cells.next = 0;
    }
    if mine.is_empty() {
        return;
    }
    let Ok(mut file) = std::fs::File::create(folder.join(format!("frame-{frame}-cells.txt"))) else { return };
    let Some(data) = backend.buffer_mapped_ptr(cells.buffer) else { return };
    // SAFETY: copies finished before present and mapped buffer covers SLOT * used bytes.
    let bytes = unsafe { std::slice::from_raw_parts(data, (SLOT * used) as usize) };
    let at = |slot: u64| {
        let o = (SLOT * slot) as usize;
        u32::from_be_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
    };
    let _ = writeln!(
        file,
        "grid {}x{} of each draw's first target; {} draws read, {} not for want of slots",
        CELLS.0,
        CELLS.1,
        mine.len(),
        full
    );
    for &(_, op, target, before, after) in &mine {
        let changed: Vec<String> = (0..u64::from(CELLS.0 * CELLS.1))
            .filter(|&i| at(before + i) != at(after + i))
            .map(|i| format!("{i}:{:08x}>{:08x}", at(before + i), at(after + i)))
            .collect();
        if !changed.is_empty() {
            let _ = writeln!(file, "{op} {target:#x} {}", changed.join(" "));
        }
    }
}

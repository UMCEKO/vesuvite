#[allow(unused_imports)]
use super::*;

/// A level's subresources, one per slice, and their footprints packed in a
/// read-back buffer of `total` bytes; the rows of each depth slice of a
/// subresource and the bytes of a row with no padding; the level's size.
pub(super) struct Plan {
    pub(super) parts: Vec<(u32, HostFootprint)>,
    pub(super) total: u64,
    pub(super) rows: u32,
    pub(super) row_bytes: u32,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) depth: u32,
}

impl Plan {
    pub(super) fn image(&self, bytes: Vec<u8>) -> CpuImage {
        CpuImage {
            bytes: bytes.into(),
            width: self.width,
            height: self.height,
            depth: self.depth,
            row_bytes: self.row_bytes,
            rows: self.rows,
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) fn linux_read_now(texture: ImageId, parts: &[(u32, PlacedSubresourceFootprint)], total: u64) -> Option<Vec<u8>> {
    let backend = crate::backend::backend()?;
    let buffer = backend.create_buffer(MemoryKind::ReadBack, MemoryPool::ReadBack, total, false, false).ok()?;
    let cmd = match backend.create_cmd_list(QueueKind::Graphics, true) {
        Ok(c) => c,
        Err(_) => {
            backend.destroy_buffer(buffer);
            return None;
        }
    };
    for &(sub, footprint) in parts {
        let dst = TextureCopyLocation::PlacedFootprint { buffer, footprint };
        let src = TextureCopyLocation::SubresourceIndex { image: texture, subresource: sub };
        backend.cmd_copy_texture_region(cmd, &dst, [0, 0, 0], &src, None);
    }
    let ok = backend.close_cmd_list(cmd).is_ok();
    let out = if ok {
        backend.create_fence(0).ok().and_then(|fence| {
            let ran = backend.queue_submit(QueueKind::Graphics, &[cmd], &[], &[(fence, 1)]).is_ok()
                && backend.fence_wait_cpu(fence, 1, u64::MAX).unwrap_or(false);
            backend.destroy_fence(fence);
            if !ran {
                return None;
            }
            let ptr = backend.buffer_mapped_ptr(buffer)?;
            // SAFETY: GPU copy finished and `buffer` is mapped for `total` bytes.
            Some(unsafe { std::slice::from_raw_parts(ptr, total as usize) }.to_vec())
        })
    } else {
        None
    };
    backend.destroy_cmd_list(cmd);
    backend.destroy_buffer(buffer);
    out
}

/// The [`Plan`] of title level `level` of `hosted` (of `shape`).
#[cfg(windows)]
pub(super) fn plan(shape: &Shape, hosted: &Hosted, level: u32) -> Option<Plan> {
    let host = crate::host::host()?;
    let d = hosted.desc();
    let three_d = d.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    let slices = if three_d { 1 } else { u32::from(d.DepthOrArraySize).max(1) };
    let (base, _) = shape.levels();
    let mut parts = Vec::with_capacity(slices as usize);
    let (mut total, mut rows, mut row_bytes) = (0u64, 0u32, 0u64);
    for slice in 0..slices {
        let sub = subresource(shape, hosted, level, slice)?;
        let mut f = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut bytes = 0u64;
        total = total.next_multiple_of(PLACEMENT);
        // SAFETY: outputs for one subresource.
        unsafe {
            host.device.GetCopyableFootprints(d, sub, 1, total, Some(&mut f), Some(&mut rows), Some(&mut row_bytes), Some(&mut bytes));
        }
        if bytes == u64::MAX || bytes == 0 {
            return None;
        }
        total += bytes;
        parts.push((sub, f));
    }
    let host_level = level.checked_sub(base)?;
    let depth = if three_d { (u32::from(d.DepthOrArraySize) >> host_level).max(1) } else { slices };
    Some(Plan {
        parts,
        total,
        rows,
        row_bytes: u32::try_from(row_bytes).ok()?,
        width: u32::try_from((d.Width >> host_level).max(1)).ok()?,
        height: (d.Height >> host_level).max(1),
        depth,
    })
}

#[cfg(target_os = "linux")]
pub(super) fn plan(shape: &Shape, hosted: &Hosted, level: u32) -> Option<Plan> {
    let backend = crate::backend::backend()?;
    let d = hosted.desc();
    let three_d = d.dimension == 4;
    let slices = if three_d { 1 } else { u32::from(d.depth_or_array_size).max(1) };
    let (base, _) = shape.levels();
    let mut parts = Vec::with_capacity(slices as usize);
    let (mut total, mut rows, mut row_bytes) = (0u64, 0u32, 0u64);
    for slice in 0..slices {
        let sub = subresource(shape, hosted, level, slice)?;
        let mut fps = [PlacedSubresourceFootprint::default()];
        total = total.next_multiple_of(PLACEMENT);
        let bytes = backend.copyable_footprints(d, sub, 1, total, &mut fps);
        if bytes == u64::MAX || bytes == 0 {
            return None;
        }
        let f = fps[0];
        let (r, rb) = linux_rows_and_row_bytes(f.footprint.format, f.footprint.width, f.footprint.height, f.footprint.row_pitch);
        rows = r;
        row_bytes = rb;
        total += bytes;
        parts.push((sub, f));
    }
    let host_level = level.checked_sub(base)?;
    let depth = if three_d { (u32::from(d.depth_or_array_size) >> host_level).max(1) } else { slices };
    Some(Plan {
        parts,
        total,
        rows,
        row_bytes: u32::try_from(row_bytes).ok()?,
        width: u32::try_from((d.width >> host_level).max(1)).ok()?,
        height: (d.height >> host_level).max(1),
        depth,
    })
}

/// The pieces `parts` (footprints from `base`) as one plain image: per
/// piece, per depth slice, `rows` rows of `row_bytes`.
///
/// # Safety
/// `base` holds every footprint.
pub(super) unsafe fn tight(base: *const u8, parts: &[(u32, HostFootprint)], rows: u32, row_bytes: u32) -> Vec<u8> {
    let (rows, row_bytes) = (rows as usize, row_bytes as usize);
    #[cfg(windows)]
    let cap: usize = parts.iter().map(|(_, f)| f.Footprint.Depth as usize * rows * row_bytes).sum();
    #[cfg(target_os = "linux")]
    let cap: usize = parts.iter().map(|(_, f)| f.footprint.depth as usize * rows * row_bytes).sum();
    let mut out = Vec::with_capacity(cap);
    for (_, f) in parts {
        #[cfg(windows)]
        let (offset, pitch, depth) = (f.Offset as usize, f.Footprint.RowPitch as usize, f.Footprint.Depth as usize);
        #[cfg(target_os = "linux")]
        let (offset, pitch, depth) = (f.offset as usize, f.footprint.row_pitch as usize, f.footprint.depth as usize);
        for row in 0..depth * rows {
            // SAFETY: the caller's.
            let from = unsafe { std::slice::from_raw_parts(base.add(offset + row * pitch), row_bytes) };
            out.extend_from_slice(from);
        }
    }
    out
}

/// At the end of a place on this thread (`crate::streamed::placed`, with
/// the place's chunks, title addresses and bytes): the 4 KiB pages of the
/// streaming arena that lie wholly inside the ranges of the loaded
/// textures handed out on this thread since its last place, ranges that
/// touch taken as one, sorted and apart. A range is taken only while its
/// handle lives and when it lies inside one of the chunks and the arena;
/// the thread's notes go here whatever they were.
pub(crate) fn placed_pages(chunks: &[(usize, usize)]) -> Vec<(usize, usize)> {
    const SMALL: usize = 4096;
    let notes = NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if notes.is_empty() {
        return Vec::new();
    }
    let live: Vec<bool> = with_mips(|m| notes.iter().map(|&(h, ..)| record(m, h).is_ok_and(|r| r.loaded.is_some())).collect());
    let mut ranges = Vec::with_capacity(notes.len());
    for (&(_, at, len), live) in notes.iter().zip(live) {
        if !crate::pager::in_arena(at, len.max(1)) {
            add(OUTSIDE_ARENA, 1);
            add(OUTSIDE_BYTES, len as u64);
            continue;
        }
        if !live || !chunks.iter().any(|&(c, n)| at >= c && at + len <= c + n) {
            add(NOTES_UNUSED, 1);
            continue;
        }
        ranges.push((at, at + len));
    }
    ranges.sort_unstable();
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let noted: usize = merged.iter().map(|&(a, b)| b - a).sum();
    let pages: Vec<(usize, usize)> = merged
        .into_iter()
        .filter_map(|(a, b)| {
            let (a, b) = (a.next_multiple_of(SMALL), b / SMALL * SMALL);
            (a < b).then_some((a, b))
        })
        .collect();
    let given: usize = pages.iter().map(|&(a, b)| b - a).sum();
    add(SHARED_BYTES, (noted - given) as u64);
    pages
}

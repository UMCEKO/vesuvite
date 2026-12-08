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

/// Loaded textures outside the arena that lie in a chunk, and their bytes.
static OUTSIDE_IN_CHUNK: AtomicU64 = AtomicU64::new(0);
static OUTSIDE_IN_CHUNK_BYTES: AtomicU64 = AtomicU64::new(0);
/// Loaded textures outside the arena that overlapped a title view, buffer, heap or fed heap.
static NON_ARENA_FOREIGN: AtomicU64 = AtomicU64::new(0);
/// Loaded textures outside the arena that gave at least one page, and those pages' bytes.
static NON_ARENA_GIVEN: AtomicU64 = AtomicU64::new(0);
static NON_ARENA_GIVEN_BYTES: AtomicU64 = AtomicU64::new(0);

/// Non-arena counters since the start: in chunk, in chunk bytes, foreign-rejected, given, given bytes.
pub fn non_arena_counts() -> [u64; 5] {
    [&OUTSIDE_IN_CHUNK, &OUTSIDE_IN_CHUNK_BYTES, &NON_ARENA_FOREIGN, &NON_ARENA_GIVEN, &NON_ARENA_GIVEN_BYTES].map(|c| c.load(Relaxed))
}

/// Whether `LARP_DISCARD_NON_ARENA_TEX` asks for loaded textures outside the arena (1, true, yes or on).
fn non_arena_requested(value: Option<&std::ffi::OsStr>) -> bool {
    value.and_then(std::ffi::OsStr::to_str).is_some_and(|v| ["1", "true", "yes", "on"].iter().any(|on| v.eq_ignore_ascii_case(on)))
}

/// Default off: outside the arena no pieces allocator keeps a buffer off a page, and the title may re-place from the same bytes.
fn non_arena_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = non_arena_requested(std::env::var_os("LARP_DISCARD_NON_ARENA_TEX").as_deref());
        if on {
            tracing::info!("loaded textures outside the streaming arena give up their pages (LARP_DISCARD_NON_ARENA_TEX)");
        }
        on
    })
}

/// What decides a note's place: whether `[at, len)` is in the arena, whether it meets memory the title or host reads, and whether non-arena notes count.
struct Guards<'a> {
    in_arena: &'a dyn Fn(usize, usize) -> bool,
    foreign: &'a dyn Fn(usize, usize) -> bool,
    non_arena: bool,
}

/// What [`pages_of`] counted, for the stats and the non-arena counters.
#[derive(Debug, Default, PartialEq, Eq)]
struct PageCounts {
    notes_unused: u64,
    outside_arena: u64,
    outside_bytes: u64,
    outside_in_chunk: u64,
    outside_in_chunk_bytes: u64,
    foreign_rejected: u64,
    shared_bytes: u64,
    given_bytes: u64,
    non_arena_given: u64,
    non_arena_given_bytes: u64,
}

/// The whole 4 KiB pages inside `[a, b)` as a range, if any.
fn interior(a: usize, b: usize) -> Option<(usize, usize)> {
    const SMALL: usize = 4096;
    let (a, b) = (a.next_multiple_of(SMALL), b / SMALL * SMALL);
    (a < b).then_some((a, b))
}

/// The pages of `notes` (handle, title address, bytes; `live` as the handles' state), merged, sorted and apart, with what was counted.
fn pages_of(notes: &[(u64, usize, usize)], live: &[bool], chunks: &[(usize, usize)], g: &Guards<'_>) -> (Vec<(usize, usize)>, PageCounts) {
    let mut counts = PageCounts::default();
    let mut ranges = Vec::with_capacity(notes.len());
    for (&(_, at, len), &live) in notes.iter().zip(live) {
        let in_chunk = chunks.iter().any(|&(c, n)| at >= c && at + len <= c + n);
        if (g.in_arena)(at, len.max(1)) {
            if !live || !in_chunk {
                counts.notes_unused += 1;
                continue;
            }
            ranges.push((at, at + len));
            continue;
        }
        if in_chunk {
            counts.outside_in_chunk += 1;
            counts.outside_in_chunk_bytes += len as u64;
        }
        let candidate = g.non_arena && live && in_chunk;
        let foreign = candidate && (g.foreign)(at, len);
        if foreign {
            counts.foreign_rejected += 1;
        }
        if !candidate || foreign {
            counts.outside_arena += 1;
            counts.outside_bytes += len as u64;
            continue;
        }
        if let Some((a, b)) = interior(at, at + len) {
            counts.non_arena_given += 1;
            counts.non_arena_given_bytes += (b - a) as u64;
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
    let pages: Vec<(usize, usize)> = merged.into_iter().filter_map(|(a, b)| interior(a, b)).collect();
    let given: usize = pages.iter().map(|&(a, b)| b - a).sum();
    counts.given_bytes = given as u64;
    counts.shared_bytes = (noted - given) as u64;
    (pages, counts)
}

/// At the end of a place on this thread: the whole 4 KiB pages of the loaded textures handed out since its last place (see [`pages_of`]); the thread's notes go here whatever they were.
pub(crate) fn placed_pages(chunks: &[(usize, usize)]) -> Vec<(usize, usize)> {
    let notes = NOTES.with(|n| std::mem::take(&mut *n.borrow_mut()));
    if notes.is_empty() {
        return Vec::new();
    }
    let live: Vec<bool> = with_mips(|m| notes.iter().map(|&(h, ..)| record(m, h).is_ok_and(|r| r.loaded.is_some())).collect());
    let foreign = |at: usize, len: usize| {
        crate::titleviews::shown(at, len)
            || crate::shadow::meets_registered(at, len)
            || crate::bufobj::meets(at, len)
            || crate::regions::meets_wc_heap(at, len)
            || crate::heapfeed::holds(at as u64, len as u64)
    };
    let guards = Guards { in_arena: &crate::pager::in_arena, foreign: &foreign, non_arena: non_arena_enabled() };
    let (pages, c) = pages_of(&notes, &live, chunks, &guards);
    add(NOTES_UNUSED, c.notes_unused);
    add(OUTSIDE_ARENA, c.outside_arena);
    add(OUTSIDE_BYTES, c.outside_bytes);
    add(SHARED_BYTES, c.shared_bytes);
    OUTSIDE_IN_CHUNK.fetch_add(c.outside_in_chunk, Relaxed);
    OUTSIDE_IN_CHUNK_BYTES.fetch_add(c.outside_in_chunk_bytes, Relaxed);
    NON_ARENA_FOREIGN.fetch_add(c.foreign_rejected, Relaxed);
    NON_ARENA_GIVEN.fetch_add(c.non_arena_given, Relaxed);
    NON_ARENA_GIVEN_BYTES.fetch_add(c.non_arena_given_bytes, Relaxed);
    pages
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHUNKS: [(usize, usize); 2] = [(0x10_0000, 0x10_0000), (0x20_0000, 0x10_0000)];

    fn in_arena(at: usize, len: usize) -> bool {
        at >= 0x20_0000 && at + len <= 0x30_0000
    }

    fn pages(notes: &[(u64, usize, usize)], live: &[bool], foreign: &dyn Fn(usize, usize) -> bool, non_arena: bool) -> (Vec<(usize, usize)>, PageCounts) {
        pages_of(notes, live, &CHUNKS, &Guards { in_arena: &in_arena, foreign, non_arena })
    }

    fn clear(_: usize, _: usize) -> bool {
        false
    }

    #[test]
    fn arena_ranges_unchanged_by_flag() {
        let notes = [(1, 0x20_0800, 0x4800)];
        for flag in [false, true] {
            let (p, c) = pages(&notes, &[true], &clear, flag);
            assert_eq!(p, [(0x20_1000, 0x20_5000)]);
            assert_eq!((c.outside_arena, c.notes_unused, c.shared_bytes, c.given_bytes), (0, 0, 0x800, 0x4000));
            assert_eq!(c.non_arena_given, 0);
        }
    }

    #[test]
    fn non_arena_skipped_when_off() {
        let (p, c) = pages(&[(1, 0x10_0800, 0x4800)], &[true], &clear, false);
        assert!(p.is_empty());
        assert_eq!((c.outside_arena, c.outside_bytes, c.outside_in_chunk, c.outside_in_chunk_bytes), (1, 0x4800, 1, 0x4800));
        assert_eq!((c.non_arena_given, c.non_arena_given_bytes), (0, 0));
    }

    #[test]
    fn non_arena_taken_when_on_inside_chunk() {
        let (p, c) = pages(&[(1, 0x10_0800, 0x4800)], &[true], &clear, true);
        assert_eq!(p, [(0x10_1000, 0x10_5000)]);
        assert_eq!((c.outside_arena, c.outside_in_chunk, c.foreign_rejected), (0, 1, 0));
        assert_eq!((c.non_arena_given, c.non_arena_given_bytes, c.given_bytes), (1, 0x4000, 0x4000));
    }

    #[test]
    fn non_arena_outside_chunk_rejected_even_when_on() {
        let straddling = (2, 0x1f_f000, 0x3000);
        let (p, c) = pages(&[(1, 0x50_0000, 0x4000), straddling], &[true, true], &clear, true);
        assert!(p.is_empty());
        assert_eq!((c.outside_arena, c.outside_in_chunk, c.non_arena_given), (2, 0, 0));
    }

    #[test]
    fn foreign_overlap_rejects() {
        let foreign = |at: usize, len: usize| at < 0x10_3000 && at + len > 0x10_2000;
        let notes = [(1, 0x10_0800, 0x4800), (2, 0x11_0000, 0x2000), (3, 0x20_0000, 0x2000)];
        let (p, c) = pages(&notes, &[true; 3], &foreign, true);
        assert_eq!(p, [(0x11_0000, 0x11_2000), (0x20_0000, 0x20_2000)]);
        assert_eq!((c.foreign_rejected, c.outside_arena, c.non_arena_given), (1, 1, 1));
    }

    #[test]
    fn released_handle_rejected() {
        let never = |_: usize, _: usize| -> bool { panic!("foreign asked of a released handle") };
        let notes = [(1, 0x10_0000, 0x4000), (2, 0x20_0000, 0x4000)];
        let (p, c) = pages(&notes, &[false, false], &never, true);
        assert!(p.is_empty());
        assert_eq!((c.notes_unused, c.outside_arena, c.foreign_rejected), (1, 1, 0));
    }

    #[test]
    fn touching_ranges_merge_and_edges_count_shared() {
        let notes = [(2, 0x20_2000, 0x1800), (1, 0x20_0800, 0x1800), (3, 0x10_0800, 0x1800), (4, 0x10_2000, 0x1800)];
        let (p, c) = pages(&notes, &[true; 4], &clear, true);
        assert_eq!(p, [(0x10_1000, 0x10_3000), (0x20_1000, 0x20_3000)]);
        assert_eq!((c.given_bytes, c.shared_bytes), (0x4000, 0x2000));
    }

    #[test]
    fn sub_page_texture_yields_nothing() {
        let notes = [(1, 0x20_0100, 0x800), (2, 0x20_0800, 0x1000), (3, 0x10_0100, 0x800)];
        let (p, c) = pages(&notes, &[true; 3], &clear, true);
        assert!(p.is_empty());
        assert_eq!((c.given_bytes, c.shared_bytes, c.non_arena_given, c.non_arena_given_bytes), (0, 0x1f00, 0, 0));
    }

    #[test]
    fn flag_values_parse() {
        let on = |v: &str| non_arena_requested(Some(std::ffi::OsStr::new(v)));
        assert!(on("1") && on("TRUE") && on("Yes") && on("on"));
        assert!(!on("0") && !on("") && !on("2") && !non_arena_requested(None));
    }
}

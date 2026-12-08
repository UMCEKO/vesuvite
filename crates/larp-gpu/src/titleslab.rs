//! Title buffers backed by imported host memory windows (W27-Z3).

#[cfg(target_os = "linux")]
pub use slabs::*;
#[cfg(not(target_os = "linux"))]
pub use stub::*;

#[cfg(not(target_os = "linux"))]
mod stub {
    use std::any::Any;
    use std::sync::Arc;

    pub fn enabled() -> bool {
        false
    }

    pub fn stats() -> (u64, u64, u64, u64) {
        (0, 0, 0, 0)
    }

    pub fn register_section(
        _section_id: u64,
        _ptr: *mut u8,
        _len: usize,
        _backing: Arc<dyn Any + Send + Sync>,
    ) {
    }

    pub fn unregister_section(_section_id: u64) {}

    pub fn view_mapped(_va: usize, _len: usize, _section_id: u64, _offset: u64) {}

    pub fn view_unmapped(_va: usize, _len: usize) {}

    pub fn backing_of(_va: u64) -> Option<(u64, u64, u64)> {
        None
    }
}

#[cfg(target_os = "linux")]
mod slabs {
    use std::any::Any;
    use std::collections::{BTreeMap, VecDeque};
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

    use larp_gpu_abi::{BackendError, BufferId};

    pub(crate) const SLAB_CHUNK: u64 = 1 << 30;
    const RETIRE_LAG_FRAMES: u64 = 4;

    type Backing = Arc<dyn Any + Send + Sync>;

    static IMPORT_UNSUPPORTED: AtomicBool = AtomicBool::new(false);
    static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static PENDING: AtomicBool = AtomicBool::new(false);
    static QUEUE: Mutex<Vec<SlabCopyOp>> = Mutex::new(Vec::new());
    static SUBMITTED_FENCES: Mutex<BTreeMap<BufferId, u64>> = Mutex::new(BTreeMap::new());
    static RETIRE_DELAY: Mutex<VecDeque<(u64, Arc<ImportedSlab>)>> = Mutex::new(VecDeque::new());
    static SLABS: Mutex<Slabs> = Mutex::new(Slabs {
        sections: BTreeMap::new(),
        views: BTreeMap::new(),
    });

    struct Slabs {
        sections: BTreeMap<u64, Section>,
        views: BTreeMap<u64, View>,
    }

    struct Section {
        ptr: usize,
        len: usize,
        backing: Backing,
        slab: Option<Arc<ImportedSlab>>,
        failed: bool,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct View {
        len: u64,
        section_id: u64,
        offset: u64,
    }

    pub(crate) struct ImportedSlab {
        pub(crate) section_id: u64,
        pub(crate) buffer: BufferId,
        pub(crate) len: u64,
        pub(crate) host_ptr: *mut u8,
        real_import: bool,
        _backing: Option<Backing>,
    }

    // SAFETY: `host_ptr` maps `_backing`, which lives as long as the slab; the bytes are title memory.
    unsafe impl Send for ImportedSlab {}
    // SAFETY: as above.
    unsafe impl Sync for ImportedSlab {}

    impl Drop for ImportedSlab {
        fn drop(&mut self) {
            if self.real_import {
                #[cfg(test)]
                tests::note("release");
                if let Some(b) = crate::backend::backend() {
                    b.release_import(self.buffer);
                }
            }
        }
    }

    pub(crate) struct ResolvedPage {
        pub(crate) slab: Arc<ImportedSlab>,
        pub(crate) chunk_offset: u64,
        pub(crate) chunk_len: u64,
        pub(crate) page_offset: u32,
        pub(crate) view_va_start: u64,
        pub(crate) view_len: u64,
        pub(crate) view_slab_offset: u64,
    }

    pub(crate) struct SlabCopyOp {
        pub(crate) dst: BufferId,
        pub(crate) dst_offset: u64,
        pub(crate) src: BufferId,
        pub(crate) src_offset: u64,
        pub(crate) size: u64,
        pub(crate) slab: Arc<ImportedSlab>,
    }

    pub(crate) enum CopyPiece {
        Slab {
            src: BufferId,
            src_offset: u64,
            dst_offset: usize,
            len: usize,
            slab: Arc<ImportedSlab>,
        },
        Fallback {
            title_addr: usize,
            dst_offset: usize,
            len: usize,
        },
    }

    enum Hit {
        Slab(Arc<ImportedSlab>, u64, u64),
        Gap(u64),
    }

    fn slabs() -> MutexGuard<'static, Slabs> {
        SLABS.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        crate::perf_flags::env_bool(&ON, "LARP_ZERO_COPY", "zero-copy title slabs")
            && !IMPORT_UNSUPPORTED.load(Ordering::Acquire)
    }

    pub fn stats() -> (u64, u64, u64, u64) {
        let s = |i: usize| STATS[i].load(Ordering::Relaxed);
        (s(0), s(1), s(2), s(3))
    }

    pub(crate) fn record_fallback(bytes: u64) {
        STATS[2].fetch_add(1, Ordering::Relaxed);
        STATS[3].fetch_add(bytes, Ordering::Relaxed);
    }

    fn record_zero_copy(bytes: u64) {
        STATS[0].fetch_add(1, Ordering::Relaxed);
        STATS[1].fetch_add(bytes, Ordering::Relaxed);
    }

    /// Lets `slab` go once the frames presented after it are done with it ([`flush_retired`]).
    pub(crate) fn retire_slab(slab: Arc<ImportedSlab>) {
        if crate::host::host_if_initialized().is_some() {
            delay(slab, crate::frame::current());
        } else {
            drop(slab);
        }
    }

    fn delay(slab: Arc<ImportedSlab>, now: u64) {
        RETIRE_DELAY.lock().unwrap_or_else(|e| e.into_inner()).push_back((now, slab));
    }

    fn due(now: u64) -> Vec<Arc<ImportedSlab>> {
        let mut delayed = RETIRE_DELAY.lock().unwrap_or_else(|e| e.into_inner());
        let ready = delayed.iter().take_while(|(at, _)| now >= at.saturating_add(RETIRE_LAG_FRAMES)).count();
        delayed.drain(..ready).map(|(_, slab)| slab).collect()
    }

    /// Hands the slabs retired [`RETIRE_LAG_FRAMES`] frames ago or more to the host's fenced retire.
    pub(crate) fn flush_retired() {
        for slab in due(crate::frame::current()) {
            crate::host::retire(slab);
        }
    }

    pub fn register_section(section_id: u64, ptr: *mut u8, len: usize, backing: Backing) {
        let section = Section { ptr: ptr as usize, len, backing, slab: None, failed: false };
        let old = slabs().sections.insert(section_id, section);
        if let Some(old) = old {
            crate::memory::invalidate_slab_section(section_id);
            if let Some(slab) = old.slab {
                retire_slab(slab);
            }
        }
    }

    pub fn unregister_section(section_id: u64) {
        let old = {
            let mut s = slabs();
            s.views.retain(|_, v| v.section_id != section_id);
            s.sections.remove(&section_id)
        };
        crate::memory::invalidate_slab_section(section_id);
        if let Some(slab) = old.and_then(|o| o.slab) {
            retire_slab(slab);
        }
    }

    pub fn view_mapped(va: usize, len: usize, section_id: u64, offset: u64) {
        if len == 0 {
            return;
        }
        let (va, len) = (va as u64, len as u64);
        let changed = {
            let mut s = slabs();
            let old = carve(&mut s.views, va, va + len);
            s.views.insert(va, View { len, section_id, offset });
            changed_ranges(&old, va, len, section_id, offset)
        };
        for (at, end) in changed {
            crate::memory::invalidate_slab_pages(at, end - at);
        }
    }

    /// The parts of `[va, va + len)` whose old views pointed elsewhere than `(section_id, offset)` now does.
    fn changed_ranges(old: &[(u64, View)], va: u64, len: u64, section_id: u64, offset: u64) -> Vec<(u64, u64)> {
        old.iter()
            .map(|&(s, v)| (s, v, s.max(va), (s + v.len).min(va + len)))
            .filter(|&(s, v, at, end)| {
                at < end && (v.section_id != section_id || v.offset + (at - s) != offset + (at - va))
            })
            .map(|(_, _, at, end)| (at, end))
            .collect()
    }

    pub fn view_unmapped(va: usize, len: usize) {
        if len == 0 {
            return;
        }
        let (va, len) = (va as u64, len as u64);
        carve(&mut slabs().views, va, va + len);
        crate::memory::invalidate_slab_pages(va, len);
    }

    pub fn backing_of(va: u64) -> Option<(u64, u64, u64)> {
        let (start, v) = view_at(&slabs(), va).ok()?;
        Some((v.section_id, v.offset + (va - start), v.len - (va - start)))
    }

    /// Cuts `[va, end)` out of `views`; the views it overlapped, as they were.
    fn carve(views: &mut BTreeMap<u64, View>, va: u64, end: u64) -> Vec<(u64, View)> {
        if va >= end {
            return Vec::new();
        }
        let from = views.range(..=va).next_back().map_or(va, |(&s, _)| s);
        let hit: Vec<(u64, View)> = views
            .range(from..end)
            .filter(|(s, v)| **s + v.len > va)
            .map(|(&s, &v)| (s, v))
            .collect();
        for &(s, v) in &hit {
            views.remove(&s);
            if s < va {
                views.insert(s, View { len: va - s, ..v });
            }
            if s + v.len > end {
                let cut = end - s;
                views.insert(end, View { len: v.len - cut, offset: v.offset + cut, ..v });
            }
        }
        hit
    }

    fn view_at(s: &Slabs, va: u64) -> Result<(u64, View), u64> {
        if let Some((&start, &v)) = s.views.range(..=va).next_back()
            && va < start + v.len
        {
            return Ok((start, v));
        }
        Err(s.views.range(va..).next().map_or(u64::MAX, |(&next, _)| next - va))
    }

    fn find_view(va: u64, len: u64) -> Option<(u64, View)> {
        view_at(&slabs(), va).ok().filter(|(start, v)| va + len <= start + v.len)
    }

    fn import(section_id: u64) -> Option<Arc<ImportedSlab>> {
        let (ptr, len, backing) = {
            let s = slabs();
            let sec = s.sections.get(&section_id)?;
            if let Some(slab) = &sec.slab {
                return Some(slab.clone());
            }
            if sec.failed {
                return None;
            }
            (sec.ptr, sec.len, sec.backing.clone())
        };
        let backend = crate::backend::backend()?;
        let range = match backend.import_host_memory(ptr as *mut u8, len as u64) {
            Ok(range) => range,
            Err(BackendError::Unsupported(why)) => {
                if !IMPORT_UNSUPPORTED.swap(true, Ordering::AcqRel) {
                    tracing::info!(why, "zero-copy title slabs unavailable; using shadow copies");
                }
                return None;
            }
            Err(e) => {
                tracing::warn!(section_id, "importing a title section failed ({e}); it uses shadow copies");
                if let Some(sec) = slabs().sections.get_mut(&section_id) {
                    sec.failed = true;
                }
                return None;
            }
        };
        let slab = Arc::new(ImportedSlab {
            section_id,
            buffer: range.buffer,
            len: range.len,
            host_ptr: ptr as *mut u8,
            real_import: true,
            _backing: Some(backing.clone()),
        });
        let winner = match slabs().sections.get_mut(&section_id) {
            Some(sec) if Arc::ptr_eq(&sec.backing, &backing) => {
                Some(sec.slab.get_or_insert_with(|| slab.clone()).clone())
            }
            _ => None,
        };
        drop(slab);
        winner
    }

    pub(crate) fn resolve_page(page_start: u64, page_len: u64) -> Option<ResolvedPage> {
        if !enabled() {
            return None;
        }
        let (view_va_start, v) = find_view(page_start, page_len)?;
        let slab = import(v.section_id)?;
        let at = v.offset + (page_start - view_va_start);
        if at + page_len > slab.len {
            return None;
        }
        let chunk_offset = at & !(SLAB_CHUNK - 1);
        let chunk_len = SLAB_CHUNK.min(slab.len - chunk_offset);
        let in_chunk = at - chunk_offset;
        if in_chunk + page_len > chunk_len {
            return None;
        }
        Some(ResolvedPage {
            slab,
            chunk_offset,
            chunk_len,
            page_offset: in_chunk as u32,
            view_va_start,
            view_len: v.len,
            view_slab_offset: v.offset,
        })
    }

    /// The whole pages of `rp`'s view in its chunk (page, offset in the chunk) that `allow_page` lets the slab have.
    pub(crate) fn slab_view_pages(
        rp: &ResolvedPage,
        page_size: u64,
        max_page: u64,
        allow_page: impl Fn(u64) -> bool,
    ) -> Vec<(u64, u32)> {
        let (view_slab_end, chunk_end) =
            (rp.view_slab_offset + rp.view_len, rp.chunk_offset + rp.chunk_len);
        let s0 = rp.view_slab_offset.max(rp.chunk_offset);
        let s1 = view_slab_end.min(chunk_end);
        if s0 >= s1 {
            return Vec::new();
        }
        let va_of = |s: u64| rp.view_va_start + (s - rp.view_slab_offset);
        let (end, mut at) = (va_of(s1), va_of(s0).next_multiple_of(page_size));
        let mut out = Vec::new();
        while at + page_size <= end && at / page_size < max_page {
            let slab_at = rp.view_slab_offset + (at - rp.view_va_start);
            if allow_page(at / page_size) {
                out.push((at / page_size, (slab_at - rp.chunk_offset) as u32));
            }
            at += page_size;
        }
        out
    }

    fn lookup(va: u64) -> Hit {
        let (start, v) = match view_at(&slabs(), va) {
            Ok(found) => found,
            Err(gap) => return Hit::Gap(gap),
        };
        let left = v.len - (va - start);
        let at = v.offset + (va - start);
        match import(v.section_id) {
            Some(slab) if at < slab.len => {
                let avail = left.min(slab.len - at);
                Hit::Slab(slab, at, avail)
            }
            _ => Hit::Gap(left),
        }
    }

    fn split_range_with(
        title_from: usize,
        dst_base_off: usize,
        len: usize,
        mut hit: impl FnMut(u64) -> Hit,
    ) -> Vec<CopyPiece> {
        let mut out: Vec<CopyPiece> = Vec::new();
        let mut done = 0usize;
        while done < len {
            let va = title_from + done;
            let (n, piece) = match hit(va as u64) {
                Hit::Slab(slab, at, avail) => {
                    let n = (avail as usize).min(len - done).max(1);
                    let piece = CopyPiece::Slab {
                        src: slab.buffer,
                        src_offset: at,
                        dst_offset: dst_base_off + done,
                        len: n,
                        slab,
                    };
                    (n, piece)
                }
                Hit::Gap(gap) => {
                    let n = (gap.min((len - done) as u64) as usize).max(1);
                    let piece =
                        CopyPiece::Fallback { title_addr: va, dst_offset: dst_base_off + done, len: n };
                    (n, piece)
                }
            };
            done += n;
            match (out.last_mut(), piece) {
                (
                    Some(CopyPiece::Fallback { len: prev, .. }),
                    CopyPiece::Fallback { len: more, .. },
                ) => *prev += more,
                (_, piece) => out.push(piece),
            }
        }
        out
    }

    pub(crate) fn split_copy_range(
        title_from: usize,
        dst_base_off: usize,
        len: usize,
    ) -> Vec<CopyPiece> {
        let pieces = if enabled() {
            split_range_with(title_from, dst_base_off, len, lookup)
        } else {
            split_range_with(title_from, dst_base_off, len, |_| Hit::Gap(u64::MAX))
        };
        for piece in &pieces {
            match piece {
                CopyPiece::Slab { len, .. } => record_zero_copy(*len as u64),
                CopyPiece::Fallback { len, .. } => record_fallback(*len as u64),
            }
        }
        pieces
    }

    pub(crate) fn queue_slab_copy(op: SlabCopyOp) {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        queue.push(op);
        PENDING.store(true, Ordering::Release);
    }

    pub(crate) fn has_pending_copies() -> bool {
        PENDING.load(Ordering::Acquire)
    }

    /// Takes every queued copy for recording.
    pub(crate) fn take_pending_copies() -> Vec<SlabCopyOp> {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        PENDING.store(false, Ordering::Release);
        std::mem::take(&mut *queue)
    }

    /// Copies into `dsts` went to the card with `fence`.
    pub(crate) fn note_submitted_copies(dsts: &[BufferId], fence: u64) {
        let completed = crate::host::host_if_initialized().map_or(0, |h| h.completed_fence_value());
        let mut fences = SUBMITTED_FENCES.lock().unwrap_or_else(|e| e.into_inner());
        fences.retain(|_, f| *f > completed);
        for &dst in dsts {
            let at = fences.entry(dst).or_insert(0);
            *at = (*at).max(fence);
        }
    }

    /// The fence of the last submission that recorded copies into `dst`; `None` if none is outstanding.
    pub(crate) fn take_submitted_fence(dst: BufferId) -> Option<u64> {
        SUBMITTED_FENCES.lock().unwrap_or_else(|e| e.into_inner()).remove(&dst)
    }

    /// Takes the copies into `dst` not yet recorded, in queue order; the others stay queued.
    pub(crate) fn drain_pending_for_dst(dst: BufferId) -> Vec<SlabCopyOp> {
        let mut queue = QUEUE.lock().unwrap_or_else(|e| e.into_inner());
        let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut *queue).into_iter().partition(|op| op.dst == dst);
        *queue = rest;
        PENDING.store(!queue.is_empty(), Ordering::Release);
        mine
    }

    #[cfg(test)]
    pub(crate) static TEST_SERIAL: Mutex<()> = Mutex::new(());

    #[cfg(test)]
    pub(crate) fn test_slab(section_id: u64, host_ptr: *mut u8, len: u64) -> Arc<ImportedSlab> {
        let buffer = BufferId::from_parts(section_id as u32, 1);
        Arc::new(ImportedSlab { section_id, buffer, len, host_ptr, real_import: false, _backing: None })
    }

    #[cfg(test)]
    mod tests {
        use std::cell::RefCell;

        use super::*;

        thread_local! {
            static LOG: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
        }

        pub(super) fn note(what: &'static str) {
            LOG.with(|l| l.borrow_mut().push(what));
        }

        struct Mapping;

        impl Drop for Mapping {
            fn drop(&mut self) {
                note("backing");
            }
        }

        fn serial() -> MutexGuard<'static, ()> {
            let guard = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
            let mut s = slabs();
            s.sections.clear();
            s.views.clear();
            guard
        }

        fn fake(section_id: u64, len: u64, real_import: bool, backing: Option<Backing>) -> Arc<ImportedSlab> {
            Arc::new(ImportedSlab {
                section_id,
                buffer: BufferId::from_parts(section_id as u32, 1),
                len,
                host_ptr: std::ptr::null_mut(),
                real_import,
                _backing: backing,
            })
        }

        fn view(len: u64, section_id: u64, offset: u64) -> View {
            View { len, section_id, offset }
        }

        fn lens(pieces: &[CopyPiece]) -> usize {
            pieces
                .iter()
                .map(|p| match p {
                    CopyPiece::Slab { len, .. } | CopyPiece::Fallback { len, .. } => *len,
                })
                .sum()
        }

        fn shape(pieces: &[CopyPiece]) -> Vec<(char, usize, usize)> {
            pieces
                .iter()
                .map(|p| match p {
                    CopyPiece::Slab { dst_offset, len, .. } => ('s', *dst_offset, *len),
                    CopyPiece::Fallback { dst_offset, len, .. } => ('f', *dst_offset, *len),
                })
                .collect()
        }

        fn table(views: &[(u64, View)]) -> BTreeMap<u64, View> {
            views.iter().copied().collect()
        }

        #[test]
        fn carve_splits_a_view_in_the_middle() {
            let mut views = table(&[(0x1000, view(0x4000, 1, 0x100))]);
            carve(&mut views, 0x2000, 0x3000);
            assert_eq!(
                views,
                table(&[(0x1000, view(0x1000, 1, 0x100)), (0x3000, view(0x2000, 1, 0x2100))])
            );
        }

        #[test]
        fn carve_trims_the_left_and_right_edges() {
            let mut views = table(&[(0x1000, view(0x4000, 1, 0))]);
            carve(&mut views, 0x800, 0x1800);
            assert_eq!(views, table(&[(0x1800, view(0x3800, 1, 0x800))]));
            carve(&mut views, 0x4000, 0x6000);
            assert_eq!(views, table(&[(0x1800, view(0x2800, 1, 0x800))]));
        }

        #[test]
        fn carve_removes_whole_views_and_keeps_the_remainders_of_the_ends() {
            let mut views = table(&[
                (0x1000, view(0x1000, 1, 0)),
                (0x2000, view(0x1000, 2, 0)),
                (0x3000, view(0x1000, 3, 0)),
            ]);
            carve(&mut views, 0x1800, 0x3800);
            assert_eq!(
                views,
                table(&[(0x1000, view(0x800, 1, 0)), (0x3800, view(0x800, 3, 0x800))])
            );
            carve(&mut views, 0, 0x10_0000);
            assert!(views.is_empty());
        }

        #[test]
        fn carve_ignores_views_that_only_touch() {
            let mut views = table(&[(0x1000, view(0x1000, 1, 0)), (0x3000, view(0x1000, 2, 0))]);
            let before = views.clone();
            carve(&mut views, 0x2000, 0x3000);
            assert_eq!(views, before);
        }

        #[test]
        fn views_map_overwrite_and_unmap() {
            let _g = serial();
            view_mapped(0x10_0000, 0x4000, 7, 0);
            assert_eq!(backing_of(0x10_1000), Some((7, 0x1000, 0x3000)));
            assert_eq!(backing_of(0x10_4000), None);
            assert_eq!(backing_of(0xf_ffff), None);
            view_mapped(0x10_1000, 0x1000, 8, 0x50_000);
            assert_eq!(backing_of(0x10_0800), Some((7, 0x800, 0x800)));
            assert_eq!(backing_of(0x10_1800), Some((8, 0x50_800, 0x800)));
            assert_eq!(backing_of(0x10_2000), Some((7, 0x2000, 0x2000)));
            view_unmapped(0x10_0000, 0x1800);
            assert_eq!(backing_of(0x10_0000), None);
            assert_eq!(backing_of(0x10_1800), Some((8, 0x50_800, 0x800)));
            view_unmapped(0x10_1800, 0x10_0000);
            assert_eq!(slabs().views.len(), 0);
        }

        #[test]
        fn aliased_views_point_into_one_section() {
            let _g = serial();
            view_mapped(0x10_0000, 0x4000, 7, 0);
            view_mapped(0x80_0000, 0x4000, 7, 0x2000);
            assert_eq!(backing_of(0x10_1000), Some((7, 0x1000, 0x3000)));
            assert_eq!(backing_of(0x80_1000), Some((7, 0x3000, 0x3000)));
            view_unmapped(0x10_0000, 0x4000);
            assert_eq!(backing_of(0x80_1000), Some((7, 0x3000, 0x3000)));
            view_mapped(0x20_0000, 0, 9, 0);
            assert_eq!(backing_of(0x20_0000), None);
        }

        #[test]
        fn unregistering_a_section_drops_its_views_only() {
            let _g = serial();
            register_section(7, 0x1000 as *mut u8, 0x4000, Arc::new(()));
            register_section(8, 0x9000 as *mut u8, 0x4000, Arc::new(()));
            view_mapped(0x10_0000, 0x4000, 7, 0);
            view_mapped(0x20_0000, 0x4000, 8, 0);
            unregister_section(7);
            assert_eq!(backing_of(0x10_0000), None);
            assert_eq!(backing_of(0x20_0000), Some((8, 0, 0x4000)));
            let s = slabs();
            assert!(s.sections.contains_key(&8) && !s.sections.contains_key(&7));
        }

        fn script(views: &[(u64, u64, u64)], slab: &Arc<ImportedSlab>) -> impl FnMut(u64) -> Hit {
            let views = views.to_vec();
            let slab = slab.clone();
            move |va| {
                for &(start, len, offset) in &views {
                    if (start..start + len).contains(&va) {
                        return Hit::Slab(slab.clone(), offset + (va - start), len - (va - start));
                    }
                }
                let next = views.iter().map(|v| v.0).filter(|&s| s > va).min();
                Hit::Gap(next.map_or(u64::MAX, |s| s - va))
            }
        }

        #[test]
        fn split_straddles_two_views() {
            let slab = fake(1, 1 << 20, false, None);
            let pieces = split_range_with(
                0x1000,
                0,
                0x3000,
                script(&[(0x1000, 0x1800, 0x400), (0x2800, 0x2000, 0x9000)], &slab),
            );
            assert_eq!(shape(&pieces), [('s', 0, 0x1800), ('s', 0x1800, 0x1800)]);
            match (&pieces[0], &pieces[1]) {
                (
                    CopyPiece::Slab { src_offset: a, .. },
                    CopyPiece::Slab { src_offset: b, .. },
                ) => assert_eq!((*a, *b), (0x400, 0x9000)),
                _ => panic!("two slab pieces"),
            }
        }

        #[test]
        fn split_keeps_leading_middle_and_trailing_gaps_as_fallbacks() {
            let slab = fake(1, 1 << 20, false, None);
            let views = [(0x2000, 0x1000, 0), (0x5000, 0x1000, 0x2000)];
            let pieces = split_range_with(0x1000, 0x40, 0x6000, script(&views, &slab));
            assert_eq!(
                shape(&pieces),
                [('f', 0x40, 0x1000), ('s', 0x1040, 0x1000), ('f', 0x2040, 0x2000), ('s', 0x4040, 0x1000), ('f', 0x5040, 0x1000)]
            );
            assert_eq!(lens(&pieces), 0x6000);
            let CopyPiece::Fallback { title_addr, .. } = &pieces[2] else { panic!("fallback") };
            assert_eq!(*title_addr, 0x3000);
        }

        #[test]
        fn split_without_any_view_is_one_fallback_and_never_drops_bytes() {
            let slab = fake(1, 1 << 20, false, None);
            for len in [0usize, 1, 7, 0x1_0000] {
                let pieces = split_range_with(0x1234, 5, len, script(&[], &slab));
                assert_eq!(lens(&pieces), len);
                assert!(pieces.len() <= 1);
            }
            let pieces = split_range_with(0x1234, 5, 100, |_| Hit::Gap(0));
            assert_eq!(lens(&pieces), 100);
        }

        #[test]
        fn split_range_stops_a_slab_piece_at_the_range_end() {
            let slab = fake(1, 1 << 20, false, None);
            let pieces = split_range_with(0x1800, 0, 0x100, script(&[(0x1000, 0x4000, 0)], &slab));
            assert_eq!(shape(&pieces), [('s', 0, 0x100)]);
        }

        fn page(slab: Arc<ImportedSlab>, chunk: (u64, u64), view: (u64, u64, u64)) -> ResolvedPage {
            ResolvedPage {
                slab,
                chunk_offset: chunk.0,
                chunk_len: chunk.1,
                page_offset: 0,
                view_va_start: view.0,
                view_len: view.1,
                view_slab_offset: view.2,
            }
        }

        #[test]
        fn view_pages_cover_whole_pages_of_the_view() {
            let slab = fake(1, 1 << 20, false, None);
            let rp = page(slab, (0, 1 << 20), (0x2_0000 + 0x8000, 0x3_0000, 0x1_0000));
            let pages = slab_view_pages(&rp, 0x1_0000, 1 << 30, |_| true);
            let want: Vec<(u64, u32)> = vec![(3, 0x1_8000), (4, 0x2_8000)];
            assert_eq!(pages, want);
        }

        #[test]
        fn view_pages_stay_inside_the_chunk_and_the_directory() {
            let slab = fake(1, SLAB_CHUNK + 0x20_0000, false, None);
            let view = (0x100_0000, SLAB_CHUNK + 0x20_0000, 0);
            let first = page(slab.clone(), (0, SLAB_CHUNK), view);
            let in_first = slab_view_pages(&first, 0x1_0000, 1 << 30, |_| true);
            assert_eq!(in_first.len(), (SLAB_CHUNK / 0x1_0000) as usize);
            assert_eq!(in_first[0], (0x100, 0));
            assert_eq!(in_first.last().unwrap().1, (SLAB_CHUNK - 0x1_0000) as u32);
            let second = page(slab, (SLAB_CHUNK, 0x20_0000), view);
            let in_second = slab_view_pages(&second, 0x1_0000, 1 << 30, |_| true);
            assert_eq!(in_second.len(), 32);
            assert_eq!(in_second[0], (0x100 + SLAB_CHUNK / 0x1_0000, 0));
            assert_eq!(slab_view_pages(&second, 0x1_0000, 0x100 + SLAB_CHUNK / 0x1_0000 + 4, |_| true).len(), 4);
            let odd = slab_view_pages(&second, 0x1_0000, 1 << 30, |p| p % 2 == 1);
            assert_eq!(odd.len(), 16);
        }

        #[test]
        fn imported_slab_releases_before_its_backing_unmaps() {
            LOG.with(|l| l.borrow_mut().clear());
            let slab = fake(1, 4096, true, Some(Arc::new(Mapping)));
            drop(slab);
            assert_eq!(LOG.with(|l| l.borrow().clone()), ["release", "backing"]);
            LOG.with(|l| l.borrow_mut().clear());
            drop(fake(2, 4096, false, Some(Arc::new(Mapping))));
            assert_eq!(LOG.with(|l| l.borrow().clone()), ["backing"]);
        }

        #[test]
        fn disabled_or_backendless_copies_all_fall_back() {
            let _g = serial();
            register_section(7, 0x1000 as *mut u8, 0x4000, Arc::new(()));
            view_mapped(0x10_0000, 0x4000, 7, 0);
            let (_, _, ops, bytes) = stats();
            let pieces = split_copy_range(0x10_0000, 0x10, 0x4000);
            assert_eq!(shape(&pieces), [('f', 0x10, 0x4000)]);
            assert!(resolve_page(0x10_0000, 0x1_0000).is_none());
            IMPORT_UNSUPPORTED.store(true, Ordering::Release);
            assert!(!enabled());
            let pieces = split_copy_range(0x10_0000, 0, 0x2000);
            IMPORT_UNSUPPORTED.store(false, Ordering::Release);
            assert_eq!(shape(&pieces), [('f', 0, 0x2000)]);
            let (_, _, ops_after, bytes_after) = stats();
            assert_eq!((ops_after - ops, bytes_after - bytes), (2, 0x6000));
            unregister_section(7);
        }

        #[test]
        fn pending_copies_queue_and_stats() {
            let _g = serial();
            take_pending_copies();
            assert!(!has_pending_copies());
            let slab = fake(3, 4096, false, None);
            let op = |size| SlabCopyOp {
                dst: BufferId::from_parts(9, 1),
                dst_offset: 0,
                src: slab.buffer,
                src_offset: 16,
                size,
                slab: slab.clone(),
            };
            queue_slab_copy(op(64));
            queue_slab_copy(op(128));
            assert!(has_pending_copies());
            let taken = take_pending_copies();
            assert_eq!(taken.iter().map(|o| o.size).collect::<Vec<_>>(), [64, 128]);
            assert!(!has_pending_copies() && take_pending_copies().is_empty());
            assert_eq!(Arc::strong_count(&slab), 3);
            drop(taken);
            assert_eq!(Arc::strong_count(&slab), 1);
            let (zc_ops, zc_bytes, fb_ops, fb_bytes) = stats();
            record_fallback(10);
            record_zero_copy(20);
            let (a, b, c, d) = stats();
            assert_eq!((a - zc_ops, b - zc_bytes, c - fb_ops, d - fb_bytes), (1, 20, 1, 10));
        }

        #[test]
        fn overwriting_a_view_names_only_the_ranges_that_moved() {
            let mut views = table(&[(0x1000, view(0x2000, 1, 0x100)), (0x3000, view(0x1000, 2, 0))]);
            let old = carve(&mut views, 0x2000, 0x3800);
            assert_eq!(changed_ranges(&old, 0x2000, 0x1800, 1, 0x1100), [(0x3000, 0x3800)]);
            assert_eq!(changed_ranges(&old, 0x2000, 0x1800, 1, 0x1200), [(0x2000, 0x3000), (0x3000, 0x3800)]);
            assert_eq!(changed_ranges(&old, 0x2000, 0x1800, 9, 0x1100), [(0x2000, 0x3000), (0x3000, 0x3800)]);
            assert!(changed_ranges(&[], 0x2000, 0x1800, 1, 0).is_empty());
            let _g = serial();
            view_mapped(0x10_0000, 0x4000, 7, 0);
            view_mapped(0x10_1000, 0x1000, 7, 0x1000);
            assert_eq!(backing_of(0x10_0000), Some((7, 0, 0x1000)));
            assert_eq!(backing_of(0x10_1000), Some((7, 0x1000, 0x1000)));
        }

        #[test]
        fn an_empty_unmap_is_a_no_op_even_unaligned() {
            let _g = serial();
            view_mapped(0x10_0000, 0x4000, 7, 0);
            view_unmapped(0x10_0123, 0);
            view_unmapped(usize::MAX, 0);
            assert_eq!(backing_of(0x10_0123), Some((7, 0x123, 0x3edd)));
            assert_eq!(slabs().views.len(), 1);
        }

        #[test]
        fn draining_one_destination_keeps_the_others_in_order() {
            let _g = serial();
            take_pending_copies();
            let slab = fake(4, 4096, false, None);
            let (a, b) = (BufferId::from_parts(20, 1), BufferId::from_parts(21, 1));
            let op = |dst, size| SlabCopyOp { dst, dst_offset: 0, src: slab.buffer, src_offset: 0, size, slab: slab.clone() };
            for (dst, size) in [(a, 1), (b, 2), (a, 3), (b, 4), (a, 5)] {
                queue_slab_copy(op(dst, size));
            }
            let mine = drain_pending_for_dst(a);
            assert_eq!(mine.iter().map(|o| o.size).collect::<Vec<_>>(), [1, 3, 5]);
            assert!(has_pending_copies());
            assert!(drain_pending_for_dst(a).is_empty());
            let rest = drain_pending_for_dst(b);
            assert_eq!(rest.iter().map(|o| o.size).collect::<Vec<_>>(), [2, 4]);
            assert!(!has_pending_copies() && take_pending_copies().is_empty());
        }

        #[test]
        fn submitted_copies_leave_a_fence_per_destination() {
            let _g = serial();
            take_pending_copies();
            SUBMITTED_FENCES.lock().unwrap().clear();
            let slab = fake(8, 4096, false, None);
            let (a, b, unrecorded) = (BufferId::from_parts(40, 1), BufferId::from_parts(41, 1), BufferId::from_parts(42, 1));
            let op = |dst| SlabCopyOp { dst, dst_offset: 0, src: slab.buffer, src_offset: 0, size: 4, slab: slab.clone() };
            queue_slab_copy(op(a));
            queue_slab_copy(op(b));
            queue_slab_copy(op(unrecorded));
            drop(drain_pending_for_dst(unrecorded));
            drop(take_pending_copies());
            assert_eq!(take_submitted_fence(a), None);
            note_submitted_copies(&[a, b], 42);
            assert_eq!(take_submitted_fence(a), Some(42));
            assert_eq!(take_submitted_fence(a), None);
            assert_eq!(take_submitted_fence(unrecorded), None);
            queue_slab_copy(op(b));
            drop(take_pending_copies());
            note_submitted_copies(&[b], 40);
            assert_eq!(take_submitted_fence(b), Some(42));
        }

        #[test]
        fn retired_slabs_wait_four_frames() {
            let _g = serial();
            due(u64::MAX);
            let (first, second) = (fake(5, 4096, false, None), fake(6, 4096, false, None));
            delay(first.clone(), 100);
            delay(second.clone(), 102);
            assert!(due(103).is_empty());
            let out = due(104);
            assert_eq!(out.len(), 1);
            assert!(Arc::ptr_eq(&out[0], &first));
            assert!(due(105).is_empty());
            assert_eq!(due(106).len(), 1);
            assert!(due(u64::MAX).is_empty());
            retire_slab(fake(7, 4096, false, None));
            assert!(due(u64::MAX).is_empty());
            drop(out);
            assert_eq!(Arc::strong_count(&first), 1);
        }
    }
}

#[allow(unused_imports)]
use super::*;

impl Shadow {
    /// [`Shadow::update`] of `[from, to)` (inside the buffer) where no
    /// shader writes.
    pub(super) fn update_free(&self, from: usize, to: usize) -> usize {
        if self.watched.load(Ordering::Relaxed) != NOT_WATCHED {
            #[cfg(feature = "diagnostics")]
            let asking = std::time::Instant::now();
            if let Some((now, written)) = crate::watch::writes(from, to) {
                self.watched.store(1, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                {
                    crate::watch::observe(from, to);
                    let us = asking.elapsed().as_micros() as u64;
                    crate::regions::asked(from, us);
                    crate::askwhy::asked(from, to, us);
                }
                let copied = self.copy_stale(from, to, now, &written);
                #[cfg(feature = "diagnostics")]
                {
                    use crate::copystat::{C, add};
                    add(C::Checked, (to - from) as u64);
                    add(C::Unchanged, (to - from).saturating_sub(copied) as u64);
                }
                return copied;
            }
            self.watched.store(NOT_WATCHED, Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::WholeBytes, (to - from) as u64);
        #[cfg(feature = "diagnostics")]
        crate::askwhy::whole(to - from);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::regions::why(from, to, crate::regions::Why::Unwatched);
        self.copy(from, to);
        #[cfg(feature = "diagnostics")]
        crate::copystat::whole(from, to - from, started.elapsed().as_micros() as u64);
        to - from
    }

    /// Copies the pages of `[from, to)` written after their last copy
    /// (`written`: last writes by page, in page order; `now`: this
    /// asking), whole pages within the buffer.
    pub(super) fn copy_stale(&self, from: usize, to: usize, now: u64, written: &[(usize, u64)]) -> usize {
        let base = self.start as usize / PAGE;
        let mut copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        let mut writes = written.iter().peekable();
        let (mut bytes, mut run) = (0, None);
        let last = (to - 1) / PAGE;
        for page in from / PAGE..=last {
            let write = match writes.peek() {
                Some(&&(p, w)) if p == page => {
                    writes.next();
                    w
                }
                _ => 0,
            };
            let at = &mut copied[page - base];
            if *at == 0 || write > *at {
                #[cfg(feature = "diagnostics")]
                {
                    let (x, y) = ((page * PAGE).max(from), ((page + 1) * PAGE).min(to));
                    crate::regions::why(x, y, if *at == 0 { crate::regions::Why::First } else { crate::regions::Why::Written });
                    crate::askwhy::said(y - x);
                }
                // A page only partly in the range is copied in part: it
                // stays stale for the rest.
                let (start, end) = (self.start as usize, (self.start + self.len) as usize);
                if (page * PAGE).max(start) >= from && ((page + 1) * PAGE).min(end) <= to {
                    *at = now;
                }
                run.get_or_insert(page);
            } else if let Some(first) = run.take() {
                bytes += self.copy((first * PAGE).max(from), (page * PAGE).min(to));
            }
        }
        // Cut to the range: next to it shaders may be writing the copy.
        if let Some(first) = run {
            bytes += self.copy((first * PAGE).max(from), ((last + 1) * PAGE).min(to));
        }
        bytes
    }

    /// Copies title memory `[from, to)`, cut to the buffer, into the copy.
    pub(super) fn copy(&self, from: usize, to: usize) -> usize {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (from.max(start), to.min(end));
        #[cfg(feature = "diagnostics")]
        if from < to {
            crate::regions::read(from, to);
        }
        #[cfg(target_os = "linux")]
        if from < to && crate::titleslab::enabled() {
            if self.can_zero_copy_refresh() {
                self.copy_from_slabs(from, to);
                return to - from;
            }
            crate::titleslab::record_fallback((to - from) as u64);
        }
        #[cfg(target_os = "linux")]
        self.settle_slab_gpu_copies();
        // SAFETY: inside the mapping (`from` and `to` are within the buffer).
        let at = unsafe { self.data.add(from - start) };
        #[cfg(target_os = "linux")]
        if from < to && self.card.is_none() && !self.owned {
            record_read_race(self.read_in.load(Ordering::Acquire), crate::host::finished(), to - from);
        }
        crate::host::copy_mapped(at, from as *const u8, to - from, false);
        #[cfg(target_os = "linux")]
        self.war_cpu_write(from - start, to - start);
        self.card_changed(from - start, to - start);
        to - from
    }

    /// [`Shadow::copy`] as GPU copies queued from imported slabs; the CPU side stays stale there until settled.
    #[cfg(target_os = "linux")]
    fn copy_from_slabs(&self, from: usize, to: usize) {
        use crate::titleslab::{CopyPiece, SlabCopyOp, queue_slab_copy, split_copy_range};
        let start = self.start as usize;
        let pieces = split_copy_range(from, from - start, to - from);
        if pieces.iter().any(|p| matches!(p, CopyPiece::Fallback { .. })) {
            self.settle_slab_gpu_copies();
        }
        for piece in &pieces {
            if let &CopyPiece::Fallback { title_addr, dst_offset, len } = piece {
                record_read_race(self.read_in.load(Ordering::Acquire), crate::host::finished(), len);
                // SAFETY: the pieces lie within `[from, to)`, inside the mapping.
                let at = unsafe { self.data.add(dst_offset) };
                crate::host::copy_mapped(at, title_addr as *const u8, len, false);
                self.war_cpu_write(dst_offset, dst_offset + len);
            }
        }
        for piece in pieces {
            if let CopyPiece::Slab { src, src_offset, dst_offset, len, slab } = piece {
                queue_slab_copy(SlabCopyOp { dst: self.buffer, dst_offset: dst_offset as u64, src, src_offset, size: len as u64, slab });
                self.slab_gpu_copied.store(true, Ordering::Release);
            }
        }
    }

    /// Before the CPU reads or writes `data`: the slab copies into the copy have landed there, run or applied here.
    #[cfg(target_os = "linux")]
    pub(crate) fn settle_slab_gpu_copies(&self) {
        if !self.slab_gpu_copied.load(Ordering::Acquire) || !self.slab_gpu_copied.swap(false, Ordering::AcqRel) {
            return;
        }
        let unrecorded = crate::titleslab::drain_pending_for_dst(self.buffer);
        if let Some(fence) = crate::titleslab::take_submitted_fence(self.buffer)
            && let Some(host) = crate::host::host_if_initialized()
        {
            host.wait_fence(fence);
        }
        for op in unrecorded {
            if op.slab.host_ptr.is_null() || self.data.is_null() || op.dst_offset + op.size > self.len {
                continue;
            }
            // SAFETY: the source lies in the slab's live mapping, the destination inside the copy's.
            unsafe {
                std::ptr::copy_nonoverlapping(op.slab.host_ptr.add(op.src_offset as usize), self.data.add(op.dst_offset as usize), op.size as usize)
            };
            self.war_cpu_write(op.dst_offset as usize, (op.dst_offset + op.size) as usize);
        }
    }

    /// At submission, the ranges of title memory a submission's lists read
    /// through views of the engine's size (`crate::rootsize`), in any
    /// order: each is copied whole ([`Shadow::take_exact`]) but where
    /// shaders of a submission not yet copied back may be writing (those
    /// parts are left as [`Shadow::update`] leaves them), and where final
    /// ranges the copy holds lie (`crate::finals`).
    /// Returns the ranges after joining, the bytes copied and the bytes
    /// left alone under shader writes.
    pub(crate) fn take_exact(&self, ranges: &[(usize, usize)]) -> (usize, usize, usize) {
        if self.owned {
            return (0, 0, 0);
        }
        let ranges = self.cut(ranges);
        let (Some(&(from, _)), Some(&(_, to))) = (ranges.first(), ranges.last()) else {
            return (0, 0, 0);
        };
        let busy = self.busy(from, to);
        let free: Vec<(usize, usize)> = ranges.iter().flat_map(|&(lo, hi)| outside(lo, hi, busy.clone())).collect();
        let mut copied = 0;
        for &(lo, hi) in &free {
            // Final ranges there (`crate::finals`): taken once per
            // generation, then left alone.
            let once = |a: usize, b: usize| {
                #[cfg(feature = "diagnostics")]
                crate::regions::why(a, b, crate::regions::Why::Final);
                self.copy(a, b)
            };
            let plain = match crate::finals::refresh(&self.held, lo, hi, crate::finals::Path::BySize, once) {
                Some((plain, bytes)) => {
                    copied += bytes;
                    plain
                }
                None => vec![(lo, hi)],
            };
            for (a, b) in plain {
                #[cfg(feature = "diagnostics")]
                crate::regions::why(a, b, crate::regions::Why::BySize);
                copied += self.copy(a, b);
            }
        }
        let asked: usize = ranges.iter().map(|r| r.1 - r.0).sum();
        let free_bytes: usize = free.iter().map(|r| r.1 - r.0).sum();
        (ranges.len(), copied, asked - free_bytes)
    }

    /// `ranges` of title memory cut to the buffer, in order, those that
    /// overlap or touch as one.
    pub(super) fn cut(&self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        joined(ranges.iter().map(|&(a, b)| (a.max(start), b.min(end))).filter(|r| r.0 < r.1).collect())
    }

    /// The ranges shaders of a submission not yet copied back may be
    /// writing, cut to title memory `[from, to)`: what a refresh leaves
    /// alone, as [`Shadow::update`] does.
    pub(super) fn busy(&self, from: usize, to: usize) -> Vec<(usize, usize)> {
        self.pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect()
    }

    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// The CPU wrote offsets `[from, to)` of the mapping `data` (the card copy's CPU side, else the copy).
    #[cfg(target_os = "linux")]
    pub(super) fn war_cpu_write(&self, from: usize, to: usize) {
        let buf = self.card.as_ref().map_or(self.buffer, |c| c.staging);
        crate::host::note_war_write(crate::host::WarKind::MappedWrite, buf, from as u64, to as u64);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    pub(super) fn card_changed(&self, from: usize, to: usize) {
        let Some(card) = &self.card else {
            return;
        };
        if from >= to {
            return;
        }
        {
            let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            match dirty.last_mut() {
                Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
                _ => dirty.push((from, to)),
            }
        }
        #[cfg(target_os = "linux")]
        if !card.dirty_queued.swap(true, Ordering::AcqRel) {
            if let Some(weak) = card.self_weak.get() {
                let mut q = CARD_DIRTY_QUEUE.lock().unwrap_or_else(|e| e.into_inner());
                q.push(weak.clone());
                CARD_DIRTY_PENDING.store(true, Ordering::Release);
            } else {
                card.dirty_queued.store(false, Ordering::Release);
            }
        }
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(&HostBuffer, Option<HostBuffer>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some((&card.staging, before, card.size))
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<HostBuffer>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        let mut before = card.before.lock().unwrap_or_else(|e| e.into_inner());
        if before.is_some() {
            return false;
        }
        *before = make(card.size);
        if before.is_some() {
            CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        }
        before.is_some()
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// Before a copy-back puts `pieces` (offset in the copy, bytes) into
    /// title memory: their guards opened together
    /// (`crate::watch::opening`).
    pub(crate) fn opening(&self, pieces: impl Iterator<Item = (usize, usize)>) {
        let start = self.start as usize;
        crate::watch::opening(pieces.map(|(at, n)| (start + at, n)));
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, those bytes only, as
    /// [`Shadow::copy_back_with`] puts them; the CPU's side takes the
    /// stretch from the first to the last of them merged (the title's
    /// bytes as read between them) and sends it up before the next
    /// submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // As in `copy_back_with`: the card's byte where it is not what
            // it was before the submission, else the title's as read; the
            // CPU's side takes that, and only the card's runs are stored.
            let mut runs = Vec::new();
            merge_piece(gpu, old, title, 0, &mut runs);
            old.copy_from_slice(title);
            written = store_runs(start + at, title, &runs);
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        #[cfg(target_os = "linux")]
        self.war_cpu_write(at, at + n);
        self.card_changed(at, at + n);
        written
    }

    /// The relay, for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, those bytes
    /// only ([`merge_piece`]), and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. Under the CPU side's lock (the snapshot's, which such
    /// a copy has no other use for), as [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.before.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            dirty
                .iter()
                .copied()
                .chain(sent.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)))
                .filter(|&(a, b)| a < at + n && b > at)
                .collect()
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let mut runs = Vec::new();
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            merge_piece(&gpu[a..b], &held[a..b], &mut title[a..b], a, &mut runs);
            held[a..b].copy_from_slice(&gpu[a..b]);
            #[cfg(target_os = "linux")]
            self.war_cpu_write(at + a, at + b);
        }
        if !mapped && !runs.is_empty() {
            let id = self.id;
            race(5, || format!("copy {id} (card): merge of {:#x}+{n:#x} into its CPU side only, title memory not there", start + at));
        }
        if !mapped {
            return 0;
        }
        store_runs(start + at, title, &runs)
    }
}

#[cfg(all(test, target_os = "linux"))]
mod zero_copy_tests {
    use super::*;
    use crate::host::CopyRegionBatcher;
    use crate::shadow::writes::gpu_write_within;
    use larp_gpu_abi::CopyBufferRegion;

    fn plain() -> Shadow {
        Shadow::new(BufferId::from_parts(1, 1), std::ptr::null_mut(), 0, 0x10_0000, 0x2_0000)
    }

    #[test]
    fn gpu_write_window_is_the_frame_and_the_two_before() {
        assert!(!gpu_write_within(0, 1));
        assert!(!gpu_write_within(0, u64::MAX));
        assert!(gpu_write_within(10, 10));
        assert!(gpu_write_within(8, 10));
        assert!(!gpu_write_within(7, 10));
        assert!(gpu_write_within(u64::MAX, 1));
        assert!(gpu_write_within(u64::MAX - 1, u64::MAX));
    }

    #[test]
    fn declared_writes_block_zero_copy_for_the_current_frame() {
        let s = plain();
        assert!(!s.gpu_write_recent());
        s.last_gpu_write_frame.store(crate::frame::current().max(1), Ordering::Release);
        assert!(s.gpu_write_recent());
        assert!(!s.can_zero_copy_refresh());
    }

    #[test]
    fn eligibility_follows_cards_pending_writes_and_the_switch() {
        let s = plain();
        assert_eq!(s.can_zero_copy_refresh(), crate::titleslab::enabled());
        s.pending.lock().unwrap().push((0x10_0000, 0x10_1000));
        assert!(s.writes_pending());
        assert!(!s.can_zero_copy_refresh());

        let mut carded = plain();
        carded.card = Some(Card {
            staging: BufferId::from_parts(2, 1),
            before: Mutex::default(),
            dirty: Mutex::default(),
            sent: Mutex::default(),
            size: 0x2_0000,
            dirty_queued: AtomicBool::new(false),
            self_weak: std::sync::OnceLock::new(),
        });
        assert!(!carded.can_zero_copy_refresh());
    }

    #[test]
    fn settling_applies_the_unrecorded_slab_copies_of_this_copy_only() {
        let _g = crate::titleslab::TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        crate::titleslab::take_pending_copies();
        let mut title: Vec<u8> = (0..64).collect();
        let mut held = vec![0u8; 64];
        let s = Shadow::new(BufferId::from_parts(30, 1), held.as_mut_ptr(), 0, 0x10_0000, 64);
        let slab = crate::titleslab::test_slab(31, title.as_mut_ptr(), 64);
        let op = |dst, dst_offset, src_offset, size| crate::titleslab::SlabCopyOp { dst, dst_offset, src: slab.buffer, src_offset, size, slab: slab.clone() };
        let other = BufferId::from_parts(32, 1);
        crate::titleslab::queue_slab_copy(op(s.buffer, 0, 8, 4));
        crate::titleslab::queue_slab_copy(op(other, 0, 0, 4));
        crate::titleslab::queue_slab_copy(op(s.buffer, 2, 40, 4));
        s.settle_slab_gpu_copies();
        assert_eq!(held[..8], [0; 8], "nothing applied while no slab copy was noted");
        s.slab_gpu_copied.store(true, Ordering::Release);
        s.settle_slab_gpu_copies();
        assert!(!s.slab_gpu_copied.load(Ordering::Acquire));
        assert_eq!(held[..8], [8, 9, 40, 41, 42, 43, 0, 0]);
        let left = crate::titleslab::take_pending_copies();
        assert_eq!(left.iter().map(|o| o.dst).collect::<Vec<_>>(), [other]);
        drop(s);
    }

    #[test]
    fn slab_copies_to_one_pair_batch_into_one_emit() {
        let (dst, src, other) = (BufferId::from_parts(1, 1), BufferId::from_parts(2, 1), BufferId::from_parts(3, 1));
        let region = |at| CopyBufferRegion { dst_offset: at, src_offset: at + 8, size: 16 };
        let mut emitted: Vec<(BufferId, BufferId, usize)> = Vec::new();
        let mut emit = |d, s, r: &[CopyBufferRegion]| emitted.push((d, s, r.len()));
        let mut batcher = CopyRegionBatcher::new();
        batcher.push(dst, src, region(0), &mut emit);
        batcher.push(dst, src, region(64), &mut emit);
        batcher.push(dst, other, region(128), &mut emit);
        batcher.flush(&mut emit);
        assert_eq!(emitted, [(dst, src, 2), (dst, other, 1)]);
    }
}

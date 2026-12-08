#[allow(unused_imports)]
use super::*;

/// Whether a write declared in frame `last` (0: never) is within two frames of `now`.
#[cfg(target_os = "linux")]
pub(super) fn gpu_write_within(last: u64, now: u64) -> bool {
    last != 0 && last.saturating_add(2) >= now
}

impl Shadow {
    /// Shaders of `list` may write `[address, address + len)` of the copy
    /// (unordered access): after the list's submission has run, the range
    /// is copied back into title memory, where the title reads it; until
    /// then no refresh copies title memory over it. Call after the
    /// [`Shadow::refresh`] that gives the shaders the title's data.
    ///
    /// shortcut: what shaders wrote is found by keeping the range's bytes
    /// before the submission (a copy per declared range and submission);
    /// a GPU-side dirty mask would save that if big ranges make it slow.
    #[track_caller]
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let _zone = larp_tracy::zone_fine!("mirror: shader writes declared");
        #[cfg(target_os = "linux")]
        self.last_gpu_write_frame.store(crate::frame::current().max(1), Ordering::Release);
        #[cfg(target_os = "linux")]
        crate::memory::invalidate_slab_pages(address, len.min(self.left(address)));
        // The fed heap: what shaders write stays in its card buffer, and
        // nothing comes back (the title's CPU reads none of it). The list
        // holds it, as any copy it uses.
        if self.fed {
            list.hold_copy(self);
            return;
        }
        let len = len.min(self.left(address));
        // A buffer object's copy: shaders writing it is a fault of the
        // class's rule. The object leaves the class (mirrored from its next
        // lookup); what these shaders write stays in this copy.
        if let Some(object) = &self.uploaded {
            object.leave(crate::bufobj::Leave::ShaderWrites);
            list.hold_copy(self);
            return;
        }
        // Memory the GPU owns: what shaders write stays in the copy; of a
        // readback object it is copied back behind the submission.
        if self.owned {
            if self.pieces {
                crate::pieces::gpu_written(address, len);
            }
            list.hold_copy(self);
            if self.readback.is_some() {
                list.note_readback(self, address as usize, len as usize);
            }
            #[cfg(feature = "diagnostics")]
            crate::regions::unbacked(address as usize, len as usize);
            return;
        }
        list.defer_gpu_write(self, address as usize, len as usize);
    }

    /// At submission: a card copy of a flight writes `[address, address +
    /// len)` of this copy from another copy's bytes (`crate::host`'s
    /// refreshes done on the card, its `Closed` ranges). As [`Shadow::writing`]
    /// for refreshes (they leave the range alone until the flight lands)
    /// and for the flights' counts, but with no snapshot: nothing of such a
    /// range is put back into title memory, and the title's bytes are not
    /// put in beside it either ([`Shadow::merge_under_writes`]: the card
    /// copy would write over them).
    ///
    /// Five runs: these ranges were declared with `writing`, and in
    /// windows mapped in the card's memory ([`WINDOW_MAPPED_MOST`]) its
    /// snapshot read them over the bus, write-combined:
    /// under 1 MB a frame took the snapshots from 2.3 ms (a run that had no
    /// such ranges) to 26-120 ms, 62% of the submitting thread (a run's
    /// profile: `copy_jobs` in `take_snapshots`, the loads of the copy).
    pub(crate) fn closing(&self, address: usize, len: usize) {
        if self.owned {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        if pending.contains(&range) {
            return;
        }
        pending.push(range);
        pending.closed.insert(range);
    }

    /// At submission, after the range's refresh: a submitted list's shaders
    /// write this range. Its bytes are kept to tell later what the GPU wrote:
    /// one snapshot per copy and submission, each byte taken once, when the
    /// first range holding it is declared (the world declares overlapping
    /// views of its 174 MB heap dozens of times, from different offsets: a
    /// snapshot grown to cover each was copied whole every time), in reused
    /// memory (fresh snapshots cost ~2.3 million page faults per world
    /// frame).
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.owned {
            return;
        }
        #[cfg(target_os = "linux")]
        self.settle_slab_gpu_copies();
        if self.mapped {
            MAPPED[3].fetch_add(1, Ordering::Relaxed);
        }
        let range = (address, address + len);
        let mut pending = locked(&self.pending, 2);
        #[cfg(feature = "diagnostics")]
        {
            SNAP_STATS[0].fetch_add(1, Ordering::Relaxed);
            SNAP_STATS[1].fetch_add(pending.len() as u64, Ordering::Relaxed);
        }
        // Counted for this submission (once), whether or not an earlier one
        // still holds the range (the copy-back runs on its own thread).
        {
            let mut flights = locked(&self.flights, 3);
            #[cfg(feature = "diagnostics")]
            SNAP_STATS[11].fetch_add(flights.0.len() as u64, Ordering::Relaxed);
            flights.declare(range, PREPARED.load(Ordering::Relaxed));
        }
        // Dispatches declare the same ranges thousands of times. A range
        // declared closed only (`closing`) has no snapshot yet: it gets one
        // now, as a range shaders write.
        if pending.contains(&range) {
            if !pending.closed(&range) || self.card.is_some() {
                return;
            }
            pending.closed.remove(&range);
        }
        // In the card's memory: no snapshot. What shaders wrote is found on
        // the card (`Host::card_before` reads the declared ranges from the
        // lists).
        if self.card.is_some() {
            pending.push(range);
            return;
        }
        // The parts no declared range holds yet: their bytes are taken now,
        // just after the range's refresh (a part declared earlier has not
        // been refreshed since, and keeps the bytes taken then).
        let mut parts = vec![self.inside(address, len)];
        for &(a, e) in pending.iter() {
            // (Most declared ranges lie elsewhere in the copy. A closed
            // range has no bytes in the snapshot.)
            if e <= address || a >= address + len || (a, e) == range || pending.closed(&(a, e)) {
                continue;
            }
            let (a, e) = self.inside(a, e - a);
            let mut rest = Vec::with_capacity(parts.len() + 1);
            for (from, to) in parts {
                if e <= from || a >= to {
                    rest.push((from, to));
                    continue;
                }
                if from < a {
                    rest.push((from, a));
                }
                if e < to {
                    rest.push((e, to));
                }
            }
            parts = rest;
        }
        pending.push(range);
        let taken: usize = parts.iter().map(|&(from, to)| to.saturating_sub(from)).sum();
        BACK_CLASS[usize::from(!self.window)].fetch_add(taken as u64, Ordering::Relaxed);
        if self.mapped {
            mapped_read(0, taken);
        }
        let total = self.len as usize;
        let mut before = locked(&self.before, 4);
        #[cfg(feature = "diagnostics")]
        let made = std::time::Instant::now();
        let snapshot = before.get_or_insert_with(|| {
            #[cfg(feature = "diagnostics")]
            SNAP_STATS[6].fetch_add(1, Ordering::Relaxed);
            pooled(total)
        });
        #[cfg(feature = "diagnostics")]
        SNAP_STATS[7].fetch_add(made.elapsed().as_micros() as u64, Ordering::Relaxed);
        let at = snapshot.as_mut_ptr() as usize;
        // Noted, and taken with the submission's other snapshots when its
        // refreshes are done (`take_snapshots`): the range is declared from
        // here on, so nothing changes its bytes before then. The snapshot's
        // memory stays where it is until the range is done with
        // (`copy_back_done`).
        #[cfg(feature = "diagnostics")]
        SNAP_STATS[10].fetch_add(taken as u64, Ordering::Relaxed);
        let mut snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
        let data = self.data as usize;
        snaps.extend(parts.into_iter().filter(|&(from, to)| from < to).map(|(from, to)| (data + from, at + from, to - from)));
    }

    /// After the submission ran: copies the bytes its shaders wrote back
    /// into title memory (unmapped pages left alone), and only those: the
    /// title's threads write the same buffers while the GPU runs (its
    /// command memory shares the big GPU heap with what shaders write), and
    /// putting back the copy's older bytes there broke the title's own
    /// records (a fence list read as -1, title+0x4e9b54a). So not the
    /// title's bytes either, as they were read a moment before: only the
    /// runs of bytes the GPU changed are stored ([`merge_piece`],
    /// [`store_runs`]). Returns the bytes
    /// written. The range must lie in ranges declared with
    /// [`Shadow::writing`] and not yet done: `Host::execute` passes the
    /// union of a submission's ranges, each byte once, then calls
    /// [`Shadow::copy_back_done`]. `found` is the pieces of the range that
    /// differ from the snapshot, found beforehand ([`find_all`]).
    pub(crate) fn copy_back_with(&self, address: usize, len: usize, found: Vec<(usize, usize)>) -> usize {
        let _zone = larp_tracy::zone!("what shaders wrote: copy back");
        // (Memory the GPU owns has no declared ranges to put back.)
        if self.owned {
            return 0;
        }
        let snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let mut written = 0;
        let (from, to) = self.inside(address, len);
        let start = self.start as usize;
        self.compared(from, to);
        if let Some(before) = &*snapshot
            && from < to
        {
            // SAFETY: `writing` set the snapshot's bytes of every declared
            // range, at the copy's offsets.
            let before = unsafe { std::slice::from_raw_parts(before.as_ptr().add(from), to - from) };
            // By 64 KiB piece: title memory read only where the GPU wrote.
            let differing = found;
            #[cfg(feature = "diagnostics")]
            let syncing = {
                use crate::copystat::{C, add};
                add(C::BackDiffer, differing.len() as u64);
                std::time::Instant::now()
            };
            // The pieces' guards opened together.
            self.opening(differing.iter().copied());
            // Sized to each stretch read (`back_piece`): a zeroed 64 KiB per
            // range, most of whose ranges differ nowhere, was most of the
            // work for small ranges.
            let (mut title, mut runs) = (Vec::new(), Vec::new());
            for (at, n) in differing {
                // SAFETY: inside the mapping; only the submitting thread
                // writes it.
                let host = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), n) };
                let old = &before[at - from..at - from + n];
                let read = |first: usize, title: &mut [u8]| crate::host::read_into((start + at + first) as *const u8, title);
                let Some(first) = back_piece(host, old, &mut title, &mut runs, read) else {
                    continue;
                };
                // Only the runs the GPU changed ([`merge_piece`]).
                written += store_runs(start + at + first, &title, &runs);
            }
            // Our write shows as a title write at the copy's next refresh,
            // which copies those pages once more (some dozens of MB a
            // frame). Asking about the whole range here, to note them
            // current, cost more: 19-31 askings a frame over 110-174 MB of
            // view memory, each a walk of its guards.
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::BackSyncUs, syncing.elapsed().as_micros() as u64);
        }
        written
    }

    /// Offsets `[from, to)` of the copy are compared with the snapshot: for
    /// the frame line's counts.
    pub(super) fn compared(&self, from: usize, to: usize) {
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackCompared, (to - from) as u64);
        let (bytes, ranges) = if self.window { (2, 5) } else { (3, 6) };
        BACK_CLASS[bytes].fetch_add((to - from) as u64, Ordering::Relaxed);
        BACK_CLASS[ranges].fetch_add(1, Ordering::Relaxed);
        if !self.window && self.len >= 1 << 20 {
            BACK_CLASS[4].fetch_add((to - from) as u64, Ordering::Relaxed);
        }
    }

    /// The relay: the declared range `[address, address + len)` of a copy
    /// in the PC's memory is about to be looked through
    /// (`crate::shadow::find_all`) by the thread that settles: counted as
    /// [`Shadow::copy_back_with`] counts it.
    pub(crate) fn relay_compared(&self, address: usize, len: usize) {
        let (from, to) = self.inside(address, len);
        self.compared(from, to);
    }

    /// The relay, for a copy in the PC's memory: offsets `[at, at + n)`
    /// are a 64 KiB piece of a declared range that differed from the
    /// snapshot when it was looked through. What the card wrote there
    /// since the snapshot was last brought up goes into title memory, those
    /// bytes only ([`merge_piece`]), and the stretch from the first to the
    /// last of them into the snapshot, so that the next flight's merge
    /// finds only what the card writes from now on.
    /// The copy is read once and never written: a later flight's shaders
    /// may be writing it at this moment. Under the snapshot's lock, which
    /// [`Shadow::merge_under_writes`] holds while it reads title memory
    /// and puts the title's bytes into the copy and the snapshot: the two
    /// never see each other half done. `now` and `title` are scratch
    /// memory. Returns the bytes written to title memory.
    pub(crate) fn relay_merge(&self, at: usize, n: usize, now: &mut Vec<u8>, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if self.card.is_some() || self.owned || n == 0 || at + n > self.len as usize {
            return 0;
        }
        let mut snapshot = self.before.lock().unwrap_or_else(|e| e.into_inner());
        let Some(before) = snapshot.as_mut() else {
            let (id, start) = (self.id, self.start as usize);
            race(4, || format!("copy {id}: merge of {:#x}+{n:#x} found no snapshot", start + at));
            return 0;
        };
        if self.mapped {
            mapped_read(3, n);
        }
        now.clear();
        now.reserve(n);
        // SAFETY: inside the copy's mapping (checked above), read into
        // room just reserved; the card may write the mapping meanwhile, and
        // each byte read is one it held at some moment.
        unsafe {
            std::ptr::copy_nonoverlapping(self.data.add(at), now.as_mut_ptr(), n);
            now.set_len(n);
        }
        // SAFETY: the snapshot's allocation holds the copy's length
        // (`writing`), and these offsets are in a range declared and not
        // done with, whose bytes it holds; nothing else touches them
        // without the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(before.as_mut_ptr().add(at), n) };
        let Some(first) = first_difference(now, held) else {
            return 0;
        };
        let last = last_difference(now, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (now, held) = (&now[first..=last], &mut held[first..=last]);
        title.clear();
        title.resize(n, 0);
        // Title memory not there: looked at again when the next flight
        // that declared the range lands (the snapshot stays as it is).
        if !crate::host::read_into((start + at) as *const u8, title) {
            let id = self.id;
            race(5, || format!("copy {id}: merge of {:#x}+{n:#x} left, title memory not there", start + at));
            return 0;
        }
        let mut runs = Vec::new();
        merge_piece(now, held, title, 0, &mut runs);
        held.copy_from_slice(now);
        store_runs(start + at, title, &runs)
    }

    /// After [`Shadow::copy_back_with`] of a submission's ranges: every submitted
    /// step that declared one of `ranges` (`(address, end)`, as declared) is
    /// done with it (one submission runs at a time), and the snapshot with
    /// the last range.
    ///
    /// Several submissions may hold a range: `ranges` are
    /// those of one of them (each once), and a range is done with when the
    /// last submission that declared it is ([`Flights`]).
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
        if !free.is_empty() {
            if free.len() <= 8 {
                pending.retain(|r| !free.contains(r));
            } else {
                let free: crate::host::FastSet<(usize, usize)> = free.into_iter().collect();
                pending.retain(|r| !free.contains(r));
            }
        }
        if !pending.is_empty() || self.card.is_some() {
            return;
        }
        let mut before = self.before.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(bytes) = before.take() {
            drop(before);
            // Parts noted for the snapshot and not yet taken: none, if
            // nothing declared is released early (the lock order is
            // `pending`, `before`, `SNAPS`, as in `writing`).
            {
                let (lo, hi) = (bytes.as_ptr() as usize, bytes.as_ptr() as usize + bytes.capacity());
                let snaps = SNAPS.lock().unwrap_or_else(|e| e.into_inner());
                let noted = snaps.iter().filter(|&&(_, to, _)| to >= lo && to < hi).count();
                if noted > 0 {
                    let (id, start) = (self.id, self.start);
                    race(2, || format!("copy {id} at {start:#x}: snapshot given back with {noted} parts noted, {} ranges released now", ranges.len()));
                }
            }
            give_back(bytes);
        }
    }

    /// Whether `range` (address, end) is among the ranges shaders may be
    /// writing ([`Shadow::writing`], [`Shadow::closing`]) not yet done.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn holds(&self, range: (usize, usize)) -> bool {
        self.pending.lock().unwrap_or_else(|e| e.into_inner()).contains(&range)
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        !self.pending.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Whether shader writes were declared this frame or the two before, held by a submission or not.
    #[cfg(target_os = "linux")]
    pub(crate) fn gpu_write_recent(&self) -> bool {
        gpu_write_within(self.last_gpu_write_frame.load(Ordering::Acquire), crate::frame::current().max(1))
    }

    /// Whether a refresh may be a GPU copy from title slabs, leaving the CPU side stale.
    #[cfg(target_os = "linux")]
    pub(crate) fn can_zero_copy_refresh(&self) -> bool {
        crate::titleslab::enabled() && !self.carded() && !self.writes_pending() && !self.gpu_write_recent()
    }

    /// Whether [`Shadow::update`] of `[address, address + len)` would leave
    /// title bytes behind, and why: a range shaders may be writing holds a
    /// page the title wrote since the copy last took it. The answer comes
    /// from the write-watch journal alone, as the submission's one asking
    /// left it (`crate::watch::asked`); where the journal cannot say it is
    /// yes. A page the copy never took whole counts as written if the title
    /// ever wrote it. Why: 0 the memory
    /// is not write-watched, 1 the submission's asking did not cover the
    /// range (view memory that is guarded and not write-watched), 2 the
    /// journal has a page there that the title wrote since the copy took
    /// it (whole 64 KiB pages: the title may have written other bytes of
    /// the page than the declared ones).
    pub(crate) fn stale_why(&self, address: usize, len: usize) -> Option<usize> {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let (from, to) = (address.max(start), (address + len).min(end));
        if from >= to {
            return None;
        }
        let busy: Vec<(usize, usize)> = self
            .pending
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .iter()
            .filter(|&&(a, e)| a < to && e > from)
            .map(|&(a, e)| (a.max(from), e.min(to)))
            .collect();
        if busy.is_empty() {
            return None;
        }
        if self.watched.load(Ordering::Relaxed) == NOT_WATCHED {
            return Some(0);
        }
        let base = start / PAGE;
        let copied = self.copied.lock().unwrap_or_else(|e| e.into_inner());
        busy.into_iter().find_map(|(a, e)| match crate::watch::asked(a, e) {
            Some((_, written)) => written
                .into_iter()
                .any(|(page, write)| page >= base && copied.get(page - base).is_none_or(|&at| at == 0 || write > at))
                .then_some(2),
            None => Some(1),
        })
    }
}

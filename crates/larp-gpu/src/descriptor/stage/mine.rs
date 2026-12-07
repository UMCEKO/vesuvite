#[allow(unused_imports)]
use super::*;

/// A thread's own: the staging slots it took and has not used, its set of
/// views of per-frame memory, and the views it made at a bind in that set.
pub(super) struct Mine {
    pub(super) slots: Vec<u32>,
    pub(super) set: Arc<FrameSet>,
    /// The frame it began `set` in.
    pub(super) framed_in: u64,
    /// The views of per-frame memory it made at a bind since it began
    /// `set`, by record words.
    pub(super) fallback: Map<Arc<Framed>>,
    /// The views it made in `set`.
    pub(super) made: usize,
    /// The graphics heap's runs (`crate::regions::graphics_heap`), as of
    /// `heap_told` reservations told.
    pub(super) heap: Vec<(u64, u64)>,
    pub(super) heap_told: u64,
}

pub(super) static MINES: Mutex<Vec<Arc<Mutex<Mine>>>> = Mutex::new(Vec::new());

thread_local! {
    pub(super) static MINE: Arc<Mutex<Mine>> = {
        let mine = Arc::new(Mutex::new(Mine {
            slots: Vec::new(),
            set: FrameSet::new(),
            framed_in: 0,
            fallback: Map::default(),
            made: 0,
            heap: Vec::new(),
            heap_told: u64::MAX,
        }));
        MINES.lock().unwrap_or_else(|e| e.into_inner()).push(mine.clone());
        mine
    };
}

/// `f` with the calling thread's own locked (by that thread, and by the
/// submitting thread's sweep, which only tries).
pub(super) fn with_mine<R>(f: impl FnOnce(&mut Mine) -> R) -> R {
    MINE.with(|m| f(&mut m.lock().unwrap_or_else(|e| e.into_inner())))
}

impl Mine {
    /// Before a view of per-frame memory is made or looked for: another set
    /// at a new frame, and the graphics heap's runs as told.
    pub(super) fn begin(&mut self) {
        let frame = crate::frame::current();
        if frame != self.framed_in || self.made >= FRAMED_MOST {
            self.next_set(frame);
        }
        let told = crate::regions::told();
        if told != self.heap_told {
            self.heap_told = told;
            self.heap = crate::regions::graphics_heap();
        }
    }

    /// Ends the thread's set of views of per-frame memory and begins
    /// another: the old set ends when the thread lets go of it (its slots
    /// wait for the lists that may name them, [`retire`]), and a record that
    /// carries none of the new set's is made again in it.
    pub(super) fn next_set(&mut self, frame: u64) {
        self.framed_in = frame;
        if self.made == 0 {
            return;
        }
        self.made = 0;
        self.fallback.clear();
        self.set = FrameSet::new();
        count(N::Sets);
    }

    /// Makes `view`, a placed buffer view of per-frame memory `range`, in a
    /// slot of the thread's set: it and its place in the set; what the
    /// list's entry is instead if it cannot.
    pub(super) fn frame(&mut self, heap: &Heap, view: View, range: (u64, u64)) -> Result<(Arc<Framed>, u32), Got> {
        let Some(slot) = self.slot(heap) else {
            count(N::Direct);
            return Err(Got::Direct(view));
        };
        // Before the making: a change it does not see comes after.
        let stamp = SEQ.load(SeqCst);
        #[cfg(feature = "diagnostics")]
        {
            crate::nullviews::clear();
            crate::nullviews::path(crate::nullviews::PATH_LIST);
        }
        #[cfg(windows)]
        let made = super::super::host::make(&view, cpu(heap, slot));
        #[cfg(target_os = "linux")]
        let made = super::super::host::make(&view, heap.handle, heap.base + slot);
        let Some((resource, shift)) = made else {
            self.slots.push(slot);
            count(N::Refused + refused_kind(&view));
            return Err(Got::Refused(view));
        };
        super::super::host::write_shift(heap.shifts.as_deref(), heap.base + slot, shift);
        #[cfg(all(windows, feature = "diagnostics"))]
        if let Some(resource) = &resource {
            crate::host::shown_after_let_go(resource, heap.base + slot, "a staged view");
        }
        #[cfg(feature = "diagnostics")]
        {
            use super::super::host::drawstat;
            drawstat::add(drawstat::FINDS + drawstat::FIND_KINDS - 1, 1);
        }
        #[cfg(windows)]
        let resolved = super::super::host::buffer_copy_by(&view)
            .filter(|(_, (at, len))| *at >= range.0 && at.saturating_add((*len).max(1)) <= range.1)
            .map(|((copy, at, len), _)| (copy.shared(), at, len));
        #[cfg(target_os = "linux")]
        let resolved: Option<Resolved> = None;
        let framed = Framed {
            view,
            slot,
            index: heap.base + slot,
            range,
            stamp,
            resolved,
            #[cfg(feature = "diagnostics")]
            why: crate::nullviews::last(),
        };
        let (framed, position) = self.set.add(heap, framed, resource);
        self.made += 1;
        // A change told while it was made that meets it: its slot is not
        // its set's. (A change told after this look finds it in its set.)
        if SEQ.load(SeqCst) != stamp && met_since(stamp, range) {
            if heap.owner[slot as usize].compare_exchange(self.set.serial, 0, AcqRel, Relaxed).is_ok() {
                moved_now();
            }
            count(N::MetWhileMade);
        }
        Ok((framed, position))
    }

    /// A staging slot: one of the thread's, or of a block newly taken.
    pub(super) fn slot(&mut self, heap: &Heap) -> Option<u32> {
        if let Some(slot) = self.slots.pop() {
            return Some(slot);
        }
        {
            let mut free = heap.free.lock().unwrap_or_else(|e| e.into_inner());
            let n = free.len().min(BLOCK as usize);
            let at = free.len() - n;
            self.slots.extend(free.drain(at..));
        }
        if self.slots.is_empty() {
            let first = heap.next.fetch_add(BLOCK, Relaxed);
            if first.checked_add(BLOCK).is_none_or(|end| end > heap.slots) {
                heap.next.fetch_sub(BLOCK, Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::warn!(
                        slots = heap.slots,
                        "staged views: the staged region is full; views are made at single slots of their lists"
                    )
                });
                return None;
            }
            self.slots.extend(first..first + BLOCK);
        }
        self.slots.pop()
    }
}

/// The title released a resource whose views were table entries
/// (`super::forget`): entry `i`'s view of `generation` answers no more.
/// Called with the view table locked.
pub(crate) fn forgot(i: u32, generation: u32) {
    count(N::Releases);
    if let Some(e) = entry_made(i) {
        let key = e.key.load(Acquire);
        if answers(key, generation) && e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_ok() {
            moved_now();
            count(N::Cleared);
        }
    }
}

/// Whether `view` is one the title made of no resource: a null view of its
/// own. It keeps one for each kind of view a shader declares (shader and
/// unordered views of 1D, 2D, cube or 2D array, and 3D textures and of
/// buffers), and its tables show them where a pass binds nothing.
pub(crate) fn of_nothing(view: &View) -> bool {
    matches!(view, View::Shader(0, _) | View::Unordered(0, ..))
}

/// What a view whose making was refused views, for the report: a shader
/// view of a texture (0) or of a buffer (1), an unordered view of a texture
/// (2) or of a buffer (3), a placed buffer view (4), a placed texture view
/// (5).
pub(super) fn refused_kind(view: &View) -> usize {
    let buffer = |r: &usize| usize::from(crate::resource::buffer_bytes(*r as This).is_some());
    match view {
        View::Shader(r, _) => buffer(r),
        View::Unordered(r, ..) => 2 + buffer(r),
        View::Placed(_, resource, _) if resource[0] == BUFFER => 4,
        _ => 5,
    }
}

/// The addresses whose changes ([`changed`]) `view` is made again for: the
/// title memory a buffer view's host copy is found by; the address of a
/// placed texture (for the title's texture events, and for
/// `crate::formatviews`: a view in another format there is a view of the
/// texture the host writes there, while one does); none for another view
/// of a texture.
pub(super) fn range(view: &View) -> Option<(u64, u64)> {
    match view {
        View::Placed(false, resource, desc) if resource[0] != BUFFER => {
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some((address, address.saturating_add(1)))
        }
        View::Placed(_, resource, desc) if resource[0] == BUFFER => {
            let len = u64::from(resource[4]) | u64::from(resource[5]) << 32;
            let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
            Some((address, address.saturating_add(len.max(1))))
        }
        View::Shader(r, _) | View::Unordered(r, _, _) => {
            let (data, len) = crate::resource::buffer_bytes(*r as This)?;
            Some((data as u64, (data as u64).saturating_add(len.max(1))))
        }
        _ => None,
    }
}

/// Every [`SWEEP_FRAMES`] frames: lets go of the kept views no list used
/// for [`IDLE_FRAMES`] frames and of those that answer no more, and ends
/// the sets of threads that make views no more. Called before a submission
/// starts, by the thread that submits.
pub(crate) fn sweep() {
    static SWEPT: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = SWEPT.load(Relaxed);
    if frame < last + SWEEP_FRAMES || SWEPT.compare_exchange(last, frame, Relaxed, Relaxed).is_err() {
        return;
    }
    let now = frame + 1;
    for (table, ranged, let_go) in [(&TABLE, &RANGED, N::LetGo), (&PLACED_TABLE, &RANGED_ENTRIES, N::LetGoPlaced)] {
        for (p, page) in table.0.iter().enumerate() {
            let Some(page) = page.get() else { continue };
            for (n, e) in page.iter().enumerate() {
                let used = e.used.load(Relaxed);
                if used == 0 {
                    continue;
                }
                let key = e.key.load(Acquire);
                if key != 0 && (used + IDLE_FRAMES >= now || e.key.compare_exchange(key, 0, AcqRel, Relaxed).is_err()) {
                    continue;
                }
                if key != 0 {
                    moved_now();
                }
                // (Busy: a making; looked at again next time.)
                let Ok(mut held) = e.kept.try_lock() else { continue };
                if e.key.load(Acquire) != 0 {
                    continue;
                }
                e.used.store(0, Relaxed);
                // Its key cleared, then its place: it answers no more, and
                // ends.
                e.view.store(std::ptr::null_mut(), Release);
                if let Some(kept) = held.take() {
                    count(let_go);
                    retire(Ended::Kept(kept));
                }
                // Under the entry's lock: a making of it inserts its range so.
                if let Some(ranged) = ranged.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
                    ranged.remove((p * PAGE + n) as u32);
                }
            }
        }
    }
    for shared in &SHARED {
        // (Retired and let go after the locks.)
        let mut gone: Vec<Arc<Kept>> = Vec::new();
        let mut unindexed: Vec<Arc<Kept>> = Vec::new();
        if let Some(shared) = shared.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            let idle: Vec<u64> = shared
                .iter()
                .filter(|(_, view)| view.used.load(Relaxed) + IDLE_FRAMES < now)
                .map(|(key, _)| *key)
                .collect();
            gone.extend(idle.iter().filter_map(|key| shared.remove(key)));
            if gone.iter().any(|view| view.range.is_some())
                && let Some(ranged) = RANGED_PLACED.lock().unwrap_or_else(|e| e.into_inner()).as_mut()
            {
                unindexed.extend(gone.iter().filter(|view| view.range.is_some()).filter_map(|view| ranged.remove(view.key)));
            }
            count_n(N::LetGoPlaced, gone.len() as u64);
        }
        // Out of their map and its index, they end.
        retire_all(gone.into_iter().map(Ended::Kept));
        drop(unindexed);
    }
    // Threads that make views of per-frame memory no more: their sets end.
    let mines: Vec<Arc<Mutex<Mine>>> = MINES.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for mine in mines {
        let Ok(mut mine) = mine.try_lock() else { continue };
        if frame >= mine.framed_in + 4 * SWEEP_FRAMES {
            mine.next_set(frame);
        }
    }
}

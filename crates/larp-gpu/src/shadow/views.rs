#[allow(unused_imports)]
use super::*;

/// The title released it; lists that still hold its copy keep it alive.
pub(crate) fn unregister(resource: usize, start: u64) {
    let mut map = buffers_mut();
    // Another buffer or a window answers for its range from now on (told
    // under the lock).
    if let Some(entry) = map.remove(&(start, resource)) {
        crate::descriptor::stage::changed(start, entry.end);
    }
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (diagnostics: which buffer a dropped program's root view names).
#[cfg(feature = "diagnostics")]
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    let end = address.checked_add(1)?;
    let map = buffers();
    let k = holding(&map, address, end)?;
    let e = map.get(&k)?;
    Some((k.0, e.end - k.0))
}

/// The copy of the innermost title buffer holding `[address, address +
/// len)`, made on first use. A `len` of 0 or 1 is an ask without a length
/// (a root view: the caller reads on to the copy's end).
#[track_caller]
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    found(address, len).map(Found::shared)
}

/// [`find`], with the copy as the calling thread has it ([`Found`]): for an
/// ask that uses the copy and lets it go.
#[track_caller]
pub(crate) fn found(address: u64, len: u64) -> Option<Found> {
    let end = address.checked_add(len.max(1))?;
    // A piece's address (`crate::pieces`): its buffer's host copy object.
    if crate::pieces::holds(address, len) {
        return crate::pieces::answer(address).map(Found::Shared);
    }
    // An address of the streaming allocator's arena reaching the card with
    // no piece: answered as any title memory, and counted with its asker.
    #[cfg(feature = "diagnostics")]
    if crate::pager::in_arena(address as usize, 1) {
        crate::pieces::arena_asked(address, std::panic::Location::caller());
    }
    // The fed heap, asked about by the thread before, the table as it was
    // then: the same copy, with no lock taken.
    if let Some(copy) = kept(address, end, std::rc::Rc::clone) {
        #[cfg(feature = "diagnostics")]
        KEPT_ASKS[0].fetch_add(1, Ordering::Relaxed);
        return Some(Found::Kept(copy));
    }
    // Not answered: the answers the table's change has ended go, with
    // their copies, whatever this ask finds.
    let opened = OPENED.load(Ordering::Acquire);
    KEPT_ANSWERS.with_borrow_mut(|(kept, _)| {
        if kept.iter().any(|k| k.opened != opened) {
            kept.retain(|k| k.opened == opened);
        }
    });
    lookup(address, len, end).map(Found::Shared)
}

/// The first 64 KiB of the address space: never mapped on Windows (nor
/// under Wine), and no title memory on the console.
///
/// An ask for title memory there outside any buffer gets no copy, nor an
/// ask outside buffers whose window would begin there (`loose`): the caller
/// then does what it does for memory with no copy (a view is left null, a
/// vertex buffer unbound, an indexed draw dropped), and a root constant
/// buffer or shader resource view there is bound to a buffer of zeros
/// (`crate::draw`, [`zeros`]): what a null view reads. Such an ask would
/// otherwise make the 4 MiB window at 0, whose bytes are whatever the host
/// has from 0x10000 on (on Wine a thread's stack, read through its guard
/// page).
///
/// One run: the window at 0 refreshed 0.4-3.1 times a frame, each time all
/// 4 MiB from 0 (1.6-13 MB a frame, 1-45 ms): only a root shader
/// resource view brings a copy up to date from its address to the copy's
/// end (`crate::draw`'s `root_view`), so that is a root view at address 0.
/// The asks the diagnostics named were at 0 (lengths 0, 1, 32, 80, 96 and
/// 480), at 2 (480) and at 7 (48).
pub(super) const NULL_PAGE: u64 = 0x1_0000;

/// Asks for a copy of memory in the first 64 KiB outside any buffer since
/// the start.
pub(crate) static NULL_ASKS: AtomicU64 = AtomicU64::new(0);

/// Whether `address` lies in the first 64 KiB, where nothing is mapped.
pub(crate) fn in_null_page(address: u64) -> bool {
    address < NULL_PAGE
}

/// A buffer of zeros of 64 KiB, made once, that nothing writes: what a
/// root view at a null address reads ([`NULL_PAGE`]). Its GPU address,
/// or `None` if it could not be made.
pub(crate) fn zeros() -> Option<u64> {
    static ZEROS: std::sync::OnceLock<Option<(HostBuffer, u64)>> = std::sync::OnceLock::new();
    ZEROS
        .get_or_init(|| {
            #[cfg(windows)]
            {
                // A committed resource starts zeroed.
                let (buffer, _) = host()?.shared_buffer(crate::hostmem::Pool::Copies, NULL_PAGE)?;
                crate::host::name(&buffer, || "zeros for views at a null address".into());
                // SAFETY: a live buffer.
                let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                Some((buffer, gpu))
            }
            #[cfg(target_os = "linux")]
            {
                let backend = crate::backend::backend()?;
                let buffer = backend.create_buffer(MemoryKind::Shared, MemoryPool::Copies, NULL_PAGE, false, false).ok()?;
                if let Some(ptr) = backend.buffer_mapped_ptr(buffer) {
                    // SAFETY: fresh mapped buffer of NULL_PAGE bytes.
                    unsafe { std::ptr::write_bytes(ptr, 0, NULL_PAGE as usize) };
                }
                backend.set_buffer_debug_name(buffer, "zeros for views at a null address");
                let gpu = backend.buffer_gpu_address(buffer);
                Some((buffer, gpu))
            }
        })
        .as_ref()
        .map(|z| z.1)
}

/// Diagnostics: asks in the first 64 KiB outside any buffer, by where in
/// our code they were made (`std::panic::Location` of the caller of
/// `find`; s1's backtraces had no symbols): the first of each
/// place said with its address and length, then every power of two.
#[cfg(feature = "diagnostics")]
pub(super) fn say_null_ask(address: u64, len: u64, at: &'static std::panic::Location<'static>) {
    static SAID: Mutex<Vec<(&'static std::panic::Location<'static>, u64)>> = Mutex::new(Vec::new());
    let times = {
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        match said.iter_mut().find(|s| s.0 == at) {
            Some(s) => {
                s.1 += 1;
                s.1
            }
            None => {
                said.push((at, 1));
                1
            }
        }
    };
    if !times.is_power_of_two() {
        return;
    }
    tracing::warn!(
        address = format_args!("{address:#x}"),
        len,
        times,
        asked_at = %at,
        "host copy: of title memory asked for in the first 64 KiB, or outside buffers where its window would begin there, \
         none is made"
    );
}

/// The innermost title buffer holding `[address, end)`.
pub(super) fn holding(map: &Buffers, address: u64, end: u64) -> Option<(u64, usize)> {
    map.index.holding(address, end)
}

/// The outermost registered title buffer of the graphics heap that holds
/// the buffer `key`, as `[start, end)`: the heap's own title buffer (the
/// title's resource over its transient pool, frame heaps and pools), inside
/// which every other buffer of the heap lies. `None` if `key` is not in the
/// graphics heap.
pub(super) fn heap_buffer(map: &Buffers, key: (u64, usize)) -> Option<(u64, u64)> {
    let end = map.get(&key)?.end;
    if !crate::regions::in_graphics_heap(key.0 as usize, end as usize) {
        return None;
    }
    map.range(..=(key.0, usize::MAX))
        .filter(|(k, e)| e.end >= end && crate::regions::in_graphics_heap(k.0 as usize, e.end as usize))
        .map(|(k, e)| (k.0, e.end))
        .min_by_key(|&(start, end)| (start, std::cmp::Reverse(end)))
}

/// [`holding`], with the span of addresses whose asks ending at or below
/// the holder's end find the same holder while the table is as it is
/// ([`Kept`]): from the start of the first buffer at or below `address`, or
/// the furthest end of the buffers passed over if that is higher, up to the
/// start of the next buffer above `address`.
pub(super) fn holding_span(map: &Buffers, address: u64, end: u64) -> Option<((u64, usize), u64, u64)> {
    map.index.holding_span(address, end)
}

pub(super) const VIEW_EXTENT_CACHE_CAP: usize = 1024;

#[derive(Clone, Copy)]
pub(super) enum ViewExtentEntry {
    Width,
    AtBase {
        len: u64,
        #[cfg(feature = "diagnostics")]
        tail_held: bool,
        #[cfg(feature = "diagnostics")]
        chain: Option<[u64; crate::writers::DEPTH]>,
    },
}

pub(super) struct ViewExtentCache {
    pub(super) epoch: u64,
    pub(super) map: crate::host::FastMap<(u64, u64), ViewExtentEntry>,
}

impl ViewExtentCache {
    pub(super) fn new() -> Self {
        Self { epoch: 0, map: crate::host::FastMap::default() }
    }

    pub(super) fn get(&self, epoch: u64, base: u64, width: u64) -> Option<ViewExtentEntry> {
        (self.epoch == epoch).then(|| self.map.get(&(base, width)).copied()).flatten()
    }

    pub(super) fn insert(&mut self, epoch: u64, base: u64, width: u64, entry: ViewExtentEntry) {
        if self.epoch != epoch {
            self.map.clear();
            self.epoch = epoch;
        } else if self.map.len() >= VIEW_EXTENT_CACHE_CAP {
            self.map.clear();
        }
        self.map.insert((base, width), entry);
    }
}

thread_local! {
    pub(super) static VIEW_EXTENT_CACHE: std::cell::RefCell<ViewExtentCache> =
        std::cell::RefCell::new(ViewExtentCache::new());
}

pub(super) fn compute_view_extent(map: &Buffers, base: u64, end: u64) -> ViewExtentEntry {
    if holding(map, base, end).is_some() {
        return ViewExtentEntry::Width;
    }
    let Some((_, entry)) = map.range((base, 0)..=(base, usize::MAX)).max_by_key(|(_, e)| e.end) else {
        return ViewExtentEntry::Width;
    };
    let len = entry.end - base;
    ViewExtentEntry::AtBase {
        len,
        #[cfg(feature = "diagnostics")]
        tail_held: map.range((entry.end, 0)..(end, 0)).next().is_some(),
        #[cfg(feature = "diagnostics")]
        chain: entry.object.as_ref().map(|o| o.chain()),
    }
}

pub(super) fn finish_view_extent(entry: ViewExtentEntry, base: u64, width: u64, read_end: u64) -> u64 {
    match entry {
        ViewExtentEntry::Width => width,
        ViewExtentEntry::AtBase {
            len,
            #[cfg(feature = "diagnostics")]
            tail_held,
            #[cfg(feature = "diagnostics")]
            chain,
        } => {
            let padded = len.next_multiple_of(16) == width;
            let inside = read_end <= base + len;
            #[cfg(feature = "diagnostics")]
            padded::seen(base, len, width, padded, inside, tail_held, chain);
            if padded && inside { len } else { width }
        }
    }
}

#[cfg(test)]
pub(super) fn view_extent_in(map: &Buffers, cache: &mut ViewExtentCache, base: u64, width: u64, read_end: u64) -> u64 {
    if width == 0 || !width.is_multiple_of(16) {
        return width;
    }
    let Some(end) = base.checked_add(width) else { return width };
    if let Some(entry) = cache.get(map.epoch, base, width) {
        return finish_view_extent(entry, base, width, read_end);
    }
    let entry = compute_view_extent(map, base, end);
    cache.insert(map.epoch, base, width, entry);
    finish_view_extent(entry, base, width, read_end)
}

// Returns buffer length at `base` if `width` is its 16-byte padded size and `read_end` stays inside it.
pub(crate) fn view_extent(base: u64, width: u64, read_end: u64) -> u64 {
    if width == 0 || !width.is_multiple_of(16) {
        return width;
    }
    let Some(end) = base.checked_add(width) else { return width };
    if kept(base, end, |_| ()).is_some() {
        return width;
    }
    let epoch = VIEW_EXTENT_EPOCH.load(Ordering::Acquire);
    let cached = VIEW_EXTENT_CACHE.with_borrow(|cache| cache.get(epoch, base, width));
    if let Some(entry) = cached {
        return finish_view_extent(entry, base, width, read_end);
    }
    let (entry, map_epoch) = {
        let map = buffers();
        (compute_view_extent(&map, base, end), map.epoch)
    };
    VIEW_EXTENT_CACHE.with_borrow_mut(|cache| cache.insert(map_epoch, base, width, entry));
    finish_view_extent(entry, base, width, read_end)
}

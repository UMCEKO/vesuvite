#[allow(unused_imports)]
use super::*;

/// Bytes of loaded textures' pages given up since the start ([`given_up`]),
/// in every build.
pub(super) static GIVEN_UP: AtomicU64 = AtomicU64::new(0);

/// The pages [`placed_pages`] gave were given up to the system: `discarded`
/// bytes by `DiscardVirtualMemory`, `reset` by `MEM_RESET`, `refused` by
/// neither (said once).
pub(crate) fn given_up(discarded: u64, reset: u64, refused: u64) {
    GIVEN_UP.fetch_add(discarded + reset, Relaxed);
    add(DISCARDED_BYTES, discarded);
    add(RESET_BYTES, reset);
    if refused > 0 {
        premise(NOT_GIVEN, || format!("{refused:#x} bytes of loaded textures' pages the system would not take back"));
    }
}

/// [`GIVEN_UP`].
pub(crate) fn given_up_bytes() -> u64 {
    GIVEN_UP.load(Relaxed)
}

/// The premises ([`premise`]): a handle not known (not of a handle's
/// shape, or never handed out); used after its release; a view or object
/// of another description than the handle's; bytes landing past a
/// buffer, at a handle, or twice in a buffer (requests that overlap); a
/// buffer never completed; a level's place in the layout disagreeing with a read
/// or a loaded texture's bytes; a read or issue with no change open; a
/// handle of one kind used as the other; an object at a loaded handle in a
/// layout that writes; a loaded handle's object mapped; a texture view or
/// object in the streaming arena; a CPU reader's texture with an object; a
/// level not read back; pages the system would not take back; of the kept
/// textures (module comment): a mip texture with no name; a name found
/// with another description; a read of a change answered from the store; a
/// piece detiled again that differs from what filled the found texture; no
/// budget reported for the card.
pub(super) const UNKNOWN: usize = 0;
pub(super) const STALE: usize = 1;
pub(super) const OTHER_DESC: usize = 2;
pub(super) const OUTSIDE: usize = 3;
pub(super) const UNLANDED: usize = 4;
pub(super) const PLACE: usize = 5;
pub(super) const NO_CHANGE: usize = 6;
pub(super) const OTHER_KIND: usize = 7;
pub(super) const LAYOUT: usize = 8;
pub(super) const MAPPED: usize = 9;
pub(super) const ARENA: usize = 10;
pub(super) const READ_OBJECT: usize = 11;
pub(super) const NOT_READ: usize = 12;
pub(super) const NOT_GIVEN: usize = 13;
pub(super) const KEPT_UNNAMED: usize = 14;
pub(super) const KEPT_OTHER_DESC: usize = 15;
pub(super) const KEPT_READ: usize = 16;
pub(super) const KEPT_DIFFERENT: usize = 17;
pub(super) const KEPT_NO_BUDGET: usize = 18;
pub(super) const PREMISES: usize = 19;
pub(super) const PREMISE_NAMES: [&str; PREMISES] = [
    "a handle not known",
    "a handle used after its release",
    "a view or an object of another description than the handle's",
    "bytes landing past a transient buffer, at a handle, or twice in a buffer",
    "a buffer never completed (a view of levels whose reads have not landed, a release with reads to land, a failed read)",
    "a level's place in the layout disagreeing with a read's or a loaded texture's bytes or size",
    "a read or an issue with no change open",
    "a handle of one kind used as the other (a mip handle's call with a loaded handle, or the reverse)",
    "a resource object at a loaded handle asked for in a layout that writes",
    "a loaded handle's resource object mapped",
    "a texture view or object in a resource's chunk of the streaming arena (must be none: loaded textures are at their handles)",
    "a CPU reader's loaded texture with a resource object (its state is the title's lists')",
    "a loaded texture's level not read back",
    "loaded textures' pages the system would not take back",
    "a mip texture with no name (no file record for its texinfo, or the texinfo before its file's table): never kept",
    "a name found in the store with another description than the change's (the name does not name one texture)",
    "a read made for a change answered from the store",
    "a piece of a found texture detiled again differs from what filled it (LARP_KEPT_CHECK; expected 0)",
    "no budget reported for the card's memory (nothing is kept)",
];
/// Since the start, in every build.
pub(super) static WRONG: [AtomicU64; PREMISES] = [const { AtomicU64::new(0) }; PREMISES];

/// A premise of the design found wrong: counted, said once per kind (with
/// `what`), in every build.
pub(super) fn premise(kind: usize, what: impl FnOnce() -> String) {
    if WRONG[kind].fetch_add(1, Relaxed) == 0 {
        tracing::warn!(
            "mip handles: a premise is wrong: {}: {} (said once; counted in the line \"mip handles: premises\")",
            PREMISE_NAMES[kind],
            what()
        );
    }
}

// Per-frame counts (diagnostics builds).
pub(super) const HANDED_WHOLE: usize = 0;
pub(super) const HANDED_IN_PLACE: usize = 1;
pub(super) const GROWN: usize = 2;
pub(super) const SHRUNK: usize = 3;
pub(super) const RELEASED: usize = 4;
pub(super) const READS: usize = 5;
pub(super) const READ_BYTES: usize = 6;
pub(super) const DETILED_BYTES: usize = 7;
pub(super) const CARD_COPIES: usize = 8;
pub(super) const CARD_BYTES: usize = 9;
pub(super) const VIEWS: usize = 10;
pub(super) const VIEWS_DEVICE: usize = 11;
pub(super) const EXCHANGED: usize = 12;
pub(super) const SLOTS_REMADE: usize = 13;
pub(super) const OBJECTS_ASKED: usize = 14;
pub(super) const NO_UPLOAD: usize = 15;
pub(super) const NOT_DETILED: usize = 16;
pub(super) const LOADED_HANDED: usize = 17;
pub(super) const LOADED_RELEASED: usize = 18;
pub(super) const LOADED_BYTES: usize = 19;
pub(super) const UNNAMED: usize = 20;
pub(super) const OBJECTS_MADE: usize = 21;
pub(super) const IMAGES_UPLOAD: usize = 22;
pub(super) const IMAGES_CARD: usize = 23;
pub(super) const WAIT_US: usize = 24;
pub(super) const DISCARDED_BYTES: usize = 25;
pub(super) const RESET_BYTES: usize = 26;
pub(super) const SHARED_BYTES: usize = 27;
pub(super) const OUTSIDE_ARENA: usize = 28;
pub(super) const OUTSIDE_BYTES: usize = 29;
pub(super) const NOTES_UNUSED: usize = 30;
pub(super) const FROM_SHOWN: usize = 31;
pub(super) const FROM_KEPT: usize = 32;
pub(super) const NOT_FOUND: usize = 33;
pub(super) const READS_SAVED: usize = 34;
pub(super) const READ_BYTES_SAVED: usize = 35;
pub(super) const KEPT_ENTERED: usize = 36;
pub(super) const DROPPED: usize = 37;
pub(super) const DROPPED_BYTES: usize = 38;
pub(super) const SUPERSEDED: usize = 39;
pub(super) const NOT_INDEXED: usize = 40;
pub(super) const CHECK_COMPARED: usize = 41;
pub(super) const CHECK_DIFFERENT: usize = 42;
pub(super) const CHECK_UNCOMPARED: usize = 43;
pub(super) const COUNTS: usize = 44;

pub(super) static FRAME: [AtomicU64; COUNTS] = [const { AtomicU64::new(0) }; COUNTS];

#[inline]
pub(super) fn add(i: usize, n: u64) {
    #[cfg(feature = "diagnostics")]
    FRAME[i].fetch_add(n, Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (i, n, &FRAME);
}

/// The drain made `n` slots showing a handle again (`Host::texture_send`).
pub(crate) fn remade(n: u64) {
    add(SLOTS_REMADE, n);
}

/// The periodic line, beside the allocator's (`crate::host`): in a
/// diagnostics build the handles' counts per frame; in every build the
/// premises found wrong since the start, when one of the counts moved since
/// the line last said them.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        let c: [f64; COUNTS] = std::array::from_fn(|i| FRAME[i].swap(0, Relaxed) as f64 / frames);
        let mb = |i: usize| c[i] / 1e6;
        if c.iter().any(|&n| n > 0.0) {
            let live = with_mips(|m| m.slots.iter().filter(|s| s.record.is_some()).count());
            let buffers = with_buffers(|b| b.len());
            tracing::debug!(
                "mip handles per frame: handed out {:.2} whole, {:.2} in place; level sets grown {:.2}, shrunk {:.2}; \
                 released {:.2}; reads into transient buffers {:.2}, {:.2} MB; detiled {:.2} MB (reads with no upload \
                 memory {:.2}, slices not detiled {:.2}); card copies {:.1} subresources, {:.2} MB; views of handles \
                 {:.1}, through device 0x230 {:.2}; textures exchanged {:.2}, slots made again {:.1}; resource \
                 objects asked for at a handle {:.2}; now {live} handles, {buffers} buffers waiting for bytes",
                c[HANDED_WHOLE],
                c[HANDED_IN_PLACE],
                c[GROWN],
                c[SHRUNK],
                c[RELEASED],
                c[READS],
                mb(READ_BYTES),
                mb(DETILED_BYTES),
                c[NO_UPLOAD],
                c[NOT_DETILED],
                c[CARD_COPIES],
                mb(CARD_BYTES),
                c[VIEWS],
                c[VIEWS_DEVICE],
                c[EXCHANGED],
                c[SLOTS_REMADE],
                c[OBJECTS_ASKED],
            );
            let images = c[IMAGES_CARD].max(f64::MIN_POSITIVE);
            tracing::debug!(
                "loaded handles per frame: handed out {:.2}, released {:.2} ({:.2} named by nothing when made); detiled at the place {:.2} MB; resource objects made at a handle {:.2}; level images from upload memory {:.2}, read back from the card {:.2} (waited {:.3} ms each); pages given up {:.3} MB (discarded {:.3}, reset {:.3}); texture bytes on shared pages {:.3} MB; textures outside the arena {:.2} ({:.3} MB); noted textures not taken (released, or outside the place's chunks) {:.2}",
                c[LOADED_HANDED],
                c[LOADED_RELEASED],
                c[UNNAMED],
                mb(LOADED_BYTES),
                c[OBJECTS_MADE],
                c[IMAGES_UPLOAD],
                c[IMAGES_CARD],
                c[WAIT_US] / 1e3 / images,
                mb(DISCARDED_BYTES) + mb(RESET_BYTES),
                mb(DISCARDED_BYTES),
                mb(RESET_BYTES),
                mb(SHARED_BYTES),
                c[OUTSIDE_ARENA],
                mb(OUTSIDE_BYTES),
                c[NOTES_UNUSED],
            );
        }
        let (kept, kept_bytes, stored) = with_mips(|m| (m.store.kept.len(), m.store.kept_bytes, m.store.by_name.len()));
        let found = [FROM_SHOWN, FROM_KEPT, NOT_FOUND, KEPT_ENTERED, DROPPED, CHECK_COMPARED, CHECK_UNCOMPARED];
        if kept > 0 || found.iter().any(|&i| c[i] > 0.0) {
            let card = crate::cardmem::figures().map_or("not reported".to_owned(), |f| {
                #[cfg(windows)]
                let stats = crate::texheap::bytes();
                #[cfg(target_os = "linux")]
                let stats = crate::backend::backend()
                    .and_then(|b| b.streamed_allocator_stats())
                    .map(|s| [s.heaps_bytes, s.taken_bytes]);
                let heaps = stats.map_or(String::new(), |[heaps, taken]| {
                    format!(
                        "; the host textures' heaps: {} MB, {} MB of them free ({} MB asked free by the budget now)",
                        heaps >> 20,
                        heaps.saturating_sub(taken) >> 20,
                        (f.used + f.reserve()).saturating_sub(f.target()) >> 20
                    )
                });
                format!(
                    "{} MB in use against a target of {} MB (a budget of {} MB, the reserve {} MB){heaps}",
                    f.used >> 20,
                    f.target() >> 20,
                    f.budget >> 20,
                    f.reserve() >> 20
                )
            });
            tracing::debug!(
                "kept mip textures per frame: changes answered from a shown texture {:.2}, from a kept one {:.2}, not \
                 found {:.2}; reads not made {:.2}, {:.2} MB; textures kept {:.2}, dropped for the limit {:.2} ({:.2} \
                 MB), kept ones replaced by a new texture of their name {:.2}, new textures of a name shown elsewhere \
                 (not indexed) {:.2}; the check: pieces compared {:.1}, different {:.2} (expected 0), with nothing to \
                 compare {:.1}; now {kept} kept textures, {:.1} MB, {} shown; the card: {card}",
                c[FROM_SHOWN],
                c[FROM_KEPT],
                c[NOT_FOUND],
                c[READS_SAVED],
                mb(READ_BYTES_SAVED),
                c[KEPT_ENTERED],
                c[DROPPED],
                mb(DROPPED_BYTES),
                c[SUPERSEDED],
                c[NOT_INDEXED],
                c[CHECK_COMPARED],
                c[CHECK_DIFFERENT],
                c[CHECK_UNCOMPARED],
                kept_bytes as f64 / 1e6,
                stored - kept,
            );
        }
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
    // Said when a count moved since the line last said them: the counts
    // only rise, so their sum tells.
    static SAID: AtomicU64 = AtomicU64::new(0);
    let wrong: [u64; PREMISES] = std::array::from_fn(|i| WRONG[i].load(Relaxed));
    let sum: u64 = wrong.iter().sum();
    if sum != SAID.swap(sum, Relaxed) {
        let all: Vec<String> =
            wrong.iter().zip(PREMISE_NAMES).filter(|(n, _)| **n > 0).map(|(n, name)| format!("{name} {n}")).collect();
        tracing::warn!("mip handles: premises found wrong since the start (each said once): {}", all.join("; "));
    }
}
